# -*- coding: utf-8 -*-
"""arm.transport —— 传层：只认 4 个角度 + 时间，不认识手、不认识滤波器。

边界（需求第 5 章 + 舵机手册「控制协议」）：换协议只改这一层；send() 只入队（<=1ms），
写串口在独立线程、断线不卡视觉；队列深度 1 且 latest-wins；一次 write() 写完整个帧。
"""

from __future__ import annotations

import json
import math
import threading
import inspect
import time
from collections import deque
from typing import (Deque, Dict, NamedTuple, Optional, Protocol, Sequence,
                    Tuple)

from .config import (BUS_HZ, GIMBAL_ID, GROUP_PREFIX, JOINT_SPEEDS, JSON_HZ,
                     JSON_KEYS, MOTOR_IDS, PWM_MAX, PWM_MIN, PWM_SPAN,
                     PWM_ZERO, QUEUE_DEPTH, RECONNECT_SECONDS, SERIAL_BAUD,
                     SERIAL_PORT, TIME_MAX_MS, TIME_MIN_MS, TIME_RANGE,
                     WRITE_TIMEOUT_S)

try:      # pyserial 可选：没装就只打印，画面照常
    import serial
    from serial import SerialException
except ImportError:                     # pragma: no cover
    serial = None                       # type: ignore[assignment]
    SerialException = OSError           # type: ignore[assignment]

ArmCommand = NamedTuple("ArmCommand", [("yaw", float), ("shoulder", float),
                                       ("elbow", float), ("wrist", float),
                                       ("dt", float)])

class LinkStatus(NamedTuple):
    """连接状态：ok / fail / lost / off + 队列深度。"""
    state: str
    detail: str
    queued: int
    @property
    def text(self) -> str:
        return f"{self.detail} {self.state}" if self.detail else self.state

    def __str__(self) -> str:
        return self.text

class Transport(Protocol):
    def open(self) -> None: ...
    def send(self, cmd: ArmCommand, now: float, force: bool = False) -> bool: ...
    def status(self) -> LinkStatus: ...
    def close(self, park: bool = True) -> None: ...

# ================================================================ 帧编码（5.3 / 5.6）
def angle_to_pwm(deg: float, zero: float = PWM_ZERO, span: float = PWM_SPAN) -> int:
    """角度 -> PWM：pwm = clamp(round(500 + (deg-zero)/span*2000), 500, 2500)。"""
    if not math.isfinite(deg):
        return PWM_MIN
    raw = PWM_MIN + (float(deg) - zero) / max(span, 1e-6) * (PWM_MAX - PWM_MIN)
    return int(max(PWM_MIN, min(PWM_MAX, round(raw))))

def pwm_to_angle(pwm: int, zero: float = PWM_ZERO, span: float = PWM_SPAN) -> float:
    """PWM -> 角度（反查，自检和标定提示用）。"""
    return zero + (float(pwm) - PWM_MIN) / float(PWM_MAX - PWM_MIN) * span

def _field(value: float, lo: int, hi: int, width: int) -> str:
    return f"{int(max(lo, min(hi, round(value)))):0{width}d}"

# ---- 手册「控制协议」的语法：{G0000?#IDDDPPPPPTTTT!}，全字段补零 ----
def build_frame(parts: Sequence[Tuple[int, int, int]],
                prefix: str = "") -> str:
    """[(id, pwm, time_ms), ...] -> 一帧。ID 3 位、PWM 4 位、TIME 4 位（手册 5.1）。"""
    body = "".join(f"#{_field(i, 0, 254, 3)}P{_field(p, PWM_MIN, PWM_MAX, 4)}"
                   f"T{_field(t, 0, TIME_RANGE[1], 4)}!" for i, p, t in parts)
    return "{" + (prefix if parts else "") + body + "}"

def _arrive_ms(delta: float, speed: float) -> int:
    """这一轴要走 delta 度、速度上限 speed（deg/s）-> 到位时间（ms，夹在策略区间）。"""
    if not math.isfinite(delta) or speed <= 0.0:
        return TIME_MIN_MS
    return int(max(TIME_MIN_MS, min(TIME_MAX_MS, round(abs(delta) / speed * 1000.0))))

def build_bus_frame(cmd: ArmCommand, *, zero: float = PWM_ZERO,
                    span: float = PWM_SPAN, group_prefix: bool = False,
                    ids: Sequence[int] = MOTOR_IDS,
                    prev: Optional[Sequence[float]] = None,
                    speeds: Sequence[float] = JOINT_SPEEDS) -> Optional[str]:
    """ArmCommand -> 一个完整的多轴帧（角度非法就返回 None，绝不发非法串）：
        {#000P0626T0050!#001P1135T0050!#002P1317T0050!#003P1051T0050!}
    T 每轴各算各的（手册 MOD0：TIME 控制速度）：有上一帧角度就按 |Δ|/该轴速度上限，
    没有就退回帧间隔 —— 云台（ID 0）因此按 YAW_RATE 走，不跟着肩肘一起冲。
    """
    angles = (cmd.yaw, cmd.shoulder, cmd.elbow, cmd.wrist)
    if not all(math.isfinite(a) for a in angles) or not math.isfinite(cmd.dt):
        return None
    fallback = int(max(TIME_MIN_MS, min(TIME_MAX_MS, round(float(cmd.dt) * 1000.0))))
    parts = []
    for k, index in enumerate(ids):
        angle = angles[k] if k < len(angles) else angles[-1]
        prev_angle = prev[k] if prev is not None and k < len(prev) else None
        if prev_angle is None or not math.isfinite(prev_angle):
            t_ms = fallback
        else:
            t_ms = _arrive_ms(angle - float(prev_angle),
                              speeds[k] if k < len(speeds) else ARM_RATE)
        parts.append((int(index), angle_to_pwm(angle, zero, span), t_ms))
    return build_frame(parts, GROUP_PREFIX if group_prefix else "")

def build_gimbal_frame(yaw: float, *, zero: float = PWM_ZERO,
                       span: float = PWM_SPAN, motor_id: int = GIMBAL_ID,
                       group_prefix: bool = False,
                       time_ms: Optional[int] = None) -> Optional[str]:
    """云台（底座 ID 0）单轴帧：{#000P1500T0050!}。角度非法返回 None。"""
    if not math.isfinite(yaw):
        return None
    t_ms = TIME_MIN_MS if time_ms is None else int(time_ms)
    return build_frame([(int(motor_id), angle_to_pwm(yaw, zero, span), t_ms)],
                       GROUP_PREFIX if group_prefix else "")

QUERY_KINDS = ("PVER", "PMOD", "PID", "PBD")

def build_query_frame(kind: str = "PVER", motor_id: int = 0,
                      arg: Optional[int] = None) -> Optional[str]:
    """手册 4~8 的查询/配置帧：PVER 读版本、PMOD 读/写模式、PID 读/写 ID、PBD 波特率。
    参数宽度照手册：PMOD/PBD 是 1 位（#000PMOD0!、#000PBD1!），PID 是 3 位（#000PID001!）。
    """
    k = (kind or "").strip().upper()
    if k not in QUERY_KINDS:
        return None
    tail = ""
    if arg is not None:
        tail = _field(arg, 0, 254, 3) if k == "PID" else _field(arg, 0, 9, 1)
    return "{" + f"#{_field(motor_id, 0, 254, 3)}{k}{tail}!" + "}"

def serial_probe(port: str = SERIAL_PORT, baud: int = SERIAL_BAUD,
                 motor_id: int = 0, window: float = 0.3) -> Dict[str, str]:
    """手册 4~8 的开机自检：PVER / PMOD / PID 各问一遍，原样返回回复（--serial-check 用）。"""
    if serial is None:
        return {"pyserial": "没装（pip install pyserial）"}
    out: Dict[str, str] = {}
    try:
        link = serial.Serial(port, baud, timeout=0.02, write_timeout=WRITE_TIMEOUT_S)
    except (SerialException, OSError, ValueError) as exc:
        return {"open": f"{type(exc).__name__}: {exc}"}
    try:
        for kind in ("PVER", "PMOD", "PID"):
            link.write(build_query_frame(kind, motor_id).encode("ascii"))
            link.flush()
            buf, deadline = b"", time.perf_counter() + window
            while time.perf_counter() < deadline:
                chunk = link.read(256)
                if chunk:
                    buf += chunk
                elif buf:
                    break
            out[kind] = buf.decode("ascii", "ignore").strip() or "(no reply)"
    except (SerialException, OSError, ValueError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            link.close()
        except (SerialException, OSError):
            pass
    return out

def build_stop_frame(ids: Sequence[int] = MOTOR_IDS, broadcast: bool = False) -> str:
    """急停：各轴一次 PDST（或广播 #255PDST!）。"""
    if broadcast:
        return "{#255PDST!}"
    return "{" + "".join(f"#{_field(i, 0, 254, 3)}PDST!" for i in ids) + "}"

# ================================================================ 线程化基类
class _ThreadedTransport:
    """串口写线程 + 深度 1 的 latest-wins 队列。生产者永不阻塞。"""
    label = "serial"

    def __init__(self, port: str = SERIAL_PORT, baud: int = SERIAL_BAUD,
                 hz: float = BUS_HZ) -> None:
        self.port, self.baud = port, int(baud)
        self.interval = 1.0 / max(float(hz), 0.1)
        self.enabled = serial is not None
        self._queue: Deque[str] = deque(maxlen=max(1, QUEUE_DEPTH))
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        self._serial = None
        self._state = "off"
        self._last_send = -1e9
        self._next_try = 0.0
        self._last_msg = ""
        self._dropped = 0
        if not self.enabled:
            self._state = "off"
            self._report("没装 pyserial，只打印不发串口（pip install pyserial）")
    # -- 生命周期 -------------------------------------------------------
    def open(self) -> None:
        if not self.enabled:
            return
        self._stop = False
        if self._thread is None:
            self._thread = threading.Thread(target=self._worker, name=f"tx-{self.label}",
                                            daemon=True)
            self._thread.start()

    def close(self, park: bool = True) -> None:
        self._stop = True
        with self._lock:
            self._cv.notify_all()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=0.5)
        if park and self._serial is not None:
            try:
                self._write_blocking(self.park_payload())
            except Exception:                     # noqa: BLE001  退出路径绝不抛
                pass
        self._close_port()
        self._state = "off"
    # -- 状态 -----------------------------------------------------------
    def status(self) -> LinkStatus:
        with self._lock:
            queued = len(self._queue)
        return LinkStatus(self._state, self.port, queued)
    @property
    def state(self) -> str:
        return self._state

    def due(self, now: float) -> bool:
        """这一帧该不该发？（调用方可以先问一句，省掉组装数据的钱）"""
        return now - self._last_send >= self.interval
    # -- 生产者 ---------------------------------------------------------
    def send_text(self, text: str, now: float = 0.0) -> bool:
        """直接入队一条原始帧（云台单轴、查询、急停用），不参与发送频率限流。"""
        if not self.enabled or not text:
            return False
        self.open()
        with self._lock:
            if len(self._queue) >= self._queue.maxlen:
                self._dropped += 1
            self._queue.append(text)
            self._cv.notify()
        return True

    def send(self, cmd: ArmCommand, now: float, force: bool = False) -> bool:
        if not self.enabled:
            return False
        if not force and not self.due(now):
            return False
        payload = self.encode(cmd)
        if payload is None:
            return False
        self._last_send = float(now)
        self.open()
        with self._lock:
            if len(self._queue) >= self._queue.maxlen:
                self._dropped += 1
            self._queue.append(payload)       # 深度 1：旧帧被顶掉（latest-wins）
            self._cv.notify()
        return True
    # -- 子类要实现的 ---------------------------------------------------
    def encode(self, cmd: ArmCommand) -> Optional[str]:      # pragma: no cover
        raise NotImplementedError

    def park_payload(self) -> str:                           # pragma: no cover
        raise NotImplementedError
    # -- 写线程 ---------------------------------------------------------
    def _worker(self) -> None:
        while not self._stop:
            with self._lock:
                while not self._queue and not self._stop:
                    self._cv.wait(0.2)
                if self._stop:
                    return
                payload = self._queue.popleft()
            self._write_blocking(payload)

    def _ensure_open(self) -> bool:
        if self._serial is not None:
            return True
        if serial is None:
            return False
        if time.perf_counter() < self._next_try:
            return False
        try:
            self._serial = serial.Serial(self.port, self.baud, timeout=0.02,
                                         write_timeout=WRITE_TIMEOUT_S)
        except (SerialException, OSError, ValueError) as exc:
            self._serial = None
            self._next_try = time.perf_counter() + RECONNECT_SECONDS
            self._state = "fail"
            self._report(f"打不开 {self.port}: {exc}，{RECONNECT_SECONDS:.0f} 秒后重试")
            return False
        self._state = "ok"
        self._next_try = 0.0
        self._report(f"已打开 {self.port} @ {self.baud}")
        self._probe()
        return True

    def _write_blocking(self, text: str) -> bool:
        if not self._ensure_open():
            return False
        try:
            # 一次写完整个帧，禁止分片
            self._serial.write(text.encode("ascii"))
            self._serial.flush()
            return True
        except (SerialException, OSError, ValueError) as exc:
            self._fail(f"写 {self.port} 失败: {exc}")
            return False

    def _fail(self, message: str) -> None:
        self._close_port()
        self._next_try = time.perf_counter() + RECONNECT_SECONDS
        self._state = "lost"
        self._report(message + f"，{RECONNECT_SECONDS:.0f} 秒后重连")

    def _close_port(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            except (SerialException, OSError):
                pass
            self._serial = None

    def _report(self, message: str) -> None:
        if message != self._last_msg:
            self._last_msg = message
            print(f"[{self.label}] {message}")

    def _probe(self) -> None:
        return

    def _read_reply(self, window: float = 0.25) -> str:
        if self._serial is None:
            return ""
        buf = b""
        deadline = time.perf_counter() + window
        try:
            while time.perf_counter() < deadline:
                chunk = self._serial.read(256)
                if chunk:
                    buf += chunk
                elif buf:
                    break
        except (SerialException, OSError, ValueError):
            return ""
        return buf.decode("ascii", "ignore")

class SerialJsonSender(_ThreadedTransport):
    """JSON 一行 @10Hz（调试/兼容）：4 个角度 + 外壳 feed() 递进来的 dist/aim/mode。"""
    label = "json"

    def __init__(self, port: str = SERIAL_PORT, baud: int = SERIAL_BAUD,
                 hz: float = JSON_HZ, keys: Sequence[str] = JSON_KEYS,
                 echo: bool = True) -> None:
        super().__init__(port, baud, hz)
        self.keys = tuple(keys)
        self.echo = bool(echo)
        self._extra: Dict[str, Optional[float]] = {k: None for k in self.keys}

    def feed(self, values: Dict[str, Optional[float]]) -> None:
        """外壳把 state 的 payload 递进来（Yaw 等 4 个角度以 cmd 为准）。"""
        for key in self.keys:
            if key in values:
                self._extra[key] = values[key]

    def encode(self, cmd: ArmCommand) -> Optional[str]:
        values = {"yaw": cmd.yaw, "shoulder": cmd.shoulder,
                  "elbow": cmd.elbow, "wrist": cmd.wrist}
        for key in self.keys:
            if key not in values:
                values[key] = self._extra.get(key)
        if any(values.get(key) is None for key in self.keys):
            return None                       # 有字段缺就整帧不发（不发半截数据）
        payload = {key: round(float(values[key]), 1) for key in self.keys}
        line = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
        if self.echo:
            print(line, flush=True)
        return line + "\n"

    def park_payload(self) -> str:
        return ""

class BusStepperSender(_ThreadedTransport):
    """众灵总线 @20Hz：{#000P0626T0050!...}（MOD0：PWM=角度、TIME=到位时间）。
    TIME 每轴各算各的（见 build_bus_frame）：云台走 YAW_RATE、肩肘走 ARM_RATE、
    腕走 WRIST_RATE —— 这就是手册里"TIME 控制速度"的用法。
    """
    label = "zl"

    def __init__(self, port: str = SERIAL_PORT, baud: int = SERIAL_BAUD,
                 hz: float = BUS_HZ, span: float = PWM_SPAN, zero: float = PWM_ZERO,
                 group_prefix: bool = False, ids: Sequence[int] = MOTOR_IDS,
                 probe: bool = True) -> None:
        super().__init__(port, baud, hz)
        self.span, self.zero = float(span), float(zero)
        self.group_prefix = bool(group_prefix)
        self.ids = tuple(ids)
        self.probe = bool(probe)
        self._mod_ok: Optional[bool] = None
        self._prev: Optional[Sequence[float]] = None

    def encode(self, cmd: ArmCommand) -> Optional[str]:
        frame = build_bus_frame(cmd, zero=self.zero, span=self.span,
                                group_prefix=self.group_prefix, ids=self.ids,
                                prev=self._prev)
        if frame is not None:
            self._prev = (cmd.yaw, cmd.shoulder, cmd.elbow, cmd.wrist)
        return frame

    def send_gimbal(self, yaw: float, now: float) -> bool:
        """云台（底座）单轴帧：{#000P1500T0050!}，按 YAW_RATE 算到位时间。"""
        prev = None if self._prev is None else self._prev[0]
        t_ms = TIME_MIN_MS if prev is None else _arrive_ms(yaw - prev, YAW_RATE)
        frame = build_gimbal_frame(yaw, zero=self.zero, span=self.span,
                                   motor_id=self.ids[0], group_prefix=self.group_prefix,
                                   time_ms=t_ms)
        return False if frame is None else self.send_text(frame, now)

    def park_payload(self) -> str:
        return build_stop_frame(self.ids)

    def _probe(self) -> None:
        """开机自检（手册 4~8）：PVER 读版本、PMOD 确认 MOD0（不是就发 PMOD0）。"""
        if not self.probe or self._serial is None:
            return
        try:
            self._serial.write(build_query_frame("PVER", self.ids[0]).encode("ascii"))
            self._report(f"PVER {self._read_reply(0.25).strip() or '(no reply)'}")
            self._serial.write(build_query_frame("PMOD", self.ids[0]).encode("ascii"))
            mode = self._read_reply(0.25).strip()
            if mode and not mode.endswith("0"):
                self._serial.write(
                    build_query_frame("PMOD", self.ids[0], 0).encode("ascii"))
                self._mod_ok = False
                self._report(f"模式不是 MOD0（{mode}），已发 PMOD0")
            else:
                self._mod_ok = True
        except (SerialException, OSError, ValueError) as exc:
            self._report(f"开机自检没通过: {exc}（继续发帧）")

def make_sender(protocol: str = "json", **kwargs) -> _ThreadedTransport:
    """--protocol json|zl -> 对应的 Transport 实例（控制层无感）。
    两个 Sender 的形参表不一样（json 认 keys/echo，zl 认 span/zero/group_prefix），
    外壳为了简单是把整套 CLI 参数一起传进来的，所以这里按目标类的形参表过滤，
    属于另一个协议的参数直接丢掉，不会 TypeError。
    """
    kind = (protocol or "json").strip().lower()
    cls = (BusStepperSender if kind in ("zl", "bus", "bus-stepper", "step")
           else SerialJsonSender)
    wanted = set(inspect.signature(cls.__init__).parameters)
    return cls(**{k: v for k, v in kwargs.items() if k in wanted})
