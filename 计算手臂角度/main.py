# -*- coding: utf-8 -*-
"""1 号摄像头 + MediaPipe：双肩 + 右手手臂 + 手（拇指/食指指尖连手腕）+ 2D 夹角。

腕部夹角 = 小臂（肘→腕）与 腕→食指尖 的夹角。
拇指尖—手腕—食指尖的夹角单独显示（范围 0~90，超过 90 一律显示 90）。
夹角直接用画面上那几条线（经过卡尔曼平滑后的点）计算，数值和看到的线完全一致。

四个角度按《智能传输带》手册第 2 课「四、控制协议」的众灵总线格式从 COM18 发出
（默认 115200），同时 print 到控制台。每帧四条指令叠加、整条用 {} 包裹：
{#000P1500T0100!#001P1200T0100!#002P2000T0100!#003P0800T0100!}
按 Q / Esc 退出。
"""

import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# pyserial 可选：没装就只在控制台打印指令，视频照常运行
try:
    import serial
    from serial import SerialException
except ImportError:  # pragma: no cover - 只在没装 pyserial 时走到
    serial = None
    SerialException = OSError

MODELS = Path(__file__).resolve().parent / "models"
POSE_MODEL = MODELS / "pose_landmarker_lite.task"
HAND_MODEL = MODELS / "hand_landmarker.task"

MIRROR = False       # False = 摄像头原样；True = 自拍镜像（左右反）
WINDOW_WIDTH = 1280  # 窗口显示宽度（画面按真实分辨率等比放大）
# 左右手标签跟着镜像走：MIRROR=False 时右手是 "Right"；改成 True 要换成 "Left"
HAND_SIDE = "Right"

# 姿态：左肩 11、右肩 12、右肘 14
LEFT_SHOULDER, RIGHT_SHOULDER, RIGHT_ELBOW = 11, 12, 14

# 手：只用 腕 0 作为接点；拇指指尖 4、食指指尖 8 各画一条线到腕，指节不画。
WRIST, THUMB_TIP, INDEX_TIP = 0, 4, 8

VISIBILITY = 0.5
ARM_COLOR = (0, 255, 0)
HAND_COLOR = (255, 255, 0)
JOINT_COLOR = (0, 0, 255)
ARC_COLOR = (0, 220, 220)
PINCH_COLOR = (255, 128, 255)

# ---- 卡尔曼：q 越大跟得越快越抖，r 越大越平滑越慢 ----
# 实测（合成噪声 2px）：r=1500 时由平滑点直接算出的角度抖动 0.09°，约 0.6 秒到位
KALMAN_Q_PIXEL = 400.0
KALMAN_R_PIXEL = 1500.0

# 点丢了之后，角度最多保持这么久（不让数字闪烁）
HOLD_SECONDS = 0.25

# 角度弧半径与数字偏移
ARC_RADIUS = 34
LABEL_GAP = 26
PINCH_RADIUS = 16      # 拇指-食指夹角用更小的弧，避免和腕部的弧叠在一起
PINCH_GAP = 20
PINCH_LIMIT = 60.0     # 拇指-食指夹角上限：超过就按 90 显示

# ---- 串口：按《智能传输带》手册第 2 课「四、控制协议」发众灵总线 ASCII 指令 ----
# 帧格式： # + ID(3 位) + P + PWM(4 位) + T + 时间(4 位) + !    例：#000P1500T1000!
# PWM 范围 500~2500，T 范围 0~9999 ms（单位 ms），不足 4 位补 0。
# 多条指令叠加时，整条指令前后要加 {}。
SERIAL_PORT = "COM18"
SERIAL_BAUD = 115200   # 手册 8、#000PBD1! 默认值就是 115200
SERIAL_SEND_HZ = 10.0  # 每秒最多发 10 帧（0.1 秒一帧）
MOVE_TIME_MS = 100     # T 参数：这一帧用 100 ms 走到目标位置
SERIAL_LINE_END = ""   # 协议以 ! / } 结尾，不再补换行

# 四个角度对应的电机 ID（手册：ID 0~254，必须 3 位）。
# 注意：电机上电默认 ID 都是 0，用前要先用 #000PID001! 之类逐个改成不同 ID，
# 否则串起来以后所有电机会一起动（手册第 2 课「五、注意事项」）。
MOTOR_IDS = {"shoulder": 0, "elbow": 1, "wrist": 2, "pinch": 3}
ANGLE_KEYS = ("shoulder", "elbow", "wrist", "pinch")  # 输出顺序就是帧里指令的顺序

# 角度 → PWM：手册里 PWM 500~2500 对应舵机行程，这里按 0~180° 线性映射。
PWM_MIN, PWM_MAX = 500, 2500
# 每个角度各自的量程（测量值 → 满行程）：夹爪只测得到 0~PINCH_LIMIT，单独拉伸
ANGLE_RANGES = {
    "shoulder": (0.0, 180.0),
    "elbow": (0.0, 180.0),
    "wrist": (0.0, 180.0),
    "pinch": (0.0, PINCH_LIMIT),
}
# 某个关节装上以后方向反了（人抬手电机却往下转），把对应项改成 True 即可镜像
MOTOR_INVERT = {"shoulder": False, "elbow": False, "wrist": False, "pinch": False}
# 叠加外壳：手册示例写的是 "{G0000#000P...}"，标准总线没有 G0000，
# 真机需要时可把 STACK_HEAD 改回 "{G0000"
STACK_HEAD, STACK_TAIL = "{", "}"
STOP_ON_EXIT = True    # 退出时给每个电机发 #000PDST!（停在当前位置）


def angle_to_pwm(key, angle):
    """测量角度 → PWM(500~2500)：按该角度自己的量程线性拉伸，超范围就夹紧。"""
    low, high = ANGLE_RANGES.get(key, (0.0, 180.0))
    if high - low < 1e-9:
        return PWM_MIN
    value = float(angle)
    if MOTOR_INVERT.get(key, False):
        value = low + high - value
    ratio = (value - low) / (high - low)
    ratio = min(1.0, max(0.0, ratio))
    return int(round(PWM_MIN + ratio * (PWM_MAX - PWM_MIN)))


def motor_move(motor_id, pwm, time_ms=MOVE_TIME_MS):
    """位置指令：#000P1500T1000!（ID 3 位、PWM 4 位、时间 4 位，不足补 0）。"""
    return "#%03dP%04dT%04d!" % (motor_id, pwm, time_ms)


def motor_stop(motor_id):
    """#000PDST!：让电机停在当前位置（手册第 2 条指令）。"""
    return "#%03dPDST!" % motor_id


def stack_frames(*frames):
    """多条指令叠加成一帧：{#000P1500T0100!#001P2500T0100!}"""
    return STACK_HEAD + "".join(frames) + STACK_TAIL


def model_path(path):
    """MediaPipe 只认 ASCII 路径，项目放在中文目录里要先把模型复制到临时目录。"""
    if str(path).isascii():
        return str(path)
    dst = Path(tempfile.gettempdir()) / path.name
    if not dst.is_file() or dst.stat().st_size != path.stat().st_size:
        shutil.copyfile(path, dst)
    return str(dst)


def to_points(landmarks, w, h):
    return [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]


def angle_at(vertex, p1, p2):
    """以 vertex 为顶点的夹角（度）；退化时返回 None。"""
    v1 = [p1[i] - vertex[i] for i in range(len(vertex))]
    v2 = [p2[i] - vertex[i] for i in range(len(vertex))]
    n1 = math.sqrt(sum(c * c for c in v1))
    n2 = math.sqrt(sum(c * c for c in v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    cosine = sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


class Kalman1D:
    """一维匀速模型卡尔曼滤波，状态 = 位置 + 速度。"""

    def __init__(self, q, r):
        self.q = q
        self.r = r
        self._pos = None
        self._vel = 0.0
        self._pp = 0.0   # 位置方差
        self._pv = 0.0   # 位置-速度协方差
        self._vv = 0.0   # 速度方差

    def update(self, z, dt):
        dt = min(max(dt, 1e-3), 0.2)
        if self._pos is None:
            self._pos = z
            self._pp = self.r
            self._vv = self.q * dt
            return z

        # 预测
        pos = self._pos + self._vel * dt
        pp = self._pp + 2 * dt * self._pv + dt * dt * self._vv + self.q * dt ** 3 / 3
        pv = self._pv + dt * self._vv + self.q * dt ** 2 / 2
        vv = self._vv + self.q * dt

        # 更新
        gain = pp / (pp + self.r)
        residual = z - pos
        self._pos = pos + gain * residual
        self._vel += (pv / (pp + self.r)) * residual
        self._pp = (1 - gain) * pp
        self._pv = (1 - gain) * pv
        self._vv = vv - gain * pv
        return self._pos


class LandmarkSmoother:
    """对一组点的每个坐标各跑一个卡尔曼，按 key 分开保存状态。"""

    def __init__(self, q, r, dims=2, integer=False):
        self._q = q
        self._r = r
        self._dims = dims
        self._integer = integer
        self._filters = {}
        self._stamp = {}

    def apply(self, key, points, now):
        dt = now - self._stamp.get(key, now - 1 / 30)
        self._stamp[key] = now
        smoothed = []
        for index, point in enumerate(points):
            coords = []
            for axis in range(min(self._dims, len(point))):
                filt = self._filters.get((key, index, axis))
                if filt is None:
                    filt = self._filters[(key, index, axis)] = Kalman1D(self._q, self._r)
                coords.append(filt.update(point[axis], dt))
            smoothed.append(
                tuple(int(round(v)) if self._integer else v for v in coords)
            )
        return smoothed


class HoldValue:
    """数值短暂保持：这一帧算不出来（点丢了）时沿用上一次的值，超时才消失。"""

    def __init__(self, hold=HOLD_SECONDS):
        self._value = None
        self._stamp = 0.0
        self._hold = hold

    def update(self, value, now):
        if value is not None:
            self._value = value
            self._stamp = now
            return value
        if self._value is not None and now - self._stamp <= self._hold:
            return self._value
        self._value = None
        return None

    @property
    def value(self):
        """当前仍然有效的值（超过保持时间就 None），供串口发送读取。"""
        if self._value is not None and time.perf_counter() - self._stamp <= self._hold:
            return self._value
        return None


class PointHold:
    """点集短暂保持：手模型这一帧没认出来时沿用上一帧的点。"""

    def __init__(self, hold=HOLD_SECONDS):
        self._points = None
        self._stamp = 0.0
        self._hold = hold

    def update(self, points, now):
        if points is not None:
            self._points = points
            self._stamp = now
            return points
        if self._points is not None and now - self._stamp <= self._hold:
            return self._points
        self._points = None
        return None


class SceneState:
    def __init__(self):
        self.pose_points = LandmarkSmoother(KALMAN_Q_PIXEL, KALMAN_R_PIXEL, dims=2, integer=True)
        self.hand_points = LandmarkSmoother(KALMAN_Q_PIXEL, KALMAN_R_PIXEL, dims=2, integer=True)
        self.hand = PointHold()
        self.shoulder_angle = HoldValue()
        self.elbow_angle = HoldValue()
        self.wrist_angle = HoldValue()
        self.pinch_angle = HoldValue()


class SerialBusSender:
    """把四个角度换算成众灵总线指令，一帧四条从串口发出，同时 print 到控制台。

    - 每帧用 {} 包裹四条指令叠加，一次把肩/肘/腕/夹爪一起更新（手册多指令叠加）
    - 每秒最多发 SERIAL_SEND_HZ 帧，角度按各自量程换算成 PWM(500~2500)
    - 四个角度缺任意一个（肩/手没识别到）就跳过这一帧，不发半截数据
    - 串口打开失败或写失败会打印提示，之后每 2 秒自动重试（插拔 USB 也能恢复）
    """

    def __init__(self, port=SERIAL_PORT, baud=SERIAL_BAUD, hz=SERIAL_SEND_HZ,
                 motors=MOTOR_IDS, keys=ANGLE_KEYS, time_ms=MOVE_TIME_MS):
        self.port = port
        self.baud = baud
        self.interval = 1.0 / max(hz, 0.1)
        self.motors = motors
        self.keys = keys
        self.time_ms = time_ms
        self.enabled = serial is not None
        self._serial = None
        self._last_send = 0.0
        self._next_try = 0.0
        self._last_error = ""
        if not self.enabled:
            print("[串口] 没装 pyserial，只打印指令不发串口（pip install pyserial）")
        else:
            self._open()

    def _open(self):
        try:
            self._serial = serial.Serial(self.port, self.baud, timeout=0, write_timeout=0.2)
        except (SerialException, OSError, ValueError) as exc:
            self._serial = None
            self._next_try = time.perf_counter() + 2.0
            self._report(f"打不开 {self.port}: {exc}，2 秒后重试")
            return
        self._next_try = 0.0
        self._report(f"已打开 {self.port} @ {self.baud}")

    def _close(self):
        if self._serial is not None:
            try:
                self._serial.close()
            except (SerialException, OSError):
                pass
            self._serial = None

    def _report(self, message):
        """同一条提示不重复刷屏。"""
        if message != self._last_error:
            self._last_error = message
            print(f"[串口] {message}")

    def build_frame(self, **values):
        """四个角度 → 一帧总线指令；有角度缺失时返回 None。"""
        if any(values.get(key) is None for key in self.keys):
            return None
        return stack_frames(*(
            motor_move(self.motors[key], angle_to_pwm(key, values[key]), self.time_ms)
            for key in self.keys
        ))

    def send(self, now, **values):
        if now - self._last_send < self.interval:
            return
        frame = self.build_frame(**values)
        if frame is None:
            return
        self._last_send = now
        print(frame, flush=True)
        self._write(frame + SERIAL_LINE_END)

    def _write(self, text):
        if not self.enabled:
            return
        if self._serial is None:
            if time.perf_counter() >= self._next_try:
                self._open()
            return
        try:
            self._serial.write(text.encode("ascii"))
            self._serial.flush()
        except (SerialException, OSError, ValueError) as exc:
            self._close()
            self._next_try = time.perf_counter() + 2.0
            self._report(f"写 {self.port} 失败: {exc}，2 秒后重试")

    def close(self):
        if STOP_ON_EXIT and self._serial is not None:
            try:
                frame = stack_frames(*(motor_stop(mid) for mid in self.motors.values()))
                self._serial.write((frame + SERIAL_LINE_END).encode("ascii"))
                self._serial.flush()
            except (SerialException, OSError, ValueError):
                pass
        self._close()


def pick_hand(hand_points, handedness, elbow):
    """取和右手手臂在同一侧的那只手：先按左右手标签，标签对不上就取离右肘最近的。"""
    for i, categories in enumerate(handedness):
        if categories and categories[0].category_name == HAND_SIDE:
            return i
    if elbow and hand_points:
        return min(range(len(hand_points)), key=lambda i: math.dist(hand_points[i][0], elbow))
    return None


def put_label(frame, text, center, color=(0, 255, 255)):
    """在 center 附近画一个带底色的小标签，超出画面会自动夹回来。"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.55, 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    h, w = frame.shape[:2]
    x = max(2, min(w - tw - 8, center[0] - tw // 2))
    y = max(th + 6, min(h - baseline - 4, center[1]))
    cv2.rectangle(frame, (x - 5, y - th - 5), (x + tw + 5, y + baseline + 1), (20, 20, 20), -1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_angle(frame, vertex, p1, p2, value, radius=ARC_RADIUS, gap=LABEL_GAP,
               color=ARC_COLOR, limit=None, center=None):
    """在顶点画角度弧 + 数字。

    ``limit`` 用于封顶显示：弧只扫到 limit 度、数字也按 limit 显示，
    弧和数字始终对得上（超过上限时弧会"停在"上限处）。
    ``center`` 可以指定数字位置（默认放在弧的中间方向外侧）。
    """
    if value is None or not vertex or not p1 or not p2:
        return

    v1 = (p1[0] - vertex[0], p1[1] - vertex[1])
    v2 = (p2[0] - vertex[0], p2[1] - vertex[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return

    a1 = math.degrees(math.atan2(v1[1], v1[0]))
    a2 = math.degrees(math.atan2(v2[1], v2[0]))
    delta = (a2 - a1 + 180.0) % 360.0 - 180.0
    if delta < 0:  # 统一成顺时针扫，方便画弧
        a1, a2, delta = a2, a1, -delta
    sweep = abs(delta) if limit is None else min(abs(delta), limit)

    cv2.ellipse(frame, vertex, (radius, radius), 0, a1, a1 + sweep, color, 1, cv2.LINE_AA)

    if center is None:
        mid = math.radians(a1 + sweep / 2.0)
        center = (
            int(vertex[0] + math.cos(mid) * (radius + gap)),
            int(vertex[1] + math.sin(mid) * (radius + gap)),
        )
    put_label(frame, f"{value:.0f}", center, color=color)


def draw(frame, pose_landmarks, hand_landmarks, handedness, state, now):
    h, w = frame.shape[:2]
    pts = to_points(pose_landmarks, w, h) if pose_landmarks else None

    if pts:
        pts = state.pose_points.apply("pose", pts, now)

    def visible(index):
        return pts is not None and pose_landmarks[index].visibility > VISIBILITY

    left_shoulder = pts[LEFT_SHOULDER] if visible(LEFT_SHOULDER) else None
    right_shoulder = pts[RIGHT_SHOULDER] if visible(RIGHT_SHOULDER) else None
    elbow = pts[RIGHT_ELBOW] if visible(RIGHT_ELBOW) else None

    # 手：当前帧认不出来就沿用上一帧的点，再过卡尔曼
    hand_points = [to_points(hand, w, h) for hand in hand_landmarks]
    index = pick_hand(hand_points, handedness, elbow)
    fresh = hand_points[index] if index is not None else None
    if fresh is not None:
        fresh = state.hand_points.apply("hand", fresh, now)
    hand = state.hand.update(fresh, now)
    wrist = hand[WRIST] if hand else None

    # 线：左肩 → 右肩 → 右肘 → 手腕，再分叉到拇指尖 / 食指尖
    if left_shoulder and right_shoulder:
        cv2.line(frame, left_shoulder, right_shoulder, ARM_COLOR, 2, cv2.LINE_AA)
    if right_shoulder and elbow:
        cv2.line(frame, right_shoulder, elbow, ARM_COLOR, 2, cv2.LINE_AA)
    if elbow and wrist:
        cv2.line(frame, elbow, wrist, ARM_COLOR, 2, cv2.LINE_AA)
    if hand:
        cv2.line(frame, hand[THUMB_TIP], wrist, HAND_COLOR, 2, cv2.LINE_AA)
        cv2.line(frame, hand[INDEX_TIP], wrist, HAND_COLOR, 2, cv2.LINE_AA)

    # 点
    for p in (left_shoulder, right_shoulder, elbow):
        if p:
            cv2.circle(frame, p, 4, JOINT_COLOR, -1, cv2.LINE_AA)
    if hand:
        for p in (wrist, hand[THUMB_TIP], hand[INDEX_TIP]):
            cv2.circle(frame, p, 3, JOINT_COLOR, -1, cv2.LINE_AA)

    # 夹角：直接由上面的点算，和画出来的线严格一致
    shoulder_value = state.shoulder_angle.update(
        angle_at(right_shoulder, left_shoulder, elbow)
        if (left_shoulder and right_shoulder and elbow) else None,
        now,
    )
    elbow_value = state.elbow_angle.update(
        angle_at(elbow, right_shoulder, wrist)
        if (right_shoulder and elbow and wrist) else None,
        now,
    )
    # 腕部夹角：小臂（肘→腕）与 腕→食指尖 的夹角
    wrist_value = state.wrist_angle.update(
        angle_at(wrist, elbow, hand[INDEX_TIP]) if (wrist and elbow and hand) else None,
        now,
    )

    # 拇指尖—手腕—食指尖：0~90，超过 90 按 90 显示
    pinch_raw = (
        angle_at(wrist, hand[THUMB_TIP], hand[INDEX_TIP]) if hand else None
    )
    pinch_value = None if pinch_raw is None else min(PINCH_LIMIT, max(0.0, pinch_raw))
    pinch_value = state.pinch_angle.update(pinch_value, now)

    draw_angle(frame, right_shoulder, left_shoulder, elbow, shoulder_value)
    draw_angle(frame, elbow, right_shoulder, wrist, elbow_value)
    draw_angle(frame, wrist, elbow, hand[INDEX_TIP] if hand else None, wrist_value)
    if hand:
        # 数字放在两个指尖中间，避免和腕部那几个角挤在一起
        tip_cx = (hand[THUMB_TIP][0] + hand[INDEX_TIP][0]) / 2.0
        tip_cy = (hand[THUMB_TIP][1] + hand[INDEX_TIP][1]) / 2.0
        dx, dy = tip_cx - wrist[0], tip_cy - wrist[1]
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            tip_cx += dx / norm * 12.0
            tip_cy += dy / norm * 12.0
        draw_angle(
            frame,
            wrist,
            hand[THUMB_TIP],
            hand[INDEX_TIP],
            pinch_value,
            radius=PINCH_RADIUS,
            gap=PINCH_GAP,
            color=PINCH_COLOR,
            limit=PINCH_LIMIT,
            center=(int(tip_cx), int(tip_cy)),
        )


def main():
    for path in (POSE_MODEL, HAND_MODEL):
        if not path.is_file():
            raise SystemExit(f"缺少模型文件: {path}")

    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path(POSE_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
    )
    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path(HAND_MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
    )

    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("打不开 1 号摄像头")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ok, probe = cap.read()
    if not ok:
        cap.release()
        raise SystemExit("读不到画面")

    h, w = probe.shape[:2]
    scale = max(1, round(WINDOW_WIDTH / w))
    # KEEPRATIO：手动拖窗口时保持宽高比，画面不会被拉伸，看到的夹角才不会失真
    cv2.namedWindow("pose", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow("pose", w * scale, h * scale)

    state = SceneState()
    # 串口号可以用命令行临时覆盖：python pose_hand_angles.py COM30
    port = sys.argv[1] if len(sys.argv) > 1 else SERIAL_PORT
    sender = SerialBusSender(port=port)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if MIRROR:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(time.perf_counter() * 1000)

            pose_result = pose.detect_for_video(image, ts)
            hand_result = hands.detect_for_video(image, ts)

            now = time.perf_counter()
            draw(
                frame,
                pose_result.pose_landmarks[0] if pose_result.pose_landmarks else None,
                hand_result.hand_landmarks or [],
                hand_result.handedness or [],
                state,
                now,
            )
            sender.send(
                now,
                shoulder=state.shoulder_angle.value,
                elbow=state.elbow_angle.value,
                wrist=state.wrist_angle.value,
                pinch=state.pinch_angle.value,
            )

            cv2.imshow("pose", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        pose.close()
        hands.close()
        sender.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()