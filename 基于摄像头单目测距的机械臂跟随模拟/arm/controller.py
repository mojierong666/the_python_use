# -*- coding: utf-8 -*-
"""arm.controller —— 估计层 + 规划层 + 模式机：喂观测，出角度。

数据流（需求 3.1）：像素平滑 -> 距离（5 点中值只供定位）-> 眼在手 3D 定位 ->
掌心 (r,h) 平滑/去跳变 -> 平视可行域 -> 站位半径 -> 逆解 -> 腕前馈 -> 四关节 S 型限幅。
三个闭环互相独立（第 1.2 节，最容易做错的地方）：A 指向锁定（底座 yaw，判据只有"丢手"）；
B 平视（肩 + 肘 + 腕前馈，只看高度）；C 控距 40cm（肩 + 肘，只看远近，超范围仍锁定）。
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, Optional

import numpy as np

from .config import (ACQUIRE_SECONDS, AIM_ENABLE, AIM_LIMIT, ARM_ACCEL, ARM_JERK,
                     ARM_RATE, CAM_OFFSET, CEILING_PAD, E_MAX, E_MIN, ENGAGE_DELAY,
                     FRAME_MARGIN, H_DEADBAND, H_FOLLOW_BOOST, H_FOLLOW_BOOST_ERR,
                     H_FOLLOW_RATE, H_RANGE, HOLD_SECONDS, HOME_HOLD, HOME_RELEASE,
                     JOINT_DEADBAND, JOINT_LEAK, LAT_BETA, LAT_CUTOFF_HZ, LAT_GATE,
                     LOST_RETURN_SECONDS, MIN_CAM_H, MODE_HOME, MODE_JSON,
                     MODE_LEVEL, MODE_LOCK, MODE_NO_HAND, PALM_BETA,
                     PALM_CUTOFF_HZ, PALM_DCUTOFF_HZ, PALM_DEADBAND, PALM_GATE,
                     PALM_HOLD_FRAMES, PALM_RATE, PALM_TRAIL, PARK_DELAY,
                     PARK_KEEPS_YAW, PIXEL_BETA, PIXEL_CUTOFF_HZ, PIXEL_DCUTOFF_HZ,
                     PIXEL_GATE, PIXEL_MAX_STEP, PIXEL_MEDIAN, QUIET_EXIT_H,
                     QUIET_EXIT_PX, QUIET_PX, QUIET_PX_Y, QUIET_TIME, R_RANGE,
                     REF_MIN_PX, REJECT_GIVEUP, S_MAX, S_MIN, SERVO_TAU,
                     SKEL_BETA, SKEL_CUTOFF_HZ, SKEL_DCUTOFF_HZ, SPAN_INSET,
                     SPREAD_MAX, STANDOFF, START_ELBOW, START_SHOULDER, START_WRIST,
                     START_YAW, STATION_BOOST, STATION_BOOST_ERR, STATION_DEADBAND,
                     STATION_MAX_STEP, STATION_RATE, W_CENTER,
                     W_MAX, W_MIN,
                     WRIST_ACCEL, WRIST_JERK, WRIST_RATE, YAW_ACCEL, YAW_DEADBAND,
                     YAW_GAIN, YAW_JERK, YAW_RATE, Z_BETA, Z_CUTOFF_HZ,
                     Z_DCUTOFF_HZ, Z_GATE, Z_HOLD_FRAMES, Z_MEDIAN,
                     Z_MEDIAN_DISPLAY, Z_RANGE, Z_RATE, GIMBAL_CENTER,
                     GIMBAL_LEFT, GIMBAL_PX_BAND, GIMBAL_RIGHT)
from .filters import MedianFilter, RobustChannel, Vector1Euro
from .kinematics import ArmPose, fk, ik, level_span, level_top
from .servo import Servo
from .util import XY, clamp, deg180, finite, wrap360

class Sighting:
    """这一帧量到的东西（原始像素 + 原始距离，未平滑）。
    u,v 目标点（9 号 = 中指掌根）像素；z 相机到手掌的距离（米，来自 palm_distance）；
    px 参考段像素长度；spread 四条掌骨的距离离散度；held 读数被冻结了吗。
    """
    __slots__ = ("u", "v", "z", "px", "spread", "held")

    def __init__(self, u: float, v: float, z: float, px: float = 0.0,
                 spread: float = 0.0, held: bool = False) -> None:
        self.u, self.v, self.z = float(u), float(v), float(z)
        self.px, self.spread, self.held = float(px), float(spread), bool(held)

    def __repr__(self) -> str:
        return (f"Sighting(u={self.u:.1f}, v={self.v:.1f}, z={self.z:.4f},"
                f" px={self.px:.1f}, spread={self.spread:.3f})")

    def valid(self, width: int, height: int) -> bool:
        """FR-02 第 3 条的"观测有效性"里不依赖机械臂位姿的那几条。"""
        if not finite(self.u, self.v, self.z):
            return False
        if not (Z_RANGE[0] <= self.z <= Z_RANGE[1]):
            return False
        if self.spread > SPREAD_MAX:
            return False
        if self.px > 0.0 and self.px < REF_MIN_PX:
            return False
        if width > 0 and height > 0:
            if not (FRAME_MARGIN * width <= self.u <= (1.0 - FRAME_MARGIN) * width):
                return False
            if not (FRAME_MARGIN * height <= self.v <= (1.0 - FRAME_MARGIN) * height):
                return False
        return True

class State:
    """一帧的完整状态：只读，交给显示层和串口。"""
    __slots__ = ("pose", "yaw", "yaw_raw", "yaw_actual", "shoulder", "elbow",
                 "wrist", "palm", "lateral", "palm_yaw", "dist", "z_loc", "standoff",
                 "standoff_target", "holds_distance", "level_ok", "station",
                 "gimbal", "gated", "rejected", "aim", "mode", "off_px", "trail",
                 "fresh", "stale", "moving", "hand", "px", "spread", "palm_h",
                 "cam_h", "quiet")

    def __init__(self, **kw) -> None:
        for name in self.__slots__:
            setattr(self, name, kw.get(name))

class PalmLoop:
    """三段闭环的全部状态。喂观测，出角度。"""

    def __init__(self, start_yaw: float = START_YAW,
                 standoff: float = STANDOFF) -> None:
        self.standoff = float(standoff)
        # ---- 执行层：四个关节（S 型限幅）----
        # 底座是 0~360 的环形量：wrap=True 走最短弧，也绝不会漂出 +360°
        # 底座不需要死区/泄漏：YAW_DEADBAND 已经把 1° 以内的偏差挡在外面了。
        # 这里若再叠一个 1° 死区，每帧 0.35 的步长就被吃掉，yaw 会一动不动（踩过）。
        self.yaw = Servo(0.0, 360.0, YAW_RATE, start_yaw, accel=YAW_ACCEL,
                         jerk=YAW_JERK, wrap=True, tau=SERVO_TAU,
                         deadband=0.0, leak=1.0)
        self.shoulder = Servo(S_MIN, S_MAX, ARM_RATE, START_SHOULDER,
                              accel=ARM_ACCEL, jerk=ARM_JERK, tau=SERVO_TAU,
                              deadband=JOINT_DEADBAND, leak=JOINT_LEAK)
        self.elbow = Servo(E_MIN, E_MAX, ARM_RATE, START_ELBOW, accel=ARM_ACCEL,
                           jerk=ARM_JERK, tau=SERVO_TAU,
                           deadband=JOINT_DEADBAND, leak=JOINT_LEAK)
        self.wrist = Servo(W_MIN, W_MAX, WRIST_RATE, START_WRIST, accel=WRIST_ACCEL,
                           jerk=WRIST_JERK, tau=SERVO_TAU,
                           deadband=JOINT_DEADBAND, leak=JOINT_LEAK)
        # ---- 层 1：像素 (u,v) ----
        self._pu = RobustChannel(PIXEL_CUTOFF_HZ, PIXEL_BETA, median=PIXEL_MEDIAN,
                                 gate=PIXEL_GATE, accept_frames=3,
                                 max_step=PIXEL_MAX_STEP,
                                 d_cutoff_hz=PIXEL_DCUTOFF_HZ)
        self._pv = RobustChannel(PIXEL_CUTOFF_HZ, PIXEL_BETA, median=PIXEL_MEDIAN,
                                 gate=PIXEL_GATE, accept_frames=3,
                                 max_step=PIXEL_MAX_STEP,
                                 d_cutoff_hz=PIXEL_DCUTOFF_HZ)
        # ---- 层 2：距离 z（中值只供定位；显示走稳健通道）----
        self._z_loc = MedianFilter(Z_MEDIAN)
        self._z_disp = RobustChannel(Z_CUTOFF_HZ, Z_BETA, median=Z_MEDIAN_DISPLAY,
                                     gate=Z_GATE, accept_frames=Z_HOLD_FRAMES,
                                     rate=Z_RATE, d_cutoff_hz=Z_DCUTOFF_HZ)
        # ---- 层 3：掌心 (r, h) ----
        self._pr = RobustChannel(PALM_CUTOFF_HZ, PALM_BETA, median=3,
                                 gate=PALM_GATE, accept_frames=PALM_HOLD_FRAMES,
                                 rate=PALM_RATE, deadband=PALM_DEADBAND,
                                 d_cutoff_hz=PALM_DCUTOFF_HZ)
        self._ph = RobustChannel(PALM_CUTOFF_HZ, PALM_BETA, median=3,
                                 gate=PALM_GATE, accept_frames=PALM_HOLD_FRAMES,
                                 rate=PALM_RATE, deadband=PALM_DEADBAND,
                                 d_cutoff_hz=PALM_DCUTOFF_HZ)
        # ---- 层 4：横向偏移（只喂 yaw）----
        # 不设速率上限：底座一转，这个量以 r·(yaw 角速度) 变（40cm 处就是 0.4m/s），
        # 限速会把方位符号拖反（实测"越追越偏"）。闸门只用来挡真正的野值。
        self._plat = RobustChannel(LAT_CUTOFF_HZ, LAT_BETA, median=3,
                                   gate=LAT_GATE, accept_frames=2)
        self._skel: Optional[Vector1Euro] = None      # 骨架平滑（只给绘制用）
        self._skel_t: Optional[float] = None
        # ---- 相机内外参 ----
        self.width = self.height = 0
        self.cx = self.cy = 0.0
        self.focal = 1.0
        self.mirror = False
        # ---- 观测结果 ----
        self.palm: Optional[XY] = None
        self.lateral = 0.0          # 掌心相对手臂平面的横向偏移（米，正 = 机器人左侧）
        self.dist: Optional[float] = None      # 显示用距离（稳健通道）
        self.z_loc: Optional[float] = None     # 定位用距离（5 点中值）
        self.off_px: XY = (0.0, 0.0)
        self.palm_yaw = 0.0
        self.px = 0.0
        self.spread = 0.0
        self.trail: Deque[XY] = deque(maxlen=PALM_TRAIL)
        # ---- 模式与定时器 ----
        self.leveling = False
        self.holds_distance = False
        self.last_seen = -1e9
        self.fresh = False
        self.stale = False
        self.hand_name = ""
        self.engaged_once = False
        self._station_r: Optional[float] = None   # 层 5：站位半径（慢积分器）
        self._station_moving = False              # 死区迟滞：正在收还是已经停
        self._h_t: Optional[float] = None         # 层 6：竖向目标（相机高度，慢跟随）
        self._quiet = False                       # 稳住标志：掌心进准星就冻结目标
        self._quiet_t = 0.0                       # 在准星里连续待了多久
        self._aim = 0.0                            # 腕部残余补偿（默认恒 0，见 config）
        self._over_t = 0.0                         # 高过 上限+5cm 持续多久
        self._in_t = 0.0                           # "做得到" 持续多久
        self._reject_t = 0.0                       # 连续无效观测多久
        self._home_hold_until = -1e9
        self._parked_ceiling = False
        self._now = 0.0
        self.pose = fk(START_SHOULDER, START_ELBOW, START_WRIST)
    # -- 内外参 ---------------------------------------------------------
    def set_image_size(self, width: int, height: int, focal: float) -> None:
        if (width, height) != (self.width, self.height):
            self.width, self.height = int(width), int(height)
            self.cx, self.cy = self.width / 2.0, self.height / 2.0
            self.reset_filters()
        self.focal = float(focal) or 1.0

    def reset_filters(self) -> None:
        """清掉全部滤波器（r 键），不动关节。"""
        for chan in (self._pu, self._pv, self._pr, self._ph, self._plat):
            chan.reset()
        self._z_loc.reset()
        self._z_disp.reset()
        self._skel = None
        self._skel_t = None

    def _clear_targets(self) -> None:
        """丢掉所有"慢目标"（站位/竖向/稳住）：重新捕获时不许拿旧值一帧冲过去。"""
        self._station_r = None
        self._station_moving = False
        self._h_t = None
        self._quiet = False
        self._quiet_t = 0.0
        self._aim = 0.0

    def reset(self) -> None:
        self.reset_filters()
        self.trail.clear()
        self.palm = self.dist = self.z_loc = None
        self._clear_targets()
        self._over_t = self._in_t = self._reject_t = 0.0
        self.leveling = False
        self.holds_distance = False
        self._parked_ceiling = False
        self._home_hold_until = -1e9
        self.engaged_once = False

    def home(self) -> None:
        """手动 h 键：强制保持 HOME（HOME_HOLD 秒），期间不重新捕获。"""
        self._home_hold_until = self._now + HOME_HOLD
        self.leveling = False
        self._in_t = 0.0
        self._clear_targets()
    # -- 主入口 ---------------------------------------------------------
    def step(self, now: float, sighting: Optional[Sighting], dt: float,
             stale: bool = False) -> "PalmLoop":
        dt = clamp(dt, 1e-3, 0.2)
        self._now = float(now)
        self.fresh = sighting is not None
        self.stale = bool(stale)
        if sighting is not None:
            if self._observe(sighting, dt):
                self.last_seen = self._now
                self._reject_t = 0.0
                self.trail.append(self.palm)          # type: ignore[arg-type]
                self._pursue(dt)
            else:
                self._reject(dt)
        elif self.stale and self.palm is not None:
            self._pursue(dt)          # 隔帧检测：这一帧照常跑控制
        else:
            self._lost(dt)
        # 本步结束时的姿态：下一帧的定位/预告都用它（actual 只在 drive 里变）
        self.pose = fk(self.shoulder.actual, self.elbow.actual, self.wrist.actual)
        return self

    def smooth_landmarks(self, norm, now: Optional[float] = None):
        """给绘制用的关节点（一欧元消抖：手停屏幕就钉住，手动就跟上，只影响显示）。"""
        if norm is None or len(norm) < 21:
            return norm
        cur = np.array([(float(p[0]), float(p[1])) for p in norm[:21]],
                       dtype=np.float64)
        if self._skel is None or self._skel.n != cur.size:
            self._skel = Vector1Euro(cur.size, SKEL_CUTOFF_HZ, SKEL_BETA,
                                     SKEL_DCUTOFF_HZ)
            self._skel_t = now
            return norm
        stamp = self._now if now is None else now
        dt = 1.0 / 30.0 if self._skel_t is None else clamp(stamp - self._skel_t, 1e-3, 0.2)
        self._skel_t = stamp
        out = np.array(norm, dtype=np.float64, copy=True)
        out[:21, :2] = np.reshape(
            np.array(self._skel.update(cur.reshape(-1), dt)), cur.shape)
        return out
    # -- 眼在手上：测量 + 自身正解 -> 掌心在底座平面里的位置 -----------
    def _project(self, u: float, v: float, z: float):
        pose = self.pose
        phi = math.radians(pose.phi)
        cr, ch = pose.cam
        s, c = math.sin(phi), math.cos(phi)
        xc = (u - self.cx) * z / self.focal          # 相机系 x（右）
        yc = (v - self.cy) * z / self.focal          # 相机系 y（下）
        r = cr + yc * s + z * c
        h = ch - yc * c + z * s
        return r, h, xc

    def _observe(self, sighting: Sighting, dt: float) -> bool:
        """FR-02：先判有效性（越界整帧丢弃、绝不 clamp），再做平滑定位。"""
        if not sighting.valid(self.width, self.height):
            return False
        # 先按原始像素 + 原始 z 粗算一次：越界直接丢，不污染滤波器
        r0, h0, _ = self._project(sighting.u, sighting.v, sighting.z)
        if not (R_RANGE[0] <= r0 <= R_RANGE[1] and H_RANGE[0] <= h0 <= H_RANGE[1]):
            return False
        u = self._pu.update(sighting.u, dt)
        v = self._pv.update(sighting.v, dt)
        self._z_loc.update(sighting.z)
        z_loc = self._z_loc.value or sighting.z
        r, h, xc = self._project(u, v, z_loc)
        if not (R_RANGE[0] <= r <= R_RANGE[1] and H_RANGE[0] <= h <= H_RANGE[1]):
            return False
        self.palm = (self._pr.update(r, dt), self._ph.update(h, dt))
        # 横向符号：镜像是把整幅画面翻过来的，相机系就变成左手系，
        # 所以 xc 要跟着翻。不翻的话 yaw 会往反方向追，越追越偏（踩过）。
        self.lateral = self._plat.update(xc if self.mirror else -xc, dt)
        self.z_loc = z_loc
        self.dist = self._z_disp.update(sighting.z, dt)
        self.off_px = (u - self.cx, v - self.cy)
        self.px, self.spread = sighting.px, sighting.spread
        self.palm_yaw = math.degrees(math.atan2(self.lateral, max(self.palm[0], 1e-6)))
        return True
    # -- 保持 / 回 HOME -------------------------------------------------
    def _hold(self, dt: float) -> None:
        self.yaw.hold(dt)
        self.shoulder.hold(dt)
        self.elbow.hold(dt)
        self.wrist.hold(dt)

    def _park(self, dt: float, face_hand: bool) -> None:
        """回 HOME 姿态。face_hand=True 时底座继续朝着手（PARK_KEEPS_YAW）。"""
        self._clear_targets()
        if not (PARK_KEEPS_YAW and face_hand):
            self.yaw.drive(START_YAW, dt)
        self.shoulder.drive(START_SHOULDER, dt)
        self.elbow.drive(START_ELBOW, dt)
        self.wrist.drive(START_WRIST, dt)

    def _lost(self, dt: float) -> None:
        lost = self._now - self.last_seen
        if lost > LOST_RETURN_SECONDS:              # 手真丢了：连底座一起扫回正前
            self.leveling = False
            self.holds_distance = False
            self.palm = None
            self._station_r = None
            if self.trail:
                self.trail.clear()
            self._park(dt, face_hand=False)
        elif lost > HOLD_SECONDS:                   # 别再拿旧位置当真
            self.leveling = False
            self.palm = None
            self._hold(dt)
        else:
            self._hold(dt)                          # 晃一下丢一两帧：原地等

    def _reject(self, dt: float) -> None:
        """观测无效（离框/超量程/野值）：整帧丢弃、原地保持。"""
        self._reject_t += dt
        if self._reject_t >= REJECT_GIVEUP:
            self.leveling = False
            self.holds_distance = False
            self.palm = None
            if self.trail:
                self.trail.clear()
            self._park(dt, face_hand=False)
        else:
            self._hold(dt)
    # -- 三段控制 -------------------------------------------------------
    def _pursue(self, dt: float) -> None:
        palm = self.palm
        if palm is None:
            self._hold(dt)
            return
        r, h = palm
        # ---- 第 1 段：底座 yaw —— 每帧只补 35%（给满会 3~5Hz 来回摆）----
        if abs(self.palm_yaw) > YAW_DEADBAND:
            self.yaw.drive(self.yaw.actual + self.palm_yaw * YAW_GAIN, dt)
        else:
            self.yaw.drive(self.yaw.cmd, dt)
        # ---- 手动 h 键：强制 HOME，期间不重新捕获 ----
        if self._now < self._home_hold_until:
            self.leveling = False
            self._park(dt, face_hand=True)
            return
        # ---- 第 2 段：肩 + 肘 —— 平视站位（只看高度）----
        top = level_top()
        if h > top + CEILING_PAD:
            self._over_t += dt
            if self._over_t >= PARK_DELAY:
                self.leveling = False
                self._parked_ceiling = True
                self._park(dt, face_hand=True)      # 底座保持朝手
                return
            h_eff = top                             # 先按上限站位继续锁
        else:
            self._over_t = 0.0
            h_eff = min(max(h, MIN_CAM_H), top)
        if not self.leveling:
            # 迟滞：从"高过上限"回落到 上限-2cm 才允许重新接上
            if self._parked_ceiling and h > top - HOME_RELEASE:
                self._in_t = 0.0
                self._park(dt, face_hand=True)
                return
            self._in_t += dt
            delay = ENGAGE_DELAY if self.engaged_once else ACQUIRE_SECONDS
            if self._in_t < delay:
                # 前 0.3s **不动**（原地保持，不是扑回 HOME），只攒滤波
                self._hold(dt)
                return
            self.leveling = True
            self.engaged_once = True
            self._parked_ceiling = False
            self._in_t = 0.0
            self._station_r = None                  # 站位重新积分，别让旧值复活
            self._h_t = None                        # 竖向目标也重新起，别拿旧值一帧冲过去
        # 竖向目标慢跟随：**不拿这一帧的测量值当目标**。
        # 测距差 2cm、像素抖 10px，直接当目标就是肩肘跟着甩；这里只按
        # H_FOLLOW_RATE=5cm/s（差得远时 15cm/s）慢慢挪过去，噪声根本推不动它。
        if not self._quiet:
            self._follow_height(h_eff, dt)
        h_t = self._h_t if self._h_t is not None else h_eff
        span = level_span(h_t)
        if span is None:
            self.leveling = False
            self._parked_ceiling = True
            self._park(dt, face_hand=True)
            return
        # ---- 第 2 段（续）：控距 —— 只看远近 ----
        ideal = r - self.standoff - CAM_OFFSET
        lo = span[0] + SPAN_INSET
        hi = max(lo, span[1] - SPAN_INSET)
        target_wr = clamp(ideal, lo, hi)
        self.holds_distance = (lo - 1e-9) <= ideal <= (hi + 1e-9)
        self._integrate_station(target_wr, lo, hi, dt)
        s, e, _, _, a2_soll = ik(
            self._station_r if self._station_r is not None else target_wr,
            clamp(h_t, MIN_CAM_H, top))
        self.shoulder.drive(clamp(s, S_MIN, S_MAX), dt)
        self.elbow.drive(clamp(e, E_MIN, E_MAX), dt)
        # ---- 第 3 段：腕 —— 只把光轴补回水平（跟**规划**小臂仰角）----
        # 跟实际角会差一个"斜坡跟踪误差"：小臂 45°/s 上抬时腕稳态落后 29°，
        # 光轴仰到 20°，掌心立刻掉出画面；跟规划角则肩/肘/腕同步，phi 全程贴 0。
        # 也不再"把掌心往准星里拉"（AIM_ENABLE=False）：h 里带 z*sin(phi)，抬 10°
        # 在 40cm 处就多算 7cm 高度，会变成"越抬越高"的正反馈（实机甩到两头）。
        wrist_ff = clamp(W_CENTER - a2_soll, W_MIN, W_MAX)
        self._aim = 0.0
        if AIM_ENABLE:
            cam_r, cam_h = self.pose.cam
            ahead = r - cam_r
            if ahead > 0.02:
                corr = math.degrees(math.atan2(h - cam_h, ahead)) - self.pose.phi
                want = clamp(AIM_GAIN * corr, -AIM_CLAMP, AIM_CLAMP)
                self._aim = clamp(self._aim + (want - self._aim) * 0.5,
                                  -AIM_LIMIT, AIM_LIMIT)
        self.wrist.drive(clamp(wrist_ff + self._aim, W_MIN, W_MAX), dt)
        self._update_quiet(h_eff, dt)

    def _follow_height(self, h_meas: float, dt: float) -> None:
        """层 6：竖向目标的慢跟随（限速 + 死区），让肩肘只看见"斜坡"。
        起步从**当前相机高度**开始爬，不拿测量值（不然第一帧就是 10cm 台阶）。
        """
        if self._h_t is None:
            self._h_t = clamp(self.pose.cam[1], MIN_CAM_H, level_top())
            return
        err = h_meas - self._h_t
        if abs(err) < H_DEADBAND:
            return
        gain = H_FOLLOW_BOOST if abs(err) > H_FOLLOW_BOOST_ERR else 1.0
        step = min(abs(err), H_FOLLOW_RATE * gain * dt)
        self._h_t += math.copysign(step, err)

    def _update_quiet(self, h_meas: float, dt: float) -> None:
        """掌心进准星且竖向也跟上了 -> 冻结竖向目标（迟滞退出）。
        这就是"对上了就给我稳住"：准星内 ±28px 冻结，出 ±60px 才重跟。
        """
        h_t = self._h_t if self._h_t is not None else h_meas
        inside = (abs(self.off_px[0]) <= QUIET_PX
                  and abs(self.off_px[1]) <= QUIET_PX_Y
                  and abs(h_meas - h_t) <= QUIET_EXIT_H)
        if self._quiet and (abs(self.off_px[0]) > QUIET_EXIT_PX
                            or abs(h_meas - h_t) > QUIET_EXIT_H):
            inside = False
        if not inside:
            self._quiet = False
            self._quiet_t = 0.0
            return
        self._quiet_t += dt
        if self._quiet_t >= QUIET_TIME:
            self._quiet = True

    def _integrate_station(self, target: float, lo: float, hi: float,
                           dt: float) -> None:
        """层 5：站位半径慢积分器（5mm 死区、<=2.5mm/帧、大偏差 x3）。

        不直接跟：站位->关节放大 4~5°/cm（1mm 噪声 0.5°），连续闭环还会被测距滞后拖着爬。
        """
        if self._station_r is None:
            self._station_r = clamp(target, lo, hi)
            return
        err = target - self._station_r
        # 5mm 死区带迟滞：静止时偏差 >5mm 才动（挡噪声），动起来收到 2mm 才停
        # —— 否则每次停在死区边缘，稳态永远差 4~5mm（FR-05 要 40±0.5cm）。
        start = STATION_DEADBAND
        stop = STATION_DEADBAND * 0.4
        if abs(err) < (stop if self._station_moving else start):
            self._station_moving = False
            return
        self._station_moving = True
        gain = STATION_BOOST if abs(err) > STATION_BOOST_ERR else 1.0
        # 速度上限：STATION_RATE（兜底）vs"每帧 2.5mm（大偏差 ×3）"折算成 m/s。
        # 30fps 下 2.5mm/帧 = 7.5cm/s；指数收尾会拖到 2s，这就满足 FR-05 第 4 条。
        cap_speed = STATION_MAX_STEP * gain / max(dt, 1e-3)
        speed = min(STATION_RATE, cap_speed)
        step = min(abs(err), speed * dt)
        self._station_r += math.copysign(step, err)
        self._station_r = clamp(self._station_r, lo, hi)
    # -- 给显示层的当前状态 ---------------------------------------------
    def gimbal(self) -> str:
        """云台该往哪边转，**以画面为准**：掌心在画面左边就是 LEFT。"""
        if self.palm is None:
            return ""
        off = self.off_px[0]
        if abs(off) <= GIMBAL_PX_BAND:
            return GIMBAL_CENTER
        return GIMBAL_LEFT if off < 0.0 else GIMBAL_RIGHT

    def mode(self) -> str:
        if self.leveling:
            return MODE_LEVEL if self.holds_distance else MODE_LOCK
        if self.palm is None:
            return MODE_NO_HAND
        return MODE_HOME

    def state(self) -> State:
        pose = self.pose
        palm = self.palm
        standoff = None
        if palm is not None:
            standoff = math.hypot(palm[0] - pose.cam[0], palm[1] - pose.cam[1])
        gated = bool(self._pu.frozen or self._pv.frozen or self._pr.frozen
                     or self._ph.frozen)
        # yaw 归一化：显示用 (-180,180]，协议用 [0,360) —— 否则 359.97 会闪成 0/360，
        # 向左转 20° 也会显示成 340（现场提的那个小 bug）。
        return State(
            pose=pose,
            yaw=deg180(self.yaw.cmd), yaw_raw=wrap360(self.yaw.cmd),
            yaw_actual=self.yaw.actual,
            shoulder=self.shoulder.cmd, elbow=self.elbow.cmd, wrist=self.wrist.cmd,
            palm=palm, lateral=self.lateral, palm_yaw=self.palm_yaw,
            dist=self.dist, z_loc=self.z_loc, standoff=standoff,
            standoff_target=self.standoff, holds_distance=self.holds_distance,
            level_ok=self.leveling, station=self._station_r,
            gimbal=self.gimbal(), gated=gated, rejected=self._reject_t > 0.0,
            aim=pose.phi, mode=self.mode(), off_px=self.off_px, trail=self.trail,
            fresh=self.fresh, stale=self.stale,
            moving=(self.yaw.moving or self.shoulder.moving
                    or self.elbow.moving or self.wrist.moving),
            hand=self.hand_name, px=self.px, spread=self.spread,
            palm_h=None if palm is None else palm[1], cam_h=pose.cam[1],
            quiet=self._quiet,
        )

    def payload(self, state: State) -> Dict[str, Optional[float]]:
        """串口 JSON 的字段（JSON_KEYS 顺序无关）；yaw 用 0~360 的协议值。"""
        return {
            "yaw": float(state.yaw_raw),
            "shoulder": float(state.shoulder),
            "elbow": float(state.elbow),
            "wrist": float(state.wrist),
            "dist": None if state.standoff is None else state.standoff * 100.0,
            "aim": float(state.aim),
            "mode": float(MODE_JSON.get(state.mode, 0)),
            "moving": 1.0 if state.moving else 0.0,
        }

    def angles(self):
        """(yaw, shoulder, elbow, wrist)：给 ArmCommand 用。"""
        return (self.yaw.cmd, self.shoulder.cmd, self.elbow.cmd, self.wrist.cmd)