# -*- coding: utf-8 -*-
"""1 号摄像头（画面左右翻转）+ MediaPipe 手部模型：画一条黄线，松手后机械臂沿线跟着走。

玩法：
  - 只认手，不识别肩膀和肘；机械臂是「固定基座 + 两段等长连杆」，由目标点反解。
  - **捏成 OK（拇指尖贴住食指尖、其余三指伸直）才画线**：笔尖 = 拇指尖与食指尖的中点，
    线是黄色的；这时候机械臂不动，整条线都看得见。
    判据 = 拇指尖—食指尖距离 / 手心长度，< 0.20 才算捏住（画面上有 `P 0.18` 这样的实时数字
    可以对着调），而且中指/无名指/小指三根都必须伸直 —— 光看两指尖靠近的话握拳也会误判。
  - **松开手指，机械臂才开始动**：先赶到笔迹起点，停一小会儿，再按固定速度沿线往前走；
    走过的线段当场消失（被夹子吃掉），走完自动停下。
  - **没走完之前不许画新的一笔**（此时捏合会被忽略，画面上显示 LOCK）。
  - **握拳可以打断**：立刻停下并清空轨迹。
  - 夹子固定顺着小臂（不跟线的方向转），所以腕角是个常数，不会出现「倒过来的钝角」。
  - 手臂不会过中线翻身了（ELBOW_MIRROR = False）：手肘永远在同一侧，扫过中间也连贯；
    起步、收尾都有加减速，再加上交卷时把拐角抹圆，走起来是一条顺的弧线，不会一折一折地顿。
  - **两个卡尔曼**：笔尖（画线）一层、关机角（机械臂怎么动）一层，画面和舵机都跟着平滑后的走。
  - **手骨架全画出来**（21 个关节点）：一眼能看出模型抓到了什么。中指/无名指/小指蜷着时
    那一节变红（OK 要求这三根都伸直），拇指尖—食指尖之间那根线捏住是黄绿、没捏上是洋红；
    丢手的那一两帧骨架会变成暗绿停在那里，不会突然消失。
  - **关节限位 20°~160°**：肩角、肘角、腕角发出去前一律夹在这之间；肩角超了就整条臂绕着
    基座转到限位上（连杆长度不变），肘角的限位则已经换算进了 REACH_MIN/MAX_RATIO。

输出仍然是 JSON 一行的四个角度（COM18，同时 print 到控制台）：
{"shoulder":45.0,"elbow":120.0,"wrist":160.0,"pinch":15.0}
  shoulder  带符号的基座角：0° = 基座正右方，逆时针为正；限位后只会落在 20~160
  elbow     肘内侧夹角：180° = 完全伸直，越小越折；限位后只会落在 20~160
  wrist     小臂与夹子的夹角；夹子固定在臂上，恒为 clamp(180) = 160
            （160 就是机械上「夹子与小臂对齐」的那一档，画面里夹子仍画成对齐的）
  pinch     拇指—食指夹角，封顶 90°

想额外多发一个「机械臂正在动」的标志：把 "run" 加进 JSON_KEYS（1 = 正在沿线走）。
按 Q / Esc 退出。
"""

import json
import math
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# pyserial 可选：没装就只 print JSON，视频照常运行
try:
    import serial
    from serial import SerialException
except ImportError:  # pragma: no cover - 只在没装 pyserial 时走到
    serial = None
    SerialException = OSError

MODELS = Path(__file__).resolve().parent / "models"
HAND_MODEL = MODELS / "hand_landmarker.task"  # 只需要手部模型，pose 模型用不上了

MIRROR = True        # True = 自拍镜像（画面左右翻转）；机械臂按翻转后的画面走
WINDOW_WIDTH = 1280  # 窗口显示宽度（画面按真实分辨率等比放大）
CAMERA_WINDOW = "pose"

# 要不要固定只跟某一只手：None = 谁在跟谁（两只手时优先跟上一次最近的那只）；
# 想只跟右手就写 "Right"。注意 MIRROR = True 时左右手标签是反的
HAND_SIDE = None

# 手：腕 0、拇指指尖 4、食指指尖 8、中指指尖 12、无名指 16、小指 20
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9
MIDDLE_TIP, MIDDLE_PIP = 12, 10
RING_TIP, RING_PIP = 16, 14
PINKY_TIP, PINKY_PIP = 20, 18

# ---- 手势：OK = 画线，握拳 = 打断 ----
# 判据跟参考实现一致：拇指尖—食指尖的距离 / 手心长度（跟手离镜头远近无关），
# 而且中指/无名指/小指三根都得伸直——只看“两指尖靠近”的话，握拳也会被当成捏住。
OK_RATIO_ENTER = 0.20   # 低于它才算捏住：真的要贴在一起（参考实现用的就是 0.2）
OK_RATIO_EXIT = 0.30    # 高于它才算松开；中间这段保持不动，手指抖一下不会断笔
FINGER_EXTEND_RATIO = 1.10  # 指尖离手腕比指节远这么多 = 伸直
FINGER_MIN_EXTENDED = 3     # 中指/无名指/小指里至少这几根伸直才算 OK（3 = 三根都要）
FIST_CURL_RATIO = 0.95      # 指尖离手腕比指节近这么多 = 蜷起来
FIST_MIN_CURLED = 3         # 四指里至少这几根蜷起来才算握拳
FIST_FRAMES = 2             # 连着认到这么多帧才动作（防误判）

# ---- 轨迹 / 机械臂怎么走 ----
PATH_MIN_STEP = 5.0     # 笔尖动过这么多像素才记一个点（太小会把手的抖动当成画线）
MIN_PATH_LEN = 40.0     # 一笔总长不到这么多像素就当没画（手滑一下不算）
RUN_DELAY = 0.20        # 到起点之后先停一下，让人看清整条线
RUN_SPEED = 320.0       # 机械臂沿线走的峰值速度（画面像素/秒，想快就调大）
TRAVEL_SPEED = 900.0    # 从当前位置赶到笔迹起点的峰值速度
# ---- 让它别那么僵硬 ----
PATH_SMOOTH_PASSES = 2  # 交卷时把轨迹的拐角抹圆几遍（0 = 不抹，折线原样照走）
RUN_RAMP = 50.0         # 收尾留这么多像素减速（不够长就按比例缩）
RUN_ACCEL = 0.25        # 起步用这么多秒把速度拉满（0 = 一上来就全速）
RUN_SNAP = 6.0          # 离终点这么近就直接收工，避免最后几像素爬半天
TRAVEL_RAMP = 90.0      # 赶路最后这一段减速，别一头撞上去
TRAIL_COLOR = (0, 255, 255)      # 摄像头窗口里的黄线
TRAIL_COLOR_PAPER = (0, 180, 220)  # 白底示意图里同一条线（亮黄在白底上看不见）
PEN_RADIUS = 5

ARM_COLOR = (240, 130, 0)        # 机械臂连杆（大臂 / 小臂）
GRIP_COLOR = (255, 255, 0)       # 夹子（顺着小臂）
JOINT_COLOR = (0, 0, 255)        # 关节点
TARGET_COLOR = (0, 140, 255)     # 真实手腕（机械臂追的那个点）
MIDLINE_COLOR = (200, 200, 200)  # 中线 = 翻转线
ARC_COLOR = (0, 220, 220)

# ---- 手骨架（把模型看到的 21 个点都画出来，好对判据）----
HAND_COLOR = (0, 220, 0)          # 骨架与关节点（绿）
HAND_STALE_COLOR = (0, 105, 0)    # 这一帧没认到手、正沿用上一帧的点（暗绿）
HAND_BONE_WIDTH = 2
HAND_CURLED_COLOR = (0, 0, 255)     # 中指/无名指/小指的末节蜷着时覆盖成红（OK 要求这三根都直）
HAND_PINCH_ON_COLOR = (0, 255, 255)   # 拇指尖—食指尖：捏住了
HAND_PINCH_OFF_COLOR = (255, 0, 255)  # 拇指尖—食指尖：还没捏上

# MediaPipe 的 21 个关键点怎么连（和官方 HAND_CONNECTIONS 一样）
HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),        # 食指
    (5, 9), (9, 10), (10, 11), (11, 12),   # 中指
    (9, 13), (13, 14), (14, 15), (15, 16),  # 无名指
    (13, 17), (17, 18), (18, 19), (19, 20),  # 小指
    (0, 17),                                # 掌根
)
FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
# 判断 OK 时要伸直的三根（中指/无名指/小指）：(指尖, 从这节到指尖的那一段)
CURLED_FINGERS = ((MIDDLE_TIP, MIDDLE_PIP), (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP))

# ---- 卡尔曼：q 越大跟得越快越抖，r 越大越平滑越慢 ----
KALMAN_Q_PIXEL = 2000.0
KALMAN_R_PIXEL = 1500.0
# 画笔点额外再过一层（关键点那层已经平滑过了，这层专门抹掉画线时的抖）
PEN_KALMAN_Q = 1200.0
PEN_KALMAN_R = 900.0
# 关节角那层的卡尔曼（单位是“度”，参数跟像素那组不能通用）
ANGLE_KALMAN_Q = 60.0
ANGLE_KALMAN_R = 0.6
# 起速门槛：这一跳没超过它就不算“真的在动”，免得把噪声当成速度、拖出一段漂移
PEN_SEED_DEADBAND = 2.5     # 像素
LANDMARK_SEED_DEADBAND = 3.0  # 像素
ANGLE_SEED_DEADBAND = 0.4   # 度

# 点丢了之后，角度/骨架最多保持这么久（手一晃就丢一两帧，保持久一点画面不闪）
HOLD_SECONDS = 0.35

# 角度弧半径与数字偏移
ARC_RADIUS = 34
LABEL_GAP = 26
PINCH_LIMIT = 90.0  # 拇指—食指夹角封顶显示值

# ---- 机械臂几何：一个固定基座 + 两段等长连杆 ----
BASE_ANCHOR = (0.5, 0.86)    # 基座在画面里的归一化位置（x 相对宽、y 相对高）
SEGMENT_HEIGHT_RATIO = 0.42  # 每段连杆长度 = 画面高度 × 这个系数
REACH_MIN_RATIO = 0.174      # 最近伸到多近（肘角正好撞到 20° 那个限位）
REACH_MAX_RATIO = 0.984      # 最远伸到多远（肘角正好 160°，不打到 180° 的奇异点）

# ---- 关节限位：发出去的角度一律夹在 [JOINT_MIN, JOINT_MAX] ----
JOINT_MIN = 20.0
JOINT_MAX = 160.0
# 肩角单独给一组：想让它往右下、左下也能去，就把这两个改成 -160 / 160
SHOULDER_MIN = JOINT_MIN
SHOULDER_MAX = JOINT_MAX
# 夹子跟小臂对齐时的腕角；限位之后发出去的是 clamp(180) = 160，也就是“对齐”那一档
WRIST_ALIGN = 180.0
FLIP_HYSTERESIS = 0.035      # 过中线的迟滞（相对画面宽度），防止贴着线来回翻
HAND_SWITCH_RADIUS = 0.25    # 换手阈值（相对画面宽度）
# True = 目标点过中线时整条手臂镜像翻过去；False = 手肘永远同一侧（不翻身，扫过去更顺）
ELBOW_MIRROR = False
# 还没画过线的时候，手臂停在基座正上方这么高的地方（相对两段总长）
HOME_REACH_RATIO = 0.55

# ---- 预测示意图窗口 ----
PREDICT_WINDOW = "windows_opencv_test"
PREDICT_W, PREDICT_H = 900, 700
PREDICT_ORIGIN = (450, 470)  # 基座画在窗口中间偏下，两边都够得着
SEGMENT_LEN = 150            # 示意图里每段连杆的长度
GRIP_LENGTH_RATIO = 0.6      # 夹子那一段 = 连杆长度 × 这个系数
JAW_LEN = 52                 # 夹爪两条线的长度
JAW_MIN_OPEN = 16.0          # 捏合角再小也留一点开口，不然夹子看着像一条线

# ---- 串口：把角度打包成 JSON 从 COM18 发出（同时 print 到控制台）----
SERIAL_PORT = "COM18"
SERIAL_BAUD = 115200
SERIAL_SEND_HZ = 10.0  # 每秒最多发这么多行；跟手要够快，嫌刷屏可以调小
# JSON 的键名（顺序就是输出顺序）：基座 / 肘 / 腕 / 捏合程度角
JSON_KEYS = ("shoulder", "elbow", "wrist", "pinch")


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


def ip(point):
    """浮点坐标 → cv2 要的整数点。"""
    return (int(round(point[0])), int(round(point[1])))


def unit(vec):
    """单位化；零向量返回 None。"""
    n = math.hypot(vec[0], vec[1])
    return (vec[0] / n, vec[1] / n) if n > 1e-9 else None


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


def clamp_joint(value):
    """把关节角夹进机械允许的 [JOINT_MIN, JOINT_MAX]。"""
    if value is None:
        return None
    return max(JOINT_MIN, min(JOINT_MAX, value))


def clamp_shoulder(value):
    """肩角单独夹（默认跟其他关节一样是 20~160）。"""
    if value is None:
        return None
    return max(SHOULDER_MIN, min(SHOULDER_MAX, value))


def smoothstep(distance, ramp):
    """0~1 的 S 形缓动：distance 走到 ramp 才算满速，两端导数为 0（起步收尾都不顿）。"""
    if ramp <= 1e-6:
        return 1.0
    u = min(1.0, max(0.0, distance / ramp))
    return u * u * (3.0 - 2.0 * u)


def smooth_path(points, passes=1):
    """Chaikin 细分：把折线的拐角抹圆，首尾点保持不动。

    手画出来的线是一个个点连成的折线，直接照着走的话每个拐点都会“咔”一下急转；
    抹两遍之后拐角变成小圆弧，机械臂走过去就顺了，形状基本看不出来变。
    """
    for _ in range(passes):
        if len(points) < 3:
            break
        out = [points[0]]
        for a, b in zip(points, points[1:]):
            out.append((a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25))
            out.append((a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75))
        out.append(points[-1])
        points = out
    return points


class Kalman1D:
    """一维匀速模型卡尔曼滤波，状态 = 位置 + 速度。

    手一出现就静止着不动时，纯位置滤波会让匀速运动永远“拖在后面”（实测能拖 40~100px），
    所以这里在“确认真的动起来”的第一时间用两帧的差把速度定下来。判据是连续两帧同方向、
    且这一跳超过 seed_deadband，静止时的抖动不会误触发；万一判断错了，把速度方差放大，
    接下来几帧滤波器会靠观测自己纠回来。
    """

    VEL_LIMIT = 4000.0  # 起速时的上限，防止第一帧跳点带飞

    def __init__(self, q, r, seed_deadband=0.0):
        self.q = q
        self.r = r
        self.seed_deadband = seed_deadband
        self._pos = None
        self._prev = None
        self._prev_delta = 0.0
        self._vel = 0.0
        self._pp = 0.0
        self._pv = 0.0
        self._vv = 0.0

    def update(self, z, dt):
        dt = min(max(dt, 1e-3), 0.2)
        if self._pos is None:
            self._pos = z
            self._prev = z
            self._pp = self.r
            self._vv = self.q * dt
            return z

        if self._prev is not None:
            delta = z - self._prev
            self._prev = z
            # 连续两帧朝同一个方向、且这一跳明显超过噪声，才认成“真的在动”并起速
            #（静止时噪声让 delta 忽正忽负，一次尖峰不会把速度带飞）
            if abs(delta) > max(self.seed_deadband, 1e-9) and delta * self._prev_delta > 0:
                guess = (delta + self._prev_delta) / (2.0 * dt)
                self._vel = max(-self.VEL_LIMIT, min(self.VEL_LIMIT, guess))
                # 顺便把速度方差放大，万一这一下判断错了，接下来几帧靠观测自己纠回来
                self._vv = (4.0 * abs(self._vel)) ** 2
                self._prev = None
                self._prev_delta = 0.0
            else:
                self._prev_delta = delta

        pos = self._pos + self._vel * dt
        pp = self._pp + 2 * dt * self._pv + dt * dt * self._vv + self.q * dt ** 3 / 3
        pv = self._pv + dt * self._vv + self.q * dt ** 2 / 2
        vv = self._vv + self.q * dt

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

    def __init__(self, q, r, dims=2, integer=False, seed_deadband=0.0):
        self._q = q
        self._r = r
        self._dims = dims
        self._integer = integer
        self._seed_deadband = seed_deadband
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
                    filt = self._filters[(key, index, axis)] = Kalman1D(
                        self._q, self._r, self._seed_deadband
                    )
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
        """当前仍然有效的值（超过保持时间就是 None），供串口发送读取。"""
        return self.value_at(time.perf_counter())

    def value_at(self, now):
        if self._value is not None and now - self._stamp <= self._hold:
            return self._value
        return None


class JointTrack:
    """一个关节角：先卡尔曼平滑，再夹到限位里；手丢了就沿用一小会儿。

    .value / .value_at(now) 是最终要发出去的那个数（平滑 + 限幅之后的），串口和界面都读它。
    """

    def __init__(self, hold=HOLD_SECONDS, q=ANGLE_KALMAN_Q, r=ANGLE_KALMAN_R, clamp=clamp_joint):
        self._hold = HoldValue(hold)
        self._kalman = Kalman1D(q, r, ANGLE_SEED_DEADBAND)
        self._clamp = clamp
        self._out = None
        self._stamp = None

    def update(self, value, now):
        raw = self._hold.update(value, now)
        if raw is None:
            self._out = None
            self._stamp = None
            return None
        dt = 1 / 30 if self._stamp is None else now - self._stamp
        self._stamp = now
        self._out = self._clamp(self._kalman.update(raw, dt))
        return self._out

    @property
    def value(self):
        """当前要发出去的角度（手丢了超过保持时间就是 None）。"""
        return self.value_at(time.perf_counter())

    def value_at(self, now):
        return self._out if self._hold.value_at(now) is not None else None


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


def finger_extended(points, tip, pip):
    """这根手指是伸直的：指尖离手腕比指节离手腕远得够多。"""
    return (math.dist(points[tip], points[WRIST])
            > math.dist(points[pip], points[WRIST]) * FINGER_EXTEND_RATIO)


def ok_ratio(points):
    """拇指尖—食指尖 的距离 / 手心长度，越小越像 OK；三指没伸直就返回一个大值。

    用比值而不是绝对像素，所以手离镜头远近都不影响；捏合程度、手感好坏都看这一个数
    （画面上有 P 0.18 这样的显示，方便对着调 OK_RATIO_ENTER / EXIT）。
    """
    scale = math.dist(points[WRIST], points[MIDDLE_MCP])
    if scale < 1e-6:
        return 9.9
    extended = sum(1 for tip, pip in CURLED_FINGERS if finger_extended(points, tip, pip))
    if extended < FINGER_MIN_EXTENDED:
        return 9.9
    return math.dist(points[THUMB_TIP], points[INDEX_TIP]) / scale


class OkGesture:
    """OK 手势判定，带迟滞：捏住了才算「在画线」。"""

    def __init__(self):
        self.on = False
        self.ratio = 9.9

    def update(self, points):
        if points is None:
            self.on = False
            return False
        self.ratio = ok_ratio(points)
        limit = OK_RATIO_EXIT if self.on else OK_RATIO_ENTER
        self.on = self.ratio <= limit
        return self.on


def is_fist(points):
    """握拳：四指（食/中/无名/小指）都蜷起来——指尖比指节更靠近手腕。"""
    if points is None:
        return False
    curled = 0
    for tip, pip in ((INDEX_TIP, 6), (MIDDLE_TIP, MIDDLE_PIP),
                     (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP)):
        if math.dist(points[tip], points[WRIST]) < math.dist(points[pip], points[WRIST]) * FIST_CURL_RATIO:
            curled += 1
    return curled >= FIST_MIN_CURLED


class ArmPath:
    """一笔画出来的轨迹，以及机械臂是怎么跟着走的。

    四个状态：
      IDLE   没活儿（可以在任意位置起笔）
      DRAW   正在画：只记点，机械臂不动；线一整条都看得见
      TRAVEL 松手了：先赶到笔迹起点（线还完整）
      RUN    到起点、停一小会儿之后，沿线往前走；走过的点当场删掉，
             所以线是一路被夹子吃掉的；走完自动回 IDLE

    走的过程中不接受新的一笔（没动完不许画）；握拳直接 clear() 打断并清空。
    """

    IDLE, DRAW, TRAVEL, RUN = "idle", "draw", "travel", "run"

    def __init__(self):
        self.mode = self.IDLE
        self.points = []     # [(x, y)] 还没被走掉的那一截
        self.target = None   # 机械臂当前瞄的点（走完之后保持不动）
        self._step_t = 0.0   # 上一次推进的时间，用来算这一帧该走多远
        self._run_at = 0.0   # 到起点之后再等一会儿才开始吃线
        self._total = 0.0    # 这一笔的总长（用来做起步 / 收尾的加减速）
        self._travelled = 0.0  # 已经走掉的长度

    @property
    def busy(self):
        """正在赶路或者正在沿线走——这时候不许画新的一笔。"""
        return self.mode in (self.TRAVEL, self.RUN)

    def begin(self, point, now):
        """起笔：清掉旧的，从这一点重新画。"""
        self.points = [(float(point[0]), float(point[1]))]
        self.mode = self.DRAW
        self._step_t = now
        self._total = 0.0
        self._travelled = 0.0

    def add(self, point):
        """落笔加点；笔尖没怎么动就不加，免得手的抖动把线拖长。"""
        x, y = float(point[0]), float(point[1])
        if self.points:
            lx, ly = self.points[-1]
            if math.hypot(x - lx, y - ly) < PATH_MIN_STEP:
                return
        self.points.append((x, y))

    def length(self):
        return sum(math.dist(a, b) for a, b in zip(self.points, self.points[1:]))

    def finish(self, now):
        """松手：够长就开始执行，太短的一笔直接丢掉。"""
        if len(self.points) >= 2 and self.length() >= MIN_PATH_LEN:
            self.points = smooth_path(self.points, PATH_SMOOTH_PASSES)  # 拐角抹圆
            self._total = self.length()
            self._travelled = 0.0
            self.mode = self.TRAVEL
            self._step_t = now
        else:
            self.clear()

    def clear(self):
        """握拳打断：停下、清空，机械臂就停在现在的位置。"""
        self.points = []
        self.mode = self.IDLE
        self._total = 0.0
        self._travelled = 0.0

    def advance(self, now, current):
        """推进一帧，返回机械臂这一帧该瞄的点。"""
        if self.mode == self.TRAVEL:
            return self._travel(now, current)
        if self.mode == self.RUN:
            return self._run(now)
        return self.target

    def _travel(self, now, current):
        """从当前位置直线赶到笔迹起点；快到了自动减速，到了就切 RUN。"""
        start = self.points[0]
        if current is None:
            return self._arrive(now)

        dt = min(max(now - self._step_t, 0.0), 0.2)
        self._step_t = now
        gap = math.dist(current, start)
        ease = 0.18 + 0.82 * smoothstep(gap, TRAVEL_RAMP)  # 最后一段收着点走
        step = TRAVEL_SPEED * ease * dt
        if gap <= step or gap < 1e-6:
            return self._arrive(now)
        ratio = step / gap
        self.target = (current[0] + (start[0] - current[0]) * ratio,
                       current[1] + (start[1] - current[1]) * ratio)
        return self.target

    def _arrive(self, now):
        self.target = self.points[0]
        self.mode = self.RUN
        self._run_at = now + RUN_DELAY
        self._step_t = now
        return self.target

    def _run(self, now):
        """沿着线往前走；走过的点删掉，走到头就收工。

        速度按“离起点 / 离终点还有多远”做 S 形缓动，所以是慢慢起、慢慢收，
        拐角又被 smooth_path 抹圆了，整段走起来是连的，不会一折一折地顿。
        """
        if now < self._run_at:
            self._step_t = now      # 停顿期间别攒时间，不然一动就是一截
            return self.target

        dt = min(max(now - self._step_t, 0.0), 0.2)
        self._step_t = now

        # 起步按时间拉速度（按距离拉的话第一帧速度是 0，永远起不来），收尾按剩下的距离减速
        ramp = max(1.0, min(RUN_RAMP, self._total * 0.4))
        accel = smoothstep(now - self._run_at, RUN_ACCEL)
        slowdown = smoothstep(self._total - self._travelled, ramp)
        remain = RUN_SPEED * accel * slowdown * dt
        self._travelled += remain

        while remain > 1e-9 and len(self.points) > 1:
            a, b = self.points[0], self.points[1]
            seg = math.dist(a, b)
            if seg < 1e-9:
                self.points.pop(0)
                continue
            if remain >= seg:
                remain -= seg
                self.points.pop(0)   # 这一段走完了，线也跟着没了
                self.target = b
            else:
                ratio = remain / seg
                self.target = (a[0] + (b[0] - a[0]) * ratio,
                               a[1] + (b[1] - a[1]) * ratio)
                self.points[0] = self.target   # 起点跟着夹子走，线从夹子脚下开始
                remain = 0.0

        # 快到终点就直接收工（收尾减速会越来越慢，不掐掉会一直爬）
        if len(self.points) <= 1 or self._total - self._travelled <= RUN_SNAP:
            if self.points:
                self.target = self.points[-1]
            self.points = []
            self.mode = self.IDLE
            self._travelled = self._total
        return self.target

    def visible(self):
        """还没被吃掉的线，用来画。"""
        return [(int(round(p[0])), int(round(p[1]))) for p in self.points]


@dataclass
class ArmPose:
    """一帧算出来的机械臂姿态（点都是屏幕像素坐标，示意图按段长等比缩放）。"""

    base: tuple
    elbow: tuple
    wrist: tuple           # 机械臂自己的腕点（够不到时停在极限距离上）
    target: tuple          # 机械臂瞄的点（轨迹上的点，或者默认停靠点）
    grip_dir: tuple        # 夹子朝向 = 小臂方向（夹子固定顺着臂）
    shoulder: float        # 带符号基座角，-180~180
    elbow_angle: float     # 肘内侧夹角
    wrist_angle: float     # 小臂与夹子的夹角（夹子固定顺着臂，恒为 clamp(180) = 160）
    pinch: float           # 拇指—食指夹角
    side: int              # +1 右撇、-1 左撇
    reach: float           # 目标距离 / 两段总长，>1 就是够不到
    seg: float             # 每段连杆在画面里的像素长度（示意图换算用）
    trail: list = field(default_factory=list)  # 还没被吃掉的黄线（画面坐标）
    mode: str = "idle"     # idle / draw / travel / run
    stale: bool = False    # 手已经丢了，这是上一帧留下来的姿态


class SceneState:
    def __init__(self):
        self.hand_points = LandmarkSmoother(KALMAN_Q_PIXEL, KALMAN_R_PIXEL, dims=2, integer=True,
                                            seed_deadband=LANDMARK_SEED_DEADBAND)
        self.pen_xy = LandmarkSmoother(PEN_KALMAN_Q, PEN_KALMAN_R,
                                       seed_deadband=PEN_SEED_DEADBAND)
        self.hand = PointHold()
        self.ok = OkGesture()
        self.path = ArmPath()
        self.target = None         # 机械臂现在瞄的点（上一帧算出来的）
        self.fist_streak = 0       # 连续认到几帧握拳
        self.shoulder_angle = JointTrack(clamp=clamp_shoulder)
        self.elbow_angle = JointTrack()
        self.wrist_angle = JointTrack()
        self.pinch_angle = HoldValue()
        self.side = 1              # 当前手肘朝哪边：+1 右、-1 左
        self.last_wrist = None     # 上一帧的手腕，用来在两只手之间保持连续
        self.hand_stamp = 0.0      # 最近一次真正认出手的时间
        self.robot = None          # 最新一帧的机械臂姿态（给示意图用）


class SerialJsonSender:
    """把角度按 JSON 一行发到串口，同时 print 到控制台。

    - 每秒最多发 SERIAL_SEND_HZ 次，值四舍五入到 0.1°
    - JSON_KEYS 里任意一个角度是 None 就跳过这一帧，不发半截数据
    - 串口打开失败或写失败只提示一次，之后每 2 秒自动重试（插拔 USB 也能恢复）
    """

    def __init__(self, port=SERIAL_PORT, baud=SERIAL_BAUD, hz=SERIAL_SEND_HZ, keys=JSON_KEYS):
        self.port = port
        self.baud = baud
        self.interval = 1.0 / max(hz, 0.1)
        self.keys = keys
        self.enabled = serial is not None
        self._serial = None
        self._last_send = 0.0
        self._next_try = 0.0
        self._last_error = ""
        if not self.enabled:
            print("[串口] 没装 pyserial，只打印 JSON 不发串口（pip install pyserial）")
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

    def send(self, now, **values):
        if now - self._last_send < self.interval:
            return
        if any(values.get(key) is None for key in self.keys):
            return
        self._last_send = now

        payload = {key: round(float(values[key]), 1) for key in self.keys}
        line = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
        print(line, flush=True)
        self._write(line + "\n")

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
        self._close()


def hand_span(points):
    """腕到中指根的距离，用来估手心大小（约等于哪只手离镜头更近）。"""
    return math.dist(points[WRIST], points[MIDDLE_MCP])


def pick_hand(hand_points, handedness, last_wrist, switch_radius):
    """挑一只要跟随的手。

    指定了 HAND_SIDE 就只认那个标签；否则优先选离上一次手腕最近的那只
    （画面里两只手时不会来回跳），离得都远就选手心最大、离镜头最近的那只。
    """
    if not hand_points:
        return None
    if HAND_SIDE:
        for i, categories in enumerate(handedness):
            if categories and categories[0].category_name == HAND_SIDE:
                return i
    if last_wrist is not None:
        best = min(range(len(hand_points)),
                   key=lambda i: math.dist(hand_points[i][WRIST], last_wrist))
        if math.dist(hand_points[best][WRIST], last_wrist) <= switch_radius:
            return best
    return max(range(len(hand_points)), key=lambda i: hand_span(hand_points[i]))


def choose_side(target, base, previous, hysteresis):
    """目标在基座中线的哪一边：+1 右、-1 左。

    中线附近留一段迟滞（hysteresis，像素），目标在线上抖也不会来回翻；
    ELBOW_MIRROR = False 时永远返回 +1，手臂就只在一边，不翻。
    """
    if not ELBOW_MIRROR:
        return 1
    dx = target[0] - base[0]
    if previous > 0:
        return -1 if dx < -hysteresis else 1
    return 1 if dx > hysteresis else -1


def arm_from_angles(base, shoulder_deg, elbow_deg, seg_len, side=1):
    """正解：由（已经限幅、平滑过的）肩角肘角算出肘、腕的位置。

    这样画面上的臂就是“发出去的那两个角度真的会长成什么样”，跟数字、跟舵机是同一套。
    """
    upper = math.radians(-shoulder_deg)                       # 画面 y 向下，肩角取反
    fore = upper - side * math.radians(180.0 - elbow_deg)     # 小臂比大臂折了 (180-肘角)
    elbow = (base[0] + seg_len * math.cos(upper), base[1] + seg_len * math.sin(upper))
    wrist = (elbow[0] + seg_len * math.cos(fore), elbow[1] + seg_len * math.sin(fore))
    return elbow, wrist


def solve_arm(base, target, seg_len, side):
    """二连杆逆运动学：给定基座和目标点，算出手肘、腕点和两个关节角。

    两段都是 seg_len，side = +1 手肘右撇、-1 左撇（镜像）。
    返回 (elbow, wrist, shoulder_deg, elbow_deg, reach)：
      wrist     机械臂的腕点（够不到时落在极限距离上，和 target 不重合）
      shoulder  带符号基座角，0° = 基座正右方、逆时针为正；已夹进 [JOINT_MIN, JOINT_MAX]
      elbow     肘内侧夹角，180° = 伸直；已夹进 [JOINT_MIN, JOINT_MAX]
      reach     目标距离 / 两段总长，>1 表示够不到
    """
    dx = target[0] - base[0]
    dy = target[1] - base[1]
    dist = math.hypot(dx, dy)
    span = 2.0 * seg_len
    reach = dist / span if span > 1e-9 else 0.0

    # 夹到够得着的范围里：太近会抖，太远就伸直（不打到 180° 的奇异点）
    d = min(max(dist, span * REACH_MIN_RATIO), span * REACH_MAX_RATIO)
    alpha = math.acos(max(-1.0, min(1.0, d / span)))  # 连杆与「基座→目标」连线的夹角
    phi = math.atan2(dy, dx) if dist > 1e-6 else -math.pi / 2.0  # 屏幕坐标，y 向下

    upper = phi + side * alpha   # 大臂方向（side 换号就是镜像翻转）
    fore = phi - side * alpha    # 小臂方向

    # 肩角限位：超了就整条臂绕着基座转到限位上（连杆长度不变，所以姿势还是真的）
    shoulder_deg = clamp_shoulder(-math.degrees(upper))
    upper = math.radians(-shoulder_deg)
    fore = upper - side * 2.0 * alpha

    elbow = (base[0] + seg_len * math.cos(upper),
             base[1] + seg_len * math.sin(upper))
    wrist = (elbow[0] + seg_len * math.cos(fore),
             elbow[1] + seg_len * math.sin(fore))

    elbow_deg = clamp_joint(math.degrees(math.pi - 2.0 * alpha))
    return elbow, wrist, shoulder_deg, elbow_deg, reach


def home_target(base, seg_len):
    """还没画过线时手臂停的地方：基座正上方。"""
    return (float(base[0]), base[1] - 2.0 * seg_len * HOME_REACH_RATIO)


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


def dashed(frame, p1, p2, color, width=1):
    """画一条虚线（OpenCV 没有现成的）。"""
    x1, y1 = p1
    x2, y2 = p2
    steps = max(2, int(math.hypot(x2 - x1, y2 - y1) / 10))
    for i in range(0, steps, 2):
        a = (x1 + (x2 - x1) * i / steps, y1 + (y2 - y1) * i / steps)
        b = (x1 + (x2 - x1) * (i + 1) / steps, y1 + (y2 - y1) * (i + 1) / steps)
        cv2.line(frame, ip(a), ip(b), color, width, cv2.LINE_AA)


def draw_angle(frame, vertex, p1, p2, value, radius=ARC_RADIUS, gap=LABEL_GAP,
               color=ARC_COLOR, limit=None, center=None, text=None):
    """在顶点画角度弧 + 数字；limit 用于封顶显示（弧也只扫到 limit）。"""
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
    if delta < 0:
        a1, a2, delta = a2, a1, -delta
    sweep = abs(delta) if limit is None else min(abs(delta), limit)

    cv2.ellipse(frame, ip(vertex), (radius, radius), 0, a1, a1 + sweep, color, 1, cv2.LINE_AA)

    if center is None:
        mid = math.radians(a1 + sweep / 2.0)
        center = (
            int(vertex[0] + math.cos(mid) * (radius + gap)),
            int(vertex[1] + math.sin(mid) * (radius + gap)),
        )
    put_label(frame, text if text is not None else f"{value:.0f}", center, color=color)


def draw_base(frame, base):
    """标出机械臂基座的位置。OpenCV 画不了中文，屏上文字一律用英文。"""
    cv2.circle(frame, base, 9, ARM_COLOR, 1, cv2.LINE_AA)
    cv2.circle(frame, base, 4, JOINT_COLOR, -1, cv2.LINE_AA)
    cv2.line(frame, (base[0] - 26, base[1]), (base[0] + 26, base[1]), (90, 90, 90), 1, cv2.LINE_AA)
    put_label(frame, "BASE", (base[0] - 56, base[1] + 22), color=(150, 150, 150))


def draw_flip_line(frame, base):
    """中线（翻转线）：目标一过这条线，整条手臂就镜像翻到另一边。"""
    if not ELBOW_MIRROR:
        return
    h = frame.shape[0]
    dashed(frame, (base[0], 0), (base[0], h - 1), MIDLINE_COLOR)
    put_label(frame, "MIRROR", (base[0] + 44, 22), color=(150, 150, 150))


def draw_trail(frame, points, pen=None):
    """把还没被吃掉的那截黄线画出来；pen 是当前笔尖。"""
    if len(points) >= 2:
        cv2.polylines(frame, [np.array(points, np.int32)], False, TRAIL_COLOR, 3, cv2.LINE_AA)
    if pen is not None:
        cv2.circle(frame, ip(pen), PEN_RADIUS, TRAIL_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, ip(pen), PEN_RADIUS + 4, TRAIL_COLOR, 1, cv2.LINE_AA)


def draw_hand_skeleton(frame, points, pinched, fresh=True):
    """把模型看到的 21 个关节点连成手骨架，画在摄像头上。

    一眼能看出模型到底“抓到”了什么，也就知道捏合为什么判成这样：
      - 绿色骨架 + 关节点；这一帧没认到手（正沿用上一帧的点）是暗绿
      - 中指/无名指/小指的末节：蜷着的画成红色（OK 要求这三根都直着，红的就是不合格的那根）
      - 拇指尖—食指尖拉一根线：捏住了是黄绿、没捏上是洋红
    """
    if not points or len(points) < 21:
        return
    bone = HAND_COLOR if fresh else HAND_STALE_COLOR
    for a, b in HAND_BONES:
        cv2.line(frame, ip(points[a]), ip(points[b]), bone, HAND_BONE_WIDTH, cv2.LINE_AA)
    for tip, pip in CURLED_FINGERS:
        if not finger_extended(points, tip, pip):
            cv2.line(frame, ip(points[pip]), ip(points[tip]), HAND_CURLED_COLOR,
                     HAND_BONE_WIDTH + 1, cv2.LINE_AA)
    for i, p in enumerate(points):
        radius = 5 if i == WRIST else (4 if i in FINGERTIPS else 3)
        cv2.circle(frame, ip(p), radius, bone, -1, cv2.LINE_AA)
    # 捏合那根线：一眼看出差多少
    ok_colour = HAND_PINCH_ON_COLOR if pinched else HAND_PINCH_OFF_COLOR
    cv2.line(frame, ip(points[THUMB_TIP]), ip(points[INDEX_TIP]), ok_colour, 2, cv2.LINE_AA)


def draw(frame, hand_landmarks, handedness, state, now):
    h, w = frame.shape[:2]
    base = (int(BASE_ANCHOR[0] * w), int(BASE_ANCHOR[1] * h))
    seg = h * SEGMENT_HEIGHT_RATIO

    # ---- 手：这一帧认不出来就短暂沿用上一帧的点，再过卡尔曼 ----
    hand_points = [to_points(hand, w, h) for hand in hand_landmarks]
    index = pick_hand(hand_points, handedness, state.last_wrist, HAND_SWITCH_RADIUS * w)
    fresh = hand_points[index] if index is not None else None
    if fresh is not None:
        fresh = state.hand_points.apply("hand", fresh, now)
        state.hand_stamp = now
        state.last_wrist = fresh[WRIST]
    hand = state.hand.update(fresh, now)

    # ---- 手势：OK = 画线（机械臂不动），握拳 = 打断 + 清空 ----
    # 手势用未平滑的原始点判断（松手/握拳要立刻生效），画线用平滑后的点（线更顺）
    gesture_points = hand_points[index] if index is not None else hand

    fist = is_fist(gesture_points)
    state.fist_streak = state.fist_streak + 1 if fist else 0
    if state.fist_streak == FIST_FRAMES:
        state.path.clear()          # 握拳：立刻停下走过的动作，轨迹也清掉

    ok = state.ok.update(gesture_points)
    pen = None
    if hand:
        pen = ((hand[THUMB_TIP][0] + hand[INDEX_TIP][0]) / 2.0,
               (hand[THUMB_TIP][1] + hand[INDEX_TIP][1]) / 2.0)
        pen = state.pen_xy.apply("pen", [pen], now)[0]   # 画线用笔尖再平滑一层

    # 手骨架：21 个关节点全画出来（暗绿 = 这一帧没认到手、正沿用上一帧的点）
    draw_hand_skeleton(frame, hand, ok, fresh=index is not None)

    if ok and pen is not None:
        if state.path.mode == ArmPath.DRAW:
            state.path.add(pen)                 # 捏着 = 接着画
        elif state.path.mode == ArmPath.IDLE:
            state.path.begin(pen, now)          # 捏一下 = 起笔
        # TRAVEL / RUN：机械臂还没走完，这一下捏合不理会（没动完不许画）
    elif state.path.mode == ArmPath.DRAW:
        state.path.finish(now)                  # 松开 = 这一笔交卷，机械臂开始跟

    draw_flip_line(frame, base)
    draw_base(frame, base)

    # ---- 机械臂的目标：赶路 / 沿线走（画的时候保持不动）----
    target = state.path.advance(now, state.target)
    if target is None:
        target = home_target(base, seg)
    state.target = target

    side = choose_side(target, base, state.side, FLIP_HYSTERESIS * w)
    state.side = side
    elbow, arm_wrist, shoulder_deg, elbow_deg, reach = solve_arm(base, target, seg, side)

    # 三个角：卡尔曼平滑 + 夹到 20~160（限位在 solve_arm / JointTrack 里都做了）
    shoulder_value = state.shoulder_angle.update(shoulder_deg, now)
    elbow_value = state.elbow_angle.update(elbow_deg, now)
    wrist_value = state.wrist_angle.update(clamp_joint(WRIST_ALIGN), now)

    # 画出来的臂按“平滑+限幅之后”的两个角度正解——跟数字、跟舵机是同一套姿势
    if shoulder_value is not None and elbow_value is not None:
        elbow, arm_wrist = arm_from_angles(base, shoulder_value, elbow_value, seg, side)
    # 够不到、或者被关节限位卡住了：腕点就离目标点有距离
    limited = math.dist(arm_wrist, target) > max(8.0, seg * 0.06)

    # 夹子固定顺着小臂——不跟线的方向转，所以腕角恒定（限位后是 160），不会出现过头的钝角
    grip = unit((arm_wrist[0] - elbow[0], arm_wrist[1] - elbow[1])) or (0.0, -1.0)
    grip_tip = (arm_wrist[0] + grip[0] * seg * 0.3, arm_wrist[1] + grip[1] * seg * 0.3)

    pinch_raw = angle_at(hand[WRIST], hand[THUMB_TIP], hand[INDEX_TIP]) if hand else None
    pinch_value = state.pinch_angle.update(
        None if pinch_raw is None else min(PINCH_LIMIT, max(0.0, pinch_raw)), now
    )

    elbow_px, wrist_px = ip(elbow), ip(arm_wrist)

    # 连杆
    cv2.line(frame, base, elbow_px, ARM_COLOR, 2, cv2.LINE_AA)
    cv2.line(frame, elbow_px, wrist_px, ARM_COLOR, 2, cv2.LINE_AA)
    cv2.circle(frame, elbow_px, 4, JOINT_COLOR, -1, cv2.LINE_AA)
    cv2.circle(frame, wrist_px, 4, JOINT_COLOR, -1, cv2.LINE_AA)

    # 夹子：顺着小臂（腕关节不动，只是把它画出来）
    cv2.arrowedLine(frame, wrist_px, ip(grip_tip), GRIP_COLOR, 2, cv2.LINE_AA, tipLength=0.35)

    # 黄线画在连杆上面，保证一眼能看到（走过的部分已经没了）
    draw_trail(frame, state.path.visible(), pen if state.path.mode == ArmPath.DRAW else None)

    if reach > 1.0 or limited:
        # 够不到 / 被限位卡住：机械臂停在极限位置，目标点和它之间拉一条虚线
        dashed(frame, wrist_px, target, TARGET_COLOR)
    cv2.drawMarker(frame, ip(target), TARGET_COLOR, cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

    # 角：基座 / 肘（腕角是常数，只在示意图的数字里显示，画个半圆弧太占地方）
    draw_angle(frame, base, (base[0] + 150, base[1]), elbow_px, shoulder_value,
               radius=40, gap=18,
               text=None if shoulder_value is None else f"S {shoulder_value:+.0f}")
    draw_angle(frame, elbow_px, base, wrist_px, elbow_value, radius=28, gap=16,
               text=None if elbow_value is None else f"E {elbow_value:.0f}")

    # 记下这一帧的姿态，供示意图窗口使用
    state.robot = ArmPose(
        base=base, elbow=elbow, wrist=arm_wrist, target=target, grip_dir=grip,
        shoulder=shoulder_value, elbow_angle=elbow_value,
        wrist_angle=wrist_value, pinch=pinch_value,
        side=side, reach=reach, seg=seg,
        trail=state.path.visible(), mode=state.path.mode,
        stale=now - state.hand_stamp > HOLD_SECONDS,
    )

    status = {
        ArmPath.DRAW: "DRAW",
        ArmPath.TRAVEL: "MOVING",
        ArmPath.RUN: "MOVING",
    }.get(state.path.mode, "IDLE")
    if ok and state.path.busy:
        status += " LOCK"       # 想画，但机械臂还没走完
    if limited:
        status += " LIMIT"      # 被 20~160 的关节限位卡住了
    status_color = {
        ArmPath.DRAW: TRAIL_COLOR,
        ArmPath.TRAVEL: GRIP_COLOR,
        ArmPath.RUN: GRIP_COLOR,
    }.get(state.path.mode, (150, 150, 150))
    pinch_text = "--" if state.ok.ratio > 2.0 else f"{state.ok.ratio:.2f}"
    put_label(
        frame,
        f"{status}   ROBOT {'R' if side > 0 else 'L'}   REACH {min(reach, 9.99) * 100:.0f}%"
        f"   P {pinch_text}",
        (230, 26),
        color=status_color,
    )


def render_prediction(pose):
    """白底示意图：基座在原点，横轴是 0°，竖直虚线是中线（翻转线）。

    黄线是还没被吃掉的那截轨迹，夹子固定顺着小臂；两段连杆按真实画面里的位置
    等比缩放画出来，所以示意图和摄像头里的姿势完全一致。
    """
    canvas = np.full((PREDICT_H, PREDICT_W, 3), 255, np.uint8)

    # 网格
    for x in range(0, PREDICT_W, 40):
        cv2.line(canvas, (x, 0), (x, PREDICT_H), (238, 238, 238), 1)
    for y in range(0, PREDICT_H, 40):
        cv2.line(canvas, (0, y), (PREDICT_W, y), (238, 238, 238), 1)

    ox, oy = PREDICT_ORIGIN
    axis_color = (120, 120, 120)
    # 横轴 = 基座 0° 方向
    cv2.arrowedLine(canvas, (8, oy), (PREDICT_W - 8, oy), axis_color, 1, cv2.LINE_AA, tipLength=0.012)
    cv2.putText(canvas, "0 deg", (PREDICT_W - 62, oy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, axis_color, 1, cv2.LINE_AA)
    # 中线：ELBOW_MIRROR 打开时，目标点过这条线 -> 整条手臂翻到另一边
    for y in range(0, PREDICT_H, 16):
        cv2.line(canvas, (ox, y), (ox, min(PREDICT_H - 1, y + 8)), (206, 206, 206), 1, cv2.LINE_AA)
    cv2.putText(canvas, "MIRROR" if ELBOW_MIRROR else "CENTER", (ox + 6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
    cv2.circle(canvas, (ox, oy), 4, (60, 60, 60), -1, cv2.LINE_AA)
    cv2.putText(canvas, "BASE", (ox - 54, oy + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)

    if pose is None:
        cv2.putText(canvas, "waiting ...", (ox + 20, oy - 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 140), 1, cv2.LINE_AA)
        return canvas

    # 画面像素 → 示意图像素（等比，y 都朝下，姿势和摄像头里一模一样）
    scale = SEGMENT_LEN / pose.seg if pose.seg > 1e-9 else 1.0

    def m(point):
        return (ox + (point[0] - pose.base[0]) * scale,
                oy + (point[1] - pose.base[1]) * scale)

    base_m, elbow_m, wrist_m = m(pose.base), m(pose.elbow), m(pose.wrist)

    # 够不到：把目标点画成空心圈，再用虚线连到机械臂腕点
    if pose.reach > 1.0:
        target_m = m(pose.target)
        dashed(canvas, wrist_m, target_m, (0, 150, 255))
        cv2.circle(canvas, ip(target_m), 7, (0, 150, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(canvas, ip(target_m), (0, 150, 255), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
    else:
        cv2.drawMarker(canvas, ip(m(pose.target)), (0, 150, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

    # 大臂、小臂
    cv2.line(canvas, ip(base_m), ip(elbow_m), (60, 160, 60), 3, cv2.LINE_AA)
    cv2.line(canvas, ip(elbow_m), ip(wrist_m), (60, 160, 60), 3, cv2.LINE_AA)

    # 夹子：默认方向 = 线的方向
    grip = pose.grip_dir or (0.0, -1.0)
    grip_len = SEGMENT_LEN * GRIP_LENGTH_RATIO
    hand_end = (wrist_m[0] + grip[0] * grip_len, wrist_m[1] + grip[1] * grip_len)
    cv2.line(canvas, ip(wrist_m), ip(hand_end), (190, 160, 30), 3, cv2.LINE_AA)

    pinch = pose.pinch if pose.pinch is not None else 0.0
    jaw_dir = math.degrees(math.atan2(grip[1], grip[0]))
    open_angle = max(JAW_MIN_OPEN, pinch)
    for sign in (1, -1):
        ang = math.radians(jaw_dir + sign * open_angle / 2.0)
        tip = (hand_end[0] + math.cos(ang) * JAW_LEN,
               hand_end[1] + math.sin(ang) * JAW_LEN)
        cv2.line(canvas, ip(hand_end), ip(tip), (200, 90, 200), 2, cv2.LINE_AA)

    # 黄线（还没被吃掉的那截）画在连杆上面，不然会被夹子那一段挡住
    if len(pose.trail) >= 2:
        cv2.polylines(canvas, [np.array([m(p) for p in pose.trail], np.int32)],
                      False, TRAIL_COLOR_PAPER, 3, cv2.LINE_AA)

    for p in (base_m, elbow_m, wrist_m):
        cv2.circle(canvas, ip(p), 4, (30, 30, 200), -1, cv2.LINE_AA)
    cv2.circle(canvas, ip(hand_end), 3, (190, 160, 30), -1, cv2.LINE_AA)

    # 文字：四个角度 + 翻到哪一边 + 够不够得着
    def fmt(value, tag, signed=False):
        if value is None:
            return f"{tag} --"
        return f"{tag} {value:+.0f}" if signed else f"{tag} {value:.0f}"

    info = "   ".join((
        fmt(pose.shoulder, "S", True),
        fmt(pose.elbow_angle, "E"),
        fmt(pose.wrist_angle, "W"),
        fmt(pose.pinch, "P"),
    ))
    cv2.putText(canvas, info, (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"SIDE {'R' if pose.side > 0 else 'L'}    REACH {pose.reach * 100:.0f}%"
                        f"    SPEED {RUN_SPEED:.0f}px/s",
                (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1, cv2.LINE_AA)
    hint = {
        ArmPath.DRAW: ("DRAWING - arm waits for you to let go", (0, 140, 220)),
        ArmPath.TRAVEL: ("GOING TO THE START OF THE LINE", (0, 140, 220)),
        ArmPath.RUN: ("FOLLOWING THE LINE - drawing locked", (0, 140, 220)),
    }.get(pose.mode)
    if hint is not None:
        cv2.putText(canvas, hint[0], (14, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, hint[1], 1, cv2.LINE_AA)
    elif pose.stale:
        cv2.putText(canvas, "NO HAND - holding last pose", (14, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 200), 1, cv2.LINE_AA)

    return canvas


def main():
    if not HAND_MODEL.is_file():
        raise SystemExit(f"缺少模型文件: {HAND_MODEL}")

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
    cv2.namedWindow(CAMERA_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(CAMERA_WINDOW, w * scale, h * scale)
    cv2.namedWindow(PREDICT_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(PREDICT_WINDOW, PREDICT_W, PREDICT_H)

    state = SceneState()
    # 串口号可以用命令行临时覆盖：python main_window.py COM30
    port = sys.argv[1] if len(sys.argv) > 1 else SERIAL_PORT
    sender = SerialJsonSender(port=port)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if MIRROR:
                # 先翻转再识别：手部关键点、画线、机械臂全都在翻转后的画面上
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int(time.perf_counter() * 1000)

            hand_result = hands.detect_for_video(image, ts)

            now = time.perf_counter()
            draw(
                frame,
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
                run=1.0 if state.path.busy else 0.0,
            )

            cv2.imshow(CAMERA_WINDOW, frame)
            cv2.imshow(PREDICT_WINDOW, render_prediction(state.robot))

            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        hands.close()
        sender.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()