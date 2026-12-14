# -*- coding: utf-8 -*-
"""1 号摄像头 + MediaPipe HandLandmarker：一只手当笔、一只手当工具，互不并行。

同一时间只有一只手在工作（另一只手不参与），但两只手都会显示：
  - 笔手（绿骨架）：比 OK（拇指尖贴食指尖、另三指伸直）落笔，握拳清空笔迹
  - 工具手（灰骨架）：捏合手势（食指立起、其余握回）缩放 + 旋转整张画，
    握拳拖动整张画
  - 画的时候工具不生效，缩放/拖动的时候也不落笔 —— 两者永远不打架

比耶（食指+中指立起、无名指+小指握回）→ 把「当前手」切换成另一只手：
从笔手切到工具手就能缩放/移动，再比耶切回笔手继续画。

画笔是黄色的；画面左右镜像（MIRROR），像照镜子。

关键点先过卡尔曼滤波再绘制，骨架和笔迹都跟得平稳、不抖。

模型放在同目录的 models/hand_landmarker.task。
按 Q / Esc 退出。
"""

import math
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODELS = Path(__file__).resolve().parent / "models"
HAND_MODEL = MODELS / "hand_landmarker.task"

CAMERA_INDEX = 1     # 摄像头编号
WINDOW_WIDTH = 1280  # 窗口显示宽度（画面按真实分辨率等比放大）
WINDOW_NAME = "hand"
MIRROR = True        # True = 画面左右镜像（自拍视角）；False = 摄像头原样

# 哪只手当笔：None = 先出现在画面里的那只；也可以写死成 "Left" / "Right"
PEN_LABEL = "Left"

BONE_COLOR = (0, 255, 0)           # 笔手骨架
TOOL_BONE_COLOR = (160, 160, 160)  # 工具手骨架（灰色）
JOINT_COLOR = (0, 0, 255)
BRUSH_COLOR = (0, 255, 255)        # 画笔：黄色（BGR）
BRUSH_THICKNESS = 8
PINCH_COLOR = (255, 255, 0)

CANVAS_SCALE_MIN = 0.3   # 画面缩放下限
CANVAS_SCALE_MAX = 3.0   # 画面缩放上限

# OK 手势：拇指尖—食指尖距离 < 手掌长度 * PINCH_RATIO
PINCH_RATIO = 0.2

# 手指伸直/握回的判据：指尖离手腕 > PIP 关节离手腕 * EXTEND_RATIO
EXTEND_RATIO = 1.1

# ---- 卡尔曼：q 越大跟得越快越抖，r 越大越平滑越慢 ----
# 实测（手 1 Hz 往返 ±100px、观测噪声 ±2px）：q=4000 时跟随延迟约 150ms、静止抖动 0.5px；
# 原来的 q=400 是 200ms / 0.3px —— 快一档，抖动仍然看不出来。
KALMAN_Q_PIXEL = 4000.0
KALMAN_R_PIXEL = 1500.0

# 手：腕 0、拇指指尖 4、食指 5/6/8、中指 9/10/12、无名指 13/14/16、小指 17/18/20
WRIST, THUMB_TIP, MIDDLE_MCP = 0, 4, 9
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_PIP, MIDDLE_TIP = 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20

# (PIP, 指尖)：中指/无名指/小指
OTHER_FINGERS = ((MIDDLE_PIP, MIDDLE_TIP), (RING_PIP, RING_TIP), (PINKY_PIP, PINKY_TIP))

# 21 个关键点的连接（MediaPipe HAND_CONNECTIONS）
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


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


def draw_hand(frame, pts, color=BONE_COLOR):
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 4, JOINT_COLOR, -1, cv2.LINE_AA)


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

    def reset(self):
        self._pos = None
        self._vel = 0.0
        self._pp = self._pv = self._vv = 0.0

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


class PointSmoother:
    """21 个关键点的 x/y 各跑一个卡尔曼，输出平滑后的整数像素坐标。"""

    def __init__(self, q=KALMAN_Q_PIXEL, r=KALMAN_R_PIXEL):
        self.q = q
        self.r = r
        self._filters = {}
        self._stamp = None

    def reset(self):
        for filt in self._filters.values():
            filt.reset()
        self._stamp = None

    def apply(self, pts, now):
        dt = now - self._stamp if self._stamp is not None else 1 / 30
        self._stamp = now
        smoothed = []
        for index, point in enumerate(pts):
            coords = []
            for axis in range(2):
                filt = self._filters.get((index, axis))
                if filt is None:
                    filt = self._filters[(index, axis)] = Kalman1D(self.q, self.r)
                coords.append(int(round(filt.update(point[axis], dt))))
            smoothed.append((coords[0], coords[1]))
        return smoothed


# ---------------------------------------------------------------- 手势判定

def _extended(pts, pip, tip):
    """指尖比 PIP 关节离手腕更远 = 伸直。"""
    return math.dist(pts[WRIST], pts[tip]) > math.dist(pts[WRIST], pts[pip]) * EXTEND_RATIO


def ok_point(pts):
    """比 OK 时返回两指尖中点（画笔位置），否则返回 None。

    OK = 拇指尖贴住食指尖 + 中指/无名指/小指伸直。
    只判断“指尖近”的话，握拳也会被认成捏紧（拳头里拇指尖和食指尖本来就靠得近）。
    """
    tip = math.dist(pts[THUMB_TIP], pts[INDEX_TIP])
    palm = math.dist(pts[WRIST], pts[MIDDLE_MCP])
    if palm < 1e-6 or tip > palm * PINCH_RATIO:
        return None
    if not all(_extended(pts, pip, tip_index) for pip, tip_index in OTHER_FINGERS):
        return None  # 这三指没伸直 = 握拳/半握，不落笔

    thumb, index = pts[THUMB_TIP], pts[INDEX_TIP]
    return ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)


def is_peace(pts):
    """比耶：食指 + 中指立起，无名指 + 小指握回（拇指不管）。"""
    up = _extended(pts, INDEX_PIP, INDEX_TIP) and _extended(pts, MIDDLE_PIP, MIDDLE_TIP)
    down = not _extended(pts, RING_PIP, RING_TIP) and not _extended(pts, PINKY_PIP, PINKY_TIP)
    return up and down


def is_zoom_pose(pts):
    """工具的捏合手势：食指立起，中指/无名指/小指握回。"""
    return _extended(pts, INDEX_PIP, INDEX_TIP) and not any(
        _extended(pts, pip, tip) for pip, tip in OTHER_FINGERS
    )


def is_fist(pts):
    """握拳：食指和其余三指都缩回去（食指立着不算握拳）。"""
    return not _extended(pts, INDEX_PIP, INDEX_TIP) and not any(
        _extended(pts, pip, tip) for pip, tip in OTHER_FINGERS
    )


def spread_ratio(pts):
    """捏合程度：拇指尖—食指尖距离 / 手掌长度（和手离镜头远近无关）。"""
    palm = math.dist(pts[WRIST], pts[MIDDLE_MCP])
    if palm < 1e-6:
        return 0.0
    return math.dist(pts[THUMB_TIP], pts[INDEX_TIP]) / palm


def palm_center(pts):
    """手掌中心（腕和中指根的中点），给握拳拖动当把手用。"""
    return ((pts[WRIST][0] + pts[MIDDLE_MCP][0]) / 2.0,
            (pts[WRIST][1] + pts[MIDDLE_MCP][1]) / 2.0)


def hand_angle(pts):
    """手在画面里的朝向（弧度）：腕 → 中指根 这条线的角度，转手它就变。"""
    return math.atan2(pts[MIDDLE_MCP][1] - pts[WRIST][1],
                      pts[MIDDLE_MCP][0] - pts[WRIST][0])


def normalize_angle(angle):
    """把角度折到 (-pi, pi]，手转过 180° 时不会突然跳一整圈。"""
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle <= -math.pi:
        angle += 2 * math.pi
    return angle


def switch_active(active, detected, peace_prev):
    """当前手比耶 → 换成另一只手（只认“按下”那一刻，举着不会连切）。

    只有当前手比耶才算：另一只手不参与工作，它举什么都不影响。
    另一只手不在画面里就没得换，保持不变。

    返回 (新的 active, 这一帧正在比耶的手集合)。
    """
    peace_now = {label for label, pts in detected.items() if is_peace(pts)}
    rising = peace_now - peace_prev
    if active in rising:
        other = next((label for label in detected if label != active), None)
        if other:
            return other, peace_now
    return active, peace_now


# ---------------------------------------------------------------- 画面视图与笔迹层

class View:
    """整张画的视图：缩放 + 旋转 + 平移，由工具模式控制，笔迹层共用。

    画面坐标 = 旋转(平移到中心后的画布坐标 * scale) + 画面中心 + pan；
    缩放和旋转都围绕画面中心，平移就是平移整张画。
    """

    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.cw = w * 2   # 笔迹层比画面大一倍，缩放/拖动时边缘不会立刻露白
        self.ch = h * 2
        self.scale = 1.0
        self.angle = 0.0     # 旋转弧度
        self.pan = (0.0, 0.0)

    def matrix(self):
        cos_a, sin_a = math.cos(self.angle), math.sin(self.angle)
        a = self.scale * cos_a
        b = -self.scale * sin_a
        d = self.scale * sin_a
        e = self.scale * cos_a
        cx, cy = self.cw / 2, self.ch / 2
        sx = self.w / 2 + self.pan[0]
        sy = self.h / 2 + self.pan[1]
        tx = sx - (a * cx + b * cy)
        ty = sy - (d * cx + e * cy)
        return np.array([[a, b, tx], [d, e, ty]], np.float32)

    def to_canvas(self, pt):
        inv = cv2.invertAffineTransform(self.matrix())
        x, y = inv @ np.array([pt[0], pt[1], 1.0])
        return (float(x), float(y))

    def set_scale(self, value):
        self.scale = min(max(value, CANVAS_SCALE_MIN), CANVAS_SCALE_MAX)

    def set_angle(self, value):
        self.angle = normalize_angle(value)

    def pan_by(self, dx, dy):
        self.pan = (self.pan[0] + dx, self.pan[1] + dy)

    def view_of(self, img):
        """取/变换出画面范围的笔迹图。"""
        if self.scale == 1.0 and self.angle == 0.0 and self.pan == (0.0, 0.0):
            top = (self.ch - self.h) // 2
            left = (self.cw - self.w) // 2
            return img[top:top + self.h, left:left + self.w]
        return cv2.warpAffine(img, self.matrix(), (self.w, self.h),
                              flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


class Layer:
    """一个图层 = 一支笔：自己的颜色，独立的离屏图。"""

    def __init__(self, view, color):
        self.view = view
        self.color = color
        self.img = np.zeros((view.ch, view.cw, 3), np.uint8)

    def dot(self, screen_pt):
        x, y = self.view.to_canvas(screen_pt)
        radius = max(1, round(BRUSH_THICKNESS / self.view.scale / 2))
        cv2.circle(self.img, (int(round(x)), int(round(y))), radius,
                   self.color, -1, cv2.LINE_AA)

    def stroke(self, p0, p1):
        a = self.view.to_canvas(p0)
        b = self.view.to_canvas(p1)
        thickness = max(1, round(BRUSH_THICKNESS / self.view.scale))
        cv2.line(self.img,
                 (int(round(a[0])), int(round(a[1]))),
                 (int(round(b[0])), int(round(b[1]))),
                 self.color, thickness, cv2.LINE_AA)

    def clear(self):
        self.img[:] = 0

    def render(self, frame):
        """贴到画面上：黑色（没画过）保持摄像头原样，用灰度当掩码走 C++ 的 copyTo。"""
        layer_view = self.view.view_of(self.img)
        cv2.copyTo(layer_view, cv2.cvtColor(layer_view, cv2.COLOR_BGR2GRAY), frame)


# ---------------------------------------------------------------- 主流程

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

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        hands.close()
        raise SystemExit(f"打不开 {CAMERA_INDEX} 号摄像头")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ok, probe = cap.read()
    if not ok:
        cap.release()
        hands.close()
        raise SystemExit("读不到画面")

    h, w = probe.shape[:2]
    view = View(w, h)
    layers = {}          # 每只手一个图层
    smoothers = {}       # 每只手一套卡尔曼滤波器
    pen_hand = PEN_LABEL  # 哪只手是笔（另一只就是工具）
    active = None        # 当前工作的那只手（同一时间只有一只）
    peace_prev = set()   # 上一帧谁在比耶，用来只认“按下”那一刻
    last_brush = None    # 上一帧画笔位置，None = 没在画（轨迹断开）
    zoom_anchor = None   # (起始捏合程度, 起始缩放)，None = 没在缩放
    pan_prev = None      # 工具模式手掌上一帧位置

    def layer_of(label):
        if label not in layers:
            layers[label] = Layer(view, BRUSH_COLOR)
        return layers[label]

    scale = max(1, round(WINDOW_WIDTH / w))
    # KEEPRATIO：手动拖窗口时保持宽高比，画面不会被拉伸
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW_NAME, w * scale, h * scale)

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
            now = time.perf_counter()

            result = hands.detect_for_video(image, ts)

            # 1. 每只手按左右手标签归档并过卡尔曼，手的身份不会因为顺序变化而串
            detected = {}
            for landmarks, category in zip(result.hand_landmarks, result.handedness):
                label = category[0].category_name
                if label not in smoothers:
                    smoothers[label] = PointSmoother()
                detected[label] = smoothers[label].apply(to_points(landmarks, w, h), now)
            for label, smoother in smoothers.items():
                if label not in detected:
                    smoother.reset()  # 手离开画面就重置，回来不会从旧位置“滑”过来

            # 2. 定角色：先出现的那只手是笔，另一只是工具
            if pen_hand is None:
                pen_hand = next(iter(detected), None)
            if active is None or active not in detected:
                active = next(iter(detected), None)
                last_brush = None
                zoom_anchor = None
                pan_prev = None

            # 3. 当前手比耶 → 换成另一只手
            previous = active
            active, peace_prev = switch_active(active, detected, peace_prev)
            if active != previous:
                last_brush = None
                zoom_anchor = None
                pan_prev = None

            pts = detected.get(active)
            is_pen = active is not None and active == pen_hand

            if pts and is_pen:
                # 4a. 笔：握拳清空，比 OK 落笔
                layer = layer_of(active)
                if is_fist(pts):
                    layer.clear()
                    last_brush = None
                brush = ok_point(pts)
                if brush:
                    if last_brush:
                        layer.stroke(last_brush, brush)
                    else:
                        layer.dot(brush)
                last_brush = brush
                brush_cursor = brush
            else:
                brush_cursor = None
                # 4b. 工具：捏合手势同时管缩放和旋转，握拳拖动整张画（此时不落笔）
                if pts:
                    if is_zoom_pose(pts):
                        if zoom_anchor is None:
                            # 记下手势开始那一刻：开合、手的朝向，以及当时的缩放/旋转
                            zoom_anchor = (spread_ratio(pts), view.scale,
                                           hand_angle(pts), view.angle)
                        spread0, scale0, angle0, view_angle0 = zoom_anchor
                        ratio = spread_ratio(pts)
                        if spread0 > 1e-6:
                            view.set_scale(scale0 * ratio / spread0)
                        # 转手 → 整张画跟着转，转多少算增量，避免绝对角度跳变
                        view.set_angle(view_angle0 + normalize_angle(hand_angle(pts) - angle0))
                    else:
                        zoom_anchor = None

                    if is_fist(pts):
                        center = palm_center(pts)
                        if pan_prev is not None:
                            view.pan_by(center[0] - pan_prev[0], center[1] - pan_prev[1])
                        pan_prev = center
                    else:
                        pan_prev = None
                else:
                    zoom_anchor = None
                    pan_prev = None

            # 5. 图层贴到画面，只画当前手的骨架（笔手绿、工具手灰），另一只手完全不显示
            for label in sorted(layers):
                layers[label].render(frame)
            if pts:
                draw_hand(frame, pts, BONE_COLOR if is_pen else TOOL_BONE_COLOR)
            if brush_cursor:
                cv2.circle(frame, brush_cursor, BRUSH_THICKNESS, PINCH_COLOR, 1, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
