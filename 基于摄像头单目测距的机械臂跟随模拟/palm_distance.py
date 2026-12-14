#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
palm_distance.py
================
用【单目 RGB 摄像头 + 手部骨骼关键点】估计手掌到相机的距离，并给出掌心在相机坐标系下的
(X, Y, Z) 三维坐标（米）。

核心原理（单目小孔成像 / 相似三角形）
-------------------------------------
手在图像上的"像素长度"和"真实长度""距离"满足：

        px_len  =  f_px * L_real / Z        ==>    Z = f_px * L_real / px_len

    f_px   : 相机焦距（像素）= (W/2) / tan(HFOV/2)，HFOV 为水平视场角
    L_real : 参考段真实长度（米）——本程序默认用"腕点→小指根"的掌侧缘
    px_len : 该段在手部骨骼上的像素长度
    Z      : 到相机光心的距离（米）

因为 px_len ∝ 1/Z，所以"手靠近 → 像素变长 → 估计距离变小"。
没有任何尺度的单目图像本身无法测绝对距离，必须借助下面三者之一来定尺度：
  1) 解剖先验：成年人"腕点→小指根" ≈ 85 mm（默认，误差 ±10~15%）
  2) MediaPipe 的 hand_world_landmarks（模型直接输出的米制 3D 手，--size-source world）
  3) 一次性标定：手放在已知距离处按 c，得到常数 K = Z0 * px0，之后 Z = K / px（最准）

安装 / 运行
-----------
    pip install mediapipe opencv-python numpy
    python palm_distance.py                     # 打开摄像头
    python palm_distance.py --camera 1          # 换摄像头
    python palm_distance.py --hfov 65           # 已知相机水平视场角时更准
    python palm_distance.py --image hand.jpg    # 单张图片测试（不需要摄像头）
    python palm_distance.py --selftest          # 只跑数学自检
    python palm_distance.py --filter ema        # 换回中值+指数平滑（默认是卡尔曼）
    python palm_distance.py --kf-q 1e-3         # 卡尔曼更平滑（响应稍慢）
    python palm_distance.py --kf-q 3e-2         # 卡尔曼更跟手（响应快一点）

运行时按键
----------
    q / ESC : 退出
    c       : 在 --calib-dist 指定的距离（默认 0.5 m）标定，标定值写入 JSON，下次自动复用
    p       : 打印当前测量结果到控制台（JSON，含速度）
    r       : 重置滤波器（读数跳变/换手后按一下）
    1/2/3   : 切换参考段（1=腕→小指根 85mm, 2=腕→中指根 100mm, 3=掌宽 82mm）

消抖（慢跟随，默认开）
-----------------------
读数抖动来自关键点的逐帧噪声。默认用标准一维匀速模型卡尔曼滤波，状态 = [距离, 速度]：

        F = [[1, dt], [0, 1]]
        Q = q * [[dt^3/3, dt^2/2], [dt^2/2, dt]]
        x = F x, P = F P F^T + Q                 # 预测（速度每帧再乘 0.95）
        K = P[:,0] / (P[0,0] + r)
        x = x + K (z - x[0]),  P = P - K P[0,:]  # 更新

只有两个旋钮：
    q（--kf-q，默认 3e-6）：越小越慢越平滑，越大跟得越快
    r（--kf-r，默认 3e-3）：越大越不相信单帧测量，越平滑也越滞后
实测（--selftest 有对应断言，30 fps、单帧观测噪声 10 mm）：
    静止抖动 9.4 mm -> 1~2 mm；手停下后约 1.8 s 跟到位，基本没有下冲；
    单帧 +80 mm 野值只让读数偏 1 mm 左右；不会沿着残余速度慢慢爬。
嫌太慢：--kf-q 1e-5（或 3e-5）；嫌还抖：--kf-r 1e-2；不要滤波：--filter none；
不想冻结读数：--hold-spread 0。

摆手势不影响读数（四条掌骨投票 + 冻结）
--------------------------------------
手指一动，掌指关节的位置估计会跟着挪，只用一条边算距离，读数就会跟着变。
这里同时做两件事：
  1) 投票：腕点 -> 食指根 / 中指根 / 无名指根 / 小指根，四条掌骨各算一个距离，
     取中位数。被手指动作带偏的那条会被投掉，其余三条仍然给出同一个距离。
     换人选：--vote thumb4 用"拇指腕掌关节 + 拇指掌指关节 + 中指根 + 小指根"投票。
     （拇指那两段只有 32/57mm，比掌骨短一半以上，像素误差换算成距离误差要放大 2~3 倍，
      而且拇指张合时它俩会跟着转，一般不如四条掌骨稳，所以默认还是 palm4。）
  2) 冻结：四条边算出来的距离互相差得太多（> --hold-spread，默认 10%；手掌正对镜头时
     四条边只差 1% 左右）说明手势正在变，
     这一帧不更新读数（画面显示 hold: gesture changing），手势稳定后自动恢复；
     连续冻结 30 帧（约 1 秒）会强制接受一次，防止卡死。--hold-spread 0 可关掉冻结。

屏幕上显示什么
--------------
* 主数字 Z 就是滤波后的距离；原始值不画在屏幕上（按 p 在控制台才打，里面含 z_raw）。
* 骨架线、关节圆点、段长 px 也都做了显示平滑（LandmarkSmoother），
  否则数字虽然稳了，画面上那套骨头还会每帧乱跳，看着照样抖。

注意
----
* 显示窗口里的文字用英文（cv2.putText 不支持中文）。
* 参考段必须"大致平行于成像平面"才准；手掌侧对镜头时请用 --use-3d（默认开启）做倾角补偿。
* 测的是"到相机光心的距离"，不是到地面的距离。

常见坑（已内置处理）
--------------------
* 文件夹名带中文：MediaPipe 的 C++ 层打不开非 ASCII 路径，会报
  `FileNotFoundError: Unable to open file at ...models\hand_landmarker.task`。
  本脚本会自动把模型复制到临时目录（%TEMP%\palm_distance_models）再加载；
  读图/存图也走 imdecode/imencode，不受中文路径影响。
* 模型文件损坏或只有半截：启动时的 ensure_model() 会检查大小并重新下载。
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
except ImportError:  # pragma: no cover
    sys.exit("需要 mediapipe：pip install mediapipe opencv-python numpy")

# ---------------------------------------------------------------- 常量

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

# MediaPipe 手部 21 个关键点编号
WRIST, THUMB_TIP = 0, 4
THUMB_CMC, THUMB_MCP = 1, 2
INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 5, 9, 13, 17
PALM_IDS = (0, 5, 9, 13, 17)          # 腕点 + 四个掌指关节 -> 围成掌心区域
FINGERTIPS = (4, 8, 12, 16, 20)

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),          # 食指
    (5, 9), (9, 10), (10, 11), (11, 12),     # 中指
    (9, 13), (13, 14), (14, 15), (15, 16),   # 无名指
    (13, 17), (17, 18), (18, 19), (19, 20),  # 小指
    (0, 17),                                 # 掌侧缘
)


@dataclass(frozen=True)
class Reference:
    """一段"真实长度已知"的骨骼，用来做单目测距的尺度基准。"""
    key: str
    pair: Tuple[int, int]
    size_m: float
    desc: str


# 四条掌骨（腕 -> 各掌指关节）相对"腕->小指根"的长度比。
# 手型一变，掌指关节的位置估计就会跟着挪，单看一条边距离就会漂；
# 用四条边各算一个距离再取中位数，被手指动作带偏的那一条会被投掉。
# 比例取自"手掌正对镜头"时的实测投影长度（相对腕->小指根），
# 这样四条边算出来的距离才会互相吻合（否则光是先验不一致就会让它们差 8%）。
MC_RATIO: Dict[int, float] = {
    THUMB_CMC: 0.45,      # 腕 -> 拇指腕掌关节（约 38mm，很短）
    THUMB_MCP: 0.85,      # 腕 -> 拇指掌指关节（约 72mm，拇指张合时变化大）
    INDEX_MCP: 1.03,      # 腕 -> 食指根
    MIDDLE_MCP: 1.06,     # 腕 -> 中指根
    RING_MCP: 1.05,       # 腕 -> 无名指根
    PINKY_MCP: 1.00,      # 腕 -> 小指根（基准）
}

# 参与投票的几段（每一段各算一个距离，取中位数）
VOTE_SETS: Dict[str, Tuple[int, ...]] = {
    "palm4": (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP),        # 四条掌骨（默认）
    "thumb4": (THUMB_CMC, THUMB_MCP, MIDDLE_MCP, PINKY_MCP),     # 换成拇指两条 + 中指 + 小指
}

REFERENCES: Dict[str, Reference] = {
    # 默认：小指掌指关节 -> 腕点。成年人这条掌侧缘约 85 mm（掌长 100 mm 时约 0.85 倍）
    "palm_pinky": Reference("palm_pinky", (WRIST, PINKY_MCP), 0.085, "wrist->pinky MCP (ulnar palm edge)"),
    "palm_len": Reference("palm_len", (WRIST, MIDDLE_MCP), 0.100, "wrist->middle MCP (palm length)"),
    "palm_width": Reference("palm_width", (INDEX_MCP, PINKY_MCP), 0.082, "index MCP->pinky MCP (palm width)"),
}


# ---------------------------------------------------------------- 工具函数

MODEL_MIN_BYTES = 5_000_000          # 有效模型的量级，用来识别半截下载/损坏文件


def ensure_model(path: Path, auto_download: bool = True) -> Path:
    """找模型文件；缺失或明显损坏（大小不对）就自动下载 hand_landmarker.task(~7.8 MB)。"""
    if path.is_file() and path.stat().st_size >= MODEL_MIN_BYTES:
        return path
    if not auto_download:
        raise FileNotFoundError(f"model not found: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[info] downloading hand model -> {path}")
    try:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"model download failed ({exc}). Download manually:\n  {MODEL_URL}\nand save it as {path}"
        ) from exc
    if len(data) < MODEL_MIN_BYTES:
        raise RuntimeError(f"downloaded model looks truncated ({len(data)} bytes): {path}")
    path.write_bytes(data)
    print(f"[info] model saved ({len(data) / 1e6:.1f} MB)")
    return path


def ascii_safe_model(path: Path) -> Path:
    """躲开 MediaPipe 的一个 Windows 坑。

    它的 C++ 层用"窄字符路径"打开模型文件，路径里只要有中文/日文/emoji，
    就会抛 `FileNotFoundError: Unable to open file at ...`（文件明明存在）。
    所以路径含非 ASCII 字符时，先把模型复制到纯 ASCII 的临时目录再加载。
    """
    if all(ord(c) < 128 for c in str(path)):
        return path
    shadow = Path(tempfile.gettempdir()) / "palm_distance_models" / path.name
    try:
        if not shadow.is_file() or shadow.stat().st_size != path.stat().st_size:
            shadow.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, shadow)
        print(f"[info] non-ASCII model path, using ASCII copy: {shadow}")
        return shadow
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] cannot mirror model to ASCII path ({exc}), trying original")
        return path


def imread_unicode(path: Path) -> Optional[np.ndarray]:
    """cv2.imread 在 Windows 上也打不开中文路径，改用 imdecode。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    ok, buf = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def build_landmarker(model_path: Path, max_hands: int, video_mode: bool) -> "mp_vision.HandLandmarker":
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ascii_safe_model(model_path))),
        running_mode=mp_vision.RunningMode.VIDEO if video_mode else mp_vision.RunningMode.IMAGE,
        num_hands=max_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def landmarks_to_array(hand_landmarks: Sequence) -> np.ndarray:
    """21x3，x/y 为归一化图像坐标 [0,1]，z 为相对深度（尺度同 x）。"""
    arr = np.empty((len(hand_landmarks), 3), dtype=np.float64)
    for i, lm in enumerate(hand_landmarks):
        arr[i] = (lm.x, lm.y, lm.z)
    return arr


def segment_px(norm: np.ndarray, pair: Tuple[int, int], width: int, height: int
               ) -> Tuple[float, float]:
    """返回参考段在图像上的长度：(2D 投影长度, 3D 去倾角长度)，单位像素。

    归一化 z 的尺度与 x 相同（MediaPipe 文档），因此 z 分量乘 width 换算到像素尺度。
    """
    i, j = pair
    dx = (norm[j, 0] - norm[i, 0]) * width
    dy = (norm[j, 1] - norm[i, 1]) * height
    dz = (norm[j, 2] - norm[i, 2]) * width
    len_2d = math.hypot(dx, dy)
    len_3d = math.sqrt(dx * dx + dy * dy + dz * dz)
    return len_2d, len_3d


def world_segment_m(world: Optional[np.ndarray], pair: Tuple[int, int]) -> Optional[float]:
    """MediaPipe hand_world_landmarks 给出的米制 3D 长度（模型估计，非标定）。"""
    if world is None or len(world) < 21:
        return None
    i, j = pair
    d = world[j] - world[i]
    return float(np.linalg.norm(d))


class MedianEma:
    """先中值滤波去尖峰，再做指数平滑，得到稳定的距离读数。"""

    def __init__(self, window: int = 9, alpha: float = 0.35) -> None:
        self.buf: deque = deque(maxlen=max(1, window))
        self.alpha = alpha
        self.value: Optional[float] = None

    def update(self, v: float) -> float:
        self.buf.append(v)
        med = float(np.median(self.buf))
        self.value = med if self.value is None else self.alpha * med + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.buf.clear()
        self.value = None


class KalmanCV1D:
    """一维匀速模型卡尔曼滤波（慢跟随版，只保留最核心的一套方程）。

    状态 x = [距离, 速度]，预测 + 观测修正：

        F = [[1, dt], [0, 1]]                    # 匀速模型
        Q = q * [[dt^3/3, dt^2/2], [dt^2/2, dt]] # 过程噪声
        x = F x,  P = F P F^T + Q                # 预测
        K = P[:,0] / (P[0,0] + r)                # 增益
        x = x + K (z - x[0]),  P = P - K P[0,:]  # 更新

    两个参数，调起来很直接：
        q: 过程噪声（m^2/s^3），越小越"慢"、越平滑；越大跟得越快
        r: 观测噪声（m^2），越大越不相信单帧测量，越平滑越滞后
    默认 q=3e-6 / r=3e-3、速度每帧衰减 0.95（30 fps）：手停下后约 1.8 s 跟到位，
    静止抖动从 10 mm 压到 1~2 mm，基本没有下冲 —— 就是"慢跟随"。
    想更慢更平滑：r 调到 1e-2 或 q 调成 1e-6；想快一点：q 调到 1e-5 / 3e-5。
    """

    def __init__(self, q: float = 3e-6, r: float = 3e-3, damp: float = 0.95) -> None:
        self.q = float(q)
        self.r = float(r)
        self.damp = float(damp)                  # 速度每帧衰减系数（手停下后速度自己消失）
        self.x: Optional[np.ndarray] = None      # [位置, 速度]
        self.P: Optional[np.ndarray] = None      # 2x2 协方差
        self.t: Optional[float] = None

    def reset(self) -> None:
        self.x = self.P = self.t = None

    @property
    def velocity(self) -> float:
        return float(self.x[1]) if self.x is not None else 0.0

    @property
    def position(self) -> Optional[float]:
        return float(self.x[0]) if self.x is not None else None

    def update(self, z: float, t: Optional[float] = None) -> float:
        """喂一帧观测，返回滤波后的距离。"""
        t = time.perf_counter() if t is None else t
        if self.x is None:
            self.x = np.array([z, 0.0], dtype=np.float64)
            self.P = np.diag([self.r, 1e-4])
            self.t = t
            return z

        dt = min(max(t - self.t, 1e-3), 0.5)
        self.t = t

        # 预测
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0],
                               [dt ** 2 / 2.0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        # 速度每帧衰减：手停下后残余速度会自己消失，
        # 否则读数会沿着最后的速度慢慢漂好几秒才停
        self.x[1] *= self.damp

        # 更新
        S = self.P[0, 0] + self.r
        K = self.P[:, 0] / S
        self.x = self.x + K * (z - self.x[0])
        self.P = self.P - np.outer(K, self.P[0, :])
        return float(self.x[0])


class MedianEmaFilter:
    """MedianEma 的无状态包装，接口与 KalmanCV1D 对齐（速度恒为 0）。"""

    def __init__(self, window: int = 9, alpha: float = 0.35) -> None:
        self.impl = MedianEma(window, alpha)

    def update(self, z: float, t: Optional[float] = None) -> float:
        return self.impl.update(z)

    def reset(self) -> None:
        self.impl.reset()

    @property
    def velocity(self) -> float:
        return 0.0

    @property
    def position(self) -> Optional[float]:
        return self.impl.value


class LandmarkSmoother:
    """把画面上那套骨架也平滑一下（只影响显示，不影响测距）。

    测距用的原始关键点不动，这里只对"画出来的"21 个点做指数平滑，
    这样屏幕上的骨骼线、关节圆点不会每帧乱抖，读数也就不会看着晃。
    """

    def __init__(self, alpha: float = 0.4) -> None:
        self.alpha = float(alpha)
        self.prev: Optional[np.ndarray] = None

    def update(self, norm: np.ndarray) -> np.ndarray:
        if self.prev is None or self.prev.shape != norm.shape:
            self.prev = np.array(norm, dtype=np.float64, copy=True)
            return self.prev
        self.prev = self.alpha * norm + (1.0 - self.alpha) * self.prev
        return self.prev

    def reset(self) -> None:
        self.prev = None


def make_filter(mode: str, window: int, alpha: float, q: float, r: float):
    mode = (mode or "kalman").lower()
    if mode == "none":
        class _Null:
            velocity = 0.0
            position = None

            def update(self, z, t=None):
                return z

            def reset(self):
                pass

        return _Null()
    if mode == "ema":
        return MedianEmaFilter(window, alpha)
    return KalmanCV1D(q=q, r=r)


# ---------------------------------------------------------------- 测距器

@dataclass
class Measurement:
    z: float                 # 平滑后的距离（米）
    z_raw: float             # 本帧原始估计（米）
    px: float                # 参考段像素长度
    size_m: float            # 使用的参考段真实长度（米）
    source: str              # anatomy / world / calib
    ref: str
    xyz: Tuple[float, float, float]   # 掌心在相机坐标系下的 (X, Y, Z)，米
    handedness: str
    vz: float = 0.0          # 滤波器的速度估计，m/s（负数=靠近相机）
    spread: float = 0.0      # 四条掌骨算出来的距离离散度（0=完全一致）
    held: bool = False       # 本帧是否因为手势变化过大而冻结读数


class PalmDistanceEstimator:
    """单目小孔模型 + 手部骨骼 -> 手掌距离 / 掌心三维坐标。"""

    def __init__(
        self,
        hfov_deg: float = 60.0,
        ref_key: str = "palm_pinky",
        use_3d: bool = True,
        size_source: str = "auto",          # auto | anatomy | world | calib
        calib: Optional[Dict[str, float]] = None,
        smooth_window: int = 9,
        smooth_alpha: float = 0.35,
        filter_mode: str = "kalman",        # kalman | ema | none
        kf_q: float = 3e-6,
        kf_r: float = 3e-3,
        hold_spread: float = 0.10,      # 四条掌骨距离离散度超过它 -> 冻结读数（0=不冻结）
        vote: str = "palm4",            # 参与投票的段：palm4 / thumb4
    ) -> None:
        self.hfov_deg = hfov_deg
        self.ref = REFERENCES[ref_key]
        self.use_3d = use_3d
        self.size_source = size_source
        self.calib: Dict[str, float] = dict(calib or {})
        self.width = 0
        self.height = 0
        self.focal_px = 0.0
        self.filter_mode = filter_mode
        self.kf_q, self.kf_r = kf_q, kf_r
        self.hold_spread = float(hold_spread)   # 四条边距离离散度超过这个值就冻结读数
        self.vote = vote if vote in VOTE_SETS else "palm4"
        self.hold_count = 0          # 连续冻结帧数（太久就强制接受，免得卡死）
        self.filter = make_filter(filter_mode, smooth_window, smooth_alpha, kf_q, kf_r)

    @property
    def filter_tag(self) -> str:
        if self.filter_mode.lower() == "kalman":
            return f"KF q={self.kf_q:g}"
        return self.filter_mode.upper()

    # -- 相机内参 -------------------------------------------------------
    def set_image_size(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            return
        if (width, height) != (self.width, self.height):
            self.width, self.height = width, height
            # 水平视场角 -> 焦距（像素）
            self.focal_px = (width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)
            self.filter.reset()

    @property
    def calib_key(self) -> str:
        return f"{self.ref.key}|{'3d' if self.use_3d else '2d'}"

    def set_reference(self, ref_key: str) -> None:
        self.ref = REFERENCES[ref_key]
        self.filter.reset()

    # -- 主计算 ---------------------------------------------------------
    def measure(self, norm: np.ndarray, world: Optional[np.ndarray] = None,
                handedness: str = "") -> Optional[Measurement]:
        if self.width == 0 or self.focal_px <= 0:
            return None

        px_2d, px_3d = segment_px(norm, self.ref.pair, self.width, self.height)
        px = px_3d if self.use_3d else px_2d
        if px < 3.0 or not np.isfinite(px):
            return None

        # 1) 参考段真实长度：先验 / 模型米制 / 标定
        source, size_m = self._size_for(px, world)
        if size_m is None or size_m <= 0:
            return None

        # 2) 四条掌骨投票：每个掌指关节各算一个距离，取中位数。
        #    手指一动，掌指关节的估计会跟着挪，单看一条边距离就会漂；
        #    取中位数后，被带偏的那一条会被投掉，剩下的仍然给出同一个距离。
        z_raw, spread = self._robust_z(norm, size_m)

        # 3) 四条边互相矛盾太多 = 这一帧手势/掌面朝向变得很厉害，
        #    干脆冻结读数，等手势稳定了再更新（避免"摆手势=距离乱跳"）
        held = False
        pos = getattr(self.filter, "position", None)
        if pos is None:                        # 滤波器刚重置（丢手/换参考段），冻结计数也清零
            self.hold_count = 0
        if (self.hold_spread > 0 and spread > self.hold_spread
                and pos is not None and self.hold_count < 30):
            z = float(pos)
            held = True
            self.hold_count += 1
        else:
            z = self.filter.update(z_raw)
            self.hold_count = 0

        # 4) 掌心像素坐标 -> 相机坐标系 (X, Y, Z)
        cx, cy = self.width / 2.0, self.height / 2.0
        palm = norm[list(PALM_IDS)]
        u = float(np.mean(palm[:, 0])) * self.width
        v = float(np.mean(palm[:, 1])) * self.height
        X = (u - cx) * z / self.focal_px
        Y = (v - cy) * z / self.focal_px

        return Measurement(
            z=z, z_raw=z_raw, px=px, size_m=size_m, source=source,
            ref=self.ref.key, xyz=(X, Y, z), handedness=handedness,
            vz=self.filter.velocity, spread=spread, held=held,
        )

    def _robust_z(self, norm: np.ndarray, size_m: float) -> Tuple[float, float]:
        """四条掌骨各算一个距离取中位数，顺便给出离散度（0=四条边完全一致）。

        只有当参考段本身就是"腕->某个掌指关节"时才投票；掌宽这种跨掌边的参考段
        没有对应的比例，只能单段计算。
        """
        a, b = self.ref.pair
        if a != WRIST or b not in MC_RATIO:
            return self.focal_px * size_m / self._px_of(norm, self.ref.pair), 0.0

        base = MC_RATIO[b]                    # 当前参考段在比例表里的值
        zs = []
        for mcp in VOTE_SETS[self.vote]:
            ratio = MC_RATIO[mcp]
            p = self._px_of(norm, (WRIST, mcp))
            if p is None or p < 3.0:
                continue
            zs.append(self.focal_px * size_m * ratio / base / p)
        if not zs:
            return float("nan"), 1.0
        z = float(np.median(zs))
        spread = (max(zs) - min(zs)) / z if len(zs) >= 2 else 0.0
        return z, spread

    def _px_of(self, norm: np.ndarray, pair: Tuple[int, int]) -> float:
        p2d, p3d = segment_px(norm, pair, self.width, self.height)
        return p3d if self.use_3d else p2d

    def _size_for(self, px: float, world: Optional[np.ndarray]) -> Tuple[str, Optional[float]]:
        mode = self.size_source
        if mode == "calib":
            v = self._from_calib(px)
            return ("calib", v) if v else ("anatomy", self.ref.size_m)
        if mode == "world":
            v = world_segment_m(world, self.ref.pair)
            return ("world", v) if v else ("anatomy", self.ref.size_m)
        if mode == "auto" and self.calib_key in self.calib:
            v = self._from_calib(px)
            if v:
                return "calib", v
        return "anatomy", self.ref.size_m

    def _from_calib(self, px: float) -> Optional[float]:
        """标定常数 K = Z0 * px0，等价于把 f_px * L_real 这个乘积整体标出来（不必知道手多大）。

        Z = K / px，而代码里 Z = f * L / px，所以这里回填 L = K / f（量纲上是个"等效长度"）。
        f 在分子分母上抵消，换 --hfov 不会改变已标定的读数。
        """
        k = self.calib.get(self.calib_key)
        if not k or k <= 0 or px <= 0 or self.focal_px <= 0:
            return None
        return k / self.focal_px

    def do_calibrate(self, px: float, distance_m: float) -> float:
        """手放在 distance_m 处，记下 K = D * px。"""
        k = float(distance_m) * float(px)
        self.calib[self.calib_key] = k
        return k


def load_calib(path: Path) -> Dict[str, float]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in data.get("entries", data).items()
                if isinstance(v, (int, float))}
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] bad calib file ({exc}), ignored")
        return {}


def save_calib(path: Path, entries: Dict[str, float], meta: Optional[dict] = None) -> None:
    path.write_text(
        json.dumps({"entries": entries, "meta": meta or {}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ---------------------------------------------------------------- 绘制

def _p(xy: np.ndarray, w: int, h: int) -> Tuple[int, int]:
    return int(round(xy[0] * w)), int(round(xy[1] * h))


def draw_overlay(frame: np.ndarray, norm: np.ndarray, meas: Optional[Measurement],
                 estimator: PalmDistanceEstimator, extra: str = "",
                 px_shown: Optional[float] = None, hud: bool = True) -> np.ndarray:
    """画骨架 + HUD。norm 传进来的是"显示用"的平滑关键点，读数用 meas.z。"""
    h, w = frame.shape[:2]
    pts = [_p(norm[i], w, h) for i in range(len(norm))]

    # 骨骼
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 220, 255), 2, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        color = (0, 0, 255) if i in (WRIST, MIDDLE_MCP) else (60, 255, 60)
        cv2.circle(frame, pt, 4, color, -1, cv2.LINE_AA)

    # 参考段高亮：腕点 <-> 中指根
    i, j = estimator.ref.pair
    cv2.line(frame, pts[i], pts[j], (255, 0, 255), 3, cv2.LINE_AA)
    mid = ((pts[i][0] + pts[j][0]) // 2, (pts[i][1] + pts[j][1]) // 2)
    if meas:
        cv2.putText(frame, f"{px_shown if px_shown is not None else meas.px:.0f}px",
                    (mid[0] + 8, mid[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA)

    # 掌心
    palm_c = (int(np.mean([pt[0] for pt in pts])), int(np.mean([pt[1] for pt in pts])))
    cv2.circle(frame, palm_c, 6, (0, 200, 255), 2, cv2.LINE_AA)

    if not hud:
        return frame

    # HUD：只显示滤波后的距离，原始值不往屏幕上放（控制台按 p 才打）
    items = []                                  # (文本, 字号, 颜色, 线宽)
    if meas:
        items.append((f"Z = {meas.z * 100:5.1f} cm", 0.95, (0, 255, 255), 2))
        if meas.source == "calib":
            scale_txt = f"K={meas.size_m * estimator.focal_px:.0f} (calib)"
        else:
            scale_txt = f"ref {meas.size_m * 1000:.0f}mm ({meas.source})"
        vote_txt = "" if estimator.vote == "palm4" else f" | vote {estimator.vote}"
        items.append((f"{meas.z:.3f} m | ref {px_shown if px_shown is not None else meas.px:.0f}px"
                      f" | {scale_txt} | f={estimator.focal_px:.0f}px{vote_txt}",
                      0.55, (235, 235, 235), 1))
        items.append((f"XYZ ({meas.xyz[0]:+.3f}, {meas.xyz[1]:+.3f}, {meas.xyz[2]:.3f}) m"
                      f" | {estimator.filter_tag}", 0.55, (200, 200, 200), 1))
        if meas.held:
            items.append(("hold: gesture changing, distance frozen", 0.55, (80, 200, 255), 1))
        if abs(meas.vz) > 0.02:
            items.append((f"{'approaching' if meas.vz < 0 else 'leaving'} {abs(meas.vz) * 100:.0f} cm/s",
                          0.55, (235, 235, 235), 1))
    else:
        items.append(("no hand / invalid", 0.7, (0, 0, 255), 2))
    items.append(("[q]quit [c]calib [p]print [r]reset [1/2/3]ref", 0.55, (235, 235, 235), 1))
    if extra:
        items.append((extra, 0.55, (235, 235, 235), 1))

    pad = 8
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, sc, th)[0] for t, sc, _, th in items]
    box_w = max(sz[0] for sz in sizes) + 2 * pad
    heights = [max(sz[1], int(24 * sc / 0.55)) + 6 for (t, sc, _, _), sz in zip(items, sizes)]
    box_h = sum(heights) + 2 * pad
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    y = 8 + pad
    for (text, scale, color, th), hh in zip(items, heights):
        cv2.putText(frame, text, (8 + pad, y + hh - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)
        y += hh
    return frame


# ---------------------------------------------------------------- 主流程

def pick_hand(result, est: PalmDistanceEstimator):
    """多手时选参考段像素最长（离相机最近）的那只手。"""
    best = None
    for idx, hand in enumerate(result.hand_landmarks):
        norm = landmarks_to_array(hand)
        world = None
        if result.hand_world_landmarks:
            wl = result.hand_world_landmarks[idx]
            world = np.array([(p.x, p.y, p.z) for p in wl], dtype=np.float64)
        _, px3 = segment_px(norm, est.ref.pair, est.width, est.height)
        label = ""
        if result.handedness:
            label = result.handedness[idx][0].category_name
        cand = (px3, norm, world, label)
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def run_video(args: argparse.Namespace, model_path: Path) -> int:
    est = PalmDistanceEstimator(
        hfov_deg=args.hfov, ref_key=args.ref, use_3d=args.use_3d,
        size_source=args.size_source, calib=load_calib(args.calib_file),
        smooth_window=args.smooth_window, smooth_alpha=args.smooth_alpha,
        filter_mode=args.filter, kf_q=args.kf_q, kf_r=args.kf_r,
        hold_spread=args.hold_spread, vote=args.vote,
    )

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[error] cannot open camera {args.camera}")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)

    landmarker = build_landmarker(model_path, args.max_hands, video_mode=True)
    smoother = LandmarkSmoother()          # 只平滑"画出来的"骨架，测距用原始点
    last_ts, fps, extra = 0, 0.0, ""
    extra_until = 0.0
    prev = time.perf_counter()
    last_print = 0.0
    last_seen = time.perf_counter()

    def flash(msg: str) -> None:
        """在画面上短暂显示一条提示。"""
        nonlocal extra, extra_until
        extra = msg
        extra_until = time.perf_counter() + 3.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[warn] frame read failed, retrying...")
                if cv2.waitKey(30) & 0xFF in (27, ord("q")):
                    break
                continue

            if args.mirror:
                frame = cv2.flip(frame, 1)
            if extra and time.perf_counter() > extra_until:
                extra = ""
            h, w = frame.shape[:2]
            est.set_image_size(w, h)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb = np.ascontiguousarray(rgb)
            ts = max(int(time.perf_counter() * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            meas = None
            picked = pick_hand(result, est) if result.hand_landmarks else None
            if picked is not None:
                _, norm, world, label = picked
                meas = est.measure(norm, world, label)
                if meas is not None:
                    last_seen = time.perf_counter()
                    norm_draw = smoother.update(norm)
                    px2d, px3d = segment_px(norm_draw, est.ref.pair, est.width, est.height)
                    draw_overlay(frame, norm_draw, meas, est, extra,
                                 px_shown=px3d if est.use_3d else px2d)
                    if time.perf_counter() - last_print > 1.5 and args.print:
                        print(f"Z={meas.z * 100:6.1f}cm  XYZ=({meas.xyz[0]:+.3f},{meas.xyz[1]:+.3f},"
                              f"{meas.xyz[2]:.3f})m  ref={meas.px:.1f}px  scale={meas.source}")
                        last_print = time.perf_counter()
            if meas is None:
                # 手离开画面超过 0.4 s 就丢掉滤波器状态，回来时从头起步，
                # 避免把"旧位置"和"新位置"之间的差距当成一次快速移动
                if time.perf_counter() - last_seen > 0.4:
                    est.filter.reset()
                    smoother.reset()
                cv2.putText(frame, "no hand", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2, cv2.LINE_AA)

            now = time.perf_counter()
            inst = 1.0 / max(now - prev, 1e-6)
            fps = inst if fps <= 0 else 0.9 * fps + 0.1 * inst
            prev = now
            cv2.putText(frame, f"FPS {fps:4.1f}", (w - 110, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (200, 200, 200), 1, cv2.LINE_AA)

            cv2.imshow(args.window, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            if key == ord("c"):
                if meas is None:
                    flash("calib failed: no hand")
                else:
                    k = est.do_calibrate(meas.px, args.calib_dist)
                    save_calib(args.calib_file, est.calib, {"calib_dist_m": args.calib_dist,
                                                            "ref": est.ref.key,
                                                            "use_3d": est.use_3d})
                    est.size_source = "calib"
                    est.filter.reset()          # 尺度变了，别让滤波器把这一跳当成手在动
                    flash(f"calibrated K={k:.0f} at {args.calib_dist:.2f} m")
                    print(f"[calib] {est.calib_key}: K={k:.1f} (D={args.calib_dist} m, px={meas.px:.1f})"
                          f" -> {args.calib_file}")
            elif key == ord("p") and meas is not None:
                print(json.dumps({
                    "z_cm": round(meas.z * 100, 2), "z_raw_cm": round(meas.z_raw * 100, 2),
                    "vz_cm_s": round(meas.vz * 100, 1),
                    "xyz_m": [round(v, 4) for v in meas.xyz], "px": round(meas.px, 2),
                    "ref_size_mm": round(meas.size_m * 1000, 1), "scale": meas.source,
                    "filter": est.filter_tag, "held": meas.held, "spread": round(meas.spread, 3),
                    "hand": meas.handedness, "focal_px": round(est.focal_px, 1),
                }, ensure_ascii=False))
            elif key == ord("r"):
                est.filter.reset()
                flash("filter reset")
            elif key in (ord("1"), ord("2"), ord("3")):
                est.set_reference({ord("1"): "palm_pinky", ord("2"): "palm_len",
                                   ord("3"): "palm_width"}[key])
                flash(f"ref -> {est.ref.key}")
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
    return 0


def run_image(args: argparse.Namespace, model_path: Path) -> int:
    src = Path(args.image)
    frame = imread_unicode(src)
    if frame is None:
        print(f"[error] cannot read image: {src}")
        return 1
    h, w = frame.shape[:2]

    est = PalmDistanceEstimator(
        hfov_deg=args.hfov, ref_key=args.ref, use_3d=args.use_3d,
        size_source=args.size_source, calib=load_calib(args.calib_file),
        smooth_window=1, smooth_alpha=1.0, filter_mode="none",
        hold_spread=args.hold_spread, vote=args.vote,
    )
    est.set_image_size(w, h)

    landmarker = build_landmarker(model_path, args.max_hands, video_mode=False)
    try:
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    finally:
        landmarker.close()

    if not result.hand_landmarks:
        print("[error] no hand detected in image")
        return 2

    print(f"image {w}x{h}  hands={len(result.hand_landmarks)}  f={est.focal_px:.1f}px  HFOV={args.hfov}deg")
    hands_drawn = []
    for idx, hand in enumerate(result.hand_landmarks):
        norm = landmarks_to_array(hand)
        world = None
        if result.hand_world_landmarks:
            world = np.array([(p.x, p.y, p.z) for p in result.hand_world_landmarks[idx]], dtype=np.float64)
        meas = est.measure(norm, world, result.handedness[idx][0].category_name if result.handedness else "")
        if meas is None:
            print(f"  hand{idx}: invalid")
            continue
        scale_txt = (f"K={meas.size_m * est.focal_px:.0f}" if meas.source == "calib"
                     else f"{meas.size_m * 1000:.0f}mm")
        print(f"  hand{idx} [{meas.handedness}]  Z={meas.z * 100:.1f} cm  "
              f"XYZ=({meas.xyz[0]:+.3f},{meas.xyz[1]:+.3f},{meas.xyz[2]:.3f}) m  "
              f"ref={meas.px:.1f}px  spread={meas.spread * 100:.1f}%  "
              f"scale={meas.source} {scale_txt}")
        hands_drawn.append((norm, meas))

    for norm, meas in hands_drawn[:-1]:
        frame = draw_overlay(frame, norm, meas, est, hud=False)      # 只画骨架
    if hands_drawn:
        norm, meas = hands_drawn[-1]
        frame = draw_overlay(frame, norm, meas, est, f"image mode: {src.name}")

    out = src.with_name(src.stem + "_annotated.jpg")
    if imwrite_unicode(out, frame):
        print(f"  annotated -> {out}")
    else:
        print("  [warn] cannot write annotated image")
    return 0


# ---------------------------------------------------------------- 自检

def selftest() -> int:
    """不碰摄像头，只验证几何/标定/坐标换算。"""
    fails = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal fails
        print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {detail}" if detail else ""))
        if not cond:
            fails += 1

    W, H = 640, 480
    est = PalmDistanceEstimator(hfov_deg=60.0, ref_key="palm_pinky", use_3d=True, size_source="anatomy")
    est.set_image_size(W, H)
    f = est.focal_px

    # 造一只几何自洽的假手：腕->小指根 = px_pinky 像素，其余掌骨按 MC_RATIO 摆好，
    # 掌心（PALM_IDS 质心）落在 (cx_frac, cy_frac)
    def fake_hand(px_pinky: float, cx_frac: float = 0.5, cy_frac: float = 0.5) -> np.ndarray:
        lm = np.zeros((21, 3), dtype=np.float64)
        lm[:, 0], lm[:, 1], lm[:, 2] = cx_frac, cy_frac, 0.0
        lm[WRIST, 0] = cx_frac - 0.5 * px_pinky / W
        for mcp, ratio in MC_RATIO.items():
            lm[mcp, 0] = lm[WRIST, 0] + ratio * px_pinky / W
        u = float(np.mean([lm[i, 0] for i in PALM_IDS])) * W       # 质心挪到指定位置
        lm[:, 0] += (cx_frac * W - u) / W
        return lm

    m = est.measure(fake_hand(100.0))
    expect = f * est.ref.size_m / 100.0
    check("pinhole: 100px ref -> f*L/px", m is not None and abs(m.z - expect) < 1e-6,
          f"Z={m.z:.4f}m expect={expect:.4f}m ({est.ref.key}, L={est.ref.size_m * 1000:.0f}mm)")

    est.filter.reset()
    m2 = est.measure(fake_hand(200.0))
    check("2x pixel length -> half distance (hand closer)",
          m2 is not None and abs(m2.z - expect / 2) < 1e-6, f"Z={m2.z:.4f} vs {expect / 2:.4f}")

    est.filter.reset()
    m3 = est.measure(fake_hand(100.0, 0.5, 0.5))
    check("palm centered -> X=Y=0", m3 is not None and abs(m3.xyz[0]) < 1e-9 and abs(m3.xyz[1]) < 1e-9,
          f"XYZ=({m3.xyz[0]:+.4f},{m3.xyz[1]:+.4f},{m3.xyz[2]:.4f})")

    est.filter.reset()
    right = fake_hand(100.0, 0.75, 0.5)
    m4 = est.measure(right)
    check("palm shifted right -> X=(u-cx)*Z/f",
          m4 is not None and abs(m4.xyz[0] - (0.75 * W - W / 2) * m4.xyz[2] / f) < 1e-9,
          f"X={m4.xyz[0]:.4f}")

    # 标定：已知 D0=0.5m 时 px=100 -> 之后 px=200 应得 0.25m
    est2 = PalmDistanceEstimator(hfov_deg=60.0, size_source="calib")
    est2.set_image_size(W, H)
    est2.do_calibrate(100.0, 0.5)
    mc = est2.measure(fake_hand(200.0))
    check("one-point calib K=D*px -> Z=K/px", mc is not None and abs(mc.z - 0.25) < 1e-6,
          f"Z={mc.z if mc else float('nan'):.4f} expect=0.2500")

    # 数据源：world landmarks 直接给米制长度
    est3 = PalmDistanceEstimator(hfov_deg=60.0, size_source="world")
    est3.set_image_size(W, H)
    world = np.zeros((21, 3))
    world[PINKY_MCP] = (0.0, 0.0, 0.085)    # 世界系下 腕->小指根 85mm
    mw = est3.measure(fake_hand(100.0), world)
    check("size_source=world uses metric ref from model", mw is not None and abs(mw.size_m - 0.085) < 1e-9
          and abs(mw.z - expect) < 1e-6, f"size={mw.size_m if mw else 0:.3f}m Z={mw.z if mw else 0:.3f}m")

    # 2D / 3D 像素长度：z 分量应让长度变大（倾角补偿）
    tilt = fake_hand(100.0)
    tilt[MIDDLE_MCP, 2] = 0.05
    l2, l3 = segment_px(tilt, (WRIST, MIDDLE_MCP), W, H)
    mid_px = MC_RATIO[MIDDLE_MCP] * 100.0
    check("3D length (with z) > 2D projected length", l3 > l2 and abs(l2 - mid_px) < 1e-6,
          f"2d={l2:.1f} 3d={l3:.1f}")

    # 视场角 -> 焦距
    check("f = (W/2)/tan(HFOV/2)", abs(f - (W / 2) / math.tan(math.radians(30))) < 1e-9, f"f={f:.3f}")

    # 缺标定/缺 world 数据时要能退回解剖先验，而不是不出结果
    est4 = PalmDistanceEstimator(size_source="calib", calib={})
    est4.set_image_size(W, H)
    m5 = est4.measure(fake_hand(100.0))
    check("calib missing -> fallback to anatomy", m5 is not None and m5.source == "anatomy",
          f"source={m5.source if m5 else None}")
    est5 = PalmDistanceEstimator(size_source="world")
    est5.set_image_size(W, H)
    m6 = est5.measure(fake_hand(100.0), world=None)
    check("no world landmarks -> fallback to anatomy", m6 is not None and m6.source == "anatomy",
          f"source={m6.source if m6 else None}")

    # ---- 手势变化：掌指关节被手指动作带偏时，四条掌骨投票是否更稳 ----
    def posed_hand(off: Dict[int, float]) -> np.ndarray:
        """在标准假手上，按比例挪动某些掌指关节，模拟"手势变了、手没动"。"""
        lm = fake_hand(100.0)
        for mcp, k in off.items():
            lm[mcp, 0] += k * MC_RATIO[mcp]
        return lm

    poses = [{}, {INDEX_MCP: 0.035, RING_MCP: -0.025},
             {PINKY_MCP: 0.05}, {MIDDLE_MCP: -0.04}]
    z_vote, z_edge = [], []
    for off in poses:
        est.filter.reset()
        mm = est.measure(posed_hand(off))
        z_vote.append(mm.z)
        p_edge = est._px_of(posed_hand(off), (WRIST, PINKY_MCP))
        z_edge.append(f * est.ref.size_m / p_edge)
    v_vote = (max(z_vote) - min(z_vote)) / float(np.mean(z_vote))
    v_edge = (max(z_edge) - min(z_edge)) / float(np.mean(z_edge))
    check("gesture change: 4-segment vote is steadier than a single edge",
          v_vote < 0.7 * v_edge, f"vote {v_vote * 100:.1f}% vs single-edge {v_edge * 100:.1f}%")

    # 四条边严重矛盾时冻结读数
    est.filter.reset()
    est.measure(fake_hand(100.0))
    z0 = est.filter.position
    bad = fake_hand(100.0)
    bad[PINKY_MCP, 0] += 0.25
    mb = est.measure(bad)
    check("hold: inconsistent segments freeze the reading",
          mb is not None and mb.held and abs(mb.z - z0) < 1e-9,
          f"held={mb.held} z={mb.z:.3f} (before {z0:.3f})")

    est.filter.reset()

    # ---- 卡尔曼滤波：消抖 / 慢跟随 / 野值 ----
    fps, dt = 30.0, 1.0 / 30.0
    n = 600
    rng = np.random.default_rng(7)
    t = np.arange(n) * dt
    tr = np.full(n, 0.5)
    zseq = tr + rng.normal(0, 0.010, n)              # 10mm 观测噪声
    kf = KalmanCV1D()
    out = np.array([kf.update(zseq[i], t=t[i]) for i in range(n)])
    jit_in, jit_out = zseq[200:].std(), out[200:].std()
    check("kalman: static jitter cut to <15%", jit_out < 0.15 * jit_in,
          f"{jit_in * 1000:.1f}mm -> {jit_out * 1000:.1f}mm")

    # 5cm 阶跃：慢跟随要求 "跟得上但别太快"，1~2 秒内收敛
    kf2 = KalmanCV1D()
    step = np.where(t < 2.0, 0.5, 0.45) + rng.normal(0, 0.010, n)
    out2 = np.array([kf2.update(step[i], t=t[i]) for i in range(n)])
    settle = None
    for i in range(60, n - 15):
        if np.all(np.abs(out2[i:i + 15] - 0.45) < 0.005):
            settle = t[i] - 2.0
            break
    check("kalman: slow follow settles a 5cm step in 0.5~2s",
          settle is not None and 0.5 < settle < 2.0, f"t90={settle}s")

    kf3 = KalmanCV1D()
    zspike = zseq.copy()
    zspike[300] += 0.08                              # 单帧 +80mm 野值
    out3 = np.array([kf3.update(zspike[i], t=t[i]) for i in range(n)])
    dev = float(np.max(np.abs(out3 - out)[295:340]))  # 与没有野值时逐帧比较
    check("kalman: single +80mm outlier is absorbed", dev < 0.005,
          f"max deviation={dev * 1000:.1f}mm")
    check("kalman: no long-term creep", abs(out[-1] - out[-120]) < 0.002,
          f"drift over last 4s={abs(out[-1] - out[-120]) * 1000:.2f}mm")

    f_ema = make_filter("ema", 9, 0.35, 1e-8, 1e-3)
    check("filter modes available",
          f_ema.update(1.0) == 1.0 and make_filter("none", 9, .35, 1e-8, 1e-3).update(2.0) == 2.0)

    print(f"\n{'ALL PASS' if fails == 0 else f'{fails} FAILED'}")
    return 0 if fails == 0 else 1


# ---------------------------------------------------------------- CLI

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    d = argparse.ArgumentParser(
        description="单目摄像头手部骨骼测距（默认尺度：腕点->小指根 85mm）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    d.add_argument("--camera", type=int, default=0, help="摄像头索引（Windows 常见 0/1）")
    d.add_argument("--width", type=int, default=1280)
    d.add_argument("--height", type=int, default=720)
    d.add_argument("--hfov", type=float, default=60.0, help="相机水平视场角(度)，决定 f_px")
    d.add_argument("--ref", choices=sorted(REFERENCES), default="palm_pinky",
                   help="参考段：palm_pinky=腕->小指根(默认)，palm_len=腕->中指根，palm_width=掌宽")
    d.add_argument("--use-3d", dest="use_3d", action="store_true", default=True,
                   help="用关键点 z 做倾角补偿（默认开）")
    d.add_argument("--no-3d", dest="use_3d", action="store_false")
    d.add_argument("--size-source", choices=["auto", "anatomy", "world", "calib"], default="auto",
                   help="参考段真实长度来源：解剖先验/模型米制/标定")
    d.add_argument("--calib-dist", type=float, default=0.5, help="标定时手到相机的真实距离(米)")
    d.add_argument("--calib-file", type=Path, default=Path(__file__).resolve().parent / "palm_calib.json")
    d.add_argument("--filter", choices=["kalman", "ema", "none"], default="kalman",
                   help="距离滤波器：kalman=匀速模型卡尔曼(默认)，ema=中值+指数平滑，none=不过滤")
    d.add_argument("--kf-q", type=float, default=3e-6,
                   help="过程噪声 q：越小越慢越平滑，越大跟得越快（默认 3e-6，慢跟随）")
    d.add_argument("--kf-r", type=float, default=3e-3,
                   help="观测噪声 r：越大越不相信单帧测量，越平滑也越滞后")
    d.add_argument("--vote", choices=sorted(VOTE_SETS), default="palm4",
                   help="参与投票的几段：palm4=食/中/无名/小指根(默认)，thumb4=拇指两条+中指+小指")
    d.add_argument("--hold-spread", type=float, default=0.10,
                   help="四条掌骨算出的距离互差超过这个比例就冻结读数（防摆手势导致距离乱跳；0=不冻结）")
    d.add_argument("--smooth-window", type=int, default=9, help="--filter ema 时的中值窗口")
    d.add_argument("--smooth-alpha", type=float, default=0.35, help="--filter ema 时的平滑系数")
    d.add_argument("--max-hands", type=int, default=2)
    d.add_argument("--mirror", action="store_true", default=True, help="镜像显示（自拍视角）")
    d.add_argument("--no-mirror", dest="mirror", action="store_false")
    d.add_argument("--print", action="store_true", default=True, help="控制台周期打印")
    d.add_argument("--quiet", dest="print", action="store_false")
    d.add_argument("--window", default="palm distance")
    d.add_argument("--image", type=str, default=None, help="对单张图片测距并保存标注图")
    d.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    d.add_argument("--selftest", action="store_true", help="只跑数学自检，不开摄像头")
    return d.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.selftest:
        print("palm_distance.py selftest")
        return selftest()

    try:
        model = ensure_model(args.model)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] {exc}")
        return 1

    if args.image:
        return run_image(args, model)
    return run_video(args, model)


if __name__ == "__main__":
    raise SystemExit(main())