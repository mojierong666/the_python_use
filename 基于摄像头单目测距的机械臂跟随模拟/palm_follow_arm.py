#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""palm_follow_arm.py —— 摄像头长在夹子尖上的 3 段机械臂：平视锁定手掌 + 40cm 控距。

本文件是**外壳**：摄像头 / MediaPipe / 两个窗口 / demo / selftest / CLI。
机械臂本体全部在 `arm/` 包里（可单独 import、单独测，只依赖 numpy）。

三个互相独立的闭环（需求 1.2）
------------------------------
    A 指向锁定  底座 yaw + 腕部瞄准      把中指掌根（9 号点）压在画面正中
    B 平视      肩 + 肘 + 腕前馈         光轴水平 = 相机与掌心等高（只看高度）
    C 控距 40cm 肩 + 肘（站位半径）      只看远近；超范围只放弃控距，**仍锁定**

    B 只看高度，C 只看远近，两者不得互相顶替 —— 这是本产品最容易做错的地方。

三条几何事实（第 8 章）
----------------------
    * 平视上限 ≈31cm：臂总长 32cm，还要留 70° 小臂仰角给腕补水平。
    * 40cm 控距只在绿带里成立（h=0 时约 50~75cm）：下限卡肘角下限/小臂仰角，
      上限卡肩角 20°。带外是 LOCK：照样平视、照样居中，只是距离不是 40cm。
    * 站位 -> 关节放大 4~5°/cm（r<10cm 时 19°/cm），所以滤波必须在米上做。

不抖是怎么做到的（FR-11 的七层，一层只管一件事）
-----------------------------------------------
    0 观测有效性  离框/超量程/掌骨离散太大 -> 整帧丢弃，绝不清零 clamp
    1 像素        3 点中值 -> 一欧元（1.2Hz/β0.055），门限 60px，单帧 <=45px
    2 距离        5 点中值只供定位；显示走稳健通道（0.55Hz/β4.0，门限 3.5cm）
    3 掌心 (r,h)  稳健通道（0.5Hz/β3.0，门限 3cm，连续 6 帧才认） + 1.5mm 死区
    4 横向 lat    稳健通道（1.2Hz/β8.0），只喂 yaw
    5 站位半径    慢积分器：5mm 死区、0.9/s、每帧 <=2mm（大偏差 x3）
    6 关节        0.6° 死区 + 只走 35% + 限速/限加速/限 jerk + 一阶滞后
    7 模式切换    1.2s / 0.5s + 释放 2cm

    禁止带速度状态的卡尔曼串在闭环里：速度状态会和「眼在手上」互相激励，
    实测形成 5 秒周期的极限环（肩角来回摆 30°）。一欧元无外推，才安全。

窗口 / 输出
-----------
    1. 摄像头窗 `palm follow`：21 点骨架 + 目标红点 + 画面正中十字 + 误差箭头 + HUD
    2. 预览窗 `arm plan view`（940x770 白底）：底座在原点，横轴 x = 离底座距离，
       竖轴 y = 高度；手掌红点 + 两条投影虚线 + 轴上读数；绿带 = 40cm 控距区；
       红虚线 = 平视上限；灰圈 = 腕点可达 5.6/31.5cm；右上角云台指示
    3. 串口：默认 JSON 10Hz；`--protocol zl` 换成众灵总线 20Hz
       `{#000P0626T0050!#001P1135T0050!#002P1317T0050!#003P1051T0050!}`

微信/备注：cv2 的 Hershey 字体画不了中文，所以预览窗那三种状态用 ASCII：
    TURN LEFT = 往左、TURN RIGHT = 往右、NEED NOTHING = 不需要（语义一一对应）。

按键
----
    q / ESC   退出                c   在已知距离下一次性标定（写 palm_calib.json）
    r         重置全部滤波         p   立即打印/发送一帧
    1/2/3     切换测距参考段       h   立即回 HOME（保持 1.2s）

怎么跑
------
    pip install mediapipe opencv-python numpy pyserial

    python palm_follow_arm.py --selftest                   # 不碰硬件
    python palm_follow_arm.py --protocol zl --send-hz 20   # 总线 20Hz
    python palm_follow_arm.py                              # JSON 10Hz（调试）
    python palm_follow_arm.py --camera 1 --port COM30
    python palm_follow_arm.py --demo                       # 虚拟手掌演示
    python palm_follow_arm.py --demo --no-show --save out.png

依赖：mediapipe / opencv-python / numpy / pyserial / 同目录的 palm_distance.py。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:                                    # pragma: no cover
    sys.exit("需要 mediapipe：pip install mediapipe opencv-python numpy")

# ---- 测距全部复用 palm_distance（同目录，必须存在）----
try:
    from palm_distance import (
        DEFAULT_MODEL, FINGERTIPS, HAND_CONNECTIONS, INDEX_MCP, MC_RATIO,
        MIDDLE_MCP, PALM_IDS, PINKY_MCP, REFERENCES, RING_MCP, THUMB_CMC,
        THUMB_MCP, THUMB_TIP, WRIST, PalmDistanceEstimator,
        build_landmarker, ensure_model, imread_unicode, imwrite_unicode,
        landmarks_to_array, load_calib, save_calib,
    )
except ImportError as exc:                             # pragma: no cover
    sys.exit(f"需要同目录下的 palm_distance.py（测距复用它）：{exc}")

# ---- 机械臂本体 ----
import arm
from arm import (ArmCommand, ArmPose, PalmLoop, SerialJsonSender, Sighting, State,
                 clamp, distance_zone, fk, ik, level_pose, level_top, make_sender)

# ================================================================ 外壳自己的常量
# 需求 3.3 第 4 条：外壳只留**画面配色**和**窗口尺寸**，机械/控制参数一律在 arm/config.py
HAND_COLOR = (0, 220, 0)
HAND_STALE_COLOR = (0, 110, 0)
TARGET_COLOR = (0, 0, 255)          # 目标点（中指掌根）红点
CENTER_COLOR = (255, 255, 0)
CAM_COLOR = (0, 200, 255)
HUD_COLOR = (230, 230, 230)
HUD_DIM = (185, 185, 185)
MODE_COLORS = {"LEVEL": (0, 255, 120), "LOCK": (0, 200, 255),
               "HOME": (0, 120, 255), "NO HAND": (110, 110, 110)}
PLAN_BG = (255, 255, 255)
PLAN_GRID = (238, 238, 238)
PLAN_GRID_MAJOR = (222, 222, 222)
PLAN_AXIS = (120, 120, 120)
PLAN_ARM = (200, 110, 40)           # BGR，需求 9.3
PLAN_PALM = (0, 0, 220)
PLAN_ZONE_FILL = (236, 247, 236)    # 绿带（浅绿填充，BGR）
PLAN_ZONE_EDGE = (176, 214, 176)
PLAN_CEILING = (150, 150, 230)

PLAN_WINDOW = "arm plan view"
CAM_WINDOW = "palm follow"
PLAN_W, PLAN_H = arm.PLAN_WIDTH, arm.PLAN_HEIGHT
PLAN_VIEW = arm.PLAN_VIEW
PLAN_PAD = arm.PLAN_PAD
PLAN_SNAP = arm.PLAN_SNAP
PALM_TRAIL = arm.PALM_TRAIL

KEY_HELP = "[q]quit [c]calib [r]reset [p]print [1/2/3]ref [h]home"


# ================================================================ 绘制小件
def ip(point) -> Tuple[int, int]:
    return (int(round(point[0])), int(round(point[1])))


def fdeg(deg: float) -> str:
    """角度显示：永远在 ±180 内、一位小数，-0.0 打成 0.0。

    云台是 0~360 的环形量，直接 %360 会闪成 0/360，向左转 20° 还会显示成 340。
    """
    v = arm.deg180(deg)
    return "   0.0" if abs(v) < 0.05 else f"{v:+6.1f}"


def put_label(frame, text: str, center, color=(0, 255, 255), scale: float = 0.55) -> None:
    """带底色的小标签，超出画面自动夹回来。"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2 if scale >= 0.5 else 1
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    h, w = frame.shape[:2]
    x = max(2, min(w - tw - 8, int(center[0]) - tw // 2))
    y = max(th + 6, min(h - base - 4, int(center[1])))
    cv2.rectangle(frame, (x - 5, y - th - 5), (x + tw + 5, y + base + 1), (18, 18, 18), -1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def dashed(frame, p1, p2, color, width: int = 1, dash: int = 10) -> None:
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    steps = max(2, int(math.hypot(x2 - x1, y2 - y1) / dash))
    for i in range(0, steps, 2):
        a = (x1 + (x2 - x1) * i / steps, y1 + (y2 - y1) * i / steps)
        b = (x1 + (x2 - x1) * (i + 1) / steps, y1 + (y2 - y1) * (i + 1) / steps)
        cv2.line(frame, ip(a), ip(b), color, width, cv2.LINE_AA)


def draw_gimbal(frame, at, direction: str) -> None:
    """右上角状态牌：只有三种（FR-08）—— 往左 / 往右 / 不需要。

    方向**以画面为准**：掌心在画面左边显示往左。
    （镜像开着时机器人实际转向和画面左右是反的，看 yaw 的增减方向即可。）
    """
    if not direction:
        return
    text = arm.GIMBAL_TEXT.get(direction, direction)
    color = (30, 160, 30) if direction == arm.GIMBAL_CENTER else (30, 110, 220)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2
    (tw, tht), _ = cv2.getTextSize(text, font, scale, thick)
    pad, icon = 10, 26
    box_w, box_h = tw + pad * 2 + icon + 6, tht + pad * 2
    x1, y0 = int(at[0]), int(at[1])
    x0 = x1 - box_w
    cv2.rectangle(frame, (x0, y0), (x1, y0 + box_h), (24, 24, 24), -1)
    cv2.rectangle(frame, (x0, y0), (x1, y0 + box_h), color, 1, cv2.LINE_AA)
    cy = y0 + box_h // 2
    cx = x0 + pad + icon // 2
    if direction == arm.GIMBAL_CENTER:
        cv2.circle(frame, (cx, cy), 7, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 11, color, 1, cv2.LINE_AA)
    else:
        s = 1 if direction == arm.GIMBAL_LEFT else -1
        cv2.fillConvexPoly(frame, np.array(
            [(cx - s * 10, cy), (cx + s * 7, cy - 10), (cx + s * 7, cy + 10)],
            np.int32), color, cv2.LINE_AA)
    cv2.putText(frame, text, (x0 + pad + icon + 4, cy + tht // 2), font, scale,
                color, thick, cv2.LINE_AA)


def draw_hand(frame, norm, fresh: bool, target_id: int = MIDDLE_MCP) -> None:
    """21 个关节点全画出来：一眼看出模型抓到了什么。"""
    if norm is None or len(norm) < 21:
        return
    h, w = frame.shape[:2]
    pts = [(int(round(norm[i][0] * w)), int(round(norm[i][1] * h))) for i in range(21)]
    bone = HAND_COLOR if fresh else HAND_STALE_COLOR
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], bone, 2, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        radius = 5 if i == WRIST else (4 if i in FINGERTIPS else 3)
        cv2.circle(frame, pt, radius, bone, -1, cv2.LINE_AA)
    for i in PALM_IDS:                       # 掌心五点（测距用的那圈）
        cv2.circle(frame, pts[i], 5, (0, 160, 255), 1, cv2.LINE_AA)
    cv2.drawMarker(frame, pts[target_id], TARGET_COLOR, cv2.MARKER_CROSS, 22, 2,
                   cv2.LINE_AA)


def draw_camera(frame, norm, state: State, serial_text: str, extra: str = "",
                sighting: Optional[Sighting] = None,
                timing: str = "") -> None:
    """摄像头窗（FR-10）：骨架 + 目标红点 + 画面中心 + 误差箭头 + 全部数值。

    `norm` 传的是**平滑后**的关键点（画面上骨架不抖），中心/箭头用同一套坐标，
    所以"红点"和"骨架"永远一致。
    """
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2

    draw_hand(frame, norm, state.fresh)

    # 画面正中：这是「中指掌根要待的地方」
    cv2.line(frame, (cx - 26, cy), (cx + 26, cy), CENTER_COLOR, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - 26), (cx, cy + 26), CENTER_COLOR, 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 34, CENTER_COLOR, 1, cv2.LINE_AA)
    put_label(frame, "CENTER", (cx, cy + 52), color=CENTER_COLOR, scale=0.45)

    if norm is not None and len(norm) >= 21:
        tu = int(round(norm[MIDDLE_MCP][0] * w))
        tv = int(round(norm[MIDDLE_MCP][1] * h))
        if 0 <= tu < w and 0 <= tv < h:      # 目标点出了画面就别画箭头（会拉到框外）
            cv2.circle(frame, (tu, tv), 7, TARGET_COLOR, -1, cv2.LINE_AA)
            cv2.circle(frame, (tu, tv), 12, TARGET_COLOR, 1, cv2.LINE_AA)
            cv2.arrowedLine(frame, (cx, cy), (tu, tv), TARGET_COLOR, 2, cv2.LINE_AA,
                            tipLength=0.25)
            put_label(frame, f"MIDDLE MCP  dx{tu - cx:+d} dy{tv - cy:+d}",
                      (tu, tv - 26), color=TARGET_COLOR)

    # ---- HUD（9.2）----
    lines: List[Tuple[str, Tuple[int, int, int]]] = [
        (f"GIMBAL {fdeg(state.yaw)} deg   S {state.shoulder:5.1f}"
         f"   E {state.elbow:5.1f}   W {state.wrist:5.1f}", HUD_COLOR),
    ]
    mode_color = MODE_COLORS.get(state.mode, (90, 90, 240))
    dist = state.standoff if state.standoff is not None else (state.dist or 0.0)
    hold = "" if state.holds_distance else "  (no dist)"
    lines.append((f"{state.mode:<8} aim {state.aim:+6.1f}deg"
                  f"   dist {100 * dist:5.1f}cm"
                  f"   target {state.standoff_target * 100:.0f}cm{hold}", mode_color))
    if state.palm is not None:
        lines.append((f"palm x {state.palm[0]:+.3f}m  y {state.palm[1]:+.3f}m"
                      f"  lateral {state.lateral:+.3f}m", HUD_DIM))
        steady = "STEADY" if state.quiet else "follow"
        lines.append((f"H palm {100 * state.palm_h:5.1f}cm"
                      f"   H cam {100 * state.cam_h:5.1f}cm"
                      f"   dv {100 * (state.palm_h - state.cam_h):+5.1f}cm   {steady}",
                      HUD_DIM))
        z = f"{100 * state.dist:5.1f}cm" if state.dist is not None else "  --  "
        tag = "FREEZE" if state.gated else "ok"
        px = sighting.px if sighting is not None else 0.0
        spread = sighting.spread if sighting is not None else 0.0
        err = 100.0 * (dist - state.standoff_target)
        lines.append((f"z {z}  px {px:5.1f}  spread {100 * spread:4.1f}%  {tag}"
                      f"   standoff err {err:+5.1f}cm   serial {serial_text}", HUD_DIM))
    else:
        lines.append((f"waiting for a hand ...   serial {serial_text}", HUD_DIM))
    if extra:
        lines.append((extra, (120, 220, 255)))

    pad, y = 8, 8
    box_w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
                for t, _ in lines) + 2 * pad
    cv2.rectangle(frame, (6, 6), (6 + box_w + 6, 12 + 22 * len(lines)), (0, 0, 0), -1)
    for text, color in lines:
        y += 22
        cv2.putText(frame, text, (6 + pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1,
                    cv2.LINE_AA)
    if timing:
        (tw, _), _ = cv2.getTextSize(timing, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(frame, timing, (w - tw - 12, h - 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, HUD_DIM, 1, cv2.LINE_AA)
    cv2.putText(frame, KEY_HELP, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                HUD_DIM, 1, cv2.LINE_AA)


# ================================================================ 预览窗（FR-09）
class PlanView:
    """白底示意图的坐标换算：底座在原点，x 向右 = 离底座的距离，y 向上 = 高度。"""

    __slots__ = ("w", "h", "x0", "x1", "y0", "y1", "scale", "left", "bottom")

    def __init__(self, size=(PLAN_W, PLAN_H), view=PLAN_VIEW, pad: int = PLAN_PAD):
        self.w, self.h = size
        self.x0, self.x1, self.y0, self.y1 = view
        self.scale = min((self.w - 2 * pad) / (self.x1 - self.x0),
                         (self.h - 2 * pad) / (self.y1 - self.y0))
        self.left = (self.w - (self.x1 - self.x0) * self.scale) / 2.0
        self.bottom = (self.h + (self.y1 - self.y0) * self.scale) / 2.0

    def px(self, x: float, y: float) -> Tuple[int, int]:
        return (int(round(self.left + (x - self.x0) * self.scale)),
                int(round(self.bottom - (y - self.y0) * self.scale)))

    def length(self, meters: float) -> int:
        return max(1, int(round(meters * self.scale)))


class AutoView:
    """自动取景：把机械臂和手掌都框进画面，变化做指数平滑（不会一跳一跳）。"""

    def __init__(self, view=PLAN_VIEW, alpha: float = 0.15,
                 min_span=(0.55, 0.45), pad_m: float = 0.11):
        self.view = list(view)
        self.alpha = alpha
        self.min_span = min_span
        self.pad_m = pad_m
        self._primed = False

    def update(self, xs: List[float], ys: List[float]) -> List[float]:
        x0, x1 = min(xs) - self.pad_m, max(xs) + self.pad_m
        y0, y1 = min(ys) - self.pad_m, max(ys) + self.pad_m
        if x1 - x0 < self.min_span[0]:        # 至少留出能看清整条臂的视野
            mid = (x0 + x1) / 2.0
            x0, x1 = mid - self.min_span[0] / 2.0, mid + self.min_span[0] / 2.0
        if y1 - y0 < self.min_span[1]:
            mid = (y0 + y1) / 2.0
            y0, y1 = mid - self.min_span[1] / 2.0, mid + self.min_span[1] / 2.0
        target = (x0, x1, y0, y1)
        if not self._primed:                  # 第一帧直接就位（图片模式只画一次）
            self.view = list(target)
            self._primed = True
        else:
            a = self.alpha
            self.view = [self.view[i] + (target[i] - self.view[i]) * a for i in range(4)]
        return self.view


_PLAN_VIEW = AutoView()          # 就一个预览窗，模块级存一份自动取景状态

# 复用的画布 + 静态层缓存（9ms -> 3.1ms，FR-12）
_PLAN_CANVAS: Optional[np.ndarray] = None
_PLAN_STATIC: Optional[np.ndarray] = None
_PLAN_STATIC_KEY: Optional[Tuple[int, ...]] = None


def _plan_canvas(size) -> np.ndarray:
    global _PLAN_CANVAS
    w, h = size
    c = _PLAN_CANVAS
    if c is None or c.shape[0] != h or c.shape[1] != w:
        c = _PLAN_CANVAS = np.empty((h, w, 3), np.uint8)
    return c


def _plan_static(size, view, standoff: float) -> np.ndarray:
    """静态层：底色 + 绿带 + 平视上限线 + 网格 + 坐标轴 + 可达圈 + 图例。

    只在取景（量化后）或 standoff 变化时重画 —— 这是预览能跑 15Hz 的前提。
    """
    global _PLAN_STATIC, _PLAN_STATIC_KEY
    key = (size[0], size[1], int(round(standoff * 1000.0))) \
        + tuple(int(round(v * PLAN_SNAP)) for v in view)
    if _PLAN_STATIC_KEY == key and _PLAN_STATIC is not None:
        return _PLAN_STATIC

    pv = PlanView(size, view)
    w, h = size
    img = _PLAN_STATIC
    if img is None or img.shape[0] != h or img.shape[1] != w:
        img = np.empty((h, w, 3), np.uint8)
    # 用 rectangle 铺底（memset 级），np.full 每帧重新分配 2MB 要 ~4ms
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), PLAN_BG, -1)

    # ---- 控距区（绿带）：手放这里机械臂才能保持目标距离 ----
    # 注意它**不是**"能平视的范围"——平视只跟高度有关（下面的红虚线），
    # 手跑到绿带外面也照样平视锁定，只是距离变成实际能达到的值。
    zone = distance_zone(standoff)
    if zone:
        poly = [pv.px(hi, hh) for _, hi, hh in zone]
        poly += [pv.px(lo, hh) for lo, _, hh in reversed(zone)]
        arr = np.array(poly, np.int32)
        cv2.fillPoly(img, (arr,), PLAN_ZONE_FILL, cv2.LINE_AA)
        cv2.polylines(img, (arr,), True, PLAN_ZONE_EDGE, 1, cv2.LINE_AA)

    # ---- 网格：5cm 细线、10cm 粗线并标数 ----
    x = math.floor(pv.x0 / 0.05) * 0.05
    while x <= pv.x1 + 1e-9:
        major = abs(x * 10.0 - round(x * 10.0)) < 1e-6
        p1, p2 = pv.px(x, pv.y0), pv.px(x, pv.y1)
        cv2.line(img, p1, p2, PLAN_GRID_MAJOR if major else PLAN_GRID, 1, cv2.LINE_AA)
        if major and abs(x) > 1e-6 and p2[1] < h - 30:
            cv2.putText(img, f"{x * 100:.0f}", (p1[0] + 2, p2[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1, cv2.LINE_AA)
        x += 0.05
    y = math.floor(pv.y0 / 0.05) * 0.05
    while y <= pv.y1 + 1e-9:
        major = abs(y * 10.0 - round(y * 10.0)) < 1e-6
        p1, p2 = pv.px(pv.x0, y), pv.px(pv.x1, y)
        cv2.line(img, p1, p2, PLAN_GRID_MAJOR if major else PLAN_GRID, 1, cv2.LINE_AA)
        if major and abs(y) > 1e-6:
            cv2.putText(img, f"{y * 100:.0f}", (p1[0] + 4, p1[1] - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1, cv2.LINE_AA)
        y += 0.05

    # ---- 两根轴 ----
    o = pv.px(0.0, 0.0)
    cv2.arrowedLine(img, pv.px(pv.x0, 0.0), pv.px(pv.x1, 0.0),
                    PLAN_AXIS, 1, cv2.LINE_AA, tipLength=0.008)
    cv2.arrowedLine(img, pv.px(0.0, pv.y0), pv.px(0.0, pv.y1),
                    PLAN_AXIS, 1, cv2.LINE_AA, tipLength=0.008)
    cv2.putText(img, "x", (pv.px(pv.x1, 0.0)[0] - 22, o[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, PLAN_AXIS, 1, cv2.LINE_AA)
    cv2.putText(img, "y", (o[0] + 7, pv.px(0.0, pv.y1)[1] + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, PLAN_AXIS, 1, cv2.LINE_AA)

    # ---- 可达圈：腕点能站的半径范围（肘角 20~160 -> 5.6 / 31.5cm）----
    for radius in (arm.D_MIN, arm.D_MAX):
        cv2.ellipse(img, o, (int(radius * pv.scale), int(radius * pv.scale)),
                    0, 0, 360, (215, 215, 215), 1, cv2.LINE_AA)

    # ---- 平视上限：掌心高度超过这条线就做不到平视 -> 回 HOME ----
    top = level_top()
    ty = pv.px(pv.x0, top)[1]
    dashed(img, (pv.px(pv.x0, top)[0], ty), (pv.px(pv.x1, top)[0], ty),
           PLAN_CEILING, 2, 12)
    put_label(img, f"LEVEL CEILING  y={top * 100:.1f}cm  (higher -> HOME)",
              (pv.px(pv.x0, top)[0] + 170, ty - 14), color=(60, 60, 200), scale=0.48)

    cv2.putText(img,
                f"x = distance from base [cm]    y = height above base [cm]"
                f"    green = {standoff * 100:.0f}cm distance zone"
                f"    grey = wrist reach {arm.D_MIN * 100:.1f}~{arm.D_MAX * 100:.1f}cm",
                (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 185, 185), 1,
                cv2.LINE_AA)

    _PLAN_STATIC, _PLAN_STATIC_KEY = img, key
    return img


def draw_plan(state: State, hfov_deg: float, size=(PLAN_W, PLAN_H)) -> np.ndarray:
    """白底 2D 预览：机械臂 + 手掌红点 + x/y 轴投影线 + 控距区 + 平视上限。

    返回的画布是**复用**的：连续两帧拿到的是同一个数组。要留着就自己 copy。
    """
    pose = state.pose
    palm = state.palm
    trail = state.trail
    target = state.standoff_target

    # 自动取景：机械臂三个点 + 掌心 + 控距区 + 平视上限，都框进来
    zone = distance_zone(target)
    xs = [0.0, pose.elbow[0], pose.wrist[0], pose.cam[0]]
    ys = [0.0, pose.elbow[1], pose.wrist[1], pose.cam[1], level_top()]
    if zone:
        xs += [zone[0][0], zone[0][1], zone[-1][0], zone[-1][1]]
    if palm is not None:
        xs.append(palm[0])
        ys.append(palm[1])
    # 取景量化后再用：静态层和动态层必须用同一个取景，否则网格和机械臂会错开
    view = [round(v * PLAN_SNAP) / PLAN_SNAP for v in _PLAN_VIEW.update(xs, ys)]
    pv = PlanView(size, view)
    canvas = _plan_canvas(size)
    np.copyto(canvas, _plan_static(size, view, target))
    w, h = size

    # ---- 红点历史（越新越深）----
    n = len(trail)
    if n >= 2:
        for i in range(0, n, 4):
            p = trail[i]
            k = i / (n - 1)
            cv2.circle(canvas, pv.px(p[0], p[1]), 2,
                       (int(120 + 130 * k), int(160 + 60 * k), 255), -1, cv2.LINE_AA)

    # ---- 机械臂：大臂/小臂/夹子三段折线 + 肘/腕/相机圆点 ----
    base = pv.px(0.0, 0.0)
    elbow = pv.px(*pose.elbow)
    wrist = pv.px(*pose.wrist)
    cam = pv.px(*pose.cam)
    grip = pose.grip
    grip_tip = pv.px(pose.cam[0] + grip[0] * 0.035, pose.cam[1] + grip[1] * 0.035)

    # 视野：以光轴为中心 ±HFOV/2
    half = math.radians(hfov_deg / 2.0)
    heading = math.atan2(grip[1], grip[0])
    for sign in (1, -1):
        tip = pv.px(pose.cam[0] + math.cos(heading + sign * half) * 0.30,
                    pose.cam[1] + math.sin(heading + sign * half) * 0.30)
        dashed(canvas, cam, tip, (200, 220, 235), 1, 8)

    cv2.line(canvas, base, elbow, PLAN_ARM, 5, cv2.LINE_AA)
    cv2.line(canvas, elbow, wrist, PLAN_ARM, 4, cv2.LINE_AA)
    cv2.line(canvas, wrist, cam, (150, 120, 40), 3, cv2.LINE_AA)
    cv2.arrowedLine(canvas, cam, grip_tip, (60, 60, 60), 2, cv2.LINE_AA, tipLength=0.9)
    for p, radius in ((base, 7), (elbow, 6), (wrist, 5)):
        cv2.circle(canvas, p, radius, (30, 30, 200), -1, cv2.LINE_AA)
        cv2.circle(canvas, p, radius + 2, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(canvas, cam, 4, CAM_COLOR, -1, cv2.LINE_AA)
    put_label(canvas, "BASE", (base[0] - 4, base[1] + 34), color=(120, 120, 120),
              scale=0.45)
    put_label(canvas, "CAM", (cam[0] - 6, cam[1] + 28), color=(140, 110, 20), scale=0.42)

    # ---- 云台该怎么左右转（FR-08）----
    draw_gimbal(canvas, (w - 16, 96), state.gimbal)

    # ---- 手掌红点：这就是"在 xy 轴上的效果预览" ----
    if palm is not None:
        pr, ph = palm
        dot = pv.px(pr, ph)
        foot_x = pv.px(pr, 0.0)
        foot_y = pv.px(0.0, ph)
        dashed(canvas, dot, foot_x, (90, 90, 230), 2, 9)      # 到两根轴的投影虚线
        dashed(canvas, dot, foot_y, (90, 90, 230), 2, 9)
        cv2.circle(canvas, foot_x, 4, (60, 60, 220), -1, cv2.LINE_AA)
        cv2.circle(canvas, foot_y, 4, (60, 60, 220), -1, cv2.LINE_AA)
        put_label(canvas, f"x={pr * 100:+.1f}cm", (foot_x[0], foot_x[1] + 24),
                  color=(30, 30, 190), scale=0.5)
        put_label(canvas, f"y={ph * 100:+.1f}cm", (foot_y[0], foot_y[1] - 12),
                  color=(30, 30, 190), scale=0.5)

        # 目标距离站位圈（相机应该待在这个圈上）
        cv2.circle(canvas, dot, pv.length(target), (150, 190, 150), 1, cv2.LINE_AA)
        # 相机 -> 手掌：实测距离，差 <1.5cm 变绿
        if state.standoff is not None:
            close = abs(state.standoff - target) < 0.015
            color = (60, 170, 60) if close else (40, 130, 230)
            cv2.line(canvas, cam, dot, color, 2, cv2.LINE_AA)
            at = (cam[0] + (dot[0] - cam[0]) * 0.62, cam[1] + (dot[1] - cam[1]) * 0.62)
            put_label(canvas, f"{100 * state.standoff:.1f}cm", at, color=color, scale=0.5)

        cv2.circle(canvas, dot, 9, PLAN_PALM, -1, cv2.LINE_AA)
        cv2.circle(canvas, dot, 15, PLAN_PALM, 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, dot, (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        label_x = dot[0] - 150 if dot[0] > 0.58 * w else dot[0] + 150
        put_label(canvas, f"PALM  x={pr * 100:+.1f}cm  y={ph * 100:+.1f}cm",
                  (label_x, dot[1] - 46), color=(40, 40, 200), scale=0.52)

    # ---- 顶部三行文字（9.1）----
    cv2.putText(canvas, f"GIMBAL {fdeg(state.yaw)} deg   S {state.shoulder:5.1f}"
                        f"   E {state.elbow:5.1f}   W {state.wrist:5.1f}",
                (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
    mode_color = {"LEVEL": (30, 150, 30), "LOCK": (30, 140, 200),
                  "HOME": (30, 100, 220)}.get(state.mode, (110, 110, 110))
    cv2.putText(canvas, f"{state.mode}   aim {state.aim:+.1f}deg"
                        f"   target standoff {target * 100:.0f}cm",
                (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mode_color, 1, cv2.LINE_AA)
    if state.standoff is not None:
        note = "dist held" if state.holds_distance else "OUT OF RANGE, still locked"
        cv2.putText(canvas, f"standoff {100 * state.standoff:.1f}cm"
                            f"   lateral {state.lateral:+.3f}m   {note}",
                    (14, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1,
                    cv2.LINE_AA)
    else:
        cv2.putText(canvas, "waiting for a hand ...", (14, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    return canvas


def compose(camera_bgr: np.ndarray, plan_bgr: np.ndarray) -> np.ndarray:
    """把两个窗口拼成一张图（demo/截图用）。"""
    h = max(camera_bgr.shape[0], plan_bgr.shape[0])
    w = camera_bgr.shape[1] + plan_bgr.shape[1] + 8
    out = np.full((h, w, 3), 30, np.uint8)
    out[:camera_bgr.shape[0], :camera_bgr.shape[1]] = camera_bgr
    cw = camera_bgr.shape[1] + 8
    out[:plan_bgr.shape[0], cw:cw + plan_bgr.shape[1]] = plan_bgr
    return out


# ================================================================ 虚拟手（demo / 自检）
def hand_shape() -> np.ndarray:
    """一只正对镜头、手指朝上的右手（21x3，米，掌心五点质心在原点）。

    长度按 palm_distance 的解剖先验 + MC_RATIO 摆，所以测距能原样反解出真实距离，
    demo / 自检才有意义。
    """
    ref = REFERENCES["palm_pinky"].size_m       # 腕 -> 小指根 85mm
    pts = np.zeros((21, 3), dtype=np.float64)
    fan = {INDEX_MCP: 14.0, MIDDLE_MCP: -2.0, RING_MCP: -18.0, PINKY_MCP: -32.0}
    for idx, deg in fan.items():
        length = ref * MC_RATIO[idx]
        ang = math.radians(deg)
        pts[idx] = (length * math.sin(ang), 0.0, length * math.cos(ang))
    for idx, deg in ((THUMB_CMC, 58.0), (THUMB_MCP, 62.0)):    # 拇指按比例摆在掌侧
        length = ref * MC_RATIO[idx]
        ang = math.radians(deg)
        pts[idx] = (length * math.sin(ang), 0.0, length * math.cos(ang))
    pts[3] = pts[THUMB_MCP] + (0.030, 0.0, 0.014)
    pts[THUMB_TIP] = pts[3] + (0.026, 0.0, 0.006)
    fingers = (((5, 6, 7, 8), (0.040, 0.024, 0.021)),      # 四指各接三段
               ((9, 10, 11, 12), (0.045, 0.027, 0.022)),
               ((13, 14, 15, 16), (0.042, 0.026, 0.020)),
               ((17, 18, 19, 20), (0.033, 0.020, 0.017)))
    for (mcp, pip, dip, tip), lengths in fingers:
        direction = pts[mcp] - pts[WRIST]
        direction = direction / max(np.linalg.norm(direction), 1e-9)
        pts[pip] = pts[mcp] + direction * lengths[0]
        pts[dip] = pts[pip] + direction * lengths[1]
        pts[tip] = pts[dip] + direction * lengths[2]
    pts -= pts[list(PALM_IDS)].mean(axis=0)      # 掌心五点质心挪到原点
    return pts


HAND_SHAPE = hand_shape()


def in_frame(norm: Optional[np.ndarray], margin: float = arm.FRAME_MARGIN) -> bool:
    """目标点（中指掌根）是不是真的在画面里 —— 手跑出画面就该"看不见"。"""
    if norm is None:
        return False
    u, v = float(norm[MIDDLE_MCP, 0]), float(norm[MIDDLE_MCP, 1])
    return margin <= u <= 1.0 - margin and margin <= v <= 1.0 - margin


def virtual_landmarks(palm_xyz: Tuple[float, float, float], yaw_deg: float,
                      pose: ArmPose, focal: float, width: int,
                      height: int) -> Optional[np.ndarray]:
    """把虚拟手掌摆到世界里的 (X, Y, Z)，投影成 MediaPipe 风格的归一化关键点。

    返回 None 表示手掌跑到相机后面去了（这一帧看不见）。
    """
    px_, py_, pz_ = palm_xyz
    yaw = math.radians(yaw_deg)
    # 世界 -> 手臂平面（r 沿光轴水平方向，l 横向，h 高度）
    r = px_ * math.cos(yaw) + py_ * math.sin(yaw)
    lateral = -px_ * math.sin(yaw) + py_ * math.cos(yaw)
    phi = math.radians(pose.phi)
    cr, ch = pose.cam

    dr, dh = r - cr, pz_ - ch
    zc = dr * math.cos(phi) + dh * math.sin(phi)
    yc = dr * math.sin(phi) - dh * math.cos(phi)
    if zc < 0.02:
        return None
    xc = -lateral

    # 手系 (x 右, z 指向前, y 掌面法线) -> 相机系 (x 右, y 下, z 前)
    local = HAND_SHAPE
    cam = np.empty_like(local)
    cam[:, 0] = xc + local[:, 0]
    cam[:, 1] = yc - local[:, 2]
    cam[:, 2] = zc + local[:, 1]
    if np.any(cam[:, 2] < 0.02):
        return None

    norm = np.zeros((21, 3), dtype=np.float64)
    norm[:, 0] = (width / 2.0 + focal * cam[:, 0] / cam[:, 2]) / width
    norm[:, 1] = (height / 2.0 + focal * cam[:, 1] / cam[:, 2]) / height
    return norm


_DEMO_BG: Dict[Tuple[int, int], np.ndarray] = {}


def demo_background(width: int, height: int) -> np.ndarray:
    """demo 用的假摄像头底图：只建一次，之后每帧 copy。"""
    bg = _DEMO_BG.get((width, height))
    if bg is not None:
        return bg
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    d = np.sqrt(((xx - width / 2) / (width / 2)) ** 2
                + ((yy - height / 2) / (height / 2)) ** 2)
    vignette = np.clip(1.15 - 0.45 * d, 0.35, 1.0)[..., None]
    bg = (np.full((height, width, 3), (34, 36, 40), np.float32) * vignette).astype(np.uint8)
    cv2.putText(bg, "SYNTHETIC CAMERA (--demo)", (14, height - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
    _DEMO_BG[(width, height)] = bg
    return bg


def render_demo_camera(norm: Optional[np.ndarray], state: State,
                       width: int, height: int, serial_text: str,
                       sighting: Optional[Sighting] = None) -> np.ndarray:
    frame = demo_background(width, height).copy()
    draw_camera(frame, norm, state, serial_text, sighting=sighting)
    return frame


# ================================================================ 观测流水线（感知层）
def norm_array(hand_landmarks) -> np.ndarray:
    """MediaPipe 的 landmark 列表 -> 21x3 数组（已经是数组就原样返回）。"""
    if isinstance(hand_landmarks, np.ndarray):
        return hand_landmarks
    return np.array([(lm.x, lm.y, lm.z) for lm in hand_landmarks], dtype=np.float64)


def sighting_from(est: PalmDistanceEstimator, norm) -> Optional[Sighting]:
    """一组关键点 -> 观测；没有手、或者测不出距离就返回 None。

    估计器本身**不做平滑**（filter_mode="none"、hold_spread=0），
    所有平滑都在 PalmLoop 里（FR-11）—— 这样机械臂自己的位移不会混进闭环。
    """
    if norm is None or len(norm) < 21:
        return None
    arr = norm if isinstance(norm, np.ndarray) else landmarks_to_array(norm)
    meas = est.measure(arr)
    if meas is None or not math.isfinite(meas.z):
        return None
    w, h = est.width, est.height
    u, v = float(arr[MIDDLE_MCP, 0]) * w, float(arr[MIDDLE_MCP, 1]) * h
    return Sighting(u=u, v=v, z=float(meas.z), px=float(meas.px),
                    spread=float(meas.spread), held=bool(meas.held))


def segment_px(arr: np.ndarray, est: PalmDistanceEstimator) -> Tuple[float, float]:
    """参考段像素长度（2D / 带倾角的 3D），避免再 import 一次 palm_distance。"""
    i, j = est.ref.pair
    dx = (arr[j, 0] - arr[i, 0]) * est.width
    dy = (arr[j, 1] - arr[i, 1]) * est.height
    dz = (arr[j, 2] - arr[i, 2]) * est.width
    return math.hypot(dx, dy), math.sqrt(dx * dx + dy * dy + dz * dz)


class HandPicker:
    """FR-01 主手选择：门内跟、门外等、从未锁定取最近。

    * 已有跟踪目标：只在上一帧目标点附近（画面 22% x 30% 的门内）找最近的一只
    * 门内没有：原地等 SWITCH_GRACE=0.35s，不许随手换另一只
    * 从未锁定过：取参考段像素最长（离得最近、最可信）的一只
    """

    __slots__ = ("_last", "_miss")

    def __init__(self) -> None:
        self._last: Optional[Tuple[float, float]] = None
        self._miss = 0.0

    def reset(self) -> None:
        self._last = None
        self._miss = 0.0

    def pick(self, result, est: PalmDistanceEstimator, dt: float = 0.0):
        hands = getattr(result, "hand_landmarks", None) or []
        if not hands:
            self._miss += dt
            return None, ""
        cands = []
        for index, hand in enumerate(hands):
            arr = norm_array(hand)
            u = float(arr[MIDDLE_MCP, 0]) * est.width
            v = float(arr[MIDDLE_MCP, 1]) * est.height
            name = ""
            if result.handedness and index < len(result.handedness):
                name = result.handedness[index][0].category_name
            cands.append((arr, u, v, segment_px(arr, est)[1], name))

        if self._last is not None:
            lu, lv = self._last
            gate_x = 0.11 * est.width           # 22% 宽的门 -> 半宽 11%
            gate_y = 0.15 * est.height          # 30% 高的门 -> 半高 15%
            inside = [c for c in cands
                      if abs(c[1] - lu) <= gate_x and abs(c[2] - lv) <= gate_y]
            if inside:
                best = min(inside, key=lambda c: math.hypot(c[1] - lu, c[2] - lv))
            elif self._miss < arm.SWITCH_GRACE:
                self._miss += dt
                return None, ""                 # 原地等，不许随手换另一只
            else:
                best = min(cands, key=lambda c: math.hypot(c[1] - lu, c[2] - lv))
        else:
            best = max(cands, key=lambda c: c[3])   # 从未锁定：参考段最长
        self._last = (best[1], best[2])
        self._miss = 0.0
        return best[0], best[4]


def make_estimator(args) -> PalmDistanceEstimator:
    """建测距器：估计器内部**不做平滑**（FR-01 第 2 条）。"""
    return PalmDistanceEstimator(
        hfov_deg=args.hfov, ref_key=args.ref, use_3d=args.use_3d,
        size_source=args.size_source, calib=load_calib(args.calib_file),
        filter_mode="none", hold_spread=0.0, vote=args.vote,
    )


# ================================================================ 传输（发一帧）
def motor_ids(args) -> Tuple[int, ...]:
    """电机 ID 表：第 0 路是云台（底座），--gimbal-id 可以换成别的号。"""
    return (int(args.gimbal_id),) + tuple(arm.MOTOR_IDS[1:])


def publish(sender, loop: PalmLoop, state: State, dt: float, now: float,
            force: bool = False) -> bool:
    """把当前 4 个角度 + dt 发出去（JSON 有额外字段就先 feed）。"""
    if sender is None:
        return False
    cmd = ArmCommand(*loop.angles(), float(dt))
    if isinstance(sender, SerialJsonSender):
        sender.feed(loop.payload(state))
    return bool(sender.send(cmd, now, force=force))


# ================================================================ 摄像头主流程
def open_camera(args):
    cap = cv2.VideoCapture(args.camera,
                           cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, arm.CAMERA_BUFFERSIZE)   # 积压时丢过期帧
    return cap


def run_video(args, model_path: Path) -> int:
    cap = open_camera(args)
    if cap is None:
        print(f"[error] 打不开 {args.camera} 号摄像头（--camera 换一个试试）")
        return 1
    ok, probe = cap.read()
    if not ok:
        cap.release()
        print("[error] 读不到画面")
        return 1
    height, width = probe.shape[:2]

    landmarker = build_landmarker(model_path, args.max_hands, video_mode=True)
    est = make_estimator(args)
    est.set_image_size(width, height)

    loop = PalmLoop(start_yaw=args.start_yaw, standoff=args.standoff)
    loop.set_image_size(width, height, est.focal_px)
    loop.mirror = bool(args.mirror)          # 画面翻过，横向符号得跟着翻
    picker = HandPicker()

    sender = None
    if not args.no_serial:
        sender = make_sender(args.protocol, port=args.port, baud=args.baud,
                             hz=args.send_hz, span=args.pwm_span,
                             zero=args.pwm_zero, group_prefix=args.group_prefix,
                             ids=motor_ids(args))
        sender.open()

    scale = max(1, round(args.window_width / width))
    cv2.namedWindow(CAM_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(CAM_WINDOW, width * scale, height * scale)
    cv2.namedWindow(PLAN_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(PLAN_WINDOW, PLAN_W, PLAN_H)

    last_ts = 0
    extra, extra_until = "", 0.0
    prev = time.perf_counter()
    plan_canvas: Optional[np.ndarray] = None
    next_plan = 0.0
    plan_interval = 1.0 / args.plan_fps if args.plan_fps > 0 else 0.0
    frame_index = 0
    last_norm = None
    detect_ms = draw_ms = 0.0
    fps = 0.0
    fps_stamp, fps_frames = prev, 0

    def flash(message: str) -> None:
        nonlocal extra, extra_until
        extra = message
        extra_until = time.perf_counter() + 2.5

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[warn] 读帧失败，重试")
                if cv2.waitKey(30) & 0xFF in (27, ord("q")):
                    break
                continue

            now = time.perf_counter()
            dt = min(max(now - prev, 1e-3), 0.2)
            prev = now
            if args.mirror:
                frame = cv2.flip(frame, 1)

            # ---- 隔帧检测（FR-12 省算力开关）：中间帧照常跑控制、照常刷新画面 ----
            frame_index += 1
            every = max(1, args.detect_every)
            detect = (frame_index % every) == 0 or frame_index == 1
            sighting = None
            if detect:
                t0 = time.perf_counter()
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                ts = max(int(now * 1000), last_ts + 1)
                last_ts = ts
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                detect_ms = 0.9 * detect_ms + 0.1 * (time.perf_counter() - t0) * 1000.0
                last_norm, name = picker.pick(result, est, dt)
                if last_norm is not None:
                    sighting = sighting_from(est, last_norm)
                    if sighting is not None:
                        loop.hand_name = name
                    elif now - loop.last_seen > arm.HOLD_SECONDS:
                        picker.reset()

            loop.step(now, sighting, dt, stale=not detect)
            state = loop.state()
            if extra and now > extra_until:
                extra = ""

            fps_frames += 1
            if now - fps_stamp >= 0.5:
                fps = fps_frames / (now - fps_stamp)
                fps_stamp, fps_frames = now, 0

            t1 = time.perf_counter()
            timing = (f"{fps:4.1f}fps  detect {detect_ms:4.1f}ms  draw {draw_ms:4.1f}ms"
                      f"  " + ("every frame" if every == 1 else f"every {every} frames"))
            draw_camera(frame, loop.smooth_landmarks(last_norm), state,
                        sender.status().text if sender is not None else "off",
                        extra, sighting, timing)
            draw_ms = 0.9 * draw_ms + 0.1 * (time.perf_counter() - t1) * 1000.0
            if sender is not None:
                publish(sender, loop, state, dt, now)

            # 预览窗按 --plan-fps 刷新（15Hz：每帧省一半绘制时间，摄像头窗仍满帧率）
            if plan_interval <= 0.0 or now >= next_plan:
                plan_canvas = draw_plan(state, args.hfov)
                next_plan = now + plan_interval
            cv2.imshow(CAM_WINDOW, frame)
            if plan_canvas is not None:
                cv2.imshow(PLAN_WINDOW, plan_canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key == ord("p"):
                publish(sender, loop, state, dt, now, force=True)
                print(f"[print] {loop.payload(state)}")
            elif key == ord("r"):
                est.filter.reset()
                loop.reset()
                picker.reset()
                flash("filters reset")
            elif key == ord("h"):
                loop.home()
                flash("go home (hold 1.2s)")
            elif key == ord("c"):
                if sighting is None:
                    flash("calib failed: no hand")
                else:
                    px = segment_px(landmarks_to_array(last_norm), est)
                    k = est.do_calibrate(px[1] if est.use_3d else px[0], args.calib_dist)
                    save_calib(args.calib_file, est.calib,
                               {"calib_dist_m": args.calib_dist, "ref": est.ref.key})
                    est.size_source = "calib"
                    est.filter.reset()
                    loop.reset_filters()
                    flash(f"calibrated K={k:.0f} @ {args.calib_dist:.2f}m")
            elif key in (ord("1"), ord("2"), ord("3")):
                est.set_reference({ord("1"): "palm_pinky", ord("2"): "palm_len",
                                   ord("3"): "palm_width"}[key])
                est.set_image_size(width, height)
                loop.set_image_size(width, height, est.focal_px)
                flash(f"ref -> {est.ref.key}")
    finally:
        cap.release()
        landmarker.close()
        if sender is not None:
            sender.close(park=True)          # 先 PDST 再关串口
        cv2.destroyAllWindows()
    return 0


# ================================================================ 单张图片
def run_image(args, model_path: Path) -> int:
    """对一张照片跑一遍：量出手掌在哪，算机械臂该怎么站。不闭环。"""
    src = Path(args.image)
    frame = imread_unicode(src)
    if frame is None:
        print(f"[error] 读不到图片：{src}")
        return 1
    height, width = frame.shape[:2]

    est = make_estimator(args)
    est.set_image_size(width, height)
    if args.mirror:
        frame = cv2.flip(frame, 1)

    landmarker = build_landmarker(model_path, args.max_hands, video_mode=False)
    try:
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    finally:
        landmarker.close()

    norm = norm_array(result.hand_landmarks[0]) if result.hand_landmarks else None
    loop = PalmLoop(start_yaw=args.start_yaw, standoff=args.standoff)
    loop.set_image_size(width, height, est.focal_px)
    loop.mirror = bool(args.mirror)

    sighting = sighting_from(est, norm) if norm is not None else None
    if sighting is None:
        print("[error] 照片里没测到手掌")
        return 2

    now = time.perf_counter()
    loop.step(now, sighting, 1.0 / 30.0)
    # 手掌是静止的，就让它把这一个目标追到收敛，看看最后站在哪
    for _ in range(args.settle):
        now += 1.0 / 30.0
        loop.step(now, sighting, 1.0 / 30.0)
    state = loop.state()

    print(f"image {width}x{height}  f={est.focal_px:.1f}px  ref={est.ref.key}")
    print(f"  palm: x={state.palm[0]:+.3f}m  y={state.palm[1]:+.3f}m"
          f"  lateral={state.lateral:+.3f}m  dist={100 * sighting.z:.1f}cm")
    print(f"  plan: {state.mode}  yaw={state.yaw:+.1f}  S={state.shoulder:.1f}"
          f"  E={state.elbow:.1f}  W={state.wrist:.1f}  aim={state.aim:+.1f}deg")
    if state.standoff is not None:
        print(f"  standoff={100 * state.standoff:.1f}cm"
              f" (target {state.standoff_target * 100:.0f}cm)")
    else:
        print("  standoff: --")

    camera_view = frame.copy()
    draw_camera(camera_view, loop.smooth_landmarks(norm), state, "n/a (image)",
                sighting=sighting)
    canvas = compose(camera_view, draw_plan(state, args.hfov))
    out = Path(args.out) if args.out else src.with_name(src.stem + "_follow.jpg")
    if imwrite_unicode(out, canvas):
        print(f"  -> {out}")
    else:
        print("  [warn] 写图失败")
    return 0


# ================================================================ demo（不用摄像头）
# 全落在第一象限。绿带在 h=10cm 时大约 x = 49~75cm，所以第 1、2、6 个点在带内（LEVEL），
# 第 3 个太远、第 4 个太近（LOCK，仍锁定），第 5 个举太高（平视做不到 -> 回 HOME）。
DEMO_TRACK = [
    (0.62, 0.00, 0.12),   # 绿带里：控距 40cm
    (0.58, 0.20, 0.18),   # 往左、抬高：还是绿带
    (1.00, 0.00, 0.10),   # 太远：不控距，但继续平视锁定
    (0.35, 0.00, 0.12),   # 太近：同样不控距，继续锁定
    (0.45, 0.00, 0.45),   # 举太高：平视做不到 -> 回 HOME
    (0.66, 0.00, 0.15),   # 回到绿带，重新接上
]
DEMO_HOLD = 3.0    # 每个目标点停多久
DEMO_MOVE = 2.2    # 走多久（走太快会看到正常的跟随滞后，别误当成抖）


def demo_palm(t: float) -> Tuple[float, float, float]:
    """按时间给出虚拟手掌的世界坐标（平滑地在一个个目标点之间走）。"""
    span = DEMO_HOLD + DEMO_MOVE
    index = int(t // span) % len(DEMO_TRACK)
    local = t % span
    a = DEMO_TRACK[index]
    b = DEMO_TRACK[(index + 1) % len(DEMO_TRACK)]
    if local < DEMO_HOLD:
        return a
    u = arm.smoothstep((local - DEMO_HOLD) / DEMO_MOVE)
    return (a[0] + (b[0] - a[0]) * u,
            a[1] + (b[1] - a[1]) * u,
            a[2] + (b[2] - a[2]) * u)


def run_demo(args) -> int:
    """不用摄像头：虚拟手掌 + 虚拟摄像头，把两个窗口都跑起来（可存图）。"""
    width, height = args.width, args.height
    est = make_estimator(args)
    est.set_image_size(width, height)

    loop = PalmLoop(start_yaw=args.start_yaw, standoff=args.standoff)
    loop.set_image_size(width, height, est.focal_px)
    sender = None
    if args.serial:
        sender = make_sender(args.protocol, port=args.port, baud=args.baud,
                             hz=args.send_hz, span=args.pwm_span,
                             zero=args.pwm_zero, group_prefix=args.group_prefix,
                             ids=motor_ids(args))
        sender.open()
    else:
        print("[demo] 不接串口（--serial 可以打开）")

    if not args.no_show:
        cv2.namedWindow(CAM_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(CAM_WINDOW, width, height)
        cv2.namedWindow(PLAN_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(PLAN_WINDOW, PLAN_W, PLAN_H)

    fps = max(5.0, args.fps)
    frames = args.frames if args.frames > 0 else int(fps * 60)
    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    frame_dt = 1.0 / fps
    t = 0.0
    last_wall = time.perf_counter()
    saved = 0

    try:
        for i in range(frames):
            now = i * frame_dt
            palm_xyz = demo_palm(t)
            norm = virtual_landmarks(palm_xyz, loop.yaw.actual, loop.pose,
                                     est.focal_px, width, height)
            # 手跑出画面就当没看见 —— 真实摄像头也是这样，不然后面的闭环会去追
            # 一个物理上根本看不到的目标（demo 看起来就会很怪）
            seen_hand = in_frame(norm)
            sighting = sighting_from(est, norm) if seen_hand else None
            loop.step(now, sighting, frame_dt)
            state = loop.state()

            shown = loop.smooth_landmarks(norm if seen_hand else None)
            camera_view = render_demo_camera(
                shown, state, width, height,
                sender.status().text if sender is not None else "demo", sighting)
            plan_view = draw_plan(state, args.hfov)
            if sender is not None:
                publish(sender, loop, state, frame_dt, now)

            if args.save and i == frames - 1:
                cv2.imwrite(str(args.save), compose(camera_view, plan_view))
                print(f"[demo] 最后一帧 -> {args.save}")
            if save_dir and (i % max(1, args.save_every) == 0 or i == frames - 1):
                cv2.imwrite(str(save_dir / f"frame_{i:04d}.png"),
                            compose(camera_view, plan_view))
                saved += 1

            if not args.no_show:
                cv2.imshow(CAM_WINDOW, camera_view)
                cv2.imshow(PLAN_WINDOW, plan_view)
                if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                    break
            # 按真实时间节奏跑：控制层按墙钟算 dt，跑太快等于喂了个假的 dt
            if not args.fast:
                wait = last_wall + frame_dt - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                last_wall = time.perf_counter()
            t += frame_dt
    finally:
        if sender is not None:
            sender.close(park=True)
        cv2.destroyAllWindows()
    if saved:
        print(f"[demo] {saved} 张截图 -> {save_dir}")
    return 0


# ================================================================ 自检（第 10 章 A1~A16）
def selftest() -> int:
    """不碰摄像头、不碰串口，只跑第 10 章的自动化用例。"""
    fails = 0
    results: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        results.append((name, bool(ok), detail))
        print(("  PASS  " if ok else "  FAIL  ") + name
              + (f"   {detail}" if detail else ""))
        if not ok:
            fails += 1

    width, height = arm.CAMERA_WIDTH, arm.CAMERA_HEIGHT
    print("palm_follow_arm.py selftest")
    print(f"  连杆 L1={arm.L1} L2={arm.L2} CAM_OFFSET={arm.CAM_OFFSET}"
          f" STANDOFF={arm.STANDOFF}")
    print(f"  腕点可达 D_MIN={arm.D_MIN:.4f}m D_MAX={arm.D_MAX:.4f}m"
          f"  小臂仰角上限 ±{arm.A2_LIMIT:.0f}deg")

    # ---- A1 正解 / 逆解往返 <= 1e-9 ----
    worst_ang, worst_at, worst_xy = 0.0, None, 0.0
    for s in range(int(arm.S_MIN), int(arm.S_MAX) + 1, 5):
        for e in range(int(arm.E_MIN), int(arm.E_MAX) + 1, 5):
            pose = fk(float(s), float(e), arm.W_CENTER)
            s2, e2, wx, wy, _ = ik(*pose.wrist)
            err = max(abs(s - s2), abs(e - e2))
            worst_xy = max(worst_xy, math.hypot(wx - pose.wrist[0], wy - pose.wrist[1]))
            if err > worst_ang:
                worst_ang, worst_at = err, (s, e)
    check("A1 FK/IK round-trip (angles) <= 1e-9", worst_ang <= 1e-9,
          f"max {worst_ang:.2e} deg at {worst_at}")
    check("A1 FK/IK round-trip (wrist point) <= 1e-9", worst_xy <= 1e-9,
          f"max {worst_xy * 1e3:.2e} mm")

    worst_pos, worst_pos_at = 0.0, None
    for r in np.arange(-0.30, 0.31, 0.01):
        for hh in np.arange(-0.30, 0.31, 0.01):
            if not (arm.D_MIN + 1e-3 < math.hypot(r, hh) < arm.D_MAX - 1e-3):
                continue
            s3, _, wx, wy, _ = ik(float(r), float(hh))
            if abs(s3 - arm.S_MIN) < 1e-9 or abs(s3 - arm.S_MAX) < 1e-9:
                continue                     # 肩角被夹住了，落点当然不在目标上
            worst_pos = max(worst_pos, math.hypot(wx - r, wy - hh))
    check("A1 IK lands exactly on the requested wrist point", worst_pos <= 1e-9,
          f"max {worst_pos * 1e3:.2e} mm")

    # ---- A3/A4 平视 = 光轴水平 + 相机与掌心等高，且只跟高度有关 ----
    worst_phi = worst_h = 0.0
    for r, hh in ((0.52, 0.10), (0.55, 0.02), (0.46, 0.20), (0.90, 0.10),
                  (1.50, 0.05), (0.22, 0.08), (0.16, 0.25)):
        got = level_pose(r, hh)
        if got is None:
            check(f"A3 level pose exists at ({r}, {hh})", False, "got None")
            continue
        pose = fk(got[0].shoulder, got[0].elbow, got[0].wrist)
        worst_phi = max(worst_phi, abs(pose.phi))
        worst_h = max(worst_h, abs(pose.cam[1] - max(hh, arm.MIN_CAM_H)))
    check("A3 level pose keeps the optical axis horizontal", worst_phi <= 1e-9,
          f"max {worst_phi:.2e} deg")
    check("A3 level pose is level with the palm (any distance)", worst_h <= 1e-9,
          f"max {worst_h * 1e3:.2e} mm")

    top = level_top()
    check("A1 level ceiling is 31.0cm", abs(top - 0.31) < 0.005, f"top={top * 100:.2f}cm")
    below = all(level_pose(r, top - 0.03) is not None for r in np.arange(0.10, 1.21, 0.05))
    check("A4 anything below the ceiling can be levelled", below,
          f"checked r=0.10~1.20 at h={(top - 0.03) * 100:.1f}cm")
    for r, hh, why in ((0.45, 0.45, "way above"), (0.55, top + 0.02, "just above"),
                       (0.30, 0.60, "high and close")):
        check(f"A4 no level pose ({why}) at ({r}, {hh:.2f})",
              level_pose(r, hh) is None)
    check("A4 h=0 is still levellable (camera height floor 2cm)",
          all(level_pose(r, 0.0) is not None for r in (0.30, 0.45, 0.55, 1.20)))

    # ---- A4/A11 掌 0 高度也能平视：相机点绝不贴地 ----
    got0 = level_pose(0.60, 0.0)
    cam_h = fk(got0[0].shoulder, got0[0].elbow, got0[0].wrist).cam[1] if got0 else -1
    check("A11 palm at 0 height -> camera stays >= MIN_CAM_H", cam_h >= arm.MIN_CAM_H - 1e-9,
          f"cam h={cam_h * 100:.2f}cm (floor {arm.MIN_CAM_H * 100:.0f}cm)")

    # ---- FR-12 控制算法 <= 0.1ms/帧 ----
    # 放在前面测：后面几段长仿真跑完，Windows 上会有十几秒"整机都慢一半"的窗口，
    # 那会儿测到的不是控制算法的成本。分 3 批取中位数里最小的那批。
    lp = PalmLoop()
    f0 = width / (2.0 * math.tan(math.radians(arm.CAMERA_HFOV) / 2.0))
    lp.set_image_size(width, height, f0)
    sight = Sighting(u=640.0, v=360.0, z=0.40, px=200.0)
    for i in range(200):                      # 预热：让各层滤波器进入稳态
        lp.step(i / 30.0, sight, 1.0 / 30.0)
    import gc
    gc.collect()
    gc.disable()                              # 关掉 GC 再测，不然测到的是垃圾回收
    batches = []
    for _ in range(3):
        costs = []
        for i in range(400):
            t0 = time.perf_counter()
            lp.step(i / 30.0, sight, 1.0 / 30.0)
            costs.append((time.perf_counter() - t0) * 1000.0)
        costs.sort()
        batches.append(costs)
    gc.enable()
    best = min(batches, key=lambda c: c[len(c) // 2])
    per_frame = best[len(best) // 2]
    check("FR-12 control step <= 0.1ms/frame", per_frame <= 0.1,
          f"median {per_frame * 1000:.0f}us/frame, p90 {best[int(len(best) * 0.9)] * 1000:.0f}us"
          f"  (3 批: {', '.join(f'{c[len(c) // 2] * 1000:.0f}' for c in batches)}us)")

    # ---- A5 距离只影响"控不控得住"，不影响锁定 ----
    got = level_pose(0.60, 0.10)
    ok_mid = (got is not None and got[1]
              and abs(math.hypot(0.60 - got[0].cam_xy[0], 0.10 - got[0].cam_xy[1])
                      - arm.STANDOFF) < 1e-9)
    check("A5 in-range palm -> 40cm distance held", ok_mid)
    for r, why in ((0.90, "far"), (1.60, "very far"), (0.22, "close")):
        got = level_pose(r, 0.10)
        if got is None:
            check(f"A6 {why} palm still locks (level)", False, "got None")
            continue
        plan, holds = got
        pose = fk(plan.shoulder, plan.elbow, plan.wrist)
        standoff = math.hypot(r - pose.cam[0], 0.10 - pose.cam[1])
        ok = (not holds and abs(pose.phi) < 1e-9 and abs(pose.cam[1] - 0.10) < 1e-9
              and ((standoff > arm.STANDOFF) if r > 0.6 else (standoff < arm.STANDOFF)))
        check(f"A6 {why} palm (r={r:.2f}) -> LOCK, still level, distance reported", ok,
              f"standoff={100 * standoff:.1f}cm aim={pose.phi:+.3f}deg holds={holds}")

    # ---- A8 安全：任意站位 / 过渡中 尖端 >=5cm、相机高度 >=2cm ----
    worst_tip, worst_tip_at, worst_h2 = 1.0, None, 1.0
    for r in np.arange(0.00, 1.61, 0.01):
        for hh in np.arange(0.0, top + 1e-9, 0.005):
            got = level_pose(float(r), float(hh))
            if got is None:
                continue
            pose = fk(got[0].shoulder, got[0].elbow, got[0].wrist)
            tip = math.hypot(*pose.cam)
            if tip < worst_tip:
                worst_tip, worst_tip_at = tip, (round(float(r), 2), round(float(hh), 2))
            worst_h2 = min(worst_h2, pose.cam[1])
    check("A8 tip stays >= MIN_TIP_DIST", worst_tip >= arm.MIN_TIP_DIST - 1e-9,
          f"min {worst_tip * 100:.2f}cm at {worst_tip_at}")
    check("A8 camera height stays >= MIN_CAM_H", worst_h2 >= arm.MIN_CAM_H - 1e-9,
          f"min {worst_h2 * 100:.2f}cm")

    # ---- 限位：只要吐得出解，角度就得合法 ----
    legal, detail = True, ""
    for r in np.arange(0.00, 1.61, 0.02):
        for hh in np.arange(0.0, 0.61, 0.01):
            got = level_pose(float(r), float(hh))
            if got is None:
                continue
            plan = got[0]
            if not (arm.S_MIN - 1e-9 <= plan.shoulder <= arm.S_MAX + 1e-9
                    and arm.E_MIN - 1e-9 <= plan.elbow <= arm.E_MAX + 1e-9
                    and arm.W_MIN - 1e-9 <= plan.wrist <= arm.W_MAX + 1e-9):
                legal = False
                detail = (f"r={r:.2f} h={hh:.2f} S={plan.shoulder:.1f}"
                          f" E={plan.elbow:.1f} W={plan.wrist:.1f}")
                break
        if not legal:
            break
    check("A1 joint limits 20~160 always respected", legal, detail)

    # ---- A6/A7 观测有效性：越界整帧丢弃（不 clamp） ----
    loop = PalmLoop()
    loop.set_image_size(width, height, 1000.0)
    loop.step(0.0, Sighting(u=width / 2, v=height / 2, z=0.40, px=200.0), 1 / 30.0)
    before_palm = loop.palm
    before_pose = loop.pose
    seq = [Sighting(u=10.0, v=height / 2, z=0.40, px=200.0),          # 贴边（<2%）
           Sighting(u=width / 2, v=height / 2, z=0.02, px=200.0),     # z 太小
           Sighting(u=width / 2, v=height / 2, z=0.40, px=3.0),       # 参考段太短
           Sighting(u=width / 2, v=height / 2, z=0.40, px=200.0, spread=0.6)]
    kept = []
    for i, s in enumerate(seq):
        loop.step(1.0 + i / 30.0, s, 1 / 30.0)
        kept.append((loop.state().rejected, loop.palm == before_palm))
    check("A9 invalid observations are dropped (never clamped)",
          all(rej for rej, _ in kept) and all(same for _, same in kept),
          f"(rejected, palm unchanged)={kept}  palm={loop.palm}")

    # 手在很下方（几何越界）也不许下扎
    loop = PalmLoop()
    loop.set_image_size(width, height, 1000.0)
    for _ in range(30):
        loop.step(0.0, Sighting(u=width / 2, v=height / 2, z=0.40, px=200.0), 1 / 30.0)
    steady = loop.pose
    for i in range(30):
        loop.step(5.0 + i / 30.0, Sighting(u=200.0, v=height - 6.0, z=0.35, px=200.0),
                  1 / 30.0)
    drop = max(abs(loop.pose.cam[1] - steady.cam[1]),
               abs(loop.pose.cam[0] - steady.cam[0]))
    check("A9/A11 out-of-range palm never makes the arm dive", drop < 0.02,
          f"camera moved {drop * 1000:.1f}mm on 30 rejected frames")

    # ---- 虚拟手 -> 测距 -> 世界坐标 ----
    base_args = parse_args([])      # 自检必须用和命令行一样的默认参数
    est = make_estimator(base_args)
    est.set_image_size(width, height)
    pose0 = fk(arm.START_SHOULDER, arm.START_ELBOW, arm.START_WRIST)
    cam0, phi0 = pose0.cam, math.radians(pose0.phi)

    for truth in (0.20, 0.30, 0.40, 0.50, 0.60, 0.90):
        palm_xyz = (cam0[0] + truth * math.cos(phi0), 0.0,
                    cam0[1] + truth * math.sin(phi0))
        norm = virtual_landmarks(palm_xyz, 0.0, pose0, est.focal_px, width, height)
        sighting = sighting_from(est, norm)
        got = sighting.z if sighting else float("nan")
        check(f"A2 virtual hand at {truth:.2f}m measures right",
              sighting is not None and abs(got - truth) < 0.02 * truth, f"Z={got:.4f}m")
        est.filter.reset()

    # 测距必须严格单调跟着手走（回归"某段距离读数卡住不动"）
    series = []
    for cm in range(22, 71, 1):
        truth = cm / 100.0
        palm_xyz = (cam0[0] + truth * math.cos(phi0), 0.0,
                    cam0[1] + truth * math.sin(phi0))
        norm = virtual_landmarks(palm_xyz, 0.0, pose0, est.focal_px, width, height)
        sighting = sighting_from(est, norm)
        est.filter.reset()
        if sighting is not None:
            series.append((truth, sighting.z, sighting.px))
    flat = [(series[i][0], series[i][1], series[i + 1][1])
            for i in range(len(series) - 1) if series[i + 1][1] <= series[i][1] + 1e-6]
    check("A2 measured distance is strictly monotone in true distance", not flat,
          f"{len(series)} 个采样点，平段 {len(flat)} 处")
    if len(series) >= 2:
        band = [s for s in series if 0.30 <= s[0] <= 0.40]
        slope = (band[-1][1] - band[0][1]) / (band[-1][0] - band[0][0]) if band else 1.0
        check("A2 30~40cm band still tracks the hand", 0.8 < slope < 1.2,
              f"斜率 {slope:.2f}")

    # ---- 闭环 ----
    # 闭环用广角：60° 的话手一偏就出画面（真实镜头是广角），数值检查仍用 60° 的 est
    wide = make_estimator(base_args)
    wide.hfov_deg = 110.0
    wide.set_image_size(width, height)

    def run_closed(target, seconds=6.0, start_yaw=arm.START_YAW, margin=0.02,
                   start_pose=None, timeline=None):
        """闭环跑一段。手跑出画面就当"没看见"（真实情况也是这样）。"""
        wide.filter.reset()
        loop = PalmLoop(start_yaw=start_yaw)
        loop.set_image_size(width, height, wide.focal_px)
        if start_pose is not None:
            for servo, value in zip((loop.shoulder, loop.elbow, loop.wrist),
                                    start_pose):
                servo.snap(value)
            loop.pose = fk(*start_pose)
        states = []
        for i in range(int(seconds * 30)):
            now = i / 30.0
            world = timeline(now) if timeline is not None else target
            norm = virtual_landmarks(world, loop.yaw.actual, loop.pose,
                                     wide.focal_px, width, height)
            seen = (norm is not None
                    and margin <= norm[MIDDLE_MCP, 0] <= 1.0 - margin
                    and margin <= norm[MIDDLE_MCP, 1] <= 1.0 - margin)
            sighting = sighting_from(wide, norm) if seen else None
            loop.step(now, sighting, 1.0 / 30.0)
            states.append(loop.state())
        return states[-1], states

    for target, yaw0, tag in (((0.60, 0.00, 0.10), 0.0, "dead ahead"),
                              ((0.60, 0.00, 0.10), 25.0, "yaw 25deg off"),
                              ((0.60, 0.00, 0.10), -160.0, "yaw across the 0/360 wrap"),
                              ((0.58, 0.20, 0.15), 0.0, "palm off to the side"),
                              ((0.62, 0.00, 0.22), 0.0, "palm higher")):
        state, _ = run_closed(target, start_yaw=yaw0)
        err_px = math.hypot(*state.off_px) if state.palm else float("inf")
        ok = (state.mode == "LEVEL" and state.holds_distance
              and state.standoff is not None
              and abs(state.standoff - arm.STANDOFF) < 0.008
              and abs(state.palm_yaw) < 3.0 and err_px < 0.02 * width)
        check(f"A5 closed loop holds 40cm level ({tag})", ok,
              f"standoff={100 * (state.standoff or 0):.1f}cm yaw={state.yaw:.1f}"
              f" yaw_err={state.palm_yaw:+.2f}deg px_err={err_px:.0f}"
              f" mode={state.mode}")

    # A6 太远：够不到 40cm，但照样平视锁定、掌心仍在正中
    state, _ = run_closed((0.90, 0.00, 0.10))
    err_px = math.hypot(*state.off_px) if state.palm else float("inf")
    ok = (state.mode == "LOCK" and not state.holds_distance
          and state.standoff is not None and state.standoff > arm.STANDOFF + 0.05
          and err_px < 0.03 * width)
    check("A6 far palm -> LOCK (no distance control, still centred)", ok,
          f"standoff={100 * (state.standoff or 0):.1f}cm px_err={err_px:.0f}"
          f" aim={state.aim:+.1f}deg mode={state.mode}")

    # 太近：站位钳到最近端点，同样锁定
    pre = level_pose(0.22, 0.10)
    state, _ = run_closed((0.22, 0.00, 0.10),
                          start_pose=(pre[0].shoulder, pre[0].elbow, pre[0].wrist))
    err_px = math.hypot(*state.off_px) if state.palm else float("inf")
    ok = (state.mode == "LOCK" and not state.holds_distance
          and state.standoff is not None and state.standoff < arm.STANDOFF - 0.02
          and err_px < 0.05 * width)
    check("A6 close palm -> LOCK (station pinned, still centred)", ok,
          f"standoff={100 * (state.standoff or 0):.1f}cm px_err={err_px:.0f}"
          f" mode={state.mode}")

    # A4 举过平视上限：先按住上限（CEILING_PAD=5cm 内继续锁），超 5cm 且持续 1.2s 才回 HOME
    #    注：虚拟手掌的 (r,h) 是"掌心五点质心"，9 号点在它上方约 1.7cm，
    #    所以 0.32 的手对应 9 号点 0.337（仍在上限+5cm 之内），0.40 才真的超。
    for target, seconds, why in (((0.55, 0.00, 0.40), 8.0, "way above the ceiling"),
                                 ((0.30, 0.00, 0.50), 8.0, "invisible, way above")):
        state, _ = run_closed(target, seconds=seconds)
        parked = (abs(state.shoulder - arm.START_SHOULDER) < 1.5
                  and abs(state.elbow - arm.START_ELBOW) < 1.5
                  and abs(state.wrist - arm.START_WRIST) < 1.5)
        check(f"A4 too high -> parks at HOME ({why})",
              state.mode in ("HOME", "NO HAND") and parked,
              f"mode={state.mode} S={state.shoulder:.1f} E={state.elbow:.1f}"
              f" W={state.wrist:.1f}")
    # 只超一点点（9 号点仍在上限+5cm 内）：必须继续锁在上限站位，不许回 HOME
    pre_top = level_pose(0.55, arm.level_top())
    state, _ = run_closed((0.55, 0.00, arm.level_top() + 0.01), seconds=6.0,
                          start_pose=(pre_top[0].shoulder, pre_top[0].elbow,
                                      pre_top[0].wrist))
    check("A4 slightly above the ceiling keeps locking (CEILING_PAD)",
          state.mode in ("LEVEL", "LOCK") and state.palm is not None,
          f"mode={state.mode} S={state.shoulder:.1f} aim={state.aim:+.1f}")

    # A5 60 -> 52cm 推近：1.5s 内 dist 到 40±0.5cm 且仍 LEVEL
    #     （45cm 已在绿带外侧：理想站位半径 < MIN_STATION_R，几何上够不到，
    #      按 FR-05 第 3 条只会变成 LOCK，不许回 HOME —— 下面单独验这一条。）
    def push(now):
        # 0~3s 停在 60cm，3~3.5s 以 16cm/s 推到 52cm（绿带内），之后不动
        if now < 3.0:
            r = 0.60
        elif now < 3.5:
            r = 0.60 - 0.16 * (now - 3.0)
        else:
            r = 0.52
        return (r, 0.0, 0.10)

    state, states = run_closed(None, seconds=6.0, timeline=push)
    t_end = 3.5
    hit = None
    for i, st in enumerate(states):
        if i / 30.0 >= t_end and st.standoff is not None \
                and abs(st.standoff - arm.STANDOFF) <= 0.005 and st.mode == "LEVEL":
            hit = i / 30.0 - t_end
            break
    check("A5 60->52cm push converges in 1.5s (mode stays LEVEL)",
          hit is not None and hit <= 1.5,
          f"took {hit * 1000:.0f}ms" if hit is not None
          else f"not converged: dist={100 * (state.standoff or 0):.1f}cm"
               f" mode={state.mode}")

    # 推到绿带外（45cm）：几何上做不到 40cm，只能 LOCK —— 但必须仍平视、仍居中
    state, _ = run_closed((0.45, 0.00, 0.10))
    err_px = math.hypot(*state.off_px) if state.palm else float("inf")
    check("A5 closer than the green band -> LOCK, still level and centred",
          state.mode == "LOCK" and abs(state.aim) < 0.6 and err_px < 0.05 * width,
          f"standoff={100 * (state.standoff or 0):.1f}cm aim={state.aim:+.2f}deg"
          f" px_err={err_px:.0f} mode={state.mode}")

    # ---- 现场回归（真机那两条）----
    # 1) 掌心在准星里：必须**停住**，不许再为了几毫米来回磨
    # 2) 测距偏 12%、v 偏 40px（真机常态）：不许再"一下子最高一下子最低"
    def hold_check(palm, v_bias_px, z_bias, seconds=9.0):
        est2 = make_estimator(base_args)
        est2.hfov_deg = 60.0
        est2.set_image_size(width, height)
        lp = PalmLoop()
        lp.set_image_size(width, height, est2.focal_px)
        rng2 = np.random.default_rng(11)
        phis, shs = [], []
        for i in range(int(seconds * 30)):
            now = i / 30.0
            norm = virtual_landmarks(palm, lp.yaw.actual, lp.pose,
                                     est2.focal_px, width, height)
            sight = None
            if norm is not None:
                norm = np.array(norm, copy=True)
                norm[:, 0] += rng2.normal(0, 1.0) / width
                norm[:, 1] += rng2.normal(0, 1.0) / height
                norm[MIDDLE_MCP, 1] += v_bias_px / height
                got = sighting_from(est2, norm)
                if got is not None:
                    sight = Sighting(got.u, got.v, got.z * z_bias, got.px, got.spread)
            lp.step(now, sight, 1.0 / 30.0)
            phis.append(abs(lp.pose.phi))
            shs.append(lp.shoulder.cmd)
        return max(phis), max(shs[-90:]) - min(shs[-90:]), lp.state()

    phi_max, swing, st = hold_check((0.60, 0.0, 0.16), 40.0, 1.12)
    check("现场回归: 掌心在准星里 -> 肩角不再上下甩", swing < 0.3,
          f"末段 3s 摆幅 {swing:.2f}deg  (max|phi| {phi_max:.1f}deg)")
    check("现场回归: 光轴全程贴水平（腕部瞄准正反馈已删）", phi_max < 8.0,
          f"max |phi| {phi_max:.1f}deg")
    check("现场回归: 竖向没跟错（相机高度 ≈ 掌心高度）",
          st.palm is not None and abs(st.cam_h - st.palm_h) < 0.03,
          f"cam {100 * st.cam_h:.1f}cm vs palm {100 * (st.palm_h or 0):.1f}cm")
    _, swing0, st0 = hold_check((0.60, 0.0, 0.16), 0.0, 1.0)
    check("稳住: 对准后进入 STEADY，末段关节 0 动",
          bool(st0.quiet) and swing0 < 0.05,
          f"steady={bool(st0.quiet)} 摆幅 {swing0:.2f}deg")

    # ---- A2 静态 30s：红点 <=1px、关节波动 <=0.3°、dist p95 <=3mm ----
    wide.filter.reset()
    loop = PalmLoop()
    loop.set_image_size(width, height, wide.focal_px)
    rec_px, rec_joint, rec_dist = [], [], []
    for i in range(30 * 30):
        norm = virtual_landmarks((0.60, 0.00, 0.10), loop.yaw.actual, loop.pose,
                                 wide.focal_px, width, height)
        sighting = sighting_from(wide, norm) if norm is not None else None
        loop.step(i / 30.0, sighting, 1.0 / 30.0)
        st = loop.state()
        if i >= 5 * 30:
            rec_px.append(st.off_px)
            rec_joint.append((st.yaw, st.shoulder, st.elbow, st.wrist))
            if st.dist is not None:
                rec_dist.append(st.dist)
    px_j = float(np.std(np.array(rec_px), axis=0).max())
    joint_j = float(np.std(np.array(rec_joint), axis=0).max())
    d = np.abs(np.diff(np.array(rec_dist)))
    d95 = float(np.percentile(d, 95) * 1000.0) if d.size else 0.0
    check("A2 static 30s: red dot <=1px", px_j <= 1.0, f"jitter {px_j:.2f}px")
    check("A2 static 30s: joint fluctuation <=0.3deg", joint_j <= 0.3,
          f"jitter {joint_j:.3f}deg")
    check("A2 static 30s: distance p95 step <=3mm", d95 <= 3.0,
          f"p95 {d95:.2f}mm")

    # ---- A3 平视精度：aim 稳定在 ±0.5° ----
    aims = []
    for i in range(90):
        norm = virtual_landmarks((0.60, 0.00, 0.10), loop.yaw.actual, loop.pose,
                                 wide.focal_px, width, height)
        loop.step(40.0 + i / 30.0, sighting_from(wide, norm), 1.0 / 30.0)
        aims.append(loop.state().aim)
    check("A3 aim stable within ±0.5deg", max(abs(a) for a in aims) <= 0.5,
          f"max |aim| {max(abs(a) for a in aims):.2f}deg")

    # ---- A7 单帧 30cm 野值：关节变化 <=0.5°、红点不瞬移 ----
    loop = PalmLoop()
    loop.set_image_size(width, height, wide.focal_px)
    for i in range(120):
        norm = virtual_landmarks((0.60, 0.00, 0.10), loop.yaw.actual, loop.pose,
                                 wide.focal_px, width, height)
        loop.step(i / 30.0, sighting_from(wide, norm), 1.0 / 30.0)
    base_state = loop.state()
    # 造一帧"手突然远了 30cm"的观测（像素也一起跳）
    norm = virtual_landmarks((0.90, 0.00, 0.10), loop.yaw.actual, loop.pose,
                             wide.focal_px, width, height)
    spike = sighting_from(wide, norm)
    worst = 0.0
    if spike is not None:
        loop.step(5.0, spike, 1.0 / 30.0)
        st = loop.state()
        worst = max(abs(st.shoulder - base_state.shoulder),
                    abs(st.elbow - base_state.elbow),
                    abs(st.wrist - base_state.wrist))
    check("A7 one-frame 30cm outlier moves joints <=0.5deg", worst <= 0.5,
          f"{worst:.3f}deg")

    # ---- A12 开机前 4s：单帧加速度跳变 <=1°/帧² ----
    loop = PalmLoop()
    loop.set_image_size(width, height, wide.focal_px)
    prev_v = (loop.shoulder.cmd, loop.elbow.cmd, loop.wrist.cmd)
    prev_a = (0.0, 0.0, 0.0)
    worst_jerk = 0.0
    for i in range(4 * 30):
        norm = virtual_landmarks((0.60, 0.00, 0.10), loop.yaw.actual, loop.pose,
                                 wide.focal_px, width, height)
        loop.step(i / 30.0, sighting_from(wide, norm) if norm is not None else None,
                  1.0 / 30.0)
        st = loop.state()
        v = (st.shoulder, st.elbow, st.wrist)
        a = tuple(v[k] - prev_v[k] for k in range(3))
        worst_jerk = max(worst_jerk, max(abs(a[k] - prev_a[k]) for k in range(3)))
        prev_v, prev_a = v, a
    check("A12 first 4s: per-frame accel step <=1deg/frame^2", worst_jerk <= 1.0,
          f"worst {worst_jerk:.3f}deg/frame^2")

    # ---- A14 云台指示：三种文字，死区内不闪 ----
    for u, want in ((380, "LEFT"), (640, "CENTER"), (910, "RIGHT")):
        lp = PalmLoop()
        lp.set_image_size(width, height, est.focal_px)
        lp.step(0.0, Sighting(u=float(u), v=360.0, z=0.5, px=200.0), 1 / 30.0)
        got = lp.state().gimbal
        check(f"A14 gimbal shows {want} for a palm at u={u}px", got == want,
              f"got {got}")
    lp = PalmLoop()
    lp.set_image_size(width, height, est.focal_px)
    seq = []
    for i in range(60):        # 在死区里来回抖 ±20px，不许闪字
        u = 640 + (20 if i % 2 else -20)
        lp.step(i / 30.0, Sighting(u=float(u), v=360.0, z=0.5, px=200.0), 1 / 30.0)
        seq.append(lp.state().gimbal)
    check("A14 gimbal does not flicker inside the dead band", len(set(seq)) == 1,
          f"{sorted(set(seq))}")

    # ---- 云台角度显示：不许在 0/360 之间闪，也不许把"向左 20°"显示成 340 ----
    check("云台显示: 359.97° 显示成 0.0（不再闪 360）",
          fdeg(359.97).strip() == "0.0", f"'{fdeg(359.97).strip()}'")
    check("云台显示: 340° 显示成 -20.0（左右不再看反）",
          fdeg(340.0).strip() == "-20.0", f"'{fdeg(340.0).strip()}'")
    check("云台显示: 180° 仍是 ±180（不会绕成 0）",
          abs(float(fdeg(180.0))) == 180.0, f"'{fdeg(180.0).strip()}'")
    lp = PalmLoop()
    lp.set_image_size(width, height, est.focal_px)
    lp.yaw.snap(359.94)
    st = lp.state()
    check("云台显示: state.yaw 是 ±180 的值、yaw_raw 仍是 0~360（协议用）",
          abs(st.yaw) < 0.1 and abs(st.yaw_raw - 359.94) < 0.05,
          f"yaw={st.yaw:+.2f} raw={st.yaw_raw:.2f}")
    lp.yaw.snap(0.02)
    check("云台显示: 0.02° 不会变成 359.98，显示归零（不抖）",
          abs(lp.state().yaw) < 0.1 and abs(lp.state().yaw_raw - 0.02) < 1e-6
          and fdeg(lp.state().yaw).strip() == "0.0",
          f"yaw={lp.state().yaw:+.3f} raw={lp.state().yaw_raw:.3f}")
    # 跨 0/360 时左右指示只认画面像素，不许被角度绕回去
    dirs = []
    for yaw_abs, u_px in ((359.4, 600.0), (0.6, 600.0), (359.4, 690.0), (0.6, 690.0)):
        lp = PalmLoop()
        lp.set_image_size(width, height, est.focal_px)
        lp.yaw.snap(yaw_abs)
        lp.step(0.0, Sighting(u=u_px, v=360.0, z=0.5, px=200.0), 1 / 30.0)
        dirs.append(lp.state().gimbal)
    check("云台指示: 跨 0/360 时左右判断不变",
          dirs == ["LEFT", "LEFT", "RIGHT", "RIGHT"], f"{dirs}")

    # 镜像时横向符号必须跟着翻，否则 yaw 会往反方向追（踩过的坑）
    lats = []
    for mirror in (False, True):
        lp = PalmLoop()
        lp.mirror = mirror
        lp.set_image_size(width, height, est.focal_px)
        lp.step(0.0, Sighting(u=560.0, v=360.0, z=0.5, px=200.0), 1 / 30.0)
        lats.append(lp.lateral)
    check("mirror flips the lateral sign (yaw turns the right way)",
          lats[0] * lats[1] < 0.0,
          f"{lats[0] * 100:+.1f}cm / {lats[1] * 100:+.1f}cm")

    # ---- 骨架跟随消抖：手不动屏幕就该钉住，动了要跟得上 ----
    lp = PalmLoop()
    lp.set_image_size(width, height, est.focal_px)
    rng = np.random.default_rng(3)
    base = np.zeros((21, 3), dtype=np.float64)
    base[:, 0] = 0.50 + 0.005 * np.arange(21)
    base[:, 1] = 0.50 + 0.008 * np.sin(np.arange(21))
    rec = []
    now = 0.0
    for i in range(150):
        noisy = base.copy()
        noisy[:, :2] += rng.normal(0.0, 4.0 / width, noisy[:, :2].shape)
        now += 1.0 / 30.0
        smoothed = lp.smooth_landmarks(noisy, now)
        if i >= 60:
            rec.append(np.array(smoothed))
    jitter_px = float(np.array(rec)[:, :, 0].std(axis=0).mean() * width)
    check("hand landmarks stop shaking when the hand holds still", jitter_px < 2.0,
          f"4px 关键点噪声 -> 屏幕抖动 {jitter_px:.2f}px")
    moved = base.copy()
    for k in range(3):                      # 真实运动是斜坡：3 帧走 36px
        moved = base.copy()
        moved[:, 0] += (12.0 * (k + 1)) / width
        now += 1.0 / 30.0
        smoothed = lp.smooth_landmarks(moved, now)
    for _ in range(12):
        now += 1.0 / 30.0
        smoothed = lp.smooth_landmarks(moved, now)
    lag_px = float(np.mean(np.abs(np.asarray(smoothed)[:, 0] - moved[:, 0])) * width)
    check("hand landmarks still follow a real move", lag_px < 24.0,
          f"收敛后残留 {lag_px:.2f}px")

    # ---- A10 两只手同框：不换手（除非原手消失 > 0.35s） ----
    picker = HandPicker()
    picker_est = make_estimator(base_args)
    picker_est.set_image_size(width, height)

    def fake_result(hands):
        class _Res:
            hand_landmarks = hands
            handedness = None
        return _Res()

    def hand_at(u_px: float) -> np.ndarray:
        arr = HAND_SHAPE.copy()
        arr[:, 0] += (u_px - width / 2.0) / picker_est.focal_px      # 便宜地平移
        arr[:, 0] = arr[:, 0] / 0.09 * 0.09
        norm = np.zeros_like(arr)
        norm[:, 0] = width / 2.0 / width + arr[:, 0] * 3.0
        norm[:, 1] = 0.5
        norm[:, 2] = 0.0
        return norm

    near = hand_at(520.0)
    far = hand_at(700.0)
    first, _ = picker.pick(fake_result([near]), picker_est, 1 / 30.0)
    second, _ = picker.pick(fake_result([far, near]), picker_est, 1 / 30.0)
    same = (first is not None and second is not None
            and abs(float(second[MIDDLE_MCP, 0]) - float(first[MIDDLE_MCP, 0])) < 1e-9)
    check("A10 keeps the same hand when a second one appears", same)
    # 原手消失：前 0.35s 等待，之后才允许换
    waited = []
    for i in range(20):
        got, _ = picker.pick(fake_result([far]), picker_est, 1 / 30.0)
        waited.append(got is None)
    check("A10 waits SWITCH_GRACE before switching hands",
          waited[0] and any(not w for w in waited) and not waited[-1],
          f"waited {sum(waited)} frames of {len(waited)}")

    # ---- A13 总线帧格式 ----
    import re
    cmd = ArmCommand(12.0, 62.0, 128.0, 80.0, 1 / 20.0)
    frame = arm.build_bus_frame(cmd)
    ok = bool(re.fullmatch(r"^\{(#\d{3}P\d{4}T\d{4}!){4}\}$", frame or ""))
    check("A13 bus frame matches the protocol", ok, f"{frame}")
    pwms = [int(m) for m in re.findall(r"P(\d{4})", frame or "")]
    check("A13 PWM inside 500~2500", pwms and all(500 <= p <= 2500 for p in pwms),
          f"{pwms}")
    bad = arm.build_bus_frame(ArmCommand(float("nan"), 0, 0, 0, 0.05))
    check("A13 never emits an illegal frame (NaN -> None)", bad is None)

    # 手册语法：ID 3 位 / PWM 4 位 / TIME 4 位 / 大括号；云台单轴、查询帧、急停帧
    parts = [p + "!" for p in (frame or "")[1:-1].split("!") if p]
    ok_id = bool(parts) and all(re.fullmatch(r"#\d{3}P\d{4}T\d{4}!", p) for p in parts)
    check("A13 手册语法: ID 3 位、PWM/TIME 4 位、补零", ok_id, f"{parts}")
    gim = arm.build_gimbal_frame(90.0, zero=0.0, span=270.0)
    check("A13 云台单轴帧 = {#000P1167T....!}",
          bool(re.fullmatch(r"^\{#000P1167T\d{4}!\}$", gim or "")), f"{gim}")
    q = [arm.build_query_frame(k, 0) for k in arm.QUERY_KINDS]
    check("A13 查询帧按手册补零",
          q[:3] == ["{#000PVER!}", "{#000PMOD!}", "{#000PID!}"], f"{q}")
    check("A13 写模式/写 ID 帧 = {#000PMOD0!} / {#000PID001!}",
          arm.build_query_frame("PMOD", 0, 0) == "{#000PMOD0!}"
          and arm.build_query_frame("PID", 0, 1) == "{#000PID001!}"
          and arm.build_query_frame("PBD", 0, 5) == "{#000PBD5!}")
    check("A13 非法查询类型 -> None", arm.build_query_frame("XX") is None)
    check("A13 急停帧 / 广播急停帧",
          arm.build_stop_frame() == "{" + "".join(f"#{i:03d}PDST!" for i in (0, 1, 2, 3)) + "}"
          and arm.build_stop_frame(broadcast=True) == "{#255PDST!}")
    check("A13 多轴前缀（--group-prefix）",
          (arm.build_bus_frame(cmd, group_prefix=True) or "").startswith("{G0000#"))

    # TIME = 每轴自己的到位时间（手册 MOD0：TIME 控制速度）
    slow = arm.build_bus_frame(ArmCommand(14.5, 62.0, 128.0, 80.0, 0.05),
                               prev=(10.0, 62.0, 128.0, 80.0))
    ts = [int(t) for t in re.findall(r"T(\d{4})", slow or "")]
    # 云台 Δ4.5° / 45°/s = 100ms；肩没动 -> 下限 20ms
    check("A13 TIME 按每轴速度算（云台 4.5° -> 100ms，没动的轴 -> 20ms）",
          ts == [100, 20, 20, 20], f"{ts}  {slow}")

    # 回归：外壳把整套 CLI 参数都塞给 make_sender，两个协议都得吃得下
    cli_kwargs = dict(port="COM_NOPE", baud=115200, hz=20.0, span=1000.0,
                      zero=1500.0, group_prefix=False, echo=False)
    made, built_lines = [], []
    try:
        for proto in ("json", "zl"):
            mk = arm.make_sender(proto, **cli_kwargs)
            if hasattr(mk, "feed"):
                mk.feed({"dist": 40.0, "aim": 0.0, "mode": 2.0})
            built_lines.append(mk.encode(cmd))
            made.append(type(mk).__name__)
        ok_make = all(bool(t) for t in built_lines)
    except TypeError as exc:                    # 参数名对不上就当场抓住
        ok_make = False
        made = [f"{type(exc).__name__}: {exc}"]
    check("A13 make_sender accepts the whole CLI kwarg set (json + zl)",
          ok_make, f"{made}")

    # ---- A15 预览：元素齐全、静态层复用、红点钉住 ----
    lp = PalmLoop()
    lp.set_image_size(width, height, wide.focal_px)
    for i in range(90):
        norm = virtual_landmarks((0.60, 0.00, 0.10), lp.yaw.actual, lp.pose,
                                 wide.focal_px, width, height)
        lp.step(i / 30.0, sighting_from(wide, norm), 1.0 / 30.0)
    st = lp.state()
    c1 = draw_plan(st, 60.0)
    c2 = draw_plan(st, 60.0)
    check("A15 preview canvas has the right size",
          c1.shape == (PLAN_H, PLAN_W, 3), f"{c1.shape}")
    check("A15 preview reuses one canvas (static layer cached)",
          c1 is c2 and _PLAN_STATIC_KEY is not None)
    dots = set()
    for i in range(60):
        lp.step(10.0 + i / 30.0, None, 1.0 / 30.0)     # 丢手前先记 60 帧
        s = lp.state()
        if s.palm is not None:
            view = [round(v * PLAN_SNAP) / PLAN_SNAP for v in _PLAN_VIEW.view]
            pv = PlanView((PLAN_W, PLAN_H), view)
            dots.add(pv.px(*s.palm))
    check("A15 red dot pinned while the hand holds still", len(dots) <= 2,
          f"{len(dots)} distinct pixel positions in 2s")

    # ---- A16 代码结构 ----
    root = Path(__file__).resolve().parent
    arm_dir = root / "arm"
    cv2_hits, serial_hits = [], []
    for path in sorted(arm_dir.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if re.search(r"^\s*(import|from)\s+cv2", text, re.M):
            cv2_hits.append(path.name)
        if path.name == "controller.py" and re.search(r"^\s*(import|from)\s+serial",
                                                      text, re.M):
            serial_hits.append(path.name)
    check("A16 arm/ never imports cv2", not cv2_hits, f"{cv2_hits}")
    check("A16 controller.py never imports serial", not serial_hits, f"{serial_hits}")
    total = sum(len(p.read_text(encoding="utf-8").splitlines())
                for p in arm_dir.glob("*.py"))
    check("A16 arm/ total <= 1800 lines", total <= 1800, f"{total} lines")
    shell_lines = len(Path(__file__).read_text(encoding="utf-8").splitlines())
    check("A16 shell <= 2200 lines", shell_lines <= 2200, f"{shell_lines} lines")
    check("A16 every arm/ file <= 700 lines",
          all(len(p.read_text(encoding="utf-8").splitlines()) <= 700
              for p in arm_dir.glob("*.py")),
          ", ".join(f"{p.name}:{len(p.read_text(encoding='utf-8').splitlines())}"
                    for p in sorted(arm_dir.glob("*.py"))))
    check("A16 `import arm` works without cv2/serial", hasattr(arm, "PalmLoop"))

    print(f"\n{'ALL PASS' if fails == 0 else f'{fails} FAILED'}"
          f"   ({len(results) - fails}/{len(results)})")
    return 0 if fails == 0 else 1


# ================================================================ CLI
def run_serial_check(args) -> int:
    """按舵机手册「控制协议」走一遍总线：问版本 / 模式 / ID，并打印本程序发的帧。"""
    ids = motor_ids(args)
    cmd = ArmCommand(120.0, 70.0, 120.0, 75.0, 1.0 / max(args.send_hz, 1.0))
    gim = arm.build_gimbal_frame(120.0, zero=args.pwm_zero, span=args.pwm_span,
                                 motor_id=ids[0])
    arm_frame = arm.build_bus_frame(cmd, zero=args.pwm_zero, span=args.pwm_span,
                                    ids=ids)
    print(f"== 串口自检 {args.port} @ {args.baud}   云台 ID={ids[0]}  四轴 {ids} ==")
    print(f"  云台单轴帧  {gim}")
    print(f"  多轴帧示例  {arm_frame}")
    print(f"  查询帧      {arm.build_query_frame('PVER', ids[0])}"
          f" {arm.build_query_frame('PMOD', ids[0])}"
          f" {arm.build_query_frame('PID', ids[0])}")
    res = arm.serial_probe(args.port, args.baud, ids[0])
    if "open" in res:
        print(f"[error] 打不开 {args.port}：{res['open']}")
        print("        查：USB 插好没 / 设备管理器里的端口号 / --port COMx / 有没有被别的软件占着")
        return 1
    for key in ("PVER", "PMOD", "PID"):
        print(f"  {key:<4} -> {res.get(key, '(no reply)')}")
    mode = res.get("PMOD", "")
    if mode and not mode.endswith("0"):
        print(f"[warn] 当前不是 MOD0（舵机模式）：程序会自己发 PMOD0，也可以先按控制器上的按键切")
    if not mode or not mode.startswith("#"):
        print("[warn] 没收到回复：确认波特率(默认 115200)、A/B 线没接反、电机 ID 是不是这个号")
    print("自检结束（这一步只读，不动电机）")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="眼在手上的 3 段机械臂：跟手掌、保持 40cm 平视",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="摄像头索引")
    parser.add_argument("--width", type=int, default=arm.CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=arm.CAMERA_HEIGHT)
    parser.add_argument("--mirror", action="store_true", default=True, help="镜像显示")
    parser.add_argument("--no-mirror", dest="mirror", action="store_false")
    parser.add_argument("--window-width", type=int, default=1280, help="摄像头窗口宽度")
    parser.add_argument("--plan-fps", type=float, default=arm.PLAN_FPS,
                        help="预览窗口刷新率。0 = 每帧都画（更费 CPU）")
    parser.add_argument("--detect-every", type=int, default=arm.DETECT_EVERY,
                        help="隔帧检测（省算力）：中间帧照常跑控制/刷新画面")
    parser.add_argument("--start-yaw", type=float, default=arm.START_YAW, help="起始底座角")
    parser.add_argument("--standoff", type=float, default=arm.STANDOFF,
                        help="相机到手掌的目标距离（米）")

    # 测距参数：和 palm_distance 完全一致
    parser.add_argument("--hfov", type=float, default=None,
                        help="相机水平视场角(度)；不给就用 60（--demo 时用 110）")
    parser.add_argument("--ref", choices=sorted(REFERENCES), default="palm_pinky")
    parser.add_argument("--use-3d", dest="use_3d", action="store_true", default=True)
    parser.add_argument("--no-3d", dest="use_3d", action="store_false")
    parser.add_argument("--size-source", choices=["auto", "anatomy", "world", "calib"],
                        default="auto")
    parser.add_argument("--calib-dist", type=float, default=0.5, help="标定距离(米)")
    parser.add_argument("--calib-file", type=Path,
                        default=Path(__file__).resolve().parent / "palm_calib.json")
    parser.add_argument("--vote", choices=["palm4", "thumb4"], default="palm4")
    parser.add_argument("--max-hands", type=int, default=2)

    # 串口 / 协议
    parser.add_argument("--protocol", choices=["json", "zl"], default="json",
                        help="json = 10Hz 调试；zl = 众灵总线 20Hz")
    parser.add_argument("--port", default=arm.SERIAL_PORT, help="串口")
    parser.add_argument("--baud", type=int, default=arm.SERIAL_BAUD)
    parser.add_argument("--send-hz", type=float, default=None,
                        help="发送频率；不给就按协议（json 10Hz / zl 20Hz）")
    parser.add_argument("--pwm-span", type=float, default=arm.PWM_SPAN,
                        help="PWM 量程（度，标定后填）")
    parser.add_argument("--pwm-zero", type=float, default=arm.PWM_ZERO,
                        help="PWM 500 对应的角度（标定后填）")
    parser.add_argument("--group-prefix", action="store_true",
                        help="多轴帧带 G0000 前缀（实机若四轴不动就打开它）")
    parser.add_argument("--gimbal-id", type=int, default=arm.GIMBAL_ID,
                        help="云台（底座）那一路的电机 ID")
    parser.add_argument("--no-serial", action="store_true", help="完全不开串口")
    parser.add_argument("--serial-check", action="store_true",
                        help="只做串口自检（手册 PVER/PMOD/PID），不开摄像头")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)

    # demo
    parser.add_argument("--demo", action="store_true", help="不开摄像头，用虚拟手掌跑")
    parser.add_argument("--frames", type=int, default=0, help="demo 跑多少帧（0 = 60 秒）")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--no-show", action="store_true", help="不弹窗口（截图用）")
    parser.add_argument("--save", type=str, default=None, help="demo 最后一帧存成这张图")
    parser.add_argument("--save-dir", type=str, default=None, help="demo 每 N 帧存一张")
    parser.add_argument("--save-every", type=int, default=45)
    parser.add_argument("--serial", action="store_true", help="demo 也发串口")
    parser.add_argument("--fast", action="store_true",
                        help="demo 不按真实时间跑（快，但控制层看到的是假 dt）")

    # 单张图
    parser.add_argument("--image", type=str, default=None, help="对一张照片跑一遍")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--settle", type=int, default=90, help="照片模式下追多少帧")

    parser.add_argument("--selftest", action="store_true", help="只跑数学/结构自检")
    args = parser.parse_args(argv)
    if args.hfov is None:
        # palm_distance 的默认是 60°；demo 里那颗镜头按需求是广角，
        # 用 110° 的针孔近似才不会让手掌把画面撑满（测距和投影用同一个 f，自洽）
        args.hfov = 110.0 if args.demo else arm.CAMERA_HFOV
    if args.send_hz is None:
        args.send_hz = arm.BUS_HZ if args.protocol == "zl" else arm.JSON_HZ
    args.detect_every = max(1, int(args.detect_every))
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    if args.serial_check:
        return run_serial_check(args)
    if args.demo:
        return run_demo(args)
    try:
        model = ensure_model(args.model)
    except Exception as exc:                       # noqa: BLE001
        print(f"[error] {exc}")
        return 1
    if args.image:
        return run_image(args, model)
    return run_video(args, model)


if __name__ == "__main__":
    raise SystemExit(main())