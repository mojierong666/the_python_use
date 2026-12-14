# -*- coding: utf-8 -*-
"""arm.kinematics —— 正解 / 逆解 / 平视可行域 / 控距区。

三条几何事实（本产品的核心，别混）：
1. **平视只看高度。** 平视 = 光轴水平 = 相机与掌心等高。给定掌心高度 h，只要存在一个
   可行腕点半径就能平视（腕点高度 = h）；可行 = 可达 + 肩角没被夹 + |a2| <= 70° +
   半径 >= MIN_STATION_R + 相机点离底座 >= MIN_TIP_DIST + 高度 >= MIN_CAM_H。
   扫出来上边界 ≈31cm（`level_top()`）。
2. **距离只看远近。** 理想腕点半径 = 掌心水平距离 - STANDOFF - CAM_OFFSET；落在可行
   区间 -> 正好 40cm（LEVEL），区间外 -> 钳到端点，仍平视仍居中（LOCK，不是失败）。
3. 正逆解往返误差 <= 1e-9（自检 A1）。
"""

from __future__ import annotations

import math
from typing import Dict, List, NamedTuple, Optional, Tuple

from .config import (A2_LIMIT, CAM_OFFSET, D_MAX, D_MIN, E_MAX, E_MIN, L1, L2,
                     MIN_CAM_H, MIN_STATION_R, MIN_TIP_DIST, S_MAX, S_MIN,
                     SPAN_BISECT, SPAN_H_MAX, SPAN_H_STEP, SPAN_INSET,
                     SPAN_W_MAX, SPAN_W_STEP, STANDOFF, START_ELBOW,
                     START_SHOULDER, W_CENTER, W_MAX, W_MIN)
from .util import XY, clamp

# ================================================================ 正解 / 逆解
class ArmPose(NamedTuple):
    """正解结果：底座竖直平面里的各点坐标（米）。r 向外，h 向上，底座在原点。"""
    elbow: XY
    wrist: XY
    cam: XY
    a1: float        # 大臂仰角（度）= 肩角
    a2: float        # 小臂仰角（度）
    phi: float       # 光轴仰角（度），0 = 平视
    grip: XY         # 夹子朝向单位向量

class Level(NamedTuple):
    """一次平视站位的解。"""
    shoulder: float
    elbow: float
    wrist: float
    wrist_xy: XY
    cam_xy: XY

def fk(shoulder: float, elbow: float, wrist: float) -> ArmPose:
    """正解：(肩, 肘, 腕) -> 各点坐标。"""
    a1 = math.radians(shoulder)                       # 大臂仰角
    a2 = a1 - math.radians(180.0 - elbow)             # 小臂仰角（肘往上折）
    phi = a2 + math.radians(wrist - W_CENTER)         # 光轴仰角
    ca1, sa1 = math.cos(a1), math.sin(a1)
    ca2, sa2 = math.cos(a2), math.sin(a2)
    ex, ey = L1 * ca1, L1 * sa1
    wx, wy = ex + L2 * ca2, ey + L2 * sa2
    cphi, sphi = math.cos(phi), math.sin(phi)
    return ArmPose(
        elbow=(ex, ey), wrist=(wx, wy),
        cam=(wx + CAM_OFFSET * cphi, wy + CAM_OFFSET * sphi),
        a1=shoulder, a2=math.degrees(a2), phi=math.degrees(phi),
        grip=(cphi, sphi),
    )

def ik(wrist_r: float, wrist_h: float) -> Tuple[float, float, float, float, float]:
    """二连杆逆解：腕点目标 -> (肩角, 肘角, 腕点 x, 腕点 y, 小臂仰角)。
    * 肘永远往上折（和 fk 的折弯约定一致）
    * 半径先夹进 [D_MIN, D_MAX]（= 肘角 20~160），再夹肩角 20~160；
      夹完之后用正解算"实际站在哪"，所以返回的腕点永远是真实可达的
    """
    d = math.hypot(wrist_r, wrist_h)
    if d < 1e-6:
        return START_SHOULDER, 180.0, 0.0, 0.0, 0.0
    phi_d = math.atan2(wrist_h, wrist_r)
    d_cl = clamp(d, D_MIN, D_MAX)
    alpha = math.acos(clamp((L1 * L1 + d_cl * d_cl - L2 * L2) / (2.0 * L1 * d_cl),
                            -1.0, 1.0))
    beta = math.acos(clamp((L2 * L2 + d_cl * d_cl - L1 * L1) / (2.0 * L2 * d_cl),
                           -1.0, 1.0))
    s = clamp(math.degrees(phi_d + alpha), S_MIN, S_MAX)   # 肘上支链
    # 三角形的内角在肘 = 180 - (alpha+beta)，而"肘内侧夹角 E"正好就是它
    #   E=180 -> alpha+beta=0（伸直）；E=20 -> alpha+beta=160（折到底）
    e = clamp(180.0 - math.degrees(alpha + beta), E_MIN, E_MAX)
    a1 = math.radians(s)
    a2 = a1 - math.radians(180.0 - e)      # 和 fk() 的折弯约定一致
    return (s, e,
            L1 * math.cos(a1) + L2 * math.cos(a2),
            L1 * math.sin(a1) + L2 * math.sin(a2),
            math.degrees(a2))

# ================================================================ 平视可行域
def level_at(wr: float, wh: float) -> Optional[Level]:
    """腕点放在 (wr, wh)、光轴水平 —— 这个站位能不能成立（FR-04 + FR-07）。
    条件：腕点半径 >= MIN_STATION_R；可达且肩角没被夹；|a2| <= A2_LIMIT；
    相机点离底座 >= MIN_TIP_DIST；相机点高度 >= MIN_CAM_H。
    """
    if not math.isfinite(wr) or not math.isfinite(wh):
        return None
    if wr < MIN_STATION_R - 1e-12:
        return None
    if wh < MIN_CAM_H - 1e-12:            # 相机永不贴地 / 低于云台
        return None
    # 尖端安全距离：光轴水平时相机点就在 (wr + CAM_OFFSET, wh)
    if math.hypot(wr + CAM_OFFSET, wh) < MIN_TIP_DIST - 1e-9:
        return None
    d = math.hypot(wr, wh)
    if d < D_MIN - 1e-12 or d > D_MAX + 1e-12:
        return None
    s, e, wx, wy, a2 = ik(wr, wh)
    # 容差 1e-9：ik 夹半径后落点会有偏差，那种点不算"站得住"
    # （否则相机高度和掌心差几百微米，平视就废了）
    if abs(wx - wr) > 1e-9 or abs(wy - wh) > 1e-9:
        return None                       # 肩角被夹了，落不到那个点
    if abs(a2) > A2_LIMIT + 1e-12:
        return None                       # 腕部补不回水平
    return Level(s, e, W_CENTER - a2, (wx, wy), (wx + CAM_OFFSET, wy))

def _edge(h: float, inside: float, outside: float) -> float:
    """二分找可行区间的端点：inside 可行、outside 不可行。"""
    for _ in range(SPAN_BISECT):
        mid = 0.5 * (inside + outside)
        if level_at(mid, h) is not None:
            inside = mid
        else:
            outside = mid
    return inside

_SPANS: Optional[List[Tuple[float, float, float]]] = None   # [(h, wr_lo, wr_hi), ...]

def level_spans() -> List[Tuple[float, float, float]]:
    """每个高度上「腕点半径」的可行区间：[(h, wr_lo, wr_hi), ...]，只算一次（幂等）。
    这张表是"能不能平视"的唯一判据来源，而且**只跟高度有关**：某个高度上只要
    存在一个可行半径就能平视，手掌放多远都行（太远伸到头、太近收到基座跟前）。
    h 步长 5mm、半径步长 4mm、端点二分 7 次（FR-04 第 2 条：不许每帧现场搜）。
    """
    global _SPANS
    if _SPANS is not None:
        return _SPANS
    rows: List[Tuple[float, float, float]] = []
    wr_max = min(SPAN_W_MAX, D_MAX)
    steps = int(round((SPAN_H_MAX - MIN_CAM_H) / SPAN_H_STEP)) + 1
    for i in range(steps):
        h = MIN_CAM_H + i * SPAN_H_STEP
        lo = hi = None
        wr = MIN_STATION_R
        while wr <= wr_max + 1e-9:
            if level_at(wr, h) is not None:
                if lo is None:
                    lo = wr
                hi = wr
            wr += SPAN_W_STEP
        if lo is not None:
            rows.append((h, _edge(h, lo, lo - SPAN_W_STEP),
                             _edge(h, hi, hi + SPAN_W_STEP)))
    _SPANS = rows
    return rows

def level_span(palm_h: float) -> Optional[Tuple[float, float]]:
    """高度 palm_h 上腕点半径的可行区间；这个高度根本不能平视就返回 None。
    行距 5mm，相邻两行线性插值（误差远小于 1mm）。
    palm_h 低于 MIN_CAM_H 时按 MIN_CAM_H 查（相机永不贴地，改由腕部瞄准补回）。
    """
    rows = level_spans()
    if not rows or not math.isfinite(palm_h):
        return None
    h_eff = max(float(palm_h), MIN_CAM_H)
    pos = (h_eff - MIN_CAM_H) / SPAN_H_STEP
    i = int(math.floor(pos + 1e-9))
    if i < 0:
        i = 0
    if i >= len(rows):
        if h_eff > rows[-1][0] + SPAN_H_STEP + 1e-9:
            return None
        i = len(rows) - 1
    h0, lo0, hi0 = rows[i]
    if abs(h0 - h_eff) > SPAN_H_STEP * 1.5:
        return None                                   # 这一高度没有可行半径
    nxt = rows[i + 1] if i + 1 < len(rows) else None
    if nxt is None or abs(nxt[0] - rows[i][0] - SPAN_H_STEP) > 1e-6:
        return lo0, hi0
    t = clamp((h_eff - h0) / SPAN_H_STEP, 0.0, 1.0)
    return lo0 + (nxt[1] - lo0) * t, hi0 + (nxt[2] - hi0) * t

def level_top() -> float:
    """能平视的最高掌心高度（米）。高过它（+CEILING_PAD）才回 HOME。"""
    rows = level_spans()
    return rows[-1][0] if rows else 0.0

def level_pose(palm_r: float, palm_h: float,
               standoff: float = STANDOFF) -> Optional[Tuple[Level, bool]]:
    """平视站位：光轴水平、相机与掌心等高。返回 (解, 距离是否控得住) 或 None。
    理想腕点半径 = 掌心水平距离 - standoff - 相机偏移。落在可行区间里就正好
    standoff（第二项 True）；超出区间（太远/太近）就钳到端点，仍平视仍居中，
    只是距离变成实际能达到的值（第二项 False，**不是失败**）；高过 level_top()
    则该高度根本没有可行半径 -> None（竖直方向做不到，回 HOME）。
    """
    h_eff = max(float(palm_h), MIN_CAM_H)
    ideal = float(palm_r) - standoff - CAM_OFFSET
    got = level_at(ideal, h_eff)
    if got is not None:
        return got, True
    span = level_span(h_eff)
    if span is None:
        return None                                   # 竖直方向做不到 -> 回 HOME
    lo, hi = span[0] + SPAN_INSET, span[1] - SPAN_INSET
    if hi < lo:
        return None
    mid = 0.5 * (lo + hi)
    wr = clamp(ideal, lo, hi)
    step = (mid - wr) * 0.25
    for _ in range(8):                                # 端点仍然不行就退一小步重试
        got = level_at(wr, h_eff)
        if got is not None:
            return got, False
        wr += step
        step *= 0.5
    return None

_DISTANCE_ZONES: Dict[float, List[Tuple[float, float, float]]] = {}

def distance_zone(standoff: float = STANDOFF) -> List[Tuple[float, float, float]]:
    """掌心落在哪儿能**控住**目标距离：[(r_lo, r_hi, h), ...]（预览里的绿带）。

    就是把 level_spans 的腕点区间平移到掌心距离上：r = wr + standoff + CAM_OFFSET。
    """
    key = round(float(standoff), 3)
    hit = _DISTANCE_ZONES.get(key)
    if hit is not None:
        return hit
    rows: List[Tuple[float, float, float]] = [
        (lo + standoff + CAM_OFFSET, hi + standoff + CAM_OFFSET, h)
        for h, lo, hi in level_spans()
    ]
    _DISTANCE_ZONES[key] = rows
    return rows
