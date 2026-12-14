# -*- coding: utf-8 -*-
"""arm.util —— 几个哪儿都要用的小工具（只依赖 math）。"""

from __future__ import annotations

from typing import Tuple

XY = Tuple[float, float]

def clamp(value: float, lo: float, hi: float) -> float:
    """夹进 [lo, hi]（lo > hi 时返回 lo，不抛异常）。"""
    if value < lo:
        return lo
    return hi if value > hi else value

def wrap180(angle: float) -> float:
    """把角度折进 (-180, 180]：走最短弧，不许整圈甩。"""
    return (float(angle) + 180.0) % 360.0 - 180.0

def wrap360(angle: float) -> float:
    """把角度折进 [0, 360)。"""
    return float(angle) % 360.0

def deg180(angle: float) -> float:
    """显示用：折进 (-180, 180] 并吃掉 -0.0（359.97 显示成 -0.03，不是 360/340）。"""
    v = wrap180(angle)
    return 0.0 if abs(v) < 5e-4 else v

def smoothstep(u: float) -> float:
    u = clamp(float(u), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)

def finite(*values: float) -> bool:
    """全部是有限数才算数（NaN / inf 一律不认）。"""
    for v in values:
        if v != v or v in (float("inf"), float("-inf")):
            return False
    return True