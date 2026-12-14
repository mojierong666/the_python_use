# -*- coding: utf-8 -*-
"""arm.filters —— 无外推平滑：一欧元 / 中值 / 稳健通道。

为什么全是"一欧元类"（FR-11 末段）：带速度状态的卡尔曼会把机械臂自己的位移
当成预测外推出去，和「眼在手上」的闭环互相激励 —— 实测形成 5 秒周期的极限环
（肩角来回摆 30°）。一欧元只是"一阶低通 + 按速度抬截止频率"，没有外推，
野值也种不进速度状态，所以可以安全地串在闭环里。

四层各管一件事（FR-11 表）：1 像素 (u,v) 中值3 -> OneEuro，gate 冻结，单帧限 45px；
2 距离 z 5 点中值只供定位、显示走 RobustChannel；3 掌心 (r,h) RobustChannel + 死区；
4 横向 lat RobustChannel。
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

from .util import clamp

class OneEuro:
    """一欧元滤波（Casiez 2012）：一阶低通，截止频率随速度自适应。
    min_cutoff 越小越稳（静止抖得少），beta 越大越快跟手（动起来截止频率抬高）。
    没有速度外推、没有状态预测 —— 这是它能进闭环的原因。
    """
    __slots__ = ("min_cutoff", "beta", "d_cutoff", "_x_prev", "_xf", "_dxf")

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0,
                 d_cutoff: float = 1.0) -> None:
        self.min_cutoff = max(float(min_cutoff), 1e-3)
        self.beta = max(float(beta), 0.0)
        self.d_cutoff = max(float(d_cutoff), 1e-3)
        self._x_prev: Optional[float] = None
        self._xf = 0.0
        self._dxf = 0.0
    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-3))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self, value: Optional[float] = None) -> None:
        self._x_prev = None if value is None else float(value)
        self._xf = 0.0 if value is None else float(value)
        self._dxf = 0.0

    def update(self, x: float, dt: float) -> float:
        dt = clamp(dt, 1e-3, 0.2)
        if self._x_prev is None:
            self._x_prev = float(x)
            self._xf = float(x)
            self._dxf = 0.0
            return self._xf
        dx = (x - self._x_prev) / dt
        self._x_prev = float(x)
        self._dxf += self._alpha(self.d_cutoff, dt) * (dx - self._dxf)
        cutoff = self.min_cutoff + self.beta * abs(self._dxf)
        self._xf += self._alpha(cutoff, dt) * (x - self._xf)
        return self._xf
    @property
    def value(self) -> Optional[float]:
        return None if self._x_prev is None else self._xf

class MedianFilter:
    """滑动中值：单帧跳点直接被投掉（不做任何平滑，故没有滞后拖影）。"""
    __slots__ = ("_buf", "_size")

    def __init__(self, size: int = 3) -> None:
        self._size = max(1, int(size))
        self._buf: List[float] = []

    def reset(self) -> None:
        self._buf.clear()

    def update(self, value: float) -> float:
        buf = self._buf
        buf.append(float(value))
        if len(buf) > self._size:
            del buf[0]
        n = len(buf)
        if n == 3:                     # 常用档：sorted() 会分配列表，这里免掉
            a, b, c = buf
            if a > b:
                a, b = b, a
            if b > c:
                b, c = c, b
            return a if a > b else b
        if n == 1:
            return buf[0]
        ordered = sorted(buf)
        return ordered[n // 2] if n % 2 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
    @property
    def value(self) -> Optional[float]:
        """窗口内的中值（不改缓冲）。"""
        if not self._buf:
            return None
        o = sorted(self._buf)
        n = len(o)
        return o[n // 2] if n % 2 else 0.5 * (o[n // 2 - 1] + o[n // 2])

class Vector1Euro:
    """对一组同量纲的信号各跑一个一欧元（像素 (u,v)、掌心 (r,h)、骨架 21 点）。"""
    __slots__ = ("filters", "n")

    def __init__(self, n: int, min_cutoff: float = 1.0, beta: float = 0.0,
                 d_cutoff: float = 1.0) -> None:
        self.n = int(n)
        self.filters = [OneEuro(min_cutoff, beta, d_cutoff) for _ in range(self.n)]

    def reset(self) -> None:
        for f in self.filters:
            f.reset()

    def update(self, values: Sequence[float], dt: float) -> Tuple[float, ...]:
        return tuple(f.update(float(v), dt) for f, v in zip(self.filters, values))

class RobustChannel:
    """闸门 + 一欧元 + 限速 + 死区：一个"野值进不来"的稳健通道（FR-11 层 2/3/4）。
    本帧中值相对上一帧中值跳不超过 gate -> 正常跟踪；跳超过 -> 输出**冻结**，
    连续 accept_frames 帧都钉在新位置才承认，承认后按 rate 追过去（野值既不会
    把读数拉飞，也不会"爬过去再爬回来"）。accept_frames=0 永不承认；deadband>0
    是出口死区。闸门看"信号自己跳了多少"而不是"和输出差多远" —— 后者会把正常
    跟随滞后当野值（26cm/s 推近时 0.5Hz 一欧元天然滞后 3cm，会变成一格一格楼梯）。
    """
    __slots__ = ("_median", "_eur", "gate", "accept_frames", "rate", "max_step",
                 "deadband", "_out", "_pub", "_last_med", "_count", "frozen")

    def __init__(self, cutoff_hz: float = 1.0, beta: float = 0.0,
                 median: int = 3, gate: float = 0.0, accept_frames: int = 6,
                 rate: float = 0.0, max_step: float = 0.0, deadband: float = 0.0,
                 d_cutoff_hz: float = 1.0) -> None:
        self._median = MedianFilter(max(1, median))
        self._eur = OneEuro(cutoff_hz, beta, d_cutoff_hz)
        self.gate = max(float(gate), 0.0)
        self.accept_frames = max(0, int(accept_frames))
        self.rate = max(float(rate), 0.0)
        self.max_step = max(float(max_step), 0.0)
        self.deadband = max(float(deadband), 0.0)
        self._out: Optional[float] = None
        self._pub: Optional[float] = None
        self._last_med: Optional[float] = None
        self._count = 0
        self.frozen = False
    # -- 生命周期 -------------------------------------------------------
    def reset(self) -> None:
        self._median.reset()
        self._eur.reset()
        self._out = None
        self._pub = None
        self._last_med = None
        self._count = 0
        self.frozen = False
    @property
    def value(self) -> Optional[float]:
        return self._pub
    # -- 主入口 ---------------------------------------------------------
    def update(self, value: float, dt: float) -> float:
        dt = clamp(dt, 1e-3, 0.2)
        med = self._median.update(value)
        if self._out is None:
            self._out = self._pub = self._last_med = med
            self._eur.reset(med)
            self.frozen = False
            return self._pub
        jump = med - float(self._last_med)
        self._last_med = med
        if self.gate > 0.0 and abs(jump) > self.gate:
            self.frozen = True
            self._count += 1
            if self.accept_frames and self._count >= self.accept_frames:
                # 连续这么多帧都钉在新位置：承认它，滤波器直接对齐（不从旧值爬）
                self._eur.reset(med)
                self.frozen = False
                self._count = 0
            else:
                return self._pub            # 冻结：输出一点都不动
        else:
            self.frozen = False
            self._count = 0
        smooth = self._eur.update(med, dt)
        step = max(self.rate * dt, 0.0)
        if self.max_step > 0.0:
            step = min(step, self.max_step) if step > 0.0 else self.max_step
        if step > 0.0:
            self._out += clamp(smooth - self._out, -step, step)
        else:
            self._out = smooth
        if self.deadband > 0.0:
            if self._pub is None or abs(self._out - self._pub) >= self.deadband:
                self._pub = self._out
        else:
            self._pub = self._out
        return self._pub
