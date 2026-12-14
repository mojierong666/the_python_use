# -*- coding: utf-8 -*-
"""arm.servo —— 一个关节的执行层：死区 -> 位置环 -> 限速 -> 限加速 -> 限 jerk -> 一阶滞后。

为什么这么多层（FR-11 层 6 / 第 8 章第 3 条）：站位 -> 关节放大 4~5°/cm（r<10cm 时
19°/cm），1mm 噪声就是 0.5°，只靠"调小增益"压不住：死区吃残余、位置环只走一部分、
速度/加速度/jerk 三层限幅把台阶磨成 S 型曲线。cmd 是发给舵机的角（串口和画面都用它），
actual 是估计的真实角（一阶滞后），正解用它 —— 所以"猜手掌位置"用的是真姿势。
"""

from __future__ import annotations

import math
from typing import Optional

from .config import (ACCEL_TAU, APPROACH_TAU, ARM_ACCEL, ARM_JERK, ARM_RATE,
                     JOINT_DEADBAND, JOINT_LEAK, SERVO_TAU)
from .util import clamp, wrap180

class Servo:
    """单个关节。`wrap=True` 用于底座（0~360 环形量，走最短弧）。"""
    __slots__ = ("lo", "hi", "rate", "accel", "jerk", "tau", "wrap", "deadband",
                 "leak", "cmd", "actual", "target", "vel", "acc", "_want")

    def __init__(self, lo: float, hi: float, rate: float, start: float,
                 accel: float = ARM_ACCEL, jerk: float = ARM_JERK,
                 tau: float = SERVO_TAU, wrap: bool = False,
                 deadband: float = JOINT_DEADBAND, leak: float = JOINT_LEAK) -> None:
        self.lo, self.hi = float(lo), float(hi)
        self.rate = max(float(rate), 1e-3)
        self.accel = max(float(accel), 1e-3)
        self.jerk = max(float(jerk), 1e-3)
        self.tau = max(float(tau), 1e-4)
        self.wrap = bool(wrap)
        self.deadband = max(float(deadband), 0.0)
        self.leak = clamp(float(leak), 1e-3, 1.0)
        self.cmd = float(start)
        self.actual = float(start)
        self.target = float(start)
        self.vel = 0.0
        self.acc = 0.0
        self._want = 0.0
    # -- 内部 -----------------------------------------------------------
    def _err(self, target: float) -> float:
        return wrap180(target - self.cmd) if self.wrap else target - self.cmd

    def _coerce(self, value: float) -> float:
        if self.wrap:
            return value % 360.0
        return clamp(value, self.lo, self.hi)
    # -- 主入口 ---------------------------------------------------------
    def drive(self, target: float, dt: float) -> float:
        dt = clamp(dt, 1e-3, 0.2)
        self.target = float(target)
        err = self._err(self.target)
        if abs(err) < self.deadband:
            err = 0.0                     # 死区：小到看不见的偏差当作没变
        step = err * self.leak            # 位置环：只走 35%
        # 期望速度 = 剩余量 / APPROACH_TAU（位置环一阶，τ=0.1s），再限速。
        # 为什么不是 err/dt（"一帧走完"）：加速度 + jerk 限幅串起来有 ~0.2s 滞后，
        # 位置环给到 10/s 就跟滞后打起来了 —— 实测目标只差 5° 也会来回摆 ±6°、
        # 1Hz 停不下来。按 τ=0.1s 给（3.5/s）之后，同样的限幅下完全不摆。
        want = clamp(step / max(APPROACH_TAU, dt), -self.rate, self.rate)
        # 加速度环：速度指令先按 ACCEL_TAU 平滑，速度环也按 τ=APPROACH_TAU 收，
        # 最后限加速、限 jerk —— 一整条 S 型曲线，不冲过头。
        self._want += (want - self._want) * (1.0 - math.exp(-dt / ACCEL_TAU))
        a_des = clamp((self._want - self.vel) / APPROACH_TAU,
                      -self.accel, self.accel)
        self.acc = clamp(self.acc + clamp(a_des - self.acc,
                                          -self.jerk * dt, self.jerk * dt),
                         -self.accel, self.accel)
        self.vel = clamp(self.vel + self.acc * dt, -self.rate, self.rate)
        self.cmd = self._coerce(self.cmd + self.vel * dt)
        gap = wrap180(self.cmd - self.actual) if self.wrap else self.cmd - self.actual
        self.actual = self._coerce(self.actual + gap * (1.0 - math.exp(-dt / self.tau)))
        return self.cmd

    def hold(self, dt: float) -> float:
        """停住（目标就是当前角，继续走完机械滞后）。"""
        return self.drive(self.cmd, dt)

    def snap(self, value: float) -> None:
        """把 cmd / actual 直接摆到 value（自检和初始化用）。"""
        value = self._coerce(value)
        self.cmd = self.actual = self.target = value
        self.vel = self.acc = self._want = 0.0
    @property
    def moving(self) -> bool:
        gap = wrap180(self.cmd - self.actual) if self.wrap else self.cmd - self.actual
        return abs(gap) > 0.6
