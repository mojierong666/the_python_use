# -*- coding: utf-8 -*-
"""arm —— 机械臂本体（可单独 import、单独测）。

判据（需求 3.2）：把 `arm/` 单独拿走，`import arm` 能在没有摄像头、没有串口的机器上
跑通 —— 只依赖 numpy。所以这里**不许**出现 cv2，controller 里**不许**出现 serial。
公开 API 见下面的 __all__（= 需求 3.4 那张表 + config 里全部大写常量）。
"""

from __future__ import annotations

from . import config as _config
from .config import *                                        # noqa: F401,F403
from .controller import PalmLoop, Sighting, State
from .filters import MedianFilter, OneEuro, RobustChannel, Vector1Euro
from .kinematics import (ArmPose, Level, distance_zone, fk, ik, level_pose,
                         level_span, level_spans, level_top)
from .servo import Servo
from .transport import (ArmCommand, BusStepperSender, QUERY_KINDS, LinkStatus,
                        SerialJsonSender, Transport, angle_to_pwm, build_bus_frame,
                        build_frame, build_gimbal_frame, build_query_frame,
                        build_stop_frame, make_sender, pwm_to_angle, serial_probe)
from .util import XY, clamp, deg180, smoothstep, wrap180, wrap360

__version__ = "2.1.0"

_API = [
    "ArmPose", "Level", "State", "Sighting", "PalmLoop",              # 类型与控制器
    "Servo", "OneEuro", "MedianFilter", "Vector1Euro", "RobustChannel",
    "fk", "ik", "level_spans", "level_span", "level_top", "level_pose",  # 几何 / 工具
    "distance_zone", "clamp", "wrap180", "wrap360", "deg180", "smoothstep", "XY",
    "ArmCommand", "Transport", "LinkStatus", "SerialJsonSender",       # 通信
    "BusStepperSender", "make_sender", "angle_to_pwm", "pwm_to_angle",
    "build_frame", "build_bus_frame", "build_gimbal_frame", "build_query_frame",
    "build_stop_frame", "QUERY_KINDS", "serial_probe"]

# 常量单点：凡是 config 里大写的都从这里转出去（L1, STANDOFF, S_MIN, ..., JSON_KEYS）
_CONSTANTS = tuple(name for name in dir(_config) if name.isupper())

__all__ = tuple(_API) + _CONSTANTS