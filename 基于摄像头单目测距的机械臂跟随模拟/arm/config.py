# -*- coding: utf-8 -*-
"""arm.config —— 唯一的常量来源（机械 / 控制 / 时序 / 串口 / 显示）。

规矩（需求 3.3 第 4 条）：L1/L2/CAM_OFFSET/STANDOFF/限位/速度/滤波参数只在这里定义，
外壳只留画面配色和窗口尺寸，`arm/` 其它模块一律 `from .config import ...`。
单位：长度 m、角度 deg、时间 s、速度 deg/s 或 m/s。
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

# ================================================================ 1. 机械与限位（7.1）
L1 = 0.160          # 大臂：底座 -> 肘（量真机后改这里）
L2 = 0.160          # 小臂：肘 -> 腕
CAM_OFFSET = 0.045  # 腕关节 -> 相机光心（沿夹子轴）

S_MIN, S_MAX = 20.0, 160.0     # 肩角 = 大臂仰角（0 = 水平，正 = 抬高）
E_MIN, E_MAX = 20.0, 160.0     # 肘内侧夹角（180 = 伸直）
W_MIN, W_MAX = 20.0, 160.0     # 腕角（舵机角）
W_CENTER = 90.0                # 腕角 = 这个值时光轴与小臂对齐
                               # （真机若 "对齐" 是 160，就改这一行，其余代码不动）

# 由肘限位算出的腕点可达半径（余弦定理）：E 越大越直、d 越大
D_MIN = math.sqrt(L1 * L1 + L2 * L2 - 2.0 * L1 * L2 * math.cos(math.radians(E_MIN)))
D_MAX = math.sqrt(L1 * L1 + L2 * L2 - 2.0 * L1 * L2 * math.cos(math.radians(E_MAX)))

# 光轴要水平，腕就得把小臂仰角整个补掉：腕角 = W_CENTER - a2
A2_LIMIT = min(W_CENTER - W_MIN, W_MAX - W_CENTER)    # = 70°

# HOME（初始姿态）：本身就是平视，回家时镜头是水平的
START_YAW = 0.0
START_SHOULDER = 62.0
START_ELBOW = 128.0
START_A2 = START_SHOULDER - (180.0 - START_ELBOW)     # = 10°
START_WRIST = W_CENTER - START_A2                     # = 80°

# ================================================================ 2. 控距与安全（7.2）
STANDOFF = 0.40            # 相机 ↔ 手掌 的目标距离（不是"手离底座"）
MIN_TIP_DIST = 0.05        # 相机点到底座的直线距离下限
MIN_CAM_H = 0.02           # 相机点离安装面的高度下限（永不贴地）
MIN_STATION_R = 0.03       # 腕点半径下限
R_RANGE = (0.05, 2.50)     # 掌心水平距离的合法观测范围
H_RANGE = (-0.30, 1.00)    # 掌心高度的合法观测范围
FRAME_MARGIN = 0.02        # 目标点离画面边缘至少这么多（比例）
SPREAD_MAX = 0.25          # 四条掌骨互差上限（相对）
Z_RANGE = (0.10, 1.50)     # 测距合法范围（米）
REF_MIN_PX = 8.0           # 参考段像素长度下限
PALM_MIN_VISIBLE_AHEAD = 0.02   # 掌心在相机前面不到这么多就不瞄准（方向没意义）

# 平视可行域预扫表（FR-04 第 2 条：h 步长 5mm、腕点半径步长 4mm、端点二分）
SPAN_H_STEP, SPAN_W_STEP = 0.005, 0.004
SPAN_H_MAX, SPAN_W_MAX = 0.42, 0.35
SPAN_INSET = 1e-6          # 查表端点往里收一点，保证真的可行
SPAN_BISECT = 7            # 端点二分次数（7 次 ~ 4mm/128 = 32µm）

# ================================================================ 3. 时序与迟滞（7.3）
CEILING_PAD = 0.05         # 平视上限之上再给 5cm 余量，超过才回 HOME
HOME_RELEASE = 0.02        # 回落到 上限-2cm 才重新接上
PARK_DELAY = 1.20          # "做不到" 持续这么久才回 HOME
ENGAGE_DELAY = 0.50        # "做得到" 持续这么久才重新接上
ACQUIRE_SECONDS = 0.30     # 刚捕获：前 0.3s 不动，只攒滤波
HOME_HOLD = 1.20           # 手动 h 键：强制 HOME 这么久，期间不重新捕获
HOLD_SECONDS = 0.40        # 丢手：先原地等 0.4s
LOST_RETURN_SECONDS = 1.20 # 丢手 1.2s 后回 HOME（底座也扫回正前）
SWITCH_GRACE = 0.35        # 两只手同时入画：等这么久才允许换手
REJECT_GIVEUP = 2.50       # 连续这么多秒观测无效 -> 按丢手处理
PARK_KEEPS_YAW = True      # 回 HOME 时底座是否继续朝手

# ================================================================ 4. 速度与增益（7.4）
# 现场调慢一遍：原来 90/100/180 deg/s，手一晃整条臂跟着甩。现在像云台一样慢慢挪。
YAW_RATE, ARM_RATE, WRIST_RATE = 45.0, 65.0, 80.0            # deg/s
YAW_ACCEL, ARM_ACCEL, WRIST_ACCEL = 140.0, 175.0, 260.0      # deg/s^2
YAW_JERK, ARM_JERK, WRIST_JERK = 900.0, 1000.0, 1800.0       # deg/s^3
APPROACH_TAU = 0.12        # 位置环一阶时间常数（越小越"顶"，会开始摆）
ACCEL_TAU = 0.09           # 加速度环时间常数
SERVO_TAU = 0.09           # 舵机一阶滞后（仿真用，让 actual 像真舵机）
YAW_GAIN = 0.35            # 底座每帧只补 35%（给满会 3~5Hz 来回摆）
YAW_DEADBAND = 0.9         # 度：小到看不见的偏差就别动
JOINT_DEADBAND = 1.0       # 关节死区（度）
JOINT_LEAK = 0.35          # 位置环每帧只走 35%

# 腕部瞄准补偿：**默认关闭**。phi != 0 时 h = ch + z*sin(phi) - yc*cos(phi)，
# 光轴抬 10° 在 40cm 处就把 h 抬 7cm，h 一大又抬相机 —— 正反馈，实机甩到限位。
# 平视本身已保证掌心居中，不再画蛇添足。
AIM_ENABLE = False
AIM_GAIN = 0.25
AIM_DEADBAND = 0.5
AIM_CLAMP = 8.0
AIM_LIMIT = 2.0            # 万一要打开：累计补偿的硬上限（度）
AIM_CUTOFF_HZ = 1.0

# ================================================================ 5. 平滑（7.5）
# 全部是"无外推"的一欧元类；**禁止**带速度状态的卡尔曼串在闭环里（FR-11 末段）
PIXEL_MEDIAN = 3           # 先 3 点中值
PIXEL_CUTOFF_HZ = 1.2
PIXEL_BETA = 0.055
PIXEL_DCUTOFF_HZ = 1.0
PIXEL_GATE = 60.0          # px：超过就冻结（不采信）
PIXEL_MAX_STEP = 45.0      # px：单帧最多动这么多

Z_MEDIAN = 5               # 定位用的 z：5 点中值（只供定位，不再平滑）
Z_MEDIAN_DISPLAY = 3       # 显示通道自己的中值
Z_CUTOFF_HZ = 0.55
Z_BETA = 4.0
Z_DCUTOFF_HZ = 0.8
Z_GATE = 0.035             # m
Z_HOLD_FRAMES = 6
Z_RATE = 0.30              # m/s

PALM_CUTOFF_HZ = 0.5
PALM_BETA = 3.0
PALM_DCUTOFF_HZ = 0.8
PALM_GATE = 0.03           # m
PALM_HOLD_FRAMES = 6
PALM_RATE = 0.12           # m/s
PALM_DEADBAND = 0.004      # m

# 竖向（相机高度）目标：慢跟随 + 死区 + 稳住。**不拿测量值当目标**：
# 测距/像素一抖目标就跳，肩肘就跟着甩。
H_FOLLOW_RATE = 0.05        # 目标相机高度的跟随速度上限（m/s）
H_FOLLOW_BOOST = 3.0        # 差得远时 ×3（也就 15cm/s，还是慢）
H_FOLLOW_BOOST_ERR = 0.06   # 偏差超过 6cm 才算"差得远"
H_DEADBAND = 0.006          # 竖向目标死区：差不到 6mm 就不改目标
QUIET_PX = 28.0             # 掌心进准星 ±28px（≈ 底座 0.9° 死区在 40cm 的像素）
QUIET_PX_Y = 34.0           # 竖向放宽一点（竖向靠相机高度，不靠腕）
QUIET_TIME = 0.35           # 连续这么久在准星里 -> 冻结（稳住）
QUIET_EXIT_PX = 60.0        # 出了这个框才重新开始跟（迟滞，不然来回蹭）
QUIET_EXIT_H = 0.03         # 竖向差超过 3cm 也算"手动了"

LAT_CUTOFF_HZ = 1.2        # 横向偏移只喂 yaw
LAT_BETA = 8.0
LAT_GATE = 0.03            # m

STATION_DEADBAND = 0.005   # 站位半径 5mm 死区
STATION_RATE = 0.9         # 修正速度上限（m/s）；实际由 2mm/帧 折算的上限更小
STATION_MAX_STEP = 0.0025  # 每帧最多 2.5mm
STATION_BOOST, STATION_BOOST_ERR = 3.0, 0.03   # 偏差 >3cm 时每帧步长 / 速度 ×3

SKEL_CUTOFF_HZ = 0.9       # 屏幕上那套骨架（只影响显示）
SKEL_BETA = 0.02
SKEL_DCUTOFF_HZ = 1.0

# ================================================================ 6. 通信（7.6 / 第 5 章）
SERIAL_PORT = "COM18"
SERIAL_BAUD = 115200
BUS_HZ = 20.0              # 总线帧频率（T=50ms）
JSON_HZ = 10.0             # JSON 调试频率
JSON_KEYS = ("yaw", "shoulder", "elbow", "wrist", "dist", "aim", "mode")
MOTOR_IDS = (0, 1, 2, 3)   # 0 底座（云台）/ 1 肩 / 2 肘 / 3 腕
GIMBAL_ID = MOTOR_IDS[0]   # 云台 = 底座那一路（--gimbal-id 可改）
PWM_MIN, PWM_MAX = 500, 2500
PWM_SPAN = 270.0           # 待标定：实测能到 360 就改成 360
PWM_ZERO = 0.0
TIME_MIN_MS, TIME_MAX_MS = 20, 200     # 策略区间（帧间插值的下限/上限）
TIME_RANGE = (0, 9999)     # 手册原话：TIME 0~9999 ms，必须 4 位
# 每轴到位时间按这个速度表算（手册 MOD0：TIME 控制速度）
JOINT_SPEEDS = (YAW_RATE, ARM_RATE, ARM_RATE, WRIST_RATE)   # 云台/肩/肘/腕
GROUP_PREFIX = "G0000"     # 手册多轴示例的前缀，默认不加（--group-prefix 打开）
QUEUE_DEPTH = 1            # latest-wins
RECONNECT_SECONDS = 2.0
WRITE_TIMEOUT_S = 0.2

# ================================================================ 7. 显示（7.7）
CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
CAMERA_HFOV = 60.0
CAMERA_BUFFERSIZE = 1      # 摄像头缓冲 = 1，积压时丢过期帧
DETECT_EVERY = 1           # --detect-every N：隔帧检测
PLAN_WIDTH, PLAN_HEIGHT = 940, 770
PLAN_FPS = 15.0
PLAN_VIEW = (-0.18, 0.78, -0.20, 0.66)   # x0, x1, y0, y1（米）
PLAN_PAD = 34
PLAN_SNAP = 200.0          # 取景量化步长 1/200 m，让静态层可以缓存
PALM_TRAIL = 240           # 红点历史帧数
GIMBAL_PX_BAND = 26.0      # 云台指示死区（px）

# ================================================================ 8. 模式
MODE_NO_HAND = "NO HAND"
MODE_LEVEL = "LEVEL"
MODE_LOCK = "LOCK"
MODE_HOME = "HOME"

MODE_JSON: Dict[str, int] = {
    MODE_NO_HAND: 0, MODE_LEVEL: 1, MODE_LOCK: 2, MODE_HOME: 3,
}

# 云台指示只有三种（FR-08）。cv2 画不了中文，故用 ASCII 三态，
# 语义与「往左 / 往右 / 不需要」一一对应（见 shell 里的 GIMBAL_TEXT）。
GIMBAL_LEFT = "LEFT"
GIMBAL_RIGHT = "RIGHT"
GIMBAL_CENTER = "CENTER"
GIMBAL_TEXT: Dict[str, str] = {
    GIMBAL_LEFT: "TURN LEFT",       # 往左
    GIMBAL_RIGHT: "TURN RIGHT",     # 往右
    GIMBAL_CENTER: "NEED NOTHING",  # 不需要
}

# 关节名（串口/日志用，顺序 = ArmCommand 的字段顺序）
JOINT_NAMES: Tuple[str, ...] = ("yaw", "shoulder", "elbow", "wrist")