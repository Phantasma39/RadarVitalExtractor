"""雷达与采集参数（TI IWR1843 + DCA1000，4RX Complex，IIQQ 排布）。"""

from pathlib import Path

# 数据目录：每次运行可随机抽取其中一个 .bin
DATA_DIR = Path(r"G:\data_summer\腕部")

# -------------------- 采集配置（与 mmWave Studio 一致） --------------------
NUM_FRAMES = 6250          # 25 s @ 250 fps
NUM_CHIRPS = 24            # 每帧 24 个 chirp：3 个 TX 交替发射，每个 TX 8 个
NUM_TX = 3
CHIRPS_PER_TX = NUM_CHIRPS // NUM_TX   # 8
NUM_RX = 4
NUM_SAMPLES = 256          # 每个 chirp 的 ADC 采样点数
FRAME_RATE = 250.0         # 帧率 Hz

# 一个采样位置（同一时刻 4 个 RX 的复数）在 bin 里的排布：
# [I0 I1 Q0 Q1 I2 I3 Q2 Q3] -> 实部下标、虚部下标
IQ_GROUP = 8
I_IDX = (0, 1, 4, 5)
Q_IDX = (2, 3, 6, 7)

# -------------------- 射频参数 --------------------
FC = 77e9                  # 载频 77 GHz
LAMBDA = 3e8 / FC          # 波长 ≈ 3.896 mm
# 注意：SLOPE 与 FS_ADC 来自原 GUI 预设/代码，需与 mmWave Studio 的 Profile 配置核对；
# 它们不改变文件大小（N=256、24 chirp、6250 帧由文件字节数固定），但会线性缩放距离轴与距离分辨率。
SLOPE = 80e12              # 调频斜率 80 MHz/us
FS_ADC = 10e6              # ADC 采样率 10 Msps
C = 3e8

# 1 个距离 bin 对应的距离
RANGE_STEP_M = C * FS_ADC / (2 * SLOPE * NUM_SAMPLES)   # ≈ 0.0732 m (7.32 cm)
NUM_RANGE_BINS = NUM_SAMPLES // 2                       # 只取正距离半边 0..127

# -------------------- 处理默认值 --------------------
# 采集开头若干帧常有整段 0（DCA1000 起采的零填充），自动检测后丢弃
WARMUP_CHECK_FRAMES = 300
# 默认使用逐 chirp 相位（2 kHz 解缠）再按帧平均；可选 select / coherent / phase
DEFAULT_CHIRP_METHOD = "phase"
