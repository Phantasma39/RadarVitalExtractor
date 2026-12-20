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
# 以下参数已按 mmWave Studio 配置截图核对（Profile 0）：
#   Start Freq 77 GHz, Slope 80 MHz/us, Idle 10 us, TX Start 1 us, ADC Start 6 us,
#   ADC Samples 256, Sample Rate 10000 ksps, Ramp End Time 50 us,
#   Chirp: 3 个 chirp 配置（TX0/TX1/TX2 交替）× No of Chirp Loops 8 = 24 chirp/帧，
#   Frame Periodicity 4 ms, No of Frames 6250。
# 注意：Studio 显示的 Bandwidth = 4000 MHz 是整段 ramp = 80 MHz/us × 50 us；
#       ADC 只在 6~31.6 us 采样 256 点，实际采到的带宽 = 80 MHz/us × 25.6 us = 2.048 GHz，
#       所以距离分辨率按 2.048 GHz 算（7.32 cm），不是按 4 GHz 算（3.75 cm）。
SLOPE = 80e12              # 调频斜率 80 MHz/us
FS_ADC = 10e6              # ADC 采样率 10 Msps
ADC_START_US = 6.0         # ADC 起始时刻（相对 ramp 起始）
RAMP_END_US = 50.0         # Ramp 结束时刻；整段 sweep = 4 GHz
SAMPLE_WINDOW_US = NUM_SAMPLES / FS_ADC * 1e6   # 25.6 us，实际被采样的时间窗
C = 3e8

# 实际采样带宽 B = SLOPE × NUM_SAMPLES / FS_ADC = 2.048 GHz
SAMPLED_BANDWIDTH_HZ = SLOPE * NUM_SAMPLES / FS_ADC
# 1 个距离 bin 间距 = 物理距离分辨率 c/(2B)（256 点 FFT 未补零时二者相同）
RANGE_STEP_M = C * FS_ADC / (2 * SLOPE * NUM_SAMPLES)   # ≈ 0.0732 m (7.32 cm)
RANGE_RESOLUTION_M = C / (2 * SAMPLED_BANDWIDTH_HZ)     # ≈ 0.0732 m
NUM_RANGE_BINS = NUM_SAMPLES // 2                       # 只取正距离半边 0..127

# -------------------- 处理默认值 --------------------
# 采集开头若干帧常有整段 0（DCA1000 起采的零填充），自动检测后丢弃
WARMUP_CHECK_FRAMES = 300
# 默认使用逐 chirp 相位（2 kHz 解缠）再按帧平均；可选 select / coherent / phase
DEFAULT_CHIRP_METHOD = "phase"
