# rebuild —— 从零开始的 IWR1843 毫米波雷达基础 Demo

这是项目重启后的第一个干净目录：**只做最基本、透明的处理**，先把 `.bin` 读对、把数据里的坑看清，
并回答第一个方法问题：**每帧 24 个 chirp 是按 TX 分组后平均，还是只选一个？**

所有脚本默认从 `G:\data_summer\腕部` 随机抽取文件（打印随机种子，可复现），避免只调某一个样本。

---

## 最新主工具：双流程批处理（RadarBatchTool）

当前交付用的批处理工具，GUI 与 CLI 共用同一套代码：

| 作用 | 文件 |
|---|---|
| GUI、CLI、多文件夹扫描、并行调度、进度/取消、汇总 CSV、CSV 批量滤波 | `rebuild/two_pipeline_gui.py` |
| 单文件处理核心：选门位移提取、流程 1、流程 2（神经网络逐搏拟合 + 整段拼接）、Judge、写 CSV/SVG | `rebuild/pipeline_core.py` |
| 神经网络权重（288 文件重训版 MLP，201 点模板） | `models/mlp_model.joblib` |
| 打包配置 / 打包脚本 | `packaging/radar_batch_gui.spec` / `scripts/build_batch_exe.py` |

`pipeline_core.py` 依赖（都在本目录）：`config.py`、`io_bin.py`、`core.py`、
`bin_selection_study.py`、`floor_subtract_study.py`、`iq_constellation.py`、`circle_fit_study.py`、
`circle_template_fit.py`、`mimo_dbf_study.py`、`dynamic_center_demod_study.py`、
`prior_nn_template_study.py`、`template_nn_100.py`；另有 `src/radar_project/Judge.py` 与
`models/rf_model.pkl`、`models/threshold.pkl`。

```bash
# GUI
.venv/Scripts/python.exe rebuild/two_pipeline_gui.py

# CLI：<输入文件夹...> <输出文件夹>
.venv/Scripts/python.exe rebuild/two_pipeline_gui.py --cli G:/data_summer/腕部 out --workers 3

# 自检
.venv/Scripts/python.exe rebuild/pipeline_core.py --selftest
```

输出结构：每个 `.bin` 一个文件夹 `{输出}/{stem}/`，内含该文件的 `summary.csv`、
`未拟合/`（流程 1：带通位移 CSV + 黑白 SVG）、`神经网络拟合/`（`index.csv`、`逐搏_csv/`、
`逐搏_svg/`、`整段合成/`）；输出根目录另有全局 `summary.csv`（路径列带 `{stem}/` 前缀）。
重跑会先清空对应流程子目录，避免旧概率文件名/旧逐搏残留。

模型训练与评估脚本：`template_nn_100_prep.py` → `template_nn_100.py`（`--out-dir`）→
`compare_nn_100_vs_300.py`、`template_nn_apply20.py`、`make_long_strip.py`。

---

## 0. 一句话结论（chirp 怎么用）

> **不要单选 1 个 chirp；按 TX 分成 3 组（`chirp % 3`），每组 8 个 chirp 全部用起来。**
> 推荐做法是逐 chirp 解缠再按帧平均（`phase`，默认），或组内复数平均（`coherent`）——
> 在这批数据上两者数值几乎完全一致（帧内 8 个 chirp 间运动很小，相干增益 ≈ 1.0000）。
> **不要跨 TX 直接把 24 个 chirp 混在一起平均**：TX 天线位置不同，同一距离门上有静态相位差，
> 混平均会改变幅度/相位，使输出的位移波形失真（std 会被抬高近一倍）。

8 个随机文件（seed=0）的成对对比结果（12 通道中位数）：

| 方法 | 高频相位噪声 µm（>10 Hz，越低越好） | 心率带峰值 SNR dB（越高越好） | 相对 select 降噪 | 相对 select SNR |
|---|---:|---:|---:|---:|
| `select` 每 TX 选 1 个 chirp | 2.14 | 31.30 | — | — |
| `coherent` 组内复数平均 | 1.29 | 33.16 | **+2.96 dB** | **+1.61 dB** |
| `phase` 逐 chirp 相位解缠后平均 | 1.29 | 33.16 | **+2.96 dB** | **+1.59 dB** |
| `all24` 不分组直接 24 个平均（错误示例） | 1.74 | 33.37 | +2.46 dB | +1.40 dB（波形失真，std≈2×） |

完整结果：`outputs/chirp_study/`（`chirp_study.png`、`chirp_study_channels.csv`、`chirp_study_summary.json`）。

> 说明：8 个 chirp 平均理论上最多可降噪约 9 dB，实测约 3 dB，说明 >10 Hz 那一部分里
> 相当多是 8 个 chirp 共有的真实微动/抖动（不能靠平均消掉），而不是纯独立白噪声。
> 但 3 dB 的噪声下降和约 1.6 dB 的心率带 SNR 提升是稳定、每个文件都同方向的。

---

## 1. 目录结构

```
rebuild/
├── config.py        # 雷达/采集参数（6250 帧、24 chirp、4 RX、77GHz、斜率、fs 等）
├── io_bin.py        # 读 .bin：校验大小、分块解码 IIQQ 复数、检测开头零填充
├── core.py          # 基本处理：range FFT、选目标 bin、chirp 合成、相位→位移、PSD、指标
├── demo.py          # 单文件 Demo：随机抽一个 bin → 出图/CSV/JSON
├── chirp_study.py   # 多文件对比 chirp 策略（select / coherent / phase / all24）
├── README.md
└── outputs/         # 运行结果（图、CSV、JSON，可重新生成）
```

## 2. 运行方式（在项目根目录 `C:\Users\Phantasma\Desktop\RADAR` 下）

```bash
# 单文件基础 Demo：随机抽一个 bin
.venv/Scripts/python.exe rebuild/demo.py

# 指定随机种子（复现某次抽样）；或直接指定文件
.venv/Scripts/python.exe rebuild/demo.py --seed 0
.venv/Scripts/python.exe rebuild/demo.py --file adc_data_Raw_11_12.bin

# 切换 chirp 合成方式 / 手动指定距离门 / 只处理前 N 帧
.venv/Scripts/python.exe rebuild/demo.py --method coherent
.venv/Scripts/python.exe rebuild/demo.py --bin 15 --frames 3000

# chirp 策略对比（随机抽 8 个文件，约 75 s）
.venv/Scripts/python.exe rebuild/chirp_study.py --n 8 --seed 0
```

## 3. 基本处理流程（`demo.py` 做的事）

1. **校验文件**：期望 614,400,000 B = 6250 帧 × 24 chirp × 4 RX × 256 点 × 8 int16 × 2 B。
2. **自动丢弃开头零填充帧**：见下面“数据里的坑 ①”。
3. **Range FFT**：每个 chirp 加 Hann 窗，256 点 FFT，取正距离半边 bin 0..127（ΔR ≈ 7.32 cm/bin）。
   > 分辨率核对（已按 mmWave Studio 配置截图核对，2026-12-20）：Profile 0 为 77 GHz 起始、
   > Slope 80 MHz/µs、ADC Start 6 µs、ADC Samples 256、Sample Rate 10 Msps、Ramp End 50 µs。
   > **界面显示的 Bandwidth=4000 MHz 是整段 ramp（80×50），不是被采到的带宽**：
   > ADC 只在 6–31.6 µs 采样 256 点，实际采样带宽 `B = 80 MHz/µs × 25.6 µs = 2.048 GHz`，
   > 所以 `ΔR = c/(2B) = 7.32 cm`；它同时也是 256 点 FFT 的 bin 间距（旧流程 1024 点补零后的
   > 1.83 cm 只是插值网格，不是分辨率）。
   > 截图同时确认了 Chirp 配置为 3 个 chirp（TX0/TX1/TX2）× No of Chirp Loops 8 = 24 chirp/帧、
   > Frame Periodicity 4 ms、6250 帧，与按 `chirp % 3` 分组及文件大小一致。
   > 若想真正提高距离分辨率，下次采集需让 ADC 采到更长的 ramp（例如 512 点 @10 Msps 且
   > Ramp End ≥57.2 µs、Slope 76–78 MHz/µs，约 3.8 cm；IWR1843 的 4 GHz 带宽上限对应最好 3.75 cm）。
4. **选目标距离门**：前 600 帧平均距离像中，跳过 bin 0（DC/泄漏），取功率最大的 bin；也可 `--bin` 手动指定。
5. **chirp 合成**：按 `c % 3` 分成 3 个 TX 组，每组 8 个 chirp：
   - `phase`（默认）：把 8 个 chirp 拼成 2 kHz 慢时间序列逐 chirp 解缠 → 转位移 → 按帧平均；
   - `coherent`：每帧 8 个 chirp 先复数平均再取相位；
   - `select`：每帧只取第 1 个有效 chirp。
6. **相位 → 位移**：`Δd = Δφ · λ / (4π)`，λ = 3.896 mm；缺失点插值后去线性趋势。
7. **输出**（`rebuild/outputs/<文件名>/`）：
   - `range_profile.png`：平均距离像（dB），标出目标 bin；
   - `displacement_psd.png`：3 个 TX（RX0）的整段位移波形 + 0–10 Hz PSD（高亮 0.7–2 Hz）；
   - `displacement.csv`：时间 + 12 个通道（tx0_rx0 … tx2_rx3）的位移（µm）；
   - `result.json`：全部指标、通道相关性、处理诊断。

位移结果**已去掉线性趋势**，单位 µm；CSV 里时间从原文件第 0 帧算起（单位 s）。

## 4. 数据里已经确认的几件事（重要）

### ① 约 85% 的文件开头有 0–120 帧“整段 0”
- 现象：文件开头若干帧里，有些 chirp/采样位置的 8 个 int16 全是 0（整块 273 或 637 个采样位置，
  不是按 chirp 边界对齐，像 DCA1000 起采时丢包后被补零）。
- 处理：`io_bin.detect_warmup()` 自动找到最后一个含零的帧并丢弃它及其之前的所有帧。
  实测 8 个随机文件丢掉 0–122 帧（0–0.5 s），**之后的数据完全正常**（有效 chirp 比例 1.0000）。
- 这等价于损失不到 0.5 s 数据，对 25 s 的测量无影响；但**如果不处理，开头几十帧会把相位解缠/平均带坏**。

### ② chirp → TX 的映射：`chirp % 3`
- 3TX 交替发射，`chirp = 0,1,2, 3,4,5, ...` 依次对应 TX0、TX1、TX2；
  每帧每个 TX 有 8 个 chirp（相对时间间隔 1/2000 s，即 2 kHz）。
- 证据：24 个 chirp 的幅度以 3 为周期；同一 `% 3` 组的 chirp 慢时间复相关系数 ≈ 1，
  相位差 ≈ 0；不同组之间有静态相位差（0.6–2 rad 不等）。
- 注意：少数文件（如 `c` 组）幅度均匀、24 个 chirp 相位几乎相同，更像只开了 1 个 TX；
  另一些文件目标接近天线法线时 TX 间相位差也会很小。**无论哪种，按 `% 3` 分组都不会错**：
  组内平均后再处理即可，不需要专门判断。

### ③ 不同文件的测量距离/摆位差别很大
- 962 个文件第一帧的最强距离门：88 cm（222 个）、117 cm（138 个）、110 cm（125 个）、
  7 cm（111 个）、44 cm（90 个）……一直到 350 cm 都有。
- 因此 Demo 不会写死距离门，而是每个文件自动取最强 bin。
- 提醒：**最强反射不一定是手腕/动脉**（可能是身体或桌面/支架）。
  后续应加入“在心率带里能量最明显的距离门”或距离-角度波束来选门。

### ④ 近距文件（bin 1 ≈ 7 cm）与远距文件的信号性质差别大
- 部分文件（如 `sxj`、`hzh` 等）在 bin 1 处 std 只有 ~1 µm、>10 Hz 能量占 86%（基本是相位噪声），
  没有明显的脉搏成分；说明那批近距摆位/目标可能没对准或不在该 bin。
- 这也是为什么 Demo 要随机抽文件跑、先看距离像和 PSD，而不是只挑好看的。

## 5. 还没做、下一步建议

当前 Demo 刻意保持“最基本”：
- 没做 DC 圆拟合 / I-Q 不平衡校正（目前只做了相位解缠 + 去线性趋势）；
- 没做距离-角度 MIMO 波束，只是单个 range bin；
- 没有把 12 个通道融合成一个波形，也没定义最终质量分；
- 没有同步 PPG/压电参考，所以“心率带 SNR”只是相对指标，不是真正的脉搏波保真度。

下一步建议顺序：
1. 用本 Demo 随机跑 20–30 个文件，看 `range_profile.png` 与 `displacement_psd.png`，确认哪些摆位/距离门真能看到心搏；
2. 在目标距离门附近做距离-角度波束 + 多通道相干合成，稳定对准手腕；
3. 加 DC/I-Q 椭圆校正，扩展显示带宽到 0.7–10 Hz 保留重搏波等形态；
4. 再谈质量评估模型和血压建模。
