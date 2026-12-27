# RadarVitalExtractor

基于 TI-IWR1843 毫米波雷达的**生命体征（脉搏波）信号处理项目**。

> **主代码在 `rebuild/`**：双流程批处理工具 `RadarBatchTool`（GUI + CLI 共用一套代码）。
> 依赖关系与每个文件的作用见 [`docs/文件路径说明.md`](docs/文件路径说明.md)；
> 代码内部的流程与依赖见 [`rebuild/README.md`](rebuild/README.md) 顶部。
> 旧版 12 通道单文件工具（`src/radar_project/` 的旧算法 + 旧 GUI）已归档，
> 其使用说明移到 [`docs/旧版单文件工具说明.md`](docs/旧版单文件工具说明.md)。

**当前版本：v0.4.0** · [更新记录](#更新记录)

---

## 主工具：双流程批处理（rebuild/）

| 作用 | 文件 |
|---|---|
| GUI / CLI、多文件夹扫描、并行调度、进度与取消、汇总 CSV、CSV 批量滤波 | `rebuild/two_pipeline_gui.py` |
| 单文件处理核心：选门位移提取、流程 1、流程 2、Judge、写 CSV/SVG、自检 | `rebuild/pipeline_core.py` |
| 通道质量评分（随机森林，含模型路径定位） | `rebuild/judge.py` |
| 神经网络模板权重（288 文件重训版 MLP） | `models/mlp_model.joblib` |
| 评分模型与阈值 | `models/rf_model.pkl`、`models/threshold.pkl` |
| 打包配置 / 打包脚本 | `packaging/radar_batch_gui.spec`、`scripts/build_batch_exe.py` |
| 已打包好的 exe 与说明 | `dist/RadarBatchTool/RadarBatchTool.exe`、`dist/RadarBatchTool/使用说明.txt` |

### 快速开始

```bash
# 直接用 exe（推荐给使用者；必须与 _internal/、使用说明.txt 放在同一目录）
dist\RadarBatchTool\RadarBatchTool.exe

# 源码启动 GUI（在仓库根目录）
.venv\Scripts\python.exe rebuild\two_pipeline_gui.py

# 命令行批处理：<输入文件夹...> <输出文件夹>，最后一个目录是输出目录
.venv\Scripts\python.exe rebuild\two_pipeline_gui.py --cli G:\data_summer\腕部 D:\out --workers 2

# CSV 批量带通滤波（递归扫描，镜像输出到各目录的 filtered_csv/）
.venv\Scripts\python.exe rebuild\two_pipeline_gui.py --filter-csv D:\out --lo 0.4 --hi 20

# 自检（合成 1 Hz 波形，检查模型/评分/CSV 读写/SVG）
.venv\Scripts\python.exe rebuild\pipeline_core.py --selftest
```

兼容旧入口（现均转调新管线，不再执行旧算法）：

```bash
python scripts/gui.py                                   # 启动新双流程 GUI
python scripts/run.py <bin文件> [输出目录] [低Hz] [高Hz]   # 单文件，输出新结构
python scripts/Batch_process.py <数据文件夹> [输出目录] [--workers N] [--no-template] [--no-nn]
python scripts/main.py <bin文件> [输出目录]               # 转调 scripts/run.py
python scripts/build_exe.py [--onefile] [--clean] [--console]   # 转调 scripts/build_batch_exe.py
```

### 方法流程

**共用位移提取**（`pipeline_core.get_displacement`）

1. 读取 `.bin`（IIQQ 排布，开头整段 0 填充自动丢弃）；
2. 在 25 cm ± 3 个距离门内，按 12 通道 **SNR8 最大**选出目标距离门；
3. 取该距离门 12 通道复数慢时间信号 → 0.7–2.5 Hz 带通 → 协方差特征分解，取最大特征向量做 **PCA/MIMO 合并**为 1 路复数信号；
4. 双初值几何圆拟合（Kasa/Pratt 初值 + LM）求静态圆心并去直流 → `angle → unwrap → ×λ/4π` 得 µm 级位移；
5. 计算 `snr8_db`、`periodicity`、`peak_hz` 并写入汇总。

**流程 1「未拟合」**（不拟合波形模板，对应旧流程 B）

- 位移做 0.4–20 Hz 零相位带通 → `rebuild/judge.py` 随机森林打分 → 写出
  `未拟合/{stem}_prob_{xx}.csv` 与同名 `.svg`（黑色单线）。

**流程 2「神经网络拟合」**

- 带通（默认 0.4–20 Hz）与 0.6–4 Hz 检主峰 → 每个主峰取 201 点窗口（峰前 88 / 峰后 112）归一化；
- MLP 逐搏预测模板（`models/mlp_model.joblib`）→ 模板零均值/单位峰峰值 → 乘以该搏原始窗口峰峰值；
- 按每搏**实际峰位**摆回整段 25 s：相邻搏重叠处升余弦交叉淡化（不拉伸波宽/波谷），空窗从上一搏尾值按舒张期衰减常数 `tau` 指数衰减到基线 `c`，首尾补到基线；
- 对整段合成波形打分并写出 `整段合成/{stem}_nn_prob_{xx}.csv/.svg`（灰=原始宽带，黑=最终合成）、
  逐搏 `逐搏_csv/`、`逐搏_svg/` 与 `index.csv`。

### 输出结构

```
<输出目录>/
├── summary.csv                         全局汇总（路径列相对输出根目录，带 {stem}/ 前缀）
└── <stem>/                             每个 .bin 一个文件夹
    ├── summary.csv                     该文件指标（路径列相对本文件夹）
    ├── 未拟合/
    │   └── <stem>_prob_<xx>.csv / .svg
    └── 神经网络拟合/
        ├── index.csv                   逐搏索引（peak_time_s, amp_um, beat_csv, beat_svg）
        ├── 逐搏_csv/<stem>_beat_001.csv …
        ├── 逐搏_svg/<stem>_beat_001.svg …
        └── 整段合成/<stem>_nn_prob_<xx>.csv / .svg
```

重跑同一文件会先清空对应流程子目录；单个文件失败只记 `status=error` 不中断整批；CLI 有失败时退出码为 1。

### 安装依赖

```bash
pip install -r requirements.txt          # numpy scipy matplotlib scikit-learn joblib 等
pip install -e .                         # 可选：给旧包 radar_project 用；新工具直接跑不需要
```

- 新工具运行时自动把 `rebuild/` 加入 `sys.path`，**不需要 `pip install -e .`**，也不依赖旧 `src/radar_project` 包（评分实现已在 `rebuild/judge.py`）。
- GUI 需要 Python 自带的 tkinter；模型文件已在 `models/` 中随仓库跟踪。

### 打包 exe

```bash
python scripts/build_batch_exe.py                 # 目录版 -> dist/RadarBatchTool/RadarBatchTool.exe
python scripts/build_batch_exe.py --onefile       # 单文件版 -> dist/RadarBatchTool.exe
python scripts/build_batch_exe.py --clean --console
```

产物依赖同目录的 `_internal/`（含 `nn_model/mlp_model.joblib`、`models/rf_model.pkl` 等），分发时整个 `dist/RadarBatchTool/` 一起拷走。

---

## 项目结构

```
RADAR/
├── rebuild/                     # ★ 主代码（最新双流程实现，以这里为准）
│   ├── two_pipeline_gui.py      # ★ GUI/CLI 入口
│   ├── pipeline_core.py         # ★ 核心：位移提取、流程 1/2、汇总输出、自检
│   ├── judge.py                 # ★ 通道质量评分 + 模型路径（从旧包迁入）
│   ├── config.py / io_bin.py / core.py / bin_selection_study.py / floor_subtract_study.py
│   ├── circle_fit_study.py / circle_template_fit.py
│   ├── mimo_dbf_study.py / dynamic_center_demod_study.py / prior_nn_template_study.py
│   ├── template_nn_100.py（及训练/评估脚本 template_nn_100_prep.py 等）
│   ├── 其余 *_study.py / *_plot.py  # 历史实验脚本，不参与主工具运行
│   ├── outputs/                 # 实验与测试输出（不入库）
│   └── README.md                # 方法、依赖与用法说明
├── models/                      # 模型（主工具与旧包共用）
│   ├── mlp_model.joblib         # 流程 2 神经网络模板（288 文件重训版）
│   ├── rf_model.pkl             # Judge 随机森林
│   └── threshold.pkl            # Judge 阈值
├── packaging/
│   └── radar_batch_gui.spec     # ★ 主工具 PyInstaller 配置（radar_gui.spec 为旧版归档）
├── scripts/
│   ├── build_batch_exe.py       # ★ 打包主工具
│   ├── gui.py / run.py / main.py / Batch_process.py / build_exe.py  # 兼容入口，转调 rebuild 新管线
│   └── （其余为旧版辅助脚本：IQ/rename/TEST/Delete/run_pipeline_grid/_bootstrap）
├── src/radar_project/           # 旧版 12 通道单文件实现（归档保留；Judge.py 为兼容转发）
├── docs/                        # 文档（文件路径说明、旧版说明、论文与综述）
├── 日志/                        # ElegantBook 实验日志（LaTeX）
├── RADAR_Obsidian/              # Obsidian 笔记库（本地）
├── dist/                        # 打包产物（不入库）：RadarBatchTool/ 为最新
├── data/、output_*/、SVG_2/     # 旧测试数据与旧输出（不入库）
├── requirements.txt / pyproject.toml
└── README.md
```

---

## 雷达信号测量参数

> 考虑到本雷达信号处理目前仅适用于我的雷达参数，以后将会考虑对所有参数雷达信号进行处理

- 3TX4RX，共计 12 个通道
- adc_samples: 256
- num_chirps: 24（3 TX × 8 chirp，即每帧 8 个 chirp loop）
- frequency_slope: 80e12
- sample_rate: 1e7
- fc: 77e9
- frame_rate: 250
- ADC 模式: Complex（复数）
- LVDS lane: lane1 + lane2（两条 lane 承载 4 个 RX）

### 原始 bin 数据格式（重要）

DCA1000 采集的 int16 数据，**每个采样点占 8 个 int16**：

```
[ I0 I1 Q0 Q1 I2 I3 Q2 Q3 ]
  └─ lane1 ──┘ └─ lane2 ──┘
```

- 两条 lane 各承载 **2 个 RX** 的复数数据
- **每 lane 内先 2 个实部、再 2 个虚部**（即 IIQQ，不是 IQIQ）
- 正确配对：`RX0=I0+jQ0`、`RX1=I1+jQ1`、`RX2=I2+jQ2`、`RX3=I3+jQ3`
- 内存推进顺序：同一采样点内跨 4 个 RX 连续 8 个 int16，然后才进入下一个采样点

因此 `reshape` 必须写成 `(F*C*S, num_rx)` 而不是 `(F, C, num_rx, S)`——
后者会把**相邻采样点的同一位**凑成一个采样点，导致 RX1/RX2/RX3 样本整体错位
（RX0 因偏移为 0 凑巧正确，所以这个 bug 很难被发现）。

> 排布方案在代码里是可配置的（`read_bin_complex2x_4lane(..., layout="IIQQ")`），默认 `IIQQ`。
> 参考：TI `readDCA1000.m` 的复数配对公式 `adcData(i) + j*adcData(i+2)`，
> 以及 SWRA581B 中 "complex data ... beginning with the real part" 的说明。

---

## 当前已实现功能

- ✅ 原始 ADC/IQ 读取与解码（IIQQ，自动丢弃开头 0 填充）
- ✅ 距离门选择（25 cm ± 3 候选内按 SNR8 选优）、PCA/MIMO 通道合并
- ✅ 静态圆去直流（双初值几何圆拟合）、相位解缠与微位移
- ✅ 流程 1：带通位移 + 随机森林评分
- ✅ 流程 2：神经网络逐搏模板拟合、按实际峰位整段合成、逐搏 CSV/SVG 导出
- ✅ 双流程批处理 GUI/CLI、多进程并行、取消、汇总 summary.csv
- ✅ CSV 批量带通滤波（递归扫描 + 目录镜像）
- ✅ Windows exe 打包（spec 处理 scipy/sklearn 扩展与 conda 运行库）
- 📦 旧版 12 通道单文件工具（`src/radar_project/`）保留作归档参考

---

## 更新记录

### v0.4.0（2026-12-27）

- **以 `rebuild/` 为主代码重整**：最新双流程批处理工具链入库（`two_pipeline_gui.py`、`pipeline_core.py`、全部依赖与训练/实验脚本），模型 `models/mlp_model.joblib` 入库。
- 评分模块 **`Judge` 迁入 `rebuild/judge.py`**，模型路径支持源码/打包两种方式；`src/radar_project/Judge.py` 改为兼容转发，主工具不再依赖旧 `src/` 包。
- 旧入口脚本 **`scripts/gui.py`、`run.py`、`main.py`、`Batch_process.py`、`build_exe.py` 全部转调 rebuild 新管线/新打包**，避免新旧两套流程分叉。
- 新增 [`docs/文件路径说明.md`](docs/文件路径说明.md)；旧版 12 通道工具说明移至 [`docs/旧版单文件工具说明.md`](docs/旧版单文件工具说明.md)。
- 输出改为每个 `.bin` 一个文件夹（`未拟合/`、`神经网络拟合/` 及 per-file `summary.csv`）；重跑清理旧子目录；CSV 批量滤波改为递归镜像输出。

### v0.3.0

- 旧版单文件 GUI：多进程并行批处理 + 断点续处理；修复打包 exe 启动问题（conda DLL、Tcl 版本、`sys` 遮蔽）；新增启动日志开关。

### v0.2.0

- 修正 IIQQ 解码错位；`bandpass_filter` 支持任意维度；去掉硬编码输出路径；Judge 改用资源路径解析；修复 GBK 控制台 emoji 报错。
- 新增旧版图形界面（12 通道竖排/缩放）、多进程批处理、PyInstaller 打包。

### v0.1.0

- 首个版本：数据读取与解码、RANSAC 直流消除、Range FFT、微位移计算、带通滤波、通道质量判断。

---

## 为什么做这个项目

第一次写 GitHub 开源项目，参加了大创项目后，考虑到我总是把自己的信号预处理问题弄得一团乱，所以打算上传到 GitHub 上便于管理。

考虑到本科生可能并未学习雷达信号处理知识（我也没有），难以弄到相关有效的开源处理文件（谁能想到 bin 文件居然是 IIQQ 这样排列的！），所以我打算把自己的项目处理代码上传。

目前这个项目处于能跑就行的状态，后面会慢慢完善，做完一个完整的数据处理流程。

后续会加上一些更高级的信号处理功能，后续更加模块化一点，慢慢来。

<span style="color:#39C5BB;">待って わかってよ 何でもないから</span>
<span style="color:#39C5BB;">僕の歌を笑わないで</span>
