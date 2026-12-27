# RadarVitalExtractor

基于 TI-IWR1843 毫米波雷达的**生命体征（脉搏波）信号处理项目**。

> **当前项目结构（v0.5.1）**：主流程代码统一放在 `src/`（15 个模块，入口 `src/two_pipeline_gui.py`）；
> 历史实验/训练脚本在 `experiments/`；模型在 `models/`；运行输出在 `outputs/`。
> 原 `rebuild/` 阶段目录、旧版 12 通道实现（原 `src/radar_project/`）与旧入口脚本（原 `scripts/`）均已删除。
> - 每个文件的作用与依赖：[`docs/文件路径说明.md`](docs/文件路径说明.md)
> - 历史实验与脚本索引：[`experiments/README.md`](experiments/README.md)
> - 方法探索过程与数据结论：[`docs/研究记录.md`](docs/研究记录.md)

**当前版本：v0.5.1** · [更新记录](#更新记录)

---

## 主工具：双流程批处理

| 作用 | 文件 |
|---|---|
| GUI / CLI、多文件夹扫描、并行调度、进度与取消、汇总 CSV、CSV 批量滤波 | `src/two_pipeline_gui.py` |
| 单文件处理核心：选门位移提取、流程 1、流程 2、Judge、写 CSV/SVG、自检 | `src/pipeline_core.py` |
| 通道质量评分（随机森林，含模型路径定位） | `src/judge.py` |
| 神经网络模板权重（288 文件重训版 MLP） | `models/mlp_model.joblib` |
| 评分模型与阈值 | `models/rf_model.pkl`、`models/threshold.pkl` |
| 打包配置 / 打包脚本（当前未重新打包） | `packaging/radar_batch_gui.spec`、`packaging/build_exe.py` |
| 上一版已打包 exe（未按新目录重编） | `dist/RadarBatchTool/RadarBatchTool.exe`、`dist/RadarBatchTool/使用说明.txt` |

### 快速开始

```bash
# 源码启动 GUI（在仓库根目录）
.venv\Scripts\python.exe src\two_pipeline_gui.py

# 命令行批处理：<输入文件夹...> <输出文件夹>，最后一个目录是输出目录
.venv\Scripts\python.exe src\two_pipeline_gui.py --cli G:\data_summer\腕部 D:\out --workers 2

# 仅跑流程 1 或仅跑流程 2
.venv\Scripts\python.exe src\two_pipeline_gui.py --cli G:\data_summer\腕部 D:\out --no-nn
.venv\Scripts\python.exe src\two_pipeline_gui.py --cli G:\data_summer\腕部 D:\out --no-template

# CSV 批量带通滤波（递归扫描，镜像输出到各目录的 filtered_csv/）
.venv\Scripts\python.exe src\two_pipeline_gui.py --filter-csv D:\out --lo 0.4 --hi 20

# 自检（合成 1 Hz 波形，检查模型/评分/CSV 读写/SVG）
.venv\Scripts\python.exe src\pipeline_core.py --selftest
```

> `dist\RadarBatchTool\RadarBatchTool.exe` 仍可单独运行，但它是 v0.4.0 目录结构下打包的旧产物；
> 本次重构后按要求**未重新打包**。需要新 exe 时在仓库根目录运行 `python packaging/build_exe.py`。

### 方法流程

**共用位移提取**（`pipeline_core.get_displacement`）

1. 读取 `.bin`（IIQQ 排布，开头整段 0 填充自动丢弃）；
2. 在 25 cm ± 3 个距离门内，按 12 通道 **SNR8 最大**选出目标距离门；
3. 取该距离门 12 通道复数慢时间信号 → 0.7–2.5 Hz 带通 → 协方差特征分解，取最大特征向量做 **PCA/MIMO 合并**为 1 路复数信号；
4. 双初值几何圆拟合（Kasa/Pratt 初值 + LM）求静态圆心并去直流 → `angle → unwrap → ×λ/4π` 得 µm 级位移；
5. 计算 `snr8_db`、`periodicity`、`peak_hz` 并写入汇总。

**流程 1「未拟合」**

- 位移做 0.4–20 Hz 零相位带通 → `judge.py` 随机森林打分 → 写出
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
pip install -r requirements.txt    # numpy scipy matplotlib scikit-learn joblib
```

- 主流程按 `src/` 下扁平模块组织，运行时自动把 `src/` 加入 `sys.path`，**不需要 `pip install -e .`**；
- GUI 需要 Python 自带的 tkinter；模型文件随仓库跟踪在根目录 `models/`。

### 打包 exe（本次未执行）

```bash
python packaging/build_exe.py                 # 目录版 -> dist/RadarBatchTool/RadarBatchTool.exe
python packaging/build_exe.py --onefile       # 单文件版 -> dist/RadarBatchTool.exe
python packaging/build_exe.py --clean --console
```

产物依赖同目录的 `_internal/`（含 `nn_model/mlp_model.joblib`、`models/rf_model.pkl` 等），分发时整个
`dist/RadarBatchTool/` 一起拷走。spec 与构建脚本的路径已按新目录更新，等需要时再打包即可。

---

## 项目结构

```
RADAR/
├── src/                         # ★ 主流程代码（15 个扁平模块）
│   ├── two_pipeline_gui.py      # ★ GUI / CLI 入口
│   ├── pipeline_core.py         # ★ 核心：位移提取、流程 1/2、汇总输出、自检
│   ├── judge.py                 # ★ 通道质量评分 + 模型路径解析
│   ├── config.py                # 雷达/采集参数、DATA_DIR
│   ├── io_bin.py                # .bin 读取、IIQQ 解码、开头零填充检测
│   ├── core.py                  # 基础处理：range FFT、chirp 合成、相位→位移、指标
│   ├── bin_selection_study.py   # 候选窗选门 + SNR8 指标
│   ├── floor_subtract_study.py  # 底噪估计/扣除
│   ├── iq_constellation.py      # IQ 星座图工具
│   ├── circle_fit_study.py      # 圆拟合五法 + 几何 LM
│   ├── circle_template_fit.py   # 模板先验圆拟合 / load_file_selected
│   ├── mimo_dbf_study.py        # MIMO 相干合并（PCA）/ 带通
│   ├── dynamic_center_demod_study.py  # 静态圆去直流 + 相位解缠 + 指标
│   ├── prior_nn_template_study.py     # 神经网络模板先验探索
│   └── template_nn_100.py       # 3 高斯模板拟合 + MLP 训练/评估（主流程取窗口常量）
├── experiments/                 # 历史实验与模型训练辅助脚本（见 experiments/README.md）
├── models/                      # mlp_model.joblib / rf_model.pkl / threshold.pkl
├── packaging/
│   ├── radar_batch_gui.spec     # PyInstaller 配置
│   └── build_exe.py             # 打包脚本（当前未运行）
├── docs/                        # 文件路径说明、研究记录、综述、论文 PDF
├── outputs/                     # 运行输出（不入库）
├── 日志/                        # ElegantBook 实验日志（LaTeX）
├── RADAR_Obsidian/              # Obsidian 笔记库
├── dist/                        # 旧打包产物（不入库）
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
- ✅ 训练/实验脚本与模型权重入库（`experiments/`、`models/`）

---

## 更新记录

### v0.5.1（2026-12-28）

- **主代码目录定为 `src/`**：15 个主流程与依赖模块由仓库根目录移入 `src/`（入口 `src/two_pipeline_gui.py`、核心 `src/pipeline_core.py`、`src/judge.py` 等），根目录不再散放 `.py` 文件。
- 路径适配：`pipeline_core.py` / `judge.py` / `two_pipeline_gui.py` 的 `_ROOT` 改为 `src/` 的上级（仓库根），模型/输出仍定位到根目录 `models/`、`outputs/`；`bin_selection_study.py`、`iq_constellation.py` 默认输出目录同步改为根目录 `outputs/`。
- `experiments/` 全部 38 个脚本的引导代码增加 `src/` 到 `sys.path`；打包 spec 入口改为 `src/two_pipeline_gui.py`、`pathex=src/`；`pyproject.toml` 增加 `package-dir = {"" = "src"}`。
- 文档全部按 `src/` 更新；**仍未重新打包 exe**。

### v0.5.0（2026-12-28）

- **取消 `rebuild/` 目录**：15 个主流程与依赖模块提升到仓库根目录，38 个历史实验/训练辅助脚本移入 `experiments/`（统一加根路径引导），运行输出统一到根目录 `outputs/`。
- **删除旧逻辑**：移除 `src/radar_project/` 旧 12 通道实现、旧 `scripts/` 入口与旧打包配置 `radar_gui.spec`、旧版单文件工具说明文档。
- 路径与配置同步：`_ROOT` / `find_nn_model` / `judge` 模型定位改为根目录 `models/` 与 `outputs/`；spec、`packaging/build_exe.py`、`pyproject.toml`、`requirements.txt`、`.gitignore` 全部按新布局更新。
- 文档更新：重写 `README.md` 与 `docs/文件路径说明.md`，新增 `experiments/README.md`，原 `rebuild/README.md` 整理为 `docs/研究记录.md`。
- **本次未重新打包 exe**；`dist/RadarBatchTool` 仍为上一版产物。

### v0.4.0（2026-12-27）

- 最新双流程批处理工具链入库（`two_pipeline_gui.py`、`pipeline_core.py`、全部依赖与训练/实验脚本），模型 `models/mlp_model.joblib` 入库。
- 评分模块 `Judge` 迁入主代码并自带模型路径；输出改为每个 `.bin` 一个文件夹；重跑清理旧子目录；CSV 批量滤波递归镜像输出。

### v0.3.0 及更早

旧版单文件 GUI/CLI（12 通道竖排显示、RANSAC 直流消除、Range FFT、带通滤波、通道质量判断、PyInstaller 打包）已从当前代码中移除，历史版本可在 git 提交记录中查看。

---

## 为什么做这个项目

第一次写 GitHub 开源项目，参加了大创项目后，考虑到我总是把自己的信号预处理问题弄得一团乱，所以打算上传到 GitHub 上便于管理。

考虑到本科生可能并未学习雷达信号处理知识（我也没有），难以弄到相关有效的开源处理文件（谁能想到 bin 文件居然是 IIQQ 这样排列的！），所以我打算把自己的项目处理代码上传。

目前这个项目处于能跑就行的状态，后面会慢慢完善，做完一个完整的数据处理流程。

后续会加上一些更高级的信号处理功能，后续更加模块化一点，慢慢来。

<span style="color:#39C5BB;">待って わかってよ 何でもないから</span>
<span style="color:#39C5BB;">僕の歌を笑わないで</span>
