# RadarVitalExtractor

基于 TI-IWR1843 毫米波雷达（77 GHz、3TX4RX、250 Hz 帧率）的**腕部脉搏波信号处理项目**：从 DCA1000 采集的原始 `.bin` 中提取 µm 级皮肤位移，再用两条互补的流程输出可直接用于论文的波形与评分。

**当前版本：v0.5.1** · 主代码在 `src/`，模型在 `models/`，历史实验在 `experiments/`，运行输出在 `outputs/`。

---

## 一、数据处理流程

每个 `.bin` 文件（25 s、6250 帧）都按下面的顺序处理。**位移提取是两条流程共用的前置步骤**，之后分成「流程 1 未拟合」与「流程 2 神经网络拟合」两条支路，各自独立打分与导出。

```
.bin (IIQQ, 614.4 MB)
  │  解码 + 丢弃开头零填充
  ▼
12 通道 × 6250 帧 复数慢时间信号
  │  选距离门：25 cm ± 3 bin 内按 SNR8 选优
  ▼
目标距离门的 12 通道复数信号 z(t)
  │  0.7–2.5 Hz 复带通 → 协方差特征分解 → 最大特征向量 w（PCA/MIMO 合并）
  │  y(t) = z(t)·w*
  ▼
单路复数信号 y(t)
  │  静态圆拟合求圆心 c0 → 相位解缠 → ×λ/4π
  ▼
位移 disp(t)（µm，6250 点）
  ├── 流程 1 未拟合：0.4–20 Hz 带通 → Judge 随机森林评分 → 未拟合/
  └── 流程 2 神经网络：检峰 → 逐搏 MLP 模板 → 按峰位整段拼接 → Judge 评分 → 神经网络拟合/
```

### 1. 读取与解码（`src/io_bin.py`）

- DCA1000 原始数据为 int16，每个复采样点占 8 个 int16，按 **IIQQ** 排布：
  `[I0 I1 Q0 Q1 I2 I3 Q2 Q3]`，两条 lane 各承载 2 个 RX。正确配对为 `RXk = Ik + jQk`，内存按
  `(帧×chirp×采样点, 4 RX)` 连续推进（写成 `(F, C, RX, S)` 会让 RX1–3 整体错位）。
- 帧率 250 Hz、每帧 24 chirp（3 TX × 8 loop，2 kHz，三组交错）、每 chirp 256 采样点。
- 文件开头常有一段全 0 填充（实测约 0–122 帧），自动检测并截掉，只保留有效帧。

### 2. 选距离门（`src/circle_template_fit.py::load_file_selected`）

- 按 77 GHz 距离分辨率，候选窗取 **25 cm ± 3 个距离门**（默认中心 `CENTER_CM=25`，半宽 `HALF_WIDTH=3`）。
- 候选窗对每个门先试算位移与指标（`floor_subtract_study.segment_bin_metrics`），再按 **SNR8（`rho8`）最大**选门，而不是取功率最大的门——最强反射往往来自其他静态物体，不一定是手腕。
  SNR8 的口径：对信号做 Welch PSD（2048 点），取 0.8–2.0 Hz 脉搏带平均功率扣除噪底（30–100 Hz 的 PSD 中位数）后与噪底之比，换算为 dB。
- 输出该距离门 12 个通道的复数慢时间序列 `z(t)`（`6250 × 12`），非有限值按通道线性插值补齐。

### 3. 通道合并（`src/mimo_dbf_study.py`）

- 12 通道各自去均值后做 **0.7–2.5 Hz 复数带通**（`cbandpass`），只保留脉搏频带，抑制呼吸与静态杂波。
- 对带通后的 `dP` 求协方差矩阵并特征分解（`cov_eig`），取最大特征值对应的特征向量 `w`。
- 合并：`y(t) = z(t) · conj(w)`，得到单路复数信号。这一步相当于按脉搏信噪比自适应加权的 MIMO/PCA 合并，比单通道或等权平均更稳。

### 4. 静态圆去直流与位移（`src/dynamic_center_demod_study.py`）

- 在复平面上，静态反射使 `y(t)` 围绕一个固定圆心 `c0` 画弧；直接用 `angle(y)` 会混入静态偏置且易在 ±π 处跳变。
- `fit_circle_dual` 用**双初值几何圆拟合**：先以 Kasa 与 Pratt 两种代数圆拟合各得一个初值，再用几何 Levenberg–Marquardt 最小化径向残差，取残差更小者作为 `c0`（同时给出半径 `R0` 与残差百分比 `resid_pct`）。
- `disp_from_center` 计算 `angle(y − c0) → np.unwrap → × λ/(4π)`，`λ = c/fc ≈ 3.896 mm`，即每弧度约 310 µm 位移。结果即 `disp(t)`（µm），写入后续所有流程。
- 同步计算基础指标：`snr8_db`（同上 SNR8 口径）、`periodicity`（0.7–2.0 Hz 带通后自相关周期峰）、`peak_hz`（0.7–2.0 Hz 内 PSD 峰值频率）。

### 5. 流程 1「未拟合」（`src/pipeline_core.py`）

不引入任何模板先验，只对位移做常规处理，作为基准与对照：

1. 对 `disp(t)` 做 **0.4–20 Hz 零相位带通**（`template_nn_100.bandpass`，默认 `BAND_NO_TEMPLATE`）；
2. 用 `src/judge.py` 的随机森林模型对波形打分，得到质量概率 `prob` 与是否合格 `good`；
3. 写出 `未拟合/{stem}_prob_{pct}.csv` 与同名 `.svg`（黑色单线），`pct = int(prob×100)`。

### 6. 流程 2「神经网络拟合」（`src/pipeline_core.py::apply_nn`）

思路：**不直接使用被宽带噪声污染的整段位移，而是逐搏用神经网络模板重建一个干净的脉搏波，再按真实节律拼回整段**。

1. **带通与检峰**：`xw = bandpass(disp, 0.4–20 Hz)`（用户可改带通范围）；检峰另做 0.6–4 Hz 带通（与用户带通取交集，过窄时退化为用户带通），用 `find_peaks` 找主峰：峰距 ≥ 0.5 s、prominence ≥ 0.25×std、高度 > 0。
2. **取窗归一化**：每个峰取 **201 点窗口**（`NX=88` 峰前 0.352 s、`NW=112` 峰后 0.448 s，`L=201`），每搏独立归一化后送入 MLP。
3. **MLP 模板**：`models/mlp_model.joblib`（288 个文件重训版）输出 201 点标准脉搏波形；预测结果再去均值、除以峰峰值归一化到单位幅度。
4. **幅度还原**：每搏模板乘以该搏原始带通窗口 `xw[p−NX : p+NW+1]` 的**峰峰值**（`amp_um`），保留真实搏动强弱变化。
5. **整段拼接**（`_assemble_beats`）：
   - 每搏按**实际峰位**摆放（不拉伸波形宽度或波谷位置）；
   - 相邻搏窗口重叠时（RR < 0.804 s）在重叠区做**升余弦交叉淡化**；
   - 窗口接不上的空窗（RR 过长或漏检）从上一搏尾值按舒张期指数衰减 `c + (y_end − c)·exp(−t/τ)` 回到基线 `c`，末端 8 点升余弦过渡到下一搏起点；
   - 基线 `c` 取所有拟合搏末尾 15 点的中位数；衰减常数 `τ` 由平均模板尾段（68% 之后）拟合 `c + a·exp(−t/τ)` 得到（失败回退 0.25 s）；
   - 文件开头补基线并平滑接入第一搏，结尾同样衰减回基线。
6. **评分与导出**：
   - 对最终整段波形再次用 Judge 打分（`prob_nn`）；整段图 `整段合成/{stem}_nn_prob_{pct}.csv/.svg` 中灰线为原始宽带 `xw`、黑线为拟合结果；
   - 逐搏导出 `逐搏_csv/{stem}_beat_XXX.csv`、`逐搏_svg/{stem}_beat_XXX.svg`（灰=该搏原始窗口，黑=网络拟合）以及 `index.csv`；
   - 质量统计：`n_beats`、`rr_med_s`、`rr_cv`、`beat_corr_med`（各搏与平均模板相关系数中位数）、`corr_raw_final_med`（拟合与原始窗口相关系数中位数）、`final_to_raw_std`（合成/原始标准差比）；`nn_quality = OK` 要求 `snr8_db ≥ 15` 且 `beat_corr_med ≥ 0.5`，否则 `LOW`。

### 7. 汇总与运行细节

- 每个 `.bin` 对应一个文件夹，各自写 `summary.csv`；输出根目录另有一份全局 `summary.csv`（路径列带 `{stem}/` 前缀由 `globalize_row` 转换）。
- 重跑同一文件会先清空对应流程子目录，避免旧概率文件名/旧逐搏残留。
- 单个文件失败只记 `status=error`，不中断整批；CLI 有失败时退出码为 1。
- `--filter-csv` 可对已导出的波形 CSV 递归批量做带通滤波（跳过 `summary.csv`、`index.csv`、`filtered_csv/`），镜像写入各目录下 `filtered_csv/`。

---

## 二、输出结构

```
<输出目录>/
├── summary.csv                         全局汇总（路径列相对输出根目录，带 {stem}/ 前缀）
└── <stem>/                             每个 .bin 一个文件夹
    ├── summary.csv                     该文件指标与路径
    ├── 未拟合/
    │   └── <stem>_prob_<xx>.csv / .svg         流程 1：带通位移 + Judge 评分
    └── 神经网络拟合/
        ├── index.csv                   逐搏索引（peak_time_s, amp_um, beat_csv, beat_svg）
        ├── 逐搏_csv/<stem>_beat_001.csv …
        ├── 逐搏_svg/<stem>_beat_001.svg …
        └── 整段合成/<stem>_nn_prob_<xx>.csv / .svg   流程 2：整段合成（灰=原始宽带，黑=拟合）
```

波形 CSV 均为两列 `time(s),displacement(um)`；SVG 为黑白矢量图，可直接用于论文。

---

## 三、文件结构

```
RADAR/
├── src/                         # 主流程代码（15 个模块，运行时自动加入 sys.path）
│   ├── two_pipeline_gui.py      # GUI / CLI 入口：扫描、并行调度、汇总、CSV 滤波
│   ├── pipeline_core.py         # 单文件处理核心：位移提取、流程 1/2、评分、导出、自检
│   ├── judge.py                 # 通道质量评分（随机森林）+ 模型路径解析
│   ├── config.py / io_bin.py / core.py          # 参数、.bin 解码、基础处理
│   ├── bin_selection_study.py / floor_subtract_study.py / iq_constellation.py
│   ├── circle_fit_study.py / circle_template_fit.py
│   ├── mimo_dbf_study.py / dynamic_center_demod_study.py
│   ├── prior_nn_template_study.py / template_nn_100.py
├── models/                      # mlp_model.joblib（流程 2）、rf_model.pkl / threshold.pkl（Judge）
├── experiments/                 # 38 个历史实验/训练/评估脚本（不参与主流程）
├── packaging/                   # PyInstaller spec 与 build_exe.py
├── docs/                        # 文件路径说明.md、研究记录.md 等
├── outputs/                     # 运行输出（本地，不入库）
├── 日志/、RADAR_Obsidian/        # 实验日志（LaTeX）与笔记库
├── requirements.txt / pyproject.toml
└── README.md
```

逐文件作用与模型查找顺序见 [`docs/文件路径说明.md`](docs/文件路径说明.md)；实验脚本索引见 [`experiments/README.md`](experiments/README.md)；方法探索过程与数据结论见 [`docs/研究记录.md`](docs/研究记录.md)。

---

## 四、使用

```bash
pip install -r requirements.txt        # numpy scipy matplotlib scikit-learn joblib

# GUI
python src/two_pipeline_gui.py

# 命令行批处理：<输入文件夹...> <输出文件夹>，最后一个目录是输出目录
python src/two_pipeline_gui.py --cli G:\data_summer\腕部 D:\out --workers 2
python src/two_pipeline_gui.py --cli G:\data_summer\腕部 D:\out --no-nn        # 只跑流程 1
python src/two_pipeline_gui.py --cli G:\data_summer\腕部 D:\out --no-template  # 只跑流程 2

# 对已导出的 CSV 批量带通滤波
python src/two_pipeline_gui.py --filter-csv D:\out --lo 0.4 --hi 20

# 自检（合成 1 Hz 波形，验证模型/评分/CSV/SVG）
python src/pipeline_core.py --selftest
python src/two_pipeline_gui.py --selftest
```

- 在仓库根目录运行；主流程按 `src/` 扁平模块组织，**不需要 `pip install -e .`**；GUI 依赖 Python 自带 tkinter。
- 需要 exe 时在仓库根目录执行 `python packaging/build_exe.py`（可选 `--onefile`、`--clean`、`--console`），产物在 `dist/RadarBatchTool/`，需连同 `_internal/` 一起分发。**注意：`dist/RadarBatchTool/RadarBatchTool.exe` 目前是 v0.4.0 目录结构下的旧产物，v0.5.1 重构后尚未重新打包。**

---

## 五、雷达参数与 bin 格式

- 3TX4RX 共 12 通道；adc_samples 256；num_chirps 24（3 TX × 8）；frequency_slope 80e12；sample_rate 1e7；fc 77e9；frame_rate 250 Hz；ADC Complex；LVDS lane1+lane2。
- int16 排布 **IIQQ**：`[I0 I1 Q0 Q1 I2 I3 Q2 Q3]`，对应 `RX0=I0+jQ0 … RX3=I3+jQ3`；reshape 必须是 `(F*C*S, 4)`。
  参考 TI `readDCA1000.m` 的 `adcData(i) + j*adcData(i+2)` 与 SWRA581B 关于复数数据实部在前的说明。
- 以上参数目前写死在 `src/config.py`，仅适用于本雷达配置。

---

## 更新记录

### v0.5.1（2026-12-28）
- 主代码统一归入 `src/`（15 个模块），取消 `rebuild/` 目录与旧版 12 通道实现/旧入口脚本；38 个历史脚本移入 `experiments/`。
- 模型、输出路径统一到根目录 `models/`、`outputs/`；spec、打包脚本、`pyproject.toml` 同步更新；**未重新打包 exe**。
- README 重写为以数据处理流程为主。

### v0.5.0（2026-12-28）
- 移除旧逻辑，整理依赖与模型入库，输出改为每文件一个文件夹。

### v0.4.0（2026-12-27）
- 双流程批处理工具链与 288 文件重训模型入库；Judge 迁入；重跑清理旧子目录；CSV 滤波递归镜像。

### v0.3.0 及更早
- 旧版单文件 GUI/CLI 已移除，历史提交可在 git 中查看。
