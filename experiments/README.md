# experiments —— 历史实验与模型训练脚本

这里存放历史研究和模型训练辅助脚本，**不参与** `src/two_pipeline_gui.py` / `src/pipeline_core.py`
的日常批处理运行。主流程依赖的模块（`config.py`、`io_bin.py`、`core.py`、`circle_template_fit.py`、
`dynamic_center_demod_study.py`、`template_nn_100.py` 等）都在仓库的 `src/` 目录。

## 运行方式

在**仓库根目录**运行：

```bash
.venv/Scripts/python.exe experiments/<脚本名>.py [参数]
```

- 每个脚本顶部已自动把仓库根目录与 `src/` 加入 `sys.path`，所以 `import config`、`import core` 等可直接用；
- 默认输出目录统一改到仓库根目录的 `outputs/…`（不再有 `rebuild/outputs/`）；
- 脚本默认从 `config.DATA_DIR`（`G:\data_summer\腕部`）抽 `.bin`，未挂载数据盘时依赖缓存的脚本可能报找不到文件。

## 脚本索引

### 基础 Demo / 数据质量

| 脚本 | 作用 |
|---|---|
| `demo.py` | 单文件最基本 Demo：读 bin → range FFT → 选最强距离门 → chirp 合成 → 位移与图 |
| `chirp_study.py` | 对比同一 TX 组内 8 个 chirp 的用法（select / coherent / phase / all24） |
| `amplitude_inconsistency_check.py` | 检查“周期存在但每搏峰值不一”和“不同文件幅度量级不同” |
| `gate_residual_distribution.py` | 残差分布统计：残差是否适合作为门控指标（读取已有输出的 CSV） |
| `psd_shape_plot.py` | 低频谱 PSD 走向图（基于去底噪选门实验的 10 个文件） |
| `psd_linear_plot.py` | 线性坐标查看 PSD 形状（5–30 Hz 是否平直） |

### 选门 / 圆拟合 / 圆心轨迹 / 去直流

| 脚本 | 作用 |
|---|---|
| `circle_fit_view.py` | 滑窗圆拟合可视化：整段点云 + 圆心轨迹、单窗口 5 种方法对比 |
| `fixed_radius_study.py` | 固定半径圆拟合去直流 + 相位解缠（20 随机文件） |
| `step_fit_study.py` | 逐点滑窗（步长 4 ms）圆拟合：观察圆心如何移动 |
| `template_constrained_study.py` | 模板先验约束滑窗圆拟合（v1 对照实验） |
| `constrained_v2_study.py` | 约束 v2：模板先验 + 同侧硬约束 + 相邻窗平滑/限幅 |
| `constrained_v2_plots.py` | 约束 v2 的汇总图与汇总表 |
| `constrained_v2_track_plot.py` | 约束 v2 的圆心轨迹图 |
| `constrained_v2_obsidian.py` | 把约束 v2 结果写成 Obsidian 实验笔记并复制图片 |
| `center_by_beat_uniformity_study.py` | 实验 J：每搏等幅约束反推圆心（固定半径） |
| `center_by_beat_uniformity_plots.py` | 实验 J 的全部配图 |
| `center_track_batch.py` | 批量抽样 bin 文件，生成圆心轨迹图与总览 |
| `center_track_overview.py` | 多文件圆心轨迹总览（小倍数图） |
| `center_track_pdf.py` | 把一批圆心轨迹结果排成对比 PDF |
| `center_track_plot.py` | 散点图 + 拟合圆 + 圆心轨迹（模板先验约束滑窗） |
| `pca_circle_fit_study.py` | PCA 相干合并后整段点云圆拟合（20 文件） |
| `phase_demod_study.py` | 批次 F：PCA 合成通道 + 整段圆拟合 + 相位解缠（20 文件） |
| `model_fit_nofilter_study.py` | 只去直流、不滤波/不去趋势的参数模型拟合重跑 |
| `prior_geometry_latent_study.py` | 批次 K：先验 + 几何隐变量能否解释每搏高度差 |

### 逐搏反推圆心（已证伪，保留记录）

| 脚本 | 作用 |
|---|---|
| `align_beats_by_center.py` | 以“每搏波峰幅度尽量相同”为目标重新求圆心 |
| `align_beats_center_plots.py` | 每搏幅度对齐求圆心的前后对比图 |
| `align_beats_waveforms.py` | 每搏幅度对齐求出的圆心 c* 的波形 |
| `arc_center_method.py` | 三步法：每搏弧段 + 中位幅度推半径 → 圆心 → 插值 → 波形 |
| `sliding_arc_center.py` | 滑窗版三步法：一个窗里用多个搏的弦一起解圆心 |

### 模板与神经网络训练 / 评估

| 脚本 | 作用 |
|---|---|
| `template_shape_view.py` | 单独查看模板形态：伸缩模板、每搏叠图、20 文件模板叠加 |
| `template_view_normal.py` | 正常模板：干净检峰 + 固定时间窗 + 基线对齐（不做 RR 伸缩） |
| `whole_curve_template_fit.py` | 整条曲线用“模板 + 每搏幅度/时刻”拟合 |
| `whole_curve_template_warp.py` | 整条曲线模板拟合 v2：按每搏实际间隔伸缩铺满周期 |
| `template_nn_100_prep.py` | 批次 M 步骤 1：随机抽文件并提取位移缓存 |
| `template_nn_apply20.py` | 用批次 M 训练好的模板网络在 20 文件上应用 |
| `compare_nn_100_vs_300.py` | 对比 100 文件模型与 288 文件模型在同一批测试文件上的表现 |
| `make_long_strip.py` | 把 20 个文件的 25 s 最终波形拼成竖向长图 |

> 训练主脚本 `template_nn_100.py` 同时在仓库根目录（`pipeline_core` 也依赖它的窗口常量/模板函数），
> 用 `--out-dir outputs/template_nn_300` 即可重训 288 文件版模型；重训后把 `mlp_model.joblib`
> 复制到 `models/mlp_model.joblib`。

### 文档工具

| 脚本 | 作用 |
|---|---|
| `latex_log_to_md.py` | 把 `日志/chapters/logXX-YYYY-MM-DD.tex` 转成 `RADAR_Obsidian/01 日志/` 的 Markdown |
