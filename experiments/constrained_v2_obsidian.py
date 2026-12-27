"""把 constrained_v2_study 的结果写成 Obsidian 的「实验批次 C」笔记并复制图片。"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import csv
import datetime
import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "constrained_v2_study"
VAULT = ROOT / "RADAR_Obsidian"
ATT = VAULT / "附件" / "图片"
NOTE_DIR = VAULT / "03 实验"


def load_csv(name):
    rows = []
    for r in csv.DictReader(open(OUT / name, encoding="utf-8-sig")):
        for k, v in list(r.items()):
            if k in ("file", "method", "scope"):
                continue
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                r[k] = v
        rows.append(r)
    return rows


def short_name(fn: str) -> str:
    s = fn.replace("adc_data_Raw_", "").replace(".bin", "")
    s = s.replace("（", "_").replace("）", "_").replace("(", "_").replace(")", "_")
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def short_ascii(fn: str) -> str:
    s = fn.replace("adc_data_Raw_", "").replace(".bin", "")
    s = s.replace("（姐姐）", "jiejie").replace("（拐拐）", "guaiguai")
    s = re.sub(r"[^0-9A-Za-z_\-]+", "_", s).strip("_")
    s = re.sub(r"_+", "_", s)
    return s


def save_img(src: Path, dst: Path, maxw: int = 1800):
    im = Image.open(src).convert("RGB")
    w, h = im.size
    if w > maxw:
        im = im.resize((maxw, round(h * maxw / w)), Image.LANCZOS)
    im.save(dst, optimize=True)


def main():
    met = load_csv("metrics_by_file.csv")
    win = load_csv("window_stats.csv")
    gate = load_csv("gate_channels.csv")
    summ = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    cfg = summ["config"]
    seed = cfg["seed"]
    files = cfg["files"]
    infos = {x["file"]: x for x in summ["per_file"]}
    tstr = datetime.datetime.fromtimestamp(seed).strftime("%Y-%m-%d %H:%M:%S")
    ATT.mkdir(parents=True, exist_ok=True)
    NOTE_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- 汇总统计
    gated_files = [f for f in files if infos[f]["n_gate_channels"] > 0]
    n_gate_files = len(gated_files)
    total_gate_ch = int(sum(infos[f]["n_gate_channels"] for f in files))
    total_side_viol = int(sum(infos[f]["old_side_viol_windows"] for f in files))
    total_side_win = int(sum(infos[f]["side_windows_total"] for f in files))
    total_cap_bind = int(sum(infos[f]["cap_bind_steps"] for f in files))
    total_both_steps = int(sum(infos[f]["step_total_v2_both"] for f in files))
    glob_same = sum(int(g["global0_same_side_as_Ct"]) for g in gate if int(g["gate_pass"]) == 1)
    glob_tot = sum(1 for g in gate if int(g["gate_pass"]) == 1)
    # 其它条件满足、但模板圆心与真实原点 (0,0) 反侧的通道（被真实原点门控剔除）
    other_ok = [g for g in gate if float(g["template_resid_pct"]) <= 8.0
                and float(g["coverage_deg"]) <= 270.0 and float(g["arc_span_deg"]) >= 15.0]
    origin_rej = [g for g in other_ok if int(g["origin_same_side"]) == 0]
    n_origin_rej = len(origin_rej)
    origin_rej_files = {}
    for g in origin_rej:
        origin_rej_files.setdefault(g["file"], []).append(int(g["ch"]))
    origin_rej_s = "；".join(f"`{fn.replace('adc_data_Raw_','').replace('.bin','')}` ch{','.join(map(str, chs))}"
                              for fn, chs in origin_rej_files.items())
    n_origin_rej_files = len(origin_rej_files)

    methods = ["raw", "mean", "lm", "old_tight", "v2_side", "v2_temp", "v2_both"]
    nice = {"raw": "raw 原始相位", "mean": "mean 减全局均值", "lm": "lm 无约束 LM",
            "old_tight": "old_tight 旧模板紧约束", "v2_side": "v2_side +同侧约束",
            "v2_temp": "v2_temp +时间约束", "v2_both": "v2_both 双新约束"}
    short_nice = {"raw": "raw", "mean": "mean", "lm": "lm", "old_tight": "old_tight",
                  "v2_side": "v2_side", "v2_temp": "v2_temp", "v2_both": "v2_both"}

    def met_vals(m, scope, key="snr8_db"):
        return np.array([r[key] for r in met
                         if r["method"] == m and r["scope"] == scope and r.get(key, "") != ""], float)

    def win_vals(m, key):
        return np.array([r[key] for r in win
                         if r["method"] == m and r["n_gate_channels"] > 0], float)

    def gated_val(m, fn, key="snr8_db"):
        for r in met:
            if r["file"] == fn and r["method"] == m and r["scope"] == "gated":
                v = r.get(key, "")
                return float(v) if v != "" else np.nan
        return np.nan

    def file_deltas(m_new, m_ref="old_tight", key="snr8_db"):
        ds = [(fn, gated_val(m_new, fn, key) - gated_val(m_ref, fn, key)) for fn in gated_files]
        return ds

    side_d = file_deltas("v2_side")
    temp_d = file_deltas("v2_both")
    temp_only_d = file_deltas("v2_temp")
    both_vs_temp = [(fn, gated_val("v2_both", fn) - gated_val("v2_temp", fn)) for fn in gated_files]
    side_up = [x for x, d in side_d if d > 0.05]
    side_down = [x for x, d in side_d if d < -0.05]
    temp_up = [(x, d) for x, d in temp_d if d > 0.05]
    temp_down = [(x, d) for x, d in temp_d if d < -0.05]
    both_worse_yjh = [d for x, d in temp_d if "yjh_15" in x]
    big_files = [f for f in gated_files if infos[f]["n_gate_channels"] >= 7]
    big_snr_old = np.mean([gated_val("old_tight", f) for f in big_files])
    big_snr_new = np.mean([gated_val("v2_both", f) for f in big_files])
    big_per_old = np.mean([gated_val("old_tight", f, "periodicity") for f in big_files])
    big_per_new = np.mean([gated_val("v2_both", f, "periodicity") for f in big_files])
    def nm(x):
        return x.replace("adc_data_Raw_", "").replace(".bin", "")

    delta_str = lambda ds: "、".join(f"`{nm(x)}` {d:+.2f}" for x, d in sorted(ds, key=lambda t: -abs(t[1]))[:4])
    temp_down_s = "、".join(f"`{nm(x)}` {d:+.2f}" for x, d in temp_down)
    temp_up_s = "、".join(f"`{nm(x)}` {d:+.2f}" for x, d in temp_up)
    side_changed = [(x, d) for x, d in side_d if abs(d) > 0.05]
    side_changed_s = "、".join(f"`{nm(x)}` {d:+.2f}" for x, d in side_changed) or "无"
    temp_down_s = temp_down_s or "无"
    temp_up_s = temp_up_s or "无"

    # ---------- 复制图
    save_img(OUT / "summary_methods.png", ATT / "batchC_summary_methods.png", 1800)
    # 排序：门控通过在前（按通过通道数降序、模板残差中位升序）；未通过按最小残差升序
    def file_order_key(fn):
        info = infos[fn]
        rows = [g for g in gate if g["file"] == fn]
        if info["n_gate_channels"] > 0:
            pass_rows = [g for g in rows if int(g["gate_pass"]) == 1]
            med_res = float(np.median([g["template_resid_pct"] for g in pass_rows]))
            return (0, -info["n_gate_channels"], med_res, fn)
        min_res = min((g["template_resid_pct"] for g in rows), default=999.0)
        return (1, 0, float(min_res), fn)

    ordered = sorted(files, key=file_order_key)
    img_names = {}
    for i, fn in enumerate(ordered, 1):
        src = OUT / f"v2_{Path(fn).stem}.png"
        dst_name = f"batchC_{i:02d}_{short_ascii(fn)}.png"
        save_img(src, ATT / dst_name, 1326)
        img_names[fn] = dst_name

    # 轨迹与整圆叠加图（补充，位于 outputs/constrained_v2_track）
    TRACK = ROOT / "outputs" / "constrained_v2_track"
    track_names = {}
    if TRACK.exists():
        save_img(TRACK / "overview_tracks_v2.png", ATT / "batchC_track_overview.png", 1500)
        for i, fn in enumerate(ordered, 1):
            src = TRACK / f"track_v2_{Path(fn).stem}.png"
            if src.exists():
                dst_name = f"batchC_track_{i:02d}_{short_ascii(fn)}.png"
                save_img(src, ATT / dst_name, 1600)
                track_names[fn] = dst_name

    # ---------- 写笔记
    L: list[str] = []
    L += [
        "---",
        f'title: "实验批次 C · 双新约束（真实原点同侧 + 时间先验）20 文件（修正版）"',
        "type: 实验批次",
        'batch: "C"',
        f"seed: {seed}",
        "date: 2026-12-24",
        "files: 20",
        f"gate_pass: {n_gate_files}",
        f"gate_channels: {total_gate_ch}",
        'window: "4 s / 0.5 s"',
        "status: 已完成",
        "order: 3",
        "tags: [实验, 圆拟合, 模板约束, 同侧约束, 时间约束]",
        "---",
        "",
        "# 实验批次 C · 双新约束（真实原点同侧 + 时间先验）20 文件（修正版）",
        "",
        "> [!info] 导航",
        f"> 种子：`{seed}`（{tstr}）｜ 旧批：[[实验批次 A（seed 1798037682）]] · [[实验批次 B（seed 1798041370）]] ｜ 方法出处：[[日志 07 - 圆心轨迹与20文件对比]]",
        "> 数据：`G:\\data_summer\\腕部` 962 个文件随机抽 20 个；每文件 25 cm ±3 bin 候选窗内按 ρ8 最大选 1 个 bin；4 s 窗 / 0.5 s 步长（43 窗）。",
        "> 模板门控：残差 ≤8%、覆盖 ≤270°、真实弧跨度 ≥15°，**且模板圆心必须与真实坐标原点 $(0,0)$ 在整段点云弦的同侧**（修正版：此前误把模板圆心 $C_t$ 当成“坐标原点”，放行了 16 个反侧模板通道；本版按你的规定改用真实 $(0,0)$；详见第 1 节）。",
        "",
        "> [!abstract] 一句话结论",
        f"> 20 文件门控通过 **{n_gate_files}/20**（{total_gate_ch}/240 通道）；另有 **{n_origin_rej} 个通道**（{n_origin_rej_files} 个文件）的模板圆心与真实原点 $(0,0)$ 在整段弦反侧，被真实原点门控剔除（如 `yjh_15` ch3）。**同侧约束**：旧紧约束在 {total_side_viol}/{total_side_win} 个窗（{100*total_side_viol/max(1,total_side_win):.1f}%）落到原点反侧，强制拉回后门控 SNR8 均值 {np.mean(met_vals('old_tight','gated')):.2f}→{np.mean(met_vals('v2_side','gated')):.2f} dB（几乎无影响）；**时间约束**把步长中位从 {np.mean(win_vals('old_tight','step_pct_med')):.2f}% 压到 {np.mean(win_vals('v2_both','step_pct_med')):.2f}% R_t、p90 从 {np.mean(win_vals('old_tight','step_pct_p90')):.1f}% 压到 {np.mean(win_vals('v2_both','step_pct_p90')):.1f}% R_t（硬上限 {total_cap_bind}/{total_both_steps}={100*total_cap_bind/max(1,total_both_steps):.1f}% 步触发），但门控 SNR8 均值未升反降（{np.mean(met_vals('old_tight','gated')):.2f}→{np.mean(met_vals('v2_both','gated')):.2f} dB，中位 {np.median(met_vals('old_tight','gated')):.2f}→{np.median(met_vals('v2_both','gated')):.2f} dB）。**结论：按真实原点修正门控后剩 {n_gate_files}/20 文件、{total_gate_ch} 通道；轨迹更平滑但 SNR8 没有收益，两条约束本轮不算“有效改进”。**",
        "",
        "## 1. 两条新约束的定义与实现",
        "",
        "旧方法（`old_tight`）：整段点云拟合一个模板圆 $(C_t,R_t)$（Kasa/Pratt 双初值 → 几何 LM），每窗最小化",
        "",
        "$$\\sum_i\\bigl(|p_i-c|-R\\bigr)^2+\\Big(\\frac{\\varepsilon}{\\kappa_C R_t}\\Big)^2|c-C_t|^2+\\Big(\\frac{\\varepsilon}{\\kappa_R R_t}\\Big)^2(R-R_t)^2,\\qquad \\kappa_C=0.05,\\ \\kappa_R=0.15,$$",
        "",
        "其中 $\\varepsilon=\\rho_t R_t$ 是模板的绝对径向残差 RMS（counts）。门控通过的通道才启用，否则回退无约束 LM。",
        "",
        "### 约束 1：圆心与真实坐标原点 $(0,0)$ 在圆弧同一侧（硬约束 + 门控）",
        "",
        "- **参考点 = 真实坐标原点 $(0,0)$**（原始 I/Q 复平面；不是归一化后的模板圆心）。整段 25 s 点云取 PCA 主轴方向投影的 1%/99% 分位点作弦端点 $a,b$，定义有向侧 $s(p)=\\operatorname{Im}\\bigl(\\overline{(b-a)}(p-a)\\bigr)$；把半平面法向 $n$ 取为指向原点的一侧。",
        f"- **门控条件**：模板圆心 $C_t$ 必须与原点 $(0,0)$ 在整段弦的同侧，否则该通道模板视为“方向反了”，不启用模板约束（回退 LM）。这是本轮修正后**剔除 {n_origin_rej} 个通道 / {n_origin_rej_files} 个文件**的原因：{origin_rej_s}；其中 `yjh_15` ch3 就是你在图上发现拟合反了的那条（模板圆心在原点反侧）。",
        "- **逐窗约束**：对每个 4 s 窗的拟合，要求圆心 $c$ 满足 $n\\cdot(c-a)\\ge0$（与原点同侧）；沿用**整段散点图**的同一把弦/半平面（不用逐窗 PCA 弦，避免短弧端点的方向翻转 20–50% 造成假违背）；在 LM 迭代中用投影强制满足。",
        "- 之前版本的错误：把“坐标原点”取成了模板圆心 $C_t$（归一化散点图原点），所以门控放行了 16 个 $C_t$ 与真实 $(0,0)$ 反侧的模板通道（本批修正前门控 48 通道，修正后 32 通道）；现已按真实 $(0,0)$ 改正。",
        "- 目的：禁止圆心翻到原点反侧（曲率方向拟合反），并让反侧的模板在门控阶段被剔除。",
        "",
        "### 约束 2：圆心不能离上一窗拟合圆心太远（软先验 + 硬上限，顺序拟合）",
        "",
        "经验值直接取自上一实验 `outputs/step_fit_study/step_series_tql56.npz`（tql_56 bin4 ch11，模板约束、逐点滑窗；按本批 0.5 s = 125 步换算）：",
        "",
        "| 从上一实验取统计量 | 数值（|C[k+125]−C[k]|/R_t） | 用作 |",
        "|---|---:|---|",
        f"| 中位 | {cfg['empirical_from_prev']['median_pct']:.2f}% | 参考 |",
        f"| p90 | {cfg['empirical_from_prev']['p90_pct']:.2f}% | 软先验尺度 $\\kappa_T$ = {cfg['kT']*100:.2f}% |",
        f"| 最大 | {cfg['empirical_from_prev']['max_pct']:.2f}% | 单步硬上限 Cap = {cfg['cap']*100:.2f}% |",
        "",
        "目标函数在旧模板紧约束上再加一个时间项（与模板先验同结构、同量纲）：",
        "",
        "$$\\dots+\\Big(\\frac{\\varepsilon}{\\kappa_T R_t}\\Big)^2|c-C_{k-1}|^2,\\qquad |c-C_{k-1}|\\le \\mathrm{Cap}\\cdot R_t,\\quad C_{k-1}=\\text{上一窗拟合圆心}$$",
        "",
        "- 软先验提供平滑；硬上限用投影把当前圆心限制在以上一窗圆心为圆心、半径 Cap·R_t 的圆内。",
        "- 第 1 窗无上一窗：时间项不启用；其余窗按时间顺序逐窗拟合（初值取 模板、上一窗解、无约束 LM 解，取目标最小者）。",
        "- 每文件、每门控通道独立顺序拟合；门控未通过通道各约束方法回退无约束 LM。",
        "",
        "### 本批对照的 7 种方法",
        "",
        "| 方法 | 模板先验 | 同侧硬约束 | 时间先验/上限 | 说明 |",
        "|---|:---:|:---:|:---:|---|",
        "| `raw` / `mean` | — | — | — | 旧基线：原始相位 / 减全局均值 |",
        "| `lm` | — | — | — | 无约束几何 LM（Kasa 初值） |",
        "| `old_tight` | ✅ | — | — | 旧版紧约束（本轮同文件、同种子基准） |",
        "| `v2_side` | ✅ | ✅ | — | 只加同侧硬约束 |",
        "| `v2_temp` | ✅ | — | ✅ | 只加时间约束（软 κT + 硬 Cap） |",
        "| `v2_both` | ✅ | ✅ | ✅ | 双新约束 |",
        "",
        "## 2. 总体结果",
        "",
        "![[batchC_summary_methods.png]]",
        "",
        "*（a）门控通过通道的 SNR8；（b）全 12 通道 SNR8；（c）每文件门控通道中位 $|C-C_t|/R_t$；（d）相邻窗(0.5 s) $|C_k-C_{k-1}|/R_t$ 的 p90（对数轴，红虚线为硬上限 Cap）。括号 n=文件数；点=每个文件。*",
        "",
        f"**表 C-1：各方法汇总（文件平均；门控口径只统计有门控通道的 {n_gate_files} 个文件）**",
        "",
        f"| 方法 | SNR8 全部(20) | SNR8 门控({n_gate_files}) 均值 / 中位 | periodicity 门控 | dC 中位 | dC p90 | 步长中位 | 步长 p90 | 步长 max 中位 | 残差比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        sa = met_vals(m, "all")
        sg = met_vals(m, "gated")
        pg = met_vals(m, "gated", "periodicity")
        if m in ("lm",) + ("old_tight", "v2_side", "v2_temp", "v2_both"):
            dc_m = np.mean(win_vals(m, "dC_pct_med"))
            dc_p = np.mean(win_vals(m, "dC_pct_p90"))
            st_m = np.mean(win_vals(m, "step_pct_med"))
            st_p = np.mean(win_vals(m, "step_pct_p90"))
            st_x = np.mean(win_vals(m, "step_pct_max"))
            rr = np.mean(win_vals(m, "resid_ratio_med"))
            wstr = f"{dc_m:.1f}% | {dc_p:.1f}% | {st_m:.2f}% | {st_p:.1f}% | {st_x:.1f}% | {rr:.3f}"
        else:
            wstr = "— | — | — | — | — | —"
        L.append(f"| `{m}` | {np.mean(sa):.2f} | {np.mean(sg):.2f} / {np.median(sg):.2f} | {np.mean(pg):.3f} | {wstr} |")

    L += [
        "",
        "> [!note] 读表",
        "> - 门控通过文件的平均 SNR8：`old_tight` {om:.2f} dB（中位 {omd:.2f}）→ `v2_side` {os:.2f}（{osd:.2f}）→ `v2_temp` {ot:.2f}（{otd:.2f}）→ `v2_both` {ob:.2f}（{obd:.2f}）。".format(
            om=np.mean(met_vals('old_tight', 'gated')), omd=np.median(met_vals('old_tight', 'gated')),
            os=np.mean(met_vals('v2_side', 'gated')), osd=np.median(met_vals('v2_side', 'gated')),
            ot=np.mean(met_vals('v2_temp', 'gated')), otd=np.median(met_vals('v2_temp', 'gated')),
            ob=np.mean(met_vals('v2_both', 'gated')), obd=np.median(met_vals('v2_both', 'gated'))),
        f"> - 只看门控通道数 ≥7 的 {len(big_files)} 个“大文件”，`old_tight` 门控 SNR8 均值 {big_snr_old:.2f} dB → `v2_both` {big_snr_new:.2f} dB（变化 {big_snr_new-big_snr_old:+.2f} dB），periodicity {big_per_old:.3f}→{big_per_new:.3f}。",
        f"> - **同侧约束**：旧紧约束在 {total_side_viol}/{total_side_win} 个窗（{100*total_side_viol/max(1,total_side_win):.2f}%）落到弦的反侧；强制拉回后门控 SNR8 均值 {np.mean(met_vals('old_tight','gated')):.2f}→{np.mean(met_vals('v2_side','gated')):.2f} dB（中位 {np.median(met_vals('old_tight','gated')):.2f}→{np.median(met_vals('v2_side','gated')):.2f}）；{n_gate_files} 个门控文件中变化 >0.05 dB 的只有 {side_changed_s}，其余不变——**基本无影响**。",
        f"> - **时间约束**：硬上限在 {total_cap_bind}/{total_both_steps} 步（{100*total_cap_bind/max(1,total_both_steps):.1f}%）触发（集中在 `qxt_43`、`jm_46`、`hqb_10` 等变化快的文件）；步长确实变小（中位 {np.mean(win_vals('old_tight','step_pct_med')):.2f}%→{np.mean(win_vals('v2_both','step_pct_med')):.2f}%，p90 {np.mean(win_vals('old_tight','step_pct_p90')):.1f}%→{np.mean(win_vals('v2_both','step_pct_p90')):.1f}% R_t），但相对模板的偏离 dC p90 反而由 {np.mean(win_vals('old_tight','dC_pct_p90')):.1f}% 变为 {np.mean(win_vals('v2_both','dC_pct_p90')):.1f}%；门控 SNR8 均值 {np.mean(met_vals('old_tight','gated')):.2f}→{np.mean(met_vals('v2_both','gated')):.2f} dB（变差 {len(temp_down)} 个：{temp_down_s}；变好 {len(temp_up)} 个：{temp_up_s}）。**平滑了轨迹但没有稳健提升 SNR8。**",
        "> - `raw`/`mean` 只作旧基线；`old_tight` 是旧紧约束在本批 20 文件上的重算，非上一批数值。",
        "",
        "## 3. 逐文件指标表（按门控通过→通道数→残差排序）",
        "",
        "| # | 文件 | bin/代表ch | 门控 | 通过通道残差/覆盖(中位) | SNR8 旧→新（门控） | ΔC中位 旧→新 | 步长p90 旧→新 | 侧违/限幅 |",
        "|---:|---|---|:---:|---|---:|---:|---:|---|",
    ]

    def rep_ch_of(fn):
        rows = [g for g in gate if g["file"] == fn]
        passed = [g for g in rows if int(g["gate_pass"]) == 1]
        if passed:
            med = float(np.median([g["template_resid_pct"] for g in passed]))
            return int(min(passed, key=lambda g: abs(g["template_resid_pct"] - med))["ch"]), passed
        mn = min(rows, key=lambda g: g["template_resid_pct"])
        return int(mn["ch"]), []

    for i, fn in enumerate(ordered, 1):
        info = infos[fn]
        rep_ch, passed = rep_ch_of(fn)
        sname = short_name(fn)
        if info["n_gate_channels"] > 0:
            med_r = np.median([g["template_resid_pct"] for g in passed])
            med_c = np.median([g["coverage_deg"] for g in passed])
            o = next(r for r in met if r["file"] == fn and r["method"] == "old_tight" and r["scope"] == "gated")
            b = next(r for r in met if r["file"] == fn and r["method"] == "v2_both" and r["scope"] == "gated")
            wo = next(r for r in win if r["file"] == fn and r["method"] == "old_tight")
            wb = next(r for r in win if r["file"] == fn and r["method"] == "v2_both")
            snr = f"{o['snr8_db']:.2f}→{b['snr8_db']:.2f} ({b['snr8_db']-o['snr8_db']:+.2f})"
            dc = f"{wo['dC_pct_med']:.1f}%→{wb['dC_pct_med']:.1f}%"
            sp = f"{wo['step_pct_p90']:.1f}%→{wb['step_pct_p90']:.1f}%"
            diag = f"{info['old_side_viol_windows']}/{info['side_windows_total']} · {info['cap_bind_steps']}/{info['step_total_v2_both']}"
            L.append(f"| {i} | {sname} | {info['bin']}/{rep_ch} | ✅ {info['n_gate_channels']}/12 | {med_r:.1f}% / {med_c:.0f}° | {snr} | {dc} | {sp} | {diag} |")
        else:
            rows = [g for g in gate if g["file"] == fn]
            med_r = float(np.median([g["template_resid_pct"] for g in rows]))
            med_c = float(np.median([g["coverage_deg"] for g in rows]))
            lm = next((r for r in met if r["file"] == fn and r["method"] == "lm" and r["scope"] == "all"), None)
            snr = f"—（仅 LM {lm['snr8_db']:.2f}）" if lm else "—"
            L.append(f"| {i} | {sname} | {info['bin']}/{rep_ch} | ❌ 0/12 | {med_r:.1f}% / {med_c:.0f}° | {snr} | — | — | — |")

    L += [
        "",
        "> [!note] 读表",
        "> - `门控`：通过门控的通道数 / 12；`残差/覆盖` 为通过通道的模板残差、角覆盖中位数。",
        "> - `SNR8 旧→新`：仅门控通道上的 12 通道中位 SNR8（旧紧约束 → 双新约束）；`ΔC中位` 为窗圆心相对模板圆心 |C−C_t|/R_t 的中位；`步长p90` 为相邻窗(0.5 s) |C_k−C_{k-1}|/R_t 的 p90。",
        "> - `侧违/限幅`：旧紧约束落到弦反侧的窗数 / 总窗数；双新约束触发硬上限的步数 / 总步数。未通过的通道数不足的文件 `—（仅 LM）`。",
        "",
        "## 4. 逐文件图（按上表顺序）",
        "",
        "**每张图的三块面板**：（上）时域点云 + 模板圆（红虚线）+ 旧紧约束（紫）与双新约束（蓝）的 43 个窗圆心；（中）仅门控通道的中位 $|C-C_t|/R_t$ 随时间，四条线=旧紧/同侧/时间/双新；（下）相邻窗(0.5 s)的 $|C_k-C_{k-1}|/R_t$ 中位（对数轴），红/蓝等与中图一致；图中文字含 bin/代表 ch、门控状态、模板残差与覆盖。",
        "",
    ]
    for i, fn in enumerate(ordered, 1):
        info = infos[fn]
        rep_ch, passed = rep_ch_of(fn)
        sname = short_name(fn)
        if info["n_gate_channels"] > 0:
            med_r = np.median([g["template_resid_pct"] for g in passed])
            med_c = np.median([g["coverage_deg"] for g in passed])
            o = next(r for r in met if r["file"] == fn and r["method"] == "old_tight" and r["scope"] == "gated")
            b = next(r for r in met if r["file"] == fn and r["method"] == "v2_both" and r["scope"] == "gated")
            tag = f"✅ 门控通过 {info['n_gate_channels']}/12"
            info_line = (f"bin{info['bin']} · 代表 ch{rep_ch} ｜ 模板残差(通过通道中位) **{med_r:.1f}%** · 覆盖 **{med_c:.0f}°** ｜ "
                         f"SNR8 `old_tight` **{o['snr8_db']:.2f}** → `v2_both` **{b['snr8_db']:.2f}** dB "
                         f"(Δ {b['snr8_db']-o['snr8_db']:+.2f}) ｜ 侧向违规 {info['old_side_viol_windows']}/{info['side_windows_total']} · 限幅触发 {info['cap_bind_steps']}/{info['step_total_v2_both']}")
        else:
            rows = [g for g in gate if g["file"] == fn]
            med_r = float(np.median([g["template_resid_pct"] for g in rows]))
            med_c = float(np.median([g["coverage_deg"] for g in rows]))
            lm = next((r for r in met if r["file"] == fn and r["method"] == "lm" and r["scope"] == "all"), None)
            tag = "❌ 门控未通过（0/12）→ 仅 LM"
            info_line = f"bin{info['bin']} · 代表 ch{rep_ch} ｜ 整段模板残差(12 通道中位) **{med_r:.1f}%** · 覆盖 **{med_c:.0f}°** ｜ 无约束 LM SNR8 **{lm['snr8_db']:.2f}** dB" if lm else ""
        L += [
            f"### {i}. {sname} · {info['bin']}/{rep_ch} · {tag}",
            "",
            info_line,
            "",
            f"![[{img_names[fn]}]]",
            "",
        ]

    # ---------- 5. 轨迹与整圆叠加图
    if track_names:
        L += [
            "## 5. 圆心轨迹与整圆叠加图（补充）",
            "",
            f"为直接看“每个窗拟合出来的整个圆”与点云的位置关系（不只画圆心点），对 {n_gate_files} 个门控通过文件各取**代表通道**（门控通过通道中旧紧约束最大偏离处于中位者），用与主实验相同参数重算 4 种约束的 43 个窗圆，新增脚本 `experiments/constrained_v2_track_plot.py`，输出 `outputs/constrained_v2_track/`。",
            "",
            "**每张单文件详图**：",
            "- 上排 4 格（旧紧约束 / +同侧 / +时间 / 双新约束）：**整段全部点云（黑点）** + **模板整圆**（黑虚线，星=模板圆心）+ **43 个完整拟合圆**（细线按窗中心时刻着色，viridis；彩色小点=各窗圆心）；",
            "- 下左：4 种方法圆心分歧最大的那个窗，**该窗内全部 1000 个点**（黑点）+ 4 种方法的**完整拟合圆**（×=各方法圆心）+ 模板圆；",
            "- 下右：各窗圆心相对模板圆心的偏离 $|C-C_t|/R_t$ 随时间（4 种方法）。",
            "",
            "**总览图**：6 行（门控通过文件） × 2 列（左 `old_tight`，右 `v2_both`），每格都画全部点云 + 模板圆 + 43 个完整圆（按时间着色）。",
            "",
            "![[batchC_track_overview.png]]",
            "",
            "*总览：左=旧模板紧约束，右=双新约束；黑点=整段全部点云，黑虚线=模板整圆，彩色整圆=43 个窗的拟合圆（颜色越深越早、越黄越晚）。*",
            "",
        ]
        for fn in ordered:
            if fn not in track_names:
                continue
            info = infos[fn]
            # 与代表通道相关统计从 track_stats_v2.csv 读取
            rows = []
            try:
                import csv as _csv
                rows = [r for r in _csv.DictReader(open(TRACK / "track_stats_v2.csv", encoding="utf-8-sig")) if r["file"] == fn]
            except Exception:
                rows = []
            if rows:
                d = {r["method"]: r for r in rows}
                ch = rows[0]["ch"]
                o, b = d.get("old_tight", {}), d.get("v2_both", {})
                tag = (f"代表 ch{ch} ｜ `old_tight` 最大偏离 **{o.get('maxdev_pct', '—')}%** · 步长 p90 **{o.get('step_p90_pct', '—')}%**"
                       f" → `v2_both` 最大偏离 **{b.get('maxdev_pct', '—')}%** · 步长 p90 **{b.get('step_p90_pct', '—')}%**")
            else:
                tag = f"门控 {info['n_gate_channels']}/12"
            L += [
                f"### 5.{ordered.index(fn) + 1 if False else ''} {short_name(fn)} · bin{info['bin']} · {tag}".replace("### 5. ", "### "),
                "",
                f"![[{track_names[fn]}]]",
                "",
            ]

    gate_desc = "、".join(f"`{nm(f)}` {infos[f]['n_gate_channels']} 通道" for f in gated_files)
    big_desc = "、".join(f"`{nm(f)}`" for f in big_files)
    if side_d:
        max_side = max(side_d, key=lambda t: abs(t[1]))
        side_example = f"最大 `{nm(max_side[0])}` {max_side[1]:+.2f} dB"
    else:
        side_example = "—"
    if temp_d:
        max_temp = max(temp_d, key=lambda t: abs(t[1]))
        temp_example = f"最大 `{nm(max_temp[0])}` {max_temp[1]:+.2f} dB"
    else:
        temp_example = "—"

    # ---------- 结论
    L += [
        "## 6. 结论、原因与局限",
        "",
        "### 本轮事实（不夸大）",
        "",
        f"1. **门控通过率与原点修正**：修正前（只用残差≤8%、覆盖≤270°、弧跨≥15°）为 8/20 文件、48/240 通道；**改按真实原点 $(0,0)$ 检查后，有 {n_origin_rej} 个通道（{n_origin_rej_files} 个文件：{origin_rej_s}）的模板圆心与原点反侧**，被门控剔除，最终 **{n_gate_files}/20 文件、{total_gate_ch}/240 通道**（{gate_desc}）。其中 `yjh_15` ch3 就是你在图上发现拟合方向反了的那条：模板圆心 $C_t=(-18468,-7971)$，$R_t=2456$，相对整段弦 $g(C_t)=-2471$ 而 $g(0)=+12012$，模板本身在原点反侧。剩余 {20-n_gate_files} 个文件没有通道通过门控，只能退回无约束 LM。",
        f"2. **同侧硬约束（真实原点）**：门控通过的通道里，旧紧约束仍有 {total_side_viol}/{total_side_win} 个窗（{100*total_side_viol/max(1,total_side_win):.2f}%）落到原点反侧（集中在 `8_7` 20/43、`yjh_6` 5/43、`hqb_10` 12/344、`jm_46` 8/172）；强制拉回后门控 SNR8 均值 {np.mean(met_vals('old_tight','gated')):.2f}→{np.mean(met_vals('v2_side','gated')):.2f} dB、中位 {np.median(met_vals('old_tight','gated')):.2f}→{np.median(met_vals('v2_side','gated')):.2f} dB；逐文件变化 >0.05 dB 的只有 {side_changed_s}（{side_example}），其余不变。**同侧约束本身仍然几乎无收益，但它在门控阶段把 16 个反侧模板通道挡掉了。**",
        f"3. **时间约束**：硬上限在 {total_cap_bind}/{total_both_steps} 步（{100*total_cap_bind/max(1,total_both_steps):.1f}%）触发；步长中位 {np.mean(win_vals('old_tight','step_pct_med')):.2f}→{np.mean(win_vals('v2_both','step_pct_med')):.2f}% R_t、p90 {np.mean(win_vals('old_tight','step_pct_p90')):.1f}→{np.mean(win_vals('v2_both','step_pct_p90')):.1f}% R_t（轨迹确实更平滑）；但窗相对模板偏离 dC p90 反升（{np.mean(win_vals('old_tight','dC_pct_p90')):.1f}→{np.mean(win_vals('v2_both','dC_pct_p90')):.1f}%），门控 SNR8 均值 {np.mean(met_vals('old_tight','gated')):.2f}→{np.mean(met_vals('v2_both','gated')):.2f} dB、中位 {np.median(met_vals('old_tight','gated')):.2f}→{np.median(met_vals('v2_both','gated')):.2f} dB。逐文件：变差 {len(temp_down)} 个（{temp_down_s}），变好 {len(temp_up)} 个（{temp_up_s}），其余变化 <0.05 dB。**平滑了轨迹，但 SNR8 没有改进。**",
        f"4. **两条约束叠加**（`v2_both`）≈ 时间约束单独（`v2_temp`）：SNR8 均值 {np.mean(met_vals('v2_temp','gated')):.2f} vs {np.mean(met_vals('v2_both','gated')):.2f} dB；同侧叠加在仅时间基础上逐文件最大变化 {max((abs(d) for _, d in both_vs_temp), default=0.0):.2f} dB（{ '、'.join(f'`{nm(x)}` {d:+.2f}' for x, d in both_vs_temp if abs(d) > 0.02) or '全部 <0.02' }）。**注意**：periodicity 门控均值反而从 {np.mean(met_vals('old_tight','gated','periodicity')):.3f} 升到 {np.mean(met_vals('v2_both','gated','periodicity')):.3f}（`v2_both`），SNR8 与周期度给出相反信号——不能用单一指标宣布成功或失败。",
        "",
        "### 可能原因（下一步要验证的）",
        "",
        f"- **原点约束暴露的是模板本身的问题，不是靠窗口约束能修**：`yjh_15` ch3 的 25 s 点云只有 38° 弧、模板残差 7.7%，局部二次曲线曲率其实朝原点反侧（模板圆心与原点分处弦两侧）；强行把模板圆心压到原点同侧（固定 $R_t=2456$）残差只从 7.7% 小升到 8.1%，但若让半径自由则退化到近直线解（半径数百倍 $R_t$、真实弧跨 <1°），说明它的曲率在噪声里不可辨识，只能靠门控剔除而不是“翻过去”。全批反侧 16 通道里 13 个被强压同侧后残差升到 11–25%，说明这些模板也不该用。",
        f"- **逐窗用整段散点图的弦**：不再用逐窗 PCA 弦（短弧端点抖动会让原点/模板同侧关系在 20–50% 窗里翻转，8_7 这类会在 51% 窗触发假约束并让轨迹乱掉）；整段弦方向稳定，同侧约束在 {100*total_side_viol/max(1,total_side_win):.2f}% 的窗触发，主要处理真正越线的窗。",
        "- **时间约束的软先验尺度 κT=9.6% 太松、硬上限 25.9% 是“最大值”不是“典型值”**：软项对多数 3–5% 的步几乎无感；硬项只在少数步拍下且拍下后仍可连续多步匀速漂移，于是轨迹更愿意“沿历史走”而不回模板，|C−C_t| 的 p90 反而变大；κT/Cap 只来自 `tql_56` 一个文件，外推到别的文件不成立。",
        f"- **波形指标本身与圆心轨迹不完全一致**：SNR8 对整体低频（含呼吸/慢漂和 1/f² 下降谱）敏感，圆心小幅平滑不保证 SNR8 上升；本批门控文件通道数差异大（{gate_desc}），均值被通道数/单通道文件拉扯；只看 ≥7 通道的 {len(big_files)} 个文件（{big_desc}）：SNR8 {big_snr_old:.2f}→{big_snr_new:.2f} dB，periodicity {big_per_old:.3f}→{big_per_new:.3f}。",
        f"- **模板门控仍是瓶颈**：20 个文件只有 {n_gate_files} 个通过；其余 {20-n_gate_files} 个文件模板不成立（覆盖 360°/残差>8%/弧跨不足/模板圆心在原点反侧）。",
        "",
        "### 建议",
        "",
        "- 原点约束已改为真实 $(0,0)$ 且作为门控条件；下一步若要保留被剔除的 16 个反侧模板通道，需要先改模板拟合本身（例：模板阶段也约束圆心在原点侧、或固定半径/多通道联合拟合），不能只在窗口层硬拉——本轮强制同侧的代价已测过（13/16 残差升到 11–25%）。",
        "- 时间约束的 κT 应按文件/通道自适应（例如用上一实验的 median 或各通道自身历史步长），而不是全批一个从 `tql_56` 取来的常数。",
        "- 更本质的仍是消除规范自由度：固定半径 $R=R_t$ 只拟合圆心、或把 12 通道共享圆心联合拟合，再谈平滑/约束；否则在很平的目标函数谷里加弱约束只会改路径不改精度。",
        "- 评价上要补充不依赖 PSD 斜率的指标（局部基线之上的峰显著性、自相关峰、与参考传感器的一致性），本轮 SNR8 已出现与轨迹/周期度相反的方向。",
        "",
        "## 7. 文件与复现",
        "",
        "| 资源 | 路径 |",
        "|---|---|",
        "| 实验脚本 | `experiments/constrained_v2_study.py` |",
        "| 汇总绘图 | `experiments/constrained_v2_plots.py` |",
        "| 轨迹/整圆图 | `experiments/constrained_v2_track_plot.py`（图在 `outputs/constrained_v2_track/`） |",
        "| 原点口径修正 | 参考点由模板圆心 $C_t$ 改为真实 $(0,0)$；反侧模板门控剔除；旧输出备份 `constrained_v2_study_legacy_refCt/`、`constrained_v2_study_legacy_perwinchord/`、`constrained_v2_track_legacy_refCt/`、`constrained_v2_track_legacy_perwinchord/` |",
        "| 逐文件表 | `outputs/constrained_v2_study/metrics_by_file.csv`、`window_stats.csv`、`gate_channels.csv`、`summary.json` |",
        "| 逐文件图 | `outputs/constrained_v2_study/v2_*.png`（本页嵌入的是副本） |",
        "| 上一实验经验 | `outputs/step_fit_study/step_series_tql56.npz`、`step_stats.csv` |",
        "",
        "复现命令：",
        "",
        "```bash",
        ".venv/Scripts/python.exe experiments/constrained_v2_study.py --n 20 --seed 1798092811",
        ".venv/Scripts/python.exe experiments/constrained_v2_plots.py",
        "```",
        "",
        "## 关联",
        "",
        "- 方法/前情：[[模板圆与门控]] · [[短弧退化方向]] · [[圆拟合方法]] · [[日志 07 - 圆心轨迹与20文件对比]]",
        "- 旧批对照：[[实验批次 A（seed 1798037682）]] · [[实验批次 B（seed 1798041370）]] · [[20 文件对比总表]]",
        "- 代码与输出：[[代码与输出索引]] · [[下一步与待办]]",
        "",
    ]
    note_name = f"实验批次 C（seed {seed}）.md"
    (NOTE_DIR / note_name).write_text("\n".join(L), encoding="utf-8")
    print("wrote", NOTE_DIR / note_name, "len", len("\n".join(L)))
    print("images", len(img_names), "gate_files", n_gate_files, "gate_ch", total_gate_ch)
    print("side", total_side_viol, "/", total_side_win, "capbind", total_cap_bind, "/", total_both_steps, "global same", glob_same, "/", glob_tot)


if __name__ == "__main__":
    main()
