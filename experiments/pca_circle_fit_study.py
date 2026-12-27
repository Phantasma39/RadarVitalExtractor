"""PCA 相干合并后，整段（25 s）点云的圆拟合有没有变好？——20 文件验证 + 散点/拟合圆/圆心图。

流程（每文件，全部 25 s，不做滑窗）：
  1) 复用旧选门：25 cm ±3 bin、SNR8 最大 bin → Z[F,12]（同批次 C/D）；
  2) PCA 权重同批次 D：dZ = Z − mean(Z)；0.7–2.5 Hz 复带通 → R = (1/N)Σ dP dP^H
     → 最大特征向量 w（单位范数）；y_pca = Z @ conj(w) = Σ conj(w_m) z_m；
  3) 对 12 条单通道与 y_pca 用完全相同口径：
       整段模板圆：Kasa/Pratt 双初值 → 几何 LM（全部点）→ 圆心 c、半径 R、相对残差 resid%；
       角覆盖 cov、真实弧跨 arc、圆心与真实原点 (0,0) 同侧；
       门控通过 = resid≤8% 且 cov≤270° 且 arc≥15° 且 原点同侧；
       SNR8 / periodicity：减拟合圆心 → 相位解缠 → 位移 µm → channel_metrics（HF 30–100 Hz）；
  4) 图：
       fit_<file>.png          每文件：SNR8 最高单通道 vs PCA 的全点散点 + 拟合圆 + 圆心
       overview_pca_fit.png    20 张 PCA 散点+整段圆+圆心（4 列 × 5 行）
       overview_compare_fit.png 20 文件配对对比（单通道 vs PCA）
       summary_pca_fit.png     残差/SNR8 配对、门控通过率、残差-增益关系

用法：
  .venv/Scripts/python.exe experiments/pca_circle_fit_study.py --n 20    # 缺省种子=当前时间
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import csv
import glob
import json
import random
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

import config as cfg
import circle_fit_study as cfs
import circle_template_fit as ctf
import floor_subtract_study as fss
import constrained_v2_study as cvs
import mimo_dbf_study as mds

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PULSE_BAND = (0.7, 2.5)
NOISE_BAND = (30.0, 100.0)
GATE_RESID = 0.08
GATE_COV = 270.0
GATE_ARC = 15.0


def safe_stem(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_\-]+", "_", Path(name).stem)


def fit_one(ser: np.ndarray):
    """整段模板圆 + 门控四条件 + SNR8/periodicity。"""
    pts = ser[np.isfinite(ser)]
    tf = ctf.fit_template(pts)
    if tf is None or not (np.isfinite(tf["c"]) and np.isfinite(tf["R"]) and tf["R"] > 0):
        return None
    c, R = complex(tf["c"]), float(tf["R"])
    resid = float(tf["resid"])
    cov = float(ctf.angular_coverage_deg(pts, c))
    arc = float(cfs.arc_span_deg(pts, c))
    origin_same = bool(cvs.side_ok(cvs.chord_halfplane(pts, 0j), c))
    gate = bool((resid <= GATE_RESID) and (cov <= GATE_COV)
                and np.isfinite(arc) and (arc >= GATE_ARC) and origin_same)
    gate3 = bool((resid <= GATE_RESID) and (cov <= GATE_COV)
                 and np.isfinite(arc) and (arc >= GATE_ARC))
    disp = cfs.phase_to_um(ser - c)
    m = fss.channel_metrics(disp)
    return {
        "c": c, "R": R, "resid": resid, "cov": cov, "arc": arc,
        "origin_same": origin_same, "gate": gate, "gate3": gate3,
        "snr8_db": float(m.get("snr8_db", np.nan)),
        "periodicity": float(m.get("periodicity", np.nan)),
        "excess_rms8_um": float(m.get("excess_rms8_um", np.nan)),
        "std_um": float(np.nanstd(disp)),
        "pts": pts,
    }


def draw_panel(ax, pts: np.ndarray, res: dict, title: str, color: str, s_title: float = 9.0):
    c, R = res["c"], res["R"]
    ax.scatter(pts.real, pts.imag, s=2.2, alpha=0.28, color=color, edgecolors="none", rasterized=True)
    ax.add_patch(Circle((c.real, c.imag), R, fill=False, color="#d62728", lw=1.5, zorder=4))
    ax.scatter([c.real], [c.imag], marker="x", s=68, color="#d62728", lw=1.8, zorder=5)
    x0, x1 = float(pts.real.min()), float(pts.real.max())
    y0, y1 = float(pts.imag.min()), float(pts.imag.max())
    span = max(x1 - x0, y1 - y0, 1e-9)
    pad = 0.08 * span
    # 若圆心离点云不远，把圆心也纳入视野；太远则保持散点视野并注明
    if (x0 - span <= c.real <= x1 + span) and (y0 - span <= c.imag <= y1 + span):
        x0, x1 = min(x0, c.real), max(x1, c.real)
        y0, y1 = min(y0, c.imag), max(y1, c.imag)
        span = max(x1 - x0, y1 - y0)
        pad = 0.08 * span
        extra = ""
    else:
        extra = "  [圆心在视野外]"
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title + extra, fontsize=s_title)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.18)


def panel_title(tag: str, res: dict) -> str:
    return (f"{tag}\n残差 {res['resid']*100:.1f}%  R={res['R']:.0f}  覆盖 {res['cov']:.0f}°  "
            f"弧跨 {res['arc']:.0f}°  同侧 {'是' if res['origin_same'] else '否'}  "
            f"门控 {'过' if res['gate'] else '不过'}  SNR8 {res['snr8_db']:.1f} dB")


def process_file(path: Path, args, out_dir: Path):
    t0 = time.time()
    z, chosen_bin, warmup = ctf.load_file_selected(path, args.center_cm, args.half_width)
    z = z.astype(np.complex128)
    n, n_ch = z.shape
    for ch in range(n_ch):
        ok = np.isfinite(z[:, ch])
        if not ok.all():
            idx = np.arange(n)
            z[:, ch] = (np.interp(idx, idx[ok], z[ok, ch].real)
                        + 1j * np.interp(idx, idx[ok], z[ok, ch].imag))

    # ---- PCA 权重（与批次 D 完全一致）----
    mu = np.mean(z, axis=0)
    dZ = z - mu
    dP = mds.cbandpass(dZ, *PULSE_BAND)
    wP, VP = mds.cov_eig(dP)
    w = VP[:, 0]
    y_pca = z @ np.conj(w)
    share1 = float(wP[0] / max(wP.sum(), 1e-18))

    # ---- 12 条单通道 + PCA 各做整段圆拟合 ----
    rows = []
    fits = {}
    for ch in range(n_ch):
        r = fit_one(z[:, ch])
        fits[ch] = r
        rows.append({
            "file": path.name, "bin": chosen_bin, "kind": "ch", "ch": ch,
            "snr8_db": r["snr8_db"], "periodicity": r["periodicity"],
            "resid_pct": r["resid"] * 100.0, "R": r["R"],
            "cx": r["c"].real, "cy": r["c"].imag,
            "coverage_deg": r["cov"], "arc_span_deg": r["arc"],
            "origin_same": r["origin_same"], "gate": r["gate"], "gate3": r["gate3"],
        })
    rp = fit_one(y_pca)
    fits["pca12"] = rp
    rows.append({
        "file": path.name, "bin": chosen_bin, "kind": "pca12", "ch": -1,
        "snr8_db": rp["snr8_db"], "periodicity": rp["periodicity"],
        "resid_pct": rp["resid"] * 100.0, "R": rp["R"],
        "cx": rp["c"].real, "cy": rp["c"].imag,
        "coverage_deg": rp["cov"], "arc_span_deg": rp["arc"],
        "origin_same": rp["origin_same"], "gate": rp["gate"], "gate3": rp["gate3"],
    })

    singles = [fits[ch] for ch in range(n_ch)]
    best_ch = int(np.nanargmax([r["snr8_db"] for r in singles]))
    single_gate = int(sum(r["gate"] for r in singles))
    single_gate3 = int(sum(r["gate3"] for r in singles))
    summary = {
        "file": path.name, "stem": safe_stem(path.name), "bin": chosen_bin,
        "frames": int(n),
        "share1_pulse": share1,
        "single_best_ch": best_ch,
        "single_best_snr8_db": fits[best_ch]["snr8_db"],
        "single_best_resid_pct": fits[best_ch]["resid"] * 100.0,
        "single_best_gate": fits[best_ch]["gate"],
        "single_best_gate3": fits[best_ch]["gate3"],
        "single_med_snr8_db": float(np.nanmedian([r["snr8_db"] for r in singles])),
        "single_med_resid_pct": float(np.nanmedian([r["resid"] for r in singles]) * 100.0),
        "single_med_coverage_deg": float(np.nanmedian([r["cov"] for r in singles])),
        "single_n_gate": single_gate,
        "single_n_gate3": single_gate3,
        "pca_snr8_db": rp["snr8_db"],
        "pca_resid_pct": rp["resid"] * 100.0,
        "pca_R": rp["R"],
        "pca_cx": rp["c"].real, "pca_cy": rp["c"].imag,
        "pca_coverage_deg": rp["cov"],
        "pca_arc_span_deg": rp["arc"],
        "pca_origin_same": rp["origin_same"],
        "pca_gate": rp["gate"], "pca_gate3": rp["gate3"],
        "pca_gain_vs_best_db": rp["snr8_db"] - fits[best_ch]["snr8_db"],
        "pca_minus_best_resid_pct": (rp["resid"] - fits[best_ch]["resid"]) * 100.0,
        "pca_minus_med_resid_pct": (rp["resid"] - float(np.nanmedian([r["resid"] for r in singles]))) * 100.0,
        "elapsed_s": round(time.time() - t0, 2),
    }

    # ---- 单文件图：最佳单通道 vs PCA ----
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.0), constrained_layout=True)
    title_top = (f"{path.name}  bin{chosen_bin}（{chosen_bin * cfg.RANGE_STEP_M * 100:.0f} cm）  "
                 f"frames={n}  PCA 首特征占比={share1*100:.0f}%")
    draw_panel(axes[0], fits[best_ch]["pts"], fits[best_ch],
               panel_title(f"单通道 ch{best_ch}（SNR8 最高的单通道）", fits[best_ch]), "#7a7a7a", 9.2)
    draw_panel(axes[1], rp["pts"], rp,
               panel_title(f"PCA12 合成（12 通道相干合并）", rp), "#1f77b4", 9.2)
    fig.suptitle(title_top, fontsize=11.5)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#7a7a7a", markersize=5, label="全部点（每帧 1 点，25 s 不抽样）"),
        Line2D([0], [0], color="#d62728", lw=1.5, label="整段拟合圆（全部点几何 LM）"),
        Line2D([0], [0], marker="x", color="none", markeredgecolor="#d62728", markersize=8, label="整段拟合圆心"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.savefig(out_dir / f"fit_{summary['stem']}.png", dpi=140)
    plt.close(fig)

    print(f"[done] {path.name[:32]:32s} bin{chosen_bin}  "
          f"best ch{best_ch}: resid={fits[best_ch]['resid']*100:5.1f}% SNR={fits[best_ch]['snr8_db']:5.1f}  |  "
          f"PCA: resid={rp['resid']*100:5.1f}% SNR={rp['snr8_db']:5.1f}  "
          f"cov={rp['cov']:3.0f}° arc={rp['arc']:3.0f}° gate={rp['gate']}  "
          f"({summary['elapsed_s']}s)")
    return rows, summary, fits, rp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None, help="缺省=当前时间（秒）")
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--out-dir", default="outputs/pca_circle_fit_study")
    args = ap.parse_args()

    fss.HF_BAND = NOISE_BAND
    seed = args.seed if args.seed is not None else int(time.time())
    rng = np.random.default_rng(seed)
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"seed={seed}  n={len(chosen)}  center={args.center_cm} cm ±{args.half_width} bin  "
          f"25 s 全段；PCA 脉搏带 {PULSE_BAND} Hz；门控 resid≤8% cov≤270° arc≥15° 原点同侧")
    for p in chosen:
        print("  -", p.name)

    t0 = time.time()
    all_rows, all_sum = [], []
    store = {}
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        rows, sm, fits, rp = process_file(p, args, out_dir)
        all_rows.extend(rows)
        all_sum.append(sm)
        store[sm["file"]] = {"stem": sm["stem"], "legend": sm, "fits": fits, "rp": rp}

    # ---------------- CSV / JSON ----------------
    with open(out_dir / "pca_fit_channels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    with open(out_dir / "pca_fit_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_sum[0].keys()))
        w.writeheader(); w.writerows(all_sum)

    def arr(key):
        return np.array([float(s[key]) for s in all_sum], dtype=float)

    n_ch_total = len(all_sum) * cfg.NUM_TX * cfg.NUM_RX
    stats = {
        "seed": seed, "n_files": len(all_sum),
        "single_channels_total": n_ch_total,
        "single_resid_pct_med": float(np.nanmedian([r["resid_pct"] for r in all_rows if r["kind"] == "ch"])),
        "single_gate_n": int(sum(r["gate"] for r in all_rows if r["kind"] == "ch")),
        "single_gate3_n": int(sum(r["gate3"] for r in all_rows if r["kind"] == "ch")),
        "single_best_resid_pct_med": float(np.nanmedian(arr("single_best_resid_pct"))),
        "single_med_resid_pct_med": float(np.nanmedian(arr("single_med_resid_pct"))),
        "pca_resid_pct_med": float(np.nanmedian(arr("pca_resid_pct"))),
        "pca_resid_pct_mean": float(np.nanmean(arr("pca_resid_pct"))),
        "pca_gate_n": int(sum(bool(s["pca_gate"]) for s in all_sum)),
        "pca_gate3_n": int(sum(bool(s["pca_gate3"]) for s in all_sum)),
        "pca_resid_better_than_best_n": int(np.sum(arr("pca_resid_pct") < arr("single_best_resid_pct"))),
        "pca_resid_better_than_med_n": int(np.sum(arr("pca_resid_pct") < arr("single_med_resid_pct"))),
        "pca_minus_best_resid_pct_med": float(np.nanmedian(arr("pca_minus_best_resid_pct"))),
        "pca_minus_med_resid_pct_med": float(np.nanmedian(arr("pca_minus_med_resid_pct"))),
        "pca_gain_vs_best_db_med": float(np.nanmedian(arr("pca_gain_vs_best_db"))),
        "pca_gain_vs_best_db_mean": float(np.nanmean(arr("pca_gain_vs_best_db"))),
        "pca_cov_med": float(np.nanmedian(arr("pca_coverage_deg"))),
        "single_cov_med": float(np.nanmedian(arr("single_med_coverage_deg"))),
        "pca_arc_med": float(np.nanmedian(arr("pca_arc_span_deg"))),
        "pca_R_med": float(np.nanmedian(arr("pca_R"))),
        "pca_origin_same_n": int(sum(bool(s["pca_origin_same"]) for s in all_sum)),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"config": {"seed": seed, "n_files": len(all_sum), "center_cm": args.center_cm,
                              "half_width": args.half_width, "pulse_band": list(PULSE_BAND),
                              "noise_band": list(NOISE_BAND),
                              "files": [s["file"] for s in all_sum]},
                   "stats": stats, "per_file": all_sum,
                   "per_series": all_rows}, fh, ensure_ascii=False, indent=2)
    with open(out_dir / "summary_text.txt", "w", encoding="utf-8") as fh:
        fh.write(f"seed={seed} n={len(all_sum)}\n")
        for k, v in stats.items():
            fh.write(f"{k}={v}\n")

    print("\n===== 汇总 =====")
    for k, v in stats.items():
        print(f"  {k:34s} {v}")

    # ---------------- 图 1：20 张 PCA 散点 + 整段圆 ----------------
    files_order = [s["file"] for s in all_sum]
    nf = len(files_order)
    ncol = 4
    nrow = int(np.ceil(nf / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 4.3 * nrow), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, f in enumerate(files_order):
        ax = axes[i // ncol, i % ncol]
        sm = store[f]["legend"]; rp = store[f]["rp"]
        short = f.replace("adc_data_Raw_", "").replace(".bin", "")
        draw_panel(ax, rp["pts"], rp,
                   f"{short}  PCA12  bin{sm['bin']}\n残差 {rp['resid']*100:.1f}%  覆盖 {rp['cov']:.0f}°  "
                   f"弧跨 {rp['arc']:.0f}°  SNR8 {rp['snr8_db']:.0f} dB  "
                   f"{'门控过' if rp['gate'] else '门控不过'}",
                   "#1f77b4", 8.3)
    for i in range(nf, nrow * ncol):
        axes[i // ncol, i % ncol].set_visible(False)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1f77b4", markersize=5, label="PCA12 合成后全部点（25 s，每帧 1 点）"),
        Line2D([0], [0], color="#d62728", lw=1.5, label="整段拟合圆（全部点几何 LM）"),
        Line2D([0], [0], marker="x", color="none", markeredgecolor="#d62728", markersize=8, label="整段拟合圆心"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=10, frameon=False)
    fig.suptitle(f"PCA12 合成后的 I/Q 散点 + 整段拟合圆与圆心（seed {seed}，{nf} 个随机文件，25 cm ±3 bin 选门）", fontsize=13)
    fig.savefig(out_dir / "overview_pca_fit.png", dpi=110)
    plt.close(fig)

    # ---------------- 图 2：20 文件配对对比（单通道 best vs PCA） ----------------
    nrow2 = int(np.ceil(nf / 2))
    fig, axes = plt.subplots(nrow2, 4, figsize=(17.6, 2.9 * nrow2), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, f in enumerate(files_order):
        r0 = i % nrow2
        c0 = 2 * (i // nrow2)
        sm = store[f]["legend"]; fits = store[f]["fits"]; rp = store[f]["rp"]
        best = fits[sm["single_best_ch"]]
        short = f.replace("adc_data_Raw_", "").replace(".bin", "")
        draw_panel(axes[r0, c0], best["pts"], best,
                   panel_title(f"{short} 单通道 ch{sm['single_best_ch']}", best), "#7a7a7a", 7.6)
        draw_panel(axes[r0, c0 + 1], rp["pts"], rp,
                   panel_title(f"{short} PCA12", rp), "#1f77b4", 7.6)
    fig.suptitle(f"逐文件配对：SNR8 最高单通道（左） vs PCA12（右）（seed {seed}，{nf} 文件）", fontsize=13)
    fig.savefig(out_dir / "overview_compare_fit.png", dpi=105)
    plt.close(fig)

    # ---------------- 图 3：汇总统计 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)
    sb = arr("single_best_resid_pct"); pc = arr("pca_resid_pct")
    smed = arr("single_med_resid_pct")

    ax = axes[0, 0]
    for i in range(nf):
        ax.plot([0, 1], [sb[i], pc[i]], color="#999999", lw=0.8, alpha=0.6)
    ax.scatter(np.zeros(nf), sb, s=26, color="#7a7a7a", zorder=3, label="单通道 best")
    ax.scatter(np.ones(nf), pc, s=26, color="#1f77b4", zorder=3, label="PCA12")
    ax.scatter([-0.15] * nf, smed, s=12, color="#c9c9c9", zorder=2)
    ax.plot([-0.15, -0.15], [np.nanmin(smed), np.nanmax(smed)], color="#c9c9c9", lw=1)
    ax.hlines(np.nanmedian(sb), -0.15, 0.15, color="#333333", lw=1.6)
    ax.hlines(np.nanmedian(pc), 0.85, 1.15, color="#1f77b4", lw=1.6)
    ax.set_xticks([-0.15, 0, 1]); ax.set_xticklabels(["单通道 12 条中位", "单通道 best", "PCA12"], fontsize=9)
    ax.set_ylabel("整段圆拟合相对残差 (%)"); ax.set_title("残差配对（越低越像单圆；每条线=1 文件）", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    gain = arr("pca_gain_vs_best_db")
    sbs = arr("single_best_snr8_db"); pcs = arr("pca_snr8_db")
    for i in range(nf):
        ax.plot([0, 1], [sbs[i], pcs[i]], color="#999999", lw=0.8, alpha=0.6)
    ax.scatter(np.zeros(nf), sbs, s=26, color="#7a7a7a")
    ax.scatter(np.ones(nf), pcs, s=26, color="#1f77b4")
    ax.hlines(np.nanmedian(sbs), -0.15, 0.15, color="#333333", lw=1.6)
    ax.hlines(np.nanmedian(pcs), 0.85, 1.15, color="#1f77b4", lw=1.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["单通道 best", "PCA12"], fontsize=9)
    ax.set_ylabel("SNR8 (dB)"); ax.set_title(f"SNR8 配对（中位增益 {np.nanmedian(gain):+.2f} dB）", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    labels = ["单通道 12 条合计\n(4 条件门控)", "PCA12\n(4 条件门控)", "单通道 12 条合计\n(不含同侧)", "PCA12\n(不含同侧)"]
    vals = [stats["single_gate_n"] * 100.0 / n_ch_total, stats["pca_gate_n"] * 100.0 / nf,
            stats["single_gate3_n"] * 100.0 / n_ch_total, stats["pca_gate3_n"] * 100.0 / nf]
    colors = ["#9e9e9e", "#1f77b4", "#c9c9c9", "#7fb3d5"]
    bars = ax.bar(range(4), vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 110); ax.set_ylabel("门控通过率 (%)")
    ax.set_title(f"门控通过率（单通道 {stats['single_gate_n']}/{n_ch_total}；PCA {stats['pca_gate_n']}/{nf}）", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    ax.scatter(sb, pc, s=34, color="#1f77b4", alpha=0.8, zorder=3)
    lim = max(np.nanmax(sb), np.nanmax(pc)) * 1.08
    ax.plot([0, lim], [0, lim], ls="--", color="#999999", lw=1, label="残差相同")
    for i, f in enumerate(files_order):
        if pc[i] > sb[i]:
            short = f.replace("adc_data_Raw_", "").replace(".bin", "")
            ax.annotate(short, (sb[i], pc[i]), textcoords="offset points", xytext=(4, 3), fontsize=7, color="#555555")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("单通道 best 残差 (%)"); ax.set_ylabel("PCA12 残差 (%)")
    ax.set_title(f"PCA 残差是否更低（{stats['pca_resid_better_than_best_n']}/{nf} 文件下降）", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle(f"PCA 合并前后整段圆拟合质量对比（seed {seed}，{nf} 文件）", fontsize=12.5)
    fig.savefig(out_dir / "summary_pca_fit.png", dpi=140)
    plt.close(fig)

    print(f"\n输出: {out_dir}  总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
