"""模板圆实验：对每张散点图（每文件 × 12 通道，全部点、不抽样）拟合一个整段“模板圆”，
并统计滑窗几何 LM 圆（未加约束）相对模板圆在圆心、半径上偏离多少。

目的：
  1) 看整段全部点拟合出来的模板圆效果如何（每通道一张散点+模板圆，3×4 网格）；
  2) 给“每窗圆受模板圆约束”的想法提供数据：模板半径/圆心与每窗的差有多大，
     用来决定约束阈值怎么定。本脚本不施加任何约束。

模板拟合：先用 Kasa 与 Pratt 两种闭式解各给初值，再做几何 LM，取代价最小者；
同时算一个 Huber 几何拟合作鲁棒性对照（仅记录在 CSV 里）。
每窗：窗长 4 s、步长 0.5 s，几何 LM（与 circle_fit_study 相同）。
偏离指标（以模板半径为归一）：
    dR/R_t  = (R_k - R_t) / R_t
    dC/R_t  = |C_k - C_t| / R_t

随机抽样种子默认取当前时间（每次运行不同，会打印并写入 JSON）。

用法：
    .venv/Scripts/python.exe rebuild/circle_template_fit.py --n 3
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

import config as cfg
import core
import io_bin
import bin_selection_study as bss
import floor_subtract_study as fss
import iq_constellation as iqc
import circle_fit_study as cfs

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N_CH = cfg.NUM_TX * cfg.NUM_RX


def angular_coverage_deg(pts: np.ndarray, c: complex, nb: int = 36) -> float:
    """点云绕圆心的角度占用率：按 10° 分格，看占了多大弧（团状噪声会铺满 360°）。"""
    if len(pts) == 0:
        return np.nan
    ang = np.angle(pts - c)
    idx = np.floor((ang + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    occ = np.bincount(idx, minlength=nb) > 0
    if occ.all():
        return 360.0
    ext = np.concatenate([occ, occ])
    cur = best = 0
    for v in ext:
        if not v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    gap = min(best, nb)
    return float((nb - gap) * 360.0 / nb)


def fit_template(pts: np.ndarray):
    """整段模板圆：Kasa/Pratt 各作初值 → 几何 LM，取几何代价最小者。"""
    best = None
    for init in ("kasa", "pratt"):
        try:
            c0, r0 = cfs.fit_method(pts, init, None)
            c, r = cfs.fit_geom(pts, c0=c0, R0=r0, loss="linear")
        except Exception:
            continue
        if not (np.isfinite(c) and np.isfinite(r) and r > 0):
            continue
        res = np.abs(pts - c) - r
        cost = float(np.mean(res * res))
        if best is None or cost < best[0]:
            best = (cost, c, r)
    if best is None:
        return None
    _, c, r = best
    resid = float(np.sqrt(np.mean((np.abs(pts - c) - r) ** 2)) / r)
    # 鲁棒对照（仅记录）
    try:
        c0, r0 = cfs.fit_method(pts, "pratt", None)
        ch, rh = cfs.fit_geom(pts, c0=c0, R0=r0, loss="soft_l1", f_scale=0.02 * max(r0, 1e-9))
        resid_h = float(np.sqrt(np.mean((np.abs(pts - ch) - rh) ** 2)) / rh)
    except Exception:
        ch, rh, resid_h = (np.nan + 1j * np.nan), np.nan, np.nan
    return {"c": c, "R": r, "resid": resid, "resid_huber": resid_h, "c_huber": ch, "R_huber": rh}


def load_file_selected(path: Path, center_cm: float, half_width: int):
    warmup, _ = io_bin.detect_warmup(path)
    n = cfg.NUM_FRAMES - warmup
    center_bin = int(round(center_cm / (cfg.RANGE_STEP_M * 100)))
    bins = bss.candidate_bins(center_bin, half_width)
    cube, valid = bss.load_candidate_cube(path, warmup, n, bins)
    disp_raw = np.empty((n, cfg.NUM_TX, cfg.NUM_RX, len(bins)), dtype=np.float64)
    for j in range(len(bins)):
        d, _ = core.displacement_series(cube[..., j], valid, method="phase")
        disp_raw[..., j] = d
    metrics = fss.segment_bin_metrics(disp_raw, cube, valid, 0, n)
    sel_idx = fss.argmax_idx(metrics, "rho8")
    z = iqc.rangebin_channel_series(cube, valid, sel_idx).astype(np.complex128)
    return z, bins[sel_idx], warmup


def process_file(path: Path, args, out_dir: Path, rng: np.random.Generator):
    t0 = time.time()
    z, chosen_bin, warmup = load_file_selected(path, args.center_cm, args.half_width)
    n, n_ch = z.shape
    win = int(round(args.win_s * cfg.FRAME_RATE))
    step = int(round(args.step_s * cfg.FRAME_RATE))
    starts = cfs.make_starts(n, win, step)
    t_nodes = starts + (win - 1) / 2.0

    rows = []
    grid_data = {}
    for ch in range(n_ch):
        zc = z[:, ch]
        pts = zc[np.isfinite(zc)]
        tf = fit_template(pts)
        if tf is None:
            continue
        c_t, R_t = tf["c"], float(tf["R"])
        cov_t = angular_coverage_deg(pts, c_t)

        # 滑窗几何 LM（不加约束）
        C_w, R_w, cov_w, resn_w = cfs.sliding_window_fit(zc, starts, win, "lm", rng)
        ok = np.isfinite(C_w) & np.isfinite(R_w) & (R_w > 0)
        dR = (R_w[ok] - R_t) / R_t
        dC = np.abs(C_w[ok] - c_t) / R_t
        within = float(np.mean((np.abs(dR) <= 0.10) & (dC <= 0.10))) if ok.any() else np.nan

        rows.append({
            "file": path.name, "bin": chosen_bin, "ch": ch,
            "tx": ch // cfg.NUM_RX, "rx": ch % cfg.NUM_RX,
            "n_points": int(len(pts)),
            "cx_t": float(c_t.real), "cy_t": float(c_t.imag), "R_t": float(R_t),
            "template_resid_pct": float(tf["resid"] * 100.0),
            "huber_R_t": float(tf["R_huber"]) if np.isfinite(tf["R_huber"]) else np.nan,
            "huber_resid_pct": float(tf["resid_huber"] * 100.0) if np.isfinite(tf["resid_huber"]) else np.nan,
            "coverage_deg": float(cov_t),
            "n_win_ok": int(ok.sum()),
            "dR_pct_med": float(np.median(dR) * 100.0) if ok.any() else np.nan,
            "dR_pct_absmed": float(np.median(np.abs(dR)) * 100.0) if ok.any() else np.nan,
            "dR_pct_p90": float(np.percentile(np.abs(dR), 90) * 100.0) if ok.any() else np.nan,
            "dC_R_pct_med": float(np.median(dC) * 100.0) if ok.any() else np.nan,
            "dC_R_pct_p90": float(np.percentile(dC, 90) * 100.0) if ok.any() else np.nan,
            "frac_within_10pct": within,
            "win_resid_pct_med": float(np.nanmedian(resn_w) * 100.0),
            "win_span_deg_med": float(np.nanmedian(cov_w)),
        })
        grid_data[ch] = {"pts": pts, "tf": tf, "C_w": C_w[ok], "dR": dR, "dC": dC}

    # ---------- 图 1：12 通道散点（全部点）+ 模板圆 ----------
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 12.6), constrained_layout=True)
    for ch, ax in enumerate(axes.ravel()):
        if ch not in grid_data:
            ax.set_visible(False)
            continue
        gd = grid_data[ch]
        pts, tf = gd["pts"], gd["tf"]
        r = next(x for x in rows if x["ch"] == ch)
        ax.scatter(pts.real, pts.imag, s=1.2, alpha=0.30, color="#8a8a8a", edgecolors="none", rasterized=True)
        ax.add_patch(Circle((tf["c"].real, tf["c"].imag), tf["R"], fill=False,
                            color="#d62728", lw=1.4, zorder=4))
        ax.scatter([tf["c"].real], [tf["c"].imag], marker="x", s=64, color="#d62728",
                   lw=1.8, zorder=5)
        ax.scatter(gd["C_w"].real, gd["C_w"].imag, s=9, color="#ff9800",
                   edgecolors="none", alpha=0.85, zorder=3)
        pad = 0.06 * max(np.ptp(pts.real), np.ptp(pts.imag))
        ax.set_xlim(pts.real.min() - pad, pts.real.max() + pad)
        ax.set_ylim(pts.imag.min() - pad, pts.imag.max() + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"ch{ch} (TX{ch // cfg.NUM_RX}×RX{ch % cfg.NUM_RX})  "
                     f"R={r['R_t']:.0f}  残差={r['template_resid_pct']:.1f}%  "
                     f"覆盖={r['coverage_deg']:.0f}°", fontsize=8.5)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.2)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#8a8a8a", markersize=5, label="全部点（每帧 1 点，不抽样）"),
        Line2D([0], [0], color="#d62728", lw=1.4, label="模板圆（整段全部点，Kasa/Pratt 初值→几何 LM）"),
        Line2D([0], [0], marker="x", color="none", markeredgecolor="#d62728", markersize=8, label="模板圆心"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#ff9800", markersize=5, label="滑窗 LM 圆心（未约束）"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"{path.name}  bin {chosen_bin} ({chosen_bin * cfg.RANGE_STEP_M * 100:.1f} cm)："
                 f"12 通道全部点云 + 整段模板圆", fontsize=12)
    fig.savefig(out_dir / f"template_{path.stem}.png", dpi=150)
    plt.close(fig)

    # ---------- 图 2：每窗 LM 圆相对模板的偏离（箱线图，12 通道） ----------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), constrained_layout=True)
    for ax, key, ylab, title in [
        (axes[0], "dR", "|R窗 − R模板| / R模板 (%)", "半径相对模板的偏离"),
        (axes[1], "dC", "|C窗 − C模板| / R模板 (%)", "圆心相对模板的偏离"),
    ]:
        data = [np.abs(grid_data[ch][key]) * 100.0 for ch in range(n_ch) if ch in grid_data]
        bp = ax.boxplot(data, patch_artist=True, showfliers=True,
                        flierprops=dict(marker=".", markersize=2, alpha=0.4),
                        medianprops=dict(color="#c62828", lw=1.4))
        for patch in bp["boxes"]:
            patch.set_facecolor("#bbdefb")
            patch.set_edgecolor("#555555")
        ax.set_xticks(np.arange(1, len(data) + 1))
        ax.set_xticklabels([f"ch{ch}" for ch in range(n_ch) if ch in grid_data], fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        ax.set_yscale("symlog", linthresh=10.0)
        ax.grid(axis="y", alpha=0.3, which="both")
    fig.suptitle(f"{path.name}  bin {chosen_bin}：每窗几何 LM 圆 vs 整段模板圆"
                 f"（每箱 43 窗，未加约束；纵轴对数）", fontsize=11)
    fig.savefig(out_dir / f"template_dev_{path.stem}.png", dpi=150)
    plt.close(fig)

    print(f"[done] {path.name[:32]:32s} bin{chosen_bin} frames={n} "
          f"({time.time() - t0:.1f}s)")
    for r in rows:
        print(f"   ch{r['ch']:2d}  R_t={r['R_t']:9.0f}  模板残差={r['template_resid_pct']:5.1f}%  "
              f"覆盖={r['coverage_deg']:4.0f}°  |ΔR|中位={r['dR_pct_absmed']:5.1f}% p90={r['dR_pct_p90']:5.1f}%  "
              f"|ΔC|/R中位={r['dC_R_pct_med']:5.1f}% p90={r['dC_R_pct_p90']:5.1f}%  "
              f"≤10%窗占比={r['frac_within_10pct']:.0%}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None, help="缺省=当前时间（秒）")
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--win-s", type=float, default=4.0)
    ap.add_argument("--step-s", type=float, default=0.5)
    ap.add_argument("--out-dir", default="rebuild/outputs/circle_template_fit")
    args = ap.parse_args()

    fss.HF_BAND = (30.0, 100.0)
    seed = args.seed if args.seed is not None else int(time.time())
    rng = np.random.default_rng(seed)
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"seed={seed}（当前时间）  文件数={len(chosen)}  候选窗 {args.center_cm:g} cm ±{args.half_width} bin  "
          f"窗 {args.win_s:g}s/{args.step_s:g}s；底噪带 30–100 Hz")
    for p in chosen:
        print("  -", p.name)

    t0 = time.time()
    all_rows = []
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        all_rows.extend(process_file(p, args, out_dir, rng))

    # CSV / JSON
    with open(out_dir / "template_channels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    summary = {
        "config": {"seed": seed, "n_files": len(chosen), "center_cm": args.center_cm,
                   "half_width": args.half_width, "win_s": args.win_s, "step_s": args.step_s,
                   "methods": "template: Kasa/Pratt init -> geometric LM on all points; "
                              "sliding: geometric LM per 4s window (unconstrained)",
                   "files": [p.name for p in chosen]},
        "per_channel": all_rows,
        "medians": {
            "template_resid_pct": float(np.nanmedian([r["template_resid_pct"] for r in all_rows])),
            "coverage_deg": float(np.nanmedian([r["coverage_deg"] for r in all_rows])),
            "dR_pct_absmed": float(np.nanmedian([r["dR_pct_absmed"] for r in all_rows])),
            "dC_R_pct_med": float(np.nanmedian([r["dC_R_pct_med"] for r in all_rows])),
            "frac_within_10pct": float(np.nanmedian([r["frac_within_10pct"] for r in all_rows])),
        },
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n===== 汇总（所有文件×12 通道的中位数） =====")
    for k, v in summary["medians"].items():
        print(f"  {k:22s} {v:.3f}")
    print(f"\n输出: {out_dir}  总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
