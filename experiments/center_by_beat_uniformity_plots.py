"""实验设计 J 出图：配对指标、剂量-响应、J 地形、圆心位移、处理前后波形、R 扫描。"""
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
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
import circle_template_fit as ctf
import dynamic_center_demod_study as dcd
import center_by_beat_uniformity_study as au

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def f(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def paired(ax, a, b, title, ylabel):
    x = np.arange(len(a))
    for i in range(len(a)):
        ax.plot([0, 1], [a[i], b[i]], color="#9e9e9e", lw=0.8, alpha=0.7)
    ax.scatter(np.zeros(len(a)), a, color="#1f77b4", s=22, zorder=3, label="free")
    ax.scatter(np.ones(len(b)), b, color="#d62728", s=22, zorder=3, label="AU_fixR")
    ax.plot([-0.2, 0.2], [np.nanmedian(a)] * 2, color="#1f77b4", lw=2)
    ax.plot([0.8, 1.2], [np.nanmedian(b)] * 2, color="#d62728", lw=2)
    ax.set_xticks([0, 1], ["free", "AU_fixR"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25, axis="y")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs/center_by_beat_uniformity")
    ap.add_argument("--wave-files", default="auto")
    args = ap.parse_args()
    od = Path(args.out_dir)
    rows = read_csv(od / "au_files.csv")
    dose = read_csv(od / "au_dose_response.csv")
    variants = read_csv(od / "au_variants.csv")
    stem2file = {r["stem"]: r["file"] for r in rows}

    # ---------------- 配对指标 ----------------
    cv0 = np.array([f(r["cv0_robust"]) * 100 for r in rows])
    cv1 = np.array([f(r["cv_au_robust"]) * 100 for r in rows])
    h0 = np.array([f(r["holdout_base_cv"]) * 100 for r in rows])
    h1 = np.array([f(r["holdout_au_cv"]) * 100 for r in rows])
    s0 = np.array([f(r["snr8_0"]) for r in rows])
    s1 = np.array([f(r["snr8_au"]) for r in rows])
    red = (cv0 - cv1) / np.maximum(cv0, 1e-9) * 100
    hred = (h0 - h1) / np.maximum(h0, 1e-9) * 100

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    paired(axes[0], cv0, cv1,
           f"每搏 robust CV（全段） 中位 {np.nanmedian(cv0):.1f}→{np.nanmedian(cv1):.1f}%，"
           f"中位降 {np.nanmedian(red):.1f}%", "robust CV (%)")
    paired(axes[1], h0, h1,
           f"奇偶搏 holdout CV 中位 {np.nanmedian(h0):.1f}→{np.nanmedian(h1):.1f}%，"
           f"中位变化 {np.nanmedian(hred):+.1f}%", "holdout 测试搏 robust CV (%)")
    paired(axes[2], s0, s1, f"SNR8 中位 {np.nanmedian(s0):.1f}→{np.nanmedian(s1):.1f} dB，"
                            f"均值变化 {np.nanmean(s1-s0):+.2f} dB", "SNR8 (dB)")
    axes[0].legend(fontsize=8)
    fig.suptitle("实验设计 J · 20 文件配对：AU-fixR vs 自由拟合圆心（批次 H）", fontsize=12)
    fig.savefig(od / "au_paired_metrics.png", dpi=140)
    plt.close(fig)

    # ---------------- 剂量-响应 ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    ds = sorted(set(round(f(r["d_frac"]), 3) for r in dose))
    for ax, dirname, title in ((axes[0], "radial", "径向（沿圆心→点云方向）"),
                               (axes[1], "tangential", "切向（垂直）")):
        for st in sorted(set(r["stem"] for r in dose)):
            vals = {}
            for r in dose:
                if r["stem"] == st and r["dir"] == dirname:
                    v = f(r["robust_cv"])
                    if np.isfinite(v):
                        vals[round(f(r["d_frac"]), 3)] = v * 100
            xs = sorted(vals)
            if xs:
                ax.plot(xs, [vals[x] for x in xs], color="#9e9e9e", lw=0.8, alpha=0.45)
        med = []
        for d in ds:
            v = [f(r["robust_cv"]) * 100 for r in dose if r["dir"] == dirname
                 and abs(f(r["d_frac"]) - d) < 1e-6 and np.isfinite(f(r["robust_cv"]))]
            med.append(np.nanmedian(v) if v else np.nan)
        ax.plot(ds, med, color="#d62728", lw=2.2, marker="o", label="20 文件中位")
        ax.axvline(0, color="k", lw=0.8, ls="--")
        ax.axhline(np.nanmedian([f(r["robust_cv"]) * 100 for r in dose if r["dir"] == dirname
                                 and abs(f(r["d_frac"])) < 1e-6]), color="k", lw=0.6, ls=":")
        ax.set_xlabel("人为圆心偏移 d / R0")
        ax.set_ylabel("每搏 robust CV (%)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("剂量–响应：把自由拟合圆心人为挪开 ±0.4R0，每搏高度 CV 怎么变？（灰=各文件）", fontsize=11)
    fig.savefig(od / "au_dose_response.png", dpi=140)
    plt.close(fig)

    # ---------------- J 地形图（3 个代表文件） ----------------
    order = np.argsort(hred)  # 最小→最大 holdout 改善
    picks = []
    for idx in (order[0], order[len(order) // 2], order[-1]):
        picks.append(rows[idx])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for ax, r in zip(axes, picks):
        stem = r["stem"]
        p = od / "landscapes" / f"land_{stem}.npz"
        if not p.exists():
            ax.text(0.5, 0.5, "no landscape", ha="center")
            continue
        d = np.load(p)
        radii = d["radii"]; thetas = np.rad2deg(d["thetas"]); J = d["Jmap"]
        R0 = f(r["R0"])
        Z = J.copy(); Z[Z > 1e5] = np.nan
        vmax = np.nanpercentile(Z, 90) if np.isfinite(Z).any() else 1
        vmin = np.nanpercentile(Z, 5) if np.isfinite(Z).any() else 0
        pc = ax.pcolormesh(thetas, radii / R0 * 100, Z.T, shading="auto", cmap="viridis_r",
                           vmin=vmin, vmax=vmax)
        c = complex(f(r["c_au_real"]), f(r["c_au_imag"]))
        c0 = complex(f(r["c0_real"]), f(r["c0_imag"]))
        dcr = abs(c - c0) / R0 * 100
        ang = np.rad2deg(np.angle(c - c0)) % 360
        ax.plot([ang], [dcr], marker="*", ms=14, color="red", mec="white", label="AU 最优点")
        ax.plot([], [], "ro", ms=3)
        ax.set_xlabel("偏移方向角 (°)")
        ax.set_ylabel("距 c0 距离 (% R0)")
        cvr = (f(r["cv0_robust"]) - f(r["cv_au_robust"])) / max(f(r["cv0_robust"]), 1e-9) * 100
        hr = (f(r["holdout_base_cv"]) - f(r["holdout_au_cv"])) / max(f(r["holdout_base_cv"]), 1e-9) * 100
        ax.set_title(f"{stem[:24]}\n全段CV降 {cvr:.1f}% · holdout {hr:+.1f}%", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("J(c) 目标地形（越小越好，红★=AU 最优圆心；批次 H）", fontsize=11)
    fig.savefig(od / "au_landscape.png", dpi=140)
    plt.close(fig)

    # ---------------- 圆心位移向量 ----------------
    n = len(rows)
    ncol = 5; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.0 * nrow), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    lim = 1.0
    for ax, r in zip(axes, rows):
        dx = f(r["shift_rad_pct_R0"]) / 100
        dy = f(r["shift_tan_pct_R0"]) / 100
        # 注意：rad/tan 是相对 u 的分量，这里按 (rad,tan) 画到局部坐标
        ax.arrow(0, 0, dx, dy, head_width=0.04, head_length=0.06, color="#d62728", length_includes_head=True)
        ax.plot(0, 0, "bo", ms=4)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.axhline(0, color="k", lw=0.4); ax.axvline(0, color="k", lw=0.4)
        ax.set_aspect("equal")
        ax.set_title(f"{r['stem'][:20]}\nΔ={f(r['shift_pct_R0']):.0f}%R0 "
                     f"({f(r['shift_rad_pct_R0']):+.0f} 径/{f(r['shift_tan_pct_R0']):+.0f} 切)", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("AU 圆心相对自由拟合圆心的位移（横=径向，纵=切向，单位 R0；蓝点=c0）", fontsize=11)
    fig.savefig(od / "au_center_shifts.png", dpi=130)
    plt.close(fig)

    # ---------------- R 扫描 ----------------
    R0_stem = {r["stem"]: f(r["R0"]) for r in rows}
    ratios = sorted(set(round(f(x["R_used"]) / max(R0_stem.get(x["stem"], 1.0), 1e-9), 3)
                      for x in variants if str(x["method"]).startswith("AU_R") and "joint" not in x["method"]))
    fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    for st in sorted(set(r["stem"] for r in variants)):
        xs, ys = [], []
        R0 = R0_stem.get(st, 1.0)
        for rr in ratios:
            m = [x for x in variants if x["stem"] == st and x["method"] == f"AU_R{rr:g}"
                 and abs(f(x["R_used"]) - rr * R0) < 1e-3]
            if m:
                xs.append(rr); ys.append(f(m[0]["robust_cv"]) * 100)
        if xs:
            ax.plot(xs, ys, color="#9e9e9e", lw=0.8, alpha=0.6)
    med = []
    for rr in ratios:
        v = []
        for r in rows:
            R0 = f(r["R0"])
            m = [x for x in variants if x["stem"] == r["stem"] and x["method"] == f"AU_R{rr:g}"
                 and abs(f(x["R_used"]) - rr * R0) < 1e-3]
            if m:
                v.append(f(m[0]["robust_cv"]) * 100)
        med.append(np.nanmedian(v) if v else np.nan)
    ax.plot(ratios, med, color="#d62728", lw=2.2, marker="o", label="20 文件中位")
    ax.set_xlabel("固定半径 R / R0")
    ax.set_ylabel("每搏 robust CV (%)")
    ax.set_title("半径先验敏感性：R 取 0.7–1.3 R0 各固定后反推圆心")
    ax.grid(alpha=0.25); ax.legend()
    fig.savefig(od / "au_rscan.png", dpi=140)
    plt.close(fig)

    # ---------------- 处理前后波形（重读 3 文件） ----------------
    if args.wave_files == "auto":
        wf = [picks[2]["file"], picks[1]["file"], picks[0]["file"]]  # 最好→中→最差 holdout
    else:
        wf = args.wave_files.split(",")
    fig, axes = plt.subplots(len(wf), 1, figsize=(12, 3.3 * len(wf)), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, fn in zip(axes, wf):
        r = next(x for x in rows if x["file"] == fn)
        p = Path(cfg.DATA_DIR) / fn
        if not p.exists():
            ax.text(0.5, 0.5, f"{fn} missing", ha="center"); continue
        z, b, wu = ctf.load_file_selected(p, 25.0, 3)
        y, sh = au.pca_composite(z)
        c0 = complex(f(r["c0_real"]), f(r["c0_imag"]))
        c1 = complex(f(r["c_au_real"]), f(r["c_au_imag"]))
        d0 = dcd.disp_from_center(y, c0)
        d1 = dcd.disp_from_center(y, c1)
        b0 = dcd.bandpass_disp(d0, 0.7, 2.5)
        b1 = dcd.bandpass_disp(d1, 0.7, 2.5)
        t = np.arange(len(d0)) / cfg.FRAME_RATE
        m = (t >= 2) & (t <= 12)
        ax.plot(t[m], b0[m] - np.mean(b0[m]), color="#1f77b4", lw=0.9, label="free 圆心")
        ax.plot(t[m], b1[m] - np.mean(b1[m]), color="#d62728", lw=0.9, alpha=0.85, label="AU-fixR 圆心")
        ax.set_xlabel("t (s)"); ax.set_ylabel("带通位移（相对，µm）")
        cv0 = f(r["cv0_robust"]) * 100; cv1 = f(r["cv_au_robust"]) * 100
        ax.set_title(f"{fn.replace('adc_data_Raw_','')} ｜ CV {cv0:.1f}→{cv1:.1f}% ｜ "
                     f"SNR8 {f(r['snr8_0']):.1f}→{f(r['snr8_au']):.1f} dB ｜ corr {f(r['wave_corr']):.3f}",
                     fontsize=9)
        ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("处理前后波形对比（0.7–2.5 Hz 带通，2–12 s 段，各自去均值）", fontsize=11)
    fig.savefig(od / "au_wave_before_after.png", dpi=140)
    plt.close(fig)
    print("plots done", od)


if __name__ == "__main__":
    main()
