"""模板先验约束的滑窗圆拟合：第一版对照实验。

每个文件选一个 bin（沿用 rho8 规则：25 cm ±3 bin，HF 30–100 Hz 去底噪带均值）；
每通道独立：
  1) 模板圆：全部点（整段 25 s）Kasa/Pratt 双初值 → 几何 LM → (C_t, R_t)，记残差 ρ_t 与角覆盖；
     门控（默认）：ρ_t ≤ 0.08 且 角覆盖 ≤ 270° 才认为模板有效。
  2) 滑窗（窗长 4 s、步长 0.5 s，43 窗）：
     lm           无约束几何 LM（Kasa 初值）——基线
     tmpl_*       模板先验软约束几何 LM，三种强弱 (κ_C, κ_R)：
                  tight (0.05, 0.15) / mid (0.10, 0.25) / loose (0.20, 0.40)
                  归一化目标：
                    Σ [(|p−c|−R)/(ρ_t R_t)]² + |c−C_t|²/(κ_C R_t)² + (R−R_t)²/(κ_R R_t)²
                  初值同时用 (C_t,R_t) 与无约束解，取目标更小者；门控不通过 → 回退无约束 LM。
  3) 圆心轨迹：窗中心时刻节点线性插值、两端常数外推；w = z − C(t) → angle → unwrap → 位移 µm。
  4) 指标：floor_subtract_study.channel_metrics（HF 30–100 Hz）；12 通道中位，
     以及“仅门控通过通道”的中位（对照更公平）。
  5) 画图：每文件选一个门控通过通道（模板残差中位者）画点云+模板+两类窗圆心、偏离曲线；
     汇总画 SNR8、门控通道 SNR8、圆心偏离、窗内数据残差比（约束/无约束）。

用法：
    .venv/Scripts/python.exe experiments/template_constrained_study.py --n 3
    .venv/Scripts/python.exe experiments/template_constrained_study.py --n 10          # 缺省种子=当前时间
    .venv/Scripts/python.exe experiments/template_constrained_study.py --n 10 --seed 1798036519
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
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
from scipy import optimize

import config as cfg
import core
import io_bin
import bin_selection_study as bss
import floor_subtract_study as fss
import iq_constellation as iqc
import circle_fit_study as cfs
import circle_template_fit as ctf

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N_CH = cfg.NUM_TX * cfg.NUM_RX
VARIANTS = {
    "tmpl_tight": (0.05, 0.15),
    "tmpl_mid": (0.10, 0.25),
    "tmpl_loose": (0.20, 0.40),
}
METHODS = ["raw", "mean", "global_circle", "lm"] + list(VARIANTS.keys())
NICE = {
    "raw": "原始相位", "mean": "减全局均值", "global_circle": "全段单圆",
    "lm": "无约束滑窗 LM", "tmpl_tight": "模板约束 紧(0.05/0.15)",
    "tmpl_mid": "模板约束 中(0.10/0.25)", "tmpl_loose": "模板约束 松(0.20/0.40)",
}
COLORS = {
    "raw": "#7f7f7f", "mean": "#b0b0b0", "global_circle": "#8c564b",
    "lm": "#ff7f0e", "tmpl_tight": "#1f77b4", "tmpl_mid": "#d62728",
    "tmpl_loose": "#2ca02c",
}


# ----------------------------------------------------------------------
# 带模板先验的几何拟合
# ----------------------------------------------------------------------

def fit_geom_prior(pts: np.ndarray, Ct: complex, Rt: float, kc: float, kr: float,
                   eps_rel: float, inits: list) -> tuple[complex, float, float, float]:
    """最小化 Σ[(|p−c|−R)/(ρ_t R_t)]² + |c−C_t|²/(κ_C R_t)² + (R−R_t)²/(κ_R R_t)²。

    返回 (c, R, J, data_rms)：data_rms 是未加先验的径向残差 RMS（counts，用于比较约束有没有把数据拉坏）。
    """
    eps = max(eps_rel * Rt, 1e-12)
    xr = np.ascontiguousarray(pts.real)
    yi = np.ascontiguousarray(pts.imag)

    def resid(q):
        dx = xr - q[0]
        dy = yi - q[1]
        rp = (np.sqrt(dx * dx + dy * dy) - q[2]) / eps
        rc = np.array([
            (q[0] - Ct.real) / (kc * Rt),
            (q[1] - Ct.imag) / (kc * Rt),
            (q[2] - Rt) / (kr * Rt),
        ])
        return np.concatenate([rp, rc])

    best = None
    lo = [-np.inf, -np.inf, 1e-9]
    hi = [np.inf, np.inf, np.inf]
    for q0 in inits:
        q0 = np.asarray(q0, dtype=float)
        if not np.all(np.isfinite(q0)):
            continue
        q0 = np.maximum(q0, [lo[0], lo[1], 1e-6])
        res = optimize.least_squares(resid, q0, method="trf", bounds=(lo, hi),
                                     xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=200)
        J = float(np.sum(res.fun ** 2))
        if best is None or J < best[0]:
            best = (J, res.x)
    if best is None:
        return (np.nan + 1j * np.nan), np.nan, np.inf, np.nan
    J, x = best
    c = complex(x[0], x[1])
    R = float(x[2])
    r = np.sqrt((np.asarray(pts.real) - c.real) ** 2 + (np.asarray(pts.imag) - c.imag) ** 2)
    data_rms = float(np.sqrt(np.mean((r - R) ** 2)))
    return c, R, J, data_rms


def template_of_channel(zc: np.ndarray):
    pts = zc[np.isfinite(zc)]
    tf = ctf.fit_template(pts)                # Kasa/Pratt 双初值 → 几何 LM
    cov = ctf.angular_coverage_deg(pts, tf["c"])
    return tf, cov, pts


def process_file(path: Path, args, out_dir: Path, rng: np.random.Generator):
    t0 = time.time()
    z, chosen_bin, warmup = ctf.load_file_selected(path, args.center_cm, args.half_width)
    n, n_ch = z.shape
    win = int(round(args.win_s * cfg.FRAME_RATE))
    step = int(round(args.step_s * cfg.FRAME_RATE))
    starts = cfs.make_starts(n, win, step)
    t_nodes = starts + (win - 1) / 2.0
    nw = len(starts)

    # ---------------- 模板 + 门控 ----------------
    tpl = [None] * n_ch
    gate = np.zeros(n_ch, dtype=bool)
    for ch in range(n_ch):
        tf, cov, pts = template_of_channel(z[:, ch])
        ok = (tf is not None) and (tf["resid"] <= args.gate_resid) and (cov <= args.gate_cov)
        tpl[ch] = {"tf": tf, "cov": cov, "pts": pts, "gate": ok}
        gate[ch] = ok
    n_gate = int(gate.sum())

    # ---------------- 滑窗：无约束 LM ----------------
    C_lm = np.full((nw, n_ch), np.nan + 1j * np.nan)
    R_lm = np.full((nw, n_ch), np.nan)
    S_lm = np.full((nw, n_ch), np.nan)        # 相位跨度
    res_lm = np.full((nw, n_ch), np.nan)      # 归一化相对残差
    rms_lm = np.full((nw, n_ch), np.nan)      # 绝对径向 RMS (counts)
    for ch in range(n_ch):
        C, R, cov, resn = cfs.sliding_window_fit(z[:, ch], starts, win, "lm", rng)
        C_lm[:, ch], R_lm[:, ch] = C, R
        S_lm[:, ch], res_lm[:, ch] = cov, resn
        for k in range(nw):
            seg = z[int(starts[k]):int(starts[k]) + win, ch]
            seg = seg[np.isfinite(seg)]
            if len(seg) and np.isfinite(C[k]) and np.isfinite(R[k]):
                rms_lm[k, ch] = float(np.sqrt(np.mean((np.abs(seg - C[k]) - R[k]) ** 2)))

    # ---------------- 滑窗：模板约束 ----------------
    con = {v: {"C": C_lm.copy(), "R": R_lm.copy(), "rms": rms_lm.copy(),
               "applied": np.zeros((nw, n_ch), dtype=bool)} for v in VARIANTS}

    for ch in range(n_ch):
        if not gate[ch]:
            continue                           # 门控不通过：保持无约束结果（applied=False）
        tf = tpl[ch]["tf"]
        Ct, Rt = tf["c"], float(tf["R"])
        eps_rel = float(tf["resid"])
        for v, (kc, kr) in VARIANTS.items():
            for k in range(nw):
                s0 = int(starts[k])
                seg = z[s0:s0 + win, ch]
                seg = seg[np.isfinite(seg)]
                if len(seg) < 30:
                    continue
                inits = [(Ct.real, Ct.imag, Rt)]
                if np.isfinite(C_lm[k, ch]) and np.isfinite(R_lm[k, ch]):
                    inits.append((C_lm[k, ch].real, C_lm[k, ch].imag, R_lm[k, ch]))
                c, r, J, rms = fit_geom_prior(seg, Ct, Rt, kc, kr, eps_rel, inits)
                if np.isfinite(c) and np.isfinite(r):
                    con[v]["C"][k, ch], con[v]["R"][k, ch] = c, r
                    con[v]["rms"][k, ch] = rms
                    con[v]["applied"][k, ch] = True

    # ---------------- 位移序列 ----------------
    disp = {}
    disp["raw"] = np.column_stack([cfs.phase_to_um(z[:, ch]) for ch in range(n_ch)])
    disp["mean"] = np.column_stack([cfs.phase_to_um(z[:, ch] - np.nanmean(z[:, ch]))
                                    for ch in range(n_ch)])
    g = np.empty((n, n_ch))
    for ch in range(n_ch):
        pts = tpl[ch]["pts"]
        c, _ = cfs.fit_geom(pts, loss="linear")
        g[:, ch] = cfs.phase_to_um(z[:, ch] - c)
    disp["global_circle"] = g

    def centers_to_disp(Cmat):
        D = np.full((n, n_ch), np.nan)
        for ch in range(n_ch):
            ct = cfs.centers_series(Cmat[:, ch], t_nodes, n)
            D[:, ch] = cfs.phase_to_um(z[:, ch] - ct)
        return D

    disp["lm"] = centers_to_disp(C_lm)
    for v in VARIANTS:
        disp[v] = centers_to_disp(con[v]["C"])

    # ---------------- 指标：12 通道 & 门控通道 ----------------
    metrics_by_file = []
    for m in METHODS:
        ch_rows = [fss.channel_metrics(disp[m][:, ch]) for ch in range(n_ch)]
        rows = [r for r in ch_rows if r]
        agg_all = fss.aggregate_metrics(rows) if rows else {}
        rows_g = [r for ch, r in enumerate(ch_rows) if gate[ch] and r]
        agg_g = fss.aggregate_metrics(rows_g) if rows_g else {}
        for scope, agg, nch in [("all", agg_all, n_ch), ("gated", agg_g, len(rows_g))]:
            row = {"file": path.name, "method": m, "scope": scope, "n_channels": nch}
            for k, val in agg.items():
                row[k] = round(float(val), 4)
            metrics_by_file.append(row)

    # ---------------- 窗偏离统计（仅门控通道） ----------------
    win_stats = []
    for m in ["lm"] + list(VARIANTS.keys()):
        Cm = C_lm if m == "lm" else con[m]["C"]
        Rm = R_lm if m == "lm" else con[m]["R"]
        rmsm = rms_lm if m == "lm" else con[m]["rms"]
        dC_all, dR_all, ratio_all = [], [], []
        applied_cnt = 0
        for ch in range(n_ch):
            if not gate[ch]:
                continue
            Ct, Rt = tpl[ch]["tf"]["c"], float(tpl[ch]["tf"]["R"])
            ok = np.isfinite(Cm[:, ch]) & np.isfinite(Rm[:, ch])
            if not ok.any():
                continue
            dC_all.append(np.abs(Cm[ok, ch] - Ct) / Rt)
            dR_all.append(np.abs(Rm[ok, ch] - Rt) / Rt)
            okr = ok & np.isfinite(rms_lm[:, ch]) & (rms_lm[:, ch] > 0)
            if okr.any():
                ratio_all.append(rmsm[okr, ch] / rms_lm[okr, ch])
            if m in VARIANTS:
                applied_cnt += int(con[m]["applied"][:, ch].sum())
        dC = np.concatenate(dC_all) if dC_all else np.array([np.nan])
        dR = np.concatenate(dR_all) if dR_all else np.array([np.nan])
        ratio = np.concatenate(ratio_all) if ratio_all else np.array([np.nan])
        win_stats.append({
            "file": path.name, "method": m,
            "n_gate_channels": n_gate,
            "n_windows_gate_ch": int(len(dC)),
            "applied_windows": int(applied_cnt),
            "dC_pct_med": float(np.nanmedian(dC) * 100),
            "dC_pct_p90": float(np.nanpercentile(dC, 90) * 100),
            "dR_pct_med": float(np.nanmedian(dR) * 100),
            "dR_pct_p90": float(np.nanpercentile(dR, 90) * 100),
            "frac_within_10pct": float(np.mean((dC <= 0.10) & (dR <= 0.10))),
            "resid_ratio_med": float(np.nanmedian(ratio)),
            "resid_ratio_p90": float(np.nanpercentile(ratio, 90)),
        })

    # ---------------- 每通道门控表 ----------------
    gate_rows = []
    for ch in range(n_ch):
        tf, cov = tpl[ch]["tf"], tpl[ch]["cov"]
        gate_rows.append({
            "file": path.name, "ch": ch, "bin": chosen_bin,
            "R_t": round(float(tf["R"]), 2), "cx_t": round(float(tf["c"].real), 2),
            "cy_t": round(float(tf["c"].imag), 2),
            "template_resid_pct": round(float(tf["resid"] * 100), 2),
            "coverage_deg": round(float(cov), 1),
            "gate_pass": int(gate[ch]),
        })

    # ---------------- 图 1：每文件 门控通道示例 ----------------
    if n_gate > 0:
        cand = [ch for ch in range(n_ch) if gate[ch]]
        rep_ch = int(min(cand, key=lambda c: abs(tpl[c]["tf"]["resid"] - np.median([tpl[x]["tf"]["resid"] for x in cand]))))
    else:
        rep_ch = int(np.nanargmin([tpl[c]["tf"]["resid"] for c in range(n_ch)]))
    tf = tpl[rep_ch]["tf"]
    Ct, Rt = tf["c"], float(tf["R"])
    pts = tpl[rep_ch]["pts"]

    fig, axes = plt.subplots(3, 1, figsize=(8.6, 12.2), constrained_layout=True)
    ax = axes[0]
    sub = pts[::max(1, len(pts) // 4000)]
    ax.scatter(sub.real, sub.imag, s=3.0, alpha=0.30, color="#9e9e9e", edgecolors="none",
               label="点云 z（整段）")
    ax.add_patch(Circle((Ct.real, Ct.imag), Rt, fill=False, color="#d62728", lw=1.5,
                        zorder=4, label="模板圆"))
    ax.scatter([Ct.real], [Ct.imag], marker="x", s=60, color="#d62728", zorder=6)
    ax.scatter(C_lm[:, rep_ch].real, C_lm[:, rep_ch].imag, s=16, color="#ff7f0e",
               edgecolors="none", alpha=0.85, zorder=3, label="无约束窗圆心 (LM)")
    ax.scatter(con["tmpl_mid"]["C"][:, rep_ch].real, con["tmpl_mid"]["C"][:, rep_ch].imag,
               s=16, color="#1f77b4", edgecolors="none", alpha=0.85, zorder=5,
               label="模板约束窗圆心 (中)")
    pad = 0.08 * max(np.ptp(pts.real), np.ptp(pts.imag))
    ax.set_xlim(pts.real.min() - pad, pts.real.max() + pad)
    ax.set_ylim(pts.imag.min() - pad, pts.imag.max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("I"); ax.set_ylabel("Q")
    ax.set_title(f"{path.name}  bin {chosen_bin}  ch{rep_ch}"
                 f"（{'门控通过' if gate[rep_ch] else '门控未通过(仅示意)'}，"
                 f"模板残差 {tf['resid'] * 100:.1f}%，覆盖 {tpl[rep_ch]['cov']:.0f}°）", fontsize=9)
    ax.legend(fontsize=7.5, loc="best"); ax.grid(alpha=0.25)

    if n_gate > 0:
        gain = [ch for ch in range(n_ch) if gate[ch]]

        def med_curve(Cm):
            d = np.array([np.abs(Cm[:, ch] - tpl[ch]["tf"]["c"]) / float(tpl[ch]["tf"]["R"])
                          for ch in gain])
            return np.nanmedian(d, axis=0) * 100.0

        def med_rcurve(Rm):
            d = np.array([np.abs(Rm[:, ch] - float(tpl[ch]["tf"]["R"])) / float(tpl[ch]["tf"]["R"])
                          for ch in gain])
            return np.nanmedian(d, axis=0) * 100.0

        t_s = t_nodes / cfg.FRAME_RATE
        for m in ["lm"] + list(VARIANTS.keys()):
            Cm = C_lm if m == "lm" else con[m]["C"]
            Rm = R_lm if m == "lm" else con[m]["R"]
            axes[1].plot(t_s, med_curve(Cm), "o-", ms=2.3, lw=1.2, color=COLORS[m], label=NICE[m])
            axes[2].plot(t_s, med_rcurve(Rm), "o-", ms=2.3, lw=1.2, color=COLORS[m], label=NICE[m])
        axes[1].set_ylabel("|C窗 − C模板| / R模板 (%)")
        axes[2].set_ylabel("|R窗 − R模板| / R模板 (%)")
        axes[2].set_xlabel("窗中心时刻 (s)")
        axes[1].set_title(f"仅门控通过通道（{n_gate} 个）中位数：窗圆心/半径相对模板的偏离", fontsize=9)
        for a in axes[1:]:
            a.grid(alpha=0.3); a.legend(fontsize=7, ncol=2)
    else:
        axes[1].text(0.5, 0.5, "本文件 12 通道模板均未通过门控", ha="center", va="center",
                     transform=axes[1].transAxes, fontsize=11)
        axes[1].set_axis_off(); axes[2].set_axis_off()
    fig.savefig(out_dir / f"cmp_{path.stem}.png", dpi=150)
    plt.close(fig)

    # ---------------- 图 2：示例窗（门控通道里无约束 LM 偏离模板最大的那一个窗） ----------------
    if n_gate > 0:
        ex_ch, ex_k, ex_dev = None, None, -1.0
        for ch in range(n_ch):
            if not gate[ch]:
                continue
            Ct, Rt = tpl[ch]["tf"]["c"], float(tpl[ch]["tf"]["R"])
            for k in range(nw):
                if not (np.isfinite(C_lm[k, ch]) and np.isfinite(con["tmpl_tight"]["C"][k, ch])):
                    continue
                dev = abs(C_lm[k, ch] - Ct) / Rt
                if dev > ex_dev:
                    ex_dev, ex_ch, ex_k = float(dev), ch, k
        if ex_ch is not None:
            s0 = int(starts[ex_k])
            seg = z[s0:s0 + win, ex_ch]
            seg = seg[np.isfinite(seg)]
            Ct, Rt = tpl[ex_ch]["tf"]["c"], float(tpl[ex_ch]["tf"]["R"])
            t_c = t_nodes[ex_k] / cfg.FRAME_RATE
            fig, ax = plt.subplots(figsize=(9.0, 7.6), constrained_layout=True)
            ax.scatter(seg.real, seg.imag, s=7, alpha=0.45, color="#8a8a8a", edgecolors="none",
                       label="该窗点云")
            items = [("模板", Ct, Rt, "#d62728", "--", float(tpl[ex_ch]["tf"]["resid"]))]
            for m in ("lm", "tmpl_mid", "tmpl_tight"):
                Cm = C_lm if m == "lm" else con[m]["C"]
                Rm = R_lm if m == "lm" else con[m]["R"]
                c, r = Cm[ex_k, ex_ch], Rm[ex_k, ex_ch]
                if not (np.isfinite(c) and np.isfinite(r) and r > 0):
                    continue
                res = float(np.sqrt(np.mean((np.abs(seg - c) - r) ** 2)) / r)
                items.append((NICE[m], c, r, COLORS[m], "-", res))
            for name, c, r, col, ls, res in items:
                ax.add_patch(Circle((c.real, c.imag), r, fill=False, color=col, lw=1.7,
                                    ls=ls, zorder=5, alpha=0.95))
                ax.scatter([c.real], [c.imag], marker="x", s=55, color=col, zorder=6)
                ax.plot([], [], color=col, ls=ls, lw=1.7,
                        label=f"{name}: R={r:.0f}, 残差={res * 100:.1f}%")
            pad = 0.10 * max(np.ptp(seg.real), np.ptp(seg.imag))
            ax.set_xlim(seg.real.min() - pad, seg.real.max() + pad)
            ax.set_ylim(seg.imag.min() - pad, seg.imag.max() + pad)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("I"); ax.set_ylabel("Q")
            ax.set_title(f"{path.name}  bin {chosen_bin}  ch{ex_ch}  窗中心 {t_c:.2f} s"
                         f"（4 s 窗）\n无约束 LM 此处圆心偏离模板 {ex_dev * 100:.0f}%·R；"
                         f"圆超出坐标范围的只露出局部", fontsize=9)
            ax.legend(fontsize=7.5, loc="best")
            ax.grid(alpha=0.25)
            fig.savefig(out_dir / f"example_{path.stem}.png", dpi=150)
            plt.close(fig)

    info = {
        "file": path.name, "warmup": warmup, "bin": chosen_bin,
        "frames": n, "n_windows": nw, "n_gate_channels": n_gate,
        "gate_channels": [int(c) for c in np.flatnonzero(gate)],
        "rep_ch": rep_ch, "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[done] {path.name[:32]:32s} bin{chosen_bin} frames={n} 门控通道 {n_gate}/12 "
          f"（{info['elapsed_s']}s）")
    return info, metrics_by_file, win_stats, gate_rows


def make_summary_plots(all_metrics: list[dict], all_win: list[dict], files: list[str], out_dir: Path):
    methods = METHODS

    def per_file_vals(scope: str, key: str, m: str):
        return np.array([r.get(key, np.nan) for r in all_metrics
                         if r["file"] in files and r["method"] == m and r["scope"] == scope],
                        dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2), constrained_layout=True)
    for ax, scope, title in [(axes[0, 0], "all", "全 12 通道中位（文件平均）"),
                             (axes[0, 1], "gated", "仅门控通过通道中位（有门控通道的文件平均）")]:
        vals = [per_file_vals(scope, "snr8_db", m) for m in methods]
        means = [float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for v in vals]
        ns = [int(np.isfinite(v).sum()) for v in vals]
        x = np.arange(len(methods))
        ax.bar(x, np.nan_to_num(means), color=[COLORS[m] for m in methods], alpha=0.88)
        for i, v in enumerate(vals):
            vf = v[np.isfinite(v)]
            ax.scatter(np.full(len(vf), x[i]), vf, s=10, color="k", alpha=0.5, zorder=3)
            if np.isfinite(means[i]):
                ax.text(x[i], means[i], f"{means[i]:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{NICE[m]}\n(n={ns[i]})" for i, m in enumerate(methods)],
                           rotation=25, ha="right", fontsize=7.5)
        ax.set_ylabel("去底噪 SNR8 (dB)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(0, max(60.0, np.nanmax(means) * 1.2 + 2))

    def file_medians(m: str, key: str):
        v = []
        for fn in files:
            ws = [w[key] for w in all_win if w["file"] == fn and w["method"] == m]
            if ws and np.isfinite(float(ws[0])):
                v.append(float(ws[0]))
        return np.array(v, float)

    order = ["lm"] + list(VARIANTS.keys())
    data_dC = [file_medians(m, "dC_pct_med") for m in order]
    bp = axes[1, 0].boxplot(data_dC, patch_artist=True, widths=0.55,
                            medianprops=dict(color="#c62828", lw=1.4),
                            flierprops=dict(marker=".", markersize=3, alpha=0.5))
    for i, (patch, arr) in enumerate(zip(bp["boxes"], data_dC)):
        patch.set_facecolor(COLORS[order[i]]); patch.set_alpha(0.55)
        if len(arr):
            j = np.linspace(-0.10, 0.10, len(arr)) if len(arr) > 1 else np.array([0.0])
            axes[1, 0].scatter(i + 1 + j, arr, s=12, color="k", alpha=0.55, zorder=3)
    axes[1, 0].set_xticks(np.arange(1, len(order) + 1))
    axes[1, 0].set_xticklabels([f"{NICE[m]}\n(n={len(data_dC[i])})" for i, m in enumerate(order)],
                               rotation=25, ha="right", fontsize=7.5)
    axes[1, 0].set_ylabel("每文件门控通道中位 |C窗−C模板|/R模板 (%)")
    axes[1, 0].set_title("窗圆心相对模板的偏离（每点=1 个文件）", fontsize=10)
    axes[1, 0].grid(axis="y", alpha=0.3)

    data_rr = [file_medians(m, "resid_ratio_med") for m in order[1:]]
    bp = axes[1, 1].boxplot(data_rr, patch_artist=True, widths=0.55,
                            medianprops=dict(color="#c62828", lw=1.4),
                            flierprops=dict(marker=".", markersize=3, alpha=0.5))
    for i, (patch, arr) in enumerate(zip(bp["boxes"], data_rr)):
        patch.set_facecolor(COLORS[order[i + 1]]); patch.set_alpha(0.55)
        if len(arr):
            j = np.linspace(-0.10, 0.10, len(arr)) if len(arr) > 1 else np.array([0.0])
            axes[1, 1].scatter(i + 1 + j, arr, s=12, color="k", alpha=0.55, zorder=3)
    axes[1, 1].axhline(1.0, color="k", lw=0.8, ls="--")
    axes[1, 1].set_xticks(np.arange(1, len(order)))
    axes[1, 1].set_xticklabels([f"{NICE[m]}\n(n={len(data_rr[i])})" for i, m in enumerate(order[1:])],
                               rotation=25, ha="right", fontsize=7.5)
    axes[1, 1].set_ylabel("窗数据残差 RMS：约束 / 无约束")
    axes[1, 1].set_title("约束把数据拉坏了多少（1=无损失，每点=1 个文件）", fontsize=10)
    axes[1, 1].grid(axis="y", alpha=0.3)

    fig.suptitle("模板约束滑窗圆拟合：方法对照（每文件 1 个 bin，窗 4 s / 0.5 s；下半仅含有门控通道的文件）",
                 fontsize=11)
    fig.savefig(out_dir / "summary_constrained.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=None, help="缺省=当前时间（秒）")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--win-s", type=float, default=4.0)
    ap.add_argument("--step-s", type=float, default=0.5)
    ap.add_argument("--gate-resid", type=float, default=0.08)
    ap.add_argument("--gate-cov", type=float, default=270.0)
    ap.add_argument("--out-dir", default="outputs/template_constrained_study")
    args = ap.parse_args()

    fss.HF_BAND = (30.0, 100.0)
    seed = args.seed if args.seed is not None else int(time.time())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    print(f"seed={seed}（缺省=当前时间） 文件数={len(chosen)} 候选窗 {args.center_cm:g}cm ±{args.half_width}；"
          f"窗 {args.win_s:g}s/{args.step_s:g}s；门控 残差≤{args.gate_resid:.0%}、覆盖≤{args.gate_cov:g}°")
    for p in chosen:
        print("  -", p.name)

    t0 = time.time()
    rng = np.random.default_rng(12345)
    infos, all_metrics, all_win, all_gate = [], [], [], []
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        info, mrows, wrows, grows = process_file(p, args, out_dir, rng)
        infos.append(info)
        all_metrics.extend(mrows)
        all_win.extend(wrows)
        all_gate.extend(grows)

    # 写 CSV
    key_ws = ["file", "method", "n_gate_channels", "n_windows_gate_ch", "applied_windows",
              "dC_pct_med", "dC_pct_p90", "dR_pct_med", "dR_pct_p90",
              "frac_within_10pct", "resid_ratio_med", "resid_ratio_p90"]
    with open(out_dir / "window_stats.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=key_ws)
        w.writeheader()
        for r in all_win:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in key_ws})
    with open(out_dir / "metrics_by_file.csv", "w", newline="", encoding="utf-8-sig") as fh:
        fields = ["file", "method", "scope", "n_channels", "snr8_db", "rho8", "snr_peak_db",
                  "floor_db", "mean8_db", "ratio8_db", "peak_hz", "periodicity", "excess_rms8_um"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in all_metrics:
            w.writerow({k: r.get(k, "") for k in fields})
    with open(out_dir / "gate_channels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_gate[0].keys()))
        w.writeheader(); w.writerows(all_gate)

    summary = {
        "config": {"seed": seed, "n_files": len(chosen), "center_cm": args.center_cm,
                   "half_width": args.half_width, "win_s": args.win_s, "step_s": args.step_s,
                   "gate_resid": args.gate_resid, "gate_cov": args.gate_cov,
                   "variants": {k: list(v) for k, v in VARIANTS.items()},
                   "files": [p.name for p in chosen]},
        "per_file": infos,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    make_summary_plots(all_metrics, all_win, [p.name for p in chosen], out_dir)

    # ---- 终端表 ----
    print("\n===== 每文件门控情况 =====")
    for info in infos:
        print(f"{info['file'][:34]:34s} bin{info['bin']} 门控通道 {info['n_gate_channels']:2d}/12  "
              f"{info['gate_channels']}")

    print("\n===== SNR8（全 12 通道中位，文件平均；括号=相对 lm 差） =====")
    for scope, tag in [("all", "all"), ("gated", "gated")]:
        base = {}
        print(f"-- scope={scope} --")
        for m in METHODS:
            vals = [r.get("snr8_db", np.nan) for r in all_metrics
                    if r["method"] == m and r["scope"] == scope]
            per = [r.get("periodicity", np.nan) for r in all_metrics
                   if r["method"] == m and r["scope"] == scope]
            base[m] = np.nanmean(vals)
            print(f"  {m:12s} SNR8={np.nanmean(vals):6.2f} dB  period={np.nanmean(per):.3f}  n={len(vals)}")
        for m in METHODS:
            if m not in ("lm",):
                print(f"    {m:12s} Δ vs lm = {base[m] - base['lm']:+.2f} dB")

    print("\n===== 窗偏离统计（仅门控通道；各文件中位数再平均） =====")
    for m in ["lm"] + list(VARIANTS.keys()):
        rows = [w for w in all_win if w["method"] == m and w["n_gate_channels"] > 0]
        if not rows:
            print(f"  {m:12s} (无门控通道)")
            continue
        print(f"  {m:12s} dC中位={np.nanmedian([w['dC_pct_med'] for w in rows]):6.1f}%  "
              f"dC_p90中位={np.nanmedian([w['dC_pct_p90'] for w in rows]):6.1f}%  "
              f"dR中位={np.nanmedian([w['dR_pct_med'] for w in rows]):6.1f}%  "
              f"≤10%窗={np.nanmedian([w['frac_within_10pct'] for w in rows]):.1%}  "
              f"残差比中位={np.nanmedian([w['resid_ratio_med'] for w in rows]):.3f}")

    print(f"\n输出: {out_dir}  总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
