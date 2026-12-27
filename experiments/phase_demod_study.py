"""批次 F：PCA 合成通道 + 整段圆拟合去直流偏置 + 相位解缠提取位移波形（20 随机文件）。

思路（每个文件，全段 25 s）：
  1) 复用旧选门：25 cm ±3 bin、SNR8 最大 bin → Z[F,12]；
  2) PCA 权重同批次 D/E：dZ=Z−mean(Z)，0.7–2.5 Hz 复带通 → R=(1/N)Σ dP dP^H → 最大特征向量 w；
     y = Z @ conj(w)（12 通道相干合并）；
  3) 去直流偏置：对整段全部点做模板圆拟合（Kasa/Pratt 初值→几何 LM）得圆心 c、半径 R；
     对照“只减均值”（不清圆心的基线）；
  4) 相位解缠：phi = unwrap(angle(y − c))，Δx = phi·λ/(4π)（µm）；
  5) 指标：同一口径 fss.channel_metrics（SNR8、periodicity、peak_hz、excess_rms8 等）；
  6) 对照：单通道 best（12 条单通道里 SNR8 最高，同样整段圆去直流 + 解缠）、单通道中位、
     PCA12 只减均值、PCA12 圆去直流（主方法）；
  7) 图：每文件 wave_<stem>.png（全段 25 s 波形 / 8 s 放大 / PSD / 0.7–2.5 Hz 带通放大）；
     overview_waveforms.png（20 文件 PCA vs 单通道全段波形，4×5）；
     overview_band_pca.png（20 文件 PCA 0.7–2.5 Hz 带通波形，4×5）；
     summary_waveform.png（SNR8 配对、periodicity 配对、峰频一致、增益-空间秩 1 关系）。

用法：
  .venv/Scripts/python.exe experiments/phase_demod_study.py --n 20        # 缺省种子=当前时间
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
from matplotlib.patches import Circle
import numpy as np
from scipy import signal

import config as cfg
import core
import circle_fit_study as cfs
import circle_template_fit as ctf
import floor_subtract_study as fss
import constrained_v2_study as cvs
import mimo_dbf_study as mds

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PULSE_BAND = (0.7, 2.5)
NOISE_BAND = (30.0, 100.0)
GATE_RESID, GATE_COV, GATE_ARC = 0.08, 270.0, 15.0
FS = cfg.FRAME_RATE


def safe_stem(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_\-]+", "_", Path(name).stem)


def fit_circle(ser: np.ndarray):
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
    return {"c": c, "R": R, "resid": resid, "cov": cov, "arc": arc,
            "origin_same": origin_same, "gate": gate}


def demod_disp(y: np.ndarray, c: complex) -> np.ndarray:
    """去圆心 c → 相位 → 解缠 → 位移 µm。"""
    return cfs.phase_to_um(y - c)


def metrics_of(disp: np.ndarray) -> dict:
    m = fss.channel_metrics(disp)
    return {
        "snr8_db": float(m.get("snr8_db", np.nan)),
        "periodicity": float(m.get("periodicity", np.nan)),
        "snr_peak_db": float(m.get("snr_peak_db", np.nan)),
        "peak_hz": float(m.get("peak_hz", np.nan)),
        "excess_rms8_um": float(m.get("excess_rms8_um", np.nan)),
        "std_um": float(np.nanstd(disp)),
        "max_abs_um": float(np.nanmax(np.abs(disp - np.nanmean(disp)))),
    }


def bandpass_disp(disp: np.ndarray, lo: float, hi: float) -> np.ndarray:
    x = np.asarray(disp, dtype=float).copy()
    m = np.isfinite(x)
    if not m.all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[m], x[m])
    return core.bandpass(x, lo, hi, fs=FS, order=4)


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

    # ---- PCA 合并 ----
    mu = np.mean(z, axis=0)
    dZ = z - mu
    dP = mds.cbandpass(dZ, *PULSE_BAND)
    wP, VP = mds.cov_eig(dP)
    w = VP[:, 0]
    y_pca = z @ np.conj(w)
    share1 = float(wP[0] / max(wP.sum(), 1e-18))

    # ---- 单通道（12 条，各自整段圆去直流 + 解缠）----
    ch_metrics, ch_gate = [], []
    for ch in range(n_ch):
        fc = fit_circle(z[:, ch])
        disp = demod_disp(z[:, ch], fc["c"])
        mm = metrics_of(disp)
        mm["gate"] = fc["gate"]
        mm["resid_pct"] = fc["resid"] * 100.0
        ch_metrics.append(mm)
    best_ch = int(np.nanargmax([m["snr8_db"] for m in ch_metrics]))
    single_best = ch_metrics[best_ch]
    single_med = {k: float(np.nanmedian([m[k] for m in ch_metrics]))
                  for k in ["snr8_db", "periodicity", "peak_hz", "excess_rms8_um", "std_um"]}
    single_med["gate"] = bool(sum(m["gate"] for m in ch_metrics) >= 6)
    single_med["resid_pct"] = float(np.nanmedian([m["resid_pct"] for m in ch_metrics]))

    # ---- PCA：整段圆去直流（主）----
    fp = fit_circle(y_pca)
    disp_pca = demod_disp(y_pca, fp["c"])
    pca_m = metrics_of(disp_pca)
    pca_m.update({"gate": fp["gate"], "resid_pct": fp["resid"] * 100.0,
                  "cov": fp["cov"], "arc": fp["arc"], "origin_same": fp["origin_same"],
                  "R": fp["R"], "cx": fp["c"].real, "cy": fp["c"].imag})

    # ---- PCA：只减均值（对照）----
    disp_mean = demod_disp(y_pca, complex(np.mean(y_pca)))
    mean_m = metrics_of(disp_mean)

    # 与单通道最佳对应的位移（用于画图）
    disp_best = demod_disp(z[:, best_ch], fit_circle(z[:, best_ch])["c"])

    # ---- CSV 行 ----
    def pack(prefix, mm):
        return {f"{prefix}_{k}": v for k, v in mm.items()}
    row = {
        "file": path.name, "stem": safe_stem(path.name), "bin": chosen_bin, "frames": int(n),
        "share1_pulse": share1, "single_best_ch": best_ch,
        "single_n_gate": int(sum(1 for m in ch_metrics if m["gate"])),
        **pack("sb", single_best), **pack("sm", single_med),
        **pack("pm", mean_m), **pack("pc", pca_m),
        "gain_vs_best_db": pca_m["snr8_db"] - single_best["snr8_db"],
        "gain_vs_med_db": pca_m["snr8_db"] - single_med["snr8_db"],
        "period_diff_vs_best": pca_m["periodicity"] - single_best["periodicity"],
        "peak_hz_diff_vs_best": pca_m["peak_hz"] - single_best["peak_hz"],
        "chosen_method": "pca12" if pca_m["gate"] else "single_best",
        "chosen_snr8_db": pca_m["snr8_db"] if pca_m["gate"] else single_best["snr8_db"],
        "chosen_excess_rms8_um": pca_m["excess_rms8_um"] if pca_m["gate"] else single_best["excess_rms8_um"],
        "elapsed_s": round(time.time() - t0, 2),
    }

    # ---- 单文件图 ----
    t = np.arange(n) / FS
    d_best = disp_best - np.nanmean(disp_best)
    d_pca = disp_pca - np.nanmean(disp_pca)
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.2), constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(t, d_best, color="#8a8a8a", lw=0.55, alpha=0.8, label=f"单通道 ch{best_ch}")
    ax.plot(t, d_pca, color="#1f77b4", lw=0.75, alpha=0.9, label="PCA12")
    ax.set_title(f"全段 25 s 解缠位移（各自去均值；SNR8: {single_best['snr8_db']:.1f} → {pca_m['snr8_db']:.1f} dB）", fontsize=10)
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("位移 (µm)"); ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)

    i0 = int(5 * FS); i1 = int(13 * FS)
    ax = axes[0, 1]
    ax.plot(t[i0:i1], d_best[i0:i1] - np.mean(d_best[i0:i1]), color="#8a8a8a", lw=0.9, alpha=0.85, label=f"单通道 ch{best_ch}")
    ax.plot(t[i0:i1], d_pca[i0:i1] - np.mean(d_pca[i0:i1]), color="#1f77b4", lw=1.1, alpha=0.95, label="PCA12")
    ax.set_title("8 s 放大（5–13 s，解缠位移）", fontsize=10)
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("位移 (µm)"); ax.legend(fontsize=8); ax.grid(alpha=0.25)

    ax = axes[1, 0]
    for disp, col, lab in [(d_best, "#8a8a8a", f"单通道 ch{best_ch}"), (d_pca, "#1f77b4", "PCA12")]:
        f, P = signal.welch(np.nan_to_num(disp, nan=0.0), fs=FS, nperseg=2048)
        k = (f >= 0.3) & (f <= 5.0)
        ax.plot(f[k], 10 * np.log10(np.maximum(P[k], 1e-12)), color=col, lw=1.1, alpha=0.9,
                label=f"{lab}（SNR8 {metrics_of(disp)['snr8_db']:.1f} dB）")
    ax.set_title("位移 PSD（0.3–5 Hz）", fontsize=10)
    ax.set_xlabel("频率 (Hz)"); ax.set_ylabel("PSD (dB µm²/Hz)"); ax.legend(fontsize=7.5); ax.grid(alpha=0.25)

    ax = axes[1, 1]
    b_best = bandpass_disp(disp_best, 0.7, 2.5)
    b_pca = bandpass_disp(disp_pca, 0.7, 2.5)
    ax.plot(t[i0:i1], b_best[i0:i1], color="#8a8a8a", lw=0.95, alpha=0.85, label=f"单通道 ch{best_ch}")
    ax.plot(t[i0:i1], b_pca[i0:i1], color="#1f77b4", lw=1.15, alpha=0.95, label="PCA12")
    ax.set_title("8 s 放大：0.7–2.5 Hz 带通后（节律与波形）", fontsize=10)
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("位移 (µm)"); ax.legend(fontsize=8); ax.grid(alpha=0.25)

    fig.suptitle(
        f"{path.name}  bin{chosen_bin}（{chosen_bin * cfg.RANGE_STEP_M * 100:.0f} cm）  "
        f"首特征占比={share1 * 100:.0f}%  残差={pca_m['resid_pct']:.1f}%  覆盖={pca_m['cov']:.0f}°  "
        f"弧跨={pca_m['arc']:.0f}°  门控={'过' if pca_m['gate'] else '不过'}  "
        f"period={single_best['periodicity']:.2f}→{pca_m['periodicity']:.2f}  "
        f"峰={single_best['peak_hz']:.2f}→{pca_m['peak_hz']:.2f} Hz  "
        f"只减均值 SNR8={mean_m['snr8_db']:.1f} dB", fontsize=11)
    fig.savefig(out_dir / f"wave_{safe_stem(path.name)}.png", dpi=135)
    plt.close(fig)

    print(f"[done] {path.name[:32]:32s} bin{chosen_bin}  gate={'Y' if pca_m['gate'] else 'N'}  "
          f"best ch{best_ch} SNR8 {single_best['snr8_db']:5.1f}  pca_circle {pca_m['snr8_db']:5.1f} "
          f"({row['gain_vs_best_db']:+5.1f})  pca_mean {mean_m['snr8_db']:5.1f}  "
          f"per {single_best['periodicity']:.2f}->{pca_m['periodicity']:.2f}  "
          f"peak {single_best['peak_hz']:.2f}->{pca_m['peak_hz']:.2f}  ({row['elapsed_s']}s)")
    return row, disp_pca, disp_best, pca_m, single_best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None, help="缺省=当前时间（秒）")
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--out-dir", default="outputs/phase_demod_study")
    args = ap.parse_args()

    fss.HF_BAND = NOISE_BAND
    seed = args.seed if args.seed is not None else int(time.time())
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"seed={seed}  n={len(chosen)}  center={args.center_cm} cm ±{args.half_width} bin  "
          f"PCA 脉搏带 {PULSE_BAND} Hz；圆去直流（整段模板圆）+ 相位解缠；底噪带 {NOISE_BAND} Hz")
    for p in chosen:
        print("  -", p.name)

    t0 = time.time()
    rows, store = [], {}
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        row, d_pca, d_best, pca_m, sb = process_file(p, args, out_dir)
        rows.append(row)
        store[row["file"]] = {"row": row, "d_pca": d_pca, "d_best": d_best, "pca": pca_m, "sb": sb}

    def arr(key):
        return np.array([float(r[key]) for r in rows], dtype=float)

    nf = len(rows)
    gate = np.array([bool(r["pc_gate"]) for r in rows])
    gain = arr("gain_vs_best_db")
    stats = {
        "seed": seed, "n_files": nf,
        "single_best_snr8_mean": float(np.nanmean(arr("sb_snr8_db"))),
        "single_best_snr8_med": float(np.nanmedian(arr("sb_snr8_db"))),
        "pca_mean_snr8_mean": float(np.nanmean(arr("pm_snr8_db"))),
        "pca_mean_snr8_med": float(np.nanmedian(arr("pm_snr8_db"))),
        "pca_circle_snr8_mean": float(np.nanmean(arr("pc_snr8_db"))),
        "pca_circle_snr8_med": float(np.nanmedian(arr("pc_snr8_db"))),
        "gain_vs_best_mean": float(np.nanmean(gain)),
        "gain_vs_best_med": float(np.nanmedian(gain)),
        "gain_wins": int(np.sum(gain > 0.05)),
        "gain_losses": int(np.sum(gain < -0.05)),
        "gain_flat": int(np.sum(np.abs(gain) <= 0.05)),
        "single_best_period_mean": float(np.nanmean(arr("sb_periodicity"))),
        "pca_circle_period_mean": float(np.nanmean(arr("pc_periodicity"))),
        "period_diff_med": float(np.nanmedian(arr("period_diff_vs_best"))),
        "single_best_peak_hz_med": float(np.nanmedian(arr("sb_peak_hz"))),
        "pca_circle_peak_hz_med": float(np.nanmedian(arr("pc_peak_hz"))),
        "peak_abs_diff_med_hz": float(np.nanmedian(np.abs(arr("peak_hz_diff_vs_best")))),
        "peak_within_0p05hz": int(np.sum(np.abs(arr("peak_hz_diff_vs_best")) <= 0.05)),
        "single_best_excess_rms_med": float(np.nanmedian(arr("sb_excess_rms8_um"))),
        "pca_circle_excess_rms_med": float(np.nanmedian(arr("pc_excess_rms8_um"))),
        "pca_mean_period_mean": float(np.nanmean(arr("pm_periodicity"))),
        "pca_mean_peak_within_0p05hz": int(np.sum(np.abs(arr("pm_peak_hz") - arr("sb_peak_hz")) <= 0.05)),
        "gate_n": int(gate.sum()),
        "gate_snr8_gain_med": float(np.nanmedian(gain[gate])) if gate.any() else float("nan"),
        "gate_snr8_gain_min": float(np.nanmin(gain[gate])) if gate.any() else float("nan"),
        "nongate_snr8_gain_med": float(np.nanmedian(gain[~gate])) if (~gate).any() else float("nan"),
        "gated_snr8_mean": float(np.nanmean(arr("chosen_snr8_db"))),
        "gated_snr8_med": float(np.nanmedian(arr("chosen_snr8_db"))),
        "gated_gain_vs_best_mean": float(np.nanmean(arr("chosen_snr8_db") - arr("sb_snr8_db"))),
        "gated_gain_vs_best_med": float(np.nanmedian(arr("chosen_snr8_db") - arr("sb_snr8_db"))),
        "gated_uses_pca_n": int(np.sum(gate)),
    }

    with open(out_dir / "phase_demod_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"config": {"seed": seed, "n_files": nf, "center_cm": args.center_cm,
                              "half_width": args.half_width, "pulse_band": list(PULSE_BAND),
                              "noise_band": list(NOISE_BAND),
                              "files": [r["file"] for r in rows]},
                   "stats": stats, "per_file": rows}, fh, ensure_ascii=False, indent=2)
    with open(out_dir / "summary_text.txt", "w", encoding="utf-8") as fh:
        fh.write(f"seed={seed} n={nf}\n")
        for k, v in stats.items():
            fh.write(f"{k}={v}\n")

    print("\n===== 汇总 =====")
    for k, v in stats.items():
        print(f"  {k:34s} {v}")

    files_order = [r["file"] for r in rows]
    ncol, nrow = 4, int(np.ceil(nf / 4))
    t = np.arange(max(len(store[f]["d_pca"]) for f in files_order)) / FS

    # ---- 总览 1：PCA vs 单通道 best 全段解缠位移 ----
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 2.9 * nrow), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, f in enumerate(files_order):
        ax = axes[i // ncol, i % ncol]
        r = store[f]["row"]; sb, pc = store[f]["sb"], store[f]["pca"]
        db = store[f]["d_best"] - np.nanmean(store[f]["d_best"])
        dp = store[f]["d_pca"] - np.nanmean(store[f]["d_pca"])
        tt = np.arange(len(dp)) / FS
        ax.plot(tt, db, color="#8a8a8a", lw=0.45, alpha=0.75, label=f"单通道 ch{r['single_best_ch']}")
        ax.plot(tt, dp, color="#1f77b4", lw=0.6, alpha=0.9, label="PCA12 圆去直流+解缠")
        short = f.replace("adc_data_Raw_", "").replace(".bin", "")
        ax.set_title(f"{short}  bin{r['bin']}  {'门控过' if pc['gate'] else '门控不过'}  残差 {pc['resid_pct']:.1f}%\n"
                     f"SNR8 {sb['snr8_db']:.1f}→{pc['snr8_db']:.1f} dB  周期 {sb['periodicity']:.2f}→{pc['periodicity']:.2f}  "
                     f"峰 {sb['peak_hz']:.2f}→{pc['peak_hz']:.2f} Hz", fontsize=7.8)
        ax.tick_params(labelsize=6.5); ax.grid(alpha=0.2)
    for i in range(nf, nrow * ncol):
        axes[i // ncol, i % ncol].set_visible(False)
    axes[0, 0].legend(fontsize=6.5, loc="upper right")
    fig.suptitle(f"20 文件全段 25 s 解缠位移波形：PCA12（蓝） vs 单通道 SNR8 最佳（灰）（seed {seed}）", fontsize=12)
    fig.savefig(out_dir / "overview_waveforms.png", dpi=110)
    plt.close(fig)

    # ---- 总览 2：PCA 0.7–2.5 Hz 带通波形 ----
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 2.4 * nrow), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, f in enumerate(files_order):
        ax = axes[i // ncol, i % ncol]
        r = store[f]["row"]; pc = store[f]["pca"]
        bp = bandpass_disp(store[f]["d_pca"], 0.7, 2.5)
        tt = np.arange(len(bp)) / FS
        ax.plot(tt, bp, color="#1f77b4", lw=0.6, alpha=0.9)
        short = f.replace("adc_data_Raw_", "").replace(".bin", "")
        ax.set_title(f"{short}  {'门控过' if pc['gate'] else '门控不过'}  SNR8 {pc['snr8_db']:.1f} dB\n"
                     f"周期 {pc['periodicity']:.2f}  峰 {pc['peak_hz']:.2f} Hz  残差 {pc['resid_pct']:.1f}%",
                     fontsize=7.8)
        ax.tick_params(labelsize=6.5); ax.grid(alpha=0.2)
    for i in range(nf, nrow * ncol):
        axes[i // ncol, i % ncol].set_visible(False)
    fig.suptitle(f"20 文件 PCA12 + 圆去直流 + 相位解缠后 0.7–2.5 Hz 带通波形（seed {seed}）", fontsize=12)
    fig.savefig(out_dir / "overview_band_pca.png", dpi=110)
    plt.close(fig)

    # ---- 汇总图 ----
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)
    sb = arr("sb_snr8_db"); pc = arr("pc_snr8_db"); pm = arr("pm_snr8_db")

    ax = axes[0, 0]
    for i in range(nf):
        ax.plot([0, 1], [sb[i], pc[i]], color="#999999", lw=0.8, alpha=0.6)
    ax.scatter(np.zeros(nf), sb, s=26, color="#7a7a7a", zorder=3, label="单通道 best")
    ax.scatter(np.ones(nf), pc, s=26, color="#1f77b4", zorder=3, label="PCA12 圆去直流")
    ax.scatter([0.5] * nf, pm, s=14, color="#d62728", marker="^", alpha=0.7, zorder=2, label="PCA12 只减均值")
    ax.hlines(np.nanmedian(sb), -0.15, 0.15, color="#333333", lw=1.6)
    ax.hlines(np.nanmedian(pc), 0.85, 1.15, color="#1f77b4", lw=1.6)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["单通道 best", "PCA 只减均值", "PCA 圆去直流"], fontsize=9)
    ax.set_ylabel("SNR8 (dB)")
    ax.set_title(f"SNR8 配对（圆去直流中位增益 {np.nanmedian(gain):+.2f} dB；{stats['gain_wins']}/{nf} 胜）", fontsize=10)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[0, 1]
    pb = arr("sb_periodicity"); pp = arr("pc_periodicity")
    for i in range(nf):
        ax.plot([0, 1], [pb[i], pp[i]], color="#999999", lw=0.8, alpha=0.6)
    ax.scatter(np.zeros(nf), pb, s=26, color="#7a7a7a")
    ax.scatter(np.ones(nf), pp, s=26, color="#1f77b4")
    ax.hlines(np.nanmedian(pb), -0.15, 0.15, color="#333333", lw=1.6)
    ax.hlines(np.nanmedian(pp), 0.85, 1.15, color="#1f77b4", lw=1.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["单通道 best", "PCA12 圆去直流"], fontsize=9)
    ax.set_ylabel("periodicity")
    ax.set_title(f"周期度配对（均值 {np.nanmean(pb):.3f}→{np.nanmean(pp):.3f}）", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    fb = arr("sb_peak_hz"); fp = arr("pc_peak_hz")
    ax.scatter(fb, fp, s=30, color="#1f77b4", alpha=0.85, zorder=3)
    lim = [0.6, 2.1]
    ax.plot(lim, lim, ls="--", color="#999999", lw=1)
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.set_xlabel("单通道 best 峰频 (Hz)"); ax.set_ylabel("PCA12 峰频 (Hz)")
    ax.set_title(f"心率带峰频一致性（|差| 中位 {stats['peak_abs_diff_med_hz']:.3f} Hz，"
                 f"{stats['peak_within_0p05hz']}/{nf} 在 0.05 Hz 内）", fontsize=9.5)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    sh = arr("share1_pulse") * 100.0
    ax.scatter(sh[gate], gain[gate], s=42, color="#2ca02c", alpha=0.9, label="四条件门控通过", zorder=3)
    ax.scatter(sh[~gate], gain[~gate], s=42, color="#d62728", marker="^", alpha=0.85, label="门控不过", zorder=3)
    ax.axhline(0, color="#999999", ls="--", lw=1)
    ax.set_xlabel("脉搏带协方差首特征占比 (%)"); ax.set_ylabel("SNR8 增益 vs 单通道 best (dB)")
    ax.set_title("空间秩 1 程度 vs 解缠 SNR8 增益", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    fig.suptitle(f"PCA + 整段圆去直流 + 相位解缠 提取位移波形（seed {seed}，{nf} 文件）", fontsize=12.5)
    fig.savefig(out_dir / "summary_waveform.png", dpi=140)
    plt.close(fig)

    print(f"\n输出: {out_dir}  总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
