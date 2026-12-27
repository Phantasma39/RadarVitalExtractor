"""检查“波形有周期性但波峰高度不一”和“不同文件幅度数量级不同”这两个问题是否真实存在。

数据（数据盘未挂载，全部用已保存结果）：
  - 批次 H 位移数组：outputs/dynamic_center_demod/displacements_main.npz
    （20 文件 × 静态整段圆心解缠位移 static，µm，250 Hz）
  - 批次 H 逐文件表：dyn_center_main.csv（static_R / static_resid_pct / periodic 等）
  - 批次 F 逐文件表：phase_demod_files.csv（pc_excess_rms8_um / pc_std_um 等，20 文件）

统计：
  1) 同文件内每搏高度变异（0.7–2.5 Hz 带通后 find_peaks 检峰，峰到局部谷高度）：
     CV = std/mean、p90/p10、<50% 中位的搏占比、Hilbert 包络调制指数；
  2) 跨文件幅度尺度：带内 RMS（µm）、批次 F 的 excess_rms8_um / std_um 的 p10–p90、max/min；
  3) 幅度与几何质量（残差、覆盖、share1、R0）的相关，判断“大 µm”是否来自拟合/多源伪影；
  4) 输出图 + CSV/JSON。

用法：.venv/Scripts/python.exe experiments/amplitude_inconsistency_check.py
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

import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import config as cfg

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = cfg.FRAME_RATE
Q_BAND = (0.7, 2.5)
LOW_BAND = (0.1, 0.5)
NPZ = Path("outputs/dynamic_center_demod/displacements_main.npz")
HCSV = Path("outputs/dynamic_center_demod/dyn_center_main.csv")
FCSV = Path("outputs/phase_demod_study/phase_demod_files.csv")
OUT = Path("outputs/amplitude_inconsistency")
OUT.mkdir(parents=True, exist_ok=True)


def band(x, lo, hi, order=4):
    b, a = signal.butter(order, [lo / (FS / 2), hi / (FS / 2)], btype="band")
    return signal.filtfilt(b, a, x)


def short(name: str) -> str:
    return name.replace("adc_data_Raw_", "").replace(".bin", "")


def main():
    d = np.load(NPZ, allow_pickle=True)
    files = sorted(k[:-len("__static")] for k in d.keys() if k.endswith("__static"))
    def _stem(name: str) -> str:
        return re.sub(r"[^0-9A-Za-z_\-]+", "_", Path(name).stem)
    hrows = {_stem(r["file"]): r for r in csv.DictReader(open(HCSV, encoding="utf-8-sig"))}

    recs = []
    traces = {}
    for f in files:
        x = np.asarray(d[f + "__static"], float)
        x = x - np.nanmean(x)
        xb = band(x, *Q_BAND)
        rms = float(np.sqrt(np.mean(xb ** 2)))
        sd = float(np.std(xb))
        dist = int(0.38 * FS)
        prom = max(0.25 * sd, 1e-12)
        peaks, _ = signal.find_peaks(xb, distance=dist, prominence=prom)
        heights = []
        for p in peaks:
            i0, i1 = max(0, p - 80), min(len(xb), p + 80)
            lo = min(xb[i0:p].min(), xb[p:i1].min()) if p > i0 and i1 > p else np.nan
            heights.append(xb[p] - lo)
        heights = np.asarray(heights, float)
        if len(heights) >= 4:
            cv = float(np.std(heights) / np.mean(heights) * 100)
            p9010 = float(np.percentile(heights, 90) / max(np.percentile(heights, 10), 1e-9))
            lowfrac = float(np.mean(heights < 0.5 * np.median(heights)) * 100)
        else:
            cv = p9010 = lowfrac = float("nan")
        env = np.abs(signal.hilbert(xb))
        envmod = float(np.std(env) / max(np.mean(env), 1e-12) * 100)
        xl = band(x, *LOW_BAND)
        ce = float(np.corrcoef(env, np.abs(signal.hilbert(xl)))[0, 1])
        h = hrows.get(f, {})
        rec = {
            "file": f, "short": short(h.get("file", f)) if h else short(f + ".bin"),
            "band_rms_um": rms, "band_std_um": sd,
            "env_mod_pct": envmod, "peak_cv_pct": cv, "peak_p90_p10": p9010,
            "low_beats_pct": lowfrac, "n_peaks": int(len(peaks)),
            "corr_env_low": ce,
            "static_R": float(h.get("static_R", np.nan)),
            "resid_pct": float(h.get("static_resid_pct", np.nan)),
            "snr8_db": float(h.get("static_snr8_db", np.nan)),
            "periodicity": float(h.get("static_periodicity", np.nan)),
            "share1_pct": float(h.get("share1_pulse", np.nan)) * 100 if h else np.nan,
        }
        recs.append(rec)
        traces[f] = (xb, peaks, heights)

    with open(OUT / "amplitude_variability_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
        w.writeheader(); w.writerows(recs)

    a = lambda k: np.array([r[k] for r in recs], float)
    rms = a("band_rms_um"); cv = a("peak_cv_pct"); p9010 = a("peak_p90_p10")
    envmod = a("env_mod_pct"); lowf = a("low_beats_pct"); resid = a("resid_pct")
    snr = a("snr8_db"); per = a("periodicity"); ce = a("corr_env_low")
    recs_sorted_rms = sorted(recs, key=lambda r: r["band_rms_um"])

    # 批次 F 的尺度统计（另一批 20 文件）
    frows = list(csv.DictReader(open(FCSV, encoding="utf-8-sig")))
    f_rms = np.array([float(r["pc_excess_rms8_um"]) for r in frows], float)
    f_std = np.array([float(r["pc_std_um"]) for r in frows], float)
    f_sb = np.array([float(r["sb_excess_rms8_um"]) for r in frows], float)

    stats = {
        "n_files_H": len(recs),
        "within_file_peak_cv_pct": {"median": float(np.nanmedian(cv)), "p10": float(np.nanpercentile(cv, 10)), "p90": float(np.nanpercentile(cv, 90))},
        "within_file_peak_p90_p10": {"median": float(np.nanmedian(p9010)), "p10": float(np.nanpercentile(p9010, 10)), "p90": float(np.nanpercentile(p9010, 90)), "max": float(np.nanmax(p9010))},
        "within_file_env_mod_pct": {"median": float(np.nanmedian(envmod)), "p10": float(np.nanpercentile(envmod, 10)), "p90": float(np.nanpercentile(envmod, 90))},
        "within_file_low_beats_pct_med": float(np.nanmedian(lowf)),
        "cross_file_band_rms_um": {"min": float(rms.min()), "p10": float(np.percentile(rms, 10)), "median": float(np.median(rms)), "p90": float(np.percentile(rms, 90)), "max": float(rms.max()), "max_over_min": float(rms.max() / rms.min()), "p90_over_p10": float(np.percentile(rms, 90) / np.percentile(rms, 10))},
        "batchF_pc_excess_rms8_um": {"min": float(f_rms.min()), "p10": float(np.percentile(f_rms, 10)), "median": float(np.median(f_rms)), "p90": float(np.percentile(f_rms, 90)), "max": float(f_rms.max()), "p90_over_p10": float(np.percentile(f_rms, 90) / np.percentile(f_rms, 10))},
        "batchF_sb_excess_rms8_um_p90_over_p10": float(np.percentile(f_sb, 90) / np.percentile(f_sb, 10)),
        "corr_rms_vs_resid_pct": float(np.corrcoef(rms, resid)[0, 1]),
        "corr_rms_vs_snr8_db": float(np.corrcoef(rms, snr)[0, 1]),
        "corr_rms_vs_periodicity": float(np.corrcoef(rms, per)[0, 1]),
        "corr_rms_vs_R0": float(np.corrcoef(rms, a("static_R"))[0, 1]),
        "corr_env_low_median_abs": float(np.nanmedian(np.abs(ce))),
        "periodicity_median": float(np.nanmedian(per)),
    }
    json.dump(stats, open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(OUT / "summary_text.txt", "w", encoding="utf-8") as fh:
        fh.write(f"seed/batch: 批次 H 位移数组（20 文件 static）+ 批次 F CSV（20 文件）\n")
        for k, v in stats.items():
            fh.write(f"{k}={v}\n")

    # ---------- 图 1：同文件内每搏高度变异 ----------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)
    order = np.argsort(cv)
    ax = axes[0]
    ax.barh([recs[i]["short"] for i in order], cv[order], color="#4c72b0", alpha=0.9)
    ax.axvline(np.nanmedian(cv), color="#c44e52", ls="--", lw=1.2, label=f"中位 {np.nanmedian(cv):.0f}%")
    ax.set_xlabel("每搏峰谷高度 CV = std/mean (%)")
    ax.set_title("同一文件内：波峰高度不一（20 文件，批次 H）", fontsize=11)
    ax.tick_params(labelsize=7); ax.grid(axis="x", alpha=0.25); ax.legend(fontsize=8)

    ax = axes[1]
    # 取中位 CV 附近一个文件画带通波形+检测峰
    ex_idx = int(np.argsort(np.abs(cv - np.nanmedian(cv)))[0])
    ex = recs[ex_idx]
    xb, pk, hh = traces[ex["file"]]
    t = np.arange(len(xb)) / FS
    ax.plot(t, xb, color="#1f77b4", lw=0.7)
    ax.plot(t[pk], xb[pk], "v", color="#d62728", ms=4.5, label=f"检测峰 {len(pk)} 个")
    ax.set_xlim(0, min(25, len(xb) / FS))
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("位移 (µm，0.7–2.5 Hz 带通)")
    ax.set_title(f"例子：{ex['short']}（峰高 CV {ex['peak_cv_pct']:.0f}%，p90/p10 {ex['peak_p90_p10']:.1f}）", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle("问题 1 检查：周期性存在，但每搏高度变异大（批次 H，20 文件）", fontsize=12)
    fig.savefig(OUT / "within_file_peak_variability.png", dpi=140)
    plt.close(fig)

    # ---------- 图 2：跨文件幅度量级 ----------
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)
    ax = axes[0]
    xs = np.arange(len(recs_sorted_rms))
    vals = [r["band_rms_um"] for r in recs_sorted_rms]
    ax.bar(xs, vals, color="#2ca02c", alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["short"] for r in recs_sorted_rms], rotation=70, fontsize=7)
    ax.set_ylabel("0.7–2.5 Hz 带内 RMS (µm, 对数)")
    ax.set_title(f"同一流程、不同文件：带内幅度跨 {rms.min():.2f}–{rms.max():.0f} µm（max/min {rms.max()/rms.min():.0f}×）", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25, which="both")

    ax = axes[1]
    ax.scatter(resid, rms, s=42, color="#1f77b4", alpha=0.9)
    for r in recs:
        if r["band_rms_um"] > 100 or r["resid_pct"] > 40:
            ax.annotate(r["short"], (r["resid_pct"], r["band_rms_um"]), fontsize=7, xytext=(2, 2), textcoords="offset points")
    ax.set_yscale("log")
    ax.set_xlabel("整段圆拟合残差 (%)"); ax.set_ylabel("带内 RMS (µm, 对数)")
    ax.set_title(f"幅度 vs 拟合残差：r = {stats['corr_rms_vs_resid_pct']:.2f}（残差大 → µm 被放大/失真）", fontsize=10.5)
    ax.grid(alpha=0.25, which="both")
    fig.suptitle("问题 2 检查：不同文件幅度数量级不同（批次 H，20 文件）", fontsize=12)
    fig.savefig(OUT / "cross_file_scale_spread.png", dpi=140)
    plt.close(fig)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("\n输出：", OUT)


if __name__ == "__main__":
    main()
