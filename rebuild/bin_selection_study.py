"""在“大致距离”附近的小窗口内，比较多种 range-bin 选择规则。

窗口定义：中心距离 -> 中心 bin；取中心左右各 half_width 个 bin（默认 2），
并且排除 bin 0（DC/泄漏）及越界 bin。

选择规则（只在候选 bin 内比较，不做全 128 bin 搜索）：
    power        平均功率最大（当前 demo 的基线）
    band_energy  0.7–2.0 Hz 带通位移 RMS 最大
    cardiac_snr  心率带峰值 PSD / 5–30 Hz 噪声中位数 最大
    band_fraction 心率带能量占比最大
    periodicity  心率带信号自相关峰最大（lag 0.4–1.5 s）
    composite    上面 pulse 指标 + RX 一致性 + 相邻 bin 相干性的 z-score 和

评估方式：把每个文件按时间对半分 H1 / H2：
    H1 上选 bin -> 在 H2 上评估；H2 上选 bin -> 在 H1 上评估（双向）。
独立评估指标用 hold-out 的心率带 SNR、自相关峰、心率带 RMS。
另外记录两种时间半段选出的 bin 是否一致（稳定性）以及各候选 bin 的平均指标。

用法（在项目根目录运行）：
    python rebuild/bin_selection_study.py --center-cm 15 --n 10 --seed 0
    python rebuild/bin_selection_study.py --center-cm 20 --n 10 --seed 1 --frames 3000
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
import core
import io_bin

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BAND_LOW, BAND_HIGH = 0.7, 2.0
SELECT_METHODS = ["power", "band_energy", "cardiac_snr", "band_fraction", "periodicity", "composite"]
METHOD_NICE = {
    "power": "最大功率",
    "band_energy": "心率带RMS",
    "cardiac_snr": "心率带SNR",
    "band_fraction": "心率带占比",
    "periodicity": "自相关周期",
    "composite": "综合评分",
}
COMPOSITE_KEYS = ["cardiac_rms_um", "cardiac_snr_db", "periodicity", "rx_coherence", "neighbor_coherence"]
METRIC_KEY = {
    "power": "power",
    "band_energy": "cardiac_rms_um",
    "cardiac_snr": "cardiac_snr_db",
    "band_fraction": "band_fraction",
    "periodicity": "periodicity",
}


def candidate_bins(center_bin: int, half_width: int = 2) -> list[int]:
    center_bin = int(center_bin)
    if not (1 <= center_bin < cfg.NUM_RANGE_BINS):
        raise ValueError(f"center bin 必须在 1..{cfg.NUM_RANGE_BINS - 1}，收到 {center_bin}")
    lo = max(1, center_bin - half_width)          # 明确排除 bin 0
    hi = min(cfg.NUM_RANGE_BINS - 1, center_bin + half_width)
    return list(range(lo, hi + 1))


def load_candidate_cube(path: Path, start_frame: int, n_frames: int, bins: list[int],
                        chunk: int = 250):
    """逐块只取候选 bin 的复数 -> cube [F,24,RX,B], valid [F,24]。"""
    cube = np.empty((n_frames, cfg.NUM_CHIRPS, cfg.NUM_RX, len(bins)), dtype=np.complex64)
    valid = np.empty((n_frames, cfg.NUM_CHIRPS), dtype=bool)
    for adc, v, f0, n in io_bin.iter_frames(path, start_frame, n_frames, chunk=chunk):
        i0 = f0 - start_frame
        cube[i0:i0 + n] = core.range_bins_complex(adc, bins)
        valid[i0:i0 + n] = v
    return cube, valid


def power_per_bin(cube: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """每个 bin 的平均功率（跨帧、有效 chirp、RX 平均）。"""
    cnt = float(valid.sum())
    if cnt <= 0:
        return np.zeros(cube.shape[-1], dtype=np.float64)
    p = np.abs(cube).astype(np.float64) ** 2             # [F,C,RX,B]
    return (p.mean(axis=2) * valid[:, :, None]).sum(axis=(0, 1)) / cnt


def autocorr_peak(sig: np.ndarray, fs: float = cfg.FRAME_RATE,
                  lag_lo: float = 0.4, lag_hi: float = 1.5) -> float:
    x = np.asarray(sig, dtype=np.float64)
    x = x - np.mean(x)
    if len(x) < 16 or np.dot(x, x) <= 1e-20:
        return 0.0
    n = len(x)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    X = np.fft.rfft(x, n=nfft)
    ac = np.fft.irfft(X * np.conj(X), n=nfft)[:n]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    lo = max(1, int(round(lag_lo * fs)))
    hi = min(n - 1, int(round(lag_hi * fs)))
    if hi <= lo:
        return 0.0
    return float(np.clip(np.max(ac[lo:hi + 1]), -1.0, 1.0))


def segment_metrics(disp_raw: np.ndarray, cube: np.ndarray, valid: np.ndarray,
                    s: int, e: int) -> list[dict]:
    """计算一个时间窗 [s:e] 内每个候选 bin 的指标。

    disp_raw: [F, TX, RX, B] 原始位移（µm，未去趋势）
    cube    : [F, 24, RX, B] 目标 bin 复数
    """
    T = e - s
    B = disp_raw.shape[-1]
    pwr = power_per_bin(cube[s:e], valid[s:e])
    bp_all = np.zeros((T, cfg.NUM_TX, cfg.NUM_RX, B), dtype=np.float64)
    out: list[dict] = []

    for j in range(B):
        rms, snr, frac, fp, hf, acf = [], [], [], [], [], []
        for tx in range(cfg.NUM_TX):
            for rx in range(cfg.NUM_RX):
                raw = disp_raw[s:e, tx, rx, j]
                if np.isfinite(raw).sum() < 32:
                    y = np.zeros(T, dtype=np.float64)
                else:
                    y = core.fill_and_detrend(raw)
                b = core.bandpass(y, BAND_LOW, BAND_HIGH, fs=cfg.FRAME_RATE, order=4)
                bp_all[:, tx, rx, j] = b
                m = core.channel_metrics(y, fs=cfg.FRAME_RATE)
                rms.append(float(np.std(b)))
                snr.append(float(m.get("cardiac_snr_db", np.nan)))
                frac.append(float(m.get("cardiac_band_fraction", np.nan)))
                fp.append(float(m.get("cardiac_peak_hz", np.nan)))
                hf.append(float(m.get("hf_noise_um", np.nan)))
                acf.append(autocorr_peak(b))

        rx_coh = []
        for tx in range(cfg.NUM_TX):
            C = np.corrcoef(bp_all[:, tx, :, j].T)
            off = C[~np.eye(cfg.NUM_RX, dtype=bool)]
            rx_coh.append(float(np.nanmean(off)))
        Ct = np.corrcoef(bp_all[:, :, 0, j].T)
        tx_coh = float(np.nanmean(Ct[np.triu_indices(cfg.NUM_TX, 1)]))

        out.append({
            "power": float(pwr[j]),
            "power_db": float(10.0 * np.log10(pwr[j] + 1e-30)),
            "cardiac_rms_um": float(np.nanmedian(rms)),
            "cardiac_snr_db": float(np.nanmedian(snr)),
            "band_fraction": float(np.nanmedian(frac)),
            "cardiac_peak_hz": float(np.nanmedian(fp)),
            "hf_noise_um": float(np.nanmedian(hf)),
            "periodicity": float(np.nanmedian(acf)),
            "rx_coherence": float(np.nanmean(rx_coh)),
            "tx_coherence": tx_coh,
        })

    # 相邻 bin 带通位移的通道级相关（中位数）
    for j in range(B):
        vals = []
        for j2 in (j - 1, j + 1):
            if not (0 <= j2 < B):
                continue
            cs = []
            for tx in range(cfg.NUM_TX):
                for rx in range(cfg.NUM_RX):
                    a = bp_all[:, tx, rx, j]
                    b = bp_all[:, tx, rx, j2]
                    sa, sb = np.std(a), np.std(b)
                    if sa > 1e-12 and sb > 1e-12:
                        cs.append(float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))
                    else:
                        cs.append(0.0)
            vals.append(float(np.nanmedian(cs)))
        out[j]["neighbor_coherence"] = float(np.nanmean(vals)) if vals else 0.0
    return out


def select_bin(metrics: list[dict], method: str) -> tuple[int, list[float]]:
    if method == "composite":
        score = np.zeros(len(metrics), dtype=np.float64)
        for k in COMPOSITE_KEYS:
            x = np.array([m[k] for m in metrics], dtype=np.float64)
            med = np.nanmedian(x)
            std = np.nanstd(x)
            if np.isfinite(std) and std > 1e-9:
                score += (x - med) / std
        score = np.nan_to_num(score, nan=0.0)
        return int(np.argmax(score)), score.tolist()
    key = METRIC_KEY[method]
    x = np.array([m[key] for m in metrics], dtype=np.float64)
    x = np.nan_to_num(x, nan=-np.inf)
    return int(np.argmax(x)), x.tolist()


def analyze_file(path: Path, center_bin: int, half_width: int, frames: int,
                 chirp_method: str):
    fs = io_bin.file_summary(path)
    warmup, winfo = io_bin.detect_warmup(path)
    start = warmup
    avail = max(0, min(fs["frames_in_file"], cfg.NUM_FRAMES) - start)
    n_frames = avail if not frames else min(frames, avail)
    if n_frames < 1500:
        raise RuntimeError(f"{path.name}: 可用帧太少 ({n_frames})")

    bins = candidate_bins(center_bin, half_width)
    cube, valid = load_candidate_cube(path, start, n_frames, bins)

    disp_raw = np.empty((n_frames, cfg.NUM_TX, cfg.NUM_RX, len(bins)), dtype=np.float64)
    for j in range(len(bins)):
        d, _ = core.displacement_series(cube[..., j], valid, method=chirp_method)
        disp_raw[..., j] = d

    full = segment_metrics(disp_raw, cube, valid, 0, n_frames)
    mid = n_frames // 2
    m1 = segment_metrics(disp_raw, cube, valid, 0, mid)
    m2 = segment_metrics(disp_raw, cube, valid, mid, n_frames)

    # 双向半段选择 + hold-out 评估
    evals = []
    for sel_metrics, eval_metrics, tag, sel_slice, eval_slice in [
        (m1, m2, "H1->H2", m1, m2),
        (m2, m1, "H2->H1", m2, m1),
    ]:
        for method in SELECT_METHODS:
            idx, score = select_bin(sel_metrics, method)
            ev = eval_metrics[idx]
            evals.append({
                "direction": tag,
                "method": method,
                "sel_bin": bins[idx],
                "sel_idx": idx,
                "eval_cardiac_snr_db": ev["cardiac_snr_db"],
                "eval_periodicity": ev["periodicity"],
                "eval_cardiac_rms_um": ev["cardiac_rms_um"],
                "eval_band_fraction": ev["band_fraction"],
                "eval_power_db": ev["power_db"],
                "eval_tx_coherence": ev["tx_coherence"],
            })

    # 半段选择稳定性：H1 选的 bin 是否等于 H2 选的 bin
    stability = {}
    for method in SELECT_METHODS:
        i1, _ = select_bin(m1, method)
        i2, _ = select_bin(m2, method)
        stability[method] = bool(i1 == i2)

    # oracle（在半段上直接挑该评估指标最好的 bin，作为上限参考）
    oracle = []
    for eval_metrics, tag in [(m1, "H1"), (m2, "H2")]:
        oracle.append({
            "direction": tag,
            "oracle_snr_db": float(max(m["cardiac_snr_db"] for m in eval_metrics)),
            "oracle_periodicity": float(max(m["periodicity"] for m in eval_metrics)),
            "oracle_rms_um": float(max(m["cardiac_rms_um"] for m in eval_metrics)),
        })

    # 距离像/全窗选择（供记录）
    full_choice = {}
    for method in SELECT_METHODS:
        idx, _ = select_bin(full, method)
        full_choice[method] = bins[idx]

    bin_rows = []
    for j, b in enumerate(bins):
        row = {
            "file": path.name, "bin": b, "range_cm": round(b * cfg.RANGE_STEP_M * 100, 1),
        }
        for k, v in full[j].items():
            row[f"full_{k}"] = v
        for k in ["cardiac_snr_db", "periodicity", "cardiac_rms_um", "power_db", "neighbor_coherence",
                  "rx_coherence", "tx_coherence"]:
            row[f"h1_{k}"] = m1[j][k]
            row[f"h2_{k}"] = m2[j][k]
        bin_rows.append(row)

    meta = {
        "file": path.name,
        "size_bytes": fs["size_bytes"],
        "warmup_frames": warmup,
        "frames_processed": n_frames,
        "duration_s": round(n_frames / cfg.FRAME_RATE, 2),
        "valid_chirp_ratio": float(valid.mean()),
        "bins": bins,
        "center_bin": center_bin,
        "evals": evals,
        "stability": stability,
        "oracle": oracle,
        "full_choice": full_choice,
        "bin_rows": bin_rows,
    }
    return meta


def summarize(metas: list[dict]) -> dict:
    # 收集每个方法在两个方向上的 held-out 指标
    by_method = {m: [] for m in SELECT_METHODS}
    for meta in metas:
        for ev in meta["evals"]:
            by_method[ev["method"]].append(ev)

    summary_methods = {}
    for method, rows in by_method.items():
        snr = np.array([r["eval_cardiac_snr_db"] for r in rows], float)
        per = np.array([r["eval_periodicity"] for r in rows], float)
        rms = np.array([r["eval_cardiac_rms_um"] for r in rows], float)
        bf = np.array([r["eval_band_fraction"] for r in rows], float)
        # 与 power 基线成对比较（按 file + direction）
        idx = {(m["file"], e["direction"]): e for m in metas for e in m["evals"] if e["method"] == "power"}
        diffs_snr, diffs_per = [], []
        for meta in metas:
            for e in meta["evals"]:
                if e["method"] != method:
                    continue
                base = idx.get((meta["file"], e["direction"]))
                if base is None:
                    continue
                diffs_snr.append(e["eval_cardiac_snr_db"] - base["eval_cardiac_snr_db"])
                diffs_per.append(e["eval_periodicity"] - base["eval_periodicity"])
        diffs_snr = np.array(diffs_snr, float)
        diffs_per = np.array(diffs_per, float)
        summary_methods[method] = {
            "n_evals": len(rows),
            "mean_cardiac_snr_db": float(np.mean(snr)),
            "median_cardiac_snr_db": float(np.median(snr)),
            "mean_periodicity": float(np.mean(per)),
            "median_periodicity": float(np.median(per)),
            "mean_cardiac_rms_um": float(np.mean(rms)),
            "mean_band_fraction": float(np.mean(bf)),
            "stability_rate": float(np.mean([m["stability"][method] for m in metas])),
            "mean_delta_snr_vs_power_db": float(np.mean(diffs_snr)),
            "mean_delta_periodicity_vs_power": float(np.mean(diffs_per)),
            "win_snr_vs_power": int(np.sum(diffs_snr > 1e-9)),
            "tie_snr_vs_power": int(np.sum(np.abs(diffs_snr) <= 1e-9)),
            "loss_snr_vs_power": int(np.sum(diffs_snr < -1e-9)),
            "win_per_vs_power": int(np.sum(diffs_per > 1e-9)),
            "tie_per_vs_power": int(np.sum(np.abs(diffs_per) <= 1e-9)),
            "loss_per_vs_power": int(np.sum(diffs_per < -1e-9)),
        }

    # oracle 与候选 bin 平均
    oracle_snr = np.array([o["oracle_snr_db"] for m in metas for o in m["oracle"]], float)
    oracle_per = np.array([o["oracle_periodicity"] for m in metas for o in m["oracle"]], float)
    oracle_rms = np.array([o["oracle_rms_um"] for m in metas for o in m["oracle"]], float)

    by_bin: dict[int, list[dict]] = {}
    for meta in metas:
        for r in meta["bin_rows"]:
            by_bin.setdefault(int(r["bin"]), []).append(r)
    bin_summary = []
    for b in sorted(by_bin):
        rs = by_bin[b]
        bin_summary.append({
            "bin": b,
            "range_cm": rs[0]["range_cm"],
            "n_files": len(rs),
            "mean_full_cardiac_snr_db": float(np.mean([r["full_cardiac_snr_db"] for r in rs])),
            "mean_full_periodicity": float(np.mean([r["full_periodicity"] for r in rs])),
            "mean_full_cardiac_rms_um": float(np.mean([r["full_cardiac_rms_um"] for r in rs])),
            "mean_full_power_db": float(np.mean([r["full_power_db"] for r in rs])),
            "mean_full_rx_coherence": float(np.mean([r["full_rx_coherence"] for r in rs])),
            "mean_full_neighbor_coherence": float(np.mean([r["full_neighbor_coherence"] for r in rs])),
        })

    # 各方法全窗选出 bin 的频次
    choice_counts = {m: {} for m in SELECT_METHODS}
    for meta in metas:
        for m in SELECT_METHODS:
            b = meta["full_choice"][m]
            choice_counts[m][b] = choice_counts[m].get(b, 0) + 1

    return {
        "n_files": len(metas),
        "methods": summary_methods,
        "oracle": {
            "mean_cardiac_snr_db": float(np.mean(oracle_snr)),
            "mean_periodicity": float(np.mean(oracle_per)),
            "mean_cardiac_rms_um": float(np.mean(oracle_rms)),
        },
        "bin_summary": bin_summary,
        "choice_counts_full": choice_counts,
    }


def make_plot(summary: dict, out_path: Path):
    methods = SELECT_METHODS
    nice = [METHOD_NICE[m] for m in methods]
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#d62728"]
    x = np.arange(len(methods))

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), constrained_layout=True)
    ax = axes[0, 0]
    vals = [summary["methods"][m]["mean_cardiac_snr_db"] for m in methods]
    ax.bar(x, vals, color=colors, width=0.65)
    ax.axhline(summary["oracle"]["mean_cardiac_snr_db"], color="k", ls="--", lw=1,
               label="oracle 上限")
    ax.set_xticks(x); ax.set_xticklabels(nice, rotation=25, ha="right")
    ax.set_ylabel("hold-out 心率带 SNR (dB)")
    ax.set_title("各规则：hold-out 心率带 SNR（均值）")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=9)

    ax = axes[0, 1]
    vals = [summary["methods"][m]["mean_periodicity"] for m in methods]
    ax.bar(x, vals, color=colors, width=0.65)
    ax.axhline(summary["oracle"]["mean_periodicity"], color="k", ls="--", lw=1,
               label="oracle 上限")
    ax.set_xticks(x); ax.set_xticklabels(nice, rotation=25, ha="right")
    ax.set_ylabel("hold-out 自相关峰")
    ax.set_title("各规则：hold-out 周期自相关（均值）")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=9)

    ax = axes[1, 0]
    vals = [summary["methods"][m]["stability_rate"] * 100 for m in methods]
    ax.bar(x, vals, color=colors, width=0.65)
    ax.set_ylim(0, 100)
    ax.set_xticks(x); ax.set_xticklabels(nice, rotation=25, ha="right")
    ax.set_ylabel("H1 与 H2 选择一致 (%)")
    ax.set_title("选择稳定性")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    bs = summary["bin_summary"]
    bns = [int(b["bin"]) for b in bs]
    snr_vals = [b["mean_full_cardiac_snr_db"] for b in bs]
    per_vals = [b["mean_full_periodicity"] for b in bs]
    ax.plot(bns, snr_vals, "o-", color="#1f77b4", label="心率带 SNR (dB)")
    ax.set_xlabel("候选 distance bin")
    ax.set_ylabel("平均心率带 SNR (dB)", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax2 = ax.twinx()
    ax2.plot(bns, per_vals, "s--", color="#ff7f0e", label="自相关峰")
    ax2.set_ylabel("平均自相关峰", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    ax.set_xticks(bns)
    ax.set_xticklabels([f"{b}\n({r:.0f}cm)" for b, r in zip(bns, [x["range_cm"] for x in bs])])
    ax.set_title("各候选 bin 的平均指标（全部文件，全窗）")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    if h1 or h2:
        ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)

    c = summary["config"]
    fig.suptitle(f"大致距离 {c['center_cm']:.0f} cm 附近（候选 bin {c['bins'][0]}–{c['bins'][-1]}）的 bin 选择规则对比（n={c['n_files']}）")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="指定距离窗内的 range-bin 选择规则实验")
    ap.add_argument("--center-cm", type=float, default=None,
                    help="大致测量距离 cm（如 15）；与 --center-bin 二选一")
    ap.add_argument("--center-bin", type=int, default=None,
                    help="直接指定中心 bin；缺省按 center-cm / RANGE_STEP 计算")
    ap.add_argument("--half-width", type=int, default=2, help="左右各取多少个 bin（默认 2）")
    ap.add_argument("--n", type=int, default=10, help="随机抽取文件数")
    ap.add_argument("--seed", type=int, default=None, help="随机种子；缺省随机")
    ap.add_argument("--frames", type=int, default=0, help="每个文件最多处理帧数；0=全部")
    ap.add_argument("--chirp-method", default="phase", choices=["select", "coherent", "phase"])
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "outputs" / "bin_selection_study"))
    args = ap.parse_args()

    if args.center_bin is None:
        center_cm = 15.0 if args.center_cm is None else args.center_cm
        center_bin = int(round(center_cm / (cfg.RANGE_STEP_M * 100)))
    else:
        center_bin = args.center_bin
        center_cm = center_bin * cfg.RANGE_STEP_M * 100
    bins = candidate_bins(center_bin, args.half_width)

    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    if not files:
        raise FileNotFoundError(f"数据目录没有 .bin: {cfg.DATA_DIR}")
    seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print(f"大致距离 {center_cm:.1f} cm -> 中心 bin {center_bin} "
          f"({center_bin * cfg.RANGE_STEP_M * 100:.1f} cm)，左右各 {args.half_width} 个，排除 bin 0")
    print("候选 bin: " + ", ".join(f"bin {b} ({b * cfg.RANGE_STEP_M * 100:.1f} cm)" for b in bins))
    print(f"随机抽样 {len(chosen)} 个文件 (seed={seed})，chirp 合成={args.chirp_method}" +
          (f"，每文件 {args.frames} 帧" if args.frames else "，每文件全帧"))

    t0 = time.time()
    metas = []
    for k, p in enumerate(chosen, 1):
        t1 = time.time()
        meta = analyze_file(p, center_bin, args.half_width, args.frames, args.chirp_method)
        metas.append(meta)
        print(f"[{k}/{len(chosen)}] {p.name}: {meta['frames_processed']} 帧, "
              f"warmup {meta['warmup_frames']} 帧, 有效 chirp {meta['valid_chirp_ratio']:.4f}, "
              f"耗时 {time.time() - t1:.1f}s, 全窗选择=" +
              ", ".join(f"{METHOD_NICE[m]}:bin{meta['full_choice'][m]}" for m in SELECT_METHODS))
        if k == 1:
            print("       候选 bin 全窗指标:")
            print("       " + f"{'bin':>4} {'范围cm':>6} {'功率dB':>7} {'心率RMS':>8} {'SNRdB':>7} {'周期':>6} {'边界相干':>8}")
            for b, r in zip(meta["bins"], [x for x in meta["bin_rows"]]):
                print(f"       {b:>4} {r['range_cm']:>6.1f} {r['full_power_db']:>7.1f} "
                      f"{r['full_cardiac_rms_um']:>8.2f} {r['full_cardiac_snr_db']:>7.2f} "
                      f"{r['full_periodicity']:>6.2f} {r['full_neighbor_coherence']:>8.2f}")

    summary = summarize(metas)
    summary["config"] = {
        "center_cm": center_cm,
        "center_bin": center_bin,
        "half_width": args.half_width,
        "bins": bins,
        "n_files": len(metas),
        "seed": seed,
        "frames": args.frames,
        "chirp_method": args.chirp_method,
        "elapsed_s": round(time.time() - t0, 1),
        "files": [m["file"] for m in metas],
    }

    print("\n" + "=" * 92)
    print("各选择规则汇总（双向 hold-out 合并，n_files=%d -> %d 次评估）:" % (
        len(metas), 2 * len(metas)))
    print(f"{'方法':<10} {'holdoutSNR':>11} {'holdout周期':>10} {'holdoutRMS':>10} "
          f"{'稳定性':>7} {'ΔSNR vs功率':>11} {'SNR胜/平/负':>12} {'Δ周期 vs功率':>12}")
    for m in SELECT_METHODS:
        s = summary["methods"][m]
        print(f"{METHOD_NICE[m]:<10} {s['mean_cardiac_snr_db']:>11.2f} {s['mean_periodicity']:>10.3f} "
              f"{s['mean_cardiac_rms_um']:>10.2f} {s['stability_rate'] * 100:>6.0f}% "
              f"{s['mean_delta_snr_vs_power_db']:>11.2f} "
              f"{s['win_snr_vs_power']:>3}/{s['tie_snr_vs_power']:<2}/{s['loss_snr_vs_power']:<2} "
              f"{s['mean_delta_periodicity_vs_power']:>+12.3f}")
    print(f"{'oracle':<10} {summary['oracle']['mean_cardiac_snr_db']:>11.2f} "
          f"{summary['oracle']['mean_periodicity']:>10.3f} {summary['oracle']['mean_cardiac_rms_um']:>10.2f}")

    print("\n各候选 bin 平均指标（全窗，跨文件平均）:")
    print(f"{'bin':>4} {'范围cm':>6} {'功率dB':>7} {'SNRdB':>7} {'周期':>6} {'RMSµm':>7} {'边界相干':>8} {'RX相干':>7}")
    for b in summary["bin_summary"]:
        print(f"{b['bin']:>4} {b['range_cm']:>6.1f} {b['mean_full_power_db']:>7.1f} "
              f"{b['mean_full_cardiac_snr_db']:>7.2f} {b['mean_full_periodicity']:>6.3f} "
              f"{b['mean_full_cardiac_rms_um']:>7.2f} {b['mean_full_neighbor_coherence']:>8.2f} "
              f"{b['mean_full_rx_coherence']:>7.2f}")

    print("\n全窗选出的 bin 频次:")
    for m in SELECT_METHODS:
        print("  " + f"{METHOD_NICE[m]:<8}: " + ", ".join(
            f"bin{b}×{n}" for b, n in sorted(summary["choice_counts_full"][m].items())))

    # CSV：候选 bin 明细 + 评估明细
    bin_csv = out_dir / "bin_metrics.csv"
    if metas:
        fieldnames = list(metas[0]["bin_rows"][0].keys())
        with open(bin_csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for meta in metas:
                for row in meta["bin_rows"]:
                    w.writerow(row)
    eval_csv = out_dir / "method_evals.csv"
    ev_rows = []
    for meta in metas:
        for ev in meta["evals"]:
            row = {"file": meta["file"], "bins": "|".join(map(str, meta["bins"])), **ev}
            ev_rows.append(row)
    if ev_rows:
        with open(eval_csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ev_rows[0].keys()))
            w.writeheader(); w.writerows(ev_rows)

    plot_path = out_dir / "bin_selection_summary.png"
    make_plot(summary, plot_path)

    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n输出:")
    print(f"  {plot_path}")
    print(f"  {bin_csv}")
    print(f"  {eval_csv}")
    print(f"  {out_dir / 'summary.json'}")
    print(f"总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
