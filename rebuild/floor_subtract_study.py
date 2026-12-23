"""去底噪带内 SNR 的选门实验。

核心指标（每个通道、每个候选 bin、每个时间窗）：
    y(t)       : 去线性趋势后的慢时间位移（µm，250 Hz）
    P(f_k)     : Welch PSD（nperseg=2048，Δf=0.12207 Hz，µm²/Hz）
    B = [f_L,f_U]  : 心率带（同时算 0.7–2.0 与 0.8–2.0 两档）
    HF = [hf_lo, hf_hi] Hz : 高频白噪底参考带（默认 30–100 Hz；可传 --hf-lo 5 --hf-hi 30 复现旧版）
    N_hat = median_{f in HF} P(f)                 高频底噪估计
    A_B   = mean_{f in B} P(f)                    带内平均 PSD（含底噪）
    rho_B = max(A_B - N_hat, 0) / N_hat           去底噪后的带内 SNR（线性，选门用）
    SNR_ex,dB = 10 log10(max(rho_B, eps))         去底噪带内 SNR（dB，展示/评估）
    SNR_ratio,dB = 10 log10(A_B / N_hat)          不扣底噪的均值/底噪（对照）
    SNR_peak,dB = 10 log10(max P_B / N_hat)       原始峰值/底噪（对照）
    A_B,dB = 10 log10(A_B)                        绝对带内平均 PSD（对照）

跨 12 通道聚合：对每个指标取中位数。
选门规则：在候选 bin 内取对应指标最大者。
评估：每个文件按时间前后对半 H1/H2，一半选门、另一半评估，双向合并；
    主评估指标为 held-out 的 SNR_ex,dB（0.8–2.0 Hz），同时报告 SNR_peak、自相关周期。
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
from scipy import signal

import config as cfg
import core
import io_bin
import bin_selection_study as bss

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EPS = 1e-12
BANDS = {"7": (0.7, 2.0), "8": (0.8, 2.0)}
HF_BAND = (30.0, 100.0)     # 白噪底参考带（默认 30–100 Hz，平台段；可在 main 用 --hf-lo/--hf-hi 覆盖）

RULES = ["power", "raw7", "raw8", "peak_hf", "ratio7", "ratio8", "rho7", "rho8"]
RULE_KEY = {
    "power": "power_db",
    "raw7": "mean7_db",
    "raw8": "mean8_db",
    "peak_hf": "snr_peak_db",
    "ratio7": "ratio7_db",
    "ratio8": "ratio8_db",
    "rho7": "rho7",
    "rho8": "rho8",
}
RULE_NICE = {
    "power": "最大功率",
    "raw7": "绝对带均值 0.7–2",
    "raw8": "绝对带均值 0.8–2",
    "peak_hf": "峰值/底噪（旧）",
    "ratio7": "均值/底噪 0.7–2",
    "ratio8": "均值/底噪 0.8–2",
    "rho7": "去底噪均值 0.7–2",
    "rho8": "去底噪均值 0.8–2",
}
CHANNEL_KEYS = [
    "floor_db", "mean7_db", "mean8_db", "ratio7_db", "ratio8_db",
    "rho7", "snr7_db", "rho8", "snr8_db", "snr_peak_db", "peak_hz",
    "excess_rms8_um", "periodicity",
]


def db(x: float) -> float:
    return float(10.0 * np.log10(max(float(x), EPS)))


def channel_metrics(y: np.ndarray, fs: float = cfg.FRAME_RATE) -> dict:
    """一条慢时间位移序列的 PSD 指标（含底噪扣除）。"""
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(y)
    if m.sum() < 64:
        return {}
    y = np.interp(np.arange(len(y)), np.flatnonzero(m), y[m])
    yd = core.fill_and_detrend(y)
    f, P = core.psd_welch(yd, fs=fs, nperseg=2048)
    df = float(f[1] - f[0])
    hf = (f >= HF_BAND[0]) & (f <= HF_BAND[1])
    floor = float(np.median(P[hf]))
    out = {"floor_db": db(floor)}
    for tag, (lo, hi) in BANDS.items():
        b = (f >= lo) & (f <= hi)
        Pb = P[b]
        mean = float(np.mean(Pb))
        rho = max(mean - floor, 0.0) / max(floor, EPS)
        out[f"mean{tag}_db"] = db(mean)
        out[f"ratio{tag}_db"] = db(mean / max(floor, EPS))
        out[f"rho{tag}"] = float(rho)
        out[f"snr{tag}_db"] = db(rho)
        if tag == "8":
            excess_power = float(np.sum(np.maximum(Pb - floor, 0.0)) * df)
            out["excess_rms8_um"] = float(np.sqrt(excess_power))
    b7 = (f >= BANDS["7"][0]) & (f <= BANDS["7"][1])
    ip = int(np.argmax(P[b7]))
    out["snr_peak_db"] = db(float(P[b7][ip]) / max(floor, EPS))
    out["peak_hz"] = float(f[b7][ip])
    bp = core.bandpass(yd, BANDS["7"][0], BANDS["7"][1], fs=fs, order=4)
    out["periodicity"] = bss.autocorr_peak(bp)
    return out


def aggregate_metrics(rows: list[dict]) -> dict:
    keys = [k for k in CHANNEL_KEYS if all(k in r for r in rows)]
    return {k: float(np.nanmedian([r[k] for r in rows])) for k in keys}


def segment_bin_metrics(disp: np.ndarray, cube: np.ndarray, valid: np.ndarray,
                        s: int, e: int) -> list[dict]:
    """返回每个候选 bin 的通道中位指标（len = bins）。"""
    T = e - s
    B = disp.shape[-1]
    pwr = bss.power_per_bin(cube[s:e], valid[s:e])
    out = []
    for j in range(B):
        rows = []
        for tx in range(cfg.NUM_TX):
            for rx in range(cfg.NUM_RX):
                rows.append(channel_metrics(disp[s:e, tx, rx, j]))
        agg = aggregate_metrics(rows)
        agg["power_db"] = db(pwr[j])
        out.append(agg)
    return out


def argmax_idx(metrics: list[dict], rule: str) -> int:
    key = RULE_KEY[rule]
    vals = np.array([m.get(key, np.nan) for m in metrics], dtype=np.float64)
    vals = np.nan_to_num(vals, nan=-np.inf)
    return int(np.argmax(vals))


def simulated_white_noise(n_real: int = 300, n: int = 6250, seed: int = 0,
                          floor_band: tuple[float, float] | None = None) -> dict:
    """纯白噪声下 peak/median 与 mean/median 的偏置参考。"""
    band = floor_band or HF_BAND
    rng = np.random.default_rng(seed)
    peak_db, mean_db, rho_db = [], [], []
    for _ in range(n_real):
        y = signal.detrend(rng.standard_normal(n))
        f, P = signal.welch(y, fs=cfg.FRAME_RATE, nperseg=2048, detrend=False)
        b = (f >= 0.7) & (f <= 2.0)
        ref = (f >= band[0]) & (f <= band[1])
        med = float(np.median(P[ref]))
        peak_db.append(db(float(P[b].max()) / med))
        mean = float(np.mean(P[b]))
        mean_db.append(db(mean / med))
        rho_db.append(db(max(mean - med, 0.0) / med))
    return {
        "n_realizations": n_real,
        "n_samples": n,
        "peak_over_median_db_mean": float(np.mean(peak_db)),
        "peak_over_median_db_p95": float(np.percentile(peak_db, 95)),
        "mean_over_median_db_mean": float(np.mean(mean_db)),
        "mean_over_median_db_p95": float(np.percentile(mean_db, 95)),
        "rho_db_mean": float(np.mean(rho_db)),
        "rho_db_median": float(np.median(rho_db)),
        "rho_positive_fraction": float(np.mean(np.array(rho_db) > -100)),
    }


def make_plots(summary: dict, out_dir: Path):
    rules = summary["rules_order"]
    nice = [RULE_NICE[r] for r in rules]
    vals = [summary["rules"][r]["mean_eval_snr8_db"] for r in rules]
    per = [summary["rules"][r]["mean_eval_periodicity"] for r in rules]
    stab = [summary["rules"][r]["stability_rate"] for r in rules]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), constrained_layout=True)
    colors = ["#7f7f7f"] * len(rules)
    for r, c in [("rho8", "#c44e52"), ("rho7", "#dd8452"), ("ratio8", "#4c72b0"),
                 ("peak_hf", "#55a868"), ("power", "#7f7f7f")]:
        if r in rules:
            colors[rules.index(r)] = c
    y = np.arange(len(rules))
    axes[0].barh(y, vals, color=colors, alpha=0.9)
    axes[0].set_yticks(y); axes[0].set_yticklabels(nice, fontsize=8)
    axes[0].invert_yaxis(); axes[0].set_xlabel("Hold-out 去底噪 SNR8 (dB)")
    axes[0].set_title("Hold-out 主指标")
    for i, v in enumerate(vals):
        axes[0].text(v + 0.15, i, f"{v:.2f}", va="center", fontsize=7)
    axes[0].grid(axis="x", alpha=0.3)
    axes[0].set_xlim(0, max(vals) * 1.15 + 0.5)

    axes[1].barh(y, per, color=colors, alpha=0.9)
    axes[1].set_yticks(y); axes[1].set_yticklabels([]); axes[1].invert_yaxis()
    axes[1].set_xlabel("Hold-out 自相关周期")
    axes[1].set_title("Hold-out 周期性")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].set_xlim(0, max(per) * 1.2 + 0.02)

    axes[2].barh(y, stab, color=colors, alpha=0.9)
    axes[2].set_yticks(y); axes[2].set_yticklabels([]); axes[2].invert_yaxis()
    axes[2].set_xlabel("H1/H2 选 bin 一致率")
    axes[2].set_title("半段稳定性")
    axes[2].set_xlim(0, 1.05); axes[2].grid(axis="x", alpha=0.3)
    for i, v in enumerate(stab):
        axes[2].text(v + 0.015, i, f"{v:.0%}", va="center", fontsize=7)

    fig.suptitle(f"去底噪均值 SNR 选门对比（{summary['config']['n_files']} 文件，"
                 f"候选 bin {summary['config']['bins']}）", fontsize=11)
    fig.savefig(out_dir / "rule_comparison.png", dpi=160)
    plt.close(fig)

    # 每 bin 的底噪与带内均值（control for file offset）及 SNR
    bins = summary["config"]["bins"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    data_floor = []
    for j, b in enumerate(bins):
        vals = []
        for rec in summary["per_file_bin"]:
            arr = rec["bin_floor_db"]
            vals.append(arr[j] - np.mean(arr))
        data_floor.append(vals)
    bp = axes[0].boxplot(data_floor, tick_labels=[f"bin{b}" for b in bins], patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#9ecae1")
    axes[0].axhline(0, color="k", lw=0.7, ls="--")
    axes[0].set_ylabel("相对文件均值的底噪 (dB)")
    hf = summary["config"].get("hf_band", [5.0, 30.0])
    axes[0].set_title(f"同一文件内各 bin 的 {hf[0]:.0f}–{hf[1]:.0f} Hz 底噪差异")
    axes[0].grid(axis="y", alpha=0.3)

    snr_bins = [summary["per_bin"][str(b)]["mean_snr8_db"] for b in bins]
    floor_bins = [summary["per_bin"][str(b)]["mean_floor_db"] for b in bins]
    raw_bins = [summary["per_bin"][str(b)]["mean_mean8_db"] for b in bins]
    x = np.arange(len(bins))
    axes[1].plot(x, snr_bins, "o-", color="#c44e52", label="去底噪 SNR8")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"bin{b}\n{b*cfg.RANGE_STEP_M*100:.1f}cm" for b in bins], fontsize=8)
    axes[1].set_ylabel("均值 (dB)")
    axes[1].set_title("各候选 bin 的去底噪 SNR8（全窗）")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.savefig(out_dir / "bin_floor_snr.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--hf-lo", type=float, default=30.0, help="白噪底参考带下界 Hz（默认 30）")
    ap.add_argument("--hf-hi", type=float, default=100.0, help="白噪底参考带上界 Hz（默认 100）")
    ap.add_argument("--out-dir", type=str, default="rebuild/outputs/floor_subtract_study")
    args = ap.parse_args()

    global HF_BAND
    HF_BAND = (float(args.hf_lo), float(args.hf_hi))
    print(f"白噪底参考带: {HF_BAND[0]:.0f}–{HF_BAND[1]:.0f} Hz")

    t0 = time.time()
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    rng = random.Random(args.seed)
    chosen = rng.sample(files, min(args.n, len(files)))
    center_bin = int(round(args.center_cm / (cfg.RANGE_STEP_M * 100.0)))
    bins = bss.candidate_bins(center_bin, args.half_width)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"文件数 {len(chosen)}，seed={args.seed}，center={args.center_cm}cm，候选 bin={bins}")

    metas, bin_rows, eval_rows = [], [], []
    for fi, path in enumerate(chosen, 1):
        t1 = time.time()
        warmup, _ = io_bin.detect_warmup(path)
        n = cfg.NUM_FRAMES - warmup if not args.frames else min(args.frames, cfg.NUM_FRAMES - warmup)
        cube, valid = bss.load_candidate_cube(path, warmup, n, bins)
        disp = np.empty((n, cfg.NUM_TX, cfg.NUM_RX, len(bins)), dtype=np.float64)
        for j in range(len(bins)):
            d, _ = core.displacement_series(cube[..., j], valid, method="phase")
            disp[..., j] = d
        full = segment_bin_metrics(disp, cube, valid, 0, n)
        mid = n // 2
        m1 = segment_bin_metrics(disp, cube, valid, 0, mid)
        m2 = segment_bin_metrics(disp, cube, valid, mid, n)

        evals = []
        for sel_m, ev_m, tag in [(m1, m2, "H1->H2"), (m2, m1, "H2->H1")]:
            for rule in RULES:
                idx = argmax_idx(sel_m, rule)
                ev = ev_m[idx]
                evals.append({
                    "file": path.name, "direction": tag, "rule": rule,
                    "sel_bin": bins[idx],
                    "eval_snr8_db": ev.get("snr8_db", np.nan),
                    "eval_rho8": ev.get("rho8", np.nan),
                    "eval_ratio8_db": ev.get("ratio8_db", np.nan),
                    "eval_snr_peak_db": ev.get("snr_peak_db", np.nan),
                    "eval_periodicity": ev.get("periodicity", np.nan),
                    "eval_power_db": ev.get("power_db", np.nan),
                })
        eval_rows.extend(evals)

        stab = {}
        for rule in RULES:
            stab[rule] = bool(argmax_idx(m1, rule) == argmax_idx(m2, rule))
        full_choice = {rule: bins[argmax_idx(full, rule)] for rule in RULES}
        ev_by_rule = {rule: [e for e in evals if e["rule"] == rule] for rule in RULES}
        oracle = []
        for ev_m, tag in [(m1, "H1"), (m2, "H2")]:
            best = max(ev_m, key=lambda z: z.get("snr8_db", -np.inf))
            oracle.append({"direction": tag, "best_snr8_db": float(best["snr8_db"]),
                           "best_bin": bins[ev_m.index(best)]})

        for j, b in enumerate(bins):
            row = {"file": path.name, "bin": b, "range_cm": round(b * cfg.RANGE_STEP_M * 100, 1)}
            for k, v in full[j].items():
                row[f"full_{k}"] = v
            bin_rows.append(row)

        meta = {
            "file": path.name, "frames": n, "warmup_frames": warmup,
            "bin_floor_db": [full[j]["floor_db"] for j in range(len(bins))],
            "bin_mean8_db": [full[j]["mean8_db"] for j in range(len(bins))],
            "full_choice": full_choice, "stability": stab,
            "evals": evals, "oracle": oracle,
        }
        metas.append(meta)
        print(f"[{fi:2d}/{len(chosen)}] {path.name[:30]:30s} "
              f"full: " + " ".join(f"{r}:b{full_choice[r]}" for r in ["power", "peak_hf", "ratio8", "rho8"]) +
              f" | {time.time()-t1:.1f}s")

    # ===== summary =====
    rules_sum = {}
    for rule in RULES:
        rows = [e for m in metas for e in m["evals"] if e["rule"] == rule]
        snr8 = np.array([e["eval_snr8_db"] for e in rows], float)
        peak = np.array([e["eval_snr_peak_db"] for e in rows], float)
        per = np.array([e["eval_periodicity"] for e in rows], float)
        base = [e for m in metas for e in m["evals"] if e["rule"] == "power"]
        b8 = np.array([e["eval_snr8_db"] for e in base], float)
        d = snr8 - b8
        win = int((d > 0.05).sum()); loss = int((d < -0.05).sum()); tie = len(d) - win - loss
        # vs peak_hf rule
        basep = [e for m in metas for e in m["evals"] if e["rule"] == "peak_hf"]
        bp8 = np.array([e["eval_snr8_db"] for e in basep], float)
        dp = snr8 - bp8
        wp = int((dp > 0.05).sum()); lp = int((dp < -0.05).sum()); tp = len(dp) - wp - lp
        rules_sum[rule] = {
            "mean_eval_snr8_db": float(np.mean(snr8)),
            "median_eval_snr8_db": float(np.median(snr8)),
            "mean_eval_snr_peak_db": float(np.mean(peak)),
            "mean_eval_periodicity": float(np.mean(per)),
            "delta_vs_power_db": float(np.mean(d)),
            "win_power": win, "tie_power": tie, "loss_power": loss,
            "delta_vs_peak_db": float(np.mean(dp)),
            "win_peak": wp, "tie_peak": tp, "loss_peak": lp,
            "stability_rate": float(np.mean([m["stability"][rule] for m in metas])),
            "choice_counts_full": {str(b): sum(1 for m in metas if m["full_choice"][rule] == b) for b in bins},
            "mean_sel_bin": float(np.mean([e["sel_bin"] for e in rows])),
        }

    oracle_vals = [o["best_snr8_db"] for m in metas for o in m["oracle"]]
    rules_sum["_oracle"] = {"mean_eval_snr8_db": float(np.mean(oracle_vals))}

    bin_summary = {}
    for j, b in enumerate(bins):
        vals = {k: [] for k in ["floor_db", "mean8_db", "mean7_db", "snr8_db", "snr7_db", "ratio8_db",
                                "snr_peak_db", "rho8", "power_db", "periodicity"]}
        for row in bin_rows:
            if row["bin"] != b:
                continue
            for k in vals:
                vals[k].append(row[f"full_{k}"])
        bin_summary[str(b)] = {f"mean_{k}": float(np.mean(v)) for k, v in vals.items()}

    floor_ranges, adj_diffs, within_std = [], [], []
    for m in metas:
        a = np.array(m["bin_floor_db"], float)
        floor_ranges.append(float(a.max() - a.min()))
        within_std.append(float(a.std()))
        adj_diffs.extend(np.abs(np.diff(a)).tolist())

    noise_sim = simulated_white_noise(floor_band=HF_BAND)
    summary = {
        "config": {"n_files": len(metas), "seed": args.seed, "center_cm": args.center_cm,
                   "bins": bins, "nperseg": 2048, "delta_f": float(250.0 / 2048),
                   "hf_band": [float(HF_BAND[0]), float(HF_BAND[1])],
                   "frames_mode": "all", "files": [m["file"] for m in metas]},
        "rules_order": RULES,
        "rule_names": RULE_NICE,
        "rules": rules_sum,
        "per_bin": bin_summary,
        "floor_stats": {
            "per_file_range_db_median": float(np.median(floor_ranges)),
            "per_file_range_db_max": float(np.max(floor_ranges)),
            "within_file_std_db_median": float(np.median(within_std)),
            "within_file_std_db_max": float(np.max(within_std)),
            "adjacent_diff_db_median": float(np.median(adj_diffs)),
            "adjacent_diff_db_p90": float(np.percentile(adj_diffs, 90)),
            "adjacent_diff_db_max": float(np.max(adj_diffs)),
        },
        "noise_sim": noise_sim,
        "per_file_bin": metas,
    }

    # write csv
    with open(out_dir / "bin_metrics.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(bin_rows[0].keys()))
        w.writeheader(); w.writerows(bin_rows)
    with open(out_dir / "method_evals.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(eval_rows[0].keys()))
        w.writeheader(); w.writerows(eval_rows)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    make_plots(summary, out_dir)

    print("\n===== 规则汇总（主指标：hold-out 去底噪 SNR 0.8–2.0 dB） =====")
    print(f"{'rule':10s} {'SNR8':>7s} {'peak':>7s} {'period':>7s} {'dPower':>7s} {'W/T/L':>8s} {'stab':>6s} {'choice':>16s}")
    for r in RULES:
        s = rules_sum[r]
        ch = ",".join(f"b{b}:{c}" for b, c in s["choice_counts_full"].items() if c)
        print(f"{r:10s} {s['mean_eval_snr8_db']:7.2f} {s['mean_eval_snr_peak_db']:7.2f} "
              f"{s['mean_eval_periodicity']:7.3f} {s['delta_vs_power_db']:+7.2f} "
              f"{s['win_power']:2d}/{s['tie_power']:2d}/{s['loss_power']:2d} {s['stability_rate']:6.0%} {ch:>16s}")
    print(f"oracle     {rules_sum['_oracle']['mean_eval_snr8_db']:7.2f}")
    print("\n各 bin 全窗平均（floor/mean8/SNR8/SNR7/peak/power dB）:")
    for b in bins:
        s = bin_summary[str(b)]
        print(f"bin{b}: floor={s['mean_floor_db']:.2f} mean8={s['mean_mean8_db']:.2f} "
              f"SNR8={s['mean_snr8_db']:.2f} SNR7={s['mean_snr7_db']:.2f} "
              f"peak={s['mean_snr_peak_db']:.2f} power={s['mean_power_db']:.2f} per={s['mean_periodicity']:.3f}")
    print(f"\n底噪离散: per-file range median={summary['floor_stats']['per_file_range_db_median']:.2f} dB, "
          f"adjacent diff median={summary['floor_stats']['adjacent_diff_db_median']:.2f} dB")
    print(f"白噪声模拟: peak/median mean={noise_sim['peak_over_median_db_mean']:.2f} dB, "
          f"mean/median mean={noise_sim['mean_over_median_db_mean']:.2f} dB")
    print(f"\n输出: {out_dir}\n总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
