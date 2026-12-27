"""对比同一个 TX 组内 8 个 chirp 的不同用法，回答：
    “chirp 是选一个（select）好，还是平均（coherent / phase）好？”

策略：
    select   —— 每帧每 TX 只取第 1 个有效 chirp（只用 1/8 数据）
    coherent —— 每帧每 TX 的 8 个 chirp 先做复数平均，再取相位
    phase    —— 每帧每 TX 的 8 个 chirp 拼成 2 kHz 慢时间序列逐 chirp 解缠，
                再按帧平均位移（默认推荐）
    all24    —— 对照组：不区分 TX，把 24 个 chirp 直接复数平均（3TX 数据上是错误做法）

每次运行从 G:/data_summer/腕部 随机抽 N 个文件（打印种子，可复现），
在所有 12 个通道上成对比较：高频相位噪声（>10 Hz RMS）、心率带峰值 SNR 等。

用法：
    python experiments/chirp_study.py                      # 随机抽 8 个文件
    python experiments/chirp_study.py --n 6 --seed 0       # 固定种子可复现
    python experiments/chirp_study.py --frames 3000        # 每个文件只用前 3000 帧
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
import numpy as np

import config as cfg
import core
import io_bin

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

METHODS = ["select", "coherent", "phase"]
NICE = {"select": "单选 1 个 chirp", "coherent": "复数平均", "phase": "逐 chirp 相位平均",
        "all24": "24 chirp 混合(对照)"}
COLORS = {"select": "#7f7f7f", "coherent": "#1f77b4", "phase": "#2ca02c", "all24": "#d62728"}


def analyze_file(path: Path, frames: int | None):
    fs = io_bin.file_summary(path)
    warmup, winfo = io_bin.detect_warmup(path)
    start = warmup
    avail = max(0, min(fs["frames_in_file"], cfg.NUM_FRAMES) - start)
    n_frames = avail if not frames else min(frames, avail)
    if n_frames < 500:
        raise RuntimeError(f"{path.name}: 可用帧太少 ({n_frames})")

    n_prof = min(600, n_frames)
    profile, _ = core.range_profile_from_file(path, start, n_prof)
    target_bin = core.pick_target_bin(profile)
    cube, valid = core.load_bin_cube(path, start, n_frames, target_bin)
    tx_off = core.tx_group_phase_offset(cube, valid, rx=0)

    rows = []
    diag_info = {}

    for method in METHODS:
        disp, diag = core.displacement_series(cube, valid, method=method)
        if method == "coherent":
            diag_info["coherence_gain"] = float(np.mean([d["coherence_gain_mean"] for d in diag["per_tx"]]))
        if method == "phase":
            diag_info["within_frame_std_um"] = float(np.mean([d["within_frame_std_um_mean"] for d in diag["per_tx"]]))
        for tx in range(cfg.NUM_TX):
            for rx in range(cfg.NUM_RX):
                x = core.fill_and_detrend(disp[:, tx, rx])
                m = core.channel_metrics(x)
                rows.append({"file": path.name, "method": method, "channel": f"tx{tx}_rx{rx}",
                             "tx": tx, "rx": rx, **m})

    # 对照组：24 个 chirp 混合平均（不区分 TX）
    d24 = core.naive_all24_series(cube, valid)
    for rx in range(cfg.NUM_RX):
        x = core.fill_and_detrend(d24[:, rx])
        m = core.channel_metrics(x)
        rows.append({"file": path.name, "method": "all24", "channel": f"all_rx{rx}",
                     "tx": -1, "rx": rx, **m})

    meta = {
        "file": path.name,
        "warmup_frames": warmup,
        "frames_processed": n_frames,
        "target_bin": target_bin,
        "target_range_cm": round(target_bin * cfg.RANGE_STEP_M * 100, 1),
        "valid_chirp_ratio": float(valid.mean()),
        "tx_phase_offset_rad": tx_off,
        "tx_mode": "TX有相位差" if tx_off > 0.5 else "TX同相",
        "diag": diag_info,
    }
    return meta, rows


def paired_improvements(rows: list[dict]) -> dict:
    """以 select 为基准，按 (file, channel) 成对计算指标变化。"""
    idx = {(r["file"], r["method"], r["channel"]): r for r in rows}
    out = {}
    for method in ["coherent", "phase", "all24"]:
        hf_gain, snr_gain = [], []
        for (fn, m, ch), r in idx.items():
            if m != "select":
                continue
            if method == "all24":
                ch2 = f"all_rx{r['rx']}"
            else:
                ch2 = ch
            r2 = idx.get((fn, method, ch2))
            if r2 is None:
                continue
            hf_gain.append(20 * np.log10((r["hf_noise_um"] + 1e-9) / (r2["hf_noise_um"] + 1e-9)))
            snr_gain.append(r2["cardiac_snr_db"] - r["cardiac_snr_db"])
        out[method] = {"hf_reduction_db_median": float(np.median(hf_gain)),
                       "snr_gain_db_median": float(np.median(snr_gain)),
                       "n_pairs": len(hf_gain)}
    return out


def main():
    ap = argparse.ArgumentParser(description="chirp 合成策略对比实验")
    ap.add_argument("--n", type=int, default=8, help="随机抽取的文件数")
    ap.add_argument("--seed", type=int, default=None, help="随机种子；缺省随机生成并打印")
    ap.add_argument("--frames", type=int, default=0, help="每个文件处理的帧数；0=全部")
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "outputs" / "chirp_study"))
    args = ap.parse_args()

    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    if not files:
        raise FileNotFoundError(f"数据目录没有 .bin: {cfg.DATA_DIR}")
    seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print(f"随机抽样 {len(chosen)} 个文件 (seed={seed}，可用 --seed {seed} 复现):")
    for p in chosen:
        print("   ", p.name)

    t0 = time.time()
    metas, all_rows = [], []
    for k, p in enumerate(chosen, 1):
        meta, rows = analyze_file(p, args.frames or None)
        metas.append(meta)
        all_rows.extend(rows)
        print(f"[{k}/{len(chosen)}] {p.name}: bin {meta['target_bin']} ({meta['target_range_cm']:.0f} cm), "
              f"{meta['frames_processed']} 帧, 丢开头 {meta['warmup_frames']} 帧, "
              f"TX 相位差 {meta['tx_phase_offset_rad']:.2f} rad -> {meta['tx_mode']}, "
              f"coherent 增益 {meta['diag'].get('coherence_gain', float('nan')):.4f}, "
              f"帧内 chirp 离散度 {meta['diag'].get('within_frame_std_um', float('nan')):.2f} µm")

    # ---------------- 逐文件中位数表 ----------------
    by_file = {}
    for r in all_rows:
        by_file.setdefault((r["file"], r["method"]), []).append(r)
    file_medians = {}
    for (fn, method), rs in by_file.items():
        file_medians.setdefault(fn, {})[method] = {
            "hf_noise_um": float(np.median([r["hf_noise_um"] for r in rs])),
            "cardiac_snr_db": float(np.median([r["cardiac_snr_db"] for r in rs])),
            "std_um": float(np.median([r["std_um"] for r in rs])),
            "cardiac_peak_hz": float(np.median([r["cardiac_peak_hz"] for r in rs])),
        }

    print("\n" + "=" * 92)
    print("逐文件结果（12 通道中位数）:  hf_noise_µm(>10Hz) / cardiac_SNR_dB")
    head = f"{'file':<38}{'bin':>4} {'mode':<10} " + " ".join(f"{m:>17}" for m in METHODS + ["all24"])
    print(head)
    for meta in metas:
        fn = meta["file"]
        med = file_medians[fn]
        cells = []
        for m in METHODS + ["all24"]:
            cells.append(f"{med[m]['hf_noise_um']:6.2f} / {med[m]['cardiac_snr_db']:6.2f}")
        print(f"{fn[:38]:<38}{meta['target_bin']:>4} {(meta['tx_mode']):<10} "
              + " ".join(f"{c:>17}" for c in cells))

    # ---------------- 汇总 ----------------
    agg = {}
    print("\n" + "=" * 92)
    print("汇总（各文件 12 通道中位数再取中位数）:")
    print(f"{'method':<28}{'hf_noise_µm':>13}{'cardiac_SNR_dB':>16}{'std_µm':>10}")
    for m in METHODS + ["all24"]:
        vals_hf = [file_medians[mt["file"]][m]["hf_noise_um"] for mt in metas]
        vals_snr = [file_medians[mt["file"]][m]["cardiac_snr_db"] for mt in metas]
        vals_std = [file_medians[mt["file"]][m]["std_um"] for mt in metas]
        agg[m] = {"hf_noise_um_median": float(np.median(vals_hf)),
                  "cardiac_snr_db_median": float(np.median(vals_snr)),
                  "std_um_median": float(np.median(vals_std))}
        print(f"{NICE[m]:<28}{agg[m]['hf_noise_um_median']:13.2f}"
              f"{agg[m]['cardiac_snr_db_median']:16.2f}{agg[m]['std_um_median']:10.2f}")

    paired = paired_improvements(all_rows)
    print("\n相对 select 的成对提升（正数=比单选更好）:")
    for m in ["coherent", "phase", "all24"]:
        print(f"  {NICE[m]:<20} 降噪 {paired[m]['hf_reduction_db_median']:+6.2f} dB | "
              f"心率 SNR {paired[m]['snr_gain_db_median']:+6.2f} dB")

    # 仅看 3TX 文件上 all24 的损失
    tx3_files = {mt["file"] for mt in metas if mt["tx_phase_offset_rad"] > 0.5}
    if tx3_files:
        p3 = [r for r in all_rows if r["file"] in tx3_files]
        print(f"\n仅 TX 相位差>0.5 rad 的文件 ({len(tx3_files)} 个) 上 24-chirp 混合平均相对 select 的变化:",
              f"降噪 {paired_improvements(p3)['all24']['hf_reduction_db_median']:+.2f} dB, "
              f"SNR {paired_improvements(p3)['all24']['snr_gain_db_median']:+.2f} dB")

    # ---------------- 保存 ----------------
    with open(out_dir / "chirp_study_channels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "method", "channel", "hf_noise_um", "cardiac_snr_db",
                    "cardiac_peak_hz", "cardiac_band_fraction", "std_um", "p2p_um"])
        for r in all_rows:
            w.writerow([r["file"], r["method"], r["channel"],
                        round(r["hf_noise_um"], 4), round(r["cardiac_snr_db"], 4),
                        round(r["cardiac_peak_hz"], 4), round(r["cardiac_band_fraction"], 4),
                        round(r["std_um"], 4), round(r["p2p_um"], 3)])

    summary = {"seed": seed, "n_files": len(chosen), "frames_arg": args.frames,
               "files": metas, "per_file_medians": file_medians,
               "aggregate": agg, "paired_vs_select": paired,
               "tx3_files": sorted(tx3_files),
               "elapsed_s": round(time.time() - t0, 1)}
    with open(out_dir / "chirp_study_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    # ---------------- 对比图 ----------------
    n = len(metas)
    x = np.arange(n)
    width = 0.2
    fig, axes = plt.subplots(2, 1, figsize=(max(10, 1.4 * n), 7), constrained_layout=True)
    for ax, key, ylab, title in [
        (axes[0], "hf_noise_um", "HF 噪声 RMS (>10 Hz, µm)", "高频相位噪声（越低越好）"),
        (axes[1], "cardiac_snr_db", "心率带峰值 SNR (dB)", "心率带峰值 SNR（越高越好）"),
    ]:
        for i, m in enumerate(METHODS + ["all24"]):
            vals = [file_medians[mt["file"]][m][key] for mt in metas]
            ax.bar(x + (i - 1.5) * width, vals, width, color=COLORS[m], label=NICE[m])
        ax.set_xticks(x)
        ax.set_xticklabels([mt["file"][:22] for mt in metas], rotation=18, ha="right", fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, ncol=4, loc="upper right")
    fig.savefig(out_dir / "chirp_study.png", dpi=140)
    plt.close(fig)

    print(f"\n输出: {out_dir}  (chirp_study.png / chirp_study_channels.csv / chirp_study_summary.json)")
    print(f"用时 {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
