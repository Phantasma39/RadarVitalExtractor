"""最基本、最清晰的单文件 Demo：

    随机抽一个 .bin  ->  读 ADC  ->  range FFT  ->  选最强距离门  ->  chirp 合成
    ->  相位转位移  ->  出图/CSV/JSON

用法（在项目根目录运行）：
    python experiments/demo.py                      # 随机抽一个文件
    python experiments/demo.py --seed 3             # 指定随机种子，方便复现
    python experiments/demo.py --file adc_data_Raw_11_12.bin
    python experiments/demo.py --method select      # select / coherent / phase
    python experiments/demo.py --bin 15 --frames 3000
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


def pick_file(args) -> Path:
    if args.file:
        p = Path(args.file)
        if not p.exists():
            p = cfg.DATA_DIR / args.file
        if not p.exists():
            raise FileNotFoundError(f"找不到文件: {args.file}")
        return p
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    if not files:
        raise FileNotFoundError(f"数据目录里没有 .bin: {cfg.DATA_DIR}")
    rng = random.Random(args.seed) if args.seed is not None else random.Random()
    return rng.choice(files)


def main():
    ap = argparse.ArgumentParser(description="IWR1843 .bin 最基本处理 Demo")
    ap.add_argument("--file", default=None, help="指定文件名或完整路径；缺省随机抽一个")
    ap.add_argument("--seed", type=int, default=None, help="随机种子（可复现）")
    ap.add_argument("--frames", type=int, default=0, help="最多处理多少帧；0=全部剩余帧")
    ap.add_argument("--bin", type=int, default=None, help="手动指定目标 range bin；缺省自动取最强")
    ap.add_argument("--method", default=cfg.DEFAULT_CHIRP_METHOD,
                    choices=["select", "coherent", "phase"], help="chirp 合成方式")
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "outputs"))
    args = ap.parse_args()

    t0 = time.time()
    path = pick_file(args)
    stem = path.stem
    out_dir = Path(args.out_dir) / stem
    out_dir.mkdir(parents=True, exist_ok=True)

    fs = io_bin.file_summary(path)
    print("=" * 78)
    print(f"文件: {path.name}")
    print(f"大小: {fs['size_bytes']:,} B / 期望 {fs['expected_bytes']:,} B "
          f"-> {fs['frames_in_file']} 帧 ({fs['frames_in_file'] / cfg.FRAME_RATE:.2f} s)"
          + ("  [OK]" if fs["exact_match"] else "  [大小与默认配置不一致!]"))

    warmup, winfo = io_bin.detect_warmup(path)
    print(f"开头零填充检查: 前 {winfo['checked_frames']} 帧中有 {winfo['bad_frame_count']} 帧含整段 0，"
          f"丢弃前 {warmup} 帧 -> 从第 {warmup} 帧开始 ({warmup / cfg.FRAME_RATE:.2f} s)")

    start = warmup
    available = max(0, min(fs["frames_in_file"], cfg.NUM_FRAMES) - start)
    if args.frames and args.frames > 0:
        n_frames = min(args.frames, available)
    else:
        n_frames = available
    if n_frames < 250:
        raise RuntimeError(f"可用帧数太少: {n_frames}")
    print(f"参与处理: {n_frames} 帧 ({n_frames / cfg.FRAME_RATE:.2f} s)")

    # 1) 距离像（前 600 帧足够）
    n_prof = min(600, n_frames)
    profile, valid_ratio = core.range_profile_from_file(path, start, n_prof)
    target_bin = args.bin if args.bin is not None else core.pick_target_bin(profile)
    if not (0 <= target_bin < cfg.NUM_RANGE_BINS):
        raise ValueError(f"target bin 超出范围 0..{cfg.NUM_RANGE_BINS - 1}")
    range_cm = target_bin * cfg.RANGE_STEP_M * 100.0
    print(f"目标距离门: bin {target_bin} ≈ {range_cm:.0f} cm "
          f"(前 {n_prof} 帧平均距离像峰值, 有效 chirp 比例 {valid_ratio:.3f})")

    # 2) 逐块读取全段，只保留目标 bin 的复数
    cube = np.empty((n_frames, cfg.NUM_CHIRPS, cfg.NUM_RX), dtype=np.complex64)
    valid = np.empty((n_frames, cfg.NUM_CHIRPS), dtype=bool)
    for adc, v, f0, n in io_bin.iter_frames(path, start, n_frames):
        cube[f0 - start:f0 - start + n] = core.range_bin_complex(adc, target_bin)
        valid[f0 - start:f0 - start + n] = v
    print(f"有效 chirp 比例（处理后）: {valid.mean():.4f}")

    # 3) chirp 合成 + 相位转位移
    disp, diag = core.displacement_series(cube, valid, method=args.method)

    # 4) 去趋势
    disp_um = np.empty_like(disp)
    for tx in range(cfg.NUM_TX):
        for rx in range(cfg.NUM_RX):
            disp_um[:, tx, rx] = core.fill_and_detrend(disp[:, tx, rx])

    # 5) 指标
    metrics = {}
    print("-" * 78)
    print(f"chirp 合成方式: {args.method}   (每组 8 个 chirp, 3 TX × 4 RX = 12 通道)")
    print(f"{'通道':>8} {'std(µm)':>9} {'p2p(µm)':>9} {'HF噪(µm)':>10} {'心率峰Hz':>9} {'心率SNR dB':>10} {'心率带占比':>10}")
    for tx in range(cfg.NUM_TX):
        for rx in range(cfg.NUM_RX):
            m = core.channel_metrics(disp_um[:, tx, rx])
            metrics[f"tx{tx}_rx{rx}"] = m
            if rx == 0 or rx == 1:
                print(f"  tx{tx}_rx{rx:<2d} {m['std_um']:9.2f} {m['p2p_um']:9.1f} "
                      f"{m['hf_noise_um']:10.2f} {m['cardiac_peak_hz']:9.2f} "
                      f"{m['cardiac_snr_db']:10.2f} {m['cardiac_band_fraction']:10.3f}")
    print("  (完整 12 通道指标见 result.json)")

    # 6) 通道一致性（0.7–2.0 Hz 带通后相关）
    bp = core.bandpass(disp_um, 0.7, 3.0)
    within_rx_corr = {}
    for tx in range(cfg.NUM_TX):
        c = np.corrcoef(bp[:, tx, :].T)
        within_rx_corr[f"tx{tx}"] = float(np.mean(c[~np.eye(cfg.NUM_RX, dtype=bool)]))
    c_tx = np.corrcoef(bp[:, :, 0].T)
    across_tx = float(np.mean(c_tx[np.triu_indices(cfg.NUM_TX, 1)]))
    print("-" * 78)
    print("通道一致性 (0.7–3 Hz 带通): "
          f"同 TX 不同 RX 平均相关 = " + ", ".join(f"{k}:{v:.2f}" for k, v in within_rx_corr.items()) +
          f" | TX 之间(RX0) = {across_tx:.2f}")
    if "coherence_gain_mean" in diag["per_tx"][0]:
        print("chirp 相干增益 (|mean z| / mean|z|): " +
              ", ".join(f"TX{d['tx']}:{d['coherence_gain_mean']:.4f}" for d in diag["per_tx"]))
    if "within_frame_std_um_mean" in diag["per_tx"][0]:
        print("帧内 8 个 chirp 位移离散度: " +
              ", ".join(f"TX{d['tx']}:{d['within_frame_std_um_mean']:.2f} µm" for d in diag["per_tx"]))

    # 7) 图 1：距离像
    bins = np.arange(1, cfg.NUM_RANGE_BINS)
    rcm = bins * cfg.RANGE_STEP_M * 100.0
    p_db = 10 * np.log10(profile[bins] / (profile[bins].max() + 1e-30) + 1e-12)
    fig, ax = plt.subplots(figsize=(9, 3.6), constrained_layout=True)
    ax.plot(rcm, p_db, lw=1.1, color="#1f77b4")
    ax.axvline(range_cm, color="#d62728", ls="--", lw=1.2,
               label=f"目标 bin {target_bin} ≈ {range_cm:.0f} cm")
    ax.set_xlabel("距离 (cm)")
    ax.set_ylabel("归一化功率 (dB)")
    ax.set_ylim(-45, 3)
    ax.set_xlim(0, rcm[-1])
    ax.grid(alpha=0.3)
    ax.set_title(f"平均距离像 — {stem}")
    ax.legend(loc="upper right")
    fig.savefig(out_dir / "range_profile.png", dpi=140)
    plt.close(fig)

    # 8) 图 2：位移波形 + PSD（RX0, 3 个 TX）
    t = (start + np.arange(n_frames)) / cfg.FRAME_RATE
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.4, 1]})
    ax0, ax1 = axes
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for tx in range(cfg.NUM_TX):
        ax0.plot(t, disp_um[:, tx, 0], lw=0.7, color=colors[tx], label=f"TX{tx} RX0")
    ax0.set_xlim(t[0], t[-1])
    ax0.set_xlabel("时间 (s)")
    ax0.set_ylabel("位移 (µm, 去线性趋势)")
    ax0.set_title(f"目标 bin {target_bin} 的位移 — {stem} ({args.method})")
    ax0.grid(alpha=0.3)
    ax0.legend(loc="upper right", ncol=3, fontsize=8)

    for tx in range(cfg.NUM_TX):
        f, P = core.psd_welch(disp_um[:, tx, 0])
        m = f <= 10.0
        ax1.semilogy(f[m], P[m] + 1e-12, lw=0.9, color=colors[tx], label=f"TX{tx} RX0")
    ax1.axvspan(0.7, 2.0, color="#ffd27f", alpha=0.25, label="0.7–2.0 Hz")
    ax1.set_xlim(0, 10)
    ax1.set_xlabel("频率 (Hz)")
    ax1.set_ylabel("PSD (µm²/Hz)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", ncol=4, fontsize=8)
    fig.savefig(out_dir / "displacement_psd.png", dpi=140)
    plt.close(fig)

    # 9) CSV：全部 12 通道位移
    header = "t_s," + ",".join(f"tx{tx}_rx{rx}" for tx in range(cfg.NUM_TX) for rx in range(cfg.NUM_RX))
    mat = np.column_stack([t] + [disp_um[:, tx, rx]
                                 for tx in range(cfg.NUM_TX) for rx in range(cfg.NUM_RX)])
    np.savetxt(out_dir / "displacement.csv", mat, delimiter=",", header=header, comments="",
               fmt="%.5f")

    # 10) JSON
    result = {
        "file": path.name,
        "file_info": fs,
        "warmup": winfo,
        "start_frame": start,
        "frames_processed": n_frames,
        "duration_s": n_frames / cfg.FRAME_RATE,
        "target_bin": int(target_bin),
        "target_range_cm": float(range_cm),
        "method": args.method,
        "processing_diag": diag,
        "metrics": metrics,
        "corr_within_tx_between_rx": within_rx_corr,
        "corr_between_tx_rx0": across_tx,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(out_dir / "result.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)

    print("-" * 78)
    print(f"输出目录: {out_dir}")
    print("  range_profile.png | displacement_psd.png | displacement.csv | result.json")
    print(f"完成，用时 {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
