"""随机抽取 .bin 文件，画 12 个虚拟通道的 IQ 图（不做圆拟合）。

每个文件输出两张图：
  1) raw_iq_cloud.png
       原始 ADC 复数采样（未做 FFT）的 I/Q 点云。
       12 通道 = 3 TX × 4 RX：每个 TX 取 chirp % 3 == tx 的 8 个 chirp，
       每个 chirp 取全部 256 个采样点；帧按 --raw-stride 抽样，用于观察
       原始数据里有没有圆弧/圆（DC offset、I/Q 不平衡的直观样子）。
  2) rangebin_constellation_bin{k}.png
       加 Hann 窗做 256 点 range FFT 后，在选定 range bin 上取复数，
       同一帧内该 TX 的 8 个 chirp 做复数平均 -> 每帧 1 个复数（250 Hz）。
       12 通道逐一画 (I, Q) 星座，用于看目标 bin 上的圆弧。
       选门规则：在“大致距离 ±2 bin”的候选窗内（排除 bin 0），
       取心率带 SNR（0.7–2.0 Hz 峰值 PSD / 5–30 Hz 噪声中位数）最大的 bin，
       与 bin_selection_study.py 的 cardiac_snr 规则一致。

注意：本脚本只画图，不做任何圆拟合、不做 DC 消除。

用法（项目根目录）：
    python rebuild/iq_constellation.py --n 3 --seed 0
    python rebuild/iq_constellation.py --center-cm 30 --n 3 --seed 1
"""

from __future__ import annotations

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
import bin_selection_study as bss

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N_CH = cfg.NUM_TX * cfg.NUM_RX


def load_cube_and_raw(path: Path, start_frame: int, n_frames: int, bins: list[int],
                      raw_stride: int = 25, chunk: int = 250):
    """逐块读取：候选 bin 复数 cube + 原始 ADC I/Q 点（按帧抽样）。

    返回
    ----
    cube    : complex64 [F, 24, RX, B]
    valid   : bool      [F, 24]
    raw_pts : list[12] of complex64 数组，通道 ch = tx*4 + rx
              （来自有效帧/chirp、每个 chirp 的全部 256 个原始采样）
    """
    cube = np.empty((n_frames, cfg.NUM_CHIRPS, cfg.NUM_RX, len(bins)), dtype=np.complex64)
    valid = np.empty((n_frames, cfg.NUM_CHIRPS), dtype=bool)
    raw_lists: list[list[np.ndarray]] = [[] for _ in range(N_CH)]
    groups = core.chirp_groups()

    for adc, v, f0, n in io_bin.iter_frames(path, start_frame, n_frames, chunk=chunk):
        i0 = f0 - start_frame
        cube[i0:i0 + n] = core.range_bins_complex(adc, bins)
        valid[i0:i0 + n] = v

        # 原始点云：按全局帧号步进抽样
        frames = f0 + np.arange(n)
        pick = np.flatnonzero(frames % raw_stride == 0)
        if pick.size:
            for tx, g in enumerate(groups):
                for rx in range(cfg.NUM_RX):
                    ch = tx * cfg.NUM_RX + rx
                    # [m, 8, 256] -> 有效 chirp 的全部采样点
                    sub = adc[pick][:, g, rx, :]
                    m = v[pick][:, g]
                    if m.any():
                        raw_lists[ch].append(np.ascontiguousarray(sub[m]).ravel().astype(np.complex64))

    raw_pts = [
        (np.concatenate(lst) if lst else np.empty(0, dtype=np.complex64))
        for lst in raw_lists
    ]
    return cube, valid, raw_pts


def rangebin_channel_series(cube: np.ndarray, valid: np.ndarray, j: int) -> np.ndarray:
    """选定 bin 的第 j 个候选：每个 TX 组 8 个 chirp 复数平均 -> [F, 12] 复数。"""
    F = cube.shape[0]
    z = np.empty((F, N_CH), dtype=np.complex64)
    for tx, g in enumerate(core.chirp_groups()):
        x = cube[:, :, :, j][:, g, :].astype(np.complex64)  # [F, 8, RX]
        v = valid[:, g]                                  # [F, 8]
        cnt = np.maximum(v.sum(axis=1), 1)
        zmean = (x * v[..., None]).sum(axis=1) / cnt[:, None]
        zmean[cnt == 0] = np.nan + 1j * np.nan
        for rx in range(cfg.NUM_RX):
            z[:, tx * cfg.NUM_RX + rx] = zmean[:, rx]
    return z


def subsample(x: np.ndarray, max_n: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) <= max_n:
        return x
    idx = rng.choice(len(x), size=max_n, replace=False)
    idx.sort()
    return x[idx]


def plot_12(points: list[np.ndarray], suptitle: str, out_path: Path,
            max_points: int, rng: np.random.Generator):
    """3×4 网格，12 通道 I/Q 散点，等比例坐标；只画点，不拟合。"""
    fig, axes = plt.subplots(3, 4, figsize=(15.0, 10.5), constrained_layout=True)
    for ch, ax in enumerate(axes.ravel()):
        z = subsample(points[ch], max_points, rng)
        tx, rx = ch // cfg.NUM_RX, ch % cfg.NUM_RX
        if z.size:
            ax.scatter(z.real, z.imag, s=1.2, alpha=0.35, edgecolors="none",
                       color="#1f77b4")
        # 不加 I=0/Q=0 参考线：range-bin 星座图的 DC 中心远离原点，
        # 若把原点也纳入坐标范围，圆弧会被压成一小团看不清。
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"ch{ch} (TX{tx}×RX{rx})", fontsize=9)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.25)
    fig.suptitle(suptitle, fontsize=11)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def process_file(path: Path, args, out_root: Path, rng: np.random.Generator) -> dict:
    t0 = time.time()
    warmup, _ = io_bin.detect_warmup(path)
    avail = max(0, cfg.NUM_FRAMES - warmup)
    n_frames = avail if not args.frames else min(args.frames, avail)
    if n_frames < 1500:
        raise RuntimeError(f"{path.name}: 可用帧太少 ({n_frames})")

    center_cm = args.center_cm
    center_bin = int(round(center_cm / (cfg.RANGE_STEP_M * 100)))
    bins = bss.candidate_bins(center_bin, args.half_width)

    cube, valid, raw_pts = load_cube_and_raw(
        path, warmup, n_frames, bins,
        raw_stride=args.raw_stride, chunk=250,
    )

    # 逐候选 bin 计算位移与指标（沿用 bin_selection_study 的定义）
    disp_raw = np.empty((n_frames, cfg.NUM_TX, cfg.NUM_RX, len(bins)), dtype=np.float64)
    for j in range(len(bins)):
        d, _ = core.displacement_series(cube[..., j], valid, method="phase")
        disp_raw[..., j] = d
    metrics = bss.segment_metrics(disp_raw, cube, valid, 0, n_frames)
    sel_idx, sel_scores = bss.select_bin(metrics, "cardiac_snr")
    chosen_bin = bins[sel_idx]
    chosen_metrics = metrics[sel_idx]

    out_dir = out_root / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 图 1：原始 ADC I/Q 点云 ----
    plot_12(
        raw_pts,
        f"{path.name} — 原始 ADC IQ 点云（12 虚拟通道，未做 FFT）\n"
        f"frames 抽样步长={args.raw_stride}，每通道最多画 {args.max_points} 点",
        out_dir / "raw_iq_cloud.png",
        args.max_points, rng,
    )

    # ---- 图 2：range FFT 选定 bin 的 IQ 星座图 ----
    z = rangebin_channel_series(cube, valid, sel_idx)        # [F, 12]
    # 每个通道的简单几何诊断（不拟合圆，只看尺度/张角/幅度/圆心漂移）
    diag_rows = []
    for ch in range(N_CH):
        zz = z[:, ch]
        zz = zz[np.isfinite(zz)]
        mu = zz.mean()
        dev = zz - mu
        rad = np.abs(dev)
        amp = np.abs(zz)
        ph = np.unwrap(np.angle(dev))
        span_deg = float(np.degrees(np.percentile(ph, 97.5) - np.percentile(ph, 2.5)))
        half = len(zz) // 2
        drift = float(abs(zz[:half].mean() - zz[half:].mean()))
        diag_rows.append({
            "ch": ch,
            "dc_abs": float(abs(mu)),
            "cloud_rms": float(np.sqrt(np.mean(rad**2))),
            "cloud_over_dc": float(np.sqrt(np.mean(rad**2)) / (abs(mu) + 1e-30)),
            "arc_span_deg": span_deg,
            "amp_cv": float(np.std(amp) / (np.mean(amp) + 1e-30)),
            "radius_cv": float(np.std(rad) / (np.mean(rad) + 1e-30)),
            "center_drift_rms": drift,
            "drift_over_cloud": float(drift / (np.sqrt(np.mean(rad**2)) + 1e-30)),
        })
    diag_med = {k: round(float(np.median([d[k] for d in diag_rows])), 4)
                for k in ["dc_abs", "cloud_rms", "cloud_over_dc", "arc_span_deg",
                          "amp_cv", "radius_cv", "drift_over_cloud"]}

    pts = [z[:, ch] for ch in range(N_CH)]
    plot_12(
        pts,
        f"{path.name} — range FFT 后 bin {chosen_bin}（约 {chosen_bin * cfg.RANGE_STEP_M * 100:.1f} cm）的 IQ 星座图\n"
        f"选门：{center_cm:g} cm 候选窗 bin {bins[0]}–{bins[-1]}，心率带 SNR 最大；"
        f"该 bin SNR={chosen_metrics['cardiac_snr_db']:.2f} dB，峰值频率={chosen_metrics['cardiac_peak_hz']:.2f} Hz",
        out_dir / f"rangebin_constellation_bin{chosen_bin}.png",
        max_points=args.max_points, rng=rng,
    )

    # 每候选 bin 指标（打印/存档）
    bin_rows = []
    for j, b in enumerate(bins):
        bin_rows.append({
            "bin": b,
            "range_cm": round(b * cfg.RANGE_STEP_M * 100, 1),
            "cardiac_snr_db": round(float(metrics[j]["cardiac_snr_db"]), 3),
            "cardiac_peak_hz": round(float(metrics[j]["cardiac_peak_hz"]), 3),
            "cardiac_rms_um": round(float(metrics[j]["cardiac_rms_um"]), 3),
            "power_db": round(float(metrics[j]["power_db"]), 2),
            "periodicity": round(float(metrics[j]["periodicity"]), 3),
            "selected_idx": j,
        })

    info = {
        "file": path.name,
        "warmup_frames": warmup,
        "frames_processed": n_frames,
        "duration_s": round(n_frames / cfg.FRAME_RATE, 2),
        "valid_chirp_ratio": round(float(valid.mean()), 5),
        "center_cm": center_cm,
        "center_bin": center_bin,
        "candidate_bins": bins,
        "selected_bin": chosen_bin,
        "selected_range_cm": round(chosen_bin * cfg.RANGE_STEP_M * 100, 1),
        "selected_metrics": {
            "cardiac_snr_db": round(float(chosen_metrics["cardiac_snr_db"]), 3),
            "cardiac_peak_hz": round(float(chosen_metrics["cardiac_peak_hz"]), 3),
            "cardiac_rms_um": round(float(chosen_metrics["cardiac_rms_um"]), 3),
            "power_db": round(float(chosen_metrics["power_db"]), 2),
            "periodicity": round(float(chosen_metrics["periodicity"]), 3),
        },
        "bin_metrics": bin_rows,
        "raw_points_per_channel": int(len(raw_pts[0])),
        "channel_diag_median": diag_med,
        "channel_diag": diag_rows,
        "figures": [
            str(out_dir / "raw_iq_cloud.png"),
            str(out_dir / f"rangebin_constellation_bin{chosen_bin}.png"),
        ],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out_dir / "info.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)

    print(f"[done] {path.name}: warmup={warmup}, frames={n_frames}, 候选 bin {bins}")
    print("       " + " | ".join(
        f"bin{b} SNR={m['cardiac_snr_db']:.2f}dB f={m['cardiac_peak_hz']:.2f}Hz"
        for b, m in zip(bins, metrics)))
    dm = diag_med
    print(f"       -> 选中 bin {chosen_bin} ({info['selected_range_cm']} cm)，耗时 {info['elapsed_s']}s")
    print(f"       diag中位数: DC={dm['dc_abs']:.1f}, cloud/DC={dm['cloud_over_dc']:.3f}, "
          f"弧张角={dm['arc_span_deg']:.1f}°, 幅度CV={dm['amp_cv']:.2f}, "
          f"半径CV={dm['radius_cv']:.2f}, 圆心漂移/cloud={dm['drift_over_cloud']:.2f}")
    return info


def main():
    ap = argparse.ArgumentParser(description="12 通道原始 IQ 点云与目标 range bin 星座图")
    ap.add_argument("--n", type=int, default=3, help="随机抽取文件数")
    ap.add_argument("--seed", type=int, default=None, help="随机种子；缺省随机")
    ap.add_argument("--center-cm", type=float, default=15.0,
                    help="大致测量距离 cm（默认 15 -> 候选 bin 1–4）")
    ap.add_argument("--half-width", type=int, default=2, help="候选窗左右各取几个 bin")
    ap.add_argument("--frames", type=int, default=0, help="最多处理帧数；0=全部有效帧")
    ap.add_argument("--raw-stride", type=int, default=25,
                    help="原始点云每多少帧取一帧（默认 25 帧 = 0.1 s）")
    ap.add_argument("--max-points", type=int, default=12000,
                    help="每个子图最多画多少点（均匀随机抽样展示）")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "outputs" / "iq_constellation"))
    args = ap.parse_args()

    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    if not files:
        raise FileNotFoundError(f"数据目录没有 .bin: {cfg.DATA_DIR}")
    seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    rng = np.random.default_rng(seed)
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"seed={seed}，随机抽取 {len(chosen)} 个文件：")
    for p in chosen:
        print("  -", p.name)
    print(f"候选窗：约 {args.center_cm:g} cm 附近，左右各 {args.half_width} bin，排除 bin 0")

    infos = []
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        infos.append(process_file(p, args, out_root, rng))

    with open(out_root / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"seed": seed, "center_cm": args.center_cm, "files": infos},
                  fh, ensure_ascii=False, indent=2)
    print(f"\n全部完成，输出目录：{out_root}")


if __name__ == "__main__":
    main()
