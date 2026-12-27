"""把滑窗圆拟合的圆画出来看效果：整段点云叠圆心轨迹 + 单个窗口上 5 种方法对比。

复用 circle_fit_study 的读数和拟合函数（读文件 -> range FFT -> 该 bin 的 12 通道复数，
每 TX 8 chirp 平均 -> z[n]）。
图 1  *_all.png   : 整段 25 s 点云 + 几何 LM 每 4 个窗画一个拟合圆（按窗中心时刻上色）
图 2  *_win_*.png : 指定窗（默认 t=12 s 中心）的点云 + 5 种方法各自的拟合圆

用法：
  .venv/Scripts/python.exe experiments/circle_fit_view.py --file 8_3 --bin 4 --channel 8 --t 12
  .venv/Scripts/python.exe experiments/circle_fit_view.py --file "4（姐姐）_3" --bin 4 --channel 6 --t 12
  .venv/Scripts/python.exe experiments/circle_fit_view.py --file 2_7 --bin 4 --channel 4 --t 12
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
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
import io_bin
import bin_selection_study as bss
import iq_constellation as iqc
import circle_fit_study as cfs

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def find_file(substr: str) -> Path:
    cands = [Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")) if substr in Path(p).name]
    if not cands:
        raise FileNotFoundError(f"没有文件名含 {substr!r} 的 .bin")
    # 优先完全相等的文件名（不含 .bin）
    exact = [p for p in cands if p.stem == substr or p.stem.endswith(substr)]
    return sorted(exact or cands)[0]


def load_series(path: Path, bin_idx: int):
    warmup, _ = io_bin.detect_warmup(path)
    n = cfg.NUM_FRAMES - warmup
    cube, valid = bss.load_candidate_cube(path, warmup, n, [bin_idx])
    z = iqc.rangebin_channel_series(cube, valid, 0).astype(np.complex128)
    return z, warmup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="文件名片段，如 8_3 或 2_7")
    ap.add_argument("--bin", type=int, required=True)
    ap.add_argument("--channel", type=int, default=None, help="虚拟通道 0..11；缺省用 --auto-ch 规则")
    ap.add_argument("--auto-ch", choices=["median_snr"], default="median_snr",
                    help="channel 缺省时：取 LM 的 snr8 离 12 通道中位数最近的通道（与 study 一致）")
    ap.add_argument("--t", type=float, default=12.0, help="窗口中心时刻 (s)")
    ap.add_argument("--win-s", type=float, default=4.0)
    ap.add_argument("--step-s", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=None, help="拟合随机种子；缺省=当前时间（秒）")
    ap.add_argument("--out-dir", default="outputs/circle_fit_view")
    args = ap.parse_args()

    t0 = time.time()
    seed = args.seed if args.seed is not None else int(time.time())
    print(f"seed={seed}（缺省取当前时间）")
    path = find_file(args.file)
    z, warmup = load_series(path, args.bin)
    n, n_ch = z.shape
    print(f"{path.name}  warmup={warmup}  bin={args.bin} ({args.bin * cfg.RANGE_STEP_M * 100:.1f} cm)  "
          f"frames={n}  channels={n_ch}")

    win = int(round(args.win_s * cfg.FRAME_RATE))
    step = int(round(args.step_s * cfg.FRAME_RATE))
    starts = cfs.make_starts(n, win, step)
    t_nodes = starts + (win - 1) / 2.0
    rng = np.random.default_rng(seed)

    if args.channel is None:
        # 与 study 相同：先算每通道 LM 的 snr8，取离中位数最近的通道
        import floor_subtract_study as fss
        fss.HF_BAND = (30.0, 100.0)
        scores = []
        for ch in range(n_ch):
            C, R, cov, resn = cfs.sliding_window_fit(z[:, ch], starts, win, "lm", rng)
            ct = cfs.centers_series(C, t_nodes, n)
            y = cfs.phase_to_um(z[:, ch] - ct)
            m = fss.channel_metrics(y)
            scores.append(m.get("snr8_db", np.nan))
        s = np.asarray(scores, float)
        ch = int(np.nanargmin(np.abs(s - np.nanmedian(s))))
        print(f"自动选通道: {ch}  (snr8 各通道中位数，离中位数最近)")
    else:
        ch = int(args.channel)
    print(f"使用通道 ch{ch} (TX{ch // cfg.NUM_RX} × RX{ch % cfg.NUM_RX})")

    zc = z[:, ch]
    zf = zc[np.isfinite(zc)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 图 1：整段点云 + LM 拟合圆（每 4 个窗画 1 个） ----------
    C, R, cov, resn = cfs.sliding_window_fit(zc, starts, win, "lm", rng)
    fig, ax = plt.subplots(figsize=(8.2, 7.6), constrained_layout=True)
    every = max(1, len(starts) // 10)          # 约 10–11 个圆
    idxs = list(range(0, len(starts), every))
    sub = zf[::max(1, len(zf) // 3000)]
    ax.scatter(sub.real, sub.imag, s=3.0, alpha=0.28, color="#9e9e9e", edgecolors="none",
               label=f"点云 z（每 {max(1, len(zf) // 3000)} 帧取 1）")
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(0, n / cfg.FRAME_RATE)
    for k in idxs:
        if not (np.isfinite(C[k]) and np.isfinite(R[k]) and R[k] > 0):
            continue
        t_c = t_nodes[k] / cfg.FRAME_RATE
        ax.add_patch(plt.Circle((C[k].real, C[k].imag), R[k], fill=False,
                                color=cmap(norm(t_c)), lw=1.4, alpha=0.9, zorder=3))
        ax.scatter([C[k].real], [C[k].imag], s=16, color=cmap(norm(t_c)), zorder=4)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, shrink=0.8, label="窗中心时刻 (s)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("I"); ax.set_ylabel("Q")
    ok = np.isfinite(resn) & np.isfinite(cov)
    ax.set_title(f"{path.name}  bin {args.bin}  ch{ch}：整段点云 + 滑窗圆（几何 LM，每 {every} 窗画 1 个）\n"
                 f"窗内相位跨度中位 {np.nanmedian(cov[ok]):.0f}°，归一化残差中位 {np.nanmedian(resn[ok]) * 100:.1f}%",
                 fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / f"{path.stem}_all.png", dpi=150)
    plt.close(fig)

    # ---------- 图 2：指定窗上 5 种方法对比 ----------
    k = int(np.argmin(np.abs(t_nodes / cfg.FRAME_RATE - args.t)))
    s0 = int(starts[k])
    seg = zc[s0:s0 + win]
    seg = seg[np.isfinite(seg)]
    t_c = t_nodes[k] / cfg.FRAME_RATE
    print(f"\n窗口 #{k}: 帧 {s0}–{s0 + win - 1}，中心 {t_c:.2f} s，{len(seg)} 点")
    fig, ax = plt.subplots(figsize=(8.2, 7.6), constrained_layout=True)
    # 窗内点按帧序号上色，便于看弧的方向
    n_in = len(zc[s0:s0 + win])
    sc = ax.scatter(zc[s0:s0 + win].real, zc[s0:s0 + win].imag, s=7, alpha=0.55,
                    c=np.arange(n_in), cmap="Greys", edgecolors="none", label="窗内点（颜色按时间变深）")
    xlo, xhi = ax.get_xlim(); ylo, yhi = ax.get_ylim()
    handles, labels = ax.get_legend_handles_labels()

    print(f"{'method':7s} {'center':>26s} {'R':>10s} {'跨度°':>8s} {'残差%':>7s}")
    for m in cfs.METHODS:
        c, r = cfs.fit_method(seg, m, rng)
        span = cfs.arc_span_deg(seg, c)
        res = float(np.sqrt(np.mean((np.abs(seg - c) - r) ** 2)) / r * 100.0)
        print(f"{m:7s} {c.real:12.1f}{c.imag:+12.1f}j {r:10.1f} {span:8.0f} {res:7.1f}")
        col = cfs.COLORS[m]
        ax.add_patch(plt.Circle((c.real, c.imag), r, fill=False, color=col, lw=1.8,
                                alpha=0.95, zorder=5))
        ax.scatter([c.real], [c.imag], marker="x", s=42, color=col, zorder=6)
    # 图例（用点+线自定义）
    from matplotlib.lines import Line2D
    for m in cfs.METHODS:
        handles.append(Line2D([0], [0], color=cfs.COLORS[m], lw=1.8, label=cfs.METHOD_NICE[m]))
    ax.legend(handles=handles, fontsize=8, loc="best")

    # 保持缩放：以窗内点范围为准（加 12% 边距），避免被巨大的圆拉远
    span_x = np.ptp(seg.real); span_y = np.ptp(seg.imag)
    pad = 0.12 * max(span_x, span_y)
    xlo, xhi = seg.real.min() - pad, seg.real.max() + pad
    ylo, yhi = seg.imag.min() - pad, seg.imag.max() + pad
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_aspect("equal", adjustable="box")
    # 按数据的宽高比调整画布高度，避免上下大片留白
    w, h = xhi - xlo, yhi - ylo
    fig.set_size_inches(9.0, float(np.clip(9.0 * h / max(w, 1e-9) * 0.72 + 1.8, 3.6, 9.6)))
    ax.set_xlabel("I"); ax.set_ylabel("Q")
    ax.set_title(f"{path.name}  bin {args.bin}  ch{ch}  窗中心 {t_c:.2f} s（{args.win_s:g} s 窗）\n"
                 f"5 种拟合方式画在同一批点上；大圆的圆心可能在坐标范围外", fontsize=9)
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / f"{path.stem}_win_{t_c:.1f}s.png", dpi=150)
    plt.close(fig)

    print(f"\n输出: {out_dir}  耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
