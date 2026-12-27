"""画低频谱 PSD 走向图（基于去底噪选门实验的 10 个文件）。

每个候选 bin、每个通道：
  y(t) = 去线性趋势位移（250 Hz）
  P(f) = Welch PSD（nperseg=2048，Δf=0.12207 Hz）
  floor = median_{5..30 Hz} P(f)
  S(f) = 10*log10(P(f)/floor)   （单位：相对该通道自身底噪的 dB，0 dB=底噪水平）
12 通道取中位数，得到该 bin 的谱形 S_bin(f)。
候选 bin 为 25 cm 附近（bin 1..6）；重点展示 rho7 规则选中的 bin，
并把 6 个候选 bin 的谱用灰线叠在同一子图里看整体走向。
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

import glob
import json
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

EPS = 1e-30


def median_psd_rel_floor(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """一条通道的位移序列 -> (f, 相对底噪 dB 的 PSD)。"""
    y = core.fill_and_detrend(y)
    f, P = core.psd_welch(y, fs=cfg.FRAME_RATE, nperseg=2048)
    hf = (f >= 5.0) & (f <= 30.0)
    floor = float(np.median(P[hf]))
    db = 10.0 * np.log10(np.maximum(P, EPS) / max(floor, EPS))
    return f, db


def bin_psd(cube_bin: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """一个候选 bin 的 cube -> (f, 12 通道中位数 dB)。"""
    disp, _ = core.displacement_series(cube_bin, valid, method="phase")
    out = None
    f = None
    for tx in range(cfg.NUM_TX):
        for rx in range(cfg.NUM_RX):
            f, db = median_psd_rel_floor(disp[:, tx, rx])
            out = db[None, :] if out is None else np.vstack([out, db[None, :]])
    return f, np.median(out, axis=0)


def main() -> None:
    out_dir = Path("outputs/psd_shape")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.load(open("outputs/floor_subtract_study/summary.json", encoding="utf-8"))
    bins = [int(b) for b in summary["config"]["bins"]]
    print("bins:", bins, "n_files:", len(summary["per_file_bin"]))

    files = {}
    for rec in summary["per_file_bin"]:
        files[rec["file"]] = rec

    all_curves = []   # 选中 bin 的 S(f)，每个文件一列
    rows = []
    t0 = time.time()
    for i, (name, rec) in enumerate(files.items(), 1):
        path = cfg.DATA_DIR / name
        chosen = int(rec["full_choice"]["rho7"])
        warmup, _ = io_bin.detect_warmup(path)
        n = cfg.NUM_FRAMES - warmup
        cube, valid = bss.load_candidate_cube(path, warmup, n, bins)

        curves = {}
        for j, b in enumerate(bins):
            f, db = bin_psd(cube[..., j], valid)
            curves[b] = db
        all_curves.append(curves[chosen])
        f = f
        low = (f >= 0.2) & (f <= 4.0)
        rows.append({"file": name, "chosen_bin": chosen, "freq_hz": f[low], "psd_db": curves[chosen][low]})
        rec["_curves"] = curves
        rec["_chosen"] = chosen
        m = (f >= 0.7) & (f <= 2.0)
        peak_hz = float(f[m][np.argmax(curves[chosen][m])])
        print(f"[{i:2d}/{len(files)}] {name[:32]:32s} 选bin{chosen} ({(chosen*cfg.RANGE_STEP_M*100):4.1f}cm) "
              f"峰={peak_hz:.2f}Hz  {time.time()-t0:.0f}s")

    # 保存数值（选中 bin 的谱）
    np.savez_compressed(out_dir / "chosen_bin_psd.npz",
                        freq=f, files=np.array(list(files.keys())),
                        curves=np.stack(all_curves))

    # ---------- 图 1：10 个文件，各自选中 bin，低频谱 ----------
    n = len(files)
    nrow, ncol = (n + 1) // 2, 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(11.4, 2.15 * nrow), sharex=True,
                             constrained_layout=True)
    axes = axes.ravel()
    band = (f >= 0.7) & (f <= 2.0)
    for ax, (name, rec) in zip(axes, files.items()):
        chosen = rec["_chosen"]
        ax.axvspan(0.7, 2.0, color="0.88", zorder=0, label="0.7–2 Hz 心率带")
        ax.axhline(0.0, color="0.45", lw=0.8, ls="--")
        for b, db in rec["_curves"].items():
            if b == chosen:
                continue
            ax.plot(f, db, color="0.72", lw=0.7, zorder=1)
        ax.plot(f, rec["_curves"][chosen], color="#c44e52", lw=1.5, zorder=3,
                label="选中 bin（去底噪均值最大）")
        m = (f >= 0.5) & (f <= 3.0)
        ymax = max(12.0, float(np.nanmax(np.maximum(rec["_curves"][chosen][m], 0))) + 6)
        ax.set_ylim(-10, ymax)
        ax.set_xlim(0, 4.0)
        pk = float(f[band][np.argmax(rec["_curves"][chosen][band])])
        ax.set_title(f"{name.replace('adc_data_Raw_','')[:24]}   bin{chosen}≈{chosen*cfg.RANGE_STEP_M*100:.0f}cm  "
                     f"带内峰 {pk:.2f} Hz", fontsize=9)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    for ax in axes[:2]:
        ax.legend(fontsize=7.5, loc="upper right")
    for ax in axes[n - (n % ncol or ncol):]:
        ax.set_xlabel("频率 (Hz)", fontsize=8)
    fig.supylabel("相对 5–30 Hz 底噪的 PSD (dB)", fontsize=9)
    fig.suptitle("10 个文件：选中 bin 的低频谱走向（灰线=同文件其他候选 bin）", fontsize=11)
    fig.savefig(out_dir / "psd_lowfreq_10files.png", dpi=150)
    plt.close(fig)

    # ---------- 图 2：总览（中位数 + 四分位带） ----------
    C = np.stack(all_curves)                     # [n_files, n_freq]
    med = np.median(C, axis=0)
    q25 = np.percentile(C, 25, axis=0)
    q75 = np.percentile(C, 75, axis=0)
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.0), constrained_layout=True)
    for ax, xmax, title in [(axs[0], 4.0, "低频细节（0–4 Hz）"),
                            (axs[1], 30.0, "全频段（0–30 Hz）")]:
        m = f <= xmax
        ax.fill_between(f[m], q25[m], q75[m], color="#c44e52", alpha=0.22, label="25–75% 分位")
        ax.plot(f[m], med[m], color="#c44e52", lw=1.6, label="10 个文件中位数")
        ax.axhline(0.0, color="0.45", lw=0.8, ls="--", label="底噪水平（5–30 Hz 中位数）")
        ax.axvspan(0.7, 2.0, color="0.88", zorder=0, label="0.7–2 Hz 心率带")
        ax.set_xlim(0, xmax)
        ax.set_ylim(-12, 46)
        ax.set_xlabel("频率 (Hz)")
        ax.set_ylabel("相对底噪的 PSD (dB)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("选中 bin 的 PSD 走向（10 个文件，seed=2，候选窗 bin 1–6）", fontsize=11)
    fig.savefig(out_dir / "psd_lowfreq_overview.png", dpi=170)
    plt.close(fig)

    # 低频关键点打印
    idx = [np.argmin(abs(f - x)) for x in [0.244, 0.366, 0.488, 0.610, 0.732, 0.854, 0.976, 1.221, 1.465, 1.709, 1.953, 2.441]]
    hdr = "  ".join(f"{f[i]:5.2f}" for i in idx)
    print("\n选中 bin 的谱（12 通道中位数，dB 相对底噪）:")
    print(f"{'file':34s} {'bin':>3} | {hdr}")
    for (name, rec), c in zip(files.items(), C):
        print(f"{name[:34]:34s} {rec['_chosen']:>3} | " + "  ".join(f"{c[i]:5.1f}" for i in idx))
    print(f"\n中位数谱: " + "  ".join(f"{med[i]:5.1f}" for i in idx))

    with open(out_dir / "chosen_bin_psd.csv", "w", encoding="utf-8-sig") as fp:
        fp.write("file,chosen_bin," + ",".join(f"f_{x:.3f}Hz" for x in [0.244, 0.366, 0.488, 0.610, 0.732, 0.854, 0.976, 1.221, 1.465, 1.709, 1.953, 2.441]) + "\n")
        for (name, rec), c in zip(files.items(), C):
            fp.write(f"{name},{rec['_chosen']}," + ",".join(f"{c[i]:.2f}" for i in idx) + "\n")
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
