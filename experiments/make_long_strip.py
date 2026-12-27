"""把 20 个文件的 25 s 最终波形拼成一张竖向长图（全部 20 个 + 仅 OK 的 18 个）。"""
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
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path("outputs/template_nn_apply20")
FS = 250.0

rows = list(csv.DictReader(open(OUT / "apply_files.csv", encoding="utf-8-sig")))
z = np.load(OUT / "final_waves.npz")


def make_long(rows_sel, fname, title):
    n = len(rows_sel)
    fig, axes = plt.subplots(n, 1, figsize=(16.0, 1.45 * n + 0.8), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, rows_sel):
        stem = r["stem"]
        t = z[stem + "__t"].astype(float)
        raw = z[stem + "__raw_wide"].astype(float); fin = z[stem + "__final"].astype(float)
        ax.plot(t, raw - raw.mean(), color="#b0b0b0", lw=0.65, label="原始宽带 0.4–20 Hz")
        ax.plot(t, fin - fin.mean(), color="#1f77b4", lw=0.95, label="最终波形")
        ax.set_xlim(0, 25)
        ax.set_ylabel("µm", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.2)
        q = r["quality"]
        ax.set_title(f"{stem}   SNR8={float(r['snr8']):.1f} dB   n={r['n_beats']}   beat_corr={float(r['beat_corr_med']):.2f}   质量={q}",
                     fontsize=8.5, loc="left", color=("#1f77b4" if q == "OK" else "#d62728"))
    axes[0].legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("时间 (s)", fontsize=9)
    fig.suptitle(title, fontsize=12.5)
    fig.savefig(OUT / fname, dpi=120)
    plt.close(fig)


ok_rows = [r for r in rows if r["quality"] == "OK"]
make_long(rows, "fig_long_20_files_25s.png", f"随机 20 个新文件：原始宽带（灰）vs 最终波形（蓝），25 s 全段（seed 1798215270；{len(ok_rows)} OK / {len(rows)-len(ok_rows)} LOW）")
make_long(ok_rows, "fig_long_18_OK_25s.png", f"20 个文件中质量 OK 的 {len(ok_rows)} 个：原始宽带（灰）vs 最终波形（蓝），25 s 全段")
print("saved", OUT / "fig_long_20_files_25s.png", OUT / "fig_long_18_OK_25s.png", "n_ok=", len(ok_rows))
