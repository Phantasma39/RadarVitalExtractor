"""画出"每搏幅度对齐"求圆心的前后对比图。"""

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

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import circle_template_fit as ctf
import center_by_beat_uniformity_study as jsw

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = float(cfg.FRAME_RATE)
DATA_DIR = Path(cfg.DATA_DIR)
OUT = Path("outputs/align_beats_center")
rows = list(csv.DictReader(open(OUT / "align_files.csv", encoding="utf-8-sig")))


def load_y(fn):
    p = DATA_DIR / fn
    if not p.exists():
        cand = list(DATA_DIR.glob(fn + "*"))
        p = cand[0] if cand else p
    z, b, w = ctf.load_file_selected(p, 25.0, 3)
    y, share1 = jsw.pca_composite(z.astype(np.complex128))
    return y


def short(fn):
    return fn.replace("adc_data_Raw_", "").replace(".bin", "")


beats_all = {}
disp = {}
for k, r in enumerate(rows, 1):
    fn = r["file"]
    y = load_y(fn)
    c0 = complex(float(r["c0_real"]), float(r["c0_imag"]))
    cb = complex(float(r["cb_real"]), float(r["cb_imag"]))
    det = jsw.detect_beats(y, c0, prom_frac=0.15)
    idx = det["idx"]
    a0 = jsw.beat_amps(y, c0, idx)
    a1 = jsw.beat_amps(y, cb, idx)
    beats_all[r["stem"]] = (a0, a1)
    t = np.arange(len(y)) / FS
    disp[r["stem"]] = (y, t, c0, cb)
    # 逐文件图
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), constrained_layout=True)
    ax = axes[0]
    ax.plot(np.arange(1, len(a0) + 1), a0 / np.mean(a0), "o-", ms=3.5, lw=1.0,
            color="#8c8c8c", label=f"初值圆心 c0  CV={float(r['cv0_plain'])*100:.1f}%")
    ax.plot(np.arange(1, len(a1) + 1), a1 / np.mean(a1), "o-", ms=3.5, lw=1.2,
            color="#d62728", label=f"对齐后圆心 c*  CV={float(r['cv1_plain'])*100:.1f}%")
    ax.axhline(1.0, color="#4d4d4d", ls=":", lw=0.8)
    ax.set_xlabel("第几搏")
    ax.set_ylabel("每搏幅度 / 该文件均值")
    ax.set_title(f"{short(fn)}  每搏幅度（各自归一到均值=1）  点云半径 R0={float(r['R0']):.0f}", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    # 波形：带通 0.7–2.5 Hz，取 8 s 窗口
    rows_d = []
    sos = signal.butter(3, [0.7 / (FS / 2), 2.5 / (FS / 2)], btype="band", output="sos")
    psi0 = np.unwrap(np.angle(y - c0))
    psi1 = np.unwrap(np.angle(y - cb))
    w0 = signal.sosfiltfilt(sos, psi0)
    w1 = signal.sosfiltfilt(sos, psi1)
    # 选择振幅稳定段：从 25% 处开始 8 s
    i0 = int(0.25 * len(y))
    i1 = min(len(y), i0 + int(8 * FS))
    ax2 = axes[1]
    ax2.plot(t[i0:i1], w0[i0:i1], color="#8c8c8c", lw=0.9, label="c0")
    ax2.plot(t[i0:i1], w1[i0:i1], color="#d62728", lw=0.9, label="c*")
    ax2.set_xlim(t[i0], t[i1 - 1])
    ax2.set_xlabel("时间 (s)")
    ax2.set_ylabel("相位 (rad)")
    ax2.set_title("带通相位波形（8 s 窗口，去均值）")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.25)

    # 点云与圆心移动
    ax3 = axes[2]
    ys = y[::5]
    ax3.scatter(ys.real, ys.imag, s=1.5, alpha=0.25, color="#3c3c3c")
    ax3.plot(c0.real, c0.imag, "o", ms=8, color="#1f77b4", label="c0")
    ax3.plot(cb.real, cb.imag, "o", ms=8, color="#d62728", label="c*")
    ax3.annotate("", xy=(cb.real, cb.imag), xytext=(c0.real, c0.imag),
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2))
    ax3.set_aspect("equal", adjustable="datalim")
    ax3.set_title(f"点云与圆心（挪动 {float(r['shift_pct_R0']):.0f}% R0）")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.25)

    out = OUT / f"align_{r['stem']}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"[{k}/20] {fn[:30]} saved {out.name}", flush=True)

# ---------------- 总览：每搏幅度 ----------------
fig, axes = plt.subplots(4, 5, figsize=(18, 12), constrained_layout=True)
for ax, r in zip(axes.ravel(), rows):
    a0, a1 = beats_all[r["stem"]]
    ax.plot(a0 / np.mean(a0), "o-", ms=2.5, lw=0.8, color="#8c8c8c")
    ax.plot(a1 / np.mean(a1), "o-", ms=2.5, lw=0.9, color="#d62728")
    ax.axhline(1.0, color="k", ls=":", lw=0.6)
    ax.set_title(f"{short(r['file'])[:16]}  {float(r['cv0_plain'])*100:.0f}→{float(r['cv1_plain'])*100:.0f}%", fontsize=9)
    ax.set_ylim(0, 3.2)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.2)
axes[0, 0].set_ylabel("每搏幅度/均值")
fig.suptitle("20 文件 每搏幅度：灰=初值圆心 c0，红=对齐后圆心 c*（各自归一到均值 1）", fontsize=13)
fig.savefig(OUT / "overview_beats.png", dpi=130)
plt.close(fig)

# ---------------- 总览：配对 CV & p90/p10 ----------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
cv0 = np.array([float(r["cv0_plain"]) * 100 for r in rows])
cv1 = np.array([float(r["cv1_plain"]) * 100 for r in rows])
order = np.argsort(cv0)
for ax, v0, v1, title in [(axes[0], cv0, cv1, "每搏高度 普通 CV (%)"),
                          (axes[1], np.array([float(r["p90p10_0"]) for r in rows]),
                           np.array([float(r["p90p10_1"]) for r in rows]), "每搏高度 p90/p10")]:
    x = np.arange(len(rows))
    ax.plot([x, x], [v0[order], v1[order]], color="#bbbbbb", lw=1.0, zorder=1)
    ax.plot(x, v0[order], "o", color="#8c8c8c", ms=6, label="c0", zorder=2)
    ax.plot(x, v1[order], "o", color="#d62728", ms=6, label="c*", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([short(rows[i]["file"])[:12] for i in order], rotation=70, ha="right", fontsize=7)
    ax.set_ylabel(title)
    ax.set_title(title + "：20 文件配对")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")
axes[0].axhline(100, color="k", ls=":", lw=0.6)
fig.savefig(OUT / "paired_cv.png", dpi=130)
plt.close(fig)

# 存每搏幅度 csv
with open(OUT / "align_beats.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["stem", "file", "beat_idx", "amp0", "amp1", "amp0_norm", "amp1_norm"])
    for r in rows:
        a0, a1 = beats_all[r["stem"]]
        for i, (x, z) in enumerate(zip(a0, a1), 1):
            w.writerow([r["stem"], r["file"], i, f"{x:.6g}", f"{z:.6g}",
                        f"{x/np.mean(a0):.6g}", f"{z/np.mean(a1):.6g}"])
print("done")
