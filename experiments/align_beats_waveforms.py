"""把"每搏幅度对齐"求出的圆心 c* 的波形单独画出来，滤波尽量轻。"""

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import circle_template_fit as ctf
import center_by_beat_uniformity_study as jsw
import dynamic_center_demod_study as dcd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = float(cfg.FRAME_RATE)
OUT = Path("outputs/align_beats_center")
WAVEDIR = OUT / "waves"
WAVEDIR.mkdir(exist_ok=True)
rows = list(csv.DictReader(open(OUT / "align_files.csv", encoding="utf-8-sig")))

# 轻滤波：只切掉 0.4 Hz 以下的慢漂移与 8 Hz 以上的毛刺（2 阶），不碰脉搏带与低次谐波
sos_light = signal.butter(2, [0.4 / (FS / 2), 8.0 / (FS / 2)], btype="band", output="sos")


def load_y(fn):
    p = Path(cfg.DATA_DIR) / fn
    if not p.exists():
        cand = list(Path(cfg.DATA_DIR).glob(fn + "*"))
        p = cand[0] if cand else p
    z, b, w = ctf.load_file_selected(p, 25.0, 3)
    y, _ = jsw.pca_composite(z.astype(np.complex128))
    return y


def short(fn):
    return fn.replace("adc_data_Raw_", "").replace(".bin", "")


store = {}
for k, r in enumerate(rows, 1):
    fn = r["file"]
    y = load_y(fn)
    c0 = complex(float(r["c0_real"]), float(r["c0_imag"]))
    cb = complex(float(r["cb_real"]), float(r["cb_imag"]))
    t = np.arange(len(y)) / FS
    x = dcd.disp_from_center(y, np.full(len(y), cb))
    x = x[np.isfinite(x)] if not np.all(np.isfinite(x)) else x
    x = x - np.nanmean(x)
    xl = signal.sosfiltfilt(sos_light, x)
    store[r["stem"]] = dict(t=t, x=x, xl=xl, fn=fn, r=r, c0=c0, cb=cb)

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.8), constrained_layout=True)
    # (1) 全段 不滤波
    ax = axes[0]
    ax.plot(t, x, color="#3c3c3c", lw=0.45)
    ax.set_xlim(0, 25)
    ax.set_title(f"{short(fn)}  圆心 c* 解缠位移（全段 25 s，仅去均值，不滤波）")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("位移 (µm)")
    ax.grid(alpha=0.22)
    # (2) 全段 轻滤波
    ax = axes[1]
    ax.plot(t, xl, color="#d62728", lw=0.5)
    ax.set_xlim(0, 25)
    ax.set_title("同一条位移，轻带通 0.4–8 Hz（2 阶，只切慢漂移和高频毛刺）")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("位移 (µm)")
    ax.grid(alpha=0.22)
    # (3) 8 s 放大：灰=不滤波，红=轻滤波
    ax = axes[2]
    i0 = int(0.30 * len(y))
    i1 = min(len(y), i0 + int(8 * FS))
    ax.plot(t[i0:i1], x[i0:i1], color="#7a7a7a", lw=0.7, label="不滤波（去均值）")
    ax.plot(t[i0:i1], xl[i0:i1], color="#d62728", lw=0.9, label="轻带通 0.4–8 Hz")
    ax.set_xlim(t[i0], t[i1 - 1])
    ax.set_title(f"8 s 放大（{t[i0]:.1f}–{t[i1-1]:.1f} s）：CV {float(r['cv0_plain'])*100:.0f}% → {float(r['cv1_plain'])*100:.0f}%")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("位移 (µm)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.22)
    fig.savefig(WAVEDIR / f"wave_{r['stem']}.png", dpi=120)
    plt.close(fig)
    print(f"[{k}/{len(rows)}] {short(fn)}  std_raw={np.std(x):.1f}µm std_light={np.std(xl):.1f}µm", flush=True)

# 总览 1：全段轻滤波（20 格）
fig, axes = plt.subplots(4, 5, figsize=(19, 12), constrained_layout=True)
for ax, r in zip(axes.ravel(), rows):
    d = store[r["stem"]]
    ax.plot(d["t"], d["xl"], color="#d62728", lw=0.4)
    ax.set_xlim(0, 25)
    ax.set_title(f"{short(r['file'])[:15]}  {float(r['cv0_plain'])*100:.0f}→{float(r['cv1_plain'])*100:.0f}%", fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.2)
fig.suptitle("对齐后圆心 c* 的位移波形（20 文件，轻带通 0.4–8 Hz），标题为每搏幅度 CV 前→后", fontsize=13)
fig.savefig(WAVEDIR / "overview_wave_light.png", dpi=130)
plt.close(fig)

# 总览 2：全段不滤波（20 格）
fig, axes = plt.subplots(4, 5, figsize=(19, 12), constrained_layout=True)
for ax, r in zip(axes.ravel(), rows):
    d = store[r["stem"]]
    ax.plot(d["t"], d["x"], color="#3c3c3c", lw=0.4)
    ax.set_xlim(0, 25)
    ax.set_title(f"{short(r['file'])[:15]}  std={np.std(d['x']):.0f}µm", fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.2)
fig.suptitle("对齐后圆心 c* 的位移波形（20 文件，仅去均值，不滤波）", fontsize=13)
fig.savefig(WAVEDIR / "overview_wave_raw.png", dpi=130)
plt.close(fig)
print("done")
