"""单独画“正常的模板”：干净检峰 + 固定时间窗 + 基线对齐（不做 RR 伸缩）。
同时对照之前的伸缩模板，并展示旧检峰里的假峰。
输出 outputs/whole_curve_template_warp/fig_template_normal.png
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

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prior_nn_template_study as pl
import whole_curve_template_warp as w

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = w.FS
PRE, POST = 75, 112             # 峰前 0.30 s，峰后 0.448 s
M2 = PRE + POST + 1
OUT = Path("outputs/whole_curve_template_warp")


def bp_wide(x):
    x = np.asarray(x, float); x = x - x.mean()
    sos = signal.butter(3, [0.5 / (FS / 2), 8.0 / (FS / 2)], btype="band", output="sos")
    return signal.sosfiltfilt(sos, x)


def clean_peaks(xx):
    sd = float(xx.std())
    pk, _ = signal.find_peaks(xx, distance=int(0.5 * FS), prominence=0.25 * sd, height=0.0)
    return np.array([int(p) for p in pk if p - PRE >= 0 and p + POST < len(xx)])


def beat_z(xx, pk):
    Z, amp = [], []
    for p in pk:
        seg = xx[p - PRE:p + POST + 1]
        foot = float(np.percentile(seg, 5))
        a = float(seg.max() - foot)
        if a <= 1e-12:
            continue
        Z.append((seg - foot) / a)
        amp.append(a)
    return np.stack(Z), np.array(amp)


d = np.load(w.NPZ, allow_pickle=True)
keys = sorted(k[:-len("__static")] for k in d.keys() if k.endswith("__static"))
t = (np.arange(M2) - PRE) / FS
res = {}
for fn in keys:
    x = np.asarray(d[fn + "__static"], float)
    xw = bp_wide(x)
    pk = clean_peaks(xw)
    Z, amp = beat_z(xw, pk)
    res[pl.short(fn)] = dict(Z=Z, T=Z.mean(0), Tm=np.median(Z, 0), n=len(Z), rr=np.diff(pk) / FS,
                             xw=xw, pk=pk)

# 旧模板（伸缩 + 0.6–4 Hz）用于对照
xq = np.asarray(d["adc_data_Raw_q_14__static"], float)
xbq = w.bp(xq)
sdb = float(xbq.std())
pkb, _ = signal.find_peaks(xbq, distance=int(0.38 * FS), prominence=0.15 * sdb)
pkb = [int(p) for p in pkb if p - 8 >= 0 and p + 8 < len(xbq)]
Told, _ = w.build_template_warp(xbq, w.beat_bounds(pkb, len(xbq)))

fig = plt.figure(figsize=(16.2, 10.4), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

# 1) q_14 正常模板
ax = fig.add_subplot(gs[0, 0])
st = res["q_14"]
for z in st["Z"]:
    ax.plot(t, z, color="#1f77b4", lw=0.6, alpha=0.22)
ax.plot(t, st["T"], color="#d62728", lw=2.3, label="平均模板")
ax.plot(t, st["Tm"], color="#ff7f0e", lw=1.4, ls="--", label="中位模板")
ax.axvline(0, color="#666", ls=":", lw=1)
ax.axhline(0, color="#999", lw=0.6)
ax.set_xlim(-0.31, 0.46); ax.set_ylim(-0.08, 1.12)
ax.set_xlabel("相对脉搏峰的时间 (s)")
ax.set_ylabel("归一化幅度（脚部基线=0，峰=1）")
ax.set_title(f"q_14 模板（0.5–8 Hz 带通、固定时间窗、按峰对齐，n={st['n']}）")
ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)

# 2) 20 个文件模板叠加
ax = fig.add_subplot(gs[0, 1])
for k in keys:
    s = res[pl.short(k)]
    ax.plot(t, s["T"], color="#bdbdbd", lw=0.9, alpha=0.85)
ax.plot(t, st["T"], color="#d62728", lw=2.3, label="q_14")
ax.axvline(0, color="#666", ls=":", lw=1)
ax.axhline(0, color="#999", lw=0.6)
ax.set_xlim(-0.31, 0.46); ax.set_ylim(-0.08, 1.12)
ax.set_xlabel("相对脉搏峰的时间 (s)"); ax.set_ylabel("归一化幅度")
ax.set_title("20 个文件的模板叠加（形态大体一致：陡升、圆峰、下降支上的重搏波）")
ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)

# 3) 旧（伸缩）vs 新模板
ax = fig.add_subplot(gs[1, 0])
ph = np.linspace(0, 1, w.M)
rr_med = float(np.median(np.diff(st["pk"]))) / FS
t_old = (ph - w.A / (w.M - 1)) * rr_med
ax.plot(t_old, Told, color="#d62728", lw=2.0, label="旧：0.6–4 Hz + 按 RR 伸缩（批次 L 版）")
ax.plot(t, st["T"], color="#2ca02c", lw=2.0, label="新：0.5–8 Hz + 固定窗、不做伸缩")
ax.axvline(0, color="#666", ls=":", lw=1); ax.axhline(0, color="#999", lw=0.6)
ax.set_xlim(-0.35, 0.48)
ax.set_xlabel("相对峰值的时间 (s)（旧模板按 q_14 中位 RR 折算到秒）")
ax.set_ylabel("归一化幅度（各自按峰谷差归一到 ±1/0 附近）")
ax.set_title("为什么旧模板看着怪：伸缩把固定时长的重搏波抹平、带通均值减出负基座")
ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.25)

# 4) 旧检峰的假峰 vs 干净检峰
ax = fig.add_subplot(gs[1, 1])
tq = np.arange(len(xbq)) / FS
sel = (tq >= 8.0) & (tq <= 13.0)
ax.plot(tq[sel], xbq[sel], color="#1f77b4", lw=0.9, label="q_14 带通后位移")
old_in = np.array([p for p in pkb if 8.0 * FS <= p <= 13.0 * FS])
new_in = st["pk"][(st["pk"] >= 8.0 * FS) & (st["pk"] <= 13.0 * FS)]
ax.scatter(tq[old_in], xbq[old_in], marker="v", s=46, color="#d62728", zorder=4,
           label=f"旧检峰（{len(old_in)} 个，含谷底假峰）")
ax.scatter(tq[new_in], xbq[new_in], marker="o", s=40, facecolors="none", edgecolors="#2ca02c",
           linewidths=1.6, zorder=5, label=f"干净检峰（{len(new_in)} 个）")
ax.set_xlim(8.0, 13.0); ax.set_xlabel("时间 (s)"); ax.set_ylabel("µm")
ax.set_title("旧检峰把谷底小凸起/重搏波也当成了搏动峰 → 短 RR、假搏混进模板")
ax.legend(fontsize=7.5, loc="upper right"); ax.grid(alpha=0.25)

fig.savefig(OUT / "fig_template_normal.png", dpi=140)
plt.close(fig)

# 关键数值
T = st["T"]
tr_i = PRE + int(np.argmin(T[PRE:]))
m = (t > 0.15) & (t < 0.42)
j = int(np.argmax(np.where(m, T, -9)))
print("new q_14 template: peak", round(float(T[PRE]), 3), "trough", round(float(T[tr_i]), 3), "at", round(float(t[tr_i]), 3),
      "dicrotic", round(float(T[j]), 3), "at", round(float(t[j]), 3), "start/end", round(float(T[0]), 3), round(float(T[-1]), 3))
print("RR old q_14: n", len(pkb), "median", round(float(np.median(np.diff(pkb)) / FS), 3),
      "clean RR median", round(float(np.median(np.diff(st['pk'])) / FS), 3))
print("old peak heights (x std) min:", round(float(xbq[pkb].min() / sdb), 2))
print("saved", OUT / "fig_template_normal.png")
