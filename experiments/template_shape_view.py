"""单独看模板长什么样：q_14 伸缩模板 + 每搏叠图、20 文件模板叠加、带通 vs 只去直流模板对照。"""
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

OUT = Path("outputs/whole_curve_template_warp")
d = np.load(w.NPZ, allow_pickle=True)
keys = sorted(k[:-len("__static")] for k in d.keys() if k.endswith("__static"))

res = {}
for fn in keys:
    x = np.asarray(d[fn + "__static"], float)
    xb = w.bp(x)
    sd = float(xb.std())
    pk, _ = signal.find_peaks(xb, distance=int(0.38 * w.FS), prominence=0.15 * sd)
    n = len(xb)
    pk = [int(p) for p in pk if p - 8 >= 0 and p + 8 < n]
    b = w.beat_bounds(pk, n)
    T, Z = w.build_template_warp(xb, b)
    rr = np.diff(pk) / w.FS

    # 原始（只去直流、不滤波）每搏按峰对齐、固定窗 0.3 s 前 / 0.5 s 后平均，用于对照
    raw = x - x.mean()
    rawZ = []
    for p in pk:
        if p - 75 >= 0 and p + 125 < n:
            seg = raw[p - 75:p + 126]
            seg = seg - seg.mean()
            ptp = float(np.ptp(seg))
            if ptp > 1e-9:
                rawZ.append(seg / ptp)
    rawT = np.mean(rawZ, axis=0)
    rawT = rawT / max(np.max(np.abs(rawT)), 1e-12)
    res[pl.short(fn)] = dict(T=T, Z=Z, rawT=rawT, rr=float(np.median(rr)), n=len(pk))

# ---------------- 画图 ----------------
fig = plt.figure(figsize=(16.0, 10.2), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

# 1) q_14：逐搏 + 模板
ax = fig.add_subplot(gs[0, 0])
st = res["q_14"]
ph = np.linspace(0, 1, w.M)
for z in st["Z"]:
    ax.plot(ph, z, color="#1f77b4", lw=0.5, alpha=0.22)
ax.plot(ph, st["T"], color="#d62728", lw=2.2, label="平均模板 T")
ax.axvline(w.A / (w.M - 1), color="#666", ls=":", lw=1)
ax.axhline(0, color="#999", lw=0.6)
ax.set_ylim(-0.95, 1.15)
ax.set_xlabel("一个搏动周期内的相位（0 = 前一个峰的中点，1 = 后一个峰的中点）")
ax.set_ylabel("归一化幅度（峰谷差 = 1）")
ax.set_title(f"q_14：伸缩后的每个搏动（淡蓝，n={len(st['Z'])}）与平均模板（红）")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.25)
ax.text(0.02, 0.03, f"峰在相位 {w.A/(w.M-1):.3f}（模板窗固定 75 点峰前 + 126 点峰后）", transform=ax.transAxes, fontsize=8, color="#555")

# 2) 20 个文件模板叠加
ax = fig.add_subplot(gs[0, 1])
for i, fn in enumerate(keys):
    s = res[pl.short(fn)]
    ax.plot(ph, s["T"], color="#bdbdbd", lw=0.8, alpha=0.8)
ax.plot(ph, st["T"], color="#d62728", lw=2.2, label="q_14")
ax.axvline(w.A / (w.M - 1), color="#666", ls=":", lw=1)
ax.axhline(0, color="#999", lw=0.6)
ax.set_ylim(-1.0, 1.15)
ax.set_xlabel("相位"); ax.set_ylabel("归一化幅度")
ax.set_title("20 个文件的模板叠加（灰）——形状基本一致，不是单文件怪形")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.25)

# 3) 每个模板的谷值/峰值位置统计
ax = fig.add_subplot(gs[1, 0])
Tmax_i = np.array([int(np.argmax(res[pl.short(fn)]["T"])) for fn in keys])
Tmin_i = np.array([int(np.argmin(res[pl.short(fn)]["T"])) for fn in keys])
ax.scatter(np.arange(len(keys)) - 0.15, Tmax_i / (w.M - 1), s=35, color="#d62728", label="模板峰位置（相位）")
ax.scatter(np.arange(len(keys)) + 0.15, Tmin_i / (w.M - 1), s=35, color="#1f77b4", marker="s", label="模板谷位置（相位）")
ax.set_xticks(np.arange(len(keys))); ax.set_xticklabels([pl.short(fn) for fn in keys], rotation=70, fontsize=7)
ax.set_ylabel("相位 0–1"); ax.set_ylim(-0.03, 1.03)
ax.axvline(w.A / (w.M - 1) - 0.5, color="#666", ls=":", lw=1)
ax.set_title("20 个文件模板的峰/谷相位位置（峰被固定在 0.375，谷在 0.7–0.85）")
ax.grid(alpha=0.25); ax.legend(fontsize=8)

# 4) 带通模板 vs 只去直流平均：q_14
ax = fig.add_subplot(gs[1, 1])
t_fixed = (np.arange(w.M) - w.A) / w.FS
ax.plot(t_fixed, st["T"], color="#d62728", lw=2.0, label="带通后、伸缩模板（峰左右各自拉伸）")
ax.plot(t_fixed, st["rawT"], color="#7f7f7f", lw=1.4, label="只去直流、不滤波、固定窗平均")
ax.axvline(0, color="#666", ls=":", lw=1)
ax.axhline(0, color="#999", lw=0.6)
ax.set_xlim(-0.32, 0.52)
ax.set_ylim(-1.0, 1.15)
ax.set_xlabel("相对峰值的时间 (s)（模板横轴按固定窗换算，仅作形状对照）")
ax.set_ylabel("归一化幅度")
ax.set_title("为什么模板长得像“一个圆峰 + 宽负谷”：带通后形状 vs 原始形状")
ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)

fig.savefig(OUT / "fig_template_view.png", dpi=140)
plt.close(fig)

# 打印模板关键数值
T = st["T"]
print("q_14 template: peak idx", int(np.argmax(T)), "val", round(float(T.max()), 3),
      "trough idx", int(np.argmin(T)), "val", round(float(T.min()), 3),
      "start/end", round(float(T[0]), 3), round(float(T[-1]), 3))
print("trough phase median across files", round(float(np.median(Tmin_i)) / (w.M - 1), 3))
print("end values range:", round(float(min(res[k]["T"][0] for k in res)), 3), round(float(max(res[k]["T"][0] for k in res)), 3))
print("saved", OUT / "fig_template_view.png")
