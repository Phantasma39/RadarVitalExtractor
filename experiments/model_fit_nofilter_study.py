"""按用户要求：这一次只去直流，不滤波、不去趋势，直接重跑参数模型拟合，看效果如何。

对比三种输入（同一批 20 文件的静态位移波形，µm）：
  A 过滤+滤波后检峰（= 批次 L 基线：0.6–4 Hz 带通后检峰、拟合）
  B 原始信号（只减均值）+ 用 A 的搏峰位置（只改“送进拟合的波形”，不改检峰）
  C 原始信号 + 原始信号上检峰（全都不滤）
每种输入：
  - 每搏幅度 = 窗口峰谷差（raw ptp）
  - 2 高斯 + 常数 模型拟合（7 参数，有界 LS，3 初值），幅度 = 模型曲线峰谷差，记录 R²
  - 共享形状模板（归一化平均）单尺度幅度 CV
输出 outputs/model_fit_nofilter/ ：table.csv / summary.json / 两张图。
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

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prior_nn_template_study as pl

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = 250.0
NX, NW, L = pl.NX, pl.NW, pl.L
NPZ = pl.NPZ
SOS = pl.SOS


def peaks(x):
    x = x - np.mean(x)
    sd = float(np.std(x))
    pk, _ = signal.find_peaks(x, distance=int(0.38 * FS), prominence=0.15 * sd)
    return pk


def make_beats(x, pk):
    return [(int(p), x[p - NX:p + NW + 1] - np.mean(x[p - NX:p + NW + 1])) for p in pk
            if p - NX >= 0 and p + NW < len(x)]


def run_variant(x, pk, t):
    beats = make_beats(x, pk)
    if len(beats) < 8:
        return None
    Y = np.stack([b[1] for b in beats])
    ptp = np.ptp(Y, axis=1)
    fit = [pl.fit_model(Y[i], t) for i in range(len(Y))]
    a_mod = np.array([np.nan if f is None else f["amptpf"] for f in fit])
    r2 = np.array([np.nan if f is None else f["r2"] for f in fit])
    s_tpl, T = pl.template_fit(Y)
    return dict(n=len(Y), Y=Y, ptp=ptp, fit=fit, a_mod=a_mod, r2=r2, s_tpl=s_tpl,
                cv_raw=pl.cv(ptp), cv_model=pl.cv(a_mod[np.isfinite(a_mod)]),
                cv_tpl=pl.cv(s_tpl), r2_med=float(np.nanmedian(r2)),
                frac08=float(np.mean(np.nan_to_num(r2) > 0.8)))


def main():
    out = Path("outputs/model_fit_nofilter"); out.mkdir(parents=True, exist_ok=True)
    d = np.load(NPZ, allow_pickle=True)
    keys = sorted(k[:-len("__static")] for k in d.keys() if k.endswith("__static"))
    t = np.arange(L) / FS
    rows, stores = [], {}
    for fn in keys:
        x = np.asarray(d[fn + "__static"], float)
        x = x - np.mean(x)
        xf = signal.sosfiltfilt(SOS, x)
        pk_f, pk_r = peaks(xf), peaks(x)
        st = {"A": run_variant(xf, pk_f, t), "B": run_variant(x, pk_f, t), "C": run_variant(x, pk_r, t)}
        if st["A"] is None or st["B"] is None:
            continue
        row = dict(file=pl.short(fn), n_raw=len(pk_r), n_filt=len(pk_f))
        for k, v in st.items():
            if v is None:
                for c in ("n", "cvraw", "cvmodel", "cvtpl", "r2med", "frac08"):
                    row[f"{c}_{k}"] = float("nan")
                continue
            row[f"n_{k}"] = v["n"]; row[f"cvraw_{k}"] = round(v["cv_raw"], 4); row[f"cvmodel_{k}"] = round(v["cv_model"], 4)
            row[f"cvtpl_{k}"] = round(v["cv_tpl"], 4); row[f"r2med_{k}"] = round(v["r2_med"], 3)
            row[f"frac08_{k}"] = round(v["frac08"], 3)
        rows.append(row); stores[pl.short(fn)] = (x, xf, pk_f, pk_r, st, fn)

    with open(out / "table.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    A = lambda k: np.array([r[k] for r in rows], float)
    sm = {}
    for k in ("A", "B", "C"):
        cr, cm, ct = A(f"cvraw_{k}"), A(f"cvmodel_{k}"), A(f"cvtpl_{k}")
        ok = np.isfinite(cr) & np.isfinite(cm)
        sm[k] = dict(n_files=int(ok.sum()), cvraw=float(np.nanmedian(cr)), cvmodel=float(np.nanmedian(cm)),
                     cvtpl=float(np.nanmedian(ct)), r2med=float(np.nanmedian(A(f"r2med_{k}"))),
                     frac08=float(np.nanmean(A(f"frac08_{k}"))),
                     model_better=int(np.sum(cm[ok] < cr[ok])), model_down20=int(np.sum(cm[ok] < 0.8 * cr[ok])))
    sm["n_rows"] = len(rows)
    sm["n_beats_A"] = int(np.nansum(A("n_A"))); sm["n_beats_B"] = int(np.nansum(A("n_B"))); sm["n_beats_C"] = int(np.nansum(A("n_C")))
    json.dump(sm, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(out / "summary_text.txt", "w", encoding="utf-8") as fh:
        for k, v in sm.items():
            fh.write(f"{k}={v}\n")

    # ---------- 图1：q_14 原始波形 + 未滤波窗口拟合 ----------
    name = "q_14"
    if stores[name][4]["C"] is None:
        name = next(k for k, v in stores.items() if v[4]["C"] is not None)
    x, xf, pk_f, pk_r, st, fn = stores[name]
    fig = plt.figure(figsize=(15.5, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    ax = fig.add_subplot(gs[0, :])
    tt = np.arange(len(x)) / FS
    ax.plot(tt, x, color="#1f77b4", lw=0.6, label="只减均值的位移（无滤波、无去趋势）")
    ax.plot(pk_r / FS, x[pk_r], "rv", ms=4, label=f"原始信号检出的峰 ({len(pk_r)})")
    ax.plot(pk_f / FS, x[pk_f], "k+", ms=5, label=f"带通后检出的峰 ({len(pk_f)})")
    ax.set_xlim(0, 12); ax.set_xlabel("时间 (s)"); ax.set_ylabel("位移 (µm)")
    ax.legend(fontsize=7, ncol=3); ax.grid(alpha=0.25)
    ax.set_title("q_14：只去直流、不滤波不趋势的位移（红三角=未滤检出的峰，黑叉=原来带通后的峰）", fontsize=10)
    v = st["C"]; idx = np.arange(min(6, v["n"]))
    for j, i in enumerate(idx):
        ax = fig.add_subplot(gs[1 + j // 3, j % 3])
        y = v["Y"][i]; f = v["fit"][i]
        ax.plot(t, y, color="#1f77b4", lw=1.0)
        if f is not None:
            p = f["params"]
            yy = p[0] * ((1 - p[5]) * pl._g(t, p[1], p[2]) + p[5] * pl._g(t, p[3], p[4])) + p[6]
            ax.plot(t, yy, color="#d62728", lw=1.4)
            ax.set_title(f"第{i+1}搏  R²={f['r2']:.2f} 幅度 ptp={v['ptp'][i]:.0f} / 模型={f['amptpf']:.0f}", fontsize=8)
        ax.grid(alpha=0.25); ax.tick_params(labelsize=7)
    fig.savefig(out / "fig1_raw_wave_and_fits.png", dpi=130); plt.close(fig)

    # ---------- 图2：三种输入的中位指标对比 ----------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    labels = ["A 带通+带通检峰", "B 原始信号+带通检峰", "C 原始信号+原始检峰"]
    xpos = np.arange(3)
    for ax, (what, title) in zip(axes[:2], (("cv", "每搏幅度 CV 中位"), ("r2", "模型拟合 R² 中位"))):
        if what == "cv":
            raw = [sm[k]["cvraw"] for k in "ABC"]; mod = [sm[k]["cvmodel"] for k in "ABC"]; tpl = [sm[k]["cvtpl"] for k in "ABC"]
            ax.bar(xpos - 0.27, raw, width=0.27, color="#9e9e9e", label="原始峰谷差")
            ax.bar(xpos, mod, width=0.27, color="#ff7f0e", label="2 高斯模型幅度")
            ax.bar(xpos + 0.27, tpl, width=0.27, color="#2ca02c", label="共享模板")
            ax.set_ylim(0, max(max(tpl), max(raw)) * 1.35)
            ax.legend(fontsize=7)
        else:
            ax.bar(xpos, [sm[k]["r2med"] for k in "ABC"], width=0.5, color="#4c72b0")
            ax.set_ylim(0, 1.05)
            for i, k in enumerate("ABC"):
                ax.text(i, sm[k]["r2med"] + 0.01, f"{sm[k]['r2med']:.3f}\n(R²>0.8: {100*sm[k]['frac08']:.0f}%)", ha="center", fontsize=8)
        ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title); ax.grid(axis="y", alpha=0.25)
    ax = axes[2]
    ax.bar(xpos - 0.2, [sm[k]["model_better"] for k in "ABC"], width=0.4, color="#8c564b", label="模型 CV 比原始小")
    ax.bar(xpos + 0.2, [sm[k]["model_down20"] for k in "ABC"], width=0.4, color="#d62728", label="模型 CV 低 20% 以上")
    ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 20)
    ax.set_title("20 个文件里，模型幅度“更齐”的文件数"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.25)
    fig.savefig(out / "fig2_summary_nofilter.png", dpi=135); plt.close(fig)
    print(json.dumps(sm, ensure_ascii=False, indent=2)); print("done")


if __name__ == "__main__":
    main()
