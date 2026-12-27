"""整条曲线用“模板 + 每搏幅度/时刻”拟合：看拟合出来的整条曲线长什么样 + 为什么模板拟合不行。

做法（每文件）：
  1) x = 批次 H 静态圆心位移（µm）→ 0.6–4 Hz 带通（与批次 L 同）。
  2) 检峰（0.38 s 间隔、突出度 0.15×std）→ 初始每搏峰位置 p_k。
  3) 模板 T = 每搏按峰对齐、按峰谷差归一后的平均形状（201 点，峰在第 75 点），峰谷差=1。
  4) 整条曲线模型： x(t) ≈ c + Σ_k a_k T(t − τ_k)。给定 τ_k（整数样点）后 a_k、c 是线性最小二乘；
     再对每个 τ_k 在 ±3 样本内逐搏坐标下降 2 轮（固定其它搏，重建该搏列并求解）——用块更新避免全矩阵 lstsq。
  5) 报：整条曲线 R²、残差、每搏 a_k 的 CV（对比原始峰谷差 CV）。
  6) 诊断“为什么不行”：每搏归一波形与模板的相关、宽度、心率间隔怎么影响投影尺度 s_k。
输出 outputs/whole_curve_template/ ：metrics.csv / summary.json / 图。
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
NX, NW, L = 75, 125, 201
NPZ = pl.NPZ
SOS = pl.SOS
HALF = 5            # 画图时每搏窗半宽（点）


def bp(x):
    x = np.asarray(x, float)
    return signal.sosfiltfilt(SOS, x - np.mean(x))


def build_template(xb, pk):
    Y = np.stack([xb[p - NX:p + NW + 1] for p in pk if p - NX >= 0 and p + NW < len(xb)])
    amp = np.ptp(Y, axis=1)
    Z = Y / np.maximum(amp[:, None], 1e-12)
    T = Z.mean(axis=0)
    T = T - T.mean()
    T = T / np.max(np.abs(T))
    return T, Y


def col(n, k, T):
    """把长度为 L 的模板（峰值在索引 NX）放到整条序列的 p 位置。"""
    v = np.zeros(n)
    i0 = k - NX
    j0, j1 = max(0, -i0), min(L, n - i0)
    if j1 > j0:
        v[i0 + j0:i0 + j1] = T[j0:j1]
    return v


def whole_fit(xb, T, pk):
    n = len(xb)
    pk = np.array([p for p in pk if p - NX >= 0 and p + NW < n], int)
    V = np.stack([col(n, k, T) for k in pk], axis=1)          # n × K
    A = np.c_[np.ones(n), V]
    coef, *_ = np.linalg.lstsq(A, xb, rcond=None)
    c, a = float(coef[0]), coef[1:].copy()
    # 逐搏坐标下降：给某搏平移 δ ∈ [-3,3]，用固定其它搏后的残差 r_{-k} 最小二乘 a_k
    shifts = np.zeros(len(pk), int)
    for _ in range(2):
        for k in range(len(pk)):
            r = xb - c - V @ a + a[k] * V[:, k]              # 去掉第 k 搏
            best = (np.inf, 0, a[k])
            for d in range(-3, 4):
                vk = col(n, pk[k] + d, T)
                den = float(vk @ vk)
                if den < 1e-12:
                    continue
                ak = float(vk @ r) / den
                cost = float(np.sum((r - ak * vk) ** 2))
                if cost < best[0]:
                    best = (cost, d, ak)
            shifts[k] = best[1]
            a[k] = best[2]
            V[:, k] = col(n, pk[k] + best[1], T)
    fit = c + V @ a
    res = xb - fit
    r2 = 1.0 - float(np.sum(res ** 2) / np.sum((xb - xb.mean()) ** 2))
    return dict(pk=pk + shifts, shifts=shifts, a=a, c=c, fit=fit, res=res, r2=r2, V=V)


def diagnostics(xb, pk, T, a_whole):
    """每搏形状指标：归一相关、宽度、幅度(峰谷差) vs 整条拟合的 a_k。"""
    rows = []
    for k, p in enumerate(pk):
        if p - NX < 0 or p + NW >= len(xb):
            continue
        y = xb[p - NX:p + NW + 1]
        y = y - y.mean()
        ptp = float(np.ptp(y))
        z = y / max(ptp, 1e-12)
        cc = float(np.corrcoef(z, T)[0, 1])
        # 宽度：|y| 的质量等效宽度（样本）
        w = float(np.sum(np.abs(y)) / max(np.abs(y).max(), 1e-12))
        rows.append(dict(p=int(p), ptp=ptp, corrT=cc, width=w, a=float(a_whole[k]) if k < len(a_whole) else np.nan))
    return rows


def main():
    out = Path("outputs/whole_curve_template"); out.mkdir(parents=True, exist_ok=True)
    d = np.load(NPZ, allow_pickle=True)
    keys = sorted(k[:-len("__static")] for k in d.keys() if k.endswith("__static"))
    metrics, stores = [], {}
    for fn in keys:
        x = np.asarray(d[fn + "__static"], float)
        xb = bp(x)
        sd = float(np.std(xb))
        pk, _ = signal.find_peaks(xb, distance=int(0.38 * FS), prominence=0.15 * sd)
        pk = [int(p) for p in pk if p - NX >= 0 and p + NW < len(xb)]
        if len(pk) < 10:
            continue
        T, Y = build_template(xb, pk)
        wf = whole_fit(xb, T, pk)
        dg = diagnostics(xb, wf["pk"], T, wf["a"])
        cv_a = float(np.std(wf["a"]) / max(np.abs(np.mean(wf["a"])), 1e-12))
        ptp = np.ptp(Y, axis=1)
        cv_ptp = float(np.std(ptp) / np.mean(ptp))
        row = dict(file=pl.short(fn), n=len(pk), r2=round(wf["r2"], 4), cv_ptp=round(cv_ptp, 4), cv_whole=round(cv_a, 4),
                   res_rms=round(float(np.sqrt(np.mean(wf["res"] ** 2))), 2), sig_rms=round(sd, 2),
                   res_frac=round(float(np.sqrt(np.mean(wf["res"] ** 2)) / sd), 3),
                   corrT_med=round(float(np.median([r["corrT"] for r in dg])), 3),
                   width_cv=round(float(np.std([r["width"] for r in dg]) / np.mean([r["width"] for r in dg])), 3))
        metrics.append(row)
        stores[pl.short(fn)] = dict(xb=xb, T=T, wf=wf, dg=dg, row=row, fn=fn)

    with open(out / "metrics.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(metrics[0].keys())); w.writeheader(); w.writerows(metrics)
    m = lambda k: np.array([r[k] for r in metrics], float)
    summ = dict(n_files=len(metrics), r2_med=float(np.median(m("r2"))), r2_p10=float(np.percentile(m("r2"), 10)),
                cv_ptp_med=float(np.median(m("cv_ptp"))), cv_whole_med=float(np.median(m("cv_whole"))),
                res_frac_med=float(np.median(m("res_frac"))), corrT_med=float(np.median(m("corrT_med"))),
                width_cv_med=float(np.median(m("width_cv"))),
                n_whole_better=int((m("cv_whole") < m("cv_ptp")).sum()))
    json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(out / "summary_text.txt", "w", encoding="utf-8") as fh:
        for k, v in summ.items():
            fh.write(f"{k}={v}\n")

    # ---- 图：q_14 的整条曲线拟合（12 s 窗 + 放大 4 s + 残差） ----
    name = "q_14" if "q_14" in stores else metrics[0]["file"]
    st = stores[name]; xb, wf = st["xb"], st["wf"]
    t = np.arange(len(xb)) / FS
    fig, axes = plt.subplots(3, 1, figsize=(15.5, 9.2), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.5, 1.2, 0.8]})
    ax = axes[0]
    ax.plot(t, xb, color="#9e9e9e", lw=0.7, label="带通后的位移（实测）")
    ax.plot(t, wf["fit"], color="#d62728", lw=1.1, label="整条曲线拟合（模板×每搏幅度，逐搏允许 ±3 样本平移）")
    ax.set_xlim(0, 25); ax.set_ylabel("位移 (µm)")
    ax.set_title(f"{name}：整条曲线拟合  R²={wf['r2']:.3f}  每搏幅度 CV：原始峰谷差 {st['row']['cv_ptp']:.2f} vs 整条拟合 {st['row']['cv_whole']:.2f}")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)
    ax = axes[1]
    ax.plot(t, xb, color="#9e9e9e", lw=0.9, label="实测")
    ax.plot(t, wf["fit"], color="#d62728", lw=1.3, label="拟合")
    ax.set_xlim(4.0, 8.0); ax.set_ylabel("位移 (µm)")
    ax.set_title("放大 4–8 s（看形状吻合程度：主峰基本跟得上，形状细节对不齐）", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    ax = axes[2]
    ax.plot(t, wf["res"], color="#1f77b4", lw=0.7, label="残差 = 实测 − 拟合")
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_xlim(0, 25); ax.set_xlabel("时间 (s)"); ax.set_ylabel("µm")
    ax.set_title(f"残差（RMS {st['row']['res_rms']:.0f} µm = 信号的 {st['row']['res_frac']*100:.0f}%）", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.savefig(out / "fig_whole_curve_q14.png", dpi=135); plt.close(fig)

    # ---- 图2：为什么投影尺度散 —— 相关/宽度 与投影幅度、和原始幅度比较 ----
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)
    # 汇总：20 文件 cv_ptp vs cv_whole
    ax = axes[0]
    ax.scatter(m("cv_ptp"), m("cv_whole"), s=40, color="#1f77b4")
    for r in metrics:
        ax.annotate(r["file"], (r["cv_ptp"], r["cv_whole"]), fontsize=7, xytext=(2, 2), textcoords="offset points")
    lo, hi = 0.2, max(m("cv_ptp").max(), m("cv_whole").max()) * 1.05
    ax.plot([lo, hi], [lo, hi], ls="--", color="#888")
    ax.set_xlabel("原始峰谷差 CV"); ax.set_ylabel("整条拟合 a_k 的 CV")
    ax.set_title(f"整条拟合让幅度更齐了吗？{summ['n_whole_better']}/{summ['n_files']} 文件更好")
    ax.grid(alpha=0.25)
    ax = axes[1]
    dg = st["dg"]
    ax.scatter([r["corrT"] for r in dg], [r["a"] / np.median([q["a"] for q in dg]) for r in dg], s=26, color="#2ca02c")
    for r in dg:
        ax.annotate(f"{r['p']/FS:.1f}s", (r["corrT"], r["a"] / np.median([q["a"] for q in dg])), fontsize=7, xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel("这一搏归一后与模板的相关（形状像不像）"); ax.set_ylabel("整条拟合 a_k / 中位")
    ax.set_title(f"{name}：形状越不像模板，a_k 被压得越低（诊断）")
    ax.grid(alpha=0.25)
    ax = axes[2]
    ax.scatter([r["width"] for r in dg], [r["ptp"] / np.median([q["ptp"] for q in dg]) for r in dg], s=26, color="#8c564b", label="原始峰谷差")
    ax.scatter([r["width"] for r in dg], [r["a"] / np.median([q["a"] for q in dg]) for r in dg], s=26, color="#d62728", marker="x", label="整条拟合 a_k")
    ax.set_xlabel("这一搏的绝对面积宽度 Σ|y|/max|y|（点）"); ax.set_ylabel("相对幅度")
    ax.set_title(f"{name}：宽度与两种幅度")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)
    fig.savefig(out / "fig_why_template_fails.png", dpi=135); plt.close(fig)

    print(json.dumps(summ, ensure_ascii=False, indent=2))
    for r in metrics:
        print(r)
    print("done")


if __name__ == "__main__":
    main()
