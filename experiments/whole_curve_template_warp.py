"""整条曲线模板拟合 v2：按每搏实际间隔把模板伸缩铺满整周期（峰值锁定）。

与 v1（whole_curve_template_fit.py，固定 201 点窗）的区别：
  v1 的模板固定 0.804 s 宽，心跳间隔 >0.8 s 时相邻两块之间没有模板覆盖，拟合线掉回常数 0，
  出现“平顶/平底”；间隔 <0.8 s 时相邻模板在谷底重叠又被截断，出现平段。
  v2 把每个搏动周期（前峰中点 → 后峰中点）分成“峰前”和“峰后”两段，
  分别伸缩到模板的固定索引（峰前 A=75 点、峰后 M-1-A=126 点），
  相邻搏动的模板块首尾相接、铺满整条时间轴，不再有缺口。
  每搏仍只有 1 个幅度 a_k + 全局常数 c（线性最小二乘）。

输出：outputs/whole_curve_template_warp/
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
import whole_curve_template_fit as v1

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = 250.0
M = 201            # 模板总点数
A = 75             # 模板里峰值的位置（与 v1 的 NX 相同，便于对照）
NPZ = pl.NPZ
SOS = pl.SOS


def bp(x):
    x = np.asarray(x, float)
    return signal.sosfiltfilt(SOS, x - np.mean(x))


def beat_bounds(pk, n):
    """每个峰对应的 [L, R): L/R 为相邻峰的中点；首尾峰用 0 / n 截断。"""
    out = []
    K = len(pk)
    for k in range(K):
        L = 0 if k == 0 else (pk[k - 1] + pk[k]) // 2
        R = n if k == K - 1 else (pk[k] + pk[k + 1]) // 2
        out.append((int(L), int(pk[k]), int(R)))
    return out


def unwarp_beat(y, L, p, R, M, A):
    """把观测的第 k 段 [L, R) 重采样到模板网格（峰落 A）——峰前/峰后分别拉伸。"""
    seg = np.asarray(y[L:R], float)
    s = np.arange(L, R, dtype=float)
    u = np.empty_like(s)
    pre = s <= p
    den_l = max(p - L, 1)
    den_r = max(R - p, 1)
    u[pre] = (s[pre] - L) / den_l * A
    u[~pre] = A + (s[~pre] - p) / den_r * (M - 1 - A)
    return np.interp(np.arange(M, dtype=float), u, seg)


def build_template_warp(xb, bounds):
    Z = []
    for (L, p, R) in bounds:
        if p - L < 8 or R - p < 8:
            continue
        seg = unwarp_beat(xb, L, p, R, M, A)
        ptp = float(np.ptp(seg))
        if ptp < 1e-9:
            continue
        z = (seg - seg.mean()) / ptp
        Z.append(z)
    Z = np.stack(Z)
    T = Z.mean(axis=0)
    T = T - T.mean()
    T = T / max(np.max(np.abs(T)), 1e-12)
    return T, Z


def eval_T(u, T):
    """按相位 u（可超出 [0, M-1]）取模板值，两端线性外推，保证跨峰中点处导数连续。"""
    idx = np.arange(len(T), dtype=float)
    y = np.interp(u, idx, T)
    lo = u < 0
    hi = u > len(T) - 1
    if np.any(lo):
        y[lo] = T[0] + u[lo] * (T[1] - T[0])
    if np.any(hi):
        y[hi] = T[-1] + (u[hi] - (len(T) - 1)) * (T[-1] - T[-2])
    return y


def warp_piece(s, L, p, R, T):
    u = np.empty_like(s, dtype=float)
    pre = s <= p
    den_l = max(p - L, 1)
    den_r = max(R - p, 1)
    u[pre] = (s[pre] - L) / den_l * A
    u[~pre] = A + (s[~pre] - p) / den_r * (M - 1 - A)
    return eval_T(u, T)


H = 8  # 相邻搏动交界处的余弦交叉淡化半宽（样点）


def whole_fit_warp(xb, T, bounds):
    """连续铺满整条曲线：每搏的模板块乘余弦窗，相邻块在交界 ±H 内交叉淡化（权重和为 1）。"""
    n = len(xb)
    K = len(bounds)
    cols = np.zeros((n, K), float)
    for k, (L, p, R) in enumerate(bounds):
        s0 = max(0, L - (H if k > 0 else 0))
        s1 = min(n, R + (H if k < K - 1 else 0))
        s = np.arange(s0, s1, dtype=float)
        w = np.ones_like(s)
        if k > 0:
            t = np.clip((s - (L - H)) / (2.0 * H), 0.0, 1.0)
            w *= 0.5 * (1.0 - np.cos(np.pi * t))
        if k < K - 1:
            t = np.clip(((R + H) - s) / (2.0 * H), 0.0, 1.0)
            w *= 0.5 * (1.0 - np.cos(np.pi * t))
        cols[s0:s1, k] = w * warp_piece(s, L, p, R, T)
    A_mat = np.c_[np.ones(n), cols]
    coef, *_ = np.linalg.lstsq(A_mat, xb, rcond=None)
    c, a = float(coef[0]), coef[1:].copy()
    fit = A_mat @ coef
    res = xb - fit
    r2 = 1.0 - float(np.sum(res ** 2) / np.sum((xb - xb.mean()) ** 2))
    return dict(c=c, a=a, fit=fit, res=res, r2=r2, cols=cols)


def main():
    out = Path("outputs/whole_curve_template_warp")
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(NPZ, allow_pickle=True)
    keys = sorted(k[:-len("__static")] for k in d.keys() if k.endswith("__static"))
    metrics, stores = [], {}
    for fn in keys:
        x = np.asarray(d[fn + "__static"], float)
        xb = bp(x)
        sd = float(np.std(xb))
        pk, _ = signal.find_peaks(xb, distance=int(0.38 * FS), prominence=0.15 * sd)
        pk = [int(p) for p in pk if p - 8 >= 0 and p + 8 < len(xb)]
        if len(pk) < 8:
            continue
        n = len(xb)
        bounds = beat_bounds(pk, n)
        T, Z = build_template_warp(xb, bounds)
        wf = whole_fit_warp(xb, T, bounds)
        # 对照原始峰谷差：与 v1 相同，取每峰前后固定窗（保证可比）
        ptp_list = []
        for p in pk:
            if p - 75 >= 0 and p + 125 < n:
                seg = xb[p - 75:p + 126]
                ptp_list.append(float(np.ptp(seg)))
        ptp = np.array(ptp_list, float)
        cv_ptp = float(np.std(ptp) / np.mean(ptp))
        a = wf["a"]
        cv_a = float(np.std(a) / max(np.abs(np.mean(a)), 1e-12))
        corrT = [float(np.corrcoef(z, T)[0, 1]) for z in Z]
        rr = np.diff(pk) / FS
        row = dict(file=pl.short(fn), n=len(pk), r2=round(wf["r2"], 4),
                   cv_ptp=round(cv_ptp, 4), cv_whole=round(cv_a, 4),
                   res_rms=round(float(np.sqrt(np.mean(wf["res"] ** 2))), 2),
                   sig_rms=round(sd, 2),
                   res_frac=round(float(np.sqrt(np.mean(wf["res"] ** 2)) / sd), 3),
                   corrT_med=round(float(np.median(corrT)), 3),
                   rr_min=round(float(rr.min()), 3), rr_max=round(float(rr.max()), 3),
                   frac_dead=round(float((np.abs(np.diff(wf["fit"])) < 1e-9).mean()), 4))
        metrics.append(row)
        stores[pl.short(fn)] = dict(xb=xb, T=T, wf=wf, bounds=bounds, row=row, fn=fn, Z=Z)

    with open(out / "metrics.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(metrics[0].keys())); w.writeheader(); w.writerows(metrics)
    m = lambda k: np.array([r[k] for r in metrics], float)
    summ = dict(n_files=len(metrics), r2_med=float(np.median(m("r2"))),
                r2_p10=float(np.percentile(m("r2"), 10)),
                cv_ptp_med=float(np.median(m("cv_ptp"))),
                cv_whole_med=float(np.median(m("cv_whole"))),
                res_frac_med=float(np.median(m("res_frac"))),
                corrT_med=float(np.median(m("corrT_med"))),
                n_whole_better=int((m("cv_whole") < m("cv_ptp")).sum()),
                frac_dead_med=float(np.median(m("frac_dead"))))
    json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(out / "summary_text.txt", "w", encoding="utf-8") as fh:
        for k, v in summ.items():
            fh.write(f"{k}={v}\n")

    # ---- 图：q_14 的整条曲线拟合（与 v1 同版式，便于对照） ----
    name = "q_14" if "q_14" in stores else metrics[0]["file"]
    st = stores[name]; xb, wf = st["xb"], st["wf"]
    t = np.arange(len(xb)) / FS
    fig, axes = plt.subplots(3, 1, figsize=(15.5, 9.2), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1.5, 1.2, 0.8]})
    ax = axes[0]
    ax.plot(t, xb, color="#9e9e9e", lw=0.7, label="带通后的位移（实测）")
    ax.plot(t, wf["fit"], color="#d62728", lw=1.1, label="整条曲线拟合（模板按每搏间隔伸缩 × 每搏幅度）")
    ax.set_xlim(0, 25); ax.set_ylabel("位移 (µm)")
    ax.set_title(f"{name}：整条曲线拟合（按每搏间隔伸缩模板）  R²={wf['r2']:.3f}  每搏幅度 CV：原始峰谷差 {st['row']['cv_ptp']:.2f} vs 整条拟合 {st['row']['cv_whole']:.2f}")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)
    ax = axes[1]
    ax.plot(t, xb, color="#9e9e9e", lw=0.9, label="实测")
    ax.plot(t, wf["fit"], color="#d62728", lw=1.3, label="拟合")
    ax.set_xlim(4.0, 8.0); ax.set_ylabel("位移 (µm)")
    ax.set_title("放大 4–8 s（模板已铺满整周期：不再有模板块之间的平顶缺口）", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    ax = axes[2]
    ax.plot(t, wf["res"], color="#1f77b4", lw=0.7, label="残差 = 实测 − 拟合")
    ax.axhline(0, color="#555", lw=0.8)
    ax.set_xlim(0, 25); ax.set_xlabel("时间 (s)"); ax.set_ylabel("µm")
    ax.set_title(f"残差（RMS {st['row']['res_rms']:.0f} µm = 信号的 {st['row']['res_frac']*100:.0f}%）", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.savefig(out / "fig_whole_curve_q14.png", dpi=135); plt.close(fig)

    # ---- 图2：模板本身 + 伸缩前后每搏叠加 + 幅度对照 ----
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)
    ax = axes[0]
    ax.plot(np.linspace(0, 1, M), st["T"], color="#d62728", lw=1.3, label=f"{name} 伸缩后平均模板")
    ax.axvline(A / (M - 1), color="#888", ls=":", lw=1)
    ax.set_ylim(-1.1, 1.15); ax.set_xlabel("一个搏动周期内的相位（0→1）"); ax.set_ylabel("归一化幅度")
    ax.set_title("模板形状（峰已对齐到固定相位，周期按每搏间隔伸缩）")
    ax.grid(alpha=0.25); ax.legend(fontsize=7)
    ax = axes[1]
    for z in st["Z"][:200]:
        ax.plot(np.linspace(0, 1, M), z, color="#1f77b4", lw=0.4, alpha=0.25)
    ax.plot(np.linspace(0, 1, M), st["T"], color="#d62728", lw=1.5)
    ax.set_xlabel("相位（0→1）"); ax.set_ylabel("每搏归一化波形")
    ax.set_title(f"{name}：伸缩后每搏叠在模板上（n={len(st['Z'])}）")
    ax.grid(alpha=0.25)
    ax = axes[2]
    ax.scatter(m("cv_ptp"), m("cv_whole"), s=40, color="#1f77b4")
    for r in metrics:
        ax.annotate(r["file"], (r["cv_ptp"], r["cv_whole"]), fontsize=7, xytext=(2, 2), textcoords="offset points")
    lo, hi = 0.2, max(m("cv_ptp").max(), m("cv_whole").max()) * 1.05
    ax.plot([lo, hi], [lo, hi], ls="--", color="#888")
    ax.set_xlabel("原始峰谷差 CV"); ax.set_ylabel("整条拟合 a_k 的 CV")
    ax.set_title(f"按间隔伸缩后：幅度更齐的 {summ['n_whole_better']}/{summ['n_files']} 文件")
    ax.grid(alpha=0.25)
    fig.savefig(out / "fig_warp_diagnostics.png", dpi=135); plt.close(fig)

    print(json.dumps(summ, ensure_ascii=False, indent=2))
    for r in metrics:
        print(r)
    print("done")


if __name__ == "__main__":
    main()
