"""逐点滑窗（步长 1 采样 = 4 ms）圆拟合：看圆心真正怎么动、每一步动多少。

对 tql_56（bin4 ch11，模板残差约 1%、覆盖 70°、R_t=18212）做三组 4 s 窗滑窗拟合，
窗每次只向后挪 1 个点（共 n-L+1 ≈ 5237 窗）：
  - tmpl_tight : 模板先验软约束（κ_C=0.05, κ_R=0.15），初值取 上一窗 与 模板，取代价更小者
  - lm_track   : 无约束几何 LM，初值取 上一窗（跟踪一个连续分支）
  - lm_cold    : 无约束几何 LM，初值固定为模板圆（每窗独立冷启动）
用快速 LM（解析雅可比）逐窗求解；数据与目标函数与 template_constrained_study.py 一致。

统计每一步（窗挪 1 个点）的 |ΔC|、|ΔR|、诱导相位变化，输出：
  outputs/step_fit_study/step_fit_tql56.png    四联图（轨迹/局部放大/每步大小/分布）
  outputs/step_fit_study/step_stats.csv        各方法统计
  outputs/step_fit_study/step_series_tql56.npz 逐窗数值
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
import time
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import circle_template_fit as ctf
import template_constrained_study as tcs

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = _PROJECT_ROOT / "outputs" / "step_fit_study"
KC, KR = 0.05, 0.15


def fit_circle_fast(x: np.ndarray, y: np.ndarray, q0, prior=None, max_iter: int = 40):
    """几何圆拟合（径向残差最小二乘）快速 LM；prior=(Ctx,Cty,Rt,ac,aR) 时为模板先验软约束。

    目标： Σ(|p-c|-R)² + ac²[(cx−Ctx)²+(cy−Cty)²] + aR²(R−Rt)²
    ac = ε/(κ_C R_t)、aR = ε/(κ_R R_t)，ε=ρ_t R_t（与 template_constrained_study 等价）。
    返回 (cx, cy, R, cost, nit)。
    """
    cx, cy, R = float(q0[0]), float(q0[1]), float(q0[2])
    if prior is not None:
        Ctx, Cty, Rtp, ac, aR = prior

    def cost(cx, cy, R):
        dx = x - cx
        dy = y - cy
        rr = np.sqrt(dx * dx + dy * dy) - R
        J = float(rr @ rr)
        if prior is not None:
            J += ac * ac * ((cx - Ctx) ** 2 + (cy - Cty) ** 2) + aR * aR * (R - Rtp) ** 2
        return J

    c0 = cost(cx, cy, R)
    lam = 1e-4
    nit = 0
    for it in range(max_iter):
        nit = it + 1
        dx = x - cx
        dy = y - cy
        d = np.sqrt(dx * dx + dy * dy)
        d = np.maximum(d, 1e-12)
        u = dx / d
        v = dy / d
        r = d - R
        n = len(x)
        uu = float(u @ u); uv = float(u @ v); vv = float(v @ v)
        su = float(u.sum()); sv = float(v.sum())
        H = np.array([[uu, uv, su], [uv, vv, sv], [su, sv, float(n)]])
        g = np.array([-(u @ r), -(v @ r), -float(r.sum())])
        if prior is not None:
            H[0, 0] += ac * ac
            H[1, 1] += ac * ac
            H[2, 2] += aR * aR
            g[0] += ac * ac * (cx - Ctx)
            g[1] += ac * ac * (cy - Cty)
            g[2] += aR * aR * (R - Rtp)
        diag = np.maximum(np.diag(H), 1e-18)
        accepted = False
        for _ in range(15):
            A = H.copy()
            A[np.diag_indices(3)] += lam * diag
            try:
                step = np.linalg.solve(A, -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            ncx, ncy, nR = cx + step[0], cy + step[1], R + step[2]
            if nR <= 1e-6:
                lam *= 10
                continue
            nc = cost(ncx, ncy, nR)
            if nc <= c0:
                cx, cy, R = ncx, ncy, nR
                rel = c0 - nc
                scale = max(1.0, abs(c0))
                c0 = nc
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                if rel <= 1e-12 * scale or np.max(np.abs(step)) <= 1e-9 * max(1.0, abs(R)):
                    return cx, cy, R, c0, nit
                break
            lam = min(lam * 10, 1e12)
        if not accepted:
            break
    return cx, cy, R, c0, nit


def run_series(zc: np.ndarray, L: int, Ct: complex, Rt: float, eps_rel: float):
    n = len(zc)
    starts = np.arange(0, n - L + 1)
    nw = len(starts)
    t_center = (starts + (L - 1) / 2.0) / cfg.FRAME_RATE

    eps = eps_rel * Rt
    prior = (Ct.real, Ct.imag, Rt, eps / (KC * Rt), eps / (KR * Rt))
    q_t = (Ct.real, Ct.imag, Rt)

    out = {}
    for name in ("tmpl_tight", "lm_track", "lm_cold"):
        C = np.empty(nw, dtype=np.complex128)
        R = np.empty(nw, dtype=float)
        J = np.empty(nw, dtype=float)
        prev = q_t
        t0 = time.time()
        nit_sum = 0
        for k, s in enumerate(starts):
            seg = zc[s:s + L]
            x = np.ascontiguousarray(seg.real)
            y = np.ascontiguousarray(seg.imag)
            if name == "tmpl_tight":
                sols = []
                for q0 in (prev, q_t):
                    sols.append(fit_circle_fast(x, y, q0, prior=prior))
                best = min(sols, key=lambda s_: s_[3])
            elif name == "lm_track":
                best = fit_circle_fast(x, y, prev, prior=None)
            else:  # lm_cold
                best = fit_circle_fast(x, y, q_t, prior=None)
            cx, cy, r, j, nit = best
            C[k] = complex(cx, cy)
            R[k] = r
            J[k] = j
            nit_sum += nit
            prev = (cx, cy, r)
        out[name] = dict(C=C, R=R, J=J, t=t_center)
        print(f"  {name:11s} {nw} 窗  用时 {time.time() - t0:5.1f}s  平均迭代 {nit_sum / nw:.1f}")
    return starts, t_center, out


def step_analysis(series: dict, swaps: np.ndarray, zc: np.ndarray, L: int, Rt: float):
    """每一步（相邻两窗，相差 1 个采样点）的圆心/半径位移与诱导相位变化。"""
    lam = cfg.LAMBDA
    rows = []
    detail = {}
    for name, d in series.items():
        C = d["C"]
        R = d["R"]
        dC = np.abs(np.diff(C))
        dR = np.abs(np.diff(R))
        relC = dC / Rt * 100.0  # %R_t
        # 诱导相位：用第 k 窗的点云，看圆心从 C_k 挪到 C_{k+1} 后这些点的相位改变
        dphi_med = np.empty(len(C) - 1)
        for k in range(len(C) - 1):
            seg = zc[swaps[k]:swaps[k] + L]
            w1 = seg - C[k]
            w2 = seg - C[k + 1]
            dphi = np.angle(w2 * np.conj(w1))
            dphi_med[k] = float(np.median(np.abs(dphi)))
        um = dphi_med * lam / (4 * np.pi) * 1e6
        rec = dict(
            method=name,
            n_steps=len(dC),
            step_med_pct=float(np.median(relC)),
            step_mean_pct=float(np.mean(relC)),
            step_p90_pct=float(np.percentile(relC, 90)),
            step_p99_pct=float(np.percentile(relC, 99)),
            step_max_pct=float(np.max(relC)),
            step_med_counts=float(np.median(dC)),
            step_med_um=float(np.median(um)),
            step_p90_um=float(np.percentile(um, 90)),
            step_max_um=float(np.max(um)),
            radius_step_med_pct=float(np.median(dR / Rt * 100.0)),
            radius_step_p99_pct=float(np.percentile(dR / Rt * 100.0, 99)),
            total_path_pct=float(np.sum(relC)),
            net_disp_pct=float(abs(C[-1] - C[0]) / Rt * 100.0),
            path_over_net=float(np.sum(dC) / max(abs(C[-1] - C[0]), 1e-9)),
            frac_step_gt_1pct=float(np.mean(relC > 1.0)),
            frac_step_gt_5pct=float(np.mean(relC > 5.0)),
            frac_step_gt_10pct=float(np.mean(relC > 10.0)),
        )
        rows.append(rec)
        detail[name] = dict(dC=dC, relC=relC, dR=dR, um=um)
    return rows, detail


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = Path(cfg.DATA_DIR) / "adc_data_Raw_tql_56.bin"
    z, bin_idx, warm = ctf.load_file_selected(path, 25.0, 3)
    ch = 11
    zc = z[:, ch].astype(np.complex128)
    n = len(zc)
    tf, cov, pts = tcs.template_of_channel(zc)
    Ct, Rt, eps_rel = tf["c"], float(tf["R"]), float(tf["resid"])
    print(f"{path.name} bin{bin_idx} ch{ch} n={n} warmup={warm} 模板残差={eps_rel*100:.2f}% 覆盖={cov:.0f}° "
          f"R_t={Rt:.0f} C_t=({Ct.real:.0f},{Ct.imag:.0f})")

    L = int(round(4.0 * cfg.FRAME_RATE))  # 4 s = 1000 点
    starts, t_center, series = run_series(zc, L, Ct, Rt, eps_rel)
    print(f"window L={L} pts ({L/cfg.FRAME_RATE:.1f}s), step=1 pt ({1000/cfg.FRAME_RATE:.0f}ms), windows={len(starts)}")

    rows, detail = step_analysis(series, starts, zc, L, Rt)
    for r in rows:
        print(f"{r['method']:11s} | ΔC中位 {r['step_med_pct']:.3f}%R_t ({r['step_med_counts']:.0f} counts, 相位~{r['step_med_um']:.3f} µm) "
              f"| 均值 {r['step_mean_pct']:.3f} | p90 {r['step_p90_pct']:.3f} | p99 {r['step_p99_pct']:.3f} | max {r['step_max_pct']:.1f} "
              f"| ΔR中位 {r['radius_step_med_pct']:.4f}% | 路径/净位移 {r['path_over_net']:.1f} "
              f"| >1% {r['frac_step_gt_1pct']*100:.2f}% >5% {r['frac_step_gt_5pct']*100:.2f}% >10% {r['frac_step_gt_10pct']:.2f}%")

    # ---------------- 保存数值
    import csv
    with open(OUT / "step_stats.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(
        OUT / "step_series_tql56.npz",
        t=t_center, starts=starts,
        **{f"C_{k}": v["C"] for k, v in series.items()},
        **{f"R_{k}": v["R"] for k, v in series.items()},
        Rt=Rt, Ct_re=Ct.real, Ct_im=Ct.imag, eps_rel=eps_rel,
    )

    # ---------------- 画图
    tm = series["tmpl_tight"]
    C_t = tm["C"]
    rel_t = (C_t - Ct) / Rt * 100.0  # % R_t
    fig = plt.figure(figsize=(13.6, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.30, wspace=0.24)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    # (a) 全段轨迹（模板约束，逐点）
    sc = ax0.scatter(rel_t.real, rel_t.imag, c=t_center, s=2.2, cmap="viridis", alpha=0.85,
                     linewidths=0, rasterized=True)
    ax0.plot(rel_t.real, rel_t.imag, color="0.75", lw=0.25, zorder=0)
    ax0.scatter([0], [0], marker="*", s=170, color="k", zorder=5)
    ax0.plot(rel_t.real[0], rel_t.imag[0], "o", mfc="white", mec="g", ms=8, mew=1.8, zorder=6)
    ax0.plot(rel_t.real[-1], rel_t.imag[-1], "s", mfc="white", mec="orange", ms=8, mew=1.8, zorder=6)
    ax0.set_aspect("equal", adjustable="datalim")
    ax0.set_xlabel("$(C_x-C_{t,x})/R_t$ (%)"); ax0.set_ylabel("$(C_y-C_{t,y})/R_t$ (%)")
    ax0.set_title("(a) 模板约束（κC=0.05, κR=0.15）逐点滑窗圆心轨迹（每 1 点拟合一次）", fontsize=10)
    ax0.grid(alpha=0.25)
    cb = fig.colorbar(sc, ax=ax0, pad=0.015, fraction=0.046)
    cb.set_label("窗中心时刻 / s", fontsize=8); cb.ax.tick_params(labelsize=7)
    ax0.text(0.02, 0.02, "★ 模板圆心 (0,0)；绿○起点、橙□终点；灰细线=相邻窗连线",
             transform=ax0.transAxes, fontsize=7.5, va="bottom")

    # (b) 局部放大 0.5 s = 125 步（取中间时刻附近）
    k0 = int(len(t_center) * 0.48)
    k1 = k0 + 126
    sel = slice(k0, min(k1, len(t_center)))
    xs = rel_t[sel].real; ys = rel_t[sel].imag
    tt = t_center[sel]
    ax1.plot(xs, ys, "-", color="0.6", lw=0.8, zorder=1)
    sc2 = ax1.scatter(xs, ys, c=tt, s=22, cmap="viridis", edgecolors="white", linewidths=0.4, zorder=3)
    ax1.plot(xs[0], ys[0], "o", mfc="white", mec="g", ms=9, mew=1.8, zorder=5)
    ax1.plot(xs[-1], ys[-1], "s", mfc="white", mec="orange", ms=9, mew=1.8, zorder=5)
    med = float(np.median(detail["tmpl_tight"]["relC"]))
    ax1.set_title(f"(b) 0.5 s 局部放大（{tt[-1]-tt[0]:.2f} s，{len(xs)} 步，逐点连线）\n"
                  f"全程每步中位 {med:.3f}%R_t", fontsize=9.6)
    ax1.set_xlabel("$(C_x-C_{t,x})/R_t$ (%)"); ax1.set_ylabel("$(C_y-C_{t,y})/R_t$ (%)")
    ax1.grid(alpha=0.25)
    ax1.tick_params(labelsize=8)

    # (c) 每步 |ΔC| 随时间（三种方法）
    colors = {"tmpl_tight": "#1f77b4", "lm_track": "#ff7f0e", "lm_cold": "#2ca02c"}
    labels = {"tmpl_tight": "模板约束", "lm_track": "无约束 LM（上一窗热启动）", "lm_cold": "无约束 LM（模板冷启动）"}
    for name in ("lm_cold", "lm_track", "tmpl_tight"):
        rel = detail[name]["relC"]
        ax2.semilogy(t_center[:-1], np.maximum(rel, 1e-5), lw=0.5 if name != "tmpl_tight" else 0.9,
                     color=colors[name], alpha=0.55 if name != "tmpl_tight" else 0.95, label=labels[name])
    ax2.set_xlabel("时间 / s（窗中心）"); ax2.set_ylabel("相邻两窗 |ΔC| / R_t (%)，对数轴")
    ax2.set_title("(c) 每挪 1 个点（4 ms）圆心的位移 |C_{k+1}−C_k|", fontsize=10)
    ax2.grid(alpha=0.25); ax2.legend(fontsize=7.5, loc="upper right", ncol=1)

    # (d) 每步位移的累积分布（对数横轴）
    for name in ("lm_cold", "lm_track", "tmpl_tight"):
        v = np.sort(np.maximum(detail[name]["relC"], 1e-6))
        y = np.arange(1, len(v) + 1) / len(v)
        ax3.semilogx(v, y, lw=1.6 if name == "tmpl_tight" else 1.1, color=colors[name], label=labels[name])
        ax3.axvline(detail[name]["relC"].mean(), color=colors[name], ls=":", lw=0.9, alpha=0.7)
    ax3.set_xlabel("每步 |ΔC| / R_t (%)（对数轴）"); ax3.set_ylabel("累积比例")
    ax3.set_title("(d) 每步位移的经验分布（竖点线=均值）", fontsize=10)
    ax3.set_ylim(0, 1.01); ax3.grid(alpha=0.25); ax3.legend(fontsize=7.5, loc="lower right")

    fig.suptitle(f"逐点滑窗圆拟合（窗 {L} 点 = {L/cfg.FRAME_RATE:.0f} s，步长 1 点 = 4 ms）："
                 f"tql_56 bin{bin_idx} ch{ch}，模板 R_t={Rt:.0f}，共 {len(t_center)} 窗",
                 fontsize=12, y=0.995)
    fig.savefig(OUT / "step_fit_tql56.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("saved:", OUT / "step_fit_tql56.png")
    meta = dict(file=path.name, bin=int(bin_idx), ch=ch, n_frames=int(n), warmup=int(warm),
                L=int(L), step=1, n_windows=int(len(starts)), Rt=float(Rt),
                Ct=[float(Ct.real), float(Ct.imag)], template_resid_pct=float(eps_rel * 100),
                coverage_deg=float(cov), kc=KC, kr=KR, stats=rows)
    (OUT / "step_stats.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
