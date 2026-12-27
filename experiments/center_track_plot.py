"""散点图 + 拟合圆 + 圆心轨迹可视化（模板先验约束滑窗圆拟合）。

(a) 整段 25 s 点云（按时间着色）+ 模板圆（黑虚线）+ 抽稀的约束窗圆（只画点云所在
    角度附近的弧段，每 5 s 取 1 个）+ 圆心轨迹（按时间着色，标注起点/终点），
    圆心轨迹处加放大框，对应 (b)。
(b) 圆心相对模板圆心的偏离轨迹（归一化到 R_t 的百分比，放大看）：彩色=模板约束紧档，
    灰叉=无约束 LM（仅落在范围内者），带时间标注。
(c) |C−C_t|/R_t 与 |R−R_t|/R_t 随时间（对数纵轴，截断于 300%），对比约束前后稳定性。

用法：
    .venv/Scripts/python.exe experiments/center_track_plot.py --file tql_56
    .venv/Scripts/python.exe experiments/center_track_plot.py --file 8_3 --channel 8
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

import argparse
import csv
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import numpy as np

import config as cfg
import circle_fit_study as cfs
import circle_template_fit as ctf
import template_constrained_study as tcs

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

KC, KR = 0.05, 0.15          # 紧约束
CMAP = plt.get_cmap("viridis")


def find_file(sub: str) -> Path:
    cand = Path(sub)
    if cand.exists():
        return cand
    exact = cfg.DATA_DIR / sub
    if not sub.lower().endswith(".bin"):
        exact = cfg.DATA_DIR / (sub + ".bin")
    if exact.exists():
        return exact
    hits = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")) if sub in Path(p).name)
    if not hits:
        raise SystemExit(f"找不到匹配 '{sub}' 的 bin 文件")
    if len(hits) > 1:
        print(f"[warn] '{sub}' 匹配多个文件，取第一个：{hits[0].name}")
    return hits[0]


def _colored_line(ax, x, y, t, norm, lw=2.0, zorder=5, halo=False):
    pts = np.array([x, y]).T.reshape(-1, 1, 2)
    segs = np.hstack([pts[:-1], pts[1:]])
    tm = 0.5 * (t[:-1] + t[1:])
    if halo:
        ax.add_collection(LineCollection(segs, colors="white", linewidths=lw + 2.6,
                                         zorder=zorder - 0.1, capstyle="round", alpha=0.78))
    lc = LineCollection(segs, cmap=CMAP, norm=norm, linewidth=lw, zorder=zorder,
                        capstyle="round")
    lc.set_array(tm)
    ax.add_collection(lc)
    return lc


def _outward_label(ax, x, y, text, cx, cy, lim, color="#101010", fs=7.8, zorder=14,
                   dist=0.17, arrow_color="#555555"):
    """把文字放在点相对中心 (cx,cy) 的外侧，带一条细引线，避免压在轨迹上。"""
    vx, vy = x - cx, y - cy
    n = float(np.hypot(vx, vy))
    if n < 1e-9:
        vx, vy, n = 0.0, -1.0, 1.0
    ux, uy = vx / n, vy / n
    tx, ty = x + ux * dist * lim, y + uy * dist * lim
    ha = "left" if ux > 0.25 else ("right" if ux < -0.25 else "center")
    va = "bottom" if uy > 0.25 else ("top" if uy < -0.25 else "center")
    ax.annotate(text, (x, y), xytext=(tx, ty), textcoords="data", fontsize=fs, color=color,
                ha=ha, va=va, zorder=zorder,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.80),
                arrowprops=dict(arrowstyle="-", lw=0.7, color=arrow_color,
                                shrinkA=0, shrinkB=2, alpha=0.85))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="tql_56", help="文件名片段")
    ap.add_argument("--channel", type=int, default=-1, help="通道 0–11；缺省取门控通过且覆盖最大者")
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--win-s", type=float, default=4.0)
    ap.add_argument("--step-s", type=float, default=0.5)
    ap.add_argument("--out-dir", default="outputs/center_track_plot")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = find_file(args.file)
    z, chosen_bin, warmup = ctf.load_file_selected(path, args.center_cm, args.half_width)
    n, n_ch = z.shape
    win = int(round(args.win_s * cfg.FRAME_RATE))
    step = int(round(args.step_s * cfg.FRAME_RATE))
    starts = cfs.make_starts(n, win, step)
    t_nodes = (starts + (win - 1) / 2.0) / cfg.FRAME_RATE
    nw = len(starts)
    rng = np.random.default_rng(0)

    # 通道选择：优先门控通过的（取覆盖最大），否则取模板残差最小的
    if args.channel < 0:
        passed, failed = [], []
        for ch in range(n_ch):
            tf_i, cov_i, pts_i = tcs.template_of_channel(z[:, ch])
            if tf_i is None:
                continue
            ok_i = (tf_i["resid"] <= 0.08 and cov_i <= 270.0)
            item = (ch, tf_i, cov_i, pts_i)
            (passed if ok_i else failed).append(item)
        pool = passed if passed else failed
        if not pool:
            raise SystemExit("所有通道模板拟合均失败")
        if passed:
            ch, tf, cov_t, pts_all = max(pool, key=lambda x: (x[2], -x[1]["resid"]))
        else:
            ch, tf, cov_t, pts_all = min(pool, key=lambda x: x[1]["resid"])
    else:
        ch = args.channel
        tf, cov_t, pts_all = tcs.template_of_channel(z[:, ch])
        if tf is None:
            raise SystemExit(f"ch{ch} 模板拟合失败")
    gate_ok = bool(tf["resid"] <= 0.08 and cov_t <= 270.0)
    Ct, Rt = tf["c"], float(tf["R"])
    print(f"file={path.name} bin={chosen_bin} ch={ch} 模板残差={tf['resid']*100:.2f}% "
          f"覆盖={cov_t:.0f}° R_t={Rt:.0f} C_t=({Ct.real:.0f},{Ct.imag:.0f}) frames={n} 窗数={nw} "
          f"门控={'通过' if gate_ok else '未通过(仅作参考，约束不启用)'}")

    zc = z[:, ch]
    ok = np.isfinite(zc)
    pts = zc[ok]
    t_pts = np.arange(n)[ok] / cfg.FRAME_RATE
    tmax = n / cfg.FRAME_RATE
    norm = colors.Normalize(vmin=0, vmax=tmax)

    # 无约束 LM
    C_lm, R_lm, cov_lm, res_lm = cfs.sliding_window_fit(zc, starts, win, "lm", rng)

    # 模板约束（紧）；门控未通过时退回无约束 LM（与 template_constrained_study 一致）
    eps_rel = float(tf["resid"])
    if gate_ok:
        C_ti = np.full(nw, np.nan + 1j * np.nan)
        R_ti = np.full(nw, np.nan)
        for k in range(nw):
            seg = zc[int(starts[k]):int(starts[k]) + win]
            seg = seg[np.isfinite(seg)]
            if len(seg) < 30:
                continue
            inits = [(Ct.real, Ct.imag, Rt)]
            if np.isfinite(C_lm[k]) and np.isfinite(R_lm[k]):
                inits.append((C_lm[k].real, C_lm[k].imag, R_lm[k]))
            c, r, _, _ = tcs.fit_geom_prior(seg, Ct, Rt, KC, KR, eps_rel, inits)
            if np.isfinite(c) and np.isfinite(r):
                C_ti[k], R_ti[k] = c, r
        lab_arc = "约束窗圆弧（每 5 s 取 1，点云附近弧段）"
        lab_traj = "约束圆心轨迹（每 0.5 s 一窗）"
    else:
        C_ti = C_lm.copy()
        R_ti = R_lm.copy()
        lab_arc = "无约束 LM 窗圆弧（每 5 s 取 1；模板门控未通过）"
        lab_traj = "无约束 LM 圆心轨迹（门控未通过）"

    m_ti = np.isfinite(C_ti)
    idx = np.where(m_ti)[0]
    k0, k1 = idx[0], idx[-1]
    dC_lm = np.abs(C_lm - Ct) / Rt * 100
    dR_lm = np.abs(R_lm - Rt) / Rt * 100
    dC_ti = np.abs(C_ti - Ct) / Rt * 100
    dR_ti = np.abs(R_ti - Rt) / Rt * 100
    print(f"约束窗有效 {m_ti.sum()}/{nw}；紧约束 dC 中位 {np.nanmedian(dC_ti):.2f}% "
          f"最大 {np.nanmax(dC_ti):.2f}%；dR 中位 {np.nanmedian(dR_ti):.2f}% 最大 {np.nanmax(dR_ti):.2f}%")
    print(f"LM 无约束 dC 中位 {np.nanmedian(dC_lm):.1f}% 最大 {np.nanmax(dC_lm):.0f}%；"
          f"dR 中位 {np.nanmedian(dR_lm):.1f}%")

    # 数据点相对模板圆心的角度范围（只画窗圆在点云附近的弧段）
    ang = np.angle(pts - Ct)
    a0 = np.angle(np.mean(np.exp(1j * ang)))
    rel = np.angle(np.exp(1j * (ang - a0)))
    th_lo, th_hi = float(np.min(rel)) - 0.30, float(np.max(rel)) + 0.30

    # =============================== 画图 ===============================
    fig = plt.figure(figsize=(16.0, 9.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[1.12, 1.0],
                          left=0.055, right=0.975, top=0.895, bottom=0.095,
                          wspace=0.17, hspace=0.31)
    axA = fig.add_subplot(gs[:, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 1])

    # ---------------- (a) 点云 + 模板圆 + 窗圆弧 + 圆心轨迹 ----------------
    axA.scatter(pts.real, pts.imag, c=t_pts, cmap=CMAP, norm=norm, s=4.5, alpha=0.45,
                linewidths=0, rasterized=True, zorder=2)
    axA.add_patch(Circle((Ct.real, Ct.imag), Rt, fill=False, ls="--", lw=1.7,
                         color="#1a1a1a", zorder=5))
    axA.scatter([Ct.real], [Ct.imag], marker="*", s=210, color="#111111",
                edgecolor="white", linewidth=0.8, zorder=14)
    axA.annotate("模板圆心 $C_t$", (Ct.real, Ct.imag), xytext=(-96, 38),
                 textcoords="offset points", fontsize=9, color="#111111",
                 arrowprops=dict(arrowstyle="-", lw=0.8, color="#111111"), zorder=15)

    # 抽稀的约束窗圆弧：每 10 个窗（5 s）画 1 个，并标出对应时刻
    show_idx = idx[::10]
    if idx[-1] not in show_idx:
        show_idx = np.append(show_idx, idx[-1])
    th = a0 + np.linspace(th_lo, th_hi, 140)
    for j, k in enumerate(show_idx):
        c, r = C_ti[k], R_ti[k]
        col = CMAP(norm(t_nodes[k]))
        axA.plot(c.real + r * np.cos(th), c.imag + r * np.sin(th),
                 color=col, lw=1.25, alpha=0.90, zorder=4,
                 label=lab_arc if j == 0 else None)

    # 圆心轨迹
    tx, ty, tt = C_ti[idx].real, C_ti[idx].imag, t_nodes[idx]
    _colored_line(axA, tx, ty, tt, norm, lw=2.8, zorder=11, halo=True)
    axA.scatter(tx, ty, c=tt, cmap=CMAP, norm=norm, s=24, edgecolor="white",
                linewidth=0.55, zorder=12)
    axA.scatter([tx[0]], [ty[0]], marker="o", s=100, facecolor="#1b9e77",
                edgecolor="white", linewidth=1.1, zorder=16)
    axA.scatter([tx[-1]], [ty[-1]], marker="s", s=85, facecolor="#d95f02",
                edgecolor="white", linewidth=1.1, zorder=16)

    # 圆心轨迹放大框
    pad = max(600.0, 0.35 * max(np.ptp(tx), np.ptp(ty)))
    axA.add_patch(Rectangle((tx.min() - pad, ty.min() - pad),
                            2 * pad + np.ptp(tx), 2 * pad + np.ptp(ty),
                            fill=False, ls=(0, (4, 3)), lw=1.1, ec="#444444", zorder=13))
    axA.text(tx.min() - pad, ty.max() + pad + 0.012 * Rt,
             "圆心轨迹（放大见右图 b）", fontsize=8.2, color="#333333", zorder=15)

    # 起点/终点标注（朝外放，不压轨迹）
    axA.annotate(f"起点 {t_nodes[k0]:.1f} s", (tx[0], ty[0]), xytext=(-78, -34),
                 textcoords="offset points", fontsize=8.4, color="#1b6e52",
                 arrowprops=dict(arrowstyle="->", lw=0.9, color="#1b9e77", shrinkA=0, shrinkB=5),
                 zorder=17, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85))
    axA.annotate(f"终点 {t_nodes[k1]:.1f} s", (tx[-1], ty[-1]), xytext=(30, 26),
                 textcoords="offset points", fontsize=8.4, color="#a1460a",
                 arrowprops=dict(arrowstyle="->", lw=0.9, color="#d95f02", shrinkA=0, shrinkB=5),
                 zorder=17, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85))

    # 坐标范围：包含点云与圆心轨迹，等比例（模板圆仅显示落在范围内的部分）
    allx = np.concatenate([pts.real, tx])
    ally = np.concatenate([pts.imag, ty])
    cx_mid = 0.5 * (allx.min() + allx.max())
    cy_mid = 0.5 * (ally.min() + ally.max())
    half = 0.53 * max(allx.max() - allx.min(), ally.max() - ally.min())
    axA.set_xlim(cx_mid - half, cx_mid + half)
    axA.set_ylim(cy_mid - half, cy_mid + half)
    axA.set_aspect("equal", adjustable="box")
    axA.set_xlabel("I (counts)"); axA.set_ylabel("Q (counts)")
    axA.set_title("(a) 全段点云散点（按时间着色）+ 模板圆 + 窗圆弧 + 圆心轨迹"
                  + ("" if gate_ok else "［门控未通过：退回无约束 LM］"), fontsize=10.2)
    axA.grid(alpha=0.22)
    handles = [
        Line2D([], [], color=CMAP(0.3), marker="o", ms=5, ls="", label="点云（按时间着色）"),
        Line2D([], [], color="#1a1a1a", ls="--", lw=1.6,
               label="模板圆（全部点拟合）" if gate_ok else "模板圆（门控未通过，仅供参考）"),
        Line2D([], [], color="none", marker="*", mfc="#111111", mec="white", ms=12,
               label="模板圆心 $C_t$"),
        Line2D([], [], color=CMAP(0.55), lw=1.5, label=lab_arc),
        Line2D([], [], color="#333333", lw=2.6, marker="o", ms=4.5, mfc="white",
               label=lab_traj),
        Line2D([], [], color="none", marker="o", mfc="#1b9e77", mec="white", ms=9,
               label="起点"),
        Line2D([], [], color="none", marker="s", mfc="#d95f02", mec="white", ms=9,
               label="终点"),
    ]
    axA.legend(handles=handles, loc="lower left", fontsize=7.6, framealpha=0.92,
               borderpad=0.55, labelspacing=0.45)

    # ---------------- (b) 圆心偏离轨迹（放大） ----------------
    dx_ti = (C_ti[idx].real - Ct.real) / Rt * 100
    dy_ti = (C_ti[idx].imag - Ct.imag) / Rt * 100
    lim = max(5.0, 1.50 * np.nanmax(np.abs(np.concatenate([dx_ti, dy_ti]))))
    _colored_line(axB, dx_ti, dy_ti, tt, norm, lw=2.6, zorder=6, halo=True)
    axB.scatter(dx_ti, dy_ti, c=tt, cmap=CMAP, norm=norm, s=36, edgecolor="white",
                linewidth=0.6, zorder=7)
    # 每 5 s 的窗用大一点的圈强调一下（不额外标注）
    big = (idx % 10 == 0)
    axB.scatter(dx_ti[big], dy_ti[big], s=70, facecolors="none", edgecolors="#222222",
                linewidth=0.6, alpha=0.5, zorder=8)
    axB.scatter([0], [0], marker="*", s=210, color="#111111", edgecolor="white",
                linewidth=0.8, zorder=10)
    dx_lm = (C_lm.real - Ct.real) / Rt * 100
    dy_lm = (C_lm.imag - Ct.imag) / Rt * 100
    inside = np.isfinite(dx_lm) & (np.abs(dx_lm) <= lim) & (np.abs(dy_lm) <= lim)
    axB.scatter(dx_lm[inside], dy_lm[inside], marker="x", s=28, color="#8f8f8f",
                linewidth=0.9, alpha=0.85, zorder=5,
                label=f"无约束 LM 圆心（落在范围内 {int(inside.sum())}/{int(np.isfinite(dx_lm).sum())} 窗）")
    axB.add_patch(Rectangle((-KC * 100, -KC * 100), 2 * KC * 100, 2 * KC * 100, fill=False,
                            ls=":", lw=1.3, color="#1f77b4", zorder=3))
    axB.text(-lim * 0.96, lim * 0.95, f"蓝色点线框：紧约束尺度 $\\kappa_C$={KC*100:.0f}% $R_t$",
             ha="left", va="top", fontsize=7.6, color="#1f77b4", zorder=4,
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.80))

    # 起终点 + 每 5 s 时间标注（放在相对轨迹中心的外侧）
    mx, my = float(np.mean(dx_ti)), float(np.mean(dy_ti))
    axB.scatter([dx_ti[0]], [dy_ti[0]], marker="o", s=85, facecolor="#1b9e77",
                edgecolor="white", linewidth=1.0, zorder=11)
    axB.scatter([dx_ti[-1]], [dy_ti[-1]], marker="s", s=75, facecolor="#d95f02",
                edgecolor="white", linewidth=1.0, zorder=11)
    _outward_label(axB, dx_ti[0], dy_ti[0], f"起点 {t_nodes[k0]:.1f}s", mx, my, lim,
                   color="#1b6e52", fs=7.8, dist=0.15, arrow_color="#1b9e77")
    _outward_label(axB, dx_ti[-1], dy_ti[-1], f"终点 {t_nodes[k1]:.1f}s", mx, my, lim,
                   color="#a1460a", fs=7.8, dist=0.15, arrow_color="#d95f02")
    for n_i, k in enumerate(idx):
        if k % 10 == 0 and k not in (k0, k1) and abs(k - k1) > 3 and abs(k - k0) > 3:
            _outward_label(axB, dx_ti[n_i], dy_ti[n_i], f"{t_nodes[k]:.0f}s", mx, my, lim,
                           color="#101010", fs=7.5, dist=0.12)
    axB.set_xlim(-lim, lim); axB.set_ylim(-lim, lim)
    axB.set_aspect("equal", adjustable="box")
    axB.set_xlabel("$(C_x - C_{t,x})/R_t$ (%)"); axB.set_ylabel("$(C_y - C_{t,y})/R_t$ (%)")
    axB.set_title("(b) 圆心轨迹（相对模板圆心放大）：彩色=模板约束紧档，灰叉=无约束 LM"
                  if gate_ok else "(b) 圆心轨迹（相对模板圆心放大）：门控未通过，彩色/灰叉均为无约束 LM",
                  fontsize=9.6, pad=8)
    axB.grid(alpha=0.28)
    axB.legend(fontsize=7.0, loc="lower right", framealpha=0.90)

    # ---------------- (c) 偏离幅度随时间 ----------------
    YCAP = 300.0
    clip = lambda a: np.minimum(a, YCAP)
    axC.semilogy(t_nodes, clip(np.maximum(dC_lm, 1e-2)), color="#9a9a9a", lw=0.9, alpha=0.85,
                 label="无约束 LM：$|C-C_t|/R_t$")
    axC.semilogy(t_nodes, clip(np.maximum(dR_lm, 1e-2)), color="#9a9a9a", lw=0.9, alpha=0.55,
                 ls="--", label="无约束 LM：$|R-R_t|/R_t$")
    if gate_ok:
        axC.semilogy(t_nodes, np.maximum(dC_ti, 1e-2), color="#1f77b4", lw=1.7,
                     label="约束紧档：$|C-C_t|/R_t$")
        axC.semilogy(t_nodes, np.maximum(dR_ti, 1e-2), color="#d62728", lw=1.4, ls="--",
                     label="约束紧档：$|R-R_t|/R_t$")
    axC.axhline(KC * 100, color="#1f77b4", lw=0.8, ls=":", alpha=0.75)
    axC.axhline(KR * 100, color="#d62728", lw=0.8, ls=":", alpha=0.75)
    axC.text(0.3, KC * 100 * 1.12, f"$\\kappa_C$={KC*100:.0f}%", fontsize=7.2, color="#1f77b4")
    axC.text(0.3, KR * 100 * 1.12, f"$\\kappa_R$={KR*100:.0f}%", fontsize=7.2, color="#d62728")
    axC.set_xlabel("时间 / s（窗中心）"); axC.set_ylabel("偏离模板比例 (%，对数轴)")
    axC.set_title(f"(c) 约束前后偏离模板幅度随时间（纵轴截断于 {YCAP:.0f}%）"
                  + ("" if gate_ok else "［门控未通过］"), fontsize=9.6)
    axC.set_xlim(0, tmax)
    axC.set_ylim(0.1, YCAP * 1.25)
    axC.grid(alpha=0.28, which="both")
    axC.legend(fontsize=6.9, loc="upper right", framealpha=0.90)

    # 颜色条
    sm = cm.ScalarMappable(cmap=CMAP, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.055, 0.036, 0.30, 0.012])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("时间 (s)：点云、窗圆弧、圆心轨迹共用色标", fontsize=7.8)
    cb.ax.tick_params(labelsize=7.2)

    fig.suptitle(f"滑窗圆拟合与圆心轨迹：{path.name}  bin {chosen_bin}  ch{ch}"
                 f"（窗长 {args.win_s:g} s、步长 {args.step_s:g} s、共 {nw} 窗；"
                 f"模板残差 {tf['resid']*100:.1f}%、覆盖 {cov_t:.0f}°；"
                 f"紧约束 $\\kappa_C$={KC:g}, $\\kappa_R$={KR:g}"
                 + ("" if gate_ok else "；模板门控未通过，图中为无约束 LM") + "）",
                 fontsize=11.2 if gate_ok else 10.6, y=0.965)
    out_png = out_dir / f"center_track_{path.stem}.png"
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    print("saved", out_png)

    # 明文 CSV
    with open(out_dir / f"center_track_{path.stem}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "C_ti_x", "C_ti_y", "R_ti", "dC_ti_pct", "dR_ti_pct",
                    "C_lm_x", "C_lm_y", "R_lm", "dC_lm_pct", "dR_lm_pct"])
        for k in range(nw):
            w.writerow([f"{t_nodes[k]:.2f}",
                        f"{C_ti[k].real:.2f}" if np.isfinite(C_ti[k]) else "",
                        f"{C_ti[k].imag:.2f}" if np.isfinite(C_ti[k]) else "",
                        f"{R_ti[k]:.2f}" if np.isfinite(R_ti[k]) else "",
                        f"{dC_ti[k]:.3f}" if np.isfinite(dC_ti[k]) else "",
                        f"{dR_ti[k]:.3f}" if np.isfinite(dR_ti[k]) else "",
                        f"{C_lm[k].real:.2f}" if np.isfinite(C_lm[k]) else "",
                        f"{C_lm[k].imag:.2f}" if np.isfinite(C_lm[k]) else "",
                        f"{R_lm[k]:.2f}" if np.isfinite(R_lm[k]) else "",
                        f"{dC_lm[k]:.3f}" if np.isfinite(dC_lm[k]) else "",
                        f"{dR_lm[k]:.3f}" if np.isfinite(dR_lm[k]) else ""])




    # 元数据（供总览/汇总脚本自动发现）
    import json
    meta = {
        "file": path.name, "bin": int(chosen_bin), "ch": int(ch),
        "Ct_x": float(Ct.real), "Ct_y": float(Ct.imag), "Rt": float(Rt),
        "template_resid_pct": float(tf["resid"] * 100), "coverage_deg": float(cov_t),
        "gate_pass": bool(gate_ok), "n_windows": int(nw), "win_s": float(args.win_s),
        "step_s": float(args.step_s), "kc": KC, "kr": KR,
        "dC_ti_med_pct": float(np.nanmedian(dC_ti)), "dC_ti_max_pct": float(np.nanmax(dC_ti)),
        "dR_ti_med_pct": float(np.nanmedian(dR_ti)), "dR_ti_max_pct": float(np.nanmax(dR_ti)),
        "dC_lm_med_pct": float(np.nanmedian(dC_lm)), "dC_lm_max_pct": float(np.nanmax(dC_lm)),
        "n_frames": int(n), "points": int(len(pts)),
    }
    with open(out_dir / f"center_track_{path.stem}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

