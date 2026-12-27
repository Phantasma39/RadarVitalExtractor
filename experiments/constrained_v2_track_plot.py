"""批次 C（新约束实验）圆心轨迹图。

读取 constrained_v2_study 的 summary.json，对其中“门控通过”的文件，用与主实验
完全相同的模板/门控/约束逻辑，对代表通道重算 4 种约束方法（不含无约束 LM 的散点，
仅在统计里列出）的 43 个窗圆心轨迹，输出：
  - overview_tracks_v2.png : 8 个门控文件 × 4 种约束 的轨迹总览（归一化到 R_t 的 %）
  - track_v2_<stem>.png    : 单文件详图（4 条轨迹 + 点云/模板圆 + 偏离与步长曲线）
  - track_stats_v2.csv     : 逐文件轨迹统计（净位移、路径长度、最大偏离、步长 p90 等）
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
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import numpy as np

import config as cfg
import circle_fit_study as cfs
import circle_template_fit as ctf
import template_constrained_study as tcs
import constrained_v2_study as cv2

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = _PROJECT_ROOT / "outputs" / "constrained_v2_study"
OUT = _PROJECT_ROOT / "outputs" / "constrained_v2_track"
CMAP = plt.get_cmap("viridis")
METHODS = ["old_tight", "v2_side", "v2_temp", "v2_both"]
NEW_METHODS = ["v2_side", "v2_temp", "v2_both"]
ALL_FIT = ["lm"] + METHODS


def fit_series_one_channel(zc, starts, win, tf, kt, capmax):
    """对单通道按主实验相同参数拟合 43 窗；返回 {method: (C, R)}。"""
    n = len(zc)
    nw = len(starts)
    Ct = tf["c"]
    Rt = float(tf["R"])
    eps = float(tf["resid"]) * Rt
    q_t = (float(Ct.real), float(Ct.imag), float(Rt))
    KC, KR = cv2.KC, cv2.KR

    segs, xs, ys, hps = [], [], [], []
    pts_full = zc[np.isfinite(zc)]
    hp_full = cv2.chord_halfplane(pts_full, 0j)
    for k, s0 in enumerate(starts):
        seg = zc[int(s0):int(s0) + win]
        seg = seg[np.isfinite(seg)]
        segs.append(seg)
        xs.append(np.ascontiguousarray(seg.real))
        ys.append(np.ascontiguousarray(seg.imag))
        hps.append(hp_full)

    nanC = np.full(nw, np.nan + 1j * np.nan)
    nanR = np.full(nw, np.nan)
    C = {m: nanC.copy() for m in ALL_FIT}
    R = {m: nanR.copy() for m in ALL_FIT}
    rms = {m: nanR.copy() for m in ALL_FIT}

    # ---- 无约束 LM（Kasa 初值）
    for k in range(nw):
        seg = segs[k]
        if len(seg) < 30:
            continue
        try:
            c0, r0 = cfs.fit_kasa(seg)
        except Exception:
            c0, r0 = complex(Ct), float(Rt)
        if not (np.isfinite(c0) and np.isfinite(r0) and r0 > 0):
            c0, r0 = complex(Ct), float(Rt)
        sol = cv2.fit_lm(xs[k], ys[k], (c0.real, c0.imag, r0), prior=None)
        C["lm"][k] = complex(sol[0], sol[1])
        R["lm"][k] = sol[2]
        rms["lm"][k] = cv2.window_rms(seg, C["lm"][k], R["lm"][k])

    # ---- old_tight / v2_side：逐窗独立，初值 [模板, lm]
    for m in ("old_tight", "v2_side"):
        for k in range(nw):
            seg = segs[k]
            if len(seg) < 30:
                continue
            prior = cv2.make_prior(Ct, Rt, eps, KC, KR, None, None)
            inits = [q_t]
            if np.isfinite(C["lm"][k]) and np.isfinite(R["lm"][k]):
                inits.append((C["lm"][k].real, C["lm"][k].imag, R["lm"][k]))
            hp = hps[k] if m == "v2_side" else None
            best = None
            for q0 in inits:
                sol = cv2.fit_lm(xs[k], ys[k], q0, prior=prior, halfplane=hp)
                if best is None or sol[3] < best[3]:
                    best = sol
            C[m][k] = complex(best[0], best[1])
            R[m][k] = best[2]
            rms[m][k] = cv2.window_rms(seg, C[m][k], R[m][k])

    # ---- v2_temp / v2_both：顺序，上一窗圆心作先验 + 硬上限
    for m, use_side in (("v2_temp", False), ("v2_both", True)):
        prev = None
        for k in range(nw):
            seg = segs[k]
            if len(seg) < 30:
                continue
            prior = cv2.make_prior(Ct, Rt, eps, KC, KR, kt if prev is not None else None, prev)
            inits = [q_t]
            if prev is not None:
                inits.append(prev)
            if np.isfinite(C["lm"][k]) and np.isfinite(R["lm"][k]):
                inits.append((C["lm"][k].real, C["lm"][k].imag, R["lm"][k]))
            hp = hps[k] if use_side else None
            cap = (prev[0], prev[1], capmax * Rt) if prev is not None else None
            best = None
            for q0 in inits:
                sol = cv2.fit_lm(xs[k], ys[k], q0, prior=prior, halfplane=hp, cap=cap)
                if best is None or sol[3] < best[3]:
                    best = sol
            C[m][k] = complex(best[0], best[1])
            R[m][k] = best[2]
            rms[m][k] = cv2.window_rms(seg, C[m][k], R[m][k])
            prev = (best[0], best[1], best[2])

    return C, R, rms


def traj_xy(C, Ct, Rt):
    """圆心相对模板圆心的归一化轨迹坐标（%R_t）。"""
    cx = (C.real - Ct.real) / Rt * 100.0
    cy = (C.imag - Ct.imag) / Rt * 100.0
    return cx, cy


def draw_series(ax, x, y, t, lim, lw=1.5, ms=2.2, alpha=1.0, colorbar_norm=(0, 25)):
    """按时间着色的轨迹折线（线段集合），起点绿圆、终点橙方块。"""
    pts = np.column_stack([x, y])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap=CMAP, norm=plt.Normalize(*colorbar_norm), linewidth=lw,
                        alpha=alpha, zorder=5)
    lc.set_array((t[:-1] + t[1:]) / 2.0)
    ax.add_collection(lc)
    ax.scatter(x, y, s=ms * ms, c=CMAP(plt.Normalize(*colorbar_norm)(t)), edgecolors="none",
               zorder=6)
    ax.scatter([x[0]], [y[0]], s=34, color="#2ca02c", edgecolors="white", linewidths=0.6,
               zorder=8)
    ax.scatter([x[-1]], [y[-1]], s=30, marker="s", color="#e6621f", edgecolors="white",
               linewidths=0.6, zorder=8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0, color="#888", lw=0.5, alpha=0.5)
    ax.axvline(0, color="#888", lw=0.5, alpha=0.5)
    # ±5% 先验尺度框
    for i in range(-1, 2, 2):
        pass
    ax.add_patch(Rectangle((-5, -5), 10, 10, fill=False, ec="#1f77b4", ls=":", lw=0.9, alpha=0.85))
    ax.scatter([0], [0], marker="*", s=42, color="#111111", zorder=9)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=6.5)


def circle_xy(c, R, npt=240):
    th = np.linspace(0, 2 * np.pi, npt)
    return c.real + R * np.cos(th), c.imag + R * np.sin(th)


def _view_from(pts, Ct, Rt, Cdict=None, Rdict=None, cap_mult=1.65):
    """坐标范围：全部点云 + 模板整圆（必要时含拟合圆），上限 Ct±cap_mult*Rt 防极端值压扁点云。"""
    xmin, xmax = float(pts.real.min()), float(pts.real.max())
    ymin, ymax = float(pts.imag.min()), float(pts.imag.max())
    # 模板整圆
    xmin = min(xmin, Ct.real - Rt); xmax = max(xmax, Ct.real + Rt)
    ymin = min(ymin, Ct.imag - Rt); ymax = max(ymax, Ct.imag + Rt)
    if Cdict is not None:
        for m in Cdict:
            C, R = Cdict[m], Rdict[m]
            ok = np.isfinite(C) & np.isfinite(R)
            if ok.any():
                # 用 5%~95% 分位的圆范围，避免个别异常大圆扩爆坐标轴
                lo = np.percentile((C[ok].real - np.abs(R[ok])), 5)
                hi = np.percentile((C[ok].real + np.abs(R[ok])), 95)
                ylo = np.percentile((C[ok].imag - np.abs(R[ok])), 5)
                yhi = np.percentile((C[ok].imag + np.abs(R[ok])), 95)
                xmin = min(xmin, lo); xmax = max(xmax, hi)
                ymin = min(ymin, ylo); ymax = max(ymax, yhi)
            # 圆心都放进来
            xmin = min(xmin, float(np.nanmin(C.real))); xmax = max(xmax, float(np.nanmax(C.real)))
            ymin = min(ymin, float(np.nanmin(C.imag))); ymax = max(ymax, float(np.nanmax(C.imag)))
    xcap_lo, xcap_hi = Ct.real - cap_mult * Rt, Ct.real + cap_mult * Rt
    ycap_lo, ycap_hi = Ct.imag - cap_mult * Rt, Ct.imag + cap_mult * Rt
    xmin = max(xmin, xcap_lo); xmax = min(xmax, xcap_hi)
    ymin = max(ymin, ycap_lo); ymax = min(ymax, ycap_hi)
    pad = 0.05 * max(xmax - xmin, ymax - ymin)
    return xmin - pad, xmax + pad, ymin - pad, ymax + pad


def plot_cloud_and_circles(ax, pts, Ct, Rt, C, R, t, lim_box, t_norm=(0, 25),
                           circle_alpha=0.62, circle_lw=0.75, point_size=3.0, point_alpha=0.42,
                           show_centers=True):
    """全部点云（灰）+ 模板整圆（黑虚线） + 每一窗的整个拟合圆（按时间着色）。"""
    ax.scatter(pts.real, pts.imag, s=point_size, alpha=point_alpha, color="#3c3c3c",
               edgecolors="none", rasterized=True, zorder=5)
    tx, ty = circle_xy(Ct, Rt)
    ax.plot(tx, ty, "--", color="#111111", lw=1.4, zorder=2)
    norm = plt.Normalize(*t_norm)
    ok = np.isfinite(C) & np.isfinite(R)
    for k in np.flatnonzero(ok):
        col = CMAP(norm(float(t[k])))
        cx, cy = circle_xy(C[k], float(R[k]))
        ax.plot(cx, cy, "-", color=col, lw=circle_lw, alpha=circle_alpha, zorder=3)
        if show_centers:
            ax.scatter([C[k].real], [C[k].imag], s=4.5, color=col, alpha=0.9, zorder=4,
                       edgecolors="none")
    ax.scatter([Ct.real], [Ct.imag], marker="*", s=70, color="#111111", zorder=6,
               edgecolors="white", linewidths=0.5)
    ax.set_xlim(lim_box[0], lim_box[1]); ax.set_ylim(lim_box[2], lim_box[3])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.22)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    summ = json.loads((BASE / "summary.json").read_text(encoding="utf-8"))
    cfgd = summ["config"]
    kt = cfgd["kT"]
    capmax = cfgd["cap"]
    files = cfgd["files"]
    per_file = {x["file"]: x for x in summ["per_file"]}
    gated_files = [f for f in files if per_file[f]["n_gate_channels"] > 0]
    print(f"seed={cfgd['seed']} 门控通过文件 {len(gated_files)}/{len(files)}；KT={kt:.4f} Cap={capmax:.4f}")

    # 每个文件：对所有门控通过通道拟合，取“旧紧约束最大偏离”处于中位者作代表通道
    results = []
    stats_rows = []
    for fn in gated_files:
        path = cfg.DATA_DIR / fn
        z, chosen_bin, warmup = ctf.load_file_selected(path, 25.0, 3)
        n, n_ch = z.shape
        win = int(round(4.0 * cfg.FRAME_RATE))
        step = int(round(0.5 * cfg.FRAME_RATE))
        starts = cfs.make_starts(n, win, step)
        t_nodes = (starts + (win - 1) / 2.0) / cfg.FRAME_RATE
        nw = len(starts)

        tpls = []
        for ch in range(n_ch):
            tf, cov, pts = tcs.template_of_channel(z[:, ch])
            arc_span = float(cfs.arc_span_deg(pts, tf["c"])) if tf is not None else np.nan
            origin_same = bool(tf is not None and cv2.side_ok(cv2.chord_halfplane(pts, 0j), tf["c"]))
            ok = (tf is not None) and (tf["resid"] <= cfgd["gate_resid"]) and (cov <= cfgd["gate_cov"]) \
                and np.isfinite(arc_span) and (arc_span >= cfgd["gate_arc_min"]) and origin_same
            tpls.append({"tf": tf, "cov": cov, "pts": pts, "gate": bool(ok), "arc_span": arc_span,
                         "origin_same": origin_same})
        cand = per_file[fn]["gate_channels"]
        if not cand:
            continue

        # 先对每个门控通道都拟合，记录 maxdev，再挑中位通道
        per_ch = []
        for ch in cand:
            tf = tpls[ch]["tf"]
            Ct, Rt = tf["c"], float(tf["R"])
            zc = z[:, ch].astype(np.complex128)
            C, R, rms = fit_series_one_channel(zc, starts, win, tf, kt, capmax)
            cx, cy = traj_xy(C["old_tight"], Ct, Rt)
            maxdev_old = float(np.nanmax(np.hypot(cx, cy)))
            per_ch.append({"ch": ch, "tf": tf, "C": C, "R": R, "maxdev_old": maxdev_old})
        per_ch_sorted = sorted(per_ch, key=lambda r: r["maxdev_old"])
        medmax = per_ch_sorted[len(per_ch_sorted) // 2]["maxdev_old"]
        rep = per_ch_sorted[len(per_ch_sorted) // 2]
        rep_ch = rep["ch"]
        tf = rep["tf"]
        Ct = tf["c"]
        Rt = float(tf["R"])
        C, R = rep["C"], rep["R"]
        print(f"{fn.replace('adc_data_Raw_','').replace('.bin',''):16s} bin{chosen_bin} ch{rep_ch:2d} gate={len(cand):2d}/12 "
              f"resid={tf['resid']*100:.1f}% cov={tpls[rep_ch]['cov']:.0f}° arc={tpls[rep_ch]['arc_span']:.0f}° "
              f"med_maxdev={medmax:.0f}%")
        rec = {"fn": fn, "bin": chosen_bin, "ch": rep_ch, "t": t_nodes, "Ct": Ct, "Rt": Rt,
               "C": C, "R": R, "pts": tpls[rep_ch]["pts"], "zc": z[:, rep_ch].astype(np.complex128),
               "gate_channels": cand, "resid": tf["resid"], "cov": tpls[rep_ch]["cov"],
               "arc": tpls[rep_ch]["arc_span"]}
        for m in ALL_FIT:
            cx, cy = traj_xy(C[m], Ct, Rt)
            good = np.isfinite(cx)
            st = np.abs(np.diff(C[m])) / Rt * 100.0
            st = st[np.isfinite(st)]
            net = float(abs(C[m][-1] - C[m][0]) / Rt * 100.0) if good[-1] and good[0] else np.nan
            path_len = float(np.nansum(np.abs(np.diff(C[m]))) / Rt * 100.0)
            maxdev = float(np.nanmax(np.hypot(cx, cy)))
            step_p90 = float(np.percentile(st, 90)) if len(st) else np.nan
            step_max = float(np.max(st)) if len(st) else np.nan
            rec.setdefault("stats", {})[m] = {"net": net, "path": path_len, "maxdev": maxdev,
                                              "step_p90": step_p90, "step_max": step_max}
            if m in METHODS:
                stats_rows.append({
                    "file": fn, "ch": rep_ch, "bin": chosen_bin, "method": m,
                    "net_pct": round(net, 2), "path_pct": round(path_len, 2),
                    "maxdev_pct": round(maxdev, 2), "step_p90_pct": round(step_p90, 2),
                    "step_max_pct": round(step_max, 2),
                })
        # 文件级（门控通道中位）的 maxdev，用于对比代表通道是否离谱
        med_ch = per_ch_sorted[len(per_ch_sorted) // 2]
        rec["med_maxdev_old"] = med_ch["maxdev_old"]
        results.append(rec)

    with open(OUT / "track_stats_v2.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats_rows[0].keys()))
        w.writeheader()
        w.writerows(stats_rows)

    # ---------------- 总览图：8 行文件 × 2 列（旧紧约束 vs 双新约束）：点云+整圆 ----------------
    nrow = len(results)
    cols_ov = ["old_tight", "v2_both"]
    fig, axes = plt.subplots(nrow, len(cols_ov), figsize=(4.3 * len(cols_ov) + 1.5, 3.9 * nrow + 0.9),
                             constrained_layout=True)
    if nrow == 1:
        axes = np.array([axes])
    for i, rec in enumerate(results):
        Ct, Rt, t = rec["Ct"], rec["Rt"], rec["t"]
        pts = rec["pts"]
        box = _view_from(pts, Ct, Rt, rec["C"], rec["R"])
        for j, m in enumerate(cols_ov):
            ax = axes[i, j]
            plot_cloud_and_circles(ax, pts, Ct, Rt, rec["C"][m], rec["R"][m], t, box)
            st = rec["stats"][m]
            short = rec["fn"].replace("adc_data_Raw_", "").replace(".bin", "")
            if j == 0:
                ax.set_title(f"{short} · bin{rec['bin']} ch{rec['ch']} · 门控 {len(rec['gate_channels'])}/12\n"
                             f"模板残差 {rec['resid']*100:.1f}% · 覆盖 {rec['cov']:.0f}° · 弧跨 {rec['arc']:.0f}°",
                             fontsize=7.0, pad=2.5)
                ax.set_ylabel(cv2.NICE[m] + "\nQ", fontsize=7.0)
            else:
                ax.set_title(f"{cv2.NICE[m]}（最大偏离 {st['maxdev']:.0f}% · 步长p90 {st['step_p90']:.1f}%）",
                             fontsize=7.0, pad=2.5)
            ax.tick_params(labelsize=6.0)
            if i == nrow - 1:
                ax.set_xlabel("I", fontsize=7.0)
        # 每个文件在左图右下角注明方法名（左列）
        axes[i, 0].text(0.02, 0.02, cv2.NICE["old_tight"], transform=axes[i, 0].transAxes,
                        fontsize=6.4, color="#333", bbox=dict(fc="white", ec="none", alpha=0.65, pad=1.0))
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 25))
    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.014, pad=0.01)
    cb.set_label("窗中心时刻 (s)", fontsize=8)
    fig.suptitle("批次 C 新约束实验：全部窗的拟合整圆（按时间着色）+ 整段点云（灰点，全部）+ 模板圆（黑虚线，星=模板圆心）\n"
                 "每行 1 个门控通过文件的代表通道；左=旧模板紧约束，右=双新约束；圆超出坐标范围的部分被画布裁掉",
                 fontsize=9.4)
    fig.savefig(OUT / "overview_tracks_v2.png", dpi=125)
    plt.close(fig)

    # ---------------- 单文件详图 ----------------
    for rec in results:
        fn = rec["fn"]
        Ct, Rt, t = rec["Ct"], rec["Rt"], rec["t"]
        pts = rec["pts"]
        short = fn.replace("adc_data_Raw_", "").replace(".bin", "")
        fig = plt.figure(figsize=(15.2, 10.6), constrained_layout=True)
        gs = fig.add_gridspec(2, 4, height_ratios=[1.12, 1.0])
        box = _view_from(pts, Ct, Rt, rec["C"], rec["R"])

        # 第一行：4 种约束方法，各自全部点云 + 模板整圆 + 43 个完整拟合圆
        axs_top = []
        for j, m in enumerate(METHODS):
            ax = fig.add_subplot(gs[0, j])
            axs_top.append(ax)
            plot_cloud_and_circles(ax, pts, Ct, Rt, rec["C"][m], rec["R"][m], t, box)
            st = rec["stats"][m]
            ax.set_title(f"{cv2.NICE[m]}\n最大偏离 {st['maxdev']:.1f}% · 步长p90 {st['step_p90']:.1f}% · 净位移 {st['net']:.1f}%",
                         fontsize=8.2, pad=3)
            if j == 0:
                ax.set_ylabel("Q", fontsize=8)
            ax.set_xlabel("I", fontsize=8)
            ax.tick_params(labelsize=7)
        sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 25))
        cb = fig.colorbar(sm, ax=axs_top, fraction=0.018, pad=0.008)
        cb.set_label("窗中心时刻 (s)", fontsize=7.5)

        # 第二行左：选一个窗（4 种方法圆心分歧最大的窗），画窗内全部点 + 4 种拟合整圆 + 模板
        ks = range(len(t))
        spread = []
        for k in ks:
            pts_k = [rec["C"][m][k] for m in METHODS if np.isfinite(rec["C"][m][k])]
            if len(pts_k) >= 2:
                pp = np.array(pts_k)
                spread.append((float(np.ptp(pp.real) + np.ptp(pp.imag)), k))
        sel_k = max(spread)[1] if spread else len(t) // 2
        seg = pts[np.searchsorted(t, 0)]  # placeholder not used
        # 重新取该窗的点（用原点云时间顺序裁剪：窗中心 t_nodes 对应 starts+win/2）
        win = int(round(4.0 * cfg.FRAME_RATE))
        k0 = int(round((t[sel_k] - (win - 1) / 2.0) * cfg.FRAME_RATE / cfg.FRAME_RATE * cfg.FRAME_RATE) + 0)
        # 由窗中心时刻反推起始帧：t_nodes = (starts + (win-1)/2)/FRAMERATE
        s0 = int(round(t[sel_k] * cfg.FRAME_RATE - (win - 1) / 2.0))
        seg = pts_raw = None  # placeholder
        # 点云 pts 是整段 zc 去 NaN 后的数组；这里按原始时间轴重新按索引取不可行，改为用保存的 zc
        rec_zc = rec.get("zc")
        if rec_zc is not None:
            seg = rec_zc[s0:s0 + win]
            seg = seg[np.isfinite(seg)]

        ax0 = fig.add_subplot(gs[1, 0:2])
        if seg is not None and len(seg):
            # 视图：窗内全部点 + 4 种方法完整圆 + 模板圆（允许整圆都在画布内）
            xmin, xmax = float(seg.real.min()), float(seg.real.max())
            ymin, ymax = float(seg.imag.min()), float(seg.imag.max())
            xmin = min(xmin, Ct.real - Rt); xmax = max(xmax, Ct.real + Rt)
            ymin = min(ymin, Ct.imag - Rt); ymax = max(ymax, Ct.imag + Rt)
            for m in METHODS:
                c, r = rec["C"][m][sel_k], rec["R"][m][sel_k]
                if np.isfinite(c) and np.isfinite(r):
                    xmin = min(xmin, c.real - r); xmax = max(xmax, c.real + r)
                    ymin = min(ymin, c.imag - r); ymax = max(ymax, c.imag + r)
            pad = 0.05 * max(xmax - xmin, ymax - ymin)
            tx, ty = circle_xy(Ct, Rt)
            ax0.plot(tx, ty, "--", color="#111111", lw=1.3, label="模板圆", zorder=2)
            for j, m in enumerate(METHODS):
                c, r = rec["C"][m][sel_k], rec["R"][m][sel_k]
                if np.isfinite(c) and np.isfinite(r):
                    cx, cy = circle_xy(c, float(r))
                    col = plt.get_cmap("tab10")(j)
                    ax0.plot(cx, cy, "-", color=col, lw=1.6, label=f"{cv2.NICE[m]} (R={r:.0f})", zorder=3)
                    ax0.scatter([c.real], [c.imag], marker="x", s=46, color=col, zorder=7,
                                edgecolors="white", linewidths=0.5)
            ax0.scatter(seg.real, seg.imag, s=9, alpha=0.55, color="#222222", edgecolors="none",
                        zorder=5, label="该窗全部点")
            ax0.set_xlim(xmin - pad, xmax + pad)
            ax0.set_ylim(ymin - pad, ymax + pad)
            ax0.set_aspect("equal", adjustable="box")
            ax0.set_xlabel("I"); ax0.set_ylabel("Q")
            ax0.set_title(f"窗中心 t={t[sel_k]:.1f} s：窗内全部点（黑点）+ 4 种方法的完整拟合圆（分歧最大窗）\n"
                          f"×=各方法圆心；黑虚线=模板圆", fontsize=8.3)
            ax0.legend(fontsize=6.3, loc="best")
            ax0.grid(alpha=0.25)
        else:
            ax0.text(0.5, 0.5, "该窗点云不可用", ha="center", va="center", transform=ax0.transAxes)

        # 第二行右：偏离幅度随时间（4 种方法）
        ax1 = fig.add_subplot(gs[1, 2:4])
        for j, m in enumerate(METHODS):
            cx, cy = traj_xy(rec["C"][m], Ct, Rt)
            ax1.plot(t, np.hypot(cx, cy), "-", lw=1.2, color=plt.get_cmap("tab10")(j),
                     label=cv2.NICE[m])
        ax1.set_xlabel("窗中心时刻 (s)"); ax1.set_ylabel("|C窗 − C模板| / R模板 (%)")
        ax1.set_title("窗圆心相对模板圆心的偏离幅度", fontsize=8.5)
        ax1.grid(alpha=0.3); ax1.legend(fontsize=6.8, ncol=2)

        fig.suptitle(f"批次 C 新约束 · {short} · bin{rec['bin']} ch{rec['ch']} · 门控 {len(rec['gate_channels'])}/12 · "
                     f"模板残差 {rec['resid']*100:.1f}% · 覆盖 {rec['cov']:.0f}° · 弧跨 {rec['arc']:.0f}°（seed={cfgd['seed']}，4 s 窗 / 0.5 s 步长，共 {len(t)} 窗）",
                     fontsize=10.5)
        fig.savefig(OUT / f"track_v2_{Path(fn).stem}.png", dpi=140)
        plt.close(fig)

    # 总览 CSV / json 用于复核
    print("\n轨迹统计（代表通道，%R_t）：")
    print(f"{'file':18s} {'method':10s} {'net':>8s} {'path':>8s} {'maxdev':>8s} {'p90步':>8s} {'max步':>10s}")
    for r in stats_rows:
        print(f"{r['file'].replace('adc_data_Raw_', '').replace('.bin', ''):18s} {r['method']:10s} {r['net_pct']:8.1f} {r['path_pct']:8.0f} "
              f"{r['maxdev_pct']:8.1f} {r['step_p90_pct']:8.2f} {r['step_max_pct']:10.1f}")
    print(f"\n输出: {OUT}  耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
