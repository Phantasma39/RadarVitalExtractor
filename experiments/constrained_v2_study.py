"""约束 v2 实验（模板先验 + 同侧硬约束 + 相邻窗平滑/限幅 先验）。

新加两条约束（接续 template_constrained_study 的模板先验）：
  1) 同侧约束（硬）：窗内散点云的主轴弦把平面分为两侧；拟合圆心必须与模板圆心 C_t
     （归一化散点图的坐标原点）在弦的同一侧 —— 防止曲率方向拟合反。
     每窗用 PCA 主轴 1%/99% 分位点作弦端点，约束 n·(c−a) ≥ 0（n 指向 C_t 一侧）；
     在 LM 迭代中用投影强制满足。
  2) 时间约束（软先验 + 硬上限）：当前窗圆心不能离上一窗拟合圆心太远。
     经验值取自上一个逐点实验（outputs/step_fit_study/step_series_tql56.npz，
     模板约束轨迹、步长 0.5 s 的结果）：
        κ_T  = p90(|C[k+125]−C[k]|/R_t)  （软先验尺度）
        Cap  = max(|C[k+125]−C[k]|/R_t)  （单步硬上限）
     软先验与模板先验同结构、同量纲；硬上限用投影把当前圆心限制在以上一窗圆心为心、
     半径 Cap·R_t 的圆内。

方法（每文件 12 通道、选门/窗口/门控沿用旧实验）：
  raw, mean, lm           : 旧基线
  old_tight               : 旧模板先验紧约束（κC=0.05, κR=0.15），无新约束
  v2_side                 : old_tight + 同侧硬约束
  v2_temp                 : old_tight + 时间先验（软 κT + 硬 Cap）
  v2_both                 : old_tight + 同侧 + 时间
门控不通过的通道：各约束方法回退无约束 LM（applied=False），与旧实验一致。

用法：
  .venv/Scripts/python.exe experiments/constrained_v2_study.py --n 20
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
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

import config as cfg
import floor_subtract_study as fss
import iq_constellation as iqc
import circle_fit_study as cfs
import circle_template_fit as ctf
import template_constrained_study as tcs

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

KC, KR = 0.05, 0.15
METHODS = ["raw", "mean", "lm", "old_tight", "v2_side", "v2_temp", "v2_both"]
CONSTR = ["old_tight", "v2_side", "v2_temp", "v2_both"]
NICE = {
    "raw": "原始相位", "mean": "减全局均值", "lm": "无约束 LM",
    "old_tight": "旧模板紧约束", "v2_side": "+同侧", "v2_temp": "+时间", "v2_both": "双新约束",
}
COLORS = {
    "raw": "#8c8c8c", "mean": "#bdbdbd", "lm": "#ff7f0e",
    "old_tight": "#9467bd", "v2_side": "#2ca02c", "v2_temp": "#17becf", "v2_both": "#1f77b4",
}
STEP_SERIES = _PROJECT_ROOT / "outputs" / "step_fit_study" / "step_series_tql56.npz"


# ------------------------------------------------------------------ 时间常数
def empirical_scales(step_s: float):
    """从上一实验（逐点滑窗、4 s 窗、模板约束）的经验位移取时间约束常数。"""
    d = np.load(STEP_SERIES)
    C = d["C_tmpl_tight"]
    Rt = float(d["Rt"])
    dt_step = 4.0 / 1000.0  # 上一个实验步长 1 点 = 4 ms
    h = int(round(step_s / dt_step))
    disp = np.abs(C[h:] - C[:-h]) / Rt * 100.0
    kt = float(np.percentile(disp, 90)) / 100.0
    cap = float(np.max(disp)) / 100.0
    return kt, cap, dict(n=int(len(disp)), median_pct=float(np.median(disp)),
                         p90_pct=float(np.percentile(disp, 90)), max_pct=float(np.max(disp)))


# ------------------------------------------------------------------ 快速 LM
def make_prior(Ct: complex, Rt: float, eps: float, kc: float, kr: float,
               kT: float | None = None, prev=None):
    """返回 prior=(Ctx,Cty,Rt, ac,aT,aR, Px,Py)；aT=0 表示没有时间先验。"""
    ac = eps / (kc * Rt)
    aR = eps / (kr * Rt)
    if kT is not None and prev is not None:
        aT = eps / (kT * Rt)
        Px, Py = float(prev[0]), float(prev[1])
    else:
        aT = 0.0
        Px = Py = 0.0
    return (float(Ct.real), float(Ct.imag), float(Rt), float(ac), float(aT), float(aR), Px, Py)


def fit_lm(x: np.ndarray, y: np.ndarray, q0, prior=None, halfplane=None, cap=None,
           max_iter: int = 45):
    """几何圆拟合快速 LM。

    prior: (Ctx,Cty,Rt,ac,aT,aR,Px,Py)
       目标 Σ(|p−c|−R)² + ac²|c−Ct|² + aT²|c−P|² + aR²(R−Rt)²
    halfplane: (nx,ny,ax,ay) 约束 n·(c−a)≥0（同侧约束）
    cap: (Px,Py,dmax) 约束 |c−P|≤dmax（时间硬上限）
    """
    cx, cy, R = float(q0[0]), float(q0[1]), float(q0[2])
    Ctx = Cty = Rtp = ac = aT = aR = Px = Py = 0.0
    if prior is not None:
        Ctx, Cty, Rtp, ac, aT, aR, Px, Py = prior

    def project(cxx, cyy):
        for _ in range(6):
            moved = False
            if halfplane is not None:
                nx, ny, ax, ay = halfplane
                g = nx * (cxx - ax) + ny * (cyy - ay)
                if g < 0.0:
                    cxx -= g * nx
                    cyy -= g * ny
                    moved = True
            if cap is not None:
                Px2, Py2, dm = cap
                dx = cxx - Px2
                dy = cyy - Py2
                dd = float(np.hypot(dx, dy))
                if dd > dm and dd > 0:
                    cxx = Px2 + dx / dd * dm
                    cyy = Py2 + dy / dd * dm
                    moved = True
            if not moved:
                break
        return cxx, cyy

    def cost(cxx, cyy, Rr):
        dx = x - cxx
        dy = y - cyy
        rr = np.sqrt(dx * dx + dy * dy) - Rr
        J = float(rr @ rr)
        if prior is not None:
            if ac:
                J += ac * ac * ((cxx - Ctx) ** 2 + (cyy - Cty) ** 2)
            if aT:
                J += aT * aT * ((cxx - Px) ** 2 + (cyy - Py) ** 2)
            if aR:
                J += aR * aR * (Rr - Rtp) ** 2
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
            if ac:
                H[0, 0] += ac * ac; H[1, 1] += ac * ac
                g[0] += ac * ac * (cx - Ctx); g[1] += ac * ac * (cy - Cty)
            if aT:
                H[0, 0] += aT * aT; H[1, 1] += aT * aT
                g[0] += aT * aT * (cx - Px); g[1] += aT * aT * (cy - Py)
            if aR:
                H[2, 2] += aR * aR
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
            ncx, ncy = project(ncx, ncy)
            nc = cost(ncx, ncy, nR)
            if nc <= c0:
                stepn = max(abs(ncx - cx), abs(ncy - cy), abs(nR - R)) / max(1.0, abs(R))
                rel = c0 - nc
                cx, cy, R = ncx, ncy, nR
                c0 = nc
                lam = max(lam * 0.3, 1e-12)
                accepted = True
                if rel <= 1e-12 * max(1.0, abs(c0)) or stepn <= 1e-9:
                    return cx, cy, R, c0, nit
                break
            lam = min(lam * 10, 1e12)
        if not accepted:
            break
    return cx, cy, R, c0, nit


# ------------------------------------------------------------------ 几何约束工具
def chord_halfplane(seg: np.ndarray, ref: complex, q: float = 0.01):
    """窗内点云主轴弦：返回 (nx,ny,ax,ay) 使 n·(c−a)≥0 即与 ref 同侧。"""
    m = seg.mean()
    u = seg - m
    M = np.column_stack([u.real, u.imag])
    Vt = np.linalg.svd(M, full_matrices=False)[2]
    t = M @ Vt[0]
    idx = np.argsort(t)
    n = len(seg)
    a = seg[idx[int(q * n)]]
    b = seg[idx[min(int((1 - q) * n) - 1, n - 1)]]
    d = b - a
    L = abs(d)
    if L <= 0:
        return None
    s_ref = float(np.imag(np.conj(d) * (ref - a)))
    if abs(s_ref) < 1e-12:
        return None
    sg = 1.0 if s_ref > 0 else -1.0
    nx = sg * (-d.imag) / L
    ny = sg * (d.real) / L
    return (float(nx), float(ny), float(a.real), float(a.imag))


def side_ok(hp, c: complex) -> bool:
    if hp is None:
        return True
    nx, ny, ax, ay = hp
    return nx * (c.real - ax) + ny * (c.imag - ay) >= -1e-9


# ------------------------------------------------------------------ 单文件
def window_rms(seg: np.ndarray, c: complex, R: float) -> float:
    if not (np.isfinite(c) and np.isfinite(R)):
        return np.nan
    return float(np.sqrt(np.mean((np.abs(seg - c) - R) ** 2)))


def process_file(path: Path, args, out_dir: Path, kt: float, capmax: float):
    t0 = time.time()
    z, chosen_bin, warmup = ctf.load_file_selected(path, args.center_cm, args.half_width)
    n, n_ch = z.shape
    win = int(round(args.win_s * cfg.FRAME_RATE))
    step = int(round(args.step_s * cfg.FRAME_RATE))
    starts = cfs.make_starts(n, win, step)
    t_nodes = starts + (win - 1) / 2.0
    nw = len(starts)

    # 模板与门控：残差/覆盖/真实弧跨 + 模板圆心必须与真实坐标原点 (0,0) 在整段点云弦的同侧
    tpl = [None] * n_ch
    gate = np.zeros(n_ch, dtype=bool)
    for ch in range(n_ch):
        tf, cov, pts = tcs.template_of_channel(z[:, ch])
        arc_span = float(cfs.arc_span_deg(pts, tf["c"])) if tf is not None else np.nan
        origin_same = bool(tf is not None and side_ok(chord_halfplane(pts, 0j), tf["c"]))
        ok = (tf is not None) and (tf["resid"] <= args.gate_resid) and (cov <= args.gate_cov) \
            and np.isfinite(arc_span) and (arc_span >= args.gate_arc_min) and origin_same
        tpl[ch] = {"tf": tf, "cov": cov, "pts": pts, "gate": ok, "arc_span": arc_span,
                   "origin_same": origin_same}
        gate[ch] = ok
    n_gate = int(gate.sum())

    nanC = np.full((nw, n_ch), np.nan + 1j * np.nan)
    nanR = np.full((nw, n_ch), np.nan)
    C = {m: nanC.copy() for m in ["lm"] + CONSTR}
    R = {m: nanR.copy() for m in ["lm"] + CONSTR}
    rms = {m: nanR.copy() for m in ["lm"] + CONSTR}
    applied = {m: np.zeros((nw, n_ch), dtype=bool) for m in CONSTR}
    side_viol_old = 0
    side_win_total = 0
    cap_bind = 0
    step_total_both = 0

    for ch in range(n_ch):
        zc = z[:, ch].astype(np.complex128)
        tf = tpl[ch]["tf"]
        Ct = tf["c"] if tf is not None else (0.0 + 0.0j)
        Rt = float(tf["R"]) if tf is not None else 1.0
        eps_rel = float(tf["resid"]) if tf is not None else 0.1
        eps = eps_rel * Rt
        q_t = (float(Ct.real), float(Ct.imag), float(Rt))

        segs, xs, ys, hps = [], [], [], []
        # 整段散点图的弦（与模板门控同一把尺），法向指向真实坐标原点 (0,0)
        hp_full = chord_halfplane(tpl[ch]["pts"], 0j) if (gate[ch] and tpl[ch]["pts"] is not None) else None
        for k, s0 in enumerate(starts):
            seg = zc[int(s0):int(s0) + win]
            seg = seg[np.isfinite(seg)]
            segs.append(seg)
            xs.append(np.ascontiguousarray(seg.real))
            ys.append(np.ascontiguousarray(seg.imag))
            hps.append(hp_full)  # 所有窗共用整段散点图的弦；参考=真实原点 (0,0)

        # ---- lm 基线（无约束，Kasa 初值）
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
            sol = fit_lm(xs[k], ys[k], (c0.real, c0.imag, r0), prior=None)
            C["lm"][k, ch] = complex(sol[0], sol[1])
            R["lm"][k, ch] = sol[2]
            rms["lm"][k, ch] = window_rms(seg, C["lm"][k, ch], R["lm"][k, ch])

        if not gate[ch]:
            for m in CONSTR:
                C[m][:, ch] = C["lm"][:, ch]
                R[m][:, ch] = R["lm"][:, ch]
                rms[m][:, ch] = rms["lm"][:, ch]
            continue

        # ---- old_tight / v2_side：逐窗独立，初值 [模板, lm]
        for m in ("old_tight", "v2_side"):
            for k in range(nw):
                seg = segs[k]
                if len(seg) < 30:
                    continue
                prior = make_prior(Ct, Rt, eps, KC, KR, None, None)
                inits = [q_t]
                if np.isfinite(C["lm"][k, ch]) and np.isfinite(R["lm"][k, ch]):
                    inits.append((C["lm"][k, ch].real, C["lm"][k, ch].imag, R["lm"][k, ch]))
                hp = hps[k] if m == "v2_side" else None
                best = None
                for q0 in inits:
                    sol = fit_lm(xs[k], ys[k], q0, prior=prior, halfplane=hp)
                    if best is None or sol[3] < best[3]:
                        best = sol
                C[m][k, ch] = complex(best[0], best[1])
                R[m][k, ch] = best[2]
                rms[m][k, ch] = window_rms(seg, C[m][k, ch], R[m][k, ch])
                applied[m][k, ch] = True

        # ---- v2_temp / v2_both：顺序，上一窗圆心作先验 + 硬上限
        for m, use_side in (("v2_temp", False), ("v2_both", True)):
            prev = None
            for k in range(nw):
                seg = segs[k]
                if len(seg) < 30:
                    continue
                prior = make_prior(Ct, Rt, eps, KC, KR, kt if prev is not None else None, prev)
                inits = [q_t]
                if prev is not None:
                    inits.append(prev)
                if np.isfinite(C["lm"][k, ch]) and np.isfinite(R["lm"][k, ch]):
                    inits.append((C["lm"][k, ch].real, C["lm"][k, ch].imag, R["lm"][k, ch]))
                hp = hps[k] if use_side else None
                cap = (prev[0], prev[1], capmax * Rt) if prev is not None else None
                best = None
                for q0 in inits:
                    sol = fit_lm(xs[k], ys[k], q0, prior=prior, halfplane=hp, cap=cap)
                    if best is None or sol[3] < best[3]:
                        best = sol
                C[m][k, ch] = complex(best[0], best[1])
                R[m][k, ch] = best[2]
                rms[m][k, ch] = window_rms(seg, C[m][k, ch], R[m][k, ch])
                applied[m][k, ch] = True
                if prev is not None:
                    if m == "v2_both":
                        step_total_both += 1  # type: ignore
                        dd = abs(C[m][k, ch] - complex(prev[0], prev[1])) / Rt
                        if dd >= 0.999 * capmax:
                            cap_bind += 1  # type: ignore
                prev = (best[0], best[1], best[2])

        # ---- 同侧约束诊断（旧紧约束有多少窗在反侧）
        for k in range(nw):
            if np.isfinite(C["old_tight"][k, ch]):
                side_win_total += 1
                if not side_ok(hps[k], C["old_tight"][k, ch]):
                    side_viol_old += 1

    # ---------------- 位移序列与指标 ----------------
    disp = {}
    disp["raw"] = np.column_stack([cfs.phase_to_um(z[:, ch]) for ch in range(n_ch)])
    disp["mean"] = np.column_stack([cfs.phase_to_um(z[:, ch] - np.nanmean(z[:, ch]))
                                    for ch in range(n_ch)])

    def centers_to_disp(Cmat):
        D = np.full((n, n_ch), np.nan)
        for ch in range(n_ch):
            ct = cfs.centers_series(Cmat[:, ch], t_nodes, n)
            D[:, ch] = cfs.phase_to_um(z[:, ch] - ct)
        return D

    for m in ["lm"] + CONSTR:
        disp[m] = centers_to_disp(C[m])

    metrics_rows = []
    for m in METHODS:
        ch_rows = [fss.channel_metrics(disp[m][:, ch]) for ch in range(n_ch)]
        rows = [r for r in ch_rows if r]
        agg_all = fss.aggregate_metrics(rows) if rows else {}
        rows_g = [r for ch, r in enumerate(ch_rows) if gate[ch] and r]
        agg_g = fss.aggregate_metrics(rows_g) if rows_g else {}
        for scope, agg, nch in [("all", agg_all, n_ch), ("gated", agg_g, len(rows_g))]:
            if not agg:
                continue
            row = {"file": path.name, "method": m, "scope": scope, "n_channels": nch}
            for k, val in agg.items():
                row[k] = round(float(val), 4)
            metrics_rows.append(row)

    # ---------------- 窗口统计 ----------------
    win_rows = []
    for m in ["lm"] + CONSTR:
        Cm = C[m]; Rm = R[m]; rmsm = rms[m]
        dC_all, dR_all, ratio_all, step_all = [], [], [], []
        appl = 0
        for ch in range(n_ch):
            if not gate[ch]:
                continue
            Ct, Rt = tpl[ch]["tf"]["c"], float(tpl[ch]["tf"]["R"])
            ok = np.isfinite(Cm[:, ch]) & np.isfinite(Rm[:, ch])
            if not ok.any():
                continue
            if m in CONSTR:
                appl += int(applied[m][:, ch].sum())
            dC_all.append(np.abs(Cm[ok, ch] - Ct) / Rt)
            dR_all.append(np.abs(Rm[ok, ch] - Rt) / Rt)
            okr = ok & np.isfinite(rms["lm"][:, ch]) & (rms["lm"][:, ch] > 0)
            if okr.any():
                ratio_all.append(rmsm[okr, ch] / rms["lm"][okr, ch])
            # 相邻窗（0.5s）位移
            okstep = ok[1:] & ok[:-1]
            if okstep.any():
                step_all.append(np.abs(Cm[1:, ch][okstep] - Cm[:-1, ch][okstep]) / Rt)
        dC = np.concatenate(dC_all) if dC_all else np.array([np.nan])
        dR = np.concatenate(dR_all) if dR_all else np.array([np.nan])
        ratio = np.concatenate(ratio_all) if ratio_all else np.array([np.nan])
        step = np.concatenate(step_all) if step_all else np.array([np.nan])
        win_rows.append({
            "file": path.name, "method": m,
            "n_gate_channels": n_gate,
            "n_windows_gate_ch": int(len(dC)),
            "applied_windows": int(appl),
            "dC_pct_med": float(np.nanmedian(dC) * 100),
            "dC_pct_p90": float(np.nanpercentile(dC, 90) * 100),
            "dR_pct_med": float(np.nanmedian(dR) * 100),
            "dR_pct_p90": float(np.nanpercentile(dR, 90) * 100),
            "frac_within_10pct": float(np.mean((dC <= 0.10) & (dR <= 0.10))) if len(dC) else np.nan,
            "resid_ratio_med": float(np.nanmedian(ratio)),
            "resid_ratio_p90": float(np.nanpercentile(ratio, 90)),
            "step_pct_med": float(np.nanmedian(step) * 100),
            "step_pct_p90": float(np.nanpercentile(step, 90) * 100),
            "step_pct_max": float(np.nanmax(step) * 100),
            "frac_step_gt_10pct": float(np.mean(step > 0.10)) if len(step) else np.nan,
        })

    # ---------------- 门控通道表（含全局原点侧向体检） ----------------
    gate_rows = []
    for ch in range(n_ch):
        tf, cov = tpl[ch]["tf"], tpl[ch]["cov"]
        row = {
            "file": path.name, "ch": ch, "bin": chosen_bin,
            "R_t": round(float(tf["R"]), 2), "cx_t": round(float(tf["c"].real), 2),
            "cy_t": round(float(tf["c"].imag), 2),
            "template_resid_pct": round(float(tf["resid"] * 100), 2),
            "coverage_deg": round(float(cov), 1),
            "arc_span_deg": round(float(tpl[ch]["arc_span"]), 1),
            "origin_same_side": int(tpl[ch]["origin_same"]),
            "gate_pass": int(gate[ch]),
        }
        # 整段点云的弦：模板圆心与全局 (0,0) 是否同侧
        hp_full = chord_halfplane(tpl[ch]["pts"], tf["c"])
        row["global0_same_side_as_Ct"] = int(side_ok(hp_full, 0j))
        gate_rows.append(row)

    info = {
        "file": path.name, "warmup": warmup, "bin": chosen_bin, "frames": n,
        "n_windows": nw, "n_gate_channels": n_gate,
        "gate_channels": [int(c) for c in np.flatnonzero(gate)],
        "old_side_viol_windows": int(side_viol_old),
        "side_windows_total": int(side_win_total),
        "cap_bind_steps": int(cap_bind),
        "step_total_v2_both": int(step_total_both),
        "elapsed_s": round(time.time() - t0, 1),
    }

    # ---------------- 每文件图 ----------------
    cand = [ch for ch in range(n_ch) if gate[ch]]
    if cand:
        rep_ch = int(min(cand, key=lambda c: abs(tpl[c]["tf"]["resid"] - np.median(
            [tpl[x]["tf"]["resid"] for x in cand]))))
    else:
        rep_ch = int(np.nanargmin([tpl[c]["tf"]["resid"] for c in range(n_ch)]))
    tf = tpl[rep_ch]["tf"]
    Ct, Rt = tf["c"], float(tf["R"])
    pts = tpl[rep_ch]["pts"]
    fig, axes = plt.subplots(3, 1, figsize=(10.2, 13.0), constrained_layout=True)
    ax = axes[0]
    sub = pts[::max(1, len(pts) // 4000)]
    ax.scatter(sub.real, sub.imag, s=3.0, alpha=0.28, color="#9e9e9e", edgecolors="none",
               label="整段点云")
    ax.add_patch(Circle((Ct.real, Ct.imag), Rt, fill=False, color="#d62728", lw=1.5,
                        ls="--", zorder=4, label="模板圆"))
    ax.scatter([Ct.real], [Ct.imag], marker="*", s=70, color="#d62728", zorder=6)
    ax.scatter(C["old_tight"][:, rep_ch].real, C["old_tight"][:, rep_ch].imag,
               s=14, color=COLORS["old_tight"], alpha=0.85, zorder=5, label="旧模板紧约束圆心")
    ax.scatter(C["v2_both"][:, rep_ch].real, C["v2_both"][:, rep_ch].imag,
               s=14, color=COLORS["v2_both"], alpha=0.9, zorder=6, label="双新约束圆心")
    pad = 0.08 * max(np.ptp(pts.real), np.ptp(pts.imag))
    ax.set_xlim(pts.real.min() - pad, pts.real.max() + pad)
    ax.set_ylim(pts.imag.min() - pad, pts.imag.max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("I"); ax.set_ylabel("Q")
    ax.set_title(f"{path.name}  bin {chosen_bin}  ch{rep_ch}"
                 f"（{'门控通过' if gate[rep_ch] else '门控未通过(仅示意)'}，"
                 f"模板残差 {tf['resid'] * 100:.1f}%，覆盖 {tpl[rep_ch]['cov']:.0f}°）", fontsize=9)
    ax.legend(fontsize=7.5, loc="best"); ax.grid(alpha=0.25)

    if n_gate > 0:
        gain = [ch for ch in range(n_ch) if gate[ch]]

        def med_curve(Cm, kind="dev"):
            arr = []
            for ch in gain:
                Rtch = float(tpl[ch]["tf"]["R"])
                if kind == "dev":
                    arr.append(np.abs(Cm[:, ch] - tpl[ch]["tf"]["c"]) / Rtch)
                else:
                    st = np.full(nw, np.nan)
                    st[1:] = np.abs(Cm[1:, ch] - Cm[:-1, ch]) / Rtch
                    arr.append(st)
            return np.nanmedian(np.array(arr), axis=0) * 100.0

        t_s = t_nodes / cfg.FRAME_RATE
        for m in ["old_tight", "v2_side", "v2_temp", "v2_both"]:
            axes[1].plot(t_s, med_curve(C[m], "dev"), "o-", ms=2.4, lw=1.2,
                         color=COLORS[m], label=NICE[m])
            axes[2].plot(t_s, np.maximum(med_curve(C[m], "step"), 1e-3), "o-", ms=2.4, lw=1.2,
                         color=COLORS[m], label=NICE[m])
        axes[2].set_yscale("log")
        axes[1].set_ylabel("|C窗 − C模板| / R模板 (%)")
        axes[2].set_ylabel("相邻窗 |C_k − C_{k−1}| / R模板 (%)（对数）")
        axes[2].set_xlabel("窗中心时刻 (s)")
        axes[1].set_title(f"仅门控通过通道（{n_gate} 个）中位数：圆心偏离模板", fontsize=9)
        axes[2].set_title("相邻窗（0.5 s）圆心移动幅度", fontsize=9)
        for a in axes[1:]:
            a.grid(alpha=0.3); a.legend(fontsize=7, ncol=4)
    else:
        axes[1].text(0.5, 0.5, "本文件 12 通道模板均未通过门控", ha="center", va="center",
                     transform=axes[1].transAxes, fontsize=11)
        axes[1].set_axis_off(); axes[2].set_axis_off()
    fig.savefig(out_dir / f"v2_{path.stem}.png", dpi=130)
    plt.close(fig)

    print(f"[done] {path.name[:32]:32s} bin{chosen_bin} frames={n} 门控 {n_gate}/12 "
          f"旧侧向违规 {side_viol_old}/{side_win_total} 步限幅触发 {cap_bind}/{step_total_both} "
          f"({info['elapsed_s']}s)")
    return info, metrics_rows, win_rows, gate_rows


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None, help="缺省=当前时间（秒）")
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--win-s", type=float, default=4.0)
    ap.add_argument("--step-s", type=float, default=0.5)
    ap.add_argument("--gate-resid", type=float, default=0.08)
    ap.add_argument("--gate-cov", type=float, default=270.0)
    ap.add_argument("--gate-arc-min", type=float, default=15.0,
                    help="真实弧跨度下限（°），排除近直线/超大 R 退化模板")
    ap.add_argument("--out-dir", default="outputs/constrained_v2_study")
    args = ap.parse_args()

    fss.HF_BAND = (30.0, 100.0)
    seed = args.seed if args.seed is not None else int(time.time())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    kt, capmax, emp = empirical_scales(args.step_s)
    print(f"seed={seed}  n={len(chosen)}  候选窗 {args.center_cm:g}cm ±{args.half_width}；"
          f"窗 {args.win_s:g}s/{args.step_s:g}s；门控 残差≤{args.gate_resid:.0%}、覆盖≤{args.gate_cov:g}°、真实弧跨≥{args.gate_arc_min:g}°")
    print(f"上一实验经验（tql_56 模板约束，步长 {args.step_s:g}s 采样 {emp['n']} 步）："
          f"中位 {emp['median_pct']:.2f}%  p90 {emp['p90_pct']:.2f}%  max {emp['max_pct']:.2f}% R_t "
          f"→ κ_T={kt:.4f}（p90）, Cap={capmax:.4f}（max）")
    for p in chosen:
        print("  -", p.name)

    t0 = time.time()
    infos, all_metrics, all_win, all_gate = [], [], [], []
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        info, mrows, wrows, grows = process_file(p, args, out_dir, kt, capmax)
        infos.append(info); all_metrics.extend(mrows); all_win.extend(wrows); all_gate.extend(grows)

    # CSV
    with open(out_dir / "window_stats.csv", "w", newline="", encoding="utf-8-sig") as fh:
        fields = ["file", "method", "n_gate_channels", "n_windows_gate_ch", "applied_windows",
                  "dC_pct_med", "dC_pct_p90", "dR_pct_med", "dR_pct_p90", "frac_within_10pct",
                  "resid_ratio_med", "resid_ratio_p90", "step_pct_med", "step_pct_p90",
                  "step_pct_max", "frac_step_gt_10pct"]
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in all_win:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in fields})
    with open(out_dir / "metrics_by_file.csv", "w", newline="", encoding="utf-8-sig") as fh:
        fields = ["file", "method", "scope", "n_channels", "snr8_db", "rho8", "snr_peak_db",
                  "floor_db", "mean8_db", "ratio8_db", "peak_hz", "periodicity", "excess_rms8_um"]
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for r in all_metrics:
            w.writerow({k: r.get(k, "") for k in fields})
    with open(out_dir / "gate_channels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_gate[0].keys())); w.writeheader(); w.writerows(all_gate)

    summary = {
        "config": {"seed": seed, "n_files": len(chosen), "center_cm": args.center_cm,
                   "half_width": args.half_width, "win_s": args.win_s, "step_s": args.step_s,
                   "gate_resid": args.gate_resid, "gate_cov": args.gate_cov,
                   "gate_arc_min": args.gate_arc_min,
                   "kc": KC, "kr": KR, "kT": kt, "cap": capmax,
                   "empirical_from_prev": emp,
                   "files": [p.name for p in chosen]},
        "per_file": infos,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 终端汇总
    print("\n===== 门控 =====")
    for info in infos:
        print(f"{info['file'][:34]:34s} bin{info['bin']} 门控 {info['n_gate_channels']:2d}/12 "
              f"侧向违规(旧) {info['old_side_viol_windows']}/{info['side_windows_total']} "
              f"限幅触发 {info['cap_bind_steps']}/{info['step_total_v2_both']}")

    print("\n===== SNR8（文件平均） =====")
    for scope in ("all", "gated"):
        print("scope", scope)
        for m in METHODS:
            vals = [r.get("snr8_db", np.nan) for r in all_metrics if r["method"] == m and r["scope"] == scope]
            per = [r.get("periodicity", np.nan) for r in all_metrics if r["method"] == m and r["scope"] == scope]
            print(f"  {m:10s} n={np.isfinite(vals).sum():2d} SNR8={np.nanmean(vals):6.2f} period={np.nanmean(per):.3f}")

    print("\n===== 窗几何（仅门控通过文件，各文件中位后再平均） =====")
    for m in ["lm"] + CONSTR:
        rows = [w for w in all_win if w["method"] == m and w["n_gate_channels"] > 0]
        if not rows:
            continue
        print(f"  {m:10s} dC中位={np.nanmean([w['dC_pct_med'] for w in rows]):6.1f}% "
              f"dC_p90={np.nanmean([w['dC_pct_p90'] for w in rows]):6.1f}% "
              f"dR中位={np.nanmean([w['dR_pct_med'] for w in rows]):5.1f}% "
              f"步长中位={np.nanmean([w['step_pct_med'] for w in rows]):5.2f}% "
              f"步长p90={np.nanmean([w['step_pct_p90'] for w in rows]):6.2f}% "
              f"步长max中位={np.nanmean([w['step_pct_max'] for w in rows]):6.1f}% "
              f"残差比={np.nanmean([w['resid_ratio_med'] for w in rows]):.3f}")

    print(f"\n输出: {out_dir}  总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
