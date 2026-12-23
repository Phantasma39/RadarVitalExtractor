"""滑窗圆拟合去直流的初步实验：对比几种圆拟合方式（先只看趋势，不做参数寻优）。

每个文件取一个 range bin（候选窗 25 cm ± 3 bin 内，按最新去底噪均值规则 rho8 选），
该 bin 上每个 TX 的 8 个 chirp 复数平均 -> 每帧 1 个复数 z[n]（250 Hz，12 个虚拟通道）。

基线：
  raw            原始 angle(z) 解缠（现流程，不去直流）
  mean           z - mean(z)
  global_circle  整段 25 s 拟合一个圆（几何 LM）再减圆心

滑窗圆拟合（每通道独立）：
  窗长 L（默认 4 s）、步长 S（默认 0.5 s）；第 k 窗拟合圆心 C_k（记在窗中心时刻 t_k）；
  C(t) 在节点间线性插值、两端常数外推；w[n] = z[n] - C(t_n) -> angle -> unwrap -> 位移。
  拟合方式：kasa / pratt / lm / huber / ransac

评价：沿用 floor_subtract_study.channel_metrics（HF 底噪 30–100 Hz），12 通道取中位数。

用法：
    .venv/Scripts/python.exe rebuild/circle_fit_study.py --selftest
    .venv/Scripts/python.exe rebuild/circle_fit_study.py --n 3 --seed 2
"""

from __future__ import annotations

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
import numpy as np
from scipy import linalg, optimize

import config as cfg
import core
import io_bin
import bin_selection_study as bss
import floor_subtract_study as fss
import iq_constellation as iqc

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

METHODS = ["kasa", "pratt", "lm", "huber", "ransac"]
BASELINES = ["raw", "mean", "global_circle"]
ALL_ORDER = BASELINES + METHODS
METHOD_NICE = {
    "raw": "原始相位(不去直流)",
    "mean": "减全局均值",
    "global_circle": "全段单圆",
    "kasa": "Kasa 代数",
    "pratt": "Pratt 代数",
    "lm": "几何 LM",
    "huber": "几何 Huber",
    "ransac": "RANSAC+LM",
}
COLORS = {
    "raw": "#7f7f7f", "mean": "#b0b0b0", "global_circle": "#8c564b",
    "kasa": "#1f77b4", "pratt": "#2ca02c", "lm": "#d62728",
    "huber": "#ff7f0e", "ransac": "#9467bd",
}


# ----------------------------------------------------------------------
# 圆拟合（只在有限点集上做）
# ----------------------------------------------------------------------

def _finite(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z)
    return z[np.isfinite(z)]


def _norm_coords(z: np.ndarray):
    """平移到均值、缩放到 RMS 半径=1，改善代数拟合的数值条件。"""
    m = z.mean()
    u = z - m
    s = float(np.sqrt(np.mean(np.abs(u) ** 2)))
    if not np.isfinite(s) or s <= 0:
        s = 1.0
    return u / s, m, s


def fit_kasa(z) -> tuple[complex, float]:
    """Kasa 代数拟合：min sum (x^2+y^2 + D x + E y + F)^2。"""
    z = _finite(z)
    u, m, s = _norm_coords(z)
    x, y = u.real, u.imag
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x * x + y * y)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    D, E, F = sol
    cx, cy = -D / 2.0, -E / 2.0
    r2 = cx * cx + cy * cy - F
    R = float(np.sqrt(max(r2, 1e-30)))
    return complex(cx * s + m.real, cy * s + m.imag), R * s


def fit_pratt(z) -> tuple[complex, float]:
    """Pratt 代数拟合：约束 b^2+c^2-4ad=1 的广义特征值解。"""
    z = _finite(z)
    u, m, s = _norm_coords(z)
    x, y = u.real, u.imag
    zz = x * x + y * y
    A = np.column_stack([zz, x, y, np.ones_like(x)])
    S = A.T @ A
    # 约束 b^2+c^2-4ad=1 -> H[0,3]=H[3,0]=-2（v^T H v = b^2+c^2-4ad）
    H = np.array([[0.0, 0.0, 0.0, -2.0],
                  [0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0, 0.0],
                  [-2.0, 0.0, 0.0, 0.0]])
    try:
        vals, vecs = linalg.eig(S, H)
    except Exception:
        return fit_kasa(z)
    best = None
    for k in range(4):
        lam = vals[k]
        v = vecs[:, k]
        if abs(lam.imag) > 1e-3 * max(1.0, abs(lam.real)):
            continue
        if np.abs(v.imag).max() > 1e-3 * max(1.0, np.abs(v.real).max()):
            continue
        v = v.real
        q = float(v @ H @ v)
        if q <= 0:
            continue
        obj = float(lam.real)
        if best is None or obj < best[0]:
            best = (obj, v)
    if best is None:
        return fit_kasa(z)
    a, b, c, d = best[1]
    if abs(a) < 1e-12:
        return fit_kasa(z)
    cx, cy = -b / (2 * a), -c / (2 * a)
    r2 = (b * b + c * c - 4 * a * d) / (4 * a * a)
    R = float(np.sqrt(max(r2, 0.0)))
    return complex(cx * s + m.real, cy * s + m.imag), R * s


def fit_geom(z, c0: complex | None = None, R0: float | None = None,
             loss: str = "linear", f_scale: float = 1.0,
             max_nfev: int = 200) -> tuple[complex, float]:
    """几何圆拟合（最小化径向残差），loss='linear' 为 LM，否则鲁棒损失。"""
    z = _finite(z)
    if c0 is None or R0 is None:
        c0, R0 = fit_kasa(z)
    zr = np.ascontiguousarray(z.real)
    zi = np.ascontiguousarray(z.imag)

    def resid(p):
        dx = zr - p[0]
        dy = zi - p[1]
        return np.sqrt(dx * dx + dy * dy) - p[2]

    p0 = np.array([c0.real, c0.imag, max(float(R0), 1e-12)])
    method = "lm" if loss == "linear" else "trf"
    res = optimize.least_squares(
        resid, p0, method=method, loss=loss, f_scale=float(f_scale),
        max_nfev=max_nfev, xtol=1e-10, ftol=1e-10, gtol=1e-10,
    )
    return complex(res.x[0], res.x[1]), float(abs(res.x[2]))


def fit_ransac(z, rng: np.random.Generator, n_iter: int = 40,
               frac: float = 0.35, thresh: float = 0.03) -> tuple[complex, float]:
    """RANSAC（子集 Kasa 假设 + 内点几何精修），阈值按半径比例。"""
    z = _finite(z)
    n = len(z)
    if n < 30:
        return fit_kasa(z)
    m = min(n, max(20, int(frac * n)))
    best_c, best_r, best_cnt = None, None, -1
    for _ in range(n_iter):
        idx = rng.choice(n, size=m, replace=False)
        c, r = fit_kasa(z[idx])
        if not np.isfinite(r) or r <= 0 or not np.isfinite(c):
            continue
        res = np.abs(np.abs(z - c) - r)
        cnt = int(np.count_nonzero(res < thresh * r))
        if cnt > best_cnt:
            best_c, best_r, best_cnt = c, r, cnt
    if best_c is None:
        return fit_kasa(z)
    res = np.abs(np.abs(z - best_c) - best_r)
    inl = res < thresh * best_r
    if inl.sum() >= 20:
        c0, r0 = fit_kasa(z[inl])
        return fit_geom(z[inl], c0=c0, R0=r0, loss="linear")
    return best_c, best_r


def fit_method(z, method: str, rng: np.random.Generator | None = None):
    if method == "kasa":
        return fit_kasa(z)
    if method == "pratt":
        return fit_pratt(z)
    if method == "lm":
        return fit_geom(z, loss="linear")
    if method == "huber":
        c0, r0 = fit_kasa(z)
        return fit_geom(z, c0=c0, R0=r0, loss="soft_l1", f_scale=0.02 * max(r0, 1e-9))
    if method == "ransac":
        return fit_ransac(z, rng if rng is not None else np.random.default_rng(0))
    raise ValueError(method)


def arc_span_deg(z: np.ndarray, c: complex) -> float:
    """窗内相位跨度（度）：绕拟合圆心解缠后取 p97.5-p2.5 的角跨度。

    噪声会让点云角度铺满整圈，所以不用“角度占用率”，直接用相位分位数跨度；
    超过 360° 说明窗内转了一圈以上（位移 > λ/2）。
    """
    z = _finite(z)
    if len(z) == 0:
        return np.nan
    ph = np.unwrap(np.angle(z - c))
    return float(np.degrees(np.percentile(ph, 97.5) - np.percentile(ph, 2.5)))


# ----------------------------------------------------------------------
# 滑窗与相位
# ----------------------------------------------------------------------

def make_starts(n_frames: int, win: int, step: int) -> np.ndarray:
    starts = list(range(0, max(n_frames - win + 1, 1), step))
    if starts[-1] + win < n_frames:
        starts.append(n_frames - win)
    return np.asarray(starts, dtype=int)


def sliding_window_fit(z: np.ndarray, starts: np.ndarray, win: int, method: str,
                       rng: np.random.Generator):
    """逐窗拟合圆心/半径，返回 C [nw]、R [nw]、覆盖率 [nw]、归一化残差 [nw]。"""
    nw = len(starts)
    C = np.full(nw, np.nan + 1j * np.nan)
    R = np.full(nw, np.nan)
    cov = np.full(nw, np.nan)
    resn = np.full(nw, np.nan)
    for k, s in enumerate(starts):
        seg = z[s:s + win]
        seg = seg[np.isfinite(seg)]
        if len(seg) < 30:
            continue
        try:
            c, r = fit_method(seg, method, rng)
        except Exception:
            continue
        if not (np.isfinite(c) and np.isfinite(r) and r > 0):
            continue
        C[k] = c
        R[k] = r
        cov[k] = arc_span_deg(seg, c)
        resn[k] = float(np.sqrt(np.mean((np.abs(seg - c) - r) ** 2)) / r)
    return C, R, cov, resn


def centers_series(C: np.ndarray, t_nodes: np.ndarray, n_frames: int) -> np.ndarray:
    """窗中心时刻节点之间线性插值，两端常数外推 -> 每帧圆心 [F]。"""
    m = np.isfinite(C)
    frames = np.arange(n_frames, dtype=float)
    if not m.any():
        return np.full(n_frames, np.nan + 1j * np.nan)
    cx = np.interp(frames, t_nodes[m], C[m].real)
    cy = np.interp(frames, t_nodes[m], C[m].imag)
    return cx + 1j * cy


def phase_to_um(w: np.ndarray) -> np.ndarray:
    ph = np.angle(w)
    m = np.isfinite(ph)
    out = np.full(len(w), np.nan, dtype=np.float64)
    if m.any():
        out[m] = np.unwrap(ph[m])
    return out * cfg.LAMBDA / (4 * np.pi) * 1e6


# ----------------------------------------------------------------------
# 自检：合成圆上比较 5 种拟合
# ----------------------------------------------------------------------

def selftest():
    rng = np.random.default_rng(0)
    truth = 3.2 - 1.7j
    R = 5.0
    cases = {}
    ang = rng.uniform(0, 2 * np.pi, 800)
    cases["整圈+噪声"] = (truth + R * np.exp(1j * ang)
                       + rng.normal(0, 0.02, 800) + 1j * rng.normal(0, 0.02, 800))
    ang = np.radians(rng.uniform(-5, 5, 600))
    cases["±5°短弧"] = (truth + R * np.exp(1j * ang)
                      + rng.normal(0, 0.005, 600) + 1j * rng.normal(0, 0.005, 600))
    pts = cases["整圈+噪声"].copy()
    k = rng.choice(len(pts), 60, replace=False)
    pts[k] = rng.uniform(-12, 12, 60) + 1j * rng.uniform(-12, 12, 60)
    cases["整圈+7.5%离群"] = pts
    ang = rng.uniform(0, 2 * np.pi, 800)
    cases["椭圆(5%不平衡)"] = (truth + R * 1.05 * np.cos(ang) + 1j * R / 1.05 * np.sin(ang)
                          + rng.normal(0, 0.01, 800) + 1j * rng.normal(0, 0.01, 800))

    print("自检：真圆心 (3.2,-1.7)，半径 5.0（单位任意）")
    for name, pts in cases.items():
        print(f"\n[{name}]")
        for m in METHODS:
            c, r = fit_method(pts, m, np.random.default_rng(1))
            e = abs(c - truth)
            res = np.sqrt(np.mean((np.abs(pts - c) - r) ** 2))
            print(f"  {m:7s} 圆心误差={e:8.4f}  半径误差={r - R:+8.4f}  径向RMS={res:8.4f}")


# ----------------------------------------------------------------------
# 单文件处理
# ----------------------------------------------------------------------

def process_file(path: Path, args, out_dir: Path, rng: np.random.Generator):
    t0 = time.time()
    warmup, _ = io_bin.detect_warmup(path)
    avail = max(0, cfg.NUM_FRAMES - warmup)
    n_frames = avail if not args.frames else min(args.frames, avail)
    if n_frames < 1500:
        raise RuntimeError(f"{path.name}: 可用帧太少 ({n_frames})")

    center_bin = int(round(args.center_cm / (cfg.RANGE_STEP_M * 100)))
    bins = bss.candidate_bins(center_bin, args.half_width)
    cube, valid = bss.load_candidate_cube(path, warmup, n_frames, bins)

    # 选门：沿用最新去底噪均值规则 rho8（HF 30–100）
    disp_raw = np.empty((n_frames, cfg.NUM_TX, cfg.NUM_RX, len(bins)), dtype=np.float64)
    for j in range(len(bins)):
        d, _ = core.displacement_series(cube[..., j], valid, method="phase")
        disp_raw[..., j] = d
    metrics = fss.segment_bin_metrics(disp_raw, cube, valid, 0, n_frames)
    sel_idx = fss.argmax_idx(metrics, "rho8")
    chosen_bin = bins[sel_idx]

    z = iqc.rangebin_channel_series(cube, valid, sel_idx).astype(np.complex128)  # [F, 12]
    n_ch = z.shape[1]
    n_frames = z.shape[0]

    win = int(round(args.win_s * cfg.FRAME_RATE))
    step = int(round(args.step_s * cfg.FRAME_RATE))
    starts = make_starts(n_frames, win, step)
    t_nodes = starts + (win - 1) / 2.0

    disp = {}           # method -> [F, 12]
    win_diag = {}       # method -> dict(C=[nw,12], R, cov, resn)

    # ---- 基线 ----
    disp["raw"] = np.column_stack([phase_to_um(z[:, ch]) for ch in range(n_ch)])
    disp["mean"] = np.column_stack([phase_to_um(z[:, ch] - np.nanmean(z[:, ch]))
                                    for ch in range(n_ch)])
    g_disp = np.empty((n_frames, n_ch), dtype=np.float64)
    for ch in range(n_ch):
        seg = _finite(z[:, ch])
        c, _ = fit_geom(seg, loss="linear")
        g_disp[:, ch] = phase_to_um(z[:, ch] - c)
    disp["global_circle"] = g_disp

    # ---- 滑窗圆拟合 ----
    for m in METHODS:
        D = np.empty((n_frames, n_ch), dtype=np.float64)
        C_all = np.full((len(starts), n_ch), np.nan + 1j * np.nan)
        R_all = np.full((len(starts), n_ch), np.nan)
        cov_all = np.full((len(starts), n_ch), np.nan)
        res_all = np.full((len(starts), n_ch), np.nan)
        for ch in range(n_ch):
            C, R, cov, resn = sliding_window_fit(z[:, ch], starts, win, m, rng)
            C_all[:, ch], R_all[:, ch] = C, R
            cov_all[:, ch], res_all[:, ch] = cov, resn
            ct = centers_series(C, t_nodes, n_frames)
            D[:, ch] = phase_to_um(z[:, ch] - ct)
        disp[m] = D
        win_diag[m] = {"C": C_all, "R": R_all, "cov": cov_all, "resn": res_all}

    # 每个窗的圆心相对漂移（除以该通道窗半径中位数）：|C_k - median_k(C)| / R
    for m in METHODS:
        d = win_diag[m]
        dr = np.full((len(starts), n_ch), np.nan)
        for ch in range(n_ch):
            c = d["C"][:, ch]
            ok = np.isfinite(c)
            if not ok.any():
                continue
            ref = np.nanmedian(c[ok])
            rref = np.nanmedian(d["R"][ok, ch])
            if np.isfinite(rref) and rref > 0:
                dr[ok, ch] = np.abs(c[ok] - ref) / rref
        d["drift"] = dr

    # ---- 指标 ----
    per_ch = {}
    agg = {}
    for m in ALL_ORDER:
        rows = [fss.channel_metrics(disp[m][:, ch]) for ch in range(n_ch)]
        fss.CHANNEL_KEYS = list(fss.CHANNEL_KEYS)
        rows = [r for r in rows if r]
        per_ch[m] = rows
        agg[m] = fss.aggregate_metrics(rows)

    # ---- 画图 ----
    plot_methods = ["raw", "mean", "global_circle"] + METHODS
    # 代表通道：lm 的 snr8 离通道中位数最近的那个
    s_lm = np.array([r.get("snr8_db", np.nan) for r in per_ch["lm"]], dtype=float)
    med = np.nanmedian(s_lm)
    rep_ch = int(np.nanargmin(np.abs(s_lm - med)))

    # 1) 星座图 + 圆心轨迹（代表通道）
    fig, ax = plt.subplots(figsize=(7.6, 7.0), constrained_layout=True)
    zc = z[:, rep_ch]
    zc = zc[np.isfinite(zc)]
    sub = zc[::max(1, len(zc) // 2500)]
    ax.scatter(sub.real, sub.imag, s=2.0, alpha=0.30, color="#9e9e9e", edgecolors="none",
               label=f"点云 z (每 {max(1, len(zc) // 2500)} 帧取 1)")
    Ck = win_diag["lm"]["C"][:, rep_ch]
    Rt = win_diag["lm"]["R"][:, rep_ch]
    good = np.isfinite(Ck)
    sc = ax.scatter(Ck[good].real, Ck[good].imag, c=t_nodes[good] / cfg.FRAME_RATE,
                    cmap="viridis", s=14, zorder=3, label="滑窗圆心 (几何 LM)")
    plt.colorbar(sc, ax=ax, label="窗中心时刻 (s)", shrink=0.8)
    mu = np.nanmean(zc)
    ax.scatter([mu.real], [mu.imag], marker="x", s=60, color="#e53935",
               zorder=4, label="全局均值")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("I"); ax.set_ylabel("Q")
    ax.set_title(f"{path.name} bin {chosen_bin} ({chosen_bin * cfg.RANGE_STEP_M * 100:.1f} cm) "
                 f"通道 ch{rep_ch}\n"
                 f"窗口 {args.win_s:g} s / 步长 {args.step_s:g} s；"
                 f"圆心轨迹与点云", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.25)
    fig.savefig(out_dir / f"centers_{path.stem}.png", dpi=150)
    plt.close(fig)

    # 2) 每窗诊断（12 通道中位数）：相位跨度、归一化径向残差、圆心漂移/R
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.4), constrained_layout=True, sharex=True)
    t_s = t_nodes / cfg.FRAME_RATE
    for m in METHODS:
        d = win_diag[m]
        cov_med = np.nanmedian(d["cov"], axis=1)
        res_med = np.nanmedian(d["resn"], axis=1) * 100.0
        dr = np.nanmedian(d["drift"], axis=1)
        axes[0].plot(t_s, cov_med, "o-", ms=2.5, lw=1.2, color=COLORS[m], label=METHOD_NICE[m])
        axes[1].plot(t_s, res_med, "o-", ms=2.5, lw=1.2, color=COLORS[m], label=METHOD_NICE[m])
        axes[2].plot(t_s, dr, "o-", ms=2.5, lw=1.2, color=COLORS[m], label=METHOD_NICE[m])
    axes[0].set_ylabel("窗内相位跨度 (°)")
    axes[0].set_title(f"{path.name} bin {chosen_bin}：每窗几何诊断（12 通道中位数）", fontsize=10)
    axes[1].set_ylabel("归一化径向残差 (%)")
    axes[2].set_ylabel("圆心漂移 / 半径")
    axes[2].set_xlabel("窗中心时刻 (s)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=5, loc="upper right")
    fig.savefig(out_dir / f"window_diag_{path.stem}.png", dpi=150)
    plt.close(fig)

    # 3) PSD（12 通道中位数）
    fig, ax = plt.subplots(figsize=(9.2, 5.2), constrained_layout=True)
    for m in ALL_ORDER:
        ps = []
        for ch in range(n_ch):
            y = core.fill_and_detrend(disp[m][:, ch])
            f, P = core.psd_welch(y, fs=cfg.FRAME_RATE, nperseg=2048)
            ps.append(P)
        Pmed = np.median(np.asarray(ps), axis=0)
        ax.plot(f, 10 * np.log10(Pmed + 1e-30), lw=1.4, color=COLORS[m], label=METHOD_NICE[m])
    ax.set_xlim(0, 15.0)
    ax.set_ylim(-60, 60)
    ax.axvspan(0.8, 2.0, color="#ffd54f", alpha=0.15)
    ax.set_xlabel("频率 (Hz)"); ax.set_ylabel("PSD (dB, 1 µm²/Hz 参考)")
    ax.set_title(f"{path.name} bin {chosen_bin}：12 通道中位 PSD", fontsize=10)
    ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.savefig(out_dir / f"psd_{path.stem}.png", dpi=150)
    plt.close(fig)

    # 4) 波形（代表通道，0.6–3 Hz 带通，挑一段 4 s）
    fig, ax = plt.subplots(figsize=(10.5, 6.0), constrained_layout=True)
    seg_s, seg_len = int(4.0 * cfg.FRAME_RATE), int(args.wave_s * cfg.FRAME_RATE)
    seg_s = min(seg_s, max(0, n_frames - seg_len))
    off = 1.0
    for i, m in enumerate(ALL_ORDER):
        y = core.fill_and_detrend(disp[m][:, rep_ch])
        yb = core.bandpass(y, 0.6, 3.0, fs=cfg.FRAME_RATE, order=4)
        s = yb[seg_s:seg_s + seg_len]
        s = s / (np.std(s) + 1e-12)
        ax.plot((seg_s + np.arange(seg_len)) / cfg.FRAME_RATE, s - i * off,
                lw=1.0, color=COLORS[m])
        ax.text((seg_s) / cfg.FRAME_RATE - 0.08, -i * off, METHOD_NICE[m],
                ha="right", va="center", fontsize=8)
    ax.set_yticks([])
    ax.set_xlim(seg_s / cfg.FRAME_RATE - 0.6, (seg_s + seg_len) / cfg.FRAME_RATE)
    ax.set_xlabel("时间 (s)")
    ax.set_title(f"{path.name} bin {chosen_bin} ch{rep_ch}：0.6–3 Hz 带通波形"
                 f"（各自归一化，错位显示）", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(out_dir / f"waveform_{path.stem}.png", dpi=150)
    plt.close(fig)

    # ---- 行数据 ----
    rows = []
    for m in ALL_ORDER:
        r = {"file": path.name, "bin": chosen_bin, "method": m}
        for k, v in agg[m].items():
            r[k] = round(float(v), 4)
        rows.append(r)

    # 窗诊断长表
    diag_rows = []
    for m in METHODS:
        d = win_diag[m]
        for k in range(len(starts)):
            diag_rows.append({
                "file": path.name, "method": m, "win": k,
                "t_center_s": round(float(t_s[k]), 3),
                "span_deg_med": round(float(np.nanmedian(d["cov"][k])), 2),
                "resid_pct_med": round(float(np.nanmedian(d["resn"][k]) * 100), 3),
                "drift_rel_med": round(float(np.nanmedian(d["drift"][k])), 4),
            })

    info = {
        "file": path.name, "warmup_frames": warmup, "frames": n_frames,
        "chosen_bin": chosen_bin,
        "chosen_range_cm": round(chosen_bin * cfg.RANGE_STEP_M * 100, 1),
        "candidate_bins": bins, "rep_ch": rep_ch,
        "win_s": args.win_s, "step_s": args.step_s,
        "n_windows": len(starts),
        "metrics": {m: {k: round(float(v), 4) for k, v in agg[m].items()} for m in ALL_ORDER},
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[done] {path.name[:32]:32s} bin{chosen_bin} frames={n_frames} "
          f"win={args.win_s:g}s/{args.step_s:g}s nw={len(starts)} ({info['elapsed_s']}s)")
    print("       " + "  ".join(f"{m}={agg[m].get('snr8_db', float('nan')):.2f}" for m in ALL_ORDER))
    return info, rows, diag_rows


# ----------------------------------------------------------------------
# 汇总图
# ----------------------------------------------------------------------

def make_summary_plot(per_file_rows: list[dict], files: list[str], out_dir: Path):
    methods = ALL_ORDER
    vals = {m: [] for m in methods}
    per = {m: [] for m in methods}
    for fn in files:
        for m in methods:
            r = next(x for x in per_file_rows if x["file"] == fn and x["method"] == m)
            vals[m].append(r.get("snr8_db", np.nan))
            per[m].append(r.get("periodicity", np.nan))
    mean_v = [float(np.nanmean(vals[m])) for m in methods]
    mean_p = [float(np.nanmean(per[m])) for m in methods]
    x = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), constrained_layout=True)
    for ax, arr, dct, ylab, title in [
        (axes[0], mean_v, vals, "去底噪 SNR8 (dB)", "12 通道中位去底噪 SNR8（文件平均）"),
        (axes[1], mean_p, per, "自相关周期峰值", "12 通道中位自相关周期（文件平均）"),
    ]:
        cols = [COLORS[m] for m in methods]
        ax.bar(x, arr, color=cols, alpha=0.88)
        for i, m in enumerate(methods):
            ax.scatter(np.full(len(dct[m]), x[i]), dct[m], s=8, color="k", alpha=0.5, zorder=3)
            ax.text(x[i], arr[i], f"{arr[i] - arr[0]:+.2f}" if i else f"{arr[i]:.2f}",
                    ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_NICE[m] for m in methods], rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylab); ax.set_title(title, fontsize=10)
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        pad = 0.08 * (hi - lo + 1e-9)
        ax.set_ylim(max(0.0, lo - 2 * pad) if lo >= 0 else lo - 2 * pad, hi + 4 * pad)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("滑窗圆拟合：各方法对比（每文件选 1 个 bin；黑点为各文件值，标注为相对最左基线的差值）",
                 fontsize=11)
    fig.savefig(out_dir / "summary_methods.png", dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None, help="文件抽样种子；缺省=当前时间（秒）")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--win-s", type=float, default=4.0)
    ap.add_argument("--step-s", type=float, default=0.5)
    ap.add_argument("--wave-s", type=float, default=4.0)
    ap.add_argument("--hf-lo", type=float, default=30.0)
    ap.add_argument("--hf-hi", type=float, default=100.0)
    ap.add_argument("--out-dir", default="rebuild/outputs/circle_fit_study")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    fss.HF_BAND = (float(args.hf_lo), float(args.hf_hi))
    seed = args.seed if args.seed is not None else int(time.time())
    rng = np.random.default_rng(12345)

    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"文件数 {len(chosen)} seed={seed}（缺省取当前时间） 候选 bin 中心 {args.center_cm:g} cm ±{args.half_width}；"
          f"窗长 {args.win_s:g} s 步长 {args.step_s:g} s；底噪带 {args.hf_lo:g}–{args.hf_hi:g} Hz")
    for p in chosen:
        print("  -", p.name)

    t0 = time.time()
    infos, all_rows, all_diag = [], [], []
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        info, rows, diag = process_file(p, args, out_dir, rng)
        infos.append(info)
        all_rows.extend(rows)
        all_diag.extend(diag)

    # CSV / JSON
    with open(out_dir / "metrics_by_file.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    with open(out_dir / "window_diag.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_diag[0].keys()))
        w.writeheader(); w.writerows(all_diag)

    # 汇总
    files = [p.name for p in chosen]
    summary = {"config": {
        "n_files": len(chosen), "seed": seed, "center_cm": args.center_cm,
        "half_width": args.half_width, "win_s": args.win_s, "step_s": args.step_s,
        "hf_band": [args.hf_lo, args.hf_hi], "files": files,
    }, "methods_order": ALL_ORDER, "method_names": METHOD_NICE, "per_file": infos}
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    make_summary_plot(all_rows, files, out_dir)

    # 终端表
    print("\n===== 汇总（12 通道中位数，再对文件平均） =====")
    hdr = f"{'method':14s} {'SNR8(dB)':>9s} {'dSNR8':>7s} {'period':>7s} {'peak_hz':>8s} {'mean8_dB':>9s}"
    print(hdr)
    def file_vals(m, key):
        return [r[key] for r in all_rows if r["method"] == m]
    raw_mean = float(np.nanmean(file_vals("raw", "snr8_db")))
    for m in ALL_ORDER:
        s = [np.nanmean(file_vals(m, k)) for k in ["snr8_db", "periodicity", "peak_hz", "mean8_db"]]
        print(f"{m:14s} {s[0]:9.2f} {s[0] - raw_mean:+7.2f} {s[1]:7.3f} {s[2]:8.3f} {s[3]:9.2f}")

    print("\n===== 窗口几何诊断（几何 LM；每窗先取 12 通道中位数，再对 43 个窗取中位数） =====")
    for fn in files:
        rr = [r for r in all_diag if r["file"] == fn and r["method"] == "lm"]
        if not rr:
            continue
        print(f"{fn[:34]:34s} 窗内相位跨度={np.nanmedian([r['span_deg_med'] for r in rr]):7.0f}°  "
              f"径向残差={np.nanmedian([r['resid_pct_med'] for r in rr]):5.1f}%  "
              f"圆心漂移/R={np.nanmedian([r['drift_rel_med'] for r in rr]):.3f}")
    print(f"\n输出: {out_dir}  总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
