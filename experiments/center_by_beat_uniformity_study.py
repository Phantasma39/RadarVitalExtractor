"""实验设计 J：每搏等幅约束反推圆心（固定半径）

核心：
  若圆心拟合错 e（相对半径 A 的比例 rho=|e|/A），从错圆心看的瞬时相位增益
      g(phi) = (1 - rho cos a) / (1 - 2 rho cos a + rho^2)
  会随每次心跳在弧上的位置 phi_k 变化。短弧内位置不变时只是整体缩放；
  整段 25 s 里呼吸/慢漂移让每搏位置铺开时，每搏高度就会一搏大一搏小。
  因此可以把“真实每搏高度大致相同”当成先验：
      对候选圆心 c 算相位 psi=unwrap(arg(y-c))，带通 0.6-4 Hz 后按固定搏窗量每搏峰谷幅度 M_k(c)，
      用稳健 CV（MAD/median）衡量“不齐程度”，加上几何项（点云到半径 R 的圆的偏差），
      在 c0 附近搜索使 J(c) 最小的 c。

用法：
  .venv/Scripts/python.exe experiments/center_by_beat_uniformity_study.py --synth
  .venv/Scripts/python.exe experiments/center_by_beat_uniformity_study.py --files H --n 5 --out-dir ...
  .venv/Scripts/python.exe experiments/center_by_beat_uniformity_study.py --files H        # 批次 H 20 文件
  .venv/Scripts/python.exe experiments/center_by_beat_uniformity_study.py --n 20 --seed 0  # 新随机 20 文件（seed 缺省=当前时间）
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
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import config as cfg
import circle_fit_study as cfs
import circle_template_fit as ctf
import floor_subtract_study as fss
import mimo_dbf_study as mds
import dynamic_center_demod_study as dcd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = float(cfg.FRAME_RATE)
LAMBDA = float(cfg.LAMBDA)

# 幅度测量用 0.6-4 Hz（保留脉搏主瓣与 2-3 次谐波），检测用 0.7-2.5 Hz
SOS_AMP = signal.butter(3, [0.6 / (FS / 2), 4.0 / (FS / 2)], btype="band", output="sos")
SOS_DET = signal.butter(3, [0.7 / (FS / 2), 2.5 / (FS / 2)], btype="band", output="sos")

BIG = 1e6


# ----------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------
def safe_stem(name: str) -> str:
    import re
    return re.sub(r"[^0-9A-Za-z_\-]+", "_", Path(name).stem)


def pca_composite(z: np.ndarray):
    """与批次 D/E/F 同款：0.7-2.5 Hz 复带通协方差首特征向量加权。"""
    mu = z.mean(axis=0)
    dP = mds.cbandpass(z - mu, 0.7, 2.5)
    wP, VP = mds.cov_eig(dP)
    w = VP[:, 0]
    y = z @ np.conj(w)
    share1 = float(wP[0] / max(wP.sum(), 1e-18))
    return y.astype(np.complex128), share1


def circular_range_deg(angles: np.ndarray) -> float:
    """一组角度在圆周上占用弧的最小跨度（度）。0=全同一点，360=铺满圆周。"""
    a = np.sort(np.mod(np.asarray(angles, float), 2 * np.pi))
    if len(a) < 2:
        return 0.0
    gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
    return float(np.rad2deg(2 * np.pi - gaps.max()))


def detect_beats(y: np.ndarray, c0: complex, dist_s: float = 0.38, prom_frac: float = 0.25,
                 win_s: float = 0.16):
    """在 c0 的相位上检测搏峰；返回固定搏窗索引矩阵 idx [K, W] 与搏峰索引。"""
    n = len(y)
    psi = np.unwrap(np.angle(y - c0))
    pb = signal.sosfiltfilt(SOS_DET, psi)
    sd = float(np.std(pb))
    pk, _ = signal.find_peaks(pb, distance=max(1, int(dist_s * FS)),
                              prominence=max(prom_frac * sd, 1e-9))
    if len(pk) < 5:
        pk, _ = signal.find_peaks(pb, distance=max(1, int(dist_s * FS)), prominence=0.10 * sd)
    if len(pk) < 4:
        return None
    centers = pk.copy()
    if len(centers) > 6:
        centers = centers[1:-1]  # 去掉首尾边缘搏，避免滤波边界伪影
    half = int(round(win_s * FS))
    offs = np.arange(-half, half + 1)
    idx = centers[:, None] + offs[None, :]
    ok = (idx[:, 0] >= 0) & (idx[:, -1] < n)
    centers = centers[ok]
    idx = idx[ok]
    if len(centers) < 4:
        return None
    psi_mid = psi[centers]
    return {
        "idx": idx.astype(int),
        "centers": centers,
        "psi_mid": psi_mid,
        "beat_cov_deg": circular_range_deg(psi_mid),
        "n_beats": int(len(centers)),
    }


def beat_amps(y: np.ndarray, c: complex, idx: np.ndarray) -> np.ndarray:
    psi = np.unwrap(np.angle(y - c))
    pb = signal.sosfiltfilt(SOS_AMP, psi)
    vals = pb[idx]
    return vals.max(axis=1) - vals.min(axis=1)


def robust_cv(a: np.ndarray) -> float:
    a = np.asarray(a, float)
    if len(a) < 4 or not np.all(np.isfinite(a)):
        return float("nan")
    med = float(np.median(a))
    mad = 1.4826 * float(np.median(np.abs(a - med)))
    return mad / max(med, 1e-12)


def plain_cv(a: np.ndarray) -> float:
    a = np.asarray(a, float)
    if len(a) < 4 or not np.all(np.isfinite(a)):
        return float("nan")
    return float(np.std(a) / max(np.mean(a), 1e-12))


def p90_p10(a: np.ndarray) -> float:
    a = np.asarray(a, float)
    p10 = np.percentile(a, 10)
    return float(np.percentile(a, 90) / max(abs(p10), 1e-12))


def j_eval(y, c, R, lam, idx, c0, maxoff, safe_frac=0.05):
    """目标 J(c)：稳健每搏 CV + λ * 几何残差；非法/越界返回 BIG。"""
    if not np.isfinite(c.real + c.imag):
        return BIG
    if abs(c - c0) > maxoff:
        return BIG
    d = np.abs(y - c)
    if np.min(d) < safe_frac * R:
        return BIG
    a = beat_amps(y, c, idx)
    rc = robust_cv(a)
    if not np.isfinite(rc):
        return BIG
    geo = float(np.mean(((d - R) / R) ** 2))
    return rc + lam * geo


def optimize_center(y, idx, R, lam, c0, maxoff, nx=17, nt=60, path=3, safe_frac=0.05,
                    return_map=False):
    """极坐标网格 + 多轮局部细化，返回最优圆心和诊断。"""
    nr = nx
    radii = np.linspace(0.0, maxoff, nr)
    thetas = np.linspace(0.0, 2 * np.pi, nt, endpoint=False)
    Jmap = np.full((nt, nr), BIG)
    best = (BIG, c0)
    for j, r in enumerate(radii):
        for i, th in enumerate(thetas):
            c = c0 + r * np.exp(1j * th)
            v = j_eval(y, c, R, lam, idx, c0, maxoff, safe_frac)
            Jmap[i, j] = v
            if v < best[0]:
                best = (v, c)
    c_best = best[1]
    step = max(maxoff / max(nr - 1, 1), 1e-6)
    for _ in range(path):
        cand = []
        for dx in (-2 * step, -1 * step, 0.0, 1 * step, 2 * step):
            for dy in (-2 * step, -1 * step, 0.0, 1 * step, 2 * step):
                c = c_best + dx + 1j * dy
                v = j_eval(y, c, R, lam, idx, c0, maxoff, safe_frac)
                cand.append((v, c))
        cand.sort(key=lambda t: t[0])
        c_best = cand[0][1]
        best = cand[0]
        step = step / 3.0
    out = {"c": c_best, "J": best[0], "radii": radii, "thetas": thetas, "Jmap": Jmap}
    return out if return_map else out


def hessian_diag(y, c, R, lam, idx, c0, maxoff, h=None):
    nan = {"hess_min": float("nan"), "hess_max": float("nan"), "hess_cond": float("nan"),
           "flat_dir": 1 + 0j, "pert_dJ": float("nan"),
           "Hxx": float("nan"), "Hyy": float("nan"), "Hxy": float("nan")}
    if h is None:
        h = 0.02 * R
    f = lambda z: j_eval(y, z, R, lam, idx, c0, maxoff)
    f0 = f(c)
    if f0 >= BIG / 2:
        return nan
    probes = [c + h, c - h, c + 1j * h, c - 1j * h,
              c + h + 1j * h, c + h - 1j * h, c - h + 1j * h, c - h - 1j * h]
    pv = [f(z) for z in probes]
    if any(v >= BIG / 2 for v in pv):
        return nan
    fxx = (pv[0] - 2 * f0 + pv[1]) / (h * h)
    fyy = (pv[2] - 2 * f0 + pv[3]) / (h * h)
    fxy = (pv[4] - pv[5] - pv[6] + pv[7]) / (4 * h * h)
    H = np.array([[fxx, fxy], [fxy, fyy]], float)
    w, V = np.linalg.eigh(H)
    vmin = V[:, 0]
    d = 0.05 * R
    c_flat = c + d * (vmin[0] + 1j * vmin[1])
    f_flat = f(c_flat)
    dj = (f_flat - f0) if f_flat < BIG / 2 else float("nan")
    return {"hess_min": float(w[0]), "hess_max": float(w[1]),
            "hess_cond": float(abs(w[1]) / max(abs(w[0]), 1e-12)) if np.isfinite(w[0]) else float("nan"),
            "flat_dir": complex(vmin[0], vmin[1]), "pert_dJ": float(dj),
            "Hxx": float(fxx), "Hyy": float(fyy), "Hxy": float(fxy)}


def bootstrap_se(a: np.ndarray, n_boot: int = 200, rng=None):
    if rng is None:
        rng = np.random.default_rng(0)
    if len(a) < 6 or not np.all(np.isfinite(a)):
        return float("nan")
    vals = []
    for _ in range(n_boot):
        s = a[rng.integers(0, len(a), len(a))]
        vals.append(robust_cv(s))
    return float(np.std(vals))


# ----------------------------------------------------------------------
# 指标
# ----------------------------------------------------------------------
def wave_corr(y, c_a, c_b):
    da = dcd.disp_from_center(y, c_a)
    db = dcd.disp_from_center(y, c_b)
    try:
        fa = dcd.bandpass_disp(da, 0.7, 2.5)
        fb = dcd.bandpass_disp(db, 0.7, 2.5)
        m = np.isfinite(fa) & np.isfinite(fb)
        return float(np.corrcoef(fa[m], fb[m])[0, 1])
    except Exception:
        return float("nan")


def metrics_at(y, c, R_geo=None):
    """在给定圆心 c 下的波形指标。"""
    disp = dcd.disp_from_center(y, c)
    m = dcd.metrics(disp)
    out = {
        "snr8_db": m.get("snr8_db", float("nan")),
        "periodicity": m.get("periodicity", float("nan")),
        "peak_hz": m.get("peak_hz", float("nan")),
        "std_um": m.get("std_um", float("nan")),
        "excess_rms8_um": m.get("excess_rms8_um", float("nan")),
    }
    if R_geo is not None and np.isfinite(R_geo) and R_geo > 0:
        d = np.abs(y - c)
        out["geo_resid_pct"] = float(np.sqrt(np.mean((d - R_geo) ** 2)) / R_geo * 100)
        out["min_dist_frac"] = float(np.min(d) / R_geo)
    return out


def shift_decompose(c0, c, y, R0):
    """把圆心位移分解到“指向点云均值”的径向 u 与切向 iu。"""
    d = c - c0
    m = np.mean(y) - c0
    u = m / abs(m) if abs(m) > 1e-12 else 1 + 0j
    rad = float(np.real(d * np.conj(u)) / R0 * 100)
    tan = float(np.imag(d * np.conj(u)) / R0 * 100)
    return float(abs(d) / R0 * 100), rad, tan


def store_landscape(land_dir: Path, stem: str, c0, opt):
    np.savez_compressed(land_dir / f"land_{stem}.npz", radii=opt["radii"], thetas=opt["thetas"],
                        Jmap=opt["Jmap"].astype(np.float32), c0=np.array([c0.real, c0.imag]),
                        c_best=np.array([opt["c"].real, opt["c"].imag]))


# ----------------------------------------------------------------------
# 单文件真实数据
# ----------------------------------------------------------------------
def process_real_file(path: Path, args, rng: np.random.Generator, land_dir: Path):
    t0 = time.time()
    stem = safe_stem(path.name)
    z, chosen_bin, warmup = ctf.load_file_selected(path, args.center_cm, args.half_width)
    n = z.shape[0]
    y, share1 = pca_composite(z)
    tf = dcd.fit_circle_dual(y)
    if tf is None:
        return {"error": "free_fit_failed", "file": path.name}
    c0, R0, resid0 = tf["c"], tf["R"], tf["resid"]
    cov = float(ctf.angular_coverage_deg(y, c0))
    arc = float(cfs.arc_span_deg(y, c0))
    beats = detect_beats(y, c0, dist_s=args.min_dist_s, prom_frac=args.prom_frac, win_s=args.win_s)
    if beats is None:
        return {"error": "too_few_beats", "file": path.name}
    idx = beats["idx"]
    nbeats = beats["n_beats"]
    beat_cov = beats["beat_cov_deg"]

    a0 = beat_amps(y, c0, idx)
    med0 = float(np.median(a0))
    m0 = metrics_at(y, c0, R_geo=R0)
    maxoff = args.max_offset * R0

    # ---- 剂量-响应 ----
    dose_rows = []
    mu = np.mean(y) - c0
    u = mu / abs(mu) if abs(mu) > 1e-12 else 1 + 0j
    dirs = {"radial": u, "tangential": 1j * u}
    ds = np.round(np.arange(-args.dose_max, args.dose_max + 1e-9, args.dose_step), 4)
    for dname, ud in dirs.items():
        for d in ds:
            c = c0 + float(d) * R0 * ud
            dmin = float(np.min(np.abs(y - c)))
            if dmin < 0.05 * R0:
                dose_rows.append({"file": path.name, "stem": stem, "dir": dname, "d_frac": float(d),
                                  "robust_cv": float("nan"), "plain_cv": float("nan"),
                                  "mean_amp": float("nan"), "flags": "near_center"})
                continue
            a = beat_amps(y, c, idx)
            dose_rows.append({"file": path.name, "stem": stem, "dir": dname, "d_frac": float(d),
                              "robust_cv": robust_cv(a), "plain_cv": plain_cv(a),
                              "mean_amp": float(np.median(a)), "flags": ""})
    # ---- 主反推 AU-fixR ----
    opt = optimize_center(y, idx, R0, args.lam, c0, maxoff, nx=args.grid_nr, nt=args.grid_nt,
                          path=args.local_paths)
    c_au = opt["c"]
    a_au = beat_amps(y, c_au, idx)
    m_au = metrics_at(y, c_au, R_geo=R0)
    shift_pct, shift_rad, shift_tan = shift_decompose(c0, c_au, y, R0)

    # 诊断
    hd = hessian_diag(y, c_au, R0, args.lam, idx, c0, maxoff)
    bs_se = bootstrap_se(a_au, rng=rng)
    # 覆盖/可辨识标记
    flags = []
    if beat_cov < 60.0:
        flags.append("low_beat_coverage")
    if not np.isfinite(m_au.get("geo_resid_pct", np.nan)) or m_au["geo_resid_pct"] > max(2 * resid0 * 100, resid0 * 100 + 1.0):
        flags.append("geo_worse")
    if np.isfinite(hd["pert_dJ"]) and np.isfinite(bs_se) and hd["pert_dJ"] < 2 * bs_se:
        flags.append("flat_objective")
    if not np.isfinite(hd["pert_dJ"]):
        flags.append("hess_unavailable")
    if abs(c_au - c0) > 0.95 * maxoff:
        flags.append("near_search_boundary")
    if a_au.size and float(np.median(a_au)) < 0.6 * med0:
        flags.append("amp_collapse")
    if resid0 * 100 > 20.0:
        flags.append("high_free_resid")
    bad_for_ident = {"low_beat_coverage", "flat_objective", "hess_unavailable",
                     "near_search_boundary", "amp_collapse"}
    ident = "yes" if not (set(flags) & bad_for_ident) else "no"

    # holdout：奇/偶搏
    hold = {}
    if nbeats >= 8:
        for tag, sel_fit, sel_test in (("odd_fit", np.arange(0, nbeats, 2), np.arange(1, nbeats, 2)),
                                       ("even_fit", np.arange(1, nbeats, 2), np.arange(0, nbeats, 2))):
            try:
                o = optimize_center(y, idx[sel_fit], R0, args.lam, c0, maxoff,
                                    nx=max(9, args.grid_nr // 2), nt=max(24, args.grid_nt // 2),
                                    path=args.local_paths)
                c_h = o["c"]
                a_te_base = beat_amps(y, c0, idx[sel_test])
                a_te_au = beat_amps(y, c_h, idx[sel_test])
                hold[tag] = {
                    "cv_test_base": robust_cv(a_te_base), "cv_test_au": robust_cv(a_te_au),
                    "c_real": c_h.real, "c_imag": c_h.imag,
                }
            except Exception:
                hold[tag] = {"cv_test_base": float("nan"), "cv_test_au": float("nan"),
                             "c_real": float("nan"), "c_imag": float("nan")}
    test_bases = [v["cv_test_base"] for v in hold.values() if np.isfinite(v.get("cv_test_base", np.nan))]
    test_aus = [v["cv_test_au"] for v in hold.values() if np.isfinite(v.get("cv_test_au", np.nan))]
    hold_base = float(np.mean(test_bases)) if test_bases else float("nan")
    hold_au = float(np.mean(test_aus)) if test_aus else float("nan")

    # ---- 变体：AU-nogeo / R-scan ----
    variant_rows = []
    def add_variant(name, c, R_used, a, m, J=None):
        sh, rad, tan = shift_decompose(c0, c, y, R_used)
        variant_rows.append({
            "file": path.name, "stem": stem, "method": name,
            "c_real": c.real, "c_imag": c.imag, "R_used": R_used,
            "robust_cv": robust_cv(a), "plain_cv": plain_cv(a), "p90_p10": p90_p10(a),
            "mean_amp": float(np.median(a)), "mean_amp_ratio": float(np.median(a) / max(med0, 1e-12)),
            "snr8_db": m.get("snr8_db", float("nan")), "periodicity": m.get("periodicity", float("nan")),
            "peak_hz": m.get("peak_hz", float("nan")), "std_um": m.get("std_um", float("nan")),
            "geo_resid_pct": m.get("geo_resid_pct", float("nan")),
            "wave_corr_vs_free": wave_corr(y, c, c0),
            "shift_pct_R0": sh, "shift_rad_pct_R0": rad, "shift_tan_pct_R0": tan,
            "J": J if J is not None else float("nan"),
        })
    add_variant("free", c0, R0, a0, m0)
    add_variant("AU_fixR", c_au, R0, a_au, m_au, opt["J"])
    # nogeo
    opt_ng = optimize_center(y, idx, R0, 0.0, c0, maxoff, nx=args.grid_nr, nt=args.grid_nt,
                             path=args.local_paths)
    a_ng = beat_amps(y, opt_ng["c"], idx)
    add_variant("AU_nogeo", opt_ng["c"], R0, a_ng, metrics_at(y, opt_ng["c"], R_geo=R0), opt_ng["J"])
    # R scan
    Rscan = {}
    for rr in [float(x) for x in args.R_ratios.split(",")]:
        if abs(rr - 1.0) < 1e-9:
            o = opt
        else:
            o = optimize_center(y, idx, rr * R0, args.lam, c0, maxoff,
                                nx=args.grid_nr, nt=args.grid_nt, path=args.local_paths)
        a_r = beat_amps(y, o["c"], idx)
        m_r = metrics_at(y, o["c"], R_geo=rr * R0)
        Rscan[rr] = {"c": o["c"], "J": o["J"], **m_r,
                     "robust_cv": robust_cv(a_r), "plain_cv": plain_cv(a_r),
                     "p90_p10": p90_p10(a_r), "mean_amp": float(np.median(a_r))}
        add_variant(f"AU_R{rr:g}", o["c"], rr * R0, a_r, m_r, o["J"])
    best_rr = min(Rscan.keys(), key=lambda rr: Rscan[rr]["J"])
    # 用最优 R 的圆心作为 AU_joint 近似
    if abs(best_rr - 1.0) > 1e-9:
        c_j = Rscan[best_rr]["c"]
        a_j = beat_amps(y, c_j, idx)
        add_variant("AU_joint(bestR)", c_j, best_rr * R0, a_j,
                    metrics_at(y, c_j, R_geo=best_rr * R0), Rscan[best_rr]["J"])

    store_landscape(land_dir, stem, c0, opt)

    info = {
        "file": path.name, "stem": stem, "bin": int(chosen_bin), "warmup": int(warmup),
        "share1_pulse": share1, "coverage_deg": cov, "arc_span_deg": arc,
        "R0": R0, "resid0_pct": resid0 * 100, "n_beats": nbeats, "beat_cov_deg": beat_cov,
        "c0_real": c0.real, "c0_imag": c0.imag, "c_au_real": c_au.real, "c_au_imag": c_au.imag,
        "shift_pct_R0": shift_pct, "shift_rad_pct_R0": shift_rad, "shift_tan_pct_R0": shift_tan,
        "cv0_robust": robust_cv(a0), "cv0_plain": plain_cv(a0), "cv0_p90p10": p90_p10(a0),
        "cv_au_robust": robust_cv(a_au), "cv_au_plain": plain_cv(a_au), "cv_au_p90p10": p90_p10(a_au),
        "mean_amp0": med0, "mean_amp_au": float(np.median(a_au)),
        "amp_ratio": float(np.median(a_au) / max(med0, 1e-12)),
        "snr8_0": m0.get("snr8_db"), "snr8_au": m_au.get("snr8_db"),
        "periodicity_0": m0.get("periodicity"), "periodicity_au": m_au.get("periodicity"),
        "peak_hz_0": m0.get("peak_hz"), "peak_hz_au": m_au.get("peak_hz"),
        "std_um_0": m0.get("std_um"), "std_um_au": m_au.get("std_um"),
        "geo_resid0_pct": resid0 * 100, "geo_resid_au_pct": m_au.get("geo_resid_pct"),
        "wave_corr": wave_corr(y, c_au, c0),
        "holdout_base_cv": hold_base, "holdout_au_cv": hold_au,
        "hold_odd_base": hold.get("odd_fit", {}).get("cv_test_base"),
        "hold_odd_au": hold.get("odd_fit", {}).get("cv_test_au"),
        "hold_even_base": hold.get("even_fit", {}).get("cv_test_base"),
        "hold_even_au": hold.get("even_fit", {}).get("cv_test_au"),
        "J_best": opt["J"], "hess_min": hd["hess_min"], "hess_max": hd["hess_max"],
        "hess_cond": hd["hess_cond"],
        "flat_dir_real": hd["flat_dir"].real, "flat_dir_imag": hd["flat_dir"].imag,
        "pert_dJ": hd["pert_dJ"], "bs_se": bs_se,
        "identifiable": ident, "flags": ";".join(flags),
        "best_R_ratio": best_rr, "elapsed_s": round(time.time() - t0, 2),
    }
    beats_rows = []
    psi0 = np.unwrap(np.angle(y - c0))
    for k in range(nbeats):
        beats_rows.append({
            "file": path.name, "stem": stem, "beat_idx": k,
            "t_s": float(beats["centers"][k] / FS), "phi0_rad": float(psi0[beats["centers"][k]]),
            "amp0": float(a0[k]), "amp_au": float(a_au[k]),
            "amp_ratio_au": float(a_au[k] / max(a0[k], 1e-12)),
        })
    return {"info": info, "variants": variant_rows, "beats": beats_rows, "dose": dose_rows,
            "error": None}


# ----------------------------------------------------------------------
# 合成自检
# ----------------------------------------------------------------------
def synth_signal(span_deg, cvd, noise, seed=0, fb=1.2, T=25.0):
    rng = np.random.default_rng(seed)
    n = int(round(T * FS))
    t = np.arange(n) / FS
    span = np.deg2rad(span_deg)
    drift = (span / 2.0) * (0.8 * np.sin(2 * np.pi * 0.15 * t) + 0.2 * np.sin(2 * np.pi * 0.05 * t + 0.7))
    centers = (np.arange(int(T * fb)) + 0.3) / fb
    beat = np.zeros(n)
    scales = 1.0 + cvd * rng.standard_normal(len(centers))
    scales = np.clip(scales, 0.3, None)
    for tc, s in zip(centers, scales):
        beat += 0.08 * s * np.exp(-0.5 * ((t - tc) / 0.055) ** 2)
    phi = drift + beat
    z = np.exp(1j * phi)
    if noise > 0:
        z = z + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * (noise / math.sqrt(2))
    # 固定搏窗（丢掉前 2 个与最后 1 个中心，与真实流程去掉首尾一致）
    cs = centers[1:-1]
    half = int(round(0.16 * FS))
    offs = np.arange(-half, half + 1)
    idx = (cs[:, None] * FS).astype(int) + offs[None, :]
    idx = idx[(idx[:, 0] >= 0) & (idx[:, -1] < n)]
    return z, idx


def run_synth(args, out_dir: Path):
    rows = []
    bias_rows = []
    t0 = time.time()
    # 测量偏差：在真圆心 c=0 处量出的每搏 CV（应只反映测量方法/噪声，不含圆心误差）
    for span in (20, 60, 120, 360):
        for cvd in (0.0, 0.1, 0.2):
            for noise in (0.0, 0.005, 0.01, 0.02):
                z, idx = synth_signal(span, cvd, noise, seed=1)
                a = beat_amps(z, 0j, idx)
                bias_rows.append({
                    "span_deg": span, "cvd": cvd, "noise": noise,
                    "robust_cv_at_true": robust_cv(a), "plain_cv_at_true": plain_cv(a),
                    "p90_p10_at_true": p90_p10(a),
                })
    # 恢复实验（无噪声部分只能检查算法闭式；关键看有噪声时短覆盖的可辨识性）
    cases = []
    for rho in (0.2, 0.4, 0.6):
        for dname, th in (("radial", 0.0), ("tangential", np.pi / 2)):
            for span in (20, 60, 120, 360):
                cases.append((rho, dname, th, span, 0.0, 0.0, 1.0))
                cases.append((rho, dname, th, span, 0.0, 0.01, 1.0))
    for cvd, noise in ((0.10, 0.0), (0.10, 0.01), (0.20, 0.0), (0.20, 0.01)):
        for rho in (0.4, 0.6):
            cases.append((rho, "radial", 0.0, 120, cvd, noise, 1.0))
    for rb in (0.8, 1.2):
        cases.append((0.4, "radial", 0.0, 120, 0.0, 0.0, rb))
        cases.append((0.4, "radial", 0.0, 120, 0.0, 0.0, rb))
    rng = np.random.default_rng(0)
    for k, (rho, dname, th, span, cvd, noise, rb) in enumerate(cases):
        z, idx = synth_signal(span, cvd, noise, seed=100 + k)
        tf = dcd.fit_circle_dual(z)
        if tf is None:
            rows.append({"rho": rho, "dir": dname, "span_deg": span, "cvd": cvd, "noise": noise,
                         "R_bias": rb, "error": "free_fit_failed"})
            continue
        c0, R0 = tf["c"], tf["R"]
        Rfix = 1.0 * rb
        maxoff = 0.8
        try:
            o = optimize_center(z, idx, Rfix, 1.0, c0, maxoff, nx=args.grid_nr, nt=args.grid_nt,
                                path=args.local_paths)
            c_hat = o["c"]
            err = abs(c_hat - 0.0)
            err_dir = abs(np.angle(c_hat) - th) if err > 1e-6 else 0.0
            err_dir = min(err_dir, abs(2 * np.pi - err_dir))
            a_true = beat_amps(z, 0j, idx)
            a_hat = beat_amps(z, c_hat, idx)
            a_before = beat_amps(z, c0, idx)
            rows.append({
                "rho": rho, "dir": dname, "span_deg": span, "cvd": cvd, "noise": noise,
                "R_bias": rb, "c0_real": c0.real, "c0_imag": c0.imag, "R0": R0,
                "c_hat_real": c_hat.real, "c_hat_imag": c_hat.imag,
                "err_c0_over_radius": abs(c0 - 0.0),
                "err_over_radius": err, "dir_err_deg": float(np.rad2deg(err_dir)),
                "recovered": int(err < 0.05),
                "cv_true_center_before": robust_cv(a_true),
                "cv_before_opt": robust_cv(a_before), "cv_after_opt": robust_cv(a_hat),
                "plain_cv_before": plain_cv(a_before), "plain_cv_after": plain_cv(a_hat),
                "J_best": o["J"],
            })
        except Exception as exc:
            rows.append({"rho": rho, "dir": dname, "span_deg": span, "cvd": cvd, "noise": noise,
                         "R_bias": rb, "error": str(exc)})

    # 写出 CSV
    with open(out_dir / "synth_bias.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(bias_rows[0].keys()))
        w.writeheader(); w.writerows(bias_rows)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out_dir / "synth_cases.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

    # 图：真圆心处测量偏差（bias）与恢复热图
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    # (a) measurement bias at TRUE center c=0
    ax = axes[0, 0]
    for cvd, noise, col, ls in ((0.0, 0.0, "k", "-"), (0.1, 0.0, "#1f77b4", "-"),
                                (0.0, 0.01, "#2ca02c", "--"), (0.0, 0.02, "#9467bd", "--"),
                                (0.1, 0.01, "#ff7f0e", "--")):
        vals = [np.median([r["robust_cv_at_true"] * 100 for r in bias_rows
                           if r["cvd"] == cvd and r["noise"] == noise and r["span_deg"] == sp])
                for sp in (20, 60, 120, 360)]
        ax.plot([20, 60, 120, 360], vals, marker="o", color=col, ls=ls,
                label=f"cvd={cvd:g}, noise={noise:g}")
    ax.set_xlabel("每搏位置覆盖角 (°)"); ax.set_ylabel("真圆心处 robust CV (%)")
    ax.set_title("测量校准：真圆心 c=0 处量出的假 CV（应~0）"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    ax.set_xscale("log")

    def heat(ax, dname, valkey):
        rhos = [0.2, 0.4, 0.6]; spans = [20, 60, 120, 360]
        M = np.full((len(rhos), len(spans)), np.nan)
        for i, rho in enumerate(rhos):
            for j, sp in enumerate(spans):
                v = [r.get(valkey, np.nan) for r in rows if r.get("rho") == rho and r.get("dir") == dname
                     and r.get("span_deg") == sp and r.get("cvd") == 0 and r.get("noise") == 0.01
                     and r.get("R_bias") == 1.0]
                if v and np.isfinite(v[0]):
                    M[i, j] = v[0]
        im = ax.imshow(M, aspect="auto", cmap="viridis_r", vmin=0, vmax=1.0)
        ax.set_xticks(range(len(spans)), [f"{s}°" for s in spans])
        ax.set_yticks(range(len(rhos)), [f"ρ={r:g}" for r in rhos])
        for i in range(len(rhos)):
            for j in range(len(spans)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
        ax.set_title(f"合成恢复误差 |c_hat|/A（{dname}, noise=0.01）")
        return im
    heat(axes[0, 1], "radial", "err_over_radius")
    heat(axes[1, 0], "tangential", "err_over_radius")
    # (d) 从 c0 到 AU 后 CV 的变化（span 120, cvd=0 noise=0, radial）
    ax = axes[1, 1]
    for rho, col in ((0.2, "#1f77b4"), (0.4, "#ff7f0e"), (0.6, "#d62728")):
        rr = [r for r in rows if r.get("rho") == rho and r.get("dir") == "radial"
              and r.get("span_deg") == 120 and r.get("cvd") == 0 and r.get("noise") == 0.01
              and r.get("R_bias") == 1.0]
        if rr:
            r = rr[0]
            ax.bar([f"rho={rho:g}"], [r.get("cv_after_opt", np.nan) * 100 - r.get("cv_before_opt", np.nan) * 100],
                   color=col, alpha=0.7)
    ax.set_ylabel("ΔrobustCV（AU 后 − 前，百分点）")
    ax.set_title("span=120° noise=0.01 时反推后 CV 变化（应显著为负）"); ax.grid(alpha=.3)
    fig.suptitle("实验设计 J · 合成自检（真实每搏恒定/加起伏，已知真圆心=0）", fontsize=12)
    fig.savefig(out_dir / "synth_recovery.png", dpi=130)
    plt.close(fig)

    # 汇总文本
    rec = [r for r in rows if "recovered" in r]
    lines = [f"合成自检 cases={len(rows)} elapsed={time.time()-t0:.1f}s",
             "有噪声 noise=0.01、cvd=0、R_bias=1 的恢复情况（err_c0→err_hat）："]
    for rho in (0.2, 0.4, 0.6):
        for dname in ("radial", "tangential"):
            sub = [r for r in rec if r["rho"] == rho and r["dir"] == dname and r["cvd"] == 0
                   and r["noise"] == 0.01 and r["R_bias"] == 1.0]
            if sub:
                parts = [f"{r['span_deg']}°:{r['err_c0_over_radius']:.2f}→{r['err_over_radius']:.2f}"
                         f"({'Y' if r['recovered'] else 'N'})" for r in sub]
                lines.append(f"  rho={rho} {dname}: " + " ".join(parts))
    lines.append("无噪声 cvd=0 R_bias=1：全部应恢复（仅算法自检）")
    for rho in (0.2, 0.4, 0.6):
        sub = [r for r in rec if r["rho"] == rho and r["cvd"] == 0 and r["noise"] == 0 and r["R_bias"] == 1.0]
        lines.append(f"  rho={rho}: recovered {sum(r['recovered'] for r in sub)}/{len(sub)}")
    lines.append("cvd/noise 对恢复影响（span=120°, radial, rho=0.4）：")
    for cvd, noise in ((0.1, 0.0), (0.1, 0.01), (0.2, 0.0), (0.2, 0.01)):
        sub = [r for r in rec if r["rho"] == 0.4 and r["dir"] == "radial" and r["span_deg"] == 120
               and r["cvd"] == cvd and r["noise"] == noise and r["R_bias"] == 1.0]
        if sub:
            r = sub[0]
            lines.append(f"  cvd={cvd} noise={noise}: err {r['err_c0_over_radius']:.2f}→{r['err_over_radius']:.2f}, "
                         f"CV {r['cv_before_opt']*100:.1f}%→{r['cv_after_opt']*100:.1f}%")
    b00 = [r["robust_cv_at_true"] * 100 for r in bias_rows if r["cvd"] == 0 and r["noise"] == 0]
    b01 = [r["robust_cv_at_true"] * 100 for r in bias_rows if r["cvd"] == 0 and r["noise"] == 0.01]
    lines.append(f"真圆心处测量假 CV：cvd0/noise0 median={np.median(b00):.2f}% max={np.max(b00):.2f}%; "
                 f"cvd0/noise0.01 median={np.median(b01):.2f}% max={np.max(b01):.2f}%")
    return lines, rows


# ----------------------------------------------------------------------
# 主入口
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", action="store_true", help="只跑合成自检")
    ap.add_argument("--files", choices=["none", "H", "random"], default="none")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default="outputs/center_by_beat_uniformity")
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--min-dist-s", type=float, default=0.38)
    ap.add_argument("--prom-frac", type=float, default=0.15)
    ap.add_argument("--win-s", type=float, default=0.16)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--max-offset", type=float, default=0.8)
    ap.add_argument("--grid-nr", type=int, default=17)
    ap.add_argument("--grid-nt", type=int, default=60)
    ap.add_argument("--local-paths", type=int, default=3)
    ap.add_argument("--dose-max", type=float, default=0.4)
    ap.add_argument("--dose-step", type=float, default=0.1)
    ap.add_argument("--R-ratios", type=str, default="0.7,0.85,1.0,1.15,1.3")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    land_dir = out_dir / "landscapes"
    land_dir.mkdir(parents=True, exist_ok=True)

    if args.synth:
        lines, _ = run_synth(args, out_dir)
        print("\n".join(lines))
        (out_dir / "synth_summary.txt").write_text("\n".join(lines), encoding="utf-8")
        return

    if args.files == "none":
        ap.error("需要 --synth 或 --files H/random")

    seed = args.seed if args.seed else int(time.time())
    rng = np.random.default_rng(seed)
    if args.files == "H":
        j = json.loads((Path("outputs/dynamic_center_demod/summary.json")).read_text(encoding="utf-8"))
        names = list(j["files"])
        if args.n:
            names = names[:args.n]
        files = [Path(cfg.DATA_DIR) / nm for nm in names]
    else:
        allf = sorted(Path(cfg.DATA_DIR).glob("*.bin"))
        if args.n <= 0:
            ap.error("--files random 需要 --n")
        idx = rng.choice(len(allf), size=min(args.n, len(allf)), replace=False)
        files = [allf[int(i)] for i in sorted(idx)]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        print("MISSING", missing[:5], "count", len(missing))
        files = [f for f in files if f.exists()]

    print(f"seed={seed} files={len(files)} out={out_dir}")
    infos, variants, beats, dose = [], [], [], []
    for k, p in enumerate(files, 1):
        t0 = time.time()
        print(f"[{k}/{len(files)}] {p.name} ...", flush=True)
        try:
            r = process_real_file(p, args, rng, land_dir)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            r = {"error": str(exc), "file": p.name}
        if r.get("error"):
            print("   ERROR", r["error"])
            infos.append({"file": p.name, "error": r["error"], "elapsed_s": round(time.time() - t0, 1)})
            continue
        infos.append(r["info"])
        variants.extend(r["variants"])
        beats.extend(r["beats"])
        dose.extend(r["dose"])
        inf = r["info"]
        print(f"   beats={inf['n_beats']} cov={inf['coverage_deg']:.0f} R0={inf['R0']:.0f} "
              f"richCV {inf['cv0_robust']*100:.1f}%→{inf['cv_au_robust']*100:.1f}% "
              f"shift={inf['shift_pct_R0']:.1f}%R0 ({inf['shift_rad_pct_R0']:+.1f}/{inf['shift_tan_pct_R0']:+.1f}) "
              f"SNR8 {inf['snr8_0']:.1f}→{inf['snr8_au']:.1f} ident={inf['identifiable']} "
              f"holdout {inf['holdout_base_cv']*100:.1f}→{inf['holdout_au_cv']*100:.1f} t={time.time()-t0:.1f}s",
              flush=True)

    # 写出 CSV
    def write_csv(name, rows, preferred=None):
        if not rows:
            return
        keys = []
        if preferred:
            keys = [k for k in preferred if any(k in r for r in rows)]
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(out_dir / name, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in keys})

    write_csv("au_files.csv", infos)
    write_csv("au_variants.csv", variants)
    write_csv("au_beats.csv", beats)
    write_csv("au_dose_response.csv", dose)

    summary = {"seed": seed, "n_files": len(files), "files": [f.name for f in files],
               "args": vars(args), "files_info": infos}
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("DONE", out_dir)


if __name__ == "__main__":
    main()
