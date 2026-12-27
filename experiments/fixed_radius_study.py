"""批次 I：固定半径圆拟合去直流 + 相位解缠（20 随机文件）。

问题：整段 25 s 自由拟合 (圆心 c, 半径 R) 三参数，在短弧下"圆心沿径向滑 δ、半径同缩 δ"
残差几乎不变（日志 08/10 的短弧退化），圆心不稳。用户提议：**固定半径，只拟合圆心**。
另外附带鲁棒（Huber）圆心作对照，并扫描"固定半径取 R0 的多少倍"看敏感度。

每个文件（同批次 F/H 的通道）：
  1) 旧选门 25 cm ±3 bin → Z[F,12]；PCA12（0.7–2.5 Hz 协方差最大特征向量）→ y = Z @ conj(w)；
  2) 基线 free：整段全部点自由拟合圆（Kasa/Pratt 初值 → 几何 LM）→ c0, R0 → 解缠；
  3) 固定半径变体（都用 2 参数最小二乘 min_c Σ(|p_i − c| − R_fix)^2）：
       - fix_R0      : R = R0（自检：应与 free 圆心相同——固定到自由解本身的半径不改变任何东西）
       - fix_Rch     : R = 12 通道各自自由拟合半径的中位（跨通道先验）
       - fix_Rseg    : R = 整段分 5×5 s 子段自由拟合半径的中位
       - fix_Rhuber  : R = 整段 Huber 鲁棒拟合半径，再固定半径求圆心
  4) 对照 huber：直接使用整段 Huber 鲁棒拟合的 (c, R)；
  5) 半径敏感度扫描：R = r·R0，r ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0}，固定半径求圆心再解缠，
     记录 SNR8 / periodicity / 波形相关 / 幅度比；
  6) 指标同 fss.channel_metrics（SNR8、periodicity、peak_hz、excess_rms8），
     另记：带通(0.7–2.5 Hz)波形与 free 的相关、std 比值、圆心偏移%R0、固定半径后残差。

输出：outputs/fixed_radius_study/
  fixed_radius_files.csv / fixed_radius_grid.csv / summary.json / summary_text.txt
  summary_fixed_radius.png / overview_fixed_radius.png / fr_<stem>.png（20 张）

用法：
  .venv/Scripts/python.exe experiments/fixed_radius_study.py --n 20     # 缺省种子=当前时间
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
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy import optimize, signal

import config as cfg
import core
import circle_fit_study as cfs
import circle_template_fit as ctf
import floor_subtract_study as fss
import mimo_dbf_study as mds

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PULSE_BAND = (0.7, 2.5)
NOISE_BAND = (30.0, 100.0)
FS = cfg.FRAME_RATE
GRID_RATIOS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
GATE_RESID, GATE_COV, GATE_ARC = 0.08, 270.0, 15.0


def safe_stem(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_\-]+", "_", Path(name).stem)


def fit_circle_fixed_R(pts: np.ndarray, Rfix: float, c_init: complex | None = None):
    """固定半径 Rfix，只优化圆心 (cx, cy)：min Σ(|p_i − c| − Rfix)^2。解析雅可比 + LM。"""
    x = np.ascontiguousarray(pts.real)
    y = np.ascontiguousarray(pts.imag)
    Rfix = float(Rfix)
    if not (np.isfinite(Rfix) and Rfix > 0):
        return None, float("nan")

    def resid(p):
        return np.hypot(x - p[0], y - p[1]) - Rfix

    def jac(p):
        dx = p[0] - x
        dy = p[1] - y
        d = np.hypot(dx, dy)
        d[d < 1e-12] = 1e-12
        return np.column_stack([dx / d, dy / d])

    inits = []
    if c_init is not None and np.isfinite(c_init.real) and np.isfinite(c_init.imag):
        inits.append(np.array([c_init.real, c_init.imag], dtype=float))
    mu = complex(float(np.mean(x)), float(np.mean(y)))
    v = (c_init - mu) if (c_init is not None and abs(c_init - mu) > 1e-9) else complex(1.0, 0.0)
    v = v / abs(v)
    inits.append(np.array([(mu + Rfix * v).real, (mu + Rfix * v).imag], dtype=float))

    best = None
    for p0 in inits:
        try:
            sol = optimize.least_squares(
                resid, p0, jac=jac, method="lm", max_nfev=300,
                xtol=1e-12, ftol=1e-12, gtol=1e-12,
            )
        except Exception:
            continue
        cost = float(np.mean(resid(sol.x) ** 2))
        if np.isfinite(cost) and (best is None or cost < best[0]):
            best = (cost, complex(float(sol.x[0]), float(sol.x[1])))
    if best is None:
        return None, float("nan")
    c = best[1]
    resid_pct = float(np.sqrt(max(best[0], 0.0)) / max(abs(Rfix), 1e-12) * 100.0)
    return c, resid_pct


def metrics_of(disp: np.ndarray) -> dict:
    m = fss.channel_metrics(disp)
    return {
        "snr8_db": float(m.get("snr8_db", np.nan)),
        "periodicity": float(m.get("periodicity", np.nan)),
        "snr_peak_db": float(m.get("snr_peak_db", np.nan)),
        "peak_hz": float(m.get("peak_hz", np.nan)),
        "excess_rms8_um": float(m.get("excess_rms8_um", np.nan)),
        "std_um": float(np.nanstd(disp)),
    }


def bandpass_disp(disp: np.ndarray, lo: float = 0.7, hi: float = 2.5) -> np.ndarray:
    x = np.asarray(disp, dtype=float).copy()
    m = np.isfinite(x)
    if not m.all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[m], x[m])
    return core.bandpass(x, lo, hi, fs=FS, order=4)


def corr_with(a: np.ndarray, b: np.ndarray) -> float:
    x = bandpass_disp(a)
    y = bandpass_disp(b)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 64:
        return float("nan")
    x = x[m] - np.mean(x[m])
    y = y[m] - np.mean(y[m])
    den = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / den) if den > 0 else float("nan")


def process_file(path: Path, args, out_dir: Path):
    t0 = time.time()
    z, chosen_bin, warmup = ctf.load_file_selected(path, args.center_cm, args.half_width)
    z = z.astype(np.complex128)
    n, n_ch = z.shape
    for ch in range(n_ch):
        ok = np.isfinite(z[:, ch])
        if not ok.all():
            idx = np.arange(n)
            z[:, ch] = (np.interp(idx, idx[ok], z[ok, ch].real)
                        + 1j * np.interp(idx, idx[ok], z[ok, ch].imag))

    # ---- PCA 合并（同批次 D/E/F/H）----
    mu = np.mean(z, axis=0)
    dZ = z - mu
    dP = mds.cbandpass(dZ, *PULSE_BAND)
    wP, VP = mds.cov_eig(dP)
    w = VP[:, 0]
    y = z @ np.conj(w)
    share1 = float(wP[0] / max(wP.sum(), 1e-18))

    pts = y[np.isfinite(y)]
    tf = ctf.fit_template(pts)
    if tf is None:
        raise RuntimeError(f"free fit failed: {path.name}")
    c0, R0 = complex(tf["c"]), float(tf["R"])
    resid0 = float(tf["resid"]) * 100.0
    cov0 = float(ctf.angular_coverage_deg(pts, c0))
    arc0 = float(cfs.arc_span_deg(pts, c0))

    # 12 通道自由拟合半径的中位（跨通道先验）
    R_ch_list = []
    for ch in range(n_ch):
        zc = z[:, ch]
        ok = np.isfinite(zc)
        if ok.sum() < 64:
            continue
        tf_ch = ctf.fit_template(zc[ok])
        if tf_ch is not None and np.isfinite(tf_ch["R"]) and tf_ch["R"] > 0:
            R_ch_list.append(float(tf_ch["R"]))
    R_ch_med = float(np.median(R_ch_list)) if R_ch_list else float("nan")

    # 5×5 s 子段自由拟合半径的中位
    seg_len = int(5 * FS)
    R_seg_list = []
    for s in range(0, n - seg_len + 1, seg_len):
        pseg = y[s:s + seg_len]
        pseg = pseg[np.isfinite(pseg)]
        if len(pseg) < 64:
            continue
        tf_s = ctf.fit_template(pseg)
        if tf_s is not None and np.isfinite(tf_s["R"]) and tf_s["R"] > 0:
            R_seg_list.append(float(tf_s["R"]))
    R_seg_med = float(np.median(R_seg_list)) if R_seg_list else float("nan")

    # Huber 鲁棒拟合（fit_template 已算）
    if np.isfinite(tf.get("R_huber", np.nan)):
        R_hub = float(tf["R_huber"])
        c_hub = complex(tf["c_huber"]) if np.isfinite(tf["c_huber"].real) else None
    else:
        R_hub, c_hub = float("nan"), None

    # ---- 生成各方法圆心 ----
    methods = {}
    disp_free = cfs.phase_to_um(y - c0)
    methods["free"] = {"c": c0, "R_used": R0, "resid_pct": resid0, "disp": disp_free}

    c_fix0, rp0 = fit_circle_fixed_R(pts, R0, c0)
    if c_fix0 is not None:
        methods["fix_R0"] = {"c": c_fix0, "R_used": R0, "resid_pct": rp0,
                             "disp": cfs.phase_to_um(y - c_fix0)}

    if np.isfinite(R_ch_med) and R_ch_med > 0:
        c_ch, rp_ch = fit_circle_fixed_R(pts, R_ch_med, c0)
        if c_ch is not None:
            methods["fix_Rch"] = {"c": c_ch, "R_used": R_ch_med, "resid_pct": rp_ch,
                                  "disp": cfs.phase_to_um(y - c_ch)}

    if np.isfinite(R_seg_med) and R_seg_med > 0:
        c_seg, rp_seg = fit_circle_fixed_R(pts, R_seg_med, c0)
        if c_seg is not None:
            methods["fix_Rseg"] = {"c": c_seg, "R_used": R_seg_med, "resid_pct": rp_seg,
                                   "disp": cfs.phase_to_um(y - c_seg)}

    if np.isfinite(R_hub) and R_hub > 0:
        c_fh, rp_fh = fit_circle_fixed_R(pts, R_hub, c_hub if c_hub is not None else c0)
        if c_fh is not None:
            methods["fix_Rhuber"] = {"c": c_fh, "R_used": R_hub, "resid_pct": rp_fh,
                                     "disp": cfs.phase_to_um(y - c_fh)}

    if c_hub is not None:
        methods["huber"] = {"c": c_hub, "R_used": R_hub, "resid_pct": float(tf["resid_huber"]) * 100.0,
                            "disp": cfs.phase_to_um(y - c_hub)}

    # ---- 指标 ----
    base_metrics = metrics_of(disp_free)
    out_methods = {}
    for key, md in methods.items():
        mm = metrics_of(md["disp"])
        rowm = {
            "snr8_db": mm["snr8_db"],
            "periodicity": mm["periodicity"],
            "peak_hz": mm["peak_hz"],
            "excess_rms8_um": mm["excess_rms8_um"],
            "std_um": mm["std_um"],
            "corr_bp_vs_free": 1.0 if key == "free" else corr_with(md["disp"], disp_free),
            "std_ratio": mm["std_um"] / base_metrics["std_um"] if base_metrics["std_um"] > 0 else np.nan,
            "excess_ratio": (mm["excess_rms8_um"] / base_metrics["excess_rms8_um"]
                             if base_metrics["excess_rms8_um"] > 0 else np.nan),
            "shift_pct_R0": abs(md["c"] - c0) / R0 * 100.0,
            "R_used": md["R_used"],
            "resid_pct": md["resid_pct"],
            "cx": md["c"].real, "cy": md["c"].imag,
        }
        out_methods[key] = rowm

    # ---- 半径敏感度扫描（固定 R = ratio·R0）----
    grid = []
    for rr in GRID_RATIOS:
        c_g, rp_g = fit_circle_fixed_R(pts, rr * R0, c0)
        if c_g is None:
            continue
        d_g = cfs.phase_to_um(y - c_g)
        mm = metrics_of(d_g)
        grid.append({
            "file": path.name, "ratio": float(rr), "R_fix": float(rr * R0),
            "snr8_db": mm["snr8_db"], "periodicity": mm["periodicity"],
            "peak_hz": mm["peak_hz"], "std_um": mm["std_um"],
            "std_ratio": mm["std_um"] / base_metrics["std_um"] if base_metrics["std_um"] > 0 else np.nan,
            "corr_bp_vs_free": corr_with(d_g, disp_free),
            "shift_pct_R0": abs(c_g - c0) / R0 * 100.0,
            "resid_pct": rp_g,
        })

    # ---- 汇总 row ----
    def pack(prefix, mm):
        return {f"{prefix}_{k}": v for k, v in mm.items()}

    row = {
        "file": path.name, "stem": safe_stem(path.name), "bin": chosen_bin, "frames": int(n),
        "share1_pulse": share1, "R0": R0, "cx0": c0.real, "cy0": c0.imag,
        "resid0_pct": resid0, "cov0": cov0, "arc0": arc0,
        "R_ch_med": R_ch_med, "R_seg_med": R_seg_med, "R_huber": R_hub,
        "R_ch_over_R0": R_ch_med / R0 if R0 > 0 else np.nan,
        "R_seg_over_R0": R_seg_med / R0 if R0 > 0 else np.nan,
        "R_hub_over_R0": R_hub / R0 if R0 > 0 else np.nan,
    }
    for key in ["free", "fix_R0", "fix_Rch", "fix_Rseg", "fix_Rhuber", "huber"]:
        if key in out_methods:
            row.update(pack(key, out_methods[key]))
    row["elapsed_s"] = round(time.time() - t0, 2)

    # ---- 单文件图 ----
    make_file_plot(out_dir / f"fr_{safe_stem(path.name)}.png", path.name, y, c0, R0, methods, grid,
                   base_metrics, out_methods, chosen_bin)

    print(f"[done] {path.name[:30]:30s} bin{chosen_bin} R0={R0:8.0f} Rch/R0={row['R_ch_over_R0']:5.2f} "
          f"Rseg/R0={row['R_seg_over_R0']:5.2f} | free {base_metrics['snr8_db']:5.1f} "
          f"fixRch {out_methods.get('fix_Rch', {}).get('snr8_db', float('nan')):5.1f} "
          f"fixRseg {out_methods.get('fix_Rseg', {}).get('snr8_db', float('nan')):5.1f} "
          f"huber {out_methods.get('huber', {}).get('snr8_db', float('nan')):5.1f} "
          f"corr {out_methods.get('fix_Rch', {}).get('corr_bp_vs_free', float('nan')):.3f} "
          f"({row['elapsed_s']}s)")
    return row, grid, dict(y=y, methods=methods, c0=c0, R0=R0)


def make_file_plot(fname, name, y, c0, R0, methods, grid, base_metrics, out_methods, chosen_bin):
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.6), constrained_layout=True)
    # (a) 点云 + 圆 + 圆心
    ax = axes[0, 0]
    ax.scatter(y.real, y.imag, s=1.0, alpha=0.28, color="#7a7a7a", edgecolors="none", rasterized=True)
    ax.add_patch(Circle((c0.real, c0.imag), R0, fill=False, color="black", lw=1.3, ls="--", label=f"free R0={R0:.0f}"))
    ax.scatter([c0.real], [c0.imag], marker="x", s=70, color="black", lw=1.6, zorder=6)
    cols = {"fix_Rch": "#1f77b4", "fix_Rseg": "#2ca02c", "huber": "#ff7f0e", "fix_Rhuber": "#9467bd"}
    for key, col in cols.items():
        if key in methods:
            md = methods[key]
            ax.add_patch(Circle((md["c"].real, md["c"].imag), md["R_used"], fill=False, color=col, lw=1.1, alpha=0.9,
                                label=f"{key} R={md['R_used']:.0f}"))
            ax.scatter([md["c"].real], [md["c"].imag], s=36, color=col, marker="o", zorder=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"点云 + 拟合圆/圆心（bin{chosen_bin}）", fontsize=10)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="best")
    ax.grid(alpha=0.2)

    # (b) 8 s 波形对比
    ax = axes[0, 1]
    i0, i1 = int(5 * FS), int(13 * FS)
    t = np.arange(len(y)) / FS
    dfree = methods["free"]["disp"]
    ax.plot(t[i0:i1], dfree[i0:i1] - np.mean(dfree[i0:i1]), color="#7a7a7a", lw=0.9,
            label=f"free SNR8 {base_metrics['snr8_db']:.1f} dB")
    for key, col in [("fix_Rch", "#1f77b4"), ("fix_Rseg", "#2ca02c"), ("huber", "#ff7f0e")]:
        if key in methods:
            d = methods[key]["disp"]
            r = out_methods.get(key, {})
            ax.plot(t[i0:i1], d[i0:i1] - np.mean(d[i0:i1]), color=col, lw=0.8, alpha=0.85,
                    label=f"{key} SNR8 {r.get('snr8_db', np.nan):.1f} dB  r={r.get('corr_bp_vs_free', np.nan):.2f}")
    ax.set_title("8 s 放大（5–13 s）：解缠位移", fontsize=10)
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("位移 (µm)")
    ax.legend(fontsize=6.8, loc="upper right"); ax.grid(alpha=0.25); ax.tick_params(labelsize=7)

    # (c) PSD 0.3–5 Hz
    ax = axes[1, 0]
    for key, col in [("free", "#7a7a7a"), ("fix_Rch", "#1f77b4"), ("fix_Rseg", "#2ca02c"), ("huber", "#ff7f0e")]:
        if key in methods:
            f, P = signal.welch(np.nan_to_num(methods[key]["disp"], nan=0.0), fs=FS, nperseg=2048)
            k = (f >= 0.3) & (f <= 5.0)
            ax.plot(f[k], 10 * np.log10(np.maximum(P[k], 1e-12)), color=col, lw=0.9, alpha=0.85, label=key)
    ax.set_title("位移 PSD（0.3–5 Hz）", fontsize=10)
    ax.set_xlabel("频率 (Hz)"); ax.set_ylabel("PSD (dB µm²/Hz)")
    ax.legend(fontsize=7); ax.grid(alpha=0.25); ax.tick_params(labelsize=7)

    # (d) SNR8 vs R/R0 扫描
    ax = axes[1, 1]
    if grid:
        rr = [g["ratio"] for g in grid]
        ss = [g["snr8_db"] for g in grid]
        ax.plot(rr, ss, "o-", color="#1f77b4", lw=1.2, ms=4, label="本文件 SNR8")
        ax.axvline(1.0, color="#7a7a7a", ls="--", lw=0.9)
        ax.axhline(base_metrics["snr8_db"], color="#7a7a7a", ls=":", lw=0.9, label="free 基线")
        for key, col in [("fix_Rch", "#1f77b4"), ("fix_Rseg", "#2ca02c"), ("huber", "#ff7f0e")]:
            if key in out_methods:
                ax.axvline(out_methods[key]["R_used"] / R0 if R0 > 0 else np.nan, color=col, ls=":", lw=0.8, alpha=0.6)
        ax.set_xlabel("固定半径 R / R0"); ax.set_ylabel("SNR8 (dB)")
        ax.set_title("半径敏感度：固定 R=r·R0 时 SNR8", fontsize=10)
        ax.legend(fontsize=7); ax.grid(alpha=0.25); ax.tick_params(labelsize=7)
    fig.suptitle(f"{name}  bin{chosen_bin}  R0={R0:.0f}  Rch/R0={out_methods.get('fix_Rch', {}).get('R_used', float('nan')) / R0:.2f}  "
                 f"free 残差 {methods['free']['resid_pct']:.1f}%", fontsize=11)
    fig.savefig(fname, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None, help="缺省=当前时间（秒）")
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--out-dir", default="outputs/fixed_radius_study")
    args = ap.parse_args()

    fss.HF_BAND = NOISE_BAND
    seed = args.seed if args.seed is not None else int(time.time())
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"seed={seed}  n={len(chosen)}  center={args.center_cm} cm ±{args.half_width} bin  "
          f"固定半径变体：R0 / Rch(12通道中位) / Rseg(5段中位) / Rhuber；含扫描 R/R0={GRID_RATIOS}")
    for p in chosen:
        print("  -", p.name)

    t0 = time.time()
    rows, grid_rows, store = [], [], {}
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        row, grid, st = process_file(p, args, out_dir)
        rows.append(row)
        grid_rows.extend(grid)
        store[row["file"]] = st

    # ---- CSV / JSON ----
    with open(out_dir / "fixed_radius_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(out_dir / "fixed_radius_grid.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid_rows[0].keys()))
        w.writeheader(); w.writerows(grid_rows)

    def arr(key):
        return np.array([float(r.get(key, np.nan)) for r in rows], dtype=float)

    nf = len(rows)
    stats = {"seed": seed, "n_files": nf}
    for key in ["free", "fix_R0", "fix_Rch", "fix_Rseg", "fix_Rhuber", "huber"]:
        if f"{key}_snr8_db" in rows[0]:
            s = arr(f"{key}_snr8_db")
            stats[f"{key}_snr8_mean"] = float(np.nanmean(s))
            stats[f"{key}_snr8_med"] = float(np.nanmedian(s))
            stats[f"{key}_period_mean"] = float(np.nanmean(arr(f"{key}_periodicity")))
            stats[f"{key}_corr_med"] = float(np.nanmedian(arr(f"{key}_corr_bp_vs_free")))
            stats[f"{key}_stdratio_med"] = float(np.nanmedian(arr(f"{key}_std_ratio")))
            stats[f"{key}_shift_pct_med"] = float(np.nanmedian(arr(f"{key}_shift_pct_R0")))
    for key in ["fix_R0", "fix_Rch", "fix_Rseg", "fix_Rhuber", "huber"]:
        if f"{key}_snr8_db" in rows[0]:
            g = arr(f"{key}_snr8_db") - arr("free_snr8_db")
            stats[f"{key}_gain_med"] = float(np.nanmedian(g))
            stats[f"{key}_gain_mean"] = float(np.nanmean(g))
            stats[f"{key}_wins"] = int(np.sum(g > 0.05))
            stats[f"{key}_losses"] = int(np.sum(g < -0.05))
            stats[f"{key}_flat"] = int(np.sum(np.abs(g) <= 0.05))
    stats["Rch_over_R0_med"] = float(np.nanmedian(arr("R_ch_over_R0")))
    stats["Rseg_over_R0_med"] = float(np.nanmedian(arr("R_seg_over_R0")))
    stats["Rhub_over_R0_med"] = float(np.nanmedian(arr("R_hub_over_R0")))

    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"config": {"seed": seed, "n_files": nf, "center_cm": args.center_cm,
                              "half_width": args.half_width, "pulse_band": list(PULSE_BAND),
                              "noise_band": list(NOISE_BAND), "grid_ratios": list(GRID_RATIOS),
                              "files": [r["file"] for r in rows]},
                   "stats": stats, "per_file": rows}, fh, ensure_ascii=False, indent=2)
    with open(out_dir / "summary_text.txt", "w", encoding="utf-8") as fh:
        fh.write(f"seed={seed} n={nf}\n")
        for k, v in stats.items():
            fh.write(f"{k}={v}\n")

    print("\n===== 汇总 =====")
    for k, v in stats.items():
        print(f"  {k:28s} {v}")

    # ---- 汇总图 ----
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2), constrained_layout=True)
    ax = axes[0, 0]
    sf = arr("free_snr8_db"); sk = arr("fix_Rch_snr8_db")
    for i in range(nf):
        ax.plot([0, 1], [sf[i], sk[i]], color="#999999", lw=0.8, alpha=0.6)
    ax.scatter(np.zeros(nf), sf, s=26, color="#7a7a7a", zorder=3, label="free（整段自由拟合）")
    ax.scatter(np.ones(nf), sk, s=26, color="#1f77b4", zorder=3, label="fix_Rch（固定半径=12通道中位）")
    ax.hlines(np.nanmedian(sf), -0.15, 0.15, color="#333333", lw=1.6)
    ax.hlines(np.nanmedian(sk), 0.85, 1.15, color="#1f77b4", lw=1.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["free", "fix_Rch"], fontsize=9)
    ax.set_ylabel("SNR8 (dB)")
    gg = sk - sf
    ax.set_title(f"SNR8 配对：中位 {np.nanmedian(sf):.1f}→{np.nanmedian(sk):.1f} dB（中位增益 {np.nanmedian(gg):+.2f}；"
                 f"{int(np.sum(gg > 0.05))} 胜 / {int(np.sum(gg < -0.05))} 负）", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[0, 1]
    if grid_rows:
        rats = sorted(set(g["ratio"] for g in grid_rows))
        for r in rats:
            vals = [g["snr8_db"] for g in grid_rows if g["ratio"] == r]
            ax.plot([r] * len(vals), vals, "o", color="#bbbbbb", ms=3, alpha=0.5)
        med = [np.nanmedian([g["snr8_db"] for g in grid_rows if g["ratio"] == r]) for r in rats]
        ax.plot(rats, med, "o-", color="#1f77b4", lw=1.6, ms=5, label="SNR8 中位")
        ax.axhline(float(np.nanmedian(sf)), color="#333333", ls="--", lw=1, label="free 中位")
        ax.axvline(1.0, color="#7a7a7a", ls=":", lw=0.9)
        ax.set_xlabel("固定半径 R / R0"); ax.set_ylabel("SNR8 (dB)")
        ax.set_title("半径敏感度扫描（每点=文件；蓝=中位）", fontsize=10)
        ax.legend(fontsize=7.5); ax.grid(alpha=0.25)

    ax = axes[1, 0]
    keys = [k for k in ["fix_R0", "fix_Rch", "fix_Rseg", "fix_Rhuber", "huber"] if f"{k}_corr_bp_vs_free" in rows[0]]
    data = [arr(f"{k}_corr_bp_vs_free") for k in keys]
    bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color="#c62828", lw=1.4))
    for patch in bp["boxes"]:
        patch.set_facecolor("#bbdefb"); patch.set_edgecolor("#555555")
    ax.set_xticks(range(1, len(keys) + 1)); ax.set_xticklabels(keys, fontsize=8)
    ax.axhline(1.0, color="#999999", ls="--", lw=0.9)
    ax.set_ylabel("与 free 带通波形相关")
    ax.set_title("波形形状保持（0.7–2.5 Hz 带通相关）", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    data = [arr(f"{k}_std_ratio") for k in keys]
    bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color="#c62828", lw=1.4))
    for patch in bp["boxes"]:
        patch.set_facecolor("#ffe0b2"); patch.set_edgecolor("#555555")
    ax.set_xticks(range(1, len(keys) + 1)); ax.set_xticklabels(keys, fontsize=8)
    ax.axhline(1.0, color="#999999", ls="--", lw=0.9)
    ax.set_ylabel("位移 std / free std")
    ax.set_title("幅度标度比（固定半径会改多少绝对幅度）", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"固定半径圆拟合去直流 + 相位解缠（seed {seed}，{nf} 文件）", fontsize=12.5)
    fig.savefig(out_dir / "summary_fixed_radius.png", dpi=140)
    plt.close(fig)

    # ---- 总览：20 文件 0.7–2.5 Hz 带通波形（free vs fix_Rch）----
    ncol, nrow = 4, int(np.ceil(nf / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 2.6 * nrow), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, r in enumerate(rows):
        ax = axes[i // ncol, i % ncol]
        st = store[r["file"]]
        d_free = bandpass_disp(st["methods"]["free"]["disp"])
        t = np.arange(len(d_free)) / FS
        ax.plot(t, d_free, color="#8a8a8a", lw=0.55, alpha=0.8, label="free")
        if "fix_Rch" in st["methods"]:
            d_fx = bandpass_disp(st["methods"]["fix_Rch"]["disp"])
            ax.plot(t, d_fx, color="#1f77b4", lw=0.6, alpha=0.85, label="fix_Rch")
        short = r["file"].replace("adc_data_Raw_", "").replace(".bin", "")
        ax.set_title(f"{short}  Rch/R0={r.get('R_ch_over_R0', float('nan')):.2f}  "
                     f"SNR8 {r.get('free_snr8_db', float('nan')):.1f}→{r.get('fix_Rch_snr8_db', float('nan')):.1f} dB  "
                     f"corr={r.get('fix_Rch_corr_bp_vs_free', float('nan')):.2f}", fontsize=7.6)
        ax.tick_params(labelsize=6.5); ax.grid(alpha=0.2)
    for i in range(nf, nrow * ncol):
        axes[i // ncol, i % ncol].set_visible(False)
    axes[0, 0].legend(fontsize=6.5, loc="upper right")
    fig.suptitle(f"{nf} 文件 0.7–2.5 Hz 带通波形：free（灰） vs 固定半径 fix_Rch（蓝）（seed {seed}）", fontsize=12)
    fig.savefig(out_dir / "overview_fixed_radius.png", dpi=110)
    plt.close(fig)

    print(f"\n输出: {out_dir}  总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
