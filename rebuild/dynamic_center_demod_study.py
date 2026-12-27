"""批次 H：圆心随时间拟合（滑窗圆心轨迹）+ 相位解缠提取脉搏位移（20 随机文件）。

对每个文件（25 s 全段，250 Hz）：
  1) 旧选门 → Z[F,12]；PCA 相干合并 y = Z @ conj(w)（同批次 D/E/F）
  2) 静态基线：整段全部点模板圆拟合 → 固定圆心 c0；解缠 Δx_static = unwrap(arg(y-c0))·λ/4π
  3) 圆心随时间拟合（主方法）：
     - 滑窗（窗长 W、步长 S，可多组配置）逐窗对窗内全部点做几何圆拟合
       （Kasa/Pratt 双初值 → 几何 LM，取几何代价小者）→ 窗中心时刻 t_k 的圆心 c_k、半径 R_k、相对残差 rho_k；
     - 剔除不可信窗：非有限 / R_k 离整段 R0 太远（<0.03R0 或 >30R0）/ rho_k>0.30；
     - 用稳健三次平滑样条（make_smoothing_spline + 3 轮 Cauchy 重加权）对 c_k 的实/虚部
       随时间平滑 → C_sm(t)；同时保留未平滑线性插值版 C_raw(t) 作对照；
     - 逐样本减 C(t)：Δx(t)=unwrap(arg(y - C(t)))·λ/4π；
  4) 指标同旧口径：SNR8、periodicity、peak_hz、excess_rms8、std/max 位移；
  5) 多配置扫描（由脚本自动选主配置；默认 8 s 窗 / 1 s 步长）：
       (4s,0.5s), (8s,1s), (8s,2s), (12s,1s), (12s,2s)
  6) 输出：每文件 4 联图（全段波形/8s放大/PSD/点云+圆心轨迹）、20 文件总览、配置对比+汇总图、
     CSV/JSON、主配置位移数组 npz。

用法：
  .venv/Scripts/python.exe rebuild/dynamic_center_demod_study.py --n 20     # 缺省种子=当前时间
"""

from __future__ import annotations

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
from matplotlib.lines import Line2D
import numpy as np
from scipy import signal, interpolate

import config as cfg
import core
import circle_fit_study as cfs
import circle_template_fit as ctf
import floor_subtract_study as fss
import mimo_dbf_study as mds

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = cfg.FRAME_RATE
PULSE_BAND = (0.7, 2.5)
NOISE_BAND = (30.0, 100.0)

CONFIGS = [
    (4.0, 0.5),
    (8.0, 1.0),
    (8.0, 2.0),
    (12.0, 1.0),
    (12.0, 2.0),
]
MAIN = (8.0, 1.0)


def safe_stem(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_\-]+", "_", Path(name).stem)


def cfg_tag(w: float, s: float) -> str:
    return f"W{w:g}_S{s:g}"


def fit_circle_dual(pts: np.ndarray):
    """Kasa/Pratt 双初值 → 几何 LM，取几何代价小者；返回 c,R,resid_rel。"""
    pts = pts[np.isfinite(pts)]
    if len(pts) < 20:
        return None
    best = None
    for init in ("kasa", "pratt"):
        try:
            c0, r0 = cfs.fit_method(pts, init)
            c, r = cfs.fit_geom(pts, c0=c0, R0=r0, loss="linear")
        except Exception:
            continue
        if not (np.isfinite(c) and np.isfinite(r) and r > 0):
            continue
        res = np.abs(pts - c) - r
        cost = float(np.mean(res * res))
        if best is None or cost < best[0]:
            best = (cost, c, float(r))
    if best is None:
        return None
    _, c, r = best
    resid = float(np.sqrt(np.mean((np.abs(pts - c) - r) ** 2)) / r)
    return {"c": c, "R": r, "resid": resid}


def smooth_complex(t_k, c_k, ok, t_full):
    """稳健平滑样条（实部/虚部各一条）；返回 (C_sm_full, C_raw_full, n_valid)。"""
    ok = np.asarray(ok, dtype=bool) & np.isfinite(c_k.real) & np.isfinite(c_k.imag)
    if ok.sum() < 2:
        return None, None, int(ok.sum())
    tv = np.asarray(t_k, float)[ok]
    cv = np.asarray(c_k, complex)[ok]
    # 原始：线性插值（两端常数外推）
    C_raw = (np.interp(t_full, tv, cv.real) + 1j * np.interp(t_full, tv, cv.imag))
    if ok.sum() < 5:
        return C_raw, C_raw, int(ok.sum())
    w = np.ones(len(tv))
    sx = sy = None
    for _ in range(3):
        try:
            sx = interpolate.make_smoothing_spline(tv, cv.real, w=w)
            sy = interpolate.make_smoothing_spline(tv, cv.imag, w=w)
        except Exception:
            sx = sy = None
            break
        rr = np.hypot(cv.real - sx(tv), cv.imag - sy(tv))
        med = float(np.median(rr))
        mad = 1.4826 * float(np.median(np.abs(rr - med))) + 1e-9
        u = rr / (4.5 * mad)
        w = np.clip(1.0 / (1.0 + u * u), 1e-3, 1.0)
    if sx is None:
        return C_raw, C_raw, int(ok.sum())
    tq = np.clip(t_full, tv[0], tv[-1])
    C_sm = np.asarray(sx(tq)) + 1j * np.asarray(sy(tq))
    return C_sm, C_raw, int(ok.sum())


def disp_from_center(y, C):
    ph = np.angle(y - C)
    m = np.isfinite(ph)
    out = np.full(len(y), np.nan)
    if m.any():
        out[m] = np.unwrap(ph[m])
    return out * cfg.LAMBDA / (4 * np.pi) * 1e6


def metrics(disp):
    m = fss.channel_metrics(disp)
    return {
        "snr8_db": float(m.get("snr8_db", np.nan)),
        "periodicity": float(m.get("periodicity", np.nan)),
        "snr_peak_db": float(m.get("snr_peak_db", np.nan)),
        "peak_hz": float(m.get("peak_hz", np.nan)),
        "excess_rms8_um": float(m.get("excess_rms8_um", np.nan)),
        "std_um": float(np.nanstd(disp)),
        "max_abs_um": float(np.nanmax(np.abs(disp - np.nanmean(disp)))),
    }


def bandpass_disp(disp, lo, hi):
    x = np.asarray(disp, float).copy()
    m = np.isfinite(x)
    if not m.all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[m], x[m])
    return core.bandpass(x, lo, hi, fs=FS, order=4)


def window_track(y, win_s, step_s, c0, R0):
    n = len(y)
    win = int(round(win_s * FS))
    step = int(round(step_s * FS))
    starts = np.arange(0, max(n - win + 1, 1), step)
    t_k = (starts + (win - 1) / 2.0) / FS
    c_list = np.full(len(starts), np.nan + 1j * np.nan)
    R_list = np.full(len(starts), np.nan)
    rho_list = np.full(len(starts), np.nan)
    ok = np.zeros(len(starts), dtype=bool)
    for i, s in enumerate(starts):
        res = fit_circle_dual(y[s:s + win])
        if res is None:
            continue
        c, R, rho = res["c"], res["R"], res["resid"]
        c_list[i], R_list[i], rho_list[i] = c, R, rho
        good = (np.isfinite(R) and R > 0 and rho <= 0.30 and
                (not np.isfinite(R0) or (0.03 * R0 <= R <= 30.0 * R0)))
        ok[i] = bool(good)
    return {"t": t_k, "c": c_list, "R": R_list, "rho": rho_list, "ok": ok}


def process_file(path: Path, args, out_dir: Path):
    t0 = time.time()
    z, chosen_bin, warmup = ctf.load_file_selected(path, args.center_cm, args.half_width)
    z = z.astype(np.complex128)
    n, n_ch = z.shape
    for ch in range(n_ch):
        good = np.isfinite(z[:, ch])
        if not good.all():
            idx = np.arange(n)
            z[:, ch] = (np.interp(idx, idx[good], z[good, ch].real)
                        + 1j * np.interp(idx, idx[good], z[good, ch].imag))

    # ---- PCA 合并 ----
    mu = np.mean(z, axis=0)
    dZ = z - mu
    dP = mds.cbandpass(dZ, *PULSE_BAND)
    wP, VP = mds.cov_eig(dP)
    w = VP[:, 0]
    y = z @ np.conj(w)
    share1 = float(wP[0] / max(wP.sum(), 1e-18))

    # ---- 静态圆心基线 ----
    st = fit_circle_dual(y)
    c0 = st["c"] if st is not None else complex(np.mean(y))
    R0 = float(st["R"]) if st is not None else 0.0
    disp_static = disp_from_center(y, np.full(n, c0, dtype=complex))
    m_static = metrics(disp_static)
    m_static.update({"R": R0, "resid_pct": (st["resid"] * 100 if st is not None else np.nan)})

    t_full = np.arange(n) / FS
    cfg_store = {}
    for (ws, ss) in CONFIGS:
        tag = cfg_tag(ws, ss)
        tr = window_track(y, ws, ss, c0, R0)
        C_sm, C_raw, n_valid = smooth_complex(tr["t"], tr["c"], tr["ok"], t_full)
        if C_sm is None:
            C_sm = np.full(n, c0, dtype=complex)
            C_raw = C_sm
        disp_sm = disp_from_center(y, C_sm)
        disp_raw = disp_from_center(y, C_raw)
        # 圆心轨迹幅度（相对静态半径 R0）
        exc = float(np.nanmedian(np.abs(C_sm - np.nanmean(C_sm)))) / max(R0, 1e-9) * 100.0
        cfg_store[tag] = {
            "win_s": ws, "step_s": ss, "track": tr,
            "C_sm": C_sm, "C_raw": C_raw, "disp_sm": disp_sm, "disp_raw": disp_raw,
            "m_sm": metrics(disp_sm), "m_raw": metrics(disp_raw),
            "n_windows": int(len(tr["t"])), "n_valid": int(n_valid),
            "center_exc_pct_R0": exc,
        }
        # 主配置的位移保存
    # rows for csv
    rows = []
    for name, variant, tag, m, extra in (
        [("static", "static", "-", m_static, {})]
        + [(f"{tag}_{v}", v, tag, cfg_store[tag][f"m_{v}"], {
            "n_windows": cfg_store[tag]["n_windows"], "n_valid": cfg_store[tag]["n_valid"],
            "center_exc_pct_R0": cfg_store[tag]["center_exc_pct_R0"]})
           for tag in cfg_store for v in ("sm", "raw")]
    ):
        rows.append({
            "file": path.name, "stem": safe_stem(path.name), "bin": chosen_bin, "frames": int(n),
            "share1_pulse": share1, "method": name, "variant": variant, "config": tag,
            "snr8_db": m["snr8_db"], "periodicity": m["periodicity"],
            "snr_peak_db": m["snr_peak_db"], "peak_hz": m["peak_hz"],
            "excess_rms8_um": m["excess_rms8_um"], "std_um": m["std_um"], "max_abs_um": m["max_abs_um"],
            "n_windows": extra.get("n_windows", np.nan), "n_valid": extra.get("n_valid", np.nan),
            "center_exc_pct_R0": extra.get("center_exc_pct_R0", np.nan),
            "static_R": R0, "static_resid_pct": m_static["resid_pct"],
            "gain_vs_static_db": m["snr8_db"] - m_static["snr8_db"],
        })

    print(f"[done] {path.name[:30]:30s} bin{chosen_bin} static SNR8={m_static['snr8_db']:5.1f}  " +
          "  ".join(f"{tag}:{cfg_store[tag]['m_sm']['snr8_db']:5.1f}" for tag in cfg_store) +
          f"  ({time.time()-t0:.1f}s)")

    return {
        "file": path.name, "stem": safe_stem(path.name), "bin": chosen_bin,
        "y": y, "t": t_full, "c0": c0, "R0": R0, "st": st,
        "disp_static": disp_static, "m_static": m_static,
        "configs": cfg_store, "share1": share1, "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None, help="缺省=当前时间（秒）")
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--out-dir", default="rebuild/outputs/dynamic_center_demod")
    args = ap.parse_args()

    fss.HF_BAND = NOISE_BAND
    seed = args.seed if args.seed is not None else int(time.time())
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"seed={seed} n={len(chosen)} center={args.center_cm}cm±{args.half_width}bin "
          f"configs={[f'{w:g}s/{s:g}s' for w, s in CONFIGS]} (主配置 {MAIN[0]:g}s/{MAIN[1]:g}s)")
    for p in chosen:
        print("  -", p.name)

    t0 = time.time()
    store = {}
    all_rows = []
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        r = process_file(p, args, out_dir)
        store[r["file"]] = r
        all_rows.extend(r["rows"])

    files_order = [f for f in store.keys()]
    nf = len(files_order)

    # ---- 配置汇总统计（选主配置用） ----
    def arr_method(rows, method, key):
        d = {r["file"]: r for r in rows if r["method"] == method}
        return np.array([float(d[f][key]) for f in files_order])

    static_snr = arr_method(all_rows, "static", "snr8_db")
    static_per = arr_method(all_rows, "static", "periodicity")
    config_stats = {}
    for (ws, ss) in CONFIGS:
        tag = cfg_tag(ws, ss)
        for v in ("sm", "raw"):
            method = f"{tag}_{v}"
            snr = arr_method(all_rows, method, "snr8_db")
            per = arr_method(all_rows, method, "periodicity")
            pk = arr_method(all_rows, method, "peak_hz")
            gain = snr - static_snr
            config_stats[method] = {
                "win_s": ws, "step_s": ss, "variant": v,
                "snr8_mean": float(np.nanmean(snr)), "snr8_med": float(np.nanmedian(snr)),
                "gain_mean": float(np.nanmean(gain)), "gain_med": float(np.nanmedian(gain)),
                "wins": int(np.sum(gain > 0.05)), "losses": int(np.sum(gain < -0.05)),
                "flat": int(np.sum(np.abs(gain) <= 0.05)),
                "period_mean": float(np.nanmean(per)),
                "peak_med": float(np.nanmedian(pk)),
                "peak_within_005": int(np.sum(np.abs(pk - arr_method(all_rows, "static", "peak_hz")) <= 0.05)),
                "center_exc_med_pct": float(np.nanmedian(arr_method(all_rows, method, "center_exc_pct_R0"))),
                "valid_frac_mean": float(np.nanmean(
                    [store[f]["configs"][tag]["n_valid"] / max(store[f]["configs"][tag]["n_windows"], 1) for f in files_order])),
            }
    # 选主配置：优先平滑版中位 SNR8 最高（并列看均值）
    best_method = max([f"{cfg_tag(w,s)}_sm" for w, s in CONFIGS],
                      key=lambda m: (config_stats[m]["snr8_med"], config_stats[m]["snr8_mean"]))
    best_tag = best_method[:-3]
    best_pair = next((w, s) for w, s in CONFIGS if cfg_tag(w, s) == best_tag)
    print(f"\n最佳配置（按中位 SNR8）: {best_tag} ({best_pair[0]:g}s/{best_pair[1]:g}s), method={best_method}")

    stats = {
        "seed": seed, "n_files": nf, "configs": [f"{w:g}s/{s:g}s" for w, s in CONFIGS],
        "best_method": best_method, "best_config": f"{best_pair[0]:g}s/{best_pair[1]:g}s",
        "static": {
            "snr8_mean": float(np.nanmean(static_snr)), "snr8_med": float(np.nanmedian(static_snr)),
            "period_mean": float(np.nanmean(static_per)),
            "peak_med": float(np.nanmedian(arr_method(all_rows, "static", "peak_hz"))),
            "excess_rms_med": float(np.nanmedian(arr_method(all_rows, "static", "excess_rms8_um"))),
        },
        "by_config": config_stats,
    }

    # CSV / JSON
    with open(out_dir / "dyn_center_all.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    # main config wide table
    main_rows = []
    for f in files_order:
        r = store[f]
        cs = r["configs"][best_tag]
        main_rows.append({
            "file": f, "bin": r["bin"], "share1_pulse": r["share1"],
            "static_R": r["R0"], "static_resid_pct": r["m_static"]["resid_pct"],
            "static_snr8_db": r["m_static"]["snr8_db"], "static_periodicity": r["m_static"]["periodicity"],
            "static_peak_hz": r["m_static"]["peak_hz"], "static_excess_rms8_um": r["m_static"]["excess_rms8_um"],
            "dyn_snr8_db": cs["m_sm"]["snr8_db"], "dyn_periodicity": cs["m_sm"]["periodicity"],
            "dyn_peak_hz": cs["m_sm"]["peak_hz"], "dyn_excess_rms8_um": cs["m_sm"]["excess_rms8_um"],
            "dyn_raw_snr8_db": cs["m_raw"]["snr8_db"],
            "gain_db": cs["m_sm"]["snr8_db"] - r["m_static"]["snr8_db"],
            "n_windows": cs["n_windows"], "n_valid": cs["n_valid"],
            "center_exc_pct_R0": cs["center_exc_pct_R0"],
        })
    with open(out_dir / "dyn_center_main.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(main_rows[0].keys()))
        w.writeheader(); w.writerows(main_rows)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"stats": stats, "configs": CONFIGS,
                   "files": files_order, "main_table": main_rows}, fh, ensure_ascii=False, indent=2)
    with open(out_dir / "summary_text.txt", "w", encoding="utf-8") as fh:
        fh.write(f"seed={seed} n={nf}\n")
        fh.write(f"static SNR8 mean={stats['static']['snr8_mean']:.2f} med={stats['static']['snr8_med']:.2f}\n")
        for m, s in config_stats.items():
            fh.write(f"{m:16s} snr_mean={s['snr8_mean']:6.2f} med={s['snr8_med']:6.2f} "
                     f"gain_med={s['gain_med']:+5.2f} W/L/F={s['wins']}/{s['losses']}/{s['flat']} "
                     f"period={s['period_mean']:.3f} exc_med%={s['center_exc_med_pct']:.1f} valid={s['valid_frac_mean']*100:.0f}%\n")

    print("\n===== 配置汇总（按文件均值/中位） =====")
    print(f"{'method':16s} {'SNR mean':>8s} {'med':>6s} {'gain_med':>8s} {'W/L/F':>8s} {'per':>6s} {'exc%':>6s} {'valid%':>6s}")
    for m, s in config_stats.items():
        print(f"{m:16s} {s['snr8_mean']:8.2f} {s['snr8_med']:6.2f} {s['gain_med']:+8.2f} "
              f"{s['wins']:2d}/{s['losses']:2d}/{s['flat']:2d} {s['period_mean']:6.3f} "
              f"{s['center_exc_med_pct']:6.1f} {s['valid_frac_mean']*100:6.0f}")

    # ---- 主配置每文件图 ----
    for f in files_order:
        r = store[f]
        t = r["t"]; n = len(t)
        c0 = r["c0"]; cs = r["configs"][best_tag]
        d_static = r["disp_static"] - np.nanmean(r["disp_static"])
        d_dyn = cs["disp_sm"] - np.nanmean(cs["disp_sm"])
        d_raw = cs["disp_raw"] - np.nanmean(cs["disp_raw"])
        i0, i1 = int(5 * FS), int(13 * FS)

        fig, axes = plt.subplots(2, 2, figsize=(14.2, 8.4), constrained_layout=True)
        ax = axes[0, 0]
        ax.plot(t, d_static, color="#9a9a9a", lw=0.6, alpha=0.8, label="静态圆心（整段圆）")
        ax.plot(t, d_raw, color="#ff7f0e", lw=0.55, alpha=0.55, label="圆心轨迹（未平滑）")
        ax.plot(t, d_dyn, color="#1f77b4", lw=0.75, alpha=0.9, label=f"圆心轨迹（平滑 {best_tag}）")
        ax.set_title(f"全段 25 s 解缠位移：SNR8 静态 {r['m_static']['snr8_db']:.1f} → 动态 {cs['m_sm']['snr8_db']:.1f} dB"
                     f"（{cs['m_sm']['snr8_db']-r['m_static']['snr8_db']:+.1f}）", fontsize=10)
        ax.set_xlabel("时间 (s)"); ax.set_ylabel("位移 (µm)"); ax.legend(fontsize=7.5); ax.grid(alpha=0.25)

        ax = axes[0, 1]
        ax.plot(t[i0:i1], d_static[i0:i1] - np.mean(d_static[i0:i1]), color="#9a9a9a", lw=0.9, alpha=0.85, label="静态圆心")
        ax.plot(t[i0:i1], d_dyn[i0:i1] - np.mean(d_dyn[i0:i1]), color="#1f77b4", lw=1.1, alpha=0.95, label="动态圆心（平滑）")
        ax.set_title("8 s 放大（5–13 s，解缠位移）", fontsize=10)
        ax.set_xlabel("时间 (s)"); ax.set_ylabel("位移 (µm)"); ax.legend(fontsize=8); ax.grid(alpha=0.25)

        ax = axes[1, 0]
        for disp, col, lab in [(d_static, "#9a9a9a", "静态圆心"), (d_raw, "#ff7f0e", "动态·未平滑"), (d_dyn, "#1f77b4", "动态·平滑")]:
            fq, P = signal.welch(np.nan_to_num(disp, nan=0.0), fs=FS, nperseg=2048)
            k = (fq >= 0.3) & (fq <= 5.0)
            ax.plot(fq[k], 10 * np.log10(np.maximum(P[k], 1e-12)), color=col, lw=1.0, alpha=0.9, label=lab)
        ax.set_title(f"位移 PSD（0.3–5 Hz）；静态周期 {r['m_static']['periodicity']:.2f} → 动态 {cs['m_sm']['periodicity']:.2f}", fontsize=10)
        ax.set_xlabel("频率 (Hz)"); ax.set_ylabel("PSD (dB µm²/Hz)"); ax.legend(fontsize=8); ax.grid(alpha=0.25)

        ax = axes[1, 1]
        y = r["y"]
        ax.scatter(y.real, y.imag, s=1.5, alpha=0.20, color="#7a7a7a", edgecolors="none", rasterized=True, label="PCA12 全部点")
        tr = cs["track"]
        ax.scatter(tr["c"][tr["ok"]].real, tr["c"][tr["ok"]].imag, s=22, color="#ff7f0e", alpha=0.9,
                   marker="o", edgecolors="none", label=f"逐窗圆心（{tr['ok'].sum()}/{len(tr['ok'])} 窗）")
        ax.plot(cs["C_sm"].real, cs["C_sm"].imag, color="#d62728", lw=1.8, label="平滑圆心轨迹 C(t)")
        ax.scatter([c0.real], [c0.imag], marker="x", s=80, color="#111111", lw=2.0, zorder=5, label="静态圆心 c0")
        # 视野覆盖点云 + 圆心轨迹（若圆心太远则取点云视野）
        xs = np.concatenate([y.real, cs["C_sm"].real]); ys = np.concatenate([y.imag, cs["C_sm"].imag])
        span = max(np.ptp(y.real), np.ptp(y.imag), 1e-9)
        x0, x1 = y.real.min(), y.real.max(); y0, y1 = y.imag.min(), y.imag.max()
        pad = 0.08 * span
        ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"I/Q 点云 + 圆心轨迹（圆心中位偏移 {cs['center_exc_pct_R0']:.1f}% R0；窗 {cs['win_s']:g}s / 步 {cs['step_s']:g}s）", fontsize=10)
        ax.set_xlabel("I"); ax.set_ylabel("Q"); ax.legend(fontsize=7.5, loc="best"); ax.grid(alpha=0.2)

        fig.suptitle(
            f"{r['file']}  bin{r['bin']}  首特征占比={r['share1']*100:.0f}%  "
            f"静态 R={r['R0']:.0f} 残差={r['m_static']['resid_pct']:.1f}%  "
            f"配置 {best_tag}（窗 {best_pair[0]:g}s / 步 {best_pair[1]:g}s，有效窗 {cs['n_valid']}/{cs['n_windows']}）  "
            f"period {r['m_static']['periodicity']:.2f}→{cs['m_sm']['periodicity']:.2f}  "
            f"峰 {r['m_static']['peak_hz']:.2f}→{cs['m_sm']['peak_hz']:.2f} Hz", fontsize=10.5)
        fig.savefig(out_dir / f"dyn_{r['stem']}.png", dpi=130)
        plt.close(fig)

    # ---- 总览：20 文件静态 vs 动态波形 ----
    ncol, nrow = 4, int(np.ceil(nf / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 2.9 * nrow), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, f in enumerate(files_order):
        r = store[f]; cs = r["configs"][best_tag]; ax = axes[i // ncol, i % ncol]
        t = r["t"]
        ds = r["disp_static"] - np.nanmean(r["disp_static"])
        dd = cs["disp_sm"] - np.nanmean(cs["disp_sm"])
        ax.plot(t, ds, color="#9a9a9a", lw=0.5, alpha=0.75, label="静态圆心")
        ax.plot(t, dd, color="#1f77b4", lw=0.65, alpha=0.9, label="动态圆心")
        short = f.replace("adc_data_Raw_", "").replace(".bin", "")
        ax.set_title(f"{short}  bin{r['bin']}\nSNR8 {r['m_static']['snr8_db']:.1f}→{cs['m_sm']['snr8_db']:.1f} dB "
                     f"({cs['m_sm']['snr8_db']-r['m_static']['snr8_db']:+.1f})  周期 {r['m_static']['periodicity']:.2f}→{cs['m_sm']['periodicity']:.2f}",
                     fontsize=7.6)
        ax.tick_params(labelsize=6.2); ax.grid(alpha=0.2)
    for i in range(nf, nrow * ncol):
        axes[i // ncol, i % ncol].set_visible(False)
    axes[0, 0].legend(fontsize=6.5, loc="upper right")
    fig.suptitle(f"{nf} 文件全段 25 s 解缠位移：静态圆心（灰） vs 圆心轨迹平滑（蓝），{best_tag}（seed {seed}）", fontsize=12)
    fig.savefig(out_dir / "overview_dyn_waveforms.png", dpi=110)
    plt.close(fig)

    # ---- 总览：0.7–2.5 Hz 带通后的动态波形 ----
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 2.3 * nrow), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, f in enumerate(files_order):
        r = store[f]; cs = r["configs"][best_tag]; ax = axes[i // ncol, i % ncol]
        bp = bandpass_disp(cs["disp_sm"], 0.7, 2.5)
        t = r["t"]
        ax.plot(t, bp, color="#1f77b4", lw=0.55, alpha=0.9)
        short = f.replace("adc_data_Raw_", "").replace(".bin", "")
        ax.set_title(f"{short}  动态  SNR8 {cs['m_sm']['snr8_db']:.1f} dB  周期 {cs['m_sm']['periodicity']:.2f}  峰 {cs['m_sm']['peak_hz']:.2f} Hz", fontsize=7.6)
        ax.tick_params(labelsize=6.2); ax.grid(alpha=0.2)
    for i in range(nf, nrow * ncol):
        axes[i // ncol, i % ncol].set_visible(False)
    fig.suptitle(f"圆心轨迹 + 相位解缠后 0.7–2.5 Hz 带通脉搏波形（动态 {best_tag}，seed {seed}）", fontsize=12)
    fig.savefig(out_dir / "overview_dyn_bandpass.png", dpi=110)
    plt.close(fig)

    # ---- 汇总图 ----
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), constrained_layout=True)

    ax = axes[0, 0]
    dyn_snr = arr_method(all_rows, best_method, "snr8_db")
    for i in range(nf):
        ax.plot([0, 1], [static_snr[i], dyn_snr[i]], color="#999999", lw=0.8, alpha=0.6)
    ax.scatter(np.zeros(nf), static_snr, s=28, color="#7a7a7a", zorder=3, label="静态圆心")
    ax.scatter(np.ones(nf), dyn_snr, s=28, color="#1f77b4", zorder=3, label=f"动态圆心（{best_tag}）")
    ax.hlines(np.nanmedian(static_snr), -0.15, 0.15, color="#333333", lw=1.6)
    ax.hlines(np.nanmedian(dyn_snr), 0.85, 1.15, color="#1f77b4", lw=1.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["静态圆心", f"动态圆心 {best_tag}"], fontsize=9)
    ax.set_ylabel("SNR8 (dB)")
    g = dyn_snr - static_snr
    ax.set_title(f"SNR8 配对：中位 {np.nanmedian(static_snr):.1f}→{np.nanmedian(dyn_snr):.1f} dB "
                 f"（中位增益 {np.nanmedian(g):+.2f}；{int((g>0.05).sum())} 胜 / {int((g<-0.05).sum())} 负）", fontsize=10)
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)

    ax = axes[0, 1]
    dyn_per = arr_method(all_rows, best_method, "periodicity")
    for i in range(nf):
        ax.plot([0, 1], [static_per[i], dyn_per[i]], color="#999999", lw=0.8, alpha=0.6)
    ax.scatter(np.zeros(nf), static_per, s=28, color="#7a7a7a")
    ax.scatter(np.ones(nf), dyn_per, s=28, color="#1f77b4")
    ax.hlines(np.nanmedian(static_per), -0.15, 0.15, color="#333333", lw=1.6)
    ax.hlines(np.nanmedian(dyn_per), 0.85, 1.15, color="#1f77b4", lw=1.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["静态圆心", f"动态圆心 {best_tag}"], fontsize=9)
    ax.set_ylabel("periodicity")
    ax.set_title(f"periodicity 配对（均值 {np.nanmean(static_per):.3f}→{np.nanmean(dyn_per):.3f}）", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    labels = [f"{w:g}s/{s:g}s" for w, s in CONFIGS]
    x = np.arange(len(CONFIGS))
    med_sm = [config_stats[f"{cfg_tag(w,s)}_sm"]["snr8_med"] for w, s in CONFIGS]
    med_raw = [config_stats[f"{cfg_tag(w,s)}_raw"]["snr8_med"] for w, s in CONFIGS]
    ax.plot(x, med_sm, "-o", color="#1f77b4", lw=1.8, label="动态·平滑")
    ax.plot(x, med_raw, "-s", color="#ff7f0e", lw=1.2, alpha=0.8, label="动态·未平滑")
    ax.axhline(np.nanmedian(static_snr), color="#555555", ls="--", lw=1.4, label=f"静态圆心（中位 {np.nanmedian(static_snr):.1f} dB）")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlabel("窗长/步长"); ax.set_ylabel("SNR8 中位 (dB)")
    ax.set_title("窗口长度 / 拟合间隔 对 SNR8 中位的影响", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8)

    ax = axes[1, 1]
    exc = np.array([store[f]["configs"][best_tag]["center_exc_pct_R0"] for f in files_order], float)
    gain = dyn_snr - static_snr
    ax.scatter(exc, gain, s=36, color="#1f77b4", alpha=0.85, zorder=3)
    ax.axhline(0, color="#999999", ls="--", lw=1)
    ax.set_xlabel("圆心轨迹中位偏移 / 静态半径 R0 (%)")
    ax.set_ylabel("SNR8 增益 vs 静态 (dB)")
    ax.set_title(f"圆心移动幅度 vs 增益（{best_tag}）", fontsize=10)
    ax.grid(alpha=0.25)

    fig.suptitle(f"圆心随时间拟合 + 相位解缠（seed {seed}，{nf} 文件；主配置 {best_tag}）", fontsize=12.5)
    fig.savefig(out_dir / "summary_dyn_center.png", dpi=140)
    plt.close(fig)

    # ---- 保存主配置位移数组（便于复查） ----
    npz = {}
    for f in files_order:
        r = store[f]; cs = r["configs"][best_tag]
        k = safe_stem(f)
        npz[f"{k}__t"] = r["t"]
        npz[f"{k}__static"] = r["disp_static"]
        npz[f"{k}__dyn"] = cs["disp_sm"]
        npz[f"{k}__dyn_raw"] = cs["disp_raw"]
        npz[f"{k}__C_sm"] = cs["C_sm"]
    np.savez_compressed(out_dir / "displacements_main.npz", **npz)

    with open(out_dir / "config_stats.json", "w", encoding="utf-8") as fh:
        json.dump({"seed": seed, "n_files": nf, "best_method": best_method,
                   "config_stats": config_stats}, fh, ensure_ascii=False, indent=2)

    print(f"\n输出: {out_dir}  总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
