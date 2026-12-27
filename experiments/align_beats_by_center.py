"""按"每搏波峰幅度尽量相同"为唯一目标，重新求圆心。

对每个文件：
  - 沿用旧流程：25 cm±3 bin 选门 -> PCA12 合成 y
  - 圆拟合得初值 c0, R0（仅作起点与搜索范围，不进入目标函数）
  - 在 c0 的相位上检测一次搏，之后所有候选圆心都用同一批搏窗（固定窗）
  - 目标：J(c) = 每搏幅度(带通相位固定窗峰谷) 的普通 CV = std(a)/mean(a)
  - 约束：|c-c0| <= r_max*R0（只作为搜索边界，无几何惩罚项）
  - 网格粗搜 + Nelder-Mead 精修
输出 outputs/align_beats_center/
"""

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
import time
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.optimize import minimize
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import circle_template_fit as ctf
import dynamic_center_demod_study as dcd
import center_by_beat_uniformity_study as jsw

FS = float(cfg.FRAME_RATE)
DATA_DIR = Path(cfg.DATA_DIR)


def objective(y, idx, c0, rmax, c):
    """plain CV of beat amplitudes; 返回 nan-like BIG if constraint violated."""
    if abs(c - c0) > rmax:
        return 5.0
    amp = jsw.beat_amps(y, c, idx)
    cv = jsw.plain_cv(amp)
    if not np.isfinite(cv):
        return 5.0
    # guard: 圆心贴到点云上会产生尖峰假象；|y-c| 的最小值不能太小
    if np.min(np.abs(y - c)) < 0.02 * rmax + 1e-9:
        return 5.0
    return float(cv)


def search(y, idx, c0, R0, rmax_frac=1.0, nr=13, nt=48):
    rmax = rmax_frac * R0
    rmax = max(rmax, 1e-3 * max(R0, 1e-9))
    best = (9.0, c0)
    for r in np.linspace(0.0, rmax, nr):
        nang = 1 if r == 0 else nt
        for th in np.linspace(0, 2 * np.pi, nang, endpoint=False):
            c = c0 + r * np.exp(1j * th)
            v = objective(y, idx, c0, rmax, c)
            if v < best[0]:
                best = (v, c)
    # Nelder-Mead 精修（变量为相对 c0 的实/虚部）
    x0 = np.array([best[1].real - c0.real, best[1].imag - c0.imag])

    def f(x):
        return objective(y, idx, c0, rmax, c0 + x[0] + 1j * x[1])

    res = minimize(f, x0, method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 400})
    c_best = c0 + res.x[0] + 1j * res.x[1] if res.fun <= best[0] else best[1]
    v_best = min(res.fun, best[0])
    return c_best, float(v_best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--files-csv", default="outputs/dynamic_center_demod/dyn_center_main.csv",
                    help="批次 H 的 20 个文件清单")
    ap.add_argument("--rmax-frac", type=float, default=1.0)
    ap.add_argument("--nr", type=int, default=13)
    ap.add_argument("--nt", type=int, default=48)
    ap.add_argument("--prom-frac", type=float, default=0.15)
    ap.add_argument("--out-dir", default="outputs/align_beats_center")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_h = list(csv.DictReader(open(args.files_csv, encoding="utf-8-sig")))
    names = [r["file"] for r in rows_h][: args.n]
    print(f"files={len(names)} rmax={args.rmax_frac}R0 grid={args.nr}x{args.nt} prom={args.prom_frac}")

    recs = []
    for k, fn in enumerate(names, 1):
        t0 = time.time()
        p = DATA_DIR / fn
        if not p.exists():
            # 兼容清单里带 .bin 或纯 stem
            cand = list(DATA_DIR.glob(fn + "*"))
            if cand:
                p = cand[0]
            else:
                print("MISSING", fn)
                continue
        z, chosen_bin, warm = ctf.load_file_selected(p, 25.0, 3)
        z = z.astype(np.complex128)
        y, share1 = jsw.pca_composite(z)
        tf = dcd.fit_circle_dual(y)
        c0, R0 = tf["c"], tf["R"]
        det = jsw.detect_beats(y, c0, prom_frac=args.prom_frac)
        if det is None:
            print(f"[{k}/{len(names)}] {fn}: no beats")
            continue
        idx = det["idx"]
        a0 = jsw.beat_amps(y, c0, idx)
        c_best, v_best = search(y, idx, c0, R0, args.rmax_frac, args.nr, args.nt)
        a1 = jsw.beat_amps(y, c_best, idx)

        # 指标
        m0 = dcd.metrics(dcd.disp_from_center(y, np.full(len(y), c0)))
        m1 = dcd.metrics(dcd.disp_from_center(y, np.full(len(y), c_best)))
        # holdout：奇数/偶数搏分别算 CV
        def cv_of(a):
            return float(np.std(a) / max(np.mean(a), 1e-12))
        odd = np.arange(len(a0)) % 2 == 0
        even = ~odd
        rec = {
            "file": fn,
            "stem": jsw.safe_stem(fn),
            "bin": int(chosen_bin),
            "share1": round(float(share1), 4),
            "R0": round(float(R0), 2),
            "n_beats": int(len(a0)),
            "c0_real": float(c0.real), "c0_imag": float(c0.imag),
            "cb_real": float(c_best.real), "cb_imag": float(c_best.imag),
            "shift_pct_R0": round(float(abs(c_best - c0) / R0 * 100), 2),
            "shift_rad_pct_R0": round(float(((c_best - c0).real * 0 + np.real((c_best - c0) * np.conj(y.mean() - c0))) / max(abs(y.mean() - c0), 1e-9) / R0 * 100), 2),
            "cv0_plain": round(cv_of(a0), 4),
            "cv1_plain": round(cv_of(a1), 4),
            "cv0_robust": round(float(jsw.robust_cv(a0)), 4),
            "cv1_robust": round(float(jsw.robust_cv(a1)), 4),
            "p90p10_0": round(jsw.p90_p10(a0), 3),
            "p90p10_1": round(jsw.p90_p10(a1), 3),
            "amp_ratio": round(float(np.mean(a1) / max(np.mean(a0), 1e-12)), 3),
            "cv0_odd": round(cv_of(a0[odd]), 4), "cv1_odd": round(cv_of(a1[odd]), 4),
            "cv0_even": round(cv_of(a0[even]), 4), "cv1_even": round(cv_of(a1[even]), 4),
            "snr8_0": round(float(m0["snr8_db"]), 3),
            "snr8_1": round(float(m1["snr8_db"]), 3),
            "periodicity_0": round(float(m0["periodicity"]), 3),
            "periodicity_1": round(float(m1["periodicity"]), 3),
            "elapsed_s": round(time.time() - t0, 1),
        }
        recs.append(rec)
        print(f"[{k}/{len(names)}] {fn[:34]:34s} beats={len(a0):2d} "
              f"CV {rec['cv0_plain']*100:5.1f}% -> {rec['cv1_plain']*100:5.1f}% "
              f"(robust {rec['cv0_robust']*100:5.1f} -> {rec['cv1_robust']*100:5.1f}) "
              f"p90/10 {rec['p90p10_0']:.2f}->{rec['p90p10_1']:.2f} "
              f"amp {rec['amp_ratio']:.2f} shift {rec['shift_pct_R0']:5.1f}% "
              f"snr {rec['snr8_0']:.1f}->{rec['snr8_1']:.1f}  {rec['elapsed_s']}s")

    if recs:
        with open(out_dir / "align_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
            w.writeheader()
            w.writerows(recs)

        def col(k):
            return np.array([float(r[k]) for r in recs], float)

        cv0, cv1 = col("cv0_plain") * 100, col("cv1_plain") * 100
        red = (cv0 - cv1)
        summary = {
            "n": len(recs),
            "cv_plain_median": [float(np.median(cv0)), float(np.median(cv1))],
            "cv_plain_mean": [float(np.mean(cv0)), float(np.mean(cv1))],
            "robust_median": [float(np.median(col("cv0_robust")) * 100), float(np.median(col("cv1_robust")) * 100)],
            "p90p10_median": [float(np.median(col("p90p10_0"))), float(np.median(col("p90p10_1")))],
            "improved_count": int((cv1 < cv0).sum()),
            "improved_gt5pt": int((red > 5).sum()),
            "improved_gt10pt": int((red > 10).sum()),
            "worse_gt5pt": int((red < -5).sum()),
            "amp_ratio_median": float(np.median(col("amp_ratio"))),
            "shift_pct_median": float(np.median(col("shift_pct_R0"))),
            "dsnr_mean": float(np.mean(col("snr8_1") - col("snr8_0"))),
            "dsnr_median": float(np.median(col("snr8_1") - col("snr8_0"))),
            "dper_mean": float(np.mean(col("periodicity_1") - col("periodicity_0"))),
            "holdout_odd_median": [float(np.median(col("cv0_odd")) * 100), float(np.median(col("cv1_odd")) * 100)],
            "holdout_even_median": [float(np.median(col("cv0_even")) * 100), float(np.median(col("cv1_even")) * 100)],
        }
        with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        print("\nSUMMARY")
        for k, v in summary.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
