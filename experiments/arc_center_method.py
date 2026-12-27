"""严格按用户三步法：每搏"起点—峰点—终点"弧段 + 中位幅度推半径 -> 每搏圆心 -> 插值 c(t) -> 波形。

步骤：
 1) 解相位（先用自由圆拟合圆心 c0）+ 轻滤波（0.5-8 Hz）；
    检测每搏：起点（峰前谷）、峰点、终点（峰后谷）；求各搏幅度，取中位数 A_med。
 2) 对每搏：取起点->峰点的弦 d，由 A_med 推半径 R_k = d/(2 sin(A_med/2))；
    圆心 = 弦中垂线上距弦 h=(d/2)/tan(A_med/2) 处，取使该搏弧段离散点
    sum(|y_n-c|-R_k)^2 更小的那一侧，并按该残差做 2 维精修 -> c_k。
 3) 各搏圆心按峰时刻插值（线性）得到逐时刻 c(t)，再用 angle(y-c(t)) 解缠成位移波形。
输出 outputs/arc_center_method/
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
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import circle_template_fit as ctf
import center_by_beat_uniformity_study as jsw
import dynamic_center_demod_study as dcd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = float(cfg.FRAME_RATE)
LAM = float(cfg.LAMBDA)
DATA_DIR = Path(cfg.DATA_DIR)

SOS_FIND = signal.butter(2, [0.5 / (FS / 2), 8.0 / (FS / 2)], btype="band", output="sos")
SOS_AMP = jsw.SOS_AMP  # 0.6-4 Hz，与前面"幅度 CV"口径一致


def load_y(fn):
    p = DATA_DIR / fn
    if not p.exists():
        cand = list(DATA_DIR.glob(fn + "*"))
        p = cand[0] if cand else p
    z, b, w = ctf.load_file_selected(p, 25.0, 3)
    y, share1 = jsw.pca_composite(z.astype(np.complex128))
    return y, share1, b


def segment_beats(y, c0):
    psi = np.unwrap(np.angle(y - c0))
    pb = signal.sosfiltfilt(SOS_FIND, psi)
    sd = float(np.std(pb))
    pk, _ = signal.find_peaks(pb, distance=max(1, int(0.38 * FS)), prominence=0.15 * sd)
    beats = []
    for p in pk:
        lo0, lo1 = max(0, p - int(0.40 * FS)), max(1, p - int(0.04 * FS))
        hi0, hi1 = min(len(pb) - 1, p + int(0.04 * FS)), min(len(pb), p + int(0.40 * FS))
        if lo1 <= lo0 or hi1 <= hi0:
            continue
        il = lo0 + int(np.argmin(pb[lo0:lo1]))
        ir = hi0 + int(np.argmin(pb[hi0:hi1]))
        A = pb[p] - 0.5 * (pb[il] + pb[ir])
        beats.append(dict(p=int(p), il=int(il), ir=int(ir), A=float(A)))
    return beats, pb, psi


def center_of_beat(y, b, A_med):
    """按用户第2步：由弦+中位幅度反推半径；圆心哪侧由相位增减方向决定（不是残差），并精修。"""
    y0, y1 = y[b["il"]], y[b["p"]]
    d = abs(y1 - y0)
    if d < 1e-9 or A_med < 1e-9:
        return None
    Rk = d / (2.0 * np.sin(A_med / 2.0))
    h = (d / 2.0) / np.tan(A_med / 2.0)
    mid = (y0 + y1) / 2.0
    nv = 1j * (y1 - y0) / d
    # 圆心在哪一侧由"相位怎么转"决定（一阶量）：
    # 相位从起点到峰点升高 -> 逆时针 -> 圆心在弦的左侧 = +nv 方向；降低则相反。
    dphi = float(np.angle(y1 * np.conj(y0)))
    c = mid + (nv * h if dphi >= 0 else -nv * h)
    arc = y[b["il"]:b["ir"] + 1:2]
    if len(arc) < 3:
        arc = y[b["il"]:b["ir"] + 1]

    def cost(c):
        return np.sum((np.abs(arc - c) - Rk) ** 2)

    # 2 维精修（固定 Rk），保持弧段点在这条半径 Rk 的圆上
    def resid(x):
        cc = x[0] + 1j * x[1]
        return np.abs(arc - cc) - Rk

    try:
        res = least_squares(resid, x0=[c.real, c.imag], method="lm", max_nfev=60)
        cc = res.x[0] + 1j * res.x[1]
        if cost(cc) < cost(c):
            c = cc
    except Exception:
        pass
    return dict(c=complex(c), Rk=float(Rk), d=float(d), arc_cost=float(cost(c)))


def disp_with_center(y, c_t):
    ph = np.unwrap(np.angle(y - c_t))
    return ph * LAM / (4 * np.pi) * 1e6


def amps_tv(y, c_t, idx):
    """时变圆心下的每搏幅度（与前面同口径：带通相位固定窗峰谷）。"""
    ph = np.unwrap(np.angle(y - c_t))
    pb = signal.sosfiltfilt(SOS_AMP, ph)
    vals = pb[idx]
    return vals.max(axis=1) - vals.min(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--files-csv", default="outputs/dynamic_center_demod/dyn_center_main.csv")
    ap.add_argument("--out-dir", default="outputs/arc_center_method")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    names = [r["file"] for r in csv.DictReader(open(args.files_csv, encoding="utf-8-sig"))][: args.n]
    recs = []
    store = {}
    for k, fn in enumerate(names, 1):
        t0 = time.time()
        y, share1, b = load_y(fn)
        tf = dcd.fit_circle_dual(y)
        c0, R0 = tf["c"], tf["R"]
        beats, pb, psi = segment_beats(y, c0)
        if len(beats) < 5:
            print("skip", fn, len(beats))
            continue
        A_med = float(np.median([x["A"] for x in beats]))
        cs, okb = [], []
        for bb in beats:
            r = center_of_beat(y, bb, A_med)
            if r is not None:
                cs.append(r["c"])
                okb.append(bb)
        cs = np.array(cs)
        tpk = np.array([bb["p"] for bb in okb]) / FS
        # 3) 线性插值 c(t)
        t = np.arange(len(y)) / FS
        c_t = np.interp(t, tpk, cs.real) + 1j * np.interp(t, tpk, cs.imag)
        disp = disp_with_center(y, c_t)
        disp_dc = disp - np.nanmean(disp)
        # 评价
        idx = jsw.detect_beats(y, c0, prom_frac=0.15)["idx"]
        a0 = jsw.beat_amps(y, c0, idx)
        a1 = amps_tv(y, c_t, idx)
        cv0 = float(np.std(a0) / max(np.mean(a0), 1e-12))
        cv1 = float(np.std(a1) / max(np.mean(a1), 1e-12))
        m0 = dcd.metrics(dcd.disp_from_center(y, np.full(len(y), c0)))
        m1 = dcd.metrics(disp_dc)
        e = np.abs(cs - c0) / R0
        rec = dict(file=fn, stem=jsw.safe_stem(fn), bin=int(b), share1=round(float(share1), 4),
                   R0=float(R0), n_beats=len(beats), n_ok=len(cs), A_med=float(A_med),
                   Rk_med=float(np.median([abs(x["c"] - 1) for x in okb])) if False else "",
                   shift_med_pct_R0=float(np.median(e) * 100),
                   shift_p90_pct_R0=float(np.percentile(e, 90) * 100),
                   shift_max_pct_R0=float(np.max(e) * 100),
                   cv0=round(cv0, 4), cv1=round(cv1, 4),
                   cv0_rob=round(float(jsw.robust_cv(a0)), 4), cv1_rob=round(float(jsw.robust_cv(a1)), 4),
                   amp_ratio=round(float(np.mean(a1) / max(np.mean(a0), 1e-12)), 3),
                   snr8_0=round(float(m0["snr8_db"]), 2), snr8_1=round(float(m1["snr8_db"]), 2),
                   per_0=round(float(m0["periodicity"]), 3), per_1=round(float(m1["periodicity"]), 3),
                   elapsed_s=round(time.time() - t0, 1))
        recs.append(rec)
        store[rec["stem"]] = dict(t=t, y=y, c_t=c_t, cs=cs, tpk=tpk, disp=disp_dc, c0=c0, R0=R0,
                                  rec=rec, a0=a0, a1=a1, idx=idx, beats=okb)
        print(f"[{k}/{len(names)}] {fn[:32]:32s} Amed={A_med:.4f} beats={len(cs):2d} "
              f"shift {rec['shift_med_pct_R0']:5.1f}% | CV {cv0*100:5.1f}%->{cv1*100:5.1f}% "
              f"amp {rec['amp_ratio']:.2f} snr {rec['snr8_0']:.1f}->{rec['snr8_1']:.1f}", flush=True)
        # 单文件图
        fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.0), constrained_layout=True)
        ax = axes[0]
        ax.plot(np.arange(1, len(a0) + 1), a0 / np.mean(a0), "o-", ms=3.5, lw=1.0, color="#8c8c8c",
                label=f"c0（自由拟合）CV={cv0*100:.1f}%")
        ax.plot(np.arange(1, len(a1) + 1), a1 / np.mean(a1), "o-", ms=3.5, lw=1.1, color="#d62728",
                label=f"插值圆心 c(t)  CV={cv1*100:.1f}%")
        ax.axhline(1, color="k", ls=":", lw=0.7)
        ax.set_xlabel("第几搏"); ax.set_ylabel("每搏幅度/均值")
        ax.set_title(f"{fn.replace('adc_data_Raw_','').replace('.bin','')}  每搏幅度（各自归一到均值）  中位幅度 A_med={A_med:.4f} rad", fontsize=10)
        ax.legend(fontsize=8); ax.grid(alpha=0.25)
        # 点云与每搏圆心、插值轨迹
        ax2 = axes[1]
        ys = y[::5]
        ax2.scatter(ys.real, ys.imag, s=1.3, alpha=0.22, color="#3c3c3c")
        ax2.plot(cs.real, cs.imag, ".", ms=4, color="#ff7f0e", label="每搏反推圆心 c_k")
        ax2.plot(c_t[::5].real, c_t[::5].imag, "-", lw=0.8, color="#d62728", label="插值 c(t)")
        ax2.plot(c0.real, c0.imag, "o", ms=7, color="#1f77b4", label="c0")
        ax2.set_aspect("equal", adjustable="datalim")
        ax2.set_title(f"点云与每搏圆心（中位偏离 c0 = {rec['shift_med_pct_R0']:.0f}% R0，p90 {rec['shift_p90_pct_R0']:.0f}%）")
        ax2.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5)); ax2.grid(alpha=0.2)
        # 波形（轻滤波 0.4-8）
        ax3 = axes[2]
        sos_l = signal.butter(2, [0.4 / (FS / 2), 8.0 / (FS / 2)], btype="band", output="sos")
        w0 = signal.sosfiltfilt(sos_l, dcd.disp_from_center(y, np.full(len(y), c0)))
        w1 = signal.sosfiltfilt(sos_l, disp_dc)
        i0 = int(0.3 * len(y)); i1 = min(len(y), i0 + int(8 * FS))
        ax3.plot(t[i0:i1], w0[i0:i1], color="#8c8c8c", lw=0.8, label="c0")
        ax3.plot(t[i0:i1], w1[i0:i1], color="#d62728", lw=0.8, label="c(t)")
        ax3.set_xlim(t[i0], t[i1 - 1]); ax3.set_xlabel("时间 (s)"); ax3.set_ylabel("位移 (µm)")
        ax3.set_title("轻带通位移波形 8 s 放大（灰=c0，红=插值圆心）"); ax3.legend(fontsize=8); ax3.grid(alpha=0.25)
        fig.savefig(out / f"arc_{rec['stem']}.png", dpi=118)
        plt.close(fig)

    # 汇总表
    if recs:
        with open(out / "arc_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)

        def col(k):
            return np.array([float(r[k]) for r in recs], float)

        summ = dict(n=len(recs),
                    cv_median=[float(np.median(col("cv0")) * 100), float(np.median(col("cv1")) * 100)],
                    cv_mean=[float(np.mean(col("cv0")) * 100), float(np.mean(col("cv1")) * 100)],
                    improved=int((col("cv1") < col("cv0")).sum()),
                    amp_ratio_median=float(np.median(col("amp_ratio"))),
                    shift_med_pct_R0=float(np.median(col("shift_med_pct_R0"))),
                    shift_p90_pct_R0=float(np.median(col("shift_p90_pct_R0"))),
                    dsnr_mean=float(np.mean(col("snr8_1") - col("snr8_0"))),
                    dsnr_median=float(np.median(col("snr8_1") - col("snr8_0"))),
                    dper_mean=float(np.mean(col("per_1") - col("per_0"))))
        json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print("\nSUMMARY")
        for k, v in summ.items():
            print(" ", k, v)

        # 总览：配对 CV
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
        cv0, cv1 = col("cv0") * 100, col("cv1") * 100
        order = np.argsort(cv0)
        x = np.arange(len(recs))
        for ax, v0, v1, ti in [(axes[0], cv0, cv1, "每搏高度 普通 CV (%)"),
                               (axes[1], col("snr8_0"), col("snr8_1"), "位移 SNR8 (dB)")]:
            ax.plot([x, x], [v0[order], v1[order]], color="#bbb", lw=1)
            ax.plot(x, v0[order], "o", color="#8c8c8c", ms=6, label="c0")
            ax.plot(x, v1[order], "o", color="#d62728", ms=6, label="c(t)")
            ax.set_xticks(x)
            ax.set_xticklabels([recs[i]["file"].replace("adc_data_Raw_", "").replace(".bin", "")[:12] for i in order],
                               rotation=70, ha="right", fontsize=7)
            ax.set_ylabel(ti); ax.set_title(ti + "：c0 vs 每搏圆心插值")
            ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")
        fig.savefig(out / "arc_paired_cv.png", dpi=130)
        plt.close(fig)

        # 总览：20 文件波形（轻滤波 0.4-8）
        fig, axes = plt.subplots(4, 5, figsize=(19, 12), constrained_layout=True)
        for ax, r in zip(axes.ravel(), recs):
            d = store[r["stem"]]
            sos_l = signal.butter(2, [0.4 / (FS / 2), 8.0 / (FS / 2)], btype="band", output="sos")
            w1 = signal.sosfiltfilt(sos_l, d["disp"])
            ax.plot(d["t"], w1, color="#d62728", lw=0.4)
            ax.set_xlim(0, 25)
            ax.set_title(f"{r['file'].replace('adc_data_Raw_','').replace('.bin','')[:15]}  "
                         f"{r['cv0']*100:.0f}→{r['cv1']*100:.0f}%", fontsize=8.5)
            ax.tick_params(labelsize=7); ax.grid(alpha=0.2)
        fig.suptitle("按三步法（每搏圆心→插值 c(t)）得到的位移波形（20 文件，轻带通 0.4–8 Hz）", fontsize=13)
        fig.savefig(out / "arc_overview_wave.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
