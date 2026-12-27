"""滑窗版三步法：一个窗里放 m 个搏，用多个搏的"起点→峰点"弦一起解一个圆心。

每搏 k 给两条线性方程（未知 c ∈ R²）：
   (c - mid_k) · t_k = 0        （c 落在该搏弦的中垂线上）
   (c - mid_k) · n_k = h_k      （沿中垂线偏移 h_k = (d_k/2)cot(A_med/2)，
                                  n_k 指向弧内侧，方向由起点→峰点的相位增减定）
滑窗 m 搏、步长 1 搏：对窗内 2m 条方程做最小二乘 -> c_w；再按窗中心时刻把 c_w 线性插值成 c(t)，
最后用 angle(y - c(t)) 解缠出位移波形。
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
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import circle_template_fit as ctf
import center_by_beat_uniformity_study as jsw
import dynamic_center_demod_study as dcd
import arc_center_method as acm

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = float(cfg.FRAME_RATE)
DATA_DIR = Path(cfg.DATA_DIR)
WINDOWS = [1, 3, 5, 7, 10]


def beat_chords(y, beats, A_med):
    """每搏：mid, t(弦单位方向), n(指向圆心一侧的单位法向), h"""
    out = []
    for b in beats:
        y0, y1 = y[b["il"]], y[b["p"]]
        d = abs(y1 - y0)
        if d < 1e-9:
            continue
        t = (y1 - y0) / d
        dphi = float(np.angle(y1 * np.conj(y0)))
        s = 1.0 if dphi >= 0 else -1.0
        n = s * 1j * t
        h = (d / 2.0) / np.tan(A_med / 2.0)
        out.append(dict(mid=(y0 + y1) / 2.0, t=t, n=n, h=h, d=d, p=b["p"], A=b["A"]))
    return out


def fit_center_window(chords, mode="au"):
    """最小二乘解 c。
    mode="au"   : Σ w[(c-mid)·t]^2 + Σ w[(c-mid)·n - h]^2  （用中位幅度定的 h）
    mode="perp" : Σ w[(c-mid)·t]^2                          （只用弦的垂直平分线过圆心，不用幅度）
    权重 w = d_k^2（长弦更准）
    """
    rows, rhs, wts = [], [], []
    for ch in chords:
        t, n = ch["t"], ch["n"]
        mid = ch["mid"]
        w = float(ch["d"] ** 2)
        rows.append([t.real, t.imag]); rhs.append(np.real(mid * np.conj(t))); wts.append(w)
        if mode == "au":
            rows.append([n.real, n.imag]); rhs.append(np.real(mid * np.conj(n)) + ch["h"]); wts.append(w)
    A = np.array(rows, float) * np.sqrt(np.array(wts))[:, None]
    b = np.array(rhs, float) * np.sqrt(np.array(wts))
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    return complex(x[0], x[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--files-csv", default="outputs/dynamic_center_demod/dyn_center_main.csv")
    ap.add_argument("--out-dir", default="outputs/sliding_arc_center")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    names = [r["file"] for r in csv.DictReader(open(args.files_csv, encoding="utf-8-sig"))][: args.n]

    recs, store = [], {}
    for k, fn in enumerate(names, 1):
        t0 = time.time()
        y, share1, b = acm.load_y(fn)
        tf = dcd.fit_circle_dual(y)
        c0, R0 = tf["c"], tf["R"]
        beats, pb, psi = acm.segment_beats(y, c0)
        A_med = float(np.median([x["A"] for x in beats]))
        chords = beat_chords(y, beats, A_med)
        t = np.arange(len(y)) / FS
        idx = jsw.detect_beats(y, c0, prom_frac=0.15)["idx"]
        a0 = jsw.beat_amps(y, c0, idx)
        cv0 = float(np.std(a0) / max(np.mean(a0), 1e-12))
        m0 = dcd.metrics(dcd.disp_from_center(y, np.full(len(y), c0)))
        row = dict(file=fn, stem=jsw.safe_stem(fn), bin=int(b), R0=float(R0),
                   n_beats=len(chords), A_med=A_med, cv0=round(cv0, 4),
                   snr0=round(float(m0["snr8_db"]), 2), per0=round(float(m0["periodicity"]), 3),
                   share1=round(float(share1), 4))
        p = np.array([c["p"] for c in chords])
        cs_by_m = {}
        for m in WINDOWS:
            if len(chords) < m:
                continue
            for mode in ("au", "perp"):
                if m == 1:
                    cw = np.array([ch["mid"] + ch["n"] * ch["h"] for ch in chords])
                    tw = p / FS
                else:
                    cw_list, tw_list = [], []
                    for i in range(len(chords) - m + 1):
                        sl = chords[i:i + m]
                        cw_list.append(fit_center_window(sl, mode))
                        tw_list.append(np.mean(p[i:i + m]) / FS)
                    cw = np.array(cw_list); tw = np.array(tw_list)
                c_t = np.interp(t, tw, cw.real) + 1j * np.interp(t, tw, cw.imag)
                a1 = acm.amps_tv(y, c_t, idx)
                cv1 = float(np.std(a1) / max(np.mean(a1), 1e-12))
                disp = acm.disp_with_center(y, c_t); disp -= np.mean(disp)
                m1 = dcd.metrics(disp)
                e = np.abs(cw - c0) / R0
                tag = "m%d_%s" % (m, mode)
                row[f"cv_{tag}"] = round(cv1, 4)
                row[f"snr_{tag}"] = round(float(m1["snr8_db"]), 2)
                row[f"per_{tag}"] = round(float(m1["periodicity"]), 3)
                row[f"shift_{tag}"] = round(float(np.median(e) * 100), 1)
                row[f"amp_{tag}"] = round(float(np.mean(a1) / max(np.mean(a0), 1e-12)), 3)
                cs_by_m[tag] = (cw, tw, c_t, disp, a1)
        recs.append(row)
        store[row["stem"]] = dict(t=t, y=y, c0=c0, R0=R0, a0=a0, idx=idx, m_dict=cs_by_m, row=row, fn=fn)
        msg = " ".join(f"m{m}{md[0]}:{row[f'cv_m{m}_{md}']*100:.0f}%" for m in WINDOWS for md in ("au", "perp") if f"cv_m{m}_{md}" in row)
        print(f"[{k}/{len(names)}] {fn[:30]:30s} cv0={cv0*100:4.0f}%  {msg}  ({time.time()-t0:.1f}s)", flush=True)

    # 汇总
    tags = [f"m{m}_{md}" for m in WINDOWS for md in ("au", "perp") if f"cv_m{m}_{md}" in recs[0]]
    for tag in tags:
        sub = [r for r in recs if f"cv_{tag}" in r]
        v = np.array([r[f"cv_{tag}"] for r in sub]) * 100
        s0 = np.array([r["cv0"] for r in sub]) * 100
        print(f"{tag:9s}: n={len(v)} CV med {np.median(s0):.1f}->{np.median(v):.1f}% | improve {int((v<s0).sum())}/{len(v)} "
              f"| amp med {np.median([r[f'amp_{tag}'] for r in sub]):.2f} "
              f"| shift med {np.median([r[f'shift_{tag}'] for r in sub]):.0f}% "
              f"| dSNR med {np.median([r[f'snr_{tag}']-r['snr0'] for r in sub]):+.2f} "
              f"| dPer mean {np.mean([r[f'per_{tag}']-r['per0'] for r in sub]):+.3f}")

    with open(out / "sliding_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)

    # 图1：各 m 的配对 CV（au / perp 各三行两列）
    sel = [f"m{m}_{md}" for md in ("au", "perp") for m in (3, 5, 7, 10) if f"cv_m{m}_{md}" in recs[0]]
    ncol = 4
    nrow = int(np.ceil(len(sel) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 4.3 * nrow), constrained_layout=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, tag in zip(axes, sel):
        sub = [r for r in recs if f"cv_{tag}" in r]
        v0 = np.array([r["cv0"] for r in sub]) * 100
        v1 = np.array([r[f"cv_{tag}"] for r in sub]) * 100
        ax.plot([0, 1], [v0, v1], color="#bbb", lw=0.8)
        ax.plot(np.zeros(len(v0)), v0, "o", ms=5, color="#8c8c8c")
        ax.plot(np.ones(len(v1)), v1, "o", ms=5, color="#d62728")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["c0", tag])
        ax.set_title(f"{tag}: 中位 {np.median(v0):.0f}→{np.median(v1):.0f}%")
        ax.grid(alpha=0.2, axis="y")
    for ax in axes[len(sel):]:
        ax.axis("off")
    fig.suptitle("滑窗多搏圆心：每搏高度普通 CV（灰=c0，红=窗估计）", fontsize=12)
    fig.savefig(out / "sliding_paired_cv.png", dpi=130); plt.close(fig)

    # 图2：代表文件 q_14、6_1 的 m=5（au 与 perp）波形 8 s 段 + 圆心
    sos_l = signal.butter(2, [0.4 / (FS / 2), 8.0 / (FS / 2)], btype="band", output="sos")
    for key in ("q_14", "6__1"):
        st = next((s for s in store if key in s), None)
        if st is None:
            continue
        d = store[st]
        tags5 = [t for t in ("m5_au", "m5_perp", "m10_au", "m10_perp") if t in d["m_dict"]]
        fig, axes = plt.subplots(len(tags5) + 1, 1, figsize=(11.5, 2.2 * (len(tags5) + 1)), constrained_layout=True, sharex=True)
        i0 = int(0.25 * len(d["t"])); i1 = min(len(d["t"]), i0 + int(8 * FS))
        base = signal.sosfiltfilt(sos_l, dcd.disp_from_center(d["y"], np.full(len(d["y"]), d["c0"])))
        for ax, tag in zip(axes, tags5):
            cw, tw, c_t, disp, a1 = d["m_dict"][tag]
            w1 = signal.sosfiltfilt(sos_l, disp)
            ax.plot(d["t"][i0:i1], base[i0:i1], color="#9e9e9e", lw=0.8, label="c0")
            ax.plot(d["t"][i0:i1], w1[i0:i1], color="#d62728", lw=0.8, label=f"{tag}")
            ax.set_ylabel("µm"); ax.legend(fontsize=7, loc="upper right"); ax.grid(alpha=0.22)
            ax.set_title(f"{d['fn'].replace('adc_data_Raw_','').replace('.bin','')}  {tag}  CV {d['row']['cv0']*100:.0f}→{d['row'][f'cv_{tag}']*100:.0f}%")
        # 最后一个：m5_perp 的圆心轨迹 vs 点云
        ax = axes[-1]
        tag = "m5_perp" if "m5_perp" in d["m_dict"] else tags5[0]
        cw, tw, c_t, disp, a1 = d["m_dict"][tag]
        ax.scatter(d["y"][::5].real, d["y"][::5].imag, s=1.2, alpha=0.2, color="#3c3c3c")
        ax.plot(cw.real, cw.imag, "o-", ms=3, lw=0.8, color="#ff7f0e", label=f"窗圆心 {tag}")
        ax.plot(c_t[::5].real, c_t[::5].imag, "-", lw=0.6, color="#d62728", label="c(t)")
        ax.plot(d["c0"].real, d["c0"].imag, "o", ms=7, color="#1f77b4", label="c0")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=7); ax.grid(alpha=0.2)
        ax.set_title(f"点云与窗圆心（{tag}）")
        axes[-1].set_xlabel("时间 (s)")
        fig.savefig(out / f"sliding_wave_{d['row']['stem']}.png", dpi=120); plt.close(fig)

    print("done")


if __name__ == "__main__":
    main()
