"""批次 K: 先验 + 几何隐变量 (rho, psi) 能不能解释/压平每搏高度差 —— 最小可证伪检验。

想法（日志 12 / 设计 K）:
  逐搏自由拟合 A_k 会把圆心误差当成真幅度。若把"每文件一个共享圆心误差"写成隐变量
      c_hat = c_true + rho * R * e^{i psi}
  它同时给出两个可观测的预测（都只依赖同一个 rho, psi）:
      半径比   r/R = sqrt(1 - 2 rho cos(theta-psi) + rho^2)
      局部增益 g = (1 - rho cos(theta-psi)) / (1 - 2 rho cos(theta-psi) + rho^2)
  一阶近似（rho 不大时）: log g ≈ +rho cos(theta-psi) = rho cos psi * cos theta + rho sin psi * sin theta
                            log(r/R) ≈ -rho cos(theta-psi)
  于是有三件事立刻能在真实 20 文件上检验:
    (1) 每搏 log 幅度 对 (cos phi, sin phi) 的一阶谐波回归 R^2 / p 值 -> 每搏高度差里有多少随弧位置系统变
    (2) 只用幅度估 rho_a、只用半径估 rho_r，两者是否一致（几何解释的必要条件）
    (3) 每搏 log 幅度 对 log 半径 的斜率（圆心错预测 ≈ -1；无关预测 ≈ 0）
  再用"压平每搏幅度"的非线性校正看 CV 最多能降多少，并和置换零分布比。
  合成数据注入已知 rho，看这两个估计器能不能找回（判据）。

输出 outputs/prior_geometry_latent/ : batchK_files.csv / synth_cases.csv / summary.json / 三张图。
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
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize, signal, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import circle_template_fit as ctf
import center_by_beat_uniformity_study as jsw
import dynamic_center_demod_study as dcd
import arc_center_method as acm

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = float(cfg.FRAME_RATE)
RHO_MAX = 0.8
_RGRID = np.linspace(0.0, RHO_MAX, 81)
_PGRID = np.linspace(0.0, 2 * np.pi, 180, endpoint=False)


def gain(theta, rho, psi):
    c = np.cos(theta - psi)
    return (1.0 - rho * c) / (1.0 - 2.0 * rho * c + rho * rho)


def radius_ratio(theta, rho, psi):
    c = np.cos(theta - psi)
    return np.sqrt(1.0 - 2.0 * rho * c + rho * rho)


def cv(a):
    a = np.asarray(a, float)
    return float(np.std(a) / max(abs(np.mean(a)), 1e-12))


def sdlog(a):
    a = np.asarray(a, float)
    return float(np.std(np.log(np.maximum(a, 1e-12))))


def ols_harmonic(yv, phi):
    """yv ~ 1 + cos phi + sin phi；返回 beta、R2、F 检验 p、rho=|beta_1..2|、psi=atan2。"""
    X = np.c_[np.ones(len(yv)), np.cos(phi), np.sin(phi)]
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    res = yv - X @ beta
    sst = float(np.sum((yv - yv.mean()) ** 2))
    sse = float(np.sum(res ** 2))
    r2 = 1.0 - sse / max(sst, 1e-12)
    n, k = len(yv), 2
    if n - k - 1 > 0 and sse > 0:
        F = ((sst - sse) / k) / (sse / (n - k - 1))
        p = float(stats.f.sf(F, k, n - k - 1))
    else:
        F, p = 0.0, 1.0
    rho = float(np.hypot(beta[1], beta[2]))
    psi = float(np.arctan2(beta[2], beta[1]) % (2 * np.pi))
    return dict(beta=beta, r2=float(r2), F=float(F), p=p, rho=rho, psi=psi)


def fit_amp_latent(a, phi, rho_seed=0.0, psi_seed=0.0):
    """每文件调 (rho, psi) 压平每搏幅度: min sd(log a - log g(phi; rho, psi))。网格 + Nelder-Mead。"""
    a = np.asarray(a, float); phi = np.asarray(phi, float)
    la = np.log(a)
    cg = np.cos(phi[None, None, :] - _PGRID[None, :, None])         # (1,P,K)
    g = (1.0 - _RGRID[:, None, None] * cg) / (1.0 - 2.0 * _RGRID[:, None, None] * cg + _RGRID[:, None, None] ** 2)
    obj = np.std(la[None, None, :] - np.log(g), axis=2)
    i, j = np.unravel_index(np.argmin(obj), obj.shape)
    x0, f0 = [float(_RGRID[i]), float(_PGRID[j])], float(obj[i, j])

    def fn(x):
        rho, psi = x
        if not (0.0 <= rho <= 0.95):
            return 9.0
        return sdlog(a / gain(phi, rho, psi))

    try:
        res = optimize.minimize(fn, x0, method="Nelder-Mead",
                                options=dict(xatol=1e-4, fatol=1e-8, maxiter=800))
        if res.fun < f0:
            x0, f0 = [float(res.x[0]), float(res.x[1])], float(res.fun)
    except Exception:
        pass
    return dict(rho=float(x0[0]), psi=float(x0[1] % (2 * np.pi)), cv1=float(cv(a / gain(phi, x0[0], x0[1]))))


def perm_p(a, phi, cv1_obs, n_perm=300, rng=None):
    """置换检验：打乱每搏的位置标签后，重做同样的网格最小化，看 obs 的 CV 降幅是否超过偶然。"""
    rng = rng or np.random.default_rng(0)
    la = np.log(np.asarray(a, float))
    less = 0
    vals = []
    for _ in range(n_perm):
        ph = rng.permutation(phi)
        cg = np.cos(ph[None, None, :] - _PGRID[::3][None, :, None])
        rr = _RGRID[::2][:, None, None]
        g = (1.0 - rr * cg) / (1.0 - 2.0 * rr * cg + rr ** 2)
        o = np.std(la[None, None, :] - np.log(g), axis=2)
        i, j = np.unravel_index(np.argmin(o), o.shape)
        cvv = cv(a / gain(ph, float(_RGRID[::2][i]), float(_PGRID[::3][j])))
        vals.append(cvv)
        if cvv <= cv1_obs:
            less += 1
    return float((less + 1) / (n_perm + 1)), float(np.median(vals))


def beat_features(y, c0, prom=0.15):
    det = jsw.detect_beats(y, c0, prom_frac=prom)
    if det is None:
        return None
    idx, centers = det["idx"], det["centers"]
    a = jsw.beat_amps(y, c0, idx)
    v = y[idx] - c0
    u = v / np.maximum(np.abs(v), 1e-12)
    phi = np.angle(u.mean(axis=1))
    r = np.abs(v).mean(axis=1)
    return dict(idx=idx, centers=centers, a=a, phi=phi, r=r)


def analyse(a, phi, r):
    a = np.asarray(a, float); phi = np.asarray(phi, float); r = np.asarray(r, float)
    la, lr = np.log(a), np.log(r)
    out = dict(n=int(len(a)), cv0=cv(a))
    ha = ols_harmonic(la, phi)
    hr = ols_harmonic(lr, phi)
    sda, sdr = float(np.std(la)), float(np.std(lr))
    sda_h, sdr_h = sda * np.sqrt(max(ha["r2"], 0.0)), sdr * np.sqrt(max(hr["r2"], 0.0))
    # 等效 rho：fit 的一阶谐波幅度 sd / sd(cos(phi-psi))（φ 铺得窄时自动放大分母，不虚高）
    rho_a_h = sda_h / max(float(np.std(np.cos(phi - ha["psi"]))), 1e-9)
    rho_r_h = sdr_h / max(float(np.std(np.cos(phi - (hr["psi"] + np.pi) % (2 * np.pi)))), 1e-9)
    out.update(r2a=ha["r2"], pa=ha["p"], rho_a_h=rho_a_h, sda_h=sda_h,
               r2r=hr["r2"], pr=hr["p"], rho_r_h=rho_r_h, sdr_h=sdr_h, sda=sda, sdr=sdr)
    # log 幅度 对 log 半径 的斜率（圆心错预测 -1）
    Xr = np.c_[np.ones(len(lr)), lr - lr.mean()]
    b, *_ = np.linalg.lstsq(Xr, la, rcond=None)
    res = la - Xr @ b
    s2 = float(np.sum(res ** 2) / max(len(la) - 2, 1))
    se = float(np.sqrt(s2 / max(np.sum((lr - lr.mean()) ** 2), 1e-18)))
    out["slope_a_on_r"] = float(b[1]); out["slope_a_on_r_se"] = se
    out["slope_a_on_r_t"] = float(b[1] / max(se, 1e-12))
    out["r2_a_on_r"] = float(1.0 - np.sum(res ** 2) / max(np.sum((la - la.mean()) ** 2), 1e-12))
    fa = fit_amp_latent(a, phi)
    out.update(rho_a=fa["rho"], psi_a=fa["psi"], cv1=fa["cv1"],
               var_red_pct=float((1.0 - fa["cv1"] / max(out["cv0"], 1e-12)) * 100),
               sdlog0=sdlog(a), sdlog1=sdlog(a / gain(phi, fa["rho"], fa["psi"])))
    out["r2_from_fit"] = float(1.0 - sdlog(a / gain(phi, fa["rho"], fa["psi"])) ** 2 / max(sdlog(a) ** 2, 1e-12))
    # 只用几何（半径）估的 rho 去校正幅度
    if hr["rho"] > 1e-6:
        a_corr = a / gain(phi, min(hr["rho"], 0.95), (hr["psi"] + np.pi) % (2 * np.pi))
        out["cv_geom"] = float(cv(a_corr))
    else:
        out["cv_geom"] = out["cv0"]
    return out, fa, hr


# ---------------- 合成 ----------------
def make_synth(rho, cv_true, psi0=None, rng=None, arc_deg=70.0, noise=0.004, R=10000.0, T=25.0):
    rng = rng or np.random.default_rng(0)
    n = int(T * FS)
    t = np.arange(n) / FS
    t_k = [rng.uniform(0.5, 0.9)]
    while t_k[-1] < T - 1.0:
        t_k.append(t_k[-1] + rng.uniform(0.78, 0.95))
    t_k = np.array(t_k)
    a_true = 0.02 * (1.0 + cv_true * rng.standard_normal(len(t_k)))
    a_true = np.clip(a_true, 0.003, None)

    def pulse(u):
        return np.sin(2 * np.pi * u / 0.9) * np.exp(-(u / 0.35) ** 2)

    d = np.zeros(n)
    for tk, ak in zip(t_k, a_true):
        i0, i1 = max(0, int((tk - 0.9) * FS)), min(n, int((tk + 0.9) * FS))
        d[i0:i1] += ak * pulse(t[i0:i1] - tk)
    drift = np.deg2rad(arc_deg) / 2.0 * np.sin(2 * np.pi * t / T)
    theta = 0.3 + d + drift
    y = R * np.exp(1j * theta) + noise * R * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
    if psi0 is None:
        psi0 = rng.uniform(0, 2 * np.pi)
    c_hat = rho * R * np.exp(1j * psi0)
    return y, c_hat, R, psi0, a_true


def run_synth(seed=0, reps=4, noise=0.004, arc_deg=70.0):
    rng = np.random.default_rng(seed)
    recs = []
    for rho in (0.0, 0.2, 0.4, 0.6):
        for cv_true in (0.0, 0.2):
            for rep in range(reps):
                y, c_hat, R, psi0, a_true = make_synth(rho, cv_true, None, rng, arc_deg=arc_deg, noise=noise)
                bf = beat_features(y, c_hat, prom=0.15)
                if bf is None or len(bf["a"]) < 8:
                    continue
                res, fa, hr = analyse(bf["a"], bf["phi"], bf["r"])
                dpsi = float(np.angle(np.exp(1j * (fa["psi"] - psi0))))
                recs.append(dict(rho_true=rho, cv_true=cv_true, rep=rep, rho_a=fa["rho"], rho_a_h=res["rho_a_h"],
                                 rho_r_h=res["rho_r_h"], sda_h=res["sda_h"], sdr_h=res["sdr_h"], dpsi_deg=float(np.rad2deg(dpsi)),
                                 cv0=res["cv0"], cv1=fa["cv1"], var_red_pct=res["var_red_pct"],
                                 r2a=res["r2a"], pa=res["pa"], r2r=res["r2r"], pr=res["pr"],
                                 slope_a_on_r=res["slope_a_on_r"], n=res["n"]))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--files-csv", default="outputs/dynamic_center_demod/dyn_center_main.csv")
    ap.add_argument("--out-dir", default="outputs/prior_geometry_latent")
    ap.add_argument("--seed", type=int, default=int(time.time()))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    names = [r["file"] for r in csv.DictReader(open(args.files_csv, encoding="utf-8-sig"))][: args.n]
    rng = np.random.default_rng(args.seed)

    recs, store = [], {}
    for k, fn in enumerate(names, 1):
        t0 = time.time()
        y, share1, b = acm.load_y(fn)
        tf = dcd.fit_circle_dual(y)
        c0, R0 = tf["c"], float(tf["R"])
        bf = beat_features(y, c0, prom=0.15)
        if bf is None or len(bf["a"]) < 6:
            print(f"[{k}/{len(names)}] {fn} 跳过（搏太少）", flush=True)
            continue
        res, fa, hr = analyse(bf["a"], bf["phi"], bf["r"])
        p, cv1null = perm_p(bf["a"], bf["phi"], fa["cv1"], n_perm=60 if args.smoke else 200, rng=rng)
        res.update(p_perm=float(p), cv1_null_med=float(cv1null))
        raw_span = float(np.rad2deg(np.ptp(np.unwrap(bf["phi"] - bf["phi"][0]))))
        row = dict(file=fn, stem=jsw.safe_stem(fn), bin=int(b), share1=round(float(share1), 3),
                   R0=round(R0, 1), resid_pct=round(float(tf["resid"]) * 100, 1),
                   arc_span_deg=round(raw_span, 1))
        row.update({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in res.items()})
        recs.append(row)
        store[row["stem"]] = dict(a=bf["a"], phi=bf["phi"], r=bf["r"], c0=c0, R0=R0, fa=fa, hr=hr, row=row, fn=fn)
        print(f"[{k}/{len(names)}] {row['stem']:14s} K={res['n']:2d} CV {res['cv0']*100:5.1f}->{fa['cv1']*100:5.1f}% "
              f"sdlog {res['sdlog0']:.2f}->{res['sdlog1']:.2f} rho_a {res['rho_a']:.2f} rho_ah {res['rho_a_h']:.2f} rho_rh {res['rho_r_h']:.2f} "
              f"r2a {res['r2a']:.2f} p_a {res['pa']:.3f} slope_ar {res['slope_a_on_r']:+.2f} ({time.time()-t0:.0f}s)", flush=True)

    with open(out / "batchK_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)

    a_ = lambda key: np.array([r[key] for r in recs], float)
    summ = {
        "seed": args.seed, "n_files": len(recs),
        "cv0_median": float(np.median(a_("cv0"))), "cv1_median": float(np.median(a_("cv1"))),
        "cv_geom_median": float(np.median(a_("cv_geom"))),
        "sdlog0_median": float(np.median(a_("sdlog0"))), "sdlog1_median": float(np.median(a_("sdlog1"))),
        "var_red_pct_median": float(np.median(a_("var_red_pct"))),
        "var_red_pct_p10_p90": [float(np.percentile(a_("var_red_pct"), 10)), float(np.percentile(a_("var_red_pct"), 90))],
        "n_better": int((a_("cv1") < a_("cv0")).sum()),
        "n_better20pct": int((a_("cv1") < 0.8 * a_("cv0")).sum()),
        "n_sdlog_down": int((a_("sdlog1") < a_("sdlog0")).sum()),
        "rho_a_median": float(np.median(a_("rho_a"))),
        "rho_a_h_median": float(np.median(a_("rho_a_h"))),
        "rho_r_h_median": float(np.median(a_("rho_r_h"))),
        "sda_h_median": float(np.median(a_("sda_h"))), "sdr_h_median": float(np.median(a_("sdr_h"))),
        "sda_median": float(np.median(a_("sda"))), "sdr_median": float(np.median(a_("sdr"))),
        "r2a_median": float(np.median(a_("r2a"))), "r2a_p10_p90": [float(np.percentile(a_("r2a"), 10)), float(np.percentile(a_("r2a"), 90))],
        "pa_lt_0.05": int((a_("pa") < 0.05).sum()), "pa_median": float(np.median(a_("pa"))),
        "r2r_median": float(np.median(a_("r2r"))), "pr_lt_0.05": int((a_("pr") < 0.05).sum()),
        "slope_a_on_r_median": float(np.median(a_("slope_a_on_r"))),
        "r2_a_on_r_median": float(np.median(a_("r2_a_on_r"))),
        "perm_p_lt_0.05": int((a_("p_perm") < 0.05).sum()), "perm_p_median": float(np.median(a_("p_perm"))),
        "arc_span_deg_median": float(np.median(a_("arc_span_deg"))),
        "resid_pct_median": float(np.median(a_("resid_pct"))),
    }
    syn = run_synth(seed=args.seed + 7, reps=6 if args.smoke else 10)
    for rho_t in (0.0, 0.2, 0.4, 0.6):
        for cvt in (0.0, 0.2):
            sub = [s for s in syn if s["rho_true"] == rho_t and s["cv_true"] == cvt]
            if not sub:
                continue
            summ[f"synth_rho{rho_t}_cv{cvt}"] = dict(
                rho_a_mean=float(np.mean([s["rho_a"] for s in sub])), rho_a_sd=float(np.std([s["rho_a"] for s in sub])),
                rho_a_h_mean=float(np.mean([s["rho_a_h"] for s in sub])),
                rho_r_h_mean=float(np.mean([s["rho_r_h"] for s in sub])),
                dpsi_med=float(np.median([abs(s["dpsi_deg"]) for s in sub])),
                cv0=float(np.median([s["cv0"] for s in sub])), cv1=float(np.median([s["cv1"] for s in sub])),
                var_red_pct=float(np.median([s["var_red_pct"] for s in sub])),
                r2a=float(np.median([s["r2a"] for s in sub])), pa_lt_05=int(np.sum([s["pa"] < 0.05 for s in sub])),
                slope_a_on_r=float(np.median([s["slope_a_on_r"] for s in sub])), n=len(sub))
    json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(out / "synth_cases.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(syn[0].keys())); w.writeheader(); w.writerows(syn)
    with open(out / "summary_text.txt", "w", encoding="utf-8") as fh:
        fh.write(f"seed={args.seed}\n")
        for kk, vv in summ.items():
            fh.write(f"{kk}={vv}\n")

    # ---------- 图1：配对 CV + 置换 ----------
    sh = lambda s: s.replace("adc_data_Raw_", "")
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), constrained_layout=True)
    order = np.argsort(a_("cv0")); xs = np.arange(len(recs))
    ax = axes[0]
    ax.bar(xs - 0.2, a_("cv0")[order] * 100, width=0.4, color="#9e9e9e", label="原始每搏 CV")
    ax.bar(xs + 0.2, a_("cv1")[order] * 100, width=0.4, color="#d62728", label="最优几何隐变量校正后")
    ax.axhline(np.median(a_("cv0")) * 100, color="#555", ls=":", lw=1)
    ax.axhline(np.median(a_("cv1")) * 100, color="#d62728", ls="--", lw=1)
    ax.set_xticks(xs); ax.set_xticklabels([sh(recs[i]["stem"]) for i in order], rotation=65, fontsize=7.5)
    ax.set_ylabel("每搏幅度 CV (%)")
    ax.set_title(f"最优 (rho,psi) 把每搏 CV 中位从 {np.median(a_('cv0'))*100:.0f}% 降到 {np.median(a_('cv1'))*100:.0f}%")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    ax.scatter(a_("rho_a"), a_("var_red_pct"), s=42, color="#1f77b4")
    for r in recs:
        if r["var_red_pct"] > 18 or r["rho_a"] > 0.7:
            ax.annotate(sh(r["stem"]), (r["rho_a"], r["var_red_pct"]), fontsize=7, xytext=(3, -3), textcoords="offset points")
    ax.set_xlabel("最优隐变量要求的圆心偏差 rho_a（×R0）"); ax.set_ylabel("CV 降低百分比 (%)")
    ax.set_title("要压平幅度得假设多大的圆心偏差（虚线=合成里真有错时的水平）")
    ax.axhspan(46, 60, color="#d62728", alpha=0.08)
    ax.grid(alpha=0.25)
    fig.savefig(out / "batchK_cv_paired.png", dpi=140); plt.close(fig)

    # ---------- 图2：几何 vs 幅度 ----------
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3), constrained_layout=True)
    ax = axes[0]
    ok = (a_("arc_span_deg") >= 60) & (a_("rho_r_h") <= 0.8) & (a_("rho_a_h") <= 1.5)
    lim = 0.8
    ax.scatter(a_("rho_r_h")[ok], a_("rho_a_h")[ok], s=40, color="#2ca02c", label="每搏铺开 ≥60° 且在图内")
    ax.plot([0, lim], [0, lim], ls="--", color="#888", lw=1, label="两者一致 (y=x)")
    for r, o in zip(recs, ok):
        if o and r["rho_a_h"] - r["rho_r_h"] > 0.08:
            ax.annotate(sh(r["stem"]), (r["rho_r_h"], r["rho_a_h"]), fontsize=7, xytext=(2, 2), textcoords="offset points")
    ax.set_xlim(0, lim); ax.set_ylim(0, 1.55)
    ax.set_xlabel("rho_r：只用每搏半径随角度变（一阶谐波）"); ax.set_ylabel("rho_a：只用每搏幅度随角度变（一阶谐波）")
    ax.set_title(f"同一圆心偏差的两个独立估计（图外 {int((~ok).sum())} 个文件为窄弧/超界）")
    ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="upper left")
    big = [r for r in recs if r["arc_span_deg"] >= 60]
    ex = [min(big, key=lambda r: r["resid_pct"]), min([r for r in big if r["resid_pct"] < 35], key=lambda r: r["pa"])]
    for ax, r in zip(axes[1:], ex):
        d = store[r["stem"]]
        ax.scatter(np.rad2deg(d["phi"]), d["a"] / np.median(d["a"]), s=22, color="#1f77b4", label="每搏幅度（中位归一）")
        ax.scatter(np.rad2deg(d["phi"]), d["r"] / np.median(d["r"]), s=16, color="#2ca02c", marker="x", label="每搏半径（中位归一）")
        th = np.linspace(d["phi"].min(), d["phi"].max(), 100)
        ax.plot(np.rad2deg(th), gain(th, d["fa"]["rho"], d["fa"]["psi"]), color="#d62728", lw=1.6, label="最优增益曲线")
        ax.set_xlabel("每搏在弧上的角度 (deg)"); ax.set_ylabel("相对值")
        ax.set_title(f"{sh(r['stem'])}  CV {r['cv0']*100:.0f}%→{r['cv1']*100:.0f}%  p_a {r['pa']:.2f}  rho_a {r['rho_a']:.2f}  rho_r {r['rho_r_h']:.2f}")
        ax.grid(alpha=0.25); ax.legend(fontsize=7)
    fig.savefig(out / "batchK_geometry_vs_amp.png", dpi=140); plt.close(fig)

    # ---------- 图3：合成恢复 ----------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)
    for ax, key, ttl in ((axes[0], "rho_a", "合成：幅度法 rho_a vs 真值"),
                         (axes[1], "rho_r_h", "合成：半径法 rho_r vs 真值")):
        for cvt, col, mk in ((0.0, "#1f77b4", "o"), (0.2, "#ff7f0e", "s")):
            sub = [s for s in syn if s["cv_true"] == cvt]
            ax.scatter([s["rho_true"] for s in sub], [s[key] for s in sub], s=36, color=col, marker=mk, alpha=0.8, label=f"真实每搏起伏 CV={cvt:.0%}")
        ax.plot([0, 0.65], [0, 0.65], ls="--", color="#888", lw=1)
        ax.set_xlabel("注入的真实圆心偏差 rho"); ax.set_ylabel(key)
        ax.set_title(ttl); ax.grid(alpha=0.25); ax.legend(fontsize=7)
    ax = axes[2]
    widths = 0.18
    rhos = (0.0, 0.2, 0.4, 0.6)
    for i, (cvt, col, lab) in enumerate(((0.0, "#1f77b4", "真实每搏起伏 0%"), (0.2, "#ff7f0e", "真实每搏起伏 20%"))):
        vals = [np.median([s["var_red_pct"] for s in syn if s["rho_true"] == rt and s["cv_true"] == cvt]) for rt in rhos]
        ax.bar(np.arange(len(rhos)) + (i - 0.5) * widths, vals, width=widths, color=col, label=lab)
    ax.set_xticks(np.arange(len(rhos))); ax.set_xticklabels([f"rho={r}" for r in rhos])
    ax.set_ylabel("校正后 CV 降低的中位百分比 (%)")
    ax.set_title("合成：真圆心偏差越大越能降；无偏差时几乎不降（不虚报）")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=7)
    fig.savefig(out / "batchK_synth_recovery.png", dpi=140); plt.close(fig)

    print(json.dumps(summ, ensure_ascii=False, indent=2))
    print("done ->", out)


if __name__ == "__main__":
    main()
