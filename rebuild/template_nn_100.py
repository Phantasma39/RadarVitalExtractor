"""批次 M：每个文件拟合 3 高斯模板（主波/潮波/重搏波，Li 2018 / Liu 2013 形式），
再用 [宽带原始搏动 → 自己的模板] 训练一个通用神经网络（MLP，按文件 holdout 测试）。

流程：
  1) 读取批次 M 预处理的 100 条静态圆心位移（cache/*.npz）。
  2) 宽带滤波 0.4–20 Hz（保留更多频段）作为网络输入；另用 0.6–4 Hz 只做“主波峰”定位。
  3) 每文件：
       检主波峰 → 固定窗 [-0.352 s, +0.448 s]（201 点，峰在 88）切每搏 → 每搏去均值/峰谷差归一 → 平均得平均搏动
       对平均搏动用 3 个正高斯 + 常数拟合：
         f(t) = c + Σ_{i=1..3} H_i exp[-2 (t - N_i)^2 / W_i^2]   (W_i = 2 s_i)
       i=1 主波、i=2 潮波、i=3 重搏波（按峰时刻排序）。
       拟合曲线归一化后作为该文件“自己的模板”。
  4) 训练数据：每个搏动（去均值/峰谷差归一，201 点）→ 该文件的模板（201 点）。单一 MLP，按文件 80/10/10 划分。
  5) 评估（测试 10 个文件，训练时没见过）：
       - 每搏 与“自己模板”的相关 / R²（原始搏动 vs 网络输出）
       - 全段重建波形（逐搏网络输出按搏动幅度缩放后拼回）示例
  输出 rebuild/outputs/template_nn_100/
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal, optimize
from sklearn.neural_network import MLPRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prior_nn_template_study as pl

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = 250.0
NX, NW = 88, 112           # 201 点：峰前 0.352 s，峰后 0.448 s
L = NX + NW + 1
T = (np.arange(L) - NX) / FS
OUT = Path("rebuild/outputs/template_nn_100")
CACHE = OUT / "cache"


def bandpass(x, lo, hi, order=3):
    x = np.asarray(x, float)
    sos = signal.butter(order, [lo / (FS / 2), hi / (FS / 2)], btype="band", output="sos")
    return signal.sosfiltfilt(sos, x - np.mean(x))


def get_beats(xw, xd):
    """xw: 宽带信号（网络输入）；xd: 0.6-4 Hz（只用来定主波峰，避免把重搏波当峰）。"""
    sd = float(np.std(xd))
    pk, _ = signal.find_peaks(xd, distance=int(0.5 * FS), prominence=0.25 * sd, height=0.0)
    beats, peaks = [], []
    for p in pk:
        p = int(p)
        if p - NX < 0 or p + NW >= len(xw):
            continue
        y = xw[p - NX:p + NW + 1].astype(float)
        y = y - y.mean()
        ptp = float(np.ptp(y))
        if ptp < 1e-9:
            continue
        beats.append(y / ptp)
        peaks.append(p)
    return np.stack(beats) if beats else None, np.array(peaks, int)


def gauss_model(p, t):
    c = p[0]
    out = np.full_like(t, c)
    for i in range(3):
        H, N, W = p[1 + 3 * i: 4 + 3 * i]
        out = out + H * np.exp(-2.0 * (t - N) ** 2 / max(W * W, 1e-9))
    return out


def fit_3gauss(zbar):
    """3 个正高斯 + 常数拟合平均搏动（零均值、峰谷差=1）。返回参数字典与拟合曲线。"""
    ip = int(np.argmax(zbar))
    t0 = float(T[ip])
    best = None
    starts = [(0.14, 0.30), (0.18, 0.34), (0.10, 0.26), (0.22, 0.40)]
    lb = np.array([-1.5,
                   0.0, t0 - 0.10, 0.03,
                   0.0, 0.03, 0.025,
                   0.0, 0.15, 0.025])
    ub = np.array([1.0,
                   4.0, t0 + 0.10, 0.22,
                   3.0, 0.32, 0.16,
                   3.0, 0.48, 0.16])

    for (n2, n3) in starts:
        p0 = np.array([min(0.0, float(zbar.min())),
                       1.0, t0, 0.075,
                       0.45, n2, 0.055,
                       0.35, n3, 0.06])
        p0 = np.clip(p0, lb + 1e-6, ub - 1e-6)
        try:
            res = optimize.least_squares(lambda p: gauss_model(p, T) - zbar, p0,
                                         bounds=(lb, ub), max_nfev=400, loss="linear")
        except Exception:
            continue
        sse = float(np.sum(res.fun ** 2))
        if best is None or sse < best[0]:
            best = (sse, res.x, res.cost)
    if best is None:
        return None
    p = best[1].copy()
    # 按峰时刻排序：主波、潮波、重搏波
    comps = [(p[1 + 3 * i], p[2 + 3 * i], p[3 + 3 * i]) for i in range(3)]
    comps.sort(key=lambda q: q[1])
    p2 = np.array([p[0]] + [v for q in comps for v in q])
    fit = gauss_model(p2, T)
    r2 = 1.0 - float(np.sum((fit - zbar) ** 2) / np.sum((zbar - zbar.mean()) ** 2))
    # 模板：同输入同归一化（去均值、峰谷差=1）
    tmpl = fit - fit.mean()
    tmpl = tmpl / max(float(np.ptp(tmpl)), 1e-12)
    # 把主峰对齐到 NX（消掉拟合出的微小峰位偏移）
    shift = int(np.argmax(tmpl)) - NX
    if shift != 0:
        idx = np.arange(L, dtype=float)
        tmpl = np.interp(idx - shift, idx, tmpl, left=tmpl[0], right=tmpl[-1])
        tmpl = tmpl - tmpl.mean()
        tmpl = tmpl / max(float(np.ptp(tmpl)), 1e-12)
    comp_curves = []
    for i in range(3):
        _, N, W = p2[1 + 3 * i: 4 + 3 * i]
        H = p2[1 + 3 * i]
        comp_curves.append(H * np.exp(-2.0 * (T - N) ** 2 / max(W * W, 1e-9)))
    return dict(p=p2, fit=fit, tmpl=tmpl, r2=float(r2), comps=comp_curves)


def template_fit_stats(pred, tgt):
    """pred/tgt 201 点同一归一化。返回相关、R²、rmse。"""
    c = float(np.corrcoef(pred, tgt)[0, 1])
    sse = float(np.sum((pred - tgt) ** 2))
    sst = float(np.sum((tgt - tgt.mean()) ** 2))
    return c, 1.0 - sse / max(sst, 1e-12), float(np.sqrt(np.mean((pred - tgt) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-train", type=float, default=0.8)
    ap.add_argument("--no-nn", action="store_true")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.out_dir) / "cache"
    cache_files = sorted(cache_dir.glob("*.npz"))
    print(f"cache files: {len(cache_files)}", flush=True)
    if not cache_files:
        raise SystemExit("no cache; run template_nn_100_prep.py first")
    seed = args.seed
    if seed is None:
        try:
            man = json.loads((Path(args.out_dir) / "manifest.json").read_text(encoding="utf-8"))
            seed = int(man.get("seed", 12345))
        except Exception:
            seed = 12345
    print(f"seed={seed}", flush=True)

    records = []
    X_list, Y_list, G_list = [], [], []
    for i, fp in enumerate(cache_files, 1):
        stem = fp.stem
        zc = np.load(fp, allow_pickle=True)
        disp = np.asarray(zc["disp"], float)
        xw = bandpass(disp, 0.4, 20.0)       # 网络输入信号：宽带
        xd = bandpass(disp, 0.6, 4.0)        # 仅用于主波检峰
        beats, peaks = get_beats(xw, xd)
        if beats is None or len(beats) < 5:
            print(f"[{i}] skip {stem}: beats={0 if beats is None else len(beats)}", flush=True)
            continue
        zbar = beats.mean(axis=0)
        ft = fit_3gauss(zbar)
        if ft is None:
            print(f"[{i}] skip {stem}: fit failed", flush=True)
            continue
        corr_raw = np.array([template_fit_stats(b, ft["tmpl"])[0] for b in beats])
        records.append(dict(
            stem=stem, bin=int(zc["bin"]), snr8=float(zc["snr8"]), n_beats=int(len(beats)),
            r2_template=ft["r2"],
            H1=float(ft["p"][1]), N1=float(ft["p"][2]), W1=float(ft["p"][3]),
            H2=float(ft["p"][4]), N2=float(ft["p"][5]), W2=float(ft["p"][6]),
            H3=float(ft["p"][7]), N3=float(ft["p"][8]), W3=float(ft["p"][9]),
            corr_raw_med=float(np.median(corr_raw)),
            rr_med=float(np.median(np.diff(peaks)) / FS) if len(peaks) > 1 else np.nan,
            n_fit=int(len(beats)),
        ))
        # 保存模板和平均搏动、分量供画图
        records[-1]["_tmpl"] = ft["tmpl"]
        records[-1]["_zbar"] = zbar
        records[-1]["_comps"] = ft["comps"]
        records[-1]["_beats"] = beats
        records[-1]["_peaks"] = peaks
        records[-1]["_xw"] = xw
        records[-1]["_disp"] = disp
        X_list.append(beats)
        Y_list.append(np.repeat(ft["tmpl"][None, :], len(beats), axis=0))
        G_list.append(np.full(len(beats), stem))
        if i % 10 == 0:
            print(f"  processed {i}/{len(cache_files)}  last={stem} n={len(beats)} r2={ft['r2']:.3f}", flush=True)

    print(f"files kept: {len(records)}  total beats: {sum(r['n_beats'] for r in records)}", flush=True)
    if not records:
        raise SystemExit("nothing kept")

    # ---------------- 训练/测试划分（按文件） ----------------
    rng = np.random.default_rng(seed)
    stems = np.array([r["stem"] for r in records])
    order = rng.permutation(len(stems))
    n = len(stems)
    if n < 10:
        n_test, n_val = max(1, n // 4), max(1, n // 4)
    else:
        n_test = max(2, int(round(0.1 * n)))
        n_val = max(2, int(round(0.1 * n)))
    n_train_f = max(1, n - n_test - n_val)
    test_idx = order[:n_test]
    val_idx = order[n_test:n_test + n_val]
    train_idx = order[n_test + n_val:]
    test_stems = set(stems[test_idx]); val_stems = set(stems[val_idx]); train_stems = set(stems[train_idx])
    print(f"split files: train={len(train_stems)} val={len(val_stems)} test={len(test_stems)}", flush=True)

    Xall = np.concatenate(X_list, axis=0)
    Yall = np.concatenate(Y_list, axis=0)
    Gall = np.concatenate(G_list, axis=0)
    mtr = np.isin(Gall, list(train_stems))
    mva = np.isin(Gall, list(val_stems))
    mte = np.isin(Gall, list(test_stems))
    print(f"beats: train={mtr.sum()} val={mva.sum()} test={mte.sum()}", flush=True)

    # ---------------- 神经网络 ----------------
    nn = None
    pred_test = None
    if not args.no_nn:
        t0 = time.time()
        # 先只用训练文件训练；early_stopping 用内部切分（也按样本，但训练文件间差异足够）
        nn = MLPRegressor(hidden_layer_sizes=(256, 128), activation="relu", solver="adam",
                          alpha=1e-4, batch_size=64, learning_rate_init=1e-3,
                          max_iter=300, early_stopping=True, n_iter_no_change=15,
                          validation_fraction=0.12, random_state=seed % 2 ** 31, verbose=True)
        nn.fit(Xall[mtr], Yall[mtr])
        print(f"MLP trained in {time.time()-t0:.0f}s  n_iter={nn.n_iter_}  best_val={getattr(nn,'best_validation_score_',np.nan)}", flush=True)
        joblib.dump(nn, out / "mlp_model.joblib")
        pred_all = nn.predict(Xall)
        pred_test = pred_all
    else:
        pred_all = None

    # 对照基线：只用训练文件的平均模板（不看输入，常数输出）
    const_t = np.mean([r["_tmpl"] for r in records if r["stem"] in train_stems], axis=0)
    const_t = const_t - const_t.mean(); const_t = const_t / max(float(np.ptp(const_t)), 1e-12)

    # ---------------- 评估（测试文件 + 全量） ----------------
    rows = []
    for r in records:
        stem = r["stem"]
        beats = r["_beats"]
        tmpl = r["_tmpl"]
        split = "train" if stem in train_stems else ("val" if stem in val_stems else "test")
        corr_raw = np.array([template_fit_stats(b, tmpl)[0] for b in beats])
        r2_raw = np.array([template_fit_stats(b, tmpl)[1] for b in beats])
        const_corr = template_fit_stats(const_t, tmpl)[0]
        d = dict(stem=stem, split=split, n_beats=r["n_beats"], fit_r2=r["r2_template"],
                 corr_raw_med=float(np.median(corr_raw)), r2_raw_med=float(np.median(r2_raw)),
                 corr_const=float(const_corr),
                 H1=r["H1"], H2=r["H2"], H3=r["H3"], N2=r["N2"], N3=r["N3"],
                 W1=r["W1"], W2=r["W2"], W3=r["W3"], rr_med=r["rr_med"])
        if pred_all is not None:
            ii = np.where(Gall == stem)[0]
            pr = pred_all[ii]
            corr_nn = np.array([template_fit_stats(p, tmpl)[0] for p in pr])
            r2_nn = np.array([template_fit_stats(p, tmpl)[1] for p in pr])
            rmse_raw = np.mean([template_fit_stats(b, tmpl)[2] for b in beats])
            rmse_nn = np.mean([template_fit_stats(p, tmpl)[2] for p in pr])
            # 输出与输入的关系（是否只是把每搏往均值收缩）
            sd_ratio = float(np.std([np.ptp(p) for p in pr]) / max(np.std([np.ptp(b) for b in beats]), 1e-9))
            # 所有输出之间的离散度（若接近 0，说明输出几乎恒定=总体平均模板）
            out_sd = float(np.mean(np.std(pr, axis=0)))
            in_sd = float(np.mean(np.std(beats, axis=0)))
            d.update(corr_nn_med=float(np.median(corr_nn)), r2_nn_med=float(np.median(r2_nn)),
                     corr_gain=float(np.median(corr_nn) - np.median(corr_raw)),
                     rmse_raw=float(rmse_raw), rmse_nn=float(rmse_nn),
                     out_sd=out_sd, in_sd=in_sd, out_in_sd_ratio=out_sd / max(in_sd, 1e-12),
                     corr_nn_p10=float(np.percentile(corr_nn, 10)))
        rows.append(d)

    fieldnames = [k for k in rows[0].keys()]
    with open(out / "files_templates.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames); w.writeheader(); w.writerows(rows)

    # 保存模板数组（全部文件），便于复现
    np.savez_compressed(out / "templates.npz",
                        stems=np.array([r["stem"] for r in records]),
                        templates=np.stack([r["_tmpl"] for r in records]),
                        zbar=np.stack([r["_zbar"] for r in records]),
                        comps=np.stack([np.stack(r["_comps"]) for r in records]),
                        t=T)
    if pred_all is not None:
        np.savez_compressed(out / "beats_and_pred.npz", X=Xall.astype(np.float32),
                            Y=Yall.astype(np.float32), P=pred_all.astype(np.float32),
                            G=Gall, stems=np.array([r["stem"] for r in records]))

    # ---------------- 汇总 ----------------
    def stat(sub, key):
        a = np.array([r[key] for r in sub], float)
        return dict(med=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)),
                    mean=float(np.mean(a)))
    summ = dict(seed=seed, n_files=len(records), n_beats=int(len(Xall)),
                n_train=int(mtr.sum()), n_val=int(mva.sum()), n_test=int(mte.sum()),
                files_train=len(train_stems), files_test=len(test_stems))
    for key in ("fit_r2", "corr_raw_med", "r2_raw_med", "corr_const"):
        summ[key] = stat(rows, key)
    if pred_all is not None:
        for key in ("corr_nn_med", "r2_nn_med", "corr_gain", "rmse_raw", "rmse_nn", "out_in_sd_ratio"):
            summ[key] = stat(rows, key)
        # 测试文件子集
        te = [r for r in rows if r["split"] == "test"]
        summ["test"] = {k: stat(te, k) for k in ("corr_raw_med", "corr_nn_med", "r2_nn_med", "corr_gain")}
        summ["better_corr_files_all"] = int(sum(r["corr_nn_med"] > r["corr_raw_med"] for r in rows))
        summ["better_corr_files_test"] = int(sum(r["corr_nn_med"] > r["corr_raw_med"] for r in te))
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "summary_text.txt", "w", encoding="utf-8") as fh:
        for k, v in summ.items():
            fh.write(f"{k}={v}\n")

    print(json.dumps(summ, ensure_ascii=False, indent=2), flush=True)

    # ---------------- 画图 ----------------
    # 图1：3 个文件的模板拟合（平均搏动 + 3 高斯模板 + 三个分量）
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10.0), constrained_layout=True)
    picks = [records[i] for i in test_idx[:3]] if len(test_idx) >= 3 else records[:3]
    for ax, r in zip(axes, picks):
        ax.plot(T, r["_zbar"], color="#7f7f7f", lw=1.6, label="该文件平均搏动（宽带 0.4–20 Hz）")
        for j, (c, lab, col) in enumerate(zip(r["_comps"], ["G1 主波", "G2 潮波", "G3 重搏波"], ["#1f77b4", "#2ca02c", "#ff7f0e"])):
            ax.plot(T, c, lw=1.1, ls="--", color=col, label=lab, alpha=0.9)
        ax.plot(T, r["_tmpl"] * np.ptp(r["_zbar"]) + r["_zbar"].mean(), color="#d62728", lw=2.2, label="3 高斯模板（归一前后对照）")
        ax.axvline(0, color="#999", ls=":", lw=1)
        ax.set_title(f"{r['stem']}  n={r['n_beats']}  拟合 R²={r['r2_template']:.3f}  "
                     f"H=( {r['H1']:.2f}, {r['H2']:.2f}, {r['H3']:.2f} )  N2={r['N2']*1000:.0f} ms  N3={r['N3']*1000:.0f} ms", fontsize=10)
        ax.set_ylabel("归一化幅度"); ax.grid(alpha=0.25); ax.legend(fontsize=7.5, loc="upper right")
    axes[-1].set_xlabel("相对主波峰的时间 (s)")
    fig.suptitle("每个数据自己的模板：3 个正高斯（主波 / 潮波 / 重搏波）拟合平均搏动（测试集示例）", fontsize=12.5)
    fig.savefig(out / "fig_templates_examples.png", dpi=140); plt.close(fig)

    # 图2：全部 100 个文件的模板小图
    ns = len(records)
    ncol = 10 if ns <= 120 else 14
    nrow = int(np.ceil(ns / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.35, nrow * 1.15), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for k, r in enumerate(records):
        ax = axes[k // ncol, k % ncol]
        ax.plot(T, r["_tmpl"], color="#d62728", lw=0.9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{r['stem'][:8]} R²{r['r2_template']:.2f}", fontsize=5.5)
    for k in range(ns, nrow * ncol):
        axes[k // ncol, k % ncol].set_visible(False)
    fig.suptitle(f"{ns} 个文件各自的 3 高斯模板（每个小图一个文件，横轴 −0.35→+0.45 s，峰在 0）", fontsize=11)
    fig.savefig(out / "fig_all_templates.png", dpi=(150 if ns <= 120 else 110)); plt.close(fig)

    if pred_all is not None:
        # 图3：测试文件逐搏展示：宽带原始 vs 自己的模板 vs 网络输出
        fig, axes = plt.subplots(3, 2, figsize=(14.5, 9.8), constrained_layout=True)
        ex = []
        for r in [records[i] for i in test_idx[:3]]:
            ii = np.where(Gall == r["stem"])[0]
            for j in np.linspace(0, len(ii) - 2, 2).astype(int):
                ex.append((r, ii[j]))
        for ax, (r, idx) in zip(axes.ravel(), ex[:6]):
            b = Xall[idx]; p = pred_all[idx]; tm = r["_tmpl"]
            ax.plot(T, b, color="#9e9e9e", lw=1.1, label="宽带原始搏动（归一）")
            ax.plot(T, tm, color="#d62728", lw=1.8, label="它自己的 3 高斯模板")
            ax.plot(T, p, color="#1f77b4", lw=1.4, ls="--", label="网络输出")
            c_raw = template_fit_stats(b, tm)[0]; c_nn = template_fit_stats(p, tm)[0]
            ax.set_title(f"{r['stem']}  corr(raw,模板)={c_raw:.2f} → corr(网络,模板)={c_nn:.2f}", fontsize=9.5)
            ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="upper right")
        axes[-1, 0].set_xlabel("相对主波峰的时间 (s)"); axes[-1, 1].set_xlabel("相对主波峰的时间 (s)")
        fig.suptitle("测试文件（训练时没见过）：宽带原始搏动、自己的模板、网络输出", fontsize=12.5)
        fig.savefig(out / "fig_test_beats.png", dpi=140); plt.close(fig)

        # 图4：汇总散点
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), constrained_layout=True)
        rr = [r for r in rows if "corr_nn_med" in r]
        tr = [r for r in rr if r["split"] == "train"]
        te = [r for r in rr if r["split"] == "test"]
        ax = axes[0]
        ax.scatter([r["corr_raw_med"] for r in tr], [r["corr_nn_med"] for r in tr], s=22, color="#bdbdbd", label="训练文件")
        ax.scatter([r["corr_raw_med"] for r in te], [r["corr_nn_med"] for r in te], s=42, color="#d62728", label="测试文件（没见过）")
        lo = min(min(r["corr_raw_med"] for r in rr), min(r["corr_nn_med"] for r in rr)) - 0.03
        ax.plot([lo, 1], [lo, 1], ls="--", color="#666", lw=1)
        ax.set_xlabel("原始搏动 与 自己的模板 相关（中位/文件）"); ax.set_ylabel("网络输出 与 自己的模板 相关")
        ax.set_title("网络是否更接近自己的模板？"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
        ax = axes[1]
        keys = ["原始搏动", "网络输出", "常数：训练平均模板"]
        meds = [np.median([r["corr_raw_med"] for r in te]), np.median([r["corr_nn_med"] for r in te]),
                np.median([r["corr_const"] for r in te])]
        ax.bar([0, 1, 2], meds, color=["#9e9e9e", "#1f77b4", "#ff7f0e"], width=0.55)
        for i, v in enumerate(meds):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(keys, fontsize=8); ax.set_ylim(0, 1.05)
        ax.set_ylabel(f"与模板相关（测试 {len(te)} 文件中位）")
        ax.set_title("测试文件：相关系数中位（含常数基线）"); ax.grid(axis="y", alpha=0.25)
        ax = axes[2]
        ax.scatter([r["fit_r2"] for r in rr], [r["corr_nn_med"] for r in rr], s=24,
                   c=["#bdbdbd" if r["split"] == "train" else "#d62728" for r in rr])
        ax.set_xlabel("3 高斯模板对平均搏动的拟合 R²"); ax.set_ylabel("网络输出与模板相关")
        ax.set_title("模板本身拟合得好不好 vs 网络效果"); ax.grid(alpha=0.25)
        fig.suptitle(f"{len(records)} 文件模板 + 神经网络（seed {seed}，按文件 80/10/10 划分）", fontsize=12)
        fig.savefig(out / "fig_summary_nn.png", dpi=140); plt.close(fig)

        # 图5：全段重建示例（2 个测试文件）：宽带原始 vs 逐搏拼接的网络输出（按各搏原始幅度缩放）
        pick2 = [records[i] for i in test_idx[:2]]
        fig, axes = plt.subplots(2, 1, figsize=(14.5, 7.6), constrained_layout=True)
        for ax, r in zip(axes, pick2):
            stem = r["stem"]
            ii = np.where(Gall == stem)[0]
            pred = pred_all[ii]
            peaks = r["_peaks"]
            xw = r["_xw"]; n = len(xw)
            # 逐搏以原始该搏的幅度（峰谷差）缩放网络输出，放到全段时间轴上
            rec = np.zeros(n); wsum = np.zeros(n)
            win = np.hanning(L)
            # beats 与 peaks 一一对应（get_beats 跳过的峰不在 peaks 中）
            beats = r["_beats"]
            for k, p in enumerate(peaks[:len(beats)]):
                if k >= len(pred):
                    break
                amp = float(np.ptp(xw[p - NX:p + NW + 1]))
                seg = pred[k] * amp
                s0, s1 = p - NX, p + NW + 1
                rec[s0:s1] += seg * win
                wsum[s0:s1] += win
            ok = wsum > 1e-9
            idx_all = np.arange(n)
            rec = np.where(ok, rec / np.maximum(wsum, 1e-12), np.nan)
            good = np.isfinite(rec)
            if good.any():                       # 搏动间空隙（RR > 0.8 s）用线性插值接上，避免平直台阶
                rec = np.interp(idx_all, idx_all[good], rec[good])
            tt = np.arange(n) / FS
            sl = (tt >= 4.0) & (tt <= 9.0)
            ax.plot(tt[sl], xw[sl] - xw[sl].mean(), color="#9e9e9e", lw=0.9, label="宽带原始（0.4–20 Hz）")
            ax.plot(tt[sl], rec[sl] - rec[sl].mean(), color="#1f77b4", lw=1.2, label="逐搏网络输出拼接（×该搏原始幅度）")
            ax.set_title(f"{stem}：网络拟合后的整段波形（4–9 s）", fontsize=10)
            ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="upper right")
        axes[-1].set_xlabel("时间 (s)")
        fig.suptitle("全段重建示例（测试文件，网络没见过）", fontsize=12)
        fig.savefig(out / "fig_reconstruction.png", dpi=140); plt.close(fig)

    print("done", flush=True)


if __name__ == "__main__":
    main()
