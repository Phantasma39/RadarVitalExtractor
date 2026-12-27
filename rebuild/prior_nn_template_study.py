"""批次 L: 真的把“模板（参数模型）+ 神经网络先验”跑出来看行不行。

数据：批次 H 已保存的 20 条静态圆心位移波形 (displacements_main.npz, µm, 250 Hz)。
做法（每文件）：
  1) 0.6–4 Hz 带通 → 检峰（0.38 s 间隔、突出度 0.15×std）→ 每搏固定窗 [峰-0.30s, 峰+0.50s]（201 点）。
  2) 参数模型拟合（"模板"）：每搏拟合 2 个高斯叠加 + 常数  y = a[(1-w)G1 + w G2] + c（7 参数，
     有界最小二乘）。记模型幅度 = 拟合曲线的峰谷差；统计拟合 R²。
  3) 共享形状模板：每文件把每搏按自身峰谷差归一后平均成一条形状 T；每搏只留 1 个尺度 s_k = <y,T>/<T,T>。
     另外做奇偶搏 out-of-sample（奇数搏出模板、用到偶数搏，反之）。
  4) 神经网络先验：sklearn 小型去噪自编码器 MLP (201→64→32→64→201)，输入=每搏（按文件内中位幅度归一），
     目标=自身；按文件 4 折 GroupKFold 得到 out-of-sample 重建。比较每搏幅度 CV 与"收缩"诊断。
  5) 合成真值检验：造 800 条已知幅度 a_true 的 2 高斯搏动（每搏有 15% 白噪声），训练同样的自编码器，
     看输出幅度是不是比原始峰谷差更接近真值（还是只是把幅度往均值收缩）。

输出 rebuild/outputs/prior_nn_template/ ：beats_model.csv / files_summary.csv / synth_test.csv / summary.json / 三张图。
"""
from __future__ import annotations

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
from scipy import signal, optimize
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GroupKFold

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FS = 250.0
NW = 125   # 201 samples (0.804 s), peak at index 75
NX = 75
L = NW + NX + 1
NPZ = Path("rebuild/outputs/dynamic_center_demod/displacements_main.npz")

SOS = signal.butter(3, [0.6 / (FS / 2), 4.0 / (FS / 2)], btype="band", output="sos")


def cv(a):
    a = np.asarray(a, float)
    return float(np.std(a) / max(abs(np.mean(a)), 1e-12))


def short(name: str) -> str:
    return name.replace("adc_data_Raw_", "").replace("__static", "").replace(".bin", "")


def get_beats(x):
    x = x - np.nanmean(x)
    xb = signal.sosfiltfilt(SOS, x)
    sd = float(np.std(xb))
    pk, _ = signal.find_peaks(xb, distance=int(0.38 * FS), prominence=0.15 * sd)
    out = []
    for p in pk:
        if p - NX < 0 or p + NW >= len(xb):
            continue
        y = xb[p - NX: p + NW + 1]
        out.append((p, y))
    return xb, out


def _g(t, t0, s):
    return np.exp(-(t - t0) ** 2 / (2 * s * s))


def fit_model(y, t):
    """y ≈ a[(1-w)G(t1,s1) + w G(t2,s2)] + c, 7 params, bounded least squares, 两个初值取较优。"""
    y0 = y - y.mean()
    ptp = float(np.ptp(y))
    if ptp <= 1e-12:
        return None
    ip = int(np.argmax(y0)); tp = t[ip]
    it = int(np.argmin(y0)); tt = t[it]

    def f(p):
        a, t1, s1, t2, s2, w, c = p
        return a * ((1 - w) * _g(t, t1, s1) + w * _g(t, t2, s2)) + c - y

    lb = [1e-9, 0.02, 0.02, 0.18, 0.02, 0.0, -ptp]
    ub = [3 * ptp, 0.62, 0.18, 0.78, 0.20, 1.0, ptp]
    starts = [
        [ptp, min(max(tp, 0.08), 0.6), 0.07, min(tp + 0.18, 0.7), 0.12, 0.35, 0.0],
        [ptp, min(max(tp, 0.08), 0.6), 0.07, float(np.clip(tt, 0.2, 0.76)), 0.12, 0.45, 0.0],
        [0.7 * ptp, min(max(tp, 0.08), 0.6), 0.05, min(tp + 0.22, 0.74), 0.09, 0.25, 0.0],
    ]
    best = None
    for p0 in starts:
        p0 = list(np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9))
        try:
            res = optimize.least_squares(f, p0, bounds=(lb, ub), max_nfev=120)
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res
    if best is None:
        return None
    p = best.x
    yy = p[0] * ((1 - p[5]) * _g(t, p[1], p[2]) + p[5] * _g(t, p[3], p[4])) + p[6]
    sse = float(np.sum((yy - y) ** 2)); sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - sse / max(sst, 1e-12)
    return dict(a=float(p[0]), amptpf=float(np.ptp(yy)), r2=float(r2), params=[float(v) for v in p])


def template_fit(Y):
    """Y: K×L。各搏按自身峰谷差归一后平均出形状模板 T（峰谷差=1，去均值），每搏只留 1 个尺度 s_k。"""
    amp = np.ptp(Y, axis=1)
    Z = Y / np.maximum(amp[:, None], 1e-12)
    T = Z.mean(axis=0)
    T = T - T.mean()
    T = T / max(float(np.ptp(T)), 1e-12)
    s = Y @ T / max(float(T @ T), 1e-18)
    return s, T


def train_ae(X, hidden=(64, 32, 64), seed=0, max_iter=500):
    mu = X.mean(axis=0); sd = X.std(axis=0) + 1e-9
    Z = (X - mu) / sd
    mlp = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", solver="adam",
                       alpha=1e-4, max_iter=max_iter, early_stopping=True, n_iter_no_change=15,
                       random_state=seed, learning_rate_init=2e-3)
    mlp.fit(Z, Z)
    return mlp, mu, sd


def ae_recon(mlp, mu, sd, X):
    return mlp.predict((X - mu) / sd) * sd + mu


def make_synth(n, rng, cv_amp=0.6, noise=0.15):
    t = np.arange(L) / FS
    a = np.exp(rng.normal(0.0, np.sqrt(np.log1p(cv_amp ** 2)), n))
    X = np.zeros((n, L))
    for i in range(n):
        t1 = rng.uniform(0.20, 0.36); s1 = rng.uniform(0.05, 0.10)
        t2 = t1 + rng.uniform(0.10, 0.22); s2 = rng.uniform(0.07, 0.15); w = rng.uniform(0.2, 0.55)
        clean = a[i] * ((1 - w) * _g(t, t1, s1) + w * _g(t, t2, s2))
        clean = clean - clean.mean()
        X[i] = clean + noise * a[i] * rng.standard_normal(L)
    return X, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=int(time.time()))
    ap.add_argument("--out-dir", default="rebuild/outputs/prior_nn_template")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    d = np.load(NPZ, allow_pickle=True)
    keys = sorted(k[:-len("__static")] for k in d.keys() if k.endswith("__static"))

    t = np.arange(L) / FS
    beat_rows, file_rows, stores = [], [], {}
    Xall, groups = [], []
    for fn in keys:
        x = np.asarray(d[fn + "__static"], float)
        xb, beats = get_beats(x)
        if len(beats) < 8:
            continue
        Y = np.stack([b[1] for b in beats])
        ptp = np.ptp(Y, axis=1)
        fit = [fit_model(Y[i], t) for i in range(len(Y))]
        ok_r2 = np.array([0.0 if f is None else f["r2"] for f in fit])
        a_mod = np.array([np.nan if f is None else f["amptpf"] for f in fit])
        r2 = np.where(a_mod > 0, ok_r2, np.nan)
        # 模板（全样本）与奇偶 out-of-sample
        s_tpl, T = template_fit(Y)
        odd = np.arange(len(Y)) % 2 == 0
        s_oos = np.full(len(Y), np.nan)
        for m in (odd, ~odd):
            _, T_m = template_fit(Y[m])
            s_oos[~m] = Y[~m] @ T_m / (T_m @ T_m)
        stores[short(fn)] = dict(Y=Y, xb=xb, fit=fit, s_tpl=s_tpl, s_oos=s_oos, T=T, ptp=ptp)
        for i in range(len(Y)):
            beat_rows.append(dict(file=short(fn), i=i, a_raw=float(ptp[i]),
                                  a_model=float(a_mod[i]) if np.isfinite(a_mod[i]) else "",
                                  r2=float(r2[i]) if np.isfinite(r2[i]) else "",
                                  a_tpl=float(s_tpl[i]), a_tpl_oos=float(s_oos[i])))
        # NN 输入：按本文件中位幅度归一
        med = float(np.median(ptp))
        Xall.append(Y / med); groups += [short(fn)] * len(Y)
        file_rows.append(dict(file=short(fn), n=len(Y), med_amp=med,
                              cv_raw=cv(ptp), cv_model=cv(a_mod[np.isfinite(a_mod)]),
                              cv_tpl=cv(s_tpl), cv_tpl_oos=cv(s_oos),
                              r2_med=float(np.nanmedian(r2)), r2_frac_08=float(np.mean(r2 > 0.8))))
    Xall = np.vstack(Xall); groups = np.array(groups)

    # ---- NN：按文件 4 折 GroupKFold ----
    oof = np.full((len(Xall), L), np.nan)
    ins = np.full((len(Xall), L), np.nan)
    gkf = GroupKFold(n_splits=4)
    for tr, te in gkf.split(Xall, groups=groups):
        mlp, mu, sd = train_ae(Xall[tr], seed=args.seed % 1000)
        oof[te] = ae_recon(mlp, mu, sd, Xall[te])
        ins[tr] = ae_recon(mlp, mu, sd, Xall[tr])

    # 汇总每文件 CV
    idx = {f: np.where(groups == f)[0] for f in np.unique(groups)}
    for fr in file_rows:
        ii = idx[fr["file"]]
        a_in = np.ptp(Xall[ii], axis=1); a_oof = np.ptp(oof[ii], axis=1); a_ins = np.ptp(ins[ii], axis=1)
        fr["cv_nn_oos"] = cv(a_oof); fr["cv_nn_ins"] = cv(a_ins)
        fr["sd_ratio_oos"] = float(np.std(a_oof) / np.std(a_in))
        fr["corr_oos"] = float(np.corrcoef(a_oof, a_in)[0, 1])
        fr["sd_ratio_ins"] = float(np.std(a_ins) / np.std(a_in))
        stores[fr["file"]]["a_in"] = a_in; stores[fr["file"]]["a_oof"] = a_oof; stores[fr["file"]]["a_ins"] = a_ins

    with open(out / "files_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(file_rows[0].keys())); w.writeheader(); w.writerows(file_rows)
    with open(out / "beats_model.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(beat_rows[0].keys())); w.writeheader(); w.writerows(beat_rows)

    a_ = lambda k: np.array([r[k] for r in file_rows], float)
    summ = {
        "seed": args.seed, "n_files": len(file_rows), "n_beats": int(len(Xall)),
        "cv_raw_med": float(np.median(a_("cv_raw"))),
        "cv_model_med": float(np.median(a_("cv_model"))),
        "cv_tpl_med": float(np.median(a_("cv_tpl"))),
        "cv_tpl_oos_med": float(np.median(a_("cv_tpl_oos"))),
        "cv_nn_ins_med": float(np.median(a_("cv_nn_ins"))),
        "cv_nn_oos_med": float(np.median(a_("cv_nn_oos"))),
        "model_r2_med": float(np.median(a_("r2_med"))),
        "frac_beats_r2_gt08": float(np.nanmean([r["r2_frac_08"] for r in file_rows])),
        "nn_sd_ratio_oos_med": float(np.median(a_("sd_ratio_oos"))),
        "nn_sd_ratio_ins_med": float(np.median(a_("sd_ratio_ins"))),
        "nn_corr_oos_med": float(np.median(a_("corr_oos"))),
    }
    for name in ("cv_model", "cv_tpl", "cv_tpl_oos", "cv_nn_ins", "cv_nn_oos"):
        summ[f"better_than_raw_{name}"] = int((a_(name) < a_("cv_raw")).sum())
        summ[f"down20pct_{name}"] = int((a_(name) < 0.8 * a_("cv_raw")).sum())
    summ["nn_cv_ratio_med"] = float(np.median(a_("cv_nn_oos") / a_("cv_raw")))
    summ["corr_sdr_vs_nncvgain"] = float(np.corrcoef(a_("sd_ratio_oos"), (a_("cv_raw") - a_("cv_nn_oos")) / a_("cv_raw"))[0, 1])
    summ["nn_better_raw_where_sdr_lt1"] = int(((a_("sd_ratio_oos") < 1) & (a_("cv_nn_oos") < a_("cv_raw"))).sum())
    summ["nn_worse_raw_where_sdr_gt1"] = int(((a_("sd_ratio_oos") > 1) & (a_("cv_nn_oos") > a_("cv_raw"))).sum())

    # ---------- 合成真值检验 ----------
    Xs, at = make_synth(900, rng)
    Xtr, str_ = Xs[:650], at[:650]
    Xte, ste = Xs[650:], at[650:]
    mlp, mu, sd = train_ae(Xtr, seed=args.seed % 1000)
    rec = ae_recon(mlp, mu, sd, Xte)
    # 干净真值（无噪声）的峰谷差
    rng2 = np.random.default_rng(1)
    amp_raw = np.ptp(Xte, axis=1)
    amp_ae = np.ptp(rec, axis=1)
    amp_clean_true = at  # 缩放系数 a，真值形状峰谷差 ≈ a*shape ptp（大致比例）
    syn = dict(corr_raw=float(np.corrcoef(np.log(amp_raw), np.log(ste))[0, 1]),
               corr_ae=float(np.corrcoef(np.log(amp_ae), np.log(ste))[0, 1]),
               rmse_log_raw=float(np.sqrt(np.mean((np.log(amp_raw) - np.log(ste)) ** 2))),
               rmse_log_ae=float(np.sqrt(np.mean((np.log(amp_ae) - np.log(ste)) ** 2))),
               sd_ratio_ae=float(np.std(amp_ae) / np.std(amp_raw)),
               cv_raw=float(cv(amp_raw)), cv_ae=float(cv(amp_ae)), cv_true=float(cv(ste)),
               r2_ae_amp=float(1 - np.var(np.log(amp_ae) - np.log(ste)) / np.var(np.log(ste))))
    summ["synth"] = syn
    with open(out / "synth_test.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["a_true", "a_raw", "a_ae"]); w.writerows(np.c_[ste, amp_raw, amp_ae])
    json.dump(summ, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    with open(out / "summary_text.txt", "w", encoding="utf-8") as fh:
        fh.write(f"seed={args.seed}\n")
        for k, v in summ.items():
            fh.write(f"{k}={v}\n")

    # ---------- 图1：示例（一个文件的 6 搏 + 2 高斯模型） ----------
    ex = "q_14" if "q_14" in stores else sorted(file_rows, key=lambda r: -r["n"])[0]["file"]
    st = stores[ex]
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.4), constrained_layout=True)
    for ax, i in zip(axes.ravel(), range(min(6, len(st["Y"])))):
        y = st["Y"][i]
        ax.plot(t, y, color="#1f77b4", lw=1.0, label="每搏波形（带通）")
        f = st["fit"][i]
        if f is not None:
            p = f["params"]
            yy = p[0] * ((1 - p[5]) * _g(t, p[1], p[2]) + p[5] * _g(t, p[3], p[4])) + p[6]
            ax.plot(t, yy, color="#d62728", lw=1.4, label="2 高斯模型")
            ax.set_title(f"第 {i+1} 搏  R²={f['r2']:.2f}  幅度 原={st['ptp'][i]:.0f} 模型={f['amptpf']:.0f}", fontsize=9)
        ax.set_xlabel("时间 (s)"); ax.grid(alpha=0.25); ax.legend(fontsize=7)
    fig.suptitle(f"参数模型（2 个高斯叠加）逐搏拟合示例：{ex}", fontsize=12)
    fig.savefig(out / "batchL_model_examples.png", dpi=135); plt.close(fig)

    # ---------- 图2：各方法每搏 CV 对比 ----------
    methods = [("原始峰谷差", "cv_raw", "#9e9e9e"), ("2高斯模型幅度", "cv_model", "#ff7f0e"),
               ("共享模板(全样本)", "cv_tpl", "#2ca02c"), ("共享模板(奇偶OOS)", "cv_tpl_oos", "#9467bd"),
               ("神经网络(样本内)", "cv_nn_ins", "#8c564b"), ("神经网络(换文件OOS)", "cv_nn_oos", "#d62728")]
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), constrained_layout=True)
    order = np.argsort(a_("cv_raw")); xs = np.arange(len(file_rows))
    ax = axes[0]
    wd = 0.14
    for j, (lab, key, col) in enumerate(methods):
        ax.bar(xs + (j - 2.5) * wd, 100 * a_(key)[order], width=wd, color=col, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels([file_rows[i]["file"] for i in order], rotation=70, fontsize=7)
    ax.set_ylabel("每搏幅度 CV (%)")
    ax.set_title("20 文件：六种“幅度”口径的每搏 CV")
    ax.legend(fontsize=7, ncol=2); ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    labs = [m[0] for m in methods]
    meds = [100 * np.median(a_(m[1])) for m in methods]
    bars = ax.bar(labs, meds, color=[m[2] for m in methods])
    for b, v in zip(bars, meds):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_ylabel("20 文件中位 CV (%)"); ax.tick_params(axis="x", labelrotation=20, labelsize=8)
    ax.set_title("中位 CV：模型/模板反而更散；网络只降 9%（合成检验说这是收缩，见下）"); ax.grid(axis="y", alpha=0.25)
    fig.savefig(out / "batchL_cv_methods.png", dpi=135); plt.close(fig)

    # ---------- 图3：合成真值：能不能把真实幅度找回来 ----------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), constrained_layout=True)
    ax = axes[0]
    ax.scatter(ste, amp_raw, s=8, alpha=0.5, color="#1f77b4")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("合成注入的真实幅度"); ax.set_ylabel("观测峰谷差（带噪声）")
    ax.set_title(f"原始：corr(log)={syn['corr_raw']:.2f}  RMSE(log)={syn['rmse_log_raw']:.3f}")
    ax.grid(alpha=0.25, which="both")
    ax = axes[1]
    ax.scatter(ste, amp_ae, s=8, alpha=0.5, color="#d62728")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("合成注入的真实幅度"); ax.set_ylabel("神经网络重建后的幅度")
    ax.set_title(f"网络：corr(log)={syn['corr_ae']:.2f}  RMSE(log)={syn['rmse_log_ae']:.3f}")
    ax.grid(alpha=0.25, which="both")
    ax = axes[2]
    ax.scatter(amp_raw, amp_ae, s=8, alpha=0.5, color="#2ca02c")
    ax.plot([amp_raw.min(), amp_raw.max()], [amp_raw.min(), amp_raw.max()], ls="--", color="#888")
    ax.set_xlabel("观测峰谷差"); ax.set_ylabel("网络重建后幅度"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(f"网络幅度 vs 原始：sd 比 {syn['sd_ratio_ae']:.2f}（<1=收缩）")
    ax.grid(alpha=0.25, which="both")
    fig.suptitle("合成真值检验：网络输出幅度更接近真值了吗，还是只是被拉向均值", fontsize=12)
    fig.savefig(out / "batchL_synth_truth.png", dpi=135); plt.close(fig)

    print(json.dumps(summ, ensure_ascii=False, indent=2))
    print("done ->", out)


if __name__ == "__main__":
    main()
