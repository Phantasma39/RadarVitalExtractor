"""用批次 M 训练好的模板网络（outputs/template_nn_100/mlp_model.joblib）
对随机 20 个新文件输出最终波形（宽带 0.4–20 Hz → 逐搏网络拟合 → 按原搏幅度缩放 → 拼回整段）。

- 抽样：从数据盘 962 个文件中排除批次 M 用过的 100 个后，随机抽 20 个（seed=当前时间）。
- 输入：每个文件静态圆心位移的 0.4–20 Hz 宽带信号；主波检峰用 0.6–4 Hz。
- 输出：outputs/template_nn_apply20/final_waves.npz（t, raw_wide, final, 每个文件）
         waves/<stem>.png（每个文件一张：25 s 总览 + 4–9 s 放大）
        fig_overview_20.png（20 文件 5×4 总览）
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
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import template_nn_100_prep as prep
import template_nn_100 as t100
import dynamic_center_demod_study as dcd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path("outputs/template_nn_apply20")
CACHE = OUT / "cache"
FS = 250.0


def apply_one(stem, disp, nn):
    xw = t100.bandpass(disp, 0.4, 20.0)
    xd = t100.bandpass(disp, 0.6, 4.0)
    beats, peaks = t100.get_beats(xw, xd)
    n = len(xw)
    if beats is None or len(beats) == 0:
        return None
    pred = nn.predict(beats)                      # K×201, 归一化模板形状
    pred = pred - pred.mean(axis=1, keepdims=True)
    pred = pred / np.maximum(np.ptp(pred, axis=1, keepdims=True), 1e-9)
    L = t100.L
    win = np.hanning(L)
    rec = np.zeros(n); wsum = np.zeros(n)
    for k, p in enumerate(peaks):
        amp = float(np.ptp(xw[p - t100.NX: p + t100.NW + 1]))
        seg = pred[k] * amp
        s0, s1 = p - t100.NX, p + t100.NW + 1
        rec[s0:s1] += seg * win
        wsum[s0:s1] += win
    ok = wsum > 1e-9
    idx = np.arange(n)
    rec = np.where(ok, rec / np.maximum(wsum, 1e-12), np.nan)
    good = np.isfinite(rec)
    if good.any():
        rec = np.interp(idx, idx[good], rec[good])
    return dict(xw=xw, final=rec, pred=pred, peaks=peaks, beats=beats, xd=xd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="outputs/template_nn_100/mlp_model.joblib")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    seed = args.seed if args.seed is not None else int(time.time())
    used = set()
    try:
        man100 = json.loads(Path("outputs/template_nn_100/manifest.json").read_text(encoding="utf-8"))
        used = set(man100.get("files", []))
    except Exception:
        pass
    all_files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    pool = [p for p in all_files if p.name not in used]
    import random
    chosen = random.Random(seed).sample(pool, min(args.n, len(pool)))
    (OUT / "manifest.json").write_text(json.dumps(
        dict(seed=seed, n=len(chosen), sampled_from=f"remaining {len(pool)} files (excluded batch M 100)",
             files=[p.name for p in chosen]), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"seed={seed}  n={len(chosen)}  pool={len(pool)}", flush=True)

    # 预处理（缓存）
    jobs = [(str(p), str(CACHE), 25.0, 3) for p in chosen]
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(prep.process_one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result(); res[r["stem"]] = r
            print(f"[{i}/{len(jobs)}] {r.get('stem')} {r.get('status')} {r.get('sec','')}", flush=True)
    print(f"prep done in {time.time()-t0:.0f}s", flush=True)

    nn = joblib.load(args.model)
    rows = []
    store = {}
    for path in chosen:
        stem = dcd.safe_stem(path.name)
        fcache = CACHE / f"{stem}.npz"
        if not fcache.exists():
            print("missing cache", stem, flush=True); continue
        zc = np.load(fcache, allow_pickle=True)
        disp = np.asarray(zc["disp"], float)
        out = apply_one(stem, disp, nn)
        if out is None:
            print("no beats", stem, flush=True); continue
        xw, final, peaks, beats = out["xw"], out["final"], out["peaks"], out["beats"]
        # 指标：逐搏 原始宽带 vs 最终 的相关（去均值后）
        cc = []
        for pk in peaks:
            a = xw[pk - t100.NX:pk + t100.NW + 1]; a = a - a.mean()
            b = final[pk - t100.NX:pk + t100.NW + 1]; b = b - b.mean()
            den = np.sqrt((a @ a) * (b @ b))
            if den > 1e-12:
                cc.append(float(a @ b / den))
        rr = np.diff(peaks) / FS
        mb = beats.mean(axis=0); mb = mb - mb.mean()
        bc = [float(np.corrcoef(b - b.mean(), mb)[0, 1]) for b in beats]
        snr8 = float(zc["snr8"])
        rows.append(dict(stem=stem, file=path.name, bin=int(zc["bin"]), snr8=snr8,
                         periodicity=float(zc["periodicity"]), peak_hz=float(zc["peak_hz"]),
                         n_beats=int(len(peaks)), rr_med=float(np.median(rr)) if len(rr) else np.nan,
                         rr_cv=float(np.std(rr) / max(np.mean(rr), 1e-9)) if len(rr) > 2 else np.nan,
                         beat_corr_med=float(np.median(bc)) if bc else np.nan,
                         corr_raw_final_med=float(np.median(cc)) if cc else np.nan,
                         quality=("OK" if (snr8 >= 15 and (not bc or np.median(bc) >= 0.5)) else "LOW")))
        store[stem] = dict(t=np.arange(len(disp)) / FS, raw_wide=xw, final=final, disp=disp,
                           amp_scale=float(np.std(final) / max(np.std(xw), 1e-9)), snr8=float(zc["snr8"]))

    with open(OUT / "apply_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    npz = {}
    for stem, s in store.items():
        npz[f"{stem}__t"] = s["t"].astype(np.float32)
        npz[f"{stem}__raw_wide"] = s["raw_wide"].astype(np.float32)
        npz[f"{stem}__final"] = s["final"].astype(np.float32)
    np.savez_compressed(OUT / "final_waves.npz", **npz)

    # 单文件图：只画 25 s 全段（不放大）
    wdir = OUT / "waves"; wdir.mkdir(exist_ok=True)
    for stem, s in store.items():
        t = s["t"]; xw = s["raw_wide"]; fin = s["final"]
        fig, ax = plt.subplots(figsize=(15.0, 3.6), constrained_layout=True)
        ax.plot(t, xw - np.mean(xw), color="#9e9e9e", lw=0.75, label="原始宽带位移（0.4–20 Hz）")
        ax.plot(t, fin - np.mean(fin), color="#1f77b4", lw=1.05, label="网络拟合后的最终波形")
        ax.set_xlim(0, len(t) / FS); ax.set_xlabel("时间 (s)"); ax.set_ylabel("µm")
        row = next(r for r in rows if r["stem"] == stem)
        ax.set_title(f"{stem}  SNR8={s['snr8']:.1f} dB  n={row['n_beats']} 质量={row['quality']}", fontsize=10)
        ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.25)
        fig.savefig(wdir / f"{stem}.png", dpi=135); plt.close(fig)

    # 20 文件总览 5×4
    stems = list(store.keys())
    ncol, nrow = 4, int(np.ceil(len(stems) / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 4.6, nrow * 2.55), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, stem in enumerate(stems):
        s = store[stem]; ax = axes[i // ncol, i % ncol]
        t = s["t"]; sl = np.ones(len(t), bool)
        ax.plot(t[sl], s["raw_wide"][sl] - np.mean(s["raw_wide"][sl]), color="#b0b0b0", lw=0.65)
        ax.plot(t[sl], s["final"][sl] - np.mean(s["final"][sl]), color="#1f77b4", lw=0.95)
        row = next(r for r in rows if r["stem"] == stem)
        ax.set_title(f"{stem}  n={row['n_beats']}  SNR8={row['snr8']:.0f} {row['quality']}", fontsize=7.5)
        ax.tick_params(labelsize=6); ax.grid(alpha=0.2)
        ax.set_xlim(0, len(t) / FS)
    for i in range(len(stems), nrow * ncol):
        axes[i // ncol, i % ncol].set_visible(False)
    fig.suptitle(f"随机 20 个新文件：原始宽带（灰） vs 网络最终波形（蓝），25 s 全段（seed {seed}）", fontsize=12)
    fig.savefig(OUT / "fig_overview_20.png", dpi=135); plt.close(fig)

    # 汇总
    cc = np.array([r["corr_raw_final_med"] for r in rows], float)
    summ = dict(seed=seed, n_files=len(rows), n_beats=int(sum(r["n_beats"] for r in rows)),
                corr_raw_final_med=float(np.median(cc)) if len(cc) else None,
                corr_p10=float(np.percentile(cc, 10)) if len(cc) else None,
                corr_p90=float(np.percentile(cc, 90)) if len(cc) else None)
    (OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=2), flush=True)
    for r in rows:
        print(r, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
