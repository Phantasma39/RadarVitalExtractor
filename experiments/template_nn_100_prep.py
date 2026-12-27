"""批次 M 步骤 1：随机抽 100 个文件，提取静态圆心位移（µm）并缓存。

流程与批次 H/F 一致：
  load_file_selected(25 cm ± 3 bin, 选 SNR8 最大的 bin) → IIQQ 解调出 12 通道复序列 z
  → 0.7–2.5 Hz 复带通 → 12 通道协方差最大特征向量 w → y = z·conj(w)
  → 静态圆拟合（Kasa/Pratt+Huber 双初值）→ 圆心固定 c0 → 相位解缠得位移 disp (µm)
只做这一个静态基线（不用动态圆心，也不用带通 0.6-4）。

输出：outputs/template_nn_100/cache/<stem>.npz（每个文件一个，含 disp）
      outputs/template_nn_100/manifest.json（seed、文件清单、参数）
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

import glob
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg
import circle_template_fit as ctf
import dynamic_center_demod_study as dcd
import mimo_dbf_study as mds

OUT = Path("outputs/template_nn_100")
CACHE = OUT / "cache"


def process_one(job):
    path, cache_dir, center_cm, half_width = job
    from pathlib import Path as _P
    path = _P(path)
    stem = dcd.safe_stem(path.name)
    out_f = _P(cache_dir) / f"{stem}.npz"
    if out_f.exists():
        try:
            z = np.load(out_f, allow_pickle=True)
            if "disp" in z and z["disp"].size > 1000:
                return dict(stem=stem, status="cached", bin=int(z["bin"]), snr8=float(z["snr8"]),
                            std=float(np.std(z["disp"])))
        except Exception:
            pass

    t0 = time.time()
    try:
        z, chosen_bin, warmup = ctf.load_file_selected(path, center_cm, half_width)
        z = z.astype(np.complex128)
        n, n_ch = z.shape
        for ch in range(n_ch):
            good = np.isfinite(z[:, ch])
            if not good.all():
                idx = np.arange(n)
                z[:, ch] = (np.interp(idx, idx[good], z[good, ch].real)
                            + 1j * np.interp(idx, idx[good], z[good, ch].imag))
        mu = np.mean(z, axis=0)
        dZ = z - mu
        dP = mds.cbandpass(dZ, 0.7, 2.5)
        _, VP = mds.cov_eig(dP)
        w = VP[:, 0]
        y = z @ np.conj(w)
        st = dcd.fit_circle_dual(y)
        c0 = st["c"] if st is not None else complex(np.mean(y))
        R0 = float(st["R"]) if st is not None else 0.0
        disp = dcd.disp_from_center(y, np.full(n, c0, dtype=complex))
        m = dcd.metrics(disp)
        np.savez_compressed(out_f, disp=disp.astype(np.float32), bin=int(chosen_bin),
                            warmup=int(warmup), R0=float(R0),
                            resid_pct=float(st["resid"] * 100) if st is not None else float("nan"),
                            snr8=float(m["snr8_db"]), periodicity=float(m["periodicity"]),
                            peak_hz=float(m["peak_hz"]))
        return dict(stem=stem, status="ok", bin=int(chosen_bin), snr8=float(m["snr8_db"]),
                    std=float(np.std(disp)), sec=round(time.time() - t0, 1))
    except Exception as e:
        return dict(stem=stem, status="error", err=repr(e), sec=round(time.time() - t0, 1))


def main():
    import random
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed if args.seed is not None else int(time.time())
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    man = dict(seed=seed, n=len(chosen), center_cm=args.center_cm, half_width=args.half_width,
               files=[p.name for p in chosen], params="static circle, PCA12 0.7-2.5Hz, 25cm±3bin")
    (out_dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"seed={seed} n={len(chosen)} workers={args.workers}", flush=True)

    jobs = [(str(p), str(cache_dir), args.center_cm, args.half_width) for p in chosen]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            results.append(r)
            print(f"[{i}/{len(jobs)}] {r}", flush=True)
    ok = [r for r in results if r.get("status") in ("ok", "cached")]
    print(f"done ok={len(ok)}/{len(results)} in {time.time()-t0:.0f}s", flush=True)
    (out_dir / "prep_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
