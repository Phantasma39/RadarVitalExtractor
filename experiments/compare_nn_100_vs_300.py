"""对比 100 文件模型（batch M）与 289 文件模型（30% 重训）在同一批测试文件上的表现。"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import template_nn_100 as t100
import dynamic_center_demod_study as dcd

OUT300 = Path("outputs/template_nn_300")
OUT100 = Path("outputs/template_nn_100")
OUT20 = Path("outputs/template_nn_apply20")


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 1e-12 else np.nan


def main():
    rows = list(csv.DictReader(open(OUT300 / "files_templates.csv", encoding="utf-8-sig")))
    test = [r["stem"] for r in rows if r["split"] == "test"]
    train = [r["stem"] for r in rows if r["split"] == "train"]
    d = np.load(OUT300 / "beats_and_pred.npz", allow_pickle=True)
    X = d["X"].astype(float); Y = d["Y"].astype(float); Pnew = d["P"].astype(float); G = d["G"]
    old = joblib.load(OUT100 / "mlp_model.joblib")
    m = np.isin(G, test)
    Pold = old.predict(X[m])
    tm = np.load(OUT300 / "templates.npz", allow_pickle=True)
    stems = list(tm["stems"]); T = tm["templates"].astype(float)
    idx_tr = [stems.index(s) for s in train if s in stems]
    const = T[idx_tr].mean(axis=0)
    const = const - const.mean(); const = const / np.ptp(const)

    Gt = G[m]
    res = []
    for s in test:
        ii = np.where(Gt == s)[0]
        if len(ii) == 0:
            continue
        x = X[m][ii]; y = Y[m][ii]; pn = Pnew[m][ii]; po = Pold[ii]
        res.append(dict(stem=s, n=len(ii),
                        corr_raw=float(np.median([corr(a, b) for a, b in zip(x, y)])),
                        corr_old=float(np.median([corr(a, b) for a, b in zip(po, y)])),
                        corr_new=float(np.median([corr(a, b) for a, b in zip(pn, y)])),
                        corr_const=float(corr(const, y[0])),
                        r2_new=float(np.median([1 - np.sum((a - b) ** 2) / max(np.sum((b - b.mean()) ** 2), 1e-12) for a, b in zip(pn, y)])),
                        r2_old=float(np.median([1 - np.sum((a - b) ** 2) / max(np.sum((b - b.mean()) ** 2), 1e-12) for a, b in zip(po, y)]))))

    def med(k):
        return float(np.median([r[k] for r in res]))
    summ = dict(n_test_files=len(res), n_test_beats=int(sum(r["n"] for r in res)),
                corr_raw=med("corr_raw"), corr_const=med("corr_const"),
                corr_old=med("corr_old"), corr_new=med("corr_new"),
                r2_old=med("r2_old"), r2_new=med("r2_new"),
                new_better_than_old=int(sum(r["corr_new"] > r["corr_old"] for r in res)),
                old_minus_const=float(np.median([r["corr_old"] - r["corr_const"] for r in res])),
                new_minus_const=float(np.median([r["corr_new"] - r["corr_const"] for r in res])))
    print(json.dumps(summ, ensure_ascii=False, indent=2))

    # ---- 在 apply20 那 20 个新文件上对比（需要重新算每文件模板）----
    try:
        man = json.loads((OUT20 / "manifest.json").read_text(encoding="utf-8"))
        new300 = joblib.load(OUT300 / "mlp_model.joblib")
        r20 = []
        for fn in man["files"]:
            stem = dcd.safe_stem(fn)
            zc = np.load(OUT20 / "cache" / f"{stem}.npz", allow_pickle=True)
            disp = np.asarray(zc["disp"], float)
            xw = t100.bandpass(disp, 0.4, 20.0); xd = t100.bandpass(disp, 0.6, 4.0)
            beats, peaks = t100.get_beats(xw, xd)
            if beats is None or len(beats) < 5:
                continue
            ft = t100.fit_3gauss(beats.mean(axis=0))
            if ft is None:
                continue
            y = ft["tmpl"]
            po = old.predict(beats); pn = new300.predict(beats)
            r20.append(dict(stem=stem, corr_old=float(np.median([corr(a, y) for a in po])),
                            corr_new=float(np.median([corr(a, y) for a in pn]))))
        if r20:
            summ20 = dict(n=len(r20),
                          corr_old=float(np.median([r["corr_old"] for r in r20])),
                          corr_new=float(np.median([r["corr_new"] for r in r20])),
                          new_better=int(sum(r["corr_new"] > r["corr_old"] for r in r20)))
            summ["apply20"] = summ20
            print("apply20:", json.dumps(summ20, ensure_ascii=False))
    except Exception as e:
        print("apply20 compare skipped:", repr(e))

    (OUT300 / "compare_100_vs_300.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT300 / "compare_100_vs_300.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
    print("saved", OUT300 / "compare_100_vs_300.json")


if __name__ == "__main__":
    main()
