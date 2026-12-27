"""双流程批处理核心（GUI 与命令行共用）。

输出结构：每个 .bin 一个独立文件夹（{out_stem}/）：
  {out_stem}/
    summary.csv                     该文件的指标行（其中 CSV/SVG 路径相对本文件夹）
    未拟合/                          流程 1（不拟合模板，对应旧流程 B）：
        {out_stem}_prob_{xx}.csv / .svg（黑色单线，带通位移）
    神经网络拟合/                    流程 2（288 文件重训的 MLP 模板网络）：
        index.csv                   逐搏索引（beat_csv / beat_svg 相对本文件夹）
        逐搏_csv/{out_stem}_beat_001.csv …
        逐搏_svg/{out_stem}_beat_001.svg …（灰=该搏原始宽带，黑=网络拟合）
        整段合成/{out_stem}_nn_prob_{xx}.csv / .svg
            （每搏按实际峰位摆放、重叠处交叉淡化；空窗用舒张期衰减到基线 c 的尾部补；
              图：灰=原始宽带，黑=最终合成波形）
输出根目录另有全局 summary.csv（所有文件汇总；其中路径相对**输出根目录**，
形如 {out_stem}/未拟合/...，可用 globalize_row() 转换）。

重跑同一文件会先清掉对应流程的子目录，避免旧概率文件名 / 旧逐搏文件残留。
"""
from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import joblib

# ---------------- 导入路径（源码运行 / 打包 exe 均可） ----------------
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_HERE), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize, signal

import config as cfg
import circle_template_fit as ctf
import dynamic_center_demod_study as dcd
import mimo_dbf_study as mds
import template_nn_100 as t100
from radar_project.Judge import judge_channel

FS = 250.0
CENTER_CM = 25.0
HALF_WIDTH = 3
DEFAULT_BAND = (0.4, 20.0)
BAND_NO_TEMPLATE = DEFAULT_BAND
BAND_NN = DEFAULT_BAND
BAND_DETECT = (0.6, 4.0)
NX, NW, L = t100.NX, t100.NW, t100.L


def check_band(lo, hi) -> tuple[float, float]:
    """校验带通范围（Hz）：0 < lo < hi < Nyquist。"""
    lo, hi = float(lo), float(hi)
    if not (0.0 < lo < hi < FS / 2.0):
        raise ValueError(f"滤波范围无效：低截止必须 >0、高截止必须 >低截止、且 <{FS / 2.0:g} Hz（当前 {lo:g}–{hi:g} Hz）")
    return lo, hi


def peak_band(band: tuple[float, float]) -> tuple[float, float]:
    """检主波用的频带：默认 0.6–4 Hz，与用户带通求交集；交集太窄时退回用户的带通。"""
    lo, hi = band
    dlo, dhi = max(lo, BAND_DETECT[0]), min(hi, BAND_DETECT[1])
    if dhi - dlo < 0.2:
        return (lo, hi)
    return (dlo, dhi)

_MODEL = None  # worker 内缓存的神经网络


# ---------------- 模型 / 评分 ----------------
def find_nn_model() -> str:
    """定位神经网络模型（打包后在 _MEIPASS/nn_model 或 exe 同目录；源码运行用 models/）。"""
    cands = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.append(Path(meipass) / "nn_model" / "mlp_model.joblib")
    if getattr(sys, "frozen", False):
        cands.append(Path(sys.executable).resolve().parent / "nn_model" / "mlp_model.joblib")
    cands += [
        _ROOT / "models" / "mlp_model.joblib",
        _HERE / "outputs" / "template_nn_300" / "mlp_model.joblib",
        _HERE / "outputs" / "template_nn_100" / "mlp_model.joblib",
    ]
    for c in cands:
        if c.is_file():
            return str(c)
    raise FileNotFoundError("找不到神经网络模型 mlp_model.joblib，候选路径：" + " | ".join(map(str, cands)))


def worker_init(model_path: str | None = None):
    """ProcessPoolExecutor 的 initializer：每个 worker 只加载一次模型。"""
    global _MODEL
    if model_path:
        _MODEL = joblib.load(model_path)
    else:
        _MODEL = None


def score_wave(sig: np.ndarray) -> tuple[float, bool]:
    """用旧项目的 Judge.judge_channel（随机森林概率）给一条位移波形打分。"""
    is_good, prob = judge_channel(np.asarray(sig, float), FS)
    return float(prob), bool(is_good)


# ---------------- 位移提取（流程 B） ----------------
def get_displacement(path: str | Path) -> tuple[np.ndarray, dict]:
    path = Path(path)
    z, chosen_bin, warmup = ctf.load_file_selected(path, CENTER_CM, HALF_WIDTH)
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
    meta = dict(bin=int(chosen_bin), warmup=int(warmup), n=int(n), R0=float(R0),
                resid_pct=float(st["resid"] * 100) if st is not None else float("nan"),
                snr8_db=float(m["snr8_db"]), periodicity=float(m["periodicity"]),
                peak_hz=float(m["peak_hz"]))
    return disp.astype(float), meta


def bandpass(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return t100.bandpass(np.asarray(x, float), lo, hi)


def _fit_diastolic_tau(pred_mean: np.ndarray, fs: float = FS) -> float:
    """从平均后的网络模板尾段拟合舒张期指数衰减常数 tau（秒）。
    模型 y(t) = c0 + a * exp(-t / tau)；拟合失败退回 0.25 s。"""
    L = len(pred_mean)
    i0 = max(int(0.68 * L), 1)
    seg = np.asarray(pred_mean[i0:], float)
    tt = np.arange(len(seg), dtype=float) / fs
    if len(seg) < 12 or not np.isfinite(seg).all():
        return 0.25

    def _model(t, a, tau, c0):
        return c0 + a * np.exp(-t / tau)

    p0 = [max(float(seg[0] - seg[-1]), 1e-3), 0.2, float(seg[-1])]
    try:
        popt, _ = optimize.curve_fit(
            _model, tt, seg, p0=p0,
            bounds=([0.0, 0.03, -1.0], [3.0, 0.8, 0.5]), maxfev=800)
        tau = float(popt[1])
        if np.isfinite(tau) and 0.03 <= tau <= 0.8:
            return tau
    except Exception:  # noqa: BLE001
        pass
    return 0.25


def _assemble_beats(fit_beats: np.ndarray, peaks: np.ndarray, n: int,
                    c_um: float, tau_s: float) -> np.ndarray:
    """把每搏网络拟合波形（201 点）按各自实际峰位摆回整段 25 s：
    - 重叠处（相邻峰距 < 0.804 s）：升余弦交叉淡化，不拉伸波宽/波谷；
    - 窗口接不上的空窗（RR > 0.804 s 或漏检）：从上一搏尾值按
      c + (y_end - c) * exp(-t / tau) 衰减到拟合基线 c，尾部平滑接向下一搏起点；
    - 文件开头补到基线 c（尾 8 点平滑接第一搏起点），结尾同样衰减到 c。"""
    K, L = fit_beats.shape
    out = np.full(n, np.nan, float)
    starts = peaks - NX
    ends = starts + L  # exclusive
    tau_samp = max(float(tau_s) * FS, 1.0)
    H = 8
    for k in range(K):
        s0, s1 = int(starts[k]), int(ends[k])
        seg = fit_beats[k].astype(float)
        if k > 0:
            prev_s1 = int(ends[k - 1])
            ov0, ov1 = max(s0, 0), min(prev_s1, s1, n)
            if ov1 > ov0:
                ov = ov1 - ov0
                t = (np.arange(ov, dtype=float) + 1.0) / (ov + 1.0)
                w = 0.5 * (1.0 - np.cos(np.pi * t))
                out[ov0:ov1] = (1.0 - w) * out[ov0:ov1] + w * seg[ov0 - s0:ov1 - s0]
                out[ov1:s1] = seg[ov1 - s0:s1 - s0]
            else:
                out[s0:s1] = seg
        else:
            out[s0:s1] = seg
    isn = ~np.isfinite(out)
    if isn.any():
        j = 0
        while j < n:
            if not isn[j]:
                j += 1
                continue
            k = j
            while k < n and isn[k]:
                k += 1
            G = k - j
            if j == 0:
                vals = np.full(G, c_um, float)
                if k < n:
                    h = min(H, G)
                    tt = (np.arange(h, dtype=float) + 1.0) / h
                    ww = 0.5 * (1.0 - np.cos(np.pi * tt))
                    vals[G - h:] = (1.0 - ww) * vals[G - h:] + ww * out[k]
                out[j:k] = vals
            elif k >= n:
                y_prev = out[j - 1]
                jj = np.arange(1, G + 1, dtype=float)
                out[j:k] = c_um + (y_prev - c_um) * np.exp(-jj / tau_samp)
            else:
                y_prev, y_next = out[j - 1], out[k]
                jj = np.arange(1, G + 1, dtype=float)
                vals = c_um + (y_prev - c_um) * np.exp(-jj / tau_samp)
                h = min(H, G)
                tt = (np.arange(h, dtype=float) + 1.0) / h
                ww = 0.5 * (1.0 - np.cos(np.pi * tt))
                vals[G - h:] = (1.0 - ww) * vals[G - h:] + ww * y_next
                out[j:k] = vals
            j = k
    return out


# ---------------- 神经网络整段拟合 ----------------
def apply_nn(disp: np.ndarray, band: tuple[float, float] = DEFAULT_BAND) -> dict:
    """返回整段 25 s 的原始宽带波形、网络最终波形与逐搏统计。band 为网络输入带通范围。"""
    if _MODEL is None:
        raise RuntimeError("神经网络模型未加载")
    lo, hi = check_band(*band)
    xw = bandpass(disp, lo, hi)
    xd = bandpass(disp, *peak_band((lo, hi)))
    beats, peaks = t100.get_beats(xw, xd)
    if beats is None or len(beats) == 0:
        raise ValueError("未检出搏动峰，无法做神经网络拟合")
    pred = _MODEL.predict(beats)
    pred = pred - pred.mean(axis=1, keepdims=True)
    pred = pred / np.maximum(np.ptp(pred, axis=1, keepdims=True), 1e-9)
    n = len(xw)
    amps = np.array([float(np.ptp(xw[int(p) - NX:int(p) + NW + 1])) for p in peaks], float)
    fit_beats = pred * amps[:, None]
    baseline_c = float(np.median(fit_beats[:, -15:]))
    tau_s = _fit_diastolic_tau(pred.mean(axis=0))
    final = _assemble_beats(fit_beats, peaks, n, baseline_c, tau_s)
    rr = np.diff(peaks) / FS
    mb = beats.mean(axis=0); mb = mb - mb.mean()
    bc = [float(np.corrcoef(b - b.mean(), mb)[0, 1]) for b in beats]
    cc = []
    for p in peaks:
        a = xw[p - NX:p + NW + 1]; a = a - a.mean()
        b = final[p - NX:p + NW + 1]; b = b - b.mean()
        den = float(np.sqrt((a @ a) * (b @ b)))
        if den > 1e-12:
            cc.append(float(a @ b / den))
    return dict(raw_wide=xw, final=final,
                beat_peaks=np.asarray(peaks, int),
                beat_amps=amps.copy(),
                fit_beats=fit_beats,
                baseline_c_um=baseline_c,
                tau_s=tau_s,
                n_beats=int(len(peaks)),
                rr_med_s=float(np.median(rr)) if len(rr) else float("nan"),
                rr_cv=float(np.std(rr) / max(np.mean(rr), 1e-9)) if len(rr) > 2 else float("nan"),
                beat_corr_med=float(np.median(bc)) if bc else float("nan"),
                corr_raw_final_med=float(np.median(cc)) if cc else float("nan"),
                final_to_raw_std=float(np.std(final) / max(np.std(xw), 1e-9)))


# ---------------- 输出：CSV / SVG ----------------
def save_waveform_csv(path: Path, t: np.ndarray, y: np.ndarray):
    arr = np.column_stack([t, y])
    np.savetxt(path, arr, delimiter=",", header="time(s),displacement(um)",
               comments="", fmt=["%.4f", "%.5f"])


def _csv_data_start(path: Path) -> int | None:
    """返回第一条“两列都是数字”的行号（跳过表头）；找不到返回 None。"""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        for i, line in enumerate(fh):
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            try:
                float(parts[0]); float(parts[1])
                return i
            except ValueError:
                continue
    return None


def load_waveform_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取两列波形 CSV（time, displacement），允许带表头。"""
    path = Path(path)
    skip = _csv_data_start(path)
    if skip is None:
        raise ValueError("不是两列数值波形 CSV（需要 time,displacement）")
    arr = np.loadtxt(path, delimiter=",", skiprows=skip, usecols=(0, 1))
    if arr.ndim == 1:
        arr = arr[None, :]
    if len(arr) < 8:
        raise ValueError(f"CSV 太短（{len(arr)} 行）")
    return arr[:, 0].astype(float), arr[:, 1].astype(float)


def filter_waveform_csv(src: Path, dst: Path, lo: float, hi: float) -> int:
    """对一条 CSV 做带通滤波并写出（同格式 time(s),displacement(um)）。返回采样点数。"""
    lo, hi = check_band(lo, hi)
    t, y = load_waveform_csv(Path(src))
    yf = bandpass(y, lo, hi)
    save_waveform_csv(Path(dst), t, yf)
    return int(len(yf))


def save_waveform_svg(path: Path, t: np.ndarray, y: np.ndarray, raw: np.ndarray | None = None,
                      label_processed: str = "Fitted", figsize: tuple[float, float] = (14.0, 3.4)):
    """黑白 SVG：raw 为灰色细线（可无），处理后为黑色实线；论文可用。"""
    plt.rcParams["svg.fonttype"] = "path"
    fig, ax = plt.subplots(figsize=figsize)
    if raw is not None:
        ax.plot(t, raw - np.mean(raw), color="0.55", lw=0.6, label="Raw")
    ax.plot(t, y - np.mean(y), color="black", lw=0.9,
            label=(label_processed if raw is not None else None))
    ax.set_xlim(float(t[0]), float(t[-1]))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Displacement (µm)")
    ax.tick_params(direction="out", width=0.8)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
    ax.grid(True, color="0.88", lw=0.4)
    if raw is not None:
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


SUMMARY_FIELDS = [
    "file", "stem", "status", "error", "bin", "n_samples",
    "snr8_db", "periodicity",
    "prob_no_template", "pct_no_template", "good_no_template", "csv_no_template", "svg_no_template",
    "prob_nn", "pct_nn", "good_nn", "csv_nn", "svg_nn",
    "n_beats", "rr_med_s", "rr_cv", "beat_corr_med", "corr_raw_final_med",
    "final_to_raw_std", "nn_quality", "nn_baseline_um", "nn_tau_s",
    "source_dir", "beats_exported", "beat_svgs_exported",
]

BEAT_INDEX_FIELDS = ["file", "stem", "beat_no", "peak_time_s", "amp_um", "beat_csv", "beat_svg", "source_dir"]

# summary 行里需要从「文件 folder 相对路径」转成「输出根目录相对路径」的列
SUMMARY_PATH_FIELDS = ("csv_no_template", "svg_no_template", "csv_nn", "svg_nn")


def globalize_row(row: dict) -> dict:
    """把 process_file 返回的行转成全局 summary 用：路径列加 {stem}/ 前缀。

    - 每文件 folder 的 summary.csv：csv_no_template = "未拟合/xxx.csv"（相对该 folder）
    - 输出根目录的 summary.csv：  csv_no_template = "{stem}/未拟合/xxx.csv"（相对输出根目录）
    """
    g = dict(row)
    stem = str(g.get("stem") or "")
    if stem:
        for k in SUMMARY_PATH_FIELDS:
            v = g.get(k)
            if v:
                g[k] = f"{stem}/{v}"
    return g


def _clean_output_dir(p: Path):
    """清掉流程子目录里的旧输出并重建，保证重跑结果确定（旧概率文件名/旧逐搏不残留）。"""
    p = Path(p)
    if p.exists():
        # 从深处往浅处删文件/空目录；单个文件删不掉不影响其余结果
        for child in sorted(p.rglob("*"), key=lambda x: len(x.parts), reverse=True):
            try:
                if child.is_dir():
                    child.rmdir()
                else:
                    child.unlink()
            except OSError:
                pass
    p.mkdir(parents=True, exist_ok=True)


def write_summary(out_dir: Path, rows: list[dict]):
    """把若干 summary 行写成 out_dir/summary.csv（原子替换）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_summary.tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SUMMARY_FIELDS})
    os.replace(tmp, out_dir / "summary.csv")


def write_beats_index(out_dir: Path, rows: list[dict]):
    """把逐搏索引用心写到 out_dir/index.csv（原子替换）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_index.tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=BEAT_INDEX_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in BEAT_INDEX_FIELDS})
    os.replace(tmp, out_dir / "index.csv")


def process_file(job: dict) -> dict:
    """ProcessPool 任务：处理单个 .bin，返回 summary 行。"""
    t0 = time.time()
    path = Path(job["path"]); out_dir = Path(job["out_dir"])
    do1 = bool(job.get("do1", True)); do2 = bool(job.get("do2", True))
    band = check_band(*job.get("band", DEFAULT_BAND))
    stem = str(job.get("out_stem") or path.stem)
    base_dir = out_dir / stem
    base_dir.mkdir(parents=True, exist_ok=True)
    d_nofit = base_dir / "未拟合"
    d_nn = base_dir / "神经网络拟合"
    d_bcsv = d_nn / "逐搏_csv"
    d_bsvg = d_nn / "逐搏_svg"
    d_comb = d_nn / "整段合成"
    row = {k: "" for k in SUMMARY_FIELDS}
    row.update(file=path.name, stem=stem, status="ok", source_dir=str(path.parent))
    try:
        disp, meta = get_displacement(path)
        t = np.arange(len(disp)) / FS
        row.update(bin=meta["bin"], n_samples=meta["n"],
                   snr8_db=round(meta["snr8_db"], 3),
                   periodicity=round(meta["periodicity"], 4))
        if do1:
            xw = bandpass(disp, *band)
            prob, good = score_wave(xw)
            pct = int(prob * 100)
            base = f"{stem}_prob_{pct:02d}"
            _clean_output_dir(d_nofit)
            csv_p = d_nofit / f"{base}.csv"
            svg_p = d_nofit / f"{base}.svg"
            save_waveform_csv(csv_p, t, xw)
            save_waveform_svg(svg_p, t, xw, raw=None)
            row.update(prob_no_template=round(prob, 4), pct_no_template=pct,
                       good_no_template=("1" if good else "0"),
                       csv_no_template=f"未拟合/{csv_p.name}", svg_no_template=f"未拟合/{svg_p.name}")
        if do2:
            res = apply_nn(disp, band=band)
            final = res["final"]
            prob, good = score_wave(final)
            pct = int(prob * 100)
            _clean_output_dir(d_nn)
            d_comb.mkdir(parents=True, exist_ok=True)
            base = f"{stem}_nn_prob_{pct:02d}"
            csv_p = d_comb / f"{base}.csv"
            svg_p = d_comb / f"{base}.svg"
            save_waveform_csv(csv_p, t, final)
            save_waveform_svg(svg_p, t, final, raw=res["raw_wide"], label_processed="Fitted")
            # 逐搏输出：网络对每个搏动单独拟合的 201 点波形（未按 RR 伸缩），按时间顺序编号
            d_bcsv.mkdir(parents=True, exist_ok=True)
            d_bsvg.mkdir(parents=True, exist_ok=True)
            t_beat = (np.arange(L) - NX) / FS
            beat_rows = []
            for k in range(res["n_beats"]):
                bfile = f"{stem}_beat_{k + 1:03d}.csv"
                bsvg = f"{stem}_beat_{k + 1:03d}.svg"
                save_waveform_csv(d_bcsv / bfile, t_beat, res["fit_beats"][k])
                p_k = int(res["beat_peaks"][k])
                raw_k = res["raw_wide"][p_k - NX:p_k + NW + 1]
                save_waveform_svg(d_bsvg / bsvg, t_beat, res["fit_beats"][k], raw=raw_k,
                                  label_processed="Fitted", figsize=(6.0, 3.0))
                beat_rows.append(dict(file=path.name, stem=stem, beat_no=k + 1,
                                      peak_time_s=round(float(res["beat_peaks"][k]) / FS, 4),
                                      amp_um=round(float(res["beat_amps"][k]), 3),
                                      beat_csv=f"逐搏_csv/{bfile}", beat_svg=f"逐搏_svg/{bsvg}",
                                      source_dir=str(path.parent)))
            write_beats_index(d_nn, beat_rows)
            row["beats_exported"] = len(beat_rows)
            row["beat_svgs_exported"] = len(beat_rows)
            quality = "OK" if (meta["snr8_db"] >= 15 and
                               (np.isnan(res["beat_corr_med"]) or res["beat_corr_med"] >= 0.5)) else "LOW"
            row.update(prob_nn=round(prob, 4), pct_nn=pct,
                       good_nn=("1" if good else "0"),
                       csv_nn=f"神经网络拟合/整段合成/{csv_p.name}",
                       svg_nn=f"神经网络拟合/整段合成/{svg_p.name}",
                       nn_baseline_um=round(res["baseline_c_um"], 3),
                       nn_tau_s=round(res["tau_s"], 4),
                       n_beats=res["n_beats"], rr_med_s=round(res["rr_med_s"], 4),
                       rr_cv=round(res["rr_cv"], 4) if np.isfinite(res["rr_cv"]) else "",
                       beat_corr_med=round(res["beat_corr_med"], 4),
                       corr_raw_final_med=round(res["corr_raw_final_med"], 4),
                       final_to_raw_std=round(res["final_to_raw_std"], 4),
                       nn_quality=quality)
        row["_sec"] = round(time.time() - t0, 1)
        write_summary(base_dir, [row])
        return row
    except Exception as e:  # noqa: BLE001
        row["status"] = "error"
        row["error"] = f"{type(e).__name__}: {e}"
        row["_sec"] = round(time.time() - t0, 1)
        try:
            write_summary(base_dir, [row])
        except Exception:
            pass
        return row


# ---------------- 自检（打包后验证依赖/模型可用） ----------------
def selftest() -> int:
    print("selftest: import ok (frozen=%s)" % bool(getattr(sys, "frozen", False)))
    model_path = find_nn_model()
    print("model:", model_path)
    worker_init(model_path)
    # 合成的 1 Hz 脉搏波（3 高斯）
    t = np.arange(int(25 * FS)) / FS
    y = np.zeros_like(t)
    for k in range(25):
        tc = 0.35 + k * 1.0
        for H, N, W in ((1.0, 0.0, 0.12), (0.35, 0.2, 0.12), (0.25, 0.35, 0.1)):
            y += H * np.exp(-2.0 * (t - tc - N) ** 2 / W ** 2)
    disp = 100.0 * y + 5.0 * np.random.default_rng(0).standard_normal(len(t))
    res = apply_nn(disp, band=DEFAULT_BAND)
    print("nn: beats=%d final_len=%d finite=%s" % (res["n_beats"], len(res["final"]),
                                                   bool(np.isfinite(res["final"]).all())))
    # 自定义带通 + CSV 滤波自检
    res2 = apply_nn(disp, band=(0.5, 15.0))
    tmp_csv = Path.cwd() / "_selftest_in.csv"
    tmp_csv_out = Path.cwd() / "_selftest_out.csv"
    save_waveform_csv(tmp_csv, t, disp)
    nf = filter_waveform_csv(tmp_csv, tmp_csv_out, 0.5, 15.0)
    tt, yy = load_waveform_csv(tmp_csv_out)
    assert nf == len(t) and len(tt) == len(t) and np.isfinite(yy).all()
    print("csv filter: %d rows ok" % nf)
    prob, good = score_wave(res["final"])
    print("judge: prob=%.4f good=%s" % (prob, good))
    tmp = Path.cwd() / "_selftest_wave.svg"
    save_waveform_svg(tmp, t, res["final"], raw=res["raw_wide"])
    lines = [f"frozen={bool(getattr(sys, 'frozen', False))}", f"model={model_path}",
             f"nn_beats={res['n_beats']} final_len={len(res['final'])} finite={bool(np.isfinite(res['final']).all())}",
             f"judge_prob={prob:.4f} judge_good={good}", f"svg_bytes={tmp.stat().st_size}",
             "SELFTEST OK"]
    print("svg:", tmp, tmp.stat().st_size, "bytes")
    for p in (tmp_csv, tmp_csv_out):
        try:
            p.unlink()
        except Exception:
            pass
    print("SELFTEST OK")
    try:
        (Path.cwd() / "_selftest_result.txt").write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        raise SystemExit(selftest())
    print(__doc__)
