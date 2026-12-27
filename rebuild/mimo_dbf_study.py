"""MIMO / DBF 最小实验：12 个 TDM-MIMO 虚拟通道能不能相干合并，让脉搏位移信号更干净？

背景：
  IWR1843BOOST 3TX × 4RX = 12 虚拟通道（TI SDK 默认天线几何，单位为 λ/2）：
      TX: (az,el) = TX0 (0,1), TX1 (2,0), TX2 (4,1)
      RX: RX0 (0,0), RX1 (1,0), RX2 (2,0), RX3 (3,0)
  虚拟阵元 (tx,rx)：az = tx_az + rx_az，el = tx_el + rx_el。
  其中 TX0/TX2 两行 el=1，拼成 az=0..7 的 8 元均匀线阵（λ/2 间距），
  用于方位角扫描与几何导向 DBF；TX1 的 4 个阵元 el=0。

实验步骤（每个随机文件）：
  1) 复用旧选门：25 cm ± 3 bin、候选窗内去底噪 SNR8 最大选 1 个 range-bin，
     取每帧每 TX 8 chirp 复数平均 → 12 通道慢时间复序列 Z[F, 12]。
  2) 空间诊断：
       μ = mean(Z) 静态向量；dZ = Z − μ 动态向量；
       dZ_pulse = 0.7–2.5 Hz 复带通（脉搏带）；dZ_noise = 30–100 Hz 复带通（噪底带）；
       R_pulse = E[dZ_pulse dZ_pulse^H]，看特征值占比（是否近似秩 1 / 单方向）。
       由静态相位沿 8 元阵的线性斜率估计静态方向 θ_static；
       由 pulse/noise 角度谱 argmax 得 θ_pulse。
  3) 合成方法（都变成一条慢时间复序列 y[n]，再用同一套“整段圆拟合去直流 + 相位解缠”
     转位移 µm，用同一套 SNR8/periodicity 指标评估）：
       single_best : 12 通道里全段 SNR8 最大的那一条（oracle 上界）
       single_med  : 12 条单通道 SNR8 的中位（参考）
       mean12      : 12 通道复数等权平均
       mean8       : 8 元方位阵复数等权平均（不校准相位，纯基线）
       pca12       : R_pulse 最大特征向量加权（数据驱动相干合并，不需几何）
       pca8        : 8 元方位阵上的 R_pulse 最大特征向量
       geom8       : 几何导向矢量 a(θ_pulse) 加权（DBF，需要天线几何）
  4) 输出：逐文件 CSV、汇总图、特征值谱、角度谱、12 通道相干矩阵、位移/PSD 对比图。

用法：
  .venv/Scripts/python.exe rebuild/mimo_dbf_study.py --n 20      # 缺省种子=当前时间
  .venv/Scripts/python.exe rebuild/mimo_dbf_study.py --n 3 --seed 123
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import config as cfg
import circle_fit_study as cfs
import circle_template_fit as ctf
import floor_subtract_study as fss

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

METHODS = ["mean12", "mean8", "pca12", "pca8", "geom8"]
NICE = {
    "single_best": "最佳单通道(oracle)", "single_med": "单通道中位",
    "mean12": "12通道等权平均", "mean8": "8元阵等权平均",
    "pca12": "PCA 12通道", "pca8": "PCA 8元阵", "geom8": "几何DBF 8元阵",
}
COLORS = {
    "single_best": "#8c8c8c", "single_med": "#bdbdbd", "mean12": "#ff7f0e",
    "mean8": "#bcbd22", "pca12": "#1f77b4", "pca8": "#17becf", "geom8": "#d62728",
}
TAG = {"pulse": (0.7, 2.5), "noise": (30.0, 100.0)}

# 天线几何（TI SDK antenna_geometry.c 默认；单位 λ/2，(az, el)）
TX_POS_HALF = {0: (0.0, 1.0), 1: (2.0, 0.0), 2: (4.0, 1.0)}
RX_POS_HALF = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (2.0, 0.0), 3: (3.0, 0.0)}
# 8 元方位阵：TX0+RX0..3 → az 0..3，TX2+RX0..3 → az 4..7（el 均为 1）
ULA_CH = [0, 1, 2, 3, 8, 9, 10, 11]
ULA_POS = np.arange(8, dtype=float)
ANG_GRID = np.arange(-60.0, 60.01, 1.0)


def safe_stem(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z_\-]+", "_", Path(name).stem)


def cbandpass(x: np.ndarray, lo: float, hi: float, fs: float = cfg.FRAME_RATE, order: int = 4,
              axis: int = 0):
    sos = signal.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos")
    return (signal.sosfiltfilt(sos, x.real, axis=axis)
            + 1j * signal.sosfiltfilt(sos, x.imag, axis=axis))


def steering(theta_deg: np.ndarray, pos_half=ULA_POS):
    """ULA 导向矢量：a_k(θ)=exp(j π k sinθ)，k 以 λ/2 为单位。返回 [len(theta), M]。"""
    th = np.deg2rad(np.asarray(theta_deg, dtype=float))
    return np.exp(1j * np.pi * np.outer(np.sin(th), np.asarray(pos_half, dtype=float)))


def cov_eig(Z: np.ndarray):
    """Z:[N,M] 复慢时间；返回降序特征值 (实) 与特征向量 (列)。"""
    M = Z - Z.mean(axis=0, keepdims=True)
    R = (M.T @ M.conj()) / max(len(M), 1)
    w, V = np.linalg.eigh(R)
    idx = np.argsort(w)[::-1]
    return np.maximum(w[idx].real, 0.0), V[:, idx]


def spectrum_ratio(Rp: np.ndarray, Rn: np.ndarray, pos_half=ULA_POS):
    A = steering(ANG_GRID, pos_half)                       # [G, M]
    num = np.einsum("gm,mn,gn->g", A.conj(), Rp, A).real
    den = np.einsum("gm,mn,gn->g", A.conj(), Rn, A).real
    return num, den, num / np.maximum(den, 1e-18)


def static_phase_diag(mu8: np.ndarray):
    """静态相位沿 8 元阵的线性度：返回 (斜率 rad/阵元, 线性残差 std rad, θ_lin deg)。"""
    ph = np.unwrap(np.angle(mu8))
    k = ULA_POS
    A = np.column_stack([k, np.ones_like(k)])
    coef, *_ = np.linalg.lstsq(A, ph, rcond=None)
    resid = ph - A @ coef
    slope = float(coef[0])
    sin_th = np.clip(slope / np.pi, -1.0, 1.0)
    return slope, float(np.std(resid)), float(np.rad2deg(np.arcsin(sin_th)))


def dc_center(y: np.ndarray):
    """整段全部点几何圆拟合中心（与旧模板圆同一套拟合）；失败则退化为均值。"""
    pts = y[np.isfinite(y)]
    try:
        tf = ctf.fit_template(pts)
        if tf is not None and np.isfinite(tf["c"]) and np.isfinite(tf["R"]) and tf["R"] > 0:
            return complex(tf["c"]), float(tf["R"]), float(tf["resid"])
    except Exception:
        pass
    return complex(np.mean(pts)), 0.0, np.nan


def demod_metrics(y: np.ndarray):
    """y: 复慢时间 → 去整段圆心 → 相位位移 µm → 指标（全段 + 后半段）。"""
    c, R, resid = dc_center(y)
    disp = cfs.phase_to_um(y - c)
    m = fss.channel_metrics(disp)
    n = len(disp)
    m2 = fss.channel_metrics(cfs.phase_to_um(y[n // 2:] - c))
    out = {
        "snr8_db": float(m.get("snr8_db", np.nan)),
        "periodicity": float(m.get("periodicity", np.nan)),
        "snr_peak_db": float(m.get("snr_peak_db", np.nan)),
        "peak_hz": float(m.get("peak_hz", np.nan)),
        "excess_rms8_um": float(m.get("excess_rms8_um", np.nan)),
        "std_um": float(np.nanstd(disp)),
        "dc_center_real": float(c.real), "dc_center_imag": float(c.imag),
        "dc_R": float(R), "dc_resid_pct": float(resid * 100.0) if np.isfinite(resid) else np.nan,
        "snr8_h2_db": float(m2.get("snr8_db", np.nan)),
        "periodicity_h2": float(m2.get("periodicity", np.nan)),
    }
    return disp, out


def process_file(path: Path, args, out_dir: Path, rng: np.random.Generator):
    t0 = time.time()
    z, chosen_bin, warmup = ctf.load_file_selected(path, args.center_cm, args.half_width)
    z = z.astype(np.complex128)
    n, n_ch = z.shape
    # 修复非有限值（按通道插值）
    for ch in range(n_ch):
        ok = np.isfinite(z[:, ch])
        if not ok.all():
            idx = np.arange(n)
            z[:, ch] = np.interp(idx, idx[ok], z[ok, ch].real) + 1j * np.interp(idx, idx[ok], z[ok, ch].imag)

    mu = np.mean(z, axis=0)
    dZ = z - mu
    dP = cbandpass(dZ, *TAG["pulse"])
    dN = cbandpass(dZ, *TAG["noise"])

    wP, VP = cov_eig(dP)
    wN, _ = cov_eig(dN)
    share1_pulse = float(wP[0] / max(wP.sum(), 1e-18))
    share12_pulse = float(wP[:2].sum() / max(wP.sum(), 1e-18))
    share1_noise = float(wN[0] / max(wN.sum(), 1e-18))
    # 静态向量 / 8 元阵
    mu8 = mu[ULA_CH]
    slope_s, resid_s, theta_static_lin = static_phase_diag(mu8)
    # 角度谱（8 元阵）
    Rp8 = (dP[:, ULA_CH].T @ dP[:, ULA_CH].conj()) / n
    Rn8 = (dN[:, ULA_CH].T @ dN[:, ULA_CH].conj()) / n
    num8, den8, ratio8 = spectrum_ratio(Rp8, Rn8)
    k_best = int(np.argmax(ratio8))
    theta_pulse = float(ANG_GRID[k_best])
    # 静态波束方向（波束形成器输出 |a^H μ|²）
    A = steering(ANG_GRID)
    stat_pat = np.abs(A.conj() @ mu8) ** 2
    theta_static = float(ANG_GRID[int(np.argmax(stat_pat))])
    # 跨通道位移相干（12 通道各自去圆心）
    ch_disp = np.empty((n, n_ch))
    ch_rows = []
    for ch in range(n_ch):
        disp, mm = demod_metrics(z[:, ch])
        ch_disp[:, ch] = disp
        row = {"file": path.name, "ch": ch, "tx": ch // cfg.NUM_RX, "rx": ch % cfg.NUM_RX,
               "bin": chosen_bin, **mm}
        row["rel_phase_static_rad"] = float(np.angle(mu[ch] / mu[0]))
        row["abs_mu"] = float(abs(mu[ch]))
        ch_rows.append(row)
    # 位移相关系数矩阵（去掉 NaN）
    D = ch_disp - np.nanmean(ch_disp, axis=0, keepdims=True)
    D = np.nan_to_num(D, nan=0.0)
    sd = np.std(D, axis=0)
    Cm = (D.T @ D) / (np.outer(sd, sd) * n + 1e-18)
    off = Cm[np.triu_indices(n_ch, 1)]
    coh_mean_abs = float(np.nanmean(np.abs(off)))
    coh_max_abs = float(np.nanmax(np.abs(off)))
    # 8 元阵内部相干
    Cm8 = Cm[np.ix_(ULA_CH, ULA_CH)]
    off8 = Cm8[np.triu_indices(8, 1)]
    coh8_mean_abs = float(np.nanmean(np.abs(off8)))

    # ---------- 合成方法 ----------
    results = {}
    y_dict = {}

    # 单通道 oracle / 中位
    single_snr = np.array([r["snr8_db"] for r in ch_rows], dtype=float)
    bi = int(np.nanargmax(single_snr))
    best = ch_rows[bi]
    results["single_best"] = {k: best[k] for k in [
        "snr8_db", "periodicity", "snr_peak_db", "peak_hz", "excess_rms8_um", "std_um",
        "snr8_h2_db", "periodicity_h2"]}
    results["single_best"]["ch"] = bi
    med = {k: float(np.nanmedian([r[k] for r in ch_rows])) for k in [
        "snr8_db", "periodicity", "snr_peak_db", "peak_hz", "excess_rms8_um", "std_um",
        "snr8_h2_db", "periodicity_h2"]}
    results["single_med"] = med

    def add(method: str, y: np.ndarray):
        y_dict[method] = y
        disp, mm = demod_metrics(y)
        results[method] = mm
        y_dict[method + "_disp"] = disp

    add("mean12", np.mean(z, axis=1))
    add("mean8", np.mean(z[:, ULA_CH], axis=1))
    # PCA 12
    w12 = VP[:, 0]
    add("pca12", z @ np.conj(w12))
    # PCA 8
    wP8, VP8 = cov_eig(dP[:, ULA_CH])
    w8p = VP8[:, 0]
    add("pca8", z[:, ULA_CH] @ np.conj(w8p))
    # 几何 DBF：w = a(θ*)/||a||
    a_star = steering(np.array([theta_pulse]))[0]
    wg = a_star / np.linalg.norm(a_star)
    add("geom8", z[:, ULA_CH] @ np.conj(wg))

    # 与 PCA 权重的一致性：pca8 与 geom8 的 |<w_pca, w_geom>|
    align_pca_geom = float(abs(np.vdot(w8p, wg)))
    # 静态向量方向（8元阵，去均值后归一化）与 geom 权重夹角
    mu8n = mu8 - np.mean(mu8)
    align_static_geom = float(abs(np.vdot(mu8n / (np.linalg.norm(mu8n) + 1e-18), wg)))

    info = {
        "file": path.name, "stem": safe_stem(path.name), "bin": chosen_bin,
        "chosen_bin_cm": round(chosen_bin * cfg.RANGE_STEP_M * 100.0, 1),
        "frames": int(n),
        "share1_pulse": share1_pulse, "share2_pulse": share12_pulse,
        "share1_noise": share1_noise,
        "theta_static_deg": theta_static, "theta_static_lin_deg": theta_static_lin,
        "theta_pulse_deg": theta_pulse,
        "static_phase_slope_rad": slope_s, "static_phase_lin_resid_rad": resid_s,
        "coh12_mean_abs": coh_mean_abs, "coh12_max_abs": coh_max_abs,
        "coh8_mean_abs": coh8_mean_abs,
        "align_pca_geom": align_pca_geom,
        "align_static_geom": align_static_geom,
        "single_best_ch": bi,
        "eigvals_pulse": [float(v) for v in wP],
        "eigvals_noise": [float(v) for v in wN],
        "elapsed_s": round(time.time() - t0, 2),
    }
    for m in METHODS:
        results[m]["gain_vs_best_db"] = results[m]["snr8_db"] - results["single_best"]["snr8_db"]
        results[m]["gain_vs_med_db"] = results[m]["snr8_db"] - results["single_med"]["snr8_db"]

    # ---------- 单文件图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)
    ax = axes[0, 0]
    idx = np.arange(12)
    ax.bar(idx, wP / max(wP.sum(), 1e-18), color="#1f77b4", alpha=0.85)
    ax.set_title(f"R_pulse 特征值占比（首特征 {share1_pulse*100:.1f}%）", fontsize=10)
    ax.set_xlabel("特征序号"); ax.set_ylabel("λ_i / Σλ"); ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.plot(ANG_GRID, stat_pat / max(stat_pat.max(), 1e-18), color="#7f7f7f", lw=1.2, label="静态波束")
    ax.plot(ANG_GRID, ratio8 / max(ratio8.max(), 1e-18), color="#d62728", lw=1.6, label="pulse/noise")
    ax.axvline(theta_static, color="#7f7f7f", ls="--", lw=1)
    ax.axvline(theta_pulse, color="#d62728", ls="--", lw=1)
    ax.set_title(f"角度谱（8元方位阵）：θ_static={theta_static:.0f}°  θ_pulse={theta_pulse:.0f}°", fontsize=10)
    ax.set_xlabel("角度 (°)（符号约定见文）"); ax.set_ylabel("归一化"); ax.legend(fontsize=8); ax.grid(alpha=0.25)

    ax = axes[1, 0]
    sl = slice(0, min(n, int(8 * cfg.FRAME_RATE)))
    tt = np.arange(n)[sl] / cfg.FRAME_RATE
    for m in ["single_best", "mean12", "pca12", "geom8"]:
        disp = ch_disp[:, bi] if m == "single_best" else y_dict.get(m + "_disp")
        d = disp[sl] - np.nanmean(disp[sl])
        ax.plot(tt, d, lw=0.8 if m == "single_best" else 1.1, alpha=0.85, label=NICE[m],
                color=COLORS[m])
    ax.set_title("位移波形（前 8 s，各自去均值）", fontsize=10)
    ax.set_xlabel("时间 (s)"); ax.set_ylabel("位移 (µm)"); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.25)

    ax = axes[1, 1]
    for m in ["single_best", "mean12", "pca12", "geom8"]:
        disp = ch_disp[:, bi] if m == "single_best" else y_dict.get(m + "_disp")
        f, P = signal.welch(np.nan_to_num(disp - np.nanmean(disp)), fs=cfg.FRAME_RATE, nperseg=2048)
        k = (f >= 0.3) & (f <= 5.0)
        ax.plot(f[k], 10 * np.log10(np.maximum(P[k], 1e-12)), lw=1.1, alpha=0.9,
                label=f"{NICE[m]} ({results[m]['snr8_db']:.1f} dB)", color=COLORS[m])
    ax.set_title(f"位移 PSD（{path.name}，bin{chosen_bin}）", fontsize=10)
    ax.set_xlabel("频率 (Hz)"); ax.set_ylabel("PSD (dB µm²/Hz)"); ax.legend(fontsize=7); ax.grid(alpha=0.25)
    fig.suptitle(f"{path.name}  bin{chosen_bin}（{info['chosen_bin_cm']:.0f} cm）  "
                 f"frames={n}  首特征占比={share1_pulse*100:.0f}%  "
                 f"SNR8: best={results['single_best']['snr8_db']:.1f}  pca12={results['pca12']['snr8_db']:.1f}  "
                 f"geom8={results['geom8']['snr8_db']:.1f} dB", fontsize=11)
    fig.savefig(out_dir / f"mimo_{info['stem']}.png", dpi=150)
    plt.close(fig)

    print(f"[done] {path.name[:30]:30s} bin{chosen_bin} n={n}  "
          f"share1={share1_pulse*100:4.1f}%  θs={theta_static:4.0f}° θp={theta_pulse:4.0f}° "
          f"linres={resid_s:.2f}rad  coh12={coh_mean_abs:.2f}  "
          f"SNR8 best={results['single_best']['snr8_db']:5.1f} mean12={results['mean12']['snr8_db']:5.1f} "
          f"pca12={results['pca12']['snr8_db']:5.1f} pca8={results['pca8']['snr8_db']:5.1f} "
          f"geom8={results['geom8']['snr8_db']:5.1f}  ({info['elapsed_s']}s)")
    return info, ch_rows, results, Cm, wP, theta_static, theta_pulse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=None, help="缺省=当前时间（秒）")
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--out-dir", default="rebuild/outputs/mimo_dbf_study")
    args = ap.parse_args()

    fss.HF_BAND = (30.0, 100.0)
    seed = args.seed if args.seed is not None else int(time.time())
    rng = np.random.default_rng(seed)
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"seed={seed}  n={len(chosen)}  center={args.center_cm} cm ±{args.half_width} bin  "
          f"几何=TI SDK默认(3TX×4RX λ/2)  角度网格 {ANG_GRID[0]:.0f}..{ANG_GRID[-1]:.0f}°")
    for p in chosen:
        print("  -", p.name)

    t0 = time.time()
    all_infos, all_ch, all_methods, all_method_rows = [], [], [], []
    C_stack = np.zeros((cfg.NUM_TX * cfg.NUM_RX,) * 2)
    eig_stack = []
    for k, p in enumerate(chosen, 1):
        print(f"\n[{k}/{len(chosen)}] {p.name}")
        info, ch_rows, results, Cm, wP, ts, tp = process_file(p, args, out_dir, rng)
        all_infos.append(info)
        all_ch.extend(ch_rows)
        for m in ["single_best", "single_med"] + METHODS:
            r = results[m]
            all_method_rows.append({
                "file": p.name, "bin": info["bin"], "method": m,
                **{kk: r.get(kk, np.nan) for kk in [
                    "snr8_db", "periodicity", "snr_peak_db", "peak_hz", "excess_rms8_um",
                    "std_um", "snr8_h2_db", "periodicity_h2", "gain_vs_best_db", "gain_vs_med_db",
                    "dc_resid_pct", "dc_R"]}})
        all_methods.append({"file": p.name, "bin": info["bin"], "share1_pulse": info["share1_pulse"],
                            "theta_static_deg": ts, "theta_pulse_deg": tp,
                            "coh12_mean_abs": info["coh12_mean_abs"],
                            "coh8_mean_abs": info["coh8_mean_abs"],
                            **{m: results[m]["snr8_db"] for m in ["single_best"] + METHODS},
                            **{m + "_period": results[m]["periodicity"] for m in ["single_best"] + METHODS},
                            **{m + "_snr_h2": results[m]["snr8_h2_db"] for m in ["single_best"] + METHODS}})
        C_stack += np.nan_to_num(Cm)
        eig_stack.append(wP / max(wP.sum(), 1e-18))

    nf = len(chosen)
    C_mean = C_stack / max(nf, 1)
    eig_mean = np.mean(np.array(eig_stack), axis=0)

    # ---------- CSV ----------
    with open(out_dir / "mimo_channels.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_ch[0].keys()))
        w.writeheader(); w.writerows(all_ch)
    with open(out_dir / "mimo_methods.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_method_rows[0].keys()))
        w.writeheader(); w.writerows(all_method_rows)

    # ---------- 汇总表 ----------
    print("\n===== 汇总（20 文件均值 / 中位）=====")
    hdr = f"{'method':12s} {'SNR8 mean':>10s} {'SNR8 med':>9s} {'period mean':>11s} {'gain vs best':>12s} {'gain vs med':>11s}"
    print(hdr)
    summ = {}
    for m in ["single_best", "single_med"] + METHODS:
        s = []
        pr = []
        for info_m in all_methods:
            if m == "single_med":
                # 用 12 通道中位（all_ch）
                rows = [r for r in all_ch if r["file"] == info_m["file"]]
                s.append(float(np.nanmedian([r["snr8_db"] for r in rows])))
                pr.append(float(np.nanmedian([r["periodicity"] for r in rows])))
            else:
                s.append(info_m[m]); pr.append(info_m[m + "_period"])
        s = np.array(s, float); pr = np.array(pr, float)
        gain_best = float(np.nanmean(s - np.array([r["single_best"] for r in all_methods], float)))
        summ[m] = {"snr8_mean": float(np.nanmean(s)), "snr8_median": float(np.nanmedian(s)),
                   "period_mean": float(np.nanmean(pr)), "period_median": float(np.nanmedian(pr)),
                   "gain_vs_best_mean": gain_best}
        print(f"{m:12s} {summ[m]['snr8_mean']:10.2f} {summ[m]['snr8_median']:9.2f} "
              f"{summ[m]['period_mean']:11.3f} {summ[m]['gain_vs_best_mean']:12.2f}")
    diag = {
        "share1_pulse_mean": float(np.mean([i["share1_pulse"] for i in all_infos])),
        "share1_pulse_median": float(np.median([i["share1_pulse"] for i in all_infos])),
        "share2_pulse_mean": float(np.mean([i["share2_pulse"] for i in all_infos])),
        "share1_noise_mean": float(np.mean([i["share1_noise"] for i in all_infos])),
        "coh12_mean_abs_mean": float(np.mean([i["coh12_mean_abs"] for i in all_infos])),
        "coh12_mean_abs_median": float(np.median([i["coh12_mean_abs"] for i in all_infos])),
        "coh8_mean_abs_mean": float(np.mean([i["coh8_mean_abs"] for i in all_infos])),
        "static_phase_lin_resid_rad_mean": float(np.mean([i["static_phase_lin_resid_rad"] for i in all_infos])),
        "align_pca_geom_mean": float(np.mean([i["align_pca_geom"] for i in all_infos])),
        "align_static_geom_mean": float(np.mean([i["align_static_geom"] for i in all_infos])),
        "theta_static_deg": [i["theta_static_deg"] for i in all_infos],
        "theta_pulse_deg": [i["theta_pulse_deg"] for i in all_infos],
        "eig_share_mean": [float(v) for v in eig_mean],
    }
    print("\n===== 空间诊断 =====")
    for k in ["share1_pulse_mean", "share1_pulse_median", "share2_pulse_mean", "share1_noise_mean",
              "coh12_mean_abs_mean", "coh12_mean_abs_median", "coh8_mean_abs_mean",
              "static_phase_lin_resid_rad_mean", "align_pca_geom_mean", "align_static_geom_mean"]:
        print(f"  {k:34s} {diag[k]:.3f}")
    print("  theta_static_deg:", [round(x, 1) for x in diag["theta_static_deg"]])
    print("  theta_pulse_deg :", [round(x, 1) for x in diag["theta_pulse_deg"]])

    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump({"config": {"seed": seed, "n_files": nf,
                              "center_cm": args.center_cm, "half_width": args.half_width,
                              "hf_band": [30.0, 100.0], "pulse_band": list(TAG["pulse"]),
                              "noise_band": list(TAG["noise"]),
                              "tx_pos_half": TX_POS_HALF, "rx_pos_half": RX_POS_HALF,
                              "ula_ch": ULA_CH, "files": [p.name for p in chosen]},
                       "summary": summ, "diag": diag, "per_file": all_infos,
                       "per_file_methods": all_methods}, fh, ensure_ascii=False, indent=2)
    with open(out_dir / "summary_text.txt", "w", encoding="utf-8") as fh:
        fh.write(f"seed={seed} n={nf}\n")
        for m, v in summ.items():
            fh.write(f"{m:12s} SNR8 mean={v['snr8_mean']:.2f} med={v['snr8_median']:.2f} "
                     f"period={v['period_mean']:.3f}\n")
        for k in ["share1_pulse_mean", "share1_pulse_median", "coh12_mean_abs_mean", "coh12_mean_abs_median"]:
            fh.write(f"{k}={diag[k]:.3f}\n")

    # ---------- 汇总图：方法对比 ----------
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)
    order = METHODS
    ax = axes[0, 0]
    data = [[r[m] for r in all_methods] for m in order]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                    medianprops=dict(color="#c62828", lw=1.4),
                    flierprops=dict(marker=".", markersize=4, alpha=0.5))
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(COLORS[m]); patch.set_alpha(0.45); patch.set_edgecolor("#555555")
    # 叠加单文件连线：best single -> 各方法
    for r in all_methods:
        ys = [r[m] for m in order]
        ax.plot(np.arange(1, len(order) + 1), ys, color="#999999", lw=0.5, alpha=0.35)
    ax.set_xticks(np.arange(1, len(order) + 1)); ax.set_xticklabels([NICE[m] for m in order], fontsize=8, rotation=12)
    ax.set_ylabel("SNR8 (dB)"); ax.set_title(f"每文件 SNR8（n={nf}；灰线=同一文件）", fontsize=10); ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    ms = ["single_best"] + order
    x = np.arange(len(ms))
    means = [summ[m]["snr8_mean"] for m in ms]
    meds = [summ[m]["snr8_median"] for m in ms]
    ax.bar(x - 0.18, means, width=0.36, color=[COLORS[m] for m in ms], alpha=0.85, label="均值")
    ax.bar(x + 0.18, meds, width=0.36, color=[COLORS[m] for m in ms], alpha=0.4, label="中位")
    ax.set_xticks(x); ax.set_xticklabels([NICE[m] for m in ms], fontsize=7, rotation=20)
    ax.set_ylabel("SNR8 (dB)"); ax.set_title("SNR8 汇总（深=均值，浅=中位）", fontsize=10); ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for m in ["mean12", "pca12", "pca8", "geom8"]:
        g = np.array([r[m] - r["single_best"] for r in all_methods])
        ax.scatter(np.full(len(g), ms.index(m)) + rng.normal(0, 0.05, len(g)), g, s=14, alpha=0.6, color=COLORS[m])
        ax.hlines(np.mean(g), ms.index(m) - 0.25, ms.index(m) + 0.25, color="#222222", lw=1.6)
    ax.axhline(0, color="#c62828", ls="--", lw=1)
    ax.set_xticks(np.arange(1, len(ms))); ax.set_xticklabels([NICE[m] for m in ms[1:]], fontsize=7, rotation=20)
    ax.set_ylabel("SNR8 − 最佳单通道 (dB)"); ax.set_title("相对最佳单通道的增益（红线=0；黑横线=均值）", fontsize=10); ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    pr = [summ[m]["period_mean"] for m in ms]
    ax.bar(np.arange(len(ms)), pr, color=[COLORS[m] for m in ms], alpha=0.8)
    ax.set_xticks(np.arange(len(ms))); ax.set_xticklabels([NICE[m] for m in ms], fontsize=7, rotation=20)
    ax.set_ylabel("periodicity（均值）"); ax.set_title("周期度指标", fontsize=10); ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"MIMO/DBF 实验汇总（seed {seed}，{nf} 个随机文件；单文件随机选门 25 cm ±3 bin）", fontsize=12)
    fig.savefig(out_dir / "summary_methods.png", dpi=150)
    plt.close(fig)

    # ---------- 汇总图：空间诊断 ----------
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.4), constrained_layout=True)
    ax = axes[0, 0]
    ax.bar(np.arange(1, 13), eig_mean, color="#1f77b4", alpha=0.85)
    ax.set_title(f"R_pulse 平均特征值占比（首特征 {diag['share1_pulse_mean']*100:.1f}%）", fontsize=10)
    ax.set_xlabel("特征序号"); ax.set_ylabel("λ_i/Σλ"); ax.grid(alpha=0.25)
    ax = axes[0, 1]
    im = ax.imshow(C_mean, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_title(f"12 通道位移相关矩阵（{nf} 文件平均）", fontsize=10)
    ax.set_xticks(range(12)); ax.set_yticks(range(12))
    ax.set_xlabel("通道（tx*4+rx）"); fig.colorbar(im, ax=ax, fraction=0.046)
    ax = axes[0, 2]
    ts = np.array([i["theta_static_deg"] for i in all_infos])
    tp = np.array([i["theta_pulse_deg"] for i in all_infos])
    ax.scatter(ts, tp, s=26, color="#d62728", alpha=0.8)
    ax.plot([-60, 60], [-60, 60], ls="--", color="#999999", lw=1)
    ax.set_xlim(-62, 62); ax.set_ylim(-62, 62)
    ax.set_xlabel("静态方向 θ_static (°)"); ax.set_ylabel("脉搏方向 θ_pulse (°)")
    ax.set_title("静态 vs 脉搏方向（对角线=一致）", fontsize=10); ax.grid(alpha=0.25)

    ax = axes[1, 0]
    for m in ["mean12", "pca12", "pca8", "geom8"]:
        g = np.array([r[m] - r["single_best"] for r in all_methods])
        ax.scatter(np.full(len(g), ms.index(m)) + rng.normal(0, 0.05, len(g)), g, s=16, alpha=0.65, color=COLORS[m])
    ax.axhline(0, color="#c62828", ls="--", lw=1)
    ax.set_xticks(np.arange(1, len(ms))); ax.set_xticklabels([NICE[m] for m in ms[1:]], fontsize=7, rotation=20)
    ax.set_ylabel("SNR8 − 最佳单通道 (dB)"); ax.set_title("增益 vs 最佳单通道（按文件）", fontsize=10); ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    sh = np.array([i["share1_pulse"] for i in all_infos])
    gp = np.array([r["pca12"] - r["single_best"] for r in all_methods])
    ax.scatter(sh * 100, gp, s=26, color="#1f77b4", alpha=0.8)
    ax.axhline(0, color="#c62828", ls="--", lw=1)
    ax.set_xlabel("首特征占比 (%)"); ax.set_ylabel("PCA12 − 最佳单通道 (dB)")
    ax.set_title("空间秩 1 程度 vs 合并增益", fontsize=10); ax.grid(alpha=0.25)

    ax = axes[1, 2]
    coh = np.array([i["coh12_mean_abs"] for i in all_infos])
    gp = np.array([r["pca12"] - r["single_best"] for r in all_methods])
    ax.scatter(coh, gp, s=26, color="#2ca02c", alpha=0.8)
    ax.axhline(0, color="#c62828", ls="--", lw=1)
    ax.set_xlabel("12 通道平均 |相关|"); ax.set_ylabel("PCA12 − 最佳单通道 (dB)")
    ax.set_title("通道相干性 vs 合并增益", fontsize=10); ax.grid(alpha=0.25)
    fig.suptitle(f"MIMO 空间诊断（seed {seed}，{nf} 文件）", fontsize=12)
    fig.savefig(out_dir / "summary_diag.png", dpi=150)
    plt.close(fig)

    print(f"\n输出: {out_dir}  总耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
