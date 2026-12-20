"""最基本的处理链：range FFT → 选目标距离门 → chirp 合成 → 相位转位移 → 频谱/指标。

这里刻意只保留“基本、透明”的步骤，便于先看清数据本身的特性；
DC 圆拟合/I-Q 校准、距离-角度波束、滤波器选型等留到后续版本。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal

import config as cfg

_WINDOW = np.hanning(cfg.NUM_SAMPLES).astype(np.float32)
_SAMPLE_IDX = np.arange(cfg.NUM_SAMPLES, dtype=np.float64)


def chirp_groups(num_tx: int = cfg.NUM_TX) -> list[np.ndarray]:
    """TDM-MIMO 下每个 TX 对应的 chirp 下标。

    实测这些夏季数据：3TX 文件里幅度和静态相位都以 3 为周期
    （TX0/TX1/TX2 交替发射），所以组 c % 3 == tx，每组 8 个 chirp。
    """
    return [np.arange(tx, cfg.NUM_CHIRPS, num_tx) for tx in range(num_tx)]


def range_fft(adc: np.ndarray) -> np.ndarray:
    """加 Hann 窗后做 256 点 range FFT，只返回正距离半边 [0..127] 共 128 个 bin。

    adc: complex [n, chirp, rx, sample] -> [n, chirp, rx, 128]
    """
    spec = np.fft.fft(adc * _WINDOW[None, None, None, :], n=cfg.NUM_SAMPLES, axis=-1)
    return spec[..., :cfg.NUM_RANGE_BINS]


def range_bins_complex(adc: np.ndarray, bins) -> np.ndarray:
    """一次算多个 range bin 的复数（比逐个调用 range_bin_complex 快）。

    adc: complex [n, chirp, rx, sample] -> [n, chirp, rx, len(bins)]
    """
    bins = np.asarray(bins, dtype=np.float64)
    k = np.exp(-2j * np.pi * np.outer(bins, _SAMPLE_IDX) / cfg.NUM_SAMPLES)   # [B, 256]
    kernel = (_WINDOW[None, :] * k).T.astype(np.complex64)                    # [256, B]
    return adc @ kernel


def range_bin_complex(adc: np.ndarray, bin_idx: int) -> np.ndarray:
    """只算某一个 range bin 的复数（DFT 单点），避免整帧 FFT 的耗时/内存。

    adc: complex [n, chirp, rx, sample] -> [n, chirp, rx]
    与 range_fft(adc)[..., bin_idx] 等价。
    """
    k = np.exp(-2j * np.pi * bin_idx * _SAMPLE_IDX / cfg.NUM_SAMPLES)
    kernel = (_WINDOW * k).astype(np.complex64)
    return adc @ kernel


def range_profile_from_file(path: str | Path, start_frame: int, n_frames: int,
                            chunk: int = 250) -> tuple[np.ndarray, float]:
    """扫描文件前 n_frames 帧，返回平均距离像（128 个 bin）和有效 chirp 比例。"""
    import io_bin

    acc = np.zeros(cfg.NUM_RANGE_BINS, dtype=np.float64)
    n_valid = 0
    # 每帧 chirp 数；有效掩码用于排除开头残留的坏 chirp
    for adc, valid, _, _ in io_bin.iter_frames(path, start_frame, n_frames, chunk=chunk):
        spec = range_fft(adc)                              # [n, C, RX, bins]
        p = np.mean(np.abs(spec) ** 2, axis=2)             # [n, C, bins]
        v = valid[..., None]
        acc += (p * v).sum(axis=(0, 1))
        n_valid += int(valid.sum())
    profile = acc / max(n_valid, 1)
    valid_ratio = n_valid / float(n_frames * cfg.NUM_CHIRPS)
    return profile, valid_ratio


def pick_target_bin(profile: np.ndarray, min_bin: int = 1) -> int:
    """最简单的选门规则：跳过 bin 0（DC/泄漏），取平均功率最大的 bin。"""
    return int(np.argmax(profile[min_bin:]) + min_bin)


def _unwrap_masked(phase: np.ndarray) -> np.ndarray:
    """按时间顺序对有限值解缠，NaN 位置保持 NaN。phase: [F, ...]。"""
    out = np.full(phase.shape, np.nan, dtype=np.float64)
    if phase.ndim == 1:
        m = np.isfinite(phase)
        if m.any():
            out[m] = np.unwrap(phase[m])
        return out
    for j in range(phase.shape[1]):
        m = np.isfinite(phase[:, j])
        if m.any():
            out[m, j] = np.unwrap(phase[m, j])
    return out


def _phase_to_um(phase: np.ndarray) -> np.ndarray:
    return phase * cfg.LAMBDA / (4.0 * np.pi) * 1e6


def displacement_series(cube: np.ndarray, valid: np.ndarray, method: str = "phase",
                        num_tx: int = cfg.NUM_TX) -> tuple[np.ndarray, dict]:
    """把目标距离门的复数慢时间序列合成为位移（µm）。

    参数
    ----
    cube  : complex [F, 24, RX]  目标 bin 的复数，按帧排列
    valid : bool    [F, 24]      该 chirp 是否完整
    method:
      "select"   —— 每个 TX 每帧只取 1 个（第一个有效）chirp，相当于丢到 1/8 数据
      "coherent" —— 每个 TX 每帧把 8 个 chirp 的复数直接平均，再取相位
      "phase"    —— 先把每个 TX 的 8 个 chirp 拼成 2 kHz 慢时间序列逐 chirp 解缠，
                    再按帧平均位移
    返回
    ----
    disp_um : float [F, TX, RX]
    diag    : 诊断信息（相干增益、组内一致度等）
    """
    if method not in ("select", "coherent", "phase"):
        raise ValueError(f"未知 method={method!r}，可选 select / coherent / phase")

    n_frames, n_chirps, n_rx = cube.shape
    groups = chirp_groups(num_tx)
    disp = np.full((n_frames, num_tx, n_rx), np.nan, dtype=np.float64)
    diag: dict = {"method": method, "per_tx": []}

    for tx, g in enumerate(groups):
        x = cube[:, g, :]                     # [F, 8, RX]
        v = valid[:, g]                       # [F, 8]
        cnt = v.sum(axis=1)                   # [F]
        info = {"tx": tx, "chirps": g.tolist()}

        if method == "select":
            has = cnt > 0
            first = np.where(has, v.argmax(axis=1), 0)
            z = x[np.arange(n_frames), first, :].astype(np.complex128)
            z[~has, :] = np.nan
            ph = np.angle(z)
            disp[:, tx, :] = _phase_to_um(_unwrap_masked(ph))

        elif method == "coherent":
            zsum = (x * v[..., None]).sum(axis=1)             # [F, RX]
            zmean = zsum / np.maximum(cnt, 1)[:, None]
            zmean[cnt == 0, :] = np.nan
            # 相干增益：平均后的幅度 / 平均幅度（1 表示 8 个 chirp 完全同相）
            mag_mean = (np.abs(x) * v[..., None]).sum(axis=1) / np.maximum(cnt, 1)[:, None]
            gain = np.abs(zmean) / np.maximum(mag_mean, 1e-30)
            info["coherence_gain_mean"] = float(np.nanmean(gain))
            info["coherence_gain_min"] = float(np.nanmin(gain))
            ph = np.angle(zmean)
            disp[:, tx, :] = _phase_to_um(_unwrap_masked(ph))

        else:  # phase：逐 chirp 解缠后再平均
            within_std = []
            for rx in range(n_rx):
                seq = x[:, :, rx].reshape(-1)
                vf = v.reshape(-1)
                good = np.flatnonzero(vf)
                ph_flat = np.unwrap(np.angle(seq[good]))
                d_flat = _phase_to_um(ph_flat - ph_flat[0])
                # 放回 [F, 8]
                mat = np.full(n_frames * len(g), np.nan, dtype=np.float64)
                mat[good] = d_flat
                mat = mat.reshape(n_frames, len(g))
                # 每帧有效 chirp 的均值；同时记录帧内 chirp 间离散度
                with np.errstate(all="ignore"):
                    disp[:, tx, rx] = np.nanmean(mat, axis=1)
                std_row = np.nanstd(mat, axis=1)
                within_std.append(float(np.nanmean(std_row)))
            info["within_frame_std_um_mean"] = float(np.mean(within_std))

        diag["per_tx"].append(info)

    return disp, diag


def naive_all24_series(cube: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """对照实验：不区分 TX，把 24 个 chirp 复数直接平均（错误做法的示例）。"""
    n_frames = cube.shape[0]
    cnt = valid.sum(axis=1)
    zmean = (cube * valid[..., None]).sum(axis=1) / np.maximum(cnt, 1)[:, None]
    zmean[cnt == 0] = np.nan
    ph = np.angle(zmean)
    return _phase_to_um(_unwrap_masked(ph))


def fill_and_detrend(x: np.ndarray) -> np.ndarray:
    """缺失点线性插值后去线性趋势（用于展示/频谱）。"""
    y = np.asarray(x, dtype=np.float64).copy()
    m = np.isfinite(y)
    if m.sum() < 8:
        return y
    if not m.all():
        y[~m] = np.interp(np.flatnonzero(~m), np.flatnonzero(m), y[m])
    return signal.detrend(y, type="linear")



def load_bin_cube(path: str | Path, start_frame: int, n_frames: int, target_bin: int,
                  chunk: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """逐块读取文件，只保留目标 range bin 的复数，返回 (cube [F,24,RX], valid [F,24])。"""
    import io_bin

    cube = np.empty((n_frames, cfg.NUM_CHIRPS, cfg.NUM_RX), dtype=np.complex64)
    valid = np.empty((n_frames, cfg.NUM_CHIRPS), dtype=bool)
    for adc, v, f0, n in io_bin.iter_frames(path, start_frame, n_frames, chunk=chunk):
        i0 = f0 - start_frame
        cube[i0:i0 + n] = range_bin_complex(adc, target_bin)
        valid[i0:i0 + n] = v
    return cube, valid


def tx_group_phase_offset(cube: np.ndarray, valid: np.ndarray, rx: int = 0) -> float:
    """TX 组之间的静态相位差（弧度）。

    标准 3TX 交替发射时 TX 天线位置不同，三组 chirp 在同一距离门上有静态相位差；
    如果目标接近法线方向，这个相位差也可能很小。少数数据（如 c 组）幅度均匀且
    所有 chirp 相位基本一致，更像只开了 1 个 TX。
    返回三组慢时间复序列相关相角的平均绝对值（越大说明越不能把 3 组直接平均）。
    """
    groups = chirp_groups()
    zc = []
    for g in groups:
        x = cube[:, g, rx]
        v = valid[:, g]
        cnt = np.maximum(v.sum(axis=1), 1)
        z = (x * v).sum(axis=1) / cnt
        z = z - np.mean(z)
        zc.append(z / (np.linalg.norm(z) + 1e-12))
    zc = np.stack(zc)                     # [3, F]
    corr = zc @ zc.conj().T
    ang = np.abs(np.angle(corr[np.triu_indices(len(groups), 1)]))
    return float(np.mean(ang))


# ----------------------------- 频谱与小工具 -----------------------------

def detrend_linear(x: np.ndarray) -> np.ndarray:
    return signal.detrend(x, axis=0, type="linear")


def psd_welch(x: np.ndarray, fs: float = cfg.FRAME_RATE, nperseg: int = 2048):
    y = np.asarray(x, dtype=np.float64).copy()
    m = np.isfinite(y)
    y[~m] = np.mean(y[m])
    y = signal.detrend(y, type="linear")
    nseg = min(nperseg, len(y))
    f, P = signal.welch(y, fs=fs, nperseg=nseg, detrend=False)
    return f, P


def bandpass(x: np.ndarray, low: float, high: float, fs: float = cfg.FRAME_RATE,
             order: int = 4) -> np.ndarray:
    sos = signal.butter(order, [low / (fs / 2), high / (fs / 2)],
                        btype="band", output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def highpass(x: np.ndarray, cutoff: float, fs: float = cfg.FRAME_RATE,
             order: int = 4) -> np.ndarray:
    sos = signal.butter(order, cutoff / (fs / 2), btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def channel_metrics(x: np.ndarray, fs: float = cfg.FRAME_RATE) -> dict:
    """单个 250 Hz 位移序列的简单指标。

    hf_noise_um : >10 Hz 的 RMS（相位噪声/抖动的一个粗略代用指标）
    cardiac_peak_hz / cardiac_snr_db : 0.7–2.0 Hz 频段内最大 PSD 峰 / 5–30 Hz 中位 PSD
    """
    y = np.asarray(x, dtype=np.float64)
    m = np.isfinite(y)
    if m.sum() < 16:
        return {}
    y = np.interp(np.arange(len(y)), np.flatnonzero(m), y[m])
    yd = signal.detrend(y, type="linear")
    hf = highpass(yd, 10.0, fs=fs)
    f, P = signal.welch(yd, fs=fs, nperseg=min(2048, len(yd)), detrend=False)
    band = (f >= 0.7) & (f <= 2.0)
    ref = (f >= 5.0) & (f <= 30.0)
    Pk = float(P[band].max())
    pref = float(np.median(P[ref]))
    fp = float(f[band][np.argmax(P[band])])
    return {
        "std_um": float(np.std(yd)),
        "p2p_um": float(np.ptp(yd)),
        "hf_noise_um": float(np.std(hf)),
        "cardiac_peak_hz": fp,
        "cardiac_snr_db": float(10.0 * np.log10((Pk + 1e-30) / (pref + 1e-30))),
        "cardiac_band_fraction": float(P[band].sum() / (P[f > 0.05].sum() + 1e-30)),
    }
