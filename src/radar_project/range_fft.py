import numpy as np


def range_fft(
    data,
    axis=-1,
    fft_len=None,
    window_type=None,
    remove_dc=False,
    keep_positive=True,
    output="complex"
):
    """
    Range FFT 模块（工程级封装）

    参数：
    ----------
    data : np.ndarray
        输入数据，例如 [12, Frame, Chirp, Sample]

    axis : int
        FFT维度（默认最后一维）

    fft_len : int or None
        FFT点数。None = **采样点数的 2 倍**（补零到 2 倍）。
        这与本项目历史版本一致：老版脚本用 fft_len=512 配 256 个采样点。
        实测在旧数据（data_new）上与历史结果的相关性：
          512 点 -> 1.0000（一致）
          256 点 -> 0.6826（谱形与峰位都跑偏，出现虚假振荡）
        补零本身不提高真实分辨率，但会改变距离谱的形状与峰位，
        因此要保持与历史一致，不要随意改。

    window_type : str or None
        窗函数类型："hann" / "hamming" / None。
        默认 None（不加窗）——与本项目早期版本及历史结果一致。

    remove_dc : bool
        是否去直流。默认 False（不去）——与历史结果一致。

    keep_positive : bool
        是否只保留正频率

    output : str
        输出类型：
        - "complex"   : 复数谱（取目标 bin 的相位用）
        - "magnitude" : 幅度谱
        - "power"     : 功率谱 |X|^2（不加 dB，真功率）
        - "power_db"  : 功率谱 dB

    返回：
    ----------
    fft_out : np.ndarray
        与输入结构一致，仅最后一维变为 RangeBin
    """

    x = data.copy()

    # ===== 1. 去直流 =====
    if remove_dc:
        x = x - np.mean(x, axis=axis, keepdims=True)

    # ===== 2. FFT长度 =====
    n_samp = x.shape[axis]
    if fft_len is None:
        # 历史版本用的是「采样点数的 2 倍」（512 点配 256 采样）
        fft_len = 2 * n_samp

    # ===== 3. 加窗 =====
    if window_type is not None:
        if window_type == "hann":
            window = np.hanning(n_samp)
        elif window_type == "hamming":
            window = np.hamming(n_samp)
        else:
            raise ValueError("Unsupported window type")

        # reshape window 以匹配维度
        shape = [1] * x.ndim
        shape[axis] = -1
        window = window.reshape(shape)

        x = x * window

    # ===== 4. FFT =====
    fft_out = np.fft.fft(x, n=fft_len, axis=axis)
    fft_out = fft_out / fft_len

    # ===== 5. 保留正频率 =====
    if keep_positive:
        slicer = [slice(None)] * fft_out.ndim
        slicer[axis] = slice(0, fft_len // 2)
        fft_out = fft_out[tuple(slicer)]

    # ===== 6. 输出格式 =====
    if output == "complex":
        return fft_out

    elif output == "magnitude":
        return np.abs(fft_out)

    elif output == "power":
        return np.abs(fft_out) ** 2

    elif output == "power_db":
        return 20 * np.log10(np.abs(fft_out) + 1e-6)

    else:
        raise ValueError("Unsupported output type")


def final_signal(range_data, target_bins, combine="complex"):
    """
    从距离谱里取出目标 bin 的复数序列，并把「同一帧内的多个 chirp」合并成一个慢时间样点。

    输入
    ----
    range_data : (num_ch, num_frames, num_chirps, RangeBin)
    target_bins : (num_ch,)
    combine : str
        同一帧内多个 chirp 的合并方式：
        - "complex"（默认）：直接对复数取平均，保持原有行为。
        - "phase"：先取相位再做相位域平均（圆均值），幅度用几何平均。
          实测在部分数据上能避免复数平均的幅度抵消，
          但在本项目的 judge_channel 判据下并非一致更优，
          因此仅作为可选方式保留，默认仍走 "complex"。

    返回
    -------
    (num_ch, num_frames) 复数。因为是「帧内合并」，慢时间采样率 = 帧率。
    """

    num_ch, num_frames, num_chirps, _ = range_data.shape

    # ===== 1. 提取目标 bin（保留 chirp 维度）=====
    target = np.empty((num_ch, num_frames, num_chirps), dtype=np.complex64)
    for ch in range(num_ch):
        target[ch] = range_data[ch, :, :, target_bins[ch]]

    # ===== 2. 帧内合并各 chirp =====
    if combine == "complex":
        out = np.mean(target, axis=2)
    elif combine == "phase":
        # 相位域平均：相位用圆均值（避免 ±pi 跳变），幅度用几何平均
        ang = np.angle(target)
        c = np.cos(ang).mean(axis=2)
        s = np.sin(ang).mean(axis=2)
        ph_mean = np.arctan2(s, c)
        amp = np.exp(np.log(np.abs(target) + 1e-12).mean(axis=2))
        out = (amp * np.exp(1j * ph_mean)).astype(np.complex64)
    else:
        raise ValueError(f"未知的 combine 方式: {combine!r}")

    return out