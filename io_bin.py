"""读取原始 .bin（DCA1000 raw ADC），把 int16 还原成 [frame, chirp, rx, sample] 复数。

数据格式（IWR1843 + DCA1000，4RX Complex，IIQQ）：
    每个采样位置 8 个 int16: [I0 I1 Q0 Q1 I2 I3 Q2 Q3]
    一个 chirp = 256 个采样位置
    一帧 = 24 个 chirp（3 个 TX 交替，各 8 个）
    一个文件 = 6250 帧（25 s @ 250 fps）
    文件总大小 = 6250 * 24 * 256 * 8 * 2 B = 614,400,000 B
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import config as cfg

FRAME_INT16 = cfg.NUM_CHIRPS * cfg.NUM_SAMPLES * cfg.IQ_GROUP
FRAME_BYTES = FRAME_INT16 * 2


def file_summary(path: str | Path) -> dict:
    """检查文件大小是否符合采集配置。"""
    path = Path(path)
    size = path.stat().st_size
    n_frames = size // FRAME_BYTES
    return {
        "path": str(path),
        "size_bytes": size,
        "expected_bytes": cfg.NUM_FRAMES * FRAME_BYTES,
        "frames_in_file": int(n_frames),
        "exact_match": size == cfg.NUM_FRAMES * FRAME_BYTES,
    }


def read_frames(path: str | Path, start_frame: int = 0, n_frames: int | None = None,
                check_valid: bool = True):
    """读取从 start_frame 开始的 n_frames 帧。

    返回
    ----
    adc   : complex64 [n, 24, 4, 256]  —— [frame, chirp, rx, sample]
    valid : bool      [n, 24]         —— 该 chirp 是否完整（无整段 0 填充）
             check_valid=False 时不计算，直接返回全 True。
    """
    path = Path(path)
    if n_frames is None:
        n_frames = cfg.NUM_FRAMES - start_frame
    if n_frames <= 0:
        raise ValueError("n_frames 必须为正")

    offset = int(start_frame) * FRAME_BYTES
    raw = np.fromfile(path, dtype=np.int16,
                      count=int(n_frames) * FRAME_INT16, offset=offset)
    got = raw.size // FRAME_INT16
    if got != n_frames:
        raise ValueError(
            f"读取帧数不足：想要 {n_frames} 帧，实际只有 {got} 帧 "
            f"(start_frame={start_frame}, 文件={path.name})"
        )
    raw = raw.reshape(n_frames * cfg.NUM_CHIRPS, cfg.NUM_SAMPLES, cfg.IQ_GROUP)

    if check_valid:
        # 整段 0 填充：一个采样位置的 8 个 int16 全为 0
        zero_pos = (raw == 0).all(axis=2)                  # [n*C, S]
        valid = (~zero_pos.any(axis=1)).reshape(n_frames, cfg.NUM_CHIRPS)

    i = raw[..., list(cfg.I_IDX)].astype(np.float32)
    q = raw[..., list(cfg.Q_IDX)].astype(np.float32)
    z = i + 1j * q
    del raw, i, q
    z = z.reshape(n_frames, cfg.NUM_CHIRPS, cfg.NUM_SAMPLES, cfg.NUM_RX)
    adc = np.ascontiguousarray(z.transpose(0, 1, 3, 2))    # [n, chirp, rx, sample]
    if not check_valid:
        valid = np.ones((n_frames, cfg.NUM_CHIRPS), dtype=bool)
    return adc, valid


def iter_frames(path: str | Path, start_frame: int, n_frames: int, chunk: int = 250):
    """按块迭代读取，每次 yield (adc, valid, frame0, n)。"""
    done = 0
    while done < n_frames:
        n = min(chunk, n_frames - done)
        adc, valid = read_frames(path, start_frame + done, n)
        yield adc, valid, start_frame + done, n
        done += n


def detect_warmup(path: str | Path, max_frames: int = cfg.WARMUP_CHECK_FRAMES):
    """检测开头有多少帧含整段 0 填充（DCA1000 起采丢包/零填充）。

    返回 (warmup_frames, info)。建议从 warmup_frames 开始使用数据。
    """
    path = Path(path)
    max_frames = min(max_frames, cfg.NUM_FRAMES)
    raw = np.fromfile(path, dtype=np.int16, count=max_frames * FRAME_INT16)
    n_got = raw.size // FRAME_INT16
    raw = raw.reshape(n_got, cfg.NUM_CHIRPS, cfg.NUM_SAMPLES, cfg.IQ_GROUP)
    zero_chirp = (raw == 0).all(axis=-1).any(axis=-1)      # [n, chirp]
    bad_frame = zero_chirp.any(axis=1)                     # [n]
    bad_idx = np.flatnonzero(bad_frame)
    warmup = int(bad_idx[-1]) + 1 if bad_idx.size else 0
    info = {
        "checked_frames": int(n_got),
        "bad_frame_count": int(bad_idx.size),
        "last_bad_frame": int(bad_idx[-1]) if bad_idx.size else None,
        "warmup_frames": warmup,
    }
    return warmup, info
