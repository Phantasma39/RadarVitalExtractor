"""通道质量判断（随机森林模型），供主工具 pipeline_core 使用。

从旧包 `src/radar_project/Judge.py` 迁入 rebuild，使主流程自包含、不再依赖旧版
`radar_project` 包；旧包里的 `Judge.py` 现在只做兼容转发。

模型文件（`models/rf_model.pkl`、`models/threshold.pkl`）与神经网络模型共用
仓库根目录 `models/`；打包后从 `_MEIPASS/models/` 或 exe 同级 `models/` 查找。
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent

_CACHE: dict[str, object] = {}


def _model_candidates(name: str) -> list[Path]:
    cands: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cands.append(Path(meipass) / "models" / name)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        cands.append(exe_dir / "models" / name)
        cands.append(exe_dir / "_internal" / "models" / name)
    cands.append(_ROOT / "models" / name)
    cands.append(Path.cwd() / "models" / name)
    return cands


def find_model_file(name: str) -> Path:
    """在源码 / 打包 exe 两种运行方式下定位 models/ 下的模型文件。"""
    cands = _model_candidates(name)
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"找不到模型文件 {name}，请确认 models/ 目录下有 rf_model.pkl 与 threshold.pkl。\n"
        "候选路径: " + " | ".join(map(str, cands)))


def load_models() -> tuple[object, float]:
    """首次调用时加载随机森林与阈值，之后复用缓存（每个进程只加载一次）。"""
    if not _CACHE:
        model = joblib.load(find_model_file("rf_model.pkl"))
        threshold = float(joblib.load(find_model_file("threshold.pkl")))
        _CACHE["model"] = model
        _CACHE["threshold"] = threshold
    return _CACHE["model"], float(_CACHE["threshold"])  # type: ignore[return-value]


def judge_channel(sig, fs):
    """给一条位移波形打分。

    输入:
        sig: 1D numpy 数组（微位移）
        fs: 采样率（Hz），当前流程固定 250
    输出:
        (is_good, prob): is_good 为是否好通道/好波形，prob 为随机森林好样本概率
    """
    if sig is None or len(sig) < 1000:
        return False, 0.0

    model, threshold = load_models()
    x = np.asarray(sig, dtype=float)
    x = x - np.mean(x)
    x = x / (np.std(x) + 1e-8)

    fft = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)

    peak_freq = float(freqs[np.argmax(fft)])
    mask = (freqs > 0.8) & (freqs < 2.0)
    energy_ratio = float(np.sum(fft[mask]) / (np.sum(fft) + 1e-8))
    std = float(np.std(x))
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak2peak = float(np.max(x) - np.min(x))
    sharpness = float(np.max(fft) / (np.mean(fft) + 1e-8))

    feat = np.array([peak_freq, energy_ratio, std, rms, peak2peak, sharpness]).reshape(1, -1)
    prob = float(model.predict_proba(feat)[0, 1])
    return bool(prob > threshold), prob
