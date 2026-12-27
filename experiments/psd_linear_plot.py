"""线性坐标查看 PSD 形状：5–30 Hz 到底平不平。

数据来自 outputs/psd_shape/chosen_bin_psd.npz：
  curves[k, j] = 10*log10(P_chosen(f_j) / floor_ch) 的中位数（dB）
  floor_ch = 该通道 5–30 Hz 的 PSD 中位数（旧底噪估值）
这里全部换回线性倍数 P/floor（1 = 旧底噪估值），坐标轴全部线性，不用对数。
"""

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    out = Path("outputs/psd_shape")
    d = np.load(out / "chosen_bin_psd.npz", allow_pickle=True)
    f = d["freq"]
    ratio = 10 ** (d["curves"] / 10.0)        # [n_files, n_freq]，1=旧底噪估值
    med = np.median(ratio, axis=0)
    q25 = np.percentile(ratio, 25, axis=0)
    q75 = np.percentile(ratio, 75, axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1), constrained_layout=True)
    ax = axes[0]
    m = f <= 10
    ax.fill_between(f[m], q25[m], q75[m], color="#c44e52", alpha=0.20)
    ax.plot(f[m], med[m], color="#c44e52", lw=1.6)
    ax.axhline(1.0, color="0.35", ls="--", lw=0.9)
    ax.set_ylim(0, min(60, np.nanmax(med[m]) * 1.1 + 1))
    ax.set_xlim(0, 10)
    ax.set_title("0–10 Hz：能量集中在低频")
    ax.set_xlabel("频率 (Hz)")
    ax.set_ylabel("PSD ÷ 旧底噪估值（倍数）")
    ax.grid(alpha=0.25)
    ax.text(6.5, 3, "1 = 旧底噪估值", fontsize=8, color="0.3")

    ax = axes[1]
    m = (f >= 5) & (f <= 30)
    for k in range(ratio.shape[0]):
        ax.plot(f[m], ratio[k, m], color="0.65", lw=0.6, alpha=0.55)
    ax.plot(f[m], med[m], color="#c44e52", lw=1.8)
    ax.axhline(1.0, color="0.35", ls="--", lw=0.9)
    ax.set_ylim(0, 12)
    ax.set_xlim(5, 30)
    for x in [5, 10, 15, 20, 30]:
        i = int(np.argmin(abs(f - x)))
        ax.plot([x], [med[i]], "k.", ms=3)
        ax.annotate(f"{med[i]:.2f}", (x, med[i]), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7.5)
    ax.set_title("5–30 Hz 放大：还在往下掉，没变平")
    ax.set_xlabel("频率 (Hz)")
    ax.grid(alpha=0.25)

    ax = axes[2]
    m = (f >= 25) & (f <= 125)
    ax.fill_between(f[m], q25[m], q75[m], color="#4c72b0", alpha=0.20)
    ax.plot(f[m], med[m], color="#4c72b0", lw=1.6)
    plateau = float(np.median(med[(f >= 35) & (f <= 100)]))
    ax.axhline(plateau, color="#c44e52", ls="--", lw=1.0)
    ax.annotate(f"35–100 Hz 中位 ≈ {plateau:.2f}×", (60, plateau), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=8, color="#c44e52")
    ax.set_ylim(0, 1.2)
    ax.set_xlim(25, 125)
    ax.set_title("25–125 Hz：真正平的白噪底在 ~0.25 倍附近")
    ax.set_xlabel("频率 (Hz)")
    ax.grid(alpha=0.25)

    fig.suptitle("选中 bin 的 PSD 线性坐标（10 个文件；红线=中位数，左/右阴影=25–75% 分位）", fontsize=11)
    fig.savefig(out / "psd_linear_check.png", dpi=170)
    plt.close(fig)
    print("saved", out / "psd_linear_check.png")
    for x in [5, 8, 10, 12, 15, 18, 20, 25, 30, 40, 50, 70, 100]:
        i = int(np.argmin(abs(f - x)))
        print(f"f={f[i]:5.1f} Hz  median={med[i]:6.2f}  q25={q25[i]:5.2f}  q75={q75[i]:6.2f}")
    print("plateau 35-100Hz median ratio:", round(plateau, 3),
          "=> dB rel old floor:", round(float(10*np.log10(plateau)), 2))


if __name__ == "__main__":
    main()
