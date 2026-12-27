"""读取 constrained_v2_study 的输出，生成汇总图与可读的汇总表。"""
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
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import constrained_v2_study as cv2

OUT = _PROJECT_ROOT / "outputs" / "constrained_v2_study"


def load_csv(name):
    rows = []
    for r in csv.DictReader(open(OUT / name, encoding="utf-8-sig")):
        for k, v in list(r.items()):
            if k in ("file", "method", "scope"):
                continue
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                r[k] = v
        rows.append(r)
    return rows


def main():
    met = load_csv("metrics_by_file.csv")
    win = load_csv("window_stats.csv")
    gate = load_csv("gate_channels.csv")
    summ = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    files = summ["config"]["files"]
    seed = summ["config"]["seed"]
    n_gate_files = sum(1 for x in summ["per_file"] if x["n_gate_channels"] > 0)

    methods = ["lm", "old_tight", "v2_side", "v2_temp", "v2_both"]
    nice = {k: cv2.NICE[k] for k in cv2.NICE}
    cols = {k: cv2.COLORS[k] for k in cv2.COLORS}

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), constrained_layout=True)
    x = np.arange(len(methods))
    for ax, scope, title in [
        (axes[0, 0], "gated", f"(a) 去底噪 SNR8（门控通过通道；有门控的 {n_gate_files} 文件均值）"),
        (axes[0, 1], "all", "(b) 去底噪 SNR8（全 12 通道；20 文件均值）"),
    ]:
        vals = []
        for m in methods:
            v = [r["snr8_db"] for r in met if r["method"] == m and r["scope"] == scope]
            vals.append(np.array(v, float))
        means = [np.nanmean(v) if len(v) else np.nan for v in vals]
        ax.bar(x, np.nan_to_num(means), color=[cols[m] for m in methods], alpha=0.85, width=0.62)
        for i, v in enumerate(vals):
            if len(v):
                j = np.linspace(-0.14, 0.14, len(v)) if len(v) > 1 else np.array([0.0])
                ax.scatter(x[i] + j, v, s=11, color="k", alpha=0.45, zorder=3)
                ax.text(x[i], means[i] + 0.2, f"{means[i]:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{nice[m]}\n(n={len(vals[i])})" for i, m in enumerate(methods)], fontsize=8)
        ax.set_ylabel("SNR8 (dB)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        lo = np.nanmin([np.nanmin(v) for v in vals if len(v)])
        hi = np.nanmax([np.nanmax(v) for v in vals if len(v)])
        ax.set_ylim(max(0, lo - 2), hi + 4)

    # 窗几何与步长（只用有门控的文件）
    def per_file_win(m, key):
        return np.array([w[key] for w in win if w["method"] == m and w["n_gate_channels"] > 0], float)

    ax = axes[1, 0]
    data = [per_file_win(m, "dC_pct_med") for m in methods]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                    medianprops=dict(color="#222222", lw=1.3),
                    flierprops=dict(marker=".", ms=3))
    for i, (patch, m) in enumerate(zip(bp["boxes"], methods)):
        patch.set_facecolor(cols[m]); patch.set_alpha(0.55)
        v = data[i]
        if len(v):
            j = np.linspace(-0.10, 0.10, len(v)) if len(v) > 1 else np.array([0.0])
            ax.scatter(np.full(len(v), i + 1) + j, v, s=11, color="k", alpha=0.5, zorder=3)
            ax.text(i + 1, np.nanmean(v) + 0.5, f"{np.nanmean(v):.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(np.arange(1, len(methods) + 1))
    ax.set_xticklabels([nice[m] for m in methods], fontsize=8, rotation=12)
    ax.set_ylabel("每文件门控通道中位 |C−C_t|/R_t (%)")
    ax.set_title("(c) 窗圆心偏离模板（越小越稳）", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    data2 = [per_file_win(m, "step_pct_p90") for m in methods]
    bp = ax.boxplot(data2, patch_artist=True, widths=0.55,
                    medianprops=dict(color="#222222", lw=1.3),
                    flierprops=dict(marker=".", ms=3))
    for i, (patch, m) in enumerate(zip(bp["boxes"], methods)):
        patch.set_facecolor(cols[m]); patch.set_alpha(0.55)
        v = data2[i]
        if len(v):
            j = np.linspace(-0.10, 0.10, len(v)) if len(v) > 1 else np.array([0.0])
            ax.scatter(np.full(len(v), i + 1) + j, v, s=11, color="k", alpha=0.5, zorder=3)
            ax.text(i + 1, np.nanmean(v) + 0.3, f"{np.nanmean(v):.1f}", ha="center", va="bottom", fontsize=7.2)
    cap_pct = summ["config"]["cap"] * 100
    ax.axhline(cap_pct, color="#c62828", ls="--", lw=1.0)
    ax.text(0.15, cap_pct * 1.06, f"硬上限 Cap={cap_pct:.1f}% $R_t$（上一实验 max）", fontsize=7.2, color="#c62828")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(1, len(methods) + 1))
    ax.set_xticklabels([nice[m] for m in methods], fontsize=8, rotation=12)
    ax.set_ylabel("每文件门控通道相邻窗 |ΔC| 的 p90 (% R_t，对数)")
    ax.set_title("(d) 相邻窗(0.5 s)圆心移动幅度", fontsize=10)
    ax.grid(axis="y", alpha=0.3, which="both")

    fig.suptitle(f"新约束实验（批次 C，seed={seed}，{len(files)} 文件）：模板先验 + 同侧硬约束 + 时间先验(κT={summ['config']['kT']*100:.1f}%, Cap={cap_pct:.1f}%)",
                 fontsize=11.5)
    fig.savefig(OUT / "summary_methods.png", dpi=155)
    plt.close(fig)

    # 文字汇总
    lines = []
    lines.append(f"seed={seed} n_files={len(files)} gate_files={n_gate_files}")
    lines.append("scope=all / gated: file-average of per-file metric medians")
    for scope in ("all", "gated"):
        lines.append(f"[scope={scope}]")
        for m in ["raw", "mean"] + methods:
            v = [r["snr8_db"] for r in met if r["method"] == m and r["scope"] == scope]
            p = [r["periodicity"] for r in met if r["method"] == m and r["scope"] == scope]
            if v:
                lines.append(f"  {m:10s} n={len(v):2d} SNR8={np.mean(v):6.2f} dB period={np.mean(p):.3f}")
    lines.append("[window gated files]")
    for m in methods:
        rows = [w for w in win if w["method"] == m and w["n_gate_channels"] > 0]
        if not rows:
            continue
        def avg(key):
            return float(np.mean([w[key] for w in rows]))
        lines.append(f"  {m:10s} dC_med={avg('dC_pct_med'):5.1f}% dC_p90={avg('dC_pct_p90'):5.1f}% "
                     f"dR_med={avg('dR_pct_med'):4.1f}% step_med={avg('step_pct_med'):5.2f}% "
                     f"step_p90={avg('step_pct_p90'):6.2f}% step_max_med={avg('step_pct_max'):6.2f}% "
                     f"resid_ratio={avg('resid_ratio_med'):.3f}")
    txt = "\n".join(lines) + "\n"
    (OUT / "summary_text.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print("saved", OUT / "summary_methods.png")


if __name__ == "__main__":
    main()
