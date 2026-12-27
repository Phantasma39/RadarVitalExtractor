"""残差分布统计：残差（整段模板圆相对径向残差%）到底有没有必要当门控指标？

数据（已有随机实验输出，不重跑原始 bin）：
  单通道点云：
    - 批次 D：outputs/mimo_dbf_study/mimo_channels.csv  (dc_resid_pct, 240)
    - 批次 C：outputs/constrained_v2_study/gate_channels.csv (template_resid_pct, 240)
    - 批次 E：outputs/pca_circle_fit_study/pca_fit_channels.csv (kind=ch, 240)
    合计 720 条单通道点云
  PCA12 合成点云：
    - 批次 E (kind=pca12, 20) + 批次 F (pc_resid_pct, 20) = 40 条
  有覆盖/弧跨/SNS8 的点云用于相关性图：
    - 批次 C+E 单通道（480）+ 批次 E PCA（20）
    - 批次 E 全部（260）+ 批次 F PCA（20）有 SNR8

输出：outputs/gate_residual_distribution/
  residual_distribution.png   (4 面板：直方图 / CDF / 残差-覆盖 / 残差-SNR8)
  residual_summary.json / residual_summary.txt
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

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "gate_residual_distribution"


def load_csv(p):
    with open(p, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # ---------- 只读残差 ----------
    d_rows = load_csv(ROOT / "outputs/mimo_dbf_study/mimo_channels.csv")
    resid_D = np.array([float(r["dc_resid_pct"]) for r in d_rows if r["dc_resid_pct"] not in ("", None)])

    c_rows = load_csv(ROOT / "outputs/constrained_v2_study/gate_channels.csv")
    resid_C = np.array([float(r["template_resid_pct"]) for r in c_rows])

    e_rows = load_csv(ROOT / "outputs/pca_circle_fit_study/pca_fit_channels.csv")
    resid_E_s = np.array([float(r["resid_pct"]) for r in e_rows if r["kind"] == "ch"])
    resid_E_p = np.array([float(r["resid_pct"]) for r in e_rows if r["kind"] == "pca12"])

    f_rows = load_csv(ROOT / "outputs/phase_demod_study/phase_demod_files.csv")
    resid_F_p = np.array([float(r["pc_resid_pct"]) for r in f_rows])

    single = np.concatenate([resid_D, resid_C, resid_E_s])
    pca = np.concatenate([resid_E_p, resid_F_p])

    # ---------- 有覆盖/弧跨/SNR8 的 ----------
    # 残差-覆盖散点：C + E（单通道 + E PCA）
    cov_x, cov_y, cov_kind = [], [], []
    for r in c_rows:
        try:
            cov_y.append(float(r["coverage_deg"]))
            cov_x.append(float(r["template_resid_pct"]))
            cov_kind.append("single")
        except Exception:
            pass
    for r in e_rows:
        try:
            cov_y.append(float(r["coverage_deg"]))
            cov_x.append(float(r["resid_pct"]))
            cov_kind.append("pca12" if r["kind"] == "pca12" else "single")
        except Exception:
            pass
    cov_x = np.array(cov_x); cov_y = np.array(cov_y); cov_kind = np.array(cov_kind)

    # 残差-SNR8 散点：E（单通道+PCA）+ F（PCA）
    snr_x, snr_y, snr_kind = [], [], []
    for r in e_rows:
        try:
            snr_x.append(float(r["resid_pct"])); snr_y.append(float(r["snr8_db"]))
            snr_kind.append("pca12" if r["kind"] == "pca12" else "single")
        except Exception:
            pass
    for r in f_rows:
        try:
            snr_x.append(float(r["pc_resid_pct"])); snr_y.append(float(r["pc_snr8_db"]))
            snr_kind.append("pca12")
        except Exception:
            pass
    snr_x = np.array(snr_x); snr_y = np.array(snr_y); snr_kind = np.array(snr_kind)

    # ---------- 统计 ----------
    def desc(x):
        return {
            "n": int(len(x)),
            "min": float(np.min(x)), "p10": float(np.percentile(x, 10)),
            "p25": float(np.percentile(x, 25)), "median": float(np.median(x)),
            "p75": float(np.percentile(x, 75)), "p90": float(np.percentile(x, 90)),
            "max": float(np.max(x)),
            "frac_le_4": float(np.mean(x <= 4) * 100),
            "frac_le_8": float(np.mean(x <= 8) * 100),
            "frac_le_12": float(np.mean(x <= 12) * 100),
            "frac_le_20": float(np.mean(x <= 20) * 100),
        }
    stats_out = {
        "residual_definition": "RMS(|p-c|-R) / R * 100% on all 25 s points (Kasa/Pratt init -> geometric LM)",
        "single_channel_all_720": desc(single),
        "single_channel_by_batch": {"D_240": desc(resid_D), "C_240": desc(resid_C), "E_240": desc(resid_E_s)},
        "pca12_all_40": desc(pca),
        "pca12_by_batch": {"E_20": desc(resid_E_p), "F_20": desc(resid_F_p)},
    }
    # 残差与覆盖的列联/关系
    gate3 = (cov_x <= 8) & (cov_y <= 270)
    high_res = cov_x > 8
    stats_out["coverage_relation"] = {
        "n_with_cov_arc": int(len(cov_x)),
        "among_resid_gt8_n": int(high_res.sum()),
        "among_resid_gt8_cov_gt270": int((high_res & (cov_y > 270)).sum()),
        "among_resid_gt8_cov_gt270_pct": float((high_res & (cov_y > 270)).sum() / max(high_res.sum(), 1) * 100),
        "resid_le8_but_cov_gt270_n": int(((cov_x <= 8) & (cov_y > 270)).sum()),
        "pearson_resid_cov": float(np.corrcoef(cov_x, cov_y)[0, 1]),
        "spearman_resid_cov": float(stats.spearmanr(cov_x, cov_y).statistic),
    }
    # 残差与 SNR8 的关系
    for name, mask in [("single", snr_kind == "single"), ("pca12", snr_kind == "pca12"), ("all", np.ones_like(snr_kind, bool))]:
        x, y = snr_x[mask], snr_y[mask]
        if len(x) > 3:
            stats_out[f"resid_vs_snr8_{name}"] = {
                "n": int(len(x)),
                "pearson": float(np.corrcoef(x, y)[0, 1]),
                "spearman": float(stats.spearmanr(x, y).statistic),
                "med_snr_resid_le8": float(np.median(y[x <= 8])) if (x <= 8).any() else None,
                "med_snr_resid_gt8": float(np.median(y[x > 8])) if (x > 8).any() else None,
                "n_resid_le8": int((x <= 8).sum()), "n_resid_gt8": int((x > 8).sum()),
            }

    with open(OUT / "residual_summary.json", "w", encoding="utf-8") as fh:
        json.dump(stats_out, fh, ensure_ascii=False, indent=2)
    with open(OUT / "residual_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(json.dumps(stats_out, ensure_ascii=False, indent=2))
    print(json.dumps(stats_out, ensure_ascii=False, indent=2))

    # ---------- 图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), constrained_layout=True)

    # (a) 直方图（按每组占比归一化）
    ax = axes[0, 0]
    bins = np.arange(0, 62, 2)
    ax.hist(single, bins=bins, weights=np.full(len(single), 100.0 / len(single)),
            color="#8a8a8a", alpha=0.55, edgecolor="white", lw=0.5, label=f"单通道点云 (n={len(single)})")
    ax.hist(pca, bins=bins, weights=np.full(len(pca), 100.0 / len(pca)),
            color="#1f77b4", alpha=0.55, edgecolor="white", lw=0.5, label=f"PCA12 合成点云 (n={len(pca)})")
    ax.axvline(8, color="#d62728", ls="--", lw=1.5)
    ax.text(8.6, ax.get_ylim()[1] * 0.93, "门槛 8%", color="#d62728", fontsize=10)
    ax.axvline(np.median(single), color="#444444", ls=":", lw=1.3)
    ax.axvline(np.median(pca), color="#1f77b4", ls=":", lw=1.3)
    ax.set_xlabel("整段圆拟合相对残差 (%)")
    ax.set_ylabel("组内占比 (% / 2% bin)")
    ax.set_title(f"残差分布直方图（单通道中位 {np.median(single):.1f}%，PCA 中位 {np.median(pca):.1f}%）", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)
    ax.set_xlim(0, 60)

    # (b) CDF
    ax = axes[0, 1]
    for x, col, lab in [(single, "#555555", "单通道 720 条"), (pca, "#1f77b4", "PCA12 40 条")]:
        xs = np.sort(x)
        cdf = np.arange(1, len(xs) + 1) / len(xs) * 100
        ax.step(xs, cdf, where="post", color=col, lw=1.8, label=lab)
    ax.axhline(100, color="none")
    ax.axvline(8, color="#d62728", ls="--", lw=1.5)
    f_s = np.mean(single <= 8) * 100; f_p = np.mean(pca <= 8) * 100
    ax.scatter([8, 8], [f_s, f_p], color=["#555555", "#1f77b4"], zorder=5, s=40)
    ax.annotate(f"8% → 单通道 {f_s:.1f}%\n        PCA {f_p:.1f}%", xy=(8, f_s), xytext=(18, 45),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1), fontsize=9, color="#d62728")
    ax.set_xlim(0, 60); ax.set_ylim(0, 102)
    ax.set_xlabel("残差阈值 (%)"); ax.set_ylabel("累积占比 (%)")
    ax.set_title("CDF：阈值 8% 只留下约 1/3 单通道点云（分布连续、无自然断点）", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="lower right")

    # (c) 残差 vs 角覆盖
    ax = axes[1, 0]
    ms = cov_kind == "single"; mp = cov_kind == "pca12"
    ax.scatter(cov_x[ms], cov_y[ms], s=14, alpha=0.35, color="#7a7a7a", edgecolors="none", label="单通道点云")
    ax.scatter(cov_x[mp], cov_y[mp], s=32, alpha=0.85, color="#1f77b4", edgecolors="white", lw=0.4, label="PCA12 点云")
    ax.axvline(8, color="#d62728", ls="--", lw=1.3)
    ax.axhline(270, color="#d62728", ls="--", lw=1.3)
    ax.text(9, 335, "残差≤8%\n且 覆盖≤270°\n=门控区", fontsize=8, color="#d62728")
    ax.set_xlim(0, 60); ax.set_ylim(0, 370)
    ax.set_xlabel("残差 (%)"); ax.set_ylabel("角覆盖 (°)")
    r = stats_out["coverage_relation"]
    ax.set_title(f"残差 vs 角覆盖（n={len(cov_x)}）：ρ={r['pearson_resid_cov']:.2f}；"
                 f"残差>8% 中 {r['among_resid_gt8_cov_gt270_pct']:.0f}% 同时覆盖>270°", fontsize=9.5)
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="lower right")

    # (d) 残差 vs SNR8
    ax = axes[1, 1]
    ms = snr_kind == "single"; mp = snr_kind == "pca12"
    ax.scatter(snr_x[ms], snr_y[ms], s=14, alpha=0.35, color="#7a7a7a", edgecolors="none", label="单通道点云")
    ax.scatter(snr_x[mp], snr_y[mp], s=32, alpha=0.85, color="#1f77b4", edgecolors="white", lw=0.4, label="PCA12 点云")
    ax.axvline(8, color="#d62728", ls="--", lw=1.3)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    for nm, mm, col in [("single", ms, "#555555"), ("pca12", mp, "#1f77b4")]:
        s = stats_out.get(f"resid_vs_snr8_{nm}")
        if s:
            ax.text(0.99, 0.97 if nm == "single" else 0.87,
                    f"{nm}: Spearman ρ={s['spearman']:.2f}, n={s['n']}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=col)
    ax.set_xlim(0, 60); ax.set_ylim(-10, 72)
    ax.set_xlabel("残差 (%)"); ax.set_ylabel("解缠 SNR8 (dB)")
    ax.set_title("残差 vs 解缠 SNR8：残差高≠波形差，低残差也有 SNR8≈0", fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(f"整段圆拟合相对残差分布与门控必要性检验（单通道 {len(single)} 条 + PCA12 {len(pca)} 条；阈值线 8%）", fontsize=13)
    fig.savefig(OUT / "residual_distribution.png", dpi=150)
    plt.close(fig)
    print("saved", OUT / "residual_distribution.png")


if __name__ == "__main__":
    main()
