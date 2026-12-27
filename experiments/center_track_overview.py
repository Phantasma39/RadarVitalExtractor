"""多文件圆心轨迹总览（小倍数图）。

自动读取输出目录里 `center_track_*.json`（元数据）+ 同名 `.csv`（逐窗轨迹），
把每个文件所选通道的圆心轨迹（相对模板圆心、归一化到 R_t 的百分比）排成一张总览图，
标注门控是否通过、模板残差/覆盖、R_t、圆心/半径偏离的中位与最大值。
轨迹按时间着色；门控通过时主轨迹为模板约束紧档并叠灰叉无约束 LM；
门控未通过时主轨迹本身为无约束 LM。

用法：
    .venv/Scripts/python.exe experiments/center_track_overview.py --out-dir outputs/center_track_batch2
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

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CMAP = plt.get_cmap("viridis")


def _seg_inside(x, y, lim):
    pts = np.array([x, y]).T.reshape(-1, 1, 2)
    segs = np.hstack([pts[:-1], pts[1:]])
    ok = (np.abs(segs[:, 0, 0]) <= lim) & (np.abs(segs[:, 0, 1]) <= lim) & \
         (np.abs(segs[:, 1, 0]) <= lim) & (np.abs(segs[:, 1, 1]) <= lim) & \
         np.isfinite(segs).all(axis=(1, 2))
    return segs, ok


def load_items(out_dir: Path):
    items = []
    for jp in sorted(out_dir.glob("center_track_*.json")):
        m = json.load(open(jp, encoding="utf-8"))
        csv_path = jp.with_suffix(".csv")
        if not csv_path.exists():
            continue
        d = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
        t = np.array([float(r["t_s"]) for r in d])
        Ctx = np.array([float(r["C_ti_x"]) if r["C_ti_x"] else np.nan for r in d])
        Cty = np.array([float(r["C_ti_y"]) if r["C_ti_y"] else np.nan for r in d])
        Rti = np.array([float(r["R_ti"]) if r["R_ti"] else np.nan for r in d])
        Cx = np.array([float(r["C_lm_x"]) if r["C_lm_x"] else np.nan for r in d])
        Cy = np.array([float(r["C_lm_y"]) if r["C_lm_y"] else np.nan for r in d])
        ct_x, ct_y, rt = float(m["Ct_x"]), float(m["Ct_y"]), float(m["Rt"])
        gate = bool(m["gate_pass"])
        dx = (Ctx - ct_x) / rt * 100.0
        dy = (Cty - ct_y) / rt * 100.0
        lx = (Cx - ct_x) / rt * 100.0
        ly = (Cy - ct_y) / rt * 100.0
        dc = np.hypot(dx, dy)
        dr = np.abs(Rti - rt) / rt * 100.0
        items.append(dict(
            file=m["file"], stem=Path(m["file"]).stem, ch=int(m["ch"]), bin=int(m["bin"]),
            ct=(ct_x, ct_y), rt=rt, resid=float(m["template_resid_pct"]),
            cov=float(m["coverage_deg"]), gate=gate, t=t, dx=dx, dy=dy, lx=lx, ly=ly,
            dc=dc, dr=dr,
            dc_med=float(np.nanmedian(dc)) if np.isfinite(dc).any() else np.nan,
            dc_max=float(np.nanmax(dc)) if np.isfinite(dc).any() else np.nan,
            dr_med=float(np.nanmedian(dr)) if np.isfinite(dr).any() else np.nan,
            dc_lm_med=float(np.nanmedian(np.hypot(lx, ly))) if np.isfinite(lx).any() else np.nan,
        ))
    return items


def build_overview(items, out_png: Path, title_extra: str = ""):
    items = sorted(items, key=lambda x: (not x["gate"], x["resid"]))
    n = len(items)
    ncol = 5
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.25 * ncol, 4.75 * nrow + 0.5))
    axes = np.atleast_1d(axes).ravel()
    norm = colors.Normalize(vmin=0, vmax=25.0)

    for ax, it in zip(axes, items):
        t, dx, dy, lx, ly = it["t"], it["dx"], it["dy"], it["lx"], it["ly"]
        obs_max = np.nanmax(np.hypot(dx, dy))
        lim = max(6.0, min(160.0, float(np.ceil(1.22 * obs_max))))
        clipped = obs_max > lim * 1.001

        ax.add_patch(Rectangle((-5, -5), 10, 10, fill=False, ls=":", lw=1.0, color="#1f77b4",
                               alpha=0.9))
        ax.axhline(0, color="#999999", lw=0.5, alpha=0.5)
        ax.axvline(0, color="#999999", lw=0.5, alpha=0.5)

        if it["gate"]:
            segs, ok = _seg_inside(lx, ly, lim)
            segs_o = segs.copy()
            segs_o[~ok] = np.nan
            ax.add_collection(LineCollection(segs_o, colors="#9a9a9a", linewidths=0.7,
                                             alpha=0.65, zorder=3, linestyles="--"))
            m_in = np.isfinite(lx) & np.isfinite(ly) & (np.abs(lx) <= lim) & (np.abs(ly) <= lim)
            ax.scatter(lx[m_in], ly[m_in], marker="x", s=13, color="#8a8a8a", linewidth=0.7,
                       alpha=0.8, zorder=4)

        x, y = (dx, dy) if it["gate"] else (lx, ly)
        segs, ok = _seg_inside(x, y, lim)
        tm = 0.5 * (t[:-1] + t[1:])
        lc = LineCollection(segs[ok], cmap=CMAP, norm=norm, linewidths=2.1, zorder=6,
                            capstyle="round")
        lc.set_array(tm[ok])
        ax.add_collection(lc)
        m_in = np.isfinite(x) & np.isfinite(y) & (np.abs(x) <= lim) & (np.abs(y) <= lim)
        ax.scatter(x[m_in], y[m_in], c=t[m_in], cmap=CMAP, norm=norm, s=13,
                   edgecolor="white", linewidth=0.35, zorder=7)
        if m_in.any():
            idxs = np.where(m_in)[0]
            i0, i1 = idxs[0], idxs[-1]
            ax.scatter([x[i0]], [y[i0]], marker="o", s=55, facecolor="#1b9e77",
                       edgecolor="white", linewidth=0.8, zorder=9)
            ax.scatter([x[i1]], [y[i1]], marker="s", s=48, facecolor="#d95f02",
                       edgecolor="white", linewidth=0.8, zorder=9)
        ax.scatter([0], [0], marker="*", s=120, color="#111111", edgecolor="white",
                   linewidth=0.6, zorder=10)

        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=7.2)
        ax.set_xlabel("$(C_x-C_{t,x})/R_t$ (%)", fontsize=7.6)
        ax.set_ylabel("$(C_y-C_{t,y})/R_t$ (%)", fontsize=7.6)

        tag = "门控通过" if it["gate"] else "门控未通过→仅LM"
        short = it["stem"].replace("adc_data_Raw_", "")
        ax.set_title(f"{short} · bin{it['bin']} ch{it['ch']} · {tag}\n"
                     f"残差 {it['resid']:.1f}% · 覆盖 {it['cov']:.0f}° · "
                     f"$R_t$={it['rt']:.0f}", fontsize=8.3, pad=5)
        stat = (f"dC 中位 {it['dc_med']:.1f}% / 最大 {it['dc_max']:.0f}%"
                if it["gate"] else f"LM dC 中位 {it['dc_lm_med']:.1f}%")
        if it["gate"]:
            stat += f"\n紧档 dR 中位 {it['dr_med']:.1f}%"
        ax.text(0.03, 0.035, stat, transform=ax.transAxes, fontsize=7.2, color="#222222",
                ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.82))
        ax.text(0.97, 0.965, f"尺度 ±{lim:.0f}%" + ("\n(超出截断)" if clipped else ""),
                transform=ax.transAxes, fontsize=6.9, color="#555555", ha="right", va="top")
        ax.grid(alpha=0.2)

    for ax in axes[len(items):]:
        ax.axis("off")

    handles = [
        Line2D([], [], color=CMAP(0.6), lw=2.2, marker="o", ms=4, mfc="white",
               label="主轨迹：门控通过时为模板约束紧档；未通过时为无约束 LM（按时间着色）"),
        Line2D([], [], color="#9a9a9a", ls="--", lw=1.0, marker="x", ms=4,
               label="无约束 LM 圆心（灰叉，仅门控通过的文件显示）"),
        Line2D([], [], color="none", marker="*", mfc="#111111", mec="white", ms=11,
               label="模板圆心 $C_t$ (0,0)"),
        Line2D([], [], color="#1f77b4", ls=":", lw=1.1, label="$\\pm5\\%\\,R_t$ 约束尺度（紧档）"),
        Line2D([], [], color="none", marker="o", mfc="#1b9e77", mec="white", ms=8, label="起点"),
        Line2D([], [], color="none", marker="s", mfc="#d95f02", mec="white", ms=8, label="终点"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.2, frameon=False,
               bbox_to_anchor=(0.5, 0.012))
    fig.suptitle("多文件圆心轨迹总览（4 s 窗 / 0.5 s 步长、43 窗；相对模板圆心、归一化到 $R_t$；"
                 "每格尺度不同，±5% 蓝框为紧约束尺度）" + title_extra,
                 fontsize=12.4, y=0.985)
    fig.subplots_adjust(left=0.045, right=0.99, top=0.925, bottom=0.115, wspace=0.22, hspace=0.42)
    fig.savefig(out_png, dpi=165)
    plt.close(fig)
    print("saved", out_png)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "outputs" / "center_track_plot"))
    ap.add_argument("--out", default="")
    ap.add_argument("--title-extra", default="")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    items = load_items(out_dir)
    if not items:
        raise SystemExit(f"{out_dir} 中没有 center_track_*.json；请先用新版 center_track_plot.py 生成")
    out = Path(args.out) if args.out else out_dir / "overview_center_tracks.png"
    items = build_overview(items, out, args.title_extra)
    for it in items:
        print(f"{it['stem'].replace('adc_data_Raw_', ''):16s} bin{it['bin']} ch{it['ch']:2d} "
              f"gate={'Y' if it['gate'] else 'N'} resid={it['resid']:5.1f}% cov={it['cov']:3.0f}° "
              f"Rt={it['rt']:7.0f} dCmed={it['dc_med']:5.1f}% max={it['dc_max']:6.0f}% "
              f"dRmed={it['dr_med']:5.1f}%")


if __name__ == "__main__":
    main()
