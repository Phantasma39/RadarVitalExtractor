"""把一批圆心轨迹结果排成对比 PDF（横向页面，便于翻页对比）。

页面 1：抽样信息 + 汇总表 + 分类统计
页面 2：10 文件圆心轨迹总览（overview_center_tracks.png）
页面 3+：每个文件一张完整图（散点拟合 + 圆心轨迹 + 偏离曲线，按门控与残差排序）

用法：
    .venv/Scripts/python.exe experiments/center_track_pdf.py --out-dir outputs/center_track_batch2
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
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PAGE_W, PAGE_H, DPI = 2646, 1600, 160  # 16.54 x 10.0 in, 横向


def short_name(fn: str) -> str:
    return Path(fn).stem.replace("adc_data_Raw_", "")


def load_batch(out_dir: Path):
    meta = json.load(open(out_dir / "batch_meta.json", encoding="utf-8"))
    items = []
    for jp in sorted(out_dir.glob("center_track_*.json")):
        m = json.load(open(jp, encoding="utf-8"))
        items.append(m)
    items.sort(key=lambda x: (not bool(x["gate_pass"]), float(x["template_resid_pct"])))
    return meta, items


def make_summary_page(meta, items, out_png: Path):
    fig = plt.figure(figsize=(PAGE_W / DPI, PAGE_H / DPI), dpi=DPI, facecolor="white")
    n = len(items)
    n_pass = sum(1 for x in items if x["gate_pass"])
    good = [x for x in items if x["gate_pass"] and float(x["dC_ti_med_pct"]) < 15.0]
    drift = [x for x in items if x["gate_pass"] and float(x["dC_ti_med_pct"]) >= 20.0]
    n_fail = n - n_pass

    fig.text(0.035, 0.955, "多文件滑窗圆拟合与圆心轨迹对比（10 个随机文件）",
             fontsize=19, fontweight="bold", color="#111111")
    fig.text(0.035, 0.92,
             f"随机种子 seed={meta['seed']}（{meta['seed_time']}） · 数据：{meta['data_dir']} · "
             f"随机抽取 {meta['n']} 个 bin 文件 · 每文件 25 cm ±{meta['half_width']} bin 候选窗内按 HF 30–100 Hz 去底噪 SNR 选 1 个 bin",
             fontsize=10.2, color="#333333")

    cols = ["#", "文件", "bin", "ch", "模板\n门控", "模板\n残差 %", "覆盖\n°", "R_t",
            "约束\nΔC 中位 %", "约束\nΔC 最大 %", "约束\nΔR 中位 %", "无约束 LM\nΔC 中位 %"]
    rows, status_cells = [], []
    for i, x in enumerate(items, 1):
        gate = bool(x["gate_pass"])
        rows.append([
            str(i), short_name(x["file"]), str(x["bin"]), str(x["ch"]),
            "通过" if gate else "未通过",
            f"{x['template_resid_pct']:.1f}", f"{x['coverage_deg']:.0f}", f"{x['Rt']:.0f}",
            f"{x['dC_ti_med_pct']:.1f}" if gate else "—",
            f"{x['dC_ti_max_pct']:.0f}" if gate else "—",
            f"{x['dR_ti_med_pct']:.1f}" if gate else "—",
            f"{x['dC_lm_med_pct']:.1f}" if float(x["dC_lm_med_pct"]) < 9999 else ">9999",
        ])
        status_cells.append(gate)

    ax = fig.add_axes([0.03, 0.315, 0.94, 0.535])
    ax.axis("off")
    col_w = [0.032, 0.175, 0.048, 0.042, 0.075, 0.068, 0.055, 0.070, 0.095, 0.100, 0.095, 0.105]
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center",
                   colWidths=col_w)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.6)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#b8b8b8")
        cell.set_linewidth(0.7)
        if r == 0:
            cell.set_facecolor("#e8e8e8")
            cell.set_text_props(weight="bold", color="#111111")
            cell.set_height(0.105)
        else:
            cell.set_height(0.082)
            cell.set_facecolor("#ffffff" if r % 2 else "#f6f6f6")
        if c == 4 and r > 0:
            ok = status_cells[r - 1]
            cell.set_text_props(color="#1b6e52" if ok else "#b2182b", weight="bold")

    notes = [
        "方法：",
        "  · 模板圆：全部点（不抽样）以 Kasa / Pratt 两种闭式解为初值做几何 LM，取代价小者；门控要求 模板残差 ≤ 8% 且 角覆盖 ≤ 270°。",
        "  · 滑窗：4 s 窗 / 0.5 s 步长（约 43 窗）；约束为软先验几何 LM，目标 Σ[(|p−c|−R)/(ρ_t R_t)]² + |c−C_t|²/(κ_C R_t)² + (R−R_t)²/(κ_R R_t)²，紧档 κ_C=0.05、κ_R=0.15。",
        "  · 门控未通过：模板圆不可用，不施加约束，直接退回无约束几何 LM（与 template_constrained_study 口径一致）。",
        "统计：",
        f"  · 模板门控通过 {n_pass}/{n}；未通过 {n_fail}/{n}（点云为环/团、模板圆不成立，拟合无意义）。",
        f"  · 门控通过者中，紧约束圆心偏离中位 <15%：{len(good)}/{n_pass}（{', '.join(short_name(x['file']) for x in good) or '无'}）；"
        f"≥20% 仍明显漂移：{len(drift)}/{n_pass}（{', '.join(short_name(x['file']) for x in drift) or '无'}）。",
        "  · 读图：ΔC/ΔR 均为相对模板圆心/半径的百分比；各图为同一口径（左：散点+模板圆+抽稀窗圆弧+圆心轨迹；右上：圆心轨迹放大；右下：偏离幅度随时间，对数轴截断 300%）。",
    ]
    y = 0.285
    for i, line in enumerate(notes):
        bold = line in ("方法：", "统计：")
        fig.text(0.035, y, line, fontsize=9.6 if bold else 9.0,
                 fontweight="bold" if bold else "normal",
                 color="#111111" if bold else "#222222")
        y -= 0.0335 if bold else 0.0295

    fig.savefig(out_png, dpi=DPI, facecolor="white")
    plt.close(fig)
    return out_png


def fit_on_page(img: Image.Image, margin: int = 26, bottom_reserve: int = 0) -> Image.Image:
    page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    img = img.convert("RGB")
    avail_w = PAGE_W - 2 * margin
    avail_h = PAGE_H - 2 * margin - bottom_reserve
    ratio = min(avail_w / img.width, avail_h / img.height)
    nw, nh = int(img.width * ratio), int(img.height * ratio)
    img2 = img.resize((nw, nh), Image.LANCZOS)
    x = (PAGE_W - nw) // 2
    y = margin + (avail_h - nh) // 2
    page.paste(img2, (x, y))
    return page


def add_footer(page: Image.Image, text: str):
    d = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    d.text((34, PAGE_H - 32), text, fill="#666666", font=font)
    return page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "outputs" / "center_track_batch2"))
    ap.add_argument("--out-pdf", default="")
    args = ap.parse_args()
    out_dir = Path(args.out_dir).resolve()
    meta, items = load_batch(out_dir)
    if not items:
        raise SystemExit("没有找到拟合结果；请先运行 center_track_batch.py")
    overview = out_dir / "overview_center_tracks.png"
    if not overview.exists():
        raise SystemExit("缺少 overview_center_tracks.png；请先运行 center_track_overview.py")

    pages = []
    # 文字与表格页直接用 matplotlib 画成同样尺寸页面图
    summary_png = out_dir / "_summary_page.png"
    make_summary_page(meta, items, summary_png)
    pages.append(Image.open(summary_png).convert("RGB"))

    ov = Image.open(overview)
    p = fit_on_page(ov, margin=18)
    add_footer(p, f"Overview · seed={meta['seed']} · {meta['seed_time']}")
    pages.append(p)

    for i, x in enumerate(items, 1):
        png = out_dir / f"center_track_{Path(x['file']).stem}.png"
        if not png.exists():
            continue
        p = fit_on_page(Image.open(png), margin=16, bottom_reserve=40)
        g = "gate PASS" if x["gate_pass"] else "gate FAIL -> LM only"
        add_footer(p, f"{i}/{len(items)} · {x['file']} · bin{x['bin']} ch{x['ch']} · {g} · "
                      f"seed={meta['seed']}")
        pages.append(p)

    out_pdf = Path(args.out_pdf) if args.out_pdf else out_dir / "center_track_10files.pdf"
    pages[0].save(out_pdf, "PDF", save_all=True, append_images=pages[1:],
                  resolution=float(DPI))
    print(f"saved {out_pdf}  pages={len(pages)}  size={out_pdf.stat().st_size/1e6:.2f} MB")
    return out_pdf


if __name__ == "__main__":
    main()
