"""批量抽样若干 bin 文件并生成 圆心轨迹图 + 总览。

随机种子缺省取当前 Unix 时间（用户约定：每次抽样种子用当前时间），并记录在
batch_meta.json。每文件调用 center_track_plot.py，最后调用 center_track_overview.py。

用法：
    .venv/Scripts/python.exe experiments/center_track_batch.py --n 10 --out-dir outputs/center_track_batch2
    .venv/Scripts/python.exe experiments/center_track_batch.py --n 10 --seed 1798xxxxxx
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
import datetime
import glob
import json
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import config as cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--out-dir", default=str(_PROJECT_ROOT / "outputs" / "center_track_batch2"))
    ap.add_argument("--center-cm", type=float, default=25.0)
    ap.add_argument("--half-width", type=int, default=3)
    ap.add_argument("--win-s", type=float, default=4.0)
    ap.add_argument("--step-s", type=float, default=0.5)
    args = ap.parse_args()

    seed = args.seed if args.seed >= 0 else int(time.time())
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(p) for p in glob.glob(str(cfg.DATA_DIR / "*.bin")))
    chosen = random.Random(seed).sample(files, min(args.n, len(files)))
    when = datetime.datetime.fromtimestamp(seed).strftime("%Y-%m-%d %H:%M:%S")
    print(f"seed={seed} ({when})  数据文件总数 {len(files)}  抽取 {len(chosen)}")
    for f in chosen:
        print("  -", f.name)
    meta = {"seed": seed, "seed_time": when, "data_dir": str(cfg.DATA_DIR),
            "n": len(chosen), "files": [f.name for f in chosen],
            "center_cm": args.center_cm, "half_width": args.half_width,
            "win_s": args.win_s, "step_s": args.step_s,
            "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(out_dir / "batch_meta.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    py = sys.executable
    ok_list = []
    for i, f in enumerate(chosen, 1):
        t0 = time.time()
        cmd = [py, str(HERE / "center_track_plot.py"), "--file", f.name,
               "--out-dir", str(out_dir), "--center-cm", str(args.center_cm),
               "--half-width", str(args.half_width),
               "--win-s", str(args.win_s), "--step-s", str(args.step_s)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = [ln for ln in r.stdout.splitlines()
                 if ln.startswith(("file=", "约束窗有效", "LM 无约束", "saved"))]
        print(f"[{i}/{len(chosen)}] {f.name} ({time.time() - t0:.1f}s)")
        for ln in lines:
            print("   ", ln)
        if r.returncode != 0:
            print("    失败:", r.stderr[-400:] if r.stderr else r.stdout[-400:])
        else:
            ok_list.append(f.name)
        json.dump({"done": ok_list}, open(out_dir / "batch_progress.json", "w"),
                  ensure_ascii=False)

    print("\n生成总览…")
    r = subprocess.run([py, str(HERE / "center_track_overview.py"), "--out-dir", str(out_dir)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(r.stdout)
    if r.returncode != 0:
        print("overview 失败:", r.stderr[-500:])


if __name__ == "__main__":
    main()
