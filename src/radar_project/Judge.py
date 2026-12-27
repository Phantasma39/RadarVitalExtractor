"""兼容旧包入口：Judge 已迁到 `rebuild/judge.py`（新主工具使用）。

保留本文件是为了让 `from radar_project.Judge import judge_channel` /
`from radar_project import ...` 等旧代码继续可用；实现只有一份，在 rebuild 里。
"""
from __future__ import annotations

import sys
from pathlib import Path

_REBUILD = Path(__file__).resolve().parents[2] / "rebuild"
if str(_REBUILD) not in sys.path:
    sys.path.insert(0, str(_REBUILD))

from judge import find_model_file, judge_channel, load_models  # noqa: E402,F401
