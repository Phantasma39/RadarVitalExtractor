# 启动双流程批处理图形界面（底层为 rebuild/two_pipeline_gui.py）
#
# 用法: python scripts/gui.py
# 旧版 12 通道 GUI（src/radar_project/gui.py）已归档，不再作为主入口。
import os
import sys

import _bootstrap  # noqa: F401  修正控制台编码

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REBUILD = os.path.join(_ROOT, "rebuild")
if _REBUILD not in sys.path:
    sys.path.insert(0, _REBUILD)

import two_pipeline_gui  # noqa: E402

if __name__ == "__main__":
    two_pipeline_gui.main()
