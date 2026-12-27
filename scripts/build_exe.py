# 兼容旧打包入口：现在统一打包双流程批处理工具 RadarBatchTool。
#
# 用法与产物见 scripts/build_batch_exe.py：
#   python scripts/build_exe.py                -> dist/RadarBatchTool/RadarBatchTool.exe
#   python scripts/build_exe.py --onefile      -> dist/RadarBatchTool.exe
# 旧版 12 通道 GUI（RadarVitalExtractor）及其 packaging/radar_gui.spec 已归档。
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_batch_exe  # noqa: E402

if __name__ == "__main__":
    print("提示: scripts/build_exe.py 已转调 scripts/build_batch_exe.py（产物 RadarBatchTool）。")
    sys.exit(build_batch_exe.main(sys.argv[1:]))
