# 兼容旧入口：单文件处理，现在转调 scripts/run.py（双流程管线）。
#
# 用法:
#   python scripts/main.py <bin文件路径> [输出目录] [低截止Hz] [高截止Hz]
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run import main as run_main  # noqa: E402

if __name__ == "__main__":
    try:
        sys.exit(run_main(sys.argv))
    except KeyboardInterrupt:
        print("\n已中断。")
        sys.exit(130)
