# 批量处理整个文件夹（统一走 rebuild/two_pipeline_gui.py 的 CLI 双流程管线）。
#
# 用法:
#   python scripts/Batch_process.py <数据文件夹> [输出目录] [--workers N] [--no-template] [--no-nn] [--lo 0.4] [--hi 20]
#
# 输出结构与 rebuild/two_pipeline_gui.py --cli 一致：
#   <输出目录>/<文件名>/ 下含 summary.csv、未拟合/、神经网络拟合/；
#   <输出目录>/summary.csv 为全局汇总。单个文件失败不会中断整批，有失败时退出码为 1。
import os
import sys

import _bootstrap  # noqa: F401  修正控制台编码

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REBUILD = os.path.join(_ROOT, "rebuild")
if _REBUILD not in sys.path:
    sys.path.insert(0, _REBUILD)

import two_pipeline_gui as gui  # noqa: E402

USAGE = """用法:
  python scripts/Batch_process.py <数据文件夹> [输出目录] [--workers N] [--no-template] [--no-nn] [--lo 0.4] [--hi 20]

示例:
  python scripts/Batch_process.py G:/data_summer/腕部 output_batch --workers 2
  python scripts/Batch_process.py G:/data_summer/腕部 output_batch --no-nn
"""


def main(argv):
    if len(argv) < 2:
        print(USAGE)
        return 1
    data_folder = argv[1]
    if not os.path.isdir(data_folder):
        print(f"错误: 数据文件夹不存在 - {data_folder}")
        print(USAGE)
        return 1
    if len(argv) >= 3 and not argv[2].startswith("-"):
        out_dir = argv[2]
        extra = argv[3:]
    else:
        out_dir = "output_batch"
        extra = argv[2:]
    print(f"输入文件夹: {data_folder}")
    print(f"输出文件夹: {out_dir}")
    return gui.cli_main([data_folder, out_dir] + list(extra))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
