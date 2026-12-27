# 单文件双流程处理（主工具的命令行入口；底层调用 rebuild/pipeline_core.py）。
#
# 用法:
#   python scripts/run.py <bin文件> [输出目录] [低截止Hz] [高截止Hz]
#   python scripts/run.py data/TEST.bin
#   python scripts/run.py data/TEST.bin my_output 0.8 2.0     # 只看心跳频带
#
# 不带参数时: 列出 data/ 下可用的 .bin 文件（不会自动开跑）。
# 输出结构与批处理工具一致：<输出目录>/<文件名>/ 下含 summary.csv、未拟合/、神经网络拟合/。
import sys
from pathlib import Path

import _bootstrap  # noqa: F401  修正控制台编码

ROOT = Path(__file__).resolve().parent.parent
REBUILD = ROOT / "rebuild"
if str(REBUILD) not in sys.path:
    sys.path.insert(0, str(REBUILD))

import pipeline_core as pc  # noqa: E402

USAGE = """用法:
  python scripts/run.py <bin文件> [输出目录] [低截止Hz] [高截止Hz]

示例:
  python scripts/run.py data/TEST.bin
  python scripts/run.py data/TEST.bin output_test
  python scripts/run.py data/TEST.bin output_test 0.8 2.0   # 自定义带通

默认带通: 0.4 - 20 Hz；输出: <输出目录>/<文件名>/（未拟合/ + 神经网络拟合/）
"""


def main(argv):
    if len(argv) < 2:
        print(USAGE)
        bins = sorted((ROOT / "data").glob("*.bin")) if (ROOT / "data").is_dir() else []
        if bins:
            print("data/ 目录下可用的 .bin 文件:")
            for b in bins:
                print(f"  data/{b.name}   ({b.stat().st_size / 1024 / 1024:.0f} MB)")
        else:
            print("data/ 目录下没有找到 .bin 文件。")
        return 0

    file_path = Path(argv[1])
    if not file_path.is_absolute():
        # 先按当前目录找，再按仓库根目录找
        if not file_path.exists():
            cand = ROOT / file_path
            if cand.exists():
                file_path = cand
    if not file_path.exists():
        print(f"错误: 文件不存在 - {file_path}")
        return 1

    output_root = argv[2] if len(argv) >= 3 else "output"
    lowcut = float(argv[3]) if len(argv) >= 4 else pc.DEFAULT_BAND[0]
    highcut = float(argv[4]) if len(argv) >= 5 else pc.DEFAULT_BAND[1]
    try:
        band = pc.check_band(lowcut, highcut)
    except ValueError as e:
        print(f"错误: {e}")
        return 2

    print(f"输入      : {file_path}")
    print(f"输出根目录: {output_root}")
    print(f"带通      : {band[0]:g} - {band[1]:g} Hz")
    print()

    try:
        model_path = pc.find_nn_model()
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return 1
    pc.worker_init(model_path)

    row = pc.process_file(dict(path=str(file_path), out_dir=str(output_root),
                               do1=True, do2=True, band=band, out_stem=file_path.stem))
    if row.get("status") != "ok":
        print(f"处理失败: {row.get('error', '未知错误')}")
        return 1

    print(f"选门 bin  : {row.get('bin')}    样本数: {row.get('n_samples')}    "
          f"SNR8: {row.get('snr8_db')} dB    周期度: {row.get('periodicity')}")
    print(f"流程 1    : prob={row.get('prob_no_template')}  good={row.get('good_no_template')}  "
          f"-> {row.get('csv_no_template')}")
    print(f"流程 2    : prob={row.get('prob_nn')}  good={row.get('good_nn')}  "
          f"beats={row.get('n_beats')}  -> {row.get('csv_nn')}")
    print(f"输出目录  : {Path(output_root) / file_path.stem}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except KeyboardInterrupt:
        print("\n已中断。")
        sys.exit(130)
