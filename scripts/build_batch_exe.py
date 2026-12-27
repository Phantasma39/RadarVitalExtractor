# 把最新双流程批处理工具（rebuild/two_pipeline_gui.py）打包成 exe（Windows）。
#
# 用法（在仓库根目录）:
#     python scripts/build_batch_exe.py                 # 目录版（启动快，推荐）
#     python scripts/build_batch_exe.py --onefile       # 单文件版
#     python scripts/build_batch_exe.py --clean         # 先清掉旧产物再打包
#     python scripts/build_batch_exe.py --console       # 保留控制台窗口（方便看报错）
#
# 产物:
#     dist/RadarBatchTool/RadarBatchTool.exe   （目录版，_internal/ 需与 exe 放在一起）
#     dist/RadarBatchTool.exe                  （单文件版，--onefile）
#
# 打包配置: packaging/radar_batch_gui.spec；神经网络模型从 models/mlp_model.joblib 带入。
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = os.path.join(ROOT, "packaging", "radar_batch_gui.spec")
NAME = "RadarBatchTool"


def check_pyinstaller():
    try:
        import PyInstaller
        return PyInstaller.__version__
    except ImportError:
        return None


def main(argv):
    onefile = "--onefile" in argv
    clean = "--clean" in argv
    console = "--console" in argv

    ver = check_pyinstaller()
    if ver is None:
        print("错误: 没有安装 PyInstaller。请先执行: pip install pyinstaller")
        return 1
    print(f"PyInstaller 版本: {ver}")

    if not os.path.isfile(SPEC):
        print(f"错误: 找不到 spec 文件 {SPEC}")
        return 1

    model = os.path.join(ROOT, "models", "mlp_model.joblib")
    if not os.path.isfile(model):
        print(f"错误: 找不到神经网络模型 {model}")
        return 1

    if clean:
        for d in ("build", "dist"):
            p = os.path.join(ROOT, d)
            if os.path.isdir(p):
                print(f"清理 {p}")
                shutil.rmtree(p, ignore_errors=True)

    env = dict(os.environ)
    env["RADAR_ONEFILE"] = "1" if onefile else "0"
    env["RADAR_CONSOLE"] = "1" if console else "0"

    args = [sys.executable, "-m", "PyInstaller", "--noconfirm",
            "--distpath", os.path.join(ROOT, "dist"),
            "--workpath", os.path.join(ROOT, "build", "radar_batch"),
            SPEC]

    print("=" * 70)
    print("开始打包 RadarBatchTool" + ("（单文件）" if onefile else "（目录版）"))
    print("=" * 70)

    r = subprocess.run(args, cwd=ROOT, env=env)
    if r.returncode != 0:
        print(f"\n打包失败，退出码 {r.returncode}")
        return r.returncode

    suffix = ".exe" if os.name == "nt" else ""
    if onefile:
        exe = os.path.join(ROOT, "dist", NAME + suffix)
    else:
        exe = os.path.join(ROOT, "dist", NAME, NAME + suffix)

    print()
    print("=" * 70)
    print("打包完成")
    print("=" * 70)
    print(f"  可执行文件: {exe}")
    print(f"  存在: {os.path.isfile(exe)}")
    if not onefile:
        print(f"  注意: {NAME}/_internal/ 必须和 exe 放在同一目录，不能只拷 exe。")
    print()
    print("  自检: RadarBatchTool.exe --selftest")
    print("  CLI : RadarBatchTool.exe --cli <输入文件夹> <输出文件夹>")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
