"""双流程批处理工具（Tkinter GUI + 命令行）。

输出结构（每个 .bin 一个文件夹；跨文件夹重名时文件夹名加 {文件夹名}__ 前缀）：
  {输出目录}/{stem}/
    summary.csv                       该文件指标行（CSV/SVG 路径相对本文件夹）
    未拟合/{stem}_prob_{xx}.csv/.svg   流程 1（MIMO/PCA + 静态圆去直流 + 相位解缠 → 带通）
    神经网络拟合/
        index.csv                     逐搏索引（beat_csv/beat_svg 相对本文件夹）
        逐搏_csv/{stem}_beat_001.csv …
        逐搏_svg/{stem}_beat_001.svg …
        整段合成/{stem}_nn_prob_{xx}.csv/.svg   流程 2（神经网络模板拟合，整段合成）
  {输出目录}/summary.csv              全部文件汇总（路径列相对输出目录，如 {stem}/未拟合/...）

GUI:  python src/two_pipeline_gui.py
CLI:  python src/two_pipeline_gui.py --cli <输入文件夹...> <输出文件夹> [--workers 4] [--no-template] [--no-nn]
CSV :  python src/two_pipeline_gui.py --filter-csv <CSV文件夹...> [--lo 0.4] [--hi 20]
自检:  python src/two_pipeline_gui.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

# 本文件位于 {仓库根}/src/；_HERE=src（主模块目录），_ROOT=仓库根
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_ROOT = _HERE.parent

import pipeline_core as pc


# ---------------- 批处理执行 ----------------
def write_summary(out_dir: Path, rows: list[dict]):
    pc.write_summary(out_dir, rows)


def list_bin_files(input_dir: Path) -> list[Path]:
    return sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".bin"],
                  key=lambda p: p.name.lower())


def list_bin_entries(folders: list[Path]) -> list[dict]:
    """从多个文件夹收集 .bin；不同文件夹重名时用 {文件夹名}__{原名} 作为输出 stem 防覆盖。"""
    raw = []
    seen_folders = set()
    for folder in folders:
        folder = Path(folder)
        key = os.path.normcase(os.path.normpath(str(folder)))
        if key in seen_folders:
            continue
        seen_folders.add(key)
        for p in list_bin_files(folder):
            raw.append((folder, p))
    stem_counts = {}
    for _, p in raw:
        k = p.stem.lower()
        stem_counts[k] = stem_counts.get(k, 0) + 1
    used = set()
    entries = []
    for folder, p in raw:
        if stem_counts[p.stem.lower()] > 1:
            base = f"{folder.name}__{p.stem}"
            out_stem = base
            k = 2
            while out_stem.lower() in used:
                out_stem = f"{base}_{k}"
                k += 1
            used.add(out_stem.lower())
            label = f"{folder.name}/{p.name}"
        else:
            out_stem = p.stem
            used.add(out_stem.lower())
            label = f"{folder.name}/{p.name}" if len(folders) > 1 else p.name
        entries.append(dict(path=p, folder=folder, out_stem=out_stem, label=label))
    return entries


def run_batch(input_dir: Path | list[Path], out_dir: Path, files: list,
              workers: int, do1: bool, do2: bool, ui_queue=None, cancel_event=None,
              cli=False, band=(0.4, 20.0)) -> dict:
    """执行批处理（files 可为 Path 列表或 list_bin_entries 的 dict 列表）。
    ui_queue 收到 ('log'|'progress'|'done', ...) 消息。"""
    lo, hi = pc.check_band(*band)
    if not (do1 or do2):
        raise ValueError("至少选择一条处理流程（do1 或 do2）")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = pc.find_nn_model() if do2 else None
    entries = []
    for f in files:
        if isinstance(f, dict):
            entries.append(dict(f))
        else:
            p = Path(f)
            entries.append(dict(path=p, folder=p.parent, out_stem=p.stem, label=p.name))
    total = len(entries)
    rows = []
    write_summary(out_dir, [pc.globalize_row(r) for r in rows])

    def emit(msg):
        if ui_queue is not None:
            ui_queue.put(msg)
        elif cli:
            if msg[0] == "log":
                print(msg[1], flush=True)
            elif msg[0] == "progress":
                _, d, t, rem, last = msg
                eta = "--:--" if rem is None else f"{int(rem // 60):02d}:{int(rem % 60):02d}"
                print(f"PROGRESS {d}/{t} ETA {eta} last={last}", flush=True)
            elif msg[0] == "done":
                print(f"DONE cancelled={msg[1]} ok={msg[2]} err={msg[3]} out={msg[4]}", flush=True)

    t0 = time.time()
    done = ok_n = err_n = 0
    pending = deque(entries)
    futures = {}
    cancelled = False
    workers = max(1, int(workers))
    executor = ProcessPoolExecutor(max_workers=workers, initializer=pc.worker_init,
                                   initargs=(model_path,))
    try:
        while pending or futures:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
            while (pending and not cancelled and len(futures) < workers * 2):
                entry = pending.popleft()
                path = Path(entry["path"])
                job = dict(path=str(path), out_dir=str(out_dir), do1=do1, do2=do2,
                           band=[lo, hi], out_stem=entry.get("out_stem") or path.stem)
                futures[executor.submit(pc.process_file, job)] = entry
            if not futures:
                break
            done_set, _ = wait(list(futures.keys()), timeout=0.3, return_when=FIRST_COMPLETED)
            for fut in done_set:
                entry = futures.pop(fut)
                path = Path(entry["path"])
                label = entry.get("label") or path.name
                try:
                    row = fut.result()
                except Exception as e:  # noqa: BLE001
                    row = {k: "" for k in pc.SUMMARY_FIELDS}
                    row.update(file=path.name, stem=entry.get("out_stem") or path.stem,
                               status="error", error=f"{type(e).__name__}: {e}",
                               source_dir=str(path.parent), _sec="")
                rows.append(row)
                done += 1
                if row.get("status") == "ok":
                    ok_n += 1
                else:
                    err_n += 1
                write_summary(out_dir, [pc.globalize_row(r) for r in rows])
                extra = []
                if do1 and row.get("prob_no_template") != "":
                    extra.append(f"流程1 prob={row['prob_no_template']} good={row['good_no_template']}")
                if do2 and row.get("prob_nn") != "":
                    extra.append(f"流程2 prob={row['prob_nn']} good={row['good_nn']} beats={row.get('n_beats','')}")
                if row.get("status") == "ok":
                    emit(("log", f"[{done}/{total}] {label}  成功  {row.get('_sec','?')}s  " + "  ".join(extra)))
                else:
                    emit(("log", f"[{done}/{total}] {label}  失败: {row.get('error','')}"))
                elapsed = time.time() - t0
                remain = (elapsed / done) * (total - done) if done > 0 else None
                emit(("progress", done, total, remain, label))
            if cancelled:
                break
        if cancelled and futures:
            # 已提交的由 shutdown 取消排队项、等正在跑的完成；成功结果仍补进 summary
            try:
                executor.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
            for fut, entry in list(futures.items()):
                if fut.cancelled():
                    continue
                try:
                    row = fut.result()
                except Exception:
                    continue
                lab = entry.get("label") or Path(entry["path"]).name
                rows.append(row)
                done += 1
                if row.get("status") == "ok":
                    ok_n += 1
                else:
                    err_n += 1
                write_summary(out_dir, [pc.globalize_row(r) for r in rows])
                emit(("log", f"[{done}/{total}] {lab}  取消前已跑完  {row.get('_sec','?')}s"))
            futures.clear()
    finally:
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            pass
    if cancelled:
        emit(("log", f"已取消：完成 {done}/{total}，其余未处理；已完成部分结果已保存。"))
    emit(("done", cancelled, ok_n, err_n, str(out_dir)))
    return dict(done=done, total=total, ok=ok_n, error=err_n, cancelled=cancelled)


# ---------------- CSV 批量滤波 ----------------
def list_waveform_csvs(csv_dir: Path, out_name: str = "filtered_csv") -> list[Path]:
    """递归列出文件夹下可直接滤波的两列波形 CSV。

    跳过：summary.csv / index.csv（不是两列数值）、out_name 目录（避免把滤波结果再滤一遍）。
    新输出结构是 每个 .bin 一个文件夹，波形 CSV 嵌在 未拟合/、神经网络拟合/整段合成/
    逐搏_csv/ 下，所以必须递归扫描。返回按相对路径排序。
    """
    root = Path(csv_dir)
    files = []
    for p in sorted(root.rglob("*"), key=lambda x: str(x.relative_to(root)).lower()):
        if not p.is_file() or p.suffix.lower() != ".csv":
            continue
        if p.name.lower() in ("summary.csv", "index.csv"):
            continue
        rel_parts = p.relative_to(root).parts[:-1]
        if any(part.lower() == out_name.lower() for part in rel_parts):
            continue
        try:
            if pc._csv_data_start(p) is None:
                continue
        except Exception:
            continue
        files.append(p)
    return files


def run_csv_filter_batch(csv_dir: Path | list[Path], band=(0.4, 20.0), out_name: str = "filtered_csv",
                         ui_queue=None, cancel_event=None, cli=False) -> dict:
    """递归扫描一个或多个文件夹下所有波形 CSV，做带通并镜像目录写到各文件夹的 out_name/ 子文件夹。"""
    lo, hi = pc.check_band(*band)
    src_dirs = csv_dir if isinstance(csv_dir, (list, tuple)) else [csv_dir]
    dirs, seen = [], set()
    for d in src_dirs:
        d = Path(d)
        key = os.path.normcase(os.path.normpath(str(d)))
        if key in seen:
            continue
        seen.add(key)
        dirs.append(d)
    plans = []
    total = 0
    for d in dirs:
        files = list_waveform_csvs(d)
        plans.append((d, d / out_name, files))
        total += len(files)
    for _, out_dir, _ in plans:
        out_dir.mkdir(parents=True, exist_ok=True)
    multi = len(plans) > 1
    done = ok_n = err_n = 0
    cancelled = False

    def emit(msg):
        if ui_queue is not None:
            ui_queue.put(msg)
        elif cli:
            if msg[0] == "log":
                print(msg[1], flush=True)
            elif msg[0] == "progress":
                _, d, t, rem, last = msg
                eta = "--:--" if rem is None else f"{int(rem // 60):02d}:{int(rem % 60):02d}"
                print(f"PROGRESS {d}/{t} ETA {eta} last={last}", flush=True)
            elif msg[0] == "done":
                print(f"DONE cancelled={msg[1]} ok={msg[2]} err={msg[3]} out={msg[4]}", flush=True)

    for d, _, files in plans:
        emit(("log", f"CSV 批量滤波：{d}  找到 {len(files)} 个波形 CSV  带通 {lo:g}–{hi:g} Hz"))
    t0 = time.time()
    for d, out_dir, files in plans:
        for p in files:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            rel = p.relative_to(d)
            dst = out_dir / rel.parent / f"{p.stem}_filt_{lo:g}-{hi:g}Hz.csv"
            label = f"{d.name}/{rel.as_posix()}" if multi else rel.as_posix()
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                n = pc.filter_waveform_csv(p, dst, lo, hi)
                ok_n += 1
                emit(("log", f"[{done + 1}/{total}] OK  {label} → {dst.relative_to(out_dir).as_posix()}  ({n} 点)"))
            except Exception as e:  # noqa: BLE001
                err_n += 1
                emit(("log", f"[{done + 1}/{total}] 失败  {label}: {type(e).__name__}: {e}"))
            done += 1
            elapsed = time.time() - t0
            remain = (elapsed / done) * (total - done) if done > 0 else None
            emit(("progress", done, total, remain, label))
        if cancelled:
            break
    if cancelled:
        emit(("log", f"已取消：完成 {done}/{total}，其余未处理；已滤波结果已保存。"))
    if multi:
        out_summary = f"{len(plans)} 个文件夹各自的 {out_name}/ 子文件夹"
        emit(("log", "输出：" + "；".join(str(d / out_name) for d, _, _ in plans)))
    else:
        out_summary = str(plans[0][1]) if plans else str(csv_dir)
    emit(("done", cancelled, ok_n, err_n, out_summary))
    return dict(done=done, total=total, ok=ok_n, error=err_n, cancelled=cancelled)


# ---------------- GUI ----------------
def launch_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    class App:
        def __init__(self, root):
            self.root = root
            root.title("雷达脉搏波双流程批处理")
            root.geometry("980x860")
            root.minsize(900, 760)
            self.q = queue.Queue()
            self.running = False
            self.cancel_event = None
            self.thread = None
            self.out_dir = None
            self.out_dirs = []

            frm = ttk.Frame(root, padding=10)
            frm.pack(fill="both", expand=True)

            # 数据文件夹（可多个）
            inf = ttk.LabelFrame(frm, text="数据文件夹（可多选，里面直接放 .bin）", padding=6)
            inf.pack(fill="x", pady=(0, 6))
            row = ttk.Frame(inf); row.pack(fill="x")
            ttk.Button(row, text="添加文件夹…", command=self.add_in_folder).pack(side="left")
            ttk.Button(row, text="移除选中", command=lambda: self.remove_list(self.lb_in)).pack(side="left", padx=4)
            ttk.Button(row, text="清空", command=lambda: self.clear_list(self.lb_in)).pack(side="left")
            ttk.Label(row, text="可重复点击添加多个；所有文件夹一起批处理，结果写到同一个输出文件夹",
                      foreground="#666", font=("", 8)).pack(side="left", padx=8)
            lrow = ttk.Frame(inf); lrow.pack(fill="x", pady=(4, 0))
            self.lb_in = tk.Listbox(lrow, height=3, selectmode="extended", exportselection=False,
                                    activestyle="none")
            sb1 = ttk.Scrollbar(lrow, command=self.lb_in.yview)
            self.lb_in.configure(yscrollcommand=sb1.set)
            sb1.pack(side="right", fill="y")
            self.lb_in.pack(side="left", fill="x", expand=True)

            # 输出文件夹
            row = ttk.Frame(frm); row.pack(fill="x", pady=(0, 8))
            ttk.Label(row, text="输出文件夹：", width=12).pack(side="left")
            self.var_out = tk.StringVar()
            ttk.Entry(row, textvariable=self.var_out).pack(side="left", fill="x", expand=True, padx=4)
            ttk.Button(row, text="浏览…", command=self.pick_out).pack(side="left")

            # 带通滤波范围
            bandf = ttk.LabelFrame(frm, text="带通滤波范围（Hz，流程 1 / 流程 2 / CSV 批量滤波共用）", padding=6)
            bandf.pack(fill="x", pady=(0, 8))
            row = ttk.Frame(bandf); row.pack(fill="x")
            ttk.Label(row, text="低截止：").pack(side="left")
            self.var_lo = tk.StringVar(value="0.4")
            ttk.Entry(row, textvariable=self.var_lo, width=8).pack(side="left", padx=(0, 14))
            ttk.Label(row, text="高截止：").pack(side="left")
            self.var_hi = tk.StringVar(value="20")
            ttk.Entry(row, textvariable=self.var_hi, width=8).pack(side="left", padx=(0, 14))
            ttk.Label(row, text="3 阶 Butterworth 零相位带通（0 < 低 < 高 < 125 Hz，默认 0.4–20 Hz）",
                      foreground="#666").pack(side="left")
            ttk.Label(bandf, text="流程 2：网络按 0.4–20 Hz 训练，改范围可能影响拟合效果；检主波峰会自动用 0.6–4 Hz 与所设范围求交集。",
                      foreground="#666", font=("", 8)).pack(anchor="w", pady=(3, 0))

            # 选项
            opt = ttk.LabelFrame(frm, text="处理流程", padding=6)
            opt.pack(fill="x", pady=(0, 8))
            self.var_do1 = tk.BooleanVar(value=True)
            self.var_do2 = tk.BooleanVar(value=True)
            ttk.Checkbutton(opt, text="流程 1：MIMO/PCA + 去直流 + 带通（输出 CSV + 黑白 SVG，Judge 评分）",
                            variable=self.var_do1).pack(anchor="w")
            ttk.Checkbutton(opt, text="流程 2：神经网络模板拟合（整段 25 s，原始+处理后黑白 SVG，Judge 评分）",
                            variable=self.var_do2).pack(anchor="w")
            row = ttk.Frame(opt); row.pack(fill="x", pady=(4, 0))
            ttk.Label(row, text="并行进程数：").pack(side="left")
            self.var_workers = tk.IntVar(value=min(4, os.cpu_count() or 1))
            ttk.Spinbox(row, from_=1, to=8, width=4, textvariable=self.var_workers).pack(side="left")
            ttk.Label(row, text="（每个文件约 15–30 s；文件多时用 3–5 个进程）",
                      foreground="#666").pack(side="left", padx=8)

            # 按钮
            btns = ttk.Frame(frm); btns.pack(fill="x", pady=(0, 8))
            self.btn_start = ttk.Button(btns, text="开始处理", command=self.start)
            self.btn_start.pack(side="left")
            self.btn_cancel = ttk.Button(btns, text="取消", command=self.cancel, state="disabled")
            self.btn_cancel.pack(side="left", padx=6)
            self.btn_open = ttk.Button(btns, text="打开输出文件夹", command=self.open_out)
            self.btn_open.pack(side="left", padx=6)

            # CSV 批量滤波
            csvf = ttk.LabelFrame(frm, text="CSV 批量滤波（可多选文件夹；对已输出的 CSV 重新带通，不改原文件）", padding=6)
            csvf.pack(fill="x", pady=(0, 8))
            row = ttk.Frame(csvf); row.pack(fill="x")
            ttk.Button(row, text="添加文件夹…", command=self.add_csv_folder).pack(side="left")
            ttk.Button(row, text="移除选中", command=lambda: self.remove_list(self.lb_csv)).pack(side="left", padx=4)
            ttk.Button(row, text="清空", command=lambda: self.clear_list(self.lb_csv)).pack(side="left")
            ttk.Label(row, text="可重复点击添加多个 CSV 文件夹", foreground="#666",
                      font=("", 8)).pack(side="left", padx=8)
            self.btn_csv = ttk.Button(row, text="开始 CSV 滤波", command=self.start_csv)
            self.btn_csv.pack(side="right")
            lrow = ttk.Frame(csvf); lrow.pack(fill="x", pady=(4, 0))
            self.lb_csv = tk.Listbox(lrow, height=2, selectmode="extended", exportselection=False,
                                     activestyle="none")
            sb2 = ttk.Scrollbar(lrow, command=self.lb_csv.yview)
            self.lb_csv.configure(yscrollcommand=sb2.set)
            sb2.pack(side="right", fill="y")
            self.lb_csv.pack(side="left", fill="x", expand=True)
            ttk.Label(csvf, text="递归扫描所选每个文件夹（含子文件夹）下所有两列波形 CSV（跳过 summary.csv、index.csv 与已有 filtered_csv），"
                                 "用上面的带通范围滤波后按原相对目录写入各自文件夹的 filtered_csv/ 子文件夹，文件名加 _filt_{低}-{高}Hz。",
                      foreground="#666", font=("", 8), wraplength=880, justify="left").pack(anchor="w", pady=(3, 0))

            # 进度
            self.pb = ttk.Progressbar(frm, mode="determinate", maximum=100)
            self.pb.pack(fill="x", pady=(0, 4))
            self.var_status = tk.StringVar(value="就绪")
            ttk.Label(frm, textvariable=self.var_status).pack(anchor="w", pady=(0, 6))

            # 日志
            logf = ttk.LabelFrame(frm, text="日志", padding=4)
            logf.pack(fill="both", expand=True)
            self.log = tk.Text(logf, height=8, wrap="word", state="disabled",
                               font=("Consolas", 9))
            sb = ttk.Scrollbar(logf, command=self.log.yview)
            self.log.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            self.log.pack(side="left", fill="both", expand=True)

            self.root.after(120, self.poll)
            self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        @staticmethod
        def _norm_dir(d):
            return os.path.normcase(os.path.normpath(os.path.abspath(d)))

        def _add_dir_to(self, lb, d):
            d = os.path.normpath(os.path.abspath(d))
            existing = {self._norm_dir(lb.get(i)) for i in range(lb.size())}
            if self._norm_dir(d) in existing:
                return False
            lb.insert("end", d)
            return True

        def _list_dirs(self, lb):
            return [Path(lb.get(i)) for i in range(lb.size())]

        def add_in_folder(self):
            d = filedialog.askdirectory(title="添加包含 .bin 的数据文件夹（可重复点击添加多个）")
            if not d:
                return
            added = self._add_dir_to(self.lb_in, d)
            if added and not self.var_out.get().strip():
                self.var_out.set(os.path.join(d, "output"))
            if added and self.lb_csv.size() == 0 and self.var_out.get().strip():
                self._add_dir_to(self.lb_csv, self.var_out.get())

        def add_csv_folder(self):
            d = filedialog.askdirectory(title="添加包含 CSV 的文件夹（可重复点击添加多个）")
            if d:
                self._add_dir_to(self.lb_csv, d)

        def remove_list(self, lb):
            for i in reversed(list(lb.curselection())):
                lb.delete(i)

        def clear_list(self, lb):
            lb.delete(0, "end")

        def pick_out(self):
            d = filedialog.askdirectory(title="选择输出文件夹")
            if d:
                self.var_out.set(d)
                if self.lb_csv.size() == 0:
                    self._add_dir_to(self.lb_csv, d)

        def read_band(self):
            try:
                lo = float(self.var_lo.get().strip())
                hi = float(self.var_hi.get().strip())
                return pc.check_band(lo, hi)
            except Exception as e:
                messagebox.showerror("滤波范围错误", str(e))
                return None

        def log_line(self, text):
            self.log.configure(state="normal")
            self.log.insert("end", text + "\n")
            self.log.see("end")
            self.log.configure(state="disabled")

        def open_out(self):
            dirs = self.out_dirs or ([self.out_dir] if self.out_dir else [])
            opened = False
            for d in dirs:
                if d and os.path.isdir(d):
                    os.startfile(d)  # Windows
                    opened = True
            if not opened:
                d = self.var_out.get().strip()
                if d and os.path.isdir(d):
                    os.startfile(d)

        def start(self):
            if self.running:
                return
            band = self.read_band()
            if band is None:
                return
            folders = self._list_dirs(self.lb_in)
            if not folders:
                messagebox.showerror("路径错误", "请至少添加一个数据文件夹")
                return
            bad = [str(f) for f in folders if not f.is_dir()]
            if bad:
                messagebox.showerror("路径错误", "以下文件夹不存在：\n" + "\n".join(bad))
                return
            outp = self.var_out.get().strip()
            if not outp:
                messagebox.showerror("路径错误", "请选择输出文件夹")
                return
            entries = list_bin_entries(folders)
            if not entries:
                messagebox.showwarning("没有文件", "所选文件夹里没有 .bin 文件")
                return
            do1 = bool(self.var_do1.get()); do2 = bool(self.var_do2.get())
            if not (do1 or do2):
                messagebox.showwarning("未选择流程", "请至少勾选一个处理流程")
                return
            try:
                workers = max(1, min(8, int(self.var_workers.get())))
            except Exception:
                workers = 4
            out_dir = Path(outp)
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                messagebox.showerror("输出路径错误", str(e))
                return

            self.running = True
            self.out_dir = str(out_dir)
            self.out_dirs = [str(out_dir)]
            self.btn_start.configure(state="disabled")
            self.btn_csv.configure(state="disabled")
            self.btn_cancel.configure(state="normal")
            self.pb.configure(value=0, maximum=len(entries))
            self.var_status.set(f"共 {len(entries)} 个文件，准备开始…")
            self.log.configure(state="normal"); self.log.delete("1.0", "end"); self.log.configure(state="disabled")
            self.log_line(f"数据文件夹（{len(folders)} 个）:")
            for f in folders:
                self.log_line(f"  {f}")
            self.log_line(f"输出文件夹: {outp}")
            self.log_line(f"带通滤波: {band[0]:g}–{band[1]:g} Hz（3 阶 Butterworth 零相位）")
            self.log_line(f"文件数: {len(entries)}  进程: {workers}  流程1={do1} 流程2={do2}")
            renamed = sum(1 for e in entries if e.get("out_stem") != e["path"].stem)
            if renamed:
                self.log_line(f"注意：有 {renamed} 个跨文件夹重名文件，输出名已加 {{文件夹名}}__ 前缀防覆盖")
            if do2:
                try:
                    self.log_line(f"神经网络模型: {pc.find_nn_model()}")
                    self.log_line("输出结构: 输出文件夹/{原文件名}/ 下含 未拟合/ 与 神经网络拟合/（逐搏_csv、逐搏_svg、整段合成、index.csv）及该文件 summary.csv；"
                                  "全局 summary.csv 中路径列相对输出文件夹（带 {原文件名}/ 前缀）")
                except Exception as e:
                    messagebox.showerror("模型缺失", str(e)); self.running = False
                    self.btn_start.configure(state="normal"); self.btn_csv.configure(state="normal")
                    self.btn_cancel.configure(state="disabled")
                    return
            self.cancel_event = threading.Event()
            self.thread = threading.Thread(target=self._worker,
                                           args=(folders, out_dir, entries, workers, do1, do2, band),
                                           daemon=True)
            self.thread.start()

        def _worker(self, folders, out_dir, entries, workers, do1, do2, band):
            try:
                run_batch(folders, out_dir, entries, workers, do1, do2, ui_queue=self.q,
                          cancel_event=self.cancel_event, cli=False, band=band)
            except Exception as e:  # noqa: BLE001
                self.q.put(("log", f"批处理异常: {type(e).__name__}: {e}"))
                self.q.put(("done", True, 0, len(entries), str(out_dir)))

        def start_csv(self):
            if self.running:
                return
            band = self.read_band()
            if band is None:
                return
            folders = self._list_dirs(self.lb_csv)
            if not folders:
                messagebox.showerror("路径错误", "请至少添加一个 CSV 文件夹")
                return
            bad = [str(f) for f in folders if not f.is_dir()]
            if bad:
                messagebox.showerror("路径错误", "以下文件夹不存在：\n" + "\n".join(bad))
                return
            total_csv = sum(len(list_waveform_csvs(f)) for f in folders)
            if total_csv == 0:
                messagebox.showwarning("没有 CSV", "所选文件夹里没有可滤波的两列波形 CSV")
                return
            self.running = True
            self.out_dirs = [str(f / "filtered_csv") for f in folders]
            self.out_dir = self.out_dirs[0] if len(self.out_dirs) == 1 else None
            self.btn_start.configure(state="disabled")
            self.btn_csv.configure(state="disabled")
            self.btn_cancel.configure(state="normal")
            self.pb.configure(value=0, maximum=total_csv)
            self.var_status.set(f"共 {total_csv} 个 CSV，准备开始滤波…")
            self.log.configure(state="normal"); self.log.delete("1.0", "end"); self.log.configure(state="disabled")
            self.log_line(f"CSV 文件夹（{len(folders)} 个）:")
            for f in folders:
                self.log_line(f"  {f}")
            self.log_line(f"带通滤波: {band[0]:g}–{band[1]:g} Hz → 各文件夹的 filtered_csv/ 子文件夹")
            self.cancel_event = threading.Event()
            self.thread = threading.Thread(target=self._csv_worker,
                                           args=(folders, band), daemon=True)
            self.thread.start()

        def _csv_worker(self, folders, band):
            try:
                run_csv_filter_batch(folders, band=band, ui_queue=self.q,
                                     cancel_event=self.cancel_event, cli=False)
            except Exception as e:  # noqa: BLE001
                self.q.put(("log", f"CSV 滤波异常: {type(e).__name__}: {e}"))
                self.q.put(("done", True, 0, 0, "filtered_csv"))

        def cancel(self):
            if self.running and self.cancel_event is not None:
                self.cancel_event.set()
                self.btn_cancel.configure(state="disabled")
                self.log_line("正在取消（等待当前文件处理完）…")

        def poll(self):
            try:
                while True:
                    msg = self.q.get_nowait()
                    kind = msg[0]
                    if kind == "log":
                        self.log_line(msg[1])
                    elif kind == "progress":
                        _, done, total, remain, last = msg
                        self.pb.configure(maximum=total, value=done)
                        eta = "计算中…" if remain is None else f"{int(remain // 60):02d}:{int(remain % 60):02d}"
                        self.var_status.set(f"已完成 {done}/{total}    预计剩余 {eta}    最近: {last}")
                    elif kind == "done":
                        _, cancelled, ok_n, err_n, out_dir = msg
                        self.running = False
                        self.btn_start.configure(state="normal")
                        self.btn_csv.configure(state="normal")
                        self.btn_cancel.configure(state="disabled")
                        self.var_status.set(
                            f"{'已取消，' if cancelled else '全部完成：'}成功 {ok_n}，失败 {err_n}；输出：{out_dir}")
                        self.log_line(f"完成。输出目录：{out_dir}")
                        if not cancelled:
                            try:
                                import tkinter.messagebox as _mb
                                _mb.showinfo("完成", f"处理完成：成功 {ok_n}，失败 {err_n}\n输出目录：{out_dir}")
                            except Exception:
                                pass
            except queue.Empty:
                pass
            self.root.after(120, self.poll)

        def on_close(self):
            if self.running and self.cancel_event is not None:
                if not messagebox.askokcancel("退出", "正在处理，确定取消并退出吗？"):
                    return
                self.cancel_event.set()
            self.root.destroy()

    root = tk.Tk()
    try:
        ttk.Style().theme_use("vista")
    except Exception:
        pass
    App(root)
    root.mainloop()


# ---------------- 命令行模式 / 入口 ----------------
def cli_main(argv):
    ap = argparse.ArgumentParser(description="双流程雷达脉搏波批处理（CLI；最后一个目录为输出目录）")
    ap.add_argument("dirs", nargs="+", metavar="DIR",
                    help="一个或多个输入文件夹，最后一个是输出文件夹")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-template", action="store_true", help="不跑流程 1（MIMO 去直流）")
    ap.add_argument("--no-nn", action="store_true", help="不跑流程 2（神经网络）")
    ap.add_argument("--lo", type=float, default=0.4, help="低截止 Hz")
    ap.add_argument("--hi", type=float, default=20.0, help="带通高截止 Hz（默认 20）")
    args = ap.parse_args(argv)
    if len(args.dirs) < 2:
        raise SystemExit("用法: --cli <输入目录...> <输出目录>")
    if args.no_template and args.no_nn:
        raise SystemExit("--no-template 与 --no-nn 不能同时使用（至少要跑一条流程）")
    band = pc.check_band(args.lo, args.hi)
    folders = [Path(d) for d in args.dirs[:-1]]
    out = Path(args.dirs[-1])
    for inp in folders:
        if not inp.is_dir():
            raise SystemExit(f"目录不存在: {inp}")
    entries = list_bin_entries(folders)
    if not entries:
        raise SystemExit("没有 .bin 文件")
    res = run_batch(folders, out, entries, args.workers, not args.no_template, not args.no_nn,
                    ui_queue=None, cancel_event=None, cli=True, band=band)
    return 1 if res["error"] > 0 else 0


def cli_filter_csv(argv):
    ap = argparse.ArgumentParser(description="CSV 批量带通滤波（可传多个文件夹）")
    ap.add_argument("csv_dirs", nargs="+", metavar="DIR")
    ap.add_argument("--lo", type=float, default=0.4)
    ap.add_argument("--hi", type=float, default=20.0)
    args = ap.parse_args(argv)
    band = pc.check_band(args.lo, args.hi)
    dirs = [Path(d) for d in args.csv_dirs]
    for csv_dir in dirs:
        if not csv_dir.is_dir():
            raise SystemExit(f"CSV 文件夹不存在: {csv_dir}")
    res = run_csv_filter_batch(dirs, band=band, ui_queue=None, cli=True)
    return 1 if res["error"] > 0 else 0


def main():
    # 命令行参数
    if "--selftest" in sys.argv:
        raise SystemExit(pc.selftest())
    if "--cli" in sys.argv:
        i = sys.argv.index("--cli")
        raise SystemExit(cli_main(sys.argv[i + 1:]))
    if "--filter-csv" in sys.argv:
        i = sys.argv.index("--filter-csv")
        raise SystemExit(cli_filter_csv(sys.argv[i + 1:]))
    # 无参数：GUI
    launch_gui()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
