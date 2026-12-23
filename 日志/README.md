# 项目日志使用说明

本目录用 ElegantBook 模板记录雷达脉搏波项目的**每次改进**。一次改进 = 一个章节。

## 目录结构

```
日志/
├── main.tex                  # 主文件（标题页、目录、按顺序引入各章）
├── elegantbook.cls           # 模板类文件
├── assets/cover.jpg          # 封面图
├── assets/                   # 封面与日志插图（log02_*.png 等）
├── chapters/
│   ├── log01-2026-12-20.tex  # 第 1 篇日志
│   ├── log02-2026-12-20.tex  # 第 2 篇日志（rebuild Demo 与 chirp 实验）
│   ├── log03-2026-12-21.tex  # 第 3 篇日志（候选窗内 range-bin 选择实验）
│   ├── log04-2026-12-22.tex  # 第 4 篇日志（IQ 星座图诊断、25 cm 复核、方法查新与动态圆心跟踪综述）
│   ├── log05-2026-12-23.tex  # 第 5 篇日志（带内去底噪 SNR 的数学定义与 10 文件选门对比）
│   └── log06-2026-12-23.tex  # 第 6 篇日志（圆拟合方法、整段模板圆与模板先验约束的滑窗圆心跟踪 v1）
├── ElegantBook-4.7/          # 原始模板副本（仅参考，可按需删除）
└── main.pdf                  # 编译产物
```

## 新增一篇日志

0. **只在用户明确要求写日志时新增一篇**；一篇日志对应一次完整实验过程，不自动追加。
1. 在 `chapters/` 下新建文件，命名建议 `log06-YYYY-MM-DD.tex`（ASCII 文件名，避免 XeLaTeX 路径问题）。
2. 复制 `chapters/log01-2026-12-20.tex` 的骨架，或直接用下面的模板。
3. 在 `main.tex` 的 `\end{document}` 之前加一行：

```latex
\input{chapters/log07-YYYY-MM-DD}
```

4. 编译：

```bash
cd 日志
xelatex main.tex   # 连续跑两次，更新目录与页码（本机 latexmk 的 perl 路径有问题）
```

生成的 `main.pdf` 即最新日志合集。

## 单篇日志建议骨架

```latex
\chapter{日志 02（2026-12-27）：本阶段主题}

\section{本阶段结论}
% 2--4 句话：做了什么、结果如何、是否达到上篇目标

\section{本阶段进展}
% 新增代码/实验/数据，尽量给数字

\section{发现的问题}
\subsection*{问题 1：...}
% 现象、证据（数据/公式/复现步骤）、影响、改进方向

\section{改进方法与验证}
% 改了什么，怎么验证，验收指标是否达到

\section{下一步目标}
% 可勾选清单，每条要可验收
\begin{itemize}[label=$\square$]
  \item ...
\end{itemize}
```

## 版式设置（main.tex）

- 正文 12pt，`\documentclass[...,12pt,...]`；
- 中文使用系统字体「京華老宋体」（KingHwaOldSong），文件位于
  `C:/Users/Phantasma/AppData/Local/Microsoft/Windows/Fonts/京華老宋体v3.0.ttf`，
  在 `main.tex` 中用 `\setCJKmainfont[Path=...]` 引入；换机器时改这一处路径即可；
- 配色使用模板自带的 `color=black`（灰黑，`elegantbook.cls` 内置的 black 色调），不再手工
  `\definecolor` 覆盖封面或章节颜色；
- 章节标题不显示“第X章”，直接显示 `\chapter{日志 XX（日期）：标题}` 的标题；
- 每篇日志内部的 `\section` 自动显示为“第N部分”，`\subsection` 不编号；
  图、表、公式在每篇日志内各自从 1 开始编号（均由 `elegantbook.cls` 的“日志工程定制”段控制）；
- 表格较宽时用 `\footnotesize`，长路径可用 `\allowbreak` 断行。

## 约定

- 每个问题尽量写清 **现象 → 证据 → 影响 → 改进方向**，不写“大概/可能”而不给依据。
- 数字带单位和条件（如“500 帧、fft\_len=512 时”）。
- 改代码/改参数后，记录 commit 或文件路径，便于回溯。
- 未完成的目标不要勾选；下篇日志开头先回顾上篇目标完成情况。
