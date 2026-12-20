# 项目日志使用说明

本目录用 ElegantBook 模板记录雷达脉搏波项目的**每次改进**。一次改进 = 一个章节。

## 目录结构

```
日志/
├── main.tex                  # 主文件（标题页、目录、按顺序引入各章）
├── elegantbook.cls           # 模板类文件
├── assets/cover.jpg          # 封面图
├── chapters/
│   └── log01-2026-12-20.tex  # 第 1 篇日志（已写入）
├── ElegantBook-4.7/          # 原始模板副本（仅参考，可按需删除）
└── main.pdf                  # 编译产物
```

## 新增一篇日志

1. 在 `chapters/` 下新建文件，命名建议 `log02-2026-12-27.tex`（ASCII 文件名，避免 XeLaTeX 路径问题）。
2. 复制 `chapters/log01-2026-12-20.tex` 的骨架，或直接用下面的模板。
3. 在 `main.tex` 的 `\end{document}` 之前加一行：

```latex
\input{chapters/log02-2026-12-27}
```

4. 编译：

```bash
cd 日志
latexmk -xelatex main.tex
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

## 约定

- 每个问题尽量写清 **现象 → 证据 → 影响 → 改进方向**，不写“大概/可能”而不给依据。
- 数字带单位和条件（如“500 帧、fft\_len=512 时”）。
- 改代码/改参数后，记录 commit 或文件路径，便于回溯。
- 未完成的目标不要勾选；下篇日志开头先回顾上篇目标完成情况。
