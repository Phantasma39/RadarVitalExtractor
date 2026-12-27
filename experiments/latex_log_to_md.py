#!/usr/bin/env python
"""把 日志/chapters/logXX-YYYY-MM-DD.tex 完整转换为 Markdown，写入 RADAR_Obsidian 的对应日志笔记。

- 保留原笔记的 frontmatter、H1、导航/摘要 callout 与末尾「## 关联」；
- 中间正文替换为 LaTeX 全文转换结果（图、表、公式、列表、代码块、交叉引用编号）；
- 同步把 .tex 原文复制到 RADAR_Obsidian/01 日志/LaTeX 原文/，并在笔记顶部给出链接。
用法：
  python experiments/latex_log_to_md.py --dry-run     # 只写到 outputs/md_preview/ 供检查
  python experiments/latex_log_to_md.py               # 写回 RADAR_Obsidian/01 日志/
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CH_DIR = ROOT / "日志" / "chapters"
AUX = ROOT / "日志" / "main.aux"
VAULT = ROOT / "RADAR_Obsidian"
NOTES = VAULT / "01 日志"
TEX_COPY = NOTES / "LaTeX 原文"

# 笔记文件名后缀 -> tex 文件名
PAIRS = [
    ("日志 01 - 重启评审.md", "log01-2026-12-20.tex"),
    ("日志 02 - rebuild Demo 与 chirp 合成.md", "log02-2026-12-20.tex"),
    ("日志 03 - 候选窗选门.md", "log03-2026-12-21.tex"),
    ("日志 04 - 星座图诊断与查新.md", "log04-2026-12-22.tex"),
    ("日志 05 - 底噪与去底噪 SNR.md", "log05-2026-12-23.tex"),
    ("日志 06 - 圆拟合与模板约束.md", "log06-2026-12-23.tex"),
    ("日志 07 - 圆心轨迹与20文件对比.md", "log07-2026-12-23.tex"),
]

# ---------------------------------------------------------------- 基础解析工具


def parse_aux(aux_path: Path) -> dict[str, str]:
    d: dict[str, str] = {}
    for line in aux_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\newlabel\{([^{}]+)\}\{\{([^{}]*)\}\{([^{}]*)\}", line)
        if m:
            d[m.group(1)] = m.group(2)
    return d


def skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\r\n":
        i += 1
    return i


def read_group(s: str, i: int) -> tuple[str, int]:
    """s[i] == '{'：返回配对花括号内的原文与结束后位置。"""
    assert s[i] == "{", (i, s[max(0, i - 10):i + 10])
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces near: " + s[i:i + 80])


def _ascii_alpha(c: str) -> bool:
    return ("a" <= c <= "z") or ("A" <= c <= "Z")


def read_cmd(s: str, i: int) -> tuple[str, int]:
    """s[i]=='\\'：返回（命令名, 结束后位置）；非字母控制符返回单字符。命令名只认 ASCII 字母。"""
    if i + 1 < len(s) and _ascii_alpha(s[i + 1]):
        j = i + 1
        while j < len(s) and _ascii_alpha(s[j]):
            j += 1
        return s[i + 1:j], j
    return s[i + 1] if i + 1 < len(s) else "", i + 2


def cmd_arg(s: str, i: int) -> tuple[str | None, int]:
    """从 s[i:] 读取（可选 [...] 后的）{...} 参数；返回参数与结束后位置。"""
    j = skip_ws(s, i)
    if j < len(s) and s[j] == "[":
        e = s.find("]", j)
        if e != -1:
            j = skip_ws(s, e + 1)
    if j < len(s) and s[j] == "{":
        return read_group(s, j)
    return None, i


def find_env_end(s: str, i: int, env: str) -> tuple[int, int]:
    depth = 1
    pat = re.compile(r"\\(begin|end)\{([A-Za-z*]+)\}")
    while True:
        m = pat.search(s, i)
        if not m:
            raise ValueError(f"unclosed env {env}")
        if m.group(2) == env:
            if m.group(1) == "end":
                depth -= 1
                if depth == 0:
                    return m.start(), m.end()
            else:
                depth += 1
        i = m.end()


def parse_blocks(s: str) -> list[tuple]:
    blocks: list[tuple] = []
    pos = 0
    pat = re.compile(r"\\begin\{([A-Za-z*]+)\}")
    while True:
        m = pat.search(s, pos)
        if not m:
            if s[pos:]:
                blocks.append(("text", s[pos:]))
            break
        if m.start() > pos:
            blocks.append(("text", s[pos:m.start()]))
        env = m.group(1)
        j = m.end()
        # 可选 [opts]（\begin{env}[...]），允许直接紧跟
        k = skip_ws(s, j)
        opts = ""
        if k < len(s) and s[k] == "[":
            e = s.find("]", k)
            if e != -1:
                opts = s[k + 1:e]
                j = e + 1
        try:
            e_start, e_end = find_env_end(s, j, env)
            blocks.append(("env", env, opts, s[j:e_start]))
            pos = e_end
        except ValueError:
            # 找不到 end：把剩余当普通文本
            blocks.append(("text", s[m.start():]))
            break
    return blocks


# ---------------------------------------------------------------- 预处理


def remove_size_groups(s: str) -> str:
    """删除 {\\footnotesize ...}、{\\small ...} 这类纯字号分组的外壳，保留内容。"""
    sizes = ("footnotesize", "small", "scriptsize", "tiny", "normalsize", "large")
    i = 0
    out: list[str] = []
    stack: list[bool] = []
    while i < len(s):
        if s[i] == "{":
            matched = False
            for sz in sizes:
                tok = "{\\" + sz
                if s.startswith(tok, i):
                    after = s[i + len(tok):i + len(tok) + 1]
                    if after == "" or not after.isalpha():
                        stack.append(True)
                        i += len(tok)
                        # 跳过命令与花括号间的空白由后续字符自然处理
                        matched = True
                        break
            if matched:
                continue
            stack.append(False)
            out.append("{")
            i += 1
            continue
        c = s[i]
        if c == "\\" and i + 1 < len(s) and s[i + 1] in "{}%_&#$":
            out.append(s[i:i + 2])
            i += 2
            continue
        if c == "}":
            drop = stack.pop() if stack else False
            if not drop:
                out.append("}")
            i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def preprocess(s: str) -> str:
    # 去掉 % 注释（保留 \%、\\%）
    s = re.sub(r"(?<!\\)%.*$", "", s, flags=re.M)
    s = remove_size_groups(s)
    return s


# ---------------------------------------------------------------- 数学与代码


def fix_math(m: str) -> str:
    m = re.sub(r"\{\\rm\s+([^{}]*)\}", r"\\mathrm{\1}", m)
    m = re.sub(r"\{\\it\s+([^{}]*)\}", r"\\mathit{\1}", m)
    return m


def math_block(m: str) -> str:
    m = re.sub(r"\\label\{[^{}]*\}", "", m)
    lines = [ln.rstrip() for ln in m.strip("\n").splitlines()]
    # 去掉整体缩进
    indents = [len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()]
    if indents:
        k = min(indents)
        lines = [ln[k:] if ln.strip() else "" for ln in lines]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return fix_math("\n".join(lines))


def unescape_code(s: str) -> str:
    s = re.sub(r"\\allowbreak\s*", "", s)
    s = re.sub(r"\\-\s*", "", s)
    reps = [
        (r"\textbackslash", "\\"), (r"\_", "_"), (r"\%", "%"), (r"\&", "&"),
        (r"\#", "#"), (r"\$", "$"), (r"\{", "{"), (r"\}", "}"),
        (r"\sim", "~"), (r"\^", "^"), (r"\,", " "), (r"\ ", " "),
        (r"\/", ""),
    ]
    for a, b in reps:
        s = s.replace(a, b)
    return s.strip()


def code_span(content: str) -> str:
    if "`" in content:
        return "`` " + content + " ``"
    return "`" + content + "`"


# ---------------------------------------------------------------- 行内转换


class Ctx:
    def __init__(self, aux: dict[str, str], fname: str):
        self.aux = aux
        self.fname = fname
        self.nfig = 0
        self.ntab = 0
        self.neq = 0
        self.nsec = 0
        self.warnings: list[str] = []
        self.n_imgs = 0
        self.tables: list[tuple] = []

    def ref(self, key: str) -> str:
        num = self.aux.get(key)
        if key.startswith("fig:"):
            return f"图 {num}" if num else "图 ??"
        if key.startswith("tab:"):
            return f"表 {num}" if num else "表 ??"
        if key.startswith("eq:"):
            return f"式（{num}）" if num else "式（??）"
        if key.startswith("sec:"):
            return num if num else "相应小节"
        return num if num else "??"


SPACE_CMDS = {
    "quad": " ", "qquad": " ", "hfill": " ", "hspace": " ", "vspace": "",
    "medskip": "", "bigskip": "", "smallskip": "", "noindent": "", "indent": "",
    "centering": "", "raggedright": "", "raggedleft": "", "par": "\n",
    "allowbreak": "", "newpage": "", "clearpage": "", "pagebreak": "",
    "small": "", "footnotesize": "", "scriptsize": "", "large": "", "normalsize": "",
    "linespread": "", "selectfont": "", "centering": "",
}
TEXT_SYMBOLS = {
    "ldots": "…", "dots": "…", "textbackslash": "\\", "textasciitilde": "~",
    "textendash": "–", "textemdash": "—", "textasciitilde ": "~",
    "dag": "†", "ddag": "‡", "copyright": "©", "S": "§",
}
KNOWN_MATH_ONLY = {
    "mathrm", "text", "frac", "dfrac", "sqrt", "sum", "max", "min", "log", "exp",
    "approx", "le", "ge", "le ", "cdot", "times", "mid", "in", "to", "mu", "Delta",
    "lambda", "kappa", "rho", "sigma", "varepsilon", "epsilon", "theta", "phi",
    "varphi", "pi", "alpha", "beta", "gamma", "omega", "Omega", "partial", "infty",
    "pm", "mp", "circ", "degree", "widehat", "overline", "tilde", "hat", "bar",
    "big", "Big", "biggl", "biggr", "Bigl", "Bigr", "bigl", "bigr", "left", "right",
    "operatorname", "sqrt", "dots", "ldots", "quad", "qquad", "sin", "cos", "tan",
    "arccos", "arcsin", "arctan", "log_{10}", "text", "rm", "bf", "it", "cal",
}


def convert_inline(s: str, ctx: Ctx) -> str:
    """把一段 LaTeX 行内文本转成 Markdown（保留 $...$ 数学）。"""
    out: list[str] = []
    buf: list[str] = []

    def flush():
        if buf:
            plain = "".join(buf)
            plain = plain.replace("---", "—").replace("--", "–")
            out.append(plain)
            buf.clear()

    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            if i + 1 < n and _ascii_alpha(s[i + 1]):
                name, j = read_cmd(s, i)
                if name in ("code", "file"):
                    k = skip_ws(s, j)
                    if k < n and s[k] == "{":
                        arg, j2 = read_group(s, k)
                        flush()
                        out.append(code_span(unescape_code(arg)))
                        i = j2
                        continue
                    i = j
                    continue
                if name in ("textbf", "bfseries", "bf"):
                    arg, j2 = cmd_arg(s, j)
                    if arg is not None:
                        inner = convert_inline(arg, ctx).strip()
                        flush()
                        out.append("**" + inner + "**")
                        i = j2
                        continue
                    i = j
                    continue
                if name in ("emph", "textit", "textsl"):
                    arg, j2 = cmd_arg(s, j)
                    if arg is not None:
                        inner = convert_inline(arg, ctx).strip()
                        flush()
                        out.append("*" + inner + "*")
                        i = j2
                        continue
                    i = j
                    continue
                if name in ("texttt", "textsf"):
                    arg, j2 = cmd_arg(s, j)
                    if arg is not None:
                        flush()
                        out.append(code_span(unescape_code(arg)))
                        i = j2
                        continue
                    i = j
                    continue
                if name in ("keypoint", "status"):
                    arg, j2 = cmd_arg(s, j)
                    if arg is not None:
                        inner = convert_inline(arg, ctx).strip()
                        flush()
                        out.append("**" + inner + "**")
                        i = j2
                        continue
                    i = j
                    continue
                if name == "paragraph":
                    arg, j2 = cmd_arg(s, j)
                    if arg is not None:
                        inner = convert_inline(arg, ctx).strip()
                        flush()
                        out.append("\n\n**" + inner + "**\n\n")
                        i = j2
                        continue
                    i = j
                    continue
                if name in ("setlength", "renewcommand", "addtolength", "newcommand", "providecommand"):
                    k = j
                    for _ in range(2):
                        k = skip_ws(s, k)
                        if k < n and s[k] == "{":
                            try:
                                _a, k = read_group(s, k)
                            except ValueError:
                                break
                        elif k < n and s[k] == "[":
                            e = s.find("]", k)
                            if e != -1:
                                k = e + 1
                        else:
                            break
                    i = k
                    continue
                if name == "textrm":
                    arg, j2 = cmd_arg(s, j)
                    if arg is not None:
                        out.append(convert_inline(arg, ctx))
                        i = j2
                        continue
                    i = j
                    continue
                if name in ("ref", "eqref", "autoref", "cref"):
                    arg, j2 = cmd_arg(s, j)
                    if arg is not None:
                        key = arg.strip()
                        flush()
                        txt = ctx.ref(key)
                        # 源码中常写 "图~\ref{fig:..}"，前面已有类别字时避免重复
                        prev = ""
                        for chunk in reversed(out):
                            if chunk.strip():
                                prev = chunk.rstrip()[-1:]
                                break
                        if key.startswith(("fig:", "tab:")) and prev in ("图", "表"):
                            txt = txt.split(" ", 1)[1] if " " in txt else txt
                        elif name == "eqref" and prev == "式" and txt.startswith("式"):
                            txt = txt[1:]
                        elif name == "eqref" and not txt.startswith("式"):
                            txt = f"式（{txt}）"
                        out.append(txt)
                        i = j2
                        continue
                    i = j
                    continue
                if name == "label":
                    arg, j2 = cmd_arg(s, j)
                    i = j2 if arg is not None else j
                    continue
                if name == "footnote":
                    arg, j2 = cmd_arg(s, j)
                    if arg is not None:
                        inner = convert_inline(arg, ctx).strip()
                        out.append(f"（{inner}）")
                        i = j2
                        continue
                    i = j
                    continue
                if name == "url":
                    arg, j2 = cmd_arg(s, j)
                    if arg is not None:
                        out.append(f"<{arg}>")
                        i = j2
                        continue
                    i = j
                    continue
                if name in SPACE_CMDS:
                    val = SPACE_CMDS[name]
                    if val == "\n":
                        flush()
                        out.append("  \n")
                    elif val:
                        buf.append(val)
                    if name in ("hspace", "vspace"):
                        arg, j2 = cmd_arg(s, j)
                        i = j2 if arg is not None else j
                    else:
                        i = j
                    continue
                if name in TEXT_SYMBOLS:
                    buf.append(TEXT_SYMBOLS[name])
                    i = j
                    continue
                if name == "\\":
                    flush()
                    out.append("  \n")
                    i = j
                    continue
                # 未知命令：记录并跳过命令名（后面的 {arg} 由普通扫描保留内容）
                if name not in KNOWN_MATH_ONLY:
                    ctx.warnings.append(f"未知命令 \\{name}")
                i = j
                continue
            # 非字母转义：\, \; \: \! \ 等
            nxt = s[i + 1] if i + 1 < n else ""
            if nxt in ("%", "_", "&", "#", "$", "{", "}", " "):
                buf.append(nxt)
                i += 2
                continue
            if nxt in (",", ";", ":", "!", "-", "/", "@"):
                if nxt in (",", ";", ":", " "):
                    buf.append(" ")
                i += 2
                continue
            if nxt == "\\":
                flush()
                out.append("  \n")
                i += 2
                continue
            if nxt == "(" or nxt == ")" or nxt == "[" or nxt == "]":
                # \( \) 行内数学定界 / \[ \] 由块处理，这里少见
                i += 2
                continue
            i += 2
            continue
        if c == "$":
            # 找配对 $
            single = not (i + 1 < n and s[i + 1] == "$")
            if single:
                j = i + 1
                while j < n:
                    if s[j] == "\\":
                        j += 2
                        continue
                    if s[j] == "$":
                        break
                    j += 1
                if j < n:
                    flush()
                    out.append("$" + fix_math(s[i + 1:j]) + "$")
                    i = j + 1
                    continue
            else:
                j = i + 2
                while j < n - 1:
                    if s[j] == "$" and s[j + 1] == "$":
                        break
                    j += 1
                if j < n - 1:
                    flush()
                    out.append("$$" + s[i + 2:j] + "$$")
                    i = j + 2
                    continue
            buf.append(c)
            i += 1
            continue
        if c in "{}":
            i += 1
            continue
        if c == "~":
            buf.append(" ")
            i += 1
            continue
        buf.append(c)
        i += 1
    flush()
    return "".join(out)


# ---------------------------------------------------------------- 段落 / 章节


NO_SPACE_BEFORE = "，。；：、！？）】》,.;:!?)]}%"
NO_SPACE_AFTER = "（【《([{"


def join_lines(para: str) -> str:
    """把 LaTeX 源码的硬换行合并成一段：中文接中文直接相连，其余按 LaTeX 规则补空格。"""
    lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
    res = ""
    for ln in lines:
        if not res:
            res = ln
            continue
        a, b = res[-1], ln[0]
        if a in NO_SPACE_AFTER or b in NO_SPACE_BEFORE:
            res += ln
        elif ord(a) > 127 and ord(b) > 127:
            # 中文（含全角标点）接中文不加空格
            res += ln
        elif a == "~" or b == "~":
            res += ln
        else:
            res += " " + ln
    return res


SECTION_RE = re.compile(r"\\(section|subsection|subsubsection)\b\s*\*?")


def split_sections(text: str, ctx: Ctx) -> list[tuple[str, str]]:
    parts: list[tuple[str, str]] = []
    pos = 0
    for m in SECTION_RE.finditer(text):
        if m.start() < pos:
            continue
        j = skip_ws(text, m.end())
        if j >= len(text) or text[j] not in "[{":
            continue
        if text[j] == "[":
            e = text.find("]", j)
            if e == -1:
                continue
            j = skip_ws(text, e + 1)
        if j >= len(text) or text[j] != "{":
            continue
        arg, k = read_group(text, j)
        if m.start() > pos:
            parts.append(("text", text[pos:m.start()]))
        level = {"section": 2, "subsection": 3, "subsubsection": 4}[m.group(1)]
        title = convert_inline(join_lines(arg), ctx).strip()
        if level == 2:
            ctx.nsec += 1
            heading = f"## 第{ctx.nsec}部分　{title}"
        else:
            heading = "#" * level + " " + title
        parts.append(("heading", heading))
        pos = k
    if pos < len(text):
        parts.append(("text", text[pos:]))
    return parts


def render_text_chunk(t: str, ctx: Ctx) -> str:
    out: list[str] = []
    pos = 0
    for m in re.finditer(r"\\\[(.*?)\\\]", t, flags=re.S):
        if m.start() > pos:
            _render_prose(t[pos:m.start()], ctx, out)
        out.append("$$\n" + math_block(m.group(1)) + "\n$$")
        pos = m.end()
    if pos < len(t):
        _render_prose(t[pos:], ctx, out)
    return "\n\n".join(x for x in out if x.strip())


def _render_prose(text: str, ctx: Ctx, out: list[str]):
    for kind, val in split_sections(text, ctx):
        if kind == "heading":
            out.append(val)
        else:
            for para in re.split(r"\n\s*\n", val):
                if not para.strip():
                    continue
                md = convert_inline(join_lines(para), ctx).strip()
                if md:
                    out.append(md)


# ---------------------------------------------------------------- 图


def render_figure(content: str, ctx: Ctx) -> str:
    imgs = re.findall(r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^{}]+)\}", content)
    cap: str | None = None
    m = re.search(r"\\caption\b", content)
    if m:
        cap, _ = cmd_arg(content, m.end())
    ctx.nfig += 1
    n = ctx.nfig
    blocks: list[str] = []
    for im in imgs:
        name = Path(im.strip()).name
        blocks.append(f"![[{name}]]")
        ctx.n_imgs += 1
    if cap is not None:
        cap_md = convert_inline(join_lines(cap), ctx).strip()
        blocks.append(f"*图 {n}：{cap_md}*")
    return "\n\n".join(blocks)


# ---------------------------------------------------------------- 表


def extract_caption(content: str) -> tuple[str | None, str]:
    m = re.search(r"\\caption\b", content)
    if not m:
        return None, content
    arg, end = cmd_arg(content, m.end())
    if arg is None:
        return None, content
    return arg, content[:m.start()] + content[end:]


RULES_RE = re.compile(
    r"\\(?:toprule|midrule|bottomrule|hline|addlinespace|endhead|endfirsthead|endfoot|endlastfoot)"
    r"(?:\[[^\]]*\])?"
    r"|\\cmidrule(?:\([^)]*\))?\{[^{}]*\}"
    r"|\\morecmidrules"
)


def parse_colspec(spec: str) -> list[str]:
    s = spec
    s = re.sub(r"[@><]\{[^{}]*\}", "", s)  # @{}, >{}, <{}
    s = re.sub(r"[pmb]\{[^{}]*\}", "p", s)
    s = re.sub(r"\*\{(\d+)\}\{[lcrpmbX]\}", lambda m: "c" * int(m.group(1)), s)
    s = s.replace("|", "")
    aligns = []
    for ch in s:
        if ch == "l":
            aligns.append(":--")
        elif ch == "c":
            aligns.append(":-:")
        elif ch == "r":
            aligns.append("--:")
        elif ch in "pX":
            aligns.append("--")
    return aligns


def split_cells(row: str) -> list[str]:
    cells: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    while i < len(row):
        c = row[i]
        if c == "\\" and i + 1 < len(row):
            buf.append(row[i:i + 2])
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth = max(0, depth - 1)
        if c == "&" and depth == 0:
            cells.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(c)
        i += 1
    cells.append("".join(buf))
    return cells


def extract_rows(block: str, assume_header: bool = True) -> tuple[list[str] | None, list[str]]:
    """按 \\\\ 切行；返回 (表头行, 数据行)。assume_header=False 时全部当数据行。"""
    chunks = re.split(r"\\\\\s*(?:\[[^\]]*\])?", block)
    header: list[str] = []
    rows: list[str] = []
    seen_mid = False
    for ch in chunks:
        if "\\midrule" in ch:
            seen_mid = True
        clean = RULES_RE.sub("", ch).strip()
        if not clean:
            continue
        if not seen_mid:
            header.append(clean)
        else:
            rows.append(clean)
    if not assume_header:
        return None, header + rows
    if seen_mid:
        return (header[-1] if header else None), rows
    if header:
        return header[0], header[1:]
    return None, []


def escape_pipe_cell(md: str) -> str:
    out: list[str] = []
    pos = 0
    for m in re.finditer(r"\$[^$]*\$", md):
        out.append(md[pos:m.start()].replace("|", r"\|"))
        out.append(m.group(0).replace("|", r"\vert "))
        pos = m.end()
    out.append(md[pos:].replace("|", r"\|"))
    return "".join(out)


def expand_multicolumn(cell: str, ctx: Ctx) -> list[str]:
    s = cell.strip()
    m = re.match(r"\\multicolumn\s*\{(\d+)\}\s*\{", s)
    if not m:
        return [s]
    n = int(m.group(1))
    j = m.end() - 1
    try:
        _spec, k = read_group(s, j)
    except ValueError:
        return [s]
    k = skip_ws(s, k)
    if k < len(s) and s[k] == "{":
        try:
            txt, end = read_group(s, k)
        except ValueError:
            return [s]
        if not s[end:].strip():
            return [txt] + [""] * (n - 1)
    return [s]


def render_table_grid(env: str, content: str, ctx: Ctx) -> str:
    body = content
    if env == "tabularx":
        _width, k = read_group(body, skip_ws(body, 0))
        spec, k = read_group(body, skip_ws(body, k))
        body = body[k:]
    else:
        spec, k = read_group(body, skip_ws(body, 0))
        body = body[k:]
    aligns = parse_colspec(spec)

    # 去掉 caption / label
    cap, body = extract_caption(body)
    body = re.sub(r"\\label\{[^{}]*\}", "", body)

    head: list[str] | None = None
    rows: list[str] = []
    if env == "longtable":
        m = re.search(r"\\endfirsthead", body)
        if m:
            head_part = body[:m.start()]
            tail = body[m.end():]
            m2 = re.search(r"\\endfoot", tail)
            if m2:
                tail = tail[m2.end():]
            else:
                tail = re.sub(r"\\endhead|\\endlastfoot", "", tail)
            h, _unused = extract_rows(head_part)
            head = h if h else _unused[0] if _unused else None
            _h2, rows = extract_rows(tail, assume_header=False)
        else:
            head, rows = extract_rows(body)
    else:
        head, rows = extract_rows(body)

    def conv_row(raw: str) -> list[str]:
        cells: list[str] = []
        for cell in split_cells(raw):
            for c in expand_multicolumn(cell, ctx):
                md = convert_inline(join_lines(c), ctx).strip()
                cells.append(escape_pipe_cell(md))
        return cells

    head_cells = conv_row(head) if head else []
    rows_cells = [conv_row(r) for r in rows]
    ncol = max([len(aligns), len(head_cells)] + [len(r) for r in rows_cells] or [1])
    if ncol == 0:
        return ""

    if not head_cells:
        head_cells = [""] * ncol
    head_cells = head_cells + [""] * (ncol - len(head_cells))
    aligns = (aligns + ["--"] * ncol)[:ncol]

    lines = ["| " + " | ".join(head_cells) + " |",
             "| " + " | ".join(aligns) + " |"]
    for r in rows_cells:
        if len(r) < ncol:
            r = r + [""] * (ncol - len(r))
        lines.append("| " + " | ".join(r[:ncol]) + " |")
    return "\n".join(lines)


def render_table(content: str, ctx: Ctx) -> str:
    cap, _rest = extract_caption(content)
    ctx.ntab += 1
    n = ctx.ntab
    blocks = parse_blocks(content)
    grid = ""
    for b in blocks:
        if b[0] == "env" and b[1] in ("tabularx", "tabular", "longtable"):
            grid = render_table_grid(b[1], b[3], ctx)
            break
    parts: list[str] = []
    if cap is not None:
        cap_md = convert_inline(join_lines(cap), ctx).strip()
        parts.append(f"**表 {n}**：{cap_md}")
    if grid:
        parts.append(grid)
    ctx.tables.append((n, cap_md if cap is not None else None))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- 列表与其它环境


def split_items(content: str) -> list[str]:
    """只切分当前列表层的 \\item；跳过嵌套环境（如列表项内的子列表）。"""
    pat = re.compile(r"\\(begin|end)\{([A-Za-z*]+)\}|\\item\b")
    starts: list[int] = []
    depth = 0
    pos = 0
    while True:
        m = pat.search(content, pos)
        if not m:
            break
        if m.group(0) == "\\item":
            if depth == 0:
                starts.append(m.start())
        else:
            depth += 1 if m.group(1) == "begin" else -1
        pos = m.end()
    if not starts:
        return []
    items = []
    for k, st in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(content)
        chunk = content[st + len("\\item"):end]
        chunk = re.sub(r"^\s*\[[^\]]*\]", "", chunk, count=1)  # 可选标签
        items.append(chunk)
    return items


def render_list(env: str, content: str, ctx: Ctx) -> str:
    items = split_items(content)
    out: list[str] = []
    for k, it in enumerate(items):
        md = render_blocks(parse_blocks(it), ctx).strip()
        if not md:
            continue
        if env == "enumerate":
            prefix = f"{k + 1}. "
        else:
            prefix = "- "
        lines = md.splitlines()
        pad = " " * len(prefix)
        block = prefix + lines[0]
        for ln in lines[1:]:
            block += "\n" + (pad + ln if ln.strip() else "")
        out.append(block)
    return "\n".join(out)


def render_verbatim(content: str) -> str:
    body = content.strip("\n")
    fence = "```"
    if "```" in body:
        fence = "~~~~"
    return fence + "\n" + body + "\n" + fence


def render_center(content: str, ctx: Ctx) -> str:
    blocks = parse_blocks(content)
    out: list[str] = []
    for b in blocks:
        if b[0] == "text":
            md = render_text_chunk(b[1], ctx)
            if md.strip():
                out.append(md.strip())
        elif b[0] == "env":
            env, opts, inner = b[1], b[2], b[3]
            if env in ("tabular", "tabularx", "longtable"):
                grid = render_table_grid(env, inner, ctx)
                if grid:
                    out.append(grid)
            else:
                md = render_env(env, opts, inner, ctx)
                if md.strip():
                    out.append(md.strip())
    return "\n\n".join(out)


def render_env(env: str, opts: str, content: str, ctx: Ctx) -> str:
    if env in ("figure", "figure*"):
        return render_figure(content, ctx)
    if env in ("table", "table*"):
        return render_table(content, ctx)
    if env == "equation" or env == "equation*":
        ctx.neq += 1
        return "$$\n" + math_block(content) + "\n$$"
    if env in ("align", "align*", "aligned", "gather", "gather*", "multline", "multline*", "eqnarray", "eqnarray*"):
        ctx.neq += 1
        body = math_block(content)
        return "$$\n\\begin{aligned}\n" + body + "\n\\end{aligned}\n$$"
    if env == "verbatim":
        return render_verbatim(content)
    if env == "itemize":
        return render_list("itemize", content, ctx)
    if env == "enumerate":
        return render_list("enumerate", content, ctx)
    if env == "center":
        return render_center(content, ctx)
    if env in ("tabular", "tabularx", "longtable"):
        cap, _ = extract_caption(content)
        parts: list[str] = []
        if env == "longtable" or cap is not None:
            ctx.ntab += 1
            if cap is not None:
                parts.append(f"**表 {ctx.ntab}**：" + convert_inline(join_lines(cap), ctx).strip())
        grid = render_table_grid(env, content, ctx)
        if grid:
            parts.append(grid)
        return "\n\n".join(parts)
    # 未知环境：透明渲染内部
    ctx.warnings.append(f"未知环境 {env}")
    return render_blocks(parse_blocks(content), ctx)


def render_blocks(blocks: list[tuple], ctx: Ctx) -> str:
    out: list[str] = []
    for b in blocks:
        if b[0] == "text":
            md = render_text_chunk(b[1], ctx)
        else:
            md = render_env(b[1], b[2], b[3], ctx)
        if md.strip():
            out.append(md.strip("\n"))
    return "\n\n".join(out)


def convert_tex(tex_path: Path, aux: dict[str, str]) -> tuple[str, Ctx]:
    raw = tex_path.read_text(encoding="utf-8")
    ctx = Ctx(aux, tex_path.name)
    # 去掉注释（在 verbatim 保护下：verbatim 中没有 %，简单处理即可）
    s = preprocess(raw)
    # 去掉 \chapter{...}（标题由笔记 H1 负责）
    ch_m = re.search(r"\\chapter\b", s)
    if ch_m:
        arg, end = cmd_arg(s, ch_m.end())
        if arg is not None:
            s = s[:ch_m.start()] + "\n\n" + s[end:]
    md = render_blocks(parse_blocks(s), ctx)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    return md, ctx


# ---------------------------------------------------------------- 合成笔记


def split_existing(note_path: Path) -> tuple[str, str, str]:
    """返回 (前部: frontmatter+标题+导航/摘要, 正文, 尾部关联)。"""
    text = note_path.read_text(encoding="utf-8")
    # 前部到第一个 '## ' 行（非 frontmatter）
    lines = text.splitlines(keepends=True)
    # 找 frontmatter 结束
    fm_end = 0
    if lines and lines[0].strip() == "---":
        for k in range(1, len(lines)):
            if lines[k].strip() == "---":
                fm_end = k + 1
                break
    first_h2 = None
    for k in range(fm_end, len(lines)):
        if lines[k].startswith("## "):
            first_h2 = k
            break
    if first_h2 is None:
        raise ValueError(f"{note_path.name}: 找不到正文的 '## ' 标题")
    # 尾部：最后一个 '## 关联'
    rel_idx = None
    for k, ln in enumerate(lines):
        if ln.strip().startswith("## 关联"):
            rel_idx = k
    if rel_idx is None or rel_idx < first_h2:
        tail = ""
        body_old = "".join(lines[first_h2:])
    else:
        tail = "".join(lines[rel_idx:])
        body_old = "".join(lines[first_h2:rel_idx])
    head = "".join(lines[:first_h2]).rstrip("\n") + "\n"
    return head, body_old, tail


HEADER_NOTE = (
    "> [!note] 完整版（LaTeX 日志全文转换）\n"
    "> 本页正文由 `日志/chapters/{tex}` 逐段转换而来，含全部正文、公式、图、表与代码清单；"
    "原始 LaTeX 见 [[{tex}|LaTeX 原文]]。\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只写预览到 outputs/md_preview/")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "md_preview"))
    args = ap.parse_args()

    aux = parse_aux(AUX)
    preview = Path(args.out_dir)
    preview.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        TEX_COPY.mkdir(parents=True, exist_ok=True)

    for note_name, tex_name in PAIRS:
        tex_path = CH_DIR / tex_name
        note_path = NOTES / note_name
        md, ctx = convert_tex(tex_path, aux)
        head, body_old, tail = split_existing(note_path)
        header = HEADER_NOTE.format(tex=tex_name)
        new = head + "\n" + header + "\n" + md + "\n" + (("\n" + tail) if tail else "")
        new = re.sub(r"\n{3,}", "\n\n", new)
        out_path = (preview / note_name) if args.dry_run else note_path
        out_path.write_text(new, encoding="utf-8")
        if not args.dry_run:
            shutil.copy2(tex_path, TEX_COPY / tex_name)
        # 诊断
        leftovers = sorted(set(re.findall(r"\\[A-Za-z]+", md)))
        print(f"{tex_name}: md {len(md)} chars | 图 {ctx.nfig}（嵌入 {ctx.n_imgs}）| 表 {ctx.ntab} "
              f"| 章节 {ctx.nsec} | 警告 {len(ctx.warnings)} | 残留命令 {len(leftovers)}")
        if ctx.warnings:
            from collections import Counter
            print("   warn:", Counter(ctx.warnings).most_common(12))
        if leftovers:
            print("   leftover:", leftovers[:30])
        # 检查 markdown 表格列数是否一致 & 未转换环境
        if "\\begin{" in md or "\\end{" in md:
            for m in re.finditer(r"\\begin\{[^}]+\}|\\end\{[^}]+\}", md):
                print("   !env leftover:", m.group(0))
        for ln_no, ln in enumerate(md.splitlines(), 1):
            if ln.startswith("|") and not ln.startswith("|---") and ln.count("|") < 2:
                print("   !row", ln_no, ln[:80])
    print("done" + (" (dry-run preview)" if args.dry_run else " -> RADAR_Obsidian"))


if __name__ == "__main__":
    main()
