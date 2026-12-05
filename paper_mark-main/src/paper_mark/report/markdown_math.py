"""把模型输出的 Markdown + LaTeX 渲染成浏览器可显示的 HTML。

为什么要自己保护数学片段
------------------------
模型输出里 ``$\\frac{3+x}{4+x^2}$`` 混在 Markdown 里，直接丢给 Python-Markdown
会被当成普通文本处理：``\\frac`` 的反斜杠、``\\,`` ``\\;`` 会被转义规则吃掉，
``_`` 会被当成强调标记，``\\begin{aligned} & ... \\\\`` 的换行也可能被吞。

因此这里做「先摘出数学片段 → 转 Markdown → 再把带分隔符的原文回填」：
HTML 里保留 ``$...$`` / ``$$...$$`` 原样，由前端 KaTeX 负责真正的排版。
这样即使 KaTeX 加载失败，页面退化成纯 LaTeX 文本也不会失真。

只决定「怎么显示」，不修改任何识别出的文字内容。
"""

from __future__ import annotations

import html
import re
from xml.etree import ElementTree as etree

import markdown
from markdown.extensions import Extension
from markdown.inlinepatterns import InlineProcessor

# $$...$$（可跨行）；$...$（不跨行、内部不含 $）
_MATH_RE = re.compile(r"\$\$(.+?)\$\$|(?<!\$)\$(?!\$)([^\n$]+?)\$(?!\$)", re.S)
_TOKEN_TMPL = "PMMATH{index}Z"
_TOKEN_RE = re.compile(r"PMMATH(\d+)Z")

# 模型输出是「不可信文本」：把潜在的 HTML 标签起始尖括号实体化，
# 否则 <script>/<div> 会被 Python-Markdown 原样放行到页面里
_RAW_TAG_OPEN = re.compile(r"<(?=[a-zA-Z/!])")

# 规范里约定的「无法辨认」标记，单独高亮，便于人工定位
_UNREADABLE_RE = re.compile(r"\[(?:无法辨认|无法看清|看不清|识别不清)\]")

_STRIKE_PATTERN = r"~~(.+?)~~"


class _StrikeInline(InlineProcessor):
    """``~~内容~~`` → ``<del>``（划掉的内容要保留，不能删）。"""

    def handleMatch(self, m, data):  # noqa: N802 - Python-Markdown 接口命名
        el = etree.Element("del")
        el.text = m.group(1)
        return el, m.start(0), m.end(0)


class StrikeExtension(Extension):
    """Python-Markdown 内置没有 ``~~删除线~~``，这里补一个最小的。"""

    def extendMarkdown(self, md):  # noqa: N802 - Python-Markdown 接口命名
        md.inlinePatterns.register(_StrikeInline(_STRIKE_PATTERN, md), "pm_strike", 175)


class MathProtector:
    """在 Markdown 转换前后搬运数学片段，避免被 Markdown 语法吃掉。"""

    def __init__(self) -> None:
        self.spans: dict[str, tuple[str, str]] = {}

    def protect(self, text: str) -> str:
        def repl(match: re.Match[str]) -> str:
            if match.group(1) is not None:
                kind, body = "display", match.group(1)
            else:
                kind, body = "inline", match.group(2)
            token = _TOKEN_TMPL.format(index=len(self.spans))
            self.spans[token] = (kind, body)
            return token

        return _MATH_RE.sub(repl, text)

    def _wrap(self, token: str) -> str:
        kind, body = self.spans.get(token, ("inline", token))
        raw = html.escape(body, quote=False)
        # 统一用 <span>：块级公式常与正文同段，用 <div> 会嵌套进 <p> 里导致浏览器拆解
        if kind == "display":
            return f'<span class="math-display">$${raw}$$</span>'
        return f'<span class="math-inline">${raw}$</span>'

    def restore(self, rendered: str) -> str:
        return _TOKEN_RE.sub(lambda m: self._wrap(m.group(0)), rendered)


def render_math_markdown(text: str) -> str:
    """Markdown（含 LaTeX）→ HTML 片段；数学分隔符原样保留，由前端 KaTeX 排版。"""
    if not text or not text.strip():
        return '<p class="empty">（本页没有输出内容）</p>'

    protector = MathProtector()
    body = protector.protect(text.replace("\r\n", "\n").replace("\r", "\n"))
    body = _RAW_TAG_OPEN.sub("&lt;", body)

    converter = markdown.Markdown(
        extensions=["extra", "sane_lists", "nl2br", StrikeExtension()],
        output_format="html",
    )
    rendered = protector.restore(converter.convert(body))
    return _UNREADABLE_RE.sub(
        lambda m: f'<span class="unreadable">{m.group(0)}</span>', rendered
    )
