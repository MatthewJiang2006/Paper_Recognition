"""对照页渲染测试：Markdown + LaTeX 不能被 Markdown 语法吃掉。"""

from __future__ import annotations

from paper_mark.report.markdown_math import render_math_markdown


def test_inline_math_survives():
    html = render_math_markdown(r"当 $x=1$ 时 $f(x)=\frac{3+x}{4+x^2}$")
    assert html.count('class="math-inline"') == 2
    assert r"\frac{3+x}{4+x^2}" in html
    assert "<p>" in html


def test_display_math_becomes_block():
    html = render_math_markdown("$$\n\\therefore \\frac{a}{b} = 0\n$$")
    assert 'class="math-display"' in html
    assert r"\therefore \frac{a}{b} = 0" in html


def test_underscore_and_braces_not_eaten():
    text = r"$\left\{\begin{array}{l} a_1 \\ a_2 \end{array}\right.$"
    html = render_math_markdown(text)
    assert r"\left\{" in html
    assert r"\begin{array}{l}" in html
    assert "<em>" not in html  # 数学里的下划线不该被当成强调


def test_strike_is_preserved_as_del():
    html = render_math_markdown("划掉：~~x=3~~，改为 $x=4$")
    assert "<del>x=3</del>" in html
    assert 'class="math-inline"' in html


def test_unreadable_marker_highlighted():
    html = render_math_markdown("答案 [无法辨认] 后略")
    assert 'class="unreadable"' in html
    assert "[无法辨认]" in html


def test_html_special_chars_escaped():
    html = render_math_markdown(r"$a < b > c$" + "\n\n普通 <script>alert(1)</script>")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "math-inline" in html


def test_empty_text():
    assert "没有输出内容" in render_math_markdown("   ")
