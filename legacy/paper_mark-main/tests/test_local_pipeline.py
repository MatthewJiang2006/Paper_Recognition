"""分块分工流水线的测试。

重点验证**分派规则**，不测模型精度（那需要真模型和真图，见 eval/）。
用桩替换 VLM，让这些测试在无 GPU、无模型的环境里也能跑。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from paper_mark.crop import Block, Template
from paper_mark.transcription import local_pipeline as LP


class StubVLM:
    """记录被调用的次数和收到的提示词，返回固定文本。"""

    def __init__(self, reply: str = "[空白]"):
        self.reply = reply
        self.calls: list[str] = []

    def __call__(self, image, prompt: str) -> str:
        self.calls.append(prompt)
        return self.reply


LAYOUT_DOC = {
    "_version": "test",
    "Math": {
        "1-8": {
            "cell": [8, 8], "border": 1, "pitch": 10,
            "items": [
                {"q": 1, "x": 4, "y": 4, "n": 4},
                {"q": 2, "x": 44, "y": 4, "n": 4},
                {"q": 3, "x": 84, "y": 4, "n": 4},
                {"q": 4, "x": 124, "y": 4, "n": 4},
                {"q": 5, "x": 4, "y": 44, "n": 4},
                {"q": 6, "x": 44, "y": 44, "n": 4},
                {"q": 7, "x": 84, "y": 44, "n": 4},
                {"q": 8, "x": 124, "y": 44, "n": 4},
            ],
        },
        "9-11": {
            "cell": [8, 8], "border": 1, "pitch": 10, "multi": True,
            "items": [
                {"q": 9, "x": 4, "y": 4, "n": 4},
                {"q": 10, "x": 4, "y": 24, "n": 4},
                {"q": 11, "x": 4, "y": 44, "n": 4},
            ],
        },
    },
}


@pytest.fixture(scope="module")
def layout_path(tmp_path_factory) -> str:
    """写一份最小涂卡版面，块是 300x100，格子放得下。"""
    p = tmp_path_factory.mktemp("omr") / "layout.json"
    p.write_text(json.dumps(LAYOUT_DOC), encoding="utf-8")
    return str(p)


def make_page(h: int = 800, w: int = 600) -> np.ndarray:
    """造一张灰底图，保证每块都有非零像素。"""
    g = np.full((h, w), 240, dtype=np.uint8)
    g[:, ::40] = 60          # 竖线，模拟印刷表格线
    return g


def make_tpl() -> Template:
    """一页两栏的假模板。

    坐标是**绝对像素**（不再有 ``columns`` + ``col`` 两段式），这正是模板
    v2 的核心变化：一道题一个矩形，不再从栏宽推。
    """
    return Template(
        subject="Math", page="1", size=(600, 800),
        blocks=[
            Block("1-8", "choice", 0, 100, 300, 200),
            Block("9-11", "choice", 0, 200, 300, 300),
            Block("12", "fill", 0, 300, 300, 400),
            Block("13", "fill", 0, 400, 300, 500),
            Block("15", "subjective", 300, 100, 600, 700),
        ],
    )


def run_page(gray=None, tpl=None, vlm=None, layout=None):
    """走「切块 → 转录」两步。"""
    from paper_mark.crop import crop_blocks

    g = make_page() if gray is None else gray
    t = make_tpl() if tpl is None else tpl
    blocks = crop_blocks(g, t)
    return LP.transcribe_blocks(blocks, t, vlm, choice_layout=layout)


def test_dispatch_choice_filling_subjective(layout_path):
    """三条路分工，不许混：

    * ``choice``      → choice 模块（纯 CV，碰都不碰模型）
    * ``fill``        → filling 模块（走 VLM，但要求 JSON 返回）
    * ``subjective``  → 整块自由转录（走 VLM，纯文本返回）
    """
    stub = StubVLM("$x=1$")
    results = run_page(vlm=stub, layout=layout_path)

    by_q = {r.q: r for r in results}
    assert by_q["1-8"].source == "choice"
    assert by_q["9-11"].source == "choice"
    assert by_q["12"].source == "filling"
    assert by_q["13"].source == "filling"
    assert by_q["15"].source == "vlm"          # subjective

    # VLM 只该被调用 3 次（12/13/15），涂卡块一次都不该碰
    assert len(stub.calls) == 3

    # 填空块必须拿到逐题答案字典，不是一坨文本
    assert isinstance(by_q["12"].answers, dict)
    assert by_q["12"].answers, "填空题应产出 {题号: 答案}"


def test_choice_block_expands_to_individual_questions(layout_path):
    """涂卡块要把 "1-8" 这种区间展开成逐题答案。"""
    results = run_page(vlm=StubVLM(), layout=layout_path)
    b18 = next(r for r in results if r.q == "1-8")
    assert set(b18.answers) == set(range(1, 9))
    b911 = next(r for r in results if r.q == "9-11")
    assert set(b911.answers) == {9, 10, 11}


def test_subjective_prompt_stays_minimal(layout_path):
    """主观题的提示词必须保持极简，这是精度约束，不是风格偏好。

    消融实验：任何附加指令（代码围栏、图形占位、无旁白、看不清标记、
    甚至一句等长的无关填充）都会让学生1第13题的 √14/4 被读成 √4/4。
    本测试是**防回退护栏**：以后有人想"顺手补一条规则"时会被挡下。

    **只约束主观题**（``type == "subjective"``）。填空题走 filling 模块，
    prompt 里必须写清 JSON 格式与空题规则，不能要求它短。
    """
    b = Block("15", "subjective", 0, 100, 300, 200)
    tpl = Template(subject="Math", page="1", size=(600, 800),
                   blocks=[b, Block("1-8", "choice", 0, 100, 300, 100)])
    stub = StubVLM()
    from paper_mark.crop import crop_blocks
    g = make_page()
    tpl2 = Template(subject="Math", page="1", size=(600, 800), blocks=[b])
    LP.transcribe_blocks(crop_blocks(g, tpl2), tpl2, stub, choice_layout=None)

    assert stub.calls, "VLM 没被调用"
    for p in stub.calls:
        assert p == LP.BLOCK_PROMPT
        for banned in ("代码围栏", "[图形", "无法辨认", "旁白", "逐笔核对"):
            assert banned not in p, f"提示词不该包含 {banned!r}，会降低精度"
        assert len(p) < 40, f"提示词过长（{len(p)} 字），会降低精度"


def test_clean_strips_code_fence():
    assert LP._clean("```markdown\nabc\n```") == "abc"
    assert LP._clean("```\nx\n") == "x"
    assert LP._clean("plain") == "plain"
    assert LP._clean("") == ""
    assert LP._clean(None) == ""


def test_vlm_failure_does_not_break_page(layout_path):
    """单块抛异常时，其余块仍要产出，失败的块要留痕。

    两种失败标记，取决于走哪条路：
    * 主观题：``text`` 以 ``[ERROR]`` 开头
    * 填空题：``answers`` 全空 + ``need_review`` 里有错误说明
      （填空走 filling 模块，结构化返回，不再往文本里塞错误串）
    """

    def boom(image, prompt):
        raise RuntimeError("上游 503")

    results = run_page(vlm=boom, layout=layout_path)
    assert len(results) == 5                       # 一块都没少
    failed = []
    for r in results:
        if r.source == "choice":
            continue
        if r.text.startswith("[ERROR]"):
            failed.append(r)
        elif r.source == "filling" and r.need_review and not any(r.answers.values()):
            failed.append(r)
    assert len(failed) == 3, f"应有 3 个块留痕，实际 {[f.q for f in failed]}"


def test_blank_detection(layout_path):
    """空白卷要全部判为空。

    填空题走 JSON 协议，模型返回 ``{}``（没有内容）；
    主观题返回 ``[空白]``。两条路都必须落到 ``blank=True``。
    """
    def blank_vlm(image, prompt):
        # 填空题的 prompt 里要求 JSON，返回空对象；主观题返回 [空白] 标记
        return "{}" if "JSON" in prompt else "[空白]"

    results = run_page(vlm=blank_vlm, layout=layout_path)
    fills = [r for r in results if r.type in ("fill", "subjective")]
    assert all(r.blank for r in fills), [
        (r.q, r.type, r.text, r.answers) for r in fills if not r.blank
    ]


def test_as_dict_is_json_serialisable(layout_path):
    results = run_page(vlm=StubVLM("x"), layout=layout_path)
    json.dumps([r.as_dict() for r in results], ensure_ascii=False)


def test_size_mismatch_raises():
    """尺寸与模板不符**必须报错**，不能静默切错。

    行为变更（v3 起）：以前靠印刷框自适应，尺寸不符只是精度下降；
    现在纯按模板坐标切，尺寸不符就是坐标全错，必须立刻抛异常。
    """
    from paper_mark.crop import TemplateMismatch

    tpl = make_tpl()                        # 声明 600x800
    small = np.full((100, 100), 255, dtype=np.uint8)
    with pytest.raises(TemplateMismatch):
        run_page(gray=small, tpl=tpl, vlm=StubVLM("x"), layout=None)


def test_crop_source_reported_for_transparency(layout_path):
    """每个块都要说明边界来自哪里。现在只有一种来源：模板。"""
    results = run_page(vlm=StubVLM("x"), layout=layout_path)
    assert all(r.crop_source == "template" for r in results)


# ---------------------------------------------------------------------------
# LaTeX 格式规整
# ---------------------------------------------------------------------------

def test_tidy_latex_removes_padding_spaces():
    """最简提示词下模型会输出 `1 2 . \\frac { 3 } { 5 }`，要规整成正常 LaTeX。"""
    assert LP._tidy_latex("$$1 2 . - \\frac { 3 } { 5 }$$") == "12. $-\\frac{3}{5}$"
    assert LP._tidy_latex("$$1 3 . \\frac { \\sqrt { 1 4 } } { 4 }$$") == "13. $\\frac{\\sqrt{14}}{4}$"


def test_tidy_latex_keeps_space_after_control_word():
    """`\\therefore x` 不能变成 `\\thereforex`——那会被解析成不存在的命令。"""
    out = LP._tidy_latex("$$\\therefore x^2 - x$$")
    assert "\\thereforex" not in out
    assert "\\therefore x" in out


def test_tidy_latex_leaves_clean_input_alone():
    s = "13. $\\frac{\\sqrt{14}}{4}$"
    assert LP._tidy_latex(s) == s


def test_tidy_latex_handles_mixed_prose():
    out = LP._tidy_latex("普通文字 $x = 1$ 后面还有字")
    assert out == "普通文字 $x=1$ 后面还有字"


# ---------------------------------------------------------------------------
# 跨页拼接：续页必须接回主体
# ---------------------------------------------------------------------------

def test_tidy_latex_preserves_english_inside_math_env():
    """英语整句被包进 $$...$$ 时不许挤压词间空格。

    实测 bug：`$$I hope this activity...$$` 被压成
    `$$Ihopethisactivity...$$`，完全不可读。
    """
    s = "$$I hope this extra-curricular activity will be a huge success$$"
    assert LP._tidy_latex(s) == s


def test_tidy_latex_still_squeezes_real_math():
    """真正的数学表达式仍要压空白，别因为上面那条就全放过。"""
    assert LP._tidy_latex("$$x = 1$$") == "$$x=1$$"
    assert LP._tidy_latex("$$12. \\frac { 3 } { 5 }$$") == "12. $\\frac{3}{5}$"


# ---------------------------------------------------------------------------
# 选择题块：题号必须以版面为准，不能用块题号展开
# ---------------------------------------------------------------------------

def test_choice_qnums_come_from_layout_not_from_block_label(tmp_path):
    """语文这种跳号卷，题号必须来自版面，不能从块题号 "1-18" 展开。

    真实 bug：块题号写 "1-18"，expand_qnums 会展开成 1..18 共 18 个题号，
    但卷面只印了 10 格（1,2,3,6,7,10,11,12,15,18）。多出来的
    4、5、8、9 等题号值是空串，下游会误判成「学生这题没涂」。
    """
    doc = {
        "_version": "test",
        "Chinese": {
            "1-18": {
                "cell": [8, 8], "border": 1, "pitch": 10,
                "items": [
                    {"q": 1, "x": 4, "y": 4, "n": 4},
                    {"q": 3, "x": 44, "y": 4, "n": 4},
                    {"q": 6, "x": 4, "y": 44, "n": 4},
                ],
            },
        },
    }
    lp = tmp_path / "layout.json"
    lp.write_text(json.dumps(doc), encoding="utf-8")

    tpl = Template(
        subject="Chinese", page="1", size=(600, 800),
        blocks=[Block("1-18", "choice", 0, 100, 300, 200)],
    )
    g = make_page()
    from paper_mark.crop import crop_blocks

    blocks = crop_blocks(g, tpl)
    res = LP.transcribe_blocks(blocks, tpl, StubVLM(), choice_layout=str(lp))

    choice_res = next(r for r in res if r.q == "1-18")
    assert set(choice_res.answers) == {1, 3, 6}, (
        f"题号应来自版面，实际 {sorted(choice_res.answers)}"
    )
    # 卷面上不存在的题号一个都不能出现
    for bogus in (2, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18):
        assert bogus not in choice_res.answers, f"不该出现不存在的题号 {bogus}"


# ---------------------------------------------------------------------------
# 填空空清单：配置优先，未配置回退
# ---------------------------------------------------------------------------

def test_fill_units_come_from_config_when_present(tmp_path):
    """配置里有的块，必须按清单逐个空问，不能按块题号展开。

    物理 14 有 11 个空，且 Ⅰ/Ⅱ 两组小题号重复。若按块题号展开成 ["14"]，
    模型返回的 11 个答案会全部挤在一个字符串里，既没法逐空核对，
    也看不出哪个空漏读了。
    """
    doc = {"Physics": {"14": ["14-I-1", "14-I-2", "14-II-1", "14-II-2-a"]}}
    up = tmp_path / "units.json"
    up.write_text(json.dumps(doc), encoding="utf-8")

    tpl = Template(subject="Physics", page="1", size=(600, 800),
                   blocks=[Block("14", "fill", 0, 100, 300, 200)])
    captured = {}

    def stub(image, prompt):
        captured["prompt"] = prompt
        return '{"14-I-1": "A", "14-I-2": "C", "14-II-1": "0.640", "14-II-2-a": "2.5"}'

    from paper_mark.crop import crop_blocks
    g = make_page()
    res = LP.transcribe_blocks(crop_blocks(g, tpl), tpl, stub,
                               choice_layout=None, units_path=str(up))

    b = next(r for r in res if r.q == "14")
    assert set(b.answers) == {"14-I-1", "14-I-2", "14-II-1", "14-II-2-a"}
    assert b.answers["14-II-2-a"] == "2.5"
    assert '"14-II-2-a"' in captured["prompt"]


def test_fill_units_fall_back_to_block_label(tmp_path):
    """没配空清单的块，回退到按块题号展开。

    英语 56-65 是一空一题，评分表也是 10 列，展开成 56..65 正好对齐，
    没必要单独配置。
    """
    tpl = Template(subject="English", page="1", size=(600, 800),
                   blocks=[Block("56-58", "fill", 0, 100, 300, 200)])
    missing = tmp_path / "nope.json"
    seen = {}

    def stub(image, prompt):
        seen["prompt"] = prompt
        return '{"56": "a", "57": "b", "58": "c"}'

    from paper_mark.crop import crop_blocks
    g = make_page()
    res = LP.transcribe_blocks(crop_blocks(g, tpl), tpl, stub,
                               choice_layout=None, units_path=str(missing))

    b = next(r for r in res if r.q == "56-58")
    assert set(b.answers) == {"56", "57", "58"}
    assert '"56"' in seen["prompt"] and '"58"' in seen["prompt"]
