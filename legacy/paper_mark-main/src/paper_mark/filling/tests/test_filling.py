"""filling 模块单测 —— 全部用桩 VLM，秒级，不依赖模型与真实数据。

测的重点：**「怎么问」和「怎么收」**，因为 CV 部分已经删掉了（填空交给 VLM）。
"""
from __future__ import annotations

import json

from pathlib import Path

import numpy as np
import pytest

from paper_mark.filling import (
    FILLING_VERSION,
    FillingResult,
    build_prompt,
    parse_reply,
    preprocess,
    read,
)


class StubVLM:
    """记录调用并返回预设字符串。"""

    def __init__(self, reply: str = "{}"):
        self.reply = reply
        self.calls: list[tuple[tuple[int, int], str]] = []

    def __call__(self, image, prompt):
        self.calls.append((image.size, prompt))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def block(h: int = 80, w: int = 400) -> np.ndarray:
    """白纸 + 几条横线的合成填空块。"""
    img = np.full((h, w), 240, dtype=np.uint8)
    for y in (30, 60):
        img[y:y + 2, 40:w - 40] = 60
    return img


# ---- prompt：必须把题号讲清楚 ------------------------------------------------

def test_prompt_lists_every_qnum_as_json_keys():
    """每个空标识都要以 JSON 键的形状出现，模型照抄结构比读列表稳。"""
    p = build_prompt(["56", "57", "58"])
    for q in ("56", "57", "58"):
        assert f'"{q}": ""' in p


def test_prompt_demands_json_and_blank_rule():
    """两条硬要求都要写进 prompt：只输出 JSON、空题留空。

    空题规则不可省：VLM 对空白图有编造倾向，实测会硬凑答案。
    """
    p = build_prompt(["1"])
    assert "JSON" in p
    assert '""' in p          # 空串
    assert "留空" in p


def test_prompt_stays_short():
    """prompt 必须短。这不是洁癖，是实测结论。

    详细版（396 字，6 条规则 + 示例 + 警告）把 √14/4 读成 √4/4 的比例是 50.0%，
    极简版 62.5%。指令越长，模型越用先验改写图像。所以给个上限卡死：
    单空 prompt 不许超过 80 字。
    """
    assert len(build_prompt(["12"])) <= 80


def test_prompt_has_no_latex_rules():
    """别再往 prompt 里塞 LaTeX 规则 —— 模型不提也会输出 LaTeX，
    而「根号写成 \\sqrt{x}」这句本身就在暗示它该看到根号。"""
    p = build_prompt(["13"])
    assert "LaTeX" not in p
    assert "sqrt" not in p


def test_prompt_rejects_empty_qs():
    with pytest.raises(ValueError, match="不能为空"):
        build_prompt([])


# ---- 解析：三种返回形态都要能收 ----------------------------------------------

def test_parse_plain_json():
    out = parse_reply('{"56": "paints", "57": "luxurious"}', ["56", "57"])
    assert out == {"56": "paints", "57": "luxurious"}


def test_parse_strips_markdown_fence():
    """模型经常包一层 ```json，不能因此判失败。"""
    reply = '```json\n{"56": "a"}\n```'
    assert parse_reply(reply, ["56"]) == {"56": "a"}


def test_parse_extracts_json_from_prose():
    """JSON 前后带解释文字时，截取花括号区间。"""
    reply = '好的，识别结果是：\n{"56": "a", "57": "b"}\n以上。'
    assert parse_reply(reply, ["56", "57"]) == {"56": "a", "57": "b"}


def test_parse_fills_missing_keys_with_empty():
    """模型漏了某个键时补空串，不能少键 —— 下游按键取值。"""
    out = parse_reply('{"56": "a"}', ["56", "57"])
    assert out == {"56": "a", "57": ""}


def test_parse_ignores_extra_keys():
    out = parse_reply('{"56": "a", "99": "x"}', ["56"])
    assert out == {"56": "a"}


def test_parse_normalizes_blank_tokens():
    """VLM 用各种写法表示「没写」，统一成空串。"""
    reply = json.dumps({"1": "（空）", "2": "未作答", "3": "-", "4": "null", "5": "x"})
    out = parse_reply(reply, ["1", "2", "3", "4", "5"])
    assert out == {"1": "", "2": "", "3": "", "4": "", "5": "x"}


def test_parse_strips_wrapping_parens():
    """有些模型把答案包在括号里，要剥掉。"""
    assert parse_reply('{"1": "(2.5)"}', ["1"]) == {"1": "2.5"}


def test_parse_single_q_falls_back_to_raw_text():
    """只有一个空、模型返回纯文本时，整段就是答案。"""
    assert parse_reply("\\frac{3}{5}", ["12"]) == {"12": "\\frac{3}{5}"}


def test_parse_multi_q_without_json_marks_all_blank():
    """多空却没有 JSON：无法确定对应关系，宁可全置空也不瞎配。"""
    out = parse_reply("paints luxurious a", ["56", "57", "58"])
    assert out == {"56": "", "57": "", "58": ""}


def test_parse_tolerates_loose_keys():
    """模型把键写成「第56题」也要认出来。"""
    out = parse_reply('{"第56题": "a"}', ["56"])
    assert out == {"56": "a"}


# ---- 主接口 -----------------------------------------------------------------

def test_read_returns_dict_keyed_by_qnum():
    vlm = StubVLM('{"56": "paints", "57": ""}')
    r = read(block(), ["56", "57"], vlm)
    assert r.texts == {"56": "paints", "57": ""}
    assert r.written == ["56"]
    assert r.blank == ["57"]


def test_read_passes_pil_image_and_prompt():
    vlm = StubVLM('{"1": "x"}')
    read(block(60, 300), ["1"], vlm)
    assert len(vlm.calls) == 1
    size, prompt = vlm.calls[0]
    assert isinstance(size, tuple) and len(size) == 2
    assert "1" in prompt and "JSON" in prompt


def test_read_includes_system_prompt_by_default():
    """system prompt 默认要带上 —— 实测删掉它准确率从 62.5% 掉到 50.0%。

    这句是「只看手写、别管印刷」的锚，没有它模型遇到淡字迹会返回空。
    """
    vlm = StubVLM('{"1": "x"}')
    read(block(), ["1"], vlm)
    _, prompt = vlm.calls[0]
    assert "只转录学生手写的答案内容" in prompt


def test_read_can_drop_system_prompt_for_ab():
    """调试做 A/B 时要能关掉 system，否则只能改源码。"""
    vlm = StubVLM('{"1": "x"}')
    read(block(), ["1"], vlm, system_prompt=None)
    _, prompt = vlm.calls[0]
    assert "只转录学生手写的答案内容" not in prompt
    assert "JSON" in prompt


def test_read_preprocess_upscales():
    """送模型的图要比原块大 —— 填空的字小，放大后识别率更好。"""
    vlm = StubVLM('{"1": "x"}')
    read(block(60, 300), ["1"], vlm, upscale=2.0)
    (w, h), _ = vlm.calls[0]
    assert w == 600 and h == 120


def test_read_caps_huge_images():
    """超大图要压到 MAX_SIDE 以内，否则推理慢到不可用。"""
    from paper_mark.filling import MAX_SIDE

    vlm = StubVLM('{"1": "x"}')
    read(np.full((1500, 3000), 240, np.uint8), ["1"], vlm, upscale=2.0)
    (w, h), _ = vlm.calls[0]
    assert max(w, h) <= MAX_SIDE


def test_read_accepts_bgr():
    """调用方可能传彩色块，要能自己转灰度而不是报错。"""
    vlm = StubVLM('{"1": "x"}')
    r = read(np.full((60, 300, 3), 200, np.uint8), ["1"], vlm)
    assert r.texts == {"1": "x"}


def test_vlm_failure_does_not_raise():
    """单块失败不能让整页转录崩掉，要返回可辨识的错误标记。"""
    r = read(block(), ["12"], StubVLM(RuntimeError("上游 503")))
    assert r.texts == {"12": ""}
    assert r.error
    assert "503" in next(iter(r.error.values()))


def test_non_json_reply_with_multiple_qs_is_flagged():
    """多空、返回不是 JSON：无法对应，要标出来让人复核。"""
    r = read(block(), ["56", "57"], StubVLM("paints luxurious"))
    assert r.texts == {"56": "", "57": ""}
    assert r.error, "这种静默全空必须留痕"


def test_read_rejects_empty_block():
    with pytest.raises(ValueError, match="空图"):
        read(np.zeros((0, 0), np.uint8), ["1"], StubVLM())


def test_read_rejects_empty_qs():
    with pytest.raises(ValueError, match="不能为空"):
        read(block(), [], StubVLM())


# ---- 结果对象 ---------------------------------------------------------------

def test_as_dict_is_json_serialisable_and_sorted():
    r = FillingResult(texts={"10": "b", "9": "a", "56": "c"})
    d = r.as_dict()
    json.dumps(d)                        # 不抛即可
    keys = list(d["texts"])
    assert keys == ["9", "10", "56"], f"应按题号数值排序，实际 {keys}"


def test_version_is_declared():
    assert FILLING_VERSION
    assert isinstance(FILLING_VERSION, str)


# ---- 空清单：拆分的粒度与命名 ------------------------------------------------

UNITS = Path(__file__).resolve().parents[4] / "configs" / "fill_units.json"


@pytest.mark.skipif(not UNITS.is_file(), reason="缺少 configs/fill_units.json")
def test_physics_q14_has_group_prefix():
    """物理 14 的空标识必须带组号 Ⅰ/Ⅱ。

    卷面 Ⅰ 和 Ⅱ **都有 (1)(2)(3)(4)**。若写成 "14-1"、"14-2"，
    两组直接重号，VLM 返回的 JSON 键会互相覆盖，人工也分不清是哪一组。
    """
    from paper_mark.filling import load_units

    units = load_units("14", "Physics", UNITS)
    assert units is not None
    assert len(units) == 11, f"物理 14 应有 11 个空，实际 {len(units)}"
    assert all(u.startswith("14-I-") or u.startswith("14-II-") for u in units), units
    # Ⅰ 5 个（含 (3) 的 cm / J 两空），Ⅱ 6 个（含 (2) 的 ①②）
    assert sum(1 for u in units if u.startswith("14-I-")) == 5
    assert sum(1 for u in units if u.startswith("14-II-")) == 6
    assert len(set(units)) == 11, "不能重号"


@pytest.mark.skipif(not UNITS.is_file(), reason="缺少 configs/fill_units.json")
def test_same_line_double_blank_is_split():
    """同一行有两个空的必须拆开。

    物理 Ⅰ(3) 是「___ cm」和「___ J」两个空；Ⅱ(2) 是「① ___」和「② ___」。
    合在一起会让模型把两个答案写成一句话。
    """
    from paper_mark.filling import load_units

    units = load_units("14", "Physics", UNITS)
    assert "14-I-3-a" in units and "14-I-3-b" in units
    assert "14-II-2-a" in units and "14-II-2-b" in units


@pytest.mark.skipif(not UNITS.is_file(), reason="缺少 configs/fill_units.json")
def test_english_units_match_score_sheet_columns():
    """英语 56-65 在评分表是 10 列（56(1.5)..65(1.5)），空清单要一致。"""
    from paper_mark.filling import load_units

    units = load_units("56-65", "English", UNITS)
    assert units == [str(i) for i in range(56, 66)]


@pytest.mark.skipif(not UNITS.is_file(), reason="缺少 configs/fill_units.json")
def test_math_fill_is_one_blank_per_question():
    """数学 12/13/14 各只有一个答案线，评分表也各一列，保持一题一个键。"""
    from paper_mark.filling import load_units

    for q in ("12", "13", "14"):
        assert load_units(q, "Math", UNITS) == [q]


def test_load_units_returns_none_when_unconfigured():
    """没配的块返回 None，由调用方回退 —— 本模块不该猜怎么展开。"""
    from paper_mark.filling import load_units

    assert load_units("1-18", "Chinese", UNITS) is None
    assert load_units("99", "Math", UNITS) is None


def test_load_units_returns_none_for_missing_file(tmp_path):
    from paper_mark.filling import load_units

    assert load_units("14", "Physics", tmp_path / "nope.json") is None


def test_load_units_rejects_duplicates(tmp_path):
    """重号必须在加载阶段挡住，不能等到 VLM 返回才发现键被覆盖。"""
    from paper_mark.filling import load_units

    p = tmp_path / "u.json"
    p.write_text(json.dumps({"Physics": {"14": ["14-1", "14-1"]}}), encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_units("14", "Physics", p)


def test_load_units_rejects_empty_list(tmp_path):
    from paper_mark.filling import load_units

    p = tmp_path / "u.json"
    p.write_text(json.dumps({"Physics": {"14": []}}), encoding="utf-8")
    with pytest.raises(ValueError, match="非空列表"):
        load_units("14", "Physics", p)


def test_prompt_with_grouped_units_keeps_them_distinct():
    """带组号的 11 个空写进 prompt 后，每个都要能单独认出来。"""
    from paper_mark.filling import load_units

    units = load_units("14", "Physics", UNITS)
    p = build_prompt(units)
    for u in units:
        assert u in p
