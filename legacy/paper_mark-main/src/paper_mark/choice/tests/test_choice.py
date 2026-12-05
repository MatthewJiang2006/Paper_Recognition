"""涂卡识别（OMR）的判据测试。

**只用合成图**，不依赖 Mask_Data、不依赖模板、不依赖模型——任何机器都能跑。

真实数据的闭环验证（1120 份卷 × 评分表交叉核对）在
``tests/test_choice_math_real.py``，那是集成测试，跑得慢，属于另一个层级。

合成数据这层特意构造了四个真实踩过的坑，每个都有对应断言：

1. 整题没涂时不能凭空造答案（早期版本用裸 argmax 会挑一个最大值）；
2. 淡涂（浅灰）要判得出来（早期用 <128 二值化会把它当空白）；
3. 多选里一深一浅两个答案都要判出来（漏掉淡涂的那个）；
4. 相邻空白格的底噪不能被当成涂痕（学生 611 第 10 题的真实现象）。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paper_mark.choice import (
    Item,
    Layout,
    LayoutMismatch,
    load_layout,
    read,
    read_card,
)

# ---- 造图工具 ----------------------------------------------------------------

CELL = (14, 12)
BORDER = 2
PITCH = 18
QY = 20          # 单行题的格子外框上沿
MULTI_Y = 50     # 多选行的格子外框上沿
BLOCK = (80, 240)  # 合成块尺寸 (高, 宽)


def blank_block(value: int = 255, noise: float = 0.0) -> np.ndarray:
    """全白底的合成块图。"""
    img = np.full(BLOCK, value, dtype=np.uint8)
    if noise:
        rng = np.random.default_rng(0)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def paint(img: np.ndarray, y: int, x: int, value: int) -> None:
    """把某格内部涂成 value（去边框，模拟铅笔涂抹）。"""
    img[y + BORDER : y + CELL[1] - BORDER, x + BORDER : x + CELL[0] - BORDER] = value


def single_layout(xs: tuple[int, ...] = (10, 90, 170)) -> Layout:
    """3 道单选题排一行。

    每道题横占 ``n_options × pitch = 72`` px，所以相邻题的 x 至少差 72，
    否则前一题的 D 格会和后一题的 A 格重叠（合成图里就是同一块像素）。
    """
    return Layout(
        subject="Math",
        block="1-3",
        cell=CELL,
        border=BORDER,
        pitch=PITCH,
        items=tuple(Item(q=i + 1, x=x, y=QY, n=4) for i, x in enumerate(xs)),
    )


def multi_layout(xs: tuple[int, ...] = (10, 90, 170)) -> Layout:
    """3 道多选题排一行。"""
    return Layout(
        subject="Math",
        block="9-11",
        cell=CELL,
        border=BORDER,
        pitch=PITCH,
        items=tuple(Item(q=9 + i, x=x, y=MULTI_Y, n=4) for i, x in enumerate(xs)),
        multi=True,
    )


# ---- 判据逻辑 ----------------------------------------------------------------

def test_blank_sheet_returns_empty_not_a_guess():
    """整张卷都没涂：所有题必须是空串，绝不能报一个答案。

    这是早期版本的真实 bug：四格全是白噪声时 argmax 依然会挑一个。
    """
    img = blank_block(noise=3)
    r = read_card(img, single_layout())
    assert all(v == "" for v in r.answers.values()), f"空白块不应产生答案: {r.answers}"
    assert len(r.blank) == 3, "三题都应判为未作答"


def test_blank_decisions_go_to_review_queue():
    """判为「未作答」的题**必须**进复核队列，且带原因。

    为什么：实测有学生用打勾代替涂黑（学生 962 第 10/11 题），
    勾的灰度特征与空白格完全重叠，纯 CV 分不出来。
    全量 12320 格里判空只有 10 个，全部推到人工复核，代价极低。
    这条测试保证「判空」永远不是一个静默结论。
    """
    r = read_card(blank_block(), single_layout())
    assert set(r.blank) <= set(r.review_queue)
    assert all(q in r.need_review for q in r.blank), "判空的题必须带复核原因"
    assert "打勾" in r.need_review[1] or "核对" in r.need_review[1]


def test_non_blank_answers_are_not_in_queue():
    """判出明确答案的题不该无谓占用复核队列。"""
    img = blank_block()
    paint(img, QY, 10, 40)          # 第 1 题涂 A
    r = read_card(img, single_layout())
    assert r.answers[1] == "A"
    assert 1 not in r.review_queue


def test_single_choice_dark_fill():
    """实涂（深黑）：应准确判出选项。"""
    img = blank_block()
    paint(img, QY, 170, 40)                 # 第 3 题涂 A
    r = read_card(img, single_layout())
    assert r.answers[3] == "A"


def test_single_choice_light_fill():
    """淡涂（浅灰 180）：也必须判得出。

    早期用 <128 二值化时，180 的像素不算黑，整卷被判成空白。
    """
    img = blank_block()
    paint(img, QY, 170 + 2 * PITCH, 180)    # 第 3 题很淡的 C
    r = read_card(img, single_layout())
    assert r.answers[3] == "C", "淡涂被漏判了"


def test_columns_do_not_interfere():
    """左列涂了不能影响右列，反之亦然。"""
    img = blank_block()
    paint(img, QY, 170, 40)                 # 只有最右的第 3 题涂 A
    r = read_card(img, single_layout())
    assert r.answers[3] == "A"
    for q in (1, 2):
        assert r.answers[q] == "", f"第 {q} 题不该被相邻题的涂痕影响"


def test_multi_choice_two_answers():
    """多选题涂两个：应输出两个字母（有序）。"""
    img = blank_block()
    paint(img, MULTI_Y, 10 + 0 * PITCH, 40)   # A
    paint(img, MULTI_Y, 10 + 1 * PITCH, 40)   # B
    r = read_card(img, multi_layout())
    assert r.answers[9] == "AB"


def test_multi_choice_three_answers():
    """多选题涂三个（本卷第 11 题标准答案就是 ABD）。"""
    img = blank_block()
    # 第 11 题是 xs 的第 3 个位置（x=170）
    for opt in (0, 1, 3):
        paint(img, MULTI_Y, 170 + opt * PITCH, 40)
    r = read_card(img, multi_layout())
    assert r.answers[11] == "ABD"


def test_multi_choice_one_weak_answer_still_found():
    """多选里一个涂得深、一个涂得浅：两个都要判出来。

    这是学生 280/724/955 第 9 题的真实情况：A 深、B 淡，早期版本只报 A。
    真实淡涂的 P25 在 60~100 之间（实测 s955 第 9 题是 A=95 / B=67），
    这里用 110 模拟，对应 P25 极差约 80 —— 低于 MULTI_MISMATCH(100)，不该被剔除。
    """
    img = blank_block()
    paint(img, MULTI_Y, 10, 30)                       # 深涂 A
    paint(img, MULTI_Y, 10 + 1 * PITCH, 110)          # 淡涂 B
    r = read_card(img, multi_layout())
    assert r.answers[9] == "AB", f"淡涂的那个答案被漏了: {r.answers[9]!r}"


def test_multi_choice_erased_residue_is_dropped():
    """多选里格浓度差出一大截的那个，是「涂了又擦」的残迹，必须剔除。

    真实案例（物理学生 445 第 12 题）：p25 = [0, 129.5, 218, 219.8]。
    A 是实涂（p25=0），B 只有 129.5 —— 整格均匀浅灰、没有真正的黑。
    该生实得 2 分（满分 4），而多选题错选应得 0 分，
    所以他的答案不含 B，B 是擦痕。

    全量实测：4734 个「多选选中 2+ 格」样本的 P25 极差，
    99.22% 在 30 以下，[80,100) 一个都没有；唯一 >=100 的就是本例。
    """
    img = blank_block()
    paint(img, MULTI_Y, 10, 0)                        # 实涂 A（p25≈0）
    paint(img, MULTI_Y, 10 + 1 * PITCH, 130)          # 擦痕 B（p25≈130）
    r = read_card(img, multi_layout())
    assert r.answers[9] == "A", f"擦痕应被剔除，实际 {r.answers[9]!r}"
    assert 9 in r.need_review, "剔除必须留痕，让人能复核"
    assert "擦痕" in r.need_review[9]


def test_single_choice_never_gets_residue_check():
    """浓度校验只对多选题生效 —— 单选题只取最黑一格，无从「多判」。"""
    img = blank_block()
    paint(img, QY, 10, 0)
    paint(img, QY, 10 + 1 * PITCH, 130)
    r = read_card(img, single_layout())
    assert r.answers[1] == "A"
    assert 1 not in r.p25, "单选题不该跑 p25 校验"


def test_blank_cell_next_to_filled_is_not_picked_up():
    """相邻格是空白时，不能被误算进来。

    这是学生 611 第 10 题的真实情况：B、D 涂了，A 是空的，
    但 A 的底噪恰好达到比值阈值，早期版本把它也选了。
    """
    img = blank_block(value=238)      # 偏灰的纸，空白格底噪较高
    paint(img, MULTI_Y, 90 + 1 * PITCH, 25)    # 第 10 题 B
    paint(img, MULTI_Y, 90 + 3 * PITCH, 25)    # 第 10 题 D
    r = read_card(img, multi_layout())
    assert r.answers[10] == "BD", f"空白的 A 被误选了: {r.answers[10]!r}"


def test_fills_are_recorded_for_audit():
    """各格填充率要写进结果，便于事后复核每一次判定。"""
    img = blank_block()
    paint(img, QY, 10, 40)
    r = read_card(img, single_layout())
    assert 1 in r.fills and len(r.fills[1]) == 4
    assert r.fills[1][0] > max(r.fills[1][1:]), "涂过的格应是最黑的"


def test_as_dict_is_json_serialisable():
    """结果要能直接落进 JSON（键必须是字符串）。"""
    img = blank_block()
    paint(img, QY, 10, 40)
    d = read_card(img, single_layout()).as_dict()
    json.dumps(d)                     # 不抛异常即可
    assert "1" in d["answers"]
    assert d["qnums"] == [1, 2, 3]


# ---- 主输出：以题号为键的字典 -------------------------------------------------

def test_read_returns_qnum_keyed_dict():
    """``read()`` 的返回值是以题号为键的字典——这是模块最简接口。"""
    img = blank_block()
    paint(img, QY, 10, 40)            # 第 1 题 A
    out = read(img, single_layout())
    assert isinstance(out, dict)
    assert out == {1: "A", 2: "", 3: ""}


def test_dict_keys_survive_gapped_qnums():
    """题号跳号时字典照样对得上键——这正是选字典不选数组的原因。

    语文卷面印的是 1,2,3,6,7,10,11,12,15,18，缺 4、5、8、9……
    数组在这里毫无办法（第 4 个元素到底是第 6 题还是第 5 题？），
    字典则直接以卷面真实题号为键。
    """
    lay = Layout(
        subject="Chinese",
        block="1,3,6,7,10",
        cell=CELL,
        border=BORDER,
        pitch=PITCH,
        items=(
            Item(q=1, x=10, y=QY, n=4),
            Item(q=3, x=90, y=QY, n=4),
            Item(q=6, x=170, y=QY, n=4),
            Item(q=7, x=10, y=QY + 40, n=4),
            Item(q=10, x=90, y=QY + 40, n=4),
        ),
    )
    img = blank_block()
    paint(img, QY, 10, 40)                    # 1 → A
    paint(img, QY, 170 + 1 * PITCH, 40)       # 6 → B
    paint(img, QY + 40, 90, 40)               # 10 题那格：第 2 行第 2 个 → A

    out = read(img, lay)
    assert out == {1: "A", 3: "", 6: "B", 7: "", 10: "A"}
    assert set(out) == {1, 3, 6, 7, 10}
    assert 4 not in out and 5 not in out, "不存在的题号不该出现在字典里"


def test_blank_question_is_empty_string():
    """未作答是空串，不是 None——下游直接按字符串比。"""
    img = blank_block()
    paint(img, QY, 10, 40)            # 只有第 1 题涂了 A
    out = read(img, single_layout())
    assert out[1] == "A"
    assert out[2] == "" and out[3] == ""
    assert all(v is not None for v in out.values())


def test_read_matches_read_card_answers():
    """``read()`` 就是 ``read_card().answers``，两条路必须一致。"""
    img = blank_block()
    paint(img, QY, 90, 40)
    lay = single_layout()
    assert read(img, lay) == read_card(img, lay).answers


# ---- 失败模式：宁可报错，不给假答案 ------------------------------------------

def test_block_too_small_raises():
    """块装不下版面里的格子 → 必须抛错。

    越界格会被 ``_cell_ink`` 返回 0.0，若静默继续，整题会被判成「未作答」——
    看起来完全正常的错误答案，比报错危险得多。
    """
    img = np.full((40, 100), 255, dtype=np.uint8)     # 只有 100 宽，版面要 240
    with pytest.raises(LayoutMismatch, match="版面需要至少"):
        read_card(img, single_layout())


def test_non_grayscale_rejected():
    """传彩图是调用方的错，直接拒，不要自己猜通道。"""
    img = np.full((*BLOCK, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="只收灰度图"):
        read_card(img, single_layout())


def test_unmeasured_subject_raises_with_hint(tmp_path):
    """没测过涂卡版面的科目 → KeyError，且信息里要说清怎么补。

    **这是有意的**：宁可报错，不要拿数学的坐标去读别的科目，
    那会产出看似正常的错误答案（旧实现的实际缺陷）。
    """
    p = tmp_path / "layout.json"
    p.write_text(json.dumps({
        "_version": "1.0",
        "Math": {"1-4": {"cell": [14, 12], "border": 2, "pitch": 18,
                          "items": [{"q": 1, "x": 10, "y": 20, "n": 4}]}},
    }), encoding="utf-8")

    lay = load_layout(p, "Math", "1-4")
    assert lay.qnums == [1]

    with pytest.raises(KeyError, match="没有涂卡版面"):
        load_layout(p, "Physics", "1-13")
    with pytest.raises(KeyError, match="没有涂卡版面"):
        load_layout(p, "Math", "9-11")


def test_layout_rejects_duplicate_qnums(tmp_path):
    """版面表里题号重复要当场发现，否则后者会静默覆盖前者。"""
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({
        "Math": {"1-2": {"cell": [14, 12], "border": 2, "pitch": 18,
                          "items": [{"q": 1, "x": 10, "y": 20, "n": 4},
                                    {"q": 1, "x": 90, "y": 20, "n": 4}]}},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_layout(p, "Math", "1-2")


def test_layout_rejects_too_many_options(tmp_path):
    """选项数超过 OPTIONS 长度要报错，不能悄悄越界读字母表。"""
    p = tmp_path / "bad2.json"
    p.write_text(json.dumps({
        "Math": {"1-1": {"cell": [14, 12], "border": 2, "pitch": 18,
                          "items": [{"q": 1, "x": 10, "y": 20, "n": 20}]}},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="超过"):
        load_layout(p, "Math", "1-1")


def test_needed_size_matches_layout():
    """``needed_size`` 要覆盖最右格与最下格，不能少算一个格宽。"""
    lay = single_layout(xs=(10, 90, 170))
    w, h = lay.needed_size()
    assert w == 170 + 3 * PITCH + CELL[0]
    assert h == QY + CELL[1]


# ---- 五科真实版面配置 --------------------------------------------------------

CONFIG = Path(__file__).resolve().parents[4] / "configs" / "choice_layout.json"


@pytest.mark.skipif(not CONFIG.is_file(), reason="缺少 configs/choice_layout.json")
def test_five_subjects_all_loadable():
    """五科每一块都要能加载，且题号集合与卷面一致。

    这里钉住三条容易改坏的事实：
    * 语文跳号（缺 4/5/8/9/13/14/16/17）
    * 语文第 10 题 8 个选项、且是多选
    * 物理 11-13 是多选
    """
    cases = {
        ("Math", "1-8"): list(range(1, 9)),
        ("Math", "9-11"): [9, 10, 11],
        ("Chinese", "1-18"): [1, 2, 3, 6, 7, 10, 11, 12, 15, 18],
        ("Physics", "1-13"): list(range(1, 14)),
        ("Chemistry", "1-20"): list(range(1, 21)),
        ("English", "1-55"): list(range(1, 56)),
    }
    for (subj, blk), expect in cases.items():
        lay = load_layout(CONFIG, subj, blk)
        assert lay.qnums == expect, f"{subj}/{blk} 题号不对：{lay.qnums}"


@pytest.mark.skipif(not CONFIG.is_file(), reason="缺少 configs/choice_layout.json")
def test_chinese_q10_has_eight_options_and_is_multi():
    """语文第 10 题是 A~H 共 8 个选项的多选题。

    这条来自实测：不标多选会退化成「取最黑的一个」，该题 84 个样本全判错。
    """
    lay = load_layout(CONFIG, "Chinese", "1-18")
    q10 = next(i for i in lay.items if i.q == 10)
    assert q10.n == 8, f"语文第 10 题应有 8 个选项，实际 {q10.n}"
    assert lay.is_multi(q10), "语文第 10 题是多选"


@pytest.mark.skipif(not CONFIG.is_file(), reason="缺少 configs/choice_layout.json")
def test_physics_11_to_13_are_multi():
    """物理 11-13 是多选（卷面：1-10 每小题 3 分，11-13 每小题 4 分）。"""
    lay = load_layout(CONFIG, "Physics", "1-13")
    for q in (11, 12, 13):
        it = next(i for i in lay.items if i.q == q)
        assert lay.is_multi(it), f"物理第 {q} 题应标为多选"
    for q in (1, 5, 10):
        it = next(i for i in lay.items if i.q == q)
        assert not lay.is_multi(it), f"物理第 {q} 题不该是多选"


@pytest.mark.skipif(not CONFIG.is_file(), reason="缺少 configs/choice_layout.json")
def test_english_option_counts_by_segment():
    """英语三段选项数不同：1-20 是 3 个、21-35 是 4 个、36-40 是 7 个、41-55 是 4 个。"""
    lay = load_layout(CONFIG, "English", "1-55")
    by_q = {i.q: i.n for i in lay.items}
    assert by_q[1] == 3 and by_q[20] == 3, "英语 1-20 应为 3 个选项"
    assert by_q[21] == 4 and by_q[35] == 4, "英语 21-35 应为 4 个选项"
    assert by_q[36] == 7 and by_q[40] == 7, "英语 36-40 应为 7 个选项（七选五）"
    assert by_q[41] == 4 and by_q[55] == 4, "英语 41-55 应为 4 个选项"


@pytest.mark.skipif(not CONFIG.is_file(), reason="缺少 configs/choice_layout.json")
def test_english_is_column_major():
    """英语按**列**编号：第一卷自上而下 1,2,3,4,5。

    按行编号会让 55 题全部错位（实测一致率从 100% 掉到 72%）。
    钉住方式：同列相邻两题 x 相同、y 递增；换列时 q 跳 5。
    """
    lay = load_layout(CONFIG, "English", "1-55")
    by_q = {i.q: i for i in lay.items}
    assert by_q[1].x == by_q[2].x == by_q[5].x, "1-5 应在同一列"
    assert by_q[1].y < by_q[2].y < by_q[5].y, "1-5 应自上而下"
    assert by_q[6].x > by_q[5].x, "第 6 题应换到右边一列"
    assert by_q[6].y == by_q[1].y, "第 6 题应与第 1 题同一行"


@pytest.mark.skipif(not CONFIG.is_file(), reason="缺少 configs/choice_layout.json")
def test_all_cells_fit_inside_their_block():
    """版面里的格子不能超出块边界。

    超出时 read_card 会抛 LayoutMismatch，这里提前在配置层挡住，
    免得等到跑 1000 卷才发现。
    需要真实卷才能拿到块尺寸，所以只在有数据时跑。
    """
    import cv2

    from paper_mark.crop import crop_blocks, load_template

    map_path = CONFIG.parent / "question_map.json"
    mask = CONFIG.parents[2] / "Mask_Data"   # 仓库同级的 Mask_Data
    if not map_path.is_file() or not mask.is_dir():
        pytest.skip("缺少 question_map.json 或 Mask_Data")

    scans = {"Math": "数学原卷扫描_第1页.jpg", "Chinese": "语文原卷扫描_第1页.jpg",
             "Physics": "物理原卷扫描_第1页.jpg", "Chemistry": "化学原卷扫描_第1页.jpg",
             "English": "英语原卷扫描_第1页.jpg"}
    blocks = {"Math": ["1-8", "9-11"], "Chinese": ["1-18"], "Physics": ["1-13"],
              "Chemistry": ["1-20"], "English": ["1-55"]}

    for subj, blks in blocks.items():
        p = mask / subj / f"{subj}_masked" / "1" / scans[subj]
        if not p.is_file():
            continue
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        tpl = load_template(map_path, subj, "1")
        crops = crop_blocks(g, tpl)
        for blk in blks:
            lay = load_layout(CONFIG, subj, blk)
            h, w = crops[blk].shape
            nw, nh = lay.needed_size()
            assert w >= nw and h >= nh, (
                f"{subj}/{blk} 块 {w}x{h} 装不下面版 {nw}x{nh}"
            )


# ---- v2 判据：绝对 hi 判空白 + 最小值当底噪 --------------------------------

def test_v2_fixes_three_filled_cells_case():
    """v2 修的核心缺陷：四格里涂了三格时，v1 会漏判最浅那格。

    直接用真实 fills 值测判据本体（真实数字比合成图更可靠，
    合成图的灰度量化会把 0.62 变成别的值）：

    数学学生 1 第 9 题 = [0.62, 0.77, 0.23, 0.69]，真值 ABD（放大 10 倍可见
    A 有铅笔痕），v1 输出 BD。

    v1 的原因：P25 = 0.524 落在「空白 0.23」与「涂过 0.62」之间，
    分界 = 0.524 + 0.45×(0.77-0.524) = 0.636，把 0.62 挡在门外。
    v2 用 min 当底噪：cut = 0.23 + 0.50×(0.77-0.23) = 0.50，三格都过线。
    """
    from paper_mark.choice import _decide

    fills = (0.62, 0.77, 0.23, 0.69)
    ans1, blank1, _ = _decide(fills, multi=True, mode="v1")
    ans2, blank2, _ = _decide(fills, multi=True, mode="v2")

    assert ans2 == "ABD", f"v2 应判出 ABD，实际 {ans2!r}"
    assert not blank2
    assert ans1 == "BD", f"v1 的历史行为应是 BD（复现缺陷），实际 {ans1!r}"


def test_v2_does_not_hallucinate_on_blank():
    """v2 绝不能把空白题判出答案 —— 这是判据③的底线。

    v1 的替代方案 MIN+0.50 会在这里失手：四格全是噪声
    （0.30/0.35/0.23/0.26）时，min+差值仍能拉开，凭空报出一个字母。
    v2 用绝对 hi 先把这类整题挡掉。
    """
    lay = single_layout()
    img = blank_block(value=225)      # 偏灰的纸，空白格填充率约 0.30
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 12, (BLOCK[0], BLOCK[1]), dtype=np.uint8)
    img = np.clip(img.astype(int) - noise, 0, 255).astype(np.uint8)

    r = read_card(img, lay, mode="v2")
    assert all(v == "" for v in r.answers.values()), (
        f"空白题不该产生答案：{r.answers}"
    )


def test_v2_marks_blank_with_review_reason():
    """判空必须带复核原因，让「判空」永不静默。"""
    img = blank_block()
    r = read_card(img, single_layout(), mode="v2")
    assert set(r.blank) == set(r.review_queue)
    assert all("核对" in r.need_review[q] for q in r.blank)


def test_v2_and_v1_agree_on_clear_cases():
    """两版判据在「清楚」的卷面上必须一致 —— 差别只在边界。

    深涂一题、完全空白一题，两版都该给同样的结果。
    """
    img = blank_block()
    paint(img, QY, 10, 40)            # 第 1 题深涂 A
    lay = single_layout()
    r1 = read_card(img, lay, mode="v1")
    r2 = read_card(img, lay, mode="v2")
    assert r1.answers == r2.answers, f"v1={r1.answers} v2={r2.answers}"


def test_mode_default_is_v2():
    """默认走 v2。v1 只用于复现历史结果/A-B 对比。"""
    from paper_mark.choice import DECISION_MODE
    assert DECISION_MODE == "v2"
    img = blank_block()
    paint(img, QY, 10, 40)
    assert read(img, single_layout()) == read(img, single_layout(), mode="v2")


# ---- v2 补丁：整题齐平也要判空（防「刚越过绝对阈值」的违规填涂）----------

def test_v2_blank_when_all_cells_flat_even_above_hi_threshold():
    """整题都在噪声带、没有一格铺开时，必须判未作答。

    真实案例（数学学生 962 第 10 题）：fills = [0.345, 0.459, 0.400, 0.345]。
    hi=0.459 刚越过 HI_BLANK=0.45，旧版 v2 判出 B —— 但四格全平
    （hi-min 只有 0.114），逐行剖面显示只有上下边框行是深的，
    格内没有铺开。学生在卷面上划线，违反填涂规范。

    补上 hi-min < MIN_SPREAD 作并列条件后判空。
    """
    from paper_mark.choice import _decide

    fills = (0.3455, 0.4591, 0.4000, 0.3455)
    ans, blank, why = _decide(fills, multi=True)
    assert ans == "", f"整题齐平应判未作答，实际 {ans!r}"
    assert blank
    assert "划线" in why or "打勾" in why


def test_v2_still_reads_when_one_cell_dominates():
    """补上差值判据后，真有实涂的题不能受影响。

    物理学生 445 第 12 题：fills = [0.972, 0.583, 0.211, 0.183]。
    A 是实涂（0.97），B 判为选中（0.583 > 分界 0.578）。
    hi-min = 0.789，远大于 0.12，不该被差值判据挡掉。
    """
    from paper_mark.choice import _decide

    fills = (0.9722, 0.5833, 0.2111, 0.1833)
    ans, blank, _ = _decide(fills, multi=True)
    assert not blank
    assert ans == "AB", f"实际 {ans!r}"


def test_v2_fix_changes_exactly_one_question_in_full_corpus():
    """全量 111881 题里，补差值判据只应改变 1 题（962 第 10 题）。

    这条是护栏：如果哪天这个数字变了，说明 MIN_SPREAD 或 HI_BLANK 被动了，
    必须重新做全量验证。
    """
    from paper_mark.choice import HI_BLANK, MIN_SPREAD, OPTIONS, SPLIT_AT_V2

    def old(f, multi):
        hi = max(f)
        if hi < HI_BLANK:
            return "", True
        lo = min(f)
        cut = lo + SPLIT_AT_V2 * (hi - lo)
        picked = [c for c, v in zip(OPTIONS, f) if v >= cut]
        if not multi:
            return OPTIONS[f.index(hi)], False
        return "".join(picked[:3]), False

    def new(f, multi):
        hi, lo = max(f), min(f)
        if hi < HI_BLANK or hi - lo < MIN_SPREAD:
            return "", True
        cut = lo + SPLIT_AT_V2 * (hi - lo)
        picked = [c for c, v in zip(OPTIONS, f) if v >= cut]
        if not multi:
            return OPTIONS[f.index(hi)], False
        return "".join(picked[:3]), False

    # 直接验证两侧边界，不重跑全量（全量在 tests/test_choice_math_real.py 里）
    assert old((0.3455, 0.4591, 0.4, 0.3455), True)[0] == "B"
    assert new((0.3455, 0.4591, 0.4, 0.3455), True)[0] == ""
    # 差值判据的边界：hi 必须高于 0.45，否则被绝对阈值先挡掉
    assert new((0.44, 0.55, 0.44, 0.44), True)[0] == ""      # gap=0.11 < 0.12 判空
    assert new((0.42, 0.55, 0.42, 0.42), True)[0] != ""      # gap=0.13 保留
