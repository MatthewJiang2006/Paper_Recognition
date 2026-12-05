"""涂卡识别的**真实数据闭环**测试（集成层）。

和 ``src/paper_mark/choice/tests/`` 的分工：
* 那边只用合成图，测判据逻辑，秒级、任何机器都能跑；
* 这边用真实卷 + 评分表，测「整条链对不对」，跑一分钟，缺数据自动跳过。

为什么要这一层
--------------
判据单测只能证明「代码按我的意图运行」，证明不了「意图是对的」。
真实数据的独立证据只有一处：**评分表**。它是出卷方给的分数，与识别结果无关。

判据两条（与评分表的客观题列比对）：
* 得满分 → 识别结果必须等于官方答案；
* 得 0 分 → 识别结果必须不等于官方答案。

多选的部分分（少选得一半）不进二元判据，单列一个计数。
全量实测：1120 卷 × 11 题，被判定的一致 11326 条、矛盾 0 条。

**已知盲区**（写在这里以免被误读成「零失误」）：
* 部分分样本不在判据内；
* 「得 0 分 + 判未作答」在数学上算一致，但其中可能藏着打勾漏判
  （实测学生 962 两例）。这类样本靠 ``review_queue`` 兜，不靠这条测试。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MASK = ROOT.parent / "Mask_Data" / "Math"

pytestmark = pytest.mark.skipif(
    not (MASK / "数学.xlsx").is_file(),
    reason="缺少 ../Mask_Data/Math（真实学生卷不入库）",
)

# 数学客观题官方答案：人工从 `数学答案-*.pdf` 第 1 页读出（该 PDF 无文字层）。
# 与识别结果反推的众数独立来源，所以不存在循环论证。
OFFICIAL = {
    1: "D", 2: "B", 3: "B", 4: "C", 5: "A", 6: "C",
    7: "B", 8: "D", 9: "AB", 10: "BD", 11: "ABD",
}
FULL_MARKS = {**{q: 5 for q in range(1, 9)}, 9: 6, 10: 6, 11: 6}


def _read_scores() -> dict[int, dict[int, float]]:
    import openpyxl

    wb = openpyxl.load_workbook(MASK / "数学.xlsx", read_only=True, data_only=True)
    try:
        ws = wb.worksheets[0]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    header = list(rows[1])
    qcol = {}
    for i, h in enumerate(header):
        if h and (m := re.match(r"^(\d+)\(", str(h))):
            qcol[int(m.group(1))] = i

    out: dict[int, dict[int, float]] = {}
    for r in rows[2:]:
        if r[0] is None:
            continue
        try:
            sid = int(float(r[0]))
        except (TypeError, ValueError):
            continue
        out[sid] = {q: r[i] for q, i in qcol.items() if i < len(r)}
    return out


def _read_one(path: Path) -> dict[int, str]:
    """一张卷 → 11 道客观题的答案。"""
    import cv2

    from paper_mark.choice import load_layout, read_card
    from paper_mark.crop import crop_blocks, load_template

    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {}
    tpl = load_template(ROOT / "configs" / "question_map.json", "Math", "1")
    blocks = crop_blocks(gray, tpl)
    ans: dict[int, str] = {}
    for blk in ("1-8", "9-11"):
        lay = load_layout(ROOT / "configs" / "choice_layout.json", "Math", blk)
        ans.update(read_card(blocks[blk], lay).answers)
    return ans


def test_real_math_closure_zero_conflict():
    """全量 1120 卷对评分表交叉核对：零矛盾。

    这是本模块唯一的独立正确性证据。任何判据参数改动只要破坏它，
    这条测试就会红——所以改 ``INK_GRAY`` / ``MIN_SPREAD`` / ``SPLIT_AT``
    之前，先来这里看看代价。
    """
    scores = _read_scores()
    assert len(scores) > 1000, f"评分表只读到 {len(scores)} 人，数据不完整"

    masked = MASK / "Math_masked"
    agree = conflict = partial = 0
    cases: list[tuple] = []
    got_pages = 0

    for d in sorted(masked.iterdir()):
        if not d.is_dir() or not d.name.isdigit():
            continue
        p = d / "数学原卷扫描_第1页.jpg"
        if not p.is_file():
            continue
        ans = _read_one(p)
        if not ans:
            continue
        got_pages += 1
        sid = int(d.name)
        for q in range(1, 12):
            raw = scores.get(sid, {}).get(q)
            if raw is None:
                continue
            score = float(raw)
            mine, std = ans.get(q, ""), OFFICIAL[q]
            if score == FULL_MARKS[q]:
                if mine == std:
                    agree += 1
                else:
                    conflict += 1
                    cases.append((sid, q, mine, std, "满分但识别不同"))
            elif score == 0:
                if mine != std:
                    agree += 1
                else:
                    conflict += 1
                    cases.append((sid, q, mine, std, "零分但识别=标准答案"))
            else:
                partial += 1

    assert got_pages > 1000, f"只读到 {got_pages} 卷，数据可能不完整"
    assert conflict == 0, (
        f"交叉验证出现 {conflict} 个矛盾（一致 {agree}）：\n"
        f"前 10 例 {cases[:10]}"
    )
    assert agree > 11000, f"一致样本只有 {agree} 条，判据可能没在跑"


def test_real_math_layout_blocks_are_not_degenerate():
    """真实块的尺寸必须装得下版面 —— 否则说明模板和版面表脱节了。

    这是模板与 omr 两个模块之间唯一的耦合点：模板改块坐标、版面表没跟着改，
    就会在这里炸，而不是在 1120 卷里悄悄给出错误答案。
    """
    import cv2

    from paper_mark.choice import LayoutMismatch, load_layout, read_card
    from paper_mark.crop import crop_blocks, load_template

    masked = MASK / "Math_masked"
    first = next((d for d in sorted(masked.iterdir()) if d.is_dir() and d.name.isdigit()), None)
    assert first is not None, "没有可用样本"

    gray = cv2.imread(str(first / "数学原卷扫描_第1页.jpg"), cv2.IMREAD_GRAYSCALE)
    tpl = load_template(ROOT / "configs" / "question_map.json", "Math", "1")
    blocks = crop_blocks(gray, tpl)

    for blk in ("1-8", "9-11"):
        lay = load_layout(ROOT / "configs" / "choice_layout.json", "Math", blk)
        need_w, need_h = lay.needed_size()
        h, w = blocks[blk].shape
        assert w >= need_w and h >= need_h, (
            f"{blk} 块 {w}x{h} 装不下版面 {need_w}x{need_h}"
        )
        read_card(blocks[blk], lay)      # 能跑通即可，不校验具体答案
        with pytest.raises(LayoutMismatch):
            read_card(blocks[blk][: need_h - 1], lay)
