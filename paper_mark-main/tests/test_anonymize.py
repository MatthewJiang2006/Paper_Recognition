"""匿名切块的核心逻辑测试（纯合成数据，不依赖 GPU / 真实扫描件）。"""

from __future__ import annotations

import numpy as np
import pytest

from paper_mark.preprocessing.anonymize import (
    Template,
    build_printed_template,
    group_lines,
    handwriting_mask,
    row_runs,
    split_oversized,
    strip_printed,
)


def _panel(hand: list[tuple[int, int, int, int]], size: tuple[int, int] = (300, 200)) -> np.ndarray:
    """白底 + 固定位置的印刷矩形（y 10~30），再按需画手写笔画。"""
    h, w = size
    img = np.full((h, w), 255, np.uint8)
    img[10:30, 20:280] = 40            # 印刷：每张都一样
    for y0, y1, x0, x1 in hand:
        img[y0:y1, x0:x1] = 30         # 手写：每张位置不同
    return img


def test_printed_template_keeps_print_and_drops_handwriting():
    panels = [
        _panel([(60, 75, 30, 120)]),
        _panel([(90, 105, 40, 140)]),
        _panel([(120, 135, 50, 160)]),
        _panel([(70, 85, 60, 180)]),
        _panel([(100, 115, 25, 90)]),
    ]
    tmpl = build_printed_template(panels)
    assert tmpl.printed[10:30, 20:280].mean() > 0.9      # 印刷认出来了
    assert tmpl.printed[60:75, 30:120].mean() < 0.1      # 手写没被当成印刷


def test_template_requires_enough_samples():
    with pytest.raises(ValueError):
        build_printed_template([_panel([]), _panel([])])


def test_handwriting_mask_ignores_printed_and_keeps_new_ink():
    panels = [_panel([(60 + i, 75 + i, 30 + i, 120 + i)]) for i in range(8)]
    tmpl = build_printed_template(panels)
    img = _panel([(200, 220, 30, 150)])                  # 下面空白处新写的
    mask = handwriting_mask(img, tmpl)
    assert mask[200:220, 30:150].mean() > 0.9
    assert mask[10:30, 20:280].mean() < 0.02             # 印刷区被排除


def test_strong_ink_on_printed_line_survives():
    """填空题写在印刷灰线上：位置在印刷区，但笔迹深得多，必须保留。"""
    printed_line = np.full((60, 300), 255, np.uint8)
    printed_line[30:32, :] = 190                          # 浅灰下划线
    tmpl = Template(median=printed_line, printed=printed_line < 210)
    img = np.full((60, 300), 255, np.uint8)
    img[30:32, :] = 190
    img[28:34, 100:140] = 40                              # 笔压在线上的答案
    mask = handwriting_mask(img, tmpl)
    assert mask[28:34, 100:140].mean() > 0.9
    assert mask[30:32, 200:260].mean() < 0.1


def test_row_runs_and_grouping():
    mask = np.zeros((300, 100), bool)
    for y0 in (20, 60, 100, 160, 200):
        mask[y0 : y0 + 12, 10:90] = True
    runs = row_runs(mask)
    assert len(runs) == 5
    groups = group_lines(runs, lines_per_block=2)
    assert len(groups) == 3                               # 2+2+1
    # 行投影做了 3 行平滑，边界会外扩 1px，允许 ±2
    assert abs(groups[0][0] - 20) <= 2 and abs(groups[0][1] - 72) <= 2


def test_split_oversized_uses_lowest_ink_row():
    profile = np.full(1000, 50.0)
    profile[420:430] = 0.0                                # 这一带最空
    runs = split_oversized([(0, 1000)], profile, max_height=300)
    assert all(b - a <= 300 for a, b in runs)
    assert any(abs(a - 420) <= 10 for a, _ in runs)


def test_strip_printed_blanks_everything_but_handwriting():
    crop = np.full((20, 40), 40, np.uint8)
    mask = np.zeros((20, 40), bool)
    mask[5:10, 5:15] = True
    out = strip_printed(crop, mask)
    assert (out[mask] == 40).all()
    assert (out[~mask] == 255).all()
