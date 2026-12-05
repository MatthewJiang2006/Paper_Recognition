"""跨页拼接的测试。"""

from __future__ import annotations

import glob
from pathlib import Path

import cv2
import numpy as np
import pytest

from paper_mark.crop import Block, Template, crop_blocks, load_template
from paper_mark.crop.stitch import (
    find_continuations,
    stitch_pair_image,
    stitch_page_pair,
)

ROOT = Path(__file__).resolve().parents[4]
MAP = ROOT / "configs" / "question_map.json"
MASK = ROOT.parent / "Mask_Data"


def _tpl(blocks, subject="X", page="1", size=(200, 200)) -> Template:
    return Template(subject=subject, page=page, size=size, blocks=blocks)


# ---------------------------------------------------------------------------
# 拼接几何
# ---------------------------------------------------------------------------

def test_stitch_stacks_vertically():
    top = np.full((30, 40), 200, np.uint8)
    bot = np.full((20, 40), 100, np.uint8)
    out = stitch_pair_image(top, bot)
    assert out.shape == (50, 40)
    assert out[0, 0] == 200 and out[-1, 0] == 100


def test_stitch_pads_narrower_to_wide():
    """窄的一侧补白，不拉伸——拉伸会改变笔画粗细。"""
    top = np.full((30, 40), 0, np.uint8)
    bot = np.full((20, 60), 0, np.uint8)
    out = stitch_pair_image(top, bot)
    assert out.shape == (50, 60)
    # 上半部分右侧是补的白
    assert out[0, 55] == 255
    # 下半部分填满
    assert out[-1, 55] == 0


def test_stitch_gap_inserts_blank_rows():
    top = np.zeros((10, 10), np.uint8)
    bot = np.zeros((10, 10), np.uint8)
    out = stitch_pair_image(top, bot, gap=8)
    assert out.shape == (28, 10)
    assert np.all(out[10:18] == 255)


def test_stitch_empty_side_returns_other():
    img = np.full((10, 10), 7, np.uint8)
    empty = np.zeros((0, 0), np.uint8)
    assert stitch_pair_image(empty, img).shape == img.shape
    assert stitch_pair_image(img, empty).shape == img.shape


def test_stitch_color_image():
    top = np.zeros((10, 10, 3), np.uint8)
    bot = np.zeros((10, 20, 3), np.uint8)
    out = stitch_pair_image(top, bot)
    assert out.shape == (20, 20, 3)


# ---------------------------------------------------------------------------
# continues 关系识别
# ---------------------------------------------------------------------------

def test_find_continuations_matches_by_field():
    up = _tpl([Block("22", "subjective", 0, 0, 100, 100)])
    low = _tpl([Block("22-part2", "subjective", 0, 0, 100, 100, continues="22")],
               page="2")
    assert find_continuations(up, low) == [("22-part2", "22")]


def test_find_continuations_ignores_dangling():
    """continues 指向不存在的主题时不返回，交给调用方当孤儿处理。"""
    up = _tpl([Block("21", "subjective", 0, 0, 100, 100)])
    low = _tpl([Block("99-part2", "subjective", 0, 0, 100, 100, continues="99")],
               page="2")
    assert find_continuations(up, low) == []


def test_stitch_page_pair_merges_and_drops_lower():
    up_gray = np.full((50, 50), 10, np.uint8)
    low_gray = np.full((30, 50), 20, np.uint8)
    up = {"22": up_gray, "21": up_gray}
    low = {"22-part2": low_gray, "23": low_gray}
    t1 = _tpl([Block("21", "s", 0, 0, 50, 50), Block("22", "s", 0, 0, 50, 50)])
    t2 = _tpl([Block("22-part2", "s", 0, 0, 50, 30, continues="22"),
               Block("23", "s", 0, 30, 50, 60)], page="2")
    out = stitch_page_pair(up, t1, low, t2)
    assert out["22"].shape == (80, 50)          # 拼起来了
    assert "22-part2" not in low                # 下页那片被移除
    assert "23" in low                          # 其他不动


def test_stitch_page_pair_keeps_lower_when_drop_false():
    up = {"22": np.zeros((10, 10), np.uint8)}
    low = {"22-part2": np.zeros((10, 10), np.uint8)}
    t1 = _tpl([Block("22", "s", 0, 0, 10, 10)])
    t2 = _tpl([Block("22-part2", "s", 0, 0, 10, 10, continues="22")], page="2")
    stitch_page_pair(up, t1, low, t2, drop_lower=False)
    assert "22-part2" in low


def test_stitch_missing_half_leaves_intact():
    """只有一半时不拼、不丢。"""
    up = {"22": np.zeros((10, 10), np.uint8)}
    low = {}
    t1 = _tpl([Block("22", "s", 0, 0, 10, 10)])
    t2 = _tpl([Block("22-part2", "s", 0, 0, 10, 10, continues="22")], page="2")
    out = stitch_page_pair(up, t1, low, t2)
    assert out["22"].shape == (10, 10)


# ---------------------------------------------------------------------------
# 真实卷
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not MASK.is_dir(), reason="缺少 Mask_Data")
@pytest.mark.parametrize("subject,upper,lower,low_qid,up_qid", [
    ("Chemistry", "1", "2", "22-part2", "22"),
    ("English", "1", "2", "writing-part2", "writing"),
])
def test_real_cross_page_stitch(subject, upper, lower, low_qid, up_qid):
    t1 = load_template(MAP, subject, upper)
    t2 = load_template(MAP, subject, lower)
    fs1 = sorted(glob.glob(f"{MASK}/{subject}/{subject}_masked/1/*第{upper}页.jpg"))
    fs2 = sorted(glob.glob(f"{MASK}/{subject}/{subject}_masked/1/*第{lower}页.jpg"))
    if not fs1 or not fs2:
        pytest.skip(f"缺 {subject} 页图")
    g1 = cv2.imread(fs1[0], cv2.IMREAD_GRAYSCALE)
    g2 = cv2.imread(fs2[0], cv2.IMREAD_GRAYSCALE)

    b1 = crop_blocks(g1, t1)
    b2 = crop_blocks(g2, t2)
    assert find_continuations(t1, t2) == [(low_qid, up_qid)]

    h_up, h_low = b1[up_qid].shape[0], b2[low_qid].shape[0]
    out = stitch_page_pair(b1, t1, b2, t2, gap=10)
    assert out[up_qid].shape[0] == h_up + 10 + h_low
    assert low_qid not in b2


@pytest.mark.skipif(not MASK.is_dir(), reason="缺少 Mask_Data")
@pytest.mark.parametrize("subject", ["Math", "Chinese", "Physics"])
def test_no_false_continuation(subject):
    """这三科没有跨页续写，不应识别出任何续写关系。"""
    t1 = load_template(MAP, subject, "1")
    t2 = load_template(MAP, subject, "2")
    assert find_continuations(t1, t2) == []
