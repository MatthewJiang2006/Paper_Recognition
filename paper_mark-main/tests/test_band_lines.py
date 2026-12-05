"""按行切段（split_bands_by_lines）与空白片段判定的测试。"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from paper_mark.preprocessing.page_split import (
    BandCrop,
    find_row_gaps,
    split_bands_by_lines,
)

def _synthetic_page(
    width: int = 600,
    height: int = 2000,
    line_height: int = 40,
    gap: int = 40,
    border: bool = False,
) -> Image.Image:
    """造一页「横线文字」：每行是实心黑条，行间留空白。"""
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    y = 40
    while y + line_height < height:
        draw.rectangle([60, y, width - 60, y + line_height], fill="black")
        y += line_height + gap
    if border:
        draw.rectangle([2, 0, width - 3, height - 1], outline="black", width=2)
    return img


def test_short_image_is_not_split() -> None:
    img = _synthetic_page(height=300)
    bands = split_bands_by_lines(img, target_height=430)
    assert len(bands) == 1
    assert bands[0].box == (0, 0, img.width, img.height)


def test_bands_land_on_blank_gaps_not_through_text() -> None:
    """切点必须落在空白带里：每段顶部/底部若干像素应当没有墨迹。"""
    line_height, gap = 40, 40
    img = _synthetic_page(height=2000, line_height=line_height, gap=gap)
    bands = split_bands_by_lines(img, target_height=400, context_px=0)

    assert len(bands) > 1
    total = sum(b.image.height for b in bands)
    assert total >= img.height  # 覆盖整页（含重叠）

    for band in bands:
        if band.index == 1:
            continue
        # 段的上方 12px 内不该有实心黑条（即切点落在行间空白）
        top_strip = band.image.crop((60, 0, band.image.width - 60, min(12, band.image.height)))
        darkest = min(top_strip.convert("L").getdata())
        assert darkest > 100, f"第 {band.index} 段切在了字上"


def test_no_gap_falls_back_to_hard_cut() -> None:
    """通篇密排（没有空白带）时也要能切，不能死循环或返回空。"""
    img = Image.new("RGB", (600, 1800), "black")
    bands = split_bands_by_lines(img, target_height=400)
    assert len(bands) >= 2
    assert all(isinstance(b, BandCrop) for b in bands)


def test_vertical_border_lines_do_not_block_gap_detection() -> None:
    """答题卡的红色表格竖线贯穿整页，不能因此判定「每行都有墨」。"""
    img = _synthetic_page(height=1200, border=True)
    gaps = find_row_gaps(img)
    assert gaps, "带竖边框的页面仍应能找出行间空白"


def test_trailing_sliver_merged_into_previous_band() -> None:
    img = _synthetic_page(height=1000, line_height=40, gap=30)
    bands = split_bands_by_lines(img, target_height=300, min_height=170)
    assert bands[-1].image.height >= 85, "末尾不应留下几十像素的碎片"


def test_band_boxes_are_ordered_and_inside_page() -> None:
    img = _synthetic_page(height=1600)
    bands = split_bands_by_lines(img, target_height=350)
    tops = [b.box[1] for b in bands]
    assert tops == sorted(tops)
    for b in bands:
        assert b.box[0] == 0 and b.box[2] == img.width
        assert 0 <= b.box[1] < b.box[3] <= img.height
