"""Image segmentation tests."""

from PIL import Image, ImageDraw

from paper_mark.preprocessing.page_split import find_boundaries, split_pages


def test_split_three_pages():
    img = Image.new("RGB", (900, 600), "white")
    draw = ImageDraw.Draw(img)
    for p in range(3):
        draw.rectangle([p * 300 + 40, 40, p * 300 + 260, 560], outline="black", width=2)
    pages = split_pages(img, n_pages=3)
    assert len(pages) == 3
    # 每页宽度应接近 1/3，且允许少量重叠
    for pg in pages:
        assert 280 <= pg.image.width <= 360
    assert [p.index for p in pages] == [1, 2, 3]


def test_split_single_page_is_noop():
    img = Image.new("RGB", (400, 500), "white")
    pages = split_pages(img, n_pages=1)
    assert len(pages) == 1
    assert pages[0].box == (0, 0, 400, 500)


def test_boundaries_near_thirds():
    img = Image.new("RGB", (900, 600), "white")
    cuts = find_boundaries(img, 3)
    assert len(cuts) == 2
    assert abs(cuts[0] - 300) <= 20
    assert abs(cuts[1] - 600) <= 20


def test_trim_background_crops_white_margin() -> None:
    from PIL import ImageDraw

    from paper_mark.preprocessing.page_split import trim_background

    img = Image.new("RGB", (600, 800), "white")
    draw = ImageDraw.Draw(img)
    for y in range(300, 500, 20):
        draw.line([(120, y), (480, y)], fill="black", width=4)

    trimmed, box = trim_background(img)
    assert box != (0, 0, 600, 800)
    assert trimmed.height < 800
    assert trimmed.height > 150  # 不能把内容裁掉


def test_trim_background_keeps_blank_page() -> None:
    """整页几乎没有墨迹时，不能裁成一条细缝。"""
    from PIL import Image

    from paper_mark.preprocessing.page_split import trim_background

    img = Image.new("RGB", (400, 600), "white")
    trimmed, box = trim_background(img)
    assert box == (0, 0, 400, 600)
    assert trimmed.size == (400, 600)


def test_split_bands_vertical():
    from paper_mark.preprocessing.page_split import split_bands

    tall = Image.new("RGB", (400, 1200), "white")
    bands = split_bands(tall)
    assert len(bands) == 2
    assert bands[0].box[1] == 0
    assert bands[-1].box[3] == 1200
    # 相邻段必须有重叠，避免切断一行字
    assert bands[0].box[3] > bands[1].box[1]


def test_split_bands_square_page_untouched():
    from paper_mark.preprocessing.page_split import split_bands

    square = Image.new("RGB", (800, 1000), "white")
    bands = split_bands(square)
    assert len(bands) == 1
    assert bands[0].box == (0, 0, 800, 1000)
