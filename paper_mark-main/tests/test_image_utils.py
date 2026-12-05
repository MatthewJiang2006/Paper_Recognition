"""图片预处理测试（不依赖 GPU / 模型）。"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_mark.preprocessing.image_utils import load_image  # noqa: E402


def _make_image(path: Path, size=(3000, 2000), mode="RGB") -> Path:
    Image.new(mode, size, color="white").save(path)
    return path


def test_downscale_long_side(tmp_path: Path):
    p = _make_image(tmp_path / "big.jpg")
    prepared = load_image(p, max_side=1000)
    assert prepared.resized
    assert max(prepared.processed_size) == 1000
    assert prepared.original_size == (3000, 2000)
    del prepared.image


def test_no_upscale_by_default(tmp_path: Path):
    p = _make_image(tmp_path / "small.png", size=(400, 300))
    prepared = load_image(p, max_side=2000)
    assert not prepared.resized
    assert prepared.processed_size == (400, 300)
    del prepared.image


def test_convert_to_rgb(tmp_path: Path):
    p = tmp_path / "gray.png"
    Image.new("L", (200, 100), color=128).save(p)
    prepared = load_image(p)
    assert prepared.image.mode == "RGB"
    del prepared.image


def test_original_file_untouched(tmp_path: Path):
    p = _make_image(tmp_path / "orig.jpg", size=(1600, 1200))
    before = p.stat().st_size
    prepared = load_image(p, max_side=800)
    del prepared.image
    assert p.stat().st_size == before
    with Image.open(p) as im:
        assert im.size == (1600, 1200)


def test_meta_roundtrip(tmp_path: Path):
    p = _make_image(tmp_path / "m.jpg", size=(1000, 500))
    prepared = load_image(p, max_side=500)
    meta = prepared.meta
    assert meta["original_size"] == [1000, 500]
    assert meta["processed_size"] == [500, 250]
    assert 0 < meta["scale"] <= 1
    del prepared.image


def test_rotate_clockwise(tmp_path: Path):
    p = _make_image(tmp_path / "r.jpg", size=(400, 300))
    prepared = load_image(p, max_side=0, rotate=270)
    assert prepared.processed_size == (300, 400)
    assert prepared.meta["rotate_clockwise"] == 270
    del prepared.image


def test_rotate_invalid(tmp_path: Path):
    import pytest

    p = _make_image(tmp_path / "r2.jpg", size=(100, 100))
    with pytest.raises(ValueError):
        load_image(p, rotate=45)
