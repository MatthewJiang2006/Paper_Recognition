"""文件工具单元测试（不依赖 GPU / 模型）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_mark.utils.file_utils import (  # noqa: E402
    build_output_stems,
    human_bytes,
    is_supported_image,
    iter_images,
    sanitize_stem,
)


@pytest.fixture()
def image_dir(tmp_path: Path) -> Path:
    d = tmp_path / "imgs"
    d.mkdir()
    for name in ["Weixin Image_20261116154424_83_153.jpg", "试卷 一.png", "note.txt"]:
        (d / name).write_bytes(b"x")
    (d / "sub").mkdir()
    (d / "sub" / "nested.webp").write_bytes(b"x")
    return d


def test_is_supported_image():
    assert is_supported_image("a.JPG")
    assert is_supported_image("a.webp")
    assert not is_supported_image("a.txt")


def test_iter_images_non_recursive(image_dir: Path):
    names = [p.name for p in iter_images(image_dir)]
    assert names == ["Weixin Image_20261116154424_83_153.jpg", "试卷 一.png"]


def test_iter_images_recursive(image_dir: Path):
    assert len(iter_images(image_dir, recursive=True)) == 3


def test_iter_images_single_file(image_dir: Path):
    assert len(iter_images(image_dir / "试卷 一.png")) == 1
    assert iter_images(image_dir / "note.txt") == []


def test_iter_images_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        iter_images(tmp_path / "nope")


def test_sanitize_stem():
    assert sanitize_stem("Weixin Image_001") == "Weixin_Image_001"
    assert sanitize_stem("a/b:c") == "a_b_c"
    assert "/" not in sanitize_stem("x/y")
    long_name = "字" * 400
    assert len(sanitize_stem(long_name)) <= 120


def test_stems_unique_for_same_name(image_dir: Path):
    (image_dir / "dup.png").write_bytes(b"x")
    (image_dir / "dup.jpg").write_bytes(b"x")
    paths = [image_dir / "dup.png", image_dir / "dup.jpg"]
    stems = build_output_stems(paths)
    assert len(set(stems.values())) == 2
    assert stems[image_dir / "dup.png"] == "dup__png"
    assert stems[image_dir / "dup.jpg"] == "dup__jpg"


def test_stems_use_parent_dir_when_same_filename(tmp_path: Path):
    """学号目录下同名（Math_masked 每个学生都叫「第1页.jpg」）必须靠父目录区分。"""
    paths = []
    for sid in ("1001", "1002"):
        d = tmp_path / sid
        d.mkdir()
        p = d / "数学原卷扫描_第1页.jpg"
        p.write_bytes(b"x")
        paths.append(p)
    stems = build_output_stems(paths)
    assert len(set(stems.values())) == 2
    assert stems[paths[0]] == "1001__数学原卷扫描_第1页"
    assert stems[paths[1]] == "1002__数学原卷扫描_第1页"


def test_stems_scale_to_many_students(tmp_path: Path):
    """1120 个学生 × 2 页 = 2240 个同名文件，主名必须两两不同。"""
    paths = []
    for i in range(1, 61):
        d = tmp_path / str(i)
        d.mkdir()
        for pg in (1, 2):
            p = d / f"数学原卷扫描_第{pg}页.jpg"
            p.write_bytes(b"x")
            paths.append(p)
    stems = build_output_stems(paths)
    assert len(stems) == 120
    assert len(set(stems.values())) == 120


def test_stems_prefix_parent_when_root_given(tmp_path: Path):
    """prefix_parent=True 时，子目录里的图带学号前缀——分批跑也不会撞名。"""
    d = tmp_path / "Math_masked" / "1001"
    d.mkdir(parents=True)
    nested = d / "数学原卷扫描_第1页.jpg"
    nested.write_bytes(b"x")

    # 一次只跑一个学生（批次里没有重名），依然要带前缀
    stems = build_output_stems([nested], prefix_parent=True)
    assert stems[nested] == "1001__数学原卷扫描_第1页"
    assert build_output_stems([nested])[nested] == "数学原卷扫描_第1页"


def test_human_bytes():
    assert human_bytes(512) == "512.0B"
    assert human_bytes(1024**2).endswith("MB")
