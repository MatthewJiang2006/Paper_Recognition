"""模板裁剪的测试。

分三层：
* **纯逻辑**：不读图、不读模板文件，只验证坐标计算与校验
* **真实模板**：读 ``configs/question_map.json``，验证结构合法
* **真实卷**：需要 Mask_Data，验证跨学生尺寸一致
"""

from __future__ import annotations

import glob
from pathlib import Path

import cv2
import numpy as np
import pytest

from paper_mark.crop import (
    Block,
    Template,
    TemplateMismatch,
    check_template,
    crop_blocks,
    iter_pages,
    load_template,
)

ROOT = Path(__file__).resolve().parents[4]
MAP = ROOT / "configs" / "question_map.json"
MASK = ROOT.parent / "Mask_Data"
SUBJECTS = ["Math", "Chinese", "Physics", "Chemistry", "English"]


# ---------------------------------------------------------------------------
# 纯逻辑：用假模板验证切片与校验
# ---------------------------------------------------------------------------

def _fake_tpl(size=(100, 100), blocks=None) -> Template:
    blocks = blocks or [Block(q="1", type="fill", x0=10, y0=20, x1=60, y1=50)]
    return Template(subject="X", page="1", size=size, blocks=blocks)


def test_crop_slices_exact_region():
    img = np.arange(100 * 100, dtype=np.uint8).reshape(100, 100)
    tpl = _fake_tpl()
    out = crop_blocks(img, tpl)
    assert "1" in out
    got = out["1"]
    assert got.shape == (30, 50)                       # h=50-20, w=60-10
    assert np.array_equal(got, img[20:50, 10:60])


def test_crop_returns_every_block():
    b = [Block(q=str(i), type="fill", x0=0, y0=i * 10, x1=50, y1=i * 10 + 10)
         for i in range(5)]
    tpl = _fake_tpl(blocks=b)
    out = crop_blocks(np.full((100, 100), 200, np.uint8), tpl)
    assert list(out) == ["0", "1", "2", "3", "4"]


def test_size_mismatch_raises():
    img = np.zeros((80, 120), np.uint8)                # 120x80，模板是 100x100
    with pytest.raises(TemplateMismatch) as e:
        crop_blocks(img, _fake_tpl())
    assert "不符" in str(e.value)


def test_size_mismatch_rescale_ok():
    img = np.full((80, 120), 128, np.uint8)
    out = crop_blocks(img, _fake_tpl(), rescale=True)
    assert out["1"].shape == (30, 50)


def test_check_template_reports_both_sizes():
    with pytest.raises(TemplateMismatch) as e:
        check_template(np.zeros((50, 60), np.uint8), _fake_tpl())
    msg = str(e.value)
    assert "60x50" in msg and "100x100" in msg


def test_bbox_out_of_page_rejected(tmp_path):
    """框超出页尺寸必须在加载时就拒绝，不能等到切片时静默出错。"""
    import json
    bad = {
        "_version": "0",
        "X": {"pages": {"1": {
            "size": [100, 100], "columns": [[0, 100]],
            "questions": [{"q": "1", "type": "fill", "col": 1, "y0": 10, "y1": 200}],
        }}},
    }
    p = tmp_path / "m.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="超出页尺寸"):
        load_template(p, "X", "1")


def test_y_reversed_rejected(tmp_path):
    import json
    bad = {
        "X": {"pages": {"1": {
            "size": [100, 100], "columns": [[0, 100]],
            "questions": [{"q": "1", "type": "fill", "col": 1, "y0": 80, "y1": 20}],
        }}},
    }
    p = tmp_path / "m.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_template(p, "X", "1")


def test_col_out_of_range_rejected(tmp_path):
    import json
    bad = {
        "X": {"pages": {"1": {
            "size": [100, 100], "columns": [[0, 50]],
            "questions": [{"q": "1", "type": "fill", "col": 2, "y0": 10, "y1": 20}],
        }}},
    }
    p = tmp_path / "m.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="栏号"):
        load_template(p, "X", "1")


def test_missing_page_raises():
    with pytest.raises(KeyError):
        load_template(MAP, "Math", "9")


def test_unknown_subject_raises():
    with pytest.raises(KeyError):
        load_template(MAP, "History", "1")


# ---------------------------------------------------------------------------
# 真实模板：结构合法 + 覆盖完整
# ---------------------------------------------------------------------------

def test_template_covers_five_subjects():
    assert sorted(set(s for s, _ in iter_pages(MAP))) == sorted(SUBJECTS)


@pytest.mark.parametrize("subject", SUBJECTS)
@pytest.mark.parametrize("page", ["1", "2"])
def test_real_template_loads(subject, page):
    tpl = load_template(MAP, subject, page)
    assert tpl.blocks
    assert tpl.size[0] > 0 and tpl.size[1] > 0
    for b in tpl.blocks:
        assert 0 <= b.y0 < b.y1 <= tpl.size[1], f"{b.q} y 越界"
        assert 0 <= b.x0 < b.x1 <= tpl.size[0], f"{b.q} x 越界"


@pytest.mark.parametrize("subject", SUBJECTS)
@pytest.mark.parametrize("page", ["1", "2"])
def test_blocks_do_not_overlap(subject, page):
    """同一页的块之间不能重叠——重叠意味着有内容被切进两块。"""
    tpl = load_template(MAP, subject, page)
    for i in range(len(tpl.blocks)):
        for j in range(i + 1, len(tpl.blocks)):
            a, b = tpl.blocks[i], tpl.blocks[j]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            assert not (ox > 0 and oy > 0), f"{a.q} 与 {b.q} 重叠"


def test_continuation_links_exist():
    """写了 continues 的块，主题必须存在于上一页。"""
    for subj in SUBJECTS:
        pages = {}
        for pg in ("1", "2"):
            try:
                pages[pg] = load_template(MAP, subj, pg)
            except KeyError:
                continue
        for pg, tpl in pages.items():
            for b in tpl.blocks:
                if not b.continues:
                    continue
                prev = str(int(pg) - 1)
                assert prev in pages, f"{subj} p{pg} {b.q} 声称续 {prev} 页，但该页不存在"
                qids = {x.q for x in pages[prev].blocks}
                assert b.continues in qids, \
                    f"{subj} p{pg} {b.q} 续写的主题 {b.continues} 不在 p{prev}"


# ---------------------------------------------------------------------------
# 真实卷：跨学生尺寸必须一致（模板裁剪的核心保证）
# ---------------------------------------------------------------------------

STUDENTS = ["1", "5", "37", "100", "101"]


@pytest.mark.skipif(not MASK.is_dir(), reason="缺少 Mask_Data")
@pytest.mark.parametrize("subject", SUBJECTS)
@pytest.mark.parametrize("page", ["1", "2"])
def test_same_size_across_students(subject, page):
    """同一块在不同学生卷上必须切出完全相同的尺寸。

    这是模板裁剪相对检测裁剪的根本优势：检测会因人而异，模板不会。
    """
    tpl = load_template(MAP, subject, page)
    sizes: dict[str, set] = {}
    n = 0
    for stu in STUDENTS:
        fs = sorted(glob.glob(f"{MASK}/{subject}/{subject}_masked/{stu}/*第{page}页.jpg"))
        if not fs:
            continue
        gray = cv2.imread(fs[0], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        for qid, img in crop_blocks(gray, tpl).items():
            sizes.setdefault(qid, set()).add(img.shape)
            n += 1
    if n == 0:
        pytest.skip(f"没有 {subject} p{page} 的卷面")
    for qid, ss in sizes.items():
        assert len(ss) == 1, f"{subject} p{page} {qid} 尺寸因学生而异: {ss}"


@pytest.mark.skipif(not MASK.is_dir(), reason="缺少 Mask_Data")
def test_essay_block_spans_full_width():
    """语文第 2 页的作文必须覆盖整页宽。

    旧检测方案（``crop.resolve_regions``）在 8 个学生里有 3 个退化到单栏，
    这是本模块存在的直接原因之一。
    """
    tpl = load_template(MAP, "Chinese", "2")
    essay = [b for b in tpl.blocks if b.type == "essay"]
    assert essay, "语文第2页应有 essay 块"
    for b in essay:
        assert b.w > tpl.size[0] * 0.95, f"{b.q} 只有 {b.w}px 宽，未覆盖整页"
