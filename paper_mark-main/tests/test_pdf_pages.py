"""扫描版 PDF 拆页的测试。

依赖系统的 poppler-utils；没有安装或没有样例 PDF 时自动跳过。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image

from paper_mark.config import PROJECT_ROOT
from paper_mark.preprocessing.pdf_pages import (
    PdfError,
    find_pdfs,
    pdf_page_count,
    render_pdf_pages,
)

SAMPLE = PROJECT_ROOT / "data" / "student_answer" / "StudentPaperScanning.pdf"

pytestmark = [
    pytest.mark.skipif(
        shutil.which("pdftoppm") is None or shutil.which("pdfinfo") is None,
        reason="未安装 poppler-utils",
    ),
    pytest.mark.skipif(not SAMPLE.is_file(), reason="缺少样例扫描 PDF"),
]


def test_page_count_and_render_one_page(tmp_path: Path):
    assert pdf_page_count(SAMPLE) == 30

    pages = render_pdf_pages(SAMPLE, out_dir=tmp_path, dpi=100, first=1, last=1)
    assert len(pages) == 1
    assert pages[0].name.endswith("_p001.jpg")
    assert pages[0].stat().st_size > 10_000

    with Image.open(pages[0]) as img:
        # A4 横向版面：100dpi 下约 1169×826
        assert img.width > img.height
        assert img.width == pytest.approx(1169, abs=6)
        assert img.height == pytest.approx(826, abs=6)


def test_render_is_cached(tmp_path: Path):
    first = render_pdf_pages(SAMPLE, out_dir=tmp_path, dpi=80, first=1, last=1)
    mtime = first[0].stat().st_mtime_ns

    again = render_pdf_pages(SAMPLE, out_dir=tmp_path, dpi=80, first=1, last=1)
    assert again[0].stat().st_mtime_ns == mtime  # 命中缓存，不重复渲染

    forced = render_pdf_pages(SAMPLE, out_dir=tmp_path, dpi=80, first=1, last=1, force=True)
    assert forced[0].stat().st_mtime_ns != mtime


def test_bad_dpi_raises(tmp_path: Path):
    with pytest.raises(PdfError):
        render_pdf_pages(SAMPLE, out_dir=tmp_path, dpi=10)


def test_missing_pdf_raises(tmp_path: Path):
    with pytest.raises(PdfError):
        render_pdf_pages(tmp_path / "nope.pdf", out_dir=tmp_path)


def test_find_pdfs(tmp_path: Path):
    (tmp_path / "a.pdf").write_bytes(b"x")
    (tmp_path / "b.jpg").write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.pdf").write_bytes(b"x")

    assert [p.name for p in find_pdfs(tmp_path)] == ["a.pdf"]
    assert [p.name for p in find_pdfs(tmp_path, recursive=True)] == ["a.pdf", "c.pdf"]
    assert find_pdfs(tmp_path / "a.pdf") == [tmp_path / "a.pdf"]
    assert find_pdfs(tmp_path / "b.jpg") == []
