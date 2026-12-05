"""把扫描版 PDF 拆成单页图片，供后续逐页转录。

为什么要单独渲染
----------------
1. 直接喂 PDF 给视觉模型行不通：它的输入是图像，PDF 必须先光栅化。
2. 扫描件（CamScanner 之类）原始内嵌图往往有 300dpi 上下，一次性把整页塞给
   模型会把三栏手写压到几百像素宽——正是之前照片糊掉的原因，所以这里按页拆开，
   后面再交给 ``split_pages`` 按栏切分。
3. 渲染产物写到 ``outputs/pdf_pages/<pdf名>/``，**绝不改动 data/ 里的原始文件**。

依赖 poppler 的 ``pdftoppm`` / ``pdfinfo``（系统包 poppler-utils）。
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from ..config import DEFAULT_PDF_DPI, PDF_PAGES_DIR
from ..utils.file_utils import sanitize_stem

PDF_SUFFIXES = (".pdf",)
_JPEG_QUALITY = 92


class PdfError(RuntimeError):
    """PDF 处理失败（缺工具、文件损坏、加密等）。"""


def _require(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise PdfError(
            f"未找到 {tool}，请先安装 poppler-utils：sudo apt install poppler-utils"
        )
    return path


def find_pdfs(target: Path | str, recursive: bool = False) -> list[Path]:
    target = Path(target).expanduser()
    if target.is_file():
        return [target] if target.suffix.lower() in PDF_SUFFIXES else []
    if not target.is_dir():
        raise FileNotFoundError(f"路径不存在: {target}")
    it = target.rglob("*") if recursive else target.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in PDF_SUFFIXES)


def pdf_page_count(pdf: Path | str) -> int:
    """用 pdfinfo 读页数（避免为了一个数字引入 PyMuPDF）。"""
    pdf = Path(pdf)
    try:
        out = subprocess.run(
            [_require("pdfinfo"), str(pdf)],
            check=True, capture_output=True, text=True, timeout=120,
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise PdfError(f"pdfinfo 读取失败: {exc.stderr.strip() or exc}") from exc
    match = re.search(r"^Pages:\s+(\d+)", out, re.MULTILINE)
    if not match:
        raise PdfError("pdfinfo 输出中找不到页数")
    return int(match.group(1))


def render_pdf_pages(
    pdf: Path | str,
    out_dir: Path | str | None = None,
    dpi: int = DEFAULT_PDF_DPI,
    *,
    first: int | None = None,
    last: int | None = None,
    force: bool = False,
) -> list[Path]:
    """把 PDF 每页渲染成 JPEG，返回按页码排序的图片路径列表。

    Args:
        pdf: PDF 路径。
        out_dir: 输出目录，默认 ``outputs/pdf_pages/<pdf名>``。
        dpi: 渲染分辨率。扫描件原生约 300dpi，再高只是插值。
        first/last: 只渲染指定页范围（1 起，含端点）。
        force: 已存在也重新渲染。
    """
    pdf = Path(pdf)
    if not pdf.is_file():
        raise PdfError(f"PDF 不存在: {pdf}")
    if not 50 <= int(dpi) <= 600:
        raise PdfError(f"dpi 需在 50~600 之间，收到 {dpi}")

    stem = sanitize_stem(pdf.stem)
    out_dir = Path(out_dir) if out_dir else (PDF_PAGES_DIR / stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = pdf_page_count(pdf)
    lo = max(1, int(first or 1))
    hi = min(total, int(last or total))
    if lo > hi:
        raise PdfError(f"页范围不合法: {lo}~{hi}（共 {total} 页）")

    want = [out_dir / f"{stem}_p{i:03d}.jpg" for i in range(lo, hi + 1)]
    if not force and all(p.exists() and p.stat().st_size > 0 for p in want):
        return want

    cmd = [
        _require("pdftoppm"),
        "-jpeg", "-jpegopt", f"quality={_JPEG_QUALITY}",
        "-r", str(int(dpi)),
        "-f", str(lo), "-l", str(hi),
        str(pdf), str(out_dir / f"{stem}_p"),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=1800)
    except subprocess.CalledProcessError as exc:
        raise PdfError(f"pdftoppm 渲染失败: {exc.stderr.strip() or exc}") from exc

    # poppler 会按总页数补零（_p-01 / _p-001），这里统一成 3 位、并保留真实页码
    produced = sorted(out_dir.glob(f"{stem}_p-*.jpg"))
    normalized: list[Path] = []
    for path in produced:
        match = re.search(r"_p-(\d+)\.jpg$", path.name)
        if not match:
            continue
        target = out_dir / f"{stem}_p{int(match.group(1)):03d}.jpg"
        if path != target:
            if target.exists():
                target.unlink()
            path.replace(target)
        normalized.append(target)
    if not normalized:
        raise PdfError("pdftoppm 没有产出任何图片")
    return sorted(normalized)
