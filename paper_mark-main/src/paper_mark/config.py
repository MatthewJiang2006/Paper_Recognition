"""Shared paths and defaults for image processing and reports."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
PAPER_DIR: Path = DATA_DIR / "paper"
STUDENT_ANSWER_DIR: Path = DATA_DIR / "student_answer"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
MARKDOWN_DIR: Path = OUTPUTS_DIR / "markdown"
JSON_DIR: Path = OUTPUTS_DIR / "json"
LOGS_DIR: Path = OUTPUTS_DIR / "logs"
# 「原图 ↔ 标准输出」对照页（见 report/compare.py）
COMPARE_DIR: Path = OUTPUTS_DIR / "compare"
# 扫描版 PDF 逐页渲染出来的图片（派生文件，不动 data/）
PDF_PAGES_DIR: Path = OUTPUTS_DIR / "pdf_pages"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"


DEFAULT_PDF_DPI = 300
DEFAULT_MAX_SIDE = 2600
DEFAULT_MIN_READABLE_WIDTH = 900
SUPPORTED_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})
MAX_STEM_LENGTH = 120
