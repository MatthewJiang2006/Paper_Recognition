"""生成「原图 ↔ 标准输出」对照页。"""

from __future__ import annotations

from .compare import ReportBatch, build_report, build_reports, ensure_assets
from .markdown_math import render_math_markdown

__all__ = [
    "ReportBatch",
    "build_report",
    "build_reports",
    "ensure_assets",
    "render_math_markdown",
]
