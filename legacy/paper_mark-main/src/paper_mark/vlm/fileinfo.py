"""文件大小相关的小工具。

从已删除的 ``paper_mark.utils.file_utils`` 迁来，只保留 :mod:`vlm` 实际用到的
两个函数。放在 vlm 内部是为了让这个模块**不依赖任何项目内兄弟模块**——
原来的 ``utils`` 目录里还有十几个别的函数，但都服务于已清空的转录流水线。
"""

from __future__ import annotations

from pathlib import Path


def human_bytes(num: float) -> str:
    """把字节数转成人读的形式，如 ``1.2GB``。"""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0:
            return f"{num:3.1f}{unit}"
        num /= 1024.0
    return f"{num:.1f}PB"


def file_size(path: Path) -> int:
    """文件字节数。文件不存在或读不到时返回 0，不抛异常。"""
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0
