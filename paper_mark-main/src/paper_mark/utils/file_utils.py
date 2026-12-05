"""文件与路径工具：图片扫描、命名、原子写入、日志。

所有路径操作使用 pathlib，兼容中文路径、空格与超长文件名。
本模块只读原始数据，绝不修改 data/ 下的任何文件。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

from ..config import LOGS_DIR, MAX_STEM_LENGTH, SUPPORTED_IMAGE_SUFFIXES

# 文件名中需要替换掉的字符（保留中文、字母、数字、- _ . 和括号）
_ILLEGAL_CHARS = re.compile(r'[\\/:*?"<>|\n\r\t]+')
_WHITESPACE = re.compile(r"\s+")


def is_supported_image(path: Path | str) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_IMAGE_SUFFIXES


def iter_images(target: Path | str, recursive: bool = False) -> list[Path]:
    """返回目标下的图片列表（单个文件或目录）。

    - 目录：只取直接子文件；``recursive=True`` 时递归。
    - 过滤不支持的格式，按文件名（小写）排序，保证批量顺序稳定。
    """
    target = Path(target).expanduser()
    if target.is_file():
        return [target] if is_supported_image(target) else []
    if not target.exists():
        raise FileNotFoundError(f"路径不存在: {target}")
    if not target.is_dir():
        raise NotADirectoryError(f"不是目录: {target}")

    it: Iterable[Path] = target.rglob("*") if recursive else target.glob("*")
    images = [p for p in it if p.is_file() and is_supported_image(p)]
    return sorted(images, key=lambda p: (p.name.lower(), str(p)))


def sanitize_stem(name: str) -> str:
    """把原始文件名（不含扩展名）变成安全、可追溯的输出文件名。"""
    stem = _WHITESPACE.sub("_", name.strip())
    stem = _ILLEGAL_CHARS.sub("_", stem)
    stem = stem.strip("._ ") or "image"
    if len(stem) > MAX_STEM_LENGTH:
        digest = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8]
        stem = f"{stem[: MAX_STEM_LENGTH - 9]}_{digest}"
    return stem


def build_output_stems(
    paths: Sequence[Path], prefix_parent: bool = False
) -> dict[Path, str]:
    """为一批图片生成互不冲突的输出主名。

    ``prefix_parent=True`` 时把**父目录名**写进主名。``Math_masked`` 下 1120 个学生
    用的都是同一组文件名（``数学原卷扫描_第1页.jpg``），只靠文件名去重会把 1120 份
    输出压成 1 份；父目录是学号，加上去既唯一又可追溯：
    ``Math_masked/1001/数学原卷扫描_第1页.jpg`` → ``1001__数学原卷扫描_第1页``。

    即便不加前缀，也按三级策略逐级放宽：

    1. 文件名唯一 → 直接用文件名；
    2. 同名且**父目录不同** → 用父目录名做前缀；
    3. 同名且**同一目录**（``test01.jpg`` / ``test01.png``）→ 追加扩展名；
    4. 兜底：仍有冲突就补路径短哈希，宁可名字难看也不能让输出互相覆盖。
    """
    base_map: dict[Path, str] = {}
    for p in paths:
        stem = sanitize_stem(p.stem)
        if prefix_parent:
            stem = f"{sanitize_stem(p.parent.name)}__{stem}"
        base_map[p] = stem

    groups: dict[str, list[Path]] = {}
    for path, base in base_map.items():
        groups.setdefault(base, []).append(path)

    stems: dict[Path, str] = {}
    for base, group in groups.items():
        if len(group) == 1:
            stems[group[0]] = base
            continue
        if len({p.parent for p in group}) > 1:
            for p in group:
                stems[p] = f"{sanitize_stem(p.parent.name)}__{base}"
        else:
            for p in group:
                ext = p.suffix.lower().lstrip(".") or "img"
                stems[p] = f"{base}__{ext}"

    used: set[str] = set()
    for path, stem in list(stems.items()):
        name = stem
        if name in used:
            digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:6]
            name = f"{stem}__{digest}"
            suffix = 2
            while name in used:
                name = f"{stem}__{digest}_{suffix}"
                suffix += 1
        stems[path] = name
        used.add(name)
    return stems


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    """原子写文本：先写临时文件再替换，避免中途失败留下半截文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)
    return path


def save_json(path: Path, data: dict, indent: int = 2) -> Path:
    return atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=indent))


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def human_bytes(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0:
            return f"{num:3.1f}{unit}"
        num /= 1024.0
    return f"{num:.1f}PB"


def file_size(path: Path) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def sha256_of_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def relative_to_root(path: Path, root: Path) -> str:
    """尽量返回相对项目根目录的 POSIX 风格路径（用于 JSON 记录，便于迁移）。"""
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def setup_logger(
    name: str = "paper_mark",
    log_dir: Path | None = None,
    run_tag: str | None = None,
    level: int = logging.INFO,
) -> tuple[logging.Logger, Path | None]:
    """同时输出到控制台与 ``outputs/logs``，返回 (logger, 日志文件路径)。"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    log_path: Path | None = None
    log_dir = Path(log_dir or LOGS_DIR)
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        tag = run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = log_dir / f"run_{tag}.log"
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)
    except OSError as exc:  # 只读环境下降级为纯控制台日志
        logger.warning("无法写入日志文件（%s），仅使用控制台输出", exc)
        log_path = None

    return logger, log_path
