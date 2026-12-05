"""多页并排图片的切页预处理。

本项目的数据是「一张照片拍下三张并排答题纸」，整图缩放到视觉 token 预算后，
每页只剩 500~700px 宽，密集手写公式在这个尺度下必然崩溃（表现为重复循环）。

这里做一个**不依赖模型**的轻量切分：
1. 按页数等分得到理想边界；
2. 在理想边界附近搜索「墨迹最少的列」微调，避开纸张白边；
3. 按比例留少量重叠，防止切掉页边内容。

只做几何切分，不做二值化、不做增强、不修改原始文件。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

# 判定「有墨迹」的灰度阈值（0~255，越小越黑）
INK_THRESHOLD = 200
# 边界搜索窗口：占整图宽度的比例
DEFAULT_SEARCH_RATIO = 0.08
# 每页左右各留的重叠比例（占单页宽度）
DEFAULT_OVERLAP_RATIO = 0.02


@dataclass
class PageCrop:
    """切出的一页及其坐标（写入 JSON 便于回溯）。"""

    image: Image.Image
    box: tuple[int, int, int, int]
    index: int  # 1-based

    def meta(self) -> dict:
        return {
            "page": self.index,
            "box": list(self.box),
            "size": list(self.image.size),
        }


def _column_ink_profile(image: Image.Image, sample_width: int = 1200) -> np.ndarray:
    """返回每一列的墨迹像素占比（0~1），用于寻找页间空隙。"""
    gray = image.convert("L")
    if gray.width > sample_width:
        height = max(1, round(gray.height * sample_width / gray.width))
        gray = gray.resize((sample_width, height), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    return (arr < INK_THRESHOLD).mean(axis=0).astype(np.float64)


def _refine_boundary(
    profile: np.ndarray, ideal: int, search: int, median_ink: float
) -> int:
    """在 ideal 附近找墨迹最少的列；找不到明显空隙则退回等分位置。"""
    width = len(profile)
    lo = max(1, ideal - search)
    hi = min(width - 1, ideal + search)
    if hi <= lo:
        return ideal

    window = profile[lo:hi]
    xs = np.arange(lo, hi)
    # 距离惩罚：避免偏离等分位置太远（同一页内的空白栏不应抢答）
    penalty = 0.15 * np.abs(xs - ideal) / max(1, search) * median_ink
    best = int(xs[int(np.argmin(window + penalty))])

    if profile[best] > 0.6 * median_ink:  # 没有明显空隙
        return ideal
    return best


def find_boundaries(
    image: Image.Image,
    n_pages: int,
    search_ratio: float = DEFAULT_SEARCH_RATIO,
) -> list[int]:
    """返回 n_pages-1 个竖直切分位置（原图坐标系）。"""
    if n_pages <= 1:
        return []

    profile = _column_ink_profile(image)
    scale = image.width / len(profile)
    page_w = len(profile) / n_pages
    search = max(4, int(page_w * search_ratio * 3))
    median_ink = float(np.median(profile)) or 1.0

    cuts = []
    for k in range(1, n_pages):
        ideal = round(k * len(profile) / n_pages)
        pos = _refine_boundary(profile, ideal, search, median_ink)
        cuts.append(int(round(pos * scale)))
    return cuts


def trim_background(
    image: Image.Image,
    ink_threshold: int = INK_THRESHOLD,
    min_ink_ratio: float = 0.002,
    margin_ratio: float = 0.02,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """裁掉页面四周的大片空白（桌面、纸边、答题区外的空行）。

    手机拍的答题纸，内容常常只占页面中间一段；把这段空白送进视觉编码器
    纯属浪费 token 预算——同样的像素预算下，裁掉空白等于把字迹放大了。

    Args:
        image: 单页图。
        ink_threshold: 灰度阈值，低于该值算「墨迹」。
        min_ink_ratio: 一行/一列至少有多少比例的墨迹像素才参与边界计算。
        margin_ratio: 裁切后四周保留的余量（占裁切尺寸的比例）。

    Returns:
        ``(裁剪后的图, box)``；检测不可靠时原样返回 ``(image, 全图 box)``。
    """
    full_box = (0, 0, image.width, image.height)
    gray = image.convert("L")
    # 降采样只为算墨迹分布，不影响输出图像
    if gray.width > 1200:
        height = max(1, round(gray.height * 1200 / gray.width))
        gray = gray.resize((1200, height), Image.BILINEAR)

    ink = np.asarray(gray, dtype=np.uint8) < ink_threshold
    if not ink.any():
        return image, full_box

    rows = np.where(ink.mean(axis=1) >= min_ink_ratio)[0]
    cols = np.where(ink.mean(axis=0) >= min_ink_ratio)[0]
    if rows.size == 0 or cols.size == 0:
        return image, full_box

    sx = image.width / ink.shape[1]
    sy = image.height / ink.shape[0]
    left, right = int(cols[0] * sx), int((cols[-1] + 1) * sx)
    top, bottom = int(rows[0] * sy), int((rows[-1] + 1) * sy)

    w, h = right - left, bottom - top
    # 裁得太狠说明检测跑偏了（比如整页几乎没有笔迹），此时保留原图更安全
    if w < image.width * 0.2 or h < image.height * 0.2:
        return image, full_box

    mx, my = int(w * margin_ratio), int(h * margin_ratio)
    box = (
        max(0, left - mx),
        max(0, top - my),
        min(image.width, right + mx),
        min(image.height, bottom + my),
    )
    if box == full_box:
        return image, full_box
    return image.crop(box), box


# 单页纵向分段：高宽比超过该值就切段，避免整页被压成很细的一条
DEFAULT_BAND_MAX_ASPECT: float = 1.5
# 段与段之间保留的重叠比例（占单段高度的比例），防止切断一行字
DEFAULT_BAND_OVERLAP: float = 0.03
DEFAULT_MAX_BANDS: int = 4


@dataclass
class BandCrop:
    """一页纵向切出的一段（同页内的顺序由 index 表示）。"""

    image: Image.Image
    box: tuple[int, int, int, int]
    index: int  # 1-based，页内序号

    def meta(self) -> dict:
        return {"band": self.index, "box": list(self.box), "size": list(self.image.size)}


def split_bands(
    image: Image.Image,
    max_aspect: float = DEFAULT_BAND_MAX_ASPECT,
    overlap_ratio: float = DEFAULT_BAND_OVERLAP,
    max_bands: int = DEFAULT_MAX_BANDS,
) -> list[BandCrop]:
    """把竖长的一页纵向切成若干段。

    视觉编码器的 patch 数是按整图给的：一张 1:2.1 的长页，
    字迹只分到很稀疏的 patch；切成 1:1 左右的段，同样的字迹能拿到约两倍密度。
    实测同一页由「整页刷屏」变成「干净转录」。

    Args:
        image: 单页图。
        max_aspect: 高宽比超过该值才切段。
        overlap_ratio: 相邻段的重叠比例，避免切断行。
        max_bands: 最大段数，防止过度切分。
    """
    ratio = image.height / max(1, image.width)
    if ratio <= max_aspect:
        return [BandCrop(image=image, box=(0, 0, image.width, image.height), index=1)]

    n = min(max_bands, max(2, math.ceil(ratio / max_aspect)))
    band_h = image.height / n
    overlap = int(round(band_h * overlap_ratio))

    bands: list[BandCrop] = []
    for i in range(n):
        top = max(0, int(round(i * band_h)) - (overlap if i else 0))
        bottom = min(image.height, int(round((i + 1) * band_h)) + (overlap if i < n - 1 else 0))
        if bottom - top < 32:
            continue
        box = (0, top, image.width, bottom)
        bands.append(BandCrop(image=image.crop(box), box=box, index=len(bands) + 1))
    return bands or [BandCrop(image=image, box=(0, 0, image.width, image.height), index=1)]


# --------------------------------------------------------------------------- #
# 按「行间空白」切段（默认策略）
#
# 均分切段有两个问题：一是会把一行算式从中间劈开，二是每段装多少行完全随机
# （同一栏可能一段 3 行、一段 12 行）。改成像人一样「一条一条抄」：
# 只在横向空白带（行与行之间）下刀，每段控制在 4~6 行。
# --------------------------------------------------------------------------- #

# 目标单段高度（像素）：300dpi 下手写一行约 70~90px，430px ≈ 5 行
DEFAULT_BAND_TARGET_HEIGHT: int = 430
# 单段最小高度，避免空白多的地方切出只有一行的碎片
DEFAULT_BAND_MIN_HEIGHT: int = 170
# 判定「空白行」的墨迹占比阈值（该行黑色像素 / 行宽）
DEFAULT_BAND_GAP_INK: float = 0.012
# 一段上下各留的上下文像素，保证切边界上的字不会被切掉
DEFAULT_BAND_CONTEXT_PX: int = 16
# 单页最多切几段，防止低质图片切出几十段拖慢整体
DEFAULT_BAND_MAX_ITEMS: int = 16
# 空白带最短长度（像素），短于此的缝隙不当作切分点
_MIN_GAP_PX: int = 6


def _row_ink_profile(
    image: Image.Image, sample_width: int = 1000, margin_ratio: float = 0.04
) -> tuple[np.ndarray, float]:
    """返回每一行的墨迹占比（0~1）与 原图行 / 采样行 的缩放比。

    只统计中间部分（去掉左右各 ``margin_ratio`` 的边）：答题卡的红色表格竖线
    贯穿整页，若计入统计，每一行都「有墨」，就再也找不到空白带了。
    """
    gray = image.convert("L")
    margin = int(gray.width * margin_ratio)
    if gray.width - 2 * margin > 40:
        gray = gray.crop((margin, 0, gray.width - margin, gray.height))
    scale = 1.0
    if gray.width > sample_width:
        scale = gray.width / sample_width
        height = max(1, round(gray.height / scale))
        gray = gray.resize((sample_width, height), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    return (arr < INK_THRESHOLD).mean(axis=1).astype(np.float64), scale


def find_row_gaps(
    image: Image.Image,
    gap_ink: float = DEFAULT_BAND_GAP_INK,
    min_gap_px: int = _MIN_GAP_PX,
) -> list[tuple[int, int]]:
    """找出所有可作为切分点的横向空白带，返回 ``[(center, height), ...]``（原图坐标）。"""
    profile, scale = _row_ink_profile(image)
    blank = profile <= gap_ink
    min_rows = max(1, int(round(min_gap_px / scale)))

    gaps: list[tuple[int, int]] = []
    start = None
    for idx, is_blank in enumerate(blank):
        if is_blank and start is None:
            start = idx
        elif not is_blank and start is not None:
            if idx - start >= min_rows:
                top, bottom = int(start * scale), int(idx * scale)
                gaps.append(((top + bottom) // 2, bottom - top))
            start = None
    if start is not None and len(blank) - start >= min_rows:
        top, bottom = int(start * scale), int(len(blank) * scale)
        gaps.append(((top + bottom) // 2, bottom - top))
    return gaps


def split_bands_by_lines(
    image: Image.Image,
    target_height: int = DEFAULT_BAND_TARGET_HEIGHT,
    min_height: int = DEFAULT_BAND_MIN_HEIGHT,
    context_px: int = DEFAULT_BAND_CONTEXT_PX,
    max_bands: int = DEFAULT_BAND_MAX_ITEMS,
    gap_ink: float = DEFAULT_BAND_GAP_INK,
) -> list[BandCrop]:
    """按行间空白把一页纵向切成 4~6 行一条的窄段。

    与 :func:`split_bands` 的区别：不按高宽比均分，而是**只在空白带下刀**，
    因此不会把一行公式劈成两半，每段的字数量也接近，模型更容易一次抄完。

    Args:
        image: 单页图。
        target_height: 每段目标高度，实际会落在最接近的空白带上。
        min_height: 段的最小高度。
        context_px: 每段上下额外保留的像素，防止切掉字头字尾。
        max_bands: 最多切几段，超出的部分合并进最后一段。
        gap_ink: 一行墨迹占比低于该值才视为空白。
    """
    height = int(image.height)
    if height <= int(target_height * 1.2):
        return [BandCrop(image=image, box=(0, 0, image.width, height), index=1)]

    gaps = find_row_gaps(image, gap_ink=gap_ink)
    centers = [c for c, _ in gaps]

    cuts: list[int] = []
    pos = 0
    while height - pos > int(target_height * 1.2) and len(cuts) < max_bands - 1:
        ideal = pos + target_height
        # 候选空白带：必须在 [pos+min_height, ideal+半个目标高度] 之间
        lo, hi = pos + int(min_height), ideal + int(target_height * 0.6)
        candidates = [c for c in centers if lo <= c <= hi]
        if candidates:
            cut = min(candidates, key=lambda c: abs(c - ideal))
        else:
            cut = ideal  # 通篇密排没有空白带，只能硬切
        if cut - pos < int(min_height * 0.6):
            cut = min(pos + target_height, height)
        cuts.append(int(cut))
        pos = int(cut)

    edges = [0, *cuts, height]
    # 末尾/开头若只剩一小截（比如 40px 的纸边），并进相邻段，别单独送去推理
    while len(edges) > 2 and edges[-1] - edges[-2] < int(min_height * 0.5):
        edges.pop(-2)
    while len(edges) > 2 and edges[1] - edges[0] < int(min_height * 0.5):
        edges.pop(1)

    bands: list[BandCrop] = []
    for i in range(len(edges) - 1):
        top = max(0, edges[i] - (context_px if i else 0))
        bottom = min(height, edges[i + 1] + (context_px if i < len(edges) - 2 else 0))
        if bottom - top < 32:
            continue
        box = (0, top, image.width, bottom)
        bands.append(BandCrop(image=image.crop(box), box=box, index=len(bands) + 1))
    return bands or [BandCrop(image=image, box=(0, 0, image.width, height), index=1)]


def split_pages(
    image: Image.Image,
    n_pages: int = 3,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    search_ratio: float = DEFAULT_SEARCH_RATIO,
) -> list[PageCrop]:
    """把并排多页的总图切成单页图。

    Args:
        image: 已完成方向校正的整图。
        n_pages: 图中的页数（1 表示不切）。
        overlap_ratio: 每页左右额外保留的重叠比例，防止切掉页边字迹。
        search_ratio: 边界微调搜索范围。
    """
    n_pages = max(1, int(n_pages))
    if n_pages == 1:
        return [PageCrop(image=image, box=(0, 0, image.width, image.height), index=1)]

    cuts = find_boundaries(image, n_pages, search_ratio=search_ratio)
    edges = [0, *cuts, image.width]
    overlap = int(round(image.width / n_pages * overlap_ratio))

    pages: list[PageCrop] = []
    for i in range(n_pages):
        left = max(0, edges[i] - overlap)
        right = min(image.width, edges[i + 1] + overlap)
        if right - left < 8:  # 退化情况，跳过极窄条
            continue
        box = (left, 0, right, image.height)
        pages.append(PageCrop(image=image.crop(box), box=box, index=len(pages) + 1))
    return pages


__all__ = [
    "PageCrop",
    "BandCrop",
    "split_pages",
    "split_bands",
    "split_bands_by_lines",
    "find_boundaries",
    "find_row_gaps",
    "trim_background",
]
