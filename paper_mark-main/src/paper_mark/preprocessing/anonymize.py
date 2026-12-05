"""把答题卡切成「看不出是哪道题」的小块。

为什么要这么做
--------------
1120 个学生做的是同一份卷子，题号、题面、页眉页脚逐字相同。只要小块里还留着
「15.（13 分）」或印刷题干，模型就能靠「这是第 15 题」的先验把题面背出来，而完全
不看手写——唐山那轮 LoRA 在杭州卷里写出 ``f(a\\ln t+2a)`` 就是这么来的。

流水线
------
1. **印刷底版**：同一位置跨学生统计「多少人在这儿写过墨」。印刷笔画人人都有 → 命中率
   接近 1.0；手写各不相同 → 命中率很低。用命中率而不是分位数，是为了抗噪（见
   :func:`build_printed_template` 里的实测记录）。
2. **对齐**：扫描件之间有 1~3 px 平移。用相位相关估位移，正负两个方向都试一遍，
   取残差小的那个（相位相关的符号容易搞反）。
3. **手写掩码**：本图有墨、且不在印刷笔画（含膨胀）上。写在印刷灰线上的答案
   （填空题下划线）靠「比中值图暗 80」破例保留。
4. **切块**：按空行把手写行分组成 <=3 行一段，裁原图并涂白非手写像素。
   题号、题面、直方图、页眉页脚全部消失。

已知代价：块与块之间切断了上下文，跨块的推导链要按顺序拼回；纯手写、没有印刷锚点，
连笔字的可辨性会下降。这两点要用实测 CER 换，不能靠感觉下结论。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image

# 三折页摊开后的三栏位置（相对整幅宽高）。1120 张扫描的页面几何完全一致
# （连脱敏黑块都在同一坐标），固定比例裁栏比内容自适应稳。
PANEL_BOX: dict[tuple[int, int], tuple[float, float, float, float]] = {
    (1, 1): (0.036, 0.058, 0.358, 0.977),
    (1, 2): (0.358, 0.058, 0.670, 0.977),
    (1, 3): (0.670, 0.058, 0.973, 0.977),
    (2, 1): (0.036, 0.058, 0.358, 0.977),
    (2, 2): (0.358, 0.058, 0.670, 0.977),
    (2, 3): (0.670, 0.058, 0.973, 0.977),
}

DARK_THR = 215             # 单张图里「有墨」的亮度上限（印刷多为灰，取宽松值）
VOTE_THR = 0.70            # 兼容旧名
PRINTED_DILATE = 3         # 印刷掩码膨胀，吃掉局部错位（全局对齐修不了纸张翘曲）
STRONG_DELTA = 80          # 比中值图暗这么多 → 即使落在印刷区也认定是手写
VOTE_MIN = 0.70            # 「多少比例的学生在这个位置有墨」——印刷≈1.0，手写≈0.05
VOTE_MIN = 0.70            # 「多少比例的学生在这个位置有墨」——印刷≈1.0，手写≈0.05
LINE_GAP = 5               # 连续这么多空行才算行间距
MIN_BLOCK_INK = 400        # 一块至少这么多墨像素
MIN_BLOCK_SIDE = 12        # 一块的宽/高下限


@dataclass
class Template:
    """一栏的印刷底版：``median`` 用于对齐与强度比较，``printed`` 是印刷掩码。"""

    median: np.ndarray
    printed: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.median.shape  # type: ignore[return-value]


@dataclass
class Block:
    """一个匿名小块：只剩手写，没有题号/题面。"""

    image: Image.Image
    box: tuple[int, int, int, int]   # 在整页原图中的位置
    line_count: int
    ink: int
    shift: tuple[float, float] = (0.0, 0.0)
    meta: dict = field(default_factory=dict)


def load_gray(path: Path | str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def panel_crop(
    gray: np.ndarray, page: int, col: int,
    panels: dict[tuple[int, int], tuple[float, float, float, float]] | None = None,
) -> np.ndarray:
    """按固定比例裁出一栏（避免 split_pages 的内容自适应带来 ±30 px 抖动）。

    ``panels`` 不传时用杭州卷（三折页）的坐标；唐山卷是横版 A4 单页三栏，
    坐标完全不同，必须显式传一套——见 ``scripts/build_tangshan_blocks.py``。
    """
    panels = PANEL_BOX if panels is None else panels
    if (page, col) not in panels:
        raise KeyError(f"没有第 {page} 页第 {col} 栏的版面定义")
    l, t, r, b = panels[(page, col)]
    h, w = gray.shape
    return gray[int(t * h) : int(b * h), int(l * w) : int(r * w)]


def build_printed_template(
    panels: Sequence[np.ndarray],
    vote_thr: float = VOTE_MIN,
    dark_thr: int = DARK_THR,
) -> Template:
    """跨学生合成印刷底版。

    判印刷不看「有多暗」，而看「多少人在这儿写过」。同一位置的印刷笔画人人都有，
    命中率 ≈ 1.0；手写只在个别学生上出现。实测两种分位数都会翻车：

    * 高分位（p90）让印刷笔画发灰，笔画边缘比底版还暗，于是被当成手写保留下来
      （题面、直方图虚线、页眉页脚就是这么漏进来的）；
    * 低分位（p5）把只出现几张的扫描噪点也留下，反过来把手写咬出满身空洞。

    命中率判据对两者都不敏感：噪点命中率 < 10%，印刷命中率 > 95%。
    """
    if not panels:
        raise ValueError("至少需要一张图才能合成底版")
    arr = np.stack([p for p in panels if p.shape == panels[0].shape])
    if arr.shape[0] < 5:
        raise ValueError(f"底版至少需要 5 张图，当前 {arr.shape[0]} 张")
    median = np.median(arr, axis=0).astype(np.uint8)
    # 判印刷用「命中率」而不是「方差」：实测 80 份扫描之间有 1~2.5 px 抖动，印刷笔画
    # 在像素级的 p90-p10 能到 200 以上（笔画从黑跳到白），方差判据几乎全军覆没
    # （印刷区只判出 0.1%，等于没剥）。命中率只要求「大多数学生这一点有墨」，
    # 抖动只是让笔画边缘的命中率下降到 0.7 左右，仍在阈值之上。
    votes = (arr < dark_thr).mean(axis=0)
    printed = votes >= vote_thr
    # 边缘的命中率低于阈值，不补洞会抠出「虚线字」：先闭运算补内洞，再轻微膨胀
    printed = cv2.morphologyEx(
        printed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2
    ) > 0
    return Template(median=median, printed=printed)


def estimate_shift(img: np.ndarray, ref: np.ndarray, max_shift: int = 14) -> tuple[float, float]:
    """估计 img 相对 ref 的平移（像素），正负方向都用残差验一遍。"""
    a = img.astype(np.float32)
    b = ref.astype(np.float32)
    try:
        (dx, dy), _ = cv2.phaseCorrelate(b, a)
    except cv2.error:
        return 0.0, 0.0
    if abs(dx) > max_shift or abs(dy) > max_shift:
        return 0.0, 0.0

    def residual(shift: tuple[float, float]) -> float:
        warped = shift_image(img, shift)
        return float(np.abs(warped.astype(np.int16) - ref.astype(np.int16)).mean())

    best = min(((dx, dy), (-dx, -dy), (0.0, 0.0)), key=residual)
    return float(best[0]), float(best[1])


def shift_image(img: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    m = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderValue=255)


def local_shift_field(
    img: np.ndarray,
    ref: np.ndarray,
    cells: tuple[int, int] = (4, 4),
    max_shift: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """按网格估计局部位移，返回与 ``img`` 同尺寸的 (dx, dy) 场。

    全局对齐修不掉纸张翘曲：同一栏里，靠近折痕的一段可能偏 4 px，另一段只偏 1 px。
    用单一平移去减底版，边缘就会留下「印刷字的幽灵」，被当成手写抠出来——实测
    第 1 页第 1 栏（涂卡区）就是这样把题头、页眉、校名全漏进来的。
    """
    h, w = img.shape
    nx, ny = cells
    ch, cw = max(32, h // ny), max(32, w // nx)
    dxs = np.zeros((ny, nx), np.float32)
    dys = np.zeros((ny, nx), np.float32)
    for j in range(ny):
        for i in range(nx):
            y0 = min(j * ch, max(0, h - ch))
            x0 = min(i * cw, max(0, w - cw))
            a = img[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32)
            b = ref[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32)
            try:
                (dx, dy), _ = cv2.phaseCorrelate(b, a)
            except cv2.error:
                continue
            if abs(dx) > max_shift or abs(dy) > max_shift:
                continue
            # 相位相关的正负号不稳定，两候选都用残差验一遍
            base = int(np.abs(a - b).mean() * a.size)
            cands = []
            for sx, sy in ((dx, dy), (-dx, -dy)):
                m = np.float32([[1, 0, -sx], [0, 1, -sy]])
                warped = cv2.warpAffine(a, m, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR, borderValue=255)
                cands.append((float(np.abs(warped - b).sum()), sx, sy))
            cands.append((float(base), 0.0, 0.0))
            _, bx, by = min(cands, key=lambda t: t[0])
            dxs[j, i], dys[j, i] = bx, by

    # 网格点 → 全图位移场（先铺满边缘，再插值，避免边界外推乱跳）
    dxf = cv2.resize(np.pad(dxs, ((1, 0), (1, 0)), mode="edge"), (w, h), interpolation=cv2.INTER_LINEAR)
    dyf = cv2.resize(np.pad(dys, ((1, 0), (1, 0)), mode="edge"), (w, h), interpolation=cv2.INTER_LINEAR)
    return dxf, dyf


def warp_ref_to_img(ref: np.ndarray, dxf: np.ndarray, dyf: np.ndarray) -> np.ndarray:
    """按位移场把底版「搬到」当前图上：ref(x+dx, y+dy) ≈ img(x, y)。"""
    h, w = ref.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = (xs + dxf).astype(np.float32)
    map_y = (ys + dyf).astype(np.float32)
    return cv2.remap(ref, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def warp_img_to_ref(img: np.ndarray, dxf: np.ndarray, dyf: np.ndarray) -> np.ndarray:
    """把当前图搬到参考坐标：img'(x, y) = img(x - dx, y - dy)。"""
    h, w = img.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(
        img, (xs - dxf).astype(np.float32), (ys - dyf).astype(np.float32),
        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def align_panels(panels: Sequence[np.ndarray], ref: np.ndarray | None = None) -> list[np.ndarray]:
    """把同一栏的多份扫描对齐到同一坐标系（全局平移 + 网格局部校正）。

    这一步是「跨学生方差」判据能否成立的前提：不对齐的话，印刷笔画在不同学生之间
    错开 1~4 px，同一位置的亮度方差就和手写一样大，印刷区自然判不出来。
    """
    if not panels:
        return []
    ref = panels[0] if ref is None else ref
    out: list[np.ndarray] = []
    for p in panels:
        if p.shape != ref.shape:
            p = cv2.resize(p, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        dx, dy = estimate_shift(p, ref)
        a = shift_image(p, (dx, dy))
        dxf, dyf = local_shift_field(a, ref)
        out.append(warp_img_to_ref(a, dxf, dyf))
    return out


def handwriting_mask(
    img: np.ndarray,
    tmpl: Template,
    dark_thr: int = DARK_THR,
    dilate: int = PRINTED_DILATE,
    strong_delta: int = STRONG_DELTA,
) -> np.ndarray:
    """手写掩码：本图有墨、且不在印刷笔画上；压在印刷灰线上的笔迹破例保留。"""
    printed = tmpl.printed
    if dilate > 0 and printed.any():
        printed = cv2.dilate(printed.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=dilate) > 0
    dark = img < dark_thr
    strong = img.astype(np.int16) < tmpl.median.astype(np.int16) - strong_delta
    return dark & (~printed | strong)


def row_profile(mask: np.ndarray) -> np.ndarray:
    """按行统计墨像素并做 3 行平滑，避免单行噪声把一行字切成两段。"""
    counts = mask.sum(axis=1).astype(np.float32)
    return np.convolve(counts, np.ones(3, np.float32) / 3, mode="same")


def row_runs(mask: np.ndarray, line_gap: int = LINE_GAP) -> list[tuple[int, int]]:
    """按空行切出手写行，返回 [(top, bottom), ...]。"""
    profile = row_profile(mask)
    thr = max(8, int(0.015 * mask.shape[1]))
    has_ink = profile >= thr
    runs: list[tuple[int, int]] = []
    start: int | None = None
    blank = 0
    for y, flag in enumerate(has_ink):
        if flag:
            if start is None:
                start = y
            blank = 0
        elif start is not None:
            blank += 1
            if blank >= line_gap:
                runs.append((start, y - blank + 1))
                start = None
                blank = 0
    if start is not None:
        runs.append((start, len(has_ink)))
    return runs


def split_oversized(
    runs: Sequence[tuple[int, int]],
    profile: np.ndarray,
    max_height: int,
) -> list[tuple[int, int]]:
    """把过高的「行」切到 ``max_height`` 以内。

    学生写得密时行间没有足够空行，投影法会把半栏连成一段（实测出现过 1122 px 的块）。
    这时退回最朴素的办法：在目标高度附近找墨量最低的一行下刀，不会把字从中间劈开。
    """
    out: list[tuple[int, int]] = []
    for top, bottom in runs:
        while bottom - top > max_height:
            lo = top + int(max_height * 0.6)
            hi = min(bottom - 4, top + max_height)
            if hi <= lo:
                break
            cut = lo + int(np.argmin(profile[lo:hi]))
            if cut <= top:
                break
            out.append((top, cut))
            top = cut
        if bottom > top:
            out.append((top, bottom))
    return out


def group_lines(
    runs: Sequence[tuple[int, int]],
    lines_per_block: int = 3,
    max_height: int = 320,
) -> list[tuple[int, int]]:
    """把相邻手写行合并成小块，块内不超过 ``lines_per_block`` 行且不超过 ``max_height``。"""
    blocks: list[tuple[int, int]] = []
    cur: list[tuple[int, int]] = []
    for run in runs:
        if cur and (len(cur) >= lines_per_block or run[1] - cur[0][0] > max_height):
            blocks.append((cur[0][0], cur[-1][1]))
            cur = []
        cur.append(run)
    if cur:
        blocks.append((cur[0][0], cur[-1][1]))
    return blocks


def strip_printed(crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    """只留手写层：其余像素涂白。"""
    out = np.full_like(crop, 255)
    out[mask_crop] = crop[mask_crop]
    return out


class Anonymizer:
    """按 (页, 栏) 维护印刷底版，并把答题卡切成匿名小块。"""

    def __init__(
        self,
        templates: dict[tuple[int, int], Template] | None = None,
        panels: dict[tuple[int, int], tuple[float, float, float, float]] | None = None,
    ) -> None:
        self.templates: dict[tuple[int, int], Template] = dict(templates or {})
        self.panels = dict(panels or PANEL_BOX)

    @classmethod
    def build_from_pages(
        cls,
        page_images: Iterable[tuple[int, np.ndarray]],
        vote_thr: float = VOTE_MIN,
        dark_thr: int = DARK_THR,
        panels: dict[tuple[int, int], tuple[float, float, float, float]] | None = None,
    ) -> "Anonymizer":
        buckets: dict[tuple[int, int], list[np.ndarray]] = {}
        for page, gray in page_images:
            for col in (1, 2, 3):
                buckets.setdefault((page, col), []).append(panel_crop(gray, page, col, panels))
        templates = {
            k: build_printed_template(v, vote_thr=vote_thr, dark_thr=dark_thr)
            for k, v in buckets.items()
        }
        return cls(templates, panels)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for (page, col), tmpl in self.templates.items():
            Image.fromarray(tmpl.median).save(out_dir / f"p{page}c{col}_median.png")
            Image.fromarray((tmpl.printed * 255).astype(np.uint8)).save(out_dir / f"p{page}c{col}_printed.png")

    @classmethod
    def load(cls, out_dir: Path) -> "Anonymizer":
        templates: dict[tuple[int, int], Template] = {}
        for page in (1, 2):
            for col in (1, 2, 3):
                m = out_dir / f"p{page}c{col}_median.png"
                p = out_dir / f"p{page}c{col}_printed.png"
                if m.is_file() and p.is_file():
                    templates[(page, col)] = Template(median=load_gray(m), printed=load_gray(p) > 127)
        if not templates:
            raise FileNotFoundError(f"{out_dir} 下没有底版文件")
        return cls(templates)

    def cut(
        self,
        gray_page: np.ndarray,
        page: int,
        col: int,
        *,
        lines_per_block: int = 3,
        pad: int = 10,
        max_height: int = 320,
        strip: bool = True,
        max_printed_overlap: float = 0.02,
    ) -> list[Block]:
        tmpl = self.templates.get((page, col))
        if tmpl is None:
            raise KeyError(f"缺少第 {page} 页第 {col} 栏的印刷底版")

        panel = panel_crop(gray_page, page, col, self.panels)
        if panel.shape != tmpl.shape:
            panel = cv2.resize(panel, (tmpl.shape[1], tmpl.shape[0]), interpolation=cv2.INTER_AREA)

        dx, dy = estimate_shift(panel, tmpl.median)
        aligned = shift_image(panel, (dx, dy))
        # 这里**不要**再叠加网格局部校正：实测加上之后印刷掩码会失控（大面积被判成
        # 「非印刷」），抠出来的块反而把题面、直方图、页眉全带回来了。原因是对齐后的
        # 方差统计不再稳定 —— 详见 local_shift_field 的说明，暂时保留函数不启用。
        mask = handwriting_mask(aligned, tmpl)
        profile = row_profile(mask)
        runs = split_oversized(row_runs(mask), profile, max_height)
        groups = group_lines(runs, lines_per_block=lines_per_block, max_height=max_height)

        l_off = int(self.panels[(page, col)][0] * gray_page.shape[1])
        t_off = int(self.panels[(page, col)][1] * gray_page.shape[0])

        blocks: list[Block] = []
        dropped_printed = 0
        h, w = mask.shape
        for top, bottom in groups:
            sub = mask[top:bottom]
            if sub.sum() < MIN_BLOCK_INK:
                continue
            xs = np.where(sub.any(axis=0))[0]
            if xs.size == 0:
                continue
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            if (x1 - x0) < MIN_BLOCK_SIDE or (bottom - top) < MIN_BLOCK_SIDE:
                continue
            y0, y1 = max(0, top - pad), min(h, bottom + pad)
            x0p, x1p = max(0, x0 - pad), min(w, x1 + pad)

            # 用「丢弃」代替「擦除」：块里只要还压着印刷区，就整块不要。
            # 逐像素擦除在 2~3 px 抖动下永远会漏（实测漏出直方图虚线框、题干残影），
            # 而「压到就丢」是可验证的：留下来的块按定义不含印刷内容。
            if max_printed_overlap > 0:
                overlap = float(tmpl.printed[y0:y1, x0p:x1p].mean())
                if overlap > max_printed_overlap:
                    dropped_printed += 1
                    continue

            crop = aligned[y0:y1, x0p:x1p]
            mask_crop = mask[y0:y1, x0p:x1p]
            out = strip_printed(crop, mask_crop) if strip else crop
            n_lines = sum(1 for run in runs if run[0] >= top and run[1] <= bottom)
            blocks.append(
                Block(
                    image=Image.fromarray(out),
                    box=(l_off + x0p, t_off + y0, l_off + x1p, t_off + y1),
                    line_count=n_lines,
                    ink=int(mask_crop.sum()),
                    shift=(dx, dy),
                )
            )
        self.last_dropped = dropped_printed
        return blocks
