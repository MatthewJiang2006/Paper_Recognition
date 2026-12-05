"""模板裁剪：按题号坐标表直接切片，零检测、零模型。

就这一件事
----------
读 ``configs/question_map.json``，按每题的 ``x0/x1/y0/y1`` 从整页图上切一块。
没有形态学、没有抽线、没有倾斜纠偏、没有题号匹配、没有跨栏合并。

为什么这么简单就够
------------------
考场上学生**只能在印好的答题框内作答**，框外写的无效。所以框的位置是印在纸上
的固定值，跟谁来答卷、写了多少字都无关。实测 16 个学生、5 科、10 页，
题号行位置的跨学生极差 0~7px（见 ``docs``）。

上一版为什么复杂
----------------
因为它在**没有模板**的前提下工作：要从图里自己找框。那套逻辑（``crop/border.py``，
907 行）确实解决了问题，但代价是不确定性——同一道题在不同学生卷上会被切成
不同宽度，语文跨栏作文在 8 个学生里有 3 个切错。

有了模板，那套逻辑全是多余。

已废弃的旧方案
--------------
以前有个 ``crop`` 模块（border.py 907 行）专门做「从图里找框」：形态学抽线、
倾斜纠偏、题号中心匹配、伪框剔除、跨栏合并、缝隙吸收。那套东西是为了在
**没有模板**的前提下工作。有了模板，全是多余。

现已删除（内容留档在 git tag ``crop-v1.1``）。它带来的问题也一并消失：
同一题在不同学生卷上切出不同尺寸、语文跨栏作文在 8 个学生里 3 个切错、
``resolve_regions`` 会用自己的检测结果覆盖模板坐标（模板写 x=0..2199，
它返回 x=744..1374，只剩中间一栏）。

用法
----
::

    from paper_mark.crop import load_template, crop_blocks

    tpl = load_template("configs/question_map.json", "Chinese", "2")
    blocks = crop_blocks(gray, tpl)          # {题号: ndarray}
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

__all__ = [
    "Block",
    "Template",
    "load_template",
    "check_template",
    "crop_blocks",
    "iter_pages",
    "expand_qnums",
]

TEMPLATE_VERSION = "3.4"


class TemplateMismatch(ValueError):
    """图片尺寸与模板不符——换版式或换分辨率了，不能硬切。"""


@dataclass(frozen=True)
class Block:
    """一道题的裁剪规格。

    Attributes:
        q: 题号。区间题写 ``"1-8"``，跨页续写写 ``"22-part2"``。
        type: ``choice`` / ``fill`` / ``subjective`` / ``essay``。
        x0: 左边界（含）。
        y0: 上边界（含）。含题号行——转录时模型需要知道这是第几题。
        x1: 右边界（不含）。
        y1: 下边界（不含）。
        col: 栏号，从 1 起，仅用于人读。
        continues: 非空表示本块是上一页某题的续写，值为主题号。
        note: 人读说明。
    """

    q: str
    type: str
    x0: int
    y0: int
    x1: int
    y1: int
    col: int = 1
    continues: str = ""
    note: str = ""

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


@dataclass(frozen=True)
class Template:
    """一页的完整裁剪规格。

    Attributes:
        subject: 英文科目名，如 ``"Chinese"``。
        page: 页码字符串，``"1"`` 起。
        size: 模板绑定的页面像素尺寸 ``(宽, 高)``。
        blocks: 该页所有题块，按坐标表中顺序。
        version: 模板版本。
    """

    subject: str
    page: str
    size: tuple[int, int]
    blocks: list[Block]
    version: str = ""

    @property
    def first_qnum(self) -> str:
        return self.blocks[0].q if self.blocks else ""



def expand_qnums(spec: str) -> set[int]:
    """把 ``"1-8"`` / ``"12"`` / ``"1,3,5-7"`` 展开成题号集合。

    非题号的标记（``"writing"``、``"22-part2"``）返回空集——它们没有题号，
    不该算进覆盖率。

    从 ``crop.question`` 迁过来。原模块的检测逻辑要废弃了，但这个纯字符串
    解析还有用，留在 template 里免得为了一个正则去依赖已废弃的模块。
    """
    out: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if part.isdigit():
            out.add(int(part))
        else:
            m = re.match(r"^(\d+)\s*-\s*(\d+)$", part)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if a <= b:
                    out.update(range(a, b + 1))
    return out


def load_template(path: str | Path, subject: str, page: str = "1") -> Template:
    """读模板。

    Args:
        path: ``question_map.json`` 路径。
        subject: 英文科目名。
        page: 页码，``"1"`` 起。

    Raises:
        KeyError: 科目或页码不存在。
        ValueError: 结构不合法（缺 size、y 倒序、栏号越界等）。

    Returns:
        :class:`Template`。
    """
    import json                                    # noqa: PLC0415

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if subject not in data:
        raise KeyError(f"{subject} 不在模板里；已有 {[k for k in data if not k.startswith('_')]}")

    subj = data[subject]
    pages = subj.get("pages") or {}
    if page not in pages:
        raise KeyError(f"{subject} 没有第 {page} 页；已有 {list(pages)}")

    p = pages[page]
    size = p.get("size") or subj.get("size")
    if not size:
        raise ValueError(f"{subject} p{page} 缺 size，无法校验版式")
    size = (int(size[0]), int(size[1]))

    columns = [list(c) for c in (p.get("columns") or subj.get("columns") or [])]
    blocks: list[Block] = []
    for raw in p.get("questions") or []:
        qid = raw["q"]
        col = int(raw.get("col", 1))
        y0, y1 = int(raw["y0"]), int(raw["y1"])

        if raw.get("x0") is not None and raw.get("x1") is not None:
            x0, x1 = int(raw["x0"]), int(raw["x1"])
        else:
            if not (1 <= col <= len(columns)):
                raise ValueError(f"{subject} p{page} {qid}: 栏号 {col} 越界（共 {len(columns)} 栏）")
            x0, x1 = int(columns[col - 1][0]), int(columns[col - 1][1])

        if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
            raise ValueError(
                f"{subject} p{page} {qid}: 框 ({x0},{y0})-({x1},{y1}) 超出页尺寸 {size} 或倒序"
            )

        blocks.append(Block(
            q=qid, type=raw.get("type", ""), x0=x0, y0=y0, x1=x1, y1=y1,
            col=col, continues=raw.get("continues", ""), note=raw.get("note", ""),
        ))

    if not blocks:
        raise ValueError(f"{subject} p{page} 没有任何题块")

    return Template(
        subject=subject, page=page, size=size, blocks=blocks,
        version=data.get("_version", ""),
    )


def check_template(gray: np.ndarray, tpl: Template) -> None:
    """校验图片与模板是否匹配。不匹配就抛异常，绝不静默切错。

    只查尺寸。做题号内容比对需要 OCR，那属于可选增强，不在裁剪路径上。

    Raises:
        TemplateMismatch: 尺寸不符。
    """
    h, w = gray.shape[:2]
    if (w, h) != tpl.size:
        raise TemplateMismatch(
            f"{tpl.subject} p{tpl.page}: 图 {w}x{h} 与模板 {tpl.size[0]}x{tpl.size[1]} 不符。\n"
            f"  版式或分辨率变了。请先把图缩放到模板尺寸，或用 --rescale 让程序等比缩放。"
        )


def crop_blocks(
    gray: np.ndarray,
    tpl: Template,
    *,
    padding: int = 0,
    rescale: bool = False,
) -> dict[str, np.ndarray]:
    """按模板裁出每一块。

    Args:
        gray: 整页灰度图（或 BGR）。
        tpl: 模板。
        padding: 每边额外外扩的像素数。模板坐标是**内容范围**，直接按它切会让
            文字贴住图像边缘；给一点边距对下游识别更友好。外扩不超出页面边界。
            默认 0（严格按模板切）。
        rescale: 尺寸不符时是否等比缩放后再切。默认 ``False``——静默缩放会掩盖
            版式变了这个事实，宁可报错。

    Returns:
        ``{题号: 图像}``，顺序与模板一致。

    Raises:
        TemplateMismatch: 尺寸不符且 ``rescale=False``。
    """
    h, w = gray.shape[:2]
    if (w, h) != tpl.size:
        if not rescale:
            check_template(gray, tpl)              # 抛出带说明的异常
        gray = cv2.resize(gray, tpl.size, interpolation=cv2.INTER_AREA)

    out: dict[str, np.ndarray] = {}
    for b in tpl.blocks:
        x0 = max(0, b.x0 - padding)
        y0 = max(0, b.y0 - padding)
        x1 = min(tpl.size[0], b.x1 + padding)
        y1 = min(tpl.size[1], b.y1 + padding)
        sub = gray[y0:y1, x0:x1]
        if sub.size <= 1:
            continue
        out[b.q] = sub
    return out


def iter_pages(path: str | Path) -> list[tuple[str, str]]:
    """列出模板里所有 ``(科目, 页码)``。"""
    import json                                    # noqa: PLC0415

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: list[tuple[str, str]] = []
    for subj, d in data.items():
        if subj.startswith("_"):
            continue
        for pg in (d.get("pages") or {}):
            out.append((subj, pg))
    return out
