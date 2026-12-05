"""跨页题的上下两片合成一张图。

问题
----
化学第 1 页的 22 题写到页底，`(4)(5)` 续在第 2 页顶部；英语第 1 页的
`writing` 最后几句续在第 2 页。切成两块分别送模型，模型看到的是两个残缺片段。

坐标表里用 ``continues`` 字段表达了这层关系（``22-part2`` 的 ``continues = "22"``），
本模块据此把两片拼起来。

用法
----
::

    from paper_mark.crop import load_template, crop_blocks
    from paper_mark.crop.stitch import stitch_page_pair

    tpl1 = load_template(MAP, "Chemistry", "1")
    tpl2 = load_template(MAP, "Chemistry", "2")
    b1 = crop_blocks(g1, tpl1)
    b2 = crop_blocks(g2, tpl2)
    merged = stitch_page_pair(b1, tpl1, b2, tpl2)
    # merged["22"] 是上下拼接后的完整图

为什么不改 crop_blocks
----------------------
``crop_blocks`` 是纯裁剪，一次只处理一页，不该知道别的页。拼接是**跨页**行为，
放在独立函数里，调用方显式选择要不要拼。这样单页测试和跨页测试互不干扰。
"""

from __future__ import annotations

import numpy as np

from . import Template

__all__ = ["stitch_page_pair", "find_continuations", "stitch_pair_image"]


def find_continuations(upper: Template, lower: Template) -> list[tuple[str, str]]:
    """找出下页有哪些块是上页某块的续写。

    Returns:
        ``[(下页块名, 上页主题名), ...]``
    """
    upper_q = {b.q for b in upper.blocks}
    out: list[tuple[str, str]] = []
    for b in lower.blocks:
        if b.continues and b.continues in upper_q:
            out.append((b.q, b.continues))
    return out


def stitch_pair_image(top: np.ndarray, bottom: np.ndarray,
                      *, gap: int = 0) -> np.ndarray:
    """把上下两片竖着拼起来。

    宽度不同时按**较宽者**对齐，窄的一侧用白底（255）补齐，不拉伸——
    拉伸会让笔画粗细变化，影响后续识别。

    Args:
        top: 上半部分（上页那块）。
        bottom: 下半部分（下页那块）。
        gap: 两片之间的空白像素，默认 0。给 8~16 更容易在视觉上分清接缝。

    Returns:
        拼接后的图。灰度输入返回灰度，彩色输入返回彩色。
    """
    if top.size == 0:
        return bottom
    if bottom.size == 0:
        return top

    w = max(top.shape[1], bottom.shape[1])
    ch = top.shape[2] if top.ndim == 3 else None

    def pad(img: np.ndarray) -> np.ndarray:
        if img.shape[1] == w:
            return img
        shape = (img.shape[0], w - img.shape[1]) + ((ch,) if ch else ())
        fill = np.full(shape, 255, dtype=img.dtype)
        return np.hstack([img, fill])

    parts = [pad(top)]
    if gap > 0:
        shape = (gap, w) + ((ch,) if ch else ())
        parts.append(np.full(shape, 255, dtype=top.dtype))
    parts.append(pad(bottom))
    return np.vstack(parts)


def stitch_page_pair(
    upper_blocks: dict[str, np.ndarray],
    upper_tpl: Template,
    lower_blocks: dict[str, np.ndarray],
    lower_tpl: Template,
    *,
    gap: int = 0,
    drop_lower: bool = True,
) -> dict[str, np.ndarray]:
    """把上下两页的块按 ``continues`` 关系合并。

    Args:
        upper_blocks: 上页 ``{题号: 图}``。
        upper_tpl: 上页模板。
        lower_blocks: 下页 ``{题号: 图}``。
        lower_tpl: 下页模板。
        gap: 拼接时插入的空白行数。
        drop_lower: 合并后是否把下页的续写块从结果里移除。``True`` 表示
            下页那块不再单独出现（内容已经在主题里了）。

    Returns:
        合并后的 ``{题号: 图}``。键沿用上页（主题）的题号。
    """
    out = dict(upper_blocks)

    for low_q, up_q in find_continuations(upper_tpl, lower_tpl):
        top = out.get(up_q)
        bottom = lower_blocks.get(low_q)
        if top is None or bottom is None:
            # 缺一半时保留原样，不静默丢内容
            continue
        out[up_q] = stitch_pair_image(top, bottom, gap=gap)
        if drop_lower:
            lower_blocks.pop(low_q, None)

    return out
