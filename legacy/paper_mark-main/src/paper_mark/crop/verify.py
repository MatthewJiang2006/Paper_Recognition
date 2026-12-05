"""模板自检工具：页清单、覆盖率检查、从评分表读权威题号表。

这三个函数原本在 ``crop.question`` 里，和检测逻辑混在一起。检测已废弃，
但它们是**纯数据逻辑**（读 JSON、读 xlsx、题目号集合），与"怎么切图"无关，
所以迁到这里继续用。

为什么覆盖率必须用题号判断
--------------------------
切得准不准是像素级问题，靠肉眼和覆盖率都看不出漏没漏；但题号是连续编号的
语义对象，少一个就是漏一个，不会骗人。实测本项目的漏题就是这样抓出来的：
五科第 2 页整页没标，而「块数对了、边界没切字、无重叠」全部通过——
因为它们只看第 1 页，根本不知道还有第 2 页。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from . import Template, expand_qnums

__all__ = ["page_images", "check_coverage", "load_expected_qnums"]


def page_images(path: str | Path, subject: str) -> dict[str, str]:
    """列出某科目所有页的图片文件名，``{页码: 文件名}``。

    从 ``crop.question`` 迁过来。原来和检测逻辑同处一模块，现在检测废弃了，
    但这个纯 JSON 读取还有用（eval 脚本要遍历页）。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    d = data[subject]
    if "pages" not in d:
        return {"1": d["image"]}
    return {k: v.get("image", "") for k, v in d["pages"].items()}


def check_coverage(
    tpl: Template,
    expected: set[int],
    actual_qnums: dict[str, set[int]] | None = None,
) -> dict:
    """**用题号序列的完整性判断有没有漏题** —— 这是唯一可靠的自检方法。

    为什么必须用题号判断
    --------------------
    切得准不准是像素级问题，靠肉眼和覆盖率都看不出漏没漏；
    但题号是**连续编号的语义对象**，少一个就是漏一个，不会骗人。
    实测本项目的漏题就是这样被抓出来的：五科的第 2 页整页没标，
    而「块数对了、边界没切字、无重叠」这些检查**全部通过**——
    因为它们只看第 1 页，根本不知道还有第 2 页。

    题号从哪来
    ----------
    ``expected`` 应取自评分表（``../Mask_Data/<科目>/<科目>.xlsx`` 的表头 ``1(5)`` 形式），
    那是**出卷方定义的权威题号表**，不是我们自己数的。

    Args:
        tpl: 模板。
        expected: 试卷应有的全部题号。
        actual_qnums: 覆盖某个 ``q.q`` 项实际包含的题号。
            用于处理「涂卡块题号跳号」的情形——如语文涂卡块写作 ``"1-18"``，
            实际只含 1,2,3,6,7,10,11,12,15,18。不提供则按 ``expand_qnums`` 字面展开。

    Returns:
        ``{"expected": n, "covered": n, "missing": [...], "extra": [...],
        "rate": float, "ok": bool}``
    """
    covered: set[int] = set()
    for b in tpl.blocks:
        if actual_qnums and b.q in actual_qnums:
            covered |= actual_qnums[b.q]
        else:
            covered |= expand_qnums(b.q)

    missing = sorted(expected - covered)
    extra = sorted(covered - expected)
    rate = len(covered & expected) / len(expected) if expected else 1.0
    return {
        "subject": tpl.subject,
        "expected": len(expected),
        "covered": len(covered & expected),
        "missing": missing,
        "extra": extra,
        "rate": rate,
        "ok": not missing,
    }


def load_expected_qnums(xlsx_path: str | Path) -> set[int]:
    """从评分表 xlsx 的表头读出该科的**权威题号表**。

    表头形如 ``学生标号 | 总分 | 1(5) | 2(5) | ...``，括号里是该题满分。
    只取 ``数字(分值)`` 形式的列，其余（总分、姓名等）忽略。

    Args:
        xlsx_path: 评分表路径。

    Returns:
        题号集合。
    """
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        ws = wb.worksheets[0]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()
    if len(rows) < 2:
        return set()

    out: set[int] = set()
    for cell in rows[1]:
        if not cell:
            continue
        m = re.match(r"^(\d+)[\(（]", str(cell).strip())
        if m:
            out.add(int(m.group(1)))
    return out
