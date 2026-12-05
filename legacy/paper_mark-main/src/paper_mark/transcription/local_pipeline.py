"""按题型分工：涂卡走 CV，填空/主观走 VLM。

这是**模板链的接缝**——从「已切好的块」到「每块的文本」。上游是
:mod:`paper_mark.crop`，涂卡那一路的下游是 :mod:`paper_mark.choice`，
其余走 :mod:`paper_mark.vlm`。

为什么要分工
------------
实测结论（数据在 ``outputs/vlm_local/compare_omr_vlm.json``）：

* **涂卡交给 VLM 会全错。** 同一份卷、同一块图，VLM 输出
  ``9 ABC / 10 AC / 11 BC``，CV OMR 输出 ``9 BD / 10 BD / 11 AD``；
  单选题更离谱——学生只涂一个选项，VLM 却常给出 2~3 个字母。
  它把「涂黑格子」当成文字在"读"，本质上是幻觉。
* **CV OMR 是可靠的。** 1120 份卷、12320 格上与官方答案零矛盾
  （见 :mod:`paper_mark.choice` 的模块文档）。

==================  ====================  =============================
题块类型             处理方式               理由
==================  ====================  =============================
``choice``          ``choice.read_card``    涂黑是像素级特征，CV 精确且可复核
``fill``            VLM                     手写公式需语义理解
``subjective``      VLM                     手写推导需语义理解
==================  ====================  =============================

**不要**为了"统一架构"把涂卡也塞给 VLM。也**不要**因为个别格墨量高就改
CV 判据——学生 769 第 11 题 A/B 格墨量 0.755/0.714 看着像涂了，但评分表给
2 分（只对 D），证明那些墨迹是涂改痕迹，CV 判 D 是对的。

涂卡版面从哪来
--------------
``configs/choice_layout.json``，按「科目 + 块题号」查。目前只有数学测过，
其他科目查不到版面会抛 ``KeyError`` 并说明怎么补 —— **这是有意的**：
宁可报错，不要拿数学的坐标去读别的科目（那会给出看似正常的错误答案）。

注意本接缝**不再需要整页图**：涂卡改成读块之后，``crop_blocks`` 的输出就够了。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import choice, filling
from ..crop import Template, expand_qnums

# 涂卡版面的默认位置：仓库根的 configs/choice_layout.json
DEFAULT_CHOICE_LAYOUT = Path(__file__).resolve().parents[3] / "configs" / "choice_layout.json"

# 分块后的提示词。**必须保持极简**，这是实测出来的，不是审美偏好。
#
# 消融实验（学生 1 第 13 题，正确答案 √14/4，手写"14"仅约 30px 宽）：
#
#   提示词                                  结果
#   --------------------------------------  ------
#   "转录学生手写内容。公式用 LaTeX。"           ✅ 5/5
#   + "输出纯 Markdown，不要用代码围栏"          ❌
#   + "有图形时用 [图形: 类别] 占位"             ❌
#   + "不要输出解释性旁白"                      ❌
#   + "看不清写 [无法辨认]"                     ❌
#   + "没有任何笔迹就只输出 [空白]"              ❌
#   + 一句等长的无关填充文字                     ❌
#   + "请逐笔核对每一个字符"                     ❌ 5/5
#
# 任何附加指令都会让模型从"仔细辨认像素"切换到"完成任务"，精度反而下降。
# 这不是个别子句的问题，是**指令负担**本身的问题。所以不要"顺手再补一条规则"。
#
# 代价（已知且接受）：图形可能被静默丢弃。
BLOCK_PROMPT = "转录学生手写内容。公式用 LaTeX。"


@dataclass
class BlockResult:
    """一个题块的转录结果。"""

    q: str
    type: str                 # choice / fill / subjective
    source: str               # "choice" 或 "vlm"
    text: str                 # Markdown（VLM 原文）或答案串（OMR，如 "9 BD"）
    answers: dict[int, str] = field(default_factory=dict)   # 仅 choice
    need_review: dict[int, str] = field(default_factory=dict)
    blank: bool = False
    seconds: float = 0.0
    crop_size: tuple[int, int] = (0, 0)
    crop_source: str = "template"
    # 非空表示本块是某题在下一页的续写（值是主题号）
    continues: str = ""

    def as_dict(self) -> dict:
        return {
            "q": self.q, "type": self.type, "source": self.source,
            "text": self.text, "answers": self.answers,
            "need_review": self.need_review, "blank": self.blank,
            "seconds": round(self.seconds, 2), "crop_size": list(self.crop_size),
            "crop_source": self.crop_source, "continues": self.continues,
        }


def _choice_text(answers: dict[int, str]) -> str:
    if not answers:
        return "[空白]"
    return "\n".join(
        f"{q}. {' '.join(answers[q]) if answers[q] else '[空白]'}"
        for q in sorted(answers)
    )


def _tidy_latex(text: str) -> str:
    """清理模型输出里的 LaTeX 噪声，只做无损的格式规整。

    最简提示词下模型会把公式写成 ``$$1 2 . - \\frac { 3 } { 5 }$$``：
    字间有空格、命令与花括号分离。渲染难看，下游比对也要先 normalize 才能匹配。
    这些都是纯格式问题，**用代码修比用提示词修可靠**——加提示词规则会让精度
    下降，见 ``BLOCK_PROMPT`` 的注释。

    只做三件事，不改语义：

    1. 数学环境内的空白全部压掉，但**控制字后面若紧跟字母则保留一个空格**
       （``\\therefore x`` 的 ``\\thereforex`` 是错的，那样会把命令和变量粘成一个
       不存在的命令）。
    2. ``\\frac { a } { b }`` → ``\\frac{a}{b}``（由第 1 条自然得到）。
    3. 题号前缀 ``12.`` 从公式内挪到公式外。

    **只对数学内容挤压空白**。英语卷的作答常常被模型整段包进 ``$$...$$``，
    而挤压会毁掉词间空格：实测把
    ``$$I hope this activity will be a huge success$$``
    变成 ``$$Ihopethisactivitywillbeahugesuccess$$``，完全不可读。
    判据：环境内出现 3 个及以上"含空格的单词"就当成自然语言，原样保留。
    """
    import re

    WORDY = re.compile(r"[A-Za-z]{2,}")

    def _is_prose(body: str) -> bool:
        words = [w for w in re.split(r"\s+", body.strip()) if WORDY.fullmatch(w)]
        return len(words) >= 3

    GUARD = "\x00"
    text = re.sub(r"(\\[a-zA-Z]+)[ \t]+(?=[a-zA-Z])", r"\1" + GUARD, text)

    def _squeeze(m: re.Match) -> str:
        delim, body = m.group(1), m.group(2)
        if _is_prose(body):
            return delim + body.strip() + delim
        body = re.sub(r"[ \t\r\n]+", "", body)
        return delim + body + delim

    text = re.sub(r"(\${1,2})(.+?)\1", _squeeze, text, flags=re.S)
    text = text.replace(GUARD, " ")

    text = re.sub(
        r"\${1,2}\s*(\d{1,2})\s*\.\s*(.+?)\s*\${1,2}",
        lambda m: f"{m.group(1)}. ${m.group(2).strip()}$",
        text, flags=re.S,
    )
    return text.strip()


def _clean(text: str) -> str:
    """去掉模型爱加的外层代码围栏。

    最简提示词已经不带「不要用代码围栏」这句了（因为它会降低精度），
    所以模型更容易套一层 ```` ```markdown ... ``` ````。这是纯格式问题，
    代码里兜底比在提示词里加规则可靠。
    """
    t = (text or "").strip()
    if not t.startswith("```"):
        return t
    lines = t.split("\n")
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def transcribe_blocks(
    blocks: dict[str, np.ndarray],
    tpl: Template,
    ask_vlm,
    *,
    only: set[str] | None = None,
    choice_layout: str | Path | None = None,
    units_path: str | Path | None = None,
) -> list[BlockResult]:
    """对**已裁好的**块做转录。

    吃 ``crop_blocks`` 的输出（或跨页拼接后的结果），按模板标的 ``type`` 分派：
    ``choice`` 走 :func:`paper_mark.choice.read_card`，``fill`` / ``subjective`` 走 VLM。

    Args:
        blocks: ``{题号: 图}``，来自 ``crop_blocks`` 或 ``stitch_page_pair``。
        tpl: 模板，提供题型与顺序。
        ask_vlm: 可调用对象，签名 ``(PIL.Image, prompt) -> str``。
            由调用方注入，便于测试时用桩替换。
        only: 只跑指定题号（调试用）。
        choice_layout: 涂卡版面表路径，默认 ``configs/choice_layout.json``。
        units_path: 填空空清单路径，默认 ``configs/fill_units.json``。
            未配置的块回退到按块题号展开。

    Returns:
        按模板顺序的结果列表。单块 VLM 失败不中断整页。

    Raises:
        KeyError: 某个 ``choice`` 块在本科目下没有测过涂卡版面。
            宁可在开始前就报错，也不要拿别的科目的坐标硬读。
    """
    import time

    from PIL import Image

    layout_path = Path(choice_layout) if choice_layout else DEFAULT_CHOICE_LAYOUT

    # 先把该页所有 choice 块的版面查好：缺版面要在调用 VLM 之前就发现，
    # 否则白跑一遍模型才发现读不了涂卡。
    layouts = {}
    for b in tpl.blocks:
        if b.type != "choice":
            continue
        if only and b.q not in only:
            continue
        layouts[b.q] = choice.load_layout(layout_path, tpl.subject, b.q)

    results: list[BlockResult] = []
    for b in tpl.blocks:
        if only and b.q not in only:
            continue
        arr = blocks.get(b.q)
        if arr is None or arr.size <= 1:
            continue

        t0 = time.time()

        if b.type == "choice" and b.q in layouts:
            card = choice.read_card(arr, layouts[b.q])
            # 题号**以版面为准**，不能用 expand_qnums(b.q) 展开。
            # 语文块题号写的是 "1-18"，但卷面只印 10 格（1,2,3,6,7,10,11,12,15,18），
            # 展开会造出 4、5、8、9 等根本不存在的题号，值为空串，
            # 下游会以为学生「这题没涂」。
            ans = card.answers
            rev = card.need_review
            results.append(BlockResult(
                q=b.q, type=b.type, source="choice",
                text=_choice_text(ans), answers=ans, need_review=rev,
                blank=all(not a for a in ans.values()),
                seconds=time.time() - t0,
                crop_size=(arr.shape[1], arr.shape[0]),
                crop_source="template",
                continues=b.continues,
            ))
            continue

        if b.type == "fill":
            # 填空题交给 filling 模块：它负责「怎么问、怎么收」，
            # 保证模型按 {"空标识": "答案"} 返回并逐空落到 qs 上。
            #
            # 空清单优先取 configs/fill_units.json —— 物理 14 有 11 个空，
            # 且 Ⅰ/Ⅱ 两组的小题号重复（都有 (1)(2)(3)(4)），
            # 按块题号展开只会得到一个 "14"，11 个答案全揉进一个字符串。
            # 没配的块回退到按块题号展开（英语 56-65 → 56..65，一空一题最省事）。
            qs = filling.load_units(b.q, tpl.subject, units_path)
            if qs is None:
                qs = [str(q) for q in sorted(expand_qnums(b.q))]
            fr = filling.read(arr, qs, ask_vlm)
            ans = {q: _tidy_latex(_clean(v)) for q, v in fr.texts.items()}
            results.append(BlockResult(
                q=b.q, type=b.type, source="filling",
                text=_choice_text(ans), answers=ans,
                need_review=dict(fr.error),
                blank=all(not v for v in ans.values()),
                seconds=time.time() - t0,
                crop_size=(arr.shape[1], arr.shape[0]),
                crop_source="template",
                continues=b.continues,
            ))
            continue

        # 主观题（解答题、作文）仍按整块自由转录 —— 答案没有「空」的结构
        im = Image.fromarray(arr)
        try:
            text = ask_vlm(im, BLOCK_PROMPT)
        except Exception as exc:            # 单块失败不拖垮整页
            text = f"[ERROR] {type(exc).__name__}: {exc}"
        text = _tidy_latex(_clean(text))
        results.append(BlockResult(
            q=b.q, type=b.type, source="vlm", text=text,
            blank=text in ("", "[空白]", "[空 白]"),
            seconds=time.time() - t0,
            crop_size=(arr.shape[1], arr.shape[0]),
            crop_source="template",
            continues=b.continues,
        ))

    return results
