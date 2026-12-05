"""转录质量检查：识别「复读循环」这类退化输出。

贪心解码在密集手写页上偶尔会退化：同一段公式原封不动地重复三遍以上，
看起来是合法 LaTeX，但内容是凭空生成的，必须落盘前标出来，
否则后续按行评分会被污染。

这里只做**文本层**的检测，不判断数学对错——判断对错不属于第一阶段。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

# 一个「重复块」至少要有多长（字符数）才算异常，
# 避免把「解：」「$\therefore$」这类正常短重复误判为循环。
MIN_BLOCK_CHARS: int = 40
# 同一段连续内容重复到第几次就判为循环
LOOP_REPEAT_THRESHOLD: int = 3
# 单行重复占比超过该值也判为循环（应对逐行刷同一句话的情况）。
# 只统计「实质内容行」，避免「解：」「$\therefore$」这类短标记把比例抬上去。
LOOP_DUPLICATE_LINE_RATIO: float = 0.5
SUBSTANTIAL_LINE_CHARS: int = 8
# 参与重复块检测的最大行数（防止超长输出拖慢检测）
MAX_LINES: int = 400


MAX_BLOCK_LINES: int = 4
# 近似重复的相似度阈值：模型刷屏时常常只改几个词（极大值/最大值），
# 完全相等的判据会漏掉这类换汤不换药的退化输出。
SIMILARITY_THRESHOLD: float = 0.85


def _squash(line: str) -> str:
    """压掉空白和常见标点，让「$ f(x) $」与「\\( f(x) \\)」被视为同一内容。"""
    text = line.replace("\\(", "$").replace("\\)", "$").replace("\\[", "$$").replace("\\]", "$$")
    return "".join(text.split())


def _similar(a: str, b: str) -> bool:
    """判断两行是否为「同一内容的轻微改写」。"""
    if a == b:
        return True
    sa, sb = _squash(a), _squash(b)
    if sa == sb:
        return True
    if min(len(sa), len(sb)) < 10:
        return False
    # 快速排除：长度差过大或首尾都不像，就不做昂贵的比对
    if abs(len(sa) - len(sb)) > max(len(sa), len(sb)) * 0.4:
        return False
    return SequenceMatcher(None, sa, sb).ratio() >= SIMILARITY_THRESHOLD


def _blocks_equal(lines: list[str], i: int, j: int, size: int) -> bool:
    return all(_similar(lines[i + k], lines[j + k]) for k in range(size))


def _detect_block_loop(
    lines: list[str], min_block_chars: int, threshold: int
) -> tuple[int, str]:
    """寻找「连续若干行作为一个整体被重复」的模式。

    退化输出并不总是同一段连着刷三遍，更常见的是 A/B 两段交替循环
    （A B A B A B），甚至只是把「极大值」改成「最大值」再刷一遍。
    所以这里按块长度 1~4 行检测周期重复，比较时用近似匹配。

    Returns:
        ``(重复次数, 重复块预览)``；没有重复时次数为 1。
    """
    n = len(lines)
    best_repeat = 1
    best_block: tuple[str, ...] = ()

    for size in range(1, MAX_BLOCK_LINES + 1):
        if n < size * threshold:
            continue
        i = 0
        while i + size * threshold <= n:
            block = lines[i : i + size]
            if len("".join(block)) < min_block_chars:
                i += 1
                continue

            repeats = 1
            j = i + size
            while j + size <= n and _blocks_equal(lines, i, j, size):
                repeats += 1
                j += size

            if repeats >= threshold:
                if repeats > best_repeat or (
                    repeats == best_repeat and len("".join(block)) > len("".join(best_block))
                ):
                    best_repeat, best_block = repeats, tuple(block)
                i = j
            else:
                i += 1

    return best_repeat, " / ".join(best_block)
def _normalize_line(line: str) -> str:
    """去掉首尾空白并压缩连续空格，用于判断内容是否真的相同。"""
    return " ".join(line.split())


@dataclass
class RepetitionReport:
    """一次转录的重复度分析结果。"""

    loop_detected: bool = False
    max_block_repeat: int = 1
    repeated_block_preview: str = ""
    duplicate_line_ratio: float = 0.0
    line_count: int = 0

    def as_dict(self) -> dict:
        return {
            "loop_detected": self.loop_detected,
            "max_block_repeat": self.max_block_repeat,
            "duplicate_line_ratio": round(self.duplicate_line_ratio, 3),
            "repeated_block_preview": self.repeated_block_preview,
            "line_count": self.line_count,
        }


def analyze_repetition(
    text: str,
    min_block_chars: int = MIN_BLOCK_CHARS,
    threshold: int = LOOP_REPEAT_THRESHOLD,
) -> RepetitionReport:
    """检测输出中的周期性重复（复读循环）。

    做法：把非空行归一化后，按 1~4 行为一个块，寻找「连续相同的块」；
    同一个块重复达到 ``threshold`` 次、且块内容长度超过 ``min_block_chars``，
    就认为模型陷入了循环。这样既能抓到「同一段刷三遍」，
    也能抓到「A B A B A B」这种交替循环。

    Args:
        text: 模型原始输出。
        min_block_chars: 重复块的最小字符长度。
        threshold: 判为循环的重复次数。
    """
    lines = [_normalize_line(ln) for ln in text.splitlines()]
    lines = [ln for ln in lines if ln][:MAX_LINES]
    report = RepetitionReport(line_count=len(lines))
    if len(lines) < 2:
        return report

    report.duplicate_line_ratio = 0.0
    substantial = [ln for ln in lines if len(ln) >= SUBSTANTIAL_LINE_CHARS]
    if len(substantial) >= 4:
        report.duplicate_line_ratio = 1.0 - len(set(substantial)) / len(substantial)

    best_repeat, best_block = _detect_block_loop(lines, min_block_chars, threshold)
    report.max_block_repeat = best_repeat
    if best_block:
        report.repeated_block_preview = best_block[:200]

    report.loop_detected = (
        best_repeat >= threshold or report.duplicate_line_ratio >= LOOP_DUPLICATE_LINE_RATIO
    )
    return report


def quality_score(text: str, report: RepetitionReport, truncated: bool) -> tuple:
    """给候选输出打分，用于「重试后保留更优结果」的比较。

    排序规则（越大越好）：
    1. 没有陷入复读循环；
    2. 没有被 max_new_tokens 截断；
    3. 内容更长（信息量更大）。
    """
    return (
        0 if report.loop_detected else 1,
        0 if truncated else 1,
        len(text),
    )


# 系统提示词里的示例算式。整段画面空白时，模型会把它们当成「该输出的内容」抄一遍。
# 这是唯一能可靠区分「空片段被硬喂进模型」的信号，命中即判定该段作废。
PROMPT_ECHO_MARKERS: tuple[str, ...] = (
    "2+3=6",
    "2 + 3 = 6",
    "4\\times5=20",
    "4\\times 5=20",
    "7-2=5",
    "7 - 2 = 5",
    "9\\div3=3",
    "9\\div 3=3",
    "1+1=2",
    "1 + 1 = 2",
    "8-6=2",
    "8 - 6 = 2",
)


def looks_like_prompt_echo(text: str, min_hits: int = 2) -> bool:
    """判断输出是否只是把提示词示例复述了一遍（片段空白时的典型故障）。"""
    hits = sum(1 for marker in PROMPT_ECHO_MARKERS if marker in text)
    if hits >= min_hits:
        return True
    # 只命中一条也可能是「真的抄了那道题」，要求命中数 >= 2 才判废
    return False


__all__ = [
    "RepetitionReport",
    "analyze_repetition",
    "quality_score",
    "looks_like_prompt_echo",
    "MIN_BLOCK_CHARS",
    "LOOP_REPEAT_THRESHOLD",
]
