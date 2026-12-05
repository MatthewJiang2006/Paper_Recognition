"""参考答案上下文：把「题面速查」注入到图片之后的用户消息里。

为什么要这个模块：学生字迹连笔、符号形近（``3e^x`` 写成 ``3e*``、``\\sqrt{15}`` 写成
``\\sqrt{5}``），4B 模型单看图片只能猜；手里有一份准确的题面，就有据可依。

但「带答案」有两个已被实测验证的坑（见 README §8.3）：

1. 参考信息写得越长、推导越密，模型越容易**顺着往下编**，而不是照抄图片 —— 会触发复读；
2. 参考信息放在系统提示里离图片太远，模型会把答案**当成图片内容抄出来**。

所以这里定了三条硬规矩：
* 只放「题面 + 一行答案」，不放推导过程；
* 只放在**图片之后的用户消息**里，紧贴生成位置；
* 消息最后一句必须把注意力拉回图片（「现在只转录图片」）。
"""

from __future__ import annotations

from pathlib import Path

from ..utils.file_utils import relative_to_root

# 参考信息会占用上下文：超过这个长度就截断，并告警（太长必然稀释注意力）。
MAX_REFERENCE_CHARS = 4000

# 短、硬、可执行。长篇说教在 4B 上只会稀释注意力。
REFERENCE_HEADER = "==== 本卷题面速查（人工整理，不是图片内容） ===="

REFERENCE_RULES = """用法：仅用于确认符号与式子的正确写法。
1. 学生写错的地方必须原样转录，**禁止用这里的答案替换**。
2. 禁止补出学生没有写的步骤或结论；冲突时以图片为准。
3. 不得输出「参考答案」字样，不得做比对或评价。
4. 看不清只能局部标 [无法辨认]，不得写「此处模糊」「（过程略）」。"""

REFERENCE_FOOTER = (
    "以上速查仅供辨认字迹，**不得抄写**。现在只转录图片中实际可见的内容，"
    "输出 Markdown 正文。"
)


class ReferenceError(ValueError):
    """参考文件不存在、为空或不是文本。"""


def load_reference(path: str | Path, project_root: Path | None = None) -> tuple[str, dict]:
    """读取参考答案文件。

    Returns:
        ``(正文, 元信息)``；元信息写进 JSON，便于回溯这次用了哪份参考、是否被截断。
    """
    path = Path(path)
    if not path.is_file():
        raise ReferenceError(f"参考文件不存在: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ReferenceError(f"参考文件不是 UTF-8 文本: {path}") from exc

    text = text.strip()
    if not text:
        raise ReferenceError(f"参考文件是空的: {path}")

    truncated = len(text) > MAX_REFERENCE_CHARS
    if truncated:
        text = text[:MAX_REFERENCE_CHARS].rstrip() + "\n…（参考信息过长，已截断）"

    meta = {
        "reference_file": relative_to_root(path, project_root) if project_root else str(path),
        "reference_chars": len(text),
        "reference_truncated": truncated,
    }
    return text, meta


def render_block(reference: str) -> str:
    """把参考正文包成一段带用法约束的块。

    注意用字符串拼接而不是 ``str.format``：正文里有 LaTeX 花括号（``\\overrightarrow{AB}``）。
    """
    return "\n".join(
        [
            REFERENCE_HEADER,
            REFERENCE_RULES,
            "---8<---",
            reference.strip(),
            "---8<---",
            REFERENCE_FOOTER,
        ]
    )


def compose_system_prompt(base_prompt: str, reference: str | None) -> str:
    """系统提示保持干净：参考信息不放这里（离图片太远，容易被当成图片内容抄）。"""
    return base_prompt


def compose_user_prompt(base_prompt: str, reference: str | None) -> str:
    """参考信息追加在用户消息（图片之后），最后一句再把注意力拉回图片。"""
    if not reference:
        return base_prompt
    return base_prompt.rstrip() + "\n\n" + render_block(reference)


__all__ = [
    "MAX_REFERENCE_CHARS",
    "REFERENCE_HEADER",
    "REFERENCE_RULES",
    "ReferenceError",
    "compose_system_prompt",
    "compose_user_prompt",
    "load_reference",
    "render_block",
]
