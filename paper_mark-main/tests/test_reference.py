"""参考答案上下文（--ref）的测试：不依赖 GPU / 真实模型。"""

from __future__ import annotations

from pathlib import Path

import pytest

from paper_mark.transcription import prompts
from paper_mark.transcription.reference import (
    MAX_REFERENCE_CHARS,
    ReferenceError,
    compose_system_prompt,
    compose_user_prompt,
    load_reference,
)


def test_load_reference_reads_text_and_meta(tmp_path: Path) -> None:
    ref = tmp_path / "ref.md"
    ref.write_text("## 15\n$f(x)=3e^x-ax-3$\n", encoding="utf-8")

    body, meta = load_reference(ref, project_root=tmp_path)

    assert "3e^x" in body
    assert meta["reference_chars"] == len(body)
    assert meta["reference_truncated"] is False
    assert meta["reference_file"].endswith("ref.md")


def test_missing_or_empty_reference_raises(tmp_path: Path) -> None:
    with pytest.raises(ReferenceError):
        load_reference(tmp_path / "nope.md", project_root=tmp_path)

    empty = tmp_path / "empty.md"
    empty.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(ReferenceError):
        load_reference(empty, project_root=tmp_path)


def test_long_reference_is_truncated(tmp_path: Path) -> None:
    ref = tmp_path / "long.md"
    ref.write_text("答" * (MAX_REFERENCE_CHARS + 500), encoding="utf-8")

    body, meta = load_reference(ref, project_root=tmp_path)

    assert meta["reference_truncated"] is True
    assert "已截断" in body
    # 截断后不会无限膨胀（含尾部提示）
    assert len(body) < MAX_REFERENCE_CHARS + 40


def test_compose_without_reference_is_passthrough() -> None:
    base = prompts.SYSTEM_PROMPT
    assert compose_system_prompt(base, None) == base
    assert compose_user_prompt("hi", None) == "hi"


def test_system_prompt_stays_clean() -> None:
    """参考信息不放系统提示：离图片太远，4B 会把它当成图片内容抄出来。"""
    base = prompts.SYSTEM_PROMPT
    assert compose_system_prompt(base, "参考答案") == base


def test_user_message_carries_reference_block() -> None:
    out = compose_user_prompt("转录这张图", r"$\overrightarrow{AB}\perp\overrightarrow{AC}$")

    assert out.startswith("转录这张图")
    assert "题面速查" in out
    assert r"\overrightarrow{AB}" in out  # LaTeX 花括号不能被模板吃掉
    assert "禁止用这里的答案替换" in out
    # 最后一句必须把注意力拉回图片，否则模型会顺着参考信息往下编
    assert out.rstrip().endswith("输出 Markdown 正文。")


def test_user_prompt_gets_extra_hint_only_with_reference() -> None:
    with_ref = compose_user_prompt("转录这张图", "参考答案")
    assert with_ref.startswith("转录这张图")
    assert "不得抄写" in with_ref


def test_prompt_forbids_meta_commentary() -> None:
    """上一批出现过「（此处计算过程模糊）」这类旁白，规则里要明确禁止。"""
    text = prompts.SYSTEM_PROMPT
    assert "此处模糊" in text
    assert "[无法辨认]" in text
