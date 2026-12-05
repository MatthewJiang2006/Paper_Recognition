"""格式化与提示词测试（不依赖 GPU / 模型）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_mark.transcription.formatter import (  # noqa: E402
    build_error_record,
    build_record,
    clean_model_output,
    render_markdown,
)
from paper_mark.transcription.prompts import (  # noqa: E402
    SYSTEM_PROMPT,
    USER_PROMPT,
    build_user_prompt,
)


def test_clean_strips_markdown_fence():
    raw = "```markdown\n## 一、计算\n$$2+3=6$$\n```"
    assert clean_model_output(raw) == "## 一、计算\n$$2+3=6$$\n"


def test_clean_strips_plain_fence_and_role():
    assert clean_model_output("assistant:\n```\nabc\n```") == "abc\n"


def test_clean_keeps_body_untouched():
    body = "1. $x=1$ 学生写错为 $x=2$"
    assert clean_model_output(body).strip() == body


def test_render_markdown_ensures_newline():
    assert render_markdown("abc").endswith("\n")


def test_build_record_fields():
    rec = build_record(
        image_path="data/student_answer/a.jpg",
        image_name="a.jpg",
        output_stem="a",
        model_name="test-model",
        model_path="test-model-path",
        transcription="x\n",
        inference_time_seconds=1.23456,
        peak_gpu_memory_mb=1234.56,
        generation_config={"max_new_tokens": 1536},
    )
    assert rec["status"] == "success"
    assert rec["inference_time_seconds"] == 1.235
    assert rec["peak_gpu_memory_mb"] == 1234.6
    assert rec["model"] == "test-model"


def test_error_record_has_no_fake_content():
    rec = build_error_record(
        image_path="a.jpg",
        image_name="a.jpg",
        output_stem="a",
        model_name="m",
        error="CUDA OOM",
        generation_config={},
    )
    assert rec["status"] == "error"
    assert rec["transcription"] is None
    assert rec["error"] == "CUDA OOM"


def test_prompts_non_empty_and_contain_rules():
    assert "忠实" in SYSTEM_PROMPT
    assert "[无法辨认]" in SYSTEM_PROMPT
    assert "2+3=6" in SYSTEM_PROMPT
    assert USER_PROMPT
    assert "细节" in build_user_prompt(True)
