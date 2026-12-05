"""Transcription prompts and result formatting."""

from .formatter import build_record, clean_model_output, render_markdown
from .prompts import SYSTEM_PROMPT, USER_PROMPT, USER_PROMPT_HIGH_DETAIL, build_user_prompt

__all__ = [
    "SYSTEM_PROMPT",
    "USER_PROMPT",
    "USER_PROMPT_HIGH_DETAIL",
    "build_record",
    "build_user_prompt",
    "clean_model_output",
    "render_markdown",
]
