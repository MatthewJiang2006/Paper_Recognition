"""转录结果格式化：清洗模型输出、生成 Markdown 与 JSON 记录。

只做「格式清理」，绝不修改模型识别出的文字与公式内容。
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

_FENCE_START = re.compile(r"^\s*```(?:markdown|md|latex|tex)?\s*\n", re.IGNORECASE)
_FENCE_END = re.compile(r"\n\s*```\s*$")
_LEADING_ROLE = re.compile(r"^\s*(assistant|Assistant)\s*:\s*", re.IGNORECASE)
_MULTI_BLANK = re.compile(r"\n{4,}")


def clean_model_output(text: str) -> str:
    """去除代码围栏、角色前缀、多余空行；不触碰正文内容。"""
    if not text:
        return ""
    out = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    out = _LEADING_ROLE.sub("", out)
    prev = None
    while prev != out:  # 连续围栏可能嵌套
        prev = out
        out = _FENCE_START.sub("", out)
        out = _FENCE_END.sub("", out)
        out = out.strip()
    out = _MULTI_BLANK.sub("\n\n\n", out)
    return out + "\n" if out else ""


def render_markdown(transcription: str) -> str:
    """Markdown 文件内容 = 模型转录正文（保持干净，便于后续解析）。"""
    return transcription if transcription.endswith("\n") else transcription + "\n"


def build_record(
    *,
    image_path: str,
    image_name: str,
    output_stem: str,
    model_name: str,
    model_path: str,
    transcription: str,
    inference_time_seconds: float,
    peak_gpu_memory_mb: float,
    generation_config: dict,
    image_meta: dict | None = None,
    status: str = "success",
    error: str | None = None,
    device: str = "",
    dtype: str = "",
    prompt_tokens: int = 0,
    output_tokens: int = 0,
    extra: dict | None = None,
) -> dict:
    """构造与阶段一约定一致的 JSON 记录（数值全部来自真实推理）。"""
    record: dict = {
        "image_path": image_path,
        "image_name": image_name,
        "output_stem": output_stem,
        "model": model_name,
        "model_path": model_path,
        "transcription": transcription,
        "inference_time_seconds": round(float(inference_time_seconds), 3),
        "peak_gpu_memory_mb": round(float(peak_gpu_memory_mb), 1),
        "status": status,
        "generation_config": generation_config,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "device": device,
        "dtype": dtype,
        "image_processing": image_meta or {},
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    if error:
        record["error"] = error
    if extra:
        record.update(extra)
    return record


def build_error_record(
    *,
    image_path: str,
    image_name: str,
    output_stem: str,
    model_name: str,
    error: str,
    generation_config: dict,
) -> dict:
    """失败记录：transcription 明确置空，不伪造任何识别内容。"""
    return {
        "image_path": image_path,
        "image_name": image_name,
        "output_stem": output_stem,
        "model": model_name,
        "transcription": None,
        "inference_time_seconds": 0.0,
        "peak_gpu_memory_mb": 0.0,
        "status": "error",
        "error": error,
        "generation_config": generation_config,
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }


def md_path_for(out_dir: Path, stem: str) -> Path:
    return Path(out_dir) / f"{stem}.md"


def json_path_for(out_dir: Path, stem: str) -> Path:
    return Path(out_dir) / f"{stem}.json"


def error_json_path_for(out_dir: Path, stem: str) -> Path:
    return Path(out_dir) / f"{stem}.error.json"
