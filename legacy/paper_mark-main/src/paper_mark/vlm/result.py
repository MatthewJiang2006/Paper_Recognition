"""推理结果的公共数据结构。

为什么单独一个文件
------------------
``InferenceResult`` 原本住在 ``inference.py`` 里，而那个文件第一行就是 ``import torch``。
结果是想接一个远程 API 后端（本地完全不加载模型）时，只要 import 结果类型就会被
torch 拖下水——在没有显卡的开发机上直接 ModuleNotFoundError。

所以把纯数据结构拆出来：本模块**只依赖标准库**，本地后端和远程后端共用同一个返回类型，
``Transcriber`` 也就只依赖这个类型，不再隐式依赖 torch。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class InferenceResult:
    """一次推理的完整产物（文本 + 元数据）。"""

    text: str
    inference_time_seconds: float
    peak_gpu_memory_mb: float
    model_name: str
    generation_config: dict
    device: str = ""
    dtype: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    image_size: tuple[int, int] | None = None
    finish_reason: str = "eos"

    @property
    def truncated(self) -> bool:
        """是否因为触顶 max_new_tokens 被截断（此时 LaTeX 可能不完整）。"""
        return self.finish_reason == "max_new_tokens"

    def meta(self) -> dict:
        return {
            "model": self.model_name,
            "inference_time_seconds": round(self.inference_time_seconds, 3),
            "peak_gpu_memory_mb": round(self.peak_gpu_memory_mb, 1),
            "generation_config": self.generation_config,
            "device": self.device,
            "dtype": self.dtype,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "finish_reason": self.finish_reason,
            "truncated": self.truncated,
            "input_image_size": list(self.image_size) if self.image_size else None,
        }


__all__ = ["InferenceResult"]
