"""VLM 推理：单图转录（单卡、batch_size=1、确定性解码）。

调用链与官方示例一致：
    processor.apply_chat_template(...) -> processor(...) -> model.generate(...)

只解码**新生成**的 token，避免把输入 prompt 一起回显。
"""

from __future__ import annotations

import inspect
import time
from typing import Any

import torch
from PIL import Image
from transformers import GenerationConfig

from ..config import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DEFAULT_REPETITION_PENALTY,
)
from .model_loader import ModelHandle
from .prompts import SYSTEM_PROMPT, USER_PROMPT
from .result import InferenceResult

__all__ = ["InferenceResult", "VLMInference"]


class VLMInference:
    """持有模型句柄，可在同一实例上连续处理多张图片。"""

    def __init__(self, handle: ModelHandle, default_gen: dict | None = None) -> None:
        self.handle = handle
        self.model = handle.model
        self.processor = handle.processor
        self.device = handle.device
        self.default_gen = default_gen or {}
        self._supports_pixel_budget = self._check_pixel_budget_support()

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    def _check_pixel_budget_support(self) -> bool:
        """检测 processor 是否接受 max_pixels/min_pixels（不同版本差异较大）。"""
        try:
            sig = inspect.signature(self.processor.image_processor.__call__)
            return "max_pixels" in sig.parameters or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (AttributeError, ValueError, TypeError):
            return False

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def build_inputs(
        self,
        image: Image.Image,
        system_prompt: str = SYSTEM_PROMPT,
        user_prompt: str = USER_PROMPT,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> dict[str, Any]:
        """按官方多模态消息格式构造模型输入。"""
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        proc_kwargs: dict[str, Any] = {"text": [text], "images": [image], "return_tensors": "pt"}
        if self._supports_pixel_budget:
            if max_pixels is not None:
                proc_kwargs["max_pixels"] = int(max_pixels)
            if min_pixels is not None:
                proc_kwargs["min_pixels"] = int(min_pixels)

        try:
            inputs = self.processor(**proc_kwargs)
        except TypeError:
            # 老版本 processor 不接受像素预算参数时退回最小调用
            inputs = self.processor(text=[text], images=[image], return_tensors="pt")

        return inputs.to(self.device)

    def build_generation_config(
        self,
        max_new_tokens: int,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        no_repeat_ngram_size: int = 0,
    ) -> GenerationConfig:
        """构造确定性解码配置。

        模型自带的 ``generation_config.json`` 里带 temperature/top_p/top_k，
        在 ``do_sample=False`` 下会触发 "generation flags are not valid" 警告，
        这里显式清空，保证解码参数完全由本项目控制、可复现。

        Args:
            no_repeat_ngram_size: 禁止重复的 n-gram 长度；0 表示不限制。
                仅在检测到复读循环后的重试里使用（硬约束才能打断整段复读）。
        """
        base = getattr(self.model, "generation_config", None)
        cfg = GenerationConfig.from_dict(base.to_dict()) if base is not None else GenerationConfig()

        cfg.do_sample = False
        cfg.num_beams = 1
        cfg.temperature = None
        cfg.top_p = None
        cfg.top_k = None
        cfg.max_length = None
        cfg.max_new_tokens = int(max_new_tokens)
        cfg.use_cache = True
        cfg.repetition_penalty = float(repetition_penalty)
        cfg.no_repeat_ngram_size = int(no_repeat_ngram_size or 0)

        eos_id = getattr(self.processor.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            cfg.eos_token_id = eos_id
            cfg.pad_token_id = eos_id
        return cfg

    # ------------------------------------------------------------------ #
    # 主推理入口
    # ------------------------------------------------------------------ #
    def run(
        self,
        image: Image.Image,
        system_prompt: str = SYSTEM_PROMPT,
        user_prompt: str = USER_PROMPT,
        max_new_tokens: int | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        repetition_penalty: float | None = None,
        no_repeat_ngram_size: int = 0,
    ) -> InferenceResult:
        max_new_tokens = int(
            max_new_tokens or self.default_gen.get("max_new_tokens") or DEFAULT_MAX_NEW_TOKENS
        )
        min_pixels = int(min_pixels or self.default_gen.get("min_pixels") or DEFAULT_MIN_PIXELS)
        max_pixels = int(max_pixels or self.default_gen.get("max_pixels") or DEFAULT_MAX_PIXELS)
        repetition_penalty = float(
            repetition_penalty
            or self.default_gen.get("repetition_penalty")
            or DEFAULT_REPETITION_PENALTY
        )

        inputs = self.build_inputs(image, system_prompt, user_prompt, min_pixels, max_pixels)
        prompt_len = inputs["input_ids"].shape[1]

        gen_config = self.build_generation_config(
            max_new_tokens, repetition_penalty, no_repeat_ngram_size
        )
        eos_id = getattr(self.processor.tokenizer, "eos_token_id", None)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        started = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, generation_config=gen_config)
        self._sync()
        elapsed = time.perf_counter() - started

        generated = output_ids[:, prompt_len:]
        text = self.processor.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        n_out = int(generated.shape[1])
        if eos_id is not None and n_out and int(generated[0, -1]) == int(eos_id):
            finish_reason = "eos"
        elif n_out >= max_new_tokens:
            finish_reason = "max_new_tokens"
        else:
            finish_reason = "eos"

        peak_mb = 0.0
        if self.device.type == "cuda":
            peak_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2

        cfg = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": int(no_repeat_ngram_size or 0),
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "attn_implementation": self.handle.extra.get("attn_implementation", "sdpa"),
        }

        result = InferenceResult(
            text=text,
            inference_time_seconds=elapsed,
            peak_gpu_memory_mb=peak_mb,
            model_name=self.handle.model_name,
            generation_config=cfg,
            device=str(self.device),
            dtype=str(self.handle.dtype).replace("torch.", ""),
            prompt_tokens=int(prompt_len),
            output_tokens=n_out,
            image_size=image.size,
            finish_reason=finish_reason,
        )

        # 释放本次输入张量，避免批量处理时逐张累积
        del inputs, output_ids, generated
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return result
