"""Qwen3-VL 模型加载。

约定
----
* 只从**项目本地目录**加载权重，不联网拉取（便于离线复现）。
* 单卡运行、batch_size = 1、评测模式、默认 BF16、默认 SDPA 注意力。
* 不启用 CPU Offload、不做量化、不自动降级精度。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..config import (
    MODEL_DIR,
    MODEL_SHORT_NAME,
    REQUIRED_MODEL_FILES,
    model_name_from_path,
)
from .fileinfo import file_size, human_bytes

# Qwen3-VL 的官方模型类。不同 transformers 小版本的导出位置不同，
# 这里做三级兼容：顶层导出 -> 子模块 -> 通用 AutoModelForImageTextToText。
AutoProcessor = None  # type: ignore[assignment]
_QWEN3VL_CLS = None
try:  # transformers >= 4.57（推荐）
    from transformers import AutoProcessor  # noqa: F401
    from transformers import Qwen3VLForConditionalGeneration as _QWEN3VL_CLS  # noqa: F401
except ImportError:
    try:
        from transformers import AutoProcessor  # noqa: F401
        from transformers.models.qwen3_vl import (  # noqa: F401
            Qwen3VLForConditionalGeneration as _QWEN3VL_CLS,
        )
    except ImportError:
        try:
            from transformers import AutoProcessor, AutoModelForImageTextToText

            _QWEN3VL_CLS = AutoModelForImageTextToText
        except ImportError as exc:  # pragma: no cover - 依赖缺失时给出明确指引
            raise ImportError(
                "当前 transformers 版本不支持 Qwen3-VL，请安装 transformers>=4.57.0：\n"
                "    pip install 'transformers==4.57.6'"
            ) from exc

Qwen3VLForConditionalGeneration = _QWEN3VL_CLS


class ModelLoadError(RuntimeError):
    """模型无法加载（文件缺失 / 显存不足 / 其他运行时错误）。"""


@dataclass
class ModelHandle:
    """已加载的模型与处理器，供推理模块复用（避免重复加载）。"""

    model: Any
    processor: Any
    device: torch.device
    dtype: torch.dtype
    model_path: Path
    model_name: str = MODEL_SHORT_NAME
    load_time_seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def describe(self) -> dict:
        info = {
            "model_name": self.model_name,
            "model_path": str(self.model_path),
            "device": str(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "load_time_seconds": round(self.load_time_seconds, 3),
        }
        if self.is_cuda:
            info["gpu_name"] = torch.cuda.get_device_name(self.device)
            info["gpu_total_memory_mb"] = round(
                torch.cuda.get_device_properties(self.device).total_memory / 1024**2, 1
            )
            info["gpu_allocated_mb_after_load"] = round(
                torch.cuda.memory_allocated(self.device) / 1024**2, 1
            )
        info.update(self.extra)
        return info


# --------------------------------------------------------------------------- #
# 设备与精度
# --------------------------------------------------------------------------- #
def resolve_device(preference: str = "auto") -> torch.device:
    """auto -> 有 CUDA 就用 CUDA，否则退回 CPU。"""
    pref = (preference or "auto").lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ModelLoadError(
                "指定了 CUDA，但 torch.cuda.is_available() 为 False。\n"
                "请检查：nvidia-smi 是否正常、/dev/nvidia* 是否存在、"
                "PyTorch 是否为 CUDA 构建（python -c \"import torch;print(torch.version.cuda)\"）。"
            )
        return torch.device(pref)
    return torch.device("cpu")


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    """精度策略：CUDA 默认 BF16；CPU 默认 FP32（CPU 上 BF16 往往更慢）。"""
    name = (name or "auto").lower()
    if name == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if _cuda_supports_bf16(device) else torch.float16
        return torch.float32
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"不支持的 dtype: {name}")
    if device.type == "cpu" and mapping[name] in (torch.bfloat16, torch.float16):
        return mapping[name]  # 允许显式指定，但 CPU 上 bf16/fp16 仅供参考
    return mapping[name]


def _cuda_supports_bf16(device: torch.device) -> bool:
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 8  # Ampere 及以上原生支持 BF16，Blackwell(sm_120) 满足
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# 本地模型目录检查
# --------------------------------------------------------------------------- #
def model_dir_status(model_path: Path | str = MODEL_DIR) -> dict:
    """检查本地模型目录是否完整（文件齐全 + 体积合理）。"""
    model_path = Path(model_path)
    status: dict = {
        "path": str(model_path),
        "exists": model_path.is_dir(),
        "missing_files": [],
        "safetensors": [],
        "total_bytes": 0,
        "ready": False,
    }
    if not model_path.is_dir():
        return status

    for name in REQUIRED_MODEL_FILES:
        if not (model_path / name).is_file():
            status["missing_files"].append(name)

    shards = sorted(model_path.glob("*.safetensors"))
    index_file = model_path / "model.safetensors.index.json"
    if index_file.is_file():
        status["index"] = index_file.name
    status["safetensors"] = [
        {"name": p.name, "size": file_size(p), "size_human": human_bytes(file_size(p))}
        for p in shards
    ]
    for item in status["safetensors"]:
        status["total_bytes"] += item["size"]

    # 权重至少要有一个 safetensors，且总量 > 1GB 才算下载完整
    status["ready"] = (
        not status["missing_files"]
        and len(shards) >= 1
        and status["total_bytes"] > 1024**3
    )
    status["total_human"] = human_bytes(status["total_bytes"])
    return status


# --------------------------------------------------------------------------- #
# 加载
# --------------------------------------------------------------------------- #
def _derive_model_name(model_path: Path) -> str:
    """委托给 :func:`paper_mark.config.model_name_from_path`（那里不依赖 torch，可独立测试）。"""
    return model_name_from_path(model_path)


def load_model(
    model_path: Path | str = MODEL_DIR,
    device: str = "auto",
    dtype: str = "auto",
    attn_implementation: str = "sdpa",
    trust_remote_code: bool = False,
) -> ModelHandle:
    """从本地目录加载 Qwen3-VL 模型与处理器。"""
    model_path = Path(model_path)
    status = model_dir_status(model_path)
    if not status["exists"]:
        raise ModelLoadError(
            f"本地模型目录不存在: {model_path}\n"
            f"请先运行: python common/download_model.py"
        )
    if not status["ready"]:
        raise ModelLoadError(
            "本地模型文件不完整，无法加载。\n"
            f"  目录: {model_path}\n"
            f"  缺失: {status['missing_files'] or '权重分片'}\n"
            f"  已下载: {status.get('total_human', '0B')}\n"
            f"请重新运行: python common/download_model.py （支持断点续传）"
        )

    torch_device = resolve_device(device)
    torch_dtype = resolve_dtype(dtype, torch_device)

    started = time.perf_counter()
    try:
        processor = AutoProcessor.from_pretrained(
            str(model_path), trust_remote_code=trust_remote_code, local_files_only=True
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_path),
            dtype=torch_dtype,
            attn_implementation=attn_implementation,
            local_files_only=True,
            low_cpu_mem_usage=True,
            trust_remote_code=trust_remote_code,
        )
        model.to(torch_device)
        model.eval()
        # 清理模型自带的采样默认值：
        # 1) 原样保留会触发 "generation flags are not valid" 警告；
        # 2) generate() 会把「等于全局默认值」的字段回填成模型默认值，
        #    导致我们显式设置的 do_sample=False 被悄悄改回 True（破坏可复现性）。
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.do_sample = False
            gen_cfg.temperature = None
            gen_cfg.top_p = None
            gen_cfg.top_k = None
    except torch.cuda.OutOfMemoryError as exc:
        _empty_cache()
        raise ModelLoadError(
            "显存不足（CUDA OOM），模型加载失败。\n"
            "建议依次尝试：\n"
            "  1. 关闭其他占用显存的进程（浏览器 GPU 加速、其他推理服务）；\n"
            "  2. 降低推理时的视觉 token 预算：--max-pixels 1600*28*28；\n"
            "  3. 降低输出长度：--max-new-tokens 1024；\n"
            "  4. 仍不足时，考虑 8bit 量化（本阶段不默认启用）。\n"
            f"原始错误: {exc}"
        ) from exc
    except (OSError, ValueError, RuntimeError) as exc:
        raise ModelLoadError(f"模型加载失败: {exc}") from exc

    load_time = time.perf_counter() - started
    extra = {"processor_class": type(processor).__name__}
    return ModelHandle(
        model=model,
        processor=processor,
        device=torch_device,
        dtype=torch_dtype,
        model_path=model_path,
        model_name=_derive_model_name(model_path),
        load_time_seconds=load_time,
        extra=extra,
    )


def _empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def gpu_memory_snapshot(device: torch.device | None = None) -> dict:
    """当前显存占用（含系统级总量），用于日志与 JSON 元数据。"""
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    index = device.index if device is not None and device.index is not None else 0
    props = torch.cuda.get_device_properties(index)
    return {
        "cuda_available": True,
        "gpu_name": props.name,
        "total_mb": round(props.total_memory / 1024**2, 1),
        "allocated_mb": round(torch.cuda.memory_allocated(index) / 1024**2, 1),
        "reserved_mb": round(torch.cuda.memory_reserved(index) / 1024**2, 1),
    }
