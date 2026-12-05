"""vlm 子包：模型加载与推理。

**为什么不在这里直接 import**：本地后端（``inference`` / ``model_loader``）第一行就是
``import torch``。而做远程推理时，开发机根本不需要 torch——一旦在包级别 import，
``from paper_mark.vlm.result import InferenceResult`` 都会连带失败。

所以本包只保证 ``result`` 立即可用，其余走 PEP 562 的惰性导入：
用到才加载，没装 torch 也能 import 这个包。
"""

from __future__ import annotations

from .result import InferenceResult

__all__ = [
    "InferenceResult",
    "VLMInference",
    "ModelHandle",
    "ModelLoadError",
    "gpu_memory_snapshot",
    "load_model",
    "model_dir_status",
    "resolve_device",
    "resolve_dtype",
]

# 惰性导出的名字 -> 所在子模块
_LAZY: dict[str, str] = {
    "VLMInference": ".inference",
    "ModelHandle": ".model_loader",
    "ModelLoadError": ".model_loader",
    "gpu_memory_snapshot": ".model_loader",
    "load_model": ".model_loader",
    "model_dir_status": ".model_loader",
    "resolve_device": ".model_loader",
    "resolve_dtype": ".model_loader",
}


def __getattr__(name: str):
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value  # 缓存，后续访问不再走 __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
