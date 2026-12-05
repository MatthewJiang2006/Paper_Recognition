"""把 LoRA 适配器挂到已加载的基座模型上。

微调只训练语言层的低秩旁路（视觉塔冻结），所以推理时要先加载**原始基座**，
再把适配器贴回去。这样基座权重始终是官方原始文件，适配器是独立的小目录，
可以随时摘掉——不会出现「忘了这个模型被改过」的情况。
"""

from __future__ import annotations

from pathlib import Path

from .model_loader import ModelHandle


def attach_lora(handle: ModelHandle, adapter_path: Path | str) -> ModelHandle:
    """在 ``handle.model`` 上挂载 LoRA 适配器，原句柄就地更新。

    Args:
        handle: 已加载的基座模型句柄。
        adapter_path: ``train_lora.py`` 产出的目录（含 adapter_config.json）。

    Returns:
        同一个 handle（便于链式调用），``extra["adapter"]`` 记录来源路径。
    """
    path = Path(adapter_path)
    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"适配器目录不完整（缺少 adapter_config.json）: {path}")

    from peft import PeftModel

    model = PeftModel.from_pretrained(handle.model, str(path))
    model.eval()
    handle.model = model
    handle.extra["adapter"] = str(path)
    return handle


__all__ = ["attach_lora"]
