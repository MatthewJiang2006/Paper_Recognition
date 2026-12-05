"""transcription 子包：题型分派（模板链接缝）。

只有一件事：:mod:`~paper_mark.transcription.local_pipeline` —— 把「已切好的块」
按题型分派到对应的识别器（涂卡 → :mod:`paper_mark.choice`，其余 → VLM），
产出每块的文本。

涂卡识别本身是一个**独立模块** :mod:`paper_mark.choice`，与
:mod:`paper_mark.crop` 并列，不从这里导出 —— 要直接读涂卡请
``from paper_mark.choice import read_card``。分开放是为了让两个模块可以
各自冻结、各自升级：模板改坐标不影响 omr，omr 调判据也不碰模板。

原来的 ``transcriber`` / ``semantic`` / ``quality`` / ``formatter`` /
``reference`` / ``prompts`` 已于 2026-11-19 清空，等待重做。
"""

from .local_pipeline import (
    BLOCK_PROMPT,
    DEFAULT_CHOICE_LAYOUT,
    BlockResult,
    transcribe_blocks,
)

__all__ = [
    "BLOCK_PROMPT",
    "DEFAULT_CHOICE_LAYOUT",
    "BlockResult",
    "transcribe_blocks",
]
