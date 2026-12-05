"""全局配置：项目路径、模型标识、推理默认参数。

只放**跨模块共享、且长期稳定**的东西。模块自己的参数放各自目录里。

设计原则
--------
1. 所有路径用 pathlib，且全部相对于项目根目录，便于整体搬迁。
2. Hugging Face 缓存默认放在项目内 ``.cache/huggingface``，不占用系统盘。
3. 交互式环境变量（.env）优先于这里写死的默认值，方便临时切换镜像或设备。

历史
----
2026-11-19 清空重做时大幅精简：原来 240 行、40+ 常量，其中大半属于已删除的
``preprocessing`` / ``transcription`` 流水线（切页、band、复读重试等）。
现在只剩 :mod:`paper_mark.vlm` 需要的部分。要加模块专属参数，请放进该模块
自己的文件，不要往这里堆——这是上次 ``transcription`` 从 config 取 20 个名字、
其中 12 个属于别的模块的根因。
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# 项目根目录：src/paper_mark/config.py -> paper_mark -> src -> PAPER_MARK
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    """加载项目根目录 .env（若安装了 python-dotenv 且文件存在）。"""
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # 未安装依赖时静默跳过，不影响主流程
        return
    load_dotenv(env_file, override=False)


_load_dotenv()


# --------------------------------------------------------------------------- #
# 目录
# --------------------------------------------------------------------------- #
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"

CACHE_DIR: Path = PROJECT_ROOT / ".cache"
HF_HOME_DIR: Path = Path(os.getenv("HF_HOME") or (CACHE_DIR / "huggingface"))

# 必须在导入 transformers / huggingface_hub 之前设置生效
os.environ.setdefault("HF_HOME", str(HF_HOME_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HOME_DIR / "hub"))

# 默认使用国内镜像；如需官方源，在 .env 里设 HF_ENDPOINT=https://huggingface.co
HF_ENDPOINT: str = os.getenv("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
MODEL_ID: str = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_SHORT_NAME: str = "Qwen3-VL-4B-Instruct"
MODEL_DIR: Path = Path(
    os.getenv("PAPER_MARK_MODEL_DIR") or (MODELS_DIR / MODEL_SHORT_NAME)
)

# 模型完整性校验所需的文件
REQUIRED_MODEL_FILES: tuple[str, ...] = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "generation_config.json",
)

# 文件名最大长度，避免超长文件名
MAX_STEM_LENGTH: int = 120

# --------------------------------------------------------------------------- #
# 推理默认参数
# --------------------------------------------------------------------------- #
# 视觉 token 预算：Qwen 系列按 28x28 像素一个 token 计算。
# 1024*28*28 ≈ 0.8M 像素（约 1024x768），对试卷整页偏小；
# 这里默认给到约 2.5M 像素，兼顾公式细节与 16GB 显存。
DEFAULT_MIN_PIXELS: int = 256 * 28 * 28          # 约 200k 像素
DEFAULT_MAX_PIXELS: int = 3200 * 28 * 28         # 约 2.5M 像素
DEFAULT_MAX_NEW_TOKENS: int = 1536

# 贪心解码在密集手写长公式上容易陷入复读循环，给一个很轻的重复惩罚。
# 1.0 表示关闭；1.05 对数学表达式几乎无副作用，但能明显抑制 `\frac` 整段复读。
DEFAULT_REPETITION_PENALTY: float = 1.05


def model_name_from_path(model_path: Path | str) -> str:
    """从模型目录名推断模型标识，避免 8B 被记成 4B。

    此前 ``ModelHandle.model_name`` 恒等于 :data:`MODEL_SHORT_NAME`（写死 4B），
    与实际加载的目录无关。只有 4B 时没影响，但换成 8B 推理时，
    **每一份 JSON 记录和 ``/health`` 都会把模型标成 4B**，基准数据直接作废。

    放在 config 而不是 ``vlm.model_loader`` 里，是为了让这个纯路径逻辑不依赖 torch，
    可以在任何环境下测试。
    """
    name = Path(model_path).resolve().name
    if not name or name in {".", "/"} or len(name) > MAX_STEM_LENGTH:
        return MODEL_SHORT_NAME
    return name
