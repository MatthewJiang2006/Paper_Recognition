"""图片读取与必要预处理（第一阶段保持最小改动）。

只做四件事：
1. Pillow 打开图片；
2. 按 EXIF 修正方向；
3. 统一转 RGB；
4. 按配置做等比缩放（只缩长边，尽量保留细小公式符号）。

不做二值化、不做字符切分、不做笔迹修复、不修改原始文件。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

from PIL import Image, ImageOps

from ..config import DEFAULT_MAX_SIDE


@dataclass
class PreparedImage:
    """预处理结果及其尺寸元数据（写入 JSON 便于回溯）。"""

    image: Image.Image
    source_path: Path
    original_size: tuple[int, int]
    processed_size: tuple[int, int]
    scale: float
    resized: bool
    exif_transposed: bool
    rotate_applied: int = 0

    @property
    def meta(self) -> dict:
        return {
            "source_path": str(self.source_path),
            "original_size": list(self.original_size),
            "processed_size": list(self.processed_size),
            "scale": round(self.scale, 4),
            "resized": self.resized,
            "exif_transposed": self.exif_transposed,
            "rotate_clockwise": self.rotate_applied,
        }

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "image"}


def _longest_side(size: tuple[int, int]) -> int:
    return max(size)


def load_image(
    path: Path | str,
    max_side: int = DEFAULT_MAX_SIDE,
    min_side: int = 0,
    resample: int = Image.LANCZOS,
    rotate: int = 0,
) -> PreparedImage:
    """读取图片并做等比缩放。

    Args:
        path: 图片路径（支持中文/空格）。
        max_side: 长边上限，超过则等比缩小；``<=0`` 表示不限制。
        min_side: 长边下限，过小的截图会等比放大；``0`` 表示不放大。
        resample: 重采样算法，默认 LANCZOS（对细线条更友好）。
        rotate: 顺时针旋转角度（0/90/180/270），用于修正 EXIF 缺失的手机横拍照片。
    """
    path = Path(path)
    rotate = int(rotate or 0) % 360
    if rotate not in (0, 90, 180, 270):
        raise ValueError(f"rotate 只支持 0/90/180/270，收到: {rotate}")

    with Image.open(path) as raw:
        raw.load()
        original_size = raw.size
        exif_transposed = False
        try:
            has_orientation = bool(raw.getexif().get(0x0112))
        except Exception:  # 损坏的 EXIF 不影响主流程
            has_orientation = False

        img = raw
        if has_orientation:
            img = ImageOps.exif_transpose(img)
            exif_transposed = img.size != original_size
        if img.mode != "RGB":
            img = img.convert("RGB")
        elif img is raw:
            img = img.copy()

    if rotate:
        # PIL 的 rotate 是逆时针，这里按「顺时针度數」语义取反
        img = img.rotate(-rotate, expand=True)

    target = img
    scale = 1.0
    longest = _longest_side(target.size)
    if max_side and max_side > 0 and longest > max_side:
        scale = max_side / longest
    elif min_side and min_side > 0 and longest < min_side:
        scale = min_side / longest

    if scale != 1.0:
        new_size = (
            max(1, int(round(target.width * scale))),
            max(1, int(round(target.height * scale))),
        )
        target = target.resize(new_size, resample)

    return PreparedImage(
        image=target,
        source_path=path,
        original_size=original_size,
        processed_size=target.size,
        scale=scale,
        resized=scale != 1.0,
        exif_transposed=exif_transposed,
        rotate_applied=rotate,
    )
