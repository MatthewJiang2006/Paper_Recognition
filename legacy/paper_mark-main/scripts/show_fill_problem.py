#!/usr/bin/env python3
"""把物理 14 的存疑空拼成判读图：整块全貌 + 原尺寸特写 + 模型读数 + 标准答案对照。

标准答案只用于区分「学生答错」和「模型读错」，不参与任何调参。
红框是展示用的目视范围，不是识别用坐标。

用法:
    python3 scripts/show_fill_problem.py [学生号]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_mark.crop import crop_blocks, load_template  # noqa: E402

DATA = ROOT.parent / "Mask_Data"
OUT = ROOT / "outputs" / "fill_problem"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

W = 1080
PAD = 32
IMG_W = W - 2 * PAD

# (标签, 裁切 y0 y1 x0 x1, 模型读数, 判读)
CASES = [
    ("14-II-2-a　学生写「最大倍率」，模型只读到「最大」",
     (330, 425, 115, 300),
     "最大",
     "漏读「倍率」两字。四个字分两行写、穿过下划线，中间还压着涂改笔画。"),
    ("14-II-3　学生把数字涂掉了",
     (405, 500, 110, 330),
     "0.5×10^-5（另一次跑出 0.1×10^-5）",
     "「0.」之后全被涂改覆盖，只有 ×10^-5 清楚。两种读法都能从涂改痕迹里找到依据。"),
]

# 标准答案（物理答案 PDF 第 1 页，2026-11-19 人工读取）
ANSWER = [
    ("14-II-1", "直径 d=0.638~0.640 mm"),
    ("14-II-2 ①", "中等倍率"),
    ("14-II-2 ②", "2.5±0.1"),
    ("14-II-3", "B"),
    ("14-II-4", "ρ=1×10^-6 Ω·m"),
    ("14-II-5", "偏大"),
]


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size)


def main() -> int:
    sid = sys.argv[1] if len(sys.argv) > 1 else "1"
    tpl = load_template(ROOT / "configs" / "question_map.json", "Physics", "1")
    p = DATA / "Physics" / "Physics_masked" / sid / "物理原卷扫描_第1页.jpg"
    if not p.is_file():
        print(f"读不到 {p}")
        return 1
    gray = np.array(Image.open(p).convert("L"))
    blk = crop_blocks(gray, tpl)["14"]
    OUT.mkdir(parents=True, exist_ok=True)

    ctx = cv2.cvtColor(blk, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(ctx, (115, 378), (300, 422), (0, 0, 255), 2)
    cv2.rectangle(ctx, (115, 425), (330, 468), (0, 0, 255), 2)
    ctx_img = Image.fromarray(cv2.cvtColor(ctx, cv2.COLOR_BGR2RGB))
    ctx_h = int(ctx_img.height * IMG_W / ctx_img.width)
    ctx_img = ctx_img.resize((IMG_W, ctx_h), Image.LANCZOS)

    shots = []
    for label, (y0, y1, x0, x1), reading, note in CASES:
        crop = blk[y0:y1, x0:x1]
        big = cv2.resize(crop, None, fx=9, fy=9, interpolation=cv2.INTER_LANCZOS4)
        img = Image.fromarray(big)
        h = int(img.height * IMG_W / img.width)
        shots.append((label, img.resize((IMG_W, h), Image.LANCZOS), reading, note))

    H = PAD + 40 + 26 + ctx_h + 44
    for _, img, _, _ in shots:
        H += 28 + 6 + img.height + 10 + 26 + 24 + 16
    H += 30 + len(ANSWER) * 26 + 46 + 34 + PAD

    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    y = PAD
    d.text((PAD, y), f"物理 14：11 个空里 2 个存疑（学生 {sid}）",
           font=font(26), fill=(20, 20, 20))
    y += 40
    d.text((PAD, y), "整块全貌，红框是这两处：", font=font(18), fill=(100, 100, 100))
    y += 26
    canvas.paste(ctx_img, (PAD, y))
    y += ctx_h + 44

    for label, img, reading, note in shots:
        d.text((PAD, y), label, font=font(20), fill=(20, 20, 20))
        y += 28 + 6
        canvas.paste(img, (PAD, y))
        d.rectangle([PAD, y, PAD + img.width - 1, y + img.height - 1], outline=(215, 215, 215))
        y += img.height + 10
        d.text((PAD, y), f"模型读到：{reading}", font=font(19), fill=(176, 40, 40))
        y += 26
        d.text((PAD, y), f"判读：{note}", font=font(17), fill=(70, 70, 70))
        y += 40

    d.line([PAD, y, W - PAD, y], fill=(210, 210, 210), width=1)
    y += 14
    d.text((PAD, y), "标准答案（答案 PDF 第 1 页）", font=font(19), fill=(20, 20, 20))
    y += 30
    for k, v in ANSWER:
        d.text((PAD, y), k, font=font(17), fill=(110, 110, 110))
        d.text((PAD + 130, y), v, font=font(17), fill=(30, 30, 30))
        y += 26
    y += 6
    d.text((PAD, y), "Ⅱ(2)① 的答案是「中等倍率」，学生写的是「最大倍率」——学生答错，不是模型认错字。",
           font=font(17), fill=(70, 70, 70))

    out = OUT / f"s{sid}_physics14_problem.png"
    canvas.save(out)
    print(f"→ {out}  ({canvas.width}x{canvas.height})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
