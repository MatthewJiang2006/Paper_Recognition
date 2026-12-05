"""生成公式参考的复核图：左半是放大裁图，右半是原块 + 红框，便于目视核对。

复核要同时回答两个问题：**字读对了吗**（看放大裁图）和 **框切对了吗**（看整块红框）。
把两件事放进同一行，一次看图就能判断，不用在两张图之间来回找位置。

用法::

    python scripts/review_formula_refs.py                    # 25 条诊断参考
    python scripts/review_formula_refs.py --src freeze.json  # 其他规格文件
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="references/formula_diagnostic_crops.json")
    ap.add_argument("--out", default="outputs/review_formula/sheets")
    ap.add_argument("--per-sheet", type=int, default=4)
    ap.add_argument("--zoom", type=float, default=4.0)
    ap.add_argument("--height", type=int, default=1500)
    args = ap.parse_args()

    from PIL import Image, ImageDraw, ImageFont

    items = json.loads((ROOT / args.src).read_text(encoding="utf-8"))
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)

    rows = []
    for idx, it in enumerate(items, 1):
        crop = Image.open(ROOT / it["image"]).convert("L")
        block = Image.open(ROOT / it["source"]).convert("L")
        x0, y0, x1, y1 = it["box"]
        # 红框需要彩色：转 RGB 再画
        blk = block.convert("RGB")
        ImageDraw.Draw(blk).rectangle([x0, y0, x1 - 1, y1 - 1], outline=(220, 0, 0), width=3)
        zoom = crop.resize(
            (max(1, round(crop.width * args.zoom)), max(1, round(crop.height * args.zoom))),
            Image.Resampling.LANCZOS,
        )
        rows.append((idx, it, zoom, blk))

    for start in range(0, len(rows), args.per_sheet):
        chunk = rows[start : start + args.per_sheet]
        W = args.height
        strips = []
        draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        strips = []
        for idx, it, zoom, blk in chunk:
            avail = W - 20
            # 左：裁图等比放大；右：整块等比缩放
            zimg = zoom if zoom.width <= avail else zoom.resize((avail, round(zoom.height * avail / zoom.width)))
            bimg = blk if blk.width <= 700 else blk.resize((700, round(blk.height * 700 / blk.width)))
            row_h = max(zimg.height, bimg.height) + 46
            sheet = Image.new("RGB", (W, row_h), "white")
            sd = ImageDraw.Draw(sheet)
            sd.text((8, 2), f"#{idx:02d} {it['key']}   crop {zoom.width}x{zoom.height}", fill=(0, 0, 0), font=font)
            sd.text((8, 32), f"zoom x{args.zoom:g}   gold: {it['gold'][:96]}", fill=(90, 90, 90), font=small)
            sd.line([(8, 54), (W - 8, 54)], fill=(200, 200, 200), width=1)
            sheet.paste(zimg, (8, 58))
            sheet.paste(bimg, (W - bimg.width - 8, 58))
            sd.text((W - bimg.width - 8, 40), f"block {it['source'].split('/')[-1]}", fill=(90, 90, 90), font=small)
            strips.append(sheet)
        canvas = Image.new("RGB", (W, sum(s.height + 10 for s in strips)), "white")
        y = 0
        for s in strips:
            canvas.paste(s, (0, y))
            y += s.height + 10
        path = out / f"review_{start // args.per_sheet + 1:02d}.png"
        canvas.save(path)
        print(path.relative_to(ROOT), canvas.size)


if __name__ == "__main__":
    main()
