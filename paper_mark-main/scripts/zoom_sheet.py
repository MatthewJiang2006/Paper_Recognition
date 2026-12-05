"""把若干裁图放大后竖排成一张图，用于逐字比对（复核/标注都用它）。

用法::

    python scripts/zoom_sheet.py --keys extra01_s40_p1c3_b03,extra02_s40_p1c3_b03 --zoom 5
    python scripts/zoom_sheet.py --ids 100,101 --spec freeze.json --out a.png   # 按序号
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="references/formula_diagnostic_crops.json")
    ap.add_argument("--keys", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--zoom", type=float, default=5.0)
    ap.add_argument("--resample", choices=["nearest", "lanczos"], default="nearest")
    ap.add_argument("--out", default="outputs/review_formula/zoom.png")
    ap.add_argument("--max-width", type=int, default=1400)
    ap.add_argument("--show-gold", action="store_true", help="在标题里带上 gold，便于核对图文是否对应")
    args = ap.parse_args()

    from PIL import Image, ImageDraw, ImageFont

    items = json.loads((ROOT / args.spec).read_text(encoding="utf-8"))
    if isinstance(items, dict):
        items = items.get("items", [])
    for it in items:
        it.setdefault("key", it.get("id", ""))
    want = {k for k in args.keys.split(",") if k}
    idx = {int(i) for i in args.ids.split(",") if i}
    picked = [it for n, it in enumerate(items, 1) if (not want and not idx) or it["key"] in want or n in idx]
    if not picked:
        raise SystemExit("没有匹配到条目")

    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    rs = Image.Resampling.NEAREST if args.resample == "nearest" else Image.Resampling.LANCZOS
    rows = []
    for n, it in enumerate(items, 1):
        if it not in picked:
            continue
        im = Image.open(ROOT / it["image"]).convert("RGB")
        scale = min(args.zoom, args.max_width / im.width)
        im = im.resize((round(im.width * scale), round(im.height * scale)), rs)
        head = f"#{n:02d} {it['key']}  {im.width}x{im.height}"
        gold = it.get("gold", "") if args.show_gold else ""
        c = Image.new("RGB", (im.width + 8, im.height + 52), "white")
        c.paste(im, (4, 52))
        d = ImageDraw.Draw(c)
        d.text((4, 3), head, fill=(0, 0, 0), font=font)
        if gold:
            d.text((4, 26), gold[:120], fill=(150, 60, 0), font=font)
        rows.append(c)
    W = max(r.width for r in rows)
    out = Image.new("RGB", (W, sum(r.height + 6 for r in rows)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + 6
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)
    print(path.relative_to(ROOT), out.size, len(picked), "条")


if __name__ == "__main__":
    main()
