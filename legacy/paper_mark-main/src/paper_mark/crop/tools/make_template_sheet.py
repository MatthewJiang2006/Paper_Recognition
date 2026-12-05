"""生成模板核对图：把每道题的切块范围按列排开，便于逐块确认。

用法::

    python3 src/paper_mark/crop/tools/make_template_sheet.py --subject Math --page 1
    python3 src/paper_mark/crop/tools/make_template_sheet.py --all

输出两张图：

1. ``overview_<科目>_p<页>.png`` —— 整页缩略 + 彩色编号框
2. ``blocks_<科目>_p<页>.png``  —— 每块按框裁出来、编号贴在旁边

为什么要两张：整页图看「边界有没有压到别的题」，块图看「这一块内容是否完整」。
只看出图容易漏，只看块图容易看不出邻接关系。
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
COLORS = [
    (214, 48, 49), (46, 125, 50), (25, 103, 210), (230, 140, 0), (142, 36, 170),
    (0, 131, 143), (198, 40, 40), (56, 142, 60), (2, 119, 189), (245, 124, 0),
    (106, 27, 154), (0, 105, 92), (183, 28, 28), (27, 94, 32), (13, 71, 161),
]
CN = {"Math": "数学", "Chinese": "语文", "Physics": "物理",
      "Chemistry": "化学", "English": "英语"}


def font(size: int):
    return ImageFont.truetype(FONT_PATH, size)


def page_image(subject: str, page: str, student: str, mask: Path):
    d = mask / subject / f"{subject}_masked" / student
    fs = sorted(d.glob(f"*第{page}页.jpg"))
    if not fs:
        return None
    return cv2.imread(str(fs[0]), cv2.IMREAD_GRAYSCALE)


def box_of(q: dict, columns: list[list[int]]) -> tuple[int, int, int, int]:
    if q.get("x0") is not None and q.get("x1") is not None:
        return q["x0"], q["y0"], q["x1"], q["y1"]
    x0, x1 = columns[q["col"] - 1]
    return x0, q["y0"], x1, q["y1"]


def make_overview(gray, blocks, title: str, out: Path, thumb_w: int = 1100):
    h, w = gray.shape
    th = int(h * thumb_w / w)
    im = Image.fromarray(gray).convert("RGB").resize((thumb_w, th), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    sx, sy = thumb_w / w, th / h
    for i, b in enumerate(blocks, 1):
        x0, y0, x1, y1 = b["x0"], b["y0"], b["x1"], b["y1"]
        c = COLORS[(i - 1) % len(COLORS)]
        dr.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=c, width=2)
        lab = b["q"]
        fnt = font(18)
        tw = dr.textlength(lab, font=fnt) + 8
        ty = max(0, y0 * sy - 22)
        dr.rectangle([x0 * sx, ty, x0 * sx + tw, ty + 22], fill=c)
        dr.text((x0 * sx + 4, ty + 1), lab, font=fnt, fill="white")
    dr.text((8, 4), title, font=font(22), fill=(0, 0, 0))
    im.save(out)


def make_block_sheet(gray, blocks, title: str, out: Path, col_w: int = 620):
    cells = []
    for i, b in enumerate(blocks, 1):
        sub = gray[b["y0"]:b["y1"], b["x0"]:b["x1"]]
        if sub.size == 0:
            continue
        h, w = sub.shape
        nh = max(1, int(h * col_w / w))
        im = Image.fromarray(sub).convert("RGB").resize((col_w, nh), Image.LANCZOS)
        cells.append((im, f"{i}. {b['q']}   {w}x{h}", i))

    padx, gap, caph = 20, 16, 28
    cellw = col_w + padx * 2
    rows = [cells[k:k + 2] for k in range(0, len(cells), 2)]
    heights = [max(im.height for im, _, _ in r) + caph + gap for r in rows]
    canvas = Image.new("RGB", (cellw * 2, 40 + sum(heights) + 20), "white")
    dr = ImageDraw.Draw(canvas)
    dr.text((padx, 8), title, font=font(24), fill=(20, 20, 20))
    y = 40
    for r, rh in zip(rows, heights):
        for c, (im, cap, idx) in enumerate(r):
            x = c * cellw + padx
            color = COLORS[(idx - 1) % len(COLORS)]
            dr.rectangle([x - 3, y - 3, x + col_w + 3, y + caph + im.height + 3],
                         outline=color, width=2)
            dr.text((x + 3, y + 3), cap, font=font(18), fill=color)
            canvas.paste(im, (x, y + caph))
        y += rh
    canvas.save(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成模板核对图")
    ap.add_argument("--subject", default=None)
    ap.add_argument("--page", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--student", default="1")
    ap.add_argument("--map", dest="map_path", type=Path,
                    default=ROOT / "configs" / "question_map.json")
    ap.add_argument("--mask-root", type=Path, default=ROOT.parent / "Mask_Data")
    ap.add_argument("--outdir", type=Path, default=ROOT / "outputs" / "template_sheets")
    args = ap.parse_args(argv)

    data = json.loads(args.map_path.read_text(encoding="utf-8"))
    subs = list(CN) if args.all else ([args.subject] if args.subject else [])
    if not subs:
        ap.error("给 --subject 或 --all")

    args.outdir.mkdir(parents=True, exist_ok=True)
    for s in subs:
        pages = data[s].get("pages", {})
        for pg, info in pages.items():
            if args.page and pg != args.page:
                continue
            gray = page_image(s, pg, args.student, args.mask_root)
            if gray is None:
                print(f"跳过 {s} p{pg}：缺图")
                continue
            blocks = []
            for q in info["questions"]:
                x0, y0, x1, y1 = box_of(q, info["columns"])
                blocks.append({"q": q["q"], "x0": x0, "y0": y0, "x1": x1, "y1": y1})
            title = f"{CN[s]} {s} 第{pg}页  {len(blocks)} 块"
            make_overview(gray, blocks, title,
                          args.outdir / f"overview_{s}_p{pg}.png")
            make_block_sheet(gray, blocks, title,
                             args.outdir / f"blocks_{s}_p{pg}.png")
            print(f"{CN[s]} p{pg}: {len(blocks)} 块 → overview_/blocks_")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
