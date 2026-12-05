#!/usr/bin/env python3
"""出「识别问题定位图」：一行一个学生，图上直接标模型读数。

目的只有一个 —— 让「学生写的字」和「模型读出的字」同屏出现，
这样哪一格对不上、错在哪，肉眼立刻能判。不做统计判据。

用法:
    python3 scripts/diagnose_fill.py --subject Math --only 13 --limit 16
    python3 scripts/diagnose_fill.py --subject English --only 56-65 --limit 8
    python3 scripts/diagnose_fill.py --subject Physics --only 14 --limit 12
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_mark.crop import crop_blocks, load_template  # noqa: E402
from paper_mark.filling import SYSTEM_PROMPT, load_units, read  # noqa: E402

DATA = ROOT.parent / "Mask_Data"
OUT = ROOT / "outputs" / "fill_diag"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
UPSTREAM = "http://127.0.0.1:8080"


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size)


def ask_vlm(img: Image.Image, prompt: str) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode()
    payload = {
        "model": "qwen3-vl",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]},
        ],
        "max_tokens": 400, "temperature": 0.0, "stream": False,
    }
    req = urllib.request.Request(
        UPSTREAM + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def page_of(subject: str, sid: str) -> np.ndarray | None:
    base = DATA / subject / f"{subject}_masked" / sid
    for name in (f"{ZH[subject]}原卷扫描_第1页.jpg", f"{ZH[subject]}原卷扫描_第1页.JPG"):
        p = base / name
        if p.is_file():
            return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None


ZH = {"Math": "数学", "Chinese": "语文", "English": "英语", "Physics": "物理", "Chemistry": "化学"}


def split_blocks(spec: str) -> list[str]:
    """``"13"`` / ``"12,13"`` / ``"56-65"`` → 模板里的块题号列表。"""
    out: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.append(f"{a.strip()}-{b.strip()}")
        else:
            out.append(part)
    return out


def trim(blk: np.ndarray, pad: int = 24) -> np.ndarray:
    """按墨迹裁掉右侧与下方空白，只保留左侧题号区。

    填空块的宽度是整栏，但字通常只占左端一小段。不裁的话每格被拉成
    一条细线，读数标签挤成一团，肉眼分辨不出。
    """
    ink = blk < 160
    cols = np.where(ink.any(axis=0))[0]
    rows = np.where(ink.any(axis=1))[0]
    if cols.size == 0 or rows.size == 0:
        return blk
    x1 = min(blk.shape[1], cols.max() + pad)
    y0 = max(0, rows.min() - pad // 2)
    y1 = min(blk.shape[0], rows.max() + pad // 2)
    return blk[y0:y1, 0:x1]


def sheet(cells, cols: int, zoom: float, title: str, path: Path) -> None:
    """cells: [(sid, ndarray, {空: 读数})]"""
    imgs = []
    for sid, blk, ans in cells:
        c = trim(blk)
        im = cv2.resize(c, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LANCZOS4)
        imgs.append((sid, Image.fromarray(im), ans))
    cw = max(i[1].width for i in imgs)
    ch = max(i[1].height for i in imgs)
    lab = 64
    rows = (len(imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (cw + 18) + 18, rows * (ch + lab + 16) + 74), "white")
    d = ImageDraw.Draw(canvas)
    d.text((18, 16), title, font=font(26), fill=(20, 20, 20))
    for i, (sid, img, ans) in enumerate(imgs):
        rr, cc = divmod(i, cols)
        x = 18 + cc * (cw + 18)
        y = 68 + rr * (ch + lab + 16)
        d.text((x, y), f"s{sid}", font=font(24), fill=(110, 110, 110))
        txt = "   ".join(f"{k}={v}" for k, v in ans.items())
        d.text((x, y + 28), txt[:110], font=font(26), fill=(185, 20, 20))
        canvas.paste(img, (x, y + lab - 4))
        d.rectangle([x, y + lab - 4, x + img.width, y + lab - 4 + img.height],
                    outline=(210, 210, 210))
    canvas.save(path)
    print(f"  → {path.name}  {canvas.width}x{canvas.height}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--only", required=True, help="题号，逗号分隔，可用 56-65 展开")
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--sids", default="", help="指定学号，逗号分隔；优先级高于 --limit")
    ap.add_argument("--page", default="1")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--zoom", type=float, default=2.0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    tpl = load_template(ROOT / "configs" / "question_map.json", args.subject, args.page)
    base = DATA / args.subject / f"{args.subject}_masked"
    if args.sids:
        sids = args.sids.split(",")
    else:
        sids = sorted((d.name for d in base.iterdir() if d.is_dir()),
                      key=lambda s: (len(s), s))[: args.limit]

    got = split_blocks(args.only)
    res: dict[str, dict] = {}
    cells = []
    for i, sid in enumerate(sids, 1):
        g = page_of(args.subject, sid)
        if g is None:
            print(f"  s{sid} 缺页，跳过")
            continue
        blocks = crop_blocks(g, tpl)
        ans: dict[str, str] = {}
        for b in got:
            blk = blocks.get(b)
            if blk is None:
                continue
            qs = load_units(b, args.subject) or [b]
            r = read(blk, qs, ask_vlm)
            ans.update(r.texts)
        res[sid] = ans
        # 拼图用原始块，不放大（read 内部已放大送模型，这里只为看图）
        if len(got) == 1:
            cells.append((sid, blocks[list(got)[0]], ans))
        if i % 4 == 0:
            print(f"  {i}/{len(sids)}", flush=True)

    tag = f"{args.subject}_{args.only.replace(',', '_').replace('-', '-')}".replace(" ", "")
    (OUT / f"{tag}_reads.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if cells:
        sheet(cells, args.cols, args.zoom,
              f"{ZH[args.subject]} 第 {args.only} 题　模型读数（红字）", OUT / f"{tag}_grid.png")
    n = sum(len(v) for v in res.values())
    print(f"完成：{len(res)} 人 / {n} 空 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
