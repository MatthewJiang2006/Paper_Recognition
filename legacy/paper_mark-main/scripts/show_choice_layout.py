"""在真实卷上画出涂卡版面按下的每个格子，标题号与选项。

用途：坐标是人工量的，画出来看一眼就能确认有没有错行错列。
输出 ``outputs/choice_layout/Math_p1_cells.png``。

用法::

    python3 scripts/show_choice_layout.py [--subject Math] [--student 1]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2                                       # noqa: E402
import numpy as np                               # noqa: E402

from paper_mark.choice import load_layout           # noqa: E402
from paper_mark.crop import crop_blocks, load_template   # noqa: E402

SUBJECT_CN = {"Math": "数学", "Chinese": "语文", "Physics": "物理",
              "Chemistry": "化学", "English": "英语"}

# cv2.putText 只认 ASCII，中文会变成问号。标题走 PIL，格子标注仍是 ASCII 用 cv2。
FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
)


def _draw_title(width: int, text: str) -> np.ndarray:
    """画一条带中文的标题栏，返回 BGR 数组。"""
    from PIL import Image, ImageDraw, ImageFont

    h = 34
    bar = Image.new("RGB", (width, h), (250, 250, 250))
    font = None
    for f in FONT_CANDIDATES:
        if Path(f).is_file():
            font = ImageFont.truetype(f, 19)
            break
    if font is None:                     # 没有中文字体时退回 cv2，宁可缺字不崩
        arr = np.array(bar)[:, :, ::-1].copy()
        cv2.putText(arr, text.encode("ascii", "replace").decode(),
                    (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        return arr
    ImageDraw.Draw(bar).text((8, 7), text, font=font, fill=(30, 30, 30))
    return np.array(bar)[:, :, ::-1].copy()      # RGB -> BGR


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="Math")
    ap.add_argument("--student", default="1")
    ap.add_argument("--map", default=str(ROOT / "configs" / "question_map.json"))
    ap.add_argument("--layout", default=str(ROOT / "configs" / "choice_layout.json"))
    ap.add_argument("--mask-root", default=str(ROOT.parent / "Mask_Data"))
    ap.add_argument("--outdir", default=str(ROOT / "outputs" / "choice_layout"))
    ap.add_argument("--scale", type=float, default=2.0)
    args = ap.parse_args()

    subj = args.subject
    base = Path(args.mask_root) / subj / f"{subj}_masked" / args.student
    scans = sorted(base.glob("*第1页.jpg"))
    if not scans:
        print(f"找不到第 1 页：{base}", file=sys.stderr)
        return 1

    gray = cv2.imread(str(scans[0]), cv2.IMREAD_GRAYSCALE)
    tpl = load_template(args.map, subj, "1")
    blocks = crop_blocks(gray, tpl)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for b in tpl.blocks:
        if b.type != "choice":
            continue
        lay = load_layout(args.layout, subj, b.q)
        img = blocks[b.q]
        c = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        c = cv2.resize(c, None, fx=args.scale, fy=args.scale,
                       interpolation=cv2.INTER_CUBIC)
        s = args.scale

        for it in lay.items:
            for opt in range(it.n):
                x = it.x + opt * lay.pitch
                p0 = (int(x * s), int(it.y * s))
                p1 = (int((x + lay.cell[0]) * s), int((it.y + lay.cell[1]) * s))
                cv2.rectangle(c, p0, p1, (0, 0, 230), 1)
            # 题号标在第一格左上方
            cv2.putText(c, str(it.q), (int(it.x * s), int(it.y * s) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 60, 0), 1,
                        cv2.LINE_AA)

        bar = _draw_title(
            c.shape[1],
            f"{SUBJECT_CN.get(subj, subj)} {b.q}    "
            f"cell={lay.cell[0]}x{lay.cell[1]}  pitch={lay.pitch}  "
            f"块 {img.shape[1]}x{img.shape[0]}",
        )
        p = outdir / f"{subj}_p1_{b.q.replace('-', '_')}_cells.png"
        cv2.imwrite(str(p), np.vstack([bar, c]))
        print(p.relative_to(ROOT), c.shape[1], "x", c.shape[0])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
