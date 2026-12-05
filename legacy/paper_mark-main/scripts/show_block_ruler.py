"""给选择题块画刻度尺，用于人工读格子坐标。

输出：原图放大 N 倍，左侧和顶部各一条带数字的刻度尺。
刻度每 10px 一个小格，每 50px 标数字。

用法::

    python3 scripts/show_block_ruler.py --subject Chemistry --block 1-20 --scale 2.4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2                                       # noqa: E402
import numpy as np                               # noqa: E402

from paper_mark.crop import crop_blocks, load_template      # noqa: E402

SCAN = {"Math": "数学原卷扫描_第1页.jpg", "Chinese": "语文原卷扫描_第1页.jpg",
        "Physics": "物理原卷扫描_第1页.jpg", "Chemistry": "化学原卷扫描_第1页.jpg",
        "English": "英语原卷扫描_第1页.jpg"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--block", required=True)
    ap.add_argument("--student", default="1")
    ap.add_argument("--scale", type=float, default=2.4)
    ap.add_argument("--outdir", default=str(ROOT / "outputs" / "cell_probe"))
    args = ap.parse_args()

    subj = args.subject
    base = ROOT.parent / "Mask_Data" / subj / f"{subj}_masked" / args.student
    gray = cv2.imread(str(base / SCAN[subj]), cv2.IMREAD_GRAYSCALE)
    tpl = load_template(ROOT / "configs" / "question_map.json", subj, "1")
    img = crop_blocks(gray, tpl)[args.block]
    h, w = img.shape

    s = args.scale
    body = cv2.resize(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), None, fx=s, fy=s,
                      interpolation=cv2.INTER_NEAREST)
    LEFT, TOP = 58, 26
    canvas = np.full((TOP + body.shape[0], LEFT + body.shape[1], 3), 255, np.uint8)
    canvas[TOP:, LEFT:] = body

    # 上刻度
    for x in range(0, w + 1, 10):
        px = LEFT + int(x * s)
        if px >= canvas.shape[1]:
            break
        major = x % 50 == 0
        cv2.line(canvas, (px, TOP), (px, TOP - (12 if major else 5)), (0, 0, 0), 1)
        if major:
            cv2.putText(canvas, str(x), (px - 10, TOP - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    # 左刻度
    for y in range(0, h + 1, 10):
        py = TOP + int(y * s)
        if py >= canvas.shape[0]:
            break
        major = y % 50 == 0
        cv2.line(canvas, (LEFT, py), (LEFT - (12 if major else 5), py), (0, 0, 0), 1)
        if major:
            cv2.putText(canvas, str(y), (4, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / f"ruler_{subj}_{args.block.replace('-', '_')}.png"
    cv2.imwrite(str(p), canvas)
    print(f"{p.relative_to(ROOT)}   块 {w}x{h}  放大 {s}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
