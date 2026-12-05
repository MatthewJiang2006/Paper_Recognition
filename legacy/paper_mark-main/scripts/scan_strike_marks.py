#!/usr/bin/env python3
"""统计物理 14 各空的「疑似涂改」比例 —— 纯图像判据，不用答案、不用标注。

三个指标，各自对应一种涂改形态：

* ``ink``    墨迹覆盖率。整块涂黑会明显高于正常书写。
* ``cc``     最大连通域占该空面积的比例。涂成一团时连通域会吞掉整片。
* ``diag``   斜向长线条数。划掉一笔通常是一条贯穿字高的斜线（印刷下划线是水平的，
             所以只数 20~75 度的）。

输出每空的分布，先看有没有双峰，再决定阈值。**先别急着定阈值。**

用法:
    python3 scripts/scan_strike_marks.py [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_mark.crop import crop_blocks, load_template  # noqa: E402

DATA = ROOT.parent / "Mask_Data"
OUT = ROOT / ".cache" / "strike_scan"
PAD = 12          # 学生字头常伸到作答区外，统计时外扩
INK = 200         # 灰度 < 200 算墨（已知 128 会丢淡涂）


def read_gray(p: Path) -> np.ndarray | None:
    if not p.is_file():
        return None
    return np.array(Image.open(p).convert("L"))


def diag_lines(bin_img: np.ndarray) -> int:
    """数斜向长线：长度 ≥ 区域高的 70%，角度 20~75 度（排除印刷下划线）。"""
    h = bin_img.shape[0]
    if h < 20:
        return 0
    lines = cv2.HoughLinesP(255 - bin_img, 1, np.pi / 180, threshold=12,
                            minLineLength=int(h * 0.7), maxLineGap=4)
    if lines is None:
        return 0
    n = 0
    for x1, y1, x2, y2 in lines[:, 0]:
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        ang = min(ang, 180 - ang)
        if 20 <= ang <= 75:
            n += 1
    return n


def metrics(crop: np.ndarray) -> dict:
    h, w = crop.shape
    ink = (crop < INK).astype(np.uint8)
    area = h * w
    ink_ratio = float(ink.sum() / area)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    cc_ratio = float(stats[1:, cv2.CC_STAT_AREA].max() / area) if n > 1 else 0.0
    return {
        "ink": round(ink_ratio, 4),
        "cc": round(cc_ratio, 4),
        "diag": diag_lines(ink),
        "w": w, "h": h,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只扫前 N 个学生，0 = 全部")
    args = ap.parse_args()

    tpl = load_template(ROOT / "configs" / "question_map.json", "Physics", "1")
    cfg = json.loads((ROOT / "configs" / "fill_units.json").read_text(encoding="utf-8"))
    boxes = cfg["_boxes_physics_14"]
    units = [k for k in boxes if not k.startswith("_")]

    base = DATA / "Physics" / "Physics_masked"
    sids = sorted((d.name for d in base.iterdir() if d.is_dir()), key=lambda s: (len(s), s))
    if args.limit:
        sids = sids[:args.limit]

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, sid in enumerate(sids, 1):
        g = read_gray(base / sid / "物理原卷扫描_第1页.jpg")
        if g is None:
            continue
        blk = crop_blocks(g, tpl)["14"]
        H, W = blk.shape
        for u in units:
            x0, y0, x1, y1 = boxes[u]
            c = blk[max(0, y0 - PAD):min(H, y1 + PAD),
                    max(0, x0 - PAD):min(W, x1 + PAD)]
            if c.size == 0:
                continue
            m = metrics(c)
            m["sid"], m["unit"] = sid, u
            rows.append(m)
        if i % 50 == 0:
            print(f"  {i}/{len(sids)}")

    (OUT / "scan.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    print(f"\n共 {len(rows)} 个空，{len(sids)} 名学生")
    print(f"{'空':<12}{'ink中位':>9}{'ink P90':>9}{'cc中位':>9}{'cc P90':>8}"
          f"{'有斜线':>8}{'斜线率':>8}")
    for u in units:
        r = [x for x in rows if x["unit"] == u]
        ink = np.array([x["ink"] for x in r])
        cc = np.array([x["cc"] for x in r])
        di = np.array([x["diag"] for x in r])
        print(f"{u:<12}{np.median(ink):>9.3f}{np.percentile(ink, 90):>9.3f}"
              f"{np.median(cc):>9.3f}{np.percentile(cc, 90):>8.3f}"
              f"{(di > 0).sum():>8}{float((di > 0).mean()):>8.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
