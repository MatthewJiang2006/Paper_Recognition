#!/usr/bin/env python
"""生成「匿名小块」数据集：印刷底版 → 对齐 → 剥掉印刷 → 切成看不出题号的块。

用法：
    PYTHONPATH=src .venv/bin/python scripts/build_anon_blocks.py \
        --template-students 1-60 --students 1-3 --out outputs/anon

产物：
    <out>/templates/p{page}c{col}.png      印刷底版（可复用，别重复生成）
    <out>/blocks/<学号>_p{page}c{col}_b{nn}.jpg
    <out>/manifest.json                    每块的学号、页码、栏号、原图坐标、行数、墨量
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from paper_mark.preprocessing.anonymize import Anonymizer, load_gray

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "student_answer" / "Math_masked"
PAGES = {1: "数学原卷扫描_第1页.jpg", 2: "数学原卷扫描_第2页.jpg"}


def parse_ids(spec: str) -> list[str]:
    """``1-60`` / ``1,3,5`` / 混合 → 学号字符串列表。"""
    out: list[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(str(i) for i in range(int(a), int(b) + 1))
        else:
            out.append(str(int(part)))
    return [i for i in out if (SRC / i).is_dir()]


def build_templates(ids: list[str], out_dir: Path) -> Anonymizer:
    pages = []
    for sid in ids:
        for page, name in PAGES.items():
            path = SRC / sid / name
            if path.is_file():
                pages.append((page, load_gray(path)))
    print(f"用 {len(pages) // 2} 名学生（{len(pages)} 张整页）合成印刷底版…")
    anon = Anonymizer.build_from_pages(pages)
    anon.save(out_dir / "templates")
    return anon


def main() -> int:
    ap = argparse.ArgumentParser(description="把答题卡切成看不出题号的匿名小块")
    ap.add_argument("--template-students", default="1-60", help="用哪些学号的图建印刷底版")
    ap.add_argument("--students", default="1-3", help="给哪些学号切块")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "anon")
    ap.add_argument("--lines", type=int, default=3, help="每块最多几行")
    ap.add_argument("--max-height", type=int, default=320, help="每块最大高度（像素）")
    ap.add_argument("--pad", type=int, default=12, help="裁图外扩像素")
    ap.add_argument("--keep-printed", action="store_true", help="不涂白印刷像素（仅用于对比）")
    ap.add_argument("--no-templates", action="store_true", help="复用已有的底版，不重建")
    ap.add_argument(
        "--skip-cols", default="1:1",
        help="跳过哪些栏，写成 页:栏，逗号分隔。默认跳过 1:1——第 1 页第 1 栏是涂卡区"
             "（选择题涂点 + 三个填空），印刷表格/题头密集且纸张翘曲导致印刷字剥离不干净，"
             "留着会把「背题面」重新引进来；代价是 12~14 题填空暂时不进训练集。",
    )
    args = ap.parse_args()
    args.out = args.out.expanduser().resolve()
    skip = set()
    for part in args.skip_cols.split(","):
        part = part.strip()
        if not part:
            continue
        pg, col = part.split(":")
        skip.add((int(pg), int(col)))
    args.out.mkdir(parents=True, exist_ok=True)
    tmpl_dir = args.out / "templates"
    if args.no_templates and tmpl_dir.is_dir():
        anon = Anonymizer.load(tmpl_dir)
        print(f"复用底版：{len(anon.templates)} 栏")
    else:
        anon = build_templates(parse_ids(args.template_students), args.out)

    blocks_dir = args.out / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for sid in parse_ids(args.students):
        for page, name in PAGES.items():
            path = SRC / sid / name
            if not path.is_file():
                continue
            gray = load_gray(path)
            for col in (1, 2, 3):
                if (page, col) in skip:
                    continue
                try:
                    blocks = anon.cut(
                        gray, page, col,
                        lines_per_block=args.lines,
                        max_height=args.max_height,
                        pad=args.pad,
                        strip=not args.keep_printed,
                    )
                except KeyError as exc:
                    print(f"  [跳过] {sid} p{page}c{col}: {exc}")
                    continue
                for i, blk in enumerate(blocks, start=1):
                    bid = f"s{sid}_p{page}c{col}_b{i:02d}"
                    f = blocks_dir / f"{bid}.jpg"
                    blk.image.save(f, quality=95, subsampling=0)
                    manifest.append(
                        {
                            "id": bid,
                            "student": sid,
                            "page": page,
                            "col": col,
                            "block": i,
                            "box": list(blk.box),
                            "size": list(blk.image.size),
                            "lines": blk.line_count,
                            "ink": blk.ink,
                            "shift": [round(blk.shift[0], 2), round(blk.shift[1], 2)],
                            "image": str(f.relative_to(ROOT)),
                        }
                    )
        n = sum(1 for m in manifest if m["student"] == sid)
        print(f"  学生 {sid}: {n} 块")

    out_json = args.out / "manifest.json"
    out_json.write_text(json.dumps({"count": len(manifest), "items": manifest}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"共 {len(manifest)} 块 → {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
