#!/usr/bin/env python3
"""把模板切出的每一块按原尺寸导出成独立文件。

用法::

    # 一个学生的五科，全部块
    python3 scripts/export_blocks.py --student 1

    # 只导某一科某一页
    python3 scripts/export_blocks.py --subject Chemistry --student 1 --page 2

    # 导出并生成清单 JSON（题号 → 文件路径 + 尺寸 + 坐标）
    python3 scripts/export_blocks.py --student 1 --manifest

为什么需要这个脚本
------------------
``template.crop_blocks`` 只在**内存里返回** ``{题号: ndarray}``，不写磁盘。
要把它用起来，调用方得自己落盘——转录链路不需要落盘（直接喂模型），
所以一直没有这个环节。但人工核对、给标注同学看、发给别人确认时，
"这道题切出来长什么样"得有实物。

与已有出图工具的分工：

============================  ==========================================
``make_paper_sheet.py``       整卷图，看「哪个范围对应哪道题」
``make_template_sheet.py``    单页框 + 块拼图，看「边界有没有压到邻题」
**本脚本**                    每块单独一个文件，原尺寸，看「这题切得对不对」
============================  ==========================================

输出结构::

    outputs/blocks/<科目>/<学生>/
    ├── Math_1_p1_01_1-8.png
    ├── Math_1_p1_02_9-11.png
    ...
    └── manifest.json          （--manifest 时生成）

文件名格式 ``<科目>_<学生>_p<页>_<序号>_<题号>.png``，题号里的 ``/`` 和空格
会被替换掉。按文件名排序即为模板里的阅读顺序。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paper_mark.crop import crop_blocks, iter_pages, load_template  # noqa: E402

DEFAULT_MAP = ROOT / "configs" / "question_map.json"
DEFAULT_MASK = ROOT.parent / "Mask_Data"
DEFAULT_OUT = ROOT / "outputs" / "blocks"

CN = {"Math": "数学", "Chinese": "语文", "Physics": "物理",
      "Chemistry": "化学", "English": "英语"}


def safe_name(s: str) -> str:
    """题号转文件名安全片段。``22-part2`` 保留连字符，斜杠和空格换掉。"""
    return re.sub(r"[^\w\-.]+", "-", s).strip("-") or "unnamed"


def find_scan(base: Path, subject: str, page: str) -> Path | None:
    hits = sorted(base.glob(f"*第{page}页.jpg"))
    return hits[0] if hits else None


def export_one(
    subject: str,
    student: str,
    pages: list[str],
    *,
    mask_root: Path,
    qmap: Path,
    outdir: Path,
    padding: int,
    write_manifest: bool,
) -> dict:
    """导出一个学生某科目的所有块，返回清单。"""
    base = mask_root / subject / f"{subject}_masked" / student
    if not base.is_dir():
        print(f"  跳过：没有 {base}")
        return {}

    records: list[dict] = []
    for page in pages:
        scan = find_scan(base, subject, page)
        if scan is None:
            continue
        try:
            tpl = load_template(qmap, subject, page)
        except (KeyError, ValueError):
            continue

        gray = cv2.imread(str(scan), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"  读不出图：{scan}")
            continue

        blocks = crop_blocks(gray, tpl, padding=padding)
        dest_dir = outdir / subject / student
        dest_dir.mkdir(parents=True, exist_ok=True)

        for idx, b in enumerate(tpl.blocks, 1):
            arr = blocks.get(b.q)
            if arr is None or arr.size <= 1:
                continue
            name = f"{subject}_{student}_p{page}_{idx:02d}_{safe_name(b.q)}.png"
            path = dest_dir / name
            cv2.imwrite(str(path), arr)
            records.append({
                "subject": subject,
                "student": student,
                "page": page,
                "index": idx,
                "q": b.q,
                "type": b.type,
                "continues": b.continues,
                "file": str(path.relative_to(ROOT)),
                "size_px": [int(arr.shape[1]), int(arr.shape[0])],
                "box": [b.x0, b.y0, b.x1, b.y1],
            })

    if write_manifest and records:
        mpath = outdir / subject / student / "manifest.json"
        mpath.write_text(
            json.dumps({"count": len(records), "blocks": records},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"  清单 → {mpath.relative_to(ROOT)}")

    return {"subject": subject, "student": student, "count": len(records)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="把模板切出的每块按原尺寸导出成独立 PNG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--subject", help="科目；不给则跑五科")
    ap.add_argument("--student", default="1", help="学生编号，默认 1")
    ap.add_argument("--page", default="all", help="页码；all = 该科全部页")
    ap.add_argument("--mask-root", default=str(DEFAULT_MASK))
    ap.add_argument("--map", default=str(DEFAULT_MAP), help="坐标表路径")
    ap.add_argument("-o", "--outdir", default=str(DEFAULT_OUT))
    ap.add_argument("--padding", type=int, default=0,
                    help="每块外扩像素，默认 0（模板坐标是内容范围）")
    ap.add_argument("--manifest", action="store_true",
                    help="同时生成 manifest.json（题号→文件+尺寸+坐标）")
    args = ap.parse_args(argv)

    qmap = Path(args.map)
    if not qmap.is_file():
        print(f"坐标表不存在：{qmap}", file=sys.stderr)
        return 1

    mask_root = Path(args.mask_root)
    outdir = Path(args.outdir)

    subjects = [args.subject] if args.subject else list(CN)

    total = 0
    summary: list[dict] = []
    for subject in subjects:
        pages = ([pg for s, pg in iter_pages(qmap) if s == subject]
                 if args.page == "all" else [args.page])
        if not pages:
            continue
        print(f"{subject}（{CN.get(subject, subject)}）学生 {args.student}  "
              f"{len(pages)} 页")
        r = export_one(
            subject, args.student, pages,
            mask_root=mask_root, qmap=qmap, outdir=outdir,
            padding=args.padding, write_manifest=args.manifest,
        )
        if r:
            summary.append(r)
            total += r["count"]

    if not summary:
        print("\n没有导出任何块。检查 --mask-root 与 --student 是否正确。",
              file=sys.stderr)
        return 1

    print(f"\n合计 {total} 块")
    print(f"输出目录 {outdir.relative_to(ROOT) if outdir.is_relative_to(ROOT) else outdir}")
    print("\n按科目看：")
    for r in summary:
        print(f"  {r['subject']:10s} {r['count']:2d} 块")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
