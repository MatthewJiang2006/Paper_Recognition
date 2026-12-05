#!/usr/bin/env python
"""唐山卷（横版 A4 三栏）的匿名小块：跨卷测试集。

为什么单独一个脚本
------------------
杭州卷是「三折页摊开」，唐山卷是「横版 A4 单页三栏」，两者的栏位置完全不同。
`anonymize.py` 里的 `PANEL_BOX` 是杭州的坐标，硬套会裁到栏外，所以这里显式传一套版式。

用法：
    # 1) 建底版 + 切 p002（有人工金标的三栏）+ 21~30 页（跨卷评测）
    PYTHONPATH=src .venv/bin/python scripts/build_tangshan_blocks.py

底版只用 1~20 页建，21~30 页做评测，避免「考卷进了底版」。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_mark.preprocessing.anonymize import Anonymizer, load_gray

ROOT = Path(__file__).resolve().parents[1]
PAGES_DIR = ROOT / "outputs/pdf_pages/StudentPaperScanning"

# 横版 A4（3509×2480）三栏：栏间空白实测在 x=0.347 / 0.652
TANGSHAN_PANELS: dict[tuple[int, int], tuple[float, float, float, float]] = {
    (1, 1): (0.020, 0.030, 0.347, 0.970),
    (1, 2): (0.347, 0.030, 0.652, 0.970),
    (1, 3): (0.652, 0.030, 0.985, 0.970),
}


def page_path(n: int) -> Path:
    return PAGES_DIR / f"StudentPaperScanning_p{n:03d}.jpg"


def main() -> int:
    ap = argparse.ArgumentParser(description="唐山卷匿名小块（跨卷测试集）")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/anon_tangshan")
    ap.add_argument("--template-pages", default="1-20")
    ap.add_argument("--cut-pages", default="2,21-30")
    ap.add_argument("--lines", type=int, default=3)
    ap.add_argument("--max-print-overlap", type=float, default=0.02)
    args = ap.parse_args()
    args.out = args.out.expanduser().resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    def expand(spec: str) -> list[int]:
        out: list[int] = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-")
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
        return [n for n in out if page_path(n).is_file()]

    tpl_pages = expand(args.template_pages)
    print(f"用 {len(tpl_pages)} 页建底版（与评测页不相交）…")
    anon = Anonymizer.build_from_pages(
        [(1, load_gray(page_path(n))) for n in tpl_pages], panels=TANGSHAN_PANELS
    )
    anon.save(args.out / "templates")
    for k, t in sorted(anon.templates.items()):
        print(f"  底版 {k}: 印刷占比 {t.printed.mean():.3f}")

    records = []
    for n in expand(args.cut_pages):
        gray = load_gray(page_path(n))
        for col in (1, 2, 3):
            blocks = anon.cut(
                gray, 1, col,
                lines_per_block=args.lines,
                max_printed_overlap=args.max_print_overlap,
            )
            for i, blk in enumerate(blocks, start=1):
                bid = f"ts{n:03d}_c{col}_b{i:02d}"
                f = args.out / "blocks" / f"{bid}.jpg"
                f.parent.mkdir(parents=True, exist_ok=True)
                blk.image.save(f, quality=95, subsampling=0)
                records.append({
                    "id": bid, "page": n, "col": col, "block": i,
                    "size": list(blk.image.size), "lines": blk.line_count,
                    "ink": blk.ink, "image": str(f.relative_to(ROOT)),
                    "split": "gold" if n == 2 else "eval",
                })
        print(f"  第 {n} 页: 累计 {len(records)} 块")

    (args.out / "manifest.json").write_text(
        json.dumps({"count": len(records), "items": records}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    per_page = {}
    for r in records:
        per_page[r["page"]] = per_page.get(r["page"], 0) + 1
    print("每页块数:", per_page)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
