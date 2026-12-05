#!/usr/bin/env python3
"""把校对完的 Markdown 读回金标 ``gold.json``。

只认 ``<!--block <id>-->`` 与 ``<!--end-->`` 之间的内容，所以随便怎么改正文都不影响解析；
块里的标题行和图片行会被自动跳过，剩下的就是该块的转录文本。

约定
----
* 正文写成 ``[空白]``（或留空）→ 这一块丢弃，不进金标；
* 其余一律写入金标（**没动过的块 = 确认原样**，所以也会进）。

用法::

    .venv/bin/python scripts/import_gold_md.py outputs/gold_docs/校对_A_第1人.md \\
        outputs/gold_docs/校对_B_第2人.md --dry-run     # 先看统计
    .venv/bin/python scripts/import_gold_md.py outputs/gold_docs/*.md
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "outputs" / "dataset"

# 只认 pNNN_cN_bNN 这种块 id：文档正文里若出现 "<!--block ...-->" 字样（说明文字），
# 不应被当成真块，否则会把后面一整块吞掉。
BLOCK_RE = re.compile(r"<!--block\s+(p\d{3}_c\d_b\d{2})-->(.*?)<!--end-->", re.S)
DROP_VALUES = {"", "[空白]", "[跳过]", "[skip]"}


def extract(body: str) -> str:
    """去掉标题行与图片行，返回该块的可编辑正文。"""
    lines = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("### "):
            continue
        if stripped.startswith("![") and "](" in stripped:
            continue
        if stripped.startswith("[看整页"):
            continue
        lines.append(line)
    text = "\n".join(lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description="校对 Markdown -> gold.json")
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    manifest = json.loads((DATA_DIR / "manifest_all.json").read_text(encoding="utf-8"))
    known = {i["id"] for i in manifest["items"]}
    gold_path = DATA_DIR / "gold.json"
    gold = json.loads(gold_path.read_text(encoding="utf-8")) if gold_path.is_file() else {}
    before = len(gold)

    total_found = total_dropped = 0
    unknown: list[str] = []
    empty_files: list[str] = []

    for path in args.files:
        if not path.is_file():
            print(f"[跳过] 找不到 {path}")
            continue
        text = path.read_text(encoding="utf-8")
        blocks = BLOCK_RE.findall(text)
        if not blocks:
            empty_files.append(str(path))
            continue
        dropped = 0
        for rid, body in blocks:
            content = extract(body)
            if rid not in known:
                unknown.append(rid)
                continue
            if content.strip().lower() in DROP_VALUES:
                dropped += 1
                gold.pop(rid, None)
                continue
            gold[rid] = content
        total_found += len(blocks)
        total_dropped += dropped
        print(f"{path.name}: {len(blocks)} 块（标空白 {dropped}）")

    print(
        f"\n合计 {total_found} 块：标空白 {total_dropped}；"
        f"金标 {before} -> {len(gold)}"
    )
    if unknown:
        print(f"[警告] {len(unknown)} 个 id 不在清单里，已忽略：{unknown[:5]}")
    if empty_files:
        print(f"[警告] 这些文件里一个块标记都没找到：{empty_files}")

    if args.dry_run:
        print("（dry-run，未写盘）")
        return 0

    if gold_path.is_file():
        backup = DATA_DIR / f"gold.backup-{time.strftime('%Y%m%d_%H%M%S')}.json"
        shutil.copy2(gold_path, backup)
        print(f"原金标已备份: {backup.name}")
    gold_path.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {gold_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
