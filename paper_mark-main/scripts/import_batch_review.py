#!/usr/bin/env python
"""把三名标注者导出的 JSON 合并成可训练的金标 / 待解释排除集。

规则（与 ANNOTATION.md 一致）
----------------------------
* 只认页面上的 5 个状态：verified / corrected / uncertain / illegible / reject；
  其余（含 pending、缺失）一律视为**未校对**，不进金标，也不进排除集；
* ``[划掉]``：学生自己划掉的整行/整段按未作答处理——含该标记的行会被删掉，
  整块都划掉则整块排除（``excluded_struck``），不进训练；
* ``[空白]`` 或空正文：整块排除（``excluded_blank``）；
* uncertain / illegible / reject：单列进排除集（``excluded_pending_interpretation``），
  由维护者复核，不自动当正确标注；
* 同一 id 出现在两份导出里直接报错，避免三个人重复标同一块。

用法::

    .venv/bin/python scripts/import_batch_review.py \\
        --batch outputs/annotation_batch_20261120_round2 \\
        --exports review_export_batch_A.json review_export_batch_B.json review_export_batch_C.json

输出（``<batch>/reviewed/``）::

    manifest.json   入训练的条目（含 gold / status / note）
    gold.json       id -> gold（训练脚本直接读）
    excluded.json   未采纳条目及原因
    changes.json    与基座草稿的差异（corrected 逐条）
    summary.json    统计
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VALID = {"verified", "corrected", "uncertain", "illegible", "reject"}
EXCLUDE_STATUS = {"uncertain", "illegible", "reject"}
STRUCK = "[划掉]"
BLANK = "[空白]"


def drop_struck_lines(text: str) -> tuple[str, bool]:
    """删掉含 [划掉] 的行；返回 (剩余文本, 是否整块都是划掉)。"""
    lines = text.splitlines()
    kept = [ln for ln in lines if STRUCK not in ln]
    rest = "\n".join(kept).strip()
    struck_any = len(kept) != len(lines)
    return rest, struck_any and not rest


def main() -> int:
    ap = argparse.ArgumentParser(description="合并标注导出 → 金标 / 排除集")
    ap.add_argument("--batch", type=Path, required=True)
    ap.add_argument("--exports", nargs="+", required=True, help="页面导出的 JSON 文件（相对批次目录或绝对路径）")
    args = ap.parse_args()
    batch_dir = args.batch.resolve()
    manifest = json.loads((batch_dir / "manifest.json").read_text(encoding="utf-8"))
    items = {it["id"]: it for it in manifest["items"]}
    drafts = json.loads((batch_dir / "drafts.json").read_text(encoding="utf-8"))

    seen: dict[str, dict] = {}
    dupes: list[str] = []
    for rel in args.exports:
        p = Path(rel)
        if not p.is_file():
            p = batch_dir / rel
        if not p.is_file():
            raise SystemExit(f"找不到导出文件：{rel}")
        rows = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(rows, dict) and "items" in rows:
            rows = rows["items"]
        for row in rows:
            rid = row.get("id")
            if rid not in items:
                raise SystemExit(f"{p.name} 里有清单外的 id：{rid}")
            if rid in seen:
                dupes.append(rid)
            seen[rid] = {**row, "_source": p.name}
    if dupes:
        raise SystemExit(f"以下 id 被多人标注，拒绝合并：{dupes[:10]}（共 {len(dupes)}）")

    trained: list[dict] = []
    excluded: list[dict] = []
    changes: list[dict] = []
    pending: list[str] = []
    status_count: Counter = Counter()

    for rid, base in items.items():
        row = seen.get(rid)
        status = (row or {}).get("status", "pending")
        status_count[status] += 1
        if status == "pending" or status not in VALID:
            pending.append(rid)
            continue
        raw_gold = (row.get("gold") or "").strip()
        note = (row.get("note") or "").strip()

        record = {
            "id": rid,
            "student": base["student"],
            "page": base["page"],
            "col": base["col"],
            "box": base["box"],
            "size": base["size"],
            "lines": base.get("lines"),
            "ink": base.get("ink"),
            "image": base["image"],
            "sha256": base.get("sha256"),
            "batch": base.get("batch"),
            "status": status,
            "note": note,
        }

        if status in EXCLUDE_STATUS:
            record["split"] = "excluded_pending_interpretation"
            record["gold"] = raw_gold
            record["reason"] = f"用户状态：{status}"
            excluded.append(record)
            continue

        if raw_gold in ("", BLANK):
            record["split"] = "excluded_blank"
            record["gold"] = ""
            record["reason"] = "空白/未作答"
            excluded.append(record)
            continue

        gold, all_struck = drop_struck_lines(raw_gold)
        if all_struck:
            record["split"] = "excluded_struck"
            record["gold"] = ""
            record["reason"] = "学生划掉，按未作答处理"
            excluded.append(record)
            continue
        if not gold:
            record["split"] = "excluded_blank"
            record["gold"] = ""
            record["reason"] = "空白/未作答"
            excluded.append(record)
            continue

        record["split"] = "train"
        record["gold"] = gold
        trained.append(record)

        draft_text = (drafts.get(rid, {}) or {}).get("text", "").strip()
        if status == "corrected" or gold != draft_text.strip():
            changes.append(
                {
                    "id": rid,
                    "old_gold": draft_text,
                    "new_gold": gold,
                    "old_status": "draft",
                    "new_status": status,
                    "note": note,
                }
            )

    out = batch_dir / "reviewed"
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "version": f"{manifest['version']}-reviewed",
                "count": len(trained),
                "students": len({r["student"] for r in trained}),
                "items": trained,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "gold.json").write_text(
        json.dumps({r["id"]: r["gold"] for r in trained}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out / "excluded.json").write_text(
        json.dumps(excluded, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "changes.json").write_text(
        json.dumps(changes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        "total": len(items),
        "reviewed": sum(status_count[s] for s in VALID),
        "pending": len(pending),
        "trained": len(trained),
        "excluded": len(excluded),
        "excluded_by_split": dict(Counter(r["split"] for r in excluded)),
        "status": {k: v for k, v in status_count.items()},
        "students_trained": len({r["student"] for r in trained}),
        "changed_vs_draft": len(changes),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"共 {len(items)} 条：已校对 {summary['reviewed']}，未校对 {len(pending)}")
    print(f"入训练 {len(trained)}，排除 {len(excluded)}（{summary['excluded_by_split']}）")
    print(f"与基座草稿不同 {len(changes)} 条")
    print(f"输出 → {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
