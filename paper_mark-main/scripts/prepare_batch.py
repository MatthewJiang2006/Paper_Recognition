#!/usr/bin/env python
"""下一批标注数据准备：学生隔离 + 分层抽样。

为什么单独一个脚本
------------------
上一批（``annotation_batch_20261120``）只覆盖了第 1 页第 3 栏，题型单一；
这一批要跨 5 个栏位，同时**不能碰任何已经用于训练/校对/评估的学生**。
把「哪些学生已经用过」和「怎么分层抽样」固化成脚本，下一批直接重跑，
避免手工挑样把保留集混进来。

子命令
------
``students``
    汇总所有已用清单（训练/校对/评估/诊断）+ 印刷底版学生，输出可抽取学生。
    按学号等间隔抽样，覆盖 1~1120 全段，不是只取前 300 个。

``select``
    从切块 ``manifest.json`` 按「栏位 × 行数 × 墨量」分层抽 N 条；
    每个学生最多 2 条、且必须来自不同栏；按学生整组均分为 A/B/C 三份
    （同一学生不会跨两个人，避免笔迹泄漏）。

用法::

    # 1) 打印可抽取学生（给 build_anon_blocks.py 用）
    .venv/bin/python scripts/prepare_batch.py students --count 300 --out /tmp/pool.json

    # 2) 切块之后分层抽样
    .venv/bin/python scripts/prepare_batch.py select \\
        --manifest outputs/scratch_batch_20261120_round2/manifest.json \\
        --out outputs/annotation_batch_20261120_round2 \\
        --total 600 --students 300
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "student_answer" / "Math_masked"

# 所有可能含有「已用学生」的清单（支持 glob）。新增标注批次不必改这里：
# 只要清单落在这些模式里，下一批就会自动把该批学生排除。
USED_SOURCES = [
    "outputs/anon100/*.json",
    "outputs/annotation_batch_*/manifest.json",
    "outputs/annotation_batch_*/reviewed/*.json",
    "references/formula_testset*.json",
    "references/formula_diagnostic*.json",
    "outputs/dataset/manifest*.json",
]

# 印刷底版学生：他们参与了「印刷/手写分离」的统计，即使没被标注也不该再进标注池，
# 否则底版和标注样本同源。底版可复用，见 build_anon_blocks.py --no-templates。
TEMPLATE_STUDENTS = set(str(i) for i in range(61, 141))


def load_items(rel: str, root: Path = ROOT) -> list[dict]:
    p = root / rel
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return data["items"]
    if isinstance(data, list):
        return data
    return []


def source_files(root: Path = ROOT) -> list[Path]:
    """把 USED_SOURCES 里的 glob 展开成实际文件（跳过 drafts 等无 items 的 JSON）。"""
    files: list[Path] = []
    for pattern in USED_SOURCES:
        matched = sorted(root.glob(pattern)) if any(c in pattern for c in "*?[") else [root / pattern]
        files.extend(p for p in matched if p.is_file())
    return files


def student_of(item: dict) -> str | None:
    s = item.get("student")
    return str(s) if s is not None else None


def used_students(root: Path = ROOT) -> tuple[set[str], dict[str, int]]:
    used: set[str] = set()
    detail: dict[str, int] = {}
    for p in source_files(root):
        items = load_items(str(p.relative_to(root)), root)
        ss = {student_of(i) for i in items} - {None}
        if ss:
            detail[str(p.relative_to(root))] = len(ss)
            used |= ss
    used |= TEMPLATE_STUDENTS
    detail["<底版学生 61-140>"] = len(TEMPLATE_STUDENTS)
    return used, detail


def available_students(root: Path = ROOT) -> list[str]:
    used, _ = used_students(root)
    students = sorted(
        (p.name for p in DATA.iterdir() if p.is_dir() and p.name.isdigit()),
        key=int,
    )
    return [s for s in students if s not in used]


def cmd_students(args: argparse.Namespace) -> int:
    used, detail = used_students()
    avail = available_students()
    if args.count > len(avail):
        raise SystemExit(f"可用学生只有 {len(avail)}，不够抽 {args.count}")

    # 等间隔：把可用学生按学号排好，等步长取，覆盖整个学号范围。
    step = len(avail) / args.count
    picked = [avail[int(i * step)] for i in range(args.count)]
    rng = random.Random(args.seed)
    rng.shuffle(picked)

    payload = {
        "count": len(picked),
        "students": picked,
        "available_total": len(avail),
        "used_total": len(used),
        "used_sources": detail,
        "seed": args.seed,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已用学生 {len(used)}（去重），可用 {len(avail)}，本次抽 {len(picked)}")
    print("used_sources:", json.dumps(detail, ensure_ascii=False))
    print("students:", ",".join(picked[:10]), "…")
    return 0


def ink_cutoffs(items: list[dict]) -> tuple[int, int]:
    vals = sorted(int(i.get("ink", 0)) for i in items)
    if not vals:
        return 0, 0
    return vals[len(vals) // 3], vals[2 * len(vals) // 3]


def ink_bucket(ink: int, cuts: tuple[int, int]) -> int:
    lo, hi = cuts
    return 0 if ink <= lo else (1 if ink <= hi else 2)


def lines_bucket(n: int) -> int:
    return max(1, min(int(n), 3))


def parse_quota(spec: str) -> dict[tuple[int, int], int]:
    """``2:1=150,1:2=75`` → {(2,1):150, (1,2):75}"""
    quota: dict[tuple[int, int], int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        key, val = part.split("=")
        page, col = key.split(":")
        quota[(int(page), int(col))] = int(val)
    return quota


def pick_all(
    items: list[dict],
    quota: dict[tuple[int, int], int],
    rng: random.Random,
    cuts: tuple[int, int],
    max_per_student: int = 2,
) -> list[dict]:
    """统一贪心：每栏按配额取，优先「还没被选中的学生」，同层内按行数/墨量均衡。

    这样 600 条会先给 300 名学生各 1 条，再给每人第 2 条（不同栏），
    不会像按栏顺序抽那样让后面的栏位没学生可用。
    """
    by_col: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for it in items:
        by_col[(it["page"], it["col"])].append(it)

    per: Counter = Counter()
    used_cols: dict[str, set] = defaultdict(set)
    chosen: list[dict] = []
    remaining = dict(quota)

    while sum(remaining.values()) > 0:
        picked = False
        for col in sorted((c for c in remaining if remaining[c] > 0), key=lambda c: (-remaining[c], c)):
            pool = [
                it
                for it in by_col.get(col, [])
                if per[it["student"]] < max_per_student and col not in used_cols[it["student"]]
            ]
            if not pool:
                continue
            # 优先没出现过的学生，扩大学生覆盖
            min_per = min(per[it["student"]] for it in pool)
            pool = [it for it in pool if per[it["student"]] == min_per]
            # 行数 × 墨量分层，选当前占比最少的层
            def key(it: dict) -> tuple[int, int]:
                return (lines_bucket(it.get("lines", 1)), ink_bucket(int(it.get("ink", 0)), cuts))

            counts = Counter(key(it) for it in pool)
            best = min(counts, key=lambda k: (counts[k], k))
            it = rng.choice([x for x in pool if key(x) == best])
            chosen.append(it)
            per[it["student"]] += 1
            used_cols[it["student"]].add(col)
            remaining[col] -= 1
            picked = True
            break
        if not picked:
            break
    return chosen


def cmd_select(args: argparse.Namespace) -> int:
    raw = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = raw["items"] if isinstance(raw, dict) else raw
    quota = parse_quota(args.quota)
    if sum(quota.values()) != args.total:
        raise SystemExit(f"配额合计 {sum(quota.values())} != --total {args.total}")

    # 只保留「至少 2 个不同栏有块」的学生，保证第二轮能凑满。
    cols_by_student: dict[str, set] = defaultdict(set)
    for it in items:
        cols_by_student[it["student"]].add((it["page"], it["col"]))
    eligible = {s for s, cols in cols_by_student.items() if len(cols) >= 2}
    pool = [it for it in items if it["student"] in eligible]
    n_students = len({it["student"] for it in pool})
    if n_students < args.students:
        raise SystemExit(f"合格学生只有 {n_students}，不够 {args.students}")

    # 按学号等间隔挑学生（覆盖全段），再打乱，避免只取前段。
    students = sorted(eligible, key=int)
    step = len(students) / args.students
    picked_students = [students[int(i * step)] for i in range(args.students)]
    rng = random.Random(args.seed)
    rng.shuffle(picked_students)
    picked_set = set(picked_students)
    pool = [it for it in pool if it["student"] in picked_set]

    cuts = ink_cutoffs(pool)

    # 统一贪心：先覆盖学生（每人 1 条），再补第 2 条；每栏配额固定。
    selected = pick_all(pool, quota, rng, cuts, max_per_student=2)
    if len(selected) != args.total:
        raise SystemExit(
            f"只抽到 {len(selected)} 条，少于目标 {args.total}；"
            f"剩余配额 {dict(quota)}，请增加 --students 或调整 --quota"
        )

    # 按学生整组装桶（最大组优先），三份条数尽量相等。
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in selected:
        groups[it["student"]].append(it)
    buckets: list[list[dict]] = [[], [], []]
    for s in sorted(groups, key=lambda s: -len(groups[s])):
        i = min(range(3), key=lambda k: len(buckets[k]))
        buckets[i].extend(groups[s])
    names = ["A", "B", "C"]
    sizes = [len(b) for b in buckets]
    if max(sizes) - min(sizes) > 1:
        print(f"[提示] 三份条数不完全相等：{dict(zip(names, sizes))}（按学生整组不可再分）")

    blocks_out = args.out / "blocks"
    blocks_out.mkdir(parents=True, exist_ok=True)
    for batch, bucket in zip(names, buckets):
        for it in bucket:
            src = ROOT / it["image"]
            dst = blocks_out / f"{it['id']}.jpg"
            shutil.copy2(src, dst)
            it["image"] = str(dst.resolve().relative_to(ROOT))
            it["batch"] = batch
            it["split"] = "pending_train"
            it["sha256"] = _sha256(src)

    manifest = {
        "version": f"annotation-batch-{args.tag}",
        "purpose": "待人工校对的训练候选；Qwen 基座草稿不是标签",
        "seed": args.seed,
        "count": len(selected),
        "students": len(groups),
        "batches": {
            name: {
                "count": len(bucket),
                "students": len({it["student"] for it in bucket}),
            }
            for name, bucket in zip(names, buckets)
        },
        "quota": {f"p{p}c{c}": q for (p, c), q in quota.items()},
        "ink_cutoffs": list(cuts),
        "items": selected,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stats = Counter((it["page"], it["col"]) for it in selected)
    print(f"抽样 {len(selected)} 条 / {len(groups)} 名学生 → {args.out}")
    print("按栏位:", {f"p{a}c{b}": n for (a, b), n in sorted(stats.items())})
    print("三份:", {n: len(b) for n, b in zip(names, buckets)})
    return 0


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="下一批标注数据：学生隔离 + 分层抽样")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("students", help="输出可抽取学生")
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261120)
    p.add_argument("--out", type=Path)
    p.set_defaults(func=cmd_students)

    p = sub.add_parser("select", help="从切块 manifest 分层抽样")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--total", type=int, default=600)
    p.add_argument("--students", type=int, default=300)
    p.add_argument(
        "--quota",
        default="2:1=150,2:2=150,2:3=150,1:2=75,1:3=75",
        help="栏位配额，格式 页:栏=条数，逗号分隔",
    )
    p.add_argument("--tag", default="20261120_round2")
    p.add_argument("--seed", type=int, default=20261120)
    p.set_defaults(func=cmd_select)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
