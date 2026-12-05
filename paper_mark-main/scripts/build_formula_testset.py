"""从未参与训练/评测的学生里挑公式级样本，建成可冻结的独立测试集。

为什么要用「金标块的几何位置」当前验
------------------------------------
1120 名学生做的是同一份卷子，公式出现的位置在第 (页, 栏) 内基本固定。已有的
150 块金标（52 名训练学生 + 9 名评测学生）已经标注过哪些区域是公式，把这些块的
框换算到「对齐后的栏坐标」，就得到一张「公式活跃区」地图。新学生切出来的单行块
只要落在活跃区里，是公式的概率远高于随机抽——这比让待评测的模型自己挑样本干净，
也避免了「用模型选样本、再用模型评样本」的循环。

用法::

    PYTHONPATH=src .venv/bin/python scripts/build_formula_testset.py select --students 36
    PYTHONPATH=src .venv/bin/python scripts/build_formula_testset.py freeze --review review_export.json

产物::

    outputs/formula_testset/lines/<id>.png        候选裁图（单行）
    outputs/formula_testset/candidates.json       候选清单（含几何、前验来源）
    references/formula_testset.json               冻结后的评测规格（gold + sha256）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "student_answer" / "Math_masked"
PAGES = {1: "数学原卷扫描_第1页.jpg", 2: "数学原卷扫描_第2页.jpg"}
OUT = ROOT / "outputs/formula_testset"
SPEC = ROOT / "references/formula_testset.json"
PANELS = [(1, 2), (1, 3)]


def used_students() -> set[str]:
    ids: set[str] = set()
    for name in ("manifest_goldtrain.json", "manifest_goldeval.json"):
        p = ROOT / "outputs/anon100" / name
        ids |= {it["student"] for it in json.loads(p.read_text(encoding="utf-8"))["items"]}
    # 公式诊断的 9 名学生也不能再进独立集
    p = ROOT / "outputs/scratch_formula/diagnosis/manifest.json"
    if p.is_file():
        for it in json.loads(p.read_text(encoding="utf-8")):
            if it.get("variant") in ("anon", "screening"):
                ids.add(it["id"].split("_")[0].replace("extra", "").lstrip("0123456789") or "")
    # 待人工校对的训练候选也要按学生预留，避免未来建盲测时发生泄漏。
    reserved = ROOT / "references/formula_annotation_train_students.json"
    if reserved.is_file():
        ids |= {str(s) for s in json.loads(reserved.read_text(encoding="utf-8"))["students"]}
    return {i for i in ids if i}


def diag_students() -> set[str]:
    """诊断集覆盖的学生（从 references/formula_diagnostic_crops.json 的来源块推）。"""
    p = ROOT / "outputs/scratch_formula/diagnosis/manifest.json"
    out: set[str] = set()
    if not p.is_file():
        return out
    for it in json.loads(p.read_text(encoding="utf-8")):
        src = it.get("source") or ""
        if "/blocks/" in src:
            block = src.split("/blocks/")[-1].split(".")[0]  # s40_p1c3_b03
            out.add(block.split("_")[0].lstrip("s"))
    return out


def active_boxes() -> dict[tuple[int, int], list[tuple[int, int, int, int]]]:
    """把金标块换算成栏坐标的「公式活跃区」。"""
    from paper_mark.preprocessing.anonymize import PANEL_BOX

    boxes: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for name in ("manifest_goldtrain.json", "manifest_goldeval.json"):
        items = json.loads((ROOT / "outputs/anon100" / name).read_text(encoding="utf-8"))["items"]
        for it in items:
            page, col = it["page"], it["col"]
            h, w = PANEL_BOX[(page, col)][3], PANEL_BOX[(page, col)][2]
            boxes.setdefault((page, col), []).append(tuple(it["box"]))
    # 转成栏坐标：减去栏的左上偏移
    from PIL import Image

    page_size = {}
    for page, name in PAGES.items():
        any_student = next(SRC.iterdir())
        with Image.open(any_student / name) as im:
            page_size[page] = im.size  # (w, h)
    out: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for (page, col), bs in boxes.items():
        l, t, _, _ = PANEL_BOX[(page, col)]
        W, H = page_size[page]
        off = (int(l * W), int(t * H))
        out[(page, col)] = [(b[0] - off[0], b[1] - off[1], b[2] - off[0], b[3] - off[1]) for b in bs]
    return out


def overlaps(box, prior, y_ratio=0.5, x_ratio=0.3) -> tuple[bool, int]:
    x0, y0, x1, y1 = box
    for i, (px0, py0, px1, py1) in enumerate(prior):
        iy = max(0, min(y1, py1) - max(y0, py0))
        if iy < (y1 - y0) * y_ratio:
            continue
        ix = max(0, min(x1, px1) - max(x0, px0))
        if ix < min(x1 - x0, px1 - px0) * x_ratio:
            continue
        return True, i
    return False, -1


def split_segments(im, gap_frac: float = 0.055, min_gap: int = 22):
    """按「长空白列段」把一行切成若干段，返回 [(段图, 段左边界x), ...]。

    手写答卷里同一行经常左右各写一段（左边推导、右边代入），固定宽度的块会把
    无关内容并进来。切开之后每一段单独当候选，既提高了「一段一道公式」的比例，
    也避免了跨栏样本。
    """
    import numpy as np

    arr = np.asarray(im.convert("L"))
    cols = (arr < 200).any(axis=0)
    w = im.width
    thr = max(min_gap, int(gap_frac * w))
    segs: list[tuple[object, int]] = []
    start = None
    run = 0
    for x, flag in enumerate(cols):
        if flag:
            if start is None:
                start = x
            run = 0
        elif start is not None:
            run += 1
            if run >= thr:
                end = x - run + 1
                if end - start >= 60:
                    segs.append((im.crop((start, 0, end, im.height)), start))
                start = None
                run = 0
    if start is not None and w - start >= 60:
        segs.append((im.crop((start, 0, w, im.height)), start))
    return segs or [(im, 0)]


def cmd_select(args) -> int:
    import numpy as np
    from PIL import Image

    from paper_mark.preprocessing.anonymize import PANEL_BOX, Anonymizer, load_gray

    skip = used_students() | diag_students()
    if args.skip_annotated:
        draft = OUT / "review_draft.json"
        if draft.is_file():
            done = json.loads(draft.read_text(encoding="utf-8")).keys()
            skip |= {k.split("_")[0].lstrip("t") for k in done}
    pool = sorted((p.name for p in SRC.iterdir() if p.is_dir() and p.name not in skip),
                  key=lambda s: hashlib.md5(s.encode()).hexdigest())
    students = pool[: args.students]
    print(f"可用学生 {len(pool)}，本次取 {len(students)}")

    tmpl_dir = ROOT / "outputs/anon100/templates"
    anon = Anonymizer.load(tmpl_dir)
    prior = active_boxes()

    OUT.mkdir(parents=True, exist_ok=True)
    lines_dir = OUT / "lines"
    lines_dir.mkdir(exist_ok=True)
    cands: list[dict] = []
    for sid in students:
        got = 0
        for page, name in PAGES.items():
            path = SRC / sid / name
            if not path.is_file():
                continue
            gray = load_gray(path)
            for col in (1, 2, 3):
                if (page, col) not in PANELS:
                    continue
                try:
                    blocks = anon.cut(gray, page, col, lines_per_block=1, max_height=200, pad=10)
                except KeyError:
                    continue
                l, t, _, _ = PANEL_BOX[(page, col)]
                off = (int(l * gray.shape[1]), int(t * gray.shape[0]))
                for i, blk in enumerate(blocks, 1):
                    box = blk.box
                    local = (box[0] - off[0], box[1] - off[1], box[2] - off[0], box[3] - off[1])
                    hit, which = overlaps(local, prior.get((page, col), []))
                    if not hit:
                        continue
                    for k, (seg, sx0) in enumerate(split_segments(blk.image), 1):
                        w, h = seg.size
                        if w < 110 or not (26 <= h <= 150):
                            continue
                        arr = np.asarray(seg.convert("L"))
                        ink = arr < 200
                        if int(ink.sum()) < 300:
                            continue
                        col_cov = float(ink.any(axis=0).mean())
                        row_cov = float(ink.any(axis=1).mean())
                        if col_cov < 0.15 or row_cov < 0.20:
                            continue
                        if got >= args.per_student:
                            break
                        lid = f"t{sid}_p{page}c{col}_b{i:02d}s{k}"
                        f = lines_dir / f"{lid}.png"
                        seg.save(f)
                        cands.append(
                            {
                                "id": lid,
                                "student": sid,
                                "page": page,
                                "col": col,
                                "box": [box[0] + sx0, box[1], box[0] + sx0 + w, box[3]],
                                "size": [w, h],
                                "ink": int(ink.sum()),
                                "shift": [round(blk.shift[0], 2), round(blk.shift[1], 2)],
                                "image": str(f.relative_to(ROOT)),
                                "prior_block": which,
                            }
                        )
                        got += 1
                    if got >= args.per_student:
                        break
                if got >= args.per_student:
                    break
            if got >= args.per_student:
                break

    (OUT / "candidates.json").write_text(
        json.dumps({"count": len(cands), "students": students, "items": cands}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    per = {}
    for c in cands:
        per[c["student"]] = per.get(c["student"], 0) + 1
    print(f"候选 {len(cands)} 条 / {len(per)} 名学生 → {OUT/'candidates.json'}")
    return 0


def geometry_for(cid: str) -> dict:
    """按 id 反推几何：重切那一块，必要时再切到对应分段。

    候选池会被后来的更严筛选重写，早先批注过的条目几何可能已经不在池子里。
    id 里编码了（学生, 页, 栏, 块号, 段号），重切是确定的，比重建整池便宜得多。
    """
    import re

    from paper_mark.preprocessing.anonymize import PANEL_BOX, Anonymizer, load_gray

    m = re.match(r"^t(\d+)_p(\d)c(\d)_b(\d+)(?:s(\d+))?$", cid)
    if not m:
        raise SystemExit(f"无法解析 id：{cid}")
    sid, page, col, bi = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    seg_no = int(m.group(5)) if m.group(5) else None
    anon = Anonymizer.load(ROOT / "outputs/anon100/templates")
    gray = load_gray(SRC / sid / PAGES[page])
    blocks = anon.cut(gray, page, col, lines_per_block=1, max_height=200, pad=10)
    if bi > len(blocks):
        raise SystemExit(f"{cid} 重切只有 {len(blocks)} 块")
    blk = blocks[bi - 1]
    box = list(blk.box)
    if seg_no is not None:
        segs = split_segments(blk.image)
        if seg_no > len(segs):
            raise SystemExit(f"{cid} 重切只有 {len(segs)} 段")
        seg, sx0 = segs[seg_no - 1]
        box = [box[0] + sx0, box[1], box[0] + sx0 + seg.width, box[3]]
        size = list(seg.size)
    else:
        size = list(blk.image.size)
    return {
        "id": cid,
        "student": sid,
        "page": page,
        "col": col,
        "box": box,
        "size": size,
        "image": f"outputs/formula_testset/lines/{cid}.png",
    }


def cmd_freeze(args) -> int:
    """把复核结果（gold + 状态）合并成冻结规格。"""
    pools: dict[str, dict] = {}
    for path in sorted(OUT.glob("candidates*.json"), reverse=True):
        for it in json.loads(path.read_text(encoding="utf-8"))["items"]:
            pools.setdefault(it["id"], it)
    review = json.loads(Path(args.review).read_text(encoding="utf-8"))
    if isinstance(review, dict):
        review = list(review.values())
    rows = []
    for item in review:
        cid = item["id"]
        status = item.get("status", "verified")
        gold = (item.get("gold") or "").strip()
        if status == "reject":
            continue
        if status != "illegible" and not gold:
            raise SystemExit(f"{cid} 标为 {status} 但没有 gold")
        c = pools.get(cid) or geometry_for(cid)
        p = ROOT / c["image"]
        if not p.is_file():
            raise SystemExit(f"{cid} 裁图缺失：{p}")
        rows.append(
            {
                **c,
                "gold": gold,
                "status": status,
                "note": item.get("note", ""),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
        )
    (SPEC).write_text(
        json.dumps(
            {
                "version": "v1",
                "frozen": True,
                "note": "独立公式测试集：学生与训练/评测/诊断集完全不交叠，冻结后不用于调参。",
                "count": len(rows),
                "students": sorted({r["student"] for r in rows}),
                "items": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"冻结 {len(rows)} 条 / {len({r['student'] for r in rows})} 名学生 → {SPEC.relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="构建独立公式测试集")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--students", type=int, default=36)
    s.add_argument("--per-student", type=int, default=4)
    s.add_argument("--skip-annotated", action="store_true", help="跳过已批注过的学生")
    s.set_defaults(func=cmd_select)
    f = sub.add_parser("freeze")
    f.add_argument("--review", required=True)
    f.set_defaults(func=cmd_freeze)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
