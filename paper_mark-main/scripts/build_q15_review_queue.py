"""Build the local Q15 teacher review queue from the frozen two-model trial."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import shutil
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs/grading_runs"
SOURCE = RUNS / "q15_cn_model_comparison"
OUT = RUNS / "q15_teacher_review"
TEMPLATE = ROOT / "assets/report/q15_review_queue.html"
sys.path.insert(0, str(RUNS / "q15_api_batch_20261123"))
import run
from score import GROUPS, LABELS

MODELS = ("qwen4-max", "qwen3.8-max")
BAND_HEIGHT = 48
FIELD_LABELS = {
    "n": "密度 n", "m": "密度 m", "weighted": "均值原式", "mean": "平均数",
    "percentile": "第75百分位数", "low": "60–70组人数", "high": "80–90组人数",
    "probability": "最终概率", "total": "全部结果数", "target": "目标结果数", "other": "补事件数",
}
HINTS = {
    "density": "学生写 n、m 的行。若只有均值里代入的权重且找不到明确密度行，返回 null",
    "weighted": "均值加权算式，从开头到最后一项。若换行、括号或公因子，包含这些完整行",
    "mean": "学生写的均值最终值，若在长式右端也要找到那一行",
    "percentile": "第75百分位的结果所在行",
    "sampling": "确定实际抽取人数或分组的笔迹，保留分组标签。若只从概率结果能猜出，返回 null",
    "probability": "最后保留的概率计算或列举与结果所在区域，从支持该结果的表达式或计数开始，到写出最终值为止。不确定就返回 null",
}
RULES = {
    "density": ([0, 2], "明确写出 n＝0.015 且 m＝0.03 得 2 分。"),
    "weighted": ([0, 1], "均值列式完整且各组权重正确得 1 分，接受等价写法。"),
    "mean": ([0, 1], "最终平均数为 76.5 得 1 分。"),
    "percentile": ([0, 2], "第 75 百分位数为 85 得 2 分。"),
    "sampling": ([0, 2], "能从作答确认两组分别抽 2 人和 4 人得 2 分。证据仅在后续算式或列举时，由老师按阅卷口径判断。"),
    "probability": ([0, 2, 5], "正确概率为 14/15 或等价值，得 5 分。其余作答里，同时有正确的总数和目标或补事件计数得 2 分。"),
}
PLAIN_REASONS = {
    "分小问识读未得到唯一分值": "模型读出的笔迹还不足以确定本项得几分。",
    "只有一次完整识读支持这一项": "只有一个模型读出了完整的笔迹。",
    "缺少可核对的手写内容": "模型没有找到足够的手写证据。",
    "qwen3.8-max与分小问识读的内容有出入": "两个模型读到的内容有出入。",
    "概率等式无法核对或前后不一致": "模型读出的概率算式前后对不上，请核对原式。",
    "概率正确，但抽样人数需要对照后面的算式或列举": "请看后面的算式或列举能否确认抽样人数。",
    "明写的密度与均值算式使用的频率对不上，需看原图": "模型读出的密度和均值式里的权重对不上，请一起核对。",
}


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_optional(path):
    return run.load(path) if path.exists() else {}


def load_cases():
    result = run.load(SOURCE / "summary.json")["fresh"]
    predictions = result["pair_decisions"][" + ".join(MODELS)]
    rows = []
    for row in result["manifest"]["rows"]:
        sid = row["student"]
        decision = predictions[sid]
        if decision["score"] is not None:
            continue
        parts = {key: decision["review_reasons"][label] for key, label in LABELS.items()
                 if label in decision["review_reasons"]}
        if len(parts) != len(decision["review_reasons"]):
            raise ValueError(f"评分点未识别 {sid}")
        rows.append((row, decision, parts, {model: result["model_reads"][model][sid] for model in MODELS}))
    return rows


def numbered_image(path):
    with Image.open(path) as source:
        grid = Image.new("RGB", (source.width + 116, source.height), "#edf1f4")
        grid.paste(source, (58, 0))
        draw = ImageDraw.Draw(grid)
        for index, y in enumerate(range(0, source.height, BAND_HEIGHT), 1):
            for x in (0, source.width + 58):
                draw.line((x, y, x + 57, y), fill="#46647e", width=2)
                draw.text((x + 11, y + 4), f"{index:02}", fill="#102b45", font_size=30)
    return grid


def prepare(cases):
    for directory in ("full", "numbered", "crops"):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    for row, _, _, _ in cases:
        sid = row["student"]
        source = Path(row["image"])
        if run.digest(source) != row["crop_sha256"]:
            raise ValueError(f"第 15 题原图发生变化 {sid}")
        shutil.copyfile(source, OUT / "full" / f"{sid}.jpg")
        numbered_image(source).save(OUT / "numbered" / f"{sid}.jpg", quality=94, subsampling=0)


def request_locations(cases, model):
    instructions = (
        "这是匿名答题卡第15题。左右两侧标尺编号对应同一条水平带，编号自上往下。"
        "每句话、分数或算式可能跨带。针对每个指定评分点，找作答证据的全部纵向位置。"
        "多行证据必须从第一行顶部到最后一行底部。忽略印刷和已经划掉的字。"
        "只看笔迹位置，不求解、不改写、不打分。只返回 JSON 对象。"
        "每个键填两个整数 [首带,末带]，包含两端。确实没写或无法定位填 null。"
    )
    jobs = {
        row["student"]: ([f'numbered/{row["student"]}.jpg'], instructions +
                         json.dumps({part: HINTS[part] for part in parts}, ensure_ascii=False))
        for row, _, parts, _ in cases
    }
    run.OUT, run.MODEL = OUT, model
    raw = run.execute(jobs, f"raw_locations_{model}.json")
    retry_jobs = {
        sid: (images, prompt + "必须立即以 { 开始，只返回 JSON，不写分析和说明。")
        for sid, (images, prompt) in jobs.items() if not parse_locations(raw.get(sid, {}))
    }
    if retry_jobs:
        run.execute(retry_jobs, f"retry_locations_{model}.json")


def parse_locations(response):
    if response.get("finish_reason") != "stop" or not isinstance(response.get("text"), str):
        return {}
    body = response["text"].strip()
    fenced = re.search(r"(?:^|\n)```(?:json)?[ \t]*\r?\n([^\x60]+)\n```\Z", body)
    if fenced:
        body = fenced[1]
    try:
        value = json.loads(body)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def valid_span(value, bands):
    return (isinstance(value, list) and len(value) == 2
            and all(type(i) is int for i in value) and 1 <= value[0] <= value[1] <= bands)


def candidate_span(first, second, bands):
    if not (valid_span(first, bands) and valid_span(second, bands)):
        return None
    if max(first[0], second[0]) > min(first[1], second[1]) + 1:
        return None
    start, end = min(first[0], second[0]), max(first[1], second[1])
    if end - start + 1 > bands // 2:
        return None
    return [max(1, start - 1), min(bands, end + 1)]


def review_category(part, reason, reference):
    if reference and "kind" in reference:
        return reference["kind"]
    if "抽样人数需要对照" in reason or "密度与均值算式" in reason:
        return "证据是否足够"
    if part == "probability" and "概率等式" in reason:
        return "核对原式"
    return "核对手写"


def build(cases):
    references = load_optional(OUT / "visual_locations.json")
    raw = {model: run.load(OUT / f"raw_locations_{model}.json") for model in MODELS}
    retries = {model: load_optional(OUT / f"retry_locations_{model}.json") for model in MODELS}
    stats, rows, audit = Counter(), [], []
    for row, decision, parts, reads in cases:
        sid = row["student"]
        with Image.open(OUT / "full" / f"{sid}.jpg") as image:
            bands = (image.height + BAND_HEIGHT - 1) // BAND_HEIGHT
            positions = {model: parse_locations(raw[model].get(sid, {})) or
                         parse_locations(retries[model].get(sid, {})) for model in MODELS}
            items = []
            for part, reason in parts.items():
                first, second = (positions[model].get(part) for model in MODELS)
                candidate = candidate_span(first, second, bands)
                reference = references.get(sid, {}).get(part)
                gold = reference["span"] if reference is not None else None
                if gold is not None and not valid_span(gold, bands):
                    raise ValueError(f"人工标注超出原图范围 {sid} {part}")
                hit = bool(candidate and gold and candidate[0] <= gold[0] <= gold[1] <= candidate[1])
                stats.update(["items", "with_candidate" if candidate else "no_candidate"])
                if reference is not None:
                    stats.update(["audited", "visible_reference" if gold else "no_reference_span"])
                    if candidate:
                        stats.update(["audit_hit" if hit else "audit_miss"])
                crop = None
                if hit:
                    crop = f"crops/{sid}-{part}.jpg"
                    start, end = candidate
                    strip = image.crop((0, (start - 1) * BAND_HEIGHT, image.width, min(end * BAND_HEIGHT, image.height)))
                    strip.save(OUT / crop, quality=94, subsampling=0)
                    stats.update(["shown_crop"])
                fields = GROUPS[part]
                if part == "density" and "与均值算式" in reason:
                    fields += GROUPS["weighted"]
                if part == "sampling":
                    fields += ("probability",)
                options, rule = RULES[part]
                items.append({
                    "part": part, "label": LABELS[part], "reason": PLAIN_REASONS.get(reason, reason),
                    "category": review_category(part, reason, reference),
                    "crop": crop, "options": options, "rule": rule,
                    "readings": {model: {FIELD_LABELS[key]: reads[model]["raw_fields"][key] for key in fields}
                                 for model in MODELS},
                })
                audit.append({
                    "student": sid, "part": part, "positions": dict(zip(MODELS, (first, second))),
                    "candidate": candidate, "reference": reference, "covered": hit if reference is not None else None,
                    "shown_crop": crop,
                })
        confirmed = []
        for part, evidence in decision["confirmed"].items():
            confirmed.append({"part": part, "label": LABELS[part], "score": evidence["score"],
                              "quotes": {FIELD_LABELS[key]: quote for key, quote in evidence["quotes"].items()}})
        rows.append({"id": sid, "full": f"full/{sid}.jpg", "items": items, "confirmed": confirmed,
                     "base": sum(item["score"] for item in confirmed)})
    stats["papers"] = len(rows)
    stats["papers_all_cropped"] = sum(all(item["crop"] for item in row["items"]) for row in rows)
    stats["papers_any_cropped"] = sum(any(item["crop"] for item in row["items"]) for row in rows)
    stats["rubric_max"] = sum(max(scores) for scores, _ in RULES.values())
    call_sets = [*raw.values(), *retries.values()]
    stats["localization_calls"] = sum(len(results) for results in call_sets)
    stats["successful_calls"] = sum(row.get("finish_reason") == "stop" for results in call_sets
                                    for row in results.values())
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    batch = sha256(payload.encode()).hexdigest()[:16]
    page = TEMPLATE.read_text(encoding="utf-8").replace("__Q15_BATCH__", escape(batch))
    (OUT / "review.html").write_text(page.replace("__Q15_CASES__", payload), encoding="utf-8")
    dump(OUT / "queue.json", {"batch": batch, "rows": rows})
    dump(OUT / "localization_audit.json", {"counts": dict(stats), "rows": audit})
    print(dict(stats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "locate", "build"))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    cases = load_cases()
    if args.stage == "prepare":
        prepare(cases)
    elif args.stage == "locate":
        if not args.model:
            parser.error("locate requires --model")
        request_locations(cases, args.model)
    else:
        build(cases)


if __name__ == "__main__":
    main()
