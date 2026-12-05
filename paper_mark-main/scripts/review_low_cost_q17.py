"""Pilot conservative arithmetic checks and targeted second opinions on question 17."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from os.path import relpath
from pathlib import Path

from run_low_cost_grading import DEFAULT_OUT, SOURCE, Trial, external, metrics, read_json, run_jobs
from run_subjective_grading import resolve
from verify_subjective_scoring import invalid_area_equations, normalize, q17_evidence


def read_fragments(trial, reads, judgments, flagged):
    key = external.key_for("glm")
    saved = trial.store("ocr_raw")
    pending = {}
    for sid, watch in flagged.items():
        for part in {code.split(".")[0] for code in watch}:
            if not reads[sid][part]["unclear"] or not reads[sid][part]["bands"]:
                continue
            bands = {
                judgments[sid][code]["band"] for code in watch
                if code.startswith(part + ".") and judgments[sid][code]["state"] == "unclear"
                and judgments[sid][code]["band"] in reads[sid][part]["bands"]
            }
            if not bands and any(judgments[sid][code]["state"] == "unclear" for code in watch if code.startswith(part + ".")):
                if len(reads[sid][part]["bands"]) == 1:
                    bands.update(reads[sid][part]["bands"])
            for band in bands:
                label = f"{sid}-{part}-{band}"
                if not saved.get(label, {}).get("text"):
                    pending[label] = trial.views(sid)[band]
    if pending and key:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(external.call, "glm", [image], key, "", None): label
                       for label, image in pending.items()}
            for future in as_completed(futures):
                saved[futures[future]] = future.result()
                trial.save("ocr_raw", saved)
    return saved


def valid_review(data):
    if not data:
        return False
    for value in data.values():
        if not isinstance(value, dict) or value.get("state") not in {"yes", "no", "unclear"}:
            return False
        if not all(isinstance(value.get(key), str) for key in ("quote", "reason")) or not value["reason"].strip():
            return False
        if value["state"] == "yes" and not value["quote"].strip():
            return False
        band = value.get("band")
        if type(band) is not int or not 0 <= band <= 3:
            value["band"] = 0
    return True


def review_prompt(trial, read, watch, ocr):
    rubric = "\n".join(f"{code} {trial.criteria[code][2]} 核查重点：{reason}" for code, reason in watch.items())
    return (
        "你只复核下面列明的评分点。参考解不算学生证据。独立判断，不替学生补写证明。"
        "可承认卷面确实写出的其他等价证明。输出一个 JSON 对象，每键是指定编号，值是 "
        '{"state":"yes/no/unclear","quote":"原样引用卷面最关键的一小段，缺失则空","reason":"具体理由","band":0}。'
        "若两份转写冲突且影响这一点，仍无法确认时填 unclear。OCR 片段可能含别的小问，引用前须确认归属。"
        f"\n题目与参考解\n{trial.config['reference']}\n需复核\n{rubric}"
        f"\n学生转写\n{json.dumps(read, ensure_ascii=False)}"
        f"\n另一次 OCR 的对应位置\n{json.dumps(ocr, ensure_ascii=False)}"
    )


def review_trial(out, fresh, provider):
    directory = out / "fresh" if fresh else out
    trial = Trial("17", directory / "glm" / "q17")
    weights = read_json(SOURCE / "q17" / "rubric.json")["points"]
    reads = trial.store("read") if fresh else read_json(SOURCE / "q17" / "holdout_read.json")
    judgments = trial.store("judge")
    if judgments.keys() != reads.keys():
        raise ValueError("须先完成这一批的全部首评")
    checks = {sid: q17_evidence(reads[sid], judgment) for sid, judgment in judgments.items()}
    flagged = {sid: watch for sid, (_, watch) in checks.items() if watch}
    trial.save("review_triggers", flagged)
    fragments = read_fragments(trial, reads, judgments, flagged)
    jobs = {}
    citation_sources = {}
    for sid, watch in flagged.items():
        images = {label: result["text"][:2600] for label, result in fragments.items()
                  if label.startswith(sid + "-") and result.get("text")}
        citation_sources[sid] = (reads[sid], images)
        jobs[sid] = review_prompt(trial, reads[sid], watch, images)
    stage = f"target_{provider}"
    reviewed = run_jobs(trial, provider, stage, jobs, valid_review,
                        {sid: set(watch) for sid, watch in flagged.items()})
    rows = {}
    for sid, original in judgments.items():
        fixes, watch = checks[sid]
        items = {}
        for code, weight in weights.items():
            first = original[code]
            new = reviewed.get(sid, {}).get(code) if code in watch else None
            if new and new["state"] == "yes":
                part = code.split(".")[0]
                read, images = citation_sources[sid]
                candidates = [read[part]["text"]] + [value for label, value in images.items() if label.split("-")[1] == part]
                quote = normalize(new["quote"])
                if not quote or not any(quote in normalize(text) for text in candidates):
                    new = {**new, "state": "unclear", "reason": "复判的给分引文无法在相关小问的转写中定位。"}
                elif code in {"1.1", "1.2"} and invalid_area_equations(read[part]["text"], new["quote"]):
                    new = {**new, "state": "no", "reason": "程序代入两个正确坐标均无法使所引用的等式成立。"}
            if new and new["state"] == "unclear" and code in {"1.1", "1.2"}:
                if invalid_area_equations(reads[sid]["1"]["text"], first["quote"]):
                    new = {**new, "state": "no", "reason": "程序确认首评引用的等式与两个正确坐标均矛盾，复判也无可核实的其他依据。"}
            item = resolve(first, fixes.get(code, first), new, weight, "reread")
            item["method"] = ("程序核对" if code in fixes else "智谱复核" if new and new["state"] != "unclear"
                              else "智谱首评")
            if code in watch and new is None:
                item["unclear"] = watch[code] + " 未取得可用复判，先保留首评分。"
                item["possible_points"] = [0, weight]
            items[code] = item
        baseline = sum(weight for code, weight in weights.items() if original[code]["state"] == "yes")
        rows[sid] = {"baseline": baseline, "independent": baseline, "risk": list(watch),
                     "total": sum(item["points"] for item in items.values()), "items": items}
    trial.save("reviewed_predictions", rows)
    scores = trial.workbook(set(rows))
    baseline, improved = (metrics(rows, scores, field) for field in ("baseline", "total"))
    large = {sid for sid, row in rows.items() if abs(row["baseline"] - scores[sid]) >= 3}
    judge_fee = trial.store("judge_usage")["yuan"]
    text_review_fee = trial.store(f"{stage}_usage")["yuan"]
    ocr_fee = external.usage_cost(fragments.values(), .2, .2)["yuan"]
    imaging_fee = 0
    if fresh:
        raw = [row for attempt in range(4) for row in trial.store(f"read_fallback_{attempt}_raw").values()]
        imaging_fee = external.usage_cost(raw, .8, 2.7, .16)["yuan"]
    summary = {
        "baseline": baseline, "total": improved, "reviewed_cards": len(flagged), "reviewed_points": sum(map(len, flagged.values())),
        "review_valid_cards": len(reviewed), "ocr_crops": len(fragments),
        "caught_baseline_large": len(large & flagged.keys()),
        "program_fix_cards": sum(bool(fixes) for fixes, _ in checks.values()),
        "score_changed": sum(row["baseline"] != row["total"] for row in rows.values()),
        "fee": {"baseline": judge_fee, "review": text_review_fee, "ocr_estimate": ocr_fee,
                "fresh_transcription": imaging_fee},
        "acceptance": improved["large_errors"] < baseline["large_errors"] and improved["mae"] <= baseline["mae"],
    }
    trial.save("review_summary", summary)
    trial.save("reviewed_scores", {sid: {**{k: value[k] for k in ("baseline", "total")}, "excel": scores[sid]}
                                   for sid, value in rows.items()})
    if not fresh:
        trial.save("read", reads)
    trial.save("scored_read", reads)
    trial.render(rows, None, {"reread_count": len(flagged), "usage": {"estimated_yuan": sum(summary["fee"].values())}}, "scored")
    report = trial.out / "scored_report.html"
    html = report.read_text(encoding="utf-8")
    for sid, row in rows.items():
        first, final = row["baseline"], row["total"]
        html = html.replace(f"<summary>{sid} 号 · 初评 {first} · 独立转写 {first} · 最终 {final}",
                            f"<summary>{sid} 号 · 智谱首评 {first} · 复核后 {final} · 历史 {scores[sid]}")
    html = html.replace("Flash 独立转写", "豆包转写" if fresh else "原 Flash 转写")
    html = html.replace("复读。", "自动复核。")
    html = html.replace(" · 已复读", " · 已触发复核")
    if not fresh:
        html = html.replace('href="views/', f'href="{relpath(SOURCE / "q17" / "views", trial.out)}/')
    report.write_text(html, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--provider", choices=("review", "reviewx", "glm"), default="glm")
    args = parser.parse_args()
    review_trial(args.out.resolve(), args.fresh, args.provider)


if __name__ == "__main__":
    main()
