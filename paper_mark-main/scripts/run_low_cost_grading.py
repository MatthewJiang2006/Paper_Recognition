"""Run blind, low-cost grading against the existing frozen subject-question rubrics."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from os.path import relpath
from pathlib import Path
from random import Random
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from run_subjective_grading import RUNS, Trial, api, external, metrics, parse, read_json, resolve

SOURCE = RUNS / "subjective_pilot"
DEFAULT_OUT = RUNS / "subjective_low_cost"
MODELS = {
    "glm": ("glm-5.3-flash", "https://open.bigmodel.cn/api/paas/v4/chat/completions", (.8, 2.8, .8)),
    "qwen": ("qwen3.7-flash", api.URL, (.2, .8, .04)),
    "review": ("glm-4.7-flash", "https://open.bigmodel.cn/api/paas/v4/chat/completions", (0, 0, 0)),
    "reviewx": ("glm-4.7-flashx", "https://open.bigmodel.cn/api/paas/v4/chat/completions", (.5, 3, .1)),
}
TEMPORARY = {408, 429, 500, 502, 503, 504}


def send(provider, messages, budget):
    model, endpoint, _ = MODELS[provider]
    key = api.api_key() if provider == "qwen" else external.key_for("glm")
    if not key:
        return {"error": "missing_key"}
    body = {"model": model, "messages": messages, "max_tokens": budget}
    if provider == "qwen":
        body.update(enable_thinking=True)
    elif provider == "glm":
        body.update(thinking={"type": "enabled"}, reasoning_effort="low")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    request = Request(endpoint, json.dumps(body).encode(), headers)
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response:
                payload = json.load(response)
            choice = payload["choices"][0]
            return {"text": choice["message"].get("content"), "finish_reason": choice["finish_reason"],
                    "usage": payload.get("usage"), "model": payload.get("model")}
        except HTTPError as error:
            try:
                code = json.load(error).get("error", {}).get("code")
            except (ValueError, AttributeError):
                code = None
            result = {"error": f"HTTP {error.code}", "code": code}
            if error.code not in TEMPORARY:
                return result
        except (KeyError, URLError, TimeoutError, ValueError) as error:
            result = {"error": type(error).__name__}
        if attempt < 2:
            sleep(2 ** attempt)
    return result


def messages(prompt):
    return [{"role": "user", "content": prompt}]


def run_jobs(trial, provider, name, jobs, validator, required=None, resume_long=False):
    def validated(sid, response):
        value = parse(response, validator)
        return value if value is not None and (required is None or value.keys() >= required[sid]) else None

    valid = {}
    attempts = []
    for attempt, budget in enumerate((4096, 8192, 8192)):
        cache = f"{name}_{attempt}_raw"
        raw = trial.store(cache)
        attempts.append(raw)
        for sid in jobs.keys() - valid.keys():
            if value := validated(sid, raw.get(sid, {})):
                valid[sid] = value
        pending = [sid for sid in jobs if sid not in valid and raw.get(sid, {}).get("usage") is None]
        if resume_long and attempt == 0 and raw:
            continue
        if pending:
            print(f"第{trial.question}题 {provider} {name} 第{attempt + 1}轮 {len(pending)} 份", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {}
            for sid in pending:
                prompt = jobs[sid]
                if attempt:
                    prompt += "\n只输出完整的 JSON。公式用 Unicode、括号和 a/b，理由与引文尽量短。"
                futures[pool.submit(send, provider, messages(prompt), budget)] = sid
            for index, future in enumerate(as_completed(futures), 1):
                sid = futures[future]
                raw[sid] = future.result()
                trial.save(cache, raw)
                if value := validated(sid, raw[sid]):
                    valid[sid] = value
                if index % 10 == 0 or index == len(futures):
                    print(f"第{trial.question}题 {provider} {name} {index}/{len(futures)}，累计有效 {len(valid)}", flush=True)
        if len(valid) == len(jobs):
            break
    trial.save(name, valid)
    usage = external.usage_cost([row for batch in attempts for row in batch.values()], *MODELS[provider][2])
    trial.save(f"{name}_usage", usage)
    return valid


def grade_scores(judgments, weights):
    return {sid: {"total": sum(weight for criterion, weight in weights.items()
                                if row[criterion]["state"] == "yes")}
            for sid, row in judgments.items()}


def render_baseline(trial, source, provider, judgments, points, history):
    rows = {}
    for sid, judgment in judgments.items():
        items = {criterion: resolve(judgment[criterion], judgment[criterion], None, weight, "independent")
                 for criterion, weight in points.items()}
        for item in items.values():
            item["method"] = MODELS[provider][0] + " 依据转写判分"
        total = sum(item["points"] for item in items.values())
        rows[sid] = {"baseline": total, "independent": total, "total": total, "risk": [], "items": items}
    trial.save("scored_read", read_json(source / "holdout_read.json"))
    cost = trial.store("judge_usage")["yuan"]
    trial.render(rows, None, {"reread_count": 0, "usage": {"estimated_yuan": cost}}, "scored")
    generic = trial.out / "scored_report.html"
    html = generic.read_text(encoding="utf-8")
    html = html.replace('href="views/', f'href="{relpath(source / "views", trial.out)}/')
    html = html.replace("，筛出 0 张复读。", "。沿用此前 Flash 转写。")
    for sid, row in rows.items():
        total = row["total"]
        html = html.replace(f"<summary>{sid} 号 · 初评 {total} · 独立转写 {total} · 最终 {total}",
                            f"<summary>{sid} 号 · 模型评分 {total} · 历史 {history[sid]}")
    (trial.out / "baseline_report.html").write_text(html, encoding="utf-8")
    generic.unlink()


def run_baseline(provider, questions, out, fresh=False, resume_long=False):
    probe = send(provider, messages("只输出 JSON 对象 {\"ok\":true}"), 512)
    print(provider, probe.get("error", probe.get("finish_reason")), probe.get("code", ""), flush=True)
    if "error" in probe:
        raise SystemExit(f"{MODELS[provider][0]} 暂不可用，未提交学生答案")
    for question in questions:
        source = SOURCE / f"q{question}"
        trial = Trial(question, out / provider / f"q{question}", fallback=fresh)
        rubric = read_json(source / "rubric.json")
        if rubric["config"] != trial.config:
            raise ValueError("题目配置与冻结细则不一致")
        weights = rubric["points"]
        if fresh:
            ids = trial.store("samples")
            if not ids:
                used = set().union(*read_json(source / "samples.json")["groups"].values())
                available = [sid for sid in sorted(trial.workbook(ids_only=True), key=int)
                             if sid not in used and trial.source(sid).is_file()]
                ids = Random(2026112417).sample(available, 40)
                trial.save("samples", ids)
            reads = trial.read(ids, "read")
            if set(trial.store("read_models").values()) != {"doubao"}:
                raise ValueError("新样本转写必须来自豆包")
        else:
            reads = read_json(source / "holdout_read.json")
        prompt = trial.judge_prompt("原样转写", weights)
        jobs = {sid: prompt + "\n学生转写\n" + json.dumps(row, ensure_ascii=False) for sid, row in reads.items()}
        judgments = run_jobs(trial, provider, "judge", jobs, trial.valid_judgment, resume_long=resume_long)
        scores = grade_scores(judgments, weights)
        if not scores:
            continue
        trial.save("predictions", scores)
        if fresh:
            continue
        history = trial.workbook(set(scores))
        summary = metrics(scores, history, "total")
        trial.save("summary", summary)
        if question != "17":
            render_baseline(trial, source, provider, judgments, weights, history)
        print(f"第{question}题 {provider} {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=MODELS)
    parser.add_argument("--questions", nargs="+", choices=("16", "17", "18", "19"), default=["17", "16", "18", "19"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fresh", action="store_true", help="第17题另抽40份新答卷做盲测")
    parser.add_argument("--resume-long", action="store_true", help="保留已有首轮返回，其余从长输出重试轮恢复")
    args = parser.parse_args()
    if args.fresh and args.questions != ["17"]:
        parser.error("--fresh 仅用于第17题")
    out = args.out.resolve() / "fresh" if args.fresh else args.out.resolve()
    run_baseline(args.provider, args.questions, out, fresh=args.fresh, resume_long=args.resume_long)


if __name__ == "__main__":
    main()
