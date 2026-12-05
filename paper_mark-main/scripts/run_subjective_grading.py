"""Calibrate frozen evidence rubrics and blind-grade anonymous answer crops."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import escape
from itertools import product
import json
from math import ceil
from os.path import relpath
from pathlib import Path
import random
import re
import sys
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from grading_common import BANDS, ROOT, metrics, parse, read_json

RUNS = ROOT / "outputs" / "grading_runs"
sys.path.insert(0, str(RUNS / "q15_api_batch_20261123"))
import run as api
from run_q15_grading import NS, WORKBOOK

sys.path.insert(0, str(RUNS / "q15_external_transcription"))
import cross_provider as external

CONFIG = Path(__file__).with_name("hangzhou_subjective.json")
MODELS = {"flash": "qwen3.8-flash", "max": "qwen3.8-max", "doubao": external.DOUBAO}
GROUPS = {"calibration": 40, "tune": 20, "holdout": 40}
POLICIES = ("corroborated", "independent", "reread")
ATTEMPTS = 4
VERSION = 1


def workbook(path, question, column, cap, selected=None, ids_only=False):
    with ZipFile(path) as archive:
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    rows = sheet.findall("s:sheetData/s:row", NS)
    header = {cell.attrib["r"]: "".join(node.text or "" for node in cell.findall(".//s:t", NS))
              for cell in rows[1]}
    if header.get("A2") != "学生标号" or header.get(column + "2") != f"{question}({cap})":
        raise ValueError("成绩表题号、满分或标号列不符")
    result = {}
    for row in rows[2:]:
        n = row.attrib["r"]
        sid = row.findtext(f"s:c[@r='A{n}']/s:v", namespaces=NS)
        if selected is not None and sid not in selected:
            continue
        if not sid or sid in result:
            raise ValueError("学生标号缺失或重复")
        if ids_only:
            result[sid] = None
            continue
        score = int(row.findtext(f"s:c[@r='{column}{n}']/s:v", namespaces=NS))
        if not 0 <= score <= cap:
            raise ValueError("成绩超出题目满分")
        result[sid] = score
    if selected is not None and set(result) != set(selected):
        raise ValueError("成绩表中有试卷缺失")
    return result


def resolve(first, alone, reviewed, weight, policy):
    chosen, method = alone, "独立转写"
    note = ""
    if reviewed is not None:
        if reviewed["state"] == "unclear":
            note = f'复读仍有疑点。{reviewed["reason"]}'
        elif alone["state"] == "unclear" or policy == "reread" or (
            policy == "corroborated" and reviewed["state"] == first["state"]
        ):
            chosen, method = reviewed, "豆包复读证据"
        if reviewed["state"] != chosen["state"] and reviewed["state"] != "unclear":
            note = f'两次独立识读或判断仍有分歧。复读依据为「{reviewed["quote"]}」。{reviewed["reason"]}'
        if chosen["state"] == "unclear" and first["state"] != "unclear":
            chosen, method = first, "沿用整图证据的暂定分"
    if chosen["state"] == "unclear":
        note = " ".join(filter(None, (note, chosen["reason"])))
    if reviewed is not None and reviewed["state"] != alone["state"] and not note:
        note = f'独立转写与复读对该点有分歧。首读依据为「{alone["quote"]}」。{alone["reason"]}'
    points = weight if chosen["state"] == "yes" else 0
    return {
        "points": points, "max": weight, "method": method, "band": chosen["band"],
        "earned": chosen["reason"] if chosen["state"] == "yes" else "",
        "lost": chosen["reason"] if chosen["state"] != "yes" else "",
        "quote": chosen["quote"], "unclear": note,
        "possible_points": [0, weight] if note else [points],
        "direct": first, "independent": alone, "reread": reviewed,
    }


class Trial:
    def __init__(self, question, out, configuration=CONFIG, workbook_path=WORKBOOK, scans=None, fallback=False):
        self.question = question
        self.config = read_json(configuration)[question]
        self.workbook_path = workbook_path.resolve()
        self.scans = scans.resolve() if scans is not None else self.workbook_path.parent
        self.fallback = fallback
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        api.OUT = self.out
        self.parts = {
            part: {f"{part}.{i}": (name, prior, rule) for i, (name, prior, rule)
                   in enumerate(criteria, 1)}
            for part, criteria in self.config["parts"].items()
        }
        self.criteria = {key: value for part in self.parts.values() for key, value in part.items()}
        if sum(row[1] for row in self.criteria.values()) != self.config["max"]:
            raise ValueError("预设分值之和与题目满分不同")

    def store(self, name):
        path = self.out / f"{name}.json"
        return read_json(path) if path.exists() else {}

    def save(self, name, obj):
        api.save(f"{name}.json", obj)

    def workbook(self, selected=None, ids_only=False):
        return workbook(self.workbook_path, self.question, self.config["column"], self.config["max"], selected, ids_only)

    def source(self, sid):
        filename = self.config.get("scan_filename", "数学原卷扫描_第{page}页.jpg")
        return self.scans / sid / filename.format(page=self.config["page"])

    def prepare(self):
        sizes = self.config.get("sample_sizes", GROUPS)
        if sizes.keys() != GROUPS.keys() or any(type(n) is not int or n < 1 for n in sizes.values()):
            raise ValueError("sample_sizes 必须指定三个正整数样本量")
        signature = {"config": self.config, "version": VERSION, "group_sizes": sizes}
        if saved := self.store("samples"):
            if saved["signature"] != signature:
                raise ValueError("配置变化，请使用独立的运行目录")
            return saved["groups"]
        excluded = set()
        if self.question == "16" and self.workbook_path == WORKBOOK.resolve():
            previous = RUNS / "q16_trial" / "samples.json"
            if previous.exists():
                excluded = {row["id"] for group in read_json(previous).values() for row in group}
        ids = [sid for sid in sorted(self.workbook(ids_only=True), key=int)
               if sid not in excluded and self.source(sid).is_file()]
        if len(ids) < sum(sizes.values()):
            raise ValueError(f"可用答卷 {len(ids)} 张，样本量配置需 {sum(sizes.values())} 张")
        rng = random.Random(202611230 + int(self.question))
        holdout = rng.sample(ids, sizes["holdout"])
        rest = sorted(set(ids) - set(holdout), key=int)
        tune = rng.sample(rest, sizes["tune"])
        scores = self.workbook(set(rest) - set(tune))
        by_score = defaultdict(list)
        for sid, score in scores.items():
            by_score[score].append(sid)
        for bucket in by_score.values():
            rng.shuffle(bucket)
        calibration = []
        while len(calibration) < sizes["calibration"]:
            for score in sorted(by_score):
                if by_score[score] and len(calibration) < sizes["calibration"]:
                    calibration.append(by_score[score].pop())
        groups = {"calibration": calibration, "tune": tune, "holdout": holdout}
        for members in groups.values():
            rng.shuffle(members)
        self.save("samples", {"signature": signature, "groups": groups, "excluded_previous": len(excluded)})
        return groups

    def views(self, sid):
        out = self.out / "views"
        out.mkdir(exist_ok=True)
        paths = [out / f"{sid}-{tag}.jpg" for tag in ("full", "top", "middle", "bottom")]
        if not all(path.is_file() for path in paths):
            with Image.open(self.source(sid)) as scan:
                box = tuple(round(coord * size) for coord, size in zip(self.config["box"], scan.size * 2))
                image = scan.crop(box).convert("RGB")
                image.save(paths[0], quality=94, subsampling=0)
                for path, (start, stop) in zip(paths[1:], BANDS):
                    fragment = image.crop((0, round(image.height * start), image.width, round(image.height * stop)))
                    fragment = fragment.resize((round(fragment.width * 1.45), round(fragment.height * 1.45)),
                                               Image.Resampling.LANCZOS)
                    fragment.save(path, quality=94, subsampling=0)
        return paths

    def reading_prompt(self, bands):
        labels = "、".join(str(band) for band in bands)
        return (
            f"只原样转写匿名答题卡第{self.question}题。首图是整题，同题放大图按顺序对应区段 {labels}。"
            "区段 1=上，2=中，3=下，重叠去重。先看完整布局，学生可能并排写小问。"
            f"要保留的关键笔迹包括 {self.config['read']} "
            "照抄全部可用关键步骤和最终答案，逐行保留空缺和写错的式子。"
            "看不清的符号用 ? 并说明位置及有笔迹支持的备选读法，区分划掉的式子。"
            "只见结论时只抄结论，别推导或代写。每个小问按题上标号分开，空白或无可见内容用空字符串。"
            f"输出 JSON，键恰为 {'、'.join(self.parts)}。每键含 text（原样转写字符串）、"
            "unclear（疑点字符串，无则空）、bands（出现实质笔迹或疑点的区段整数数组，取值 1~3，空白则空）。"
        )

    def judge_prompt(self, source, points=None):
        criteria = "\n".join(
            f"{key} {name}｜{rule}" + (f"｜{points[key]}分" if points else "")
            for key, (name, _, rule) in self.criteria.items()
        )
        return (
            f"逐项核对下面的学生{source}，只按卷面已有证据，配置中允许的等效解法可以给分。"
            "缺失关键推导时，不得因为后续结论正确而脑补。一个笔迹出现在他处时，只有确实用于该评分点才可引用。"
            "每项独立判断，某段含糊不得影响另一项。只写对最终值只对应结论项，"
            "除非卷面还有相应过程或规则明确认可。清晰但错误判 no。"
            "仅当确有笔迹但无法判断且备选会影响本项时判 unclear，不可根据参考解猜笔迹。"
            "同一错误的后续推导只有在本项允许且从学生式子确实有效时才承认。"
            "输出一个 JSON 字典，键为下列全部评分点编号。每项含 state（yes/no/unclear）、"
            "quote（原样短句或公式，有可用笔迹即记录，yes/unclear 必须有）、"
            "reason（用简短中文说明符合、缺失或无法判断的具体条件）、"
            "band（依据在整页 1=上、2=中、3=下，0=无法确定或没有依据）。\n"
            f"题目与参考解\n{self.config['reference']}\n逐项条件\n{criteria}"
        )

    def valid_read(self, data):
        for part in self.parts:
            info = data.get(part)
            if not isinstance(info, dict) or not all(isinstance(info.get(k), str) for k in ("text", "unclear")):
                return False
            bands = info.get("bands")
            # Coordinates are hints. A missing or extra band cannot invalidate the transcription.
            info["bands"] = sorted({b for b in bands if type(b) is int and b in (1, 2, 3)}) if isinstance(bands, list) else []
        return True

    def valid_judgment(self, data):
        for key in self.criteria:
            entry = data.get(key)
            if not isinstance(entry, dict) or entry.get("state") not in ("yes", "no", "unclear"):
                return False
            if not all(isinstance(entry.get(field), str) for field in ("quote", "reason")):
                return False
            if entry["state"] == "yes" and not entry["quote"].strip():
                return False
            if not entry["reason"].strip():
                return False
            band = entry.get("band")
            if isinstance(band, str) and band in ("0", "1", "2", "3"):
                band = int(band)
            entry["band"] = band if type(band) is int and band in range(4) else 0
        return True

    def request(self, name, jobs, model, validator):
        if not jobs:
            return {}
        valid = {}
        accepted = {}
        serving_model = model
        prefix = name
        if self.fallback and model != "doubao":
            for attempt in range(ATTEMPTS):
                raw = self.store(f"{name}_{attempt}_raw")
                for sid in jobs.keys() - valid.keys():
                    if (value := parse(raw.get(sid, {}), validator)) is not None:
                        valid[sid], accepted[sid] = value, model
            serving_model, prefix = "doubao", f"{name}_fallback"
        pending = {sid: job for sid, job in jobs.items() if sid not in valid}
        key = external.key_for("doubao") if serving_model == "doubao" else api.api_key()
        if not key:
            raise RuntimeError(f"缺少 {serving_model} API Key")
        if serving_model == "doubao":
            def call(images, prompt):
                return external.call("doubao", images, key, prompt, MODELS[serving_model], max_tokens=2700)
        else:
            def call(images, prompt):
                structured = {"type": "json_object"} if attempt else None
                return api.call(images, prompt, key, model=MODELS[serving_model], max_tokens=2700,
                                response_format=structured, timeout=65)

        for attempt in range(ATTEMPTS):
            if not pending:
                break
            cache_name = f"{prefix}_{attempt}_raw"
            raw = self.store(cache_name)
            if any(row.get("model") and row["model"] != MODELS[serving_model] for row in raw.values()):
                raise ValueError(f"{cache_name} 的模型不同")
            todo = [sid for sid in pending if "text" not in raw.get(sid, {})]
            if todo:
                print(f"第{self.question}题 {prefix} {serving_model} {len(todo)} 个请求（第{attempt + 1}次）", flush=True)
            if todo and not any("text" in r for r in raw.values()):
                sid = todo.pop(0)
                raw[sid] = call(*pending[sid])
                self.save(cache_name, raw)
                if raw[sid].get("error") in ("HTTP 400", "HTTP 401", "HTTP 403", "HTTP 404"):
                    raise RuntimeError(f"{name} 首次请求失败 {raw[sid]['error']} {raw[sid].get('code', '')}")
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = {pool.submit(call, *pending[sid]): sid for sid in todo}
                for index, future in enumerate(as_completed(futures), 1):
                    raw[futures[future]] = future.result()
                    self.save(cache_name, raw)
                    if index % 10 == 0 or index == len(todo):
                        print(f"第{self.question}题 {name} {index}/{len(todo)}", flush=True)
            for sid in pending:
                if (value := parse(raw.get(sid, {}), validator)) is not None:
                    valid[sid], accepted[sid] = value, serving_model
            formatting = "\n核对字段、状态、区段编号和引号转义。只返回符合要求的完整 JSON。"
            if attempt >= 1:
                formatting += " 公式用 Unicode 符号和 a/b 记法，避免 LaTeX 反斜杠。每个理由和引文保持简短。"
            if attempt >= 2 and model != "max":
                empty = {part: {"text": "", "unclear": "", "bands": []} for part in self.parts}
                formatting += (" 不要循环抄同一句。固定这组小问键和字段，按所见填值，空白可保留空值。"
                               + json.dumps(empty, ensure_ascii=False))
            pending = {sid: (images, jobs[sid][1] + formatting)
                       for sid, (images, _) in pending.items() if sid not in valid}
        self.save(name, valid)
        self.save(name + "_models", accepted)
        if pending:
            raise RuntimeError(f"{name} 缺少 {len(pending)} 张有效回复，已保存断点")
        return valid

    def read(self, ids, name, focus=None):
        jobs = {}
        for sid in ids:
            full, *detail = self.views(sid)
            bands = focus[sid] if focus is not None else (1, 2, 3)
            images = [full, *(detail[b - 1] for b in bands)]
            jobs[sid] = (images, self.reading_prompt(bands))
        return self.request(name, jobs, "doubao" if focus is not None else "flash", self.valid_read)

    def judge(self, data, name, points=None, images=False):
        prompt = self.judge_prompt("整图" if images else "原样转写", points)
        if images:
            jobs = {sid: ([self.views(sid)[0]], prompt) for sid in data}
        else:
            jobs = {sid: ([], prompt + "\n学生转写\n" + json.dumps(row, ensure_ascii=False))
                    for sid, row in data.items()}
        return self.request(name, jobs, "max", self.valid_judgment)

    def fit(self, ids):
        if (frozen := self.store("rubric")) and frozen.get("version") == VERSION:
            if frozen["sample_ids"] != ids or frozen["config"] != self.config:
                raise ValueError("冻结细则与采样或配置不一致")
            return frozen["points"]
        reads = self.read(ids, "calibration_read")
        judgements = self.judge(reads, "calibration_judge")
        scores = self.workbook(set(ids))
        keys = tuple(self.criteria)
        design = np.array([[judgements[sid][key]["state"] == "yes" for key in keys] for sid in ids], dtype=int)
        targets = np.array([scores[sid] for sid in ids])
        priors = np.array([self.criteria[key][1] for key in keys])
        all_weights = [weights for weights in product(*(range(max(1, p - 1), p + 2) for p in priors))
                       if sum(weights) == self.config["max"]]
        candidates = np.array(all_weights)
        gaps = abs(design @ candidates.T - targets[:, None])
        l1 = gaps.sum(axis=0)
        large = (gaps >= 3).sum(axis=0)
        missed = (gaps != 0).sum(axis=0)
        prior_distance = abs(candidates - priors).sum(axis=1)
        best = int(np.lexsort((prior_distance, large, missed, l1))[0])
        wins = candidates[(l1 == l1[best]) & (missed == missed[best]) & (large == large[best])]
        weights = dict(zip(keys, map(int, candidates[best])))
        equivalent_ranges = {key: [int(wins[:, i].min()), int(wins[:, i].max())]
                             for i, key in enumerate(keys)}
        predictions = {sid: {"total": int(score)} for sid, score in zip(ids, design @ candidates[best])}
        self.save("rubric", {
            "version": VERSION, "question": self.question, "config": self.config, "sample_ids": ids,
            "points": weights, "fit": metrics(predictions, scores, "total"),
            "candidate_count": len(candidates), "equivalent_count": len(wins),
            "equivalent_ranges": equivalent_ranges,
            "evidence_counts": dict(zip(keys, map(int, design.sum(axis=0)))),
        })
        self.save("calibration_scores", {sid: {**predictions[sid], "historical": scores[sid]} for sid in ids})
        print(f"第{self.question}题细则已冻结 {self.store('rubric')['fit']}", flush=True)
        return weights

    def grade(self, ids, group, weights):
        for sid in ids:
            self.views(sid)
        with ThreadPoolExecutor(max_workers=2) as pool:
            baseline = pool.submit(self.judge, ids, group + "_direct", weights, images=True)
            reads = self.read(ids, group + "_read")
            independent = self.judge(reads, group + "_judge", weights)
            direct = baseline.result()
        risks = {}
        focus = {}
        for sid in ids:
            left, right = direct[sid], independent[sid]
            keys = [k for k in weights if left[k]["state"] != right[k]["state"] or right[k]["state"] == "unclear"]
            if keys:
                risks[sid] = keys
                bands = {entry[k]["band"] for k in keys for entry in (left, right) if entry[k]["band"]}
                if not bands:
                    for k in keys:
                        bands.update(reads[sid][k.rsplit(".", 1)[0]]["bands"])
                focus[sid] = tuple(sorted(bands or {1, 2, 3}))
        ordered_risks = sorted(risks.items(), key=lambda pair: (-sum(weights[key] for key in pair[1]), int(pair[0])))
        self.save(group + "_risk_before_reread", {
            sid: {"criteria": keys, "bands": focus[sid], "possible_impact": sum(weights[key] for key in keys)}
            for sid, keys in ordered_risks
        })
        rereads = self.read(focus, group + "_reread", focus)
        adjudicated = self.judge(rereads, group + "_reread_judge", weights)
        if group == "tune":
            alternatives = {policy: self.combine(ids, weights, direct, independent, adjudicated, risks, policy)
                            for policy in POLICIES}
            scores = self.workbook(set(ids))
            comparison = {policy: metrics(rows, scores, "total") for policy, rows in alternatives.items()}
            chosen = min(POLICIES, key=lambda policy: (comparison[policy]["large_errors"],
                                                      comparison[policy]["mae"], -comparison[policy]["exact"]))
            self.save("policy", {"chosen": chosen, "tune_comparison": comparison, "tune_ids": ids})
            rows = alternatives[chosen]
        else:
            policy = self.store("policy")["chosen"]
            rows = self.combine(ids, weights, direct, independent, adjudicated, risks, policy)
        self.save(group + "_predictions", rows)
        return rows

    def combine(self, ids, weights, direct, independent, adjudicated, risks, policy):
        rows = {}
        for sid in ids:
            items = {}
            for k, weight in weights.items():
                first = direct[sid][k]
                alone = independent[sid][k]
                reviewed = adjudicated.get(sid, {}).get(k) if k in risks.get(sid, []) else None
                items[k] = resolve(first, alone, reviewed, weight, policy)
            rows[sid] = {
                "baseline": sum(weight for k, weight in weights.items() if direct[sid][k]["state"] == "yes"),
                "independent": sum(weight for k, weight in weights.items() if independent[sid][k]["state"] == "yes"),
                "total": sum(item["points"] for item in items.values()),
                "risk": risks.get(sid, []), "items": items,
            }
        return rows

    def usage(self, group):
        prices = {"flash": (.8, 2.7, .1), "max": (12, 36, 1.5), "doubao": (.8, 2.7, .16)}
        totals = {}
        for name, model in (("direct", "max"), ("read", "flash"), ("judge", "max"),
                            ("reread", "doubao"), ("reread_judge", "max")):
            rows = [row for attempt in range(ATTEMPTS) for row in self.store(f"{group}_{name}_{attempt}_raw").values()]
            totals[name] = external.usage_cost(rows, *prices[model])
            fallback = [row for attempt in range(ATTEMPTS)
                        for row in self.store(f"{group}_{name}_fallback_{attempt}_raw").values()]
            if fallback:
                totals[name + "_fallback"] = external.usage_cost(fallback, *prices["doubao"])
        return {"stages": totals, "estimated_yuan": round(sum(row["yuan"] for row in totals.values()), 6)}

    def evaluate(self, rows, group):
        scores = self.workbook(set(rows))
        large = {sid for sid, row in rows.items() if abs(row["total"] - scores[sid]) >= 3}
        independent_large = {sid for sid, row in rows.items() if abs(row["independent"] - scores[sid]) >= 3}
        risk = {sid for sid, row in rows.items() if row["risk"]}
        summary = {field: metrics(rows, scores, field) for field in ("baseline", "independent", "total")}
        fallback = {stage: [sid for sid, model in self.store(f"{group}_{stage}_models").items() if model == "doubao"]
                    for stage in ("direct", "read", "judge", "reread_judge")}
        summary.update({
            "reread_count": len(risk), "screened_final_large": len(risk & large),
            "screened_independent_large": len(risk & independent_large),
            "large_fixed_from_independent": len(independent_large - large),
            "large_added_from_independent": len(large - independent_large),
            "unclear_count": sum(any(item["unclear"] for item in row["items"].values()) for row in rows.values()),
            "fallback_counts": {stage: len(ids) for stage, ids in fallback.items()},
            "fallback_cards": sorted(set().union(*map(set, fallback.values())), key=int),
            "usage": self.usage(group),
        })
        if group == "holdout":
            initial, end = summary["baseline"], summary["total"]
            summary["gate"] = (end["large_errors"] < initial["large_errors"] and end["mae"] <= initial["mae"])
            summary["batch_gate"] = (summary["gate"] and end["large_errors"] <= end["n"] * .1
                                     and end["within_one"] >= ceil(end["n"] * .8) and not summary["fallback_cards"])
        self.save(group + "_summary", summary)
        self.render(rows, scores, summary, group)
        print(f"第{self.question}题 {group} {json.dumps({k: v for k, v in summary.items() if k != 'usage'}, ensure_ascii=False)}",
              flush=True)
        return summary

    def render(self, rows, scores, summary, group):
        mode = {"holdout": "留出验收", "tune": "调试", "batch": "扩批阅卷", "scored": "AI 阅卷"}
        reads = self.store(group + "_read")
        rereads = self.store(group + "_reread")
        katex = escape(relpath(ROOT / "assets" / "katex", self.out))
        doc = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
               f"<title>第{self.question}题{mode[group]}</title>",
               f'<link rel="stylesheet" href="{katex}/katex.min.css">',
               f'<script defer src="{katex}/katex.min.js"></script>',
               f'<script defer src="{katex}/contrib/auto-render.min.js"></script>',
               '<style>body{font:16px/1.6 sans-serif;max-width:960px;margin:2em auto;padding:0 1em}'
               'th,td{padding:.35em .6em;text-align:left;border-bottom:1px solid #ddd}'
               'details{padding:.4em;border-bottom:1px solid #ddd}'
               '.transcription{white-space:pre-wrap;overflow-wrap:anywhere}</style>',
               f"<h1>第{self.question}题{mode[group]}</h1>"]
        doc.append(f'<p>已给分 {len(rows)} 张，筛出 {summary["reread_count"]} 张复读。'
                   f'已记录 API 的刊例费用约 ¥{summary["usage"]["estimated_yuan"]:.2f}。</p>')
        if scores is not None:
            doc.append('<table><tr><th>流程</th><th>完全一致</th><th>相差不超过1分</th>'
                       '<th>相差至少3分</th><th>平均分差</th></tr>')
            for key, label in (("baseline", "整图"), ("independent", "独立转写"), ("total", "加入局部复读")):
                row = summary[key]
                doc.append(f'<tr><th>{label}</th><td>{row["exact"]}/{row["n"]}</td><td>{row["within_one"]}</td>'
                           f'<td>{row["large_errors"]}</td><td>{row["mae"]}</td></tr>')
            doc.append(f'</table><p>分歧筛查覆盖最终大分差卷 {summary["screened_final_large"]} 张。</p>')
        if group == "holdout":
            doc.append(f'<p>试算验收门槛　{"达到" if summary["gate"] else "未达到"}。'
                       '要求大分差张数低于整图且平均分差没有增加。</p>')
        if affected := summary.get("fallback_cards", []):
            doc.append(f'<p>有 {len(affected)} 张原定由千问处理的请求由豆包补齐。'
                       '这些卷的摘要标注了补跑，整组结果反映混合流程。</p>')
        def risk_rank(pair):
            sid, result = pair
            impact = sum(result["items"][key]["max"] for key in result["risk"])
            return -impact, int(sid)

        for sid, row in sorted(rows.items(), key=risk_rank):
            status = " · 已复读" if row["risk"] else ""
            if sid in summary.get("fallback_cards", []):
                status += " · 豆包补跑"
            history = f' · 历史 {scores[sid]}' if scores is not None else ""
            doc.append(f'<details><summary>{escape(sid)} 号 · 初评 {row["baseline"]} · 独立转写 {row["independent"]}'
                       f' · 最终 {row["total"]}{history}{status}</summary>'
                       f'<a href="views/{escape(sid)}-full.jpg">查看裁图</a><ul>')
            for key, item in row["items"].items():
                name = self.criteria[key][0]
                doc.append(f'<li>{escape(key)} {escape(name)}，{item["points"]}/{item["max"]} 分。'
                           f'{escape(item["method"])}。')
                for field, label in (("quote", "笔迹"), ("earned", "得分"), ("lost", "失分"), ("unclear", "疑点")):
                    if item[field]:
                        doc.append(f'<div>{label}　{escape(item[field])}</div>')
                if item["unclear"]:
                    zone = ("未知", "上部", "中部", "下部")[item["band"]]
                    doc.append(f'<div>位置 {zone}。该点读法不同可能影响 {item["max"]} 分。</div>')
                doc.append('</li>')
            doc.append('</ul>')
            for readings, label in ((reads, "Flash 独立转写"), (rereads, "豆包局部复读")):
                if sid in readings:
                    doc.append(f'<details class="raw"><summary>{label}</summary>')
                    for part, item in readings[sid].items():
                        if part in self.parts:
                            doc.append(f'<p>小问 {escape(part)}</p>'
                                       f'<div class="transcription">{escape(item["text"] or "空白")}</div>')
                            if item["unclear"]:
                                doc.append(f'<p>笔迹疑点　{escape(item["unclear"])}</p>')
                    doc.append('</details>')
            doc.append('</details>')
        doc.append(r'''<script>document.addEventListener("DOMContentLoaded", () => {
          if (window.renderMathInElement) renderMathInElement(document.body, {
            delimiters: [{left:"$$",right:"$$",display:true},{left:"$",right:"$",display:false},
                         {left:"\\(",right:"\\)",display:false},{left:"\\[",right:"\\]",display:true}],
            throwOnError:false, trust:false});
        });</script></html>''')
        (self.out / f"{group}_report.html").write_text("\n".join(doc) + "\n", encoding="utf-8")

    def batch(self, groups, weights, count):
        if not self.store("holdout_summary").get("batch_gate"):
            raise ValueError("留出组尚未达到本轮扩批门槛")
        if not (ids := self.store("batch_samples")):
            used = set().union(*map(set, groups.values()))
            available = [sid for sid in sorted(self.workbook(ids_only=True), key=int)
                         if sid not in used and self.source(sid).is_file()]
            if not available:
                raise ValueError("当前数据中没有可用的新答卷")
            ids = random.Random(20261124 + int(self.question)).sample(available, min(len(available), count))
            self.save("batch_samples", ids)
        elif len(ids) != count:
            print(f"继续使用本机锁定的 {len(ids)} 张扩批样本。", flush=True)
        self.evaluate(self.grade(ids, "batch", weights), "batch")

    def score(self, ids, frozen):
        rubric = read_json(frozen / "rubric.json")
        policy = read_json(frozen / "policy.json")
        if rubric["config"] != self.config or rubric["version"] != VERSION or policy["chosen"] not in POLICIES:
            raise ValueError("冻结细则、复读方案或题目配置不匹配")
        if not ids or len(set(ids)) != len(ids) or any(not sid.isdecimal() or not self.source(sid).is_file() for sid in ids):
            raise ValueError("卷号应为唯一的数字标号，每个卷号须有对应扫描图")
        signature = {"ids": ids, "scans": str(self.scans), "points": rubric["points"], "policy": policy["chosen"]}
        if (saved := self.store("scored_samples")) and saved != signature:
            raise ValueError("新卷、扫描目录或细则已变化，请使用新的输出目录")
        self.save("scored_samples", signature)
        self.save("policy", policy)
        rows = self.grade(ids, "scored", rubric["points"])
        summary = {"reread_count": sum(bool(row["risk"]) for row in rows.values()), "usage": self.usage("scored")}
        self.save("scored_summary", summary)
        self.render(rows, None, summary, "scored")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="配置文件中的数字题号")
    parser.add_argument("stage", choices=("prepare", "all", "calibrate", "tune", "holdout", "evaluate", "batch", "score"))
    parser.add_argument("--out", type=Path, help="保存本机匿名试算与 API 原始返回的目录")
    parser.add_argument("--config", type=Path, default=CONFIG, help="题目配置 JSON 文件")
    parser.add_argument("--workbook", type=Path, default=WORKBOOK, help="历史题目总分 Excel 文件")
    parser.add_argument("--batch-size", type=int, default=100, help="通过试算后扩批的答卷数")
    parser.add_argument("--scans", type=Path, help="匿名答题扫描根目录，默认使用成绩表目录")
    parser.add_argument("--ids", type=Path, help="score 的新卷标号文本文件，每行一个")
    parser.add_argument("--frozen", type=Path, help="score 使用的冻结细则和复读方案目录")
    parser.add_argument("--doubao-fallback", action="store_true", help="百炼不可用时复用成功返回，缺项交给豆包")
    opts = parser.parse_args()
    if opts.question not in read_json(opts.config) or not opts.question.isdecimal():
        parser.error("题号必须是配置文件里已经定义的数字键")
    if opts.batch_size < 1:
        parser.error("扩批数量应大于零")
    if opts.stage == "score" and not (opts.ids and opts.frozen and opts.out):
        parser.error("score 需要 --ids、--frozen 和 --out")
    if opts.stage == "score" and opts.frozen.resolve() == opts.out.resolve():
        parser.error("新卷与推断试算使用不同的输出目录")
    trial = Trial(opts.question, (opts.out or RUNS / "subjective_pilot" / f"q{opts.question}").resolve(),
                  opts.config, opts.workbook, opts.scans, opts.doubao_fallback)
    if opts.stage == "score":
        ids = opts.ids.read_text(encoding="utf-8-sig").split()
        trial.score(ids, opts.frozen.resolve())
        return
    groups = trial.prepare()
    print(f"第{opts.question}题样本已锁定 " + str({k: len(v) for k, v in groups.items()}), flush=True)
    if opts.stage == "prepare":
        return
    if opts.stage == "evaluate":
        for group in ("tune", "holdout", "batch"):
            if predictions := trial.store(group + "_predictions"):
                trial.evaluate(predictions, group)
        return
    weights = trial.fit(groups["calibration"])
    if opts.stage == "batch":
        trial.batch(groups, weights, opts.batch_size)
        return
    for group in ("tune", "holdout"):
        if opts.stage in (group, "all") or (group == "tune" and opts.stage == "holdout" and not trial.store("policy")):
            results = trial.grade(groups[group], group, weights)
            trial.evaluate(results, group)


if __name__ == "__main__":
    main()
