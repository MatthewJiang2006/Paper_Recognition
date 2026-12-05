"""Deterministic evidence and point validation shared by AgentArts and PaperMark."""
import json
import re
from fractions import Fraction
from pathlib import Path

RULES = json.loads(Path(__file__).with_name("evidence-rules.json").read_text(encoding="utf-8"))


def decode(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("EMPTY_MODEL_OUTPUT")
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        marker, separator, body = text.partition("\n")
        if separator and marker.lower() in ("```", "```json"):
            text = body[:-3].strip()

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("DUPLICATE_JSON_KEY")
            result[key] = value
        return result

    def invalid_constant(_):
        raise ValueError("INVALID_JSON_CONSTANT")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid_constant)


def fixed_evidence(question_no, reading):
    if not isinstance(question_no, int) or isinstance(question_no, bool):
        raise ValueError("UNSUPPORTED_QUESTION")
    rules = RULES.get(str(question_no))
    if rules is None or not isinstance(reading, dict):
        raise ValueError("INVALID_BLIND_READING")
    parts = {rule["part"] for rule in rules}
    if set(reading) != parts:
        raise ValueError("INVALID_BLIND_PARTS")
    fixed = {}
    for part in sorted(parts):
        row = reading[part]
        if not isinstance(row, dict) or set(row) != {
                "state", "coverage", "location", "lines", "crossed_out", "doubts"}:
            raise ValueError("INVALID_BLIND_PART")
        if row["state"] == "unreadable" or row["coverage"] is False:
            raise ValueError("UNREADABLE_OR_UNCOVERED")
        if row["coverage"] is not True:
            raise ValueError("INVALID_COVERAGE_FLAG")
        if not isinstance(row["location"], str) or not row["location"].strip():
            raise ValueError("MISSING_COVERAGE_LOCATION")
        if not all(isinstance(row[k], list) for k in ("lines", "crossed_out", "doubts")):
            raise ValueError("INVALID_BLIND_EVIDENCE")
        for key in ("crossed_out", "doubts"):
            for item in row[key]:
                if (not isinstance(item, dict) or set(item) != {"location", "text"}
                        or not all(isinstance(v, str) and v.strip() for v in item.values())):
                    raise ValueError("INVALID_BLIND_ANNOTATION")
        if row["state"] == "blank":
            if row["lines"] or row["doubts"]:
                raise ValueError("CONFLICTING_BLANK")
        elif row["state"] != "answered" or not row["lines"]:
            raise ValueError("MISSING_OBSERVED_EVIDENCE")

        lines = []
        for index, item in enumerate(row["lines"], 1):
            if (not isinstance(item, dict) or set(item) != {"location", "text"}
                    or not all(isinstance(v, str) and v.strip() for v in item.values())
                    or item in row["crossed_out"]):
                raise ValueError("INVALID_BLIND_LINE")
            lines.append(dict(item, id=f"{part}:{index}"))
        fixed[part] = dict(row, lines=lines)
    return fixed


def q17_pairs(lines):
    """Use exact arithmetic for explicitly written rational/decimal coordinate pairs."""
    pairs = set()
    number = r"[-+]?(?:[0-9]{1,8}/[0-9]{1,8}|[0-9]{1,8}(?:\.[0-9]{1,8})?)"
    for text in lines:
        text = (text.replace("（", "(").replace("）", ")").replace("，", ",")
                .replace("−", "-").replace(" ", ""))
        for spacing in (r"\left", r"\right", r"\,", r"\!", r"\quad"):
            text = text.replace(spacing, "")
        text = re.sub(r"\\(?:dfrac|tfrac|frac)\{([-+]?[0-9]+)\}\{([0-9]+)\}", r"\1/\2", text)
        for left, right in re.findall(r"\((" + number + "),(" + number + r")\)", text):
            try:
                pairs.add((Fraction(left), Fraction(right)))
            except (ValueError, ZeroDivisionError):
                continue
    return pairs


def score_points(question_no, fixed, grading, *, coordinate_policy=False, trace_fixed_point=False):
    # Accept only canonical IDs from N03, even when called by the local verifier.
    if not isinstance(fixed, dict):
        raise ValueError("INVALID_FIXED_EVIDENCE")
    reading = {}
    for part, row in fixed.items():
        reading[part] = dict(row, lines=[
            {"location": line["location"], "text": line["text"]} for line in row["lines"]
        ])
    if fixed_evidence(question_no, reading) != fixed:
        raise ValueError("INVALID_FIXED_EVIDENCE")
    if isinstance(grading, dict) and set(grading) == {"review"} and grading["review"] is True:
        raise ValueError("EVIDENCE_REVIEW_REQUIRED")
    if not isinstance(grading, list):
        raise ValueError("INVALID_POINT_RESULT")

    rules = {r["id"]: r for r in RULES[str(question_no)]}
    answered = {part for part, row in fixed.items() if row["state"] == "answered"}
    allowed = {key for key, rule in rules.items() if rule["part"] in answered}
    code_points = {"1.3", "1.4"} & allowed if coordinate_policy and question_no == 17 else set()
    allowed -= code_points
    index = {part: {line["id"]: line for line in row["lines"]} for part, row in fixed.items()}
    points = {}
    for decision in grading:
        if not isinstance(decision, dict) or set(decision) != {"rule_id", "score", "evidence_ids", "reason"}:
            raise ValueError("INVALID_POINT_SCHEMA")
        key, value, refs = decision["rule_id"], decision["score"], decision["evidence_ids"]
        if not isinstance(key, str) or key not in allowed or key in points:
            raise ValueError("INVALID_OR_DUPLICATE_POINT")
        rule = rules[key]
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= rule["max"]:
            kind = ("BOOL" if isinstance(value, bool) else "INT_RANGE" if isinstance(value, int)
                    else "NULL" if value is None else "STRING" if isinstance(value, str)
                    else "FLOAT" if isinstance(value, float) else "OTHER")
            raise ValueError(f"INVALID_POINT_SCORE__R{key.replace('.', '_').upper()}__{kind}__MAX{rule['max']}")
        if not isinstance(decision["reason"], str) or not decision["reason"].strip():
            raise ValueError("MISSING_POINT_REASON")
        issue = None
        if not isinstance(refs, list):
            issue = "NOT_LIST"
        elif not all(isinstance(ref, str) for ref in refs):
            issue = "NOT_STRING"
        elif any(ref not in index[rule["part"]] for ref in refs):
            foreign = {ref for part, lines in index.items() if part != rule["part"] for ref in lines}
            missing = {ref for ref in refs if ref not in index[rule["part"]]}
            issue = "CROSS_PART" if missing <= foreign else "UNKNOWN_OR_MIXED"
        elif len(refs) != len(set(refs)):
            issue = "DUPLICATE"
        elif value > 0 and not refs:
            issue = "MISSING_FOR_POSITIVE"
        if issue:
            raise ValueError(f"INVALID_POINT_EVIDENCE_ID__R{key.replace('.', '_').upper()}__{issue}")
        points[key] = decision
    if set(points) != allowed:
        raise ValueError("MISSING_POINT_DECISION")
    if code_points:
        coordinate_refs = {}
        for ref, line in index["1"].items():
            for m, n in q17_pairs([line["text"]]):
                if m + 2*n == 6 and m*m + n*n == 8:
                    coordinate_refs.setdefault((m, n), ref)
        refs = sorted(set(coordinate_refs.values()))
        for key, minimum in (("1.3", 1), ("1.4", 2)):
            earned = len(coordinate_refs) >= minimum
            points[key] = {"rule_id": key, "score": rules[key]["max"] if earned else 0,
                           "evidence_ids": refs if earned else [],
                           "reason": "代码代入坐标满足原条件" if earned else "有效坐标数不足"}
        if points["1.5"]["score"] > 0 and (
                points["1.1"]["score"] > 0 or points["1.2"]["score"] > 0 or len(coordinate_refs) < 2):
            points["1.5"] = {"rule_id": "1.5", "score": 0, "evidence_ids": [],
                             "reason": "未满足免过程分的坐标或互斥条件"}
    if coordinate_policy and question_no == 17 and "2.2" in points:
        cited = [index["2"][ref]["text"] for ref in points["2.2"]["evidence_ids"]]
        pairs = q17_pairs(cited)
        wrong_fixed_point = ((Fraction(0), Fraction(4, 3)) in pairs
                             and (Fraction(2, 3), Fraction(4, 3)) not in pairs)
        invalid_route = set(points["2.2"]["evidence_ids"]) if (
            points["2.2"]["score"] > 0 and wrong_fixed_point
        ) else set()
        if trace_fixed_point:
            part_lines = index["2"]
            all_pairs = q17_pairs([line["text"] for line in part_lines.values()])
            if ((Fraction(0), Fraction(4, 3)) in all_pairs
                    and (Fraction(2, 3), Fraction(4, 3)) not in all_pairs):
                past_wrong_point = False
                auxiliary_distance = False
                for ref, line in part_lines.items():
                    observed = line["text"]
                    compact = re.sub(r"\s+", "", observed).replace("′", "'")
                    if (Fraction(0), Fraction(4, 3)) in q17_pairs([observed]):
                        past_wrong_point = True
                        invalid_route.add(ref)
                    elif past_wrong_point and "d'=" in compact:
                        auxiliary_distance = True
                        invalid_route.add(ref)
                    elif auxiliary_distance and "d'" in compact:
                        invalid_route.add(ref)
        if invalid_route:
            for key in ("2.2", "2.3", "2.4", "2.5"):
                if invalid_route.intersection(points[key]["evidence_ids"]):
                    points[key] = dict(points[key], score=0, evidence_ids=[],
                                       reason="该评分点引用了由错误定点得出的结果")
            if points["2.3"]["score"] == 0 and points["2.4"]["score"] > 0:
                points["2.4"] = dict(points["2.4"], score=0, evidence_ids=[],
                                     reason="缺少有效的上界依据")
    positive = {key for key, item in points.items() if item["score"] > 0}
    for key in positive:
        rule = rules[key]
        if not set(rule.get("requires", [])) <= positive:
            raise ValueError("POINT_DEPENDENCY_UNMET")
        if set(rule.get("excludes", [])) & positive:
            raise ValueError("MUTUALLY_EXCLUSIVE_POINTS")
        if question_no == 17 and key in ("1.3", "1.4", "1.5", "2.2"):
            observed = [index[rule["part"]][ref]["text"] for ref in points[key]["evidence_ids"]]
            pairs = q17_pairs(observed)
            if key.startswith("1."):
                valid = {(m, n) for m, n in pairs if m + 2*n == 6 and m*m + n*n == 8}
                if len(valid) < (1 if key == "1.3" else 2) or (key == "1.5" and pairs != valid):
                    issue = ("NO_PARSE" if not pairs else "TOO_FEW_VALID" if len(valid) < (1 if key == "1.3" else 2)
                             else "EXTRA_INVALID")
                    raise ValueError(f"Q17_COORDINATE_CHECK_FAILED__R{key.replace('.', '_')}__{issue}")
            elif (Fraction(0), Fraction(4, 3)) in pairs and (Fraction(2, 3), Fraction(4, 3)) not in pairs:
                raise ValueError("Q17_FIXED_POINT_CHECK_FAILED")
    scores = {part: 0 for part in fixed}
    for key, decision in points.items():
        scores[rules[key]["part"]] += decision["score"]
    limits = {}
    for rule in rules.values():
        part = rule["part"]
        limits[part] = rule["part_max"]
    if any(score > limits[part] for part, score in scores.items()):
        raise ValueError("PART_CAP_EXCEEDED")
    return {"part_scores": scores, "total_score": sum(scores.values()),
            "blind_evidence": fixed, "point_scores": list(points.values())}
