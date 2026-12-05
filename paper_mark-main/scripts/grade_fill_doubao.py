"""豆包单模型填空题判分：一次调用完成识读与判定，判定结果由代码校验。

口径（2026-12-06 用户明令）：填空题只允许豆包读并直接判定，不经其他模型。
代码只做结构校验与边界校验，不产出、不修改分数。

用法：
  ./pm paper_mark-main/scripts/grade_fill_doubao.py \
      --batch paper_mark-main/.cache/agentarts-paper-300 \
      --key  paper_mark-main/.cache/hangzhou-2611-fill-materials.json \
      --out  paper_mark-main/.cache/agentarts-paper-300-run/fill_graded
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import monotonic

from PIL import Image

from portable_model_api import ark, key_for

MAX_ATTEMPTS = 5
QUESTIONS = (12, 13, 14)
ROOT = Path(__file__).resolve().parents[2]
QUESTION_MAP = ROOT / "legacy/paper_mark-main/configs/question_map.json"

# 仅第 13 题：模板块高 90px（y1075-1165），笔迹顶端距块顶仅约 5px，必须上端留量。
# 用户指定上端到 y=1060（上扩 15px），下端 +8。y1035-1055 是第 12 题笔迹下缘与
# 第 13 题笔迹顶端之间的空白带，再往上会串入第 12 题笔迹。块高 90 -> 113。
Q13_EXPAND_TOP = 15   # y0 = 1075 - 15 = 1060
Q13_EXPAND_BOTTOM = 8
PROMPT = """你是填空题判卷器。只做一件事：读出图中答题线上学生手写的答案，并与给定的参考答案比对。

规则：
1. 图中只有答题线，没有题干。题干与参考答案由我提供。
2. 学生答案照原笔迹转写，不要改写成你以为正确的形式，不要解题。看不清写 unreadable。
3. 答题线整段没有任何笔迹才算 blank；有划掉痕迹仍算 answered。
4. 与参考答案数值或代数形式等价即判对（如 -0.6 与 -3/5、√14/4 与 0.5√14），否则判错。
5. 填空只有满分与零分两种，不得给中间分。

题干：{question_text}
参考答案：{answer}
满分：{maximum}

只输出一个 JSON 对象，不要代码块、不要解释：
{{"state":"answered|blank|unreadable","observed":"学生答案原样转写","score":0或{maximum},"reason":"一句话说明依据"}}"""


def _loads(text):
    text = text.strip()
    if text.startswith("```"):
        first, sep, body = text.partition("\n")
        if sep and first.strip().lower() in ("```", "```json"):
            text = body.rsplit("```", 1)[0].strip()

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite")))


def check(payload, maximum):
    """返回 (结果, 失败码)。失败码为 None 表示通过。"""
    if not isinstance(payload, dict):
        return None, "INVALID_SCHEMA"
    if set(payload) != {"state", "observed", "score", "reason"}:
        return None, "INVALID_SCHEMA"
    state, observed, score, reason = (payload[k] for k in ("state", "observed", "score", "reason"))
    if state not in ("answered", "blank", "unreadable"):
        return None, "INVALID_STATE"
    if not isinstance(observed, str) or not isinstance(reason, str) or not reason.strip():
        return None, "INVALID_FIELDS"
    if type(score) is not int:
        return None, "SCORE_NOT_INTEGER"
    if state == "unreadable":
        return None, "IMAGE_UNREADABLE"
    if state == "blank":
        if score != 0:
            return None, "CONTRADICTORY_BLANK"
        if observed.strip():
            return None, "CONTRADICTORY_BLANK"
        return payload, None
    if score not in (0, maximum):
        return None, "SCORE_OUT_OF_RANGE"
    if score > 0 and not observed.strip():
        return None, "MISSING_OBSERVED"
    return payload, None


def grade(image, entry, credential):
    failures = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = ark([str(image)], PROMPT.format(
            question_text=entry["question_text"], answer=entry["answer"],
            maximum=entry["max"]), credential, 600)
        stage = "doubao"
        if response.get("error"):
            failures.append({"attempt": attempt, "error_stage": stage,
                             "error_code": response["error"]})
            continue
        if response.get("finish_reason") != "stop":
            failures.append({"attempt": attempt, "error_stage": stage,
                             "error_code": "INCOMPLETE_OUTPUT"})
            continue
        try:
            payload = _loads(response.get("text") or "")
        except ValueError:
            failures.append({"attempt": attempt, "error_stage": stage,
                             "error_code": "INVALID_JSON"})
            continue
        checked, code = check(payload, entry["max"])
        if checked is not None:
            return {"status": "ok", **checked, "attempts": attempt,
                    "failed_attempts": failures, "model": response.get("model"),
                    "usage": response.get("usage")}, failures, attempt
        failures.append({"attempt": attempt, "error_stage": "validation", "error_code": code})
        if code == "IMAGE_UNREADABLE":
            break
    return {"status": "incomplete", "error_stage": failures[-1]["error_stage"],
            "error_code": failures[-1]["error_code"]}, failures, attempt


def expand_q13(page_path, out_dir):
    """按 question_map 第 1 页第 13 题块，从原页重裁并在高度上扩 Q13_EXPAND_*。

    不改冻结的 question_map.json，也不改批次的 fill/q13.png，只在判分时临时扩裁。
    返回 (扩裁图路径, 审计信息)。
    """
    mapping = json.loads(QUESTION_MAP.read_text(encoding="utf-8"))
    page = mapping["Math"]["pages"]["1"]
    block = next(b for b in page["questions"] if b["q"] == "13")
    x0, x1 = page["columns"][int(block["col"]) - 1]
    box = (x0, block["y0"] - Q13_EXPAND_TOP, x1, block["y1"] + Q13_EXPAND_BOTTOM)

    image = Image.open(page_path)
    if [image.width, image.height] != list(page["size"]):
        raise SystemExit(f"原页尺寸与模板不符：{image.size} != {page['size']}")
    if box[1] < 0 or box[3] > image.height:
        raise SystemExit(f"扩裁框越界：{box}")

    target = out_dir / "_q13_expanded.png"
    image.crop(box).save(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return target, {
        "crop": "question_map 第1页 q13 块，高度上下扩裁",
        "block": [x0, block["y0"], x1, block["y1"]],
        "expanded_box": list(box),
        "expand": {"top": Q13_EXPAND_TOP, "bottom": Q13_EXPAND_BOTTOM},
        "expanded_size": list(Image.open(target).size),
        "source_page": str(page_path),
        "sha256": digest,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--q13-page", type=Path,
                        help="第 13 题原页扫描图；给出则从原页扩裁，缺省用批次的 fill/q13.png")
    args = parser.parse_args()

    materials = json.loads(args.key.read_text(encoding="utf-8"))["questions"]
    if set(materials) != {str(n) for n in QUESTIONS}:
        parser.error("答案键必须恰好覆盖 12、13、14 题")
    for entry in materials.values():
        if (set(entry) != {"question_text", "answer", "max"} or not all(
                isinstance(v, str) and v.strip() for k, v in entry.items() if k != "max")
                or type(entry["max"]) is not int or entry["max"] <= 0):
            parser.error("答案键字段不完整")

    images = {}
    for number in QUESTIONS:
        path = args.batch / "fill" / f"q{number}.png"
        if path.is_symlink() or not path.is_file():
            parser.error(f"第 {number} 题填空裁图缺失或无效")
        images[number] = path

    credential = key_for("doubao")
    if not credential:
        sys.exit("缺少 ARK_API_KEY")

    args.out.mkdir(parents=True, exist_ok=False)

    crops = {number: {"crop": f"批次 fill/q{number}.png 原块（未扩裁）"} for number in QUESTIONS}
    if args.q13_page is not None:
        if not args.q13_page.is_file():
            parser.error(f"第 13 题原页不存在：{args.q13_page}")
        images[13], crops[13] = expand_q13(args.q13_page, args.out)

    total, incomplete = 0, 0
    for number in QUESTIONS:
        started = monotonic()
        entry = materials[str(number)]
        result, failures, attempts = grade(images[number], entry, credential)
        result["question_no"] = number
        result["max"] = entry["max"]
        result["crop"] = crops[number]
        result["elapsed_seconds"] = round(monotonic() - started, 1)
        if result["status"] == "ok":
            total += result["score"]
        else:
            incomplete += 1
        (args.out / f"q{number}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Q{number} {result['status']} 第 {attempts} 次"
              + (f" 得分 {result['score']}/{entry['max']}" if result["status"] == "ok" else
                 f"（{result['error_stage']}/{result['error_code']}）"), flush=True)

    summary = {"status": "ok" if not incomplete else "incomplete",
               "questions": len(QUESTIONS), "scored": len(QUESTIONS) - incomplete,
               "total_score": total,
               "max_total": sum(m["max"] for m in materials.values()),
               "unresolved": incomplete}
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"填空判分完成 {len(QUESTIONS) - incomplete}/{len(QUESTIONS)}，合计 {total}/{summary['max_total']}")
    return int(bool(incomplete))


if __name__ == "__main__":
    raise SystemExit(main())
