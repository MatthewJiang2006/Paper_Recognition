"""Render standalone AgentArts code for the shared evidence workflow."""
import argparse
import ast
from pathlib import Path
from textwrap import indent

from evidence_nodes import RULES

ROOT = Path(__file__).parent
BLIND = """只读图上的学生书写。输入题号和小问键只用于分区。外层只输出 {"blind_payload_json":"..."}，值为序列化后的内层 JSON 字符串（注意双引号转义）。内层对象字段固定为 image_status 和 parts。image_status 填 readable 或 unreadable。parts 的键必须与实际题号对应的列表完全相同，每个键的值是对象。
每问格式：{"state":"answered","coverage":true,"location":"可复查的区域及边界","lines":[{"location":"行位置","text":"卷面原文"}],"crossed_out":[],"doubts":[]}。
每问以上六个字段都必须存在，不加别的字段。crossed_out 和 doubts 同样使用 location/text 对象列表，无内容时填 []。coverage 用 JSON 布尔值。保留错答和不确定性，不订正，不推导。只将有效笔迹放进 lines。
答题区域完整且确认无有效笔迹才写 blank，lines 和 doubts 为空，覆盖位置需具体。若最后一问没有写小问编号，但能确定上一问的末行，并看清它下方一直到答题框底边的完整区域，可以据此确认最后一问空白。location 记录上一问末行和框底位置。分问边界或覆盖不明、关键笔迹不可读仍写 unreadable，coverage 不能确认为真时写 false。只输出 JSON。"""

GRADING = """你按预配置评分点判分。只引用不可变盲读清单该小问的有效证据 ID。原图只能复核证据；有实质遗漏、冲突或证据无法支撑可靠判分时，只输出 {"review":true}。
复制 required_decisions 数组作为输出底稿。逐条对照 point_rules 和盲读证据，只修改 score、evidence_ids、reason。即使不给分也保留对应条目和 rule_id。包含不适用、互斥未用和依赖未达到的条目。point_rules 和 required_decisions 都只包含 answered 的评分点。忽略参考材料中不在 required_decisions 的条目，不增加任何行。Q17 的 1.3 和 1.4 由程序代入验算。每项证据编号只能从该评分点 allowed_evidence_ids 选择。不要输出总分、转写或新证据。每项结构：
{"rule_id":"1.1","score":2,"evidence_ids":["1:1"],"reason":"简述该卷面依据满足的评分点"}
输出前核对数组长度与 required_decisions 相同，rule_id 顺序完全一致。只输出数组。正分至少引用一个同小问有效 ID；用评分点上限、依赖和互斥条件，不重复计分。
将参考解与证据逐项比对，保留错答。一个正确坐标只得一个答案分；错误定点、错误上界或错误最值不能支持相应分点。独立的正确过程可给分。接受等价解，但不得用参考解补卷面。只输出单层 JSON，不用 Markdown。"""


def render(name):
    source = (ROOT / "evidence_nodes.py").read_text(encoding="utf-8")
    functions = {node.name: ast.get_source_segment(source, node)
                 for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    def node(dependencies, body):
        text = "import json\nimport re\nfrom fractions import Fraction\n"
        text += "RULES = " + repr(RULES) + "\n\n"
        text += "\n\n".join(functions[key] for key in dependencies) + "\n\n"
        return "def main(args: dict) -> dict:\n" + indent(text + body, "    ")
    if name == "blind":
        keys = {q: sorted({r["part"] for r in rules}) for q, rules in RULES.items()}
        return BLIND + "\n预配置题号到分问键：" + repr(keys) + "。题号：{{question_no}}"
    if name == "grading":
        return GRADING
    if name == "freeze":
        return node(("decode", "fixed_evidence"), """try:
    raw = args["response_body"]
    decoded = raw if isinstance(raw, dict) else decode(raw)
    if isinstance(decoded, dict) and "parts" in decoded:
        if decoded.get("image_status") != "readable":
            raise ValueError("UNREADABLE_OR_UNCOVERED")
        decoded = decoded["parts"]
        if isinstance(decoded, str):
            decoded = decode(decoded)
    fixed = fixed_evidence(args["question_no"], decoded)
    return {"proceed": True, "result_json": "", "transcription_json": json.dumps(fixed, ensure_ascii=False)}
except (ValueError, KeyError, TypeError) as error:
    code = str(error)
    if not re.fullmatch(r"[A-Z0-9_]{4,64}", code):
        code = "INVALID_OR_UNREADABLE_BLIND_EVIDENCE"
    return {"proceed": False, "transcription_json": "", "result_json": json.dumps({
        "status": "error", "request_id": args["request_id"],
        "error_stage": "doubao", "error_code": code
    }, ensure_ascii=False)}
""")
    if name == "context":
        return node((), """fields = {key: args[key] for key in ("question_text", "reference_solution", "rubric", "question_no")}
fields["blind_evidence"] = json.loads(args["transcription_json"])
fields["point_rules"] = [
    dict(rule, allowed_evidence_ids=[line["id"] for line in
         fields["blind_evidence"][rule["part"]]["lines"]])
    for rule in RULES[str(args["question_no"])]
    if fields["blind_evidence"][rule["part"]]["state"] == "answered"
    and not (args["question_no"] == 17 and rule["id"] in ("1.3", "1.4"))
]
fields["required_decisions"] = [
    {"rule_id": rule["id"], "score": 0, "evidence_ids": [],
     "reason": "此评分点缺少充分卷面证据"}
    for rule in fields["point_rules"]
]
return {"grading_context_json": json.dumps(fields, ensure_ascii=False)}
""")
    return node(("decode", "fixed_evidence", "q17_pairs", "score_points"), """try:
    fixed = decode(args["blind_evidence_json"])
    validated = score_points(args["question_no"], fixed, decode(args["response_body"]), coordinate_policy=True, trace_fixed_point=True)
    result = {"status": "ok", "grading_mode": "trial", "request_id": args["request_id"],
              "anonymous_id": args["anonymous_id"], "question_no": args["question_no"]}
    result.update(validated, scoring_policy="coordinate_v4")
except (ValueError, KeyError, TypeError) as error:
    code = str(error)
    result = {"status": "error", "request_id": args["request_id"], "error_stage": "validation",
              "error_code": code if re.fullmatch(r"[A-Z0-9_]{4,64}", code) else "INVALID_SCORING_OUTPUT"}
return {"result_json": json.dumps(result, ensure_ascii=False, allow_nan=False)}
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", choices=("blind", "freeze", "context", "grading", "verify"))
    print(render(parser.parse_args().node))
