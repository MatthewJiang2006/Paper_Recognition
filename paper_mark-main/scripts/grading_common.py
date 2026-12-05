"""Shared grading response parsing and evaluation."""

import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
BANDS = ((0, .43), (.29, .72), (.57, 1))
LATEX_JSON = re.compile(
    r'\\\\|\\(?=(?:(?:frac|binom|boxed|begin|text|tag|right)\s*\{|'
    r'(?:theta|times|tau|tan|beta|bar|neq|ne|nu|nabla|rho|rightarrow|rangle|rvert|'
    r'therefore|rightarrow|rightarrowtail|Rightarrow)\b|right\s*[\])|.]))'
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse(response, validator):
    if response.get("finish_reason") != "stop" or not isinstance(response.get("text"), str):
        return None
    text = response["text"].strip()
    blocks = re.findall(r"^```(?:json)?[^\S\n]*\n(.*?)^\s*```[^\S\n]*$", text, re.MULTILINE | re.DOTALL)
    if len(blocks) == 1:
        text = blocks[0].strip()
    # JSON accepts some unescaped LaTeX as valid whitespace or control escapes.
    text = LATEX_JSON.sub(lambda match: match[0] if len(match[0]) == 2 else r"\\", text)
    try:
        value = json.loads(text)
    except ValueError:
        # Preserve backslashes in LaTeX that the model did not encode as JSON escapes.
        repaired = re.sub(r'\\\\|\\(?!["\\/bfnrt]|u[\da-fA-F]{4})',
                          lambda match: match[0] if len(match[0]) == 2 else r"\\", text)
        # In expanded objects, the model may leave double quotes unescaped inside evidence strings.
        fields = r'(?m)^([ \t]*"(?:text|unclear|quote|reason)"[ \t]*:[ \t]*")(.*)("[ \t]*,?[ \t]*)$'

        def escape_inner_quotes(match):
            inner = re.sub(r'\\.|"', lambda item: r'\"' if item[0] == '"' else item[0], match[2])
            return match[1] + inner + match[3]

        repaired = re.sub(fields, escape_inner_quotes, repaired)
        try:
            value = json.loads(repaired)
        except json.JSONDecodeError as error:
            if error.pos != len(repaired) or not repaired.endswith("}"):
                return None
            try:
                value = json.loads(repaired + "}")
            except ValueError:
                return None
    if isinstance(value, list) and value and all(isinstance(row, dict) and isinstance(row.get("id"), str)
                                                  for row in value):
        keyed = {row["id"]: {key: field for key, field in row.items() if key != "id"} for row in value}
        if len(keyed) == len(value):
            value = keyed
    return value if isinstance(value, dict) and validator(value) else None


def metrics(predictions, scores, field):
    gaps = [abs(row[field] - scores[sid]) for sid, row in predictions.items()]
    return {
        "n": len(gaps), "exact": gaps.count(0), "within_one": sum(gap <= 1 for gap in gaps),
        "large_errors": sum(gap >= 3 for gap in gaps), "mae": round(sum(gaps) / len(gaps), 4),
    }
