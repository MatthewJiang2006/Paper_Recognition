"""Check a small set of scoreable mathematical observations against the transcription."""

import ast
import math
import operator
import re
import unicodedata

COMMAND = re.compile(r"\\(d?frac|sqrt|text|mathrm)\{([^{}]*)\}(?:\{([^{}]*)\})?")
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.Pow: operator.pow}


def normalize(text):
    text = text.translate(str.maketrans({"²": "^2", "³": "^3", "−": "-", "√": "sqrt",
                                        "·": "*", "×": "*", "÷": "/"}))
    text = unicodedata.normalize("NFKC", text)
    for old, new in (("\\left", ""), ("\\right", ""), ("\\cdot", "*"), ("\\times", "*"),
                     ("\\,", ""), ("\\!", ""), ("\\quad", ""), ("\\(", ""), ("\\)", "")):
        text = text.replace(old, new)

    def command(match):
        name, first, second = match.groups()
        if name.endswith("frac"):
            return f"(({first})/({second}))" if second is not None else match[0]
        result = f"sqrt({first})" if name == "sqrt" else first
        return result if second is None else result + "{" + second + "}"

    while (updated := COMMAND.sub(command, text)) != text:
        text = updated
    return re.sub(r"\s+", "", text).replace("$", "").replace("{", "(").replace("}", ")")


def calculate(text, variables):
    """Read a bounded arithmetic grammar, with no execution of supplied text."""
    text = text.replace("^", "**")
    text = re.sub(r"(?<=[\dmnr)])(?=sqrt\(|[mnr]|\()", "*", text)
    if len(text) > 160 or not re.fullmatch(r"[\d.mnrpsqt*+()/\-]+", text):
        raise ValueError("unsupported expression")
    tree = ast.parse(text, mode="eval")

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) < 1e6:
            return node.value
        if isinstance(node, ast.Name) and node.id in variables:
            return variables[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return -value(node.operand) if isinstance(node.op, ast.USub) else value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow) and (right not in (1, 2, 3, 4) or abs(left) > 1e4):
                raise ValueError("unsupported exponent")
            return OPERATORS[type(node.op)](left, right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "sqrt" and len(node.args) == 1 and not node.keywords):
            return math.sqrt(value(node.args[0]))
        raise ValueError("unsupported expression")

    return value(tree.body)


def numeric(text, target):
    try:
        return math.isclose(calculate(text, {}), target, rel_tol=1e-10, abs_tol=1e-10)
    except (ValueError, ArithmeticError, SyntaxError):
        return False


def coordinates(text):
    """Recognize explicitly labeled coordinates of P in the first subquestion."""
    hits = {}
    for raw in text.splitlines():
        if re.search(r"划掉|删除|涂掉", raw):
            continue
        line = normalize(raw)
        for m in re.finditer(r"(?<![A-Za-z])P(?:_?[12])?=?\(", line):
            tail = line[m.end():m.end() + 80]
            depth = 0
            for index, char in enumerate(tail):
                depth += (char == "(") - (char == ")")
                if depth < 0:
                    break
            else:
                continue
            inner = tail[:index]
            if inner.count(",") != 1:
                continue
            x, y = inner.split(",")
            for target in ((2, 2), (.4, 2.8)):
                if numeric(x, target[0]) and numeric(y, target[1]):
                    hits[target] = f"P({inner})"
    return list(hits.values())


def invalid_area_equations(text, quote):
    """Find an actually written chained area relation contradicted by both solutions."""
    equations = []
    for raw in text.splitlines():
        line = normalize(raw).lstrip("∴∵")
        if not line.endswith("=4") or line.count("=") != 1 or "?" in line:
            continue
        expression = line[:-2]
        if "sqrt" not in expression or not all(symbol in expression for symbol in ("m", "n")):
            continue
        if min(expression.count("("), expression.count(")")) < 2 or expression not in normalize(quote):
            continue
        matches = []
        for m, n in ((2, 2), (.4, 2.8)):
            try:
                result = calculate(expression, {"m": m, "n": n, "r": 2})
                matches.append(math.isclose(result, 4, abs_tol=1e-9))
            except ValueError as error:
                if str(error) != "math domain error":
                    break
                matches.append(False)
            except (ArithmeticError, SyntaxError):
                break
        if matches == [False, False]:
            equations.append(raw.strip())
    return equations


def q17_evidence(rows, judgment):
    """Return explicit mathematical evidence and points needing another judgment."""
    fixes = {}
    watch = {}
    first = rows["1"]["text"]
    second = rows["2"]["text"]
    if not rows["1"]["unclear"]:
        found = coordinates(first)
        for criterion, count in (("1.3", 1), ("1.4", 2)):
            if len(found) >= count:
                fixes[criterion] = {
                    "state": "yes", "quote": "；".join(found),
                    "reason": f"程序从卷面转写核对到 {count} 个不同的正确 P 点坐标。",
                    "band": judgment[criterion]["band"],
                }

    for criterion in ("1.1", "1.2"):
        entry = judgment[criterion]
        if entry["state"] == "yes":
            if bad := invalid_area_equations(first, entry["quote"]):
                watch[criterion] = f"代入两个正确坐标均不满足引用的等式。请检索是否另有独立有效的依据。反例对应原式 {bad[0]}"
            elif criterion == "1.2" and not any(token in normalize(entry["quote"]) for token in ("m^2", "n^2", "sqrt")):
                watch[criterion] = "首评引文中缺联立或消元的关键式，请检索独立推导。"

    if second and (judgment["2.3"]["state"] != "no" or any(marker in second for marker in
                  ("最", "max", "sqrt", "圆心", "半径", "三角不等式", "上界", "定点", "CE", "13/3"))):
        watch["2.3"] = "区分固定 AB 的圆上最大距离与可变 AB 的全局最大距离，检查卷面是否证明上界且可达到。"
    for criterion, entry in judgment.items():
        if criterion not in fixes and entry["state"] == "unclear":
            watch.setdefault(criterion, "首评有疑点，请重新核查这一评分点。")
    return fixes, watch
