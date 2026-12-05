"""Question-independent rubric, evidence checks and scoring."""

from collections import Counter
from difflib import SequenceMatcher
from itertools import product
import ast
import re

import sympy as sp

from verify_subjective_scoring import normalize

UNCLEAR = re.compile(r'\?|？|看不清|模糊|疑似|无法辨认')
STATE = ('yes', 'no', 'unclear')
MATH_TYPES = ('number', 'coordinate', 'equation', 'range')
LINE_SEPARATOR = re.compile(r'\s*[,，、;；]\s*')
LINE_RANGE = re.compile(r'([LR])([1-9]\d{0,2})(?:\s*[-–—~～至]\s*\1?([1-9]\d{0,2}))?')


def validate_rubric(question, rubric):
    points = rubric.get('criteria')
    if not isinstance(points, list) or not 1 <= len(points) <= 30:
        raise ValueError('评分点须为非空列表，最多 30 项')
    seen = set()
    for point in points:
        if not isinstance(point, dict) or not isinstance(point.get('id'), str):
            raise ValueError('缺少评分点编号')
        if not re.fullmatch(r'[\w.-]{1,25}', point['id']) or point['id'] in seen:
            raise ValueError('评分点编号无效或重复')
        if type(point.get('points')) is not int or point['points'] <= 0:
            raise ValueError('评分点须是正整数')
        for field in ('name', 'evidence', 'alternatives', 'carry'):
            if not isinstance(point.get(field), str) or not point[field].strip():
                raise ValueError(f'{point["id"]} 缺少 {field}')
        if not isinstance(point.get('requires'), list) or any(
            not isinstance(key, str) or key not in seen for key in point['requires']
        ):
            raise ValueError('硬性依赖只能引用此前的评分点')
        parts = point.get('evidence_parts', [])
        if not isinstance(parts, list) or any(not isinstance(part, str) or not part.strip() for part in parts):
            raise ValueError('允许跨小问取证时须列出小问编号')
        seen.add(point['id'])
    if sum(point['points'] for point in points) != question['max']:
        raise ValueError('各评分点的分值之和应等于题目满分')
    return points


def calibrate(points, options, judgments, history):
    """Compare complete candidate weightings using only the calibration cards."""
    if not history or set(judgments) != set(history):
        raise ValueError('校准判断和历史成绩须一一对应')
    cap = sum(point['points'] for point in points)
    if any(type(score) is not int or not 0 <= score <= cap for score in history.values()):
        raise ValueError('历史成绩超出题目范围')
    initial = {point['id']: point['points'] for point in points}
    options = list(options)
    if not options or any(w.keys() != initial.keys() or sum(w.values()) != cap
                          or any(type(v) is not int or v <= 0 for v in w.values()) for w in options):
        raise ValueError('候选细则须覆盖相同评分点且满足满分')
    awarded = {sid: awarded_points(points, judgment) for sid, judgment in judgments.items()}

    def rank(weights):
        return calibration_rank({sid: sum(weights[key] for key in accepted) for sid, accepted in awarded.items()},
                                history)

    best = min(map(rank, options))
    ties = [weights for weights in options if rank(weights) == best]
    chosen = min(ties, key=lambda w: (sum(abs(w[k] - initial[k]) for k in initial), tuple(w[k] for k in initial)))
    return {
        'criteria': [dict(point, points=chosen[point['id']]) for point in points],
        'calibration': {'sample_count': len(history), 'candidate_count': len(options),
                        'tied_weights': ties, 'mae': best[0] / len(history), 'large_errors': best[1]},
    }


def calibration_rank(predictions, history):
    gaps = [abs(predictions[sid] - score) for sid, score in history.items()]
    return sum(gaps), sum(gap >= 3 for gap in gaps), sum(gap > 0 for gap in gaps)


def compare_rubrics(question, candidates, history):
    """Compare variants whose actual award conditions differ."""
    if not candidates or not history or any(
        type(value) is not int or not 0 <= value <= question['max'] for value in history.values()
    ):
        raise ValueError('须提供候选细则和有效历史分数')
    results = []
    for candidate in candidates:
        points = validate_rubric(question, candidate['rubric'])
        judgments = candidate['judgments']
        if judgments.keys() != history.keys():
            raise ValueError('所有候选必须使用同一批校准卷')
        predictions = {}
        for sid, judgment in judgments.items():
            awarded = awarded_points(points, judgment)
            predictions[sid] = sum(point['points'] for point in points if point['id'] in awarded)
        results.append((calibration_rank(predictions, history), points))
    best = min(row[0] for row in results)
    ties = [points for rank, points in results if rank == best]
    return {'criteria': ties[0], 'calibration': {
        'sample_count': len(history), 'candidate_count': len(results),
        'tied_criteria': ties, 'mae': best[0] / len(history), 'large_errors': best[1],
    }}


def nearby_weights(points):
    initial = [point['points'] for point in points]
    if len(points) > 11:
        raise ValueError('超过 11 个评分点时请提供候选权重文件')
    for candidate in product(*(range(max(1, value - 1), value + 2) for value in initial)):
        if sum(candidate) == sum(initial):
            yield dict(zip((point['id'] for point in points), candidate))


def validate_read(data):
    rows = data.get('lines')
    if not isinstance(rows, list) or len(rows) > 100:
        return False
    kept = []
    for row in rows:
        if (not isinstance(row, dict) or row.get('kind') not in ('writing', 'diagram', 'crossed', 'unclear')
                or not isinstance(row.get('text'), str) or len(row['text'].strip()) > 800):
            return False
        if not row['text'].strip():
            continue
        band = row.get('band')
        part = row.get('part')
        kept.append({'band': band if type(band) is int and 1 <= band <= 3 else 0,
                     'part': part if isinstance(part, str) else '',
                     'kind': row['kind'], 'text': row['text'].strip()})
    if rows and not kept:
        return False
    data['lines'] = kept
    return True


def line_map(rows, prefix='L'):
    return {f'{prefix}{i}': {**row, 'text': row['text'].strip(), 'normalized': normalize(row['text'])}
            for i, row in enumerate(rows, 1)}


def validate_judgment(data, keys):
    return data.keys() == set(keys) and all(
        isinstance(row, dict) and row.get('state') in STATE
        and isinstance(row.get('quote'), str) and isinstance(row.get('line'), str)
        and isinstance(row.get('reason'), str) and bool(row['reason'].strip())
        for row in data.values()
    )


def math_expression(text):
    """Construct a bounded exact expression without evaluating input as code."""
    value = normalize(text).replace('^', '**').replace('−', '-')
    value = re.sub(r'sqrt([0-9]+(?:\.[0-9]+)?)', r'sqrt(\1)', value)
    if len(value) > 100 or not re.fullmatch(r'[a-zA-Z0-9.+*/()-]+', value):
        raise ValueError('unsupported expression')
    value = re.sub(r'(?<=[0-9)])(?=[a-zA-Z(])', '*', value)
    value = re.sub(r'(?<!sqrt)(?<=[a-zA-Z])(?=\()', '*', value)
    tree = ast.parse(value, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 38:
        raise ValueError('expression too large')

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float) and abs(node.value) < 10**8:
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name) and re.fullmatch(r'[a-zA-Z]{1,3}', node.id):
            return sp.prod(sp.Symbol(letter, real=True) for letter in node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            sign = -1 if isinstance(node.op, ast.USub) else 1
            return sign * convert(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = convert(node.left), convert(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div) and right.is_number and right != 0:
                return left / right
            if (isinstance(node.op, ast.Pow) and right in (0, 1, 2, 3, 4)
                    and isinstance(node.left, (ast.Name, ast.Constant))):
                return left ** right
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == 'sqrt' and len(node.args) == 1 and not node.keywords):
            arg = convert(node.args[0])
            if arg.is_number and arg.is_nonnegative:
                return sp.sqrt(arg)
        raise ValueError('unsupported expression')

    return convert(tree.body)


def math_value(kind, text):
    text = normalize(text)
    if kind == 'number':
        value = math_expression(text[:-1]) / 100 if text.endswith('%') else math_expression(text)
        if not value.is_number:
            raise ValueError('expected closed number')
        return value
    if kind == 'coordinate' and text.startswith('(') and text.endswith(')'):
        fields = text[1:-1].split(',')
        if 2 <= len(fields) <= 4:
            return tuple(math_value('number', field) for field in fields)
    if kind == 'range' and text[0:1] in ('[', '(') and text[-1:] in (']', ')'):
        lower, upper = text[1:-1].split(',')
        aliases = {'-∞': -sp.oo, '∞': sp.oo, '+∞': sp.oo}
        lo = aliases[lower] if lower in aliases else math_value('number', lower)
        hi = aliases[upper] if upper in aliases else math_value('number', upper)
        if lo > hi:
            raise ValueError('invalid interval')
        return sp.Interval(lo, hi, left_open=text[0] == '(', right_open=text[-1] == ')')
    if kind == 'equation':
        left, right = text.split('=')
        residual = math_expression(left) - math_expression(right)
        symbols = sorted(residual.free_symbols, key=str)
        if not symbols:
            return residual == 0
        poly = sp.Poly(residual, *symbols)
        if poly.total_degree() > 4:
            raise ValueError('degree too high')
        return tuple(map(str, symbols)), tuple(poly.monic().terms())
    raise ValueError('unsupported notation')


def compare_math(kind, observed, expected):
    if kind not in MATH_TYPES or not isinstance(observed, str) or not isinstance(expected, str):
        return 'unsupported'
    try:
        same = math_value(kind, observed) == math_value(kind, expected)
    except (SyntaxError, ArithmeticError, ValueError, TypeError, sp.PolynomialError):
        return 'unsupported'
    if same:
        return 'equivalent'
    # Distinct polynomial forms may still have the same solution set.
    return 'unsupported' if kind == 'equation' else 'different'


def confirms_fixed_point(equation, coordinate, *, parameter):
    """Verify a unique common point of a polynomial family of lines in x and y."""
    if not isinstance(parameter, str) or not re.fullmatch(r'[A-Za-z]', parameter) or parameter in ('x', 'y'):
        return False
    x, y, varying = (sp.Symbol(name, real=True) for name in ('x', 'y', parameter))
    try:
        left, right = normalize(equation).split('=')
        residual = math_expression(left) - math_expression(right)
        point = math_value('coordinate', coordinate)
        if len(point) != 2 or residual.free_symbols != {x, y, varying}:
            return False
        if sp.Poly(residual, x, y).total_degree() != 1:
            return False
        if sp.simplify(residual.subs({x: point[0], y: point[1]})) != 0:
            return False
        coefficients = sp.Poly(residual, varying).all_coeffs()
        normals = [(coefficient.diff(x), coefficient.diff(y)) for coefficient in coefficients]
        return sp.Matrix(normals).rank() == 2
    except (SyntaxError, ArithmeticError, ValueError, TypeError, sp.PolynomialError):
        return False


def line_ids(reference):
    ids = []
    for token in LINE_SEPARATOR.split(reference.strip()):
        match = LINE_RANGE.fullmatch(token)
        if not match:
            return ()
        prefix, first, last = match.groups()
        start, end = int(first), int(last or first)
        if end < start or end - start >= 12:
            return ()
        ids.extend(f'{prefix}{number}' for number in range(start, end + 1))
    return tuple(ids) if len(ids) <= 12 and len(set(ids)) == len(ids) else ()


def part_matches(expected, observed):
    return (not expected or not observed or expected == observed
            or bool(re.fullmatch(r'\d+', observed) and re.fullmatch(re.escape(observed) + r'i+', expected)))


def citation(row, lines, point=None):
    ids = line_ids(row['line'])
    sources = [lines.get(label) for label in ids]
    if not sources or any(not line or line['kind'] == 'crossed' for line in sources):
        return None
    if point and any('for_points' in line and point['id'] not in line['for_points'] for line in sources):
        return None
    parts = {line['part'] for line in sources if line.get('part')}
    permitted = {part for part in (point.get('part'), *point.get('evidence_parts', ())) if part} if point else set()
    if permitted:
        if any(not any(part_matches(allowed, part) for allowed in permitted) for part in parts):
            return None
    elif len(parts) > 1:
        return None
    if len(ids) == 1:
        quotes = [row['quote']]
    else:
        origins = {line.get('aligns_to') or label for label, line in zip(ids, sources)}
        if len(origins) != len(ids):
            return None
        quotes = re.split(r'\s+(?:/|\|)\s+|\r?\n', row['quote'])
    normalized_quotes = [normalize(quote) for quote in quotes]
    if len(quotes) != len(ids) or any(
        not quote or quote not in normalize(line['text']) for quote, line in zip(normalized_quotes, sources)
    ):
        return None
    bands = sorted({line['band'] for line in sources if line['band']})
    return {'ids': ids, 'bands': bands, 'band': bands[0] if len(bands) == 1 else 0,
            'unknown_location': any(not line['band'] for line in sources),
            'kind': 'writing' if all(clear_line(line) for line in sources) else 'unclear',
            'text': '\n'.join(line['text'] for line in sources)}


def verification(row, source):
    check = row.get('check')
    if not source or not isinstance(check, dict):
        return None
    actual = check.get('observed')
    expected = check.get('expected')
    outcome = (compare_math(check.get('kind'), actual, expected)
               if isinstance(actual, str) and normalize(actual) and normalize(actual) in normalize(row['quote'])
               else 'unsupported')
    return {'kind': check.get('kind'), 'observed': actual, 'expected': expected, 'result': outcome}


def risks(points, lines, judgments):
    flags = {}
    cited = Counter()
    part_refs = {}

    for point in points:
        key = point['id']
        row = judgments[key]
        reasons = []
        line = citation(row, lines, point)
        if row['state'] == 'unclear':
            reasons.append('读法或给分条件有疑问')
        if row['state'] == 'yes' and line is None:
            reasons.append('得分引文找不到或引用了划掉的笔迹')
        if row['state'] == 'yes' and line and line['unknown_location']:
            reasons.append('证据行有转写内容，卷面区段未知')
        if line and (line['kind'] == 'unclear' or UNCLEAR.search(line['text'])):
            reasons.append('给分证据附近有含糊笔迹')
        if row['state'] == 'yes' and line:
            cited.update(line['ids'])
        if check := verification(row, line):
            if check['result'] == 'different':
                reasons.append('程序核验发现引文与待核对的数学量不同')
            elif check['result'] == 'unsupported':
                reasons.append('数学式未能自动核验')
        if reasons:
            flags[key] = reasons
        part_refs[key] = line

    # Do not interpret chained equalities or conflicting corrected deductions as equivalent.
    assignments = {}
    for label, line in lines.items():
        if line['kind'] != 'writing':
            continue
        match = re.fullmatch(r'([A-Za-z][A-Za-z0-9_]*)=(.+)', normalize(line['text']))
        if match:
            name, expression = match.groups()
            try:
                value = math_value('number', expression)
            except (SyntaxError, ArithmeticError, ValueError, TypeError, sp.PolynomialError):
                continue
            assignments.setdefault((line.get('part', ''), name), {})[label] = value
    conflict = {label for found in assignments.values() if len(set(found.values())) > 1 for label in found}
    for point in points:
        key = point['id']
        row = judgments[key]
        ids = line_ids(row['line'])
        if row['state'] == 'yes' and part_refs[key] and any(cited[label] > 1 for label in ids):
            flags.setdefault(key, []).append('多个评分点依赖这一行笔迹')
        if conflict.intersection(ids):
            flags.setdefault(key, []).append('同一小问的数值赋值互相矛盾')
        if row['state'] == 'no' and not part_refs[key] and any(
            value['kind'] == 'unclear' and (not value.get('part') or value.get('part') == point.get('part'))
            for value in lines.values()
        ):
            flags.setdefault(key, []).append('可能有相关模糊笔迹，初评未找到证据')
    return flags


def awarded_points(points, judgments):
    awarded = set()
    for point in points:
        key = point['id']
        if judgments[key]['state'] == 'yes' and all(parent in awarded for parent in point['requires']):
            awarded.add(key)
    return awarded


def possible_impact(points, keys):
    affected = set(keys)
    for point in points:
        if affected.intersection(point['requires']):
            affected.add(point['id'])
    return sum(point['points'] for point in points if point['id'] in affected)


REVIEW_POLICIES = ('legacy', 'new_evidence')


def clear_line(line):
    return bool(line and line['kind'] not in ('unclear', 'crossed') and not UNCLEAR.search(line['text']))


def new_review_evidence(row, review, lines, rereads, point):
    """Identify a distinct existing line or a localized reread of the disputed line."""
    source = citation(review, lines | rereads, point)
    if not clear_line(source) or source['unknown_location']:
        return ''
    quote = normalize(review['quote'])
    previous_quote = normalize(row['quote'])
    previous_ids = set(line_ids(row['line']))
    previous = [lines[label] for label in previous_ids if label in lines]
    if (previous_quote and (quote in previous_quote or previous_quote in quote)
            or any(quote in normalize(line['text']) for line in previous)):
        return ''
    if any(line['kind'] == 'crossed' and quote in normalize(line['text']) for line in lines.values()):
        return ''
    if all(label in lines for label in source['ids']):
        prior_refs = set(re.findall(r'(?<![A-Za-z0-9])L\d{1,3}(?![A-Za-z0-9])', row['reason']))
        for lo, hi in re.findall(
            r'(?<![A-Za-z0-9])L(\d{1,3})\s*(?:-|–|—|至|~|～)\s*L?(\d{1,3})(?![A-Za-z0-9])',
            row['reason'],
        ):
            prior_refs.update(f'L{n}' for n in range(int(lo), min(int(hi), len(lines)) + 1))
        already_read = [lines[key] for key in prior_refs | previous_ids if key in lines]
        if (set(source['ids']) <= prior_refs | previous_ids
                or any(quote in normalize(line['text']) for line in already_read)):
            return ''
        return '复核引用了初评未使用的卷面证据'
    localized = [rereads[label] for label in source['ids'] if label in rereads]
    if localized and all(point['id'] in line.get('for_points', ()) for line in localized):
        if all(not clear_line(lines.get(line['aligns_to'])) for line in localized):
            return '局部复读对回原行，并为含糊笔迹提供了新读法'
        return ''
    # Historical transcripts saved before explicit alignment.
    if any('aligns_to' in rereads[label] for label in source['ids'] if label in rereads):
        return ''
    for previous_line in previous:
        if source['band'] != previous_line['band'] or clear_line(previous_line):
            continue
        before = previous_quote or normalize(previous_line['text'])
        match = SequenceMatcher(a=before, b=quote, autojunk=False)
        if match.ratio() >= 0.7 and match.find_longest_match().size >= 2:
            return '同一区段复读为含糊笔迹提供了新读法'
    return ''


def choose_with_evidence(row, review, lines, rereads, point):
    initial = checked_judgment(row, lines, point)
    if not review or review['state'] in (initial['state'], 'unclear'):
        return initial, ''
    if evidence := new_review_evidence(row, review, lines, rereads, point):
        checked = checked_judgment(review, lines | rereads, point)
        if checked['state'] != 'unclear':
            return checked, evidence
    return initial, '复核未提供足以改分的新卷面证据，保留初评暂定分'


def checked_judgment(row, lines, point):
    if row['state'] != 'yes':
        return row
    source = citation(row, lines, point)
    if not clear_line(source):
        return dict(row, state='unclear')
    check = verification(row, source)
    if check and check['result'] == 'different':
        return dict(row, state='unclear', reason=f"引文中的数学量与核对目标不一致。{row['reason']}")
    return row


def finish(points, lines, first, flags, second, review_lines, *, review_policy='legacy', initial_valid=True,
           resolve_local=False):
    """Apply the rubric, preserve supported initial decisions when a review is inconclusive."""
    if review_policy not in REVIEW_POLICIES:
        raise ValueError('未知复核计分规则')
    all_lines = lines | review_lines
    chosen = {}
    decisions = {}
    for point in points:
        key = point['id']
        row = first[key]
        review = second.get(key)
        if review_policy == 'new_evidence' and initial_valid:
            chosen[key], decisions[key] = choose_with_evidence(row, review, lines, review_lines, point)
            continue
        corroborated = review and review['state'] == 'yes' and checked_judgment(
            review, all_lines, point
        )['state'] == 'yes'
        # A clear alternate judgment can alter the score. A no needs an actual
        # cited contradiction to overrule an initially supported award.
        if corroborated or (review and review['state'] == 'no'
                            and (row['state'] != 'yes' or citation(review, all_lines, point))):
            selected = review
        else:
            selected = row
        if selected['state'] == 'yes' and not corroborated:
            selected = checked_judgment(selected, lines, point)
        chosen[key] = selected

    awarded = awarded_points(points, chosen)
    potential = {key for key, row in chosen.items() if row['state'] == 'unclear'}
    items = {}
    for point in points:
        key = point['id']
        row = chosen[key]
        p = point['points']
        review = second.get(key)
        localized = (resolve_local and review_policy == 'new_evidence' and initial_valid and review is row
                     and any(review_lines.get(label, {}).get('alignment') == 'changed'
                             for label in line_ids(row['line']))
                     and not set(flags.get(key, ())) & {'同一小问的数值赋值互相矛盾', '局部复读有冲突读法',
                                                        '程序核验发现引文与待核对的数学量不同'})
        disputed = (row['state'] == 'unclear' or (key in flags and not review)
                    or '局部复读有冲突读法' in flags.get(key, ())
                    or bool(review and not localized
                            and (review['state'] != first[key]['state'] or review['state'] == 'unclear')))
        if disputed or any(parent in potential for parent in point['requires']):
            potential.add(key)
        note = '；'.join(flags.get(key, [])) if key in potential else ''
        if key in potential and not note:
            note = '本项或其前置证据仍存在分歧'
        if key in potential and review and review['state'] != first[key]['state']:
            note += f"。初评依据：{first[key]['reason']}。复核依据：{review['reason']}"
        if decision := decisions.get(key):
            if key in potential:
                note = f'{decision}。{note}'
        reason = row['reason']
        if row['state'] == 'yes' and key not in awarded:
            missing = ', '.join(parent for parent in point['requires'] if parent not in awarded)
            reason = f'未满足必需的前置评分点 {missing}。{reason}'
        elif row['state'] == 'unclear' and key not in awarded:
            reason = f'现有笔迹不足以确认给分。{reason}'
        selected_line = citation(row, all_lines, point)
        items[key] = {
            'name': point['name'], 'state': row['state'], 'points': p if key in awarded else 0, 'max': p,
            'line': row['line'] if selected_line else '', 'quote': row['quote'],
            'band': selected_line['band'] if selected_line else None,
            'bands': selected_line['bands'] if selected_line else [],
            'location_unknown': selected_line['unknown_location'] if selected_line else False,
            'earned': reason if key in awarded else '', 'lost': reason if key not in awarded else '',
            'uncertain': note, 'impact': p if key in potential else 0,
            'verification': verification(row, selected_line),
        }
        if decision:
            items[key]['review_decision'] = decision
    return {'total': sum(item['points'] for item in items.values()), 'items': items,
            'unresolved_impact': sum(item['impact'] for item in items.values())}
