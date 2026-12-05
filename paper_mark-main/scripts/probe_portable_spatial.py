"""Test scoring only disputed points using inspected spatial crops of their evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from grading_common import BANDS, read_json
from portable_agent_review import quotes_math, scope_by_heading, substantive_line
from portable_scoring import awarded_points, clear_line, compare_math, normalize, part_matches, validate_rubric
from run_portable_grading import DOUBAO, Run, dump, exclusive_output, structured


def approved_probes(probes, points, baseline):
    by_id = {point['id']: point for point in points}
    if probes.keys() - baseline.keys():
        raise ValueError('裁片清单包含批次以外的答卷')
    for sid, probe in probes.items():
        box, part, keys = (probe[field] for field in ('box', 'part', 'points'))
        if (len(box) != 4 or not all(type(v) in (int, float) and 0 <= v <= 1 for v in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError(f'{sid} 的裁片坐标无效')
        if (baseline[sid].get('agent_mode') != 'shadow' or not baseline[sid]['initial_valid']
                or baseline[sid]['status'] != 'needs_human'
                or not keys or len(set(keys)) != len(keys) or any(
                    key not in baseline[sid]['disputed_points'] or key not in by_id
                    or by_id[key].get('part') != part or baseline[sid]['items'][key]['points'] for key in keys
                )):
            raise ValueError(f'{sid} 的目标须为同一小问尚未得分且待复核的评分点')
    return probes


def find_answer_gutter(path):
    """Find a largely empty vertical gap with writing on both sides."""
    try:
        with Image.open(path) as image:
            gray = image.convert('L')
            gray.thumbnail((300, 680), Image.Resampling.LANCZOS)
            ink = np.asarray(gray) < 155
    except (OSError, Image.DecompressionBombError):
        return None
    height, width = ink.shape
    if width < 60 or height < 60:
        return None
    ink = ink[round(.09 * height):round(.9 * height)]
    ink = ink[ink.sum(axis=1) < .65 * width]
    if not ink.size:
        return None
    strip = max(2, round(.014 * width))
    flank = round(.16 * width)
    options = []
    for x in range(round(.3 * width), round(.67 * width)):
        left = ink[:, x - flank:x - strip]
        right = ink[:, x + strip:x + flank]
        if np.mean((left.sum(axis=1) >= 3) & (right.sum(axis=1) >= 3)) < .13:
            continue
        middle = np.mean(ink[:, x - strip:x + strip])
        contrast = middle / min(np.mean(left), np.mean(right))
        if contrast <= .25:
            options.append((contrast, abs(x / width - .5), x / width))
    return min(options)[2] if options else None


def propose_crops(baseline, evidence, cards, points, limit):
    parts = {point['part'] for point in points if point.get('part')}
    possible = []
    for sid, row in baseline.items():
        if row['status'] != 'needs_human' or not row['initial_valid'] or sid not in evidence:
            continue
        lines = evidence[sid]
        scoped = scope_by_heading(lines, parts)
        used_bands = {line['band'] for line in lines.values() if substantive_line(line) and line['band']}
        candidates = []
        for part in sorted(parts):
            targets = [p for p in points if p['part'] == part and p['id'] in row['disputed_points']
                       and not row['items'][p['id']]['points']]
            weight = sum(p['points'] for p in targets)
            changed = [line for label, line in scoped.items() if line['part'] and line['band']
                       and line['part'] != lines[label]['part'] and part_matches(part, line['part'])
                       and substantive_line(line) and clear_line(line)]
            if weight >= 3 and len(changed) >= 2:
                candidates.append((weight, len(changed), part, targets, {l['band'] for l in changed}))
        if not candidates:
            continue
        weight, count, part, targets, zones = max(candidates, key=lambda item: item[:3])
        original = Path(row.get('recrop_image') or cards[sid])
        gutter = find_answer_gutter(original)
        left, right = .015, .99
        if gutter is not None and len({p.rstrip('i') for p in parts}) == 2:
            first_part, second_part = sorted({p.rstrip('i') for p in parts})
            if part.rstrip('i') == second_part:
                left = max(left, gutter - .04)
            elif part.rstrip('i') == first_part:
                right = min(right, gutter + .04)
        top, bottom = (BANDS[min(zones) - 1][0], BANDS[max(zones) - 1][1]) if len(used_bands) > 1 else (0, 1)
        if top == 0 and bottom == 1 and left == .015 and right == .99:
            continue
        possible.append((weight, count, sid, {
            'box': [left, top, right, bottom], 'part': part, 'points': [p['id'] for p in targets],
        }))
    possible.sort(key=lambda value: (-value[0], -value[1], value[2]))
    return {sid: probe for _, _, sid, probe in possible[:limit]}


def prompt(question, part, points, candidate_lines=None):
    criteria = {p['id']: {field: p[field] for field in ('evidence', 'alternatives', 'carry')} for p in points}
    if candidate_lines is not None:
        schema = {key: {'state': 'yes/no/unclear', 'lines': [], 'observed': ''} for key in criteria}
        return (
            '根据匿名答卷局部裁片，核对指定小问的评分点。候选行来自首轮识读，有时抄错、属于其他小问或不在裁片内。'
            '只选原图中确实可以逐字核对且属于本小问的候选行，任何数字、符号对不上都不能选。'
            '只有被选行本身足以满足给分条件才填 yes。推导没写完、只列了通式或看不清，填 unclear。'
            '给出的 lines 是候选行编号数组。数学量在 observed 填该行所写的数值，不得改写或补写。'
            '只按模板返回 JSON，不输出总分。\n' + json.dumps(schema, ensure_ascii=False)
            + '\n' + json.dumps({'question': question, 'part': part, 'criteria': criteria,
                                 'candidate_lines': candidate_lines}, ensure_ascii=False)
        )
    schema = {key: {'state': 'yes/no/unclear', 'quote': [], 'observed': ''} for key in criteria}
    return (
        '只看一份匿名数学答卷的局部裁片，核对指定小问的评分点。可能有其他小问或涂改夹在图里。'
        '仅在确定其归属、且笔迹给出完整评分依据时填 yes，逐条照抄实际证据，每条只抄一行。'
        '读不清、证据在裁片外或无法判断归属均填 unclear。不得补写推导。'
        '若证据是数学量，在 observed 填其中的原式或原数值。不输出总分。'
        '只按模板返回 JSON。\n' + json.dumps(schema, ensure_ascii=False)
        + '\n' + json.dumps({'question': question, 'part': part, 'criteria': criteria}, ensure_ascii=False)
    )


def valid_reply(data, keys, candidate_lines=None):
    if candidate_lines is not None:
        return data.keys() == set(keys) and all(
            isinstance(row, dict) and row.get('state') in ('yes', 'no', 'unclear')
            and isinstance(row.get('lines'), list) and len(row['lines']) <= 12
            and all(isinstance(label, str) and label in candidate_lines for label in row['lines'])
            and len(set(row['lines'])) == len(row['lines'])
            and (row['state'] != 'yes' or row['lines'])
            and isinstance(row.get('observed'), str) for row in data.values()
        )
    return data.keys() == set(keys) and all(
        isinstance(row, dict) and row.get('state') in ('yes', 'no', 'unclear')
        and isinstance(row.get('quote'), list) and len(row['quote']) <= 12
        and all(isinstance(q, str) and q.strip() for q in row['quote'])
        and (row['state'] != 'yes' or row['quote'])
        and isinstance(row.get('observed'), str) for row in data.values()
    )


def visible_lines(lines, box):
    bands = {index for index, (top, bottom) in enumerate(BANDS, 1) if max(top, box[1]) < min(bottom, box[3])}
    return {label: line['text'] for label, line in lines.items() if line['band'] in bands and clear_line(line)}


def aligned_quotes(quotes, lines):
    chosen = []
    for quote in quotes:
        normalized = normalize(quote)
        matches = [label for label, text in lines.items()
                   if len(normalized) >= 4 and normalized in normalize(text)]
        if len(matches) != 1 or matches[0] in chosen:
            return []
        chosen.extend(matches)
    return chosen


def confirmed_math(check, observed, quotes):
    forms = (re.split(r'[;；\n]', observed) if check['kind'] == 'number' else [observed])
    forms = [value.strip().removeprefix('=').strip() for value in forms]
    return all(value and any(quotes_math(value, quote) for quote in quotes)
               and compare_math(check['kind'], value, check['expected']) == 'equivalent' for value in forms)


def apply_candidate(row, points, evidence, answers, probe, checks):
    current = {key: {'state': item['state']} for key, item in row['items'].items()}
    accepted = {}
    rejected = {}
    available = visible_lines(evidence, probe['box'])
    for key, answer in answers.items():
        if key not in probe['points'] or answer['state'] != 'yes':
            continue
        if 'lines' in answer:
            proposed = answer['lines']
            labels = proposed if len(set(proposed)) == len(proposed) and all(line in available for line in proposed) else []
            quotes = [available[line] for line in labels]
        else:
            quotes = answer['quote']
            labels = aligned_quotes(quotes, available)
        math = [check for check in checks.values() if check['point'] == key and check.get('kind') not in (None, 'proof')]
        if not labels:
            rejected[key] = 'unmatched_evidence'
        elif math and not all(confirmed_math(check, answer['observed'], quotes) for check in math):
            rejected[key] = 'math_not_confirmed'
        elif not math and len(labels) < 2:
            rejected[key] = 'proof_needs_multiple_lines'
        else:
            current[key] = {'state': 'yes'}
            accepted[key] = labels
    awarded = awarded_points(points, current)
    total = sum(point['points'] for point in points if point['id'] in awarded)
    return {'baseline_total': row['total'], 'candidate_total': total if accepted else row['total'],
            'accepted': accepted, 'rejected': rejected, 'status': row['status'],
            'other_disputed_points': sorted(set(row['disputed_points']) - accepted.keys())}


def collect(out, probes, cards, points, question, baseline, evidence, *, anchored):
    jobs = {}
    candidate_lines = {}
    for sid, probe in probes.items():
        original = Path(baseline[sid].get('recrop_image') or cards[sid])
        cropped = out / 'crops' / f'{sid}.jpg'
        cropped.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(original) as image:
            rect = tuple(round(x * size) for x, size in zip(probe['box'], image.size * 2))
            piece = image.crop(rect).convert('RGB')
            piece.thumbnail((1000, 1100), Image.Resampling.LANCZOS)
            piece.save(cropped, quality=94)
        candidate_lines[sid] = visible_lines(evidence[sid], probe['box']) if anchored else None
        instructions = prompt(question, probe['part'], [p for p in points if p['id'] in probe['points']],
                              candidate_lines[sid])
        jobs[sid] = (([cropped], instructions), [DOUBAO, instructions, sha256(cropped.read_bytes()).hexdigest()])
    run = Run(out)
    answers = run.jobs('read', jobs, run.ark,
                       lambda sid, raw: structured(raw, lambda data: valid_reply(
                           data, probes[sid]['points'], candidate_lines[sid])))
    dump(out / 'local_judgments.json', answers)
    dump(out / 'costs.json', run.costs())
    return answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--probes', type=Path)
    source.add_argument('--auto-probes', action='store_true')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--anchored', action='store_true')
    parser.add_argument('--max-probes', type=int, default=8)
    args = parser.parse_args()
    batch, out = args.batch.resolve(), args.out.resolve()
    control = batch / 'control'
    if out in (batch, control):
        parser.error('试验输出须与基线分开')
    if args.max_probes < 1:
        parser.error('裁片数量上限须为正整数')
    question, rubric = (read_json(batch / f'{name}.json') for name in ('question', 'rubric'))
    points = validate_rubric(question, rubric)
    baseline, evidence, policy = (read_json(control / f'{name}.json')
                                  for name in ('predictions', 'evidence', 'agent_policy'))
    with exclusive_output(out):
        cards = {sid: batch / path for sid, path in read_json(batch / 'cards.json').items()}
        if args.auto_probes and not args.report_only:
            candidates = propose_crops(baseline, evidence, cards, points, args.max_probes)
            dump(out / 'probes.json', candidates)
        else:
            candidates = read_json(args.probes or out / 'probes.json')
        probes = approved_probes(candidates, points, baseline)
        answers = (read_json(out / 'local_judgments.json') if args.report_only
                   else collect(out, probes, cards, points, policy.get('prompt', question['prompt']),
                                baseline, evidence, anchored=args.anchored))
        results = {sid: apply_candidate(baseline[sid], points, evidence[sid], answers.get(sid, {}), probe,
                                        policy['checks']) for sid, probe in probes.items()}
        dump(out / 'comparison.json', results)
        history = read_json(batch / 'historical.json')
        gaps = [(abs(d['baseline_total'] - history[sid]), abs(d['candidate_total'] - history[sid]))
                for sid, d in results.items()]
        cost = sum(stage['yuan'] for stage in read_json(out / 'costs.json').values())
        baseline_cost = sum(stage['yuan'] for stage in read_json(control / 'costs.json').values())
        summary = {'probes': len(probes), 'valid_model_replies': len(answers),
                   'changed': sum(before != after for before, after in (
                       (d['baseline_total'], d['candidate_total']) for d in results.values())),
                   'nearer': sum(before > after for before, after in gaps),
                   'farther': sum(before < after for before, after in gaps),
                   'large_before': sum(before >= 3 for before, _ in gaps),
                   'large_after': sum(after >= 3 for _, after in gaps),
                   'other_disputes_clear_if_candidates_confirmed': sum(
                       bool(d['accepted']) and not d['other_disputed_points'] for d in results.values()),
                   'additional_estimated_yuan': round(cost, 6),
                   'projected_per_response_yuan': round((baseline_cost + cost) / len(baseline), 6)}
        dump(out / 'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
