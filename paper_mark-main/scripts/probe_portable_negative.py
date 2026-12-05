"""Evaluate image-grounded confirmation of previously denied rubric conditions."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from grading_common import read_json
from portable_agent_review import score, substantive_line
from portable_model_api import usage_cost
from portable_scoring import clear_line, normalize, part_matches, validate_rubric
from run_portable_grading import DOUBAO, RATES, Run, dump, exclusive_output, structured

SAFE_REASONS = {'critical_review_required', 'score_unresolved'}
SCREENED_MARKER = re.compile(r'\s*(?:\(\d+(?:i+)?\)|\(i+\))\s*[.。]?', re.I)
LEADING_MARKER = re.compile(r'^(?:(?:解|答|证明)[:：.。]?)?\((\d{1,2}(?:i+)?|i+)\)', re.I)


def selected_checks(row, policy, points):
    if (row['status'] != 'needs_human' or not row['initial_valid']
            or not set(row['reason_codes']) <= SAFE_REASONS):
        return {}
    eligible = {key for task in row['dispute_tasks'] if task['action'] == 'strong_review' for key in task['points']}
    return {name: spec | {'part': points[spec['point']].get('part'),
                          'evidence_parts': points[spec['point']].get('evidence_parts', [])}
            for name, spec in policy['checks'].items()
            if spec['point'] in eligible and row['items'][spec['point']]['state'] == 'no'
            and row['critical_checks'][name]['state'] == 'unclear'}


def prompt(question, checks, lines):
    schema = {name: {'verdict': 'not_attempted/incomplete/evidence_found/unclear',
                     'scope_complete': False, 'lines': [], 'reason': ''} for name in checks}
    visible_lines = {label: {'part': line['part'], 'text': line['text']} for label, line in lines.items()
                     if line['kind'] != 'crossed'}
    return (
        '独立查看匿名卷面的整个题区，只核对表中指定条件，不给分。'
        '不因转写没有某行就判成空白，务必检查原图，包括其他栏、图中文字、涂改附近和底部。'
        'not_attempted 表示该小问整处未作答，单独写小问号可算未作答。'
        'incomplete 表示已找到该小问笔迹，能明确指出实际写了什么和缺少哪个必要步骤，'
        'lines 必须包含原图可核对的候选行编号，不得引用划掉的内容。'
        '看到可能满足条件的证据就填 evidence_found，即使候选行没有抄到。'
        '域外续写、归属、笔迹或证据拿不准时填 unclear，并置 scope_complete=false。'
        'scope_complete 只在原图覆盖整个相关小问并实际检查完所有笔迹时填 true。'
        '严格按模板逐键返回 JSON。\n' + json.dumps(schema, ensure_ascii=False)
        + '\n' + json.dumps({'question': question, 'checks': checks, 'candidate_lines': visible_lines},
                             ensure_ascii=False)
    )


def reply_valid(data, checks, lines):
    return data.keys() == checks.keys() and all(
        isinstance(value, dict) and value.get('verdict') in ('not_attempted', 'incomplete', 'evidence_found', 'unclear')
        and type(value.get('scope_complete')) is bool
        and isinstance(value.get('reason'), str) and bool(value['reason'].strip())
        and isinstance(value.get('lines'), list) and len(value['lines']) <= 12
        and all(isinstance(label, str) and label in lines for label in value['lines'])
        and len(set(value['lines'])) == len(value['lines']) for value in data.values()
    )


def ambiguous_headings(lines):
    labels = set()
    for line in lines.values():
        if not substantive_line(line):
            continue
        text = normalize(line['text'])
        match = LEADING_MARKER.match(text)
        if not match or text[match.end():].startswith(('=', '+', '-', '*', '/', '^')):
            continue
        label = match[1].lower()
        if label in labels:
            return True
        labels.add(label)
    return False


def check_negative(reply, spec, lines, independent_parts):
    verdict = reply['verdict']
    part = spec['part']
    accepted_parts = [part, *spec['evidence_parts']]
    if not reply['scope_complete'] or not part or verdict not in ('not_attempted', 'incomplete'):
        return None
    if verdict == 'incomplete':
        cited = [lines.get(label) for label in reply['lines']]
        # Require located, legible work attributed to an eligible part, not the printed heading.
        if cited and all(line and line['band'] and line['part'] and clear_line(line) and substantive_line(line)
                         and not SCREENED_MARKER.fullmatch(normalize(line['text']))
                         and any(part_matches(allowed, line['part']) for allowed in accepted_parts)
                         for line in cited):
            return 'visible_partial_work'
        return None
    if (any(independent_parts.get(p) != 'blank' for p in accepted_parts)
            or reply['lines'] or ambiguous_headings(lines)):
        return None
    for line in lines.values():
        if line['kind'] == 'crossed' or SCREENED_MARKER.fullmatch(normalize(line['text'])):
            continue
        if (line['kind'] == 'unclear' or substantive_line(line)) and any(
            part_matches(p, line['part']) for p in accepted_parts
        ):
            return None
    return 'corroborated_absence'


def case_result(row, specs, answers, evidence, independent_parts):
    confirmed = {}
    for name, spec in specs.items():
        if name in answers and (proof := check_negative(answers[name], spec, evidence, independent_parts)):
            confirmed[name] = {'point': spec['point'], 'proof': proof}
    remaining = set(row['disputed_points']) - {c['point'] for c in confirmed.values()}
    would_pass = (row['status'] == 'needs_human'
                  and row['reason_codes'] == ['critical_review_required'] and bool(confirmed) and not remaining)
    return {'score': row['total'], 'original_status': row['status'], 'newly_clear_in_probe': would_pass,
            'remaining_disputes': sorted(remaining), 'confirmed': confirmed,
            'evidence_found': sorted(name for name, ans in answers.items() if ans['verdict'] == 'evidence_found')}


def absence_check_targets(rows, specs, answers, evidence):
    """Find where corroborating apparent absence can clear the remaining disputes."""
    selected = set()
    for sid, responses in answers.items():
        if rows[sid]['reason_codes'] != ['critical_review_required']:
            continue
        admitted = specs[sid]
        hypothetical = {part: 'blank' for spec in admitted.values()
                        for part in [spec['part'], *spec['evidence_parts']] if part}
        trial = case_result(rows[sid], admitted, responses, evidence[sid], hypothetical)
        if trial['newly_clear_in_probe'] and any(
            item['proof'] == 'corroborated_absence' for item in trial['confirmed'].values()
        ):
            selected.add(sid)
    return selected


def shadow_prediction(row, points, trial):
    if row.get('agent_mode') != 'shadow' or row.get('official_score') is not None:
        raise ValueError('未得分条件试验只支持影子答卷')
    projected = row | {'negative_condition_evidence': trial['confirmed'],
                       'negative_condition_counterevidence': trial['evidence_found']}
    if row['reason_codes'] != ['critical_review_required'] or not trial['confirmed']:
        return projected
    pending = set(trial['remaining_disputes'])
    states = {key: item['state'] for key, item in row['items'].items()}
    checks = {name: {**check, **({'state': 'no', 'verification': trial['confirmed'][name]['proof']}
                                if name in trial['confirmed'] else {})}
              for name, check in row['critical_checks'].items()}
    projected.update(
        status='auto_graded' if trial['newly_clear_in_probe'] else row['status'],
        reason_codes=[] if trial['newly_clear_in_probe'] else row['reason_codes'],
        critical_checks=checks, disputed_points=sorted(pending),
        dispute_tasks=[task | {'points': sorted(set(task['points']) & pending)} for task in row['dispute_tasks']
                       if set(task['points']) & pending],
        score_bounds={'min': score(points, states | dict.fromkeys(pending, 'no')),
                      'max': score(points, states | dict.fromkeys(pending, 'yes'))},
    )
    return projected


def run_question(source, decisions, out, prior_visual, *, report_only=False, selective_visual=False):
    question, rubric = (read_json(source / f'{name}.json') for name in ('question', 'rubric'))
    points = {p['id']: p for p in validate_rubric(question, rubric)}
    policy, evidence, inputs = (read_json(source / f'{name}.json')
                                for name in ('agent_policy', 'evidence', 'cards'))
    rows = read_json(decisions / 'predictions.json')
    checks = {sid: proposed for sid, row in rows.items() if (proposed := selected_checks(row, policy, points))}
    candidates = {}
    for sid, proposed in checks.items():
        picture = Path(rows[sid].get('recrop_image') or inputs[sid])
        instructions = prompt(policy.get('prompt', question['prompt']), proposed, evidence[sid])
        candidates[sid] = (([picture], instructions), [DOUBAO, instructions, sha256(picture.read_bytes()).hexdigest()])
    with exclusive_output(out):
        if report_only:
            answers = read_json(out / 'model_judgments.json')
        else:
            run = Run(out)
            answers = run.jobs('read', candidates, run.ark, lambda sid, raw: structured(
                raw, lambda data: reply_valid(data, checks[sid], evidence[sid])), attempts=1)
            dump(out / 'model_judgments.json', answers)
            dump(out / 'costs.json', run.costs())
        visual_targets = (absence_check_targets(rows, checks, answers, evidence)
                          if selective_visual else set(rows))
        results = {sid: case_result(row, checks.get(sid, {}), answers.get(sid, {}), evidence.get(sid, {}),
                                    prior_visual.get(sid, {}).get('parts', {}) if sid in visual_targets else {})
                   for sid, row in rows.items()}
        dump(out / 'comparison.json', results)
        dump(out / 'shadow' / 'predictions.json', {
            sid: shadow_prediction(row, list(points.values()), results[sid]) for sid, row in rows.items()
        })
        if selective_visual:
            dump(out / 'visual_targets.json', sorted(visual_targets))
    return results, len(checks), len(answers), visual_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'decisions', 'prior-visual', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--selective-visual', action='store_true', help='只统计需要独立看图确认空白的答卷')
    args = parser.parse_args()
    if args.out.resolve() in (args.source.resolve(), args.decisions.resolve(), args.prior_visual.resolve()):
        parser.error('试验目录须与输入目录分开')
    summary = {}
    results = {}
    for source in sorted(args.source.glob('q[0-9][0-9]')):
        name = source.name
        results[name] = run_question(source, args.decisions / name, args.out / name,
                                     read_json(args.prior_visual / name / 'visual_judgments.json'),
                                     report_only=args.report_only, selective_visual=args.selective_visual)
    visual_usage = 0
    for name, (cases, contacted, valid, visual_targets) in results.items():
        history = read_json(args.source / name / 'historical.json')
        newly = {sid for sid, row in cases.items() if row['newly_clear_in_probe']}
        previously = {sid for sid, row in cases.items() if row['original_status'] == 'auto_graded'}
        costs = [read_json(root / name / 'costs.json') for root in (args.source, args.prior_visual, args.out)]
        if args.selective_visual:
            raw = read_json(args.prior_visual / name / 'read_requests.json')
            attempts = [attempt for sid in visual_targets if sid in raw for attempt in raw[sid]['attempts']]
            costs[1] = {'read': usage_cost(attempts, *RATES['read'])}
        visual_usage += sum(stage['yuan'] for stage in costs[1].values())
        dump(args.out / name / 'shadow' / 'costs.json', {
            f'{arm}/{stage}': cost for arm, stages in zip(('baseline', 'prior_visual', 'negative'), costs)
            for stage, cost in stages.items()
        })
        summary[name] = {
            'responses': len(cases), 'contacted': contacted, 'valid_replies': valid,
            'visual_cases': len(visual_targets),
            'newly_clear': len(newly), 'possible_auto_release': len(newly | previously),
            'new_large_differences': sum(abs(cases[sid]['score'] - history[sid]) >= 3 for sid in newly),
            'evidence_found_conditions': sum(len(row['evidence_found']) for row in cases.values()),
            'accepted_conditions': sum(len(row['confirmed']) for row in cases.values()),
            'additional_estimated_yuan': sum(c['yuan'] for c in costs[-1].values()),
        }
    combined = Counter()
    for counts in summary.values():
        combined.update(counts)
    shared = sum(c['yuan'] for name in results
                 for c in read_json(args.source / name / 'costs.json').values())
    total_yuan = shared + visual_usage + combined['additional_estimated_yuan']
    budget = {'base': round(shared, 6), 'prior_visual': round(visual_usage, 6),
              'new_review': round(combined['additional_estimated_yuan'], 6),
              'combined_per_response': round(total_yuan / combined['responses'], 6)}
    dump(args.out / 'summary.json', {'questions': summary, 'combined': combined, 'projected_usage_yuan': budget})
    print(dict(combined))


if __name__ == '__main__':
    main()
