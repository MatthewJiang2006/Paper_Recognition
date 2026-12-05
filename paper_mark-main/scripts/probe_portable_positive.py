"""Recheck image-reported evidence leads against exact rubric and transcript evidence."""

import argparse
from collections import Counter
from pathlib import Path
import re

from grading_common import read_json
from portable_agent_review import check_conditions, critical_prompt, scope_by_heading, score, task, valid_critical
from portable_scoring import (awarded_points, clear_line, compare_math, line_ids, normalize, part_matches,
                              validate_rubric)
from probe_portable_negative import case_result, shadow_prediction
from run_portable_grading import Run, dump, exclusive_output, models, structured


def select_leads(points, raw_lines, leads, checks):
    points_by_id = {p['id']: p for p in points}
    parts = {p['part'] for p in points if p.get('part')}
    relabeled = scope_by_heading(raw_lines, parts)
    selected, rejected, accepted_lines = {}, {}, {}
    for name, lead in leads.items():
        if lead['verdict'] != 'evidence_found':
            continue
        spec = checks[name]
        point = points_by_id[spec['point']]
        permitted = [point.get('part'), *point.get('evidence_parts', [])]
        labels = lead['lines']
        if not labels or any(not clear_line(raw_lines.get(label)) or not raw_lines[label]['band'] for label in labels):
            rejected[name] = 'missing_clear_located_ink'
        elif any(not relabeled[label]['part'] or not any(
            part_matches(part, relabeled[label]['part']) for part in permitted
        ) for label in labels):
            rejected[name] = 'question_part_disputed'
        else:
            # An existing visual read identified these line IDs. The text reviewer sees exactly those lines.
            selected[name] = spec | {'condition': spec['condition'] + '。该评分点完整给分条件：' + point['evidence']}
            accepted_lines[name] = {label: relabeled[label] for label in labels}
    return selected, rejected, accepted_lines


def recheck_prompt(question, points, selected, evidence):
    pooled = {label: line for lines in evidence.values() for label, line in lines.items()}
    scopes = {name: list(lines) for name, lines in evidence.items()}
    return (critical_prompt(question, selected, points, pooled)
            + '\n每个条件只能引用已由卷面复核定位的原行：' + str(scopes)
            + '。有数值书写必须按原式提取，即使是错值。没有完整推导时不要给正面判断。')


def confirmed_numeric_denial(reply, spec, evidence, references):
    """Check a full, corroborated numerical conclusion even when grouping was added in extraction."""
    if spec.get('kind') != 'number' or reply['state'] != 'no' or len(references) != 1:
        return False
    source = evidence[references[0]]
    if not clear_line(source) or normalize(reply['quote']) != normalize(source['text']):
        return False
    fields = normalize(source['text']).split('=')
    if len(fields) != 2 or not fields[0]:
        return False
    expression = fields[1]
    observed = reply.get('observed', '')
    if compare_math('number', observed, expression) != 'equivalent':
        return False
    # The denominator of an unparenthesized fraction followed by a radical may be read either way.
    alternate, count = re.subn(r'/(\d+)(sqrt(?:\(\d+\)|\d+))', r'/(\1*\2)', expression)
    return count == 1 and all(compare_math('number', form, spec['expected']) == 'different'
                              for form in (expression, alternate))


def checked_leads(policy, points, row, selected, answers, evidence):
    checked = {}
    for name, spec in selected.items():
        if name not in answers:
            continue
        reply = answers[name]
        references = line_ids(reply['line'])
        if not references or set(references) - evidence[name].keys():
            continue
        result = check_conditions({'checks': {name: spec}}, points, row, evidence[name], {name: reply})[name]
        if (result['state'] == 'unclear' and result['line'] and row['items'][spec['point']]['state'] == 'no'
                and confirmed_numeric_denial(reply, spec, evidence[name], references)):
            result.update(state='no', verification='numeric_denial_all_readings')
        # Absence remains a separate visual judgment. Here only wrong, concretely grounded numbers can settle a no.
        if result['state'] == 'no' and policy['checks'][name].get('kind', 'proof') == 'proof':
            continue
        if result['state'] in ('yes', 'no'):
            checked[name] = result
    return checked


def project(row, points, policy, checked, located):
    positive = {}
    negative = {name: {'point': result['point'], 'proof': result.get('verification', 'localized_numeric_mismatch')}
                for name, result in checked.items() if result['state'] == 'no'
                and row['items'][result['point']]['state'] == 'no'}
    pending = set(row['disputed_points']) - {value['point'] for value in negative.values()}
    projected = shadow_prediction(row, points, {
        'confirmed': negative | row.get('negative_condition_evidence', {}),
        'evidence_found': row.get('negative_condition_counterevidence', []),
        'remaining_disputes': sorted(pending),
        'newly_clear_in_probe': row['status'] == 'needs_human' and row['reason_codes'] == ['critical_review_required']
                                and bool(negative) and not pending,
    })
    for name, answer in checked.items():
        key = answer['point']
        required = {check for check, spec in policy['checks'].items() if spec['point'] == key}
        # A new award requires every configured condition to have been reinspected and positively grounded.
        if answer['state'] == 'yes' and required and all(checked.get(check, {}).get('state') == 'yes'
                                                         for check in required):
            positive[key] = [checked[check]['line'] for check in sorted(required)]
    if not positive:
        return projected, positive, negative
    states = {key: item['state'] for key, item in row['items'].items()}
    states.update(dict.fromkeys(positive, 'yes'))
    awarded = awarded_points(points, {key: {'state': state} for key, state in states.items()})
    weights = {point['id']: point['points'] for point in points}
    pending = set(projected['disputed_points']) | positive.keys()
    existing_tasks = [task for task in projected['dispute_tasks']
                      if not set(task['points']) <= positive.keys()]
    recheck_tasks = [
        task('strong_review', {key}, ['positive_recheck_pending'],
             {label for source in labels for label in line_ids(source)}, located)
        for key, labels in positive.items()
    ]
    projected.update(total=sum(weights[key] for key in awarded),
                     status='needs_human',
                     reason_codes=sorted(set(projected['reason_codes']) | {'positive_recheck_pending'}),
                     dispute_tasks=existing_tasks + recheck_tasks,
                     items={key: item | {'state': states[key], 'points': weights[key] if key in awarded else 0}
                            for key, item in row['items'].items()},
                     score_bounds={'min': score(points, states | dict.fromkeys(pending, 'no')),
                                   'max': score(points, states | dict.fromkeys(pending, 'yes'))},
                     disputed_points=sorted(pending))
    return projected, positive, negative


def run_question(source, previous, output, *, report_only=False):
    out = output / source.name
    question, rubric, policy, evidence = (read_json(source / f'{name}.json')
                                         for name in ('question', 'rubric', 'agent_policy', 'evidence'))
    points = validate_rubric(question, rubric)
    leads = read_json(previous / source.name / 'model_judgments.json')
    shadow_path = previous / source.name / 'shadow'
    rows = read_json(shadow_path / 'predictions.json')
    selections, rejections, lines, jobs = {}, {}, {}, {}
    for sid, found in leads.items():
        selections[sid], rejections[sid], lines[sid] = select_leads(points, evidence[sid], found, policy['checks'])
        if selections[sid]:
            prompt = recheck_prompt(policy.get('prompt', question['prompt']), points, selections[sid], lines[sid])
            jobs[sid] = (prompt, [models.GLM, prompt])
    with exclusive_output(out):
        if report_only:
            answers = read_json(out / 'model_judgments.json')
        else:
            run = Run(out)
            answers = run.jobs('first', jobs, run.text, lambda sid, raw: structured(
                raw, lambda data: valid_critical(data, selections[sid])), attempts=1)
            dump(out / 'model_judgments.json', answers)
            dump(out / 'costs.json', run.costs())
        records, predictions = {}, {}
        for sid, row in rows.items():
            checked = checked_leads(policy, points, row, selections.get(sid, {}), answers.get(sid, {}),
                                    lines.get(sid, {}))
            located = {label: line for linked in lines.get(sid, {}).values() for label, line in linked.items()}
            updated, positive, negative = project(row, points, policy, checked, located)
            predictions[sid] = updated
            records[sid] = {'before': row['total'], 'after': updated['total'], 'accepted_awards': positive,
                            'numeric_noncredit': negative, 'checks': checked,
                            'unverifiable': rejections.get(sid, {}), 'status': updated['status']}
        dump(out / 'comparison.json', records)
        shadow_costs = read_json(shadow_path / 'costs.json') | {
            f'positive/{stage}': value for stage, value in read_json(out / 'costs.json').items()}
        dump(out / 'shadow' / 'costs.json', shadow_costs)
        dump(out / 'shadow' / 'predictions.json', predictions)
    return records, len(jobs), len(answers), shadow_costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('source', 'previous', 'out'):
        parser.add_argument(f'--{flag}', type=Path, required=True)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.out.resolve() in (args.source.resolve(), args.previous.resolve()):
        parser.error('试验输出须与输入目录分开')
    data = {source.name: run_question(source, args.previous, args.out, report_only=args.report_only)
            for source in sorted(args.source.glob('q[0-9][0-9]'))}
    counts = Counter()
    cost = 0
    for q, (rows, contacted, valid, costs) in data.items():
        history = read_json(args.source / q / 'historical.json')
        cost += sum(value['yuan'] for value in costs.values())
        counts.update({
            'responses': len(rows), 'contacted': contacted, 'valid_replies': valid,
            'score_changed': sum(r['before'] != r['after'] for r in rows.values()),
            'auto_in_shadow': sum(r['status'] == 'auto_graded' for r in rows.values()),
            'closer': sum(abs(r['after'] - history[sid]) < abs(r['before'] - history[sid])
                          for sid, r in rows.items() if None not in (r['after'], r['before'])),
            'farther': sum(abs(r['after'] - history[sid]) > abs(r['before'] - history[sid])
                           for sid, r in rows.items() if None not in (r['after'], r['before'])),
            'numeric_noncredit': sum(len(r['numeric_noncredit']) for r in rows.values()),
        })
    result = dict(counts) | {'projected_usage_per_response': round(cost / counts['responses'], 6)}
    dump(args.out / 'summary.json', result)
    print(result)


if __name__ == '__main__':
    main()
