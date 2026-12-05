"""Compare visually inspected blank parts and a low-cost direct-image grading pass."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from grading_common import read_json
from portable_agent_review import check_conditions, scope_by_heading
from portable_scoring import awarded_points, clear_line, normalize, part_matches, validate_rubric
from run_portable_grading import DOUBAO, Run, dump, exclusive_output, structured


def hypothetical_blank_release(row, points, blank_parts):
    """Remove only a critical-condition hold whose points are already denied."""
    if row['reason_codes'] != ['critical_review_required'] or not row['dispute_tasks']:
        return False
    eligible = {point['id'] for point in points if point.get('part') in blank_parts
                and not set(point.get('evidence_parts', ())) - set(blank_parts)
                and row['items'].get(point['id'], {}).get('state') == 'no'}
    return all(task['action'] == 'strong_review' and set(task['points']) <= eligible
               for task in row['dispute_tasks'])


def prompt(question, points):
    criteria = {p['id']: {field: p[field] for field in ('part', 'evidence', 'alternatives', 'carry')}
                for p in points}
    parts = {p['part']: 'blank/attempted/unclear' for p in points if p.get('part')}
    template = {'parts': parts, 'points': {
        key: {'state': 'yes/no/unclear', 'quote': '', 'band': 0} for key in criteria
    }}
    return (
        '独立看一份匿名数学答卷。第一图是整题，后三图是上中下三区。判断每个小问是否有作答。'
        '单独写了题号或小问号、其余确实空白时填 blank；字迹难以辨认，或无法确定小问归属，填 unclear。'
        '标出实际出现的作答，即使是错的。按细则逐点评分，不给总分。'
        'yes 须摘录该生实际笔迹，band 为证据所在区段 1、2 或 3。'
        'no 表示完整查看后确定未满足，拿不准就填 unclear。不要用题干和参考解补写学生的过程。'
        '只输出 JSON，严格保留 parts 和 points 及其中各键。\n'
        + json.dumps(template, ensure_ascii=False)
        + '\n' + json.dumps({'question': question, 'criteria': criteria}, ensure_ascii=False)
    )


def valid_reply(data, points):
    parts, items = data.get('parts'), data.get('points')
    expected_parts = {point['part'] for point in points if point.get('part')}
    if not isinstance(parts, dict) or parts.keys() != expected_parts or any(
        state not in ('blank', 'attempted', 'unclear') for state in parts.values()
    ):
        return False
    if not isinstance(items, dict) or items.keys() != {p['id'] for p in points}:
        return False
    return all(isinstance(item, dict) and item.get('state') in ('yes', 'no', 'unclear')
               and isinstance(item.get('quote'), str) and type(item.get('band')) is int
               and 0 <= item['band'] <= 3
               and (item['state'] != 'yes' or item['quote'].strip() and item['band'])
               for item in items.values())


def score(points, judgments):
    credited = awarded_points(points, judgments)
    return sum(point['points'] for point in points if point['id'] in credited)


def compare_scopes(source, points, baseline, evidence):
    policy = read_json(source / 'agent_policy.json')
    replies = read_json(source / 'critical_judgments.json')
    parts = {point['part'] for point in points if point.get('part')}
    records = {}
    for sid, lines in evidence.items():
        if sid not in replies:
            continue
        relabeled = scope_by_heading(lines, parts)
        changed = {key: {'from': line['part'], 'to': relabeled[key]['part']}
                   for key, line in lines.items() if line['part'] != relabeled[key]['part']}
        if changed:
            before = check_conditions(policy, points, baseline[sid], lines, replies[sid])
            after = check_conditions(policy, points, baseline[sid], relabeled, replies[sid])
            records[sid] = {'relabeled_lines': changed, 'critical_changes': {
                key: {'from': check['state'], 'to': after[key]['state']}
                for key, check in before.items() if check['state'] != after[key]['state']
            }}
    return records


def collect(source, out, points, question, *, selected=None):
    cards = read_json(source / 'cards.json')
    if selected is not None and set(selected) - cards.keys():
        raise ValueError('独立看图清单含批次外的答卷')
    baseline = read_json(source / 'predictions.json')
    instructions = prompt(question, points)
    jobs = {}
    for sid, path in cards.items():
        if selected is not None and sid not in selected:
            continue
        primary = Path(path)
        views = [source / 'views' / sid / f'{band}.jpg' for band in (1, 2, 3)]
        if recrop := baseline[sid].get('recrop_image'):
            primary = Path(recrop)
            views = [primary.parent / 'views' / sid / f'{band}.jpg' for band in (1, 2, 3)]
        images = [primary, *views]
        jobs[sid] = ((images, instructions), [DOUBAO, instructions,
                     *(sha256(image.read_bytes()).hexdigest() for image in images)])
    with exclusive_output(out):
        run = Run(out)
        replies = run.jobs('read', jobs, run.ark,
                           lambda _, reply: structured(reply, lambda value: valid_reply(value, points)))
        dump(out / 'visual_judgments.json', replies)
        dump(out / 'costs.json', run.costs())
    return replies


def grounded_agreement(original, visual, points, evidence):
    if not original['initial_valid'] or original['status'] == 'needs_rescan' or (
        set(original['reason_codes']) & {'read_coverage_gap', 'read_unavailable'}
    ):
        return False
    for point in points:
        key = point['id']
        initial = original['items'].get(key, {})
        second = visual['points'][key]
        if initial.get('state') != second['state'] or second['state'] == 'unclear':
            return False
        if second['state'] == 'yes':
            quote = normalize(second['quote'])
            parts = [point.get('part'), *point.get('evidence_parts', ())]
            if len(quote) < 3 or not any(
                row['band'] == second['band'] and clear_line(row)
                and any(part_matches(part, row.get('part')) for part in parts)
                and quote in normalize(row['text']) for row in evidence.values()
            ):
                return False
    return True


def compare(baseline, replies, inspected, points, history, evidence):
    results = {}
    for sid, original in baseline.items():
        visual = replies.get(sid)
        blanks = inspected.get(sid, ())
        same = False
        if visual and original['initial_valid'] and original['status'] != 'needs_rescan':
            same = all(original['items'].get(key, {}).get('state') == item['state']
                       and item['state'] in ('yes', 'no') for key, item in visual['points'].items())
        results[sid] = {
            'historical': history[sid],
            'baseline': original['total'],
            'baseline_pass': original['status'] == 'auto_graded',
            'inspected_blank_parts': blanks,
            'blank_counterfactual_pass': hypothetical_blank_release(original, points, blanks),
            'visual_score': score(points, visual['points']) if visual else None,
            'visual_has_unclear_points': any(item['state'] == 'unclear' for item in visual['points'].values())
                                         if visual else None,
            'all_point_states_agree': same,
            'grounded_point_agreement': bool(visual and grounded_agreement(
                original, visual, points, evidence.get(sid, {})
            )),
            'visual_blank_parts': sorted(part for part, state in visual['parts'].items() if state == 'blank')
                                  if visual else [],
        }
    return results


def summarize(results):
    def error(row, field):
        return abs(row[field] - row['historical'])

    blank = [row for row in results if row['blank_counterfactual_pass']]
    visual = [row for row in results if row['visual_score'] is not None]
    agreed = [row for row in results if row['all_point_states_agree']]
    grounded = [row for row in results if row['grounded_point_agreement']]
    return {
        'responses': len(results),
        'baseline_pass': sum(row['baseline_pass'] for row in results),
        'additional_pass_if_blanks_confirmed': len(blank),
        'large_differences_among_additional_passes': sum(error(row, 'baseline') >= 3 for row in blank),
        'visual_valid': len(visual),
        'visual_large_differences': sum(error(row, 'visual_score') >= 3 for row in visual),
        'baseline_large_differences_on_same_responses': sum(error(row, 'baseline') >= 3 for row in visual),
        'large_differences_fixed_by_visual': sum(error(row, 'baseline') >= 3 > error(row, 'visual_score')
                                                 for row in visual),
        'large_differences_introduced_by_visual': sum(error(row, 'visual_score') >= 3 > error(row, 'baseline')
                                                      for row in visual),
        'visual_point_agreement': len(agreed),
        'large_differences_when_points_agree': sum(error(row, 'baseline') >= 3 for row in agreed),
        'grounded_agreement': len(grounded),
        'large_differences_in_grounded_agreement': sum(error(row, 'baseline') >= 3 for row in grounded),
        'blank_label_matches': sum(len(set(row['inspected_blank_parts']) & set(row['visual_blank_parts']))
                                   for row in visual),
        'visual_blank_labels': sum(len(row['visual_blank_parts']) for row in visual),
        'inspected_blank_labels': sum(len(row['inspected_blank_parts']) for row in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--inspect', required=True, type=Path)
    parser.add_argument('--decisions', type=Path, help='可选的同批更新版影子判定目录')
    parser.add_argument('--scope-audit', nargs='+', default=[], help='试验按显式小问标题重定位的题号')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--blank-only', action='store_true')
    mode.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        parser.error('试验输出须与基线目录分开')
    names = read_json(args.inspect)
    inputs = {}
    for name, inspected in names.items():
        source = args.source / name
        question, rubric = (read_json(source / f'{file}.json') for file in ('question', 'rubric'))
        points = validate_rubric(question, rubric)
        out = args.out / name
        if args.blank_only:
            replies = {}
        elif args.report_only:
            replies = read_json(out / 'visual_judgments.json')
        else:
            replies = collect(source, out, points, question)
        inputs[name] = (source, out, points, replies, inspected)
    counts = Counter()
    question_counts = {}
    for name, (source, out, points, replies, inspected) in inputs.items():
        baseline = read_json(((args.decisions / name) if args.decisions else source) / 'predictions.json')
        history = read_json(source / 'historical.json')
        evidence = read_json(source / 'evidence.json')
        if baseline.keys() != history.keys() or replies.keys() - baseline.keys():
            parser.error(f'{name} 的试验记录与基线批次不一致')
        results = compare(baseline, replies, inspected, points, history, evidence)
        dump(out / 'comparison.json', results)
        question_counts[name] = summarize(list(results.values()))
        if name in args.scope_audit:
            scopes = compare_scopes(source, points, baseline, evidence)
            dump(out / 'part_scope_audit.json', scopes)
            question_counts[name].update({
                'scope_audit_changed_responses': len(scopes),
                'scope_audit_changed_conditions': sum(len(row['critical_changes']) for row in scopes.values()),
            })
        counts.update(question_counts[name])
    if not args.blank_only:
        counts['additional_estimated_yuan'] = round(sum(
            cost['yuan'] for _, out, _, _, _ in inputs.values()
            for cost in read_json(out / 'costs.json').values()), 6)
    dump(args.out / ('blank_summary.json' if args.blank_only else 'summary.json'), {
        'questions': question_counts, 'combined': counts,
    })
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
