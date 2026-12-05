"""Run the targeted review stages on a pre-graded shadow batch."""

import argparse
from collections import Counter
from pathlib import Path

from grading_common import read_json
from portable_grading_agent import audit_release
from portable_scoring import validate_rubric
from probe_portable_negative import run_question as run_negative
from probe_portable_positive import run_question as run_positive
from probe_portable_visual import collect as collect_visual
from run_portable_grading import dump, evaluate, exclusive_output, report


def run_question(base, out, *, report_only=False):
    question, rubric = (read_json(base / f'{name}.json') for name in ('question', 'rubric'))
    points = validate_rubric(question, rubric)
    name = base.name
    negative = out / 'negative' / name
    visual = out / 'visual' / name
    positive = out / 'positive' / name
    destination = out / name
    with exclusive_output(destination):
        if not report_only:
            _, _, _, targets = run_negative(base, base, negative, {}, selective_visual=True)
            if targets:
                collect_visual(base, visual, points, question, selected=targets)
            else:
                dump(visual / 'visual_judgments.json', {})
                dump(visual / 'costs.json', {})
        visual_votes = read_json(visual / 'visual_judgments.json')
        _, contacted, valid, targets = run_negative(
            base, base, negative, visual_votes, report_only=True, selective_visual=True)
        base_costs, visual_costs, negative_costs = (read_json(path / 'costs.json')
                                                    for path in (base, visual, negative))
        costs = {f'{stage}/{key}': cost for stage, arm in (
            ('base', base_costs), ('visual', visual_costs), ('negative', negative_costs)
        ) for key, cost in arm.items()}
        dump(negative / 'shadow' / 'costs.json', costs)
        _, rechecked, recheck_valid, costs = run_positive(base, out / 'negative', out / 'positive',
                                                          report_only=report_only)
        rows = read_json(positive / 'shadow' / 'predictions.json')
        baseline = read_json(base / 'predictions.json')
        if rows.keys() != baseline.keys() or any(
            row['agent_mode'] != 'shadow' or row['official_score'] is not None for row in rows.values()
        ):
            raise ValueError('审查结果与影子批次不一致')
        cards_path = base / 'cards.json'
        cards = {sid: cards_path.parent / path for sid, path in read_json(cards_path).items()}
        dump(destination / 'predictions.json', rows)
        dump(destination / 'costs.json', costs)
        report(destination, question, cards, rows, views_dir=base / 'views')
        summary = {
            'responses': len(rows),
            'baseline_status': dict(Counter(row['status'] for row in baseline.values())),
            'guarded_status': dict(Counter(row['status'] for row in rows.values())),
            'negative_contacted': contacted, 'negative_valid': valid,
            'independent_visual_contacted': len(targets), 'independent_visual_valid': len(visual_votes),
            'positive_contacted': rechecked, 'positive_valid': recheck_valid,
            'estimated_usage_yuan': round(sum(stage['yuan'] for stage in costs.values()), 6),
        }
        dump(destination / 'stage_summary.json', summary)
    return summary


def summarize(source, out, *, history_dir=None, human_dir=None, billed_yuan=None):
    totals = {}
    all_baseline, all_rows, all_costs, all_reference, all_human, all_base_costs = {}, {}, {}, {}, {}, {}
    for base in sorted(source.glob('q[0-9][0-9]')):
        name = base.name
        dest = out / name
        totals[name] = read_json(dest / 'stage_summary.json')
        baseline = read_json(base / 'predictions.json')
        rows = read_json(dest / 'predictions.json')
        all_rows.update({f'{name}:{sid}': value for sid, value in rows.items()})
        all_baseline.update({f'{name}:{sid}': value for sid, value in baseline.items()})
        all_costs.update({f'{name}/{stage}': cost for stage, cost in read_json(dest / 'costs.json').items()})
        all_base_costs.update({f'{name}/{stage}': cost for stage, cost in read_json(base / 'costs.json').items()})
        if history_dir:
            history = read_json(history_dir / f'{name}.json')
            all_reference.update({f'{name}:{sid}': value for sid, value in history.items()})
            dump(dest / 'historical_evaluation.json', {
                'base': evaluate(baseline, history, read_json(base / 'costs.json')),
                'guarded': evaluate(rows, history, read_json(dest / 'costs.json')),
            })
        if human_dir and (path := human_dir / f'{name}.json').is_file():
            all_human.update({f'{name}:{sid}': value for sid, value in read_json(path).items()})
    result = {
        'questions': totals,
        'acceptance': audit_release(all_rows, all_human, all_costs, billed_yuan=billed_yuan),
    }
    if history_dir:
        result['historical_comparison'] = {
            'base': evaluate(all_baseline, all_reference, all_base_costs),
            'guarded': evaluate(all_rows, all_reference, all_costs),
        }
    dump(out / 'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--question', help='只运行一个题目录，如 q18')
    mode.add_argument('--summary-only', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--history-dir', type=Path)
    parser.add_argument('--human-dir', type=Path)
    parser.add_argument('--billed-yuan')
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if source == out or source.is_relative_to(out) or out.is_relative_to(source):
        parser.error('试验输出须和基础批次使用不同目录')
    eligible = {path.name: path for path in source.glob('q[0-9][0-9]') if path.is_dir()}
    if not eligible or args.question and args.question not in eligible:
        parser.error('找不到所需的基础题目录')
    if not args.summary_only and any(value is not None for value in (
        args.history_dir, args.human_dir, args.billed_yuan
    )):
        parser.error('历史分、人工确认分和结算金额仅用于 --summary-only')
    if args.summary_only:
        result = summarize(source, out, history_dir=args.history_dir, human_dir=args.human_dir,
                           billed_yuan=args.billed_yuan)
        print(result['acceptance'])
        return
    for name in [args.question] if args.question else sorted(eligible):
        result = run_question(eligible[name], out, report_only=args.report_only)
        print(name, result, flush=True)


if __name__ == '__main__':
    main()
