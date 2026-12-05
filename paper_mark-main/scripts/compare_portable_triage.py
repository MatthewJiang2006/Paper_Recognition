"""Run the targeted review workflow against a frozen full-review control sample."""

import argparse
from pathlib import Path

from grading_common import read_json
from run_portable_grading import Run, dump, evaluate, exclusive_output, grade, report


def run_candidate(control, out, *, triage='by_impact'):
    question = read_json(control / 'question.json')
    rubric = read_json(control / 'rubric.json')
    cards = read_json(control / 'cards.json')
    with exclusive_output(out):
        run = Run(out, reference=control)
        candidate = grade(question, rubric, cards, run, review_policy='new_evidence', triage=triage)
        dump(out / 'additional_trial_costs.json', run.additional_costs())
        dump(out / 'shared_requests.json', run.shared_requests)
        dump(out / 'sample.json', read_json(control / 'sample.json'))
        history = read_json(control / 'historical.json')
        report(out, question, cards, candidate, history)


def arm(path):
    predictions = read_json(path / 'predictions.json')
    rereads = read_json(path / 'reread_evidence.json')
    for sid, row in predictions.items():
        row.setdefault('reread_returned', len({entry['band'] for entry in rereads[sid].values()}))
    return predictions, read_json(path / 'costs.json')


def comparison(control, candidate, history, control_costs, candidate_costs):
    if control.keys() != candidate.keys() or control.keys() != history.keys():
        raise ValueError('验收样本须一一对应')
    fields = ('initial', 'initial_valid')
    if any(control[sid][field] != candidate[sid][field] for sid in control for field in fields):
        raise ValueError('两套流程必须使用同一初评')
    valid = {sid for sid, row in control.items() if row['initial_valid']}
    initial_large = {sid for sid in valid if abs(control[sid]['initial'] - history[sid]) >= 3}
    scores = {}
    for name, rows, costs in (('control', control, control_costs), ('targeted', candidate, candidate_costs)):
        checked = {sid for sid, row in rows.items() if row['reviewed'] or row['reread_returned']}
        evaluation = evaluate(rows, history, costs)
        evaluation.update(paid_checked=len(checked),
                          initial_large_count=len(initial_large),
                          initial_large_paid_checked=len(initial_large & checked),
                          initial_large_flagged=sum(bool(rows[sid]['flags']) for sid in initial_large),
                          new_reading_responses=sum(bool(row.get('new_evidence_points')) for row in rows.values()),
                          score_changed_responses=sum(row['initial'] != row['total'] for row in rows.values()),
                          review_requests=costs.get('review', {}).get('requests', 0),
                          reread_requests=costs.get('reread', {}).get('requests', 0))
        scores[name] = evaluation
    old, new = scores['control'], scores['targeted']
    old_valid, new_valid = old['valid_initial_pairs'], new['valid_initial_pairs']
    cost_control = old['review_requests'] + old['reread_requests']
    cost_candidate = new['review_requests'] + new['reread_requests']
    scores['gate'] = {
        'fewer_requests': cost_candidate < cost_control,
        'initial_large_coverage_kept': new['initial_large_paid_checked'] >= old['initial_large_paid_checked'],
        'no_more_large_errors': bool(old_valid and new_valid
                                     and new_valid['total']['large_errors'] <= old_valid['total']['large_errors']),
        'mean_error_not_higher': bool(valid and sum(abs(candidate[sid]['total'] - history[sid]) for sid in valid)
                                      <= sum(abs(control[sid]['total'] - history[sid]) for sid in valid)),
        'cost_not_higher': new['estimated_yuan'] <= old['estimated_yuan'],
    }
    scores['promote'] = all(scores['gate'].values())
    return scores


def summarize(root, questions):
    all_control, all_candidate, all_history, all_old_cost, all_new_cost = {}, {}, {}, {}, {}
    results = {}
    additional = 0
    for question in questions:
        name = f'q{question}'
        control = root / 'control' / name
        candidate = root / 'targeted' / name
        old, old_cost = arm(control)
        new, new_cost = arm(candidate)
        if read_json(control / 'first_judgments.json') != read_json(candidate / 'first_judgments.json'):
            raise ValueError('初评回复不一致')
        history = read_json(control / 'historical.json')
        results[question] = comparison(old, new, history, old_cost, new_cost)
        additional += sum(stage['yuan'] for stage in read_json(candidate / 'additional_trial_costs.json').values())
        all_control.update({f'{name}:{sid}': item for sid, item in old.items()})
        all_candidate.update({f'{name}:{sid}': item for sid, item in new.items()})
        all_history.update({f'{name}:{sid}': item for sid, item in history.items()})
        for totals, costs in ((all_old_cost, old_cost), (all_new_cost, new_cost)):
            for stage, item in costs.items():
                total = totals.setdefault(stage, {'requests': 0, 'yuan': 0})
                total['requests'] += item['requests']
                total['yuan'] += item['yuan']
    combined = comparison(all_control, all_candidate, all_history, all_old_cost, all_new_cost)
    combined['experiment_yuan'] = round(combined['control']['estimated_yuan'] + additional, 6)
    dump(root / 'comparison.json', {'questions': results, 'combined': combined})
    print(combined, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--questions', nargs='+', default=['16', '17', '18', '19'])
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--triage', choices=('by_impact', 'grouped'), default='by_impact')
    args = parser.parse_args()
    root = args.out.resolve()
    if not args.report_only:
        for question in args.questions:
            name = f'q{question}'
            run_candidate(root / 'control' / name, root / 'targeted' / name, triage=args.triage)
    summarize(root, args.questions)


if __name__ == '__main__':
    main()
