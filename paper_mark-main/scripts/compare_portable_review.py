"""Compare both review policies using the same saved readings and model judgments."""

import argparse
from collections import Counter
from pathlib import Path

from grading_common import metrics, read_json
from portable_scoring import finish, validate_rubric
from run_portable_grading import dump, evaluate, report


def candidate_predictions(out):
    def load(name):
        return read_json(out / f'{name}.json')

    question = load('question')
    points = validate_rubric(question, load('rubric'))
    legacy = load('predictions')
    reads = load('evidence')
    first = load('first_judgments')
    reviewed = load('review_judgments')
    rereads = load('reread_evidence')
    new = {}
    for sid, row in legacy.items():
        data = finish(points, reads[sid], first[sid], row['flags'], reviewed.get(sid, {}), rereads[sid],
                      review_policy='new_evidence', initial_valid=row['initial_valid'])
        new[sid] = row | data
    dump(out / 'new_evidence_predictions.json', new)
    return legacy, new


def comparison(legacy, new, history, costs):
    if not legacy or legacy.keys() != new.keys() or legacy.keys() != history.keys():
        raise ValueError('两套预测及历史分必须一一对应')
    result = {}
    baseline_pairs = {sid: row for sid, row in legacy.items() if row['initial_valid']}
    new_pairs = {sid: new[sid] for sid in baseline_pairs}
    for name, rows in (('legacy', legacy), ('new_evidence', new)):
        evaluation = evaluate(rows, history, costs)
        caught = evaluation['total']['large_flagged']
        evaluation['flags_per_caught_large'] = round(evaluation['flagged'] / caught, 2) if caught else None
        evaluation['yuan_per_caught_large'] = round(evaluation['estimated_yuan'] / caught, 4) if caught else None
        result[name] = evaluation
    delta = Counter()
    for sid in baseline_pairs:
        old_error = abs(legacy[sid]['total'] - history[sid])
        new_error = abs(new[sid]['total'] - history[sid])
        if old_error != new_error:
            delta['closer' if new_error < old_error else 'farther'] += 1
    fallbacks = {sid: legacy[sid] for sid in legacy if sid not in baseline_pairs}
    if any(row['total'] != new[sid]['total'] for sid, row in fallbacks.items()):
        raise ValueError('初评失败补判的规则必须一致')
    result['fallback'] = metrics(fallbacks, history, 'total') if fallbacks else {'n': 0}
    result['changes'] = {
        'score_changed': sum(legacy[sid]['total'] != new[sid]['total'] for sid in baseline_pairs),
        'closer': delta['closer'], 'farther': delta['farther'],
        'points_held': sum(item.get('review_decision', '').startswith('复核未提供')
                           for row in new_pairs.values() for item in row['items'].values()),
        'points_with_new_evidence': sum(item.get('review_decision', '').startswith(('复核引用', '同一区段'))
                                        for row in new_pairs.values() for item in row['items'].values()),
    }
    old_stats = result['legacy']['valid_initial_pairs']
    new_stats = result['new_evidence']['valid_initial_pairs']
    result['promote'] = bool(new_stats and new_stats['total']['large_errors'] < old_stats['total']['large_errors']
                             and sum(abs(row['total'] - history[sid]) for sid, row in new_pairs.items())
                             <= sum(abs(row['total'] - history[sid]) for sid, row in baseline_pairs.items()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--questions', nargs='+', default=['16', '17', '18', '19'])
    args = parser.parse_args()
    root = args.out.resolve()
    outputs = {question: root / f'q{question}' for question in args.questions}
    # Record predictions for all questions before reading any historical grades.
    runs = {question: candidate_predictions(out) for question, out in outputs.items()}
    results = {}
    all_old, all_new, all_history, all_costs = {}, {}, {}, {}
    for question, out in outputs.items():
        old, new = runs[question]
        history = read_json(out / 'historical.json')
        costs = read_json(out / 'costs.json')
        results[question] = comparison(old, new, history, costs)
        report(out, read_json(out / 'question.json'), read_json(out / 'cards.json'), new, history,
               filename='new_evidence_report.html')
        all_old.update({f'{question}:{sid}': row for sid, row in old.items()})
        all_new.update({f'{question}:{sid}': row for sid, row in new.items()})
        all_history.update({f'{question}:{sid}': value for sid, value in history.items()})
        all_costs.update({f'{question}:{stage}': cost for stage, cost in costs.items()})
    combined = comparison(all_old, all_new, all_history, all_costs)
    dump(root / 'comparison.json', {'questions': results, 'combined': combined})
    print(combined, flush=True)


if __name__ == '__main__':
    main()
