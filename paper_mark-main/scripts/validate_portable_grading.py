"""Blind acceptance run using existing frozen rubrics and newly sampled answer cards."""

import argparse
import random
from pathlib import Path

from run_portable_grading import Run, dump, evaluate, exclusive_output, grade, report
from run_subjective_grading import RUNS, Trial, read_json

SOURCE = RUNS / 'subjective_pilot'
TARGET = RUNS / 'portable_grading'


def import_frozen(frozen):
    config = frozen['config']
    full = config['reference']
    question = {'max': config['max'], 'prompt': full, 'answer': '\n'.join(
        f'{part} {name}。{rule}' for part, group in config['parts'].items() for name, _, rule in group
    )}
    criteria = []
    for part, group in config['parts'].items():
        for index, (name, _, rule) in enumerate(group, 1):
            key = f'{part}.{index}'
            criteria.append({
                'id': key, 'part': part, 'name': name, 'points': frozen['points'][key],
                'evidence': rule, 'alternatives': '接受此点条件所允许的实质等价推导和明确写出的等值结果。',
                'carry': '按本点证据判断。其所需前提须有卷面证据，题设可直接使用。可独立成立的结论独立给分。'
                         '沿用前错仅在本点给分条件允许且后续确实有效时给分。',
                'requires': [],
            })
    return question, {
        'question': question, 'criteria': criteria, 'status': 'frozen',
        'calibration': {'sample_count': len(frozen['sample_ids']), 'candidate_count': frozen['candidate_count'],
                        'equivalent_count': frozen['equivalent_count'], 'equivalent_ranges': frozen['equivalent_ranges']},
    }


def used_ids(question):
    prior = SOURCE / f'q{question}'
    used = set().union(*read_json(prior / 'samples.json')['groups'].values())
    for sample in (RUNS / 'subjective_low_cost' / 'fresh' / 'glm' / f'q{question}' / 'samples.json',
                   TARGET / f'q{question}' / 'sample.json'):
        if sample.is_file():
            used.update(read_json(sample))
    if question == '16':
        sample = RUNS / 'q16_trial' / 'samples.json'
        if sample.is_file():
            used.update(row['id'] for rows in read_json(sample).values() if isinstance(rows, list)
                        for row in rows if isinstance(row, dict) and 'id' in row)
    return used


def pilot(questions, count, target=TARGET, *, review_policy='legacy', extra_exclude=()):
    for question_id in questions:
        out = target / f'q{question_id}'
        trial = Trial(question_id, out / 'source')
        prior = SOURCE / f'q{question_id}'
        question, rubric = import_frozen(read_json(prior / 'rubric.json'))
        dump(out / 'question.json', question)
        dump(out / 'rubric.json', rubric)
        used = set().union(*read_json(prior / 'samples.json')['groups'].values())
        other = RUNS / 'subjective_low_cost' / 'fresh' / 'glm' / f'q{question_id}' / 'samples.json'
        if other.is_file():
            used.update(read_json(other))
        if target != TARGET:
            used = used_ids(question_id)
        for previous in extra_exclude:
            if (sample_path := previous / f'q{question_id}' / 'sample.json').is_file():
                used.update(read_json(sample_path))
        sample = out / 'sample.json'
        if not sample.exists():
            eligible = [sid for sid in sorted(trial.workbook(ids_only=True), key=int)
                        if sid not in used and trial.source(sid).is_file()]
            seed = 2026112400 if target == TARGET else 2026112450
            dump(sample, random.Random(seed + int(question_id)).sample(eligible, count))
        ids = read_json(sample)
        if len(ids) != count or len(set(ids)) != count or set(ids) & used:
            raise ValueError('盲测样本与旧样本重叠或数量有误')
        cards = {sid: str(trial.views(sid)[0]) for sid in ids}
        dump(out / 'cards.json', cards)
        run = Run(out)
        with exclusive_output(out):
            predictions = grade(question, rubric, cards, run, review_policy=review_policy)
        historical = trial.workbook(set(predictions))
        dump(out / 'historical.json', historical)
        summary = evaluate(predictions, historical, run.costs())
        dump(out / 'evaluation.json', summary)
        report(out, question, cards, predictions, historical)
        print(question_id, summary, flush=True)


def summarize(questions, target=TARGET):
    per_question = {}
    all_predictions, all_history, all_costs = {}, {}, {}
    for question_id in questions:
        out = target / f'q{question_id}'
        trial = Trial(question_id, out / 'source')
        predictions = read_json(out / 'predictions.json')
        first = read_json(out / 'first_judgments.json')
        for sid, row in predictions.items():
            if 'initial_valid' not in row:
                row['initial_valid'] = not any(point['reason'] == '首轮评分未形成有效回复'
                                               for point in first[sid].values())
        history = trial.workbook(set(predictions))
        costs = read_json(out / 'costs.json')
        evaluation = evaluate(predictions, history, costs)
        dump(out / 'predictions.json', predictions)
        dump(out / 'historical.json', history)
        dump(out / 'evaluation.json', evaluation)
        report(out, read_json(out / 'question.json'), read_json(out / 'cards.json'), predictions, history)
        per_question[question_id] = evaluation
        all_predictions.update({f'{question_id}:{sid}': row for sid, row in predictions.items()})
        all_history.update({f'{question_id}:{sid}': score for sid, score in history.items()})
        all_costs.update({f'{question_id}:{stage}': cost for stage, cost in costs.items()})
    summary = {'questions': per_question, 'combined': evaluate(all_predictions, all_history, all_costs)}
    dump(target / 'summary.json', summary)
    print(summary['combined'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', nargs='+', default=['16', '17', '18', '19'])
    parser.add_argument('--count', type=int, default=8)
    parser.add_argument('--report-only', action='store_true', help='从已有结果生成报告，不请求模型')
    parser.add_argument('--out', type=Path, default=TARGET)
    args = parser.parse_args()
    if len(args.questions) != len(set(args.questions)) or args.count < 1:
        parser.error('请提供互不重复的题号与正样本数')
    if not args.report_only:
        pilot(args.questions, args.count, args.out.resolve())
    summarize(args.questions, args.out.resolve())


if __name__ == '__main__':
    main()
