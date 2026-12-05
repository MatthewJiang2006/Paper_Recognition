"""Pair small-question localization against an existing shadow batch."""

import argparse
from pathlib import Path

from grading_common import read_json
from portable_agent_review import load_policy, scope_by_heading
from portable_model_api import usage_cost
from portable_scoring import validate_rubric
from run_portable_grading import RATES, Run, dump, evaluate, exclusive_output, grade, report, scan_sources

READ_STAGES = ('read', 'read_retry', 'expanded_read', 'coverage_read')


def changed_scopes(evidence, parts):
    changes = {}
    for sid, lines in evidence.items():
        proposed = scope_by_heading(lines, parts)
        diff = {label: {'original': line['part'], 'scoped': proposed[label]['part']}
                for label, line in lines.items() if line['part'] != proposed[label]['part']}
        if diff:
            changes[sid] = diff
    return changes


def verify_paired_evidence(original, candidate, changes):
    if candidate.keys() != changes.keys():
        raise ValueError('重定位结果与受影响答卷不一致')
    for sid, edits in changes.items():
        if not edits or original[sid].keys() != candidate[sid].keys():
            raise ValueError(f'{sid} 的对照改变了转写行清单')
        for label, line in original[sid].items():
            expected = line
            if label in edits:
                edit = edits[label]
                if edit['original'] != line['part'] or edit['scoped'] == line['part']:
                    raise ValueError(f'{sid} 的 {label} 原始归属与冻结记录不符')
                expected = line | {'part': edit['scoped']}
            if candidate[sid][label] != expected:
                raise ValueError(f'{sid} 的 {label} 对照改变了小问归属以外的证据')
        if edits.keys() - original[sid].keys():
            raise ValueError(f'{sid} 的重定位记录包含不存在的行')


def pair_metrics(control, candidate, affected, history, baseline_cost, treatment_cost):
    if control.keys() != candidate.keys() or control.keys() != history.keys():
        raise ValueError('基线、对照和历史成绩须覆盖同一批答卷')
    pairs = {}
    for sid in affected:
        old, new = control[sid], candidate[sid]
        scores = (old['total'], new['total'])
        gaps = [abs(value - history[sid]) if value is not None else None for value in scores]
        pairs[sid] = {'control_score': scores[0], 'candidate_score': scores[1], 'historical': history[sid],
                      'control_gap': gaps[0], 'candidate_gap': gaps[1],
                      'control_status': old['status'], 'candidate_status': new['status'],
                      'control_initial_valid': old['initial_valid'], 'candidate_initial_valid': new['initial_valid']}
    comparable = [p for p in pairs.values() if p['control_initial_valid'] and p['candidate_initial_valid']
                  and p['control_gap'] is not None and p['candidate_gap'] is not None]
    return {
        'control': evaluate(control, history, baseline_cost),
        'candidate': evaluate(candidate, history, treatment_cost),
        'affected_pairs': pairs,
        'affected_with_two_valid_initials': len(comparable),
        'large_differences_fixed': sum(p['control_gap'] >= 3 > p['candidate_gap'] for p in comparable),
        'large_differences_introduced': sum(p['candidate_gap'] >= 3 > p['control_gap'] for p in comparable),
    }


def run_pair(batch, policy_bundle, *, report_only=False, history_path=None):
    control_path, treatment_path = batch / 'control', batch / 'scope'
    cards_path = batch / 'cards.json'
    cards = {sid: cards_path.parent / path for sid, path in read_json(cards_path).items()}
    question, rubric = (read_json(batch / f'{name}.json') for name in ('question', 'rubric'))
    points = validate_rubric(question, rubric)
    policy = load_policy(policy_bundle, question, points)
    if read_json(control_path / 'agent_policy.json') != policy:
        raise ValueError('对照须沿用同版本细则和关键条件')
    control = read_json(control_path / 'predictions.json')
    source_evidence = read_json(control_path / 'evidence.json')
    recorded = treatment_path / 'part_scope_changes.json'
    changes = (read_json(recorded) if report_only and recorded.is_file()
               else changed_scopes(source_evidence, {p['part'] for p in points if p.get('part')}))
    selected = {sid: cards[sid] for sid in changes}
    sources_path = batch / 'scan_sources.json'
    sources = ({sid: item for sid, item in scan_sources(read_json(sources_path), batch, cards).items()
                if sid in selected} if sources_path.is_file() else None)
    if selected and not report_only:
        with exclusive_output(treatment_path):
            run = Run(treatment_path, reference=control_path, reuse_only=READ_STAGES)
            grade(question, rubric, selected, run, agent_mode='shadow', agent_policy=policy, sources=sources,
                  scope_headings=True)
            dump(treatment_path / 'additional_costs.json', run.additional_costs())
    treated = read_json(treatment_path / 'predictions.json') if selected else {}
    if selected:
        if treated.keys() != changes.keys() or read_json(recorded) != changes:
            raise ValueError('对照重定位与预登记不一致')
        verify_paired_evidence(source_evidence, read_json(treatment_path / 'evidence.json'), changes)
    candidate = control | treated
    if any(row['official_score'] is not None or row['agent_mode'] != 'shadow' for row in candidate.values()):
        raise ValueError('对照只接受影子结果')
    dump(batch / 'scope_predictions.json', candidate)
    dump(batch / 'predeclared_scope_changes.json', changes)
    if history_path is None:
        return {'responses': len(candidate), 'affected': len(changes)}

    history = read_json(history_path)
    baseline_cost = read_json(control_path / 'costs.json')
    if selected:
        original_requests = {stage: read_json(control_path / f'{stage}_requests.json')
                             for stage in baseline_cost
                             if (control_path / f'{stage}_requests.json').is_file()}
        replacement = read_json(treatment_path / 'costs.json')
        # The projected arm reuses all baseline vision reads and keeps costs for unmodified cards.
        projected = {}
        for stage, cost in baseline_cost.items():
            if stage in READ_STAGES or stage not in original_requests:
                projected[stage] = cost
                continue
            unchanged = [reply for key, job in original_requests[stage].items()
                         if key.split(':', 1)[0].split('-', 1)[0] not in selected for reply in job['attempts']]
            projected[f'{stage}_unchanged'] = usage_cost(unchanged, *RATES[stage])
        projected.update({f'{stage}_scoped': cost for stage, cost in replacement.items() if stage not in READ_STAGES})
    else:
        projected = baseline_cost
    result = pair_metrics(control, candidate, changes, history, baseline_cost, projected)
    result['additional_costs'] = read_json(treatment_path / 'additional_costs.json') if selected else {}
    dump(batch / 'comparison.json', result)
    report(control_path, question, cards, control, history)
    if selected:
        report(treatment_path, question, selected, treated, history)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True, type=Path)
    parser.add_argument('--policy', required=True, type=Path)
    parser.add_argument('--history', type=Path)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    result = run_pair(args.batch.resolve(), read_json(args.policy), report_only=args.report_only,
                      history_path=args.history)
    print({k: v for k, v in result.items() if k not in ('control', 'candidate', 'affected_pairs')})


if __name__ == '__main__':
    main()
