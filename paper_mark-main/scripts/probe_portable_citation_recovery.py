"""Recheck would-be awards discarded because the transcript put the source in another part."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from grading_common import BANDS, read_json
from portable_agent_review import critical_citation
from portable_scoring import validate_rubric
from probe_portable_spatial import apply_candidate, collect, find_answer_gutter
from run_portable_grading import dump, exclusive_output


def propose(points, rows, first, lines, cards, limit):
    options = []
    for sid, row in rows.items():
        if (row['status'] != 'needs_human' or not row['initial_valid']
                or set(row['reason_codes']) & {'read_coverage_gap', 'suspected_crop_cutoff'}):
            continue
        evidence = lines.get(sid, {})
        printed_parts = sorted({line['part'] for line in evidence.values() if line['part']})
        found = defaultdict(list)
        for point in points:
            key = point['id']
            prior = first.get(sid, {}).get(key, {})
            if (key not in row['disputed_points'] or row['items'][key]['points']
                    or prior.get('state') != 'yes' or not point.get('part')):
                continue
            _, normal = critical_citation(prior, evidence, point)
            _, raw = critical_citation(prior, evidence, dict(point, evidence_parts=printed_parts))
            if not normal and raw:
                found[point['part']].append((point, raw))
        choices = [(sum(point['points'] for point, _ in blocks), part, blocks) for part, blocks in found.items()]
        if not choices:
            continue
        weight, part, blocks = max(choices, key=lambda choice: (choice[0], choice[1]))
        zones = {band for _, block in blocks for band in block['bands']}
        if not zones:
            continue
        known = {p['part'].rstrip('i') for p in points if p.get('part')}
        left, right = .015, .99
        path = Path(row.get('recrop_image') or cards[sid])
        gutter = find_answer_gutter(path)
        if gutter is not None and len(known) == 2:
            if part.rstrip('i') == max(known):
                left = max(left, gutter - .045)
            else:
                right = min(right, gutter + .045)
        seen = {line['band'] for line in evidence.values() if line['band']}
        top, bottom = (BANDS[min(zones) - 1][0], BANDS[max(zones) - 1][1]) if len(seen) > 1 else (0, 1)
        options.append((weight, sid, {
            'part': part, 'points': [point['id'] for point, _ in blocks], 'box': [left, top, right, bottom],
            'cause': {point['id']: list(block['ids']) for point, block in blocks},
        }))
    options.sort(key=lambda option: (-option[0], option[1]))
    return {sid: item for _, sid, item in options[:limit]}


def run(source, decisions, out, *, limit, report_only):
    question, rubric, policy = (read_json(source / f'{name}.json')
                                for name in ('question', 'rubric', 'agent_policy'))
    rows = read_json(decisions / 'predictions.json')
    points = validate_rubric(question, rubric)
    evidence, first, cards = (read_json(source / f'{name}.json')
                              for name in ('evidence', 'first_judgments', 'cards'))
    cards = {sid: source / path for sid, path in cards.items()}
    with exclusive_output(out):
        if report_only:
            selected = read_json(out / 'probes.json')
            answers = read_json(out / 'local_judgments.json')
        else:
            selected = propose(points, rows, first, evidence, cards, limit)
            dump(out / 'probes.json', selected)
            answers = collect(out, selected, cards, points, policy.get('prompt', question['prompt']),
                              rows, evidence, anchored=True)
        results = {sid: apply_candidate(rows[sid], points, evidence[sid], answers.get(sid, {}), spec,
                                        policy['checks']) for sid, spec in selected.items()}
        dump(out / 'comparison.json', results)
    return results, len(answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'decisions', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--history-dir', type=Path)
    parser.add_argument('--max-per-question', type=int, default=3)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.out.resolve() in (args.source.resolve(), args.decisions.resolve()) or args.max_per_question < 1:
        parser.error('须提供独立输出目录和正的试验上限')
    batches = {source.name: run(source, args.decisions / source.name, args.out / source.name,
                                limit=args.max_per_question, report_only=args.report_only)
               for source in sorted(args.source.glob('q[0-9][0-9]'))}
    summary = Counter()
    for q, (results, valid) in batches.items():
        summary.update({'probes': len(results), 'valid_replies': valid,
                        'changed': sum(r['baseline_total'] != r['candidate_total'] for r in results.values())})
        if args.history_dir is not None:
            history = read_json(args.history_dir / f'{q}.json')
            gaps = [(abs(r['baseline_total'] - history[sid]), abs(r['candidate_total'] - history[sid]))
                    for sid, r in results.items()]
            summary.update({'large_removed': sum(before >= 3 > after for before, after in gaps),
                            'large_added': sum(after >= 3 > before for before, after in gaps),
                            'closer': sum(after < before for before, after in gaps),
                            'farther': sum(after > before for before, after in gaps)})
    result = dict(summary) | {'incremental_estimated_yuan': round(sum(
        stage['yuan'] for q in batches for stage in read_json(args.out / q / 'costs.json').values()), 6)}
    dump(args.out / 'summary.json', result)
    print(result)


if __name__ == '__main__':
    main()
