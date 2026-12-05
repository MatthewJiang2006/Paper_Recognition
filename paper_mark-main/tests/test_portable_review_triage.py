"""Regression checks for limiting model requests without dropping risk annotations."""

from compare_portable_triage import comparison
from portable_review_triage import (align_rereads, grouped_review, mark_cutoff, materially_changed,
                                    ocr_rows, plan_review, points_to_judge, review_anchors)
from portable_scoring import line_map


def line(text, band=3, kind='writing'):
    return {'text': text, 'band': band, 'kind': kind, 'part': '1'}


def point(key, value=2, parents=()):
    return {'id': key, 'points': value, 'requires': list(parents), 'part': '1'}


def test_repeated_or_unverifiable_evidence_stays_flagged_without_review():
    points = [point('a'), point('b')]
    lines = {'L1': line('x=1/2')}
    judgments = {key: {'state': 'yes', 'line': 'L1', 'quote': 'x=1/2'} for key in ('a', 'b')}
    flags = {'a': ['多个评分点依赖这一行笔迹'], 'b': ['数学式未能自动核验']}
    plan = plan_review(points, lines, judgments, flags, initial_valid=True)
    assert set(flags) == {'a', 'b'}
    assert not plan.bands
    assert not points_to_judge(plan, {})


def test_impact_counts_related_scores_once_and_deduplicates_the_crop():
    points = [point('a'), point('b', parents=('a',))]
    lines = {'L1': line('x=?1/2', kind='unclear')}
    judgments = {key: {'state': 'unclear', 'line': 'L1', 'quote': 'x=?1/2'} for key in ('a', 'b')}
    flags = {key: ['给分证据附近有含糊笔迹'] for key in ('a', 'b')}
    plan = plan_review(points, lines, judgments, flags, initial_valid=True)
    assert plan.impact == 4
    assert plan.bands == {3}
    assert points_to_judge(plan, {'R1': line('x=-1/2')}) == {'a', 'b'}
    assert not points_to_judge(plan, {'R1': line('x=-1/2', band=2)})


def test_same_math_cannot_trigger_a_second_judge_after_rereading():
    assert not materially_changed('x=0.50', line('x=1/2'))
    assert not materially_changed('x=2', line('2x=4'))
    assert not materially_changed('0.5', line('1/2'))
    assert materially_changed('x=1/2', line('x=-1/2'))
    assert materially_changed('1/2', line('-1/2'))


def test_cutoff_is_raised_and_small_doubt_is_retained_without_paid_review():
    points = [point('a')]
    lines = {'L1': line('答案为…')}
    judgments = {'a': {'state': 'no', 'line': 'L1', 'quote': '答案为…'}}
    flags = {}
    mark_cutoff(points, lines, judgments, flags)
    assert flags['a'] == ['卷底笔迹疑似被裁切']
    plan = plan_review(points, lines, judgments, flags, initial_valid=True)
    assert plan.impact == 2
    assert not plan.bands
    assert points_to_judge(plan_review(points, lines, judgments, flags, initial_valid=False), {}) == {'a'}


def test_gate_rejects_savings_that_lose_review_coverage():
    old = {'a': {'initial': 1, 'initial_valid': True, 'total': 1, 'flags': {'x': []},
                 'triggered_impact': 3, 'reviewed': True, 'reread_bands': [], 'reread_returned': 0,
                 'unresolved_impact': 3}}
    new = {'a': dict(old['a'], reviewed=False)}
    trial = comparison(old, new, {'a': 4}, {'review': {'requests': 1, 'yuan': .01}}, {})
    assert trial['gate']['fewer_requests']
    assert trial['targeted']['initial_large_flagged'] == 1
    assert not trial['gate']['initial_large_coverage_kept']
    assert not trial['promote']


def test_grouped_review_combines_nearby_weak_flags_and_deduplicates_shared_risk():
    points = [point('a'), point('b'), point('c', parents=('b',)), point('d', value=3)]
    lines = {f'L{i}': line(text, 1 if i < 4 else 2) for i, text in enumerate(
        ['x=?2', 'y=3', 'z=4', 'abc=5'], 1
    )}
    judgments = {key: {'state': 'yes', 'line': label, 'quote': lines[label]['text']}
                 for key, label in zip('abcd', lines)}
    flags = {'a': ['给分证据附近有含糊笔迹'], 'b': ['数学式未能自动核验'],
             'd': ['数学式未能自动核验']}
    plan = grouped_review(points, lines, judgments, flags, review_anchors(points, lines, judgments, flags), True)
    assert plan.impact == 6
    assert plan.visual == {'a': [(1, 'L1')]}
    assert plan.text == {'b'}


def test_array_coordinates_and_terminal_radical_align_without_awarding_proof():
    lines = {'L1': line('S(-1/2,0,?3/2),T(0,?3/2,?3/2)', 2),
             'L2': line('sin?=|AC·n|/|AC||n|=(9+3)/(?9+3·?9+3+?1)=2?13/13', 2),
             'L3': line('PB^2=PO^2+OB^2', 2, 'crossed')}
    ocr = (r'$$\begin{array}{l} S(-\frac {1}{2},0,\frac {\sqrt {3}}{2}),'
           r'T(0,\frac {\sqrt {3}}{2},\frac {\sqrt {3}}{2})'
           r'\\ PB ^ {2} = PO ^ {2}+OB ^ {2}'
           r'\\ \sin \theta=\frac {9+3}{\sqrt {9+3}\sqrt{9+3+1}}=\frac {2\sqrt{1 3}}{1 3} \end{array}$$')
    rereads = align_rereads(lines, line_map(ocr_rows(ocr, 2), 'R'),
                           {'coord': [(2, 'L1')], 'result': [(2, 'L2')], 'proof': [(2, 'L3')]})
    assert len(rereads) == 3
    assert {r['aligns_to']: r['for_points'] for r in rereads.values() if r['alignment'] == 'changed'} == {
        'L1': ['coord'], 'L2': ['result'],
    }


def test_equivalent_and_conflicting_rereads_do_not_propose_a_new_award():
    lines = {'L1': line('x=0.50'), 'L2': line('cosC=?1/2')}
    rows = line_map([line(text) for text in ['x=1/2', 'cosC=-1/2', 'cosC=+1/2']], 'R')
    rereads = align_rereads(lines, rows, {'a': [(3, 'L1')], 'b': [(3, 'L2')]})
    assert rereads['R1']['alignment'] == 'equivalent'
    assert [rereads[key]['alignment'] for key in ('R2', 'R3')] == ['conflict', 'conflict']
