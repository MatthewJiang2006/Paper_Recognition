from probe_portable_visual import grounded_agreement, hypothetical_blank_release, scope_by_heading
from probe_portable_scope import changed_scopes, verify_paired_evidence
import pytest


def test_blank_counterfactual_keeps_read_failures_and_cross_part_evidence_on_hold():
    row = {'reason_codes': ['critical_review_required'],
           'items': {'p': {'state': 'no'}},
           'dispute_tasks': [{'action': 'strong_review', 'points': ['p']}]}
    point = {'id': 'p', 'part': '2'}
    assert hypothetical_blank_release(row, [point], ['2'])
    assert not hypothetical_blank_release(row, [dict(point, evidence_parts=['1'])], ['2'])
    assert not hypothetical_blank_release(dict(row, reason_codes=['read_coverage_gap']), [point], ['2'])
    assert not hypothetical_blank_release(dict(row, items={'p': {'state': 'yes'}}), [point], ['2'])


def test_visual_agreement_checks_quote_part_and_band():
    row = {'initial_valid': True, 'status': 'needs_human', 'reason_codes': ['critical_review_required'],
           'items': {'p': {'state': 'yes'}}}
    visual = {'points': {'p': {'state': 'yes', 'quote': 'x=3', 'band': 2}}}
    points = [{'id': 'p', 'part': '1'}]
    line = {'part': '1', 'band': 2, 'kind': 'writing', 'text': '所以 x=3'}
    assert grounded_agreement(row, visual, points, {'L1': line})
    for override in ({'part': '2'}, {'band': 1}, {'kind': 'crossed'}, {'text': 'x=8'}):
        assert not grounded_agreement(row, visual, points, {'L1': line | override})


def test_scope_audit_uses_explicit_headings_and_stops_at_unknown_heading():
    texts = ['（1）证明', '面与面垂直', '（2）(i) 建系', '计算法向量', '(3)存在', 'λ=2']
    raw = ['1', '2', '1', '1', '3', '3']
    lines = {f'L{i}': {'part': part, 'band': 1 if i < 4 else 2, 'kind': 'writing', 'text': text}
             for i, (text, part) in enumerate(zip(texts, raw), 1)}
    audited = scope_by_heading(lines, {'1', '2i', '2ii'})
    assert [line['part'] for line in audited.values()] == ['1', '1', '2i', '2i', '3', '3']
    assert [line['part'] for line in lines.values()] == raw
    changes = changed_scopes({'a': lines}, {'1', '2i', '2ii'})
    assert set(changes['a']) == {'L2', 'L3', 'L4'}
    formula = {'L1': {'part': '1', 'band': 1, 'kind': 'writing', 'text': '(2)(i) = 4'}}
    assert scope_by_heading(formula, {'1', '2i'}) == formula


def test_scope_audit_does_not_carry_first_nested_heading_past_second_or_unknown_heading():
    texts = ['(2)(i) 建系', '法向量', '（ii）存在', 'λ=2', '(iii) 数字不清', '再写一行']
    original = {'a': {f'L{i}': {'part': '1', 'band': 1, 'kind': 'writing', 'text': text}
                      for i, text in enumerate(texts, 1)}}
    parts = {'1', '2i', '2ii'}
    candidate = {'a': scope_by_heading(original['a'], parts)}
    result = [line['part'] for line in candidate['a'].values()]
    assert result == ['2i', '2i', '2ii', '2ii', '1', '1']
    changes = changed_scopes(original, parts)
    verify_paired_evidence(original, candidate, changes)
    candidate['a']['L2']['text'] = '不同的转写'
    with pytest.raises(ValueError, match='改变了小问归属以外'):
        verify_paired_evidence(original, candidate, changes)
