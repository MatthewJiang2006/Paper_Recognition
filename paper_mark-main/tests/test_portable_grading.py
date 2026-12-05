"""Regression coverage for evidence-first grading across unrelated question types."""

from portable_scoring import (calibrate, citation, compare_math, compare_rubrics, finish, line_map,
                              possible_impact, risks, validate_read, validate_rubric)
from run_portable_grading import evaluate, structured
from compare_portable_review import comparison


def point(key, points=2, requires=()):
    return {'id': key, 'name': key, 'points': points, 'requires': list(requires),
            'evidence': '卷面给出的证据', 'alternatives': '等价答案', 'carry': '须证明本步',
            'part': '1'}


def judgment(state, line='', quote=''):
    return {'state': state, 'line': line, 'quote': quote, 'reason': '具体理由'}


def evidence(*entries):
    return line_map([{'kind': kind, 'text': text, 'part': '1', 'band': i}
                     for i, (kind, text) in enumerate(entries, 1)])


def test_math_compares_equations_coordinates_numbers_and_intervals():
    assert compare_math('number', r'\frac{1}{2}', '0.50') == 'equivalent'
    assert compare_math('number', '70%', '7/10') == 'equivalent'
    assert compare_math('number', '(7-√13)/6', '(7-sqrt(13))/6') == 'equivalent'
    assert compare_math('coordinate', '(2/5,14/5)', '(0.4,2.8)') == 'equivalent'
    assert compare_math('equation', 'x²/4+y²/2=1', 'x²+2y²=4') == 'equivalent'
    assert compare_math('range', '(1/2,∞)', '[0.5,∞)') == 'different'
    assert compare_math('equation', 'x²=0', 'x=0') == 'unsupported'
    assert compare_math('number', 'sqrt(x)', '1/2') == 'unsupported'


def test_unsupported_syntax_cannot_trigger_auto_award_or_python_execution():
    assert compare_math('number', '__import__(1)', '1') == 'unsupported'
    assert compare_math('number', '2**999999', '1') == 'unsupported'
    assert compare_math('number', '0/0', '0') == 'unsupported'


def test_found_diagram_evidence_and_dependency_rules_are_respected():
    points = [point('a'), point('b', requires=('a',)), point('c')]
    validate_rubric({'max': 6}, {'criteria': points})
    lines = evidence(('crossed', 'AB⊥DC'), ('diagram', 'A 点直角标记'), ('writing', '1/2'))
    initial = {'a': judgment('yes', 'L1', 'AB⊥DC'), 'b': judgment('yes', 'L2', '直角标记'),
               'c': judgment('yes', 'L3', '1/2')}
    flags = risks(points, lines, initial)
    result = finish(points, lines, initial, flags, {}, {})
    assert result['total'] == 2
    assert result['items']['b']['max'] == 2
    assert result['items']['b']['impact'] == 2
    assert result['items']['c']['line'] == 'L3'
    assert set(flags) == {'a'}
    assert possible_impact(points, flags) == 4


def test_transcription_recovers_unlocated_content_and_drops_empty_markers():
    raw = {'lines': [{'band': 1, 'kind': 'diagram', 'text': ''},
                     {'band': 4, 'kind': 'writing', 'text': 'x=2'}]}
    assert validate_read(raw)
    lines = line_map(raw['lines'])
    assert lines['L1']['band'] == 0
    assert '区段未知' in risks([point('a')], lines, {'a': judgment('yes', 'L1', 'x=2')})['a'][0]


def test_complete_json_remains_usable_when_model_appends_prose():
    reply = {'finish_reason': 'stop', 'text': ' ```json\n{"lines":[]}\n```\n补充说明'}
    assert structured(reply, validate_read) == {'lines': []}
    reply['finish_reason'] = 'length'
    assert structured(reply, validate_read) is None


def test_valid_json_cannot_silently_turn_latex_into_control_characters():
    reply = {'finish_reason': 'stop',
             'text': r'{"lines":[{"kind":"writing","text":"\frac{13}{3}, \theta \neq 0; \\sqrt{13}\n下一行"}]}'}
    row = structured(reply, validate_read)['lines'][0]
    assert row['text'] == '\\frac{13}{3}, \\theta \\neq 0; \\sqrt{13}\n下一行'
    assert line_map([row])['L1']['normalized'].startswith('((13)/(3))')


def test_multiline_citations_check_each_fragment_and_preserve_all_locations():
    lines = evidence(('writing', '2x=4'), ('writing', 'x=2'), ('crossed', 'x=-2'))
    p = point('a')
    row = judgment('yes', 'L1-L2', '2x=4 / x=2')
    assert citation(row, lines, p)['ids'] == ('L1', 'L2')
    assert finish([p], lines, {'a': row}, {}, {}, {})['items']['a']['bands'] == [1, 2]
    for ids, quote in [('L1-L3', '2x=4 / x=2 / x=-2'), ('L1,L4', '2x=4 / x=2'),
                       ('L1,L1', '2x=4 / 2x=4'), ('L1,L2', 'x=2 / 2x=4'),
                       ('L1,L2', '2x=4 / x=3'), ('L1,L2', '2x=4')]:
        assert citation(judgment('yes', ids, quote), lines, p) is None
    lines['L2']['part'] = '2'
    assert citation(row, lines, p) is None
    assert citation(row, lines, dict(p, evidence_parts=['2']))


def test_single_citation_checks_explicit_question_part_and_nested_tags_can_share_parent():
    lines = evidence(('writing', 'x=1'), ('writing', 'y=2'))
    lines['L1']['part'] = '2'
    lines['L2']['part'] = '2i'
    row = judgment('yes', 'L2', 'y=2')
    assert citation(row, lines, point('a')) is None
    assert citation(row, lines, dict(point('a'), evidence_parts=['2i']))
    assert citation(judgment('yes', 'L1,L2', 'x=1\ny=2'), lines, dict(point('a'), part='2i'))
    assert citation(judgment('yes', 'L1,L2', 'x=1\ny=2'), lines, dict(point('a'), part='2ii')) is None


def test_math_contradiction_in_recovered_citation_remains_tentative():
    lines = evidence(('writing', 'x=2'), ('writing', 'y=4'))
    first = {'a': dict(judgment('yes', 'L1,L2', 'x=2\ny=4'),
                       check={'kind': 'number', 'observed': '4', 'expected': '5'})}
    result = finish([point('a')], lines, first, {}, {}, {}, review_policy='new_evidence')
    assert result['total'] == 0
    assert result['items']['a']['impact'] == 2
    assert result['items']['a']['verification']['result'] == 'different'


def test_conflicts_reuse_and_invented_quote_flag_without_model_uncertainty():
    lines = evidence(('writing', 'n=1/2'), ('writing', 'n=4'), ('unclear', 'P=1/?'))
    points = [point(key) for key in 'abcd']
    initial = {'a': judgment('yes', 'L1', 'n=1/2'), 'b': judgment('yes', 'L1', '1/2'),
               'c': judgment('yes', 'L2', 'n=1'), 'd': judgment('no')}
    flags = risks(points, lines, initial)
    assert len(flags['a']) == 2
    assert len(flags['b']) == 2
    assert '找不到' in flags['c'][0]
    assert '模糊' in flags['d'][0]


def test_review_only_changes_points_using_documented_evidence():
    points = [point('a'), point('b')]
    lines = evidence(('unclear', 'x=?'), ('writing', 'y=2'))
    other = line_map([{'band': 1, 'kind': 'writing', 'text': 'x=1'}], 'R')
    initial = {'a': judgment('unclear', 'L1', 'x=?'), 'b': judgment('yes', 'L2', 'y=2')}
    review = {'a': judgment('yes', 'R1', 'x=1'), 'b': judgment('no')}
    result = finish(points, lines, initial, risks(points, lines, initial), review, other)
    assert result['total'] == 4
    assert result['items']['a']['line'] == 'R1'
    assert result['items']['b']['line'] == 'L2'
    assert result['unresolved_impact'] == 4


def test_new_evidence_policy_preserves_score_when_review_reinterprets_the_same_formula():
    lines = evidence(('writing', 'd=d1+1'), ('writing', 'd=d1+1'))
    first = {'a': judgment('no', 'L1', 'd=d1+1')}
    second = {'a': judgment('yes', 'L2', 'd=d1+1')}
    result = finish([point('a')], lines, first, {}, second, {}, review_policy='new_evidence')
    assert result['total'] == 0
    assert result['items']['a']['impact'] == 2
    assert '保留初评暂定分' in result['items']['a']['review_decision']
    assert '复核依据' in result['items']['a']['uncertain']


def test_new_evidence_policy_checks_references_in_reasons_and_accepts_a_distinct_line():
    lines = evidence(('writing', 'd=d1+1'), ('writing', '已知 d≤3'), ('writing', '在 x=1 时等号成立'))
    first = {'a': dict(judgment('no', 'L1', 'd=d1+1'), reason='L1至L2未证明能取到')}
    for label, quote, score in (('L2', 'd≤3', 0), ('L3', '在 x=1 时等号成立', 2)):
        second = {'a': judgment('yes', label, quote)}
        result = finish([point('a')], lines, first, {}, second, {}, review_policy='new_evidence')
        assert result['total'] == score


def test_new_evidence_policy_requires_local_reread_to_match_disputed_writing():
    lines = evidence(('unclear', 'cosC=?1/2'), ('crossed', 'cosC=1/3'))
    first = {'a': judgment('unclear', 'L1', 'cosC=?1/2')}
    second = {'a': judgment('yes', 'R1', 'cosC=-1/2')}
    reread = line_map([{'band': 1, 'kind': 'writing', 'text': 'cosC=-1/2'}], 'R')
    result = finish([point('a')], lines, first, {}, second, reread, review_policy='new_evidence')
    assert result['total'] == 2
    reread['R1']['band'] = 2
    result = finish([point('a')], lines, first, {}, second, reread, review_policy='new_evidence')
    assert result['total'] == 0
    result = finish([point('a')], lines, first, {}, second, reread,
                    review_policy='new_evidence', initial_valid=False)
    assert result['total'] == 2


def test_review_can_join_a_local_reread_with_distinct_clear_context():
    lines = evidence(('unclear', 'cosC=?1/2'), ('writing', 'C为钝角'))
    first = {'a': judgment('unclear', 'L1', 'cosC=?1/2')}
    reread = {'R1': {'band': 1, 'kind': 'writing', 'part': '1', 'text': 'cosC=-1/2',
                     'aligns_to': 'L1', 'for_points': ['a']}}
    p = point('a')
    review = {'a': judgment('yes', 'L2,R1', 'C为钝角\ncosC=-1/2')}
    result = finish([p], lines, first, {}, review, reread, review_policy='new_evidence')
    assert result['total'] == 2
    repeated = judgment('yes', 'L1,R1', 'cosC=?1/2\ncosC=-1/2')
    assert citation(repeated, lines | reread, p) is None


def test_calibration_keeps_distinct_ties_instead_of_inventing_official_weights():
    points = [point('a'), point('b')]
    weights = [{'a': a, 'b': 4-a} for a in (1, 2, 3)]
    result = calibrate(points, weights, {'s': {'a': judgment('yes'), 'b': judgment('yes')}}, {'s': 4})
    assert len(result['calibration']['tied_weights']) == 3
    assert [p['points'] for p in result['criteria']] == [2, 2]


def test_full_rubric_calibration_can_compare_different_award_conditions():
    old, other = point('a'), dict(point('a'), evidence='允许等价计算')
    candidates = [
        {'rubric': {'criteria': [old]}, 'judgments': {'s': {'a': judgment('no')}}},
        {'rubric': {'criteria': [other]}, 'judgments': {'s': {'a': judgment('yes')}}},
    ]
    result = compare_rubrics({'max': 2}, candidates, {'s': 2})
    assert result['criteria'] == [other]
    assert result['calibration']['tied_criteria'] == [[other]]


def test_evaluation_distinguishes_any_trigger_from_trigger_with_score_impact():
    values = {
        'a': {'initial': 0, 'total': 1, 'flags': {'a': ['疑点']}, 'triggered_impact': 2,
              'reviewed': True, 'reread_bands': [1], 'unresolved_impact': 2},
        'b': {'initial': 0, 'total': 3, 'flags': {'a': ['疑点']}, 'triggered_impact': 3,
              'reviewed': True, 'reread_bands': [], 'unresolved_impact': 0},
    }
    result = evaluate(values, {'a': 4, 'b': 3}, {'read': {'yuan': 0.03}})
    assert result['initial']['large_flagged'] == 2
    assert result['initial']['large_flagged_impact_at_least_3'] == 1
    assert result['total']['large_errors'] == 1
    assert result['estimated_yuan_per_response'] == .015
    values['b']['initial_valid'] = False
    paired = evaluate(values, {'a': 4, 'b': 3}, {'read': {'yuan': 0.03}})
    assert paired['missing_initial'] == 1
    assert paired['valid_initial_pairs']['total']['n'] == 1
    assert not paired['gate']


def test_policy_comparison_keeps_failed_initials_out_of_the_promotion_gate():
    base = {'flags': {}, 'triggered_impact': 0, 'reviewed': False, 'reread_bands': [],
            'unresolved_impact': 0, 'items': {}}
    old = {'a': dict(base, initial=1, initial_valid=True, total=1),
           'b': dict(base, initial=0, initial_valid=False, total=0)}
    new = dict(old, a=dict(old['a'], total=4))
    result = comparison(old, new, {'a': 4, 'b': 5}, {})
    assert result['promote']
    assert result['fallback']['n'] == 1
    assert result['fallback']['large_errors'] == 1
    assert result['changes']['closer'] == 1
