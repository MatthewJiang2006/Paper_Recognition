from probe_portable_negative import absence_check_targets, case_result, check_negative, shadow_prediction


def spec(**changes):
    return {'point': '2.1', 'part': '2', 'evidence_parts': []} | changes


def writing(text, *, part='2', band=1, kind='writing'):
    return {'text': text, 'part': part, 'band': band, 'kind': kind}


def reply(verdict, *labels, complete=True):
    return {'verdict': verdict, 'scope_complete': complete, 'lines': list(labels), 'reason': '说明'}


def test_negative_requires_whole_scope_and_verifiable_partial_work():
    evidence = {'L1': writing('AB=2'), 'L2': writing('（2）'), 'L3': writing('AC=1', part='1')}
    assert check_negative(reply('incomplete', 'L1'), spec(), evidence, {}) == 'visible_partial_work'
    for response in (reply('incomplete', 'L1', complete=False), reply('incomplete', 'L2'),
                     reply('incomplete', 'L3'), reply('incomplete', 'L9'), reply('evidence_found', 'L1')):
        assert check_negative(response, spec(), evidence, {}) is None


def test_absence_requires_an_independent_read_and_no_contradictory_or_unassigned_ink():
    evidence = {'L1': writing('已写出条件', part='1'), 'L2': writing('(2)')}
    response = reply('not_attempted')
    assert check_negative(response, spec(), evidence, {'2': 'blank'}) == 'corroborated_absence'
    assert check_negative(response, spec(), evidence, {}) is None
    assert check_negative(response, spec(), evidence | {'L3': writing('x=3', part='')}, {'2': 'blank'}) is None
    assert check_negative(response, spec(evidence_parts=['1']), evidence, {'2': 'blank'}) is None


def test_apparent_absence_is_held_when_scope_markers_repeat_in_distinct_work():
    evidence = {
        'L1': writing('解.（1）x=3', part='1'),
        'L2': writing('（1）设A是圆的切点', part='1'),
    }
    assert check_negative(reply('not_attempted'), spec(), evidence, {'2': 'blank'}) is None


def test_confirmed_negative_cannot_clear_a_separate_hold_or_change_a_score():
    row = {'total': 3, 'status': 'needs_human', 'reason_codes': ['critical_review_required'],
           'disputed_points': ['2.1', '2.2']}
    result = case_result(row, {'condition': spec()}, {'condition': reply('incomplete', 'L1')},
                         {'L1': writing('AB=2')}, {})
    assert result['score'] == 3
    assert result['remaining_disputes'] == ['2.2']
    assert not result['newly_clear_in_probe']
    row.update(reason_codes=['score_unresolved'], disputed_points=['2.1'])
    assert not case_result(row, {'condition': spec()}, {'condition': reply('incomplete', 'L1')},
                           {'L1': writing('AB=2')}, {})['newly_clear_in_probe']


def test_shadow_variant_recomputes_bounds_and_preserves_no_formal_score():
    points = [{'id': '2.1', 'points': 3, 'requires': []},
              {'id': '2.2', 'points': 1, 'requires': ['2.1']}]
    row = {'agent_mode': 'shadow', 'official_score': None, 'total': 0, 'status': 'needs_human',
           'reason_codes': ['critical_review_required'], 'disputed_points': ['2.1'],
           'items': {'2.1': {'state': 'no'}, '2.2': {'state': 'yes'}},
           'dispute_tasks': [{'action': 'strong_review', 'points': ['2.1']}],
           'critical_checks': {'condition': {'state': 'unclear'}}}
    trial = case_result(row, {'condition': spec()}, {'condition': reply('incomplete', 'L1')},
                        {'L1': writing('AB=2')}, {})
    projected = shadow_prediction(row, points, trial)
    assert projected['status'] == 'auto_graded'
    assert projected['official_score'] is None
    assert projected['score_bounds'] == {'min': 0, 'max': 0}


def test_selective_vision_runs_only_when_blank_can_clear_last_dispute():
    row = {'total': 3, 'status': 'needs_human', 'reason_codes': ['critical_review_required'],
           'disputed_points': ['2.1']}
    rows = {'complete': row, 'other_pending': row | {'disputed_points': ['2.1', '2.2']},
            'different_hold': row | {'reason_codes': ['score_unresolved']}}
    specs = {sid: {'condition': spec()} for sid in rows}
    responses = {sid: {'condition': reply('not_attempted')} for sid in rows}
    evidence = {sid: {'L1': writing('AB=2', part='1')} for sid in rows}
    assert absence_check_targets(rows, specs, responses, evidence) == {'complete'}
