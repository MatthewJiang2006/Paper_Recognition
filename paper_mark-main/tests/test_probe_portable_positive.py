from probe_portable_positive import checked_leads, project, select_leads


def fixture():
    points = [{'id': 'p', 'part': '1', 'points': 3, 'requires': [], 'evidence': '实际推出结果'}]
    policy = {'checks': {'value': {'point': 'p', 'condition': '写出最终结果', 'kind': 'number', 'expected': '2'}}}
    row = {'agent_mode': 'shadow', 'official_score': None, 'status': 'needs_human', 'total': 0,
           'items': {'p': {'state': 'no', 'points': 0}}, 'reason_codes': ['critical_review_required'],
           'disputed_points': ['p'], 'dispute_tasks': [{'points': ['p']}],
           'critical_checks': {'value': {'state': 'unclear'}}}
    return points, policy, row


def test_wrong_written_number_settles_noncredit_and_never_creates_an_award():
    points, policy, row = fixture()
    lines = {'L1': {'kind': 'writing', 'part': '1', 'band': 1, 'text': '答案为7'}}
    lead = {'value': {'verdict': 'evidence_found', 'lines': ['L1']}}
    selected, _, anchors = select_leads(points, lines, lead, policy['checks'])
    reply = {'value': {'state': 'yes', 'line': 'L1', 'quote': '答案为7', 'observed': '7', 'reason': '可见数值'}}
    confirmed = checked_leads(policy, points, row, selected, reply, anchors)
    updated, awarded, noncredit = project(row, points, policy, confirmed, lines)
    assert noncredit['value']['proof'] == 'localized_numeric_mismatch'
    assert not awarded
    assert updated['status'] == 'auto_graded'
    assert updated['total'] == 0 and updated['official_score'] is None
    reply['value']['observed'] = '2'
    assert not checked_leads(policy, points, row, selected, reply, anchors)


def test_recovered_points_remain_provisional_and_scope_mismatch_stays_unverifiable():
    points, policy, row = fixture()
    lines = {'L1': {'kind': 'writing', 'part': '2', 'band': 1, 'text': '答案为2'}}
    lead = {'value': {'verdict': 'evidence_found', 'lines': ['L1']}}
    assert select_leads(points, lines, lead, policy['checks'])[1] == {'value': 'question_part_disputed'}
    lines['L1']['part'] = '1'
    selected, _, anchors = select_leads(points, lines, lead, policy['checks'])
    reply = {'value': {'state': 'yes', 'line': 'L1', 'quote': '答案为2', 'observed': '2', 'reason': '可核验'}}
    confirmed = checked_leads(policy, points, row, selected, reply, anchors)
    updated, added, _ = project(row, points, policy, confirmed, lines)
    assert added == {'p': ['L1']}
    assert updated['total'] == 3
    assert updated['status'] == 'needs_human'
    assert updated['official_score'] is None
    assert updated['dispute_tasks'][0]['evidence'][0]['text'] == '答案为2'


def test_grouping_added_by_checker_can_only_deny_if_both_readings_miss_target():
    points, policy, row = fixture()
    spec = policy['checks']['value']
    spec['expected'] = '13/3'
    lines = {'L1': {'kind': 'writing', 'part': '1', 'band': 1, 'text': 'dmax=2+4/3√3'}}
    selected, _, anchors = select_leads(points, lines, {'value': {'verdict': 'evidence_found', 'lines': ['L1']}},
                                        policy['checks'])
    reply = {'value': {'state': 'no', 'line': 'L1', 'quote': lines['L1']['text'],
                       'observed': '2+(4/3)√3', 'reason': '有明确数值'}}
    confirmed = checked_leads(policy, points, row, selected, reply, anchors)
    projected, _, negative = project(row, points, policy, confirmed, lines)
    assert negative['value']['proof'] == 'numeric_denial_all_readings'
    assert projected['status'] == 'auto_graded' and projected['official_score'] is None
    for target in ('2+(4/3)√3', '2+4/(3√3)'):
        assert not checked_leads(policy, points, row, {'value': selected['value'] | {'expected': target}}, reply,
                                 anchors)
