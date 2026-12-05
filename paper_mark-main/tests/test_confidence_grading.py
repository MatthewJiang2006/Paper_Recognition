from portable_scoring import line_map
from run_confidence_grading import final_judgments, recover_empty_diagram, review_targets, scoring_row
from run_confidence_grading import valid_read, valid_review


def point(key='1.1', part='1'):
    return {'id': key, 'part': part, 'name': key, 'points': 2, 'requires': []}


def line(text, confidence='high', part='1', band=1):
    return {'text': text, 'confidence': confidence, 'doubt': '', 'part': part,
            'band': band, 'kind': 'writing'}


def judgment(state='yes', line_id='L1', quote='x=-2', **fields):
    return {'state': state, 'line': line_id, 'quote': quote, 'reason': '核对符号',
            'look': False, 'stable': False, **fields}


def test_doubao_validation_preserves_the_confidence_and_doubt():
    data = {'lines': [line('x=-2', 'medium') | {'doubt': '负号'}], 'gaps': ['2'], 'cutoff': False}
    assert valid_read(data)
    assert data['lines'][0]['doubt'] == '负号'
    assert data['lines'][0]['confidence'] == 'medium'


def test_medium_confidence_triggers_only_the_affected_point():
    points = [point(), point('2.1', '2')]
    lines = line_map([line('x=-2', 'medium'), line('y=1', part='2', band=2)])
    first = {'1.1': judgment(), '2.1': judgment(line_id='L2', quote='y=1')}
    assert review_targets(points, first, lines, []) == {'1.1': [1]}
    first['1.1']['stable'] = True
    assert review_targets(points, first, lines, []) == {}


def test_visual_uncertainty_is_sent_to_human():
    points = [point()]
    original = line_map([line('x=-2', 'medium')])
    first = {'1.1': judgment()}
    reread = {'lines': [line('x=-2', 'medium')],
              'judgments': {'1.1': judgment(line_id='R1', reading='medium',
                                           scoring='high', absent=False)}}
    final, evidence = final_judgments(points, first, original, reread, {'1.1': [1]}, False)
    output = scoring_row(points, final, evidence, initial=2)
    assert output['status'] == 'needs_human'
    assert output['disputed_points'] == ['1.1']


def test_clear_visual_evidence_can_update_and_finalize_a_score():
    points = [point()]
    lines = line_map([line('x=-2', 'low')])
    first = {'1.1': judgment()}
    reread = {'lines': [line('x=2')],
              'judgments': {'1.1': judgment('no', 'R1', 'x=2', reading='high',
                                           scoring='high', absent=False)}}
    final, evidence = final_judgments(points, first, lines, reread, {'1.1': [1]}, False)
    output = scoring_row(points, final, evidence, initial=2)
    assert output['status'] == 'auto_graded'
    assert output['total'] == 0


def test_whole_image_can_confirm_absence_without_a_quote():
    points = [point()]
    first = {'1.1': judgment('no', '', '')}
    reread = {'lines': [], 'judgments': {'1.1': judgment('no', '', '', reading='high',
                                                        scoring='high', absent=True)}}
    targets = review_targets(points, first, {}, [])
    assert targets == {'1.1': [0]}
    final, evidence = final_judgments(points, first, {}, reread, targets, True)
    assert scoring_row(points, final, evidence, initial=0)['status'] == 'auto_graded'
    partial, _ = final_judgments(points, first, {}, reread, targets, False)
    assert partial['1.1']['state'] == 'unclear'


def test_cutoff_confirmation_is_required_only_for_flagged_images():
    response = {'lines': [], 'judgments': {}}
    assert valid_review(response, [])
    assert not valid_review(response, [], check_cutoff=True)
    assert valid_review(response | {'cutoff': False}, [], check_cutoff=True)


def test_review_repairs_unique_off_by_one_and_newline_references():
    first = {'1.1': judgment()}
    reread = {'lines': [line('x=-2'), line('y=1')], 'judgments': {
        '1.1': judgment(line_id='R2\nR3', quote='x=-2\ny=1', reading='high',
                        scoring='high', absent=False)}}
    final, _ = final_judgments([point()], first, {}, reread, {'1.1': [1]}, True)
    assert final['1.1']['line'] == 'R1,R2'
    assert final['1.1']['state'] == 'yes'


def test_review_does_not_repair_ambiguous_or_cross_part_citations():
    first = {'1.1': judgment()}
    review = judgment(line_id='R9', reading='high', scoring='high', absent=False)
    for lines in ([line('x=-2'), line('x=-2', band=2)], [line('x=-2', part='2')],
                  [line('x=-2') | {'kind': 'crossed'}]):
        final, _ = final_judgments([point()], first, {}, {'lines': lines, 'judgments': {'1.1': review}},
                                   {'1.1': [1]}, True)
        assert final['1.1']['state'] == 'unclear'


def test_high_confidence_quoted_line_can_resolve_medium_overall_read_only_if_both_agree_to_award():
    review = judgment(line_id='R1', reading='medium', scoring='high', absent=False)
    targets = {'1.1': [1]}
    for state, expected in [('yes', 'yes'), ('no', 'unclear')]:
        first = {'1.1': judgment(state)}
        final, _ = final_judgments([point()], first, {}, {'lines': [line('x=-2')],
                                   'judgments': {'1.1': review}}, targets, True)
        assert final['1.1']['state'] == expected


def test_stable_cannot_bypass_review_of_uncertain_deduction():
    first = {'1.1': judgment('no') | {'stable': True}}
    assert review_targets([point()], first, line_map([line('x=-2', 'medium')]), []) == {'1.1': [1]}


def test_empty_diagram_placeholder_does_not_discard_handwriting():
    data = {'lines': [line('x=-2'), line('') | {'kind': 'diagram'}], 'gaps': [], 'cutoff': False}
    assert recover_empty_diagram(data)
    assert [row['text'] for row in data['lines']] == ['x=-2']
