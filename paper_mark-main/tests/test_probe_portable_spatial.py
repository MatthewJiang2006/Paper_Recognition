from PIL import Image, ImageDraw

from probe_portable_spatial import apply_candidate, confirmed_math, find_answer_gutter, valid_reply


def test_parallel_writing_can_be_separated_from_a_single_writing_column(tmp_path):
    path = tmp_path / 'paper.png'
    image = Image.new('L', (240, 440), 'white')
    draw = ImageDraw.Draw(image)
    for y in range(55, 385, 14):
        draw.rectangle((26, y, 103, y + 4), fill=0)
    image.save(path)
    assert find_answer_gutter(path) is None
    for y in range(55, 385, 14):
        draw.rectangle((134, y, 203, y + 4), fill=0)
    image.save(path)
    assert .45 < find_answer_gutter(path) < .55


def test_an_anchored_probe_only_patch_targets_and_does_not_publish():
    points = [{'id': 'proof', 'points': 3, 'requires': []},
              {'id': 'conclusion', 'points': 1, 'requires': ['proof']}]
    evidence = {
        'L1': {'band': 2, 'text': 'AB垂直于AC', 'kind': 'writing'},
        'L2': {'band': 2, 'text': 'AB垂直于AD', 'kind': 'writing'},
        'L3': {'band': 2, 'text': '答案为11', 'kind': 'writing'},
        'L4': {'band': 1, 'text': '答案为1', 'kind': 'writing'},
    }
    row = {'status': 'needs_human', 'total': 0, 'disputed_points': ['proof', 'conclusion'],
           'items': {'proof': {'state': 'no'}, 'conclusion': {'state': 'no'}}}
    probe = {'points': ['proof', 'conclusion'], 'box': [0, .45, 1, .56]}
    checks = {'value': {'point': 'conclusion', 'kind': 'number', 'expected': '1'}}
    answers = {
        'proof': {'state': 'yes', 'lines': ['L1', 'L2'], 'observed': ''},
        'conclusion': {'state': 'yes', 'lines': ['L3'], 'observed': '1'},
    }
    result = apply_candidate(row, points, evidence, answers, probe, checks)
    assert result['candidate_total'] == 3
    assert result['status'] == 'needs_human'
    assert result['accepted'] == {'proof': ['L1', 'L2']}
    assert result['rejected'] == {'conclusion': 'math_not_confirmed'}
    assert result['other_disputed_points'] == ['conclusion']
    answers['conclusion']['lines'] = ['L4']
    assert apply_candidate(row, points, evidence, answers, probe, checks)['rejected'] == {
        'conclusion': 'unmatched_evidence'
    }
    answers['proof']['lines'] = ['L2', 'L2']
    assert not valid_reply(answers, answers, evidence)


def test_two_located_equivalent_numeric_forms_agree_but_contradictions_do_not():
    check = {'kind': 'number', 'expected': '13/3'}
    quotes = ['=10/3 +1', '=13/3']
    assert confirmed_math(check, '= 10/3 +1; = 13/3', quotes)
    assert not confirmed_math(check, '= 10/3 +1; = 14/3', quotes + ['=14/3'])
    assert not confirmed_math(check, '= 10/3 +1; = 13/3', ['=14/3', '=10/3+1'])
