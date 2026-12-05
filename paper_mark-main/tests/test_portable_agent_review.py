"""Phase-two regression cases for recropping, proof checks and shared strokes."""

import json
import sys

from PIL import Image, ImageDraw

import run_portable_grading as grading
from portable_agent_review import check_conditions, critical_prompt, fingerprint, missing_transcript_ink, review_disputes
from portable_scoring import finish, line_map


def criterion(key, *, requires=()):
    return {'id': key, 'name': key, 'points': 2, 'requires': list(requires), 'part': '2',
            'evidence': '实际卷面依据', 'alternatives': '接受等价证明', 'carry': '须提供证据'}


def check_reply(state, line, quote):
    return {'state': state, 'line': line, 'quote': quote, 'reason': '逐点核实'}


def line(text, *, kind='writing', band=3, part='2'):
    return {'band': band, 'part': part, 'kind': kind, 'text': text}


def test_critical_prompt_exposes_distinct_condition_keys_without_point_ids():
    checks = {'upper_bound': {'point': '2.3', 'condition': '证明上界'},
              'attainment': {'point': '2.3', 'condition': '证明可达'}}
    prompt = critical_prompt('求最值', checks, [criterion('2.3')], {})
    output_template = json.loads(prompt.splitlines()[1])
    assert output_template.keys() == checks.keys()
    assert '2.3' not in prompt


def test_recentred_crop_and_critical_conditions_through_cli(tmp_path, monkeypatch):
    question = {'max': 2, 'prompt': '求全局最值', 'answer': '参考解'}
    rubric = {'question': question, 'criteria': [criterion('max')]}
    policy = {'version': 'test-v2', 'checks': {
        'upper': {'point': 'max', 'condition': '全局上界'},
        'attainment': {'point': 'max', 'condition': '说明可达'},
        'radius': {'point': 'max', 'condition': '半径项正确'},
    }}
    inputs = {'question': question, 'rubric': rubric, 'cards': {'cut': 'cut.jpg', 'wrong': 'wrong.jpg'},
              'scan-sources': {'cut': {'image': 'page.jpg', 'box': [0.1, 0.1, 0.7, 0.7],
                                       'expanded_box': [0.1, 0.1, 0.7, 0.9]}},
              'agent-policy': {'questions': {fingerprint(question): policy}}}
    for name, data in inputs.items():
        grading.dump(tmp_path / f'{name}.json', data)
    for name in ('cut', 'wrong', 'page'):
        Image.new('RGB', (100, 100), 'gray').save(tmp_path / f'{name}.jpg')
    calls = []

    def reply(value):
        return {'text': json.dumps(value), 'finish_reason': 'stop'}

    def ark(_, payload, attempt):
        paths, _ = payload
        source = paths[0]
        calls.append(source)
        if source.parent.name == 'expanded':
            with Image.open(source) as image:
                assert image.size == (60, 80)
            return reply({'lines': [line('上界、取等、半径均已证明')]})
        if source.stem == 'cut':
            return reply({'lines': [line('卷底公式被裁切', kind='unclear')]})
        return reply({'lines': [line('固定 AB 时加半径')]})

    def text(_, prompt, attempt):
        wrong = '固定 AB 时加半径' in prompt
        quote = '固定 AB 时加半径' if wrong else '上界、取等、半径均已证明'
        if '独立核对每个关键条件' in prompt:
            assert '参考解' not in prompt
            return reply({name: check_reply('no' if wrong and name != 'radius' else 'yes', 'L1', quote)
                          for name in policy['checks']})
        return reply({'max': check_reply('yes', 'L1', quote)})

    def no_ocr(*args):
        raise AssertionError('清晰笔迹的证明争议和裁缺均不应调用 OCR')

    monkeypatch.setattr(grading.models, 'key_for', lambda _: '')
    monkeypatch.setattr(grading.Run, 'ark', ark)
    monkeypatch.setattr(grading.Run, 'text', text)
    monkeypatch.setattr(grading.Run, 'ocr', no_ocr)
    out = tmp_path / 'run'

    def cli(*args):
        monkeypatch.setattr(sys, 'argv', ['run_portable_grading.py', *map(str, args)])
        grading.main()

    cli('grade', '--agent-mode', 'shadow', '--out', out,
        *(argument for name in inputs for argument in (f'--{name}', tmp_path / f'{name}.json')))
    rows = grading.read_json(out / 'predictions.json')
    assert rows['cut']['status'] == 'auto_graded'
    assert rows['cut']['score_bounds'] == {'min': 2, 'max': 2}
    assert rows['cut']['recrop_image'].endswith('/expanded/cut.jpg')
    assert len(calls) == 3
    assert rows['wrong']['total'] == rows['cut']['total']
    assert rows['wrong']['status'] == 'needs_human'
    assert rows['wrong']['score_bounds'] == {'min': 0, 'max': 2}
    assert rows['wrong']['critical_checks']['upper']['state'] == 'no'
    assert rows['wrong']['critical_checks']['radius']['state'] == 'yes'
    tasks = grading.read_json(out / 'disputes.json')['wrong']
    assert tasks[0]['action'] == 'strong_review' and tasks[0]['evidence'][0]['line'] == 'L1'
    assert rows['cut']['official_score'] is None

    after = tmp_path / 'replayed'
    cli('replay', '--from-run', out, '--out', after, '--question', tmp_path / 'question.json',
        '--rubric', tmp_path / 'rubric.json', '--cards', tmp_path / 'cards.json',
        '--agent-policy', tmp_path / 'agent-policy.json')
    assert len(calls) == 3
    assert grading.read_json(after / 'disputes.json') == grading.read_json(out / 'disputes.json')


def test_shared_stroke_alternatives_recompute_dependent_credit_together():
    points = [criterion('a'), criterion('b'), criterion('c', requires=('a', 'b'))]
    lines = line_map([line('x=1'), line('后续结果')])
    first = {key: check_reply('yes', 'L1', 'x=1') for key in ('a', 'b')}
    first['c'] = check_reply('yes', 'L2', '后续结果')
    flags = {'a': ['局部复读有冲突读法']}
    row = finish(points, lines, first, flags, {}, {})
    row['flags'] = flags
    rereads = {
        'R1': {**line('x=2'), 'aligns_to': 'L1', 'alignment': 'conflict', 'for_points': ['a', 'b']},
        'R2': {**line('x=1.0'), 'aligns_to': 'L1', 'alignment': 'equivalent', 'for_points': ['a', 'b']},
    }
    reviewed = {key: check_reply('no', 'R1', 'x=2') for key in ('a', 'b')}
    release = {'status': 'needs_human', 'disputed_points': ['a'], 'reason_codes': ['score_unresolved']}
    result = review_disputes({'checks': {}}, points, row, release, lines, rereads, first, reviewed, {})
    task = result['tasks'][0]
    assert task['points'] == ['a', 'b']
    assert {option['line']: option['total'] for option in task['alternatives']} == {'L1': 6, 'R1': 0, 'R2': 6}
    assert result['score_bounds'] == {'min': 0, 'max': 6}


def test_numeric_check_rejects_partial_expression_and_cross_part_evidence():
    points = [criterion('a')]
    policy = {'checks': {'value': {'point': 'a', 'condition': '数值成立', 'kind': 'number', 'expected': '1'}}}
    lines = line_map([line('x=10'), line('x=0.5+0.5'), line('x=1', part='1')])
    for label, quote, observed, expected in [('L1', 'x=10', '1', 'unclear'),
                                              ('L2', 'x=0.5+0.5', '0.5+0.5', 'yes'),
                                              ('L3', 'x=1', '1', 'unclear')]:
        replies = {'value': {**check_reply('yes', label, quote), 'observed': observed}}
        assert check_conditions(policy, points, {'items': {}}, lines, replies)['value']['state'] == expected


def test_critical_citation_recovers_formatting_without_accepting_invented_or_crossed_lines():
    points = [criterion('a')]
    policy = {'checks': {'derivation': {'point': 'a', 'condition': '给出推导'}}}
    lines = line_map([line('x=1'), line('y=2'), line('z=3'), line('w=4', kind='crossed')])
    for refs, quote, expected in [
        ('L1,L2', 'L1: "x=1"\nL2：“y=2”', 'yes'),
        ('L1,L2', 'L2: "x=1"\nL1: "y=2"', 'unclear'),
        ('L1,L3', 'x=1\ny=2\nz=3', 'yes'),
        ('L1,L3', 'x=1\ny=9\nz=3', 'unclear'),
        ('L2,L4', 'y=2\nz=3\nw=4', 'unclear'),
    ]:
        replies = {'derivation': check_reply('yes', refs, quote)}
        assert check_conditions(policy, points, {'items': {}}, lines, replies)['derivation']['state'] == expected


def test_ink_gap_ignores_long_printed_rule_but_detects_omitted_handwriting(tmp_path):
    path = tmp_path / 'image.png'
    image = Image.new('L', (240, 420), 'white')
    drawing = ImageDraw.Draw(image)
    drawing.line((1, 195, 238, 195), fill=0, width=3)
    drawing.rectangle((30, 5, 150, 16), fill=0)
    image.save(path)
    header = [line('17.（15分）设', band=1, part='1')]
    assert not missing_transcript_ink(path, header)
    for y in (50, 65, 82, 115, 137):
        drawing.rectangle((29, y, 69, y + 4), fill=0)
    image.save(path)
    assert missing_transcript_ink(path, header)
    assert missing_transcript_ink(path, [])
    assert not missing_transcript_ink(path, [line('x=5')])


def test_detected_ink_gap_holds_batch_score_if_local_recovery_yields_only_header(tmp_path, monkeypatch):
    path = tmp_path / 'image.jpg'
    image = Image.new('RGB', (240, 420), 'white')
    drawing = ImageDraw.Draw(image)
    for y in (50, 65, 82, 115, 137):
        drawing.rectangle((29, y, 69, y + 4), fill='black')
    image.save(path)
    question = {'max': 2, 'prompt': '求根', 'answer': '参考解'}
    rubric = {'criteria': [criterion('a')]}
    policy = {'version': 'test-coverage', 'checks': {'root': {'point': 'a', 'condition': '实际给出根'}}}
    requested = []

    def ark(_, payload, attempt):
        paths, _ = payload
        assert paths
        requested.append(len(paths))
        return {'text': json.dumps({'lines': [line('17.（15分）设', band=1, part='1')]}),
                'finish_reason': 'stop'}

    def text(*args):
        raise AssertionError('应先找回转写，再评分')

    monkeypatch.setattr(grading.models, 'key_for', lambda _: '')
    monkeypatch.setattr(grading.Run, 'ark', ark)
    monkeypatch.setattr(grading.Run, 'text', text)
    rows = grading.grade(question, rubric, {'paper': path}, grading.Run(tmp_path / 'run'),
                         agent_mode='live', agent_policy=policy)
    assert sorted(requested) == [1, 1, 1, 4]
    assert rows['paper']['status'] == 'needs_human'
    assert rows['paper']['official_score'] is None
    assert 'read_coverage_gap' in rows['paper']['reason_codes']
    assert rows['paper']['dispute_tasks'][0]['action'] == 'local_ocr'


def test_grade_uses_independent_ocr_to_resolve_one_local_dispute(tmp_path, monkeypatch):
    question = {'max': 2, 'prompt': '求根', 'answer': '参考解'}
    rubric = {'criteria': [criterion('a')]}
    policy = {'version': 'test-ocr', 'checks': {
        'root': {'point': 'a', 'condition': '提取根的值', 'kind': 'number', 'expected': '(7-√13)/6'},
    }}
    image_path = tmp_path / 'paper.jpg'
    Image.new('RGB', (80, 80), 'gray').save(image_path)
    clear = 'x=(7-√13)/6'
    seen = []

    def reply(value):
        return {'text': json.dumps(value), 'finish_reason': 'stop'}

    def ark(_, payload, attempt):
        images, prompt = payload
        if images:
            return reply({'lines': [line('x=(7-√?)/6', kind='unclear')]})
        assert clear in prompt
        return reply({'a': check_reply('yes', 'R1', clear)})

    def text(_, prompt, attempt):
        if '独立核对每个关键条件' in prompt:
            assert clear in prompt
            return reply({'root': {**check_reply('yes', 'R1', clear), 'observed': '(7-√13)/6'}})
        return reply({'a': check_reply('unclear', 'L1', 'x=(7-√?)/6')})

    def ocr(_, image, attempt):
        seen.append(image.name)
        return {'text': clear}

    monkeypatch.setattr(grading.models, 'key_for', lambda _: '')
    monkeypatch.setattr(grading.Run, 'ark', ark)
    monkeypatch.setattr(grading.Run, 'text', text)
    monkeypatch.setattr(grading.Run, 'ocr', ocr)
    rows = grading.grade(question, rubric, {'paper': image_path}, grading.Run(tmp_path / 'run'),
                         agent_mode='shadow', agent_policy=policy)
    assert seen == ['3.jpg']
    assert rows['paper']['critical_checks']['root']['state'] == 'yes'
    assert rows['paper']['status'] == 'auto_graded'
    assert rows['paper']['dispute_tasks'] == []
