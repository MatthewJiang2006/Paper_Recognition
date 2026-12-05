"""Verify publication and batch recovery through the portable grading CLI."""

import json
import sys

from PIL import Image
import pytest

import run_portable_grading as grading
from portable_grading_agent import audit_release, decision, official_scores, upper_error_bound


def test_agreement_on_unclear_evidence_cannot_release_a_score():
    row = {'total': 3, 'initial_valid': True, 'unresolved_impact': 0,
           'items': {'a': {'points': 3, 'impact': 0, 'line': 'L1'}},
           'flags': {'a': ['给分证据附近有含糊笔迹']}}
    result = decision(row, {'L1': {'kind': 'writing'}}, mode='live')
    assert result['status'] == 'needs_human'
    assert result['disputed_points'] == ['a']
    assert result['official_score'] is None

    row['items']['a']['line'] = 'R1'
    assert decision(row, {'L1': {'kind': 'writing'}}, mode='live')['official_score'] == 3


def test_agent_cli_keeps_pending_scores_out_of_official_export(tmp_path, monkeypatch):
    question = {'max': 3, 'prompt': '求 x', 'answer': 'x=1'}
    rubric = {'criteria': [{'id': 'a', 'name': '求值', 'points': 3, 'requires': [],
                            'evidence': '写出 x=1', 'alternatives': '等价值', 'carry': '独立给分'}]}
    names = ('blank', 'ok', 'ambiguous', 'unconfirmed', 'timeout', 'firstfail', 'cutoff', 'corrupt', 'missing')
    source = tmp_path / 'live'
    source.mkdir()
    cards = {name: tmp_path / f'{name}.jpg' for name in names}
    for name in names[:-2]:
        image = Image.new('RGB', (48, 48), 'white')
        if name != 'blank':
            image.paste('black', (2, 2, 16, 16))
        image.save(cards[name])
    cards['corrupt'].write_text('damaged', encoding='utf-8')
    grading.dump(source / 'question.json', question)
    grading.dump(source / 'rubric.json', rubric)
    grading.dump(source / 'cards.json', {name: str(path) for name, path in cards.items()})
    read_attempts = []

    def reply(value):
        return {'text': json.dumps(value), 'finish_reason': 'stop'}

    def ark(_, payload, attempt):
        images, _ = payload
        if not images:
            return {'error': 'invalid response'}
        image = images[0]
        name = image.stem if image.parent == tmp_path else image.parent.name
        read_attempts.append((name, attempt, len(images)))
        if name == 'timeout':
            raise TimeoutError()
        if name in ('blank', 'unconfirmed'):
            return reply({'lines': []})
        text = {'ok': 'x=1', 'ambiguous': '?', 'cutoff': 'x=1…', 'firstfail': 'x=2'}[name]
        return reply({'lines': [{'band': 3, 'part': '', 'kind': 'writing', 'text': text}]})

    def text(_, prompt, attempt):
        if '"text": "x=2"' in prompt:
            return {'text': '{', 'finish_reason': 'stop'}
        if '"text": "?"' in prompt:
            return reply({'a': {'state': 'unclear', 'line': '', 'quote': '', 'reason': '无法辨认'}})
        quote = 'x=1…' if '"text": "x=1…"' in prompt else 'x=1'
        return reply({'a': {'state': 'yes', 'line': 'L1', 'quote': quote, 'reason': '对应卷面'}})

    monkeypatch.setattr(grading.models, 'key_for', lambda _: '')
    monkeypatch.setattr(grading.Run, 'ark', ark)
    monkeypatch.setattr(grading.Run, 'text', text)

    def cli(*args):
        monkeypatch.setattr(sys, 'argv', ['run_portable_grading.py', *map(str, args)])
        grading.main()

    cli('grade', '--agent-mode', 'live', '--out', source, '--question', source / 'question.json',
        '--rubric', source / 'rubric.json', '--cards', source / 'cards.json')
    rows = grading.read_json(source / 'predictions.json')
    assert set(rows) == set(names)
    assert rows['blank']['blank_confirmed'] and rows['blank']['official_score'] == 0
    assert rows['ok']['official_score'] == 3
    assert rows['ambiguous']['reason_codes'] == ['score_unresolved']
    assert rows['unconfirmed']['reason_codes'] == ['blank_unconfirmed']
    assert rows['timeout']['reason_codes'] == ['read_unavailable']
    assert rows['timeout']['total'] is None
    assert rows['firstfail']['reason_codes'] == ['initial_judgment_unavailable', 'score_unresolved']
    assert rows['cutoff']['reason_codes'] == ['suspected_crop_cutoff']
    assert all(rows[name]['status'] == 'needs_rescan' for name in ('cutoff', 'corrupt', 'missing'))
    assert sum(name == 'timeout' and count == 1 for name, _, count in read_attempts) == 6
    assert all(rows[name]['official_score'] is None for name in names[2:])
    assert len({row['rubric_sha256'] for row in rows.values()}) == 1
    assert len(rows['ok']['rubric_sha256']) == 64
    assert '内部暂定' in (source / 'report.html').read_text(encoding='utf-8')

    cli('export', '--out', source)
    assert grading.read_json(source / 'official_scores.json') == {'blank': 0, 'ok': 3}
    history = tmp_path / 'history.json'
    grading.dump(history, {name: 0 for name in names})
    cli('evaluate', '--out', source, '--history', history)
    summary = grading.read_json(source / 'evaluation.json')
    assert summary['agent']['status_counts'] == {'auto_graded': 2, 'needs_human': 4, 'needs_rescan': 3}
    assert summary['agent']['auto_graded_against_history']['large_errors'] == 1

    def no_requests(*args):
        pytest.fail('离线回放不应调用模型')

    monkeypatch.setattr(grading.Run, '__init__', no_requests)
    shadow = tmp_path / 'shadow'
    cli('replay', '--from-run', source, '--out', shadow)
    projected = grading.read_json(shadow / 'predictions.json')
    assert {name: row['status'] for name, row in projected.items()} == {
        name: row['status'] for name, row in rows.items()
    }
    assert all(row['official_score'] is None for row in projected.values())
    with pytest.raises(SystemExit):
        cli('export', '--out', shadow)
    assert not (shadow / 'official_scores.json').exists()


@pytest.mark.parametrize('row', [
    {'agent_mode': 'live', 'status': 'needs_human', 'official_score': 2},
    {'agent_mode': 'live', 'status': 'needs_rescan'},
    {'agent_mode': 'live', 'status': 'auto_graded', 'official_score': None, 'total': 2},
    {'agent_mode': 'live', 'status': 'auto_graded', 'official_score': False},
    {'agent_mode': 'live', 'status': 'unknown', 'official_score': None},
    {'total': 2},
])
def test_export_rejects_inconsistent_status_and_formal_score(row):
    with pytest.raises(ValueError):
        official_scores({'case': row})


def test_release_audit_distinguishes_pending_unconfirmed_and_unbilled_from_pass():
    rows = {
        str(i): {'agent_mode': 'shadow', 'official_score': None,
                 'status': 'auto_graded' if i < 85 else 'needs_human', 'total': 6}
        for i in range(100)
    }
    confirmed = {str(i): 6 for i in range(85)}
    costs = {'read': {'yuan': 1}, 'first': {'yuan': 1}, 'retry': {'yuan': 1}}
    incomplete = audit_release(rows, {'0': 6}, costs)
    assert incomplete['usage_estimate_yuan_per_response'] == 0.03
    assert incomplete['gates']['large_error_rate_at_most_2_percent'] is None
    assert incomplete['gates']['billed_cost_at_most_0_03_yuan'] is None
    assert not incomplete['all_gates_pass']

    confirmed['0'] = 3
    assert audit_release(rows, confirmed, costs, billed_yuan='3.00')['all_gates_pass']
    assert not audit_release(rows, confirmed, costs, billed_yuan='3.0001')['all_gates_pass']
    confirmed['1'] = 9
    assert not audit_release(rows, confirmed, costs, billed_yuan='3.00')['all_gates_pass']


def test_release_audit_reports_sampling_uncertainty():
    assert upper_error_bound(0, 148) > .02
    assert upper_error_bound(0, 149) < .02
    assert upper_error_bound(1, 149) > upper_error_bound(0, 149)
    assert upper_error_bound(10, 10) == 1.0
