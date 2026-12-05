from PIL import Image, ImageDraw
import pytest

from portable_form import inspect_blank, raster
import run_portable_grading as grading


def printed_card(path):
    image = Image.new('L', (240, 460), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 25, 61, 30), fill=10)
    draw.line((45, 31, 60, 37), fill=10, width=2)
    image.save(path)
    return image


def test_blank_form_registration_keeps_faint_handwriting(tmp_path):
    reference = tmp_path / 'reference.png'
    scan = tmp_path / 'scan.png'
    image = printed_card(reference)
    image.save(scan)
    assert inspect_blank(raster(reference), raster(scan))['status'] == 'blank_candidate'
    draw = ImageDraw.Draw(image)
    draw.line((120, 160, 137, 175), fill=203, width=2)
    image.save(scan)
    assert inspect_blank(raster(reference), raster(scan))['status'] == 'residual_ink'


def test_blank_form_preflight_avoids_model_requests_and_cannot_be_used_for_live(tmp_path, monkeypatch):
    reference = tmp_path / 'reference.jpg'
    scan = tmp_path / 'scan.jpg'
    printed_card(reference).save(scan)
    question = {'max': 1, 'prompt': '写结果', 'answer': '1'}
    rubric = {'criteria': [{'id': 'value', 'name': '结果', 'points': 1, 'requires': [], 'part': '1',
                            'evidence': '写出 1', 'alternatives': '接受等价数值', 'carry': '可独立给分'}]}
    policy = {'version': 'form-test', 'checks': {'value': {'point': 'value', 'condition': '实际给出结论'}}}
    monkeypatch.setattr(grading.models, 'key_for', lambda _: '')

    def unexpected(*args):
        raise AssertionError('空白底图通过时不应调用模型')

    for callback in ('ark', 'text', 'ocr'):
        monkeypatch.setattr(grading.Run, callback, unexpected)
    cards = {'blank': scan}
    run = grading.Run(tmp_path / 'out')
    rows = grading.grade(question, rubric, cards, run, agent_mode='shadow', agent_policy=policy,
                         blank_form=reference)
    assert rows['blank']['total'] == 0
    assert rows['blank']['status'] == 'auto_graded'
    assert rows['blank']['official_score'] is None
    assert sum(stage['requests'] for stage in run.costs().values()) == 0
    stale = printed_card(scan)
    ImageDraw.Draw(stale).text((70, 130), 'x=1', fill=0)
    stale.save(scan)
    replayed = grading.agent_predictions(rows, {'blank': {}}, cards, mode='shadow', rubric=rubric, policy=policy)
    assert replayed['blank']['status'] == 'needs_human'
    with pytest.raises(ValueError, match='仅用于影子对照'):
        grading.grade(question, rubric, cards, run, agent_mode='live', agent_policy=policy, blank_form=reference)
