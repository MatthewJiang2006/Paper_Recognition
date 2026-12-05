import json

import pytest
from PIL import Image

from portable_model_api import image_url
from prepare_grading_batches import LEGACY, collect, prepare, read_json


def setup_batch(tmp_path):
    # Use the actual frozen crop implementation with a synthetic two-page map.
    legacy = tmp_path / 'legacy'
    (legacy / 'configs').mkdir(parents=True)
    (legacy / 'src').symlink_to(LEGACY / 'src', target_is_directory=True)
    page = lambda q, extra: {'size': [40, 30], 'columns': [[0, 40]], 'questions': [
        {'q': q, 'type': 'subjective', 'col': 1, 'y0': 5, 'y1': 25, **extra}]}
    map_path = legacy / 'configs/question_map.json'
    map_path.write_text(json.dumps({'_paper': 'test edition', 'Math': {'pages': {
        '1': page('16', {}), '2': page('16-part2', {'continues': '16'})}}}))
    config = tmp_path / 'config.json'
    question = {'max': 1, 'prompt': 'test question', 'answer': 'test solution'}
    criterion = {'id': 'p1', 'points': 1, 'name': 'step', 'evidence': 'show step',
                 'alternatives': 'equivalent', 'carry': 'none', 'requires': []}
    config.write_text(json.dumps({'paper': 'test edition', 'subject': 'Math', 'questions': {
        '16': {'question': question, 'rubric': {'criteria': [criterion]}}}}))
    mask = tmp_path / 'mask'
    source = mask / 'Math/Math_masked/source1'
    source.mkdir(parents=True)
    Image.new('L', (40, 30), 40).save(source / 'scan第1页.jpg')
    Image.new('L', (40, 30), 80).save(source / 'scan第2页.jpg')
    return legacy, mask, config, source


def test_bridge_stitches_and_collects_without_hiding_missing_pages(tmp_path):
    legacy, mask, config, _ = setup_batch(tmp_path)
    out = tmp_path / 'batch'
    batch = prepare(legacy, mask, 'test edition', config, ['source1', 'missing'], out)
    first, second = batch['students']
    cards = read_json(out / 'q16/cards.json')
    assert cards == {first: f'crops/{first}.png'}
    assert first.isascii() and first.isalnum()
    assert image_url(out / 'q16' / cards[first]).startswith('data:image/png;base64,')
    assert 'source1' not in (out / 'batch.json').read_text()
    assert batch['rejected'][second]['16']['pages'] == [1, 2]
    with Image.open(out / 'q16' / cards[first]) as img:
        assert img.size == (40, 52)
        assert [img.getpixel((5, y)) for y in (5, 25, 40)] == [40, 255, 80]
    results = tmp_path / 'results/q16'
    results.mkdir(parents=True)
    assert collect(out, results.parent)['cards'][first]['16'] == {'status': 'pending'}
    pred = {'status': 'auto_graded', 'agent_mode': 'shadow', 'official_score': None, 'total': 0}
    (results / 'predictions.json').write_text(json.dumps({first: pred}))
    assert collect(out, results.parent)['cards'][first]['16']['provisional_score'] == 0
    (results / 'predictions.json').write_text(json.dumps({first: dict(pred, official_score=0)}))
    with pytest.raises(ValueError, match='影子'):
        collect(out, results.parent)


def test_bridge_checks_version_and_does_not_publish_partial_cross_page_crop(tmp_path):
    legacy, mask, config, source = setup_batch(tmp_path)
    out = tmp_path / 'batch'
    with pytest.raises(ValueError, match='卷版'):
        prepare(legacy, mask, 'other edition', config, ['source1'], out)
    assert not out.exists()
    # Wrong dimensions on the continuation: reject the whole question.
    Image.new('L', (41, 30)).save(source / 'scan第2页.jpg')
    batch = prepare(legacy, mask, 'test edition', config, ['source1'], out)
    assert read_json(out / 'q16/cards.json') == {}
    assert batch['rejected'][batch['students'][0]]['16']['pages'] == [2]
    with pytest.raises(FileExistsError):
        prepare(legacy, mask, 'test edition', config, ['source1'], out)
