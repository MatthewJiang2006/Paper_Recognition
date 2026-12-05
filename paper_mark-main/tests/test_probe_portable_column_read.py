from PIL import Image
import pytest

from probe_portable_column_read import fixed_point_replay, read_regions


def test_column_masks_preserve_only_the_assigned_side_and_reject_overlaps(tmp_path):
    photo = tmp_path / 'paper.png'
    Image.new('RGB', (240, 400), 'black').save(photo)
    left = [(0, 0), (.47, 0), (.47, 1), (0, 1)]
    right = [(.53, 0), (1, 0), (1, 1), (.53, 1)]
    views = read_regions(photo, {'1': left, '2': right}, tmp_path / 'views')
    with Image.open(views['1']) as image:
        assert image.getpixel((20, 200))[0] < 10
        assert image.getpixel((180, 200))[0] > 245
    with pytest.raises(ValueError, match='有重叠'):
        read_regions(photo, {'1': left, '2': left}, tmp_path / 'overlapping')


def test_fixed_point_replay_requires_an_independently_supported_line_family_and_stays_pending():
    points = [{'id': '2.2', 'part': '2', 'points': 3, 'requires': []}]
    lines = {'L3': {'kind': 'writing', 'part': '2', 'text': 'AB=mx+(-m/2+3)y=4'},
             'L4': {'kind': 'writing', 'part': '2', 'text': r'过点(\frac{2}{3},\frac{4}{3})'}}
    candidate = {'total': 0, 'items': {'2.2': {'state': 'no'}}}
    witness = {'criterion': '2.2', 'equation_line': 'L3', 'coordinate_line': 'L4', 'parameter': 'm',
               'equation': r'm x - \frac {1}{2} m y + 3 y = 4', 'coordinate': r'(\frac {2}{3}, \frac {4}{3})'}
    verified = fixed_point_replay(points, lines, candidate, witness)
    assert verified['candidate_total'] == 3
    assert verified['status'] == 'needs_human' and verified['official_score'] is None
    assert fixed_point_replay(points, lines, candidate, witness | {'equation': 'my/2+3y=4'}) is None
    assert fixed_point_replay(points, lines, candidate, witness | {'coordinate': '(0,4/3)'}) is None
    repeated_line = 'm(3x+3y-6)=0'
    assert fixed_point_replay(points, lines | {'L3': lines['L3'] | {'text': repeated_line}}, candidate,
                              witness | {'equation': repeated_line}) is None
