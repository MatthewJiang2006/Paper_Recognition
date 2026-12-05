"""Evaluate separate transcription of answer regions identified on the original scan."""

import argparse
from hashlib import sha256
from pathlib import Path
import re

from PIL import Image, ImageChops, ImageDraw

from grading_common import read_json
from portable_scoring import (awarded_points, clear_line, compare_math, confirms_fixed_point, finish,
                              line_map, risks, validate_judgment, validate_read, validate_rubric)
from run_portable_grading import DOUBAO, READ_PROMPT, Run, dump, exclusive_output, judge_prompt, models, structured


def read_regions(source, regions, target):
    with Image.open(source) as opened:
        original = opened.convert('RGB')
    output = {}
    masks = []
    width, height = original.size
    for part, polygon in regions.items():
        if not part.isascii() or not part.isalnum() or len(polygon) < 3 or any(
            len(pair) != 2 or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in pair)
            for pair in polygon
        ):
            raise ValueError('须提供有小问编号、以像素比例定义的有效区域')
        mask = Image.new('1', original.size)
        ImageDraw.Draw(mask).polygon([(round(x * (width - 1)), round(y * (height - 1)))
                                     for x, y in polygon], fill=1)
        if not mask.getbbox():
            raise ValueError('识别区域没有可用像素')
        area = mask.histogram()[255]
        for prior, prior_area in masks:
            overlap = ImageChops.logical_and(mask, prior).histogram()[255]
            if overlap > max(2, round(.005 * min(area, prior_area))):
                raise ValueError('小问区域有重叠，须先确认分界')
        masks.append((mask, area))
        paper = Image.new('RGB', original.size, 'white')
        paper.paste(original, mask=mask.convert('L'))
        paper.thumbnail((1080, 1600), Image.Resampling.LANCZOS)
        target.mkdir(parents=True, exist_ok=True)
        output[part] = target / f'{part}.jpg'
        paper.save(output[part], quality=94)
    return output


def fixed_point_replay(points, lines, candidate, observation):
    """Replay a rubric point against a crop reread and its supporting transcript lines."""
    key = observation['criterion']
    point = next(p for p in points if p['id'] == key)
    labels = [observation[field] for field in ('equation_line', 'coordinate_line')]
    if len(set(labels)) != 2 or any(not clear_line(lines.get(label)) or lines[label]['part'] != point['part']
                                   for label in labels):
        return None
    equation = re.sub(r'\s+', '', observation['equation'])
    coordinate = re.sub(r'\s+', '', observation['coordinate'])
    support = '='.join(lines[labels[0]]['text'].split('=')[-2:])
    if coordinate not in re.sub(r'\s+', '', lines[labels[1]]['text']):
        return None
    if (compare_math('equation', equation, support) != 'equivalent'
            or not confirms_fixed_point(equation, coordinate, parameter=observation['parameter'])):
        return None
    judgments = {code: {'state': item['state']} for code, item in candidate['items'].items()}
    judgments[key]['state'] = 'yes'
    earned = awarded_points(points, judgments)
    return {'baseline_total': candidate['total'],
            'candidate_total': sum(p['points'] for p in points if p['id'] in earned),
            'criterion': key, 'supporting_lines': {label: lines[label]['text'] for label in labels},
            'observation': observation, 'status': 'needs_human', 'official_score': None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'decisions', 'manifest', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--history', type=Path)
    parser.add_argument('--replay-fixed-points', type=Path, help='用保存的局部复读和佐证行做离线核验')
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if out in (source, args.decisions.resolve()):
        parser.error('输出目录须独立于原批次')
    question, rubric, cards = (read_json(source / f'{name}.json') for name in ('question', 'rubric', 'cards'))
    points = validate_rubric(question, rubric)
    old = read_json(args.decisions / 'predictions.json')
    regions = read_json(args.manifest)
    expected_parts = {p['part'] for p in points if p.get('part')}
    if any(sid not in old or old[sid]['agent_mode'] != 'shadow' or set(boxes) != expected_parts
           for sid, boxes in regions.items()):
        parser.error('只测试影子批次，区域清单须覆盖答卷全部小问')
    if args.replay_fixed_points:
        with exclusive_output(out):
            evidence, candidates = (read_json(out / f'{name}.json') for name in ('evidence', 'candidate_scores'))
            observed = read_json(args.replay_fixed_points)
            if not observed.keys() <= regions.keys() & evidence.keys() & candidates.keys():
                parser.error('离线核验仅适用于已完成分区试验的答卷')
            replay = {sid: fixed_point_replay(points, evidence[sid], candidates[sid], witness)
                      for sid, witness in observed.items()}
            dump(out / 'fixed_point_replay.json', replay)
        print(f'固定点核验通过 {sum(result is not None for result in replay.values())}/{len(replay)} 份')
        return
    with exclusive_output(out):
        run = Run(out)
        jobs = {}
        for sid, boxes in regions.items():
            photo = source / (old[sid].get('recrop_image') or cards[sid])
            views = read_regions(photo, boxes, out / 'crops' / sid)
            for part, view in views.items():
                prompt = ('输入只有一张图，它是在原始答卷中人工标出的一处完整小问区域。'
                          f'它属于第 {part} 小问。空白遮盖区域是其他小问，保持空白。'
                          '逐行读原笔迹，特别注意下标、系数、题号和划掉的计算。下面的输出格式依然适用；'
                          'band 依据当前图完整高度从上到下分为三个区段。'
                          + READ_PROMPT.split('逐行抄', 1)[1])
                jobs[f'{sid}-{part}'] = (([view], prompt),
                                         [DOUBAO, prompt, sha256(view.read_bytes()).hexdigest()])
        reads = run.jobs('read', jobs, run.ark,
                         lambda _, response: structured(response, validate_read), attempts=1)
        evidence = {sid: line_map([line | {'part': part} for part in boxes
                                   for line in reads[f'{sid}-{part}']['lines']])
                    for sid, boxes in regions.items() if all(f'{sid}-{part}' in reads for part in boxes)}
        first = {}
        for sid, rows in evidence.items():
            instructions = judge_prompt(question, points, rows)
            first[sid] = (instructions, [models.GLM, instructions])
        judged = run.jobs('first', first, run.text, lambda _, response: structured(
            response, lambda value: validate_judgment(value, [p['id'] for p in points])))
        result = {}
        for sid, judgments in judged.items():
            rows = evidence[sid]
            flagged = risks(points, rows, judgments)
            result[sid] = finish(points, rows, judgments, flagged, {}, {})
        dump(out / 'evidence.json', evidence)
        dump(out / 'judgments.json', judged)
        costs = run.costs()
        dump(out / 'costs.json', costs)
        dump(out / 'candidate_scores.json', result)
    comparison = {sid: {'before': old[sid]['total'], 'after': row['total'], 'status': 'needs_human'}
                  for sid, row in result.items()}
    if args.history:
        history = read_json(args.history)
        for sid, info in comparison.items():
            info['historical'] = history[sid]
    dump(out / 'comparison.json', comparison)
    print(comparison, 'estimated_yuan', sum(c['yuan'] for c in costs.values()))


if __name__ == '__main__':
    main()
