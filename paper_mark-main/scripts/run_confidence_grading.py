"""Grade one batch with confidence-guided visual review during scoring."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from PIL import Image

import portable_model_api as models
from portable_scoring import awarded_points, citation, line_ids, line_map, part_matches, possible_impact
from portable_scoring import validate_judgment, validate_read, validate_rubric
from run_portable_grading import Run, RATES, crop_bands, dump, exclusive_output, read_json, report, structured

LEVELS = ('high', 'medium', 'low')
VISUAL_RATE = (.8, 2.8, .23)
READ = """逐行照抄匿名答卷。图片依次为全图、上、中、下重叠区，重复行只记一次。
写错也照抄，划掉标 crossed，图上标记标 diagram，常规文字公式标 writing，看不清标 unclear。
grade confidence: high=这一行读清；medium=有具体疑符；low=关键内容有多种读法或看不清。
doubt 写具体疑符或空字符串。band 是位置 1/2/3。part 只填能确认的小问标签，未知填空。
把可能漏抄的区域对应小问放在 gaps，无法定位填 "*"。若题区边缘笔迹被截断，cutoff=true。
只输出 JSON，例如 {"lines":[{"band":1,"part":"1","kind":"writing","text":"x=1","confidence":"high","doubt":""}],"gaps":[],"cutoff":false}。空白 lines=[]。"""

JUDGE = """按给出的细则逐项看学生笔迹。只依据学生确实写出的内容；划去的行不可引用。
yes=满足，no=不满足，unclear=无法判断。yes 引用足以得分的原行，no 如有相关行也引用。
只在置信中低、漏读或其他图像疑点可能改变本项给分时写 look=true。若疑点无论怎样读都不改分，
在 reason 写明原因，stable=true；其余 stable=false。笔迹清楚但证明逻辑仍无法判断填 unclear。
疑似没写及归属不清时可以要求看图。需引用多行时 line 用逗号分隔，quote 按原文逐行换行。
只输出 JSON 对象，每个评分点一个键，值形如
{"state":"yes/no/unclear","line":"L1","quote":"原文","reason":"简短理由","look":false,"stable":false}。"""

REVIEW = """直接看所附答卷图，独立重读争议笔迹。图片编号见输入，0 是整题图，1/2/3 是上中下区。
只返回用于这些评分点的相关笔迹。R1 是输出 lines 数组的第 1 条，R2 是第 2 条，依此类推，不能沿用原 L 行编号或卷面行号。每行注明 band、part、kind、text、confidence、doubt。
即使看的是编号 0 的整图，也按笔迹在整题图的位置标 band：上=1、中=2、下=3。只有确实不能定位才标 0，不要猜位置。
同一行只抄一次。置信 high=看清，medium=个别符号存疑，low=关键笔迹有多种读法或看不清。
明确核对每个评分点。判 yes 或依据已看到的笔迹判 no 时，引用 R 行，必要时也引用清晰 L 行。输出前检查每个 R 编号在最终 lines 数组中存在，quote 与所引 text 逐行对应；多行引文用换行分隔。若仍无法给出有效引文或无法确定区段，填 unclear。
若完整审看了小问所在题区且该小问确实无作答，用 state=no、absent=true、line 和 quote 留空。
只看到局部图时不得用 absent。存在可疑漏读、关键置信不高或推导逻辑存疑，填 unclear。
reading 是本项所需笔迹的识读信心，scoring 是按细则判分的信心，两者分别用 high/medium/low。
只输出 JSON：{"lines":[{"band":1,"part":"1","kind":"writing","text":"x=1","confidence":"high","doubt":""}],
"judgments":{"评分点ID":{"state":"yes/no/unclear","line":"R1","quote":"原文","reason":"简短依据",
"reading":"high","scoring":"high","absent":false}}}。"""
CUTOFF_REVIEW = """
本卷需要检查题区边缘。额外返回 cutoff 字段：有明确笔迹延伸至图框并被物理截断填 true；
能确认未发生物理截断填 false；看不清边缘填 null。未写完、只写小问号或留白不等于截断。"""


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def valid_lines(data):
    originals = data.get('lines')
    if not isinstance(originals, list) or any(
        not isinstance(row, dict) or row.get('confidence') not in LEVELS
        or not isinstance(row.get('doubt'), str) or not isinstance(row.get('text'), str)
        or not row['text'].strip() for row in originals
    ):
        return False
    cleaned = {'lines': originals}
    if not validate_read(cleaned):
        return False
    data['lines'] = [row | {'confidence': raw['confidence'], 'doubt': raw['doubt']}
                     for row, raw in zip(cleaned['lines'], originals)]
    return True


def valid_read(data):
    return (type(data.get('cutoff')) is bool and isinstance(data.get('gaps'), list)
            and all(isinstance(part, str) and part for part in data['gaps']) and valid_lines(data))


def recover_empty_diagram(data):
    """Some transcriptions include an empty placeholder for the printed diagram."""
    rows = data.get('lines')
    if not isinstance(rows, list):
        return False
    kept = [row for row in rows if not (isinstance(row, dict) and row.get('kind') == 'diagram'
                                       and isinstance(row.get('text'), str) and not row['text'].strip())]
    if not kept or len(kept) == len(rows):
        return False
    data['lines'] = kept
    return valid_read(data)


def valid_first(data, keys):
    return validate_judgment(data, keys) and all(
        type(row.get('look')) is bool and type(row.get('stable')) is bool for row in data.values())


def valid_review(data, keys, *, check_cutoff=False):
    judgments = data.get('judgments')
    return (not check_cutoff or ('cutoff' in data and (
                data['cutoff'] is None or type(data['cutoff']) is bool))) and (
            isinstance(judgments, dict) and validate_judgment(judgments, keys)
            and all(row.get('reading') in LEVELS and row.get('scoring') in LEVELS
                    and type(row.get('absent')) is bool for row in judgments.values())
            and valid_lines(data))


def scoped_lines(point, lines):
    parts = [point.get('part'), *point.get('evidence_parts', [])]
    return {label: row for label, row in lines.items() if row['kind'] != 'crossed'
            and any(part_matches(part, row['part']) for part in parts)}


def clear_source(judgment, lines, point, *, allow_uncertain=False):
    source = citation(judgment, lines, point)
    if not source or source['unknown_location'] or source['kind'] != 'writing':
        return None
    if not allow_uncertain and any(lines[label]['confidence'] != 'high' for label in source['ids']):
        return None
    return source


def review_targets(points, judgments, lines, gaps):
    targets = {}
    for point in points:
        key = point['id']
        row = judgments[key]
        scoped = scoped_lines(point, lines)
        refs = line_ids(row['line'])
        source = clear_source(row, lines, point, allow_uncertain=True) if row['line'] else None
        gap = '*' in gaps or any(part_matches(point.get('part'), part) for part in gaps)
        lacks_coverage = not any(line['part'] and line['kind'] in ('writing', 'diagram')
                                 for line in scoped.values())
        weak = any(lines[label]['confidence'] != 'high' for label in refs if label in lines)
        bad_quote = bool(row['line']) and not source
        needed = (row['look'] or gap or (row['state'] == 'yes' and not source)
                  or (row['state'] != 'yes' and lacks_coverage)
                  or ((weak or bad_quote) and (row['state'] == 'no' or not row['stable'])))
        if needed:
            labels = set(refs) & scoped.keys()
            relevant = labels or scoped.keys()
            bands = {scoped[label]['band'] for label in relevant}
            targets[key] = sorted(bands) if bands and 0 not in bands and not (gap or lacks_coverage) else [0]
    return targets


def repair_review_citation(row, evidence, point):
    """Repair IDs only, with a unique in-scope exact transcript match per quote."""
    ref = re.sub(r'[\r\n]+', ',', row['line'].strip())
    fixed = dict(row, line=ref)
    if clear_source(fixed, evidence, point, allow_uncertain=True):
        return fixed
    ids = line_ids(ref)
    quotes = re.split(r'\s+(?:/|\|)\s+|\r?\n', row['quote'])
    if not ids or len(ids) != len(quotes):
        return row
    found = []
    for label, quote in zip(ids, quotes):
        candidates = [key for key in scoped_lines(point, evidence)
                      if key[0] == label[0] and clear_source(
                          dict(row, line=key, quote=quote), evidence, point, allow_uncertain=True)]
        # Keep an already valid ID; otherwise do not guess among matches.
        if label in candidates:
            found.append(label)
        elif len(candidates) == 1:
            found.append(candidates[0])
        else:
            return row
    repaired = dict(row, line=','.join(found))
    if clear_source(repaired, evidence, point, allow_uncertain=True):
        return repaired
    return row


def final_judgments(points, first, lines, reread, targets, whole_image):
    new_lines = line_map(reread['lines'], 'R') if reread else {}
    evidence = lines | new_lines
    final = {}
    for point in points:
        key = point['id']
        row = first[key]
        if key not in targets:
            final[key] = row
            continue
        reviewed = reread['judgments'].get(key) if reread else None
        if reviewed and reviewed['scoring'] == 'high':
            reviewed = repair_review_citation(reviewed, evidence, point)
            refs = line_ids(reviewed['line'])
            source = clear_source(reviewed, evidence, point)
            confirmed_missing = (reviewed['reading'] == 'high' and reviewed['state'] == 'no'
                                 and reviewed['absent'] and whole_image
                                 and not reviewed['line'] and not reviewed['quote']
                                 and not any(line['part'] for line in scoped_lines(point, new_lines).values()))
            confirmed_quote = (reviewed['state'] in ('yes', 'no') and not reviewed['absent']
                               and source and any(label in new_lines for label in refs)
                               and (reviewed['reading'] == 'high' or (
                                   reviewed['reading'] == 'medium' and reviewed['state'] == 'yes'
                                   and row['state'] == 'yes')))
            if confirmed_missing or confirmed_quote:
                final[key] = reviewed
                continue
        reason = reviewed['reason'] if reviewed else '未取得可用的 GLM 看图回复'
        final[key] = dict(row, state='unclear', reason=reason)
    return final, evidence


def scoring_row(points, judgments, evidence, *, initial=None, issue=None, targets=None, vision=False):
    targets = targets or {}
    waiting = {key for key, row in judgments.items() if row['state'] == 'unclear'}
    awarded = awarded_points(points, judgments)
    items = {}
    for point in points:
        key = point['id']
        row = judgments[key]
        source = citation(row, evidence, point)
        reason = row['reason']
        if row['state'] == 'yes' and key not in awarded:
            reason = '未满足必需的前置评分点。' + reason
        items[key] = {
            'name': point['name'], 'points': point['points'] if key in awarded else 0, 'max': point['points'],
            'line': row['line'] if source else '', 'quote': row['quote'] if source else '',
            'band': source['band'] if source else 0, 'bands': source['bands'] if source else [],
            'earned': reason if key in awarded else '', 'lost': reason if key not in awarded else '',
            'uncertain': reason if key in waiting else '', 'impact': point['points'] if key in waiting else 0,
        }
    total = sum(item['points'] for item in items.values()) if initial is not None else None
    status = 'needs_rescan' if issue in ('image_unavailable', 'suspected_crop_cutoff') else (
        'needs_human' if waiting or issue else 'auto_graded')
    return {
        'total': total, 'initial': initial, 'initial_valid': initial is not None, 'items': items,
        'status': status, 'agent_mode': 'shadow', 'official_score': None,
        'reason_codes': [issue] if issue else ['score_unresolved'] if waiting else [],
        'disputed_points': sorted(waiting), 'image_issue': issue == 'image_unavailable',
        'triggered_impact': possible_impact(points, targets), 'unresolved_impact': possible_impact(points, waiting),
        'visual_requested': list(targets), 'visual_valid': vision,
    }


def grade(question, rubric, cards, run):
    points = validate_rubric(question, rubric)
    if rubric.get('question', question) != question:
        raise ValueError('评分表与题目不匹配')
    keys = [point['id'] for point in points]
    parts = sorted({point['part'] for point in points if point.get('part')})
    read_prompt = READ + '\n本题小问标签：' + compact(parts)
    jobs, signatures, bands, issues = {}, {}, {}, {}
    for sid, path in cards.items():
        if not sid.isascii() or not sid.isalnum():
            raise ValueError('答卷编号须为匿名英数字')
        try:
            signatures[sid] = sha256(path.read_bytes()).hexdigest()
            bands[sid] = crop_bands(path, run.path / 'views' / sid)
        except (OSError, Image.DecompressionBombError):
            issues[sid] = 'image_unavailable'
            continue
        jobs[sid] = (([path, *bands[sid]], read_prompt), [signatures[sid], read_prompt, models.DOUBAO])
    reads = run.jobs('read', jobs, run.ark, lambda _, response: structured(response, valid_read))
    for sid in jobs.keys() - reads.keys():
        for response in run.raw['read'][sid]['attempts']:
            if recovered := structured(response, recover_empty_diagram):
                reads[sid] = recovered
                break

    initial_jobs, evidence = {}, {}
    context = {'question': question, 'criteria': points}
    for sid, read in reads.items():
        lines = evidence[sid] = line_map(read['lines'])
        prompt = JUDGE + '\n' + compact(context | {'lines': lines, 'gaps': read['gaps']})
        initial_jobs[sid] = (prompt, [prompt, models.GLM])
    first = run.jobs('first', initial_jobs, run.text,
                     lambda _, response: structured(response, lambda data: valid_first(data, keys)))

    visual_jobs, targets, full = {}, {}, {}
    for sid, judgments in first.items():
        lines = evidence[sid]
        cutoff = reads[sid]['cutoff']
        targets[sid] = plan = review_targets(points, judgments, lines, ['*'] if cutoff else reads[sid]['gaps'])
        if not plan:
            continue
        selected = sorted({band for requested in plan.values() for band in requested})
        full[sid] = 0 in selected or len(selected) == 3
        images = [cards[sid]] if full[sid] else [bands[sid][band - 1] for band in selected]
        prompt = REVIEW + (CUTOFF_REVIEW if cutoff else '') + '\n' + compact({
            'question': question,
            'criteria': [point for point in points if point['id'] in plan],
            'images': [0] if full[sid] else selected,
            'transcript': {label: row for label, row in lines.items()
                           if any(label in scoped_lines(point, lines) for point in points if point['id'] in plan)},
            'targets': plan,
        })
        visual_jobs[sid] = ((images, prompt), [signatures[sid], prompt, models.GLM])
    vision = run.jobs('visual', visual_jobs,
                      lambda payload, _: models.glm_image(*payload, run.keys['glm'], 4096),
                      lambda sid, response: structured(response, lambda data: valid_review(
                          data, targets[sid], check_cutoff=reads[sid]['cutoff'])),
                      attempts=1)

    results = {}
    for sid in cards:
        if sid not in first:
            issue = issues.get(sid) or ('read_unavailable' if sid not in reads else 'initial_judgment_unavailable')
            unresolved = {key: {'state': 'unclear', 'line': '', 'quote': '', 'reason': '本项待处理'} for key in keys}
            results[sid] = scoring_row(points, unresolved, {}, issue=issue)
            continue
        initial_awards = awarded_points(points, first[sid])
        initial = sum(point['points'] for point in points if point['id'] in initial_awards)
        judgments, sources = final_judgments(points, first[sid], evidence[sid], vision.get(sid), targets[sid],
                                             full.get(sid, False))
        issue = ('suspected_crop_cutoff' if reads[sid]['cutoff']
                 and vision.get(sid, {}).get('cutoff') is not False else None)
        results[sid] = scoring_row(points, judgments, sources, initial=initial, issue=issue,
                                  targets=targets[sid], vision=sid in vision)
    costs = {stage: models.usage_cost([answer for entry in cache.values() for answer in entry['attempts']],
                                     *(VISUAL_RATE if stage == 'visual' else RATES[stage]))
             for stage, cache in run.raw.items()}
    dump(run.path / 'costs.json', costs)
    dump(run.path / 'line_confidence.json', reads)
    dump(run.path / 'first_judgments.json', first)
    dump(run.path / 'visual_targets.json', targets)
    dump(run.path / 'visual_judgments.json', vision)
    dump(run.path / 'predictions.json', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('question', 'rubric', 'cards', 'out'):
        parser.add_argument(f'--{arg}', required=True, type=Path)
    args = parser.parse_args()
    question = read_json(args.question)
    rubric = read_json(args.rubric)
    cards = {sid: args.cards.resolve().parent / path for sid, path in read_json(args.cards).items()}
    out = args.out.resolve()
    if not cards:
        parser.error('答卷清单为空')
    with exclusive_output(out):
        results = grade(question, rubric, cards, Run(out))
        report(out, question, cards, results)


if __name__ == '__main__':
    main()
