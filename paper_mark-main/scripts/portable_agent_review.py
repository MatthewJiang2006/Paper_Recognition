"""Question-specific evidence checks and score-impact tasks for the grading agent."""

from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from PIL import Image

from portable_review_triage import TRUNCATED
from portable_scoring import (MATH_TYPES, awarded_points, checked_judgment, citation, clear_line,
                              compare_math, line_ids, normalize, part_matches, validate_judgment)

VISUAL_RISKS = {
    '给分证据附近有含糊笔迹', '可能有相关模糊笔迹，初评未找到证据',
    '局部复读有冲突读法', '同一小问的数值赋值互相矛盾', '证据行有转写内容，卷面区段未知',
}
ADVISORY_RISKS = {'数学式未能自动核验', '多个评分点依赖这一行笔迹'}
PRINTED_HEADER = re.compile(r'^\s*\d{1,3}\s*[.．、]?\s*[(（]\s*(?:本题满分\s*)?\d{1,3}\s*分\s*[)）]\s*[设解答]?\s*$')
ACTION_LABELS = {'recrop': '扩裁或补扫', 'local_ocr': '局部独立识读', 'strong_review': '推导复核',
                 'rubric_review': '阅卷口径裁定', 'human_review': '人工核对'}


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_policy(bundle, question, points):
    profiles = bundle.get('questions') if isinstance(bundle, dict) else None
    if not isinstance(profiles, dict):
        raise ValueError('Agent 配置须包含 questions 映射')
    policy = profiles.get(fingerprint(question))
    if not isinstance(policy, dict) or not isinstance(policy.get('version'), str) or not policy['version'].strip():
        raise ValueError('Agent 配置没有匹配此题的版本')
    if 'prompt' in policy and (not isinstance(policy['prompt'], str) or not policy['prompt'].strip()):
        raise ValueError('独立核查题干须为非空文本')
    keys = {point['id'] for point in points}
    checks = policy.get('checks')
    if not isinstance(checks, dict) or not checks:
        raise ValueError('Agent 配置须有关键条件')
    for name, check in checks.items():
        if (not re.fullmatch(r'[a-z][a-z0-9_]*', name) or not isinstance(check, dict)
                or check.get('point') not in keys or not isinstance(check.get('condition'), str)
                or not check['condition'].strip()):
            raise ValueError(f'关键条件配置无效：{name}')
        kind = check.get('kind', 'proof')
        if kind != 'proof' and (kind not in MATH_TYPES or not isinstance(check.get('expected'), str)
                                or compare_math(kind, check['expected'], check['expected']) != 'equivalent'):
            raise ValueError(f'关键条件的预期数学量无效：{name}')
    oral = policy.get('rubric_review', {})
    if not isinstance(oral, dict) or any(key not in keys or not isinstance(note, str) or not note.strip()
                                        for key, note in oral.items()):
        raise ValueError('Agent 配置的口径裁定须引用评分点并给出理由')
    return policy


def cutoff_lines(lines):
    return {label for label, line in lines.items() if line['kind'] != 'crossed'
            and (re.search(r'截断|裁切|出框|贴边|被裁', line['text'])
                 or line['band'] == 3 and line['kind'] == 'unclear' and TRUNCATED.search(line['text']))}


def scope_by_heading(lines, parts):
    """Propose label changes using explicit headings in a sequential transcript."""
    top = {re.match(r'\d+', part)[0] for part in parts if re.fullmatch(r'\d+i*', part)}
    heading = re.compile(r'^\s*\(([1-9]\d?)\)\s*(?:\((i{1,2})\))?', re.I)
    nested = re.compile(r'^\s*\(([ivx]{1,5})\)', re.I)
    anchors = {}
    for label, line in lines.items():
        if line['kind'] != 'writing':
            continue
        text = unicodedata.normalize('NFKC', line['text'])
        match = heading.match(text)
        next_subpart = nested.match(text) if not match else None
        matched = match or next_subpart
        if not matched or text[matched.end():].lstrip().startswith(('=', '+', '-', '*', '/', '^', '×')):
            continue
        if match:
            anchors[label] = match[1] + (match[2] or '').lower()
        else:
            anchors[label] = next_subpart[1].lower()
    if len({part for part in anchors.values() if part in top}) < 2 and not any(
        part in parts - top for part in anchors.values()
    ):
        return lines
    result = {}
    active = None
    previous_band = 0
    latest_top = 0
    used = set()
    for label, line in lines.items():
        band = line['band']
        if not band or band < previous_band:
            active = None
        if label in anchors:
            candidate = anchors[label]
            if candidate[0].isalpha() and active:
                candidate = re.match(r'\d+', active)[0] + candidate
            number = re.match(r'\d+', candidate)
            ordinal = int(number[0]) if number else 0
            active = (candidate if band and ordinal and ordinal >= latest_top
                      and candidate not in used and candidate in parts | top else None)
            if active:
                latest_top = ordinal
                used.add(active)
        if active and line['kind'] in ('writing', 'unclear'):
            line = dict(line, part=active)
        result[label] = line
        previous_band = band
    return result


def substantive_line(line):
    return line['kind'] in ('writing', 'diagram') and not PRINTED_HEADER.fullmatch(line['text'])


def missing_transcript_ink(path, rows):
    """Spot substantial interior ink when the reader returned at most the printed heading."""
    if any(not PRINTED_HEADER.fullmatch(line['text']) for line in rows):
        return False
    try:
        with Image.open(path) as image:
            image = image.convert('L')
            image.thumbnail((260, 720), Image.Resampling.LANCZOS)
            width, height = image.size
            body = image.crop((round(.07 * width), round(.08 * height),
                               round(.94 * width), round(.94 * height)))
            ink = np.asarray(body) < 150
    except (OSError, Image.DecompressionBombError):
        return False
    counts = ink.sum(axis=1)
    # Ignore full-width printed rules and isolated speckles. This only triggers a reread.
    active = (counts >= max(5, round(.025 * ink.shape[1]))) & (counts < .55 * ink.shape[1])
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    return bool(len(starts) >= 4 and int(active.sum()) >= 20)


def scan_sources(data, directory, cards):
    sources = {}
    if not isinstance(data, dict) or data.keys() - cards.keys():
        raise ValueError('源扫描清单只能引用本批答卷')
    for sid, entry in data.items():
        if not isinstance(entry, dict) or not isinstance(entry.get('image'), str) or not entry['image'].strip():
            raise ValueError(f'{sid} 的源扫描路径无效')
        box = entry.get('box')
        expanded = entry.get('expanded_box', box)
        for rect in (box, expanded):
            if (not isinstance(rect, list) or len(rect) != 4
                    or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in rect)
                    or rect[0] >= rect[2] or rect[1] >= rect[3]):
                raise ValueError(f'{sid} 的裁图坐标无效')
        if not (expanded[0] <= box[0] < box[2] <= expanded[2] and expanded[1] <= box[1] < box[3] <= expanded[3]):
            raise ValueError(f'{sid} 的扩裁框须包含原答题区')
        sources[sid] = (directory / entry['image'], box, expanded)
    return sources


def recrop(source, target, *, expand):
    path, box, expanded = source
    if expand and box == expanded:
        return False
    try:
        with Image.open(path) as image:
            rect = tuple(round(value * size) for value, size in zip(expanded, image.size * 2))
            if rect[0] == rect[2] or rect[1] == rect[3]:
                return False
            target.parent.mkdir(parents=True, exist_ok=True)
            image.crop(rect).convert('RGB').save(target, quality=94, subsampling=0)
    except (OSError, Image.DecompressionBombError):
        return False
    return True


def critical_prompt(question_text, checks, points, lines):
    criteria = {point['id']: point for point in points}
    evidence = {label: {key: value for key, value in line.items() if key in ('text', 'part', 'kind', 'band')}
                for label, line in lines.items() if line['kind'] != 'crossed'}
    requested = {}
    for name, check in checks.items():
        point = criteria[check['point']]
        requested[name] = {'condition': check['condition'], 'kind': check.get('kind', 'proof'),
                           'part': point.get('part', ''), 'evidence_parts': point.get('evidence_parts', [])}
    fields = {name: {'state': 'yes/no/unclear', 'line': '', 'quote': '', 'reason': ''}
              for name in checks}
    for name, check in requested.items():
        if check['kind'] != 'proof':
            fields[name]['observed'] = ''
    return (
        '独立核对每个关键条件。只用卷面实际内容，不能用题目目标或参考结果补推导。认可等价证明。'
        '逐个条件返回 yes/no/unclear；yes 引用成立的行，no 引用最相关的行并说明错误或缺项。'
        '无法定位或看不清填 unclear。多行用逗号分隔行号，quote 用换行符逐行原样引用。'
        '数学量检查须在 observed 中填引文里的实际数学量。各条件独立判断，不给总分。'
        '只返回 JSON。必须逐一填写以下模板中的英文键，不能省略、增加或合并键，也不能用小问号替换键。\n'
        + json.dumps(fields, ensure_ascii=False)
        + '\n核查输入\n' + json.dumps({'question': question_text, 'checks': requested, 'lines': evidence},
                                      ensure_ascii=False)
    )


def valid_critical(data, checks):
    return validate_judgment(data, checks) and all(
        'observed' not in row or isinstance(row['observed'], str) for row in data.values()
    )


def supported_citation(judgment, evidence, point):
    source = citation(judgment, evidence, point)
    if not source or not clear_line(source) or source['unknown_location']:
        return None
    parts = [point.get('part'), *point.get('evidence_parts', [])]
    if any(not any(part_matches(part, evidence[label].get('part')) for part in parts)
           for label in source['ids']):
        return None
    return source


def critical_citation(judgment, evidence, point):
    """Recover formatting variants while checking every recovered line against the transcript."""
    if source := supported_citation(judgment, evidence, point):
        return judgment, source
    labels = line_ids(judgment['line'])
    quotes = judgment['quote'].splitlines()
    if not labels or not quotes:
        return judgment, None

    prefixed = [re.fullmatch(r'\s*([LR]\d{1,3})\s*[:：]\s*(.*?)\s*', quote) for quote in quotes]
    if all(prefixed) and tuple(match[1] for match in prefixed) == labels:
        cleaned = []
        for match in prefixed:
            text = match[2]
            if len(text) >= 2 and (text[0], text[-1]) in {('"', '"'), ('“', '”')}:
                text = text[1:-1]
            cleaned.append(text)
        repaired = dict(judgment, quote='\n'.join(cleaned))
        if source := supported_citation(repaired, evidence, point):
            return repaired, source

    # Some replies copy an entire paragraph while listing only selected line IDs.
    # Recover the span only if its endpoints were cited and every line was copied verbatim.
    prefixes = {label[0] for label in labels}
    if len(prefixes) == 1 and len(quotes) > len(labels):
        start, stop = int(labels[0][1:]), int(labels[-1][1:])
        span = tuple(f'{labels[0][0]}{i}' for i in range(start, stop + 1))
        if (len(span) == len(quotes) and len(span) <= 12 and set(labels) <= set(span)
                and all(label in evidence and normalize(quote) == normalize(evidence[label]['text'])
                        for label, quote in zip(span, quotes))):
            repaired = dict(judgment, line=','.join(span))
            if source := supported_citation(repaired, evidence, point):
                return repaired, source
    return judgment, None


def quotes_math(observed, quote):
    token = normalize(observed)
    math_chars = r'0-9A-Za-z.√/+−^*\-'
    return bool(token and re.search(rf'(?<![{math_chars}]){re.escape(token)}(?![{math_chars}])',
                                    normalize(quote)))


def check_conditions(policy, points, row, lines, replies, *, blank=False):
    criteria = {point['id']: point for point in points}
    results = {}
    for name, check in policy['checks'].items():
        key = check['point']
        response = replies.get(name) or {}
        item = row['items'].get(key, {})
        kind = check.get('kind', 'proof')
        if not response and kind != 'proof' and (verification := item.get('verification')):
            if verification.get('kind') == kind:
                response = dict(item, observed=verification.get('observed'), state='yes')
        state = 'no' if blank else 'unclear'
        supported = None
        if response.get('state') in ('yes', 'no'):
            response, supported = critical_citation(response, lines, criteria[key])
        if supported and not blank:
            if kind == 'proof':
                state = response['state']
            else:
                observed = response.get('observed')
                if isinstance(observed, str) and quotes_math(observed, response['quote']):
                    compared = compare_math(kind, observed, check['expected'])
                    state = {'equivalent': 'yes', 'different': 'no', 'unsupported': 'unclear'}[compared]
        results[name] = {'point': key, 'condition': check['condition'], 'state': state,
                         'line': response.get('line', '') if supported else '',
                         'reason': response.get('reason', '') if supported else ''}
    return results


def task(action, keys, reasons, labels, lines):
    return {'action': action, 'points': sorted(keys), 'reasons': reasons,
            'evidence': [{'line': label, 'band': lines[label]['band'], 'text': lines[label]['text']}
                         for label in sorted(labels) if label in lines]}


def group_visual(entries):
    """Merge points that depend on a shared stroke, including transitive overlap."""
    groups = []
    for key, labels in entries.items():
        joined = [group for group in groups if labels & group[1]]
        keys = {key}
        for other_keys, other_labels in joined:
            keys.update(other_keys)
            labels = labels | other_labels
        groups = [group for group in groups if group not in joined]
        groups.append((keys, labels))
    return groups


def score(points, states):
    awarded = awarded_points(points, {key: {'state': state} for key, state in states.items()})
    return sum(point['points'] for point in points if point['id'] in awarded)


def alternatives(points, keys, origins, lines, rereads, first, reviewed, states):
    criteria = {point['id']: point for point in points}
    versions = {}
    for label in sorted(origins):
        versions[label] = (label, lines[label], first)
        for rid, reading in rereads.items():
            if reading.get('aligns_to') == label:
                versions[rid] = (label, reading, reviewed)
    options = []
    for label, (origin, reading, decisions) in versions.items():
        proposed = {}
        for key in keys:
            judgment = decisions.get(key)
            if reading.get('alignment') == 'equivalent':
                judgment = first.get(key)
                label_to_check = origin
            else:
                label_to_check = label
            if not judgment or label_to_check not in line_ids(judgment['line']):
                continue
            evidence = lines | {label: reading} if label != origin else lines
            if supported_citation(judgment, evidence, criteria[key]):
                state = checked_judgment(judgment, evidence, criteria[key])['state']
                if state != 'unclear':
                    proposed[key] = state
        options.append({'line': label, 'origin': origin, 'band': reading['band'], 'text': reading['text'],
                        'point_states': proposed,
                        'total': score(points, states | proposed) if proposed.keys() == keys else None})
    return options


def review_disputes(policy, points, row, release, lines, rereads, first, reviewed, replies, *, blank=False):
    lines = lines or {}
    usable = {label: line for label, line in rereads.items() if line.get('alignment') == 'changed'}
    checks = check_conditions(policy, points, row, lines | usable, replies, blank=blank)
    states = {p['id']: row['items'].get(p['id'], {}).get('state',
              'yes' if row['items'].get(p['id'], {}).get('points') else 'no') for p in points}
    criteria = {point['id']: point for point in points}
    pending = set(release['disputed_points'])
    visual, proof, tasks = {}, {}, []
    if release['status'] == 'needs_rescan':
        pending = pending or set(states)
        labels = cutoff_lines(lines)
        tasks.append(task('recrop', pending, release['reason_codes'], labels, lines))
    elif 'read_coverage_gap' in release['reason_codes']:
        pending = set(states)
        tasks.append(task('local_ocr', pending, release['reason_codes'], lines, lines))
    elif not row['items'] or set(release['reason_codes']) & {'blank_unconfirmed', 'unreadable_writing',
                                                            'initial_judgment_unavailable'}:
        pending = set(states)
        tasks.append(task('human_review', pending, release['reason_codes'], (), lines))
    else:
        origins = {}
        for key, item in row['items'].items():
            refs = set(line_ids(first.get(key, {}).get('line', ''))) | set(line_ids(item['line']))
            refs = {rereads.get(label, {}).get('aligns_to') or label for label in refs}
            refs.update(r['aligns_to'] for r in rereads.values() if key in r.get('for_points', []) and r.get('aligns_to'))
            origins[key] = refs & lines.keys()
        for key in sorted(pending):
            if VISUAL_RISKS.intersection(row['flags'].get(key, [])) or row['items'][key].get('location_unknown'):
                part = criteria[key].get('part')
                visual[key] = origins[key] | {label for label, line in lines.items()
                                             if line['kind'] == 'unclear' and part_matches(part, line.get('part'))}
            else:
                proof[key] = list(row['flags'].get(key, [])) or ['评分判断仍有分歧']
        visual_labels = set().union(*visual.values())
        for key, labels in origins.items():
            if key not in visual and visual_labels.intersection(labels):
                visual[key] = labels & visual_labels
                pending.add(key)
                proof.pop(key, None)
        for key in sorted({value['point'] for value in checks.values()}):
            group = [value for value in checks.values() if value['point'] == key]
            confirmed = (all(value['state'] == 'yes' for value in group) if states[key] == 'yes'
                         else states[key] == 'no' and any(value['state'] == 'no' for value in group))
            if not confirmed:
                pending.add(key)
                if key not in visual:
                    proof.setdefault(key, []).extend(value['condition'] for value in group)
        for key, note in policy.get('rubric_review', {}).items():
            pending.add(key)
            visual.pop(key, None)
            proof.pop(key, None)
            tasks.append(task('rubric_review', {key}, [note], (), lines))
        for keys, labels in group_visual(visual):
            item = task('local_ocr', keys, sorted({reason for key in keys for reason in row['flags'].get(key, [])})
                        or ['需要核对笔迹位置'], labels, lines)
            item['alternatives'] = alternatives(points, keys, labels, lines, rereads, first, reviewed, states)
            tasks.append(item)
        for key, reasons in sorted(proof.items()):
            labels = set(line_ids(row['items'][key]['line']))
            labels.update(label for value in checks.values() if value['point'] == key for label in line_ids(value['line']))
            if not labels:
                permitted = [criteria[key].get('part'), *criteria[key].get('evidence_parts', [])]
                labels = {label for label, line in lines.items() if line['kind'] != 'crossed'
                          and any(part_matches(part, line.get('part')) for part in permitted)}
            tasks.append(task('strong_review', {key}, reasons, labels, lines | usable))
    low = score(points, states | dict.fromkeys(pending, 'no'))
    high = score(points, states | dict.fromkeys(pending, 'yes'))
    return {'checks': checks, 'tasks': tasks, 'disputed_points': sorted(pending),
            'score_bounds': {'min': low, 'max': high}}
