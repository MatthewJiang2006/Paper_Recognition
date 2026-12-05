"""Prioritize likely score-changing questions while retaining all risk annotations."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
import re

from portable_scoring import (citation, clear_line, compare_math, line_ids, normalize, part_matches,
                              possible_impact)

TRIAGE_MODES = ('all', 'by_impact', 'grouped')
MIN_IMPACT = 3
TRUNCATED = re.compile(r'截断|裁切|出框|贴边|被裁|…|\.\.\.')


@dataclass(frozen=True)
class ReviewPlan:
    visual: dict
    text: frozenset
    impact: int

    @property
    def bands(self):
        return {band for anchors in self.visual.values() for band, _ in anchors}


def mark_cutoff(points, lines, judgments, flags):
    visible_cutoffs = {key for key, line in lines.items()
                       if line['band'] == 3 and line['kind'] != 'crossed' and TRUNCATED.search(line['text'])}
    for point in points:
        key = point['id']
        row = judgments[key]
        if visible_cutoffs.intersection(line_ids(row['line'])):
            flags.setdefault(key, []).append('卷底笔迹疑似被裁切')


def plan_review(points, lines, judgments, flags, initial_valid):
    if not initial_valid:
        return ReviewPlan({}, frozenset(flags), possible_impact(points, flags))

    visual, text = {}, set()
    for point in points:
        key = point['id']
        if key not in flags:
            continue
        row = judgments[key]
        cited = citation(row, lines)
        source = lines.get(row['line'])
        anchors = []
        inconsistent = any('矛盾' in reason or ('数学量不同' in reason and row['state'] == 'yes')
                           for reason in flags[key])
        if source and source['band'] and source['kind'] != 'crossed' and (
            not clear_line(source) or inconsistent or TRUNCATED.search(source['text'])
        ):
            anchors = [(source['band'], source['text'])]
        elif not cited and row['state'] != 'yes':
            anchors = [(line['band'], line['text']) for line in lines.values()
                       if line['band'] and line['kind'] == 'unclear'
                       and (not line.get('part') or line.get('part') == point.get('part'))]
        if anchors:
            visual[key] = anchors
        elif row['state'] == 'unclear' or (row['state'] == 'yes' and not cited) or inconsistent:
            text.add(key)

    impact = possible_impact(points, visual.keys() | text)
    if impact < MIN_IMPACT:
        return ReviewPlan({}, frozenset(), impact)
    return ReviewPlan(visual, frozenset(text), impact)


def materially_changed(before, after):
    if not clear_line(after):
        return False
    a, b = normalize(before), normalize(after['text'])
    if not a or not b or a == b:
        return False
    a_head, a_sep, a_value = a.partition('=')
    b_head, b_sep, b_value = b.partition('=')
    if a_sep and b_sep and a_head == b_head:
        for kind in ('number', 'coordinate', 'range'):
            if compare_math(kind, a_value, b_value) == 'equivalent':
                return False
    if compare_math('equation', a, b) == 'equivalent':
        return False
    if compare_math('number', a, b) == 'equivalent':
        return False
    match = SequenceMatcher(a=a, b=b, autojunk=False)
    return match.find_longest_match().size >= 2 and match.ratio() >= .7


def points_to_judge(plan, rereads):
    improved = {
        key for key, anchors in plan.visual.items()
        if any(zone == line['band'] and materially_changed(old, line)
               for zone, old in anchors for line in rereads.values())
    }
    return plan.text | improved


def review_anchors(points, lines, judgments, flags):
    """Record the original disputed strokes, without supplying any expected answer."""
    anchors = {}
    for point in points:
        key = point['id']
        if key not in flags:
            continue
        row = judgments[key]
        source = citation(row, lines, point)
        ids = line_ids(row['line'])
        selected = [label for label in ids if label in lines and lines[label]['kind'] != 'crossed'
                    and (not clear_line(lines[label]) or not lines[label]['band']
                         or TRUNCATED.search(lines[label]['text']) or not source
                         or '矛盾' in ' '.join(flags[key]))]
        if not selected and not source:
            selected = [label for label, line in lines.items() if line['kind'] == 'unclear'
                        and part_matches(point.get('part'), line.get('part'))]
        anchors[key] = selected
    shared = Counter(label for selected in anchors.values() for label in selected)
    return {key: [label for label in selected if lines[label]['band'] or shared[label] > 1]
            for key, selected in anchors.items()}


def grouped_review(points, lines, judgments, flags, anchors, initial_valid):
    if not initial_valid:
        return ReviewPlan({}, frozenset(flags), possible_impact(points, flags))

    criteria = {point['id']: point for point in points}
    weak = {'数学式未能自动核验', '多个评分点依赖这一行笔迹'}
    strong = {key for key, reasons in flags.items() if set(reasons) - weak}
    # Connect risks only with a shared stroke, nearby lines in a common part, or a hard dependency.
    refs = {key: set(line_ids(judgments[key]['line'])) | set(anchors[key]) for key in flags}
    position = {label: index for index, label in enumerate(lines)}

    def related(left, right):
        if left in criteria[right]['requires'] or right in criteria[left]['requires']:
            return True
        if refs[left] & refs[right]:
            return True
        if criteria[left].get('part') != criteria[right].get('part'):
            return False
        return any(a in position and b in position and lines[a]['band'] == lines[b]['band']
                   and abs(position[a] - position[b]) <= 2 for a in refs[left] for b in refs[right])

    remaining = set(flags)
    selected = set()
    while remaining:
        group = {remaining.pop()}
        frontier = group.copy()
        while frontier:
            left = frontier.pop()
            connected = {right for right in remaining if related(left, right)}
            group.update(connected)
            frontier.update(connected)
            remaining.difference_update(connected)
        if group & strong and possible_impact(points, group) >= MIN_IMPACT:
            selected.update(group)

    locations = anchor_bands(lines, {key: anchors[key] for key in selected})
    text = {key for key in selected if not locations.get(key) or (
        judgments[key]['state'] == 'yes' and not citation(judgments[key], lines, criteria[key])
    )}
    return ReviewPlan(locations, frozenset(text), possible_impact(points, selected))


def anchor_bands(lines, anchors):
    locations = {}
    for key, labels in anchors.items():
        if labels:
            locations[key] = [(band, label) for label in labels
                              for band in ([lines[label]['band']] if lines[label]['band'] else (1, 2, 3))]
    return locations


ARRAY = re.compile(r'\\begin\s*\{(array|aligned|gathered|align\*?|cases)\}\s*(?:\{[lcr|]+\})?'
                   r'(.*?)\\end\s*\{\1\}', re.DOTALL)


def ocr_rows(text, band):
    """Split only printed row separators, retaining the original OCR reply in the request cache."""
    text = ARRAY.sub(lambda match: '\n' + re.sub(r'\\\\(?:\[[^\]]*\])?', '\n', match[2]) + '\n', text)
    for row in text.splitlines():
        row = row.strip().strip('$').strip()
        if not row or row.startswith('!['):
            continue
        # Spacing between a LaTeX command and its argument does not change the formula.
        row = re.sub(r'(\\[a-zA-Z]+)\s+(?=\{)', r'\1', row)
        yield {'band': band, 'kind': 'writing', 'text': row}


def stroke_signature(text):
    text = normalize(text)
    text = re.sub(r'\\(?:therefore|displaystyle|mathrm)\b|[∴⇒]|\^(?:\((\d+)\))', r'\1', text)
    text = re.sub(r'\\(sin|cos|tan)(?![a-z])', r'\1', text)
    return text.replace('sqrt', '√').replace('θ', '').replace(r'\theta', '')


def alignment_score(before, after):
    a, b = map(stroke_signature, (before, after))
    if not a or not b:
        return 0
    name, equals, _ = a.partition('=')
    if a == b or (equals and name and b.startswith(name + '=') and equivalent_reading(before, after)):
        return 1
    # Parentheses around printed LaTeX fractions are representation, not extra ink.
    a = re.sub(r'[()]', '', a.lower())
    b = re.sub(r'[()]', '', b.lower())
    a = re.sub(r'看不清|模糊|疑似|无法辨认', '?', a)
    # A placeholder can stand for a short mark such as a radical or an exponent.
    digits = re.findall(r'\d+', a)
    if digits and not set(digits) & set(re.findall(r'\d+', b)):
        return 0
    matcher = SequenceMatcher(a=a, b=b, autojunk=False)
    if matcher.find_longest_match().size < 2:
        return 0
    score = max(matcher.ratio(), sum(item.size for item in matcher.get_matching_blocks()) / len(a) * .91)
    head_a, sep_a, tail_a = a.rpartition('=')
    head_b, sep_b, tail_b = b.rpartition('=')
    if sep_a and sep_b and '?' in tail_a and len(tail_a) >= 5:
        pattern = '.{0,2}'.join(map(re.escape, tail_a.split('?')))
        if head_a[:3] == head_b[:3] and re.fullmatch(pattern, tail_b):
            score = max(score, .78)
    return score


def equivalent_reading(before, after):
    a, b = map(normalize, (before, after))
    if a == b:
        return True
    a_head, a_sep, a_value = a.partition('=')
    b_head, b_sep, b_value = b.partition('=')
    if a_sep and b_sep and a_head == b_head and any(
        compare_math(kind, a_value, b_value) == 'equivalent' for kind in ('number', 'coordinate', 'range')
    ):
        return True
    return any(compare_math(kind, a, b) == 'equivalent' for kind in ('number', 'equation'))


def align_rereads(lines, rereads, locations):
    """Link a fragment to one source line and reject competing readings of its uncertain marks."""
    eligible = {(band, label) for entries in locations.values() for band, label in entries}
    candidates = defaultdict(list)
    for rid, row in rereads.items():
        row.update(aligns_to='', for_points=[], alignment='unmatched')
        if not clear_line(row):
            continue
        scores = sorted(((alignment_score(line['text'], row['text']), label)
                         for label, line in lines.items() if line['band'] in (0, row['band'])), reverse=True)
        if not scores:
            continue
        score, label = scores[0]
        if ((row['band'], label) not in eligible or score < .67
                or (len(scores) > 1 and score - scores[1][0] < .035)):
            continue
        if lines[label]['kind'] == 'crossed':
            continue
        candidates[label].append((score, rid))

    for label, matches in candidates.items():
        score, rid = max(matches)
        row = rereads[rid]
        # Compare close competitors by the overlapping literal fragment. Accept crop overlap
        # only where the texts explicitly agree on the shared mathematical suffix.
        max_score = score - .08
        text = stroke_signature(row['text']).lower()
        competing = []
        for other_score, other in matches:
            if other == rid or other_score < max_score:
                continue
            alternative = stroke_signature(rereads[other]['text']).lower()
            match = SequenceMatcher(a=text, b=alternative, autojunk=False).find_longest_match()
            if (not equivalent_reading(row['text'], rereads[other]['text'])
                    and not (match.size >= 12 and match.a + match.size == len(text)
                             and match.b + match.size == len(alternative))):
                competing.append(other)
        if competing:
            for marked in [rid, *competing]:
                entry = rereads[marked]
                entry.update(aligns_to=label, alignment='conflict',
                             for_points=sorted(key for key, entries in locations.items()
                                               if (entry['band'], label) in entries))
            continue
        keys = sorted(key for key, entries in locations.items() if (row['band'], label) in entries)
        equivalent = equivalent_reading(lines[label]['text'], row['text'])
        row.update(aligns_to=label, for_points=keys,
                   part=lines[label].get('part', ''),
                   alignment='equivalent' if equivalent else 'changed' if not clear_line(lines[label]) else 'conflict')
    return rereads
