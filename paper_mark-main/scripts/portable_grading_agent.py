"""Phase-one publication gate for fresh and cached portable grading results."""

from decimal import Decimal, InvalidOperation
from math import exp, expm1, log, log1p

from PIL import Image

from portable_scoring import line_ids

AGENT_MODES = ('shadow', 'live')
POLICY_VERSION = 'publication-v1'
PUBLISHABLE = ('auto_graded', 'human_graded')
PENDING = ('needs_human', 'needs_rescan')
CUTOFF = '卷底笔迹疑似被裁切'
EVIDENCE_RISKS = {
    '读法或给分条件有疑问',
    '得分引文找不到或引用了划掉的笔迹',
    '给分证据附近有含糊笔迹',
    '程序核验发现引文与待核对的数学量不同',
    '同一小问的数值赋值互相矛盾',
    '可能有相关模糊笔迹，初评未找到证据',
    '局部复读有冲突读法',
}
REASON_LABELS = {
    'image_unavailable': '答题区图片缺失或无法打开',
    'suspected_crop_cutoff': '答题区可能裁缺，需核对源图',
    'read_unavailable': '重试后仍未获得有效转写',
    'read_coverage_gap': '原图有笔迹，转写可能遗漏了作答',
    'initial_judgment_unavailable': '未获得有效初评，需人工确认',
    'blank_unconfirmed': '未找到可用笔迹，尚未确认空白',
    'unreadable_writing': '识读仅找到无法辨认的作答笔迹',
    'evidence_unlocated': '给分依据未完整定位到原图',
    'score_unresolved': '仍有可能影响给分的争议',
    'critical_review_required': '关键评分条件或阅卷口径仍需确认',
    'positive_recheck_pending': '原图发现可能补分的证据，拟调整分值待确认',
}


def confirmed_blank(path):
    """Confirm only uniformly light pixels. Other apparent blanks require review."""
    try:
        with Image.open(path) as image:
            extrema = image.convert('RGB').getextrema()
    except (OSError, Image.DecompressionBombError):
        return False
    return all(low == high >= 245 for low, high in extrema)


def decision(row, evidence, *, mode, image_issue=None, blank_confirmed=False):
    if mode not in AGENT_MODES:
        raise ValueError('未知阅卷 Agent 模式')
    items = row['items']
    cutoff = {key for key, reasons in row['flags'].items() if CUTOFF in reasons}
    unlocated = {key for key, item in items.items() if item['points'] and item.get('location_unknown')}
    unresolved = {key for key, item in items.items() if item['impact']}
    # Agreement on the same transcription does not clear a defect in that evidence.
    unresolved.update(key for key, reasons in row['flags'].items()
                      if EVIDENCE_RISKS.intersection(reasons)
                      and not any(label.startswith('R') for label in line_ids(items.get(key, {}).get('line', ''))))
    reasons = []
    status = 'needs_human'
    if image_issue or cutoff:
        status = 'needs_rescan'
        reasons.append(image_issue or 'suspected_crop_cutoff')
    elif evidence is None:
        reasons.append('read_unavailable')
    else:
        if not row['initial_valid']:
            reasons.append('initial_judgment_unavailable')
            unresolved.update(items)
        kinds = {line['kind'] for line in evidence.values()}
        if not kinds - {'crossed'} and not blank_confirmed:
            reasons.append('blank_unconfirmed')
        elif 'unclear' in kinds and not kinds & {'writing', 'diagram'}:
            reasons.append('unreadable_writing')
        if unlocated:
            reasons.append('evidence_unlocated')
        if row['unresolved_impact'] or unresolved:
            reasons.append('score_unresolved')
        if not reasons:
            status = 'auto_graded'
    return {
        'agent_mode': mode,
        'policy_version': POLICY_VERSION,
        'status': status,
        'official_score': row['total'] if mode == 'live' and status == 'auto_graded' else None,
        'disputed_points': sorted(cutoff | unlocated | unresolved),
        'reason_codes': reasons,
    }


def official_scores(predictions):
    """Read formal scores only, validating every record before exporting any."""
    if not predictions:
        raise ValueError('没有可导出的正式阅卷批次')
    scores = {}
    for sid, row in predictions.items():
        if row.get('agent_mode') != 'live':
            raise ValueError('正式成绩只能从 live 模式结果导出')
        status, score = row.get('status'), row.get('official_score')
        if status in PUBLISHABLE and type(score) is int and score >= 0:
            scores[sid] = score
        elif status not in PENDING or 'official_score' not in row or score is not None:
            raise ValueError(f'{sid} 的正式成绩与状态不一致')
    return scores


def upper_error_bound(errors, measured):
    """Invert the binomial lower tail for a one-sided 95% confidence bound."""
    if errors == measured:
        return 1.0
    log_alpha = log(.05)
    if not errors:
        return -expm1(log_alpha / measured)
    coefficients = [0.0]
    for count in range(1, errors + 1):
        coefficients.append(coefficients[-1] + log(measured - count + 1) - log(count))
    lower, upper = 0.0, 1.0
    for _ in range(52):
        p = (lower + upper) / 2
        yes, no = log(p), log1p(-p)
        terms = [coef + count * yes + (measured - count) * no for count, coef in enumerate(coefficients)]
        peak = max(terms)
        if peak + log(sum(exp(term - peak) for term in terms)) > log_alpha:
            lower = p
        else:
            upper = p
    return upper


def audit_release(predictions, human_scores, usage_costs, *, billed_yuan=None):
    """Measure the goal against independently confirmed scores and the entire batch cost."""
    if not predictions or not isinstance(human_scores, dict):
        raise ValueError('须提供非空 Agent 批次和人工确认成绩映射')
    modes = {row.get('agent_mode') for row in predictions.values()}
    if len(modes) != 1 or not modes <= set(AGENT_MODES):
        raise ValueError('须提供同一模式的 Agent 批次')
    if human_scores.keys() - predictions.keys():
        raise ValueError('人工确认成绩含有本批之外的答卷')
    if any(type(value) is not int or value < 0 for value in human_scores.values()):
        raise ValueError('人工确认成绩须为非负整数')
    shadow = modes == {'shadow'}
    published = {} if shadow else official_scores(predictions)
    automatic = {}
    for sid, row in predictions.items():
        status = row.get('status')
        if status not in (*PUBLISHABLE, *PENDING) or shadow and row.get('official_score') is not None:
            raise ValueError(f'{sid} 的状态与 Agent 模式不一致')
        if status == 'auto_graded':
            value = row.get('total') if shadow else published[sid]
            if type(value) is not int or value < 0:
                raise ValueError(f'{sid} 缺少有效自动评分')
            automatic[sid] = value
    confirmed = automatic.keys() & human_scores.keys()
    missing = automatic.keys() - confirmed
    large = [sid for sid in sorted(confirmed) if abs(automatic[sid] - human_scores[sid]) >= 3]
    total = len(predictions)
    estimated_yuan = sum((Decimal(str(stage['yuan'])) for stage in usage_costs.values()), Decimal(0))
    actual = None
    if billed_yuan is not None:
        try:
            actual = Decimal(str(billed_yuan))
        except InvalidOperation as error:
            raise ValueError('已结算 API 费用须为非负金额') from error
        if not actual.is_finite() or actual < 0:
            raise ValueError('已结算 API 费用须为非负金额')
    coverage_gate = len(automatic) * 100 >= total * 85
    error_gate = len(large) * 50 <= len(confirmed) if automatic and not missing else None
    cost_gate = actual <= Decimal('0.03') * total if actual is not None else None
    return {
        'mode': next(iter(modes)),
        'responses': total,
        'automatic': len(automatic),
        'coverage': len(automatic) / total,
        'human_confirmed_automatic': len(confirmed),
        'missing_human_confirmation': sorted(missing),
        'large_errors': large,
        'large_error_rate': len(large) / len(confirmed) if confirmed else None,
        'large_error_rate_upper_95': upper_error_bound(len(large), len(confirmed))
                                     if confirmed and not missing else None,
        'usage_estimate_yuan_per_response': float(estimated_yuan / total),
        'billed_yuan_per_response': float(actual / total) if actual is not None else None,
        'gates': {'coverage_at_least_85_percent': coverage_gate,
                  'large_error_rate_at_most_2_percent': error_gate,
                  'billed_cost_at_most_0_03_yuan': cost_gate},
        'all_gates_pass': coverage_gate and error_gate is True and cost_gate is True,
    }
