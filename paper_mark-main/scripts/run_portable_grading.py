"""Prepare, calibrate, grade and evaluate a portable question rubric."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from html import escape
import json
from os.path import relpath
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from PIL import Image

from portable_agent_review import (ACTION_LABELS, ADVISORY_RISKS, VISUAL_RISKS, cutoff_lines,
                                   critical_prompt, load_policy, missing_transcript_ink, recrop,
                                   review_disputes, scan_sources, scope_by_heading, substantive_line,
                                   valid_critical)
from portable_grading_agent import (AGENT_MODES, REASON_LABELS, audit_release, confirmed_blank,
                                    decision, official_scores)
from portable_form import inspect_blank, raster
from portable_scoring import (REVIEW_POLICIES, calibrate, compare_rubrics, finish, line_ids, line_map,
                              nearby_weights, possible_impact, risks, validate_judgment, validate_read,
                              validate_rubric)
import portable_model_api as models
from portable_review_triage import (TRIAGE_MODES, align_rereads, anchor_bands, grouped_review, mark_cutoff,
                                    ocr_rows, plan_review, review_anchors)
from grading_common import BANDS, ROOT, metrics, parse, read_json

DOUBAO = models.DOUBAO
RATES = {'read': (.8, 2.7, .16), 'first': (.8, 2.8, .8),
         'review': (.8, 2.7, .16), 'read_retry': (.8, 2.7, .16),
         'reread': (.2, .2), 'rubric': (.8, 2.8, .8), 'expanded_read': (.8, 2.7, .16),
         'critical': (.8, 2.8, .8), 'coverage_read': (.8, 2.7, .16)}
DEFAULT_REVIEW_POLICY = 'new_evidence'
DEFAULT_TRIAGE = 'all'


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def question_text(question):
    return f"题干\n{question['prompt']}\n参考解\n{question['answer']}"


@contextmanager
def exclusive_output(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / '.run.lock').open('a') as handle:
        try:
            flock(handle, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('该输出目录正在执行，请为并行任务使用另一个目录') from error
        yield


def structured(response, validator):
    value = parse(response, validator)
    if value is not None or response.get('finish_reason') != 'stop':
        return value
    text = response.get('text')
    if not isinstance(text, str):
        return None
    blocks = re.findall(r'^\s*```(?:json)?[ \t]*\n(.*?)^\s*```[ \t]*$', text, re.MULTILINE | re.DOTALL)
    if len(blocks) == 1:
        return parse(dict(response, text=blocks[0]), validator)
    try:
        value, _ = json.JSONDecoder().raw_decode(text.lstrip())
    except ValueError:
        return None
    return value if isinstance(value, dict) and validator(value) else None


class Run:
    def __init__(self, path, *, reference=None, reuse_only=('read', 'read_retry', 'first')):
        self.path = path
        self.reference = reference
        self.reuse_only = frozenset(reuse_only)
        self.raw = {}
        self.shared_requests = {}
        self.expanded = set()
        self.keys = {name: models.key_for(name) for name in ('doubao', 'glm')}

    def jobs(self, stage, jobs, call, validate, attempts=2):
        path = self.path / f'{stage}_requests.json'
        cache = read_json(path) if path.is_file() else {}
        reference_path = self.reference / path.name if self.reference else None
        shared = read_json(reference_path) if reference_path and reference_path.is_file() else {}
        reuse_only = self.reference is not None and stage in self.reuse_only
        self.raw[stage] = {}
        self.shared_requests[stage] = 0
        results = {}
        adopted = False
        for attempt in range(attempts):
            pending = {}
            for key, (payload, fingerprint) in jobs.items():
                if key in results:
                    continue
                digest = sha256(json.dumps(fingerprint, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                cache_key = f'{key}:expanded' if stage in ('first', 'reread', 'review', 'critical') and (
                    key.split('-', 1)[0] in self.expanded) else key
                if cache_key not in cache and shared.get(cache_key, {}).get('fingerprint') == digest:
                    cache[cache_key] = {**shared[cache_key], 'shared_attempts': len(shared[cache_key]['attempts'])}
                    adopted = True
                entry = cache.setdefault(cache_key, {'fingerprint': digest, 'attempts': []})
                if entry['fingerprint'] != digest:
                    raise ValueError(f'{stage} 的输入已变化，请使用新输出目录')
                self.raw[stage][key] = entry
                for response in entry['attempts']:
                    if (answer := validate(key, response)) is not None:
                        results[key] = answer
                        break
                if (not reuse_only and key not in results and attempt >= entry.get('shared_attempts', 0)
                    and (len(entry['attempts']) <= attempt
                                           or 'usage' not in entry['attempts'][attempt]
                                           or entry['attempts'][attempt]['usage'] is None)):
                    pending[key] = payload
            if pending:
                print(f'{self.path.name} {stage} 第 {attempt + 1} 轮 {len(pending)} 请求', flush=True)
            with ThreadPoolExecutor(max_workers=5) as executor:
                futures = {executor.submit(call, payload, attempt): key for key, payload in pending.items()}
                for future in as_completed(futures):
                    key = futures[future]
                    try:
                        response = future.result()
                    except OSError as error:
                        response = {'error': type(error).__name__}
                    entry = self.raw[stage][key]['attempts']
                    if len(entry) <= attempt:
                        entry.append(response)
                    else:
                        entry[attempt] = response
                    if (answer := validate(key, response)) is not None:
                        results[key] = answer
                    dump(path, cache)
            if len(results) == len(jobs):
                break
        if adopted:
            dump(path, cache)
        self.shared_requests[stage] = sum(entry.get('shared_attempts', 0) for entry in self.raw[stage].values())
        if jobs.keys() - results.keys():
            print(f'{self.path.name} {stage} 缺 {len(jobs.keys() - results.keys())} 个有效回复', flush=True)
        return results

    def text(self, prompt, attempt):
        return models.glm_text(prompt, self.keys['glm'], (4096, 8192)[attempt])

    def ark(self, payload, attempt):
        images, prompt = payload
        if not self.keys['doubao']:
            return {'error': 'missing_key'}
        if attempt:
            prompt += '\n只输出完整 JSON。公式优先用 Unicode，避免 LaTeX 转义。'
        return models.ark(images, prompt, self.keys['doubao'], (3300, 5200)[attempt])

    def ocr(self, image, attempt):
        if not self.keys['glm']:
            return {'error': 'missing_key'}
        return models.ocr(image, self.keys['glm'])

    def costs(self):
        return {stage: models.usage_cost([response for job in cache.values() for response in job['attempts']],
                                           *RATES[stage]) for stage, cache in self.raw.items()}

    def additional_costs(self):
        return {stage: models.usage_cost([response for job in cache.values()
                                          for response in job['attempts'][job.get('shared_attempts', 0):]],
                                         *RATES[stage]) for stage, cache in self.raw.items()}


def prepare(question, run):
    template = ('{"criteria":[{"id":"1","part":"1","name":"简短名称","points":1,'
                '"evidence":"可见给分证据","alternatives":"等价写法及可省略步骤",'
                '"carry":"独立给分：说明条件","requires":[]}]}')
    prompt = (
        f"{question_text(question)}\n为这道满分 {question['max']} 分的题拟定试用评分细则。"
        "把不同实质给分拆成不重复的评分点，分值必须为正整数且总和等于满分。"
        "每项列出证据、可接受的等价解法与合理省略、前面算错时是否仍可独立给分。"
        "carry 必须以下面三种前缀之一开头，再解释实际条件。"
        "独立给分：前置点未拿分也可给本项，requires 留空。"
        "承接给分：学生沿用前错但后续有效也可给本项，requires 留空。"
        "必须前置：明确不允许承接给分，requires 列出严格必需且此前已列出的评分点编号。"
        "例如正确算出对立事件个数可以独立给分，即使总样本数错了，也不能把总数点列入 requires。"
        "part 填学生写在卷面上的小问编号，无小问填空字符串。输出 JSON。\n" + template
    )

    def validate(_, response):
        def rubric_ok(data):
            try:
                points = validate_rubric(question, data)
                return all(
                    point['carry'].startswith('必须前置：') if point['requires']
                    else point['carry'].startswith(('独立给分：', '承接给分：'))
                    for point in points
                )
            except ValueError:
                return False

        return structured(response, rubric_ok)

    drafts = run.jobs('rubric', {'rubric': (prompt, prompt)}, run.text, validate)
    if not drafts:
        raise RuntimeError('没有生成有效评分表，已记录请求，可重跑')
    rubric = dict(drafts['rubric'], status='provisional', question=question)
    dump(run.path / 'rubric.json', rubric)
    dump(run.path / 'costs.json', run.costs())
    return rubric


def crop_bands(source, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image = image.convert('RGB')
        targets = [directory / f'{index}.jpg' for index in (1, 2, 3)]
        for target, (start, stop) in zip(targets, BANDS):
            cropped = image.crop((0, round(image.height * start), image.width, round(image.height * stop)))
            cropped = cropped.resize((round(cropped.width * 1.45), round(cropped.height * 1.45)),
                                     Image.Resampling.LANCZOS)
            cropped.save(target, quality=94, subsampling=0)
    return targets


READ_PROMPT = (
    '照抄这一道题的匿名答卷，首图是全图，后三图对应上中下三区，编号 1、2、3。'
    '逐行抄有意义的文字或式子，跨区重复只记录一次。学生写错照抄。保留图上实际有的标记。'
    '有涂掉的行标 crossed，无法可靠辨认标 unclear 并在 text 中用 ? 代替疑符，同一行的其他字符照抄。'
    '正常文字或公式标 writing，图上单独标注才用 diagram。part 填看到的小问号，没把握填空字符串。'
    '不推导、不纠错、不补全；空白返回空数组。只输出 JSON，形如 '
    '{"lines":[{"band":1,"part":"1","kind":"writing","text":"x=1"}]}。'
)
AGENT_READ_PROMPT = READ_PROMPT + (
    '若卷面边缘有笔迹可见被截断，保留可见内容，kind 填 unclear，text 加上「笔迹被裁切」。'
    '学生实际写的省略号照抄。'
)

JUDGE_PROMPT = (
    '逐项核查给分条件，直接引用给出的笔迹，禁止引用参考答案来代替学生笔迹。'
    '接受卷面已有且实质等价的证明，划掉的行不能引用，正确结论不能代替所需证明。'
    'yes 必须原样引用具体行或图上的标记，no 写明缺失条件或具体错误，unclear 说明哪处读法会改变给分。'
    '一项需要多行时，line 用逗号列出每行编号，quote 按相同顺序用换行分开逐行引文。'
    '只引用同一小问，除非评分点的 evidence_parts 明确允许跨问取证。'
    '同一行确实支持多个点时可以重复引用。前错后续按对应条件判断。'
    '如果这个点需要比较数、坐标、方程或范围，且能从原引文逐字提取表达式，可加 check 字段，'
    '字段 kind 为 number/coordinate/equation/range，observed 是原引文字串，expected 是应有数学量。'
    '不要换写 observed，不能核验的证明省略 check。输出 JSON，每个指定评分点一个编号键，'
    '值为 {"state":"yes/no/unclear","line":"L1 或空字符串","quote":"原样引文或空字符串","reason":"具体简短理由"}。'
)


def judge_prompt(question, points, lines, review_lines=None):
    criteria = json.dumps(points, ensure_ascii=False)
    evidence = json.dumps({label: {field: value for field, value in line.items() if field != 'normalized'}
                           for label, line in lines.items()}, ensure_ascii=False)
    review = ''
    if review_lines:
        review = ('\n同一题局部独立识读，R 编号注明对应的原行和适用评分点，只能在这些评分点引用。'
                  '用复读结果补清原行的问号或含糊笔迹时，必须引用对应的 R 编号和 R 行原文。'
                  '需要结合其他清晰原行时，可同时引用该 R 行和其他 L 行，每行分别引文。'
                  '不要引用含问号的旧行声称符号已确认，不能把复读读出的结论当成缺失的证明。'
                  '原转写和局部转写冲突，若无法确定且会改分，填 unclear。\n'
                  + json.dumps(review_lines, ensure_ascii=False))
    return f'{JUDGE_PROMPT}\n{question_text(question)}\n评分点\n{criteria}\n学生笔迹\n{evidence}{review}'


def read_ocr(_, response):
    text = response.get('text')
    return text.strip() if isinstance(text, str) and text.strip() else None


def review_context(lines, changed):
    """Keep the disputed original lines and their immediate context."""
    labels = list(lines)
    neighbors = set()
    for label in {line['aligns_to'] for line in changed.values()}:
        index = labels.index(label)
        neighbors.update(labels[max(0, index - 1):index + 2])
    return {label: line for label, line in lines.items() if label in neighbors}


def recover_read(run, missing, bands, signatures, *, stage='read_retry'):
    jobs = {}
    for sid in missing:
        for band, image in enumerate(bands[sid], 1):
            prompt = (f'只看这张局部图，这是整道题的区段 {band}，每行 band 固定填 {band}。'
                      '保留局部图看得到的笔迹，不确定小问归属时 part 留空。'
                      '逐行' + READ_PROMPT.split('逐行', 1)[1])
            jobs[f'{sid}-{band}'] = (([image], prompt), [signatures[sid], prompt, DOUBAO])
    pieces = run.jobs(stage, jobs, run.ark, lambda _, response: structured(response, validate_read))
    recovered = {}
    for sid in missing:
        if not all(f'{sid}-{band}' in pieces for band in (1, 2, 3)):
            continue
        lines = []
        seen = set()
        for band in (1, 2, 3):
            for row in pieces[f'{sid}-{band}']['lines']:
                token = (row['kind'], row['text'])
                if token not in seen:
                    seen.add(token)
                    lines.append(dict(row, band=band))
        recovered[sid] = {'lines': lines}
    return recovered


def unscored_row():
    return {'initial': None, 'total': None, 'initial_valid': False, 'items': {}, 'flags': {},
            'triggered_impact': 0, 'unresolved_impact': 0, 'reviewed': False, 'reread_bands': []}


def recover_crops(run, sources, reads, paths, bands, signatures, image_issues):
    expanded = {}
    for sid, source in sources.items():
        data = reads.get(sid)
        cutoff = data is not None and cutoff_lines(line_map(data['lines']))
        if data is not None and not cutoff:
            continue
        target = run.path / 'expanded' / f'{sid}.jpg'
        if recrop(source, target, expand=cutoff):
            try:
                detail = crop_bands(target, run.path / 'expanded' / 'views' / sid)
            except OSError:
                continue
            expanded[sid] = (target, detail, sha256(target.read_bytes()).hexdigest())
    jobs = {sid: (([target, *detail], AGENT_READ_PROMPT), [signature, AGENT_READ_PROMPT, DOUBAO])
            for sid, (target, detail, signature) in expanded.items()}
    recovered = run.jobs('expanded_read', jobs, run.ark, lambda _, response: structured(response, validate_read))
    for sid, data in recovered.items():
        if sid in reads and (cutoff_lines(line_map(data['lines'])) or not data['lines']):
            continue
        paths[sid], bands[sid], signatures[sid] = expanded[sid]
        reads[sid] = data
        image_issues.pop(sid, None)
        run.expanded.add(sid)


def grade(question, rubric, cards, run, *, review_policy=DEFAULT_REVIEW_POLICY, triage=DEFAULT_TRIAGE,
          agent_mode=None, agent_policy=None, sources=None, scope_headings=False, blank_form=None):
    if triage not in TRIAGE_MODES:
        raise ValueError('未知复核筛查方式')
    if agent_mode is not None and agent_mode not in AGENT_MODES:
        raise ValueError('未知阅卷 Agent 模式')
    if agent_policy and not agent_mode:
        raise ValueError('按题复核需要启用阅卷 Agent 模式')
    if scope_headings and (not agent_policy or agent_mode != 'shadow'):
        raise ValueError('小问标题重定位目前仅用于影子对照')
    if blank_form is not None and (not agent_policy or agent_mode != 'shadow'):
        raise ValueError('空白底图核验目前仅用于影子对照')
    points = validate_rubric(question, rubric)
    if rubric.get('question', question) != question:
        raise ValueError('评分表绑定的题目与本次题目不同')
    if not cards or any(not isinstance(sid, str) or not sid.isascii() or not sid.isalnum() for sid in cards):
        raise ValueError('答卷清单须以匿名字母或数字编号为键')
    paths = {sid: Path(path).resolve() for sid, path in cards.items()}
    signatures, bands, image_issues = {}, {}, {}
    form_checks = {}
    if blank_form is not None:
        reference = raster(blank_form)
        reference_hash = sha256(Path(blank_form).read_bytes()).hexdigest()
    for sid, path in paths.items():
        try:
            signature = sha256(path.read_bytes()).hexdigest()
            crops = crop_bands(path, run.path / 'views' / sid)
        except (OSError, Image.DecompressionBombError):
            if agent_mode is None:
                raise
            image_issues[sid] = 'image_unavailable'
            continue
        signatures[sid], bands[sid] = signature, crops
        if blank_form is not None:
            check = inspect_blank(reference, raster(path))
            form_checks[sid] = check | {'reference_sha256': reference_hash, 'card_sha256': signature}
    read_prompt = AGENT_READ_PROMPT if agent_policy else READ_PROMPT
    blank_starts = {sid for sid, check in form_checks.items() if check['status'] == 'blank_candidate'}
    jobs = {sid: (([path, *bands[sid]], read_prompt), [signatures[sid], read_prompt, DOUBAO])
            for sid, path in paths.items() if sid in bands and sid not in blank_starts}
    raw_reads = run.jobs('read', jobs, run.ark, lambda _, response: structured(response, validate_read))
    raw_reads.update({sid: {'lines': []} for sid in blank_starts})
    if agent_policy and sources:
        recover_crops(run, sources, raw_reads, paths, bands, signatures, image_issues)
    if missing := bands.keys() - raw_reads.keys():
        raw_reads.update(recover_read(run, missing, bands, signatures))
    if agent_mode is None and paths.keys() - raw_reads.keys():
        raise RuntimeError('首轮转写未齐全，已保存请求断点，原命令可继续')
    coverage_gaps = set()
    if agent_policy:
        coverage_gaps = {sid for sid, data in raw_reads.items()
                         if sid not in blank_starts and missing_transcript_ink(paths[sid], data['lines'])}
        recovered = recover_read(run, coverage_gaps, bands, signatures, stage='coverage_read')
        for sid, data in recovered.items():
            if sum(map(substantive_line, data['lines'])) >= 3:
                raw_reads[sid] = data
                coverage_gaps.remove(sid)
    reads = {sid: line_map(data['lines']) for sid, data in raw_reads.items()}
    if scope_headings:
        prior = reads
        parts = {point['part'] for point in points if point.get('part')}
        reads = {sid: scope_by_heading(lines, parts) for sid, lines in prior.items()}
        dump(run.path / 'part_scope_changes.json', {
            sid: {label: {'original': line['part'], 'scoped': reads[sid][label]['part']}
                  for label, line in lines.items() if line['part'] != reads[sid][label]['part']}
            for sid, lines in prior.items() if lines != reads[sid]
        })
    first_keys = [point['id'] for point in points]
    jobs = {}
    for sid, lines in reads.items():
        if sid not in coverage_gaps and any(line['kind'] != 'crossed' for line in lines.values()):
            prompt = judge_prompt(question, points, lines)
            jobs[sid] = (prompt, [models.GLM, prompt])
    first = run.jobs('first', jobs, run.text,
                     lambda _, response: structured(response, lambda value: validate_judgment(value, first_keys)))
    missing = (jobs.keys() - first.keys()) | coverage_gaps
    for sid in reads.keys() - first.keys():
        state = 'unclear' if sid in missing else 'no'
        reason = '首轮评分未形成有效回复' if sid in missing else '卷面无可用作答笔迹'
        first[sid] = {key: {'state': state, 'line': '', 'quote': '', 'reason': reason} for key in first_keys}
    flagged = {sid: risks(points, reads[sid], row) for sid, row in first.items()}
    for sid, row in first.items():
        mark_cutoff(points, reads[sid], row, flagged[sid])
    cutoffs = {sid for sid, lines in reads.items() if agent_policy and cutoff_lines(lines)}
    dump(run.path / 'first_judgments.json', first)
    dump(run.path / 'flags.json', flagged)

    anchors = {sid: review_anchors(points, reads[sid], first[sid], flags) for sid, flags in flagged.items()}
    plans = {}
    for sid, flags in flagged.items():
        if triage == 'by_impact':
            plans[sid] = plan_review(points, reads[sid], first[sid], flags, sid not in missing)
        elif triage == 'grouped':
            plans[sid] = grouped_review(points, reads[sid], first[sid], flags, anchors[sid], sid not in missing)
    locations = {}
    alignment_targets = {}
    ordered = sorted(flagged, key=lambda sid: -(plans[sid].impact if plans
                                               else possible_impact(points, flagged[sid])))
    for sid in ordered:
        selected = {key: labels for key, labels in anchors[sid].items()
                    if triage != 'by_impact' or key in plans[sid].visual}
        if agent_policy:
            selected = {key: labels for key, labels in anchors[sid].items()
                        if sid not in cutoffs and VISUAL_RISKS.intersection(flagged[sid][key])}
            if sid not in cutoffs:
                for key, reasons in flagged[sid].items():
                    if '证据行有转写内容，卷面区段未知' in reasons and not selected.get(key):
                        selected[key] = [label for label in line_ids(first[sid][key]['line'])
                                         if label in reads[sid] and reads[sid][label]['kind'] != 'crossed']
            shared = {label for labels in selected.values() for label in labels}
            for key, judgment in first[sid].items():
                connected = shared.intersection(line_ids(judgment['line']))
                if connected and not selected.get(key):
                    selected[key] = sorted(connected)
        alignment_targets[sid] = (plans[sid].visual if triage == 'grouped'
                                  and not agent_policy else anchor_bands(reads[sid], selected))
        locations[sid] = {band for entries in alignment_targets[sid].values() for band, _ in entries}
    dump(run.path / 'reread_targets.json', {
        sid: {key: [{'line': label, 'band': band, 'original': reads[sid][label]['text'],
                     'unclear_marks': [match[0] for match in re.finditer(
                         r'.{0,6}[?？].{0,6}|看不清|模糊|疑似|无法辨认', reads[sid][label]['text']
                     )]}
                    for band, label in entries] for key, entries in targets.items()}
        for sid, targets in alignment_targets.items()
    })
    jobs = {f'{sid}-{band}': (bands[sid][band - 1], [signatures[sid], band, 'glm-ocr'])
            for sid, requested in locations.items() for band in requested}
    excerpts = run.jobs('reread', jobs, run.ocr, read_ocr, attempts=1)
    rereads = {sid: align_rereads(reads[sid], line_map([
        line for band in sorted(requested) for line in ocr_rows(excerpts.get(f'{sid}-{band}', ''), band)
    ], 'R'), alignment_targets[sid]) for sid, requested in locations.items()}

    jobs = {}
    new_evidence = {sid: {label: line for label, line in rows.items() if line['alignment'] == 'changed'}
                    for sid, rows in rereads.items()}
    review_keys = {sid: plans[sid].text | {key for line in new_evidence[sid].values() for key in line['for_points']}
                   if plans else set(flagged[sid])
                   for sid in ordered}
    if agent_policy:
        review_keys = {sid: {key for line in new_evidence[sid].values() for key in line['for_points']}
                       for sid in ordered}
    for sid in ordered:
        if keys := review_keys[sid]:
            subset = [point for point in points if point['id'] in keys]
            original = reads[sid]
            # A review that also needs to find missing proof must be able to search the original work.
            covered = {key for line in new_evidence[sid].values() for key in line['for_points']}
            if keys <= covered and (not plans or not plans[sid].text):
                original = review_context(original, new_evidence[sid])
            prompt = judge_prompt(question, subset, original, new_evidence[sid])
            jobs[sid] = (([], prompt), [DOUBAO, prompt])
    reviews = run.jobs('review', jobs, run.ark,
                      lambda sid, response: structured(response, lambda value: validate_judgment(value, review_keys[sid])))
    results = {}
    for sid, judgment in first.items():
        watch = {key: list(reasons) for key, reasons in flagged[sid].items()}
        conflicts = {key for line in rereads[sid].values() if line['alignment'] == 'conflict'
                     for key in line['for_points']}
        for key in sorted(conflicts):
            watch.setdefault(key, []).append('局部复读有冲突读法')
        initial = finish(points, reads[sid], judgment, {}, {}, {})
        blocking = {key: [reason for reason in reasons if reason not in ADVISORY_RISKS]
                    for key, reasons in watch.items() if set(reasons) - ADVISORY_RISKS} if agent_policy else watch
        row = finish(points, reads[sid], judgment, blocking, reviews.get(sid, {}), new_evidence[sid],
                     review_policy=review_policy, initial_valid=sid not in missing, resolve_local=bool(agent_policy))
        located = {line['aligns_to']: line['band'] for line in rereads[sid].values()
                   if line['alignment'] == 'equivalent' and not reads[sid][line['aligns_to']]['band']}
        for item in row['items'].values():
            refs = line_ids(item['line'])
            if item['location_unknown'] and any(label in located for label in refs):
                item['bands'] = sorted(set(item['bands']) | {located[label] for label in refs if label in located})
                item['location_unknown'] = any(label in reads[sid] and not reads[sid][label]['band']
                                               and label not in located for label in refs)
        row.update(initial=initial['total'], initial_valid=sid not in missing,
                   flags=watch, triggered_impact=possible_impact(points, watch),
                   reviewed=sid in reviews, reread_bands=sorted(locations[sid]),
                   reread_returned=sum(f'{sid}-{band}' in excerpts for band in locations[sid]),
                   review_requested=sorted(review_keys[sid]),
                   new_evidence_points=sorted({key for line in new_evidence[sid].values() for key in line['for_points']}),
                   changed_points=[key for key, item in row['items'].items()
                                   if item['points'] != initial['items'][key]['points']])
        if plans:
            row['prioritized_impact'] = plans[sid].impact
        if sid in form_checks:
            row['blank_form_check'] = form_checks[sid]
        results[sid] = row
    dump(run.path / 'calibration_judgments.json', {
        sid: {key: {'state': 'yes' if item['points'] else 'no'} for key, item in row['items'].items()}
        for sid, row in results.items()
    })
    dump(run.path / 'evidence.json', reads)
    dump(run.path / 'reread_evidence.json', rereads)
    dump(run.path / 'review_judgments.json', reviews)
    if agent_policy:
        checks = agent_policy['checks']
        jobs = {}
        for sid, lines in reads.items():
            available = lines | new_evidence[sid]
            if sid in cutoffs or sid in missing or not any(line['kind'] in ('writing', 'diagram')
                                                          for line in available.values()):
                continue
            prompt = critical_prompt(agent_policy.get('prompt', question['prompt']), checks, points,
                                     available)
            jobs[sid] = (prompt, [agent_policy['version'], models.GLM, prompt])
        replies = run.jobs('critical', jobs, run.text,
                           lambda _, response: structured(response, lambda value: valid_critical(value, checks)))
        dump(run.path / 'critical_judgments.json', replies)
        for sid in run.expanded:
            results[sid]['recrop_image'] = str(paths[sid])
    dump(run.path / 'costs.json', run.costs())
    if agent_mode:
        results = agent_predictions(results, reads, paths, mode=agent_mode, image_issues=image_issues,
                                    rubric=rubric, policy=agent_policy, rereads=rereads, first=first,
                                    reviewed=reviews, critical=replies if agent_policy else {})
    if agent_policy:
        dump(run.path / 'agent_policy.json', agent_policy)
        dump(run.path / 'disputes.json', {sid: row['dispute_tasks'] for sid, row in results.items()
                                         if row['dispute_tasks']})
    dump(run.path / 'predictions.json', results)
    if blank_form is not None:
        dump(run.path / 'blank_form_checks.json', form_checks)
    return results


def agent_predictions(predictions, evidence, cards, *, mode, image_issues=None, rubric=None, policy=None,
                      rereads=None, first=None, reviewed=None, critical=None):
    """Apply the same gate to legacy snapshots and the current batch."""
    rubric_hash = (sha256(json.dumps(rubric, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                   if rubric is not None else None)
    decisions = {}
    for sid, path in cards.items():
        row = predictions[sid] if sid in predictions else unscored_row()
        lines = evidence.get(sid)
        rated_form = row.get('blank_form_check', {})
        blank_by_form = False
        if lines == {} and mode == 'shadow' and rated_form.get('status') == 'blank_candidate':
            try:
                blank_by_form = sha256(Path(path).read_bytes()).hexdigest() == rated_form.get('card_sha256')
            except OSError:
                pass
        blank = lines == {} and (blank_by_form or confirmed_blank(row.get('recrop_image', path)))
        image_issue = (image_issues or {}).get(sid) or row.get('image_issue')
        crop_issue = 'suspected_crop_cutoff' if policy and lines and cutoff_lines(lines) else None
        local = (rereads or {}).get(sid, {})
        effective_lines = lines
        if policy and lines:
            resolved_lines = {label for item in row['items'].values() for label in line_ids(item['line'])}
            effective_lines = lines | {label: line for label, line in local.items()
                                       if label in resolved_lines and line.get('alignment') == 'changed'}
        release = decision(row, effective_lines, mode=mode, image_issue=image_issue or crop_issue,
                           blank_confirmed=blank)
        if policy and not blank_by_form and effective_lines is not None and release['status'] != 'needs_rescan' and (
            missing_transcript_ink(row.get('recrop_image', path), effective_lines.values())
        ):
            release.update(status='needs_human', official_score=None)
            release['reason_codes'].append('read_coverage_gap')
        decisions[sid] = {**row, **release, 'image_issue': image_issue, 'blank_confirmed': blank,
                          'rubric_sha256': rubric_hash or row.get('rubric_sha256')}
        if policy:
            review = review_disputes(policy, rubric['criteria'], row, release, lines, local,
                                     (first or {}).get(sid, {}), (reviewed or {}).get(sid, {}),
                                     (critical or {}).get(sid, {}), blank=blank)
            result = decisions[sid]
            result.update(policy_version=policy['version'], critical_checks=review['checks'],
                          dispute_tasks=review['tasks'], disputed_points=review['disputed_points'],
                          score_bounds=review['score_bounds'])
            if release['status'] == 'auto_graded' and review['tasks']:
                result.update(status='needs_human', official_score=None, reason_codes=['critical_review_required'])
    return decisions


def evaluate(predictions, history, costs):
    if not predictions or predictions.keys() != history.keys():
        raise ValueError('预测与历史成绩须一一对应')
    measured = {sid: row for sid, row in predictions.items() if row['total'] is not None}
    result = {field: metrics(measured, history, field) if measured else
              {'n': 0, 'exact': 0, 'within_one': 0, 'large_errors': 0, 'mae': None}
              for field in ('initial', 'total')}
    for field in ('initial', 'total'):
        large = {sid for sid, row in measured.items() if abs(row[field] - history[sid]) >= 3}
        result[field]['large_flagged'] = sum(bool(predictions[sid]['flags']) for sid in large)
        result[field]['large_flagged_impact_at_least_3'] = sum(predictions[sid]['triggered_impact'] >= 3 for sid in large)
    result['flagged'] = sum(bool(row['flags']) for row in predictions.values())
    result['reviewed'] = sum(row['reviewed'] for row in predictions.values())
    result['reread'] = sum(bool(row['reread_bands']) for row in predictions.values())
    result['uncertain'] = sum(row['unresolved_impact'] > 0 for row in predictions.values())
    result['estimated_yuan'] = round(sum(row['yuan'] for row in costs.values()), 6)
    result['estimated_yuan_per_response'] = round(result['estimated_yuan'] / len(predictions), 6)
    valid = {sid: row for sid, row in measured.items() if row.get('initial_valid', True)}
    result['missing_initial'] = len(predictions) - len(valid)
    paired = {field: metrics(valid, history, field) for field in ('initial', 'total')} if valid else {}
    result['valid_initial_pairs'] = paired
    result['gate'] = bool(paired and paired['total']['large_errors'] < paired['initial']['large_errors']
                          and paired['total']['mae'] <= paired['initial']['mae'])
    if all('agent_mode' in row for row in predictions.values()):
        auto = {sid: row for sid, row in predictions.items() if row['status'] == 'auto_graded'}
        result['agent'] = {
            'status_counts': dict(Counter(row['status'] for row in predictions.values())),
            'auto_graded_coverage': round(len(auto) / len(predictions), 4),
            'auto_graded_against_history': metrics(auto, history, 'total') if auto else None,
        }
    return result


def report(out, question, cards, predictions, history=None, *, filename='report.html', views_dir=None):
    assets = escape(relpath(ROOT / 'assets' / 'katex', out), quote=True)
    lines = [
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>答卷评分</title>',
        f'<link rel="stylesheet" href="{assets}/katex.min.css">',
        f'<script defer src="{assets}/katex.min.js"></script>',
        f'<script defer src="{assets}/contrib/auto-render.min.js"></script>',
        '<style>body{font:16px/1.6 system-ui;max-width:920px;margin:32px auto;padding:0 16px}'
        'li{margin:8px 0} details{margin:12px 0} blockquote{white-space:pre-wrap}</style>',
        '<h1>答卷评分</h1>',
        f"<p>满分 {question['max']}，共 {len(predictions)} 份。</p>",
    ]
    for sid, row in sorted(predictions.items(), key=lambda pair: (-pair[1]['unresolved_impact'],
                                                                 -pair[1]['triggered_impact'])):
        h = f'，历史 {history[sid]}' if history is not None else ''
        recrop_image = row.get('recrop_image')
        link = escape(relpath(Path(recrop_image or cards[sid]).resolve(), out), quote=True)
        image_link = '答题卡裁图不可用。' if row.get('image_issue') else f'<a href="{link}">答题卡裁图</a>'
        initial = f"初评 {row['initial']} 分" if row.get('initial_valid', True) else '初评未形成有效回复'
        if 'agent_mode' in row:
            label = {'auto_graded': '自动通过', 'needs_human': '待人工阅卷', 'needs_rescan': '待补扫',
                     'human_graded': '人工已阅'}[row['status']]
            if row['agent_mode'] == 'shadow':
                label = f'影子判定 · {label}'
            shown_score = f"{label} · 正式 {row['official_score']} 分" if row['official_score'] is not None else label
        else:
            shown_score = f"{row['total']} 分"
        lines.append(f"<details><summary>{escape(sid)} · {shown_score}{h} · "
                     f"可能影响 {row['unresolved_impact']} 分</summary><p>{image_link} "
                     f"{initial}。触发疑点涉及 {row['triggered_impact']} 分。</p>")
        if row.get('reason_codes'):
            lines.append(f"<p>{'。'.join(REASON_LABELS[code] for code in row['reason_codes'])}。</p>")
        if 'agent_mode' in row and row['official_score'] is None and row['total'] is not None:
            lines.append(f"<p>内部暂定 {row['total']} 分。</p>")
        if 'score_bounds' in row:
            bounds = row['score_bounds']
            lines.append(f"<p>待确认评分点对应的总分边界 {bounds['min']}–{bounds['max']} 分。</p>")
            for task in row['dispute_tasks']:
                names = '、'.join(task['points'])
                detail = '；'.join(REASON_LABELS.get(reason, reason) for reason in task['reasons'])
                lines.append(f"<p>{ACTION_LABELS[task['action']]} · {escape(names)} · {escape(detail)}</p>")
                for alternative in task.get('alternatives', []):
                    total = alternative['total']
                    score_text = '给分仍待确认' if total is None else f'整题 {total} 分'
                    lines.append(f"<blockquote>{escape(alternative['text'])} · {score_text}</blockquote>")
        if 'prioritized_impact' in row:
            lines.append(f"<p>优先核查涉及 {row['prioritized_impact']} 分，"
                         f"安排复读 {len(row['reread_bands'])} 个区段，"
                         f"发起 {len(row['review_requested'])} 个评分点的判分复核。</p>")
        if 'new_evidence_points' in row:
            review_status = ('已返回' if row['reviewed'] else
                             '已请求，未获得有效回复' if row['review_requested'] else '未安排')
            lines.append(f"<p>局部复读 {row['reread_returned']}/{len(row['reread_bands'])} 个区段取得回复。"
                         f"判分复核{review_status}。找到可能改分的新读法 {len(row['new_evidence_points'])} 项，"
                         f"实际改分 {len(row['changed_points'])} 项。</p>")
        lines.append('<ol>')
        for item in row['items'].values():
            lines.append(f"<li>{escape(item['name'])} · {item['points']}/{item['max']} 分。")
            lines.append(escape(item['earned'] or item['lost']))
            if item['line']:
                bands = item.get('bands', [item['band']] if item['band'] else [])
                band = '区段 ' + '、'.join(map(str, bands)) if bands else '区段未确定'
                if bands and item.get('location_unknown'):
                    band += '，部分引文位置未确定'
                lines.append(f"<blockquote>{escape(item['line'])}（{band}）"
                             f" {escape(item['quote'])}</blockquote>")
                for number in bands:
                    folder = Path(recrop_image).parent / 'views' if recrop_image else views_dir or out / 'views'
                    view = escape(relpath(folder / sid / f'{number}.jpg', out), quote=True)
                    lines.append(f'<a href="{view}">查看区段 {number}</a> ')
            if item['uncertain']:
                lines.append(f"<p>{escape(item['uncertain'])}。本项可能影响 {item['impact']} 分。</p>")
            if check := item.get('verification'):
                label = {'equivalent': '数学量等价', 'different': '数学量不同', 'unsupported': '式子未能自动核验'}[check['result']]
                lines.append(f"<p>程序核验　{label}　{escape(str(check['observed']))} ／ {escape(str(check['expected']))}</p>")
            lines.append('</li>')
        lines.append('</ol></details>')
    lines.append(r'''<script>document.addEventListener("DOMContentLoaded", () => {
      if (window.renderMathInElement) renderMathInElement(document.body, {
        delimiters: [{left:"$$",right:"$$",display:true},{left:"$",right:"$",display:false},
                     {left:"\\(",right:"\\)",display:false},{left:"\\[",right:"\\]",display:true}],
        throwOnError:false, trust:false});
    });</script></html>''')
    (out / filename).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'calibrate', 'grade', 'replay', 'evaluate', 'export',
                                          'audit-release'))
    parser.add_argument('--question', type=Path)
    parser.add_argument('--rubric', type=Path)
    parser.add_argument('--cards', type=Path)
    parser.add_argument('--judgments', type=Path)
    parser.add_argument('--history', type=Path)
    parser.add_argument('--human-scores', type=Path, help='audit-release 使用的独立人工确认成绩')
    parser.add_argument('--billed-yuan', help='本批实际结算总额，包含复核和重试')
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--review-policy', choices=REVIEW_POLICIES, default=DEFAULT_REVIEW_POLICY)
    parser.add_argument('--triage', choices=TRIAGE_MODES, default=DEFAULT_TRIAGE)
    parser.add_argument('--agent-mode', choices=AGENT_MODES)
    parser.add_argument('--agent-policy', type=Path, help='按题配置关键条件和阅卷口径')
    parser.add_argument('--scan-sources', type=Path, help='已匿名扫描页与允许扩裁范围的清单')
    parser.add_argument('--blank-form', type=Path, help='同版已确认的空白整题裁图，仅用于影子试验')
    parser.add_argument('--from-run', type=Path, help='replay 读取缓存结果的目录')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    need = {'prepare': ('question',), 'calibrate': ('question', 'history'),
            'grade': ('question', 'rubric', 'cards'), 'replay': ('from_run',),
            'evaluate': ('history',), 'export': (), 'audit-release': ('human_scores',)}
    for name in need[args.stage]:
        if getattr(args, name) is None:
            parser.error(f'{args.stage} 需要 --{name}')
    out = args.out.resolve()
    if args.agent_mode and args.stage != 'grade':
        parser.error('--agent-mode 仅用于 grade，replay 固定使用 shadow')
    if args.agent_policy and not (args.stage == 'replay' or args.stage == 'grade' and args.agent_mode):
        parser.error('--agent-policy 需要 replay 或带 --agent-mode 的 grade')
    if args.scan_sources and not (args.stage == 'grade' and args.agent_policy):
        parser.error('--scan-sources 需要带 --agent-policy 的 grade')
    if args.blank_form and not (args.stage == 'grade' and args.agent_mode == 'shadow' and args.agent_policy):
        parser.error('--blank-form 需要带 --agent-policy 的影子 grade')
    if args.stage == 'audit-release':
        with exclusive_output(out):
            try:
                result = audit_release(read_json(out / 'predictions.json'), read_json(args.human_scores),
                                       read_json(out / 'costs.json'), billed_yuan=args.billed_yuan)
            except ValueError as error:
                parser.error(str(error))
            dump(out / 'release_audit.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.stage == 'export':
        with exclusive_output(out):
            try:
                scores = official_scores(read_json(out / 'predictions.json'))
            except ValueError as error:
                parser.error(str(error))
            dump(out / 'official_scores.json', scores)
        print(f'已导出 {len(scores)} 份正式成绩至 {out / "official_scores.json"}')
        return
    if args.stage == 'replay':
        source = args.from_run.resolve()
        if source == out:
            parser.error('replay 的输出目录须与缓存来源分开')
        args.question = args.question or source / 'question.json'
        args.cards = args.cards or source / 'cards.json'
    if args.stage == 'evaluate':
        result = evaluate(read_json(out / 'predictions.json'), read_json(args.history), read_json(out / 'costs.json'))
        dump(out / 'evaluation.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    question = read_json(args.question)
    if (type(question.get('max')) is not int or question['max'] <= 0
            or any(not isinstance(question.get(key), str) or not question[key].strip() for key in ('prompt', 'answer'))):
        parser.error('题目 JSON 须含正整数 max、题干 prompt、参考解 answer')
    if args.stage == 'prepare':
        with exclusive_output(out):
            prepare(question, Run(out))
    elif args.stage == 'calibrate':
        options = read_json(args.candidates) if args.candidates else None
        history = read_json(args.history)
        if options and all('rubric' in option and 'judgments' in option for option in options):
            fitted = compare_rubrics(question, options, history)
        else:
            if args.rubric is None or args.judgments is None:
                parser.error('比较分值组合需要 --rubric 和 --judgments')
            rubric = read_json(args.rubric)
            points = validate_rubric(question, rubric)
            fitted = calibrate(points, options if options is not None else nearby_weights(points),
                               read_json(args.judgments), history)
        dump(out / 'rubric.json', dict(fitted, status='frozen', question=question))
    elif args.stage == 'replay':
        cards = {sid: args.cards.resolve().parent / path for sid, path in read_json(args.cards).items()}
        cached = read_json(source / 'predictions.json')
        if not cards or cached.keys() - cards.keys():
            parser.error('答卷清单须覆盖缓存结果中的所有答卷')
        evidence = read_json(source / 'evidence.json')
        rubric_path = args.rubric or source / 'rubric.json'
        rubric = read_json(rubric_path) if rubric_path.is_file() or args.rubric else None
        policy = None
        snapshots = {}
        if args.agent_policy:
            if rubric is None:
                parser.error('按题回放需要评分表')
            policy = load_policy(read_json(args.agent_policy), question, validate_rubric(question, rubric))
            for field, name in (('rereads', 'reread_evidence'), ('first', 'first_judgments'),
                                ('reviewed', 'review_judgments')):
                path = source / f'{name}.json'
                if path.is_file():
                    snapshots[field] = read_json(path)
            recorded_policy = source / 'agent_policy.json'
            critical_path = source / 'critical_judgments.json'
            if recorded_policy.is_file() and critical_path.is_file() and read_json(recorded_policy) == policy:
                snapshots['critical'] = read_json(critical_path)
        with exclusive_output(out):
            results = agent_predictions(cached, evidence, cards, mode='shadow', rubric=rubric,
                                        policy=policy, **snapshots)
            dump(out / 'predictions.json', results)
            if policy:
                dump(out / 'disputes.json', {sid: row['dispute_tasks'] for sid, row in results.items()
                                             if row['dispute_tasks']})
            dump(out / 'costs.json', read_json(source / 'costs.json'))
            report(out, question, cards, results, views_dir=source / 'views')
    else:
        rubric = read_json(args.rubric)
        cards = {sid: args.cards.resolve().parent / path for sid, path in read_json(args.cards).items()}
        policy = (load_policy(read_json(args.agent_policy), question, validate_rubric(question, rubric))
                  if args.agent_policy else None)
        sources = (scan_sources(read_json(args.scan_sources), args.scan_sources.resolve().parent, cards)
                   if args.scan_sources else None)
        with exclusive_output(out):
            results = grade(question, rubric, cards, Run(out), review_policy=args.review_policy, triage=args.triage,
                            agent_mode=args.agent_mode, agent_policy=policy, sources=sources,
                            blank_form=args.blank_form)
            report(out, question, cards, results)


if __name__ == '__main__':
    main()
