"""Run the existing Q17 direct trial, replay, or explicit AgentArts trial."""

import argparse
import json
import os
from pathlib import Path
import re
from uuid import uuid4

import run_confidence_grading as grading
from portable_scoring import compare_math, normalize

ROOT = Path(__file__).resolve().parents[1]
AGENTARTS_ENV = ('HUAWEICLOUD_SDK_AK', 'HUAWEICLOUD_SDK_SK',
                 'PAPERMARK_OBS_BUCKET', 'PAPERMARK_OBS_ENDPOINT')

POLICY = (
    '识读与数学推断分开：引用照录实际笔迹；理由可注明由同卷前后式、重复写法或等价推导消歧，'
    '不用参考解改写明确笔迹。第一问两个正确坐标且没有明确关键错法即满分，不因省略常规步骤或无关笔误扣分。'
    '第二问接受等价最值论证和自然可推出的步骤；只出现正确值不等于完成论证。'
    '中低置信证据若可能改变给分，不能以 stable 放行；未解决则保留待人工。'
)


class Trial(grading.Run):
    def ark(self, payload, attempt):
        images, prompt = payload
        return super().ark((images[:1], prompt), attempt)


def verify_q17(points, first, reviewed, final, evidence):
    """Resolve agreed positive points with explicit, independently checkable Q17 evidence."""
    if not reviewed or reviewed.get('cutoff') is True:
        return
    by_id = {p['id']: p for p in points}

    def confirm(key, label, reason):
        if final[key]['state'] != 'unclear' or first[key]['state'] != 'yes' or (
                reviewed['judgments'].get(key, {}).get('state') != 'yes'):
            return
        row = dict(final[key], state='yes', line=label, quote=evidence[label]['text'], reason=reason)
        if grading.clear_source(row, evidence, by_id[key], allow_uncertain=True):
            final[key] = row

    for label, line in evidence.items():
        if line['kind'] != 'writing' or not line['band']:
            continue
        text = normalize(line['text'])
        if line['part'] == '1' and label.startswith('R') and line['confidence'] == 'high':
            coords = re.fullmatch(r'(?:∴)?P(?:1)?\(([^()]+)\)或(?:P2=)?\(([^()]+)\)', text)
            if coords and final['1.3']['state'] == final['1.4']['state'] == 'yes':
                pair = [f'({s})' for s in coords.groups()]
                if all(any(compare_math('coordinate', actual, expected) == 'equivalent' for actual in pair)
                       for expected in ('(2,2)', '(2/5,14/5)')):
                    confirm('1.1', label, '两个坐标均经等值校验，初评及看图均认可，按本题普通计算口径给分。')
        if line['part'] != '2':
            continue
        equation = text.removeprefix('=>')
        if line['confidence'] == 'high' and compare_math(
                'equation', equation, '(6-2n)x+ny-4=0') == 'equivalent':
            confirm('2.1', label, '未划去的单变量直线方程与切点弦方程代入 m=6−2n 后等值。')
        if not label.startswith('R') or line['confidence'] == 'low':
            continue
        # Validate the numerator and denominator separately against the known distance formula.
        distance = re.fullmatch(r'd=\|([^|]+)\|/sqrt\((.+)\)\+1', text)
        squared = re.fullmatch(r'd\^2=\((.+)\)/\((.+)\)', text.replace('y0', 'n'))
        if distance:
            expected = ('12-4n/3', '5n^2-24n+36')
            observed = distance.groups()
        elif squared:
            expected = ('16n^2/9-32n+144', '5n^2-24n+36')
            observed = squared.groups()
        else:
            continue
        def agrees(values):
            def expand_square(value):
                return re.sub(r'\(6-2n\)\^2', '(36-24n+4n^2)', normalize(value))

            return all(compare_math('equation', f'z={expand_square(a)}', f'z={b}') == 'equivalent'
                       for a, b in zip(values, expected))

        independent = False
        for other, prev in evidence.items():
            if not other.startswith('L') or prev['part'] != '2' or prev['kind'] != 'writing' or (
                    prev['confidence'] == 'low'):
                continue
            raw = prev['text']
            if distance:
                raw = re.sub(r'\)\s+(?=\d)', ')*', raw)
                parsed = re.fullmatch(r'd=\|([^|]+)\|/sqrt\((.+)\)\+1', normalize(raw))
            else:
                # The blind transcript uses spaces around the main fraction bar.
                parsed = re.fullmatch(r'd²\s*=\s*(.+)\s+/\s+(.+)', raw.replace('y₀', 'n'))
            if parsed and agrees(parsed.groups()):
                independent = True
                break
        if independent and agrees(observed):
            confirm('2.2', label, '两次识读的单变量距离式均通过代数校验；不由此推定最值已证。')


def replay(batch, question, rubric, cards):
    source, out = batch / 'graded', batch / 'graded_replay_context'
    points = grading.validate_rubric(question, rubric)
    reads, first, targets, visual, original = (grading.read_json(source / f'{name}.json') for name in (
        'line_confidence', 'first_judgments', 'visual_targets', 'visual_judgments', 'predictions'))
    if set(cards) != set(reads) or set(cards) != set(first) or any(
            bands != [0] for plan in targets.values() for bands in plan.values()):
        raise ValueError('回放只接受当前三卷的完整缓存和整题复核记录')
    results = {}
    for sid in cards:
        lines = grading.line_map(reads[sid]['lines'])
        reviewed = visual.get(sid)
        final, evidence = grading.final_judgments(points, first[sid], lines, reviewed, targets[sid], True)
        if not reads[sid]['cutoff']:
            verify_q17(points, first[sid], reviewed, final, evidence)
        issue = ('suspected_crop_cutoff' if reads[sid]['cutoff'] and
                 (reviewed or {}).get('cutoff') is not False else None)
        results[sid] = grading.scoring_row(points, final, evidence, initial=original[sid]['initial'],
                                           issue=issue, targets=targets[sid], vision=bool(reviewed))
    out.mkdir(exist_ok=False)
    grading.dump(out / 'predictions.json', results)
    grading.report(out, question, cards, results)
    for sid, row in results.items():
        print(sid, row['status'], row['total'], row['unresolved_impact'], row['disputed_points'])


def agentarts_trial(batch, parser, allow_upload):
    """Use a separate trial output; never feed cloud results into formal grading."""
    if not allow_upload:
        parser.error('仅获得明确外传授权后，才可用 --allow-agentarts-upload 启用此路径')
    missing = [name for name in AGENTARTS_ENV if not os.environ.get(name, '').strip()]
    obs_keys = ('PAPERMARK_OBS_AK', 'PAPERMARK_OBS_SK')
    if any(os.environ.get(name, '').strip() for name in (*obs_keys, 'PAPERMARK_OBS_SECURITY_TOKEN')):
        missing.extend(name for name in obs_keys if not os.environ.get(name, '').strip())
    if missing:
        parser.error('缺少安全运行环境变量：' + '、'.join(missing))
    if not any(batch.is_relative_to(ROOT / area) for area in ('.cache', 'outputs')):
        parser.error('智果仅接收本项目 .cache/ 或 outputs/ 内的匿名 q17 裁图批次')
    bundle = ROOT / 'scripts' / 'agentarts_grading'
    try:
        expected = grading.read_json(ROOT / 'scripts' / 'hangzhou_q17_bridge.json')['questions']['17']['question']
        if grading.read_json(batch / 'question.json') != expected:
            parser.error('只支持当前杭州卷第 17 题；批次题目与项目配置不符')
        q17 = grading.read_json(bundle / 'q17-config.json')
        if (not isinstance(q17, dict) or type(q17.get('question_no')) is not int
                or q17['question_no'] != 17 or any(
                not isinstance(q17.get(key), str) or not q17[key].strip()
                for key in ('question_text', 'reference_solution', 'rubric'))):
            parser.error('智果 Q17 题目、参考解或评分细则配置无效')
        manifest = grading.read_json(batch / 'cards.json')
        if (not isinstance(manifest, dict) or len(manifest) != 3
                or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', sid) for sid in manifest)):
            parser.error('只支持当前 Q17 试评入口的三张匿名裁图')
        crop_dir = batch / 'crops'
        if crop_dir.is_symlink() or any(
                rel not in {f'crops/{sid}{ext}' for ext in ('.png', '.jpg', '.jpeg')}
                or (batch / rel).is_symlink() or not (batch / rel).is_file()
                for sid, rel in manifest.items()):
            parser.error('清单须指向 crops/ 中以匿名编号命名的 PNG/JPEG 文件，不能是链接')
    except (OSError, ValueError, KeyError, TypeError):
        parser.error('无法读取本地 Q17 批次元数据或智果题目配置')

    from agentarts_grading.agentarts_client import grade_question

    out = batch / 'graded_agentarts_trial'
    try:
        out.mkdir(mode=0o700, exist_ok=False)
    except OSError:
        parser.error('无法创建独立智果试评输出目录；不会覆盖或续跑已有结果')
    rows = {}
    for sid, rel in manifest.items():
        rows[sid] = grade_question(
            batch / rel, request_id=uuid4().hex, anonymous_id=sid,
            question_no=q17['question_no'], question_text=q17['question_text'],
            reference_solution=q17['reference_solution'], rubric=q17['rubric'],
        )
    with (out / 'trial_results.json').open('x', encoding='utf-8') as stream:
        json.dump(rows, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    ok = sum(row['status'] == 'ok' for row in rows.values())
    print(f'智果试评：成功 {ok}/{len(rows)}；试评文件：{out / "trial_results.json"}')
    return int(ok != len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path, help='authorized q17 input directory')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--replay', action='store_true', help='offline replay; no model calls')
    modes.add_argument('--agentarts', action='store_true', help='use the pinned AgentArts Q17 trial backend')
    parser.add_argument('--allow-agentarts-upload', action='store_true',
                        help='confirm authorization to send these anonymous crops via private OBS and AgentArts')
    args = parser.parse_args()
    batch = args.batch.resolve()
    if batch.name != 'q17':
        parser.error('需要 q17 批次')
    if args.allow_agentarts_upload and not args.agentarts:
        parser.error('--allow-agentarts-upload 只能与 --agentarts 组合使用')
    if args.agentarts:
        return agentarts_trial(batch, parser, args.allow_agentarts_upload)
    if not args.replay and not all(grading.models.key_for(n) for n in ('doubao', 'glm')):
        parser.error('线上试评需要两家凭据')
    question, rubric, manifest = (grading.read_json(batch / f'{name}.json')
                                  for name in ('question', 'rubric', 'cards'))
    cards = {sid: (batch / path).resolve() for sid, path in manifest.items()}
    if len(cards) != 3 or any(p.parent != batch / 'crops' or p.suffix != '.png' for p in cards.values()):
        parser.error('授权范围仅为当前批次 crops 目录内三张第17题 PNG')
    if args.replay:
        replay(batch, question, rubric, cards)
        return
    baseline = grading.review_targets

    def targets(points, judgments, lines, gaps):
        selected = baseline(points, judgments, lines, gaps)
        for point in points:
            key = point['id']
            row = judgments[key]
            if row['state'] != 'yes' or any(lines[i]['confidence'] != 'high'
                                            for i in grading.line_ids(row['line']) if i in lines):
                selected[key] = [0]
        return {key: [0] for key in selected}

    grading.READ = grading.READ.replace('图片依次为全图、上、中、下重叠区，重复行只记一次。',
                                       '只附第17题整图，按上中下标1/2/3，重复行只记一次。')
    grading.JUDGE += '\n' + POLICY
    grading.REVIEW += '\n' + POLICY
    grading.review_targets = targets
    out = batch / 'graded'
    with grading.exclusive_output(out):
        run = Trial(out)
        results = grading.grade(question, rubric, cards, run)
        grading.report(out, question, cards, results)
        print({stage: len(data) for stage, data in run.raw.items()}, len(results))


if __name__ == '__main__':
    raise SystemExit(main())
