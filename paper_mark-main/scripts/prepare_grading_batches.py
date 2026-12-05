"""Bridge frozen whole-card crops to portable grading; never calls a model."""

import argparse
import importlib.util
import json
import re
import secrets
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from portable_scoring import validate_rubric

ROOT = Path(__file__).resolve().parents[1]


def _first_existing(candidates):
    """Return the first existing directory, else the first candidate."""
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


# Layouts, in order: original sibling directories, merged package, nested legacy.
LEGACY = _first_existing((
    ROOT.parent / 'Paper_recognition' / 'paper_mark-main',
    ROOT.parent / 'legacy' / 'paper_mark-main',
    ROOT / 'legacy' / 'paper_mark-main',
))
MASK_ROOT = _first_existing((
    LEGACY.parent / 'Mask_Data',
    ROOT.parent / 'data' / 'Mask_Data',
    ROOT / 'data' / 'Mask_Data',
))
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def load_crop(legacy):
    # Load under an isolated name: both projects have a paper_mark package.
    source = legacy / 'src/paper_mark/crop/__init__.py'
    spec = importlib.util.spec_from_file_location('_paper_mark_grading_crop', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    from _paper_mark_grading_crop.stitch import stitch_pair_image
    return module.load_template, module.crop_blocks, stitch_pair_image


def prepare(legacy, mask_root, confirmed_paper, config_path, students, out):
    subject_root = (mask_root / 'Math' / 'Math_masked').resolve()
    config = read_json(config_path)
    map_path = legacy / 'configs/question_map.json'
    raw_map = read_json(map_path)
    if not confirmed_paper.strip() or raw_map.get('_paper') != confirmed_paper or config.get('paper') != confirmed_paper:
        raise ValueError('人工确认的卷版、旧模板和评分配置必须一致')
    if config.get('subject') != 'Math':
        raise ValueError('当前适配层只开放数学主观题')
    if not students or len(set(students)) != len(students) or any(not SAFE_ID.fullmatch(s) for s in students):
        raise ValueError('答卷名单不能为空，源答卷编号必须合法且不能重复')
    questions = config['questions']
    if not isinstance(questions, dict) or not questions or any(not re.fullmatch(r'[1-9][0-9]*', q) for q in questions):
        raise ValueError('questions 必须是以正整数题号为键的非空字典')

    load_template, crop_blocks, stitch_pair = load_crop(legacy)
    templates = {int(page): load_template(map_path, 'Math', page) for page in raw_map['Math']['pages']}
    plans = {}
    needed_pages = set()
    for q, entry in questions.items():
        question, rubric = entry['question'], entry['rubric']
        if (type(question.get('max')) is not int or question['max'] <= 0 or
                any(not isinstance(question.get(k), str) or not question[k].strip() for k in ('prompt', 'answer'))):
            raise ValueError(f'第 {q} 题缺少有效的满分、题干或参考解')
        if rubric.get('question', question) != question:
            raise ValueError(f'第 {q} 题的评分细则与题目不一致')
        validate_rubric(question, rubric)
        starts = [(page, block.q) for page, tpl in templates.items() for block in tpl.blocks
                  if block.q == q and block.type == 'subjective' and not block.continues]
        if len(starts) != 1:
            raise ValueError(f'第 {q} 题必须有唯一的主观题起始块')
        page, key = starts[0]
        pieces = [(page, key)]
        while True:
            successors = [(p, b) for p, tpl in templates.items() for b in tpl.blocks
                          if p > page and b.continues == key]
            if not successors:
                break
            if len(successors) != 1 or successors[0][0] != page + 1 or successors[0][1].type != 'subjective':
                raise ValueError(f'第 {q} 题的续页关系不明确')
            page, block = successors[0]
            key = block.q
            pieces.append((page, key))
        plans[q] = pieces
        needed_pages.update(p for p, _ in pieces)

    out = out.resolve()
    for protected in (mask_root.resolve(), legacy.resolve()):
        if out.is_relative_to(protected):
            raise ValueError('输出目录不能落在旧工程或只读原始数据目录内')
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    cards = {q: {} for q in questions}
    for q, entry in questions.items():
        target = out / f'q{q}'
        (target / 'crops').mkdir(parents=True)
        for kind in ('question', 'rubric'):
            write_json(target / f'{kind}.json', entry[kind])

    rejected = {}
    # Batch-scoped aliases prevent collecting another run with the same row numbers.
    prefix = secrets.token_hex(8)
    aliases = [f'a{prefix}{index:04d}' for index in range(1, len(students) + 1)]
    for sid, student in zip(aliases, students):
        source = (subject_root / student).resolve()
        pages = {}
        for page in sorted(needed_pages):
            try:
                scans = list(source.glob(f'*第{page}页.jpg')) if source.is_relative_to(subject_root) else []
                if len(scans) != 1:
                    raise ValueError('扫描缺失或不唯一')
                if not scans[0].resolve().is_relative_to(source):
                    raise ValueError('扫描路径越界')
                with Image.open(scans[0]) as scan:
                    pages[page] = crop_blocks(np.asarray(scan.convert('L')), templates[page])
            except (OSError, ValueError):
                # Do not serialize exceptions with original scan paths/student identifiers.
                pages[page] = None
        for q, parts in plans.items():
            missing = [page for page, key in parts if pages[page] is None or key not in pages[page]]
            if missing:
                rejected.setdefault(sid, {})[q] = {'status': 'needs_rescan', 'pages': missing}
                continue
            page, key = parts[0]
            image = pages[page][key]
            for page, key in parts[1:]:
                image = stitch_pair(image, pages[page][key], gap=12)
            rel = f'crops/{sid}.png'
            Image.fromarray(image).save(out / f'q{q}' / rel)
            cards[q][sid] = rel

    for q, entries in cards.items():
        write_json(out / f'q{q}/cards.json', entries)
    batch = {'paper': confirmed_paper, 'subject': 'Math', 'students': aliases,
             'questions': {q: {'batch': f'q{q}', 'prepared': len(entries)} for q, entries in cards.items()},
             'rejected': rejected}
    write_json(out / 'batch.json', batch)
    return batch


def collect(batch_dir, results_dir):
    """Collect shadow results without inventing scores for unsent or missing cards."""
    batch = read_json(batch_dir / 'batch.json')
    rows = {sid: {} for sid in batch['students']}
    for q, info in batch['questions'].items():
        folder = info['batch']
        cards = read_json(batch_dir / folder / 'cards.json')
        source = results_dir / folder / 'predictions.json'
        predictions = read_json(source) if source.is_file() else {}
        if set(predictions) - set(cards):
            raise ValueError(f'第 {q} 题结果包含不属于本批次的卷号')
        for sid, row in rows.items():
            rejected = batch['rejected'].get(sid, {}).get(q)
            if rejected is not None:
                row[q] = rejected
            elif sid not in predictions:
                row[q] = {'status': 'pending'}
            else:
                result = predictions[sid]
                if result.get('agent_mode') != 'shadow' or result.get('official_score') is not None:
                    raise ValueError(f'第 {q} 题只接受影子阅卷结果')
                row[q] = {'status': result['status'], 'provisional_score': result.get('total')}
    return {'paper': batch['paper'], 'subject': batch['subject'], 'mode': 'shadow', 'cards': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    prep = modes.add_parser('prepare', help='从已打码的整卷扫描准备单题批次')
    prep.add_argument('--legacy', type=Path, default=LEGACY)
    prep.add_argument('--mask-root', type=Path, default=MASK_ROOT)
    prep.add_argument('--paper', required=True, help='人工确认的完整卷版名称')
    prep.add_argument('--config', type=Path, required=True, help='卷版、科目、逐题题干与细则 JSON')
    prep.add_argument('--students', nargs='+', required=True, help='源答卷编号；输出使用匿名编号')
    prep.add_argument('--out', type=Path, required=True, help='父目录已存在的新目录')
    merge = modes.add_parser('collect', help='将已有影子结果按匿名卷号汇总')
    for arg in ('batch', 'results', 'out'):
        merge.add_argument(f'--{arg}', type=Path, required=True)
    args = parser.parse_args()
    try:
        # Keep all generated student derivatives in the new project's local work areas.
        if not any(args.out.resolve().is_relative_to(ROOT / area) for area in ('outputs', '.cache')):
            raise ValueError('输出路径必须位于新版项目的 outputs/ 或 .cache/ 内')
        if args.mode == 'prepare':
            batch = prepare(args.legacy, args.mask_root, args.paper, args.config, args.students, args.out)
            print('；'.join(f'Q{q}: {info["prepared"]}/{len(args.students)}' for q, info in batch['questions'].items()))
            return int(bool(batch['rejected']))
        write_json(args.out, collect(args.batch, args.results))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
