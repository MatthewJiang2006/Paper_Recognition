"""Build a local review packet from images and a frozen rubric before seeing model scores."""

import argparse
from html import escape
from os.path import relpath
from pathlib import Path

from grading_common import read_json
from portable_scoring import validate_rubric

DOWNLOAD = r'''
document.querySelector('button').addEventListener('click', () => {
  const scores = Object.create(null);
  for (const field of document.querySelectorAll('input')) {
    if (!field.reportValidity()) return;
    if (field.value !== '') scores[field.name] = field.valueAsNumber;
  }
  const blob = new Blob([JSON.stringify(scores, null, 2) + "\n"], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'confirmed_scores.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 500);
});
'''


def packet(question, points, cards, out, *, question_prompt=None):
    rows = [
        '<!doctype html><html lang="zh"><meta charset="utf-8"><title>答卷独立复判</title>',
        '<style>body{font:16px/1.55 system-ui;max-width:930px;margin:2rem auto;padding:0 1rem}'
        'summary{cursor:pointer}details{margin:1rem 0}img{max-width:100%;max-height:75vh;display:block;margin:.5rem 0}'
        'input,button{font:inherit;padding:.3rem}input{width:5rem}</style>',
        '<h1>答卷独立复判</h1>',
        f"<p>{escape(question_prompt or question['prompt'])}</p>",
        f"<p>共 {len(cards)} 份。满分 {question['max']} 分。已确认的零分请填 0，未确认的成绩留空。</p>",
        '<details><summary>冻结评分细则</summary><ol>',
    ]
    for point in points:
        rows.append(f"<li>{escape(point['name'])} · {point['points']} 分。{escape(point['evidence'])}"
                    f" {escape(point['alternatives'])} {escape(point['carry'])}</li>")
    rows.extend(('</ol></details>', '<button type="button">下载已确认成绩</button>'))
    for sid, path in cards.items():
        link = escape(relpath(path, out.parent), quote=True)
        tag = escape(sid, quote=True)
        rows.append(f'<details><summary>{tag}</summary>'
                    f'<a href="{link}"><img src="{link}" alt="答卷 {tag}" loading="lazy"></a>'
                    f'<label>确认分 <input type="number" name="{tag}" min="0" '
                    f'max="{question["max"]}" step="1"></label></details>')
    rows.append(f'<script>{DOWNLOAD}</script></html>')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(rows) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('question', 'rubric', 'cards', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--question-prompt', type=Path, help='可选的纯题面文本')
    args = parser.parse_args()
    question, rubric = read_json(args.question), read_json(args.rubric)
    points = validate_rubric(question, rubric)
    cards = {sid: args.cards.resolve().parent / path for sid, path in read_json(args.cards).items()}
    prompt = args.question_prompt.read_text(encoding='utf-8') if args.question_prompt else None
    packet(question, points, cards, args.out.resolve(), question_prompt=prompt)


if __name__ == '__main__':
    main()
