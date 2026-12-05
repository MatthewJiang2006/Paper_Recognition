"""生成人工校对页：左边看裁图，右边看我第一遍的 LaTeX，改完导出 JSON。

为什么要有这一页
----------------
第一遍标注是「助手看图手写」，一定会错几个字；直接把这些 gold 拿去跑评测，错的那几条
会把结论带偏。所以标注结果必须能被逐条复核、逐条改。页面只用相对路径和本地 KaTeX，
双击就能开，不需要起服务，也不联网。

用法::

    .venv/bin/python scripts/build_annotation_ui.py

产物：``outputs/formula_testset/review.html``（导出文件名 review_export.json，
可直接喂给 ``build_formula_testset.py freeze --review``）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/formula_testset"


def load_sets() -> list[dict]:
    sets: list[dict] = []

    frozen = ROOT / "references/formula_testset_user_reviewed.json"
    if not frozen.is_file():
        frozen = ROOT / "references/formula_testset.json"
    if frozen.is_file():
        items = json.loads(frozen.read_text(encoding="utf-8"))["items"]
        sets.append(
            {
                "id": "testset",
                "name": "独立公式测试集",
                "hint": "我的第一遍 gold。校对时以图为准：图里怎么写的就怎么记，别替学生改错。",
                "items": [
                    {
                        "id": it["id"],
                        "image": os.path.relpath(ROOT / it["image"], OUT).replace(os.sep, "/"),
                        "gold": it["gold"],
                        "status": it.get("status", "verified"),
                        "note": it.get("note", ""),
                        "meta": f"{it['student']} 号 · 第{it['page']}页第{it['col']}栏 · {it['size'][0]}x{it['size'][1]}",
                    }
                    for it in items
                ],
            }
        )

    diagnostic = ROOT / "references/formula_diagnostic_user_reviewed.json"
    if not diagnostic.is_file():
        diagnostic = ROOT / "references/formula_diagnostic_crops.json"
    if diagnostic.is_file():
        items = json.loads(diagnostic.read_text(encoding="utf-8"))
        rows = []
        for it in items:
            img = Path(it["image"])
            rows.append(
                {
                    "id": it["key"],
                    "image": os.path.relpath(ROOT / it["image"], OUT).replace(os.sep, "/"),
                    "gold": it["gold"],
                    "status": it.get("reference_status", "pending").removeprefix("user_"),
                    "note": it.get("review_note", ""),
                    "meta": f"来源块 {it['source'].split('/')[-1]} · 框 {tuple(it['box'])}",
                }
            )
        sets.append(
            {
                "id": "diagnostic",
                "name": "诊断参考 25 条",
                "hint": "这 25 条不进评测集，只用于排障实验。校对重点：裁图边界有没有切断内容。",
                "items": rows,
            }
        )
    return sets


STATUS = [
    ("verified", "✓ 正确", "#15803d", "#dcfce7"),
    ("corrected", "✎ 已改", "#b45309", "#fef3c7"),
    ("uncertain", "? 看不清", "#a21caf", "#fae8ff"),
    ("illegible", "✗ 不可辨", "#b91c1c", "#fee2e2"),
    ("reject", "— 不适用", "#475569", "#e2e8f0"),
]


def build_html(sets: list[dict]) -> str:
    payload = json.dumps(sets, ensure_ascii=False)
    chips = "\n".join(
        f'<button class="chip" data-status="{k}" style="--c:{c};--bg:{bg}">{label}</button>'
        for k, label, c, bg in STATUS
    )
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>标注校对 · PaperMark</title>
<link rel="stylesheet" href="../../assets/katex/katex.min.css">
<script src="../../assets/katex/katex.min.js"></script>
<style>
  :root {{ --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --bg:#f8fafc; --accent:#2563eb; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font:14px/1.55 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;
         color:var(--ink); background:var(--bg); }}
  header {{ position:sticky; top:0; z-index:10; background:#fff; border-bottom:1px solid var(--line);
            padding:10px 18px; display:flex; align-items:center; gap:16px; flex-wrap:wrap; }}
  header h1 {{ font-size:15px; margin:0; font-weight:600; }}
  .tabs {{ display:flex; gap:6px; }}
  .tab {{ border:1px solid var(--line); background:#fff; border-radius:999px; padding:4px 12px;
          cursor:pointer; color:var(--muted); }}
  .tab.on {{ border-color:var(--accent); color:var(--accent); background:#eff6ff; }}
  .grow {{ flex:1; }}
  .btn {{ border:1px solid var(--line); background:#fff; border-radius:8px; padding:6px 12px;
          cursor:pointer; }}
  .btn.primary {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  main {{ display:grid; grid-template-columns:minmax(360px,1fr) minmax(420px,1fr); gap:18px;
          padding:18px; align-items:start; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:12px; padding:14px; }}
  .imgbox {{ min-height:260px; display:flex; align-items:center; justify-content:center;
             background:#fff; overflow:auto; max-height:60vh; }}
  .imgbox img {{ max-width:100%; image-rendering:auto; border:1px solid #f1f5f9; }}
  .meta {{ color:var(--muted); font-size:12px; margin-bottom:8px; display:flex; justify-content:space-between; gap:12px; }}
  .render {{ min-height:64px; padding:10px; border:1px dashed var(--line); border-radius:8px;
             overflow-x:auto; margin-bottom:10px; }}
  textarea {{ width:100%; min-height:92px; font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;
              padding:10px; border:1px solid var(--line); border-radius:8px; resize:vertical; }}
  .chips {{ display:flex; gap:8px; margin:10px 0; flex-wrap:wrap; }}
  .chip {{ border:1px solid var(--c); color:var(--c); background:#fff; border-radius:999px;
           padding:4px 12px; cursor:pointer; }}
  .chip.on {{ background:var(--bg); font-weight:600; }}
  input.note {{ width:100%; margin-top:8px; padding:8px 10px; border:1px solid var(--line);
                border-radius:8px; }}
  .nav {{ display:flex; gap:8px; align-items:center; }}
  kbd {{ background:#f1f5f9; border:1px solid var(--line); border-bottom-width:2px; border-radius:4px;
         padding:0 5px; font-size:12px; }}
  .hint {{ color:var(--muted); font-size:12px; margin:0 0 8px; }}
  .bar {{ height:4px; background:#e2e8f0; border-radius:2px; overflow:hidden; margin-top:6px; }}
  .bar > i {{ display:block; height:100%; background:var(--accent); width:0; }}
</style>
</head>
<body>
<header>
  <h1>PaperMark · 标注校对（修正版 2026-11-20）</h1>
  <div class="tabs" id="tabs"></div>
  <div class="grow"></div>
  <span id="progress" style="color:#64748b"></span>
  <div class="nav">
    <button class="btn" id="prev">← 上一条</button>
    <button class="btn" id="next">下一条 →</button>
    <button class="btn primary" id="export">导出 JSON</button>
  </div>
</header>
<main>
  <section class="card">
    <div class="meta"><span id="item-id"></span><span id="item-meta"></span></div>
    <div class="imgbox"><img id="crop" alt=""></div>
    <p class="hint" style="margin-top:10px">点击图片在新标签页放大查看原图。</p>
  </section>
  <section class="card">
    <p class="hint" id="set-hint"></p>
    <div class="render" id="render"></div>
    <textarea id="gold" spellcheck="false"></textarea>
    <div class="chips" id="chips">{chips}</div>
    <input class="note" id="note" placeholder="备注：哪里看不准、为什么改（可留空）">
    <div class="bar"><i id="bar"></i></div>
    <p class="hint" style="margin-top:8px">
      <kbd>j</kbd>/<kbd>k</kbd> 或 <kbd>←</kbd>/<kbd>→</kbd> 切换 ·
      <kbd>1</kbd>~<kbd>5</kbd> 选状态 · <kbd>Ctrl</kbd>+<kbd>S</kbd> 导出
    </p>
  </section>
</main>
<script id="data" type="application/json">{payload}</script>
<script>
const SETS = JSON.parse(document.getElementById('data').textContent);
const STORE = 'papermark-review-v1';
const saved = JSON.parse(localStorage.getItem(STORE) || '{{}}');
let cur = 0, tab = 0;

const $ = (s) => document.querySelector(s);
const state = (sid, id) => (saved[sid] = saved[sid] || {{}})[id];

function persist() {{ localStorage.setItem(STORE, JSON.stringify(saved)); }}

function renderTabs() {{
  $('#tabs').innerHTML = SETS.map((s, i) =>
    `<button class="tab ${{i === tab ? 'on' : ''}}" data-i="${{i}}">${{s.name}} · ${{s.items.length}}</button>`).join('');
  $('#tabs').querySelectorAll('.tab').forEach(b => b.onclick = () => {{ commitField(); tab = +b.dataset.i; cur = 0; renderTabs(); render(); }});
}}

function render() {{
  const set = SETS[tab], item = set.items[cur];
  const st = state(set.id, item.id) || {{}};
  const gold = st.gold !== undefined ? st.gold : item.gold;
  const status = st.status || item.status || 'verified';
  $('#item-id').textContent = `#${{cur + 1}} / ${{set.items.length}} · ${{item.id}}`;
  $('#item-meta').textContent = item.meta || '';
  $('#set-hint').textContent = set.hint;
  const src = item.image;
  $('#crop').src = src;
  $('#crop').onclick = () => window.open(src, '_blank');
  $('#gold').value = gold;
  $('#note').value = st.note !== undefined ? st.note : (item.note || '');
  document.querySelectorAll('.chip').forEach(c => c.classList.toggle('on', c.dataset.status === status));
  try {{
    katex.render(gold || '\\text{{(空)}}', $('#render'), {{ throwOnError: false, displayMode: true }});
  }} catch (e) {{ $('#render').textContent = gold; }}
  const done = set.items.filter(it => state(set.id, it.id)).length;
  $('#progress').textContent = `已校对 ${{done}} / ${{set.items.length}}`;
  $('#bar').style.width = (100 * done / set.items.length) + '%';
}}

function setStatus(s) {{
  const set = SETS[tab], item = set.items[cur];
  const st = state(set.id, item.id) || (saved[set.id][item.id] = {{}});
  st.gold = $('#gold').value;
  st.status = s;
  st.note = $('#note').value;
  persist(); render();
}}
function commitField() {{
  const set = SETS[tab], item = set.items[cur];
  const st = state(set.id, item.id) || (saved[set.id][item.id] = {{}});
  st.gold = $('#gold').value;
  st.note = $('#note').value;
  if (!st.status) st.status = item.status || 'verified';
  persist();
}}

$('#gold').addEventListener('input', () => {{
  commitField();
  try {{ katex.render($('#gold').value || '\\text{{(空)}}', $('#render'), {{ throwOnError: false, displayMode: true }}); }}
  catch (e) {{ $('#render').textContent = $('#gold').value; }}
}});
$('#gold').addEventListener('change', commitField);
$('#note').addEventListener('input', commitField);
$('#note').addEventListener('change', commitField);
document.querySelectorAll('.chip').forEach(c => c.onclick = () => setStatus(c.dataset.status));
$('#prev').onclick = () => {{ commitField(); cur = Math.max(0, cur - 1); render(); }};
$('#next').onclick = () => {{ commitField(); cur = Math.min(SETS[tab].items.length - 1, cur + 1); render(); }};
$('#export').onclick = () => {{
  commitField();
  const set = SETS[tab];
  const rows = set.items.map(it => {{
    const st = state(set.id, it.id) || {{}};
    return {{ id: it.id, gold: st.gold !== undefined ? st.gold : it.gold,
             status: st.status || it.status || 'verified', note: st.note || it.note || '' }};
  }});
  const blob = new Blob([JSON.stringify(rows, null, 1)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `review_export_${{set.id}}.json`;
  a.click();
}};
document.addEventListener('keydown', (e) => {{
  if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') {{
    if (e.key === 's' && (e.ctrlKey || e.metaKey)) {{ e.preventDefault(); $('#export').click(); }}
    return;
  }}
  if (e.key === 'j' || e.key === 'ArrowRight') {{ $('#next').click(); }}
  if (e.key === 'k' || e.key === 'ArrowLeft') {{ $('#prev').click(); }}
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= 5) {{ document.querySelectorAll('.chip')[n - 1].click(); }}
  if (e.key === 's' && (e.ctrlKey || e.metaKey)) {{ e.preventDefault(); $('#export').click(); }}
}});
renderTabs(); render();
</script>
</body>
</html>
"""


def main() -> None:
    sets = load_sets()
    if not sets:
        raise SystemExit("没有可校对的数据")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "review.html"
    content = build_html(sets)
    path.write_text(content, encoding="utf-8")
    (OUT / "review_fixed_20261120.html").write_text(content, encoding="utf-8")
    total = sum(len(s["items"]) for s in sets)
    print(f"{path.relative_to(ROOT)}  {len(sets)} 组 / {total} 条")


if __name__ == "__main__":
    main()
