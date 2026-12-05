#!/usr/bin/env python
"""生成一批「人工校对页面」：每人一份、目录自包含、双击即可打开。

与上一批的区别
--------------
* **默认状态 pending**：不选状态 = 未校对，导出时仍是 pending，下游合并脚本
  只接受 verified / corrected / uncertain / illegible / reject，绝不把草稿当正确标注；
* KaTeX 资源复制进批次目录（``assets/katex/``），队友只拉这一批目录也能渲染公式；
* 按 ``manifest.json`` 里的 ``batch`` 字段拆成 A/B/C 三份，各自独立 localStorage，
  三个人互不覆盖进度。

用法::

    .venv/bin/python scripts/build_batch_review_ui.py \\
        --batch outputs/annotation_batch_20261120_round2

输入：``manifest.json`` + ``drafts.json``（转写草稿）
输出：``review_A.html`` / ``review_B.html`` / ``review_C.html``
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "scripts"))
from build_annotation_ui import build_html  # noqa: E402

STATUS_DONE = ["verified", "corrected", "uncertain", "illegible", "reject"]

HINT = (
    "照抄，不要订正（学生写错就跟着写错）。学生自己划掉的整行/整段写 [划掉]，"
    "导出后按未作答处理；单字认不出写 [无法辨认]；整块读不准就选「? 看不清」或"
    "「✗ 不可辨」，不要猜。没选状态的条目算未校对，不会进训练。"
)


def bare_formula(text: str) -> str:
    """单个 $$…$$ 包裹的短公式去掉围栏，便于页面直接渲染；多行/混合内容保持原样。"""
    text = (text or "").strip()
    for delim in ("$$", "$"):
        if text.startswith(delim) and text.endswith(delim) and text.count(delim) == 2:
            return text[len(delim) : -len(delim)].strip()
    return text


def draft_note(draft: dict) -> str:
    notes = []
    if not draft:
        notes.append("基座识别失败，请直接看图标注")
    if draft.get("tokens", 0) >= 320:
        notes.append("输出达到长度上限，可能被截断")
    if draft.get("repeat"):
        notes.append("模型输出可能重复，请重点检查")
    if draft.get("echo"):
        notes.append("模型输出可能包含提示词，请重点检查")
    return "；".join(notes)


def make_set(batch: str, items: list[dict], drafts: dict) -> dict:
    rows = []
    for it in items:
        draft = drafts.get(it["id"], {})
        rows.append(
            {
                "id": it["id"],
                "image": f"blocks/{it['id']}.jpg",
                "gold": bare_formula(draft.get("text", "")),
                "status": "pending",
                "note": draft_note(draft),
                "meta": (
                    f"{it['student']} 号 · 第{it['page']}页第{it['col']}栏 · "
                    f"{it['size'][0]}x{it['size'][1]} · {it.get('lines', '?')} 行"
                ),
            }
        )
    students = len({it["student"] for it in items})
    cols = Counter(f"第{it['page']}页第{it['col']}栏" for it in items)
    return {
        "id": f"batch_{batch}",
        "name": f"{batch} 组 · {len(items)} 条 / {students} 名学生",
        "hint": f"{HINT} 本组：{students} 名学生，栏位分布 {dict(sorted(cols.items()))}。",
        "items": rows,
    }


def customize(page: str, batch: str, name: str, total: int) -> str:
    """把通用模板改成「一人一份、默认 pending」的页面。"""
    page = page.replace("../../assets/katex/", "assets/katex/")
    page = page.replace(
        "<title>标注校对 · PaperMark</title>",
        f"<title>标注校对 · PaperMark · {batch} 组</title>",
    )
    page = page.replace(
        "<h1>PaperMark · 标注校对（修正版 2026-11-20）</h1>",
        f"<h1>PaperMark · 标注校对 · {batch} 组（{total} 条）</h1>",
    )
    page = page.replace("const STORE = 'papermark-review-v1';", f"const STORE = 'papermark-batch-{batch}';")

    # 默认状态改 pending：没点过状态的条目不进「已校对」。
    page = page.replace(
        "const status = st.status || item.status || 'verified';",
        "const status = st.status || item.status || 'pending';",
    )
    page = page.replace(
        "if (!st.status) st.status = item.status || 'verified';",
        "if (!st.status) st.status = item.status || 'pending';",
    )
    page = page.replace(
        "status: st.status || it.status || 'verified',",
        "status: st.status || it.status || 'pending',",
    )
    # 进度只算真正点过状态的
    page = page.replace(
        "const done = set.items.filter(it => state(set.id, it.id)).length;",
        "const done = set.items.filter(it => { const s = state(set.id, it.id); "
        "return s && ['verified','corrected','uncertain','illegible','reject'].includes(s.status); }).length;",
    )
    page = page.replace(
        "const done = set.items.filter(it => state(set.id, it.id)).length;",
        "const done = set.items.filter(it => { const s = state(set.id, it.id); "
        "return s && ['verified','corrected','uncertain','illegible','reject'].includes(s.status); }).length;",
    )

    # 支持 Markdown + $…$ 混排，纯公式仍走 katex.render
    marker = "function render() {"
    preview = """function renderPreview(text) {
  const el = document.querySelector('#render');
  if (!text) { el.textContent = '（空）'; return; }
  if (text.includes('$')) {
    el.textContent = text;
    renderMathInElement(el, {delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:false,strict:false,trust:false});
  } else {
    katex.render(text, el, {throwOnError:false,displayMode:true,trust:false});
  }
}
"""
    page = page.replace(marker, preview + marker)
    page = re.sub(
        r"  try \{\s*katex\.render\(gold \|\| .*?\s*\} catch \(e\) \{ \$\('#render'\)\.textContent = gold; \}",
        "  try { renderPreview(gold); } catch (e) { $('#render').textContent = gold; }",
        page,
        flags=re.S,
    )
    page = re.sub(
        r"  try \{ katex\.render\(\$\('#gold'\)\.value \|\| .*?\s*catch \(e\) \{ \$\('#render'\)\.textContent = \$\('#gold'\)\.value; \}",
        "  try { renderPreview($('#gold').value); } catch (e) { $('#render').textContent = $('#gold').value; }",
        page,
        flags=re.S,
    )
    # auto-render 必须跟着 KaTeX 一起加载
    page = page.replace(
        '<script src="assets/katex/katex.min.js"></script>',
        '<script src="assets/katex/katex.min.js"></script>\n'
        '<script src="assets/katex/contrib/auto-render.min.js"></script>',
    )
    return page


def main() -> int:
    ap = argparse.ArgumentParser(description="生成三份自包含的标注校对页面")
    ap.add_argument("--batch", type=Path, required=True, help="批次目录（含 manifest.json / drafts.json）")
    args = ap.parse_args()
    batch_dir = args.batch.resolve()
    manifest = json.loads((batch_dir / "manifest.json").read_text(encoding="utf-8"))
    drafts = json.loads((batch_dir / "drafts.json").read_text(encoding="utf-8"))
    items = manifest["items"]

    batches: dict[str, list[dict]] = {}
    for it in items:
        batches.setdefault(it.get("batch", "A"), []).append(it)

    # KaTeX 随批次目录走，队友只拉这一批也能渲染
    src_assets = ROOT / "assets" / "katex"
    dst_assets = batch_dir / "assets" / "katex"
    if src_assets.is_dir() and not dst_assets.is_dir():
        shutil.copytree(src_assets, dst_assets)
        print(f"已复制 KaTeX → {dst_assets.relative_to(ROOT)}")

    for batch in sorted(batches):
        items_b = batches[batch]
        page = customize(build_html([make_set(batch, items_b, drafts)]), batch, batch, len(items_b))
        out = batch_dir / f"review_{batch}.html"
        out.write_text(page, encoding="utf-8")
        students = len({it["student"] for it in items_b})
        print(f"{out.relative_to(ROOT)}  {len(items_b)} 条 / {students} 名学生")

    print(f"\n共 {sum(len(v) for v in batches.values())} 条 / "
          f"{len({it['student'] for it in items})} 名学生 / {len(batches)} 份")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
