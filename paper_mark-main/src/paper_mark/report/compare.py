"""生成「原图 ↔ 标准输出」对照页。

产出结构::

    outputs/compare/
    ├── index.html                 # 全部结果的索引（缩略图 + 关键指标）
    ├── <stem>.html                # 单张图片的对照页：左原图、右转录输出
    ├── preview/<stem>.jpg         # 正向校正后的预览图（用于左侧显示与页码框定位）
    ├── preview/<stem>_thumb.jpg   # 索引页缩略图
    ├── _index.json                # 索引缓存（增量更新用）
    └── assets/                    # KaTeX + 样式 + 脚本（自包含，离线可用）

设计约束
--------
1. 绝不动 data/ 里的原图：预览图是另存的派生文件。
2. 页码框坐标来自 JSON 里记录的处理坐标（旋转后），按百分比定位，不随缩放错位。
3. 页面完全离线可用：KaTeX 字体与脚本都随报告一起复制，不引用 CDN。
"""

from __future__ import annotations

import html
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from PIL import Image

from ..config import DEFAULT_MIN_READABLE_WIDTH, PROJECT_ROOT
from ..preprocessing.image_utils import load_image
from .markdown_math import render_math_markdown

ASSETS_SRC: Path = PROJECT_ROOT / "assets"
KATEX_SRC: Path = ASSETS_SRC / "katex"
REPORT_SRC: Path = ASSETS_SRC / "report"
ASSETS_STAMP: str = ".papermark-assets"

PREVIEW_MAX_SIDE: int = 1800
THUMB_WIDTH: int = 260


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _rel(target: Path, base_dir: Path) -> str:
    """target 相对 base_dir 的路径 + URL 转义（文件名里常有空格/中文）。"""
    rel = os.path.relpath(Path(target).resolve(), Path(base_dir).resolve())
    return quote(Path(rel).as_posix())


def _fmt_seconds(value: object) -> str:
    try:
        return f"{float(value):.1f}s"
    except (TypeError, ValueError):
        return "—"


def _fmt_mem(value: object) -> str:
    try:
        mb = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{mb / 1024:.2f} GB" if mb >= 1024 else f"{mb:.0f} MB"


def _chip(label: str, value: object, cls: str = "") -> str:
    return (
        f'<span class="chip {cls}"><span>{_esc(label)}</span>'
        f"<b>{_esc(value)}</b></span>"
    )


def _page_list(record: dict) -> list[dict]:
    pages = record.get("pages") or []
    return [p for p in pages if isinstance(p, dict)]


def _page_width(page: dict) -> int:
    size = page.get("size") or page.get("encoded_size") or [0, 0]
    try:
        return int(size[0])
    except (TypeError, ValueError, IndexError):
        return 0


def _low_res_pages(record: dict, min_width: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for idx, page in enumerate(_page_list(record), start=1):
        width = _page_width(page)
        readable = page.get("readable")
        if readable is False or (readable is None and 0 < width < min_width):
            out.append((idx, width))
    return out


# --------------------------------------------------------------------------- #
# 预览图
# --------------------------------------------------------------------------- #
def _source_path(record: dict) -> Path:
    """记录里的图片路径相对于项目根目录，统一还原成绝对路径。"""
    src = Path(record.get("image_path") or "")
    return src if src.is_absolute() else (PROJECT_ROOT / src)


def _write_preview(record: dict, preview: Path, thumb: Path, max_side: int) -> None:
    """把原图按 JSON 记录的旋转角度摆正后另存为预览图（不覆盖原图）。"""
    src = _source_path(record)
    rotate = int((record.get("image_processing") or {}).get("rotate_clockwise") or 0)

    prepared = load_image(src, max_side=max_side, min_side=0, rotate=rotate)
    img = prepared.image
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    preview.parent.mkdir(parents=True, exist_ok=True)
    img.save(preview, format="JPEG", quality=88, optimize=True)

    t = img.copy()
    t.thumbnail((THUMB_WIDTH, THUMB_WIDTH * 4), resample=Image.Resampling.LANCZOS)
    t.save(thumb, format="JPEG", quality=82, optimize=True)
    try:
        prepared.image.close()
    except Exception:  # pragma: no cover - 关不掉也不影响结果
        pass


# --------------------------------------------------------------------------- #
# 单个对照页
# --------------------------------------------------------------------------- #
def _notice_blocks(record: dict) -> str:
    parts: list[str] = []
    status = str(record.get("status") or "")
    if status and status != "success":
        err = record.get("error") or "本次推理未成功"
        parts.append(
            f'<div class="notice error"><b>该图片处理失败：</b>{_esc(err)}</div>'
        )

    low = _low_res_pages(record, DEFAULT_MIN_READABLE_WIDTH)
    if low:
        detail = "、".join(f"第 {i} 页 {w}px" for i, w in low)
        parts.append(
            '<div class="notice"><b>低分辨率警告：</b>'
            f"{_esc(detail)} 低于可读下限 {DEFAULT_MIN_READABLE_WIDTH}px。"
            "该区域手写字迹大概率无法辨认，转录内容可能包含编造，请逐行对照左侧原图核对。</div>"
        )

    if record.get("loop_detected"):
        parts.append(
            '<div class="notice"><b>复读检测：</b>输出中出现重复段落，'
            "已自动重试；若仍存在循环，建议降低像素预算或分页重跑。</div>"
        )

    if record.get("truncated"):
        parts.append(
            '<div class="notice"><b>长度触顶：</b>输出达到 max_new_tokens 上限，'
            "末尾内容可能缺失。</div>"
        )
    return "".join(parts)


def _meta_card(record: dict) -> str:
    cfg = record.get("generation_config") or {}
    proc = record.get("image_processing") or {}
    pages = _page_list(record)

    chips = [
        _chip("模型", record.get("model") or "—"),
        _chip("耗时", _fmt_seconds(record.get("inference_time_seconds"))),
        _chip("峰值显存", _fmt_mem(record.get("peak_gpu_memory_mb"))),
        _chip("输出 tokens", record.get("output_tokens") or "—"),
        _chip("页数", len(pages) or 1),
        _chip("结束方式", record.get("finish_reason") or "—",
              "" if record.get("finish_reason") == "eos" else "bad"),
        _chip("设备", f"{record.get('device', '')} / {record.get('dtype', '')}".strip(" /") or "—"),
    ]
    if proc:
        chips.append(
            _chip(
                "原图 → 处理",
                f"{proc.get('original_size', ['?', '?'])[0]}×{proc.get('original_size', ['?', '?'])[1]}"
                f" → {proc.get('processed_size', ['?', '?'])[0]}×{proc.get('processed_size', ['?', '?'])[1]}",
            )
        )
    if proc.get("rotate_clockwise"):
        chips.append(_chip("旋转", f"{proc['rotate_clockwise']}° 顺时针"))
    if cfg.get("split_pages"):
        chips.append(_chip("分页", f"{cfg.get('page_count', len(pages))} 页"))
        chips.append(_chip("分带", "开" if cfg.get("band_split") else "关"))

    created = record.get("created_at") or ""
    name = record.get("image_name") or record.get("output_stem") or "未命名"
    return f"""
    <div class="meta">
      <div class="kicker">标准输出 · STANDARD OUTPUT</div>
      <h1>{_esc(name)}</h1>
      <div class="sub">生成于 {_esc(created or "—")} · {_esc(record.get("output_stem") or "")}</div>
      <div class="chips">{''.join(chips)}</div>
      {_notice_blocks(record)}
    </div>"""


def _section(index: int, title: str, text: str, meta: str, page_key: str) -> str:
    rendered = render_math_markdown(text)
    return f"""
    <section class="section" id="page-{_esc(page_key)}" data-page="{_esc(page_key)}">
      <div class="section-head">
        <span class="no">{index}</span>
        <span class="t">{_esc(title)}</span>
        <span class="m">{_esc(meta)}</span>
        <span class="tools">
          <span class="tabs">
            <button data-mode="render" class="on">渲染</button>
            <button data-mode="src">源码</button>
          </span>
        </span>
      </div>
      <div class="body">
        <div class="transcript">{rendered}</div>
        <pre class="source">{_esc(text)}</pre>
      </div>
    </section>"""


def _page_sections(record: dict) -> str:
    pages = _page_list(record)
    if pages:
        out = []
        for idx, page in enumerate(pages, start=1):
            size = page.get("size") or page.get("encoded_size") or ["?", "?"]
            bits = [f"{size[0]}×{size[1]}"]
            if page.get("band_count"):
                bits.append(f"{page['band_count']} 段")
            if page.get("output_tokens"):
                bits.append(f"{page['output_tokens']} tok")
            if page.get("inference_time_seconds"):
                bits.append(_fmt_seconds(page["inference_time_seconds"]))
            if page.get("truncated"):
                bits.append("触顶")
            out.append(
                _section(
                    index=idx,
                    title=f"第 {page.get('page', idx)} 页",
                    text=str(page.get("transcription") or ""),
                    meta=" · ".join(bits),
                    page_key=str(page.get("page", idx)),
                )
            )
        return "".join(out)

    return _section(
        index=1,
        title="全文",
        text=str(record.get("transcription") or ""),
        meta="未分页",
        page_key="1",
    )


def _image_panel(record: dict, preview_url: str, full_url: str, out_dir: Path) -> str:
    pages = _page_list(record)
    proc = record.get("image_processing") or {}
    pw, ph = (proc.get("processed_size") or [0, 0])[:2]
    boxes = []
    if pages and pw and ph:
        for idx, page in enumerate(pages, start=1):
            box = page.get("box") or [0, 0, pw, ph]
            try:
                x0, y0, x1, y1 = (float(v) for v in box[:4])
            except (TypeError, ValueError):
                continue
            left = max(0.0, x0 / pw * 100)
            top = max(0.0, y0 / ph * 100)
            width = min(100 - left, (x1 - x0) / pw * 100)
            height = min(100 - top, (y1 - y0) / ph * 100)
            key = str(page.get("page", idx))
            boxes.append(
                f'<div class="pgbox" data-page="{_esc(key)}" '
                f'style="left:{left:.3f}%;top:{top:.3f}%;width:{width:.3f}%;height:{height:.3f}%">'
                f"<i>{_esc(key)}</i></div>"
            )

    size_note = ""
    if proc.get("original_size"):
        ow, oh = proc["original_size"][:2]
        size_note = f"{ow}×{oh} → 预览 {PREVIEW_MAX_SIDE}px 内"
    src_file = _rel(_source_path(record), out_dir)

    return f"""
    <aside class="pane-left">
      <div class="pane-sticky">
      <div class="pane-head">
        <div class="pane-title">原图 <em>· {_esc(size_note)}</em></div>
        <a class="btn" href="{src_file}" target="_blank" rel="noopener">原始文件</a>
      </div>
      <div class="imgbox" data-zoom="{full_url}">
        <img src="{preview_url}" alt="{_esc(record.get("image_name") or "")}" loading="eager">
        {''.join(boxes)}
      </div>
      <div class="hint">
        点击图片可放大；点击虚线框跳到右侧对应页。虚线框是分页算法的切分边界，
        只有一个框时表示未分页。
      </div>
      </div>
    </aside>"""


def build_report(
    record: dict,
    *,
    out_dir: Path,
    force: bool = False,
    preview_side: int = PREVIEW_MAX_SIDE,
) -> Path:
    """为单条记录生成对照页，返回 HTML 路径。"""
    stem = str(record.get("output_stem") or "untitled")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    preview = out_dir / "preview" / f"{stem}.jpg"
    thumb = out_dir / "preview" / f"{stem}_thumb.jpg"
    needs_preview = force or not preview.exists() or not thumb.exists()
    if needs_preview:
        try:
            _write_preview(record, preview, thumb, preview_side)
        except Exception as exc:  # 原图缺失/损坏时仍要出页面
            preview = None  # type: ignore[assignment]
            record = {**record, "_preview_error": str(exc)}

    preview_url = f"preview/{quote(stem)}.jpg" if preview else ""
    full_url = preview_url
    name = record.get("image_name") or stem

    left = (
        _image_panel(record, preview_url, full_url, out_dir)
        if preview
        else f"""
    <aside class="pane-left">
      <div class="pane-sticky">
      <div class="pane-head"><div class="pane-title">原图</div></div>
      <div class="notice error">无法生成预览图：{_esc(record.get("_preview_error") or "未知原因")}</div>
    </aside>"""
    )

    page_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(name)} · 对照校对</title>
<link rel="stylesheet" href="assets/katex/katex.min.css">
<link rel="stylesheet" href="assets/report/report.css">
<script defer src="assets/katex/katex.min.js"></script>
<script defer src="assets/katex/contrib/auto-render.min.js"></script>
<script defer src="assets/report/report.js"></script>
</head>
<body>
<div class="topbar">
  <div class="brand">PaperMark <span>原图 / 标准输出 对照</span></div>
  <div class="file">{_esc(record.get("image_path") or "")}</div>
  <div class="actions">
    <a class="btn" href="index.html">全部结果</a>
    <a class="btn" href="{_rel(out_dir.parent / 'markdown' / (stem + '.md'), out_dir)}" target="_blank" rel="noopener">.md</a>
    <a class="btn" href="{_rel(out_dir.parent / 'json' / (stem + '.json'), out_dir)}" target="_blank" rel="noopener">.json</a>
  </div>
</div>

<div class="split">
  {left}
  <main class="pane-right">
    {_meta_card(record)}
    {_page_sections(record)}
    <div class="foot">
      转录由 {_esc(record.get("model") or "—")} 逐字识别生成，未做任何修正或润色；
      原答案中的错误、划改与「无法辨认」标记均按原样保留。
      页面离线可用：KaTeX 渲染资源在 <code>assets/katex/</code> 内。
    </div>
  </main>
</div>

<div class="lightbox"><img alt="原图放大"><div class="tip">点击任意处或按 Esc 关闭</div></div>
</body>
</html>
"""
    path = out_dir / f"{stem}.html"
    path.write_text(page_html, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# 资源同步 / 索引
# --------------------------------------------------------------------------- #
def ensure_assets(out_dir: Path, katex_src: Path = KATEX_SRC, report_src: Path = REPORT_SRC) -> None:
    """把 KaTeX 与页面资源复制到输出目录（已存在则跳过）。"""
    out_assets = Path(out_dir) / "assets"
    stamp = out_assets / ASSETS_STAMP
    if stamp.exists():
        return
    out_assets.mkdir(parents=True, exist_ok=True)
    if katex_src.exists():
        shutil.copytree(katex_src, out_assets / "katex", dirs_exist_ok=True)
    if report_src.exists():
        shutil.copytree(report_src, out_assets / "report", dirs_exist_ok=True)
    stamp.write_text(
        f"synced_at={datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8"
    )


def _load_index(out_dir: Path) -> dict:
    path = Path(out_dir) / "_index.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _index_entry(record: dict) -> dict:
    pages = _page_list(record)
    return {
        "stem": record.get("output_stem"),
        "name": record.get("image_name"),
        "status": record.get("status"),
        "model": record.get("model"),
        "pages": len(pages) or 1,
        "seconds": record.get("inference_time_seconds"),
        "peak_mb": record.get("peak_gpu_memory_mb"),
        "tokens": record.get("output_tokens"),
        "loop": bool(record.get("loop_detected")),
        "truncated": bool(record.get("truncated")),
        "created_at": record.get("created_at"),
    }


def build_index(out_dir: Path) -> Path:
    """从 ``_index.json`` 缓存重建索引页（按生成时间倒序）。"""
    out_dir = Path(out_dir)
    entries = list(_load_index(out_dir).values())
    entries.sort(key=lambda e: (str(e.get("created_at") or ""), str(e.get("stem") or "")), reverse=True)

    rows, cards = [], []
    ok = sum(1 for e in entries if e.get("status") == "success")
    for e in entries:
        stem = str(e.get("stem") or "")
        if not stem:
            continue
        href = f"{quote(stem)}.html"
        thumb = f"preview/{quote(stem)}_thumb.jpg"
        tags = []
        if e.get("status") != "success":
            tags.append('<span class="tag bad">失败</span>')
        else:
            tags.append('<span class="tag ok">成功</span>')
        if e.get("loop"):
            tags.append('<span class="tag bad">复读</span>')
        if e.get("truncated"):
            tags.append('<span class="tag bad">触顶</span>')

        cards.append(
            f"""
      <a class="card" href="{href}">
        <span class="thumb"><img src="{thumb}" alt=""></span>
        <span class="info">
          <span class="name" title="{_esc(stem)}">{_esc(stem)}</span>
          <span class="kv">{_esc(e.get("pages") or 1)} 页 · {_fmt_seconds(e.get("seconds"))} · {_fmt_mem(e.get("peak_mb"))}</span>
          <span class="kv">{_esc(str(e.get("created_at") or "")[:19].replace("T", " "))}</span>
          <span style="display:flex;gap:5px;flex-wrap:wrap">{''.join(tags)}</span>
        </span>
      </a>"""
        )
        rows.append(
            f"""
      <tr>
        <td class="name"><a href="{href}">{_esc(stem)}</a></td>
        <td>{_esc(e.get("status") or "—")}</td>
        <td>{_esc(e.get("pages") or 1)}</td>
        <td>{_fmt_seconds(e.get("seconds"))}</td>
        <td>{_fmt_mem(e.get("peak_mb"))}</td>
        <td>{_esc(e.get("tokens") or "—")}</td>
        <td>{_esc(str(e.get("created_at") or "")[:19].replace("T", " "))}</td>
      </tr>"""
        )

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PaperMark 对照校对 · 全部结果</title>
<link rel="stylesheet" href="assets/report/report.css">
</head>
<body>
<div class="page-wrap">
  <h1>PaperMark · 原图 / 标准输出 对照</h1>
  <p class="lead">
    共 {len(entries)} 条结果，其中成功 {ok} 条。点击任意条目进入逐页对照页：
    左侧原图（虚线框为分页边界），右侧为模型转录的标准输出（Markdown + LaTeX，可切换源码）。
    索引重建于 {_esc(now)}。
  </p>
  <div class="grid">{''.join(cards)}</div>
  <h2 style="font-size:15px;margin:28px 0 10px">明细</h2>
  <table class="list">
    <thead><tr><th>文件名</th><th>状态</th><th>页</th><th>耗时</th><th>峰值显存</th><th>tokens</th><th>生成时间</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
</div>
</body>
</html>
"""
    path = out_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


@dataclass
class ReportBatch:
    """一次批量生成的结果摘要。"""

    pages: list[Path]
    index: Path | None
    failed: list[tuple[str, str]]


def build_reports(
    json_dir: Path,
    out_dir: Path,
    *,
    only: list[str] | None = None,
    force: bool = False,
    rebuild_index: bool = True,
) -> ReportBatch:
    """扫描 JSON 目录，为每条记录生成/更新对照页，并刷新索引。"""
    json_dir, out_dir = Path(json_dir), Path(out_dir)
    ensure_assets(out_dir)
    index_cache = _load_index(out_dir)

    wanted = {s for s in only} if only else None
    pages: list[Path] = []
    failed: list[tuple[str, str]] = []

    for json_path in sorted(json_dir.glob("*.json")):
        if json_path.name.endswith(".error.json") or json_path.name.startswith("."):
            continue
        try:
            record = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            failed.append((json_path.name, f"JSON 无法读取: {exc}"))
            continue
        if not isinstance(record, dict):
            failed.append((json_path.name, "JSON 结构异常"))
            continue

        stem = str(record.get("output_stem") or json_path.stem)
        record.setdefault("output_stem", stem)

        if wanted is not None and stem not in wanted:
            continue

        html_path = out_dir / f"{stem}.html"
        stale = force or not html_path.exists()
        if not stale:
            try:
                stale = json_path.stat().st_mtime > html_path.stat().st_mtime
            except OSError:
                stale = True

        if stale:
            try:
                pages.append(build_report(record, out_dir=out_dir, force=force))
            except Exception as exc:  # 单条失败不影响其余
                failed.append((stem, str(exc)))

        index_cache[stem] = _index_entry(record)

    (out_dir / "_index.json").write_text(
        json.dumps(index_cache, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    index_path = build_index(out_dir) if rebuild_index else None
    return ReportBatch(pages=pages, index=index_path, failed=failed)
