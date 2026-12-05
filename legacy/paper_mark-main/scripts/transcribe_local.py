#!/usr/bin/env python3
"""最小可跑链路：一份卷 → 按模板切块 → 跨页拼接 → 涂卡/手写分派 → JSON + Markdown。

这是清空重做后的**参考实现**，只用到保留下来的三块：

* :mod:`paper_mark.crop` —— 按坐标切块、跨页拼接
* :mod:`paper_mark.transcription` —— 块 → 文本（涂卡走 CV，手写走 VLM）
* :mod:`paper_mark.vlm` —— 模型加载

前置：``./scripts/vlm.sh start`` 起服务。

用法::

    python3 scripts/transcribe_local.py --subject Math --student 1
    python3 scripts/transcribe_local.py --subject Math --student 1 --page 1 --only 12
    python3 scripts/transcribe_local.py --subject Math --student 1 --no-vlm   # 只跑涂卡
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from paper_mark.crop import crop_blocks, load_template  # noqa: E402
from paper_mark.crop.stitch import stitch_page_pair  # noqa: E402
from paper_mark.transcription import BlockResult, transcribe_blocks  # noqa: E402

ENDPOINT = os.environ.get("VLM_ENDPOINT", "http://127.0.0.1:8080/v1/chat/completions")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def make_vlm(long_side: int = 1600, max_tokens: int = 768):
    """返回符合 ``ask_vlm(image, prompt) -> str`` 的调用器。

    通过 HTTP 打本地 ``llama-server``（``scripts/vlm.sh start`` 起的那个）。
    换成 ``paper_mark.vlm.VLMInference`` 只需要改这一个函数——接缝就是这么设计的。
    """

    def ask(img: Image.Image, prompt: str) -> str:
        im = img
        if max(im.size) > long_side:
            r = long_side / max(im.size)
            im = im.resize((int(im.size[0] * r), int(im.size[1] * r)), Image.LANCZOS)
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=92)
        b64 = base64.b64encode(buf.getvalue()).decode()
        payload = {
            "model": "qwen3-vl",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": False,
        }
        req = urllib.request.Request(ENDPOINT, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with _OPENER.open(req, timeout=900) as r:
            body = json.loads(r.read())
        return (body["choices"][0]["message"]["content"] or "").strip()

    return ask


def _no_vlm(img, prompt):        # pragma: no cover - 调试用
    return ""


def render_markdown(results: list[BlockResult], title: str = "") -> str:
    """把结果拼成可读的 Markdown。输出格式，不属于核心链路。"""
    lines: list[str] = []
    if title:
        lines.append(f"# {title}\n")
    for r in results:
        tag = {"choice": "客观题（CV）", "fill": "填空（VLM）",
               "subjective": "解答（VLM）"}.get(r.type, r.type)
        lines.append(f"## {r.q} · {tag}")
        for q, why in sorted(r.need_review.items()):
            lines.append(f"> ⚠ 第 {q} 题需复核：{why}")
        lines.append("")
        lines.append(r.text or "[空白]")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="Math")
    ap.add_argument("--student", default="1")
    ap.add_argument("--page", default="all",
                    help="页码；all = 该科目全部页（会做跨页拼接）")
    ap.add_argument("--map", default=str(ROOT / "configs" / "question_map.json"))
    ap.add_argument("--choice-layout", default=str(ROOT / "configs" / "choice_layout.json"),
                    help="涂卡格子版面；五科都有")
    ap.add_argument("--fill-units", default=str(ROOT / "configs" / "fill_units.json"),
                    help="填空块的空清单；未配置的块回退到按块题号展开")
    ap.add_argument("--mask-root", default=str(ROOT.parent / "Mask_Data"))
    ap.add_argument("--outdir", default=str(ROOT / "outputs" / "local"))
    ap.add_argument("--only", default="", help="只跑指定题号，逗号分隔，如 12,13")
    ap.add_argument("--no-vlm", action="store_true", help="跳过 VLM，只跑涂卡")
    args = ap.parse_args()

    base = Path(args.mask_root) / args.subject / f"{args.subject}_masked" / args.student
    if not base.is_dir():
        print(f"找不到 {base}", file=sys.stderr)
        return 1

    vlm = _no_vlm if args.no_vlm else make_vlm()
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None

    # 1) 按模板裁所有页
    cropped: list[tuple[str, dict, object, np.ndarray]] = []
    for pg in ([str(i) for i in range(1, 10)] if args.page == "all" else [args.page]):
        scans = list(base.glob(f"*第{pg}页.jpg"))
        if not scans:
            continue
        try:
            tpl = load_template(args.map, args.subject, pg)
        except (KeyError, ValueError):
            continue
        gray = np.array(Image.open(scans[0]).convert("L"))
        print(f"{args.subject}/{args.student} 第{pg}页  {gray.shape[1]}x{gray.shape[0]}")
        cropped.append((pg, crop_blocks(gray, tpl), tpl, gray))

    if not cropped:
        print(f"没有可处理的页面：{base}", file=sys.stderr)
        return 1

    # 2) 跨页题在图像层拼好，模型一次看到完整题目
    stitched = 0
    for i in range(len(cropped) - 1):
        _, b_up, t_up, _ = cropped[i]
        _, b_low, t_low, _ = cropped[i + 1]
        before = len(b_low)
        merged = stitch_page_pair(b_up, t_up, b_low, t_low, gap=12)
        b_up.clear()
        b_up.update(merged)
        stitched += before - len(b_low)

    # 3) 转录
    results: list[BlockResult] = []
    for pg, blocks, tpl, gray in cropped:
        res = transcribe_blocks(blocks, tpl, vlm, only=only,
                                choice_layout=args.choice_layout,
                                units_path=args.fill_units)
        for r in res:
            flag = "复核" if r.need_review else ("空白" if r.blank else f"{len(r.text)}字")
            print(f"  {r.q:<14} {r.type:<11} {r.source:<4} {flag:<6} "
                  f"{r.seconds:>5.1f}s  {r.crop_size[0]}x{r.crop_size[1]}")
        results.extend(res)

    if stitched:
        print(f"\n跨页拼接：{stitched} 处，已在转录前合成一张图")

    # 4) 落盘
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = (f"{args.subject}_{args.student}"
            if args.page == "all" else f"{args.subject}_{args.student}_p{args.page}")
    (outdir / f"{stem}.json").write_text(
        json.dumps([r.as_dict() for r in results], ensure_ascii=False, indent=2),
        encoding="utf-8")
    title = (f"{args.subject} 学生{args.student} 全卷"
             if args.page == "all" else f"{args.subject} 学生{args.student} 第{args.page}页")
    (outdir / f"{stem}.md").write_text(render_markdown(results, title), encoding="utf-8")
    print(f"\n→ {outdir / (stem + '.json')}")
    print(f"→ {outdir / (stem + '.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
