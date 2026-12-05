"""生成「五科完整答题纸」标注总览。

每科一张图，把该科的两页并排贴出来，在整张答题纸上画出每个切块的矩形和题号。
目的是让人一眼确认：**哪个范围对应哪道题**。

用法::

    python3 src/paper_mark/crop/tools/make_paper_sheet.py --all
    python3 src/paper_mark/crop/tools/make_paper_sheet.py --subject Chinese

输出 ``outputs/template_sheets/paper_<科目>.png``，接近原始分辨率（每页宽 1100px），
题号用足够大的字号，能直接看清。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CN = {"Math": "数学", "Chinese": "语文", "Physics": "物理",
      "Chemistry": "化学", "English": "英语"}

# 每个块一个颜色，同一页内循环使用
COLORS = [
    (214, 48, 49), (46, 125, 50), (25, 103, 210), (230, 140, 0), (142, 36, 170),
    (0, 131, 143), (198, 40, 40), (56, 142, 60), (2, 119, 189), (245, 124, 0),
    (106, 27, 154), (0, 105, 92), (183, 28, 28), (27, 94, 32), (13, 71, 161),
]
TYPE_CN = {"choice": "选择", "fill": "填空", "subjective": "解答", "essay": "作文"}



def logical_qid(q: dict) -> str:
    """一道题的逻辑题号 —— 跨页拆成多片时归到同一个。

    化学第 2 页顶部的 ``22-part2`` 是第 1 页 22 题的续写，它在坐标表里写了
    ``continues: "22"``。这里把它归到 ``"22"``，这样：

    * 图上两部分用同一个题号、同一种颜色
    * 图例里能看出「这是同一题的上半/下半」，而不是两道不相干的题

    不靠题号字符串猜（``22-part2`` 里含 ``22`` 只是巧合），只认 ``continues``
    这个显式字段。
    """
    return q.get("continues") or q["q"]


def part_label(q: dict, multi: bool) -> str:
    """图上显示的标签。

    ``multi`` 表示这道题跨了页（有两片以上）。只有跨页的才标（上）/（下），
    普通题直接显示题号——不然满屏都是「（上）」，反而看不出哪题真跨页。
    """
    cont = q.get("continues", "")
    if not multi:
        return q["q"]
    return f"{cont}（下）" if cont else f"{q['q']}（上）"


def part_label_full(q: dict, multi: bool) -> str:
    """图例用的完整标签，带上坐标表里的原始块名。"""
    cont = q.get("continues", "")
    if not multi:
        return q["q"]
    if cont:
        return f"{cont}（下） ← {q['q']}"
    return f"{q['q']}（上）"


def find_multipart(pages: dict) -> set[str]:
    """找出跨页的逻辑题号（出现两片以上的）。"""
    cnt: dict[str, int] = {}
    for pg in pages:
        for q in pages[pg]["questions"]:
            k = logical_qid(q)
            cnt[k] = cnt.get(k, 0) + 1
    return {k for k, v in cnt.items() if v > 1}


def assign_colors(subject_pages: dict) -> None:
    """给一道逻辑题分配固定的颜色序号，跨页两部分共用。

    直接写回 ``pages[pg]["_color_of"]``，供 :func:`render_page` 读取。
    """
    order: dict[str, int] = {}
    nxt = 0
    # 按页码顺序扫，保证「上」先于「下」拿到颜色
    for pg in sorted(subject_pages):
        info = subject_pages[pg]
        color_of: dict[str, int] = {}
        for q in info["questions"]:
            key = logical_qid(q)
            if key not in order:
                order[key] = nxt
                nxt += 1
            color_of[key] = order[key]
        info["_color_of"] = color_of


def font(size: int):
    return ImageFont.truetype(FONT_PATH, size)


def page_path(subject: str, page: str, student: str, mask: Path) -> Path | None:
    d = mask / subject / f"{subject}_masked" / student
    fs = sorted(d.glob(f"*第{page}页.jpg"))
    return fs[0] if fs else None


def box_of(q: dict, columns: list[list[int]]) -> tuple[int, int, int, int]:
    if q.get("x0") is not None and q.get("x1") is not None:
        return q["x0"], q["y0"], q["x1"], q["y1"]
    x0, x1 = columns[q["col"] - 1]
    return x0, q["y0"], x1, q["y1"]


def render_page(
    subject: str,
    page: str,
    info: dict,
    gray,
    *,
    page_w: int = 1100,
    pad: int = 14,
) -> Image.Image:
    """把一页画成「整页 + 彩色框 + 题号」，并在左侧留出图例外的位置。"""
    h, w = gray.shape
    scale = page_w / w
    ph = int(h * scale)
    im = Image.fromarray(gray).convert("RGB").resize((page_w, ph), Image.LANCZOS)
    dr = ImageDraw.Draw(im, "RGBA")

    columns = info["columns"]
    legend: list[tuple[str, str, str, int, int]] = []
    color_of = info.get("_color_of", {})
    multi_set = info.get("_multi", set())

    for i, q in enumerate(info["questions"], 1):
        x0, y0, x1, y1 = box_of(q, columns)
        # 同一逻辑题的各个部分（含跨页续写）用同一颜色、同一题号
        logical = logical_qid(q)
        c = COLORS[color_of.get(logical, i - 1) % len(COLORS)]
        X0, Y0, X1, Y1 = x0 * scale, y0 * scale, x1 * scale, y1 * scale

        # 整页宽的块（语文作文）框线与页边重合会看不见，画的时候内缩 2px
        DX0 = X0 + 2 if x0 <= 2 else X0 + 1
        DX1 = X1 - 2 if x1 >= w - 2 else X1 - 1
        DY0 = Y0 + 1
        DY1 = Y1 - 1
        dr.rectangle([DX0, DY0, DX1, DY1], fill=(*c, 38), outline=c, width=3)

        # 题号标签：跨页的标「22（上）/22（下）」，同题同色同号
        label = part_label(q, logical in multi_set)
        fnt = font(24)
        tw = dr.textlength(label, font=fnt) + 12
        ly = max(0, Y0 - 30)
        dr.rectangle([X0, ly, X0 + tw, ly + 30], fill=c)
        dr.text((X0 + 6, ly + 3), label, font=fnt, fill="white")

        legend.append((logical, label, q.get("type", ""), x1 - x0, y1 - y0))

    # 顶部标题条
    title_h = 34
    out = Image.new("RGB", (page_w, ph + title_h), "white")
    out.paste(im, (0, title_h))
    d2 = ImageDraw.Draw(out)
    d2.rectangle([0, 0, page_w, title_h], fill=(240, 240, 240))
    d2.text((6, 6), f"第 {page} 页 · {len(legend)} 个切片", font=font(20), fill=(30, 30, 30))
    return out


def make_subject_sheet(
    subject: str,
    data: dict,
    mask: Path,
    student: str,
    outdir: Path,
    page_w: int = 1100,
) -> Path:
    pages = data[subject]["pages"]
    assign_colors(pages)
    _multi = find_multipart(pages)
    for _info in pages.values():
        _info["_multi"] = _multi
    tiles: list[Image.Image] = []
    lines: list[str] = []

    for pg in sorted(pages):
        info = pages[pg]
        p = page_path(subject, pg, student, mask)
        if p is None:
            continue
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        # 尺寸不符则缩放到模板尺寸，保证框对得上
        tw, th = info.get("size") or data[subject].get("size") or (gray.shape[1], gray.shape[0])
        if (gray.shape[1], gray.shape[0]) != (tw, th):
            gray = cv2.resize(gray, (tw, th), interpolation=cv2.INTER_AREA)
        tiles.append(render_page(subject, pg, info, gray, page_w=page_w))
        for i, q in enumerate(info["questions"], 1):
            t = TYPE_CN.get(q.get("type", ""), q.get("type", ""))
            lines.append(f"第{pg}页 {part_label_full(q, logical_qid(q) in _multi):<24s} {t}")

    if not tiles:
        raise FileNotFoundError(f"{subject} 没有可用页面")

    gap = 24
    title_h = 48
    legend_w = 300
    legend_h = 26 * (len(lines) + 2) + 20
    W = len(tiles) * page_w + gap * (len(tiles) - 1) + legend_w + 20
    H = title_h + max(max(t.height for t in tiles), legend_h) + 16

    canvas = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(canvas)
    dr.text((12, 10), f"{CN[subject]}  {subject}  —— 答题纸模板（{len(tiles)} 页）",
            font=font(30), fill=(20, 20, 20))

    x = 10
    for t in tiles:
        canvas.paste(t, (x, title_h))
        x += t.width + gap

    # 右侧图例：题号 → 题型 → 尺寸
    lx = x + 6
    ly = title_h + 4
    dr.text((lx, ly), "块清单", font=font(22), fill=(20, 20, 20))
    ly += 28
    for i, ln in enumerate(lines, 1):
        c = COLORS[(i - 1) % len(COLORS)]
        dr.rectangle([lx, ly + 5, lx + 12, ly + 17], fill=c)
        dr.text((lx + 18, ly), ln, font=font(17), fill=(40, 40, 40))
        ly += 26

    out = outdir / f"paper_{subject}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成五科完整答题纸标注总览")
    ap.add_argument("--subject", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--student", default="1")
    ap.add_argument("--page-width", type=int, default=1100)
    ap.add_argument("--map", dest="map_path", type=Path,
                    default=ROOT / "configs" / "question_map.json")
    ap.add_argument("--mask-root", type=Path, default=ROOT.parent / "Mask_Data")
    ap.add_argument("--outdir", type=Path,
                    default=ROOT / "outputs" / "template_sheets")
    args = ap.parse_args(argv)

    data = json.loads(args.map_path.read_text(encoding="utf-8"))
    subs = list(CN) if args.all else ([args.subject] if args.subject else [])
    if not subs:
        ap.error("给 --subject 或 --all")

    for s in subs:
        if s not in data:
            print(f"跳过 {s}：模板里没有")
            continue
        out = make_subject_sheet(s, data, args.mask_root, args.student,
                                 args.outdir, page_w=args.page_width)
        from PIL import Image as _I
        with _I.open(out) as im:
            print(f"{CN[s]:4s} → {out.relative_to(ROOT)}  {im.width}x{im.height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
