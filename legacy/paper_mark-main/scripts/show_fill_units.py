"""把填空块的空标识标在卷面上，供人工核对编号与卷面是否对应。

坐标从 ``configs/fill_units.json`` 的 ``_boxes_*`` 读，不写死在本脚本里。
目前只有物理 14 标定过坐标。改清单或改坐标后重跑本脚本出核对图。

用法::

    python3 scripts/show_fill_units.py            # 默认物理 14
    python3 scripts/show_fill_units.py --subject Physics --block 14 --student 1
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paper_mark.crop import crop_blocks, load_template
from paper_mark.filling import load_units

DATA = ROOT.parent / "Mask_Data"
MAP = ROOT / "configs" / "question_map.json"
OUT = ROOT / "outputs" / "filling_probe"
OUT.mkdir(parents=True, exist_ok=True)

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if not Path(FONT).is_file():
    c = list(Path("/usr/share/fonts").rglob("*CJK*"))
    FONT = str(c[0]) if c else ""


def F(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


# 11 个空：y 取实测答案线（跨30学生均值局部对比度峰），
# 线上下各留 34/6 作为作答区域。x 取该线上的横向深色段。
# Ⅰ 组：y=130(1) 177(2) 225(3:两段) 273(4)
# Ⅱ 组：y=364(1) 412(2:两段) 459(3) 508(4) 555(5)
def boxes_from_config(subject: str, block: str, units: list[str]):
    """从 fill_units.json 的 _boxes_<subject>_<block> 读坐标。"""
    import json

    p = ROOT / "configs" / "fill_units.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    key = f"_boxes_{subject.lower()}_{block}".replace("-", "_")
    box = d.get(key)
    if not box:
        return None
    try:
        return [tuple(box[u]) for u in units]
    except KeyError:
        return None


BOXES_FALLBACK = [
    (116, 130 - 34, 237, 130 + 6),      # 14-I-1
    (116, 177 - 34, 237, 177 + 6),      # 14-I-2
    (117, 225 - 34, 236, 225 + 6),      # 14-I-3-a
    (285, 225 - 34, 407, 225 + 6),      # 14-I-3-b
    (116, 273 - 34, 237, 273 + 6),      # 14-I-4
    (117, 364 - 34, 265, 364 + 6),      # 14-II-1
    (136, 412 - 34, 254, 412 + 6),      # 14-II-2-a
    (300, 412 - 34, 417, 412 + 6),      # 14-II-2-b
    (117, 459 - 34, 237, 459 + 6),      # 14-II-3
    (118, 508 - 34, 319, 508 + 6),      # 14-II-4
    (118, 555 - 34, 237, 555 + 6),      # 14-II-5
]

SUBJECT, BLOCK, STUDENT = "Physics", "14", 1
units = load_units(BLOCK, SUBJECT)
assert units, f"{SUBJECT}/{BLOCK} 没有空清单"
BOXES = boxes_from_config(SUBJECT, BLOCK, units)
if BOXES is None:
    assert len(units) == len(BOXES_FALLBACK), f"{len(units)} vs {len(BOXES_FALLBACK)}"
    BOXES = BOXES_FALLBACK

tpl = load_template(MAP, SUBJECT, "1")
SCAN = {"Math": "数学原卷扫描_第1页.jpg", "Physics": "物理原卷扫描_第1页.jpg",
        "Chemistry": "化学原卷扫描_第1页.jpg", "English": "英语原卷扫描_第1页.jpg",
        "Chinese": "语文原卷扫描_第1页.jpg"}
g = cv2.imread(str(DATA / SUBJECT / f"{SUBJECT}_masked" / str(STUDENT) / SCAN[SUBJECT]),
               cv2.IMREAD_GRAYSCALE)
blk = crop_blocks(g, tpl)[BLOCK]
h, w = blk.shape

SC = 1.9
up = cv2.resize(cv2.cvtColor(blk, cv2.COLOR_GRAY2BGR), None, fx=SC, fy=SC,
                interpolation=cv2.INTER_CUBIC)

for name, (x0, y0, x1, y1) in zip(units, BOXES):
    cv2.rectangle(up, (int(x0 * SC), int(y0 * SC)), (int(x1 * SC), int(y1 * SC)),
                  (0, 0, 225), 1)
    cv2.putText(up, name, (int(x0 * SC), int(y0 * SC) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 40, 0), 1, cv2.LINE_AA)

head = np.full((64, up.shape[1], 3), 250, np.uint8)
pil = Image.fromarray(cv2.cvtColor(head, cv2.COLOR_BGR2RGB))
d = ImageDraw.Draw(pil)
d.text((8, 6), f"{SUBJECT} 学生{STUDENT}  第{BLOCK}题  —— {len(units)} 个空标识与卷面的对应关系",
       font=F(20), fill=(0, 0, 0))
d.text((8, 34), "核对：每个红框是否压在一个答案上、标号顺序是否与卷面一致",
       font=F(16), fill=(90, 90, 90))
head = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

out = np.vstack([head, up])
p = OUT / f"{SUBJECT.lower()}{BLOCK.replace('-', '_')}_units_check.png"
cv2.imwrite(str(p), out)
print(f"{p}  {out.shape[1]}x{out.shape[0]}")
for i, (name, b) in enumerate(zip(units, BOXES), 1):
    print(f"  {i:2d}. {name:12s} 框 x{b[0]}-{b[2]} y{b[1]}-{b[3]}")
