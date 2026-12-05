"""由人工核对过的边界值生成 question_map.json。

坐标来源
--------
全部来自 `outputs/template_sheets/` 的核对图与 `.tmp/g_*.png` 的带刻度图，
逐页读出来的。不是检测推断，也不是从旧模板继承——旧模板的 ``columns`` 用的是
「页宽三分」，不是真实印刷框，会把装订区和姓名栏切进去。

坐标含义
--------
``x0/x1/y0/y1`` 是**答题区矩形**，左闭右开。约定：

* ``y0`` 含题号行（转录时需要题号，缺了模型不知道是哪题）
* ``y1`` 到下一题的题号行之前，不含下一题的题号
* ``x`` 范围是**印刷框内沿**，不含装订孔与左侧竖排名
* 跨栏题（语文作文、英语 66-67）直接写 ``x0=0, x1=页宽``，用 ``essay`` 类型

版本与校验
----------
新增三个顶层字段，供模板校验用：

* ``_version``：模板版本，改坐标就递增
* ``_paper``：卷子标识（学校 + 学年 + 科目），人工填
* 每页的 ``_size``：该页像素尺寸，尺寸不符直接拒用
* 每页的 ``_first_qnum``：首个块的题号，用于 OCR 比对（见 template 模块）
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "configs" / "question_map.json"

CN = {"Math": "数学", "Chinese": "语文", "Physics": "物理",
      "Chemistry": "化学", "English": "英语"}


def fill_images(data: dict) -> None:
    """给每页补 ``image`` 字段。

    ``load_map`` 会读它，缺了就变成空串。文件名按 Mask_Data 的命名规则生成：
    ``<中文科目>原卷扫描_第<N>页.jpg``。
    """
    for subj, cn in CN.items():
        if subj not in data:
            continue
        for pg, info in data[subj].get("pages", {}).items():
            info.setdefault("image", f"{cn}原卷扫描_第{pg}页.jpg")



def q(qid, typ, col, y0, y1, note="", x0=None, x1=None, continues=""):
    d = {"q": qid, "type": typ, "col": col, "y0": y0, "y1": y1}
    if x0 is not None:
        d["x0"] = x0
        d["x1"] = x1
    if note:
        d["note"] = note
    if continues:
        d["continues"] = continues
    return d


PAPER = "2611 高二杭州（含周边）2026 学年第一学期期中"

data = {
    "_readme": "题号 → 答题区像素坐标。人工核对版，见 src/paper_mark/crop/README.md",
    "_version": "3.4",
    "_paper": PAPER,
    "_how": (
        "x0/x1/y0/y1 是答题区矩形（左闭右开）。y0 含题号行，y1 到下一题题号行之前。"
        "x 范围是印刷框内沿，不含装订区。跨栏题直接写 x0=0/x1=页宽。"
    ),
    "_verified": "2026-11-19 逐页带刻度图核对（outputs/template_sheets/）",

    # =====================================================================
    "Math": {
        "subject_cn": "数学",
        "pages": {
            "1": {
                "size": [2199, 1555],
                "image": "数学原卷扫描_第1页.jpg",
                "_first_qnum": "1-8",
                "columns": [[156, 789], [789, 1452], [1452, 2109]],
                "questions": [
                    q("1-8", "choice", 1, 540, 700, "一、单选题标题 + 涂卡 1-8"),
                    q("9-11", "choice", 1, 705, 875, "二、多选题标题 + 涂卡 9-11"),
                    q("12", "fill", 1, 895, 1075, "三、填空题标题 + 第12题横线"),
                    q("13", "fill", 1, 1075, 1165, "第13题横线；横线止于 x≈545，右侧空白收到 560",
                      x1=560),
                    q("14", "fill", 1, 1165, 1440, "第14题 + 下方空白作答区"),
                    q("15", "subjective", 2, 140, 1440, "四、解答题标题 + 第15题，整栏"),
                    q("16", "subjective", 3, 140, 1440, "第16题，整栏"),
                ],
            },
            "2": {
                "size": [2199, 1555],
                "_first_qnum": "17",
                "columns": [[110, 743], [743, 1392], [1392, 2038]],
                "questions": [
                    q("17", "subjective", 1, 136, 1431, "整栏一题"),
                    q("18", "subjective", 2, 135, 1431, "题号左半被页边裁掉"),
                    q("19", "subjective", 3, 136, 1431, "整栏一题"),
                ],
            },
        },
    },

    # =====================================================================
    "Chinese": {
        "subject_cn": "语文",
        "pages": {
            "1": {
                "size": [2199, 1555],
                "_first_qnum": "1-18",
                "columns": [[149, 781], [781, 1460], [1460, 2110]],
                "questions": [
                    q("1-18", "choice", 1, 600, 760,
                      "选择题标题+涂卡10格（题号跳号 1,2,3,6,7,10,11,12,15,18）"),
                    q("4", "subjective", 1, 790, 1060, "非选择题标题+第4题"),
                    q("5", "subjective", 1, 1060, 1430, "第5题"),
                    q("8", "subjective", 2, 128, 460, "第8题"),
                    q("9", "subjective", 2, 470, 830, "第9题"),
                    q("13", "subjective", 2, 830, 1150, "含(1)(2)两小问"),
                    q("14", "subjective", 2, 1150, 1432, "第14题"),
                    q("16", "subjective", 3, 130, 465, "现代文阅读16题"),
                    q("17", "subjective", 3, 470, 695, "默写(1)-(4)"),
                    q("19", "subjective", 3, 700, 790, "第19题"),
                    q("20", "subjective", 3, 790, 985, "第20题"),
                    q("21", "subjective", 3, 985, 1148, "21题号+作答，勿并入20题"),
                    q("22", "subjective", 3, 1148, 1435, "第22题"),
                ],
            },
            "2": {
                "size": [2199, 1555],
                "_first_qnum": "23",
                "columns": [[83, 2023]],
                "questions": [
                    q("23", "essay", 1, 136, 1435,
                      "60分作文，三栏连续书写，x0..x1 覆盖整页", x0=0, x1=2199),
                ],
            },
        },
    },

    # =====================================================================
    "Physics": {
        "subject_cn": "物理",
        "pages": {
            "1": {
                "size": [2199, 1555],
                "_first_qnum": "1-13",
                "columns": [[162, 800], [800, 1445], [1445, 2109]],
                "questions": [
                    # y0=615：从「一、二选择题」标题行起。583 会把注意事项表格
                    # 尾行（缺考标记 / 5. 保持答题纸整洁）带进来，实测表格横线在 603。
                    # y1=778：涂卡框底边在 768，770~787 是空白带，「三、非选择题」
                    # 标题从 788 起。原来的 790 把这行字切成两半（两块的都残缺）。
                    q("1-13", "choice", 1, 615, 778, "一、二选择题标题 + 涂卡 1-13", x1=780),
                    q("14", "fill", 1, 778, 1440, "三、非选择题标题 + 第14题全部小问"),
                    q("15", "subjective", 2, 142, 1440, "整栏一题"),
                    q("16", "subjective", 3, 142, 1440, "整栏一题"),
                ],
            },
            "2": {
                "size": [2199, 1555],
                "_first_qnum": "17",
                "columns": [[103, 738], [738, 1383], [1383, 2030]],
                "questions": [
                    q("17", "subjective", 1, 138, 1408, "整栏一题"),
                    q("18", "subjective", 2, 137, 1408, "题号左半被页边裁掉"),
                ],
            },
        },
    },

    # =====================================================================
    "Chemistry": {
        "subject_cn": "化学",
        "pages": {
            "1": {
                "size": [1099, 1555],
                "_first_qnum": "1-20",
                "columns": [[163, 1068]],
                "questions": [
                    q("1-20", "choice", 1, 450, 638,
                      "一、选择题标题 + 涂卡 4列x5行；x0 避开装订方块(126~143)",
                      x0=150, x1=920),
                    q("21", "subjective", 1, 643, 1112, "二、填空题标题 + 第21题"),
                    q("22", "subjective", 1, 1112, 1437, "第22题"),
                ],
            },
            "2": {
                "size": [1099, 1555],
                "_first_qnum": "22-part2",
                "columns": [[50, 956]],
                "questions": [
                    q("22-part2", "subjective", 1, 98, 392,
                      "22题的(4)(5)续在第2页顶部", continues="22"),
                    q("23", "subjective", 1, 392, 932, "(1)-(4)"),
                    q("24", "subjective", 1, 932, 1437, "(1)起"),
                ],
            },
        },
    },

    # =====================================================================
    "English": {
        "subject_cn": "英语",
        "pages": {
            "1": {
                "size": [1099, 1555],
                "_first_qnum": "1-55",
                "columns": [[154, 1060]],
                "questions": [
                    # y0=435：表格横线在 432、答题框顶在 441，取两者之间。
                    # 415 会把注意事项表格尾行连同一条横线带进来。
                    q("1-55", "choice", 1, 435, 822,
                      "涂卡区，4列结构，题号 1-55 分三组", x1=1050),
                    q("56-65", "fill", 1, 872, 978, "第二节：语法填空，含61-65第二行", x1=1002),
                    q("writing", "subjective", 1, 980, 1424,
                      "第一节：应用文写作（满分15分）；下界避开页底提示文字", x1=1050),
                ],
            },
            "2": {
                "size": [1099, 1555],
                "_first_qnum": "writing-part2",
                "columns": [[55, 946]],
                "questions": [
                    q("writing-part2", "subjective", 1, 112, 285,
                      "writing 写到第2页顶部的续行", continues="writing"),
                    q("66-67", "essay", 1, 285, 1420,
                      "第二节：续写，含标题行"),
                ],
            },
        },
    },
}

fill_images(data)
OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
n = sum(len(p["questions"]) for s in ("Math", "Chinese", "Physics", "Chemistry", "English")
        for p in data[s]["pages"].values())
print(f"已写出 {OUT.relative_to(ROOT)}：5 科 10 页 {n} 条，版本 {data['_version']}")
