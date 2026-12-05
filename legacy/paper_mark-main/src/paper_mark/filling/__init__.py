"""填空题转录 —— 交给 VLM，本模块只做「怎么问」和「怎么收」。

**输入**：一个填空题块（灰度图）+ 这一块里包含哪些空 + 一个 ``ask_vlm``。
**输出**：以空标识为键的文本字典，如 ``{"56": "paints", "57": "luxurious"}``。

与 :mod:`paper_mark.crop` / :mod:`paper_mark.choice` **并列**：

====================  ==========================================  ==========================
模块                   负责                                          输入 → 输出
====================  ==========================================  ==========================
``crop``              把整页切成每道题的块                          整页 → 块图
``choice``            把涂卡块读成选项                             块图 → ``{题号: "AB"}``
``filling``           把填空块交给 VLM 读成文本                     块图 → ``{空: "答案"}``
====================  ==========================================  ==========================

为什么填空不做 CV
-----------------
试过、失败过，不要再试：

* **下划线检测**。填空的答案位置是「一条下划线」，不是固定格子。实测三种判据
  全不可靠：最长连续段（手写压线会把线打断）、行深色总数（密集文字行同样高）、
  跨学生均值谷底（能定位 y，但一条线下常有多个空，x 边界切不准）。
* 更根本的原因是**填空的答案形式不定**：可能是分式、根号、带单位的数值、
  一整个单词、两行书写。CV 能判「这块有墨」，但无法产出「√14/4」这种文本。
  而下游判分需要的是文本。

所以本模块**不做任何版面检测**：块由 crop 给出，空标识由调用方给出
（来自模板的块题号），识别由 VLM 完成。本模块只解决两件确定性的事：

1. **怎么问** —— 把「这一块里有哪几个空」讲清楚，要求 VLM 按 JSON 回答
2. **怎么收** —— 解析 VLM 的返回，剥掉 markdown 围栏、容错、失败不炸整页

注入依赖
--------
``ask_vlm`` 签名 ``(PIL.Image, prompt) -> str``，由调用方注入。这样：

* 本模块不 import torch，纯逻辑，可在没有 GPU 的机器上跑测试
* 换本地/远程后端只改注入的那个函数，本模块一个字不用改

怎么用
------
::

    import cv2
    from paper_mark.filling import read

    block = cv2.imread("english_56-65.png", cv2.IMREAD_GRAYSCALE)
    read(block, qs=[str(i) for i in range(56, 66)], ask_vlm=vlm)
    # {"56": "paints", "57": "luxurious", ..., "65": "them"}

多小问的填空题（物理 14 有 9 个小问）把空标识写成 ``"14-1"``、``"14-2"``……
调用方决定命名，本模块只当作不透明字符串。

判空的处理
----------
VLM 对空白图有已知的编造倾向（会硬凑出一个答案）。所以：

* prompt 里明确要求「没写字的空返回空字符串」
* 返回空字符串或 ``"（空）"`` 之类占位符的，统一归一到 ``""``
* ``verbose`` 打开时，把每个空的原样返回也带上，便于复核

**不在这里判空。** CV 判空（有没有墨）与 VLM 判空（读出了什么）是两件事，
需要时由调用方用 CV 先行过滤，别让本模块兼任——职责一混，判据又会互相污染。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "DEFAULT_UNITS_PATH",
    "FILLING_VERSION",
    "FillingResult",
    "SYSTEM_PROMPT",
    "build_prompt",
    "load_units",
    "parse_reply",
    "preprocess",
    "read",
]

FILLING_VERSION = "1.2"

# 空清单配置的默认位置。只描述「这块里有哪些空」，不含任何坐标 ——
# 本模块不做版面检测，所以清单里只需要名字。
DEFAULT_UNITS_PATH = Path(__file__).resolve().parents[3] / "configs" / "fill_units.json"

# 放大倍数。填空的字通常比题干小，放大后 VLM 识别率明显更好。
# 上限在 preprocess 里控制，避免超大图拖慢推理。
DEFAULT_UPSCALE = 1.6
MAX_SIDE = 2400

# 定位用的 system prompt。这段**必须留着**，别以为「越短越好」就一并删掉 ——
# 实测删掉它会让准确率从 62.5% 掉回 50.0%（见下方 USER_PROMPT_TMPL 的表格，
# C 组）。原因大概是：没有「只转录手写内容」这句，模型遇到淡字迹会保守到直接
# 返回空（s11 从 3/3 掉到 0/3）。
SYSTEM_PROMPT = (
    "你是一个专业的手写答卷转录系统。"
    "你会看到一份试卷上某个填空题区域。请只转录学生手写的答案内容，"
    "不要复述印刷的题号、下划线、分数标注或题目文字。"
)

# 极简 prompt。**不要再往里加东西**，这是实测出来的：
#
# 同一张数学第 13 题（√14/4，「14」的整字只有 29px 宽、1 的竖笔 2px），
# 用评分表证明该题满分的 265 名学生里前 16 人 × 3 次做严格 A/B：
#
#   A  396 字 user + system  → 50.0%
#   B   37 字 user + system  → 62.5%   ← 采用
#   C   37 字 user，无 system → 50.0%
#
# 结论有两条，都要守住：
#
# 1. **user prompt 越短越好**。指令越长，模型越倾向用「数学上合理的答案」
#    改写图像——396 字里那句「根号写成 \sqrt{x}」本身就在提示它该看到什么。
#    而模型不提也会输出 LaTeX，那些规则是纯负担：既没用，又有害（s1 的
#    √14/4 在 A 组被读成 √4/4，在 B 组读对）。
# 2. **但 system prompt 那一句必须留**（见 :data:`SYSTEM_PROMPT`）。它是
#    「只看手写、别管印刷」的锚，删掉后模型对淡字迹会保守到返回空。
#
# 测试里 :func:`test_prompt_stays_short` 卡住了长度上限，防止有人又往里加规则。
USER_PROMPT_TMPL = """读出学生手写的内容，只输出 JSON：{keys}
没写的空留空。"""

# VLM 常用来表示「没写」的写法，统一归一成空串
_BLANK_TOKENS = {
    "", "-", "—", "－", "空", "空白", "(空)", "（空）", "无", "未作答",
    "未填写", "null", "none", "n/a", "na", "n.a.", "/", "／",
}


@dataclass
class FillingResult:
    """一个填空块的转录结果。

    Attributes:
        texts: ``{空标识: 文本}``。未作答是 ``""``。
        raw: VLM 的原始返回，便于复核。
        error: 出错的空标识 → 错误说明。空字典表示全部成功。
    """

    texts: dict[str, str] = field(default_factory=dict)
    raw: str = ""
    error: dict[str, str] = field(default_factory=dict)

    @property
    def written(self) -> list[str]:
        return [q for q, t in self.texts.items() if t]

    @property
    def blank(self) -> list[str]:
        return [q for q, t in self.texts.items() if not t]

    def as_dict(self) -> dict:
        return {
            "texts": dict(sorted(self.texts.items(), key=lambda kv: _qsort(kv[0]))),
            "written": self.written,
            "blank": self.blank,
            "error": self.error,
        }


def _qsort(q: str):
    """让 ``"12"`` 排在 ``"9"`` 后面：按数字段排序，非数字段原样比较。"""
    return [(0, int(t)) if t.isdigit() else (1, t) for t in re.split(r"(\d+)", q) if t]


def build_prompt(qs: list[str]) -> str:
    """拼出要求 VLM 按 JSON 回答的 prompt。

    键值对写成 ``{"12": "", "13": ""}`` 的完整形状，模型照抄结构比读列表更稳。
    """
    if not qs:
        raise ValueError("qs 不能为空：至少要知道这一块里有哪些空")
    keys = "{" + ", ".join(f'"{q}": ""' for q in qs) + "}"
    return USER_PROMPT_TMPL.replace("{keys}", keys)


def load_units(
    block: str,
    subject: str,
    path: str | Path | None = None,
) -> list[str] | None:
    """从空清单读这一块里有哪些空。

    Args:
        block: 模板里的块题号（``"14"`` / ``"56-65"``）。
        subject: 英文科目名。
        path: 清单路径，默认 :data:`DEFAULT_UNITS_PATH`。传 ``None`` 用默认值。

    Returns:
        空标识列表，顺序即卷面顺序。**该块没有单独配置时返回 ``None``**，
        由调用方决定怎么回退（通常按块题号展开：``"56-65"`` → 56..65）。

        返回 ``None`` 而不是自己展开，是为了让本模块完全不依赖
        :mod:`paper_mark.crop` —— 展开逻辑是「块题号怎么解释」，
        属于接缝的职责，不属于填空识别的职责。
    """
    p = Path(path) if path else DEFAULT_UNITS_PATH
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"空清单 {p} 不是合法 JSON：{exc}") from exc

    units = data.get(subject, {}).get(block)
    if units is None:
        return None
    if not isinstance(units, list) or not units:
        raise ValueError(f"{p}: {subject}/{block} 的空清单必须是非空列表")

    out = [str(u) for u in units]
    dup = {u for u in out if out.count(u) > 1}
    if dup:
        # 重号会让 VLM 的 JSON 键互相覆盖，必须在加载阶段就挡住
        raise ValueError(f"{p}: {subject}/{block} 有空标识重复：{sorted(dup)}")
    return out


def preprocess(block: np.ndarray, upscale: float = DEFAULT_UPSCALE) -> np.ndarray:
    """把块图整理成适合 VLM 的形态：灰度、放大、限制最大边。

    不做二值化、不做对比度拉伸 —— 这两步会削掉淡写笔画，
    而 VLM 自己对图像有归一化，额外处理反而丢信息。
    """
    if block.ndim == 3:
        import cv2

        block = cv2.cvtColor(block, cv2.COLOR_BGR2GRAY)
    h, w = block.shape
    scale = upscale
    longest = max(h, w)
    if longest * scale > MAX_SIDE:
        scale = MAX_SIDE / longest
    if abs(scale - 1.0) < 1e-3:
        return block
    import cv2

    # 注意 scale 可能小于 1（原图本身就超过 MAX_SIDE），此时是缩小，同样要执行
    return cv2.resize(block, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _strip_fence(text: str) -> str:
    """去掉 ```json ... ``` 围栏，只留中间内容。"""
    t = text.strip()
    m = re.match(r"^```[a-zA-Z]*\s*(.*?)\s*```$", t, re.S)
    return m.group(1).strip() if m else t


def _norm_blank(v: str) -> str:
    s = str(v).strip().strip('"').strip("'").strip()
    # 去掉首尾的圆括号/方括号包裹（有些模型会写 (答案)）
    if len(s) >= 2 and s[0] in "(（" and s[-1] in ")）":
        s = s[1:-1].strip()
    return "" if s.lower() in _BLANK_TOKENS else s


def parse_reply(reply: str, qs: list[str]) -> dict[str, str]:
    """解析 VLM 的返回，映射到给定的 qs 上。

    三种情况都处理，**绝不抛异常**让整页转录失败：

    1. 正常 JSON → 按键取值
    2. JSON 外面包了说明文字 → 截取第一个 ``{`` 到最后一个 ``}``
    3. 完全不是 JSON → 若只有一个空，把它整体当答案；多个空则全置空并交由
       :func:`read` 记进 ``error``（宁可标错，不要瞎猜对应关系）

    Args:
        reply: VLM 的原始返回。
        qs: 期望的空标识列表。

    Returns:
        ``{空标识: 文本}``，键与 ``qs`` 完全一致。
    """
    body = _strip_fence(reply or "")
    data = None

    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        i, j = body.find("{"), body.rfind("}")
        if 0 <= i < j:
            try:
                data = json.loads(body[i:j + 1])
            except json.JSONDecodeError:
                data = None

    if isinstance(data, dict):
        out = {}
        for q in qs:
            if q in data:
                out[q] = _norm_blank(data[q])
            else:
                # 模型偶尔把键写成 "第56题" 或 "56."，做一次宽松匹配
                hit = next((k for k in data
                            if str(k).replace("第", "").replace("题", "").strip(" .、") == q),
                           None)
                out[q] = _norm_blank(data[hit]) if hit is not None else ""
        return out

    # 不是 JSON：单空时整段就是答案，多空无法对应
    if len(qs) == 1:
        return {qs[0]: _norm_blank(body)}
    return {q: "" for q in qs}


def read(
    block: np.ndarray,
    qs: list[str],
    ask_vlm,
    *,
    upscale: float = DEFAULT_UPSCALE,
    system_prompt: str | None = SYSTEM_PROMPT,
) -> FillingResult:
    """把一个填空块交给 VLM，读成 ``{空: 文本}``。

    Args:
        block: 灰度块图，形状 ``(H, W)``。由 :func:`paper_mark.crop.crop_blocks`
            切出，**不要**传整页。
        qs: 这一块里包含的空标识，顺序即卷面顺序。允许不连续（``"56"..."65"``）。
        ask_vlm: ``(PIL.Image, prompt) -> str``。由调用方注入。
        upscale: 送模型前放大多少倍。默认 1.6。
        system_prompt: 默认 :data:`SYSTEM_PROMPT`，**别改成 ``""``**——实测删掉
            这句会让准确率从 62.5% 掉到 50.0%。传 ``None`` 仅供调试做 A/B。

            接缝只给 ``(image, prompt)``，所以这里把 system 拼在 user 前面
            （``"{system}\\n\\n{user}"``）。实测拼接与分成两条 message 逐人逐次
            结果完全一致（30/48 vs 30/48），不需要改 ask_vlm 的签名。

    Returns:
        :class:`FillingResult`。``error`` 非空说明该块没读成功，``texts``
        仍会给出全部 qs 的键（值按空串处理），方便下游统一处理。
    """
    from PIL import Image

    if block is None or getattr(block, "size", 0) == 0:
        raise ValueError("block 是空图，检查 crop 是否切到了东西")
    if not qs:
        raise ValueError("qs 不能为空")

    qs = [str(q) for q in qs]
    prompt = build_prompt(qs)
    if system_prompt:
        prompt = f"{system_prompt}\n\n{prompt}"

    img = preprocess(block, upscale)
    try:
        reply = ask_vlm(Image.fromarray(img), prompt)
    except Exception as exc:                      # noqa: BLE001 单块失败不炸整页
        return FillingResult(
            texts={q: "" for q in qs},
            raw="",
            error={qs[0]: f"{type(exc).__name__}: {exc}"},
        )

    texts = parse_reply(reply, qs)
    res = FillingResult(texts=texts, raw=reply or "")
    # 解析出结构但文本全空、且模型返回里明显有内容 → 无法对应，标为待复核
    if len(qs) > 1 and not any(texts.values()) and (reply or "").strip():
        body = _strip_fence(reply)
        if body and not body.lstrip().startswith("{"):
            res.error[qs[0]] = "返回不是 JSON，多空无法自动对应，需要人工复核"
    return res
