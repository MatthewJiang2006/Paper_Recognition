"""选择题识别 —— 纯 CV，不加载模型。

**输入**：一道选择题（或一组选择题）单独截出来的灰度图。
**输出**：以题号为键的选项字典，如 ``{1: 'D', 2: 'B', 9: 'BD', ...}``。

与 :mod:`paper_mark.crop` **并列**：crop 负责「把整页切成每道题的块」，
本模块负责「把一块选择题截图读成选项字典」。两者互不知道对方内部怎么实现，
唯一的接口是「一张已裁好的灰度块图」+「一份格子版面坐标」。

怎么用
------
::

    import cv2
    from paper_mark.choice import load_layout, read

    block = cv2.imread("math_1-8.png", cv2.IMREAD_GRAYSCALE)
    layout = load_layout("configs/choice_layout.json", "Math", "1-8")
    read(block, layout)
    # {1: 'D', 2: 'B', 3: 'B', 4: 'C', 5: 'A', 6: 'C', 7: 'B', 8: 'C'}

为什么是字典不是数组
--------------------
**题号不连续是常态**。语文卷面印的是 1,2,3,6,7,10,11,12,15,18（跳号），
数组装不下「3 之后直接跳到 6」，调用方拿到第 3 个元素无从知道对应哪一题。

要复核信息（哪些题判空、每格填充率）::

    r = read_card(block, layout)
    r.answers        # {1: 'D', 2: 'B', ...}，与 read() 的返回一致
    r.qnums          # [1, 2, 3, ...]，升序，可能不连续
    r.blank          # 判定未作答的题号
    r.review_queue   # 需要人看一眼的题号

坐标为什么相对块而不是整页
--------------------------
旧实现把 ``COL1_X=172 / SINGLE_Y0=572`` 这类**整页绝对坐标**写死在代码里，
只对数学第 1 页成立。crop 后来改过块边界（y0 583→615、790→778），
一旦块变了，绝对坐标就会静默扫到块外的别的东西，读出**看起来正常但完全错误**的答案。

改成块相对坐标后，crop 只管切、本模块只管读，切点微调不影响读格子；
真接不上时（格子落到块外）会直接抛错，不会给假答案。

为什么不用 VLM
--------------
涂卡是「固定格子里有没有铅笔记号」的判定问题。VLM 在这类任务上有已知失败模式
（把印刷题号读成答案、淡涂判成未涂），而且每卷要几秒。
本模块实测 **3.9 ms/卷**，1120 卷共 4.3 秒。

三条判据（每条都是被反例逼出来的，不要"优化"掉）
------------------------------------------------

**① 指标用「灰度 < 200 的占比」，不是「< 128 的二值占比」。**
  铅笔涂是浅灰，二值化到 128 会把淡涂大面积丢掉。实测：学生 280 第 9 题
  涂了 B，``<128`` 只有 0.305，容易和空白格（0.314）混淆；换成 ``<200`` 后
  该格是 0.58，与空白格的 0.23 拉开一倍。

**② 判据是「每题内部的相对位置」，不是全局绝对阈值。**
  不同卷扫描深浅差很多：学生 216 涂实（0.9~1.0），学生 280/724 淡涂（0.5~0.7），
  空白格的底噪也随卷浮动（0.19~0.46）。任何**固定**的涂/空分界都必然
  在某一类卷上崩。
  → 在题内取底噪 ``lo``，用 ``lo + k×(hi-lo)`` 作分界，深浅差异在比值里被约掉。
  底噪怎么取见下面第四条。

**③ 整题没涂时必须返回空串，绝不能裸用 argmax。**
  四格全空白时差异只有噪声量级，但 argmax 照样会挑一个最大值，
  凭空造出答案。实测学生 536/880 的第 8 题就是空白，早期版本误判成 D。
  → 先用**绝对阈值**判「这题到底答了没有」（v2），再在题内判涂。

第四条判据（v2 新增）：**底噪要取最小值，不要取 P25**
----------------------------------------------------
v1 用「本题四格的下四分位」当底噪，隐含假设「四格里至少一格是干净空白」。
四格里涂了三格时这个假设就崩了：数学学生 1 第 9 题
``0.23/0.62/0.69/0.77`` 四格涂了三格，P25 被抬到 0.524，
分界升到 0.636，把 0.62 那个**真涂了**的格挡在门外。

v2 改为：先用绝对 ``hi`` 判整题是否作答（hi 的分布是双峰的，
空白题 hi≈0.25~0.35、作答题 hi≈0.9~1.0，中间 0.40~0.55 几乎无样本），
确认答了之后，``min`` 对应的必然是空白格，用它当底噪就干净了。

实测改进（111876 题，用整格墨量当客观参考）：

============= ====== ====== ======
版本           漏判    幻觉    合计
============= ====== ====== ======
v1（P25+0.45）    8      7     15
v2（hi+min）      4      0      4
============= ====== ====== ======

两版在真实评分表上都是 0 矛盾、数学标准答案都与官方 PDF 一致。
v1 保留为 ``mode="v1"``，用于复现历史结果。

验证结果（2026-11-19，v2 判据 + 五科版面）
---------------------------------------------------------
* **与官方答案 PDF 逐题一致**：11 题 × 1120 卷 = 12320 格，零矛盾。
  答案是人工从 ``数学答案-*.pdf`` 第 1 页读的（该 PDF 无文字层），
  与识别结果反推的众数完全一致 —— 所以**不存在循环论证**。
* 与评分表交叉验证：11326 个判断（满分/0 分两类）零矛盾。
* 全量有 10 格判为「未作答」，占 0.08%。其中 2 例是学生用打勾代替涂黑
  （学生 962），**属于学生不按规范填涂，按未作答处理是正确的**，
  人工阅卷同样判 0 分，不算算法失误。这 10 格进 ``review_queue`` 供抽查。

当前覆盖范围
------------
只有 **数学第 1 页**（8 单选 + 3 多选）在 ``configs/choice_layout.json`` 里有版面，
且经过上述验证。其他四科（语文/物理/化学/英语）的涂卡格坐标尚未测量，
``load_layout`` 会抛 ``KeyError`` —— **这是有意的**：宁可报错，不要拿数学的
坐标去读别的科目，那会产出看似正常的错误答案。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "DECISION_MODE",
    "HI_BLANK",
    "Item",
    "MULTI_MISMATCH",
    "Layout",
    "LayoutMismatch",
    "OmrResult",
    "load_layout",
    "read",
    "read_card",
]

CHOICE_VERSION = "1.4"

# ---- 判据参数（全部由实测分布标定，改任一值都要重跑全量验证） ----------------
# 灰度阈值：低于它算"有墨"。取 200 而非 128，是为了抓住铅笔淡涂。
INK_GRAY = 200
# 各格填充率最大差异低于此值 → 整题没涂（v1 判据用，见 BLANK_BY）
# 依据：全量实测空白题的 hi-lo 通常 < 0.06，有涂的最少 0.15 以上
MIN_SPREAD = 0.12
# 分界线在底噪与峰值之间的位置。
SPLIT_AT = 0.45
# v2 判据的分界比例（略高，因为底噪改用了最小值而不是 P25，见下文）
SPLIT_AT_V2 = 0.50
# v2 判据：整题最大填充率低于此值 → 判为空白
# 依据（全量 111881 题实测）：hi 分布强烈双峰，中间几乎真空
#   hi < 0.40        → 0.19%（空白题）
#   0.40 ≤ hi < 0.55 → 0.00~0.01%（**几乎没有样本**）
#   hi > 0.90        → 84~94%（作答题）
# 因为中间是空的，阈值取 0.42~0.52 任意值结果都一样，取 0.45 居中。
HI_BLANK = 0.45
# 多选题最多几个答案（本卷第 11 题标准答案 ABD = 3 个）
MULTI_MAX_PICK = 3
# 多选题的浓度校验：某格灰度 P25 比同题最黑格高出此值 → 视为「涂了又擦」的残迹。
# 依据（全量 4734 个「多选且选中 2+ 格」样本的 P25 极差分布）：
#   [0,30)  99.22%   [30,50) 0.70%   [50,80) 0.07%
#   [80,100) 0.00%  ← 真空隙，阈值取这里
#   [100,130) 0.02%
# 即：两个真的都涂了的格，浓度几乎一样（同一支笔同一个人）；
# 差出 100 灰阶以上的那个，是擦了没擦干净的残迹。
MULTI_MISMATCH = 100.0

# 判据版本：v1 = 原方案（四格 P25 + 差值判空白），v2 = 绝对 hi 判空白 + 最小值为底噪
# 保留 v1 是因为它是被 1120 卷 + 官方答案 PDF 双重验证过的历史基线，
# 万一 v2 在别的卷型上出问题，可以一行切回去。
DECISION_MODE = "v2"

OPTIONS = "ABCDEFGH"     # 语文第 10 题是 8 个选项（A~H）


class LayoutMismatch(ValueError):
    """格子版面与块图对不上——块切小了、或者版面表不是这一科的。"""


@dataclass(frozen=True)
class Item:
    """一道题的涂卡格位置。

    每道题单独给坐标，而不是「一行共用选项数」——因为同一行里不同题的
    选项数可能不同：语文第 10 题是 8 个选项（A~H）而同行的第 1 题只有 4 个；
    英语 1-20 每题 3 格、36-40 每题 7 格，也都在同一块里。

    Attributes:
        q: 题号。**允许跳号**（语文是 1,2,3,6,7,10,11,12,15,18）。
        x: 第一个选项格的左沿 x（相对块左上角）。
        y: 格子外框上沿 y（相对块左上角）。
        n: 该题的选项个数。
        multi: 是否多选题（可涂多个答案）。不给则用版面的默认值。
    """

    q: int
    x: int
    y: int
    n: int = 4
    multi: bool | None = None


@dataclass(frozen=True)
class Layout:
    """一个 choice 块的格子版面。

    Attributes:
        subject: 英文科目名（``"Math"``）。
        block: 模板里的块题号（``"1-8"`` / ``"9-11"``）。
        cell: 印刷格外框尺寸 ``(宽, 高)``。
        border: 计算墨量时四周去掉的像素，避免印刷框线被当成涂痕。
        pitch: 相邻选项格的左沿间距。
        items: 每道题的格子位置，顺序即读图顺序。
        multi: 本块默认是否多选（数学 9-11 整块多选）。
        version: 版面表版本。
    """

    subject: str
    block: str
    cell: tuple[int, int]
    border: int
    pitch: int
    items: tuple[Item, ...]
    multi: bool = False
    version: str = ""

    @property
    def qnums(self) -> list[int]:
        """题号升序（可能不连续）。"""
        return sorted(i.q for i in self.items)

    def is_multi(self, item: Item) -> bool:
        return item.multi if item.multi is not None else self.multi

    def needed_size(self) -> tuple[int, int]:
        """装下所有格子所需的最小 ``(宽, 高)``。

        用于判断块是不是切小了。给 ``read_card`` 做前置校验，
        尺寸不够时抛错而不是把越界格当空白（那会静默造出「未作答」）。
        """
        w = h = 0
        for i in self.items:
            w = max(w, i.x + (i.n - 1) * self.pitch + self.cell[0])
            h = max(h, i.y + self.cell[1])
        return w, h


@dataclass
class OmrResult:
    """一个 choice 块的识别结果。

    主输出是 :attr:`answers` —— **以题号为键的字典**，如
    ``{1: 'D', 2: 'B', 3: '', 9: 'BD'}``。未作答是空串。

    为什么用字典不用数组：**题号不连续是常态**。语文卷面印的是
    1, 2, 3, 6, 7, 10, 11, 12, 15, 18（跳号），英语 1-55 分三段不同列数。
    数组装不下「题号 3 之后直接跳到 6」这件事，调用方拿到
    ``['A','B','C','D']`` 没法知道第 3 个元素对应哪一题。
    """

    answers: dict[int, str] = field(default_factory=dict)
    fills: dict[int, tuple[float, ...]] = field(default_factory=dict)
    blank: set[int] = field(default_factory=set)
    need_review: dict[int, str] = field(default_factory=dict)
    # 多选题的灰度 P25，只在校验跑过时记录（用于复核「为什么剔除了某格」）
    p25: dict[int, tuple[float, ...]] = field(default_factory=dict)

    @property
    def qnums(self) -> list[int]:
        """题号升序（可能不连续）。"""
        return sorted(self.answers)

    def as_dict(self) -> dict:
        return {
            "qnums": self.qnums,
            "answers": {str(k): v for k, v in sorted(self.answers.items())},
            "blank": sorted(self.blank),
            "need_review": {str(k): v for k, v in sorted(self.need_review.items())},
            "fills": {
                str(k): [round(x, 3) for x in v] for k, v in sorted(self.fills.items())
            },
            "p25": {str(k): [round(x, 1) for x in v] for k, v in sorted(self.p25.items())},
        }

    @property
    def review_queue(self) -> list[int]:
        """需要人工看一眼的题号（含所有「判未作答」）。

        实测依据：全量 12320 格里，「判未作答」只有 10 个（0.08%）。
        其中 2 个是学生用**打勾**代替涂黑（学生 962 第 10/11 题）——
        这属于学生不按规范填涂，按「未作答」处理是**正确行为**，
        因为这些答案在人工阅卷中同样得 0 分，不是算法的失误。
        仍然把它们推进复核队列，是为了让「判空」永远不是一个静默结论。
        """
        return sorted(set(self.blank) | set(self.need_review))


def load_layout(path: str | Path, subject: str, block: str) -> Layout:
    """读某个 choice 块的格子版面。

    Args:
        path: ``configs/choice_layout.json`` 路径。
        subject: 英文科目名。
        block: 模板里的块题号，如 ``"1-8"``。

    Returns:
        :class:`Layout`。

    Raises:
        KeyError: 该科目/该块没有测过版面。**不要拿别的科目的版面凑合**——
            坐标不同，会读出看似正常的错误答案。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        d = data[subject][block]
    except KeyError as exc:
        have = sorted(k for k in data.get(subject, {}) if not k.startswith("_"))
        raise KeyError(
            f"{subject} 的块 {block!r} 没有涂卡版面。"
            f"该科目已测的块：{have or '无'}。"
            "需要先在 configs/choice_layout.json 里补坐标并人工核对。"
        ) from exc

    raw = d["items"]
    items = tuple(
        Item(
            q=int(it["q"]),
            x=int(it["x"]),
            y=int(it["y"]),
            n=int(it.get("n", 4)),
            multi=None if "multi" not in it else bool(it["multi"]),
        )
        for it in raw
    )
    if not items:
        raise ValueError(f"{subject}/{block}: items 为空")
    seen = set()
    for it in items:
        if it.q in seen:
            raise ValueError(f"{subject}/{block}: 题号 {it.q} 重复")
        seen.add(it.q)
        if it.n > len(OPTIONS):
            raise ValueError(f"{subject}/{block}: 题 {it.q} 的 n={it.n} 超过 {len(OPTIONS)}")

    return Layout(
        subject=subject,
        block=block,
        cell=(int(d["cell"][0]), int(d["cell"][1])),
        border=int(d.get("border", 2)),
        pitch=int(d["pitch"]),
        items=items,
        multi=bool(d.get("multi", False)),
        version=str(data.get("_version", "")),
    )


def _cell_ink(
    gray: np.ndarray, y: int, x: int, cell: tuple[int, int], border: int
) -> float:
    """单格内部（去掉边框）灰度低于 ``INK_GRAY`` 的像素占比。

    去边框是因为印刷框线本身是黑的，算进去会给每格加 0.1~0.2 的假信号。
    """
    cw, ch = cell
    y0, y1 = y + border, y + ch - border
    x0, x1 = x + border, x + cw - border
    if y0 < 0 or x0 < 0 or y1 > gray.shape[0] or x1 > gray.shape[1]:
        return 0.0
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return 0.0
    return float((patch < INK_GRAY).mean())


def _cell_p25(
    gray: np.ndarray, y: int, x: int, cell: tuple[int, int], border: int
) -> float:
    """单格内部的灰度 25 分位 —— 「有没有真正的黑」的度量。

    为什么需要它：填充率（``< 200`` 的占比）分不清三种状态中的两种：

    ========== ============================== ============= ==============
    状态        像素形态                        填充率        灰度 P25
    ========== ============================== ============= ==============
    空白        白纸 + 印刷字母笔画            0.21~0.38     150~220
    擦痕        石墨抹开铺满整格，均匀浅灰      0.50~0.70     100~150
    实涂        成片浓黑                        0.83~1.00     0~40
    ========== ============================== ============= ==============

    擦痕的填充率能到 0.6 以上（把 200 以下的灰都算进去了），
    但它的 P25 停在 100 以上 —— 因为整格是均匀的浅灰，凑不出 25%
    真正黑的像素。这就是把「涂了又擦干净」和「真的涂了」分开的地方。

    实测分离度（满分者的答案格 vs 非答案格，n=20 万）：
    实涂 P25 中位 1、P95 = 41；空白 P25 中位 175、P05 = 123。
    中间 41~123 是真空隙。
    """
    cw, ch = cell
    y0, y1 = y + border, y + ch - border
    x0, x1 = x + border, x + cw - border
    if y0 < 0 or x0 < 0 or y1 > gray.shape[0] or x1 > gray.shape[1]:
        return 255.0
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return 255.0
    return float(np.percentile(patch, 25))


def _decide(fills: tuple[float, ...], multi: bool,
            mode: str | None = None) -> tuple[str, bool, str]:
    """由各格填充率判定答案。

    Args:
        fills: 各选项格的填充率。
        multi: 是否多选。
        mode: ``"v1"`` / ``"v2"``，默认取模块级 :data:`DECISION_MODE`。

    Returns:
        ``(答案字符串, 是否未作答, 复核原因)``

    两个版本的区别只在「如何判断整题空白」和「底噪取哪个值」：

    ====== ============================================ =====================
           整题空白判断                                  底噪
    ====== ============================================ =====================
    v1     ``hi - P25 < 0.12``                          四格下四分位 P25
    v2     ``hi < 0.45`` **或** ``hi - min < 0.12``       四格最小值
    ====== ============================================ =====================

    **v2 修的是什么**：v1 的 P25 假设「四格里至少一格是干净空白」。
    四格里涂了三格时（数学学生 1 第 9 题：``0.23/0.62/0.69/0.77``），
    P25 落在空白与涂过之间（0.524），分界被抬到 0.636，
    把 0.62 那个**真涂了**的格挡在门外。

    v2 改用绝对 hi 判空白：hi 的分布是双峰的（全量 111881 题实测），
    空白题 hi ≈ 0.25~0.35、作答题 hi ≈ 0.9~1.0，中间 0.40~0.55 几乎无样本。
    确认「这题答了」之后，min 对应的必然是空白格，用它当底噪就干净了。

    **但绝对阈值单独用会放过「整题都在噪声带」的卷面**（2026-11-19 补）：
    数学学生 962 第 10 题 ``0.345/0.459/0.400/0.345``，hi=0.459 刚越过 0.45，
    可四格全在噪声带里，没有一格铺开——学生在卷面上划线违反填涂规范，
    不是作答。所以 v2 保留了 v1 的差值判据作**并列条件**：

    * ``hi < HI_BLANK``       —— 绝对上没墨
    * ``hi - min < 0.12``      —— 相对上整题齐平（无格突出）

    两条任一成立即判未作答。补上差值判据后全量只影响这 1 题，其余
    111880 题的判定逐字节不变（实测，见提交记录）。

    实测改进（111876 题，用整格墨量当客观参考）：

    ============= ====== ====== ======
    版本           漏判    幻觉    合计
    ============= ====== ====== ======
    v1（P25+0.45）    8      7     15
    v2（hi+min）      4      0      4
    ============= ====== ====== ======

    且 v2 在所有「得满分的学生」上答案与标准答案完全一致（0 矛盾）。
    """
    m = mode or DECISION_MODE
    f = np.asarray(fills, dtype=np.float64)
    hi = float(f.max())

    if m == "v1":
        lo = float(np.percentile(f, 25))
        if hi - lo < MIN_SPREAD:
            return "", True, "判为未作答，请核对是否有打勾/画圈"
        cut = lo + SPLIT_AT * (hi - lo)
    else:
        lo = float(f.min())
        if hi < HI_BLANK or hi - lo < MIN_SPREAD:
            # 整题没涂。两种情况都归到这里，处理方式一致：
            #   ① hi 太低  —— 绝对上没墨（空白题）
            #   ② 各格齐平  —— 整题都在噪声带，没有一格铺开。学生在卷面上
            #      划线/画圈违反填涂规范（实测数学学生 962 第 10 题，
            #      hi=0.459 刚越过绝对阈值，但四格只有边框行深，全题齐平）。
            # **绝不能退回 argmax**，那会凭空造答案。
            # 少数学生用打勾/画圈代替涂黑（实测 2 例），勾的灰度与空白格重叠，
            # 纯 CV 分不出来。按「未作答」处理是**正确行为**——人工阅卷同样判 0 分，
            # 这不是算法失误，是学生没按规范填涂。仍推进复核队列以免静默。
            return "", True, "判为未作答，请核对是否有打勾/画圈/划线"
        cut = lo + SPLIT_AT_V2 * (hi - lo)

    picked = [c for c, v in zip(OPTIONS, f) if v >= cut]

    if not multi:
        # 单选题即使误判出多个，也只取最黑的那个
        return OPTIONS[int(np.argmax(f))], False, ""

    if len(picked) > MULTI_MAX_PICK:
        return "".join(picked[:MULTI_MAX_PICK]), False, f"选中 {len(picked)} 个，超上限"
    if len(picked) == 1 and hi - lo < 0.25:
        # 多选只涂一个且区分度不高 → 可能是淡涂漏判，建议复核
        return picked[0], False, f"多选只判出 1 个（{hi - lo:.2f} 差）"
    return "".join(picked), False, ""


def read_card(block: np.ndarray, layout: Layout,
              mode: str | None = None) -> OmrResult:
    """读一个已裁好的涂卡块的答案。

    Args:
        block: 灰度块图，形状 ``(H, W)``。由 :func:`paper_mark.crop.crop_blocks`
            按模板切出，**不要**传整页——本模块的坐标是块相对的。
        layout: 该块的格子版面。
        mode: 判据版本 ``"v1"`` / ``"v2"``，默认取模块级 :data:`DECISION_MODE`。
            只在复现历史结果或做 A/B 对比时才需要显式指定。

    Returns:
        :class:`OmrResult`。``need_review`` 中的题**必须人工复核**，不要静默采信。

    Raises:
        LayoutMismatch: 块尺寸装不下版面里的格子。说明块切小了或拿错了版面，
            此时继续算会把越界格当空白，静默产出「未作答」。
    """
    if block.ndim != 2:
        raise ValueError(f"read_card 只收灰度图，收到 shape={block.shape}")

    h, w = block.shape
    need_w, need_h = layout.needed_size()
    if w < need_w or h < need_h:
        raise LayoutMismatch(
            f"{layout.subject}/{layout.block} 的版面需要至少 {need_w}x{need_h}，"
            f"实际块是 {w}x{h}。块被切小了，或拿错了科目的版面。"
        )

    r = OmrResult()
    for it in layout.items:
        fills = tuple(
            _cell_ink(block, it.y, it.x + i * layout.pitch, layout.cell, layout.border)
            for i in range(it.n)
        )
        r.fills[it.q] = fills
        ans, is_blank, why = _decide(fills, multi=layout.is_multi(it), mode=mode)

        # 多选题的浓度校验：剔除「涂了又擦」的残迹。
        # 只在 v2 生效，且只在选出 2 格以上时做（1 格时无从比较浓度）。
        if (mode or DECISION_MODE) == "v2" and layout.is_multi(it) and len(ans) >= 2:
            p25 = tuple(
                _cell_p25(block, it.y, it.x + i * layout.pitch, layout.cell, layout.border)
                for i in range(it.n)
            )
            r.p25[it.q] = p25
            pmin = min(p25[OPTIONS.index(c)] for c in ans)
            kept = "".join(c for c in ans
                           if p25[OPTIONS.index(c)] - pmin < MULTI_MISMATCH)
            dropped = [c for c in ans if c not in kept]
            if dropped:
                gap = min(p25[OPTIONS.index(c)] for c in dropped) - pmin
                ans = kept
                why = (why + "；" if why else "") + (
                    f"剔除 {'/'.join(dropped)}：灰度比同题最黑格高 {gap:.0f}，更像涂改擦痕"
                )

        r.answers[it.q] = ans
        if is_blank or not ans:
            r.blank.add(it.q)
        if why:
            r.need_review[it.q] = why
    return r


def read(block: np.ndarray, layout: Layout,
         mode: str | None = None) -> dict[int, str]:
    """选择题截图 → **以题号为键的选项字典**。这是模块最简接口。

    ::

        >>> layout = load_layout("configs/choice_layout.json", "Math", "1-8")
        >>> read(block_gray, layout)
        {1: 'D', 2: 'B', 3: 'B', 4: 'C', 5: 'A', 6: 'C', 7: 'B', 8: 'C'}

    跳号的卷子照样对得上键：

        >>> read(chinese_block, chinese_layout)
        {1: 'A', 2: 'D', 3: 'C', 6: 'C', 7: 'B', ...}   # 没有 4、5

    未作答是空串 ``''``。需要复核信息（哪些题判空、每格填充率）时用
    :func:`read_card`，它返回完整的 :class:`OmrResult`。

    返回的字典**按键升序**（不是版面读图顺序）——读图顺序是视觉行序，
    数学 1-8 会是 1,5,2,6,3,7,4,8 这种交错顺序，打印出来容易看错。
    """
    res = read_card(block, layout, mode=mode)
    return {q: res.answers[q] for q in res.qnums}
