#!/usr/bin/env python3
"""把模型转录结果与人工金标比对，给出可比较的硬指标。

没有金标时，「改了参数是变好还是变坏」只能靠眼睛看；这个脚本把差别量化：

* **CER**：归一化后的字符错误率（编辑距离 / 金标长度），越低越好。
* **行命中率**：金标每一行是否能在输出里找到相似度 ≥ 0.75 的对应行。
* **漏行 / 多行**：金标里找不到对应物的行数，输出里凭空多出来的行数。
* **粘连行（净）**：一行里出现 2 个以上 `=` 的行数，减去金标自身同类行数。
  金标里本来就有 `f(1)=\\dfrac{4}{5}` 这种连等式，所以要减掉基线，只看多出来的部分。

用法::

    # 直接给成对的（金标, 预测）
    .venv/bin/python scripts/score_gold.py \\
        --pair references/gold/p002_col3_Q19.md outputs/markdown/StudentPaperScanning_p002_lines3.md

    # 目录模式：金标名 <stem>_<tag>.md，预测名 <prefix>_<stem>_<tag>.md
    .venv/bin/python scripts/score_gold.py --gold references/gold --pred outputs/markdown \\
        --pattern "StudentPaperScanning_{stem}.md"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- 归一化
# 分两层，顺序不能换：
#   1) 记法层：同一个意思的不同写法先归一到同一形式（\times / \cdot / ×、\dfrac / \frac、
#      30^{\circ} / 30°）。**必须在删花括号之前做**，否则 `^{\circ}` 会被拆成 `^circ`，
#      跟 `°` 再也对不上。
#   2) 结构层：Markdown、公式定界符、空白、标点、标注 → 删掉。
#
# 只做第 2 层时，模型写 `\times` 而人写 `\cdot`、模型写 `30^{\circ}` 而人写 `30°`，
# 都会被算成「认错」。实测这一层能虚高 4~10 个点，且专门虚高在模型身上（模型爱写
# `\times`、`^{\circ}`，人抄金标爱写 `·`、`°`），会把「记法不同」误读成「模型更差」。
_EQUIV_PATTERNS = [
    # 角度：30^{\circ} / 30^\circ / 30^{\circ} / 30° 都是「30 度」
    (re.compile(r"\^\s*\{?\s*\\circ\s*\}?"), "°"),
    (re.compile(r"\\circ\b"), "°"),
    # 分式：\dfrac / \tfrac / \frac 是同一个排版命令
    (re.compile(r"\\[dt]?frac\b"), r"\\frac"),
    # 向量箭头：\overrightarrow{AB} / \vec{AB} / \vec a
    (re.compile(r"\\overrightarrow\b|\\vec\b"), "→"),
    # 上划线 / 均值：\overline{x} / \bar{x}
    (re.compile(r"\\overline\b|\\bar\b"), "‾"),
    # Markdown 粗体记号先摘掉，否则 `**x**` 会留下两个 `*` 冒充乘号
    (re.compile(r"\*\*"), ""),
    # 乘号：\times / \cdot / × / · / * 全统一
    (re.compile(r"\\times\b|\\cdot\b|[×·∗*]"), "·"),
    # 根号：\sqrt{3} / √3
    (re.compile(r"\\sqrt\b"), "√"),
    # 集合与关系符号的 LaTeX / Unicode 两种写法
    (re.compile(r"\\subseteq\b"), "⊆"),
    (re.compile(r"\\subset\b"), "⊂"),
    (re.compile(r"\\notin\b"), "∉"),
    (re.compile(r"\\in\b"), "∈"),
    (re.compile(r"\\cup\b"), "∪"),
    (re.compile(r"\\cap\b"), "∩"),
    (re.compile(r"\\varnothing\b|\\emptyset\b|\\O\b"), "∅"),
    (re.compile(r"\\cdots\b|\\ldots\b|\\dots\b"), "…"),
    (re.compile(r"\\mathbb\s*\{R\}"), "R"),
    (re.compile(r"\\mathbb\s*\{N\}"), "N"),
    # 正体 / 文本包裹：\mathrm{d} / \text{cm} / \operatorname{...} → 保留内容
    (re.compile(r"\\(?:mathrm|operatorname|text|textrm|rm)\s*\{([^{}]*)\}"), r"\1"),
    # 换行（cases 里的 \\）与间距命令：纯排版，不是字符
    (re.compile(r"\\\\(\[[^\]]*\])?"), ""),
    (re.compile(r"\\[,;:!]|\\quad\b|\\qquad\b|\\hspace\*?\s*\{[^{}]*\}"), ""),
]

# 结构层：清掉 Markdown 结构、公式定界符、空白、标注
_DROP_PATTERNS = [
    # 对齐环境只控制排版，不应被计为公式内容；其它环境（如 cases）保留。
    (re.compile(r"\\(?:begin|end)\s*\{aligned\*?\}"), ""),
    (re.compile(r"(?<!\\)&"), ""),
    (re.compile(r"^#{1,6}\s*第\s*\d+\s*页\s*$", re.M), ""),
    (re.compile(r"\$\$?"), ""),
    (re.compile(r"\\(left|right)\b"), ""),
    (re.compile(r"[\[\](){}]"), ""),
    (re.compile(r"\s+"), ""),
    # NFKC 之后全角逗号/分号/冒号已经变成半角，所以两组都要列
    (re.compile(r"[,，;；:：、。｡]"), ""),
    (re.compile(r"[！？!?]"), ""),
    (re.compile(r"%"), ""),
    (re.compile(r"\[空白\]"), ""),
    (re.compile(r"~~|`"), ""),
    (re.compile(r"[_>]"), ""),
]

# 同一个符号的两种写法：模型爱写 \therefore，人抄金标时直接敲 ∴。
# 不做这层归并，CER 会把「记法不同」算成「认错」，实测虚高 9~20 个点。
_SYMBOL_MAP = {
    r"\therefore": "∴",
    r"\because": "∵",
    r"\Rightarrow": "⇒",
    r"\Leftrightarrow": "⇔",
    r"\leftarrow": "←",
    r"\rightarrow": "→",
    r"\to": "→",
    r"\infty": "∞",
    r"\angle": "∠",
    r"\perp": "⊥",
    r"\parallel": "∥",
    r"\triangle": "△",
    r"\le": "≤",
    r"\leq": "≤",
    r"\ge": "≥",
    r"\geq": "≥",
    r"\neq": "≠",
    r"\pm": "±",
    r"\cdot": "·",
    r"\times": "×",
    r"\div": "÷",
    r"\pi": "π",
    r"\alpha": "α",
    r"\beta": "β",
    r"\theta": "θ",
    r"\ln": "ln",
    r"\log": "log",
    r"\sin": "sin",
    r"\cos": "cos",
    r"\tan": "tan",
}
# 长的先换，避免 \top 被 \to 抢先切掉
_SYMBOL_PAIRS = sorted(_SYMBOL_MAP.items(), key=lambda kv: -len(kv[0]))
# 这几组在数学书写里本来就混用，归一到同一个字符
_CANON = {"⇒": "→", "⇔": "↔", "∵": "∴", "≤": "⩽", "≥": "⩾"}


def normalize(text: str, equiv: bool = True) -> str:
    """把一段转录文本压成「只含实际字符」的串，用于字符级比较。

    除 Markdown 结构外，还会做两层归并：

    * **记法层**（``equiv=True``，默认）：``\\therefore`` 与 ``∴``、``\\times`` 与 ``·``、
      ``30^{\\circ}`` 与 ``30°``、``\\dfrac`` 与 ``\\frac`` …… 这些是同一个东西的两种写法，
      归并后不至于被算成「认错」。
    * **结构层**：删掉 ``,``/``;``/``:`` 等标点、括号、空白。

    ``equiv=False`` 保留旧口径，用于回答「按死板口径差多少」——两个数一起看才诚实。
    """
    out = unicodedata.normalize("NFKC", text)
    if equiv:
        for pattern, repl in _EQUIV_PATTERNS:
            out = pattern.sub(repl, out)
    for pattern, repl in _DROP_PATTERNS:
        out = pattern.sub(repl, out)
    for latex, char in _SYMBOL_PAIRS:
        out = out.replace(latex, char)
    for src, dst in _CANON.items():
        out = out.replace(src, dst)
    return out


def edit_distance(a: str, b: str) -> int:
    """Levenshtein 距离（滚动数组，够快且不引依赖）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def split_lines(text: str) -> list[str]:
    """按行切分并丢掉空行 / 只有 Markdown 记号的空壳行。"""
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("##"):
            continue
        if normalize(line) == "":
            continue
        lines.append(line)
    return lines


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def glue_lines(text: str) -> int:
    """统计「一行里塞了两个以上等号」的行数（跨行算式被缝合的典型症状）。"""
    count = 0
    for line in text.splitlines():
        if line.count("=") >= 2:
            count += 1
    return count


def score_pair(gold_text: str, pred_text: str, hit_ratio: float = 0.75, equiv: bool = True) -> dict:
    gold_lines = split_lines(gold_text)
    pred_lines = split_lines(pred_text)

    used: set[int] = set()
    hit, miss = 0, []
    for gline in gold_lines:
        best_i, best_r = -1, 0.0
        for i, pline in enumerate(pred_lines):
            if i in used:
                continue
            r = _ratio(gline, pline)
            if r > best_r:
                best_i, best_r = i, r
        if best_i >= 0 and best_r >= hit_ratio:
            used.add(best_i)
            hit += 1
        else:
            miss.append({"gold": gline, "best_ratio": round(best_r, 3)})

    extra = [
        {"pred": pline, "best_ratio": round(max((_ratio(g, pline) for g in gold_lines), default=0.0), 3)}
        for i, pline in enumerate(pred_lines)
        if i not in used
    ]
    extra_spurious = [e for e in extra if e["best_ratio"] < 0.6]

    ng, npd = normalize(gold_text, equiv), normalize(pred_text, equiv)
    dist = edit_distance(ng, npd)

    return {
        "gold_lines": len(gold_lines),
        "pred_lines": len(pred_lines),
        "line_hit": hit,
        "line_hit_rate": round(hit / max(1, len(gold_lines)), 3),
        "cer": round(dist / max(1, len(ng)), 3),
        "cer_strict": round(
            edit_distance(normalize(gold_text, False), normalize(pred_text, False))
            / max(1, len(normalize(gold_text, False))),
            3,
        ),
        "char_errors": dist,
        "missing_lines": miss,
        "extra_lines": extra_spurious,
        "len_ratio": round(len(npd) / max(1, len(ng)), 2),
        "glue_lines_pred": glue_lines(pred_text),
        "glue_net": max(0, glue_lines(pred_text) - glue_lines(gold_text)),
        "glue_lines_gold": glue_lines(gold_text),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="金标比对：CER / 行命中率 / 粘连行")
    ap.add_argument("--pair", nargs=2, action="append", metavar=("GOLD", "PRED"), default=[])
    ap.add_argument("--gold", type=Path, default=None, help="金标目录")
    ap.add_argument("--pred", type=Path, default=None, help="预测目录")
    ap.add_argument(
        "--pattern", default="{stem}.md",
        help="预测文件名模板，{stem} 替换为金标文件名去掉前缀后的部分",
    )
    ap.add_argument("--hit-ratio", type=float, default=0.75)
    ap.add_argument(
        "--no-equiv", action="store_true",
        help="关掉等价记法归并（\\times vs ·、30^{\\circ} vs 30° 等都算错），用来看死板口径",
    )
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    pairs: list[tuple[Path, Path]] = [(Path(g), Path(p)) for g, p in args.pair]
    if args.gold and args.pred:
        for gold_file in sorted(args.gold.glob("*.md")):
            stem = gold_file.stem.split("_", 2)[-1]  # p002_col3_Q19 → col3_Q19
            cand = args.pred / args.pattern.format(stem=stem)
            if cand.is_file():
                pairs.append((gold_file, cand))
    if not pairs:
        print("[错误] 没有可比较的文件对，请用 --pair 或 --gold/--pred 指定")
        return 2

    results = []
    print(f"{'预测文件':<52}{'CER':>7}{'长度比':>7}{'行命中':>9}{'粘连':>6}{'编造行':>7}")
    print("-" * 92)
    for gold_file, pred_file in pairs:
        if not gold_file.is_file() or not pred_file.is_file():
            print(f"[跳过] 文件不存在: {gold_file} / {pred_file}")
            continue
        res = score_pair(
            gold_file.read_text(encoding="utf-8"),
            pred_file.read_text(encoding="utf-8"),
            hit_ratio=args.hit_ratio,
            equiv=not args.no_equiv,
        )
        res["gold"] = str(gold_file)
        res["pred"] = str(pred_file)
        results.append(res)
        name = pred_file.name
        print(
            f"{name:<52}{res['cer']:>7.3f}{res['len_ratio']:>7.2f}"
            f"{res['line_hit']:>4}/{res['gold_lines']:<4}"
            f"{max(0, res['glue_lines_pred'] - res['glue_lines_gold']):>6}"
            f"{len(res['extra_lines']):>7}"
        )

    if results:
        avg_cer = sum(r["cer"] for r in results) / len(results)
        avg_strict = sum(r["cer_strict"] for r in results) / len(results)
        avg_hit = sum(r["line_hit_rate"] for r in results) / len(results)
        print("-" * 92)
        print(f"平均 CER {avg_cer:.3f}（等价记法已归并） | 死板口径 {avg_strict:.3f} | 平均行命中率 {avg_hit:.1%}")

        worst = max(results, key=lambda r: r["cer"])
        print(f"\n误差最大的文件: {Path(worst['pred']).name} (CER {worst['cer']:.3f})")
        for item in worst["missing_lines"][:6]:
            print(f"  漏/错 [{item['best_ratio']:.2f}] {item['gold'][:70]}")
        for item in worst["extra_lines"][:6]:
            print(f"  多余   {item['pred'][:70]}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n明细已写入 {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
