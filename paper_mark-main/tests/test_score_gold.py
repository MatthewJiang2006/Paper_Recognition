"""度量口径测试：等价记法必须归并，真错误必须留下。

这组测试守的是一条线：**「记法不同」不算错，「认错字」必须算错**。
度量一旦悄悄放宽到把 `7.65` 与 `71.5` 也判等，后面所有「改好了」的结论都会失效。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from score_gold import normalize, score_pair  # noqa: E402


def test_times_cdot_and_symbol_are_equivalent():
    assert normalize(r"$3\times 4$") == normalize("$3·4$")
    assert normalize(r"$3\cdot 4$") == normalize("$3×4$")


def test_degree_notations_are_equivalent():
    assert normalize(r"$30^{\circ}$") == normalize("$30°$")
    assert normalize(r"$30^\circ$") == normalize("$30^{\circ}$")


def test_frac_variants_are_equivalent():
    assert normalize(r"$\dfrac{a}{b}$") == normalize(r"$\frac{a}{b}$")
    assert normalize(r"$\tfrac{1}{2}$") == normalize(r"$\frac{1}{2}$")


def test_sqrt_and_vec_variants_are_equivalent():
    assert normalize(r"$\sqrt{3}$") == normalize("$√3$")
    assert normalize(r"$\overrightarrow{AB}$") == normalize(r"$\vec{AB}$")


def test_real_digit_errors_are_not_masked():
    # 这一条是底线：把 7.65 读成 71.5 必须算错
    assert normalize("$7.65$") != normalize("$71.5$")
    assert normalize("$x^2$") != normalize("$x^3$")
    assert normalize(r"$a=b$") != normalize(r"$a=c$")


def test_strict_mode_keeps_notation_differences():
    assert normalize(r"\times", equiv=False) != normalize("·", equiv=False)
    assert normalize(r"\times") == normalize("·")


def test_punctuation_and_markdown_are_ignored():
    assert normalize(r"$a, b$") == normalize(r"$a b$")
    assert normalize("**∴** $x=1$") == normalize("∴ $x=1$")


def test_score_pair_reports_both_metrics():
    gold = r"$\dfrac{a}{b} = 30^{\circ}$"
    pred = r"$\frac{a}{b} = 30°$"
    res = score_pair(gold, pred)
    assert res["cer"] == 0.0          # 只有记法差异
    assert res["cer_strict"] > 0.0    # 死板口径仍然扣分


def test_score_pair_penalises_wrong_digit():
    # 6 个字符里错 2 个（小数点位置错位 + 5 变 1 之后又补一位），CER 约 0.33
    res = score_pair("$x = 7.65$", "$x = 71.5$")
    assert res["cer"] > 0.3
    assert res["cer"] == res["cer_strict"]
