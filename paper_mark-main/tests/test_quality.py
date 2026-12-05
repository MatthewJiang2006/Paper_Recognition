"""复读循环检测的单元测试。"""

from __future__ import annotations

from paper_mark.transcription.quality import analyze_repetition, quality_score


def test_clean_transcription_not_flagged() -> None:
    text = "\n".join(
        [
            "(1) 当 $x=1$ 时 $f(1)=\\frac{4}{5}$",
            "$f'(x)=\\frac{4+x^2-2x(3+x)}{(4+x)^2}$",
            "解得 $q=-2$",
            "$\\therefore y-\\frac{4}{5}=-\\frac{2}{25}(x-1)$",
            "当 $f(x)>0$ 时 $x\\in(-\\infty,-4)\\cup(4,+\\infty)$",
        ]
    )
    report = analyze_repetition(text)
    assert report.loop_detected is False
    assert report.max_block_repeat == 1


def test_repeated_paragraph_detected() -> None:
    block = [
        "当 $ a > 0 $ 时 $ f(x) $ 有唯一解，且 $ f(x) $ 在 $ (-\\infty, \\ln\\frac{a}{3}) $ 上单调递减",
        "当 $ a = 0 $ 时 $ f(x) $ 无解，且 $ f(x) $ 恒小于 0，$ f(x) $ 在 $ \\mathbb{R} $ 上单调递增",
    ]
    text = "\n".join(["(1) $f(x)=3e^x-a$", *block, *block, *block])
    report = analyze_repetition(text)
    assert report.loop_detected is True
    assert report.max_block_repeat >= 3
    assert "当 $ a > 0 $" in report.repeated_block_preview


def test_short_repeat_not_flagged() -> None:
    # 正常的短重复（题号、符号）不应被判成循环
    text = "\n".join(["解："] * 6 + ["$\\therefore x=1$", "$\\therefore x=4$"])
    report = analyze_repetition(text)
    assert report.loop_detected is False


def test_duplicate_line_ratio_flags_loop() -> None:
    lines = ["同一行内容重复出现"] * 10 + ["另一行"]
    report = analyze_repetition("\n".join(lines))
    assert report.loop_detected is True
    assert report.duplicate_line_ratio > 0.5


def test_quality_score_prefers_non_loop() -> None:
    good = analyze_repetition("\n".join(["a" * 60, "b" * 60]))
    bad = analyze_repetition("\n".join(["a" * 60] * 4))
    assert quality_score("a" * 120, good, truncated=False) > quality_score(
        "a" * 240, bad, truncated=True
    )


def test_prompt_echo_detected_when_band_is_blank() -> None:
    """空白片段会把系统提示词的示例算式抄一遍，必须能识别出来。"""
    from paper_mark.transcription.quality import looks_like_prompt_echo

    text = "$$\n2+3=6\n$$\n\n$$\n4\\times5=20\n$$\n"
    assert looks_like_prompt_echo(text) is True


def test_single_echo_marker_is_not_enough() -> None:
    """正文里本来就抄了一道 2+3=6，不能因此整段丢弃。"""
    from paper_mark.transcription.quality import looks_like_prompt_echo

    assert looks_like_prompt_echo("当 $x=1$ 时 $2+3=6$ 成立") is False
