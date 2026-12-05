"""对照页生成的测试（不依赖 GPU / 真实模型）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from paper_mark.report.compare import build_index, build_report, build_reports


def _fake_scan(path: Path, w: int = 900, h: int = 600) -> Path:
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    for i in range(6):
        draw.line([(40, 60 + i * 70), (w - 40, 60 + i * 70)], fill="black", width=2)
    img.save(path, quality=90)
    return path


def _record(image_path: Path, stem: str = "demo") -> dict:
    return {
        "image_path": str(image_path),
        "image_name": image_path.name,
        "output_stem": stem,
        "model": "test-model",
        "transcription": "## 第 1 页\n\n当 $x=1$ 时 $f(x)=\\frac{3+x}{4+x^2}$\n",
        "inference_time_seconds": 12.3,
        "peak_gpu_memory_mb": 9000.0,
        "status": "success",
        "generation_config": {"split_pages": True, "page_count": 2, "band_split": True},
        "prompt_tokens": 1000,
        "output_tokens": 200,
        "device": "cuda",
        "dtype": "bfloat16",
        "image_processing": {
            "original_size": [900, 600],
            "processed_size": [900, 600],
            "rotate_clockwise": 0,
        },
        "created_at": "2026-11-17T12:00:00+08:00",
        "finish_reason": "eos",
        "truncated": False,
        "loop_detected": False,
        "pages": [
            {"page": 1, "box": [0, 0, 300, 600], "size": [300, 600], "band_count": 2,
             "transcription": "第一页 $a=1$", "output_tokens": 80, "readable": True},
            {"page": 2, "box": [300, 0, 600, 600], "size": [300, 600], "band_count": 2,
             "transcription": "第二页 $b=2$", "output_tokens": 90, "readable": False},
            {"page": 3, "box": [600, 0, 900, 600], "size": [300, 600], "band_count": 2,
             "transcription": "第三页 $c=3$", "output_tokens": 30, "readable": True},
        ],
    }


def test_build_report_creates_html_and_preview(tmp_path: Path):
    img = _fake_scan(tmp_path / "scan.jpg")
    out = tmp_path / "compare"
    html_path = build_report(_record(img), out_dir=out)

    assert html_path.name == "demo.html"
    text = html_path.read_text(encoding="utf-8")
    # 左侧原图 + 页码框
    assert 'class="imgbox"' in text
    assert text.count('class="pgbox"') == 3
    assert 'style="left:33.333%' in text  # 第 2 页框按百分比定位
    # 右侧标准输出
    assert "标准输出" in text
    assert 'id="page-2"' in text
    assert "第二页" in text
    # 每页都有渲染/源码切换
    assert text.count('class="tabs"') == 3
    # 预览与缩略图落盘，且不动原图
    assert (out / "preview" / "demo.jpg").is_file()
    assert (out / "preview" / "demo_thumb.jpg").is_file()
    assert img.is_file()


def test_low_resolution_warning(tmp_path: Path):
    img = _fake_scan(tmp_path / "scan.jpg")
    html_path = build_report(_record(img), out_dir=tmp_path / "c")
    text = html_path.read_text(encoding="utf-8")
    assert "低分辨率警告" in text
    assert "第 2 页" in text


def test_missing_source_image_still_renders(tmp_path: Path):
    record = _record(tmp_path / "nope.jpg")
    html_path = build_report(record, out_dir=tmp_path / "c")
    text = html_path.read_text(encoding="utf-8")
    assert "无法生成预览图" in text
    assert "标准输出" in text  # 右侧内容不受影响


def test_build_reports_and_index(tmp_path: Path):
    json_dir = tmp_path / "json"
    json_dir.mkdir()
    img = _fake_scan(tmp_path / "scan.jpg")
    record = _record(img)
    (json_dir / "demo.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    (json_dir / "broken.json").write_text("{not json", encoding="utf-8")

    batch = build_reports(json_dir, tmp_path / "compare")
    assert [p.name for p in batch.pages] == ["demo.html"]
    assert batch.failed and batch.failed[0][0] == "broken.json"
    assert batch.index is not None and batch.index.is_file()

    index = batch.index.read_text(encoding="utf-8")
    assert "demo.html" in index
    assert (tmp_path / "compare" / "assets" / "report" / "report.css").is_file()
    assert (tmp_path / "compare" / "_index.json").is_file()


def test_build_reports_skips_fresh_and_honours_force(tmp_path: Path):
    json_dir = tmp_path / "json"
    json_dir.mkdir()
    img = _fake_scan(tmp_path / "scan.jpg")
    record = _record(img)
    path = json_dir / "demo.json"
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")

    first = build_reports(json_dir, tmp_path / "c")
    assert len(first.pages) == 1
    again = build_reports(json_dir, tmp_path / "c")
    assert again.pages == []          # 未改动 → 不重渲染
    forced = build_reports(json_dir, tmp_path / "c", force=True)
    assert len(forced.pages) == 1


def test_index_only_build(tmp_path: Path):
    out = tmp_path / "c"
    out.mkdir()
    (out / "_index.json").write_text(
        json.dumps(
            {
                "a": {"stem": "a", "name": "a.jpg", "status": "success", "pages": 3,
                      "seconds": 60.0, "peak_mb": 9000.0, "tokens": 500,
                      "created_at": "2026-11-17T10:00:00"},
                "b": {"stem": "b", "name": "b.jpg", "status": "error", "pages": 1,
                      "seconds": 0.0, "peak_mb": 0.0, "tokens": 0,
                      "created_at": "2026-11-17T11:00:00"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    index = build_index(out).read_text(encoding="utf-8")
    assert "共 2 条结果" in index
    assert "成功 1 条" in index
    assert "失败" in index


@pytest.mark.parametrize("pages", [[], None])
def test_report_without_pages_falls_back_to_whole_text(tmp_path: Path, pages):
    img = _fake_scan(tmp_path / "scan.jpg")
    record = _record(img)
    record["pages"] = pages
    html_path = build_report(record, out_dir=tmp_path / "c")
    text = html_path.read_text(encoding="utf-8")
    assert "未分页" in text
    assert 'class="pgbox"' not in text
