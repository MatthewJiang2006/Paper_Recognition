"""Prepare one masked math answer sheet for offline review and AgentArts grading."""

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

import prepare_grading_batches as prep
from run_q15_q19_agentarts_trial import MATERIAL_FIELDS, QUESTIONS


def prepare_paper(legacy, mask_root, paper, config, materials, choice_key, student, out):
    if not prep.SAFE_ID.fullmatch(student):
        raise ValueError("源答卷编号无效")
    if out.is_symlink():
        raise ValueError("输出目录不能是链接")
    out = out.resolve()
    if not out.is_relative_to(prep.ROOT / ".cache") and not out.is_relative_to(prep.ROOT / "outputs"):
        raise ValueError("输出目录须位于项目的 .cache/ 或 outputs/ 内")
    if out.exists():
        raise ValueError("输出目录已存在")

    expected_questions = {str(number) for number in QUESTIONS}
    if set(prep.read_json(config)["questions"]) != expected_questions:
        raise ValueError("此工作流需要 Q15–Q19 的裁切与评分配置")
    if set(materials) != expected_questions or any(
        set(item) != MATERIAL_FIELDS
        or any(not isinstance(value, str) or not value.strip() for value in item.values())
        for item in materials.values()
    ):
        raise ValueError("需为五道主观题提供题干、参考解和评分细则")
    if len(choice_key) != 11 or any(
        not answer or set(answer) - set("ABCD") or len(answer) != len(set(answer))
        or (index < 8 and len(answer) != 1)
        for index, answer in enumerate(choice_key)
    ):
        raise ValueError("需要 Q1–Q11 的选择题答案键")

    source_root = (mask_root / "Math/Math_masked").resolve()
    source = (source_root / student).resolve()
    if source.parent != source_root:
        raise ValueError("源答卷目录无效")
    first_pages = list(source.glob("*第1页.jpg"))
    if len(first_pages) != 1 or first_pages[0].resolve().parent != source:
        raise ValueError("答卷第 1 页扫描缺失或不唯一")

    with TemporaryDirectory(prefix=".paper-", dir=out.parent) as staging:
        batch_dir = Path(staging) / "batch"
        batch = prep.prepare(legacy, mask_root, paper, config, [student], batch_dir)
        if batch["rejected"]:
            raise ValueError("主观题裁切不完整，请检查扫描")
        anonymous_id, = batch["students"]
        cloud = batch_dir / "cloud"
        (cloud / "crops").mkdir(parents=True)
        for number in QUESTIONS:
            folder = batch_dir / f"q{number}"
            crop = prep.read_json(folder / "cards.json")[anonymous_id]
            shutil.copyfile(folder / crop, cloud / "crops" / f"q{number}.png")
        prep.write_json(cloud / "questions.json", {
            "anonymous_id": anonymous_id, "questions": materials,
        })

        sys.path.insert(0, str(legacy / "src"))
        from paper_mark import choice

        load_template, crop_blocks, _ = prep.load_crop(legacy)
        template = load_template(legacy / "configs/question_map.json", "Math", "1")
        with Image.open(first_pages[0]) as scan:
            blocks = crop_blocks(np.asarray(scan.convert("L")), template)
        answers, flags = {}, []
        for block in ("1-8", "9-11"):
            layout = choice.load_layout(legacy / "configs/choice_layout.json", "Math", block)
            reading = choice.read_card(blocks[block], layout)
            answers.update(reading.answers)
            flags.extend(reading.need_review)
        if set(answers) != set(range(1, 12)):
            raise ValueError("选择题读卡结果不完整")

        scores = {}
        for number, key in enumerate(choice_key, 1):
            picked, correct = set(answers[number]), set(key)
            if picked == correct:
                scores[str(number)] = 5 if number <= 8 else 6
            else:
                scores[str(number)] = 2 * len(picked) if number > 8 and picked < correct else 0
        prep.write_json(batch_dir / "choice.json", {
            "answers": answers, "scores": scores, "flags": flags,
        })
        fill = batch_dir / "fill"
        fill.mkdir()
        for number in range(12, 15):
            Image.fromarray(blocks[str(number)]).save(fill / f"q{number}.png")
        batch_dir.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, default=prep.LEGACY)
    parser.add_argument("--mask-root", type=Path, default=prep.MASK_ROOT)
    parser.add_argument("--paper", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--materials", type=Path, required=True, help="JSON with a questions object")
    parser.add_argument("--choice-key", nargs=11, required=True, metavar="ANSWER")
    parser.add_argument("--student", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare_paper(
            args.legacy, args.mask_root, args.paper, args.config,
            prep.read_json(args.materials)["questions"], args.choice_key,
            args.student, args.out.absolute(),
        )
    except (OSError, AttributeError, KeyError, TypeError):
        parser.error("无法读取准备配置、扫描或模板，或无法写入批次")
    except ValueError as error:
        parser.error(str(error))
    print("已离线准备 11 道选择题、3 张填空裁图、5 张匿名主观题裁图")


if __name__ == "__main__":
    main()
