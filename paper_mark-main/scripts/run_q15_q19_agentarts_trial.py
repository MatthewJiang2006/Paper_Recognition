"""Run the shared AgentArts workflow once for each authorized anonymous question crop."""

import argparse
import json
import re
from pathlib import Path
from time import monotonic
from uuid import uuid4

from agentarts_grading.agentarts_client import _Failure, _validated_image, grade_question

QUESTIONS = tuple(range(15, 20))
MATERIAL_FIELDS = {"question_text", "reference_solution", "rubric"}
EXTENSIONS = (".png", ".jpg", ".jpeg")
MAX_ATTEMPTS = 5
# 凭据、输入和上传失败重试也不会改变结果，直接保留首个错误。
NON_RETRYABLE_STAGES = frozenset({"client_config", "input", "image_upload"})


def grade_with_retries(image, *, number, anonymous_id, config):
    """Retry the same fixed version and crop until success, at most MAX_ATTEMPTS times."""
    failures = []
    result = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        result = grade_question(
            image, request_id=uuid4().hex, anonymous_id=anonymous_id,
            question_no=number, **config,
        )
        if result["status"] == "ok":
            return result, attempt, failures
        failures.append({
            "attempt": attempt,
            "error_stage": result.get("error_stage"),
            "error_code": result.get("error_code"),
            "request_id": result.get("request_id"),
        })
        if result.get("error_stage") in NON_RETRYABLE_STAGES:
            break
    return result, attempt, failures


def check_whole_paper(root):
    choice = json.loads((root / "choice.json").read_text(encoding="utf-8"))
    scores, flags = choice["scores"], choice["flags"]
    if set(scores) != {str(number) for number in range(1, 12)}:
        raise ValueError("选择题记录不完整")
    for key, score in scores.items():
        allowed = (0, 5) if int(key) <= 8 else (0, 2, 4, 6)
        if type(score) is not int or score not in allowed:
            raise ValueError("选择题分值无效")
    if not isinstance(flags, list):
        raise ValueError("选择题复核标记无效")
    for number in range(12, 15):
        path = root / "fill" / f"q{number}.png"
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError(f"第 {number} 题填空裁图缺失或无效")
        _validated_image(path)
    return len(flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--allow-agentarts-upload", action="store_true")
    parser.add_argument("--prepare-only", action="store_true",
                        help="offline preflight of choice.json, fill/ and cloud/ for one paper")
    args = parser.parse_args()
    if args.prepare_only and args.allow_agentarts_upload:
        parser.error("离线整卷预检不能与上传开关同时使用")
    if not args.prepare_only and not args.allow_agentarts_upload:
        parser.error("本批单题匿名裁图必须明确获得外传授权")

    root = args.batch.resolve()
    batch = root / "cloud" if args.prepare_only else root
    try:
        manifest = json.loads((batch / "questions.json").read_text(encoding="utf-8"))
        anonymous_id = manifest["anonymous_id"]
        materials = manifest["questions"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", anonymous_id):
            raise ValueError("invalid anonymous ID")
        if set(materials) != {str(number) for number in QUESTIONS}:
            raise ValueError("expected Q15–Q19 materials")
        crops = batch / "crops"
        if crops.is_symlink():
            raise ValueError("linked crop directory")
        inputs = {}
        for number in QUESTIONS:
            config = materials[str(number)]
            if set(config) != MATERIAL_FIELDS or any(
                not isinstance(value, str) or not value.strip() for value in config.values()
            ):
                raise ValueError("invalid scoring materials")
            matches = [
                crops / f"q{number}{extension}" for extension in EXTENSIONS
                if (crops / f"q{number}{extension}").exists()
                or (crops / f"q{number}{extension}").is_symlink()
            ]
            if len(matches) != 1 or matches[0].is_symlink() or not matches[0].is_file():
                raise ValueError("expected one standalone crop per question")
            inputs[number] = matches[0], config
        file_ids = {(stat.st_dev, stat.st_ino)
                    for path, _ in inputs.values() for stat in (path.stat(),)}
        if len(file_ids) != len(QUESTIONS):
            raise ValueError("question crops must be distinct files")
        if args.prepare_only:
            flags = check_whole_paper(root)
            for path, _ in inputs.values():
                _validated_image(path)
            print(f"整卷离线预检通过：11 道选择题记录（{flags} 项待复核）、3 张填空裁图、5 张主观题裁图与评分资料")
            return 0
        output = batch / "graded_agentarts_q15_q19_trial"
        output.mkdir(mode=0o700)
    except _Failure as error:
        parser.error(f"整卷裁图检查失败（{error.code}）")
    except (OSError, ValueError, KeyError, TypeError):
        parser.error("批次须包含匿名编号、五题评分资料和五张独立裁图，且试评结果目录须为空缺")

    incomplete = 0
    for number, (image, config) in inputs.items():
        started = monotonic()
        result, attempts, failures = grade_with_retries(
            image, number=number, anonymous_id=anonymous_id, config=config,
        )
        if result["status"] != "ok":
            incomplete += 1
            result = {**result, "status": "incomplete", "question_no": number,
                      "attempts": attempts, "failed_attempts": failures,
                      "elapsed_seconds": round(monotonic() - started, 1)}
        destination = output / f"q{number}.json"
        temporary = destination.with_suffix(".tmp")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(destination)
        print(f"Q{number} {result['status']} 第 {attempts} 次"
              + (f"（前 {len(failures)} 次失败："
                 + "、".join(item["error_code"] or "?" for item in failures) + "）"
                 if failures else ""), flush=True)
    print(f"智果试评完成 {len(QUESTIONS) - incomplete}/{len(QUESTIONS)}；输出 {output}")
    return int(bool(incomplete))


if __name__ == "__main__":
    raise SystemExit(main())
