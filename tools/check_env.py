"""新机自检：检查目录结构、运行时依赖、凭据字段与固定版本号。

不联网，不打印任何密钥值，只输出字段名与结果。
用法： ./pm tools/check_env.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "paper_mark-main"
EXPECTED_VERSION = "1796482307864"
REQUIRED_ENV = (
    "HUAWEICLOUD_SDK_AK",
    "HUAWEICLOUD_SDK_SK",
    "PAPERMARK_OBS_BUCKET",
    "PAPERMARK_OBS_ENDPOINT",
)
DIRECTORY_LAYOUT = (
    ("主项目", REPO / "scripts" / "agentarts_grading" / "agentarts_client.py"),
    ("批处理", REPO / "scripts" / "run_q15_q19_agentarts_trial.py"),
    ("评分规则", REPO / "scripts" / "agentarts_grading" / "evidence-rules.json"),
    ("旧版裁图", ROOT / "legacy" / "paper_mark-main" / "src" / "paper_mark" / "crop" / "__init__.py"),
    ("旧版模板", ROOT / "legacy" / "paper_mark-main" / "configs" / "question_map.json"),
    ("答卷数据", ROOT / "data" / "Mask_Data" / "Math" / "Math_masked"),
    ("试评缓存", ROOT / "data" / "cache"),
)


def main():
    problems = []

    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        problems.append(f"Python 版本为 {sys.version.split()[0]}，需要 3.11 或 3.12")

    for module in ("requests", "PIL", "obs", "numpy", "cv2", "sympy"):
        try:
            __import__(module)
        except ImportError:
            problems.append(f"缺少依赖：{module}（运行时可能不完整）")

    missing = [name for name in REQUIRED_ENV if not os.environ.get(name, "").strip()]
    if missing:
        problems.append("缺少环境变量：" + "、".join(missing) + "（检查 .env）")

    for label, path in DIRECTORY_LAYOUT:
        if not path.exists():
            problems.append(f"目录缺失：{label} -> {path.relative_to(ROOT)}")

    if (REPO / "scripts" / "agentarts_grading" / "agentarts_client.py").is_file():
        sys.path.insert(0, str(REPO / "scripts"))
        try:
            from agentarts_grading import agentarts_client
        except Exception as error:  # noqa: BLE001 - 自检要给出可读原因
            problems.append(f"客户端导入失败：{type(error).__name__}: {error}")
        else:
            if agentarts_client.VERSION != EXPECTED_VERSION:
                problems.append(
                    f"客户端版本为 {agentarts_client.VERSION}，冻结值为 {EXPECTED_VERSION}")
            print(f"工作流版本：{agentarts_client.VERSION}")

    masked = ROOT / "data" / "Mask_Data" / "Math" / "Math_masked"
    if masked.is_dir():
        papers = sum(1 for item in masked.iterdir() if item.is_dir())
        print(f"答卷数据：{papers} 份")

    if problems:
        print("自检未通过：")
        for item in problems:
            print(" -", item)
        return 1
    print("自检通过：结构、依赖、凭据字段、固定版本均符合冻结配置。")
    print("下一步：")
    print("  离线预检  ./pm paper_mark-main/scripts/run_q15_q19_agentarts_trial.py data/cache/<批次> --prepare-only")
    print("  正式试评  ./pm paper_mark-main/scripts/run_q15_q19_agentarts_trial.py data/cache/<批次> --allow-agentarts-upload")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
