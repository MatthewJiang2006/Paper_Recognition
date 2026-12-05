"""模块冻结指纹模板。

这个文件是**模板**，不是可执行的校验器——`scripts/freeze_module.py` 会把它复制成
`<模块>/tools/verify_freeze.py` 并替换下面的占位符。所以这里有三个特殊标记，
不要当成 bug：

* ``__MODULE_NAME__`` —— 模块名，替换后出现在文档与 tag 里
* ``__TAG__`` —— 冻结时打的 tag 名
* ``__VERSION_SOURCE__`` —— 版本号的来源表达式

为什么做成自包含
----------------
最初这份模板挂在 ``crop`` 模块下，别的模块去复制它。后来 crop 整个删掉了，
所有模块的冻结流程跟着失效。**模板不能依赖任何一个具体模块存在**，
否则删一个模块会连带弄坏别的模块的冻结。

原理
----
``freeze.lock.json`` 记录冻结那一刻每个文件的 SHA-256。本脚本重算一遍并比对，
任何改动（改一行、加一个文件、删一个文件）都会被发现。

用途
----
Git 本身**不能**阻止别人改文件（分支是可变指针，tag 也能被 ``--force`` 覆盖）。
所以冻结靠两件事叠加：

1. **服务器端**（才叫"防"）：GitHub 的 tag ruleset，需要你在网页上点
2. **指纹**（本脚本，叫"查"）：哪怕有人强推了 tag，跑一次就知道内容变没变

防不住，但一定查得出。

用法
----
::

    python3 <模块>/tools/verify_freeze.py          # 校验
    python3 <模块>/tools/verify_freeze.py --update # 重新生成指纹

``--update`` 是**重新冻结**动作：只有当你明确决定升级版本时才用。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
LOCK = MODULE_DIR / "freeze.lock.json"
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

MODULE = "__MODULE_NAME__"
TAG = "__TAG__"

SKIP_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache"}
SKIP_NAMES = {"freeze.lock.json"}


def _version() -> str:
    """模块自身版本。

    取模块 ``__init__.py`` 里的 ``__version__`` 或 ``<X>_VERSION`` 常量，
    都没有就记 ``"n/a"``。
    """
    init = MODULE_DIR / "__init__.py"
    if not init.is_file():
        return "n/a"
    src = init.read_text(encoding="utf-8")
    for pat in (
        r'^__version__\s*=\s*["\']([^"\']+)["\']',
        r'^[A-Z_]*VERSION\s*=\s*["\']([^"\']+)["\']',
    ):
        m = re.search(pat, src, re.M)
        if m:
            return m.group(1)
    return "n/a"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan() -> dict[str, str]:
    """模块目录下所有纳入冻结的文件 → sha256。路径相对模块目录，用 / 分隔。"""
    out: dict[str, str] = {}
    for p in sorted(MODULE_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(MODULE_DIR).parts
        if any(d in SKIP_DIRS for d in rel_parts):
            continue
        if p.name in SKIP_NAMES or p.suffix == ".pyc":
            continue
        out["/".join(rel_parts)] = sha256_of(p)
    return out


def cmd_update() -> int:
    files = scan()
    lock = {
        "_readme": (
            f"{MODULE} 模块的冻结指纹。改动任何文件后本文件会失配，"
            "用 tools/verify_freeze.py 校验。重新生成用 --update。"
        ),
        "module": MODULE,
        "version": _version(),
        "tag": TAG,
        "file_count": len(files),
        "files": files,
    }
    LOCK.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    print(f"已生成 {LOCK.relative_to(ROOT)}：{len(files)} 个文件，版本 {_version()}")
    return 0


def cmd_check() -> int:
    if not LOCK.is_file():
        print(f"缺少 {LOCK.relative_to(ROOT)}，先跑 --update")
        return 2

    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    want: dict[str, str] = lock["files"]
    got = scan()

    missing = sorted(set(want) - set(got))
    added = sorted(set(got) - set(want))
    changed = sorted(k for k in want.keys() & got.keys() if want[k] != got[k])

    if not (missing or added or changed):
        print(f"✓ 冻结完好：{len(got)} 个文件与 {lock.get('tag', '?')} 一致"
              f"（版本 {lock.get('version')}）")
        return 0

    print("✗ 模块已被改动，与冻结指纹不符：\n")
    for k in changed:
        print(f"  [改] {k}")
    for k in added:
        print(f"  [增] {k}")
    for k in missing:
        print(f"  [删] {k}")
    print(f"\n共 {len(changed)} 改 / {len(added)} 增 / {len(missing)} 删"
          f"（冻结时 {len(want)} 个文件，现在 {len(got)} 个）")
    print("\n若这是有意的升级：递增版本号、跑回归、再 verify_freeze.py --update")
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=f"校验 {MODULE} 模块冻结指纹")
    ap.add_argument("--update", action="store_true", help="重新生成指纹（等于重新冻结）")
    args = ap.parse_args(argv)
    return cmd_update() if args.update else cmd_check()


if __name__ == "__main__":
    raise SystemExit(main())
