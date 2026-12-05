"""冻结一个（或一组）模块，并维护模块版本对照表。

完整流程见 ``docs/module_workflow.md``。常用::

    # 冻结一个模块
    python3 scripts/freeze_module.py vlm --version 1.1

    # 一次冻结全部尚未冻结的模块（打同一个提交）
    python3 scripts/freeze_module.py --all --version 1.0

    # 看当前各模块的版本、指纹状态、有没有未冻结的改动
    python3 scripts/freeze_module.py --status

    # 只把 vlm 退回它上次冻结的版本，其他模块一个字节都不动
    python3 scripts/freeze_module.py --restore vlm

    # 只取出 vlm 这个模块的文件（不要整个仓库）
    python3 scripts/freeze_module.py --extract vlm -o /tmp/vlm-1.1

为什么需要 ``configs/modules.lock.json``
----------------------------------------
``git tag`` 永远指向**整棵树**，不可能只指一个目录。这是 git 的数据模型决定的，
不是脚本能绕过的。所以：

* ``vlm-v1.1`` 这个 tag 告诉你「那次提交里 vlm 是什么样」
* 但它也顺带把当时的 template / transcription 一起装进去了

如果你冻结了三个模块 A/B/C，之后只想改 A：
A 的指纹会失配、B 和 C 的指纹**仍然通过**（各模块指纹只覆盖自己目录，
实测如此），所以「改一个不影响其他两个的完整性校验」是成立的。

但「这一套 A/B/C 是配套的、测过的」这件事，没有任何 tag 能表达——
三个 tag 指向不同提交，谁也说不清现在该用哪个组合。
``modules.lock.json`` 就记这一件事：**当前认可的组合**。
改 A 只更新 A 那一行，B、C 的行原样保留。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "scripts" / "freeze_template.py"
LOCK = ROOT / "configs" / "modules.lock.json"

# 模块名 → 相对仓库根的目录。加新模块时在这里补一行。
MODULES: dict[str, str] = {
    "crop": "src/paper_mark/crop",
    "choice": "src/paper_mark/choice",
    "filling": "src/paper_mark/filling",
    "vlm": "src/paper_mark/vlm",
    "transcription": "src/paper_mark/transcription",
}

CST = timezone(timedelta(hours=8))


def sh(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(ROOT), text=True,
                          capture_output=True, check=check)


def fail(msg: str) -> int:
    print(f"\n✗ {msg}")
    return 1


def now() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def current_branch() -> str:
    return sh(["git", "rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()


def short_head() -> str:
    return sh(["git", "rev-parse", "--short", "HEAD"]).stdout.strip()


def git_dirty() -> str:
    return sh(["git", "status", "--porcelain"]).stdout.strip()


def tag_exists(tag: str) -> bool:
    return bool(sh(["git", "tag", "-l", tag]).stdout.strip())


# ---------------------------------------------------------------- lock 读写

def load_lock() -> dict:
    if not LOCK.is_file():
        return {"modules": {k: None for k in MODULES}}
    data = json.loads(LOCK.read_text(encoding="utf-8"))
    mods = data.setdefault("modules", {})
    for k in MODULES:
        mods.setdefault(k, None)
    return data


def save_lock(data: dict) -> None:
    data["updated"] = now()
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def update_lock_entry(name: str, version: str, tag: str,
                      commit: str, file_count: int) -> None:
    data = load_lock()
    data["modules"][name] = {
        "version": version,
        "tag": tag,
        "commit": commit,
        "file_count": file_count,
    }
    save_lock(data)


# ---------------------------------------------------------------- 指纹

def install_verifier(mod_dir: Path, module: str, tag_prefix: str) -> Path:
    """给还没有指纹工具的模块装一份。

    模板是 ``scripts/freeze_template.py``：**自包含**，不依赖任何模块存在。
    最初模板挂在 ``crop`` 下，crop 删掉后所有模块的冻结都失效了——模板不能
    依赖具体模块，这条踩过坑。
    """
    if not TEMPLATE.is_file():
        raise FileNotFoundError(f"模板不存在：{TEMPLATE.relative_to(ROOT)}")

    tools = mod_dir / "tools"
    tools.mkdir(exist_ok=True)
    target = tools / "verify_freeze.py"

    src = TEMPLATE.read_text(encoding="utf-8")
    src = src.replace("__MODULE_NAME__", module).replace("__TAG__", tag_prefix)
    target.write_text(src, encoding="utf-8")
    return target


def verify_module(name: str) -> tuple[bool | None, str]:
    """跑模块的指纹校验。返回 (是否通过, 一行摘要)。``None`` 表示没装指纹。"""
    verifier = ROOT / MODULES[name] / "tools" / "verify_freeze.py"
    if not verifier.is_file():
        return None, "未装指纹"
    r = sh([sys.executable, str(verifier)], check=False)
    out = (r.stdout or r.stderr).strip().splitlines()
    return r.returncode == 0, (out[0][:44] if out else "(无输出)")


def lock_file_count(name: str) -> int:
    p = ROOT / MODULES[name] / "freeze.lock.json"
    if not p.is_file():
        return 0
    try:
        return int(json.loads(p.read_text(encoding="utf-8")).get("file_count", 0))
    except (json.JSONDecodeError, ValueError):
        return 0


# ---------------------------------------------------------------- status

def cmd_status() -> int:
    data = load_lock()
    print(f"对照表  {LOCK.relative_to(ROOT)}")
    print(f"更新时间 {data.get('updated', '—')}\n")

    hdr = f"{'模块':<15}{'版本':<8}{'tag':<20}{'提交':<9}{'文件':>5}  指纹"
    print(hdr)
    print("-" * len(hdr))

    frozen = 0
    for name in MODULES:
        entry = data["modules"].get(name)
        if not entry:
            print(f"{name:<15}{'—':<8}{'未冻结':<20}{'':<9}{'':>5}  —")
            continue
        frozen += 1
        ok, note = verify_module(name)
        mark = "✓" if ok else ("—" if ok is None else "✗ 已改动")
        print(f"{name:<15}{entry['version']:<8}{entry['tag']:<20}"
              f"{entry['commit']:<9}{entry['file_count']:>5}  {mark}")

    print(f"\n已冻结 {frozen}/{len(MODULES)} 个模块")

    # 已冻结但当前内容已变的，单独点出来
    changed = [n for n in MODULES
               if data["modules"].get(n) and verify_module(n)[0] is False]
    if changed:
        print(f"\n有未冻结的改动：{', '.join(changed)}")
        print("  → 确认要保留就重新冻结："
              f"freeze_module.py {changed[0]} --version <新版本号>")
        print("  → 想丢掉就回到冻结版：  "
              f"freeze_module.py --restore {changed[0]}")
    return 0


# ---------------------------------------------------------------- restore

def cmd_restore(name: str, version: str | None) -> int:
    """只把某个模块的目录退回到它的冻结版本，其他模块不动。"""
    if name not in MODULES:
        return fail(f"未知模块 {name!r}。可选：{', '.join(MODULES)}")

    data = load_lock()
    entry = data["modules"].get(name)
    if version is None:
        if not entry:
            return fail(f"{name} 没有冻结记录，请用 --version 指定要退到哪个 tag。")
        version = entry["version"]
    tag = f"{name}-v{version}"

    if not tag_exists(tag):
        return fail(f"tag {tag} 不存在。现有 tag：\n    "
                    + "\n    ".join(sh(["git", "tag", "-l"]).stdout.split()))

    rel = MODULES[name]
    print(f"回退 {name} → {tag}")
    print(f"路径 {rel}/   （其他模块不动）\n")

    r = sh(["git", "checkout", tag, "--", rel + "/"], check=False)
    if r.returncode != 0:
        return fail(f"回退失败：{r.stderr.strip()}")

    ok, note = verify_module(name)
    print(f"指纹 {'✓ 通过' if ok else '✗ 仍不符'}：{note}")
    print("\n改动已在工作区（未提交）。确认无误后：")
    print(f'    git commit -m "revert({name}): 退回 {tag}"')
    return 0


# ---------------------------------------------------------------- extract

def cmd_extract(name: str, version: str | None, out: Path) -> int:
    """只取出某个模块在冻结版本时的文件，不碰整个仓库。

    用 ``git ls-tree`` + ``git show`` 逐文件读，而不是 ``git archive``——
    archive 走 tar，会去改文件 mtime，在容器/沙箱里常因权限失败。
    """
    if name not in MODULES:
        return fail(f"未知模块 {name!r}。可选：{', '.join(MODULES)}")

    data = load_lock()
    entry = data["modules"].get(name)
    if version is None:
        if not entry:
            return fail(f"{name} 没有冻结记录，请用 --version 指定。")
        version = entry["version"]
    tag = f"{name}-v{version}"
    if not tag_exists(tag):
        return fail(f"tag {tag} 不存在。")

    rel = MODULES[name]
    listing = sh(["git", "ls-tree", "-r", "--name-only", tag, rel + "/"]).stdout
    files = [ln for ln in listing.splitlines() if ln.strip()]
    if not files:
        return fail(f"{tag} 里找不到 {rel}/")

    out.mkdir(parents=True, exist_ok=True)
    for path in files:
        blob = subprocess.run(
            ["git", "show", f"{tag}:{path}"],
            cwd=str(ROOT), capture_output=True, check=False,
        )
        if blob.returncode != 0:
            return fail(f"读取 {path} 失败")
        dest = out / Path(path).relative_to(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob.stdout)

    print(f"已提取 {name} {tag} → {out}")
    print(f"  {len(files)} 个文件，来自 {rel}/")
    if entry:
        print(f"  对照表记录的版本：{entry['version']}（提交 {entry['commit']}）")
    print("\n注意：只含该模块目录。它依赖的模块要另外取，或直接用整个仓库的 tag。")
    return 0


# ---------------------------------------------------------------- freeze

def freeze_one(name: str, version: str, *, skip_tests: bool = False,
               dry_run: bool = False, allow_branch: bool = False) -> int:
    """冻结单个模块。返回 0 成功，1 失败，2 表示需要先提交指纹（可重试）。"""
    tag = f"{name}-v{version}"
    mod_dir = ROOT / MODULES[name]

    print(f"\n{'=' * 56}\n模块  {name}\n目录  {MODULES[name]}\ntag   {tag}\n")

    if tag_exists(tag):
        return fail(f"tag {tag} 已存在。冻结版本不可变，要发新版请换版本号。")

    if not skip_tests:
        print("跑全量测试 ...")
        r = sh([sys.executable, "-m", "pytest", "-q"], check=False)
        lines = (r.stdout or r.stderr).strip().splitlines()
        print(f"  {lines[-1] if lines else '(无输出)'}")
        if r.returncode != 0:
            return fail("测试未通过，不允许冻结。")

    verifier = mod_dir / "tools" / "verify_freeze.py"
    lock_file = mod_dir / "freeze.lock.json"

    if not verifier.is_file():
        print("\n模块还没有指纹工具，从模板生成 ...")
        target = install_verifier(mod_dir, name, tag)
        print(f"  已生成 {target.relative_to(ROOT)}")
        r = sh([sys.executable, str(target), "--update"], check=False)
        print("  " + (r.stdout or r.stderr).strip())
        print("\n✗ 指纹工具与 freeze.lock.json 刚生成，需要先提交：")
        print(f"    git add {target.relative_to(ROOT)} "
              f"{lock_file.relative_to(ROOT)}")
        print('    git commit -m "chore: 为模块建立冻结指纹"')
        print(f"    python3 scripts/freeze_module.py {name} --version {version}")
        return 2

    print("\n校验冻结指纹 ...")
    r = sh([sys.executable, str(verifier)], check=False)
    print("  " + (r.stdout or r.stderr).strip().replace("\n", "\n  "))
    if r.returncode != 0:
        print()
        return fail(
            "指纹失配——模块内容与上次封存的不一致。\n"
            "  是有意的改动吗？是的话先跑：\n"
            f"    python3 {verifier.relative_to(ROOT)} --update\n"
            "  再重新执行本命令。"
        )

    commit = short_head()

    if dry_run:
        print(f"\n[dry-run] 将在 {current_branch()}@{commit} 打 tag {tag}")
        return 0

    msg = (f"{name} 模块冻结 v{version}\n\n"
           f"目录：{MODULES[name]}\n"
           f"提交：{commit}（{current_branch()}）\n"
           "本 tag 不可变。后续改动请开新分支、发新版本，不要移动本 tag。\n"
           "配套版本见 configs/modules.lock.json。")
    r = sh(["git", "tag", "-a", tag, "-m", msg], check=False)
    if r.returncode != 0:
        return fail(f"打 tag 失败：{r.stderr.strip()}")

    n = lock_file_count(name)
    update_lock_entry(name, version, tag, commit, n)
    print(f"\n✓ 已冻结 {tag} → {commit}")
    print(f"  对照表已更新：{name} = v{version}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="冻结模块 / 查看版本对照 / 单模块回退与提取",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("module", nargs="?",
                    help=f"模块名，可选：{', '.join(MODULES)}")
    ap.add_argument("--version", help="版本号，如 1.0 / 1.2")
    ap.add_argument("--all", action="store_true",
                    help="冻结所有尚未冻结的模块（已冻结的跳过）")
    ap.add_argument("--status", action="store_true",
                    help="显示各模块版本、指纹状态、未冻结的改动")
    ap.add_argument("--restore", metavar="MODULE",
                    help="只把该模块目录退回它的冻结版本，其他模块不动")
    ap.add_argument("--extract", metavar="MODULE",
                    help="只提取该模块的文件（配合 -o 指定目录）")
    ap.add_argument("-o", "--out", help="--extract 的输出目录")
    ap.add_argument("--dry-run", action="store_true", help="只检查，不打 tag")
    ap.add_argument("--skip-tests", action="store_true",
                    help="跳过测试（不推荐，仅用于紧急热修）")
    ap.add_argument("--allow-branch", action="store_true",
                    help="允许在非 main 分支打 tag（不推荐）")
    args = ap.parse_args(argv)

    if args.status:
        return cmd_status()

    if args.restore:
        return cmd_restore(args.restore, args.version)

    if args.extract:
        if not args.out:
            return fail("--extract 需要 -o 指定输出目录")
        return cmd_extract(args.extract, args.version, Path(args.out))

    # ---- 冻结路径 ----

    if not args.all and not args.module:
        return fail("请指定模块名，或用 --all / --status / --restore / --extract")

    if not args.version:
        return fail("冻结需要 --version")

    if not args.allow_branch and current_branch() != "main":
        return fail(
            f"当前在 {current_branch()!r}，不在 main 上。\n"
            "  tag 必须打在合并后的 main 上——打在模块分支上，冻结版本会缺少\n"
            "  其他模块的最新改动，取出来可能跑不通。\n\n"
            "  正确顺序：\n"
            "    git switch main && git merge --no-ff mod/<模块>\n"
            "    python3 scripts/freeze_module.py <模块> --version <版本>"
        )

    dirty = git_dirty()
    if dirty:
        return fail("工作区有未提交改动，先提交或 stash：\n\n"
                    + "\n".join("    " + ln for ln in dirty.splitlines()[:10]))

    if args.all:
        data = load_lock()
        todo = [n for n in MODULES if not data["modules"].get(n)]
        if not todo:
            print("所有模块都已冻结。要发新版本请指定模块名 + 新版本号。")
            return 0
        print(f"将要冻结 {len(todo)} 个模块：{', '.join(todo)}")
    else:
        if args.module not in MODULES:
            return fail(f"未知模块 {args.module!r}。可选：{', '.join(MODULES)}")
        if not (ROOT / MODULES[args.module]).is_dir():
            return fail(f"模块目录不存在：{MODULES[args.module]}")
        todo = [args.module]

    # 指纹工具刚生成的情况：装完就停，让用户提交后再来
    for name in todo:
        if not (ROOT / MODULES[name] / "tools" / "verify_freeze.py").is_file():
            print(f"\n{name} 还没有指纹工具，先装一份再提交。")
            return freeze_one(name, args.version, skip_tests=args.skip_tests,
                              dry_run=args.dry_run,
                              allow_branch=args.allow_branch)

    failed: list[str] = []
    for name in todo:
        rc = freeze_one(name, args.version, skip_tests=args.skip_tests,
                        dry_run=args.dry_run, allow_branch=args.allow_branch)
        if rc != 0:
            failed.append(name)

    print(f"\n{'=' * 56}")
    if failed:
        print(f"✗ 未完成：{', '.join(failed)}")
        return 1

    tags = [f"{n}-v{args.version}" for n in todo]
    print(f"✓ 全部完成，共 {len(todo)} 个模块")
    print("\n下一步（需要你确认）：")
    print(f"    git push origin main {' '.join(tags)}")
    print("    git add configs/modules.lock.json && "
          'git commit -m "chore: 更新模块版本对照表"')
    for n in todo:
        print(f"    git branch -d mod/{n}          # 若还有残留分支")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
