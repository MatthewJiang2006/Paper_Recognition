# 模块化开发与冻结流程

一个模块 = 一个分支 = 一次冻结。这份文档定义具体怎么操作，避免每次重新决定。

## 一句话规则

> **开发在分支，集成在 main，冻结靠 tag。分支用完就删，tag 永不移动。**

## 为什么不是「分支即冻结」

分支是指针，往上面加提交是它的**正常用途**，不会遇到任何阻力：

```bash
git switch mod/vlm && 改一行 && git commit && git push   # 静默成功，分支前移
```

只有 tag 会拒绝这种静默移动。所以两者分工：

| 东西 | 用途 | 生命周期 |
| --- | --- | --- |
| `mod/<模块>` 分支 | 隔离开发，互不干扰 | 开发期间，合并后删除 |
| `main` | 集成主干，所有模块合回来的地方 | 永久 |
| `<模块>-v<版本>` tag | 冻结某个通过验证的版本 | 永久，不可变 |

## 标准流程

### 1. 拉分支

```bash
git switch main && git pull
git switch -c mod/vlm
```

分支名用 `mod/` 前缀，一眼看出是模块分支而不是修复分支。

### 2. 开发

正常提交。**只改自己模块的目录**，这是"互不干扰"的实质：

| 模块 | 目录 | 项目内依赖 |
| --- | --- | --- |
| template | `src/paper_mark/template/` | **无**（零依赖，连 config 都不用） |
| vlm | `src/paper_mark/vlm/` | config |
| transcription | `src/paper_mark/transcription/` | config, template, vlm |

2026-11-19 清空重做后只剩这三个模块（`preprocessing` / `report` / `utils`
和 `transcription` 的 6 个文件都已删除，等待重做）。新模块加进来时在
`scripts/freeze_module.py` 的 `MODULES` 里补一行。

改到别人的目录就意味着冲突要发生，尽量别做。`config.py` 是唯一的共享状态，
要动它就单独开 `mod/config` 分支先合并，别混在业务模块里。

### 3. 合并前自检

```bash
python3 -m pytest -q                          # 全量，不是只跑自己的
python3 scripts/freeze_module.py --status     # 哪些模块的指纹失配了
```

**这一步不能省。** 实测过一次：模块改完跑测试报语法错，如果当时直接打 tag，
错误就被永远冻结在那个版本里了。

### 4. 合并回 main

```bash
git switch main
git merge --no-ff mod/vlm -m "merge: vlm 模块完成"
```

`--no-ff` 是必须的：它强制生成一个 merge commit，把整个模块的开发历史收成一个
可引用的点。没有它，冻结 tag 会打在某个中间提交上，看不出模块边界。

### 5. 冻结

```bash
python3 scripts/freeze_module.py vlm --version 1.0
```

这个脚本做五件事，任一失败就中止，不会留下半个 tag：

1. 确认当前在 `main` 上——tag 必须打在合并后的提交上
2. 检查工作区干净（有未提交改动拒绝冻结）
3. 跑全量测试
4. 生成/校验该模块的 `freeze.lock.json` 指纹。模块还没有指纹工具时，
   从 `scripts/freeze_template.py` 生成一份，然后中止，要求你先提交
5. 打附注 tag `<模块>-v<版本>`，指向当前提交
6. 更新 `configs/modules.lock.json` 里该模块那一行（其他模块不动）

**不会自动 push。**

手动等价于：

```bash
git tag -a vlm-v1.0 -m "vlm 模块冻结 v1.0"
git push origin main vlm-v1.0
```

### 6. 删分支

```bash
git branch -d mod/vlm              # 本地
git push origin --delete mod/vlm   # 远端（如果有）
```

**分支的使命在合并那一刻就结束了。** 保留它只会让人以为还有未完成的工作。
内容已经在 tag 和 main 里，删了不丢任何东西。

## 冻结 tag 里装的是什么

**装的是整个工程在那一刻的状态，不是只有那个模块。** 这不是脚本的选择，
是 git 的数据模型——tag 指提交，提交指整棵树，没有「指一个目录」的 tag。

所以 `git checkout vlm-v1.0` 会得到一份完整工程，其中 vlm 是冻结时的版本，
**其他模块也是那一刻的版本**。这一点必须记住，它决定了下面所有操作方式。

## 冻结了三个模块，只想改其中一个

### 先说结论

可以。改一个不影响另外两个的**完整性校验**，也不迫使它们重发版本。
实测（三个模块各自冻结在 `template-v1.0` / `vlm-v1.0` / `transcription-v1.0`）：

```
改 vlm 之后
  template       ✓ 冻结完好：11 个文件与 template-v1.0 一致
  vlm            ✗ 已被改动（正确报出）
  transcription  ✓ 冻结完好：10 个文件与 transcription-v1.0 一致
```

指纹是按目录独立校验的。改 A 只有 A 失配。

### 但有一个坑：tag 说不清「哪几个版本是配套的」

三个 tag 指向三个不同的提交（因为每个模块冻结前都有各自的指纹提交）。
没有任何一个 tag 能回答「现在该用 template 1.0 + vlm 1.1 + transcription 1.0
这套组合吗」。

所以有 **`configs/modules.lock.json`**：

```json
{
  "modules": {
    "template":      {"version": "1.0", "tag": "template-v1.0", "commit": "f2c9fc9", "file_count": 11},
    "vlm":           {"version": "1.1", "tag": "vlm-v1.1",      "commit": "6cc3da6", "file_count": 7},
    "transcription": {"version": "1.0", "tag": "transcription-v1.0", "commit": "3b617f2", "file_count": 10},
    "preprocessing": null,
    "report": null,
    "utils": null
  }
}
```

冻结时脚本只更新它自己那一行，其他行原样保留。`null` 表示尚未冻结。

### 三条命令

```bash
# 1. 看当前组合：各模块版本、指纹状态、哪些改动还没被冻结保护
python3 scripts/freeze_module.py --status

# 2. 只给一个模块升版本（其他模块一个字节不动）
python3 scripts/freeze_module.py vlm --version 1.1

# 3. 改了之后反悔，只把这一个模块退回冻结版
python3 scripts/freeze_module.py --restore vlm
```

`--status` 的真实输出：

```
模块             版本      tag                 提交          文件  指纹
-------------------------------------------------------------
template       1.0     template-v1.0       f2c9fc9     11  ✓
preprocessing  —       未冻结                                 —
vlm            1.1     vlm-v1.1            6cc3da6      7  ✓
transcription  1.0     transcription-v1.0  3b617f2     10  ✓
report         —       未冻结                                 —
utils          —       未冻结                                 —

已冻结 3/6 个模块
```

`--restore` 做的是 `git checkout vlm-v1.0 -- src/paper_mark/vlm/`——
只还原那个目录，其他目录不碰。实测还原后 `git diff` 在该目录为空。

### 想只取出一个模块给别人

```bash
python3 scripts/freeze_module.py --extract vlm -o /tmp/vlm-1.1
```

得到 vlm 目录的 7 个文件，不带整个仓库。注意它只含该模块，依赖的模块要另外取。

### 一次冻结多个

```bash
python3 scripts/freeze_module.py --all --version 1.0
```

只冻结**尚未冻结**的模块，已冻结的跳过（避免覆盖已有版本号）。全部打在同一提交上。

## 模块依赖图（决定「改了会不会影响别人」）

```
utils          → config
vlm            → config, utils
preprocessing  → config, utils
template       → （零依赖）
report         → config, preprocessing
transcription  → config, preprocessing, template, utils
```

这是一棵无环的有向图。**改下游不影响上游**：改 `transcription` 不会碰
`template`、`preprocessing`、`vlm` 的代码。

### 曾经有一处反向依赖，已修

`vlm/inference.py` 原来 `from ..transcription.prompts import SYSTEM_PROMPT`，
即**底层引擎依赖上层业务模块**。后果：改 `transcription/prompts.py`（哪怕只是
改错别字）都可能让 `vlm` ImportError，两个模块无法独立更新。

现在 `vlm` 自带 `vlm/prompts.py` 作兜底默认值，业务 prompt 仍由 `transcription`
每次调用显式传入。依赖只剩「业务 → 引擎」一个方向。

实测所有调用点都显式传 prompt（`transcriber._system_prompt()`、
`eval/bench_semantic.py`、`eval/eval_lora.py`），所以行为没有任何变化。

## 冻结指纹的作用与盲区

每个模块目录下放 `freeze.lock.json`（该目录所有文件的 SHA-256）和
`tools/verify_freeze.py`。改、增、删任一文件都会失配。

**实测有效的场景**：

- 改了 `inference.py` 一行 → 立刻报 `[改] inference.py`
- 加了新文件 → 报 `[增] xxx.py`
- 删了测试 → 报 `[删] test_xxx.py`
- **合并到 main 之后** → 仍然通过（指纹是内容级的，与 git 历史无关）

**管不到的场景（重要）**：

- **改了 `config.py` 或 `utils/` 不会让任何模块报警**。指纹只覆盖模块自己目录。
  这两个文件几乎每个模块都在用，是真正的共享状态。
- 所以指纹是**必要条件，不是充分条件**。依赖变更要靠规矩兜：

> 改 `config.py` 或 `utils/` 必须在 commit message 写
> `BREAKING-DEP: 影响 <模块列表>`，并在合并前把受影响的模块各跑一遍测试。

`config.py` 是当前最大的耦合点：`transcription` 从它拿了 20 个名字，其中 12 个
属于别的模块（`DEFAULT_BAND_*` 是 preprocessing 的、`DEFAULT_PAGE_*` 和
`MODEL_*` 是 vlm 的）。这是下一步要拆的。

## 已冻结模块要不要改

要改就开新分支、出新版本，**不要动旧 tag**：

```bash
git switch -c mod/vlm-fix main
# 改完
git switch main && git merge --no-ff mod/vlm-fix
python3 src/paper_mark/vlm/tools/verify_freeze.py --update   # 重新封存指纹
git commit -am "chore(vlm): 更新冻结指纹"
python3 scripts/freeze_module.py vlm --version 1.1
```

旧 tag `vlm-v1.0` 保持不动，随时可以 `--restore` 或 `git checkout` 回去。

## 当前状态

| 模块 | 状态 | tag | 说明 |
| --- | --- | --- | --- |
| template | **已冻结** | `template-v1.0` | 主链路：按模板裁图 + 跨页拼接 |
| preprocessing | 未冻结 | — | |
| vlm | 未冻结 | — | 已有 `prompts.py`，依赖已切断 |
| transcription | 未冻结 | — | 已切到 template |
| report | 未冻结 | — | |
| utils | 未冻结 | — | |
| crop | **已删除** | `crop-v1.1` 留档 | 检测式分块，被 template 取代 |
| classification | **已删除** | — | VLM 推断续页，被模板字段取代 |

## 常见疑问

**为什么冻结的 tag 装整个工程，不能只装一个模块？**
git 的 tag 只能指提交，提交是一棵完整的树。想「只装一个目录」得用孤儿提交
（`git write-tree` + `commit-tree`），但那样取出来跑不起来——缺依赖模块。
`crop-v1.0`/`v1.1` 当年就是孤儿 tag，因为 crop 零依赖才成立。

**三个模块 tag 指向不同提交，会不会对不上？**
会。这正是 `modules.lock.json` 存在的原因：它记录当前认可的**组合**，
而不是依赖「三个 tag 恰好指向同一提交」。

**改一个模块要重跑全部测试吗？**
要。`freeze_module.py` 强制跑全量测试，因为模块间的依赖会咬人——
改 `preprocessing` 可能让 `transcription` 的输出变化，而两者各自的测试都过。
只跑本模块的测试看不出这个。

**能不能一个分支长期养着多个模块？**
不能。那样「互不干扰」就失效了，且 tag 无法对应到单一模块。

**合并冲突怎么办？**
冲突只发生在同一文件。既然约定模块各占一个目录，冲突就说明有人越界了——
先停下来确认改的是不是自己该改的地方。
