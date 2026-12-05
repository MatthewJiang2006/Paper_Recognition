# 代码结构（清空重做后的基线）

2026-11-19：只保留**分块**、**标注**、**接 VLM** 三块，其余全部清空重做。

```
src/paper_mark/
├── crop/           1381   11 文件   分块：按坐标切块 + 跨页拼接 + 标注出图  ← 已冻结 v2.0
├── choice/               5 文件   选择题识别：截图 → 题号字典  ← 已冻结 v1.4，五科
├── filling/              5 文件   填空题转录：截图 → {空: 文本} ← 已冻结 v1.0，VLM
├── vlm/             961    8 文件   模型加载、本地/远程推理
├── transcription/        2 文件   接缝：按题型分派到 choice / filling / VLM
├── config.py        110            路径、模型标识、推理默认参数
└── __init__.py       20
```

外围：

```
configs/
├── question_map.json      五科 41 块的坐标表 v3.4（标注的核心数据）
└── modules.lock.json      各模块版本组合

scripts/
├── export_blocks.py       把每块导出成独立 PNG + manifest
├── show_choice_layout.py  在真实卷上画出涂卡格子，核对版面坐标
├── show_block_ruler.py    给选择题块加刻度尺，人工读格子坐标用
├── transcribe_local.py    最小可跑链路（参考实现）
├── freeze_module.py       冻结一个模块（打 tag + 记版本）
├── freeze_template.py     指纹工具的模板（自包含）
└── vlm_bridge.py          远程 VLM 的 HTTP 桥接

tests/                     顶层集成测试（接缝 / choice 真实数据闭环 / vlm remote）
docs/                      架构、模块流程、VLM 部署实测、历史结论
```

---

## 三块各自是什么

### template · 分块与标注（已冻结）

```python
tpl = load_template("configs/question_map.json", "Chemistry", "1")
blocks = crop_blocks(gray, tpl)                    # {题号: ndarray}
merged = stitch_page_pair(b1, tpl1, b2, tpl2)      # 跨页题合并
```

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `__init__.py` | 288 | `Template`/`Block`、`load_template`、`crop_blocks`、`check_template` |
| `stitch.py` | 127 | 跨页题上下两片合并 |
| `verify.py` | 121 | 页清单、覆盖率检查 |
| `tools/build_question_map.py` | 240 | **坐标的唯一来源**，改坐标只改这里 |
| `tools/make_paper_sheet.py` | 282 | 整卷标注图 |
| `tools/make_template_sheet.py` | 153 | 单页框 + 块拼图 |
| `tools/verify_freeze.py` | 164 | 指纹校验 |
| `tests/` | 393 | 58 项 |

**零项目内依赖**，只用 numpy + cv2。可以单独取出。

### vlm · 模型加载与推理

```python
handle = load_model()
engine = VLMInference(handle)
result = engine.run(image, system_prompt=..., user_prompt=...)
```

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `model_loader.py` | 292 | 设备/dtype、加载、显存快照 |
| `remote.py` | 247 | 远程 HTTP 后端，与本地同协议 |
| `inference.py` | 225 | 本地推理主循环 |
| `result.py` | 55 | `InferenceResult` |
| `adapter.py` | 38 | LoRA 挂载 |
| `prompts.py` | 25 | 兜底默认 prompt（不含业务内容） |
| `fileinfo.py` | 20 | `file_size` / `human_bytes`（从已删的 utils 迁来） |

除 `config.py` 外**零项目内依赖**。

### transcription · 接缝

只保留「块 → 文本」这一步。分派规则来自模板标的 `type`：

| type | 走什么 | 理由（实测） |
| --- | --- | --- |
| `choice` | `choice.read` | 涂黑是像素特征，CV 精确。同一块图 VLM 输出 `9 ABC`，CV 输出 `9 BD` |
| `fill` | VLM | 手写公式需语义理解 |
| `subjective` | VLM | 手写推导需语义理解 |

```python
from paper_mark.transcription import transcribe_blocks

results = transcribe_blocks(blocks, tpl, ask_vlm)   # 格子版面默认取 configs/choice_layout.json
# ask_vlm: (PIL.Image, prompt) -> str，由调用方注入
```

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `local_pipeline.py` | 260 | `transcribe_blocks` + `BlockResult` + 3 个辅助函数 |
| `__init__.py` | 32 | 导出 4 个名字 |

选择题识别已独立成 :mod:`paper_mark.choice` 模块（与 crop 并列），不在这里。

---

## 两条链路

| 链路 | 入口 | 输入 |
| --- | --- | --- |
| **模板链** | `scripts/transcribe_local.py` | 已切好的块 |
| 通用链 | 已清空（原 `transcriber.py` 762 行） | 整张图 |

模板链数据流：

```
两页 JPG
  → load_template         读坐标表
  → crop_blocks           41 片（零检测，任何学生卷尺寸一致）
  → stitch_page_pair      39 个逻辑题（化学 22、英语 writing 合并）
  → transcribe_blocks     按 type 分派：choice→choice.read，fill/subjective→VLM
  → BlockResult[]         JSON + Markdown
```

实测（学生 1，数学，`--no-vlm`）：

```
1-8   choice  →  {1:'D', 2:'B', 3:'B', 4:'C', 5:'A', 6:'C', 7:'B', 8:'C'}
9-11  choice  →  {9:'BD', 10:'BD', 11:'AB'}
```

---

## 产出在哪

`crop_blocks` **只返回内存里的 dict，不写磁盘**。要看实物：

| 想要什么 | 命令 | 产出 |
| --- | --- | --- |
| 整卷标注图 | `crop/tools/make_paper_sheet.py --all --page-width 1600` | `outputs/template_sheets/paper_<科目>.png` |
| 单页框 + 块拼图 | `crop/tools/make_template_sheet.py --all` | `overview_*` / `blocks_*` |
| **每块独立文件** | `scripts/export_blocks.py --student 1 --manifest` | `outputs/blocks/<科目>/<学生>/` |
| 转录结果 | `scripts/transcribe_local.py --subject Math --student 1` | `outputs/local/<科目>_<学生>.{json,md}` |

```
outputs/blocks/Chemistry/1/
├── Chemistry_1_p1_01_1-20.png        770 x 188
├── Chemistry_1_p1_02_21.png          905 x 454
├── Chemistry_1_p2_01_22-part2.png    906 x 294   ← 跨页续写
└── manifest.json                      题号 → 文件 + 尺寸 + 坐标 + 题型
```

---

## 依赖图（无环）

```
config.py  ← 被 vlm、transcription 共享（只读路径与模型常量）
   ↑
vlm          ← 零项目内依赖（除 config）
template     ← 零项目内依赖（连 config 都不依赖）
transcription → template, vlm, config
```

`template` 是唯一的叶子模块，也是唯一已冻结的。

---

## 清空了什么，为什么

| 项 | 行数 | 原职责 | 为什么清空 |
| --- | --- | --- | --- |
| `eval/` | 2529 | 11 个评测脚本 | 依赖已清空的流水线 |
| `transcriber.py` 等 6 个 | 1555 | 通用链、字形消歧、复读检测、格式化 | 主链路不走它们 |
| `train/` | 1223 | 数据生产、LoRA 微调 | 与当前阶段无关 |
| `common/` | 992 | 环境检查、模型下载、API 服务 | 与当前阶段无关 |
| `report/` | 706 | 原图 ↔ 转录对照页 | 输出形态要重做 |
| `preprocessing/` | 646 | 切页、PDF 渲染 | 模板链不需要切页 |
| `cli.py` | 468 | 命令行入口 | 要重做 |
| `app.py` | 318 | Gradio 网页 | 要重做 |
| `utils/` | 198 | 文件工具 | 只 vlm 用 2 个函数，已内联 |

回退点：`9c89228`（清空前的最后一个提交）。

---

## 保留的实测结论

代码删了，但用试错换来的结论写在代码注释里，**不要重新试错**：

- **提示词必须极简**（`local_pipeline.BLOCK_PROMPT`）：加任何一条附加指令
  （代码围栏、图形占位、看不清标记、甚至一句等长无关填充）都会让第 13 题的
  `√14/4` 被读成 `√4/4`。是指令负担本身的问题，不是个别子句。
- **涂卡不能交给 VLM**：它把涂黑格子当文字"读"，本质是幻觉。
- **选择题识别三条判据**（`choice/__init__.py`）：绝不裸用 argmax（空白题会造答案）；
  用灰度<200 不用二值<128（淡涂会丢）；用每题下四分位做相对切分。
  另加一条：格子坐标必须**相对块**，不能用整页绝对坐标（块边界一改就静默读错）。
- **LaTeX 规整不能压英语词间空格**（`_tidy_latex`）：`$$I hope this...$$`
  会被压成 `$$Ihopethis...$$`。判据是环境内有 3 个以上含空格的单词就当自然语言。
- **版面自动分块的失败边界**：见 [`legacy_layout_detect.md`](legacy_layout_detect.md)。
