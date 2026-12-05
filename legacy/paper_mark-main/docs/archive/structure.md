# 精简后的代码结构

> 2026-11-19 精简：删除 1968 行死代码 + 7 个死配置。
> 完整架构说明见 [`docs/architecture.md`](architecture.md)。

---

## 一、规模变化

| 项 | 精简前 | 精简后 | 变化 |
| --- | --- | --- | --- |
| `src/paper_mark/` 总行数 | 8784 | **7188** | −18% |
| `preprocessing/` | 2245 | **646** | **−71%** |
| `configs/` 文件数 | 9 | **2** | −7 |
| 测试项数 | 230 | **213** | −17 |
| 测试文件数 | 17 + 2 | **16 + 2** | −1 |

删除集中在两处：`layout_detect.py`（1599 行）和它的测试（369 行）。

---

## 二、目录结构

```
src/paper_mark/                        7188 行
├── template/                  1768 行   10 文件   ← 已冻结 template-v1.0
│   ├── __init__.py             288      按坐标表切片，零检测零模型
│   ├── stitch.py               127      跨页题上下两片合并
│   ├── verify.py               121      页清单 / 覆盖率 / 读评分表题号
│   ├── tests/                  393      58 项测试
│   └── tools/                  839      坐标表生成、整卷图、块图、指纹校验
├── transcription/             2219 行    9 文件
│   ├── transcriber.py          762      通用链：整图 → 推理 → 落盘
│   ├── local_pipeline.py       342      模板链：吃切好的块，分派 OMR/VLM
│   ├── omr.py                  286      涂卡识别，纯 CV
│   ├── semantic.py             253      字形候选消歧（eval 用）
│   ├── quality.py              215      复读循环检测
│   ├── formatter.py            119      结果格式化、落盘命名
│   ├── reference.py            113      题面速查注入
│   ├── prompts.py               93      试卷转录专用提示词
│   └── __init__.py              36
├── vlm/                        934 行    7 文件
│   ├── model_loader.py         292      设备/dtype、加载、显存快照
│   ├── remote.py               247      远程 HTTP 后端
│   ├── inference.py            225      本地推理主循环
│   ├── result.py                55      InferenceResult
│   ├── adapter.py               38      LoRA 挂载
│   ├── prompts.py               25      兜底默认 prompt（切断反向依赖）
│   └── __init__.py              52
├── report/                     706 行    3 文件
│   ├── compare.py              589      对照页生成
│   ├── markdown_math.py        103      LaTeX 安全渲染
│   └── __init__.py              14
├── preprocessing/              646 行    4 文件    ← 精简掉 1599 行
│   ├── page_split.py           387      切页、band 切分
│   ├── pdf_pages.py            132      PDF 光栅化
│   ├── image_utils.py          122      加载、EXIF、缩放
│   └── __init__.py               5
├── utils/                      198 行    2 文件
├── cli.py                      468      命令行入口
├── config.py                   240      路径与参数常量
└── __init__.py                   9
```

---

## 三、模块依赖（无环）

```
utils          → config
vlm            → config, utils
preprocessing  → config, utils
template       → （零依赖）
report         → config, preprocessing
transcription  → config, preprocessing, template, utils
```

**改下游不影响上游。** 改 `transcription` 不会碰 `template` 一个字节。

`vlm` 曾经反向依赖 `transcription.prompts`，已通过 `vlm/prompts.py` 切断，
现在导入 `vlm` 不加载任何 `transcription` 模块。

---

## 四、两条链路

| 链路 | 入口 | 输入 | 状态 |
| --- | --- | --- | --- |
| **模板链** | `scripts/transcribe_local.py` | 已切好的块 | **主用** |
| 通用链 | `app.py` / `cli.py transcribe` | 整张图 | 无模板时用 |

模板链流程：

```
两页 JPG
  → load_template        读坐标表
  → crop_blocks          41 片（零检测，任何学生卷尺寸一致）
  → stitch_page_pair     39 个逻辑题（化学 22、英语 writing 合并）
  → transcribe_blocks    按 type 分派：choice→OMR，fill/subjective→VLM
  → BlockResult[]        JSON + Markdown
```

---

## 五、配置只有两个

| 文件 | 内容 |
| --- | --- |
| `configs/question_map.json` | 五科 41 块坐标表 v3.2（人工逐页核对） |
| `configs/modules.lock.json` | 各模块当前认可的版本组合 |

删掉的 7 个（`math_layout_p1.json`、`vlm_local.json`、`template_*_p1.json`）
数值已固化进 `omr.py` 常量，没有代码读取。

---

## 六、删掉什么，为什么敢删

| 项 | 规模 | 依据 |
| --- | --- | --- |
| `preprocessing/layout_detect.py` | 1599 行 | 全项目只在 `test_layout_detect.py` 里被 import |
| `tests/test_layout_detect.py` | 369 行 | 随模块删除 |
| `configs/` 7 个 JSON | 约 17 KB | 无代码读取 |

`layout_detect` 做的是"不依赖坐标表、从图里自动判断版面"。被模板法取代后，
生产链路一处都没调用它。

**但它的结论留下来了**：`docs/legacy_layout_detect.md` 记录了四种题型判据
为什么全失败、`gap_min=6` 和 `min_h=80` 的来源、栏界聚类为什么不能用种子吸附。
这些是用试错换来的，将来处理无模板新卷时还用得上。

### 差点误删的四个

| 名字 | 保留原因 |
| --- | --- |
| `template/verify.py` | `eval/verify_coverage.py` 在用 |
| `transcription/semantic.py` | `eval/bench_semantic.py` 在用 |
| `gpu_memory_snapshot` | 在 `vlm/__init__.py` 的 `__all__` 里，公开 API |
| `InferenceBackend` | Protocol 类型契约，记录换后端的最小要求 |

判定死代码踩了三轮坑：按顶层名字扫出 328 个噪音；按文件名扫把 `app.py`、
`eval/`、`train/` 全判死；最后按点分模块名才准，因为 `prompts.py` 有两份
同名文件、`omr.py` 被 `from . import omr` 形式引用而漏判。

---

## 七、验证

```
208 passed / 5 skipped
✓ 冻结完好：11 个文件与 template-v1.0 一致（版本 3.2）
五科两页切出 41 块（与精简前一致）
```

---

## 八、还剩什么

### `config.py` 是最大耦合点

`transcription` 从它取 20 个名字，其中 12 个属于别的模块：

```
DEFAULT_BAND_*（4个）        ← preprocessing 的
DEFAULT_PAGE_*（3个）        → vlm 的
DEFAULT_TRIM_BACKGROUND      ← preprocessing 的
MODEL_DIR / MODEL_SHORT_NAME / InferenceSettings  ← vlm 的
```

改 vlm 的显存上限，等于改一个 `transcription` 也在读的文件，
而模块指纹查不出这种改动（`config.py` 不在任何模块目录内）。

拆法是 `paths.py` + 各模块 `settings.py`。**这是唯一剩下的结构性精简。**

### 两份提示词

`transcription/prompts.py`（试卷专用）与 `vlm/prompts.py`（通用兜底）。
有意的隔离，不是重复。
