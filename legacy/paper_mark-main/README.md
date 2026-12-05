# PaperMark · 手写试卷数字化识别（第一阶段）

用本地视觉语言模型 **Qwen3-VL-4B-Instruct** 把学生手写试卷图片**忠实转录**为
**Markdown + LaTeX**。目标是解决传统 OCR 在复杂手写公式、多行推导、混合排版上识别不稳定的问题。

> 本阶段只做「识别」，不做判分。模型被明确约束为**转录器**而非解题器：
> 学生写错的 `2+3=6` 必须原样输出 `2+3=6`，不得改成正确答案。

---

## 0. 方案：单机闭环（2026-11-18 重构）

**全部工作在这台机器上完成：装环境、下载权重、推理、训练、评测、全量转录。没有第二台机器，
不需要远程推理，不需要 `rsync`，学生扫描件不出本机。**

> **完整方案见 [`docs/single_machine_plan.md`](docs/single_machine_plan.md) —— 这是当前的主文档。**
> 本文（README）保留为「代码与实验记录」，多机相关的旧章节已标为历史。

| 机器 | 说明 |
| --- | --- |
| **本机（唯一）** | **RTX 4090 + Ubuntu 20.04.6 + 系统 Python 3.8.10 + 32 线程 + 125GB 内存 + 73GB 可用磁盘** |
| 显存 | **未实测**（`nvidia-smi` 在当前会话打不开设备），公版 24GB / 改装 48GB 两种可能 |

**两个必须先解决的阻塞**（详见 [`docs/local_machine.md`](docs/local_machine.md)）：

1. **系统 Python 是 3.8.10**，而 `transformers 4.57.6` 要求 ≥3.9 → 必须 `uv venv --python 3.11`；
2. **当前会话 `/dev` 被 10MB tmpfs 遮蔽**，`/dev/nvidia0` 不存在 → GPU 用不了。
   这是执行环境限制，不是硬件故障；在你自己开的普通终端里 `nvidia-smi` 大概率正常。

**当前状态（2026-11-18）**

| 环节 | 状态 | 实测 |
| --- | --- | --- |
| 代码链路 | 可用 | **118 条单测通过**（纯 CPU，本机已实测：118 passed, 5 skipped） |
| 数据入口 | **已就绪** | `train/import_maskdata.py` 已实现，数学科 2240 页 0.8 秒 |
| 环境 | **待搭建** | `models/` 空、`.venv` 不存在、26GB 权重未下载 |
| 单图转录 | A 机验证过 | 三栏合计约 60s，复读已清零（**A 机数字**） |
| 转录准确率 | A 机结果 | CER 0.36（p002 三栏）；留出学生 0.26 → LoRA 0.16（**A 机数字**） |
| 评测集规模 | **瓶颈已解** | 旧集 5 块/342 字 → Mask_Data 给出 **114 学生 / 228 页** |
| 全量转录 | 未开始 | 五科 **88,608 带**，单机约 **86 小时**（估算） |

**代码分三块：训练、测试、共用**

| 目录 | 是什么 | 放哪跑 |
| --- | --- | --- |
| [`train/`](train/README.md) | 切块、产金标、LoRA 微调 | **本机**（4B 训练需 ≥16GB 显存） |
| [`eval/`](eval/README.md) | 评分核心、评测、复现验收、对照页 | **本机** |
| [`common/`](common/README.md) | 环境自检、模型下载、（可选）远程推理服务 | **本机** |
| `src/paper_mark/` | 共享库，上面两块都 import 它 | 本机，只此一份 |

**先看哪一章**

- **要动手做 → [`docs/single_machine_plan.md`](docs/single_machine_plan.md)**（五步执行流程，当前主文档）
- **命令跑不通 / 怀疑环境有问题 → [`docs/local_machine.md`](docs/local_machine.md)**（逐项实测清单）
- 来做数据标注 → [`ANNOTATION.md`](ANNOTATION.md)（**不用装环境、不用显卡**）
- 想把它跑起来 → §5 环境、§7 下载模型、§8 推理
- 只想看结论 → §8.3 金标与打分、§8.4 LoRA 微调
- 想走「语义反推」而非标注路线 → [`docs/semantic_inference.md`](docs/semantic_inference.md)、§8.5
- 要复现旧数字 → [`docs/reproduce.md`](docs/reproduce.md)、§8.8（**优先级最低，是 A 机的账**）
- 想提交代码 → §18 仓库与协作（注意：**当前目录不是 git 仓库**）

<details>
<summary><b>历史：多机方案（已废弃，仅存档）</b></summary>

> 原方案假设「开发机 + 4090 算力机 + 原作者机」三台分工，需要远程推理与跨机同步。
> 2026-11-18 起改为单机闭环，以下内容**不再执行**：
>
> - `docs/remote_inference.md` —— HTTP 推理服务的部署流程（代码保留，测试仍在跑）
> - `docs/remote_4090_2004.md` —— 双机安装、`rsync` 同步、机器分工表
> - `docs/gpu_status.md` —— 那篇核查的是 5070 开发机，不是本机
> - README §8.6 / §8.7 —— 远程推理与算力机接入
>
> 为什么保留：里面记录的踩坑经验仍然有效（尤其 sm_89 不该用 cu130、Python 3.8 硬阻塞、
> `/dev` 遮蔽的判定方法）。代码（`common/serve_api.py`、`tests/test_remote.py`）也不删，
> 删了有回归风险，且以后真要拆机器时能直接复用。

</details>

---

## 1. 项目介绍

| 项目 | 说明 |
| --- | --- |
| 名称 | PaperMark |
| 本阶段 | 第一阶段：手写试卷数字化识别（图像 → Markdown + LaTeX） |
| 模型 | `Qwen/Qwen3-VL-4B-Instruct`（官方 BF16 权重，本地推理） |
| 推理框架 | Hugging Face Transformers + PyTorch SDPA |
| 硬件 | **RTX 4090（sm_89，Ada）**，Ubuntu 20.04.6，32 线程，125GB 内存 |
| 交互 | 命令行批量处理 + Gradio 单图实验界面 |

> §1 至 §18 里凡是标着「A 机数字」的实测值（耗时、显存峰值、CER），产地都是
> **RTX 5060 Ti 16GB（sm_120）**。本机是 **4090（sm_89）**，这些数字只能当参考量级，
> 不能当预期值——尤其**耗时（4090 更快）**和**显存峰值（取决于显存容量，未实测）**。

## 2. 第一阶段目标

需要验证的 5 项能力：

1. 手写中文、英文、数字的识别能力；
2. 数学公式（分式、根号、上下标、括号层级）的识别能力；
3. 多行计算步骤的完整转录能力；
4. 学生**错误计算**的忠实保留能力（不纠错、不补步、不重算）；
5. 结构化输出能力（Markdown 正文 + `$...$` / `$$...$$` LaTeX）。

明确**不做**：题目切分、步骤边界、置信度、自动评分、教师/学生管理、数据库、Web 业务系统。

> **待决策：`Mask_Data/` 带来的边界问题。** 本机 `../Mask_Data/` 下有 5 科的**逐题得分表**
> （数学 1122 人 × 19 题）。如果下一阶段要做判分，上面这条「不做自动评分」需要重写，
> 而不是加例外。两条路的取舍见 [`docs/single_machine_plan.md`](docs/single_machine_plan.md) §3.3。

## 3. 技术架构

2026-11-19 清空重做后，只保留**分块**、**标注**、**接 VLM** 三块。

```
Mask_Data/<科目>/<科目>_masked/<学生>/*第N页.jpg
        │
        ▼
configs/question_map.json       五科 41 块的坐标表（v3.4，人工逐页核对）
        │
        ▼
crop/crop_blocks                按坐标直接切片，零检测、零模型
        │                       → 41 片，任何学生卷上尺寸完全一致
        ▼
crop/stitch                     跨页题合并（化学 22、英语写作）
        │                       → 39 个逻辑题，模型一次看到整题
        ▼
transcription/local_pipeline    按模板标的 type 分派：
        ├── choice        → choice.read(块图, 版面)  纯 CV，块相对坐标
        ├── fill          → filling.read(块图, qs, ask_vlm)  VLM + JSON 协议
        └── fill          → ask_vlm(image, prompt)
            subjective    → ask_vlm(image, prompt)
        │
        ▼
outputs/local/<科目>_<学生>.json + .md
```

入口：`scripts/transcribe_local.py --subject Math --student 1`

| 模块 | 职责 |
| --- | --- |
| `crop/` | 分块：按坐标切块 + 跨页拼接 + 标注出图，**零依赖，已冻结 v2.0** |
| `choice/` | 选择题识别：截图 → 题号字典，纯 CV，零依赖，**已冻结 v1.4**，五科全支持 |
| `filling/` | 填空题转录：截图 → `{空: 文本}`，交给 VLM，**已冻结 v1.0** |
| `vlm/` | 模型加载、本地/远程推理 |
| `transcription/` | 块→文本接缝（`local_pipeline.py`），只管分派 |
| `config.py` | 路径、模型标识、推理默认参数 |

**别在这里写行数。** 这份表以前写过精确行数，每次动代码就过时，
还连带着让文档和冻结指纹互相打架。要看规模用 `wc -l`。

**为什么不用检测**：模板早就存在，标一次全部学生复用。检测方案会因手写内容不同
切出不同尺寸，实测语文跨栏作文在 8 个学生里有 3 个切错。

**已清空待重做**：转录流水线（762 行通用链）、对照页、预处理切页、CLI、
网页界面、评测脚本、训练脚本。回退点 `9c89228`。

> 完整的代码结构、模块职责、产出位置见
> [`docs/architecture.md`](docs/architecture.md)。

## 3.5 当前状态（2026-11-19 清空重做）

**能跑的**：按模板切块 → 涂卡 CV / 手写 VLM → JSON + Markdown。
见 `scripts/transcribe_local.py`。

**已清空、待重做**（下面 §8–§15 里对应的命令**已失效**）：

| 原功能 | 原位置 | 状态 |
| --- | --- | --- |
| 整图推理（不切块） | `cli.py transcribe` | 已删 |
| 批量推理、跳过已完成 | `transcription/transcriber.py` | 已删 |
| 人工校对 Markdown 文档 | §9 | 已删 |
| 原图 ↔ 转录对照页 | `report/` | 已删 |
| Gradio 网页界面 | `app.py` | 已删 |
| 图像切页 / PDF 渲染 | `preprocessing/` | 已删 |
| 字形候选消歧、复读检测 | `semantic.py` / `quality.py` | 已删 |
| 评测、训练 | `eval/` / `train/` | 已删 |

**现在唯一的主链路**：

```bash
# 起 VLM 服务（可选，只跑涂卡时不需要）
./scripts/vlm.sh start

# 转录一份卷
python3 scripts/transcribe_local.py --subject Math --student 1

# 只导块（不转录）
python3 scripts/export_blocks.py --student 1 --manifest

# 出整卷标注图
python3 src/paper_mark/crop/tools/make_paper_sheet.py --all --page-width 1600
```

回退点：`9c89228`（清空前的最后一个提交）。

## 4. 环境要求（本项目实测值）

| 组件 | 版本 / 状态 |
| --- | --- |
| 操作系统 | Ubuntu 22.04.5 LTS，内核 6.8.0 |
| CPU / 内存 | Intel i5-14400F（16 线程）/ 31 GB |
| GPU | NVIDIA GeForce RTX 5060 Ti，16311 MiB，Compute Capability **12.0 (sm_120)** |
| 显卡驱动 | 580.178.04 |
| Python | 3.10.12（虚拟环境，`--system-site-packages` 复用系统 PyTorch） |
| PyTorch | 2.14.0+cu130（CUDA 13.0 构建，含 sm_120 内核） |
| transformers | 4.57.6（首个正式支持 Qwen3-VL 的稳定版本线） |
| 精度 / 注意力 | BF16 / SDPA（不启用 FlashAttention 2） |

> **⚠️ 上表是原作者那台机器（A 机）的记录，不是当前这台。** 当前是 **C 机：RTX 4090 +
> Ubuntu 20.04.6 + 系统 Python 3.8.10**，环境栈差异很大：
>
> | 项 | 上表（A 机） | **C 机（当前）** |
> | --- | --- | --- |
> | 显卡 | RTX 5060 Ti 16GB，sm_120 | **RTX 4090，sm_89**（显存未实测，公版 24GB） |
> | 系统 / 内核 | Ubuntu 22.04.5 / 6.8.0 | **Ubuntu 20.04.6 / 5.15.0-139** |
> | 系统 Python | 3.10.12 | **3.8.10**（装不了 transformers，见 §5） |
> | torch | 2.14.0+cu130（已有） | **未安装** |
> | CUDA toolkit | 13.0 | **11.8** |
>
> 两条直接后果：**① cu130 那套论述只对 50 系成立，4090 该用 cu121/cu124**；
> **② §5 的 `python3 -m venv` 在 3.8 上建不出可用环境**。
> 完整实测见 [`docs/local_machine.md`](docs/local_machine.md)。

> **为什么复用系统 PyTorch**：A 机 `/usr/bin/python3` 已装有 `torch 2.14.0+cu130`，
> 已包含 sm_120 内核，无需再下载 ~3.5GB 的 cu128 依赖。
> 虚拟环境用 `--system-site-packages` 建立，只把 `transformers` 等新依赖装进 `.venv`，
> 既不污染系统环境，也不重复占用磁盘。
>
> **但当前 C 机的系统 Python 里没有 torch**（也没有 3.9 以上的解释器），
> 这个复用前提**不成立**，必须按 §5 的新命令走。

## 5. 环境安装命令

### 5.1 当前这台机器（C 机：Ubuntu 20.04 / 系统 Python 3.8 / RTX 4090）

**不要用下面的 5.2。** 系统 Python 是 3.8.10，而 `transformers 4.57.6` 要求 `>=3.9`，
`/usr/bin/python3 -m venv` 建出来的环境第一步 `pip install` 就失败。

`uv` 已装（`/home/lc/.local/bin/uv`），直接用：

```bash
cd /path/to/paper_mark && mkdir -p .cache/tmp
export TMPDIR=$PWD/.cache/tmp          # /tmp 只有 10MB，必须改到项目内

# 1) 独立 Python 3.11，不碰系统 3.8
uv venv --python 3.11 .venv
source .venv/bin/activate

# 2) torch —— 4090 是 sm_89，用 cu121，不要 cu128/cu130
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3) 其余依赖
pip install -i https://mirrors.aliyun.com/pypi/simple/ \
    "transformers==4.57.6" accelerate huggingface_hub safetensors \
    pillow gradio python-dotenv pytest

# 4) 配置环境变量
cp .env.example .env    # 按需修改 HF_ENDPOINT / 模型目录

# 5) 验证（必须过）
PYTHONPATH=src python common/check_remote_env.py --model-path models/Qwen3-VL-4B-Instruct
```

> 磁盘：`/home` 实测剩 **73 GB**（已用 93%）。26 GB 权重下来后剩约 47 GB，
> 够用但别再往里塞第二份权重。

**不装任何东西也能先跑的部分**（anaconda 3.12.7 自带 PIL 与 pytest，实测可用）：

```bash
export PYTHONPATH=src
PY=/home/lc/anaconda3/bin/python3
$PY -m pytest -q tests                     # 实测 108 passed, 5 skipped
$PY eval/verify_reproduce.py --self-check  # 实测全 PASS
$PY eval/bench_semantic.py --dry-run --pages 2
```

### 5.2 原作者机 / 50 系机器（保留原记录）

```bash
cd /path/to/paper_mark

# 1) 建立虚拟环境并复用系统已安装的 PyTorch
/usr/bin/python3 -m venv --system-site-packages .venv

# 2) 安装其余依赖（国内可用镜像加速）
export TMPDIR=$PWD/.cache/tmp
.venv/bin/pip install -i https://mirrors.aliyun.com/pypi/simple/ \
    "transformers==4.57.6" accelerate huggingface_hub safetensors \
    pillow gradio python-dotenv pytest

# 3) 配置环境变量
cp .env.example .env    # 按需修改 HF_ENDPOINT / 模型目录
```

**如果目标机器上没有可用的 PyTorch**（可选，仅限 50 系 / sm_120）：

```bash
.venv/bin/pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

> `torchvision` 本阶段未使用，故不安装。`qwen-vl-utils` 仅在改用官方图像处理流水线时才需要。

## 6. CUDA 检查命令

```bash
# 驱动与显卡
nvidia-smi

# 一体化环境自检（Python / GPU / CUDA / sm_120 / Transformers / 模型 / 磁盘）
.venv/bin/python common/check_env.py
```

`check_env.py` 会真实执行一次 2048×2048 的 BF16 矩阵乘，确认 GPU 不只是「被检测到」，
而是**能真正参与计算**；若失败会给出明确原因。

> **在 C 机（当前这台 4090）上，上面两条会分别失败，且都不是故障：**
> * `nvidia-smi` 报 `couldn't communicate with the NVIDIA driver` —— `/dev/nvidia*` 被
>   10MB tmpfs 遮蔽（见 [`docs/local_machine.md`](docs/local_machine.md) §3），驱动本身是好的；
> * `check_env.py` 的判据绑死 sm_120（「不是 cu128 就提示重装」），在 sm_89 上给的是误导建议。
>
> 换机器或换卡，用这条替代：
>
> ```bash
> PYTHONPATH=src python common/check_remote_env.py --model-path models/Qwen3-VL-4B-Instruct
> ```
>
> 它按**实测显存**反推能跑什么，并会主动指出「设备节点不可访问，但驱动已加载」。

## 7. 模型下载命令

模型默认下载到 `models/Qwen3-VL-4B-Instruct/`，HF 缓存放在项目内 `.cache/huggingface`，
不占用系统盘。

> **当前状态：`models/` 是空目录，26 GB 权重尚未下载。** 这是本机跑不了任何真实推理的
> 两个原因之一（另一个是 §6 的 `/dev` 遮蔽）。磁盘实测剩 73 GB，够下。

```bash
# 下载（支持断点续传，已存在文件自动复用）
.venv/bin/python common/download_model.py

# 只校验本地文件是否完整
.venv/bin/python common/download_model.py --check-only

# 使用官方源（默认用 .env 里的镜像 HF_ENDPOINT）
HF_ENDPOINT=https://huggingface.co .venv/bin/python common/download_model.py
```

下载前会检查磁盘余量（<12GB 直接报错退出），下载后按远端文件大小逐项校验。

## 8. 单张图片推理命令

> ⚠️ **本节已失效**：`cli.py` 与 `transcriber.py` 已于 2026-11-19 清空。
> 当前入口是 `scripts/transcribe_local.py`（见 §3.5）。以下内容仅作历史参考。


> **⚠️ 本节及 8.1 / 8.2 的所有命令，在当前这台机器上跑不通。** 缺的不是代码，是三样东西：
>
> | 缺什么 | 现状 |
> | --- | --- |
> | `data/student_answer/` | **整目录不存在**（原始扫描件按设计不入库） |
> | `models/Qwen3-VL-4B-Instruct/` | 空目录，26 GB 权重未下载 |
> | `.venv/` + 可用的 GPU | 没有 venv；`/dev/nvidia*` 被遮蔽，`device_count()==0` |
>
> 命令本身是有效的，适合在「有 `data/` + 有权重 + 拿得到卡」的环境里用。
> 想在当前机器上验证链路，只能走到 §5.1 末尾那四条纯 CPU 命令为止。

```bash
PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe \
    --image "data/student_answer/xxx.jpg"
```

常用参数：

| 参数 | 作用 |
| --- | --- |
| `--max-pixels 3200*28*28` | 视觉 token 预算上限，公式看不清时调高、显存不足时调低 |
| `--min-pixels 256*28*28` | 视觉 token 预算下限，防止小图被过度下采样 |
| `--max-new-tokens 1536` | 最大生成 token 数 |
| `--max-side 2600` | 预处理长边上限（像素）；0 表示不缩放 |
| `--rotate 270` | 顺时针旋转，修正手机横拍且无 EXIF 方向的照片 |
| `--split-pages --pages 3` | 一张图并排拍了多页答题纸时先切页，再逐页识别 |
| `--repetition-penalty 1.05` | 重复惩罚，抑制长公式复读循环（1.0 关闭） |
| `--high-detail` | 使用更强调公式细节的提示词 |
| `--overwrite` | 重跑并覆盖已有结果（默认跳过已完成） |
| `--dry-run` | 只列出待处理图片，不加载模型 |

最小验证（自动扫描 `data/student_answer` 的第一张图）：

```bash
.venv/bin/python eval/smoke_test.py
```

> 本机执行结果：`data/` 不存在 → 无图可扫；`.venv` 也不存在 → 命令本身找不到解释器。

### 8.1 本数据集的实际用法（重要）

`data/student_answer` 里的照片是**一张拍下三张并排答题纸**，横躺拍摄且无 EXIF 方向。
整图直接送模型时，每页只剩约 700px 宽，密集手写必然崩成「整段公式复读」。
实测推荐命令：

```bash
PYTHONPATH=src .venv/bin/python eval/smoke_test.py \
    --device cuda --rotate 270 \
    --split-pages --pages 3 \
    --overwrite
```

处理链路（三层逐级放大有效分辨率）：

1. **旋转**：`--rotate 270` 修正手机横拍（无 EXIF 方向）。
2. **切页**：`--split-pages` 按墨迹分布定位页缝，把并排三页切开。
3. **按行切条**（`--band-mode lines`，默认）：**只在行间空白处下刀**，每条约 430px ≈ 5 行手写。
   均分切段会把一行算式劈成两半、每段行数随机；按空白切则一段就 4~6 行，模型一次刚好抄完。
   实测同一栏（Q19，约 1500 字）：整栏输入 219s / 3072 token 触顶 / 复读 71 遍；
   切条后 **17s / 446 token / 零复读**，且不再出现「图中模糊」「应为」这类旁白。
4. **原生分辨率**：每段按自身像素量申请预算（上限 `--page-max-pixels`，默认约 4.7M 像素），不被整图预算摊薄。
5. **空白条丢弃**：画面没有笔迹时，4B 会把提示词里的示例算式（`2+3=6`）抄一遍；
   `quality.looks_like_prompt_echo()` 命中即判该条作废，版面底部的大片空白不会再污染输出。

其它相关参数：

| 参数 | 作用 |
| --- | --- |
| `--page-max-new-tokens` | 单段最大生成 token（默认 3072） |
| `--only-page N` | 只重跑第 N 页，结果写到 `<stem>_pN`，不覆盖整份结果 |
| `--loop-retry N` | 检测到复读循环后的重试次数（默认 1，0 关闭） |
| `--trim` | 裁掉页面四周空白（默认关闭：实拍光照不均时判据不可靠，平整扫描件可开） |
| `--band-mode lines\|aspect` | 切条策略：`lines` 只在行间空白下刀（默认）；`aspect` 按高宽比均分（旧行为，会把长算式劈开） |
| `--band-height N` | 每条目标高度像素（默认 430 ≈ 5 行）。实测调到 620 对 Q19 略好，但 Q18 那种密排涂改页会复读，不建议全局调大 |
| `--band-min-height N` | 每条最小高度（默认 170，避免切出只有一行的碎片） |

**复读自动兜底**：每次推理后用 `transcription/quality.py` 检查输出是否存在周期性重复
（支持「同一段刷三遍」和「A/B 交替循环」以及近义改写），命中则提高 `repetition_penalty`
并加 `no_repeat_ngram_size=48` 重跑一次，保留更优结果。所有尝试次数与判定结果都写进 JSON。

**结果可信度自查**：JSON 里每页/每段都有 `quality` 字段，`loop_detected: true` 表示该段输出不可信
（模型没读图，在编内容）。批量实验时应先按这个字段筛掉废样本，再谈识别准确率。

### 8.2 扫描版 PDF（清晰度最高，优先用这个）

> **本机现状：PDF 原件不在（`data/` 整个不存在），但 30 张整页渲染图还在**
> `outputs/pdf_pages/StudentPaperScanning/`。所以「逐页渲染」这一步**不用重做**——
> 直接把已渲染的 jpg 当输入即可：
>
> ```bash
> PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe \
>     --image outputs/pdf_pages/StudentPaperScanning/StudentPaperScanning_p002.jpg \
>     --split-pages --pages 3
> ```
>
> 下面的 `--pdf` 命令只在拿到原 PDF 后才可用。另外 `tests/test_pdf_pages.py` 有 5 条
> 因此被 skip（**不是缺 poppler**，`pdftoppm`/`pdfinfo` 本机都装好了）。

`data/student_answer/StudentPaperScanning.pdf` 是 **30 页、约 300dpi 的扫描件**（CamScanner 导出）。
版面同样是「一页三栏」，但每栏约 **1117px** 宽——实拍照片那批只有 640px，正是之前中间栏糊掉的原因。

```bash
# 全部 30 页：先把 PDF 逐页渲染成图片，再按三栏识别
PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe \
    --pdf data/student_answer/StudentPaperScanning.pdf \
    --split-pages --pages 3

# 只试前两页 / 指定页范围
PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe \
    --pdf data/student_answer/StudentPaperScanning.pdf \
    --split-pages --pages 3 --pdf-first 1 --pdf-last 2 --overwrite

# 渲染得更细（扫描件原生约 300dpi，再往上只是插值放大）
PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe \
    --pdf data/student_answer/StudentPaperScanning.pdf --pdf-dpi 400 --split-pages --pages 3
```

| 参数 | 说明 |
| --- | --- |
| `--pdf` | 扫描版 PDF；先渲染成单页图片再走原有链路 |
| `--pdf-dpi` | 渲染分辨率，默认 300（每页约 3509×2480） |
| `--pdf-first` / `--pdf-last` | 只处理指定页范围（1 起，含端点） |

* PDF 光栅化依赖 poppler：`sudo apt install poppler-utils`（提供 `pdftoppm` / `pdfinfo`）。
* 渲染产物落在 `outputs/pdf_pages/<pdf名>/<pdf名>_pNNN.jpg`，**原 PDF 与 data/ 一律不改动**；已渲染的页会复用。
* 扫描件是正向的，**不需要** `--rotate`；每页切三栏后仍会自动纵向分段。
* 分辨率对比：实拍 640px/栏 → 扫描件 1117px/栏，同一道题的公式错误明显减少（见 §10 对照页）。

### 8.3 金标与自动打分（改参数前先看这个）

`references/gold/` 是**人工逐行抄出来的标准转录**（我本人看图抄的，包含学生写错的地方，
认不出的地方写 `[无法辨认]`）。没有它，「改完是变好还是变坏」只能凭感觉。

```bash
.venv/bin/python eval/score_gold.py \
    --pair references/gold/p002_col1_Q17.md outputs/markdown/StudentPaperScanning_p002_lines1.md \
    --pair references/gold/p002_col2_Q18.md outputs/markdown/StudentPaperScanning_p002_lines2.md \
    --pair references/gold/p002_col3_Q19.md outputs/markdown/StudentPaperScanning_p002_lines3.md
```

| 指标 | 含义 |
| --- | --- |
| CER | 归一化字符错误率；>1 说明输出比金标还长，通常是复读或编造 |
| 长度比 | 输出字符数 / 金标字符数；0.8~1.1 = 抄全了但抄错，6 以上 = 跑飞 |
| 行命中 | 金标每行能否在输出里找到相似度 ≥ 0.75 的对应行 |
| 粘连 | 一行里出现两个以上 `=`（跨行算式被缝成一行）的行数 |
| 编造行 | 输出里和金标任何一行都不像的行数 |

**归一化会扣掉「同义记法」**：模型爱写 `\therefore`，人抄金标时直接敲 `∴`；
`\to` / `→`、`\angle` / `∠`、`\le` / `≤` 同理。这类差别不是认错，不归并会把 CER 打虚高。
实测（p002 三栏）归并前后：CER 0.444 / 0.515 / 0.621 → **0.342 / 0.320 / 0.424**，
平均虚高 16 个点，第 3 栏虚高最多。所以**看 CER 之前先确认口径**，否则会去追根本不存在的 bug。

实测（同一张答题卡 p002，Qwen3-VL-4B，口径已含记法归并）：

| 做法 | 第 1 栏 Q17 | 第 2 栏 Q18 | 第 3 栏 Q19 | 耗时（三栏合计） |
| --- | --- | --- | --- | --- |
| 整栏输入 + 参考答案 | — | — | CER 6.11（复读 71 遍触顶） | 383s |
| 整栏输入（无参考） | — | — | CER 4.58（复读触顶） | 219s |
| **按行切条（默认）** | **CER 0.342 / 命中 11-19** | **CER 0.320 / 命中 10-24** | **CER 0.424 / 命中 3-17** | **约 60s** |
| 按行切条（段高 620） | CER 0.318 / 命中 13-19 | CER 5.27（复读崩掉） | — | — |

结论：切条把耗时压到 1/4、把复读清零、把 CER 从 4.58 拉到 0.32~0.42；
段高再往上调（620）对个别栏更好但整体不稳，所以默认值停在 430。

> 这 3 栏是同一张答题卡，样本量太小，±0.1 的差别分不清是改好还是改坏。
> 要拿它做决策，金标至少得扩到跨学生的 30 个带以上。

### 8.4 微调（LoRA）：把「改写」这个行为摁回去

**为什么动微调。** 把 p002 的 537 个错字按「连续错几个」归类后：只有 22% 是局部认错
（`a`→`q`、撇号丢），**78% 是整段崩塌**——`f(x) 在 R 上单调增` 被写成 `且在区间内`、
`f(x) 无最值` 被写成 `f(九)天相恒`。这说明模型不是看不清，是**在用数学先验改写卷子**。
这类「行为」问题正是 SFT 擅长的；而字形那 22% 被扫描件分辨率卡死（原生 305 ppi），微调修不动。

**数据。** 30 份答题卡是**30 个不同学生写同一份卷子**，所以只能按学生切分：

| | 来源 | 条数 | 说明 |
| --- | --- | --- | --- |
| 训练 | p002~p009（8 名学生） | 13 个带 | 每带 4~8 行手写 |
| 评测 | p010~p013（4 名学生） | 5 个带 | 完全没见过的人和笔迹 |

金标由「模型先出稿 + 人工逐条核对」产出，落在 `outputs/dataset/gold/*.json`。
三类带**主动丢弃**：选择题涂卡表格（印刷体、无手写信号）、CamScanner 水印页、
以及连人也要靠猜的连笔涂抹段——脏标签教出来的只会是脏输出。

**配置。** LoRA r=16/α=32 只挂在语言层（504 个张量、33.0M 参数，占全量 0.74%）；
**视觉塔 0.42B 一个都没动**（要修的是「改写」这个行为，不是「视力」）。
bf16、batch=1、梯度累积 4、lr 5e-5、30 轮，峰值显存 13.6 GB，单轮训练 15.9 分钟。

```bash
# 1) 切带（按学生划分 train/eval）
.venv/bin/python train/build_dataset.py --pages 2-13 --per-column 1
# 2) 链路自检：4 条能否背下来
.venv/bin/python train/train_lora.py --overfit 4 --epochs 24 --accum 1 --lr 2e-4 --out models/lora_overfit
# 3) 正式训练（同一配置跑两次，用来看随机种子带来的抖动）
.venv/bin/python train/train_lora.py --epochs 30 --lr 5e-5 --accum 4 --out models/lora_v1
.venv/bin/python train/train_lora.py --epochs 30 --lr 5e-5 --accum 4 --out models/lora_v2
# 4) 留出学生上评测 + 生成四栏对照页
.venv/bin/python eval/eval_lora.py --adapter models/lora_v1 --name v1
.venv/bin/python eval/eval_lora.py --adapter models/lora_v2 --name v2
.venv/bin/python eval/lora_report.py --split eval --name v1
```

**结果（留出学生 p010~p013，5 个带，两版是同一配置的两次独立训练）：**

| 指标 | 基座 4B | LoRA 第一次 | LoRA 第二次 |
| --- | --- | --- | --- |
| 平均 CER | 4.274 | **0.158** | **0.189** |
| —— 剔除一次复读跑飞后 | 0.261 | 0.158 | 0.189 |
| 行命中率 | 76.5% | 94.1% | 94.1% |
| 编造行合计 | 9 | **0** | 1 |
| 单条平均耗时 | 13.9s | 3.5s | 3.4s |

最直接的证据是**复读和编造消失**：基座在 `p011_c2_b02` 上把 `x=-\frac{1}{2} 时代入 x^2+x`
复读了 50 多遍、跑满 1024 token（1425 字符）；LoRA 在同样输入上只输出 107 字符就收住了。
训练集 13 条全部复现（CER 0.000）——这是过拟合，也正是「链路是对的」的证明。

**两次同配置差 0.031 个 CER**，这是一条重要信息：n=5 的评测集上，
「0.158 比 0.189 好」这种话是没有意义的，两者的差距落在随机种子的抖动范围内。
以后再加任何改进，改善幅度必须明显超过 0.03 才算数。

**必须说清的局限：**

1. **n=5，只有 3 个学生**真的带金标。0.261 → 0.16 这个量级可信，小数点后第二位不可信。
2. 有一条**稳定变差**：`p010_c1_b03` 0.092 → 0.126~0.138（把 `-ax^2-6x+4a` 写成 `-ax^2-6x-4a`）。
3. **换卷子/换学校未验证**。数据全是唐山这一份期中卷，模型可能学到了「这份卷子的句式」。
   目前能说的只是「同一份卷子、换一个没见过的学生，行为变稳了」。
4. 13 条样本远不够「学会一类手写」，只够「摁住一种坏习惯」。
5. 适配器 127 MB（33M 参数按 fp32 存）——比 r=16 的直觉值大，因为 LoRA 权重是 fp32 保存的。

**用法：** 基座权重始终是官方原始文件，适配器是独立目录，可以随时摘掉：

```bash
PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe --dir data/student_answer \
    --adapter models/lora_v1
```

### 8.5 语义反推：用上下文补难认的字（探索中，未接入主链路）

与「扩标注」并行的另一条路线。完整证据与实验设计见
[`docs/semantic_inference.md`](docs/semantic_inference.md)，这里只放结论：

* **入口缺失。** 497 块草稿里只有 4 块（0.8%）输出 `[无法辨认]`——模型几乎不承认看不清，
  它给的是自信的错答案。没有不确定性信号，就没有「反推」的触发点。
* **现有评测不够用。** 18 条金标里 13 条在训练页上（LoRA CER = 0.000，是记忆），
  真正独立可用的只有 **5 块 / 342 字**。要做这个方向，最小代价是把 **p010–p013 共 68 块**
  补上（是 338 块的 1/5）。
* **边界写死了：上下文只能排除候选，不能产生候选。** 实现为 `[[首选|次选]]` 显式候选标记，
  解析成「正文 + 审计记录」，提供 `strict`（零推断）对照。

```bash
# 四配置析因基准（baseline / reference / semantic / semantic_ref）
python eval/bench_semantic.py --dry-run --pages 2      # 不需要 GPU
.venv/bin/python eval/bench_semantic.py --pages 2      # 72 次推理
```

评判标准不是 CER，是**改坏率**：`baseline` 已读对的字符被改掉多少。参照线 **0.4%**
（已用基座 ↔ LoRA 的现有产物校准，见 `docs/semantic_inference.md` §1.5）。

> **单机方案下的优先级变化**：这套实验的动机是「评测集只有 342 字，改进测不出来」。
> 换成 `Mask_Data` 后能拿到 100 人留出集，**这个动机被削弱了**。
> 建议先按 [`docs/single_machine_plan.md`](docs/single_machine_plan.md) 跑出大规模基线，
> 再回头看语义反推值不值得做。

### 8.6 【已归档】远程推理：本机没显卡也能跑完整链路

> **本节不再执行。** 单机方案里推理就在本机，不需要 HTTP 服务。
> 代码 `common/serve_api.py` 与 `tests/test_remote.py`（15 条）保留但不动。
> 原文见存档：[`docs/remote_inference.md`](docs/remote_inference.md)。

原方案的分工是「本地做切页切条、远程只做 `generate`」，客户端和服务端都只用标准库。
这套设计本身没问题，只是**在单机方案下完全是多余的中间层**——多一跳网络只会变慢。

唯一仍有参考价值的部分：它记录的「`/dev` 被 tmpfs 遮蔽」的判定方法，
现在收进了 [`docs/local_machine.md`](docs/local_machine.md) §3。

### 8.7 【已生效，但结论变了】本机就是 4090 + Ubuntu 20.04

> 原节标题是「算力机换成 4090 48G 时要注意的」，写的是**另一台机器**。
> 现在这台就是 4090，所以三条注意事项从「注意事项」变成了「本机事实」：

1. **别装 cu130。** ✅ 有效 —— 4090 是 **sm_89（Ada）**，不是 sm_120。
   本机用 `pip install torch --index-url https://download.pytorch.org/whl/cu121`。
2. **Python 3.8 是硬阻塞。** ✅ 有效且**已实测确认** —— 本机 `/usr/bin/python3` 是
   **3.8.10**，`transformers 4.57.6` 要求 ≥3.9。必须 `uv venv --python 3.11`（uv 已装）。
3. **「48G 该先跑 8B」** ❌ **这条不成立** —— 显存容量本机未实测，可能是公版 24GB；
   且单机方案下 8B 的优先级被降低（理由见 `single_machine_plan.md` §6.3）。

完整执行流程已合并进 [`docs/single_machine_plan.md`](docs/single_machine_plan.md)。
原文档 [`docs/remote_4090_2004.md`](docs/remote_4090_2004.md) 归档为历史，
其中 sm_89 判断、Python 3.8 阻塞、`/tmp` 只有 10MB 三条仍然有效。

### 8.8 复现旧数字（不换模型）

> **单机方案下这是优先级最低的一节。** 它要复现的是 A 机（5060 Ti）的 CER，
> 本机是 4090，跑出来本来就会有差异。先做 `single_machine_plan.md` 的第 3~5 步。

完整手册见 [`docs/reproduce.md`](docs/reproduce.md)。核心事实三条：

1. **推理复现是确定的，已实证。** `preds_eval_base_v1.json` 与 `preds_eval_base_v2.json`
   是同一基座跑两次的结果，**5 块原文逐字相同（0 字差异）**。
   而 LoRA v1 vs v2（不同次训练）原文差 0~13 字。
   → **不确定性全部来自训练，不来自推理。**
2. **训练复现只能是定性的。** `train_lora.py` 原本没有任何 seed，这正是 §8.4
   「两次同配置差 0.031」的根因。已补 `--seed` / `--deterministic`。
   而且原始 `lora_v1` 适配器不入库，**要定量复现必须先有那份 127MB 的备份**。
3. **先做自洽性核对，不用 GPU。** 它会验证基准数据本身是否一致，
   避免拿一份错基准去验收：

```bash
python eval/verify_reproduce.py --self-check
```

验收时的容差不是拍的：CER ±0.02（依据 §8.4 自述的 0.031 训练抖动），
原文相似度 ≥0.98 **或**编辑距离 ≤2 字（最短留出块只有 36 字符，
纯比例判定会把 1 个字符翻转判成失败）。跑飞块不参与均值判定。

## 9. 人工校对：两份可编辑的 Markdown 文档

> ⚠️ **本节已失效**：相关的标注流程待重做。


> **标注同学请直接看 [`ANNOTATION.md`](ANNOTATION.md)** —— 那是给你们的版本，不含开发细节。
> 本节是维护者视角：讲这些文档是怎么生成出来的、改完怎么收回。
>
> **单机方案下的优先级调整（2026-11-18）**：下面这 338 块基于 30 份唐山卷，
> 目标是「把 CER 从 0.16 再往下压一点」。换成 `Mask_Data` 后，更急的是**先把规模跑起来、
> 建立 100 人留出评测集**，而不是继续精修这 338 块。
> 338 块仍然有效（`gold.json` 里的 18 条是唯一的历史基准），但**不要再往里投入人力**，
> 除非大规模基线已经跑通。理由见 [`docs/single_machine_plan.md`](docs/single_machine_plan.md) §3.2。

微调的天花板是金标数量，而金标只能靠人看图改。脚本把 30 份答题卡切成 497 个
「模型实际看到的」小块，**按版面位置分成两份 Markdown**（不是随机分，也不是按学生分）：

| 文件 | 负责版面 | 题目范围 | 块数 | 字数 | 占比 |
| --- | --- | --- | --- | --- | --- |
| `校对_A_第1人.md` | 第 1 栏 + 第 2 栏 | Q15 / Q16 / Q17 / Q18 | 224 | 30.9k | 68% |
| `校对_B_第2人.md` | 第 3 栏 | Q19（导数压轴） | 114 | 14.6k | 32% |

按字数算约 7:3。**用字数而不是块数配平**：第 1 栏切得碎、块多但每块短，
校对的工作量正比于字数。

```bash
# 1) 切块 + 用 LoRA 打草稿（497 块，约 30 分钟）
.venv/bin/python train/build_dataset.py --pages 2-31 --per-column 0   # -> manifest_all.json
.venv/bin/python train/build_dataset.py --draft --manifest manifest_all.json --adapter models/lora_v1

# 2) 生成两份 Markdown
.venv/bin/python train/make_gold_docs.py

# 3) 两个人改完把 .md 发回，导入金标（自动备份 gold.json）
.venv/bin/python train/import_gold_md.py outputs/gold_docs/*.md --dry-run   # 先看统计
.venv/bin/python train/import_gold_md.py outputs/gold_docs/*.md
```

文档长这样（`outputs/gold_docs/`，用 Typora / Obsidian / VS Code 预览都行）：

```markdown
<!--block p002_c3_b01-->
### p002_c3_b01 ｜ 第 3 栏 · 第 1 段

![p002_c3_b01](../dataset/images/p002_c3_b01.jpg)

19(17分)

① $f'(x)=3e^x-a$

当 $f'(x)=0$ 时 $3e^x=a$ ∴ $x=\ln\dfrac{a}{3}$

<!--end-->
```

约定三条：

* 图上一块、文字一块，对着改；**没动过的块 = 确认原样**，所以导入时会一并收进金标；
* 正文写 `[空白]` 的块会被丢掉（水印/纸边误切），写 `[无法辨认]` 的会保留；
* 不要删改 `<!--block ...-->` 与 `<!--end-->` 两行标记，脚本靠它认块；
  正文里即使出现 `#`、`*` 之类的符号也不影响解析。

生成前已自动剔掉三类不产生手写信号的块：印刷涂卡表格（13 块）、模型判定为空白的水印/纸边
（128 块）、此前已人工校对过的（18 块），剩 **338 块**待校对。

## 10. 对照校对页（原图 ↔ 标准输出）

> ⚠️ **本节已失效**：`report/` 模块已于 2026-11-19 清空。



**每张图转录完成后会自动生成一份离线 HTML 对照页**：左栏原图、右栏转录输出，逐页对照校对。
不用额外命令，也不需要联网（KaTeX 字体与脚本随报告一起落盘）。

```
outputs/compare/
├── index.html          # 全部结果索引：缩略图 + 耗时 / 显存 / 状态标记
├── <stem>.html         # 单张对照页
├── _index.json         # 索引缓存（增量更新）
├── preview/            # 摆正后的预览图与缩略图（派生文件，不动 data/）
└── assets/             # KaTeX + 样式 + 脚本
```

```bash
# 只重建对照页（不加载模型，秒级完成）
PYTHONPATH=src .venv/bin/python -m paper_mark.cli report

# 忽略缓存，全部重新渲染
PYTHONPATH=src .venv/bin/python -m paper_mark.cli report --force

# 转录时不生成对照页
PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe \
    --dir data/student_answer --rotate 270 --split-pages --pages 3 --no-report
```

**左栏（原图）**

* 按 JSON 里的 `rotate_clockwise` 摆正后显示，原始文件只读不改；
* 虚线框是分页边界（坐标取自 JSON 的 `pages[].box`，用百分比定位，缩放不跑偏）；
  点框跳到右侧对应页，滚动右侧时左侧自动高亮当前页；
* 点图片开灯箱放大，右上角「原始文件」直达原图。

**右栏（标准输出）**

* 顶部元数据：模型 / 耗时 / 峰值显存 / 输出 token / 结束方式 / 分页分带；
* 每个 `pages[]` 一张卡片，KaTeX 渲染公式，可切「源码」看原始 Markdown；
* 页宽低于可读下限（900px）、检测到复读、生成触顶时，顶部给出明显提示；
* 结尾提供 `.md` / `.json` 的直接链接。

> 渲染顺序是「先摘出 `$...$` / `$$...$$` → 转 Markdown → 回填公式 → 交给 KaTeX」，
> 因此 `\frac`、`_`、`\begin{array}` 不会被 Markdown 语法吃掉；模型输出里的 HTML 标签会被实体化，不会被执行。

## 11. 批量推理命令

> ⚠️ **本节已失效**：批处理编排已清空。


> **单机方案的主数据源是 `../Mask_Data/`，不是 `data/`（后者在本机不存在）。**
> 但 `Mask_Data` 的目录结构是「科目/科目_masked/<学生标号>/页.jpg」，与 `--dir` 期望的
> 平铺结构不同，先用 `train/import_maskdata.py` 转换（会建软链并输出清单）：
>
> ```bash
> python train/import_maskdata.py --subject Math --out outputs/dataset_math
> PYTHONPATH=src python -m paper_mark.cli transcribe \
>     --dir outputs/dataset_math/images --recursive --split-pages --pages 3
> ```
>
> **注意英语/化学是单栏版面，不加 `--split-pages`**（脚本跑完会打印该用哪套参数）。
> 下面命令里的 `data/student_answer` 保留原样，只是路径口径变了。

```bash
# 整个目录（默认跳过已完成的图片，单张失败不中断）
PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe \
    --dir data/student_answer

# 指定输出目录 + 限制数量 + 切页
PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe \
    --dir data/student_answer --out-dir outputs/exp1 \
    --rotate 270 --split-pages --pages 3 --limit 5

# 递归扫描，全部重跑
PYTHONPATH=src .venv/bin/python -m paper_mark.cli transcribe \
    --dir data --recursive --overwrite
```

批量处理时模型**只加载一次**、始终保持常驻，逐张串行推理（不并行，保证显存与可复现性）。

**全量跑之前必须验证两件事**（单机方案算力预算是天级，中断代价大）：

1. **跳过逻辑真的生效**——先 `--limit 20` 跑一遍，再用同样的命令跑第二遍，看是否全部 skipped；
2. **单张耗时是真的**——跑 20 张记总时间，除以张数，再去乘算力预算表（§5.1 的 3.5s/带 是外推值）。

```bash
# 实测单张耗时的最小实验
time PYTHONPATH=src python -m paper_mark.cli transcribe \
    --dir outputs/dataset_math/images --limit 20 --out-dir outputs/calib
```

## 12. Gradio 界面启动命令

> ⚠️ **本节已失效**：`app.py` 已于 2026-11-19 清空。


```bash
.venv/bin/python app.py
# 或指定端口 / 对外开放 / 换图片目录
.venv/bin/python app.py --server-port 7861 --server-name 0.0.0.0
.venv/bin/python app.py --share
```

> `--server-name 0.0.0.0` 只在需要从别的机器访问时才用。单机方案下用默认的 `127.0.0.1`
> 就够，**而且更安全**——这份界面能直接读 `Mask_Data` 里的真实学生件。

界面包含：左侧原图（可直接从 `data/student_answer` 下拉选择）、右侧 LaTeX 渲染结果、
运行信息（模型名 / 耗时 / 显存峰值 / token 数）、原始 Markdown 文本、保存到 `outputs/`、Markdown 下载。

首次点击「开始识别」时才加载模型（约数十秒），之后复用同一实例。

## 13. 项目目录说明

标注 `[忽略]` 的路径被 `.gitignore` 排除（体积大、可重生成、或含个人信息），
其余入库，整仓约 **58 MB / 693 个文件**。规则细节见 §18。

### 13.0 当前这份拷贝的实际情况（与下面的树有出入）

实测（2026-11-18）：

| 路径 | 下面的树怎么写 | **实际** |
| --- | --- | --- |
| `data/` | 存在，含 paper / student_answer | **不存在** |
| `models/` | 含 26 GB 权重 | **空目录** |
| `.venv/` | — | **不存在** |
| `.git/` | — | **不存在**（不是 git 仓库） |
| `outputs/pdf_pages/` | 30 张 | 30 张 ✅ |
| `outputs/dataset/images/` | 500 张 | 500 张 ✅ |
| `outputs/gold_docs/` | 224 + 114 块 | 338 块 ✅ |
| `outputs/dataset/gold.json` | 18 条 | 18 条 ✅ |

此外这套工作区**多出一个 `Mask_Data/`**，位于仓库同级目录（`../Mask_Data/`），
下面的树里没有它，README 其它章节也没提过——见 §13.1。

### 13.1 `Mask_Data/`：单机方案的主数据源

```
../Mask_Data/                    ← 仓库同级目录，不在 paper_mark-main 里面
├── Math/     数学卷/答案 PDF + 数学.xlsx（评分表）+ Math_masked/（1120 名学生 × 2 页）
├── Chinese/  语文  （1122 名）
├── English/  英语  （1122 名）
├── Physics/  物理  （807 名）
└── Chemistry/化学  （807 名）
```

实测数据（2026-11-18）：

| 项 | 值 |
| --- | --- |
| 学生总数 | **4,978**（数学 1120 / 语文 1122 / 英语 1122 / 物理 807 / 化学 807） |
| 图片总数 | **9,956 张**（每生 2 页） |
| 单页尺寸 | **2199×1555**（横向三栏标准答题卡，每栏约 733px） |
| 英语特殊 | 1099×1555（半宽），切三栏后每栏仅约 366px，**可能不够**，须先验证 |
| 学生信息 | **已打码**（`_masked` 就是这个意思） |
| 逐题得分 | **有**，`*.xlsx`（数学实测 1122 行 × 19 题） |

* 卷子来源：**「2611 高二杭州含周边」**，与本文档通篇使用的「唐山期中 30 份」不是同一批；
* 版面已确认：标准三栏答题卡，印刷框清晰，**方向正常，不需要 `--rotate`**；
* 命名：`<科目>_masked/<学生标号>/<科目>原卷扫描_第N页.jpg`。

**用途定位（2026-11-18 决策）**：从本日起它是**单机方案的主数据源**，理由有三条：
① 1120 个数学学生能支撑 100 人留出评测集，解掉旧方案「只有 5 块/342 字」的死结；
② 数据本来就在本机，零传输、不出本机，没有隐私外流；
③ 扫描件质量（733px/栏、印刷框清晰）优于原来的手机实拍（640px/栏）。

**仍未解决**：`*.xlsx` 的逐题得分撞上 §2/§17「不做评分」的边界。
两条路的取舍见 [`docs/single_machine_plan.md`](docs/single_machine_plan.md) §3.3。

> **注意**：`Mask_Data/` 不在 `.gitignore` 里（它出现时这个仓库还没纳管它）。
> 如果要 `git init`，**先加一行 `Mask_Data/`**，否则会把近 1 万张真实学生件扫进版本库。

```
paper_mark-main/
├── ../Mask_Data/                # [忽略] 单机方案的主数据源：5 科 9956 张扫描件 + 5 份评分表
│   ├── Math/                    #   数学卷/答案 PDF + 数学.xlsx + Math_masked/（1120 人）
│   ├── Chinese/  English/       #   语文 1122 / 英语 1122
│   └── Physics/  Chemistry/     #   物理 807 / 化学 807
├── data/                        # [忽略] 旧方案的原始件（本机不存在，历史数据）
│   ├── paper/                   #   试卷原题
│   └── student_answer/          #   学生作答（旧实验用，本机无）
├── models/                      # [忽略] 26 GB 官方权重，README §7 有下载命令（当前为空）
│   └── Qwen3-VL-4B-Instruct/
├── src/paper_mark/              # 3405 行
│   ├── config.py                # 路径、模型标识、推理默认参数（110 行）
│   ├── crop/                    # 分块 + 标注（零依赖，已冻结 v2.0）
│   │   ├── __init__.py          # 按坐标表直接切片，零检测、零模型
│   │   ├── stitch.py            # 跨页题上下两片合并
│   │   ├── verify.py            # 页清单、覆盖率检查
│   │   └── tools/               # 坐标表生成、整卷图、块图、指纹校验
│   ├── choice/                  # 选择题识别（零依赖，已冻结 v1.4，五科）
│   ├── filling/                 # 填空题转录（VLM + JSON，已冻结 v1.0）
│   │   ├── __init__.py          # read / read_card：截图 + 版面 → 选项数组
│   │   ├── tests/               # 判据单测（合成图，17 项）
│   │   └── tools/               # 指纹校验
│   ├── vlm/                     # 模型加载与推理（961 行）
│   │   ├── model_loader.py      # 本地加载、设备/精度解析、显存诊断
│   │   ├── inference.py         # 本地推理主循环
│   │   ├── remote.py            # 远程 HTTP 后端，与本地同协议
│   │   ├── adapter.py           # LoRA 适配器挂载
│   │   ├── fileinfo.py          # 文件大小工具（从已删的 utils 内联）
│   │   └── prompts.py           # 兜底默认 prompt（不含业务内容）
│   └── transcription/           # 接缝（292 行）
│       └── local_pipeline.py    # transcribe_blocks：块 → 文本，只管分派
├── scripts/
│   ├── transcribe_local.py      # 最小可跑链路（参考实现）
│   ├── export_blocks.py         # 每块导出成独立 PNG + manifest
│   ├── freeze_module.py         # 冻结一个模块（打 tag + 记版本）
│   ├── freeze_template.py       # 指纹工具的模板（自包含）
│   └── vlm_bridge.py            # 远程 VLM 的 HTTP 桥接
├── tests/                       # 顶层集成测试（接缝 / omr 真实数据闭环 / vlm remote）
├── docs/                        # 架构、模块流程、VLM 部署实测、历史结论
├── assets/                      # 旧对照页用的 CSS/JS（report 模块已清空，暂留）
├── outputs/                     # [全部忽略] 派生物，可随时重生成
│   ├── template_sheets/         # 整卷图、单页图、块拼图
│   ├── blocks/                  # 每块独立 PNG + manifest.json
│   ├── local/                   # 最小链路的转录结果 JSON + MD
│   └── ...                      # 其余为历史产物
├── configs/
│   ├── question_map.json        # 五科 41 块坐标表 v3.4（标注核心数据）
│   └── modules.lock.json        # 各模块版本组合
```

## 14. 输出结果说明

> ⚠️ **本节描述的是旧输出目录**。当前输出在 `outputs/local/`、
> `outputs/blocks/`、`outputs/template_sheets/`（见 §3.5）。


输入 `data/student_answer/Weixin Image_xxx.jpg` →

* `outputs/markdown/Weixin_Image_xxx.md`：模型转录正文（纯 Markdown + LaTeX，无任何附加说明）；
* `outputs/json/Weixin_Image_xxx.json`：实验元数据；
* `outputs/compare/Weixin_Image_xxx.html`：**原图 ↔ 标准输出 对照页**（自动生成，见 §10）。

扫描 PDF 输入时 `stem` 形如 `StudentPaperScanning_p003`，三个产物一一对应；
PDF 渲染出的单页图片放在 `outputs/pdf_pages/<pdf名>/`。

```json
{
  "image_path": "data/student_answer/Weixin Image_xxx.jpg",
  "image_name": "Weixin Image_xxx.jpg",
  "output_stem": "Weixin_Image_xxx",
  "model": "Qwen3-VL-4B-Instruct",
  "model_path": "models/Qwen3-VL-4B-Instruct",
  "transcription": "……（模型原文，未做任何改写）",
  "inference_time_seconds": 0.0,
  "peak_gpu_memory_mb": 0,
  "status": "success",
  "loop_detected": false,
  "truncated": false,
  "page_count": 3,
  "generation_config": {
    "max_new_tokens": 3072, "do_sample": false, "num_beams": 1,
    "repetition_penalty": 1.05, "band_split": true,
    "page_max_pixels": 4704000, "trim_background": false
  },
  "prompt_tokens": 0,
  "output_tokens": 0,
  "device": "cuda:0",
  "dtype": "bfloat16",
  "image_processing": { "original_size": [0, 0], "processed_size": [0, 0], "scale": 1.0 },
  "created_at": "2026-11-17T20:00:00+08:00"
}
```

切页模式下还会多出 `pages[]`，每页里有 `bands[]`（纵向分段的证据）和可信度标记：

```json
"pages": [{
  "page": 1, "box": [0, 0, 1392, 3072], "size": [1392, 3072],
  "band_count": 2, "pixel_budget": 2202144,
  "quality": {"loop_detected": false, "max_block_repeat": 1, "duplicate_line_ratio": 0.0},
  "bands": [{
    "band": 1, "size": [1392, 1582], "pixel_budget": 2202144,
    "output_tokens": 193, "finish_reason": "eos", "truncated": false,
    "attempts": [{"attempt": 1, "repetition_penalty": 1.05, "no_repeat_ngram_size": 0,
                  "loop_detected": false, "max_block_repeat": 1}]
  }]
}]
```

* `quality.loop_detected = true` 表示这一段输出是退化产物（模型在编），该页不可用于后续评分。
* `attempts` 记录了每次尝试的解码参数与判定，便于复现「为什么重试了」。
* 文件命名保留原始图片名（空格转下划线）；同名不同扩展名会自动加 `__jpg` / `__png` 后缀，不会互相覆盖。
* 失败任务写出 `<stem>.error.json`，其中 `"transcription": null`，**不会生成任何伪造内容**。
* 所有数值均来自真实推理，不使用示例值。

## 15. 常见错误与解决方式

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `torch.cuda.is_available() == False` | 驱动异常、容器未挂载 `/dev/nvidia*`、或装了 CPU 版 torch | `nvidia-smi` 确认驱动；确认 `/dev/nvidiactl` 存在；重装 `cu128` 以上构建 |
| `CUDA initialization ... Error 304` | 进程所在的容器/沙箱缺少 CUDA 需要的系统调用或设备权限 | 在宿主机普通终端运行同一命令；或给容器加 `--gpus all` |
| `ModelLoadError: 本地模型文件不完整` | 下载中断 | 重跑 `common/download_model.py`（断点续传） |
| `CUDA out of memory` | 视觉 token 或输出过长 | 降 `--max-pixels 1600*28*28`、`--max-new-tokens 1024`；先关掉占显存的程序 |
| `ImportError: Qwen3VLForConditionalGeneration` | transformers 版本过低 | `pip install "transformers==4.57.6"` |
| 公式细节糊成一团 | 视觉 token 预算不足 | 调高 `--max-pixels`、`--max-side`，配合 `--high-detail` |
| 整段公式反复输出（复读） | 每页字迹分到的视觉 patch 太稀疏；贪心解码陷入循环 | 开 `--split-pages`（默认开单页纵向分段）；确认 JSON 里 `band_count ≥ 2`；保留 `--repetition-penalty 1.05` |
| 输出里出现「注：以上内容可能存在笔误」之类说明 | 模型退化后的自由发挥 | 该段 `quality.loop_detected` 通常为 true，应视为废样本 |
| `int() argument must be ... NoneType` | 上层把可选参数传成了 `None` | 已在 `_run_with_retry` 兜底；如仍出现请贴日志 |
| 切页切歪了 | 页间无明显空隙，按等分处理 | 用 `--pages` 指定实际页数；页数正确时等分通常够用 |
| 输出被截断在公式中间 | 触顶 `max_new_tokens` | JSON 里 `truncated: true`；调高 `--max-new-tokens` |
| 输出被 ```markdown 包裹 | 模型习惯 | 已在 `formatter.clean_model_output` 自动去除（不改正文） |
| 下载卡住或 502 | 网络/镜像问题 | `HF_ENDPOINT=https://hf-mirror.com`（默认）或换官方源重试 |

**当前这台机器（C 机）会额外撞上的四条**——都不是代码问题：

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `nvidia-smi: couldn't communicate with the NVIDIA driver`，但 `/proc/driver/nvidia` 有内容 | `/dev` 被 10MB tmpfs 覆盖，`/dev/nvidia0` 不可见 | **不是驱动坏**。换到普通终端跑；或走 `docs/remote_inference.md` |
| `/usr/bin/python3 -m venv` 建好环境后 `pip install transformers` 报 `No matching distribution` | 系统 Python **3.8.10**，而 `transformers 4.57.6` 要求 `>=3.9` | 用 `uv venv --python 3.11`（uv 已装），见 §5.1 |
| `pip install torch` 卡死 / `No space left on device` | `/tmp` 是 **10 MB** 的 tmpfs | `export TMPDIR=$PWD/.cache/tmp && mkdir -p "$TMPDIR"` |
| `pip install torch ... cu128` 装完 `device_count()` 仍是 0 | 4090 是 **sm_89**，cu128/cu130 不是必须的；且新版 wheel 对 glibc 2.31 更挑剔 | 改用 `--index-url .../cu121`，见 §5.1 |

## 16. 测试

```bash
.venv/bin/pytest -q tests
```

> **本机没有 `.venv`，且 `/usr/bin/python3` 是 3.8。** 已实测可用的是 anaconda 那套：
>
> ```bash
> export PYTHONPATH=src
> /home/lc/anaconda3/bin/python3 -m pytest -q tests
> # 实测：118 passed, 5 skipped in 8.88s
> ```
>
> 5 条 skip 全部来自 `tests/test_pdf_pages.py`，原因是「缺少样例扫描 PDF」（`data/` 不存在），
> **不是缺 poppler**。

单元测试覆盖：图片扫描与命名去重、输出清洗、提示词完整性、图片预处理、切页与分带、
复读检测、CLI 参数解析、Markdown+LaTeX 渲染（数学片段不被吃掉 / HTML 标签被实体化）、
对照页与索引生成、PDF 拆页（缺 poppler 或样例 PDF 时自动跳过）、
按行切条（切点必须落在行间空白）、空白片段判定、候选标记解析、远程推理契约、
Mask_Data 转换（按学生切分 / 分层抽样 / 软链命名唯一 / 版面映射）。共 **118 条**。
这些测试**不需要 GPU 和模型**，可在任何机器上运行。

## 17. 本阶段边界

* **不自动纠正学生错误**，不生成评分或批改意见；
* 不输出题目坐标、步骤边界、置信度（留待第二阶段）；
* 交付推理一律用**官方 BF16 权重、本地推理**，不使用商业 API / Ollama / 第三方量化权重；
* 不做全参数训练。

> **与最初规格的两处偏离（已执行，记录在此以免误读）**
>
> 1. 原规格写「不训练、不微调」，第 8.4 节做了 **LoRA 微调**——因为实测 78% 的错误
>    不是「看不清」而是「在改写」，属于行为问题，提示词压不住。折中方案：只训练语言层的
>    33M 旁路（占 0.74%），视觉塔与基座权重都不动，适配器是独立目录，随时可摘。
> 2. 原规格写「只做人工观察、不做量化评测」，第 8.3 节建了金标并引入 **CER / 行命中 /
>    编造行** 三项硬指标——因为「改完是变好还是变坏」靠眼睛分不清，实测发现口径问题
>    曾让 CER 虚高 16 个点（见 8.3）。
>
> 8B 模型（16.3 GB bf16）超出 16GB 卡的显存，**在 A/B 机上未启用**；如要启用需 4-bit 量化或
> CPU 卸载，两者都会改变交付形态，暂不做。
>
> **但在 C 机（4090）上这条限制是否还存在，取决于实际显存**：公版 24GB 时 8B 推理（约 22GB）
> 勉强可跑，改装 48GB 则宽裕。**显存容量本会话测不出来**（`nvidia-smi` 打不开设备），
> 必须先确认再谈做不做这个实验。见 [`docs/local_machine.md`](docs/local_machine.md) §4。

> **与 `Mask_Data/` 的冲突（未解决，仅记录）**：上面写「不生成评分」，但 `../Mask_Data/`
> 里已有 5 科的**逐题得分表**（数学 1122 人 × 19 题）。如果下一阶段要往判分走，
> 这四条边界需要重写，而不是加一条脚注。见 §13.1。

## 18. 仓库与协作（GitHub）

> **当前状态（2026-11-19）：已就地初始化并推送。**
> 远端 `git@github.com:MatthewJiang2006/Paper_Recognition.git`（private），
> 两个分支：`main`（完整工程，759 个文件 / 59 MB）与 `crop-v1`（分块孤儿分支，20 个文件 / 450 KB），
> 外加不可变 tag `crop-v1.0`。
>
> 之前那份「拷贝出来的、没有 `.git` 的工作目录」已经不存在了。原有文件全部保留，
> 只是现在有了版本记录：`git log` 有初始提交，`git diff` 能看到改动。
>
> 首次提交用的命令（供其他机器复现）：
>
> ```bash
> git init -q && git symbolic-ref HEAD refs/heads/main   # git 2.25 不支持 init -b
> git add -A && git commit -m "初始化：PaperMark 试卷转录工程"
> ```
>
> 注意 `git init -b main` 在本机的 git 2.25.1 上会报「未知开关 b」，用上面的写法。

### 18.1 入库什么、不入库什么

原则：**代码、文档、标注用的图入库；模型权重、虚拟环境、真实学生原件出库。**

| 入库（约 58 MB） | 为什么 |
| --- | --- |
| `src/`、`train/`、`eval/`、`common/`、`tests/`、`assets/`、`references/` | 代码与文档 |
| `outputs/gold_docs/*.md` | 两份标注文档，队友的工作对象 |
| `outputs/dataset/images/*.jpg`（500 张） | 标注文档用相对路径引用，缺了标注做不了 |
| `outputs/pdf_pages/**/*.jpg`（30 张） | 文档里「看整页原图」的链接目标 |
| `outputs/dataset/*.json` | manifest / gold / 草稿，回读金标要用 |

| 不入库 | 原因 |
| --- | --- |
| `models/`（26 GB） | 权重太大；§7 有下载命令，队友不需要 |
| `.venv/`（651 MB） | 每人本机自建 |
| `data/`（44 MB） | **真实学生扫描件，含姓名**，只留本机 |
| `outputs/{markdown,json,logs,compare,compare_test}` | 派生物，随时可重建 |
| `outputs/{template_sheets,blocks_preview}`（PNG） | 模板核对图，`crop/tools/make_paper_sheet.py` 能重出；进历史就永久占体积 |
| `outputs/{omr,vlm_local}` | OMR 验证日志、本地调试输出 |
| `.env`、`.cache/`、`.workbuddy/`、`.Trash-*` | 本地状态 |
| `../Mask_Data/` | 另一批真实学生件（1122 人 × 5 科）+ 评分表，**同样含身份信息，别入库** |

> `Mask_Data/` 在 `paper_mark-main/` 的**上一层**，不在仓库根内，所以 `git add -A`
> 扫不到它，`.gitignore` 不需要专门写这一条。但别把仓库根往上挪。

实测入库 759 个文件 / 59 MB，单文件最大 17 MB（`outputs/template_sheets` 已被排除），
无需 Git LFS。

### 18.2 首次上传

当前远端是 **`git@github.com:MatthewJiang2006/Paper_Recognition.git`**（private）。

```bash
git remote add origin git@github.com:MatthewJiang2006/Paper_Recognition.git
git push -u origin main
```

本机用独立 SSH key（不放在 `~/.ssh`，避免和宿主机其他 key 混）：

```bash
export GIT_SSH_COMMAND="ssh -F /home/lc/WorkBuddy/Paper_Recognition/.ssh-papermark/config"
```

`~/.ssh` 在本机不可写（沙箱限制），公钥私钥都在上面那个目录里。

**建仓库时务必选 Private。** `outputs/pdf_pages/` 里的整页图就是原始扫描件的渲染，
同样含学生姓名与班级；`outputs/dataset/images/` 的部分裁图也会带到表头。
这是真实学生作业，不是可以公开的语料。

### 18.3 队友标注流程

```bash
git clone https://github.com/guanweisong238-lgtm/paper_mark.git paper_mark
cd paper_mark
# 用 Typora / Obsidian / VS Code 打开自己那份 outputs/gold_docs/*.md
git checkout -b 标注/你的名字
git add outputs/gold_docs/
git commit -m "标注：第 3 栏 p002-p015"
git push origin 标注/你的名字
# 然后发 PR，或在群里说一声分支名
```

详细规则见 [`ANNOTATION.md`](ANNOTATION.md)。标注**不需要** Python、显卡、模型——
只要能编辑 Markdown、能看图片。

### 18.4 提交前自查

```bash
git status --short          # 不该出现 data/、models/、.env
git diff --cached --stat | tail -1
```

如果 `git status` 里冒出 `data/` 或 `models/`，说明 `.gitignore` 被改坏了，
先修好再提交——一旦把几 GB 权重推进历史，清理起来非常麻烦。

`.gitattributes` 里设了 `* text=auto eol=lf`：Windows 队友改完 `.md` 提交不会产生
整片 CRLF 差异；图片与权重按二进制处理，Git 不会尝试做文本 diff。

### 18.5 模块开发与冻结完整流程

一个模块 = 一个分支 = 一次冻结。这份是**可照做**的完整流程，
每一步都标注了真实输出与失败处理。

#### 18.5.1 三个概念，别混用

| 东西 | 用途 | 会移动吗 | 生命周期 |
| --- | --- | --- | --- |
| `mod/<模块>` 分支 | 隔离开发 | **会**，push 就前移 | 开发期间，合并后删除 |
| `main` | 集成主干 | 会 | 永久 |
| `<模块>-v<版本>` tag | 冻结某次验证过的状态 | 只有 `--force` 能动 | 永久 |

**分支不能当冻结用。** 实测：`git switch mod/x && 改一行 && git commit && git push`
全程没有任何提示，分支就前移了——分支前移本来就是它的设计用途。
只有 tag 会拒绝这种静默移动。

#### 18.5.2 前置准备（每台机器一次）

```bash
# 1. 能跑测试（pytest 与依赖装好）
python3 -m pytest -q                    # 应看到 247 passed, 5 skipped

# 2. 能推远端
export GIT_SSH_COMMAND="ssh -F /home/lc/WorkBuddy/Paper_Recognition/.ssh-papermark/config"
git ls-remote origin | head -3
```

本机 `~/.ssh` 不可写，SSH key 放在仓库外的 `.ssh-papermark/`，
所以每条 git 命令要么带上面那个变量，要么写进 `~/.bashrc`。

#### 18.5.3 六步流程

**第 1 步：从 main 拉分支**

```bash
git switch main && git pull
git switch -c mod/transcription
```

分支名固定 `mod/` 前缀。不要从别的模块分支上拉，否则会把别人的未合并改动带过来。

**第 2 步：开发，只改自己模块的目录**

| 模块 | 目录 | 项目内依赖 |
| --- | --- | --- |
| `crop` | `src/paper_mark/crop/` | **无**（零依赖） |
| `choice` | `src/paper_mark/choice/` | **无**（零依赖） |
| `filling` | `src/paper_mark/filling/` | **无**（VLM 由调用方注入） |
| `vlm` | `src/paper_mark/vlm/` | config |
| `transcription` | `src/paper_mark/transcription/` | config, **crop**, **choice**, vlm |

依赖无环。**改下游不影响上游**：改 `transcription` 不会碰 `crop` 的代码。
`crop` 与 `choice` 互相不依赖——它们只在 `transcription` 里被拼起来。

改到别人目录 = 冲突要发生。真要动公共模块（`config.py`、`utils/`），单独开
`mod/utils` 先合并，别混在业务模块里。

**第 3 步：合并回 main**

```bash
git switch main
git merge --no-ff mod/transcription -m "merge: transcription 模块完成"
```

`--no-ff` 是**硬要求**。它强制生成 merge commit，把整个模块的开发历史收成一个
可引用的点。没有它，tag 会打在某个中间提交上，看不出模块边界。

**第 4 步：冻结**

```bash
python3 scripts/freeze_module.py transcription --version 1.0
```

真实输出：

```
模块  transcription
目录  src/paper_mark/transcription
tag   transcription-v1.0

跑全量测试 ...
  209 passed, 43 skipped in 10.14s

校验冻结指纹 ...
  ✓ 冻结完好：10 个文件与 transcription-v1.0 一致（algo n/a）

✓ 已冻结 transcription-v1.0 → 3164aeb

下一步（需要你确认）：
    git push origin main transcription-v1.0
    git branch -d mod/transcription          # 分支使命结束
```

脚本做五件事，任一失败就中止，**不会留下半个 tag，不会自动 push**：

1. 确认当前在 `main`（不在就拒绝，见 18.5.5）
2. 检查工作区干净
3. 跑**全量**测试（不是只跑本模块的）
4. 校验指纹；模块还没有指纹工具时从 `scripts/freeze_template.py` 生成，然后要求提交
5. 打附注 tag

**第 5 步：推送**

```bash
git push origin main transcription-v1.0
```

**第 6 步：删分支**

```bash
git branch -d mod/transcription
```

分支的使命在打 tag 那一刻就结束了。留着只会让人以为还有未完成的工作。
内容已在 tag 和 main 里，删了不丢任何东西。

#### 18.5.4 命令速查

```bash
# 完整一轮
git switch main && git pull
git switch -c mod/<模块>
# ... 开发 ...
git switch main && git merge --no-ff mod/<模块>
python3 scripts/freeze_module.py <模块> --version <版本>
git push origin main <模块>-v<版本>
git branch -d mod/<模块>

# 只看检查结果，不打 tag
python3 scripts/freeze_module.py <模块> --version <版本> --dry-run

# 校验某个模块有没有被改动
python3 src/paper_mark/<模块>/tools/verify_freeze.py

# 看当前组合：版本、指纹、哪些改动还没被冻结保护
python3 scripts/freeze_module.py --status

# 只退回一个模块，其他模块不动
python3 scripts/freeze_module.py --restore <模块>

# 只取出一个模块的文件，不要整个仓库
python3 scripts/freeze_module.py --extract <模块> -o /tmp/<模块>

# 一次冻结所有尚未冻结的模块
python3 scripts/freeze_module.py --all --version 1.0

# 回到整个工程在某个时刻的状态
git checkout <模块>-v<版本>        # 或 git worktree add ../view <模块>-v<版本>
```

#### 18.5.4.1 冻结了多个模块，只想改其中一个

**可以。改 A 只有 A 的指纹失配，B 和 C 仍然通过。** 实测过。

但 `git tag` 只能指提交、提交是一整棵树，所以三个 tag 说不清「哪几个版本是配套的」。
`configs/modules.lock.json` 记这件事，冻结时只更新自己那一行：

```bash
python3 scripts/freeze_module.py --status    # 看当前组合
python3 scripts/freeze_module.py vlm --version 1.1   # 只给 vlm 升版本
python3 scripts/freeze_module.py --restore vlm       # 反悔，只退 vlm
```

详见 [`docs/module_workflow.md`](docs/module_workflow.md#冻结了三个模块只想改其中一个)。

#### 18.5.5 脚本的五个拒绝点

| 触发 | 脚本说什么 | 怎么办 |
| --- | --- | --- |
| 不在 main 上 | `当前在 'mod/x'，不在 main 上` | 先 `git switch main && git merge --no-ff mod/x` |
| 工作区不干净 | `工作区有未提交改动` | 提交或 `git stash` |
| 测试挂了 | `测试未通过，不允许冻结` | 修bug，**别用 `--skip-tests` 绕过** |
| 指纹失配 | `指纹失配——模块内容与上次封存的不一致` | 有意改动就 `verify_freeze.py --update` 后重跑 |
| tag 已存在 | `tag x-v1.0 已存在` | 换版本号。**冻结版本不可变** |

「不在 main 上」这条是实测踩出来的：一开始把冻结写进了开发分支，
tag 就打在分支提交上，**不包含其他模块当时的最新状态**，冻结版取出来可能跑不通。

#### 18.5.6 三种容易搞错的情况

**① 新模块第一次冻结**

模块还没有 `tools/verify_freeze.py` 时，脚本会从 `scripts/freeze_template.py` 生成、替换模块名、
生成 `freeze.lock.json`，然后**中止并提示你提交**：

```
模块还没有指纹工具，从模板生成 ...
  已生成 src/paper_mark/transcription/tools/verify_freeze.py
  已生成 src/paper_mark/transcription/freeze.lock.json：10 个文件，algo n/a

✗ 指纹工具与 freeze.lock.json 刚生成，需要先提交：
    git add ... && git commit -m "chore: 为模块建立冻结指纹"
    python3 scripts/freeze_module.py transcription --version 1.0
```

按提示提交后再跑一次即可。新模块没有 `__version__` 时，`algo` 显示 `n/a`。

**② 改已冻结的模块**

不要动旧 tag，开新分支发新版本：

```bash
git switch -c mod/crop-fix main
# ... 改 ...
git switch main && git merge --no-ff mod/crop-fix
python3 src/paper_mark/crop/tools/verify_freeze.py --update   # 重新封存指纹
git commit -am "chore(crop): 更新冻结指纹"
python3 scripts/freeze_module.py crop --version 2.1
```

旧 tag `crop-v2.0` 保持不动，随时可以 `--restore crop` 或 `git checkout` 回去。

**③ 动了公共模块**

`freeze.lock.json` 只覆盖**模块自己目录内**的文件。实测：改 `config.py`
之后 `template` 的指纹仍然 ✓——因为它零依赖，恰好无害；但 `transcription`、
`vlm`、`preprocessing` 全都会受影响，而**它们的指纹也不会报警**。

所以这条靠约定兜：

> 动 `config.py` 或 `utils/` 必须在 commit message 里写
> `BREAKING-DEP: 影响 transcription, vlm, report`，并逐一跑受影响模块的测试。

指纹是必要条件，不是充分条件。

#### 18.5.7 冻结 tag 里装的是什么

**整个工程在那一刻的状态，不是只有那个模块。**

```bash
git ls-tree --name-only transcription-v1.0 | head -3
# .env.example
# .gitattributes
# .gitignore
```

这是刻意的：`transcription` 依赖 `template`、`preprocessing`、`vlm`，`report` 依赖
`preprocessing`。只冻结一个目录，取出来跑不起来。

> 例外：`crop-v1.0` / `crop-v1.1` 是**孤儿 tag**，只含 crop 目录。这是早期做法，
> 因为 crop 是唯一零依赖的叶子模块，能独立分发。新模块不再这么做。

#### 18.5.8 冻结检查清单

合并前：

- [ ] 只改了自己模块的目录
- [ ] commit message 说清了改了什么、为什么
- [ ] 动了公共模块？已写 `BREAKING-DEP`

冻结时（脚本自动查前四条）：

- [ ] 在 `main` 上
- [ ] 工作区干净
- [ ] 全量测试通过
- [ ] 指纹校验通过
- [ ] 版本号没用过

冻结后：

- [ ] `git push origin main <模块>-v<版本>`
- [ ] 删掉模块分支
- [ ] `git checkout <模块>-v<版本>` 能跑起来

#### 18.5.9 当前状态

| 模块 | 状态 | tag | 说明 |
| --- | --- | --- | --- |
| **crop** | **已冻结** | `crop-v2.0` | 分块：按模板坐标切块 + 跨页拼接 + 标注出图 |
| **choice** | **已冻结** | `choice-v1.1` | 选择题识别：截图 → 题号字典，五科全部支持 |
| transcription | 未冻结 | — | 接缝：按题型分派到 choice / VLM |
| vlm | 未冻结 | — | 模型加载与推理 |
| ~~crop-v1.x~~ | **已删除** | `crop-v1.0/v1.1` 留档 | 旧的检测式分块（从图里找框），**与本表第一行的 crop 不是一回事** |
| ~~classification~~ | **已删除** | — | VLM 推断续页，被模板 ``continues`` 字段取代 |

更细的说明见 [`docs/module_workflow.md`](docs/module_workflow.md)。

### 18.6 已冻结模块清单

| tag | 内容 | 状态 |
| --- | --- | --- |
| **`crop-v2.0`** | **按模板坐标切块 + 跨页拼接 + 标注出图，11 文件，坐标表 3.4** | **当前分块模块，用这个** |
| **`choice-v1.1`** | **选择题识别（纯 CV），5 文件，五科全支持，评分类交叉核对零矛盾** | **当前选择题模块，用这个** |
| `template-v1.2` / `v1.1` / `v1.0` | 本模块改名前叫 template，内容与 crop-v2.0 及其前身一致 | 历史留档，命名已废弃 |
| `choice-v1.0` | 只支持数学、输出数组的旧版 | 历史留档 |
| `omr-v1.0` | 本模块改名前叫 omr | 历史留档，命名已废弃 |
| `crop-v1.1` / `v1.0` | 旧的**检测式分块**（从图里找框），与 crop-v2.0 无关 | 已从主干删除，仅留档 |

```bash
git clone git@github.com:MatthewJiang2006/Paper_Recognition.git
cd Paper_Recognition
python3 src/paper_mark/crop/tools/verify_freeze.py
# ✓ 冻结完好：11 个文件与 crop-v2.0 一致（坐标表 3.4）
python3 src/paper_mark/choice/tools/verify_freeze.py
# ✓ 冻结完好：5 个文件与 choice-v1.1 一致
python3 -m pytest -q                    # 109 passed
```

`crop` 已从主干移除——有模板就不需要"从图里找框"。要回溯旧实现：

```bash
git worktree add ../crop-old crop-v1.1
```

### 为什么弃用 crop

`crop/border.py`（907 行）做的是：形态学抽线 → 印刷框 → 题号中心匹配 → 伪框剔除
→ 跨栏合并 → 缝隙吸收。**这套全是为了「没有模板」的前提**。模板一直都有
（`configs/question_map.json`），标一次全部学生复用，直接按坐标切即可。

弃用后消失的问题：

| 问题 | 检测方案 | 模板方案 |
| --- | --- | --- |
| 同一题在不同学生卷上的切块尺寸 | 会变（±几像素到上百） | **完全一致** |
| 语文第2页跨栏作文 | 8 个学生里 3 个切错 | 正确 |
| 跨页关系 | 每份卷 VLM 推断 | 模板标一次 |

### 三层机制，别混淆

| 机制 | 性质 | 效果 | 谁提供 |
| --- | --- | --- | --- |
| tag `crop-v2.0` / `choice-v1.1` | 拦无意 | 移动/改名要显式 `--force` | git |
| `freeze.lock.json` + `verify_freeze.py` | **查** | 改/增/删任一文件立刻失配，退出码 1 | 本仓库 |
| GitHub tag ruleset | **防** | 连 `--force` 也拒绝 | 需要你在网页点 |

前两条都在客户端。**没有服务器端规则时，git 只提供摩擦力，不提供保证**——
任何人都能 `git push --force origin :refs/tags/crop-v2.0` 再推一个不同的上去，
只是事后一定被指纹查出来。

要真正做到"自己也改不了"：Settings → Rules → Rulesets → New ruleset →
Target: **Tags** → 填 `crop-v2.0`（和 `choice-v1.1`）→ 勾 *Restrict deletions* 与
*Block force pushes* → Create。

