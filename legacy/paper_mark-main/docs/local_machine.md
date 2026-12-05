# 本机实况（实测清单，唯一真相源）

> 用途：文档正文里出现「本机」时，指的都是 **RTX 5070 开发机（Ubuntu 22.04）**。
> 但当前这套工作区跑在 **RTX 4090 算力机（Ubuntu 20.04.6）** 上，两者环境栈不同，
> 命令不能混用。任何「本机能跑吗」的判断，以本文为准。
>
> 核查时间：**2026-11-18 23:0x**（每条都带可复跑的命令）

---

## 0. 一句话

**这是一台 4090 算力机，不是文档里的 5070 开发机。硬件、驱动、CUDA toolkit 都在，
但当前会话的 `/dev` 被 10MB tmpfs 遮蔽，`/dev/nvidia0` 不存在 → GPU 用不了。
Python 侧还有一道硬墙：系统 Python 是 3.8.10，装不了 `transformers 4.57.6`。**

---

## 1. 三台机器的区别（这是最容易搞错的地方）

文档里混着三台机器的实测记录，之前没有区分清楚：

| | A. README §4 作者机 | B. 5070 开发机 | **C. 当前这台（4090）** |
| --- | --- | --- | --- |
| 出处 | README §4、§8.3/8.4 的全部数字 | `docs/gpu_status.md`、`docs/remote_inference.md` §0 | **本文** |
| 显卡 | RTX 5060 Ti 16GB（sm_120） | RTX 5070 12GB（sm_120） | **RTX 4090（sm_89）** |
| CPU | i5-14400F，16 线程 | i7-14700F，28 线程 | **i9-14900K，32 线程** |
| 内存 | 31 GB | 31 GB | **125 GiB** |
| 系统 | Ubuntu 22.04.5 / 6.8.0 | Ubuntu 22.04.5 / 6.8.0 | **Ubuntu 20.04.6 / 5.15.0-139** |
| glibc | 2.35 | 2.35 | **2.31** |
| 系统 Python | 3.10.12 | 3.10.12 | **3.8.10** |
| torch | 2.14.0+cu130 | 2.14.0+cu130 | **未安装** |
| CUDA toolkit | 13.0 | 13.0 | **11.8** |
| 结论 | 数字的产地 | 能跑推理、跑不了训练 | **能跑训练（若显存够），但先要装环境** |

**所以：**
* README §8.3 / §8.4 的 CER 与显存数字，产地是 A，**不能当本机的预期值**；
* `docs/gpu_status.md` 的结论（「本机有 RTX 5070」）**对 B 成立，对 C 不成立**；
* `docs/remote_4090_2004.md` 原来写的是「如果你的算力机是 4090」——**它现在就是本机**。

---

## 2. 逐项实测（C 机）

| 项 | 命令 | 实测 | 判定 |
| --- | --- | --- | --- |
| PCI 上的卡 | `lspci \| grep -i vga` | `01:00.0 VGA: NVIDIA Corporation Device 2684` | ✅ 有（2684 = AD102/4090） |
| 型号 | `cat /proc/driver/nvidia/gpus/*/information` | `NVIDIA GeForce RTX 4090` | ✅ |
| GPU 固件/驱动 | 同上 | `570.133.20`，`GPU Excluded: No` | ✅ 已接管 |
| `nvidia-smi` | `nvidia-smi` | `failed because it couldn't communicate with the NVIDIA driver` | ❌ 见 §3 |
| **设备节点** | `ls /dev/nvidia*` | **不存在**（`/dev` 只有 `full null random shm tty urandom zero`） | ❌ |
| CUDA 可用性 | `torch.cuda.device_count()` | 未安装 torch，无法测；按上一行必然是 0 | ❌ |
| CUDA toolkit | `ls /usr/local/cuda*/bin/nvcc` | `/usr/local/cuda-11.8/bin/nvcc` | ✅ 11.8 |
| 系统 Python | `/usr/bin/python3 -V` | **3.8.10** | ❌ 装不了 transformers |
| PATH 里的 python3 | `which python3` | 3.13.12（`~/.workbuddy/binaries/...`） | ⚠️ 托管环境，无第三方包 |
| anaconda | `~/anaconda3/bin/python3 -V` | **3.12.7**，带 `PIL 10.4.0` + `pytest 7.4.4` | ✅ 纯 CPU 脚本可用 |
| uv | `which uv` | `/home/lc/.local/bin/uv` | ✅ 已装，不用再 curl |
| torch / transformers | `python -c "import torch"` | 都没有 | ❌ |
| poppler | `which pdftoppm pdfinfo` | `/usr/bin/pdftoppm`、`/usr/bin/pdfinfo` | ✅ PDF 光栅化可用 |
| 磁盘 `/home` | `df -h /home` | 985G，**剩 73G（已用 93%）** | ⚠️ 够下 26GB 权重，下完剩约 47G |
| `/tmp` | `df -h /tmp` | **10 MB**（就是那层遮蔽的 tmpfs） | ❌ 不能当 TMPDIR |
| `models/` | `ls models/` | 空 | ❌ 26GB 权重未下载 |
| `data/` | `ls data/` | **不存在** | ❌ 按设计不入库 |
| **`../Mask_Data/`** | `ls ../Mask_Data/` | **5 科齐全，9956 张扫描件** | ✅ **单机方案的主数据源** |
| git | `git status` | `不是 git 仓库` | ❌ §18 的 clone/分支/PR 全部不适用 |

---

## 3. 为什么 GPU 用不了（根因与 B 机完全一致）

`/proc/self/mountinfo`：

```
5607 5585 0:5  / /dev  devtmpfs udev rw,...,size=65737736k   ← 真实 /dev（65GB）
5622 5607 0:101 / /dev  tmpfs    rw,size=10240k,uid=1000     ← 盖在上面的 10MB tmpfs
```

一个小 tmpfs 挂在真实 devtmpfs **上面**，把设备节点全遮住。于是：

* 内核能看到卡（`/proc/driver/nvidia` 是 procfs，不受影响）；
* 驱动已绑定（`GPU Excluded: No`）；
* 但用户态打不开 `/dev/nvidia0` → `nvidia-smi` 通信失败，CUDA 初始化会返回 Error 304。

**这是执行环境的挂载限制，不是硬件或驱动故障。** 在你自己开的普通终端里大概率正常：

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
/usr/bin/python3 -c "import torch;print(torch.cuda.device_count())"   # 装了 torch 才有意义
```

> 别去 `unmount /dev` 验证——那会破坏当前会话。

---

## 4. 显存是本次唯一「未确认」的关键项

`/proc` 不暴露显存容量，`nvidia-smi` 又打不开设备，所以**本会话无法测出显存**。

| 说法 | 状态 |
| --- | --- |
| 「RTX 4090 = 24GB GDDR6X」 | 公版规格，**外部知识，非实测** |
| 「4090 48G」 | 文档 `remote_4090_2004.md` 的假设（改装卡在国内 AI 圈常见），**本机未证实** |
| 本机实际显存 | **未知，必须由你在能跑 `nvidia-smi` 的终端确认** |

为什么这条重要：`docs/remote_4090_2004.md` 的核心论证是「48G 解锁 8B」。如果实际是 24GB：

| 任务 | 24GB 上 | 48GB 上 |
| --- | --- | --- |
| 4B 推理（切条，约 10.5GB） | ✅ 够 | ✅ 富余 |
| 4B LoRA 训练（13.6GB） | ✅ 够 | ✅ 富余 |
| **8B 推理 bf16（约 22GB）** | ⚠️ 勉强，余量约 2GB，像素预算要压 | ✅ 够 |
| **8B LoRA 训练（约 26GB，外推）** | ❌ 装不下 | ✅ 够 |

**先跑一条命令把这条钉死，再决定做不做 8B 实验。**

---

## 5. Python 环境的硬墙：系统 3.8 装不了 transformers

`transformers 4.57.6` 的 `requires_python` 是 `>=3.9`，Ubuntu 20.04 自带 **3.8.10**。
所以 README §5 那条 `cp .venv` / `.venv/bin/pip` 的流程在**本机第一步就失败**。

本机可行的三条路：

| 方案 | 命令 | 备注 |
| --- | --- | --- |
| **A. uv（推荐，uv 已装）** | `uv venv --python 3.11 ~/pm-venv` | 不动系统 Python，不需 root |
| B. 复用 anaconda | `~/anaconda3/bin/python3 -m venv ...` | 现成 3.12.7，已有 PIL/pytest |
| C. conda 新建环境 | `~/anaconda3/bin/conda create -n pm python=3.11` | 以后装 triton 方便 |

**torch 必须用 cu121/cu124，不要 cu128/cu130**——4090 是 sm_89，不享受 Blackwell 的强制要求，
而 20.04 + glibc 2.31 装 cu130 的 wheel 风险更高。

```bash
uv venv --python 3.11 ~/pm-venv
source ~/pm-venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -i https://mirrors.aliyun.com/pypi/simple/ \
    "transformers==4.57.6" accelerate huggingface_hub safetensors pillow python-dotenv
```

`/tmp` 只有 10MB，装包前务必：

```bash
export TMPDIR=$PWD/.cache/tmp && mkdir -p "$TMPDIR"
```

---

## 6. 现在（不装任何东西）就能跑的四件事

用 anaconda 的 3.12.7（已带 PIL 与 pytest）：

```bash
cd <repo>   # paper_mark-main
export PYTHONPATH=src
PY=/home/lc/anaconda3/bin/python3

# 1) 全量单测：实测 118 passed, 5 skipped（9 秒）
$PY -m pytest -q tests

# 2) 自洽性核对：实测全 PASS
$PY eval/verify_reproduce.py --self-check

# 3) 四配置基准干跑：实测输出「18 块 × 4 配置 = 72 次推理」
$PY eval/bench_semantic.py --dry-run --pages 2

# 4) 环境预检：实测正确报出「设备节点不可访问，但驱动已加载」
$PY common/check_remote_env.py
```

**外加一件纯 CPU 但极有价值的事：读 Mask_Data 的图，确认版面。**

```bash
# 不要只看一张，五科各看一张 —— 英语/化学的版面是三栏之外的另一套
$PY -c "
from PIL import Image
for s,p in [('Math','Math_masked/216/数学原卷扫描_第1页.jpg'),
            ('English','English_masked/1/英语原卷扫描_第1页.jpg'),
            ('Chemistry','Chemistry_masked/1/化学原卷扫描_第1页.jpg')]:
    im=Image.open(f'../Mask_Data/{s}/{p}'); print(s, im.size)
"
```

5 条 skip **不是缺 poppler**（poppler 在本机是装好的），是缺 `data/` 里的样例扫描 PDF：

```
tests/test_pdf_pages.py:33: 缺少样例扫描 PDF   （共 5 条，同因）
```

---

## 7. 本机跑不了的

| 任务 | 缺什么 | 解 |
| --- | --- | --- |
| 任何真实推理 | 26GB 权重 + GPU 设备节点 | 下权重 + 在非沙箱终端跑；或走 `remote_inference.md` |
| `--pdf data/student_answer/StudentPaperScanning.pdf` | `data/` 整目录不存在 | 原始扫描件不入库，需从作者处取 |
| `.venv/bin/...` 全部命令 | `.venv` 不存在，且 3.8 建不成 | 按 §5 重建 |
| LoRA 训练 | torch + 权重 + 显存（待确认） | 装环境后，若 ≥24GB 可直接训 4B |
| `git clone` / 分支 / PR 流程 | 本拷贝不是 git 仓库 | 见 README §18 的新说明 |

---

## 8. 一条可复用的换机核查清单

以后换机器，别凭一个报错下结论，按这六条走：

```bash
lspci | grep -i vga                                              # 硬件在不在
cat /proc/driver/nvidia/gpus/*/information                        # 驱动有没有接管、什么型号
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv   # 显存（关键）
/usr/bin/python3 -V                                               # 系统 Python 够不够新
df -h /home /tmp                                                  # 磁盘与 TMPDIR
ls /dev/nvidia* || echo "/dev 被遮蔽"                              # 能不能真用卡
```

判据：`nvidia-smi` 失败但 `/proc/driver/nvidia` 有内容 → 命名空间/容器遮蔽，不是驱动坏；
两者都空 → 真的没驱动或没卡。

---

## 9. Mask_Data 实测（单机方案的主数据源）

```
/home/lc/WorkBuddy/Paper_Recognition/Paper_recognition/Mask_Data/
```

| 科目 | 学生目录 | 图片数 | 单页像素 | **版面** | `--pages` |
| --- | --- | --- | --- | --- | --- |
| Math | 1120 | 2240 | 2199×1555 | **三栏并排** | `3` |
| Chinese | 1122 | 2244 | 2199×1555 | **三栏并排** | `3` |
| Physics | 807 | 1614 | 2199×1555 | **三栏并排** | `3` |
| **English** | 1122 | 2244 | **1099×1555** | **单栏纵向** | **不加** |
| **Chemistry** | 807 | 1614 | **1099×1555** | **单栏纵向** | **不加** |
| 合计 | 4,978 | 9,956 | | | |

**逐科看图确认的结论（不是推测）：**

* 数/语/理：一张横版扫描件横向排三个答题栏，与旧文档的「三栏答题卡」同构，
  但**每栏 733px 宽**，比原来手机实拍的 640px 更高，比扫描PDF的 1117px 低；
* 英/化：**整页只有一栏**，上半是选择题涂卡表格（印刷体），下半是手写答题区。
  **这两科如果加 `--split-pages --pages 3` 就会把手写劈成三段，输出全废**；
* 全部已打码（学生姓名/考号/学校被涂黑），**可安全在本地处理，但不该外传**；
* 每生 2 页，命名 `<科目>原卷扫描_第N页.jpg`，位在 `<科目>_masked/<学生标号>/`。

**逐题得分表**：`Mask_Data/<科目>/<科目>.xlsx`，实测数学为 1122 行 × 21 列
（第 1 列表头「学生标号」，第 2 列「总分(150)」，其余为 1~19 题得分）。
**这提供了旧方案完全没有的东西：可以按得分分层抽样，也可以做端到端正确性验证。**

---
