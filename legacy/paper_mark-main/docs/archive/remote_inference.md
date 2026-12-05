# 远程推理：让本机不加载模型也能跑完整链路

> 场景：本地这台机器**有** RTX 5070 和 CUDA 13.0 的 torch，但当前会话的 `/dev` 被沙箱
> 遮蔽，`torch.cuda.device_count()` 恒为 0（详见下节「本机到底有什么」）。
> 也可能是纯粹的开发机/笔记本，压根没有 GPU。
> 两种情况共用同一套方案：**本地只做预处理，推理全部走网络**。

## 0. 先澄清一个容易搞错的前提（实测）

这台机器**不是**没有显卡。核查结果：

| 项 | 实测 | 结论 |
| --- | --- | --- |
| PCI 设备 | `01:00.0 VGA: NVIDIA Corporation Device 2f04` | ✅ 有卡 |
| 具体型号 | `NVIDIA GeForce RTX 5070`（`/proc/driver/nvidia/gpus/*/information`） | ✅ |
| 驱动 | `580.178.04` Open Kernel Module，`GPU Excluded: No` | ✅ 已绑定 |
| 内核模块 | `nvidia` 14426112B refcount **329**；`nvidia_uvm` refcount 12 | ✅ 全部加载且在用 |
| torch | `2.14.0+cu130`（`/usr/bin/python3` 3.10.12 + `~/.local/lib`） | ✅ 有 |
| CUDA toolkit | `/usr/local/cuda-13.0/bin/nvcc` | ✅ 有 |
| **`/dev/nvidia0`** | **不存在** | ❌ 这是唯一的问题 |
| `torch.cuda.device_count()` | `0` | ❌ 由上一行导致 |

**根因**（`/proc/self/mountinfo`）：

```
0:5  /  /dev  devtmpfs udev  ...                                  ← 真实 /dev
0:85 /  /dev  tmpfs    size=10240k,uid=1000,gid=1000             ← 覆盖在上面的沙箱 tmpfs
```

一个 10MB 的 tmpfs 挂在 `/dev` 上，把真实的 devtmpfs 整个遮住了。里面只有
`full null random shm tty urandom zero`（`nvidia-caps` 是空目录）。所以内核能看到 GPU、
驱动也正常跑，但**任何进程都打不开 `/dev/nvidia0`**，CUDA 初始化直接返回错误 304
（`OS call failed or operation not supported on this OS`）。

**推论**：这是**执行环境（沙箱 / 挂载命名空间）的限制，不是硬件或驱动问题**。
在你自己打开的普通终端里，`nvidia-smi` 大概率正常工作。先验证：

```bash
nvidia-smi                                    # 能出表格 = 卡可用
/usr/bin/python3 -c "import torch;print(torch.cuda.get_device_name(0))"
```

如果这两条在你那边通过，那**根本不需要远程推理**——直接跑 `README §8` 的本地命令。
下面的方案是给「确实拿不到 GPU」的场景（远程服务器、或本会话这类被遮蔽的环境）准备的。


---

## 1. 分工

```
本地（只要 Pillow）                        远程（要 torch + 26GB 权重）
────────────────────────                  ────────────────────────────
读图 / EXIF 修正                            apply_chat_template
切页（--split-pages）                       processor（含 min/max_pixels）
按行切条（--band-mode lines）       ──→     model.generate
拼 system/user prompt                       ↓
复读检测 / 质量评分              ←──     纯文本 + 元数据
JSON / Markdown 落盘
```

**为什么这么切**：切页和切条是 CPU 活，放在本地意味着**改一次切条参数不用重传整页**；
而且换后端（自写服务、vLLM、Triton）不影响这条链路。

**为什么不是「本地跑 Docker」**：本地没有 GPU 驱动，容器拿不到卡。这不是软件问题。

---

## 2. 服务端（GPU 机器）

```bash
git clone <repo> && cd paper_mark
/usr/bin/python3 -m venv --system-site-packages .venv
.venv/bin/pip install -i https://mirrors.aliyun.com/pypi/simple/ \
    "transformers==4.57.6" accelerate huggingface_hub safetensors pillow python-dotenv
.venv/bin/python common/download_model.py          # 下载 26GB 权重

# 只监听内网；公网暴露时务必加 --token
PYTHONPATH=src .venv/bin/python common/serve_api.py \
    --host 0.0.0.0 --port 8100 --device cuda --dtype bfloat16
```

带 LoRA 适配器：

```bash
PYTHONPATH=src .venv/bin/python common/serve_api.py --adapter models/lora_v1
```

健康检查：

```bash
curl http://SERVER:8100/health
# {"status":"ok","model_name":"Qwen3-VL-4B-Instruct","dtype":"bfloat16",
#  "device":"cuda:0","gpu":"NVIDIA GeForce RTX 5060 Ti","adapter":null,"load_seconds":38.2}
```

---

## 3. 客户端（本机）

```bash
export PAPER_MARK_API=http://SERVER:8100
export PAPER_MARK_API_TOKEN=xxx        # 服务端没开 token 就留空

# 单图
PYTHONPATH=src python -m paper_mark.cli transcribe \
    --api $PAPER_MARK_API --image outputs/dataset/images/p002_c1_b01.jpg

# 四配置语义基准（72 次推理）
PYTHONPATH=src python eval/bench_semantic.py \
    --api $PAPER_MARK_API --pages 2
```

**本机只需要 `pip install Pillow python-dotenv`**。不需要 torch、transformers、显卡。

---

## 4. 契约

`GET /health` → `{"status","model_name","dtype","device","gpu","adapter","load_seconds"}`

`POST /v1/transcribe`

```json
{
  "image_b64": "<JPEG base64>",
  "system_prompt": "...",
  "user_prompt": "...",
  "max_new_tokens": 512,
  "min_pixels": 1254400,
  "max_pixels": 4704000,
  "repetition_penalty": 1.05,
  "no_repeat_ngram_size": 0
}
```

响应：

```json
{
  "text": "...",
  "inference_time_seconds": 3.21,
  "peak_gpu_memory_mb": 10234.5,
  "model_name": "Qwen3-VL-4B-Instruct",
  "generation_config": {"max_new_tokens": 512},
  "device": "cuda:0",
  "dtype": "bfloat16",
  "prompt_tokens": 1287,
  "output_tokens": 301,
  "finish_reason": "eos",
  "image_size": [1239, 503]
}
```

图像用 **JPEG q92 的 base64**，不是 PNG：手写扫描件 PNG 会大 3~5 倍，
而 q92 对 OCR 无可测影响（服务端还会按 `max_pixels` 重采样）。

---

## 5. 设计取舍（都是踩过才知道的）

| 决定 | 原因 |
| --- | --- |
| 用标准库 `http.server`，不引入 FastAPI | 并发度天然是 1（单卡 batch=1）。多三个依赖换一份 Swagger，不值。 |
| 一把全局 `GPU_LOCK` | 两个请求同时进来会抢显存直接 OOM。排队是本意，不是缺陷。 |
| 4xx 不重试，5xx 重试 2 次 | 认证失败重试只会拖慢批处理并放大日志；服务端重启才是值得重试的。 |
| 握手时先打 `/health` | 地址写错要**立刻**报错，不能等批量跑到第 300 块才发现。 |
| 客户端上限 8MB、服务端 12MB | 超了基本说明没切页就直传整页。两边都拦，报错信息要能指导操作。 |
| 网络往返单独记进 `generation_config` | `inference_time_seconds` 是纯推理耗时，差值才是传输开销。判断瓶颈要靠这个。 |
| `vlm/__init__.py` 改惰性导入 | 否则 `import paper_mark.vlm.result` 会被 torch 拖下水，本机直接 ModuleNotFoundError。 |
| `InferenceResult` 拆到 `vlm/result.py` | 纯数据类不该依赖 torch。本地后端和远程后端共用同一个返回类型。 |

---

## 6. 已知限制

1. **串行，没有吞吐优化。** 497 块 × 1.5s ≈ 12 分钟，够用。要更快得上多卡或 vLLM 的连续批处理。
2. **单点。** 服务端重启会让当前请求失败（客户端重试 2 次兜底），批处理中没跑完的要重跑。
3. **没做断点续传。** `Transcriber` 靠 `md + json 同时存在` 判已完成，重跑会跳过，这点已经够用。
4. **适配器必须在服务端挂。** 客户端传不了适配器（也不该传）。
5. **隐私。** `outputs/dataset/images/` 和 `pdf_pages/` 含学生姓名与班级。走公网必须加 token，
   并且优先用内网/VPN，不要把这些图传到第三方租用的机器上。
6. **从未连过真实 GPU 服务。** 本仓库的测试用的是本地假服务端（`tests/test_remote.py`，15 条），
   验证了契约、认证、重试、超限、端到端落盘。**真实显存/耗时数据要第一次上机才能拿到。**
7. **本机的 GPU 是被 `/dev` 遮蔽才用不了**（见 §0），不是硬件缺失。如果你的终端里
   `nvidia-smi` 能出表，优先用本地后端，别绕远程——多一层网络只会变慢。
   另外 `models/` 目前是**空目录**，26GB 权重还没下载，这是本机跑不了本地推理的另一个原因。

---

## 7. 替代方案：vLLM

如果以后要并行跑多卡，可以换成 vLLM 的 OpenAI 兼容服务，让 `remote.py` 改发
`/v1/chat/completions`（图像用 `image_url` 的 data URI）。**现在不建议**：

* vLLM 对 Qwen3-VL 的 `min_pixels/max_pixels` 控制粒度不如 processor 直接，
  而像素预算正是这个项目调优的核心旋钮（见 README §8.1）。
* 4B 模型在单卡上 `batch=1` 本来就打不满，换 vLLM 的收益接近零。

换的时机是「多卡 + 要同时跑多份卷子」，不是现在。
