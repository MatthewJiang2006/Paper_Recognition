# 本机 GPU 状态核查

> ## ⚠️ 本文写的是「5070 开发机」（B 机），不是当前这台
>
> 核查时间 2026-11-18 21:43，对象是 **RTX 5070 + Ubuntu 22.04 + i7-14700F**。
> **当前工作区所在的是另一台：RTX 4090 + Ubuntu 20.04.6 + i9-14900K**（C 机）。
>
> | 项 | 本文（B 机） | 当前（C 机） |
> | --- | --- | --- |
> | 显卡 | RTX 5070 | **RTX 4090（sm_89）** |
> | 系统 | Ubuntu 22.04.5 / 6.8.0 | **Ubuntu 20.04.6 / 5.15.0-139** |
> | 系统 Python | 3.10.12（带 torch 2.14.0+cu130） | **3.8.10（无 torch）** |
>
> **结论不能互相搬用**：本文说「有 torch、只缺 `/dev`」，C 机是「torch 根本没装、
> 系统 Python 还停在 3.8」。C 机的实测清单在 [`local_machine.md`](local_machine.md)。
>
> 本文仍然保留，因为**「`/dev` 被 tmpfs 遮蔽」这个根因判断是通用且正确的**，
> 两台机器上现象一模一样。凡是提到 CPU/GPU/系统版本/显存的具体数字，按上表替换。

> 用途：避免「本机有没有卡」这类基础前提被误判。误判会直接带偏方案选型
> （比如在不缺卡的情况下做远程推理，白加一层网络）。
> 核查时间：2026-11-18 21:43

---

## 结论一句话

**硬件、驱动、torch、CUDA toolkit 全都在，唯一缺的是 `/dev/nvidia*` 设备节点**——
被当前执行环境的沙箱用 tmpfs 遮住了。

---

## 逐项实测

| 项 | 命令 | 结果 | 判定 |
| --- | --- | --- | --- |
| PCI 上的卡 | `lspci \| grep -i vga` | `01:00.0 VGA: NVIDIA Corporation Device 2f04 (rev a1)` | ✅ 有 |
| 型号 | `cat /proc/driver/nvidia/gpus/*/information` | `NVIDIA GeForce RTX 5070` | ✅ |
| 驱动版本 | 同上 | `580.178.04`，Open Kernel Module | ✅ |
| 驱动是否接管 | 同上 | `GPU Excluded: No` | ✅ 已接管 |
| 内核模块 | `lsmod \| grep nvidia` | `nvidia` 14426112B / **refcount 329**；`nvidia_uvm` refcount 12；`nvidia_drm` refcount 13 | ✅ 全加载且在跑 |
| torch | `/usr/bin/python3 -c "import torch;print(torch.__version__)"` | `2.14.0+cu130` | ✅ 有 |
| torch 安装位置 | — | `/home/aipc/.local/lib/python3.10/site-packages/torch` | 用户级安装 |
| CUDA build | `torch.version.cuda` | `13.0` | ✅ |
| CUDA toolkit | `ls /usr/local/cuda*/bin/nvcc` | `/usr/local/cuda-13.0/bin/nvcc` | ✅ |
| 系统 Python | `/usr/bin/python3 --version` | `3.10.12` | 与 README §4 一致 |
| CPU | `/proc/cpuinfo` | `Intel Core i7-14700F`，**28** 线程 | ⚠️ 与 README 不符 |
| 内存 | `free -g` | 31 GB | ✅ 一致 |
| 发行版 / 内核 | `/etc/os-release`、`uname -r` | Ubuntu 22.04.5 / 6.8.0-138-generic | ✅ 大致一致 |
| **设备节点** | `ls /dev/nvidia0` | **No such file** | ❌ |
| **CUDA 可用性** | `torch.cuda.device_count()` | **0** | ❌ 由上一条导致 |
| 显存容量 | — | procfs 不暴露；`nvidia-smi` 不可用 | ⚠️ 见下节推论 |
| 模型权重 | `ls models/` | 空目录（`ensure_dirs()` 建的） | ❌ 26GB 未下载 |
| 原始扫描件 | `ls data/` | 不存在 | ❌ 按设计不入库 |

---

## 这台机器不是 README §4 记录的那台

| 项 | README §4 写的 | 实测 | 一致？ |
| --- | --- | --- | --- |
| CPU | Intel i5-14400F（16 线程） | **Intel i7-14700F（28 线程）** | ❌ |
| GPU | NVIDIA GeForce RTX **5060 Ti**，16311 MiB | NVIDIA GeForce RTX **5070** | ❌ |
| 内存 | 31 GB | 31 GB | ✅ |
| 系统 | Ubuntu 22.04.5，内核 6.8.0 | 同 | ✅ |
| 驱动 | 580.178.04 | 同 | ✅ |
| PyTorch | 2.14.0+cu130 | 同 | ✅ |

环境栈（驱动 / torch / CUDA / 系统）完全一致，但 CPU 与显卡型号不同。**所以 README 里
所有「实测峰值显存」的数字都不能直接套到这台机器上。**

### 关键影响：显存可能从 16GB 降到 12GB

RTX 5060 Ti 16GB 与 RTX 5070 最实质的差别是**显存**：前者 16GB，后者公版规格是
**12GB GDDR7**（此值无法从 procfs 读出，`nvidia-smi` 又打不开设备，**属外部规格知识，
需在能跑 `nvidia-smi` 的终端里确认**）。

如果确实是 12GB，那么：

| 任务 | README 记录的峰值 | 12GB 卡上的预期 | 结论 |
| --- | --- | --- | --- |
| 单页推理（切条） | 约 10.5 GB | 10.5 / 12 = 88% | ⚠️ 勉强够，余量仅 1.5GB |
| LoRA 训练（§8.4 配置） | **13.6 GB** | **超 12GB → OOM** | ❌ 必须降配置 |
| 8B 模型 bf16 | 16.3 GB | 远超 | ❌ 更不可行 |

若确认是 12GB，训练必须改：`--accum` 加大 / 降 `MAX_PIXELS`（现 4.7M）/ 开梯度检查点，
或者直接改在远程/租卡上训。**不要照抄 README §8.4 的 `train_lora.py` 默认参数就开跑。**


---

## 根因：`/dev` 上叠了一层 tmpfs

`/proc/self/mountinfo`：

```
5755 5754 0:5  / /dev  rw,nosuid,relatime          - devtmpfs udev rw,size=16141136k
5760 5755 0:85 / /dev  rw,nosuid,nodev,relatime     - tmpfs tmpfs rw,size=10240k,uid=1000
```

`5760` 是从 `5755`（真实 devtmpfs）**上面**挂的 tmpfs，`size` 只有 **10MB**，
`uid=1000`。它把真实的 `/dev` 内容整个遮住，只剩：

```
full null random shm tty urandom zero      （外加一个空的 nvidia-caps 目录）
```

于是：

* 内核能看到卡（`/proc/driver/nvidia` 是 procfs，不受这个 tmpfs 影响）；
* 驱动跑得好好的（refcount 329 说明有进程在用）；
* 但用户态**打不开 `/dev/nvidia0`**，CUDA 初始化返回
  `Error 304: OS call failed or operation not supported on this OS`。

**这是执行环境的挂载限制，不是硬件或驱动故障。** 我没有权限、也不应该去
unmount `/dev` 来验证——那会破坏当前会话。

`PID 1` 的 `/dev` 视角同样只有那 7 个节点，说明整个会话都启动在这个命名空间里。

---

## 在普通终端里自查（30 秒）

```bash
nvidia-smi
# 期望：一张表，Name 列显示 NVIDIA GeForce RTX 5070，Driver Version 580.178.04

/usr/bin/python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 期望：True NVIDIA GeForce RTX 5070
```

两条都通过 → **本机就能跑，不需要远程推理**，直接按 README §8 来；
只是要先 `common/download_model.py` 把 26GB 权重拉下来。

任一条失败 → 再分两种情况：
* `nvidia-smi` 报 "couldn't communicate with the NVIDIA driver" 但 `/proc/driver/nvidia`
  有内容 → 跟本文一样是命名空间/容器遮蔽；
* 两边都空 → 真的是驱动或硬件问题，查 `dmesg | grep -i nvidia`。

---

## 对之前判断的更正

| 之前的说法 | 实际情况 | 错因 |
| --- | --- | --- |
| 「没有显卡」 | 有 RTX 5070，驱动已接管 | 只跑了 `nvidia-smi` 就下结论，没查 `lspci` / `/proc/driver/nvidia` |
| 「没有 torch」 | `2.14.0+cu130` 在系统 Python 3.10 里 | 只查了托管 Python 3.13（那个确实没有） |
| 「没有 CUDA」 | toolkit 13.0 齐全，但 `device_count()==0` | 把「设备打不开」说成了「没装」 |
| 「远程是唯一的路」 | 不成立。本机可能直接能跑 | 由上面三条连锁误判得出 |
| 未察觉机器与 README 不同 | CPU/GPU 型号都不一样，显存可能 16→12GB | 没做环境核对就引用 README 的显存数字 |

**保留的结论**：当前这个会话里确实跑不了 GPU 推理，`models/` 也确实是空的。
所以远程后端不是白做——它是「拿不到卡时」的兜底；但如果你自己的终端能用卡，
那就该优先用本地，别绕网络。

**新增的结论**：这台机器的显存可能只有 12GB（RTX 5070），README §8.4 记录的
13.6GB 训练峰值在这里会 OOM。**训练前必须先确认显存，并下调配置。**

---

## 一条可复用的核查清单

以后换机器/换环境，先跑这四条，别再凭一个报错下结论：

```bash
lspci | grep -i vga                                   # 硬件在不在
cat /proc/driver/nvidia/gpus/*/information             # 驱动有没有接管、什么型号
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv   # 显存与驱动
/usr/bin/python3 -c "import torch;print(torch.__version__,torch.cuda.device_count())"
```

`nvidia-smi` 失败但 `/proc/driver/nvidia` 有内容 → 命名空间/容器遮蔽，不是驱动坏。
两者都空 → 真的没驱动或没卡。

---

## 2026-11-18 23:0x 补记：同一套核查跑在 C 机（4090）上的结果

按上面这份清单在本工作区所在的机器上又跑了一遍，结论不同：

| 项 | B 机（本文主体） | **C 机（当前）** |
| --- | --- | --- |
| 显卡 | RTX 5070 | **RTX 4090**（PCI `2684`，`GPU Firmware 570.133.20`） |
| `/dev/nvidia0` | 不存在 | **同样不存在**（`/dev` 只有 7 个节点） |
| `/dev` 遮蔽 | 10MB tmpfs | **10MB tmpfs，同一个模式** |
| 系统 Python | 3.10.12 + torch 2.14.0+cu130 | **3.8.10，无 torch** |
| CUDA toolkit | 13.0 | **11.8** |
| 显存 | 推测 12GB | **未知**（`/proc` 不暴露，需 `nvidia-smi`） |

**唯一不变的是根因**：硬件与驱动都在，用户态打不开设备节点。
新增的差异是 Python 侧——C 机连 torch 都没有，系统 Python 还卡在 3.8，
所以那边的问题不是「装什么 CUDA 版本」，而是「先弄一个 ≥3.9 的解释器」。

详见 [`local_machine.md`](local_machine.md)。

