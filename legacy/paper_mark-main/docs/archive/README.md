# 归档文档

这些文档写于清空重做**之前**（2026-11-19 之前），描述的是已删除的模块。
留在这里是为了查历史，**不要照着做**。

| 文档 | 原内容 | 为什么过时 |
| --- | --- | --- |
| `structure.md` | 精简后的代码结构（7188 行） | 之后又清空了 10716 行，现在 3405 行 |
| `semantic_inference.md` | 字形候选消歧（`semantic.py` 253 行） | 该模块已删 |
| `reproduce.md` | 评测复现流程（`eval/` 11 个脚本） | `eval/` 已清空 |
| `gpu_status.md` | GPU 状态排查 | 环境已变，结论不再适用 |
| `remote_inference.md` | 远程推理方案 | 已改为单机闭环 |
| `remote_4090_2004.md` | 远程 4090 机器（Ubuntu 20.04） | 已弃用 |

## 还有效的文档在上一级

| 文档 | 内容 |
| --- | --- |
| [`../architecture.md`](../architecture.md) | **当前代码结构**，从这里开始 |
| [`../module_workflow.md`](../module_workflow.md) | 模块开发与冻结流程 |
| [`../legacy_layout_detect.md`](../legacy_layout_detect.md) | 版面自动分块的失败边界（历史结论，仍有参考价值） |
| [`../local_machine.md`](../local_machine.md) | 本机实测清单 |
| [`../vlm_local_deploy.md`](../vlm_local_deploy.md) | VLM 部署实测（30B 模型、Vulkan、速度） |
| [`../single_machine_plan.md`](../single_machine_plan.md) | 单机方案（部分内容可能已过时） |
