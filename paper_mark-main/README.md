# PaperMark · 数学答题卡试算

PaperMark 用匿名答题卡裁图试评数学主观题，输出逐点评分、卷面依据和待处理疑点。杭州卷第 15–19 题已有试算记录。历史 Excel 整题分用于细则校准和试算对照。

## 最新试验 · 按识读置信等级复核

豆包逐行转写并标记置信等级。GLM 按评分细则初评，只在笔迹或漏读疑点可能影响给分时看图。评分点判清后直接加总，仍有争议则交人工。这个入口在评分过程中完成判断，省去评分后的独立出分审核。

2026 年 11 月 30 日用第 16–19 题各 20 份答卷做同卷对照。模拟自动出分从 **3/80 增至 13/80**。两版都有暂定分的 76 份中，与历史分相差至少 3 分的从 **22 份增至 31 份**。新流程 API 用量估算约 **¥0.021/题**，本轮仅用于影子试算。[运行方法和逐项结果](docs/portable_grading.md#按识读置信等级复核)

## 第 15 题早期试算

早期试算用 Qwen3.8 Max 整图评分，再独立转写最终概率，比较两次读法会造成的分差，必要时回看争议笔迹。同一批 40 张卷中，31 张与历史总分一致，34 张相差不超过 1 分。分歧筛查选出 3 张可能相差 5 分的卷子，覆盖了实际与历史总分相差 5 分的那张。

- [候选评分细则](outputs/grading_runs/q15_rubric_inference/focused_rule.json)
- [逐张转写及评分](outputs/grading_runs/q15_qwen38_probability/report.html)
- [分歧清单与争议笔迹](outputs/grading_runs/q15_qwen38_probability_conflicts/report.html)
- [优化日志](optimization_log.md) · [当前边界与后续验证](optimization_direction.md) · [标注说明](ANNOTATION.md)

原卷解析位于 `data/paper/`，答题扫描和历史成绩位于 `data/student_answer/Math_masked/`。这些数据及含答题笔迹的试算产物保存在本机。

## 接入其他题目

通用阅卷入口读取题干、参考解、评分表和匿名答题裁图。换题时更新这些文件，沿用同一套识读、核验、自动复核和计分程序。已有评分表可以直接复用，新题可以先生成试用细则，有历史分时再比较候选规则并冻结。见[通用证据阅卷](docs/portable_grading.md)。

手写公式复读的实测效果、国内 API 价格和对照试验见[局部识读的实测效果与候选模型](docs/portable_grading.md#局部识读的实测效果与候选模型)。

第 16 至 19 题既有细则和早期试算记录见[主观题评分试算](docs/subjective_grading_pilot.md)。其他方案见[优化方向](optimization_direction.md)和[单题评分配置模板](docs/grading_question_template.md)。

第 16 题已用一批卷子推定步骤分，并用单独留出的答卷试算。见[第 16 题评分试验](docs/q16_grading_trial.md)。

## 回放第 15 题早期试算

用 Python 3.10 或更新版本，安装 `requirements.txt`。以下命令从已保留的原始返回生成报告，无需再请求 API。

```bash
PYTHONPATH=src python outputs/grading_runs/q15_qwen38_probability/grade_probability.py finish
PYTHONPATH=src python outputs/grading_runs/q15_qwen38_probability_conflicts/check.py finish
```

在本机现有清单和裁图上重新读取时，将相应命令的 `finish` 改为 `read`。脚本会复用已有 API 返回，补齐缺失请求。若需要发起请求，在环境变量或本地 `.env` 中配置 `DASHSCOPE_API_KEY`。分歧小图的位置适用于本轮样本。

测试可用 `PYTHONPATH=src:scripts python -m pytest -q`。
