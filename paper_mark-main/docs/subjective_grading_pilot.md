# 主观题评分试算

第 16 至 19 题使用同一入口。每题的原题、参考结果、独立转写重点和卷面证据条件放在 [题目配置](../scripts/hangzhou_subjective.json)。卷面证据条件按可独立核对的步骤编写，接受数学上成立的等价解法。

当前低价试算使用 [低价判分入口](../scripts/run_low_cost_grading.py) 和 [第 17 题局部复核入口](../scripts/review_low_cost_q17.py)。下面的早期试算命令对应历史模型组合。

| 题号 | 满分 | 历史分 | 答题区 | 优先核对的证据 |
| --- | ---: | --- | --- | --- |
| 16 | 15 | R 列 | 第 1 页右栏 | 角关系和主方程。第二问分别核对上界、能取到及最终结论。 |
| 17 | 15 | S 列 | 第 2 页左栏 | 面积方程和两个坐标。第二问核对切点弦、定点和最大距离。 |
| 18 | 17 | T 列 | 第 2 页中栏 | 面面垂直的论证，线面角正弦，三种直角顶点及可行参数。 |
| 19 | 17 | U 列 | 第 2 页右栏 | 椭圆方程、斜率多解、重心轨迹、限制和对称性证明。 |

## 推断、评分和验收

1. 每题提前锁定 40 张验收卷、20 张调试卷，再按历史总分分层抽取 40 张推断卷。第 16 题排除了上一轮的 64 张，四题分别锁定抽样。API 接收匿名题区裁图或转写，历史分只在本机读取。
2. Flash 抄写推断卷的笔迹，Max 判断每个评分点是否有证据。程序在整题满分固定的前提下，把每个评分点的设定分值上下试 1 分，最低 1 分。先比较平均绝对分差，再比较完全一致张数、大分差张数和离设定值的距离。保存打平方案的分值范围，固定一套细则供后续评分。
3. 用冻结细则整图初评，同时由 Flash 看整题和三张重叠放大图独立抄写，再由 Max 依据抄写判定评分点。两路状态不一致，或独立判断认为笔迹歧义会影响该点时，让豆包看原图和相关放大区，Max 只在程序标出的评分点上参与复判。每项分值和总分由脚本计算。
4. 调试组比较三种采用复读结果的方式。第一种在豆包与整图一致或首读看不清时采用豆包的证据。第二种以独立首读为主，豆包补看不清的项目。第三种优先采用豆包读清的结果。按大分差张数、平均分差、完全一致张数定下每题的方式，再跑验收组。持续分歧给暂定分，逐项保留得失分依据、其他可能分值和疑点。
5. 先保存验收分数，再读取验收卷历史分。比较两种初评和最终分数，统计至少 3 分的分差、疑点覆盖和 API 用量。本轮批量验收采用两层标准。相对整图初评，至少 3 分的分差张数下降且平均分差不上升。扩批时另要求 40 张中相差不超过 1 分的至少 32 张，至少 3 分的分差至多 4 张。这是本轮试算门槛。

## 运行和复用

在项目根目录运行。API 密钥从项目的 `.env` 或环境变量读取。分阶段的模型返回保存到本机，重跑会复用已有响应。

```bash
.venv/bin/python scripts/run_subjective_grading.py 16 all
.venv/bin/python scripts/run_subjective_grading.py 17 all
.venv/bin/python scripts/run_subjective_grading.py 18 all
.venv/bin/python scripts/run_subjective_grading.py 19 all
```

可以用 `prepare`、`calibrate`、`tune`、`holdout` 分阶段执行。已有分数可用 `evaluate` 重生成报告。输出目录默认是 `outputs/grading_runs/subjective_pilot/q题号/`，包含 `rubric.json`、`policy.json`、`holdout_predictions.json`、`holdout_risk_before_reread.json`、`holdout_summary.json`、`holdout_report.html`。

用冻结细则给新卷打分时，`score` 读新卷标号和扫描图。将每行一个匿名卷号存为 `ids.txt`，用 `--scans` 指定扫描目录，并用独立目录保存结果。这一步可以在没有成绩表的情况下执行。

```bash
.venv/bin/python scripts/run_subjective_grading.py 16 score \
  --frozen outputs/grading_runs/subjective_pilot/q16 \
  --ids ids.txt --scans data/student_answer/Math_masked \
  --out outputs/grading_runs/subjective_pilot/q16_new
```

同一套试卷可把新题加入 JSON。换试卷可以用 `--config`、`--workbook` 和 `--out` 指定。输入 Excel 的第一列为「学生标号」，题目列用「题号(满分)」作为表头。裁图由对应的页码和相对坐标定位，扫描文件按匿名卷号子目录查找。遇到跨页题或答题区随版面变化时，需要提供相应的裁图配置或先整理为一致的答题区。

## 本轮试算结果

每题验收 40 张。下表中的大分差指与历史成绩相差至少 3 分。完整流程在整图初评和独立转写之后加入了豆包局部复读。百炼在验收中返回欠费。第 16、18、19 题分别有 30、34、1 张的至少一个原定千问步骤由豆包补齐。第 17 题按原模型组合跑完。

| 题号 | 推断的各小问满分 | 最终与历史完全一致 | 最终相差不超过 1 分 | 大分差张数，初评 → 独立转写 → 完整流程 | 初评 → 最终平均分差 | 复读张数 | 抓到的最终大分差 |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| [16](../outputs/grading_runs/subjective_pilot/q16/holdout_report.html) | 7、8 | 10 | 21 | 12 → 17 → 15 | 1.700 → 2.125 | 30 | 13/15 |
| [17](../outputs/grading_runs/subjective_pilot/q17/holdout_report.html) | 7、8 | 21 | 26 | 12 → 6 → 8 | 1.450 → 1.075 | 30 | 7/8 |
| [18](../outputs/grading_runs/subjective_pilot/q18/holdout_report.html) | 5、7、5 | 5 | 22 | 18 → 16 → 15 | 2.950 → 2.325 | 30 | 12/15 |
| [19](../outputs/grading_runs/subjective_pilot/q19/holdout_report.html) | 5、6、6 | 14 | 34 | 2 → 2 → 1 | 0.825 → 0.875 | 14 | 1/1 |

细则和逐项分值见 [16 题](../outputs/grading_runs/subjective_pilot/q16/rubric.json)、[17 题](../outputs/grading_runs/subjective_pilot/q17/rubric.json)、[18 题](../outputs/grading_runs/subjective_pilot/q18/rubric.json)、[19 题](../outputs/grading_runs/subjective_pilot/q19/rubric.json)。第 16 题有 2 套分值在推断组打平，第 19 题有 3 套打平。表中的分配是冻结的一组试算值。历史表只记录题目总分。

- 第 16 题 55 号，卷面末行角标写法和前面有效关系存在归属冲突。第二问的分数链也有可见的不等号问题。整图初评 14 分，独立转写后 8 分，局部复读后 9 分，历史 15 分。这个例子需要分别核对所求角、已写出的等价推导和不等号对证明的影响。
- 第 17 题 363 号，复读后把「固定直线情况下，圆上点的最远距离等于圆心到直线的距离加半径」当成已经优化所有可变直线 `AB`。这是把局部最值当成全局最值，给分偏宽。整组复读引入了 2 张新的大分差卷，复读前的大分差卷仍存在。
- 第 19 题 511 号，整图初评 7 分，最终 2 分，历史 7 分。独立转写把 `a²=4` 读成了 `a²=24`，同时评分理由误判了卷面中正确的消元式。两处需要分别处理识读和数学核验。

104 张验收卷触发了按卷面分歧复读，圈出最终 39 张大分差卷中的 33 张。复读清单在读取验收历史分以前生成。四题均未达到本轮扩批门槛。

已保存返回按常规在线推理刊例估算，四题合计约 ¥39.64，占大头的是 Max 判定，约 ¥37.05。四题 160 张验收卷的评分调用约 ¥18.29，折合约 ¥0.114/题次。估算含已记录的格式重试，实际扣费看各平台账单和额度抵扣。见[百炼 Max 单价](https://help.aliyun.com/zh/model-studio/qwen3-8-max)、[Flash 单价](https://help.aliyun.com/zh/model-studio/qwen3-8-flash)和[火山方舟模型价格](https://docs.volcengine.com/docs/ark/model-pricing?lang=zh)。
