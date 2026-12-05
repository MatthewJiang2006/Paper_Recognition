# 通用证据阅卷

通用阅卷入口为 [run_portable_grading.py](../scripts/run_portable_grading.py)。题干、参考解、评分表和每份答卷的裁图通过文件提供。另有[按识读置信等级复核](#按识读置信等级复核)的影子试验入口，使用同样的输入文件。

## 准备与冻结评分表

题目 JSON 使用 `max`、`prompt` 和 `answer`，分别表示满分、题干和参考解。若存在多种正确做法，可一并放入参考解。示例：

```json
{
  "max": 5,
  "prompt": "袋中有 3 个红球、2 个蓝球。不放回抽 2 球，求至少有 1 个蓝球的概率，说明理由。",
  "answer": "共有 10 种等可能选法，其中 3 种全红，概率为 1−3/10=7/10。也可直接计算恰好 1 个蓝球或 2 个蓝球。"
}
```

以下命令在仓库根目录运行。首次使用安装 `requirements.txt` 中的依赖，在环境中配置 `ARK_API_KEY` 和 `ZHIPU_API_KEY`。

```bash
.venv/bin/python scripts/run_portable_grading.py prepare \
  --question question.json --out outputs/grading_runs/example/rules
```

生成的 `rubric.json` 是试用评分表。每个评分点有 `points`（分值）、`evidence`（卷面须提供的证据）、`alternatives`（可接受的等价写法和省略）、`carry`（前错后续如何给分）和 `requires`（真正必需的前置评分点）。`id` 唯一，`part` 表示小问或留空。确实允许跨小问取证时，可用 `evidence_parts` 列出另外允许的小问。分值合计必须等于满分。允许独立给分或允许沿错误中间值继续给分时，`requires` 留空，由对应评分条件判断。

有历史成绩时，先对校准卷运行下节的 `grade`，再用该批的 `calibration_judgments.json` 拟合评分点分值。成绩 JSON 是匿名编号到整题分数的字典。目标依次是平均分差较低、大分差较少、偏差卷较少。所有并列最优分值组合写入输出，最终以接近试用细则的组合作为冻结值。默认枚举每点原分值上下 1 分、总分固定的组合。也可用 `--candidates` 提供完整候选分值组成的 JSON 数组。如果要比较给分条件也不同的版本，先用同一批旧卷分别运行各版本，再用 `--candidates` 传入包含 `rubric` 与对应 `judgments` 的完整候选数组。并列的完整细则会一并保留。

```bash
.venv/bin/python scripts/run_portable_grading.py calibrate \
  --question question.json --rubric outputs/grading_runs/example/rules/rubric.json \
  --judgments outputs/grading_runs/example/calibration/calibration_judgments.json \
  --history calibration_scores.json --out outputs/grading_runs/example/frozen
```

## 给分与自动复核

`cards.json` 是匿名编号到单题裁图路径的字典。相对路径以清单所在目录为准，例如 `{"a001":"crops/a001.jpg"}`。提供保留题目答题区且已经隐去姓名、考号和历史分数的裁图。已有冻结细则直接复用，缺历史分时可传试用细则。

```bash
.venv/bin/python scripts/run_portable_grading.py grade \
  --question question.json --rubric outputs/grading_runs/example/frozen/rubric.json \
  --cards cards.json --out outputs/grading_runs/example/grading
```

1. 豆包识读单题裁图，给文字、公式、图上标记、涂改和模糊笔迹编号，保留对应的上中下区段。
2. GLM-5.3-Flash 按冻结细则逐点判断。程序逐行核对引文和涂改，检查小问归属。模型可以列出多行编号，并逐行提供引文。原始回复留在请求记录中，证据文件保存可展示的转写和归一化文本。确定属于 JSON 转义错误的 LaTeX 会恢复。程序尝试核验数值、坐标、区间和部分多项式等式。证明和等价解法的逻辑由模型判断。
3. 评分点出现无来源引文、同一行支撑多个给分点、数值矛盾、数学核验疑点或会影响给分的模糊笔迹时，按可能影响的分值排序。程序记录可疑原行、可能的区段和受影响的评分点，再把对应裁图发给 GLM-OCR。多项引用同一处位置不明的笔迹时，可分别核对三个区段。复读先拆开公式数组，再对回原行。能确认同一处且可能改分的读法才作为新证据交给评分模型。等价读法沿用已有判断，冲突读法保留疑点。
4. 程序逐点计分并应用硬性前置条件。复核须有新卷面证据才能改分，证据仍有分歧时照样给暂定分。报告显示证据位置、具体理由和可能受影响的分值。

输出 `report.html` 可打开裁图和阅卷理由。其他产物包括 `predictions.json`、原始识读 `evidence.json`、局部复读目标 `reread_targets.json`、局部识读与对齐状态 `reread_evidence.json`、`flags.json`、`review_judgments.json` 和 `costs.json`。有有效回复的 API 请求保留在输出目录，可重跑原命令复用。题干、裁图、评分表或判分提示变更后使用新输出目录。整图请求无法形成有效转写时，程序独立重试三个局部裁图。局部仍无法返回时，程序保留断点并报告缺失。

## 按识读置信等级复核

[run_confidence_grading.py](../scripts/run_confidence_grading.py) 是单题批次的影子试验入口，使用豆包 Seed 2.1 Lite 识读和 GLM-5.3-Flash 评分。评分过程直接决定模拟自动出分、待人工或待补扫，省去评分后的独立审核。结果中的 `official_score` 始终为空。

1. 豆包看整题图和上中下三个重叠区，逐行输出文字、位置、小问、置信等级和具体疑符。可能漏抄的小问另记在 `gaps`，疑似裁掉笔迹则记在 `cutoff`。高、中、低是模型自报等级。
2. GLM 先看转写和评分细则。读法可能改变给分、引文有问题或小问可能漏读时，程序汇总需要看的区域。同一份答卷在一个看图请求中复核受影响的评分点。确认疑符的不同读法同分时，可以直接保留初评结论。
3. GLM 看图后分别报告逐行识读置信等级和评分点的判分置信等级。程序核对引用的原文和小问归属。确认整小问空白时可直接判不给分。豆包怀疑裁缺时，GLM 查看整题图，确认未裁缺后继续评分。
4. 相关评分点均已判清时按固定细则加总。看图后仍无法确认识读或判分的交人工，裁缺仍有疑问的转待补扫。暂定分只累加当前确认得分的评分点，待定点暂时计零。

在仓库根目录运行，凭据仍使用 `ARK_API_KEY` 和 `ZHIPU_API_KEY`。

```bash
.venv/bin/python scripts/run_confidence_grading.py \
  --question question.json --rubric rubric.json --cards cards.json \
  --out outputs/grading_runs/example/confidence
```

`line_confidence.json` 保存豆包逐行转写与置信等级，`first_judgments.json` 保存文字初评，`visual_targets.json` 与 `visual_judgments.json` 保存看图范围及判定。逐卷结果见 `predictions.json` 和 `report.html`，`costs.json` 按识读、初评和看图分别统计用量。同一输入、同一输出目录可以复用已有有效回复。

### 2026-11-30 同卷对照

杭州卷第 16–19 题各 20 份。两版使用同一批裁图和评分细则。旧版采用关键条件独立复查，新版使用逐行置信等级与评分期间按需看图。出分后对照 Excel 历史整题分，本批没有独立人工确认分。

| 指标 | 旧流程 | 置信等级试验 |
| --- | ---: | ---: |
| 模拟自动出分 | 3/80 | 13/80 |
| 模拟自动出分中与历史分相差不超过 1 分 | 3/3 | 11/13 |
| 模拟自动出分中与历史分相差至少 3 分 | 0/3 | 1/13 |
| 两版都有暂定分的 76 份中，与历史分相差至少 3 分 | 22/76 | 31/76 |
| 同一批 76 份的平均绝对分差 | 2.01 分 | 2.54 分 |
| 已记录 API 用量估算 | ¥1.51 | ¥1.66 |

新流程对 67 份发起看图请求，62 份取得有效回复。13 份模拟自动出分中，9 份由文字初评直接确定，4 份在看图后确定。余下 64 份待人工、3 份待补扫。第 16 题有一份两版均判 5 分、历史为 1 分，旧流程留待复核，新流程文字初评后直接通过。该结果仍用于影子试验。费用为用量估算，实际账单待核对。[本机对照汇总](../outputs/grading_runs/confidence_20261130/comparison.json) · [第 16 题试验报告](../outputs/grading_runs/confidence_20261130/q16/report.html)

## 阅卷 Agent 第一期

用 `replay` 可直接从已有的预测和证据生成影子报告，不调用模型。来源目录通常包含 `question.json` 和 `cards.json`。如果这两个文件保存于其他位置，可分别用 `--question` 和 `--cards` 指定。

```bash
.venv/bin/python scripts/run_portable_grading.py replay \
  --from-run outputs/grading_runs/portable_grading/q16 \
  --out outputs/grading_runs/agent_shadow/q16
```

新一批答卷可在原 `grade` 命令上加 `--agent-mode shadow`。影子报告展示自动通过、待人工和待补扫，`official_score` 始终为空。加 `--agent-mode live` 可在独立试点目录验证正式发布链路。Agent 模式下，丢失或损坏的裁图、重试后仍缺有效回复的单张卷会保留在结果中，同批其他答卷继续运行。仅在转写为空且裁图像素为均匀浅色时自动认定空白。其他疑似空白卷由人工确认。

`predictions.json` 中的 `total` 为内部计算结果，`status`、`official_score`、`reason_codes` 和 `disputed_points` 用于发布与复核。`evaluate` 会额外报告各状态数量、自动通过比例及自动通过卷与历史成绩的分差。需要导出正式成绩时运行以下命令。生成的 `official_scores.json` 只收录已发布的卷，保留真实零分。

```bash
.venv/bin/python scripts/run_portable_grading.py export --out outputs/grading_runs/agent_live/example
```

## 阅卷 Agent 第二期

用 `--agent-policy` 开启按题核查。[杭州卷配置](../scripts/hangzhou_agent_policies.json)覆盖 Q16–Q19，由题目 JSON 的哈希匹配版本。每条 `checks` 配置绑定一个评分点，其 `condition` 说明要核对的子条件。省略 `kind` 时核查证明；数值、坐标、方程和范围可以指定 `kind` 与 `expected`，由程序比较证据中的原值。配置可另填独立核查用的 `prompt`，以及需要负责人裁定的 `rubric_review`（评分点编号到理由的字典）。

```bash
.venv/bin/python scripts/run_portable_grading.py grade \
  --question question.json --rubric rubric.json --cards cards.json \
  --agent-mode shadow --agent-policy scripts/hangzhou_agent_policies.json \
  --out outputs/grading_runs/agent_stage2/grade

.venv/bin/python scripts/run_portable_grading.py replay \
  --from-run outputs/grading_runs/portable_grading/q17 \
  --agent-policy scripts/hangzhou_agent_policies.json \
  --out outputs/grading_runs/agent_stage2/replay_q17
```

如果保留了匿名源扫描页，可在 `grade` 加 `--scan-sources scans.json`。清单按答卷编号登记源页和相对坐标 `[左, 上, 右, 下]`，取值在 0 至 1 之间。请把 `expanded_box` 限定在可以给该题使用的匿名答题区域。检测到笔迹裁缺时，程序用这个框扩裁并重新识读。缺少源页或裁缺未解决时，答卷继续待补扫。

```json
{"a001":{"image":"anonymous/a001/page2.jpg","box":[0.05,0.09,0.33,0.91],"expanded_box":[0.05,0.09,0.33,0.95]}}
```

局部 OCR 会定位到原行。同一处笔迹影响多个评分点时，每种有足够判分依据的读法都成组重算并应用前置依赖。依据不足的读法保留待判。报告的 `score_bounds` 是将待确认评分点按依赖规则分别取最低和最高时的总分边界。`disputes.json` 记录需扩裁、局部识读、推导复核、口径裁定或人工核对的任务，含评分点、证据行、区段及已知读法。关键条件由独立的低价文本请求核对，未解决的推导任务进入待复核清单，供后续强模型或人员处理。

旧批次的 `replay` 使用已有识读和评分记录。缺少独立关键条件回复时，相关评分点保留待复核。重放已用相同配置运行过的批次可复用 `critical_judgments.json`。

当整题转写为空或只返回了印刷题号，且图像内部仍有多行墨迹时，Agent 会逐区段重读。重读没找回足够的作答行时，程序标记可能漏读，暂缓正式给分。

影子试验可使用 `--blank-form blank_crop.jpg` 提供同版、同裁切范围且已目视确认的整题空白底图。程序比对题号、印刷图形等固定内容，并在整张答题区查找额外笔迹。只有底图定位通过、额外痕迹低于检测阈值时，才跳过 API 并记录影子零分。可疑笔迹继续正常处理，底图与答卷的指纹和判断依据写入 `blank_form_checks.json`。

### 按图像位置复核小问归属

[局部裁片试验](../scripts/probe_portable_spatial.py)从影子批次选择待确认且会影响较多分值的小问。`--auto-probes` 结合已转写的小问标题、纵向区段与图像里的空白栏缝选取裁片。`--anchored` 将裁片与候选转写行一起交给模型，要求只返回能在图上确认的原行编号。试验产物保留拟调整的评分点、支持卷面行和其他待确认评分点，供评估后续正式规则。可对保存的模型回复加 `--report-only`，无需重复调用 API。

[未得分条件复核](../scripts/probe_portable_negative.py)在影子卷上把「看清了仍缺步骤」「小问无作答」和「可能漏读」分开。认可缺步骤时须能回到本小问已有的清晰笔迹。用空白解释不给分时，还要求另一轮看图有相同判断、现有转写没有归属冲突。编号重复、图像范围不足和其他未决争议继续保留待定。试验按题写入 `shadow/predictions.json` 与累计估算成本，可交给 `evaluate` 或 `audit-release` 对照。

未得分条件试验可加 `--selective-visual` 回放按需看图策略。只有确认空白可能解决最后一个待定分歧时，才纳入第二轮看图的用量。`visual_targets.json` 记录各题选中的答卷。原图复核发现可能漏判的笔迹时，可用 [正向条件复核](../scripts/probe_portable_positive.py)核对原行和完整评分条件。数值须按原式比较。拟补分的题次仍保留待定，并附待人工确认的卷面行。

[影子复核批次入口](../scripts/run_portable_guarded_trial.py)依次执行未得分条件复核、按需看图和正向条件复核。`--source` 指向含 `q16` 等题目录的基础影子批次，题目录包含原 `grade` 产物及 `question.json`、`rubric.json`、`cards.json`。使用 `--report-only` 可用同一输出目录重放已保存的回复与用量。先完成所有题次再加 `--summary-only` 汇总。可额外传入 `--history-dir` 对照历史分，或传入 `--human-dir` 和 `--billed-yuan` 核验目标。两个分数目录均按 `q16.json` 等文件名存放「匿名编号到分数」映射。

## 独立验收

验收卷应与校准、调试样本分开。生成所有预测之后，在本地导入历史整题分。检查初评和最终给分的平均分差及差至少 3 分的张数，以及两组大分差中被疑点筛出的比例。另记录疑点涉及至少 3 分的覆盖率、复核和复读比例、每份估算 API 成本。比较自动复核效果时看同一张卷的初评和复核后成绩。

```bash
.venv/bin/python scripts/run_portable_grading.py evaluate \
  --history heldout_scores.json --out outputs/grading_runs/example/grading
```

正式目标验收使用单独的人工确认成绩和本批实际 API 账单。先冻结配置并完成影子评分，再由阅卷人独立确认本批全部自动通过答卷。人工成绩文件以匿名编号为键，可同时包含待定卷的确认分。结算总额须覆盖从整图识读到最后一次重试的全部费用。

```bash
.venv/bin/python scripts/run_portable_grading.py audit-release \
  --human-scores confirmed_scores.json --billed-yuan 2.88 \
  --out outputs/grading_runs/example/grading
```

`release_audit.json` 分别检查自动出分率至少 85%、自动出分中相差至少 3 分的比例不超过 2%、实付 API 均价不超过 ¥0.03/题次。缺少自动通过卷的人工确认分或实际结算总额时，对应指标保持待核验。全部自动通过卷获人工确认后，报告附上大分差率的单侧 95% 置信上界。仍可用 `evaluate` 对历史分做开发阶段的回放比较。

可用 `build_portable_human_review.py --question question.json --rubric rubric.json --cards cards.json --out review.html` 生成独立复判页面。页面只展示题目、冻结细则和答卷，确认后可下载 `confirmed_scores.json` 交给 `audit-release`。

[validate_portable_grading.py](../scripts/validate_portable_grading.py) 将杭州试卷的既有冻结细则、匿名答卷和 Excel 接入这套程序。Excel 只供本地采样与验收。此批次规则保留原先的历史分值并列信息。

## 2026-11-24 盲测结果

复用了第 16 至 19 题原先冻结的步骤分，每题另抽 8 份未参与既有校准、调试或验收的答卷，共 32 份。另用一道抽球概率题实际生成试用评分表。在第 16 题原校准集的 40 份历史分上运行分值比较，程序核对了 244 套候选。盲测使用的分值沿用旧版冻结值。

| 题目 | 有有效初评 | 相差至少 3 分（初评 → 复核后） | 平均分差（初评 → 复核后） |
| --- | ---: | ---: | ---: |
| 第 16 题 · 三角形与最值 | 6 | 4 → 4 | 3.67 → 3.50 |
| 第 17 题 · 圆与距离最值 | 8 | 0 → 1 | 0.63 → 0.88 |
| 第 18 题 · 立体几何 | 8 | 5 → 4 | 3.38 → 3.50 |
| 第 19 题 · 椭圆与轨迹 | 8 | 0 → 0 | 0.75 → 0.75 |
| 合计 | 30 | 9 → 9 | 2.00 → 2.07 |

第 16 题另有两份未形成有效初评，豆包复核后都给出分数。其中一份与历史分差 1 分，另一份差 6 分。32 份最终结果都出了分，10 份相差至少 3 分。疑点筛查标记了 30 份，覆盖了这 10 份中的 9 份，7 份用过局部图像复读。API 用量按试算计价估算共 ¥0.671，每份约 ¥0.021。费用含本批已记录的重试，单独生成评分表的费用约 ¥0.003。

在有有效初评的配对样本中，复核未降低大分差张数，平均分差略增。筛查覆盖了多数大分差卷，但也标记了大量分差较小的卷。第 17 题有一份复核把“圆心到直线的距离加半径”当作整个最值论证，漏了全局上界及可达条件，最终成绩偏高。当前批次可用于验收和校验复核策略，自动改分尚未通过准确性门槛。

本机结果位于 `outputs/grading_runs/portable_grading/`。其中 `summary.json` 汇总全部结果，各题目录含 `report.html`，可查看裁图、分点理由和疑点。可用 `.venv/bin/python scripts/validate_portable_grading.py --report-only` 从已保存结果刷新报告，此命令只在本地运行。

## 复核改分规则

`grade` 默认使用 `new_evidence`，可通过 `--review-policy legacy` 回放旧规则。复核要改变一个给分点，须引用初评没有用过的清晰卷面证据，或用同一区段的复读结果补清原先含糊的笔迹。重引同一处笔迹、重复抄写同一公式、引用划掉的内容，均不足以改分。仍有分歧时保留初评的暂定分，报告同时给出两边理由和涉及分值。初评请求失败时沿用补判，单独统计。

另抽第 16 至 19 题各 8 份新答卷，沿用冻结评分表，旧规则和新规则共享识读、初评与复核回复。历史成绩只用于验收。

| 指标 | 初评 | 旧复核规则 | 新复核规则 |
| --- | ---: | ---: | ---: |
| 与历史相差至少 3 分 | 7 | 6 | 5 |
| 平均分差 | 1.72 | 1.56 | 1.50 |
| 相差不超过 1 分 | 18 | 19 | 20 |

32 份均有有效初评。新规则改动 3 份的整题分，其中 2 份更接近历史分，1 份更远。第 18 题少了 2 份大分差，第 19 题多了 1 份，另外两题没有变化。触发复核的仍是 26 份，新规则最终的 5 份大分差卷均被标记。整批共估算 ¥0.486，平均 ¥0.0152/份，新规则判断使用已拿到的证据和回复，无额外 API 请求。整体达到大分差减少且平均分差不增加的上线条件，默认启用新规则。

结果位于 `outputs/grading_runs/portable_review_evidence/comparison.json`，各题的 `new_evidence_report.html` 保留逐点判断。从保存的模型回复重新计算无需请求 API：

```bash
.venv/bin/python scripts/compare_portable_review.py --out outputs/grading_runs/portable_review_evidence
```

## 按影响分值安排复核

可用 `grade --triage by_impact` 试用。答卷的疑点照常写入报告，程序另外决定安排哪些局部复读和判分复核。支持 `--triage all` 显式使用原先的触发方式。

- 先找会改变分数的信号，例如可疑的负号和分母、与已给分判断矛盾的式子、无对应笔迹的得分引文、转写中已标出的卷底裁切。单纯重复使用同一行或程序暂时无法核验某式，仍记录为疑点。
- 将同一份卷上受影响的评分点合并，计入必须依赖它们的后续评分点，同一点最多计一次。累积可能影响至少 3 分时安排复核，同一区段只发一次图片。初评服务失败时继续补判。
- 有读图线索的点先交给 OCR。复读用独立识读结果对照原来那一行，数学量等价或找不到可信对应时，保留疑点和暂定分。发现可能改变给分的读法时才发判分模型。只有现有裁图里的笔迹能够复读，完整落在图外的内容仍需扩展输入裁图。
- 初评失败以外，最终改分继续要求新增卷面证据。报告中的疑点、区段复读和判分请求分开统计。

### 新样本对照

固定评分表和“有新证据才改分”的规则后，另抽第 16 至 19 题各 8 份新答卷。两套流程使用相同的首轮转写和评分。按分值筛查只调用自己选中的复读与判分请求，与对照完全相同的请求复用对应回复。历史分留在本地对照。

| 指标 | 原触发方式 | 按分值筛查 |
| --- | ---: | ---: |
| 报告标记疑点 | 30 份 | 30 份 |
| 实际获得局部复读或判分复核回复 | 30 份 | 5 份 |
| 已记录的局部复读与判分请求 | 38 次 | 6 次 |
| 实际复核覆盖的初评大分差卷 | 10/10 | 2/10 |
| 最终相差至少 3 分 | 10 份 | 10 份 |
| 最终平均分差 | 2.28 分 | 2.22 分 |
| 单独运行的 API 估算 | ¥0.592 | ¥0.521 |

两套流程的报告均标出了 10 份初评大分差卷，按分值筛查只实际处理了其中 2 份。例如第 17 题 136 号卷有一处无对应卷面引文的给分判断，独立计算可能只影响 2 分，程序因此跳过了该卷的实际复核，最终与历史相差 4 分。该卷还存在其它程序未能核验的式子。第 17 题 3 号卷有多个得分点依靠位置未确定的笔迹，整题最终也相差 4 分。此次门槛和信号过于保守，实际覆盖率未通过验收，默认仍为 `all`。

两个流程合计估算花费 ¥0.597。结果在 `outputs/grading_runs/portable_review_triage/comparison.json`，两组逐卷输出位于 `control` 和 `targeted` 子目录。可使用下列命令从已保存的结果重新统计：

```bash
.venv/bin/python scripts/compare_portable_triage.py --out outputs/grading_runs/portable_review_triage --report-only
```

## 跨行取证、局部复读与按推导段筛查

`grade --triage grouped` 可试用按推导段筛查。程序把同一笔迹、同小问且相距不超过两行的疑点、以及存在硬性前置关系的评分点合在一起。至少有一项明确的证据疑点且合计可能影响 3 分时安排复核。每个评分点和裁图区段都去重。单独出现的数学式未能核验或重复引用只做标记。默认使用 `all`。

旧回复回放确认，第 17 题 35 号卷的三行引文与末尾分数可以核对，初评由 3 分变为 6 分，涂改内容仍不可作为证据。第 18 题 479 号卷两次局部识读均返回，坐标和末尾根号对回原行。限定范围重判后，最终正弦结论补回 1 分，仍有笔迹与推导分歧。

第 16 至 19 题每题另抽 8 份，共 32 份。两组共用修复后的识读、初评、评分表和复核改分规则。初评有 10 份大分差，报告为其中 8 份标出疑点。

| 指标 | 全量复核 | 按推导段筛查 |
| --- | ---: | ---: |
| 初评大分差实际拿到复核回复 | 8/10 | 4/10 |
| 最终相差至少 3 分 | 11 | 10 |
| 最终平均分差 | 2.03 | 1.94 |
| 局部复读 / 判分请求 | 11 / 23 | 6 / 7 |
| 单独运行估算每份 | ¥0.01687 | ¥0.01557 |

筛查保住了这批卷的初评分数，漏过 4 份全量方式能发起复核并收到回复的大分差卷，因此仍为试验模式。两组各有一份卷取得可能改分的新读法，最终仅全量复核改了一份卷。该卷第 18 题 703 号从 4 分改为 1 分，历史是 5 分。8 份初评完全等于历史分，按推导段的最终结果有 17 份相差不超过 1 分。此批历史分仍只有整题总分。

结果见 [新样本对照](../outputs/grading_runs/portable_evidence_repair/verified/comparison.json)。不请求 API 即可用下列命令重新汇总同一批结果。

```bash
.venv/bin/python scripts/compare_portable_triage.py \
  --out outputs/grading_runs/portable_evidence_repair/verified --report-only
```

## 局部识读的实测效果与候选模型

当前用 GLM-OCR 复读原卷局部。第 18 题 479 号卷重读两张裁图，坐标和末尾根号都对回了原行。评分模型引用复读后的 `2√13/13`，补回 1 分。两张裁图的识读费用合计约 ¥0.000441。证明中的 `OB` 是否带平方仍有冲突，相关分数保留疑点。见[局部识读记录](../outputs/grading_runs/portable_evidence_repair/replay/q18_479.json)和[局部重判记录](../outputs/grading_runs/portable_evidence_repair/replay/scoped_review/result.json)。

在另外 32 份新答卷的全量复核流程中，8 份卷共发出 11 次局部识读请求。只有 1 份找到了能对回原行、可能改分的新读法，最终该卷分数未变。这组数据衡量了裁图选择、识读、对齐和判分合起来的收益。评估笔迹识别准确率还需要逐字参考转写，Excel 只提供整题历史分。见[新样本对照](../outputs/grading_runs/portable_evidence_repair/verified/comparison.json)。

### 国内 API 候选与价格

以下是 2026-11-24 核对的人民币价格。候选模型的本项目实测结果待补。

| 模型 | 价格与额度 | 试验用途 |
| --- | --- | --- |
| 智谱 GLM-OCR | 输入、输出各 ¥0.20 / 百万 token | 当前局部复读基线。 [智谱定价](https://docs.bigmodel.cn/cn/guide/start/pricing) |
| 百度 PaddleOCR-VL 1.6（0.9B） | 按量 ¥0.05 / 页。实名认证个人 200 页、企业 1,000 页免费测试额度 | 优先比较。返回公式和行级位置，便于对回原卷。 [百度 API](https://ai.baidu.com/ai-doc/OCR/3mi73at9o) · [百度定价](https://ai.baidu.com/ai-doc/OCR/rmvt5uvkv) |
| 百度 Unlimited-OCR 2 | 限时 ¥0.02 / 页。实名认证新用户每月 2,000 页免费额度 | 候选，用多行推导裁图检查阅读顺序和公式完整性。 [百度价格与额度](https://ai.baidu.com/support/news?action=detail&id=3291) |
| 智谱 GLM-4.6V-Flash | 官方定价页标为免费 | 通用视觉对照，用提示词指定要照抄的位置。 [智谱定价](https://docs.bigmodel.cn/cn/guide/start/pricing) |

### 下一轮怎么比较

1. 挑 30–50 张匿名局部裁图，覆盖根号、负号、分母、指数和多行推导，并保留一批原本读得清的裁图用于检查误改。先用免费额度测试 PaddleOCR-VL，同一张图也交给 GLM-OCR。
2. 共用同一份初评、同一套冻结评分表、证据对齐程序和判分模型。记录每个模型的原始读法、能否对回原行、是否改变给分，以及每张裁图成本。预测完成后，再用本机 Excel 的整题分比较改分后更接近或更远的数量、相差至少 3 分的答卷数和平均分差。
3. 如果候选能减少大分差，且新增误改和费用可以接受，再用它处理一笔看错就会明显改分的局部。PaddleOCR-VL 免费额度用尽后，单页 ¥0.05，高于上一轮整道题平均约 ¥0.017 的阅卷费用。
