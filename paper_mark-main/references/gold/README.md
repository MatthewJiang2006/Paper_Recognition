# 金标（人工转录基准）

这里是我（助手）逐条看原图手写、人工抄出来的**标准答案**，用来量化模型到底差多少。
不是试卷的「标准解法」，而是「纸上到底写了什么」——包含学生写错的地方，一字不改。

## 怎么做的

1. `transcribe --pdf ... --split-pages --pages 3` 把答题卡渲染成 300dpi 图片；
2. 用 `split_bands_by_lines` 按行间空白切成 4~6 行一条；
3. 每条放大 1.6~2.2 倍后逐条人工识读，写成 Markdown + LaTeX；
4. 实在认不出的局部写 `[无法辨认]`，被划掉的写 `~~内容~~`，不做任何「纠正」。

## 现有文件

| 文件 | 对应 | 说明 |
| --- | --- | --- |
| `p002_col1_Q17.md` | 答题卡第 2 页第 1 栏（17 题，15 分） | 字迹清楚，可信度高 |
| `p002_col2_Q18.md` | 第 2 栏（18 题，17 分） | 涂改很多，个别行是「划掉后重写」，可信度中 |
| `p002_col3_Q19.md` | 第 3 栏（19 题，17 分） | 连笔最重，末行只认出右半段 |

## 怎么用

```bash
.venv/bin/python scripts/score_gold.py \
    --pair references/gold/p002_col1_Q17.md outputs/markdown/StudentPaperScanning_p002_lines1.md \
    --pair references/gold/p002_col2_Q18.md outputs/markdown/StudentPaperScanning_p002_lines2.md \
    --pair references/gold/p002_col3_Q19.md outputs/markdown/StudentPaperScanning_p002_lines3.md
```

输出四列硬指标：

* **CER**：归一化字符错误率（编辑距离 / 金标长度）。>1 说明输出比金标还长，通常是复读或编造。
* **长度比**：输出字符数 / 金标字符数。0.8~1.1 说明「抄全了但抄错」，6 以上说明跑飞了。
* **行命中**：金标每一行能否在输出里找到相似度 ≥ 0.75 的对应行。
* **粘连 / 编造行**：一行里两个以上等号的行数（跨行算式被缝合），以及凭空多出来的行数。

## 可信度声明

金标是**一个人**（本助手）看图的判读，不是官方答案；学生涂改多的地方可能与真实意图有偏差。
它的用途是**同一批文件之间的相对比较**（改参数前后），不适合当作绝对正确率对外汇报。
