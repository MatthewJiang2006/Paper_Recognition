# AGENTS.md — PaperMark 接手说明

本文件写给即将接手本项目的 Codex / 后续智能体。**先读完本文件，再动任何代码或数据。**
它会告诉你：哪些事绝对不能做、这套卷子怎么批、代码在哪、踩过哪些坑、当前处于什么状态。

配套文档（按顺序读）：
- `README.md` — 面向专家/评审的项目展示（评分矩阵、智果工作流、误差表）
- `docs/PACKAGING.md` — 部署、迁移包、命令示例
- `FROZEN-CONFIG.md` / `frozen-config.json` — 冻结配置与 SHA256 校验清单
- `paper_mark-main/scripts/agentarts_grading/API-CONTRACT.zh-CN.txt` — 智果工作流接口契约

---

## 0. 红线（违反则结果作废，用户会直接否定）

1. **评分只允许 ARK 豆包 与 智谱 GLM 两个模型 API 参与。**
   - 选择题 Q1–11：本地 OMR 代码（像素阈值算法，确定性；不是模型，属既有链路）。
   - 填空题 Q12–14：豆包单模型直连火山 ARK（`grade_fill_doubao.py`）。
   - 解答题 Q15–19：华为云智果 AgentArts 工作流（N02 豆包盲读 + N04 GLM 判分 + N05 代码校验）。
   - **严禁**用助手自身的视觉/推理能力去读答题卡裁图或扫描件，然后给出分数、判对错、比答案——一律视为伪造。不得引入第三个模型或服务参与评分。
2. **`paper_mark-main/.cache/` 下任何 `fill_q12.json` / `fill_q13.json` / `fill_q14.json` / `fill_q*_review.json` 来历不明，不是标准答案，不得引用。**
   填空题唯一答案键：`paper_mark-main/.cache/hangzhou-2611-fill-materials.json`（12 = `-3/5`，13 = `√14/4`，14 = `1/3`，各 5 分；来源为答案 PDF 第 1 页经豆包转写 + 数学卷第 3 页题干）。
3. **不要改冻结配置**：工作流固定版本 `1796482307864`、`paper_mark-main/scripts/agentarts_grading/evidence-rules.json`、`frozen-config.json`、评分配置 `data/cache/mid500_full_config.json`。
   如需改动（用户明确要求时），必须同步更新 `frozen-config.json` 里的 SHA256 并用 `./pm tools/check_env.py` 复核。
4. **密钥绝不入库**：`.env` 只在本地（600 权限，已 gitignore）。不把 AK/SK、API key、真实私有桶名写进任何文档、注释、提交。
5. **不要复活用户已否定的做法**：
   - `.desktop` 桌面入口——本机 Nautilus 双击固定为文本打开，已改用根目录 ELF 启动器「启动阅卷界面」。
   - 首页「待人工复核清单」卡片——用户要求删掉（后端 `/api/pending` 保留，前端不显示）。单卷结果页的「待人工复核」卡片保留。
   - 进度页角标文案是「批改中」，不是「整卷重批中」。
6. **不擅自扩范围**：对用户指令不做多余改动；改完明确说明改了什么、验证了什么。

---

## 1. 项目一句话

**PaperMark**：数学答题卡自动阅卷（适配卷：2611 高二杭州（含周边）2026 学年第一学期期中，19 题 / 150 分，1120 份已打码答卷）。
输入答题卡序号 → 输出总分、逐题得分、每个给分点的卷面证据、以及没出结果需人工复核的题号。带本地网页 GUI；主观题判分走华为云智果（AgentArts）工作流。

评分矩阵（总计 150）：

| 题号 | 题型 | 满分 | 判分方式 |
|---|---|---|---|
| 1–8 | 单选 | 40（每题 5） | 本地 OMR，答案键 `D B B C A C B D` |
| 9–11 | 多选 | 18（每题 6，少选给 2/4 分） | 本地 OMR，答案键 `AB BD ABD` |
| 12–14 | 填空 | 15（每题 5） | 豆包单模型直连 ARK，一次完成识读+比对 |
| 15–19 | 解答 | 77（13/15/15/17/17） | 智果工作流：豆包盲读 + GLM 逐点判分 + 代码校验 |

选择题答案键在 `gui_server.py` 的 `CHOICE_KEY`；各题满分读 `data/cache/mid500_full_config.json`。

---

## 2. 两条链路（怎么跑）

### 2.1 网页阅卷界面（日常入口）

```bash
./start-gui.sh                 # 启动，默认 http://127.0.0.1:8848/
./start-gui.sh 550             # 启动并直接打开第 550 份卷
PORT=9000 ./start-gui.sh       # 换端口
./start-gui.sh --no-open       # 只启动不唤起浏览器
./start-gui.sh --stop          # 停止
./启动阅卷界面 550              # 根目录 ELF 双击启动器（等价，参数原样传给 start-gui.sh）
```

- 后端 `paper_mark-main/scripts/gui_server.py`（标准库 `http.server`，零依赖），前端 `paper_mark-main/scripts/gui/index.html`（单页）。
- 路由：`GET /api/paper?no=` 读某卷结果；`GET /api/papers` 列有结果的卷；`GET /api/status?no=` 任务进度；`GET /api/pending` 汇总待复核项；`POST /api/grade?no=N[&force=1][&only=fill]` 启动评分。
- **用户指定的行为**：输入卷号（回车/点查询/点卷号标签）一律**忽略缓存、强制整卷重批**——后端先把旧批次与 run 目录改名归档（`_stash()` → `.cache/archive/<原名>-<时间戳>/`），再走 prepare → fill → cloud 全流程，不弹确认框。
- 带 `?no=N` 打开页面只 `display()` 现有结果，刷新不重批、不重复扣 API 费用。
- 进度页角标「批改中」；云端按已落盘的 `q15..q19.json` 计数显示 `云端识读与判分 · n/5 题完成`，并显示已用时间。
- 结果页：总分（仅计已确定部分）+ 三段得分 + 19 行逐题得分；**未出结果的题号显式列出**（顶部一行 + 独立「待人工复核」卡片），原因翻成人话（`gui_server.REASON_TEXT`）。
- **分数会漂移**：同一卷重批结果可能差几分（如 550 先后 80 与 76）。用户明确说"来回跳没关系，但没出结果的题号必须写出来，供后期人工复核"——所以不保留旧分、不补 0 分、不拿旧分顶新分。

### 2.2 手动/脚本链路

```bash
# 自检（不联网、不打印密钥）
./pm tools/check_env.py

# 1) 预检/组卷：读卡 + 裁切 + 填空裁图 + 主观题裁图
./pm paper_mark-main/scripts/prepare_agentarts_paper.py \
  --paper "2611 高二杭州（含周边）2026 学年第一学期期中" \
  --config data/cache/mid500_full_config.json \
  --materials paper_mark-main/.cache/paper-materials/math-2611-questions.json \
  --choice-key D B B C A C B D AB BD ABD \
  --student <卷号> --out paper_mark-main/.cache/agentarts-paper-<卷号>

# 2) 填空题（豆包直连 ARK）
./pm paper_mark-main/scripts/grade_fill_doubao.py \
  --batch paper_mark-main/.cache/agentarts-paper-<卷号> \
  --key paper_mark-main/.cache/hangzhou-2611-fill-materials.json \
  --out paper_mark-main/.cache/agentarts-paper-<卷号>-run/fill_graded \
  --q13-page data/Mask_Data/Math/Math_masked/<卷号>/数学原卷扫描_第1页.jpg

# 3) 解答题（智果工作流；run 目录里必须有 questions.json + crops/）
./pm paper_mark-main/scripts/run_q15_q19_agentarts_trial.py \
  paper_mark-main/.cache/agentarts-paper-<卷号>-run --allow-agentarts-upload
```

要点：
- `prepare_agentarts_paper.py` 的产物在 `<base>/cloud/`（`questions.json` + `crops/`）；正式跑需把这两个复制到 run 根目录（`gui_server.pipeline()` 会自动做）。run 目录已有结果目录时会被拒（"结果目录须为空缺"）。
- `run_q15_q19_agentarts_trial.py --prepare-only` 传**批次根目录**（它内部取 `root/cloud`）；传 `-run` 会报错。
- 耗时参考：读卡约 5 秒、填空约 7 秒、云端解答题 7–15 分钟（单题首试 70–90 秒；被 N05 驳回一次重试约 +100 秒；同题最多 5 次，最坏 15 分钟）。

### 2.3 验证

```bash
# 语法
./pm -m py_compile paper_mark-main/scripts/gui_server.py

# 单元测试（必须忽略两个依赖未装 markdown 包的报告测试，否则 collection error）
./pm -m pytest paper_mark-main/tests -q \
  --ignore=paper_mark-main/tests/test_report_compare.py \
  --ignore=paper_mark-main/tests/test_report_markdown.py
# 当前基线：168 passed, 5 skipped

# 前端（本机无 Chromium，snap Firefox headless 截图不出文件）：
# 用 node --check 校验抽出的 <script>；用 jsdom + fetch stub 跑 index.html 检查 DOM。
# jsdom 装在 /tmp 临时目录，不要写进工程。
```

---

## 3. 目录与关键文件

```
Paper_Recognition/（= 包内 PaperMark/）
├── pm                         一键启动器：source .env + 设 CA 环境变量 + 用 runtime/bin/python 执行
├── start-gui.sh               界面启动脚本（相对路径；日志 .cache/gui/server.log）
├── 启动阅卷界面                ELF 双击启动器（本机编译产物，不入库；源码 scripts/gui_launcher.c）
├── .env / .env.example        凭据（600，不入库）/ 占位模板（入库）
├── frozen-config.json         冻结文件 SHA256 清单
├── README.md                  专家展示版说明（外部协作者也在改，改前先读最新）
├── docs/PACKAGING.md          部署/迁移
├── tools/check_env.py         新机自检
├── runtime/                   内置 Python 3.11（numpy/PIL/cv2/requests/obs 等；1.1G，不入库）
├── data/
│   ├── Mask_Data/Math/Math_masked/<卷号>/数学原卷扫描_第1页.jpg、第2页.jpg   （1120 份，已打码）
│   └── cache/mid500_full_config.json   各题满分
├── legacy/paper_mark-main/
│   ├── configs/question_map.json     各题裁块绝对坐标（x0/x1/y0/y1，左闭右开）
│   ├── configs/choice_layout.json    选择题格子坐标（相对裁块左上角：cell=24×15，pitch=29）
│   └── src/paper_mark/choice/__init__.py   本地 OMR：_cell_ink / _cell_p25（灰度 25 分位）/ _decide / read_card
└── paper_mark-main/
    ├── scripts/
    │   ├── prepare_agentarts_paper.py        整卷预处理：裁切/OMR/组批次
    │   ├── grade_fill_doubao.py              填空题豆包单模型；Q13 固定扩裁常量 Q13_EXPAND_TOP=15 / BOTTOM=8
    │   ├── run_q15_q19_agentarts_trial.py    解答题逐题调智果；重试与落盘 q15..q19.json
    │   ├── prepare_grading_batches.py        公共函数 load_crop 等
    │   ├── gui_server.py                     界面后端（523 行）：load_paper / pipeline / _stash / _run_cloud / API
    │   ├── gui/index.html                    界面前端（419 行，单文件内联 CSS/JS）
    │   ├── gui_launcher.c                    ELF 启动器源码
    │   └── agentarts_grading/
    │       ├── agentarts_client.py           智果客户端：OBS 上传 → APIG V11 签名 → 调工作流 → finally 删对象；VERSION="1796482307864"
    │       ├── evidence_nodes.py             N05 证据校验
    │       ├── build_evidence_nodes.py
    │       ├── evidence-rules.json           各题给分点定义（id/max/part/criterion/excludes 互斥）
    │       ├── API-CONTRACT.zh-CN.txt        接口契约（真实桶名已脱敏为 <私有桶名>）
    │       └── workflow-q15-q19.draft.json   工作流 17 个节点定义
    ├── docs/                                 评分方案、截图、试验记录
    ├── tests/                                单测
    └── .cache/（不入库，本机数据）
        ├── hangzhou-2611-fill-materials.json      填空答案键（唯一权威）
        ├── paper-materials/math-2611-questions.json  主观题题干/参考解/细则（稳定副本，**不能删**）
        ├── agentarts-paper-<N>/                   批次：choice.json、fill 裁图、cloud/
        ├── agentarts-paper-<N>-run/               运行目录：crops/、fill_graded/、graded_agentarts_q15_q19_trial/、pending_review.json
        ├── archive/                               强制重批归档的旧批次/旧 run
        └── gui/                                   status-<N>.json、server.log
```

`.gitignore` 排除：`.env`、`runtime/`、`data/`、`**/.cache/`、`**/outputs/`、`*.log`、`__pycache__`、`启动阅卷界面`、`.workbuddy/`。仓库只放代码+文档（GitHub：`git@github.com:MatthewJiang2006/Paper_Recognition.git`，分支 main）。

---

## 4. 评分链路的硬设计（别轻改动）

- **盲读与判分隔离**：智果工作流里 N02 豆包只看题图+小问键（不给答案），按行输出原文并编号（如 `2i:3`，即证据 ID）；N04 GLM 只看转写行 + 题干 + 参考解 + `evidence-rules.json`，看不到原图。两者通过证据 ID 衔接，每个给分点必须引用行号。
- **N05 校验是硬门槛**（在平台代码节点内）：分值须为该点上限内整数；正分必须引用本小问有效证据行（跨小问引用驳回）；评分点完整；互斥点（`excludes`）不能同时给分。**不采信模型自报总分**，N06 由代码加总。
- **判不出不算 0 分**：单题最多试 5 次（同版本、同裁图、同评分资料，成功即停）；5 次都失败 → 状态 `incomplete`，记录 `attempts` 与错误码，不记 0 分；GUI 列为待人工复核。
- **评分错误码翻转**：`gui_server.REASON_TEXT` 把错误码翻成人话（如 `INVALID_POINT_EVIDENCE_ID__R2I_3__CROSS_PART` → 给分点 2i.3 引用了别的小问的句子；`IMAGE_UNREADABLE` → 填空裁图读不出笔迹）。
- **工作流调用**：`agentarts_client.py` 用 IAM AK/SK 签 APIG 请求，裁图传到华为云私有 OBS（签名 GET，15 分钟有效），调用带 `?version=1796482307864`，`finally` 里删 OBS 对象。
- **已记录的已知漏洞（不要假装不存在，改动前先问用户）**：
  1. N05 只校验"引用的证据行属于同小问"，**不校验"理由中的结论是否真的出现在引文里"**——400 号的 `2√39/13` 误判 1 分、第 18 题 `2i.3` 证据错位都与此同源。
  2. 填空题是豆包单模型判分，没有二次校验。
  3. 评分非确定性：同一份卷重批分差可达数分（550 号 80 ↔ 76；Q18 有时判出有时 `incomplete`）。README 误差表（100=98、250=93、400=83、550=80、700=74）是外部协作者整理的快照，与缓存现值可能不一致——**以当前缓存/重批为准**。

---

## 5. 历史坑（再犯会浪费时间甚至坏事）

1. **批量删除守卫**：本机 shell 环境变量 `CODEBUDDY_SAFE_DELETE_BULK_GUARD` 会让 `shutil.rmtree` 删几十个文件时停下来等确认 → 线程静默死亡，界面永远卡在 5%。**强制重批的旧结果必须用改名归档（`_stash()` → `.cache/archive/`），不要用 rmtree 删除**；`pipeline()` 的 force 分支必须在 `try` 内，异常要写回 `error` 状态。
2. **`--prepare-only` 传批次根目录**（不是 `-run`）。
3. **豆包读错页会凭空编题**：填空题干在第 3 页（第 1 页只有选择 1–7 题）；答案 PDF 无文本层。
4. **Q13 裁图贴边**：`question_map` 的 q13 块原为 (156,1075,789,1165)，判分时 `grade_fill_doubao.expand_q13()` 固定扩裁到 y=1060–1173（TOP=15、BOTTOM=8，块 633×113），只影响填空题；不要改冻结的 `question_map.json`。
5. **`crops` 只初始化 13 题会 KeyError**：`grade_fill_doubao.py` 已改为三题默认值，别改回去。
6. **强批删旧批次会连带删掉 400 历史目录里的主观题材料模板** → 已复制稳定副本到 `.cache/paper-materials/math-2611-questions.json`，`gui_server.ensure_materials()` 兜底。**别清理这个文件。**
7. **单题 `incomplete` 不能让整卷报失败**：`_run_cloud()` 轮询落盘文件数推进度，出口判 `produced == 0` 才抛错，否则照常出结果、标出待复核题号。
8. **TLS**：本机出网走 MITM 代理，包内 certifi 不含其 CA；`pm` 已导出 `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt` 与 `REQUESTS_CA_BUNDLE`。直接用 requests 的脚本要带上这个环境变量。
9. **浏览器/截图**：本机没有 Chromium，snap Firefox headless 截图不产出文件；前端验证用 jsdom + fetch stub。
10. **`.desktop` 不可用**：见红线 5；ELF 启动器通过 `/proc/self/exe` 自定位、整目录可移动。
11. **报告测试缺依赖**：`runtime` 没装 `markdown` 包，`test_report_compare.py`、`test_report_markdown.py` collection error，不是评分链路问题。
12. **外部协作**：最近几个提交（`3ec4411` 等，Co-Authored-By Claude）是外部协作者改的 README（100 分改成 98、加 GUI 截图）。改 README 前先 `git pull`/读当前内容，别拿旧记忆覆盖。

---

## 6. 环境与凭据（只列名，不列值）

- `.env`（本地，600）：`HUAWEICLOUD_SDK_AK`、`HUAWEICLOUD_SDK_SK`（智果/OBS 用）、`PAPERMARK_OBS_BUCKET`、`PAPERMARK_OBS_ENDPOINT`、`PAPERMARK_OBS_PREFIX`、`ARK_API_KEY`（填空豆包直连用）、`ZHIPU_API_KEY`（当前链路未用，仅历史试验脚本）。
- `.env.example` 是占位模板。
- `tools/check_env.py` 检查依赖（requests/PIL/obs/numpy/cv2/sympy）、凭据字段非空、目录布局、客户端 `VERSION == 1796482307864`。
- Python 一律用 `./pm <script.py>` 或 `./pm -m <module>` 或 `runtime/bin/python`（系统 python3 没装 numpy 等）。

---

## 7. 当前状态（2026-12-18 盘点）

- git `main` 最新 `3ec4411`，工作区干净；远端 `origin` = `git@github.com:MatthewJiang2006/Paper_Recognition.git`。
- 阅卷界面服务**当前未运行**；需要时 `./start-gui.sh`。
- 缓存内各卷现状（用 `gui_server.load_paper()` 实读，`pending` = 未出结果题数）：

| 卷 | 状态 | 总分 | 选择/58 | 填空/15 | 解答/77 | 待复核题号 |
|---|---|---|---|---|---|---|
| 100 | complete | 98 | 44 | 5 | 49 | — |
| 250 | complete | 93 | 52 | 5 | 36 | — |
| 300 | partial | 54 | 49 | 5 | 0 | 填空 Q14；解答 Q15–Q19 全部未评（无 graded 目录，疑为早期批次） |
| 400 | partial | 54 | 44 | 0 | 10 | 填空 Q12–Q14；解答 Q15、Q18 |
| 550 | partial | 76 | 42 | 5 | 29 | 解答 Q18 |
| 650 | partial | 83 | 47 | 5 | 31 | 填空 Q13 |
| 700 | complete | 74 | 36 | 5 | 33 | — |

- 每卷 `pending_review.json` 写在 `paper_mark-main/.cache/agentarts-paper-<N>-run/`，含题号/题型/满分/原因/尝试次数/原始错误码。
- README 里给专家的对比表是另一套快照数字（100=98、250=93、400=83、550=80、700=74）；缓存现状与它会不同（重批导致漂移 + 400/300 批次不完整）。要修正 README 数字时以实跑为准，不要照抄旧数。

---

## 8. 沟通约定（用户偏好）

- 中文回答；直说结论，不铺垫，不写空话。
- 涉及分数/判分必须基于代码与产物，不猜、不伪造；不确定的明说"未验证"。
- "没出结果的题号必须写出来"——任何批改结果都要列出未评/未定题号。
- 改完要汇报：改了哪些文件、怎么验证的、遗留问题。
- 不删数据、不改冻结件、不把密钥和真实桶名写进仓库。
