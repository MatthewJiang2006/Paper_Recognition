# 部署与迁移包

本文件说明如何在本机或另一台机器上把 PaperMark 完整跑起来。只看评分原理和接口，请回到
[README](../README.md)。

包内是单目录结构，解压即用：不需要另装 Python，不需要配 keyring，不需要改路径。

## 目录结构

```
PaperMark/
├── pm                         一键启动器（加载 .env + 包内运行时）
├── .env                       华为云 AK/SK、ARK Key、OBS 桶参数（权限 600）
├── runtime/                   内置 Python 3.11 运行时（已含 cv2/numpy/PIL/requests/obs）
├── paper_mark-main/           主项目：评分链路、AgentArts 客户端、证据校验、阅卷界面
├── legacy/paper_mark-main/    旧版裁图与 OMR 代码
├── data/Mask_Data/            打码后的答卷扫描（Math，1120 份）
├── data/cache/                历史试评批次、裁图与结果
├── tools/check_env.py         自检脚本
├── FROZEN-CONFIG.md           冻结配置说明
└── frozen-config.json         机器可读配置清单
```

路径解析为自动探测：优先找 `legacy/paper_mark-main`，再找原始兄弟目录布局，
所以这个包既能整包移动，也能放回原来的双目录结构。

## 三步开始

```bash
cd PaperMark
./pm tools/check_env.py                     # 自检：结构、依赖、凭据、版本
./pm paper_mark-main/scripts/run_q15_q19_agentarts_trial.py \
    data/cache/agentarts-paper-400-1796482307864 --prepare-only
./pm paper_mark-main/scripts/run_q15_q19_agentarts_trial.py \
    data/cache/agentarts-paper-400-1796482307864 --allow-agentarts-upload
```

`./pm` 会先把 `.env` 导出为环境变量，再用包内运行时执行，脚本不需要额外设置。

阅卷界面：

```bash
./start-gui.sh                 # 默认 http://127.0.0.1:8848/
./start-gui.sh 550            # 启动并直接打开第 550 份卷
PORT=9000 ./start-gui.sh      # 换端口
./start-gui.sh --stop         # 停止服务
```

双击入口需先在本机编译：`gcc -O2 -o 启动阅卷界面 paper_mark-main/scripts/gui_launcher.c`。

## 处理一份新答卷

```bash
./pm paper_mark-main/scripts/prepare_agentarts_paper.py \
  --paper <卷版名> --config <评分配置.json> --materials <题干与细则.json> \
  --choice-key A B C D ... --student <源答卷编号> --out <新批次目录>
```

旧版模板与 `Mask_Data` 按位置自动找到；确有需要时可显式指定 `--legacy` 与 `--mask-root`。

## 凭据与安全

- `.env` 存放长期 AK/SK、ARK Key 与 OBS 参数，**不要放进代码仓库、不要发群、不要上传网盘**。
- 拿到包后第一件事：跑通一次，然后到华为云「我的凭证」轮换这两把密钥，再更新 `.env`。
- keyring 不随包迁移，包内改为直接读 `.env`；原机 keyring 保持不动即可。

## 数据边界

- 不含任何学生姓名，`Mask_Data` 是打码后的扫描件。
- `data/cache` 里是历史试评的裁图与 JSON 结果，含匿名编号，不含姓名。
- 迁移包不含 `.git`、`__pycache__`、pytest 临时目录。

## 已验证项

- 换路径后运行时可用（Python 3.11.18，cv2 5.1.0、numpy 2.4.6、Pillow 13.0.0、obs）。
- 自检通过：1120 份答卷可见，工作流版本 `1796482307864`。
- 离线预检通过：11 道选择题记录、3 张填空裁图、5 张主观题裁图。
- 真实云端调用：Q17 一次得 7 分；Q19 首试豆包输出不合规，第 2 次重试得 3 分。
