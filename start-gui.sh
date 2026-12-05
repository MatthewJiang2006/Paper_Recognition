#!/usr/bin/env bash
# PaperMark 阅卷界面 · 一键启动（纯相对路径，整个工程可移动）
#
#   ./start-gui.sh            # 启动（若已在跑则直接打开）
#   ./start-gui.sh 550        # 启动并直接查第 550 份卷
#   PORT=9000 ./start-gui.sh  # 换端口
#   ./start-gui.sh --no-open  # 只启动，不唤起浏览器
#   ./start-gui.sh --stop     # 停止服务
#
# 图形界面入口：双击工程根目录的「启动阅卷界面」（ELF 可执行文件，
# 自定位所在目录后调用本脚本）。刻意不用 .desktop —— 本机文件管理器
# 会把 .desktop 的双击固定为"用文本编辑器打开"，点不动。
# 源码 paper_mark-main/scripts/gui_launcher.c；换机器/换架构后重编译：
#   gcc -O2 -o 启动阅卷界面 paper_mark-main/scripts/gui_launcher.c
#
# 服务日志：paper_mark-main/.cache/gui/server.log

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8848}"
OPEN=1
PAPER=""

for arg in "$@"; do
  case "$arg" in
    --no-open) OPEN=0 ;;
    --stop)
      pkill -f "gui_server.py --port ${PORT}" && echo "已停止（端口 ${PORT}）" || echo "没有在运行的服务"
      exit 0 ;;
    -h|--help)
      awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"
      exit 0 ;;
    *) if [[ "$arg" =~ ^[0-9]+$ ]]; then PAPER="$arg"; else echo "无法识别的参数：$arg" >&2; exit 2; fi ;;
  esac
done

BASE="http://127.0.0.1:${PORT}/"
URL="$BASE"
[ -n "$PAPER" ] && URL="${BASE}?no=${PAPER}"
LOG="$ROOT/paper_mark-main/.cache/gui/server.log"

alive() { curl -s -m 2 -o /dev/null "${BASE}api/papers" 2>/dev/null; }

if alive; then
  echo "界面已在运行。"
else
  mkdir -p "$(dirname "$LOG")"
  echo "正在启动界面（端口 ${PORT}）…"
  cd "$ROOT" || exit 1
  if [ "${PAPERMARK_FOREGROUND:-0}" = "1" ]; then
    # 调试用：前台运行，Ctrl+C 结束
    exec "$ROOT/pm" "$ROOT/paper_mark-main/scripts/gui_server.py" --port "$PORT"
  fi
  setsid "$ROOT/pm" "$ROOT/paper_mark-main/scripts/gui_server.py" --port "$PORT" >>"$LOG" 2>&1 &
  for _ in $(seq 1 60); do
    sleep 0.5
    alive && break
  done
  if ! alive; then
    tail -n 20 "$LOG" >&2
    # 双击启动时没有终端，失败要能在桌面上看到
    if [ ! -t 2 ]; then
      if command -v zenity >/dev/null 2>&1; then
        zenity --error --title="PaperMark 启动失败" --text="端口 ${PORT} 未能就绪。\n\n日志：$LOG" 2>/dev/null || true
      elif command -v notify-send >/dev/null 2>&1; then
        notify-send "PaperMark 启动失败" "端口 ${PORT} 未能就绪，见 $LOG" 2>/dev/null || true
      fi
    fi
    echo "启动失败。日志末尾：" >&2
    exit 1
  fi
fi

echo "地址：${URL}"
if [ "$OPEN" = "1" ] && command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL" >/dev/null 2>&1 || true
fi
