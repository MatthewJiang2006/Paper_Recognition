#!/usr/bin/env bash
# Qwen3-VL-30B-A3B-Instruct 本地推理服务：启停与状态查询
#
# 本机有三个非显然约束，脚本里已经处理好，别自己另写一份：
#   1. /dev 被 10MB tmpfs 遮挡，真实 devtmpfs 上的 nvidia 节点看不到。
#      `umount -l /dev` 能露出来，但它只在当前 mount namespace 生效，
#      所以必须写进启动进程内部（见 serve.sh），不能在外面先执行。
#   2. CUDA 即使设备可见也无法初始化（错误 304）。可用后端只有 Vulkan。
#      LM Studio 自带 llama.cpp Vulkan 运行时，别再试着编译 CUDA 版。
#   3. http_proxy 会劫持 127.0.0.1 的请求，本地探测一律加 --noproxy '*'。
#
# 用法：
#   ./vlm.sh start [端口] [上下文长度]
#   ./vlm.sh stop
#   ./vlm.sh status
#   ./vlm.sh logs
set -u

ROOT=$(cd "$(dirname "$0")" && pwd)
RT=${VLM_RUNTIME:-/home/lc/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-vulkan-avx2-2.67.0}
MODEL_DIR=${VLM_MODEL_DIR:-/data/lm-studio-models/qwen3-vl/Qwen3-VL-30B-A3B-Instruct-GGUF}
MODEL=$MODEL_DIR/Qwen3VL-30B-A3B-Instruct-Q8_0.gguf
MMPROJ=$MODEL_DIR/mmproj-Qwen3VL-30B-A3B-Instruct-F16.gguf
LOG=$ROOT/server.log
PIDF=$ROOT/server.pid
PORT=${2:-8080}
CTX=${3:-16384}

die() { echo "错误: $*" >&2; exit 1; }

check_files() {
  [ -x "$RT/llama-server" ] || die "运行时不存在: $RT/llama-server"
  [ -f "$MODEL" ]  || die "缺少主模型: $MODEL"
  [ -f "$MMPROJ" ] || die "缺少视觉投影: $MMPROJ"
  local ms ps
  ms=$(stat -c %s "$MODEL"); ps=$(stat -c %s "$MMPROJ")
  [ "$ms" -eq 32483932992 ] || die "主模型大小异常 ${ms}，期望 32483932992"
  [ "$ps" -eq 1083499584 ]  || die "mmproj 大小异常 ${ps}，期望 1083499584"
}

start() {
  check_files
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "已在运行，pid=$(cat "$PIDF")"; return 0
  fi
  cat > "$ROOT/.run.sh" <<EOF
#!/bin/bash
cd / || exit 1
umount -l /dev 2>/dev/null
export GGML_VK_VISIBLE_DEVICES=0
exec "$RT/llama-server" \\
  -m "$MODEL" --mmproj "$MMPROJ" \\
  --host 127.0.0.1 --port "$PORT" \\
  -ngl 99 -c "$CTX" --jinja --no-warmup --image-min-tokens 1024
EOF
  chmod +x "$ROOT/.run.sh"
  : > "$LOG"
  setsid nohup "$ROOT/.run.sh" >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo -n "启动中"
  for _ in $(seq 1 300); do
    case "$(curl -sS --noproxy '*' -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null)" in
      *'"ok"'*) echo " → 就绪，端口 $PORT"; return 0 ;;
    esac
    echo -n "."
    sleep 1
  done
  echo " → 超时，查看 $LOG"; return 1
}

stop() {
  if [ -f "$PIDF" ]; then
    kill "$(cat "$PIDF")" 2>/dev/null && echo "已停止"
    rm -f "$PIDF"
  else
    echo "未在运行"
  fi
}

status() {
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "运行中 pid=$(cat "$PIDF")"
    curl -sS --noproxy '*' -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null; echo
    command -v nvidia-smi >/dev/null && \
      nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null
  else
    echo "未在运行"
  fi
}

case "${1:-}" in
  start)  start ;;
  stop)   stop ;;
  status) status ;;
  logs)   tail -40 "$LOG" ;;
  *) echo "用法: $0 {start|stop|status|logs} [端口] [上下文长度]"; exit 2 ;;
esac
