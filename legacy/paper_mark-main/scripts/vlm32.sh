#!/usr/bin/env bash
# Qwen3-VL-32B-Instruct（dense）本地推理服务：启停与状态查询
#
# 与 vlm.sh 的区别只在模型：32B 是 **dense**，每一步 32B 全参参与计算，
# 而 30B-A3B 是 MoE、每步只激活 3B —— 这才是「能读对涂改」的关键差别，
# 不是参数量名字上的 30 vs 32。
#
# 显存账（4090 = 24G）：
#   Q4_K_M 权重 19.76G + mmproj(Q8) 0.77G ≈ 20.5G
#   KV cache（64 层 / 8 KV heads / 128 dim / fp16）≈ 0.26MB 每 token
#   → ctx 8192 约 2.1G，合计 22.6G，很紧但能塞下；ctx 16384 会 OOM。
#   真的 OOM 就把 CTX 降到 4096，或 -ngl 从 99 往下调，让少量层留 CPU
#   （本机 125G 内存，掉几层只慢一点）。
#
# 其余三个环境陷阱与 vlm.sh 完全相同，见那边注释：/dev 被 tmpfs 遮挡、
# CUDA 无法初始化（只有 Vulkan 可用）、http_proxy 会劫持 127.0.0.1。
#
# 用法：
#   ./vlm32.sh start [端口] [上下文长度]
#   ./vlm32.sh stop
#   ./vlm32.sh status
set -u

ROOT=$(cd "$(dirname "$0")" && pwd)
RT=${VLM_RUNTIME:-/home/lc/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-vulkan-avx2-2.67.0}
MODEL_DIR=${VLM32_MODEL_DIR:-/data/lm-studio-models/qwen3-vl/Qwen3-VL-32B-Instruct-GGUF}
MODEL=$MODEL_DIR/Qwen3VL-32B-Instruct-Q4_K_M.gguf
MMPROJ=$MODEL_DIR/mmproj-Qwen3VL-32B-Instruct-Q8_0.gguf
LOG=$ROOT/server32.log
PIDF=$ROOT/server32.pid
PORT=${2:-8081}
CTX=${3:-8192}
NGL=${NGL:-99}
# EXTRA：额外 llama-server 参数，例如 EXTRA="--image-max-tokens 4096"
EXTRA=${EXTRA:-}

die() { echo "错误: $*" >&2; exit 1; }

check_files() {
  [ -x "$RT/llama-server" ] || die "运行时不存在: $RT/llama-server"
  [ -f "$MODEL" ]  || die "缺少主模型: $MODEL"
  [ -f "$MMPROJ" ] || die "缺少视觉投影: $MMPROJ"
  local ms ps
  ms=$(stat -c %s "$MODEL"); ps=$(stat -c %s "$MMPROJ")
  [ "$ms" -eq 19762150432 ] || die "主模型大小异常 ${ms}，期望 19762150432（可能还没下完）"
  [ "$ps" -eq 772360224 ]   || die "mmproj 大小异常 ${ps}，期望 772360224（可能还没下完）"
}

start() {
  check_files
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
    echo "已在运行，pid=$(cat "$PIDF")"; return 0
  fi
  cat > "$ROOT/.run32.sh" <<EOF
#!/bin/bash
cd / || exit 1
umount -l /dev 2>/dev/null
export GGML_VK_VISIBLE_DEVICES=0
exec "$RT/llama-server" \\
  -m "$MODEL" --mmproj "$MMPROJ" \\
  --host 127.0.0.1 --port "$PORT" \\
  -ngl "$NGL" -c "$CTX" --jinja --no-warmup --image-min-tokens 1024 ${EXTRA:-}
EOF
  chmod +x "$ROOT/.run32.sh"
  : > "$LOG"
  setsid nohup "$ROOT/.run32.sh" >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo -n "启动中"
  for _ in $(seq 1 600); do
    case "$(curl -sS --noproxy '*' -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null)" in
      *'"ok"'*) echo " → 就绪，端口 $PORT，ctx $CTX，ngl $NGL"; return 0 ;;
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
