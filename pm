#!/bin/bash
# PaperMark 一键启动器：自动加载 .env，使用包内 Python 运行时。
# 用法： ./pm paper_mark-main/scripts/run_q15_q19_agentarts_trial.py <批次目录>
#        ./pm tools/check_env.py
set -eu
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x "$HERE/runtime/bin/python" ]; then
    echo "缺少运行时：$HERE/runtime/bin/python" >&2
    exit 2
fi
if [ ! -f "$HERE/.env" ]; then
    echo "缺少凭据文件：$HERE/.env" >&2
    exit 2
fi

set -a
# shellcheck disable=SC1091
. "$HERE/.env"
set +a

# 本机出网经过 MITM 代理，证书不在包内 certifi 里；统一用系统 CA 库。
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"
export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-$SSL_CERT_FILE}"

# 兼容旧脚本里对 PAPERMARK_OBS_* 与 AK/SK 的读取，无需额外设置。
exec "$HERE/runtime/bin/python" "$@"
