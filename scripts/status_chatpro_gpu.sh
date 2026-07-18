#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="${CHATPRO_RUNTIME_DIR:-/root/autodl-tmp/chatpro-runtime}/gpu-service"
PORT="${CHATPRO_GPU_PORT:-8811}"
PID_FILE="$RUNTIME/service.pid"
if [[ ! -f "$PID_FILE" ]] || ! kill -0 "$(<"$PID_FILE")" 2>/dev/null; then
  printf 'ChatChat Pro GPU service is stopped\n'
  exit 1
fi
curl --fail --silent --show-error --max-time 5 "http://127.0.0.1:$PORT/health"
printf '\n'
