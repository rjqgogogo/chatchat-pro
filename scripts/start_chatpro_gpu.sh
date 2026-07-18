#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/activate_chatpro_autodl.sh" >/dev/null
RUNTIME="${CHATPRO_RUNTIME_DIR:-/root/autodl-tmp/chatpro-runtime}/gpu-service"
PORT="${CHATPRO_GPU_PORT:-8811}"
PID_FILE="$RUNTIME/service.pid"
LOG_FILE="$RUNTIME/service.log"
mkdir -p "$RUNTIME"

if [[ -f "$PID_FILE" ]] && kill -0 "$(<"$PID_FILE")" 2>/dev/null; then
  "$ROOT/scripts/status_chatpro_gpu.sh"
  exit 0
fi
rm -f "$PID_FILE"
nohup python "$ROOT/scripts/chatpro_gpu_service.py" --host 127.0.0.1 --port "$PORT" \
  >"$LOG_FILE" 2>&1 &
PID=$!
printf '%s\n' "$PID" >"$PID_FILE"

for _ in $(seq 1 180); do
  if curl --fail --silent --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
    printf 'ChatChat Pro GPU service ready: pid=%s address=http://127.0.0.1:%s\n' "$PID" "$PORT"
    exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    printf 'GPU service exited during startup; inspect %s\n' "$LOG_FILE" >&2
    rm -f "$PID_FILE"
    exit 1
  fi
  sleep 1
done
"$ROOT/scripts/stop_chatpro_gpu.sh" >/dev/null || true
printf 'GPU service health timeout; inspect %s\n' "$LOG_FILE" >&2
exit 1
