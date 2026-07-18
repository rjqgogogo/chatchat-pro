#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="${CHATPRO_RUNTIME_DIR:-/root/autodl-tmp/chatpro-runtime}/gpu-service"
PID_FILE="$RUNTIME/service.pid"
if [[ ! -f "$PID_FILE" ]]; then
  printf 'ChatChat Pro GPU service already stopped\n'
  exit 0
fi
PID="$(<"$PID_FILE")"
if ! kill -0 "$PID" 2>/dev/null; then
  rm -f "$PID_FILE"
  printf 'ChatChat Pro GPU service already stopped\n'
  exit 0
fi
COMMAND="$(ps -p "$PID" -o args= 2>/dev/null || true)"
if [[ "$COMMAND" != *"chatpro_gpu_service.py"* ]]; then
  printf 'Refusing to stop pid %s because it is not the ChatChat Pro GPU service\n' "$PID" >&2
  exit 1
fi
kill "$PID"
for _ in $(seq 1 20); do
  if ! kill -0 "$PID" 2>/dev/null; then
    rm -f "$PID_FILE"
    printf 'ChatChat Pro GPU service stopped\n'
    exit 0
  fi
  sleep 0.25
done
kill -9 "$PID"
rm -f "$PID_FILE"
printf 'ChatChat Pro GPU service force-stopped after grace period\n'
