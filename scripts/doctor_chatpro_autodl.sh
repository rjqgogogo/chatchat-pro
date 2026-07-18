#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="${CHATPRO_ENV_ROOT:-/root/autodl-tmp/envs/chatchat-pro-py311}"
PYTHON="${ENV_ROOT}/bin/python"

presence() {
  local name="$1"
  if [[ -n "${!name:-}" ]]; then
    echo "env.${name}=present"
  else
    echo "env.${name}=missing"
  fi
}

echo "repo=${REPO_ROOT}"
echo "python=$([[ -x "${PYTHON}" ]] && echo present || echo missing)"
echo "env_file=$([[ -f "${REPO_ROOT}/.env.chatpro" ]] && echo present || echo missing)"
echo "env_file_mode=$(stat -c '%a' "${REPO_ROOT}/.env.chatpro" 2>/dev/null || echo missing)"
echo "model_cache=$([[ -d /root/autodl-tmp/model-cache/huggingface ]] && echo present || echo missing)"
echo "runtime_root=$([[ -d /root/autodl-tmp/chatpro-runtime ]] && echo present || echo missing)"
df -h / /root/autodl-tmp
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

if [[ -f "${REPO_ROOT}/.env.chatpro" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env.chatpro"
  set +a
fi
presence DEEPSEEK_API_KEY
presence DEEPSEEK_BASE_URL
presence DEEPSEEK_MODEL

if [[ -x "${PYTHON}" ]]; then
  "${PYTHON}" - <<'PY'
import socket
import torch

print(f"python_version={__import__('platform').python_version()}")
print(f"torch_version={torch.__version__}")
print(f"cuda_available={str(torch.cuda.is_available()).lower()}")
if torch.cuda.is_available():
    print(f"cuda_runtime={torch.version.cuda}")
    print(f"cuda_device={torch.cuda.get_device_name(0)}")
    print(f"compute_capability={'.'.join(map(str, torch.cuda.get_device_capability(0)))}")
for port in (7861, 8765):
    with socket.socket() as sock:
        sock.settimeout(0.1)
        print(f"port.{port}={'in_use' if sock.connect_ex(('127.0.0.1', port)) == 0 else 'available'}")
PY
fi
