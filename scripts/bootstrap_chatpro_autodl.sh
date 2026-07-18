#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="${CHATPRO_ENV_ROOT:-/root/autodl-tmp/envs/chatchat-pro-py311}"
CONDA="${CONDA_EXE:-$(command -v conda || true)}"
PYTORCH_VERSION="${CHATPRO_TORCH_VERSION:-2.7.1}"

if [[ -z "${CONDA}" ]]; then
  echo "conda is required to create the isolated Python 3.11 environment." >&2
  exit 1
fi

mkdir -p /root/autodl-tmp/model-cache/{huggingface,torch,xdg} \
  /root/autodl-tmp/pip-cache /root/autodl-tmp/chatpro-runtime \
  "$(dirname "${ENV_ROOT}")"

if [[ ! -x "${ENV_ROOT}/bin/python" ]]; then
  "${CONDA}" create -y -p "${ENV_ROOT}" python=3.11 pip
fi

PYTHON="${ENV_ROOT}/bin/python"
export PIP_CACHE_DIR=/root/autodl-tmp/pip-cache

"${PYTHON}" -m pip install \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  "torch==${PYTORCH_VERSION}+cu128"
"${PYTHON}" -m pip install --index-url https://pypi.org/simple \
  -r "${REPO_ROOT}/requirements-chatpro-local-lite.txt" \
  -r "${REPO_ROOT}/requirements-chatpro-gpu.txt"
"${PYTHON}" -m pip install --index-url https://pypi.org/simple \
  "poetry-core>=1.8,<3"
"${PYTHON}" -m pip install --no-build-isolation --no-deps \
  -e "${REPO_ROOT}/libs/chatchat-server"

echo "AutoDL environment ready: ${ENV_ROOT}"
echo "Activate with: source ${REPO_ROOT}/scripts/activate_chatpro_autodl.sh"
