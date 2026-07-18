#!/usr/bin/env bash
# Source this file: source scripts/activate_chatpro_autodl.sh

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Source this script instead of executing it: source scripts/activate_chatpro_autodl.sh" >&2
  exit 2
fi

CHATPRO_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHATPRO_ENV_ROOT="${CHATPRO_ENV_ROOT:-/root/autodl-tmp/envs/chatchat-pro-py311}"

if [[ ! -x "${CHATPRO_ENV_ROOT}/bin/python" ]]; then
  echo "Missing AutoDL environment. Run scripts/bootstrap_chatpro_autodl.sh first." >&2
  return 1
fi

export CHATPRO_REPO_ROOT CHATPRO_ENV_ROOT
export PATH="${CHATPRO_ENV_ROOT}/bin:${PATH}"
export VIRTUAL_ENV="${CHATPRO_ENV_ROOT}"
export PYTHONPATH="${CHATPRO_REPO_ROOT}/libs/chatchat-server${PYTHONPATH:+:${PYTHONPATH}}"
export CHATPRO_PROFILE="${CHATPRO_PROFILE:-local-lite}"
export CHATPRO_ACCELERATOR_PROFILE="${CHATPRO_ACCELERATOR_PROFILE:-autodl-gpu}"
export CHATPRO_RUNTIME_ROOT="${CHATPRO_RUNTIME_ROOT:-/root/autodl-tmp/chatpro-runtime}"
export CHATPRO_LOCAL_MODEL_CACHE_DIR="${CHATPRO_LOCAL_MODEL_CACHE_DIR:-/root/autodl-tmp/model-cache/huggingface}"
export HF_HOME="${HF_HOME:-/root/autodl-tmp/model-cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME="${TORCH_HOME:-/root/autodl-tmp/model-cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/root/autodl-tmp/model-cache/xdg}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/root/autodl-tmp/pip-cache}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ -f "${CHATPRO_REPO_ROOT}/.env.chatpro" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${CHATPRO_REPO_ROOT}/.env.chatpro"
  set +a
  # Bash retains CR from a Windows CRLF env file; strip only that terminator.
  for chatpro_variable in DEEPSEEK_API_KEY DEEPSEEK_BASE_URL DEEPSEEK_MODEL; do
    if [[ -n "${!chatpro_variable:-}" ]]; then
      export "${chatpro_variable}=${!chatpro_variable%$'\r'}"
    fi
  done
  unset chatpro_variable
fi

mkdir -p "${CHATPRO_RUNTIME_ROOT}" "${HF_HOME}" "${TORCH_HOME}" \
  "${XDG_CACHE_HOME}" "${PIP_CACHE_DIR}"
