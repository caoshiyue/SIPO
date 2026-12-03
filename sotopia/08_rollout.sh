#!/usr/bin/env sh
# Rollout service startup script.
# Starts `swift rollout` to provide online sampling for GRPO training.
# When moving to a new machine, first check the network interface, Redis address, model name, and GPU split.
set -eu

PROJECT="$(cd "$(dirname "$0")" && pwd)"

# -------- Overridable parameters --------
GRPO_MODEL="${GRPO_MODEL:-LLM-Research/Meta-Llama-3.1-8B-Instruct}"
ROLLOUT_CUDA_DEVICES="${ROLLOUT_CUDA_DEVICES:-0,1,2,3}"
VLLM_TP="${VLLM_TP:-4}"
VLLM_DP="${VLLM_DP:-1}"
VLLM_SERVER_HOST="${VLLM_SERVER_HOST:-127.0.0.1}"
VLLM_SERVER_PORT="${VLLM_SERVER_PORT:-18901}"
MAX_TURNS="${MAX_TURNS:-20}"
LOG_LEVEL_CLI="${LOG_LEVEL_CLI:-warning}"
ROLLOUT_LOG="${ROLLOUT_LOG:-${PROJECT}/output/rollout_server_$(date +%Y%m%d_%H%M%S).log}"


# Multi-machine communication requires an explicit network interface name.
export NCCL_SOCKET_IFNAME
export GLOO_SOCKET_IFNAME

# Custom agentic GRPO mode
export SWIFT_AGENT_TRAJECTORY_MODE="${SWIFT_AGENT_TRAJECTORY_MODE:-1}"

# The following variables are read by `sotopia_native_scheduler.py` to determine the models / agents on both sides of rollout.
export SOTOPIA_TAG_PREFIX="${SOTOPIA_TAG_PREFIX:-grpo_rollout_phase_06}"
export SOTOPIA_ENV_MODEL="${SOTOPIA_ENV_MODEL:-custom/gpt-4o@https://openai.com/v1}"
export SOTOPIA_TEST_MODEL="${SOTOPIA_TEST_MODEL:-rollout_http}"
export SOTOPIA_PARTNER_MODEL="${SOTOPIA_PARTNER_MODEL:-rollout_http}" 
export SOTOPIA_TEST_AGENT_TYPE="${SOTOPIA_TEST_AGENT_TYPE:-rollout_sipo_v2}"
export SOTOPIA_PARTNER_AGENT_TYPE="${SOTOPIA_PARTNER_AGENT_TYPE:-sipo_v2}" 


# Request logs are written by `sotopia_fast/agents.py`.
export SOTOPIA_LLM_IO_LOG="${SOTOPIA_LLM_IO_LOG:-${PROJECT}/output/llm_io_rollout.jsonl}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${PROJECT}/../shared_data/modelscope}"
export REDIS_OM_URL="${REDIS_OM_URL:-redis://127.0.0.1:6379}"
export SOTOPIA_STORAGE_BACKEND="${SOTOPIA_STORAGE_BACKEND:-redis}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export PYTHONFAULTHANDLER=1
export PYTHONPATH="${PROJECT}:${PYTHONPATH:-}"
export MAX_TURNS="${MAX_TURNS}"

echo "GRPO_MODEL=${GRPO_MODEL}"
echo "ROLLOUT_CUDA_DEVICES=${ROLLOUT_CUDA_DEVICES}"
echo "VLLM_TP=${VLLM_TP} VLLM_DP=${VLLM_DP}"
echo "VLLM_SERVER_HOST=${VLLM_SERVER_HOST} VLLM_SERVER_PORT=${VLLM_SERVER_PORT}"
echo "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME} GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME}"
echo "MAX_TURNS=${MAX_TURNS}"
echo "MODELSCOPE_CACHE=${MODELSCOPE_CACHE}"
echo "ROLLOUT_LOG=${ROLLOUT_LOG}"

mkdir -p "$(dirname "${ROLLOUT_LOG}")"

CUDA_VISIBLE_DEVICES="${ROLLOUT_CUDA_DEVICES}" swift rollout \
  --model "${GRPO_MODEL}" \
  --use_gym_env true \
  --multi_turn_scheduler sotopia_native \
  --external_plugins "${PROJECT}/sotopia_fast/plugin.py" \
  --infer_backend vllm \
  --torch_dtype bfloat16 \
  --vllm_tensor_parallel_size "${VLLM_TP}" \
  --vllm_data_parallel_size "${VLLM_DP}" \
  --vllm_gpu_memory_utilization 0.85 \
  --vllm_max_model_len 4096 \
  --vllm_enforce_eager true \
  --vllm_enable_prefix_caching true \
  --vllm_use_async_engine true \
  --host "${VLLM_SERVER_HOST}" \
  --port "${VLLM_SERVER_PORT}" \
  --log_level "${LOG_LEVEL_CLI}" \
  2>&1 | tee -a "${ROLLOUT_LOG}"
