#!/usr/bin/env sh
# GRPO training script.
# Reads the offline GRPO dataset, loads the SFT checkpoint, and starts `swift rlhf` training.
# When moving to a new machine, first check the checkpoint path, Redis address, network interface, GPU split, and dataset path.
set -eu
PROJECT="$(cd "$(dirname "$0")" && pwd)"

RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"

GRPO_MODEL="${GRPO_MODEL:-LLM-Research/Meta-Llama-3.1-8B-Instruct}"
GRPO_SFT_CHECKPOINT="${GRPO_SFT_CHECKPOINT:-${PROJECT}/output/graph_phase_7/v0-20260415-145459/checkpoint-160}"

PLUGIN="${PROJECT}/sotopia_fast/plugin.py"
DATA="${DATA:-${PROJECT}/data_prepare/grpo_dataset_from_train_test_split.jsonl}"
DATA_SEED="${DATA_SEED:-$(date +%s)}"

NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
SAVE_STEPS="${SAVE_STEPS:-50}"
MASTER_PORT="${MASTER_PORT:-29500}"
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
  echo "Resume from checkpoint: ${RESUME_FROM_CHECKPOINT}"
  OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "${RESUME_FROM_CHECKPOINT}")}"
else
  echo "Start a new training from scratch."
  OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT}/output/grpo_task1_$(date +%Y%m%d_%H%M)}"
fi

# GPU list used for training; this usually needs to be updated on a new machine.
TRAIN_CUDA_DEVICES="${TRAIN_CUDA_DEVICES:-4,5,6,7}"
TRAIN_NPROC="${TRAIN_NPROC:-4}"

# Rollout service address, matching the host and port used by 08_rollout.sh.
VLLM_SERVER_HOST="${VLLM_SERVER_HOST:-127.0.0.1}"
VLLM_SERVER_PORT="${VLLM_SERVER_PORT:-18901}"

# The following are training batch, sampling, and gradient accumulation hyperparameters.
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}" # steps_per_generation = gradient_accumulation_steps
GENERATION_BATCH_SIZE="${GENERATION_BATCH_SIZE:-128}" # GENERATION_BATCH_SIZE = per_device_train_batch_size * steps_per_generation * num_processes(GPU) * number of env steps?
NUM_GENERATIONS="${NUM_GENERATIONS:-8}" # generation_batch_size / NUM_GENERATIONS should be an integer

export NCCL_SOCKET_IFNAME
export GLOO_SOCKET_IFNAME

# Custom agentic GRPO mode
export SWIFT_AGENT_TRAJECTORY_MODE="${SWIFT_AGENT_TRAJECTORY_MODE:-1}"


export SOTOPIA_PUSH_TO_DB="${SOTOPIA_PUSH_TO_DB:-1}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${PROJECT}/../shared_data/modelscope}"
export REDIS_OM_URL="${REDIS_OM_URL:-redis://127.0.0.1:6379}"
export SOTOPIA_STORAGE_BACKEND="${SOTOPIA_STORAGE_BACKEND:-redis}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export PYTHONFAULTHANDLER=1
export PYTHONPATH="${PROJECT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_DEVICES}"
export NPROC_PER_NODE="${TRAIN_NPROC}"
export MASTER_PORT

if [ ! -f "${DATA}" ]; then
  echo "Missing dataset (generate it offline first): ${DATA}"
  echo "Run: python ${PROJECT}/data_prepare/build_grpo_jsonl_from_train_test_split.py"
  exit 1
fi
if [ ! -d "${GRPO_SFT_CHECKPOINT}" ]; then
  echo "Error: SFT checkpoint directory does not exist: ${GRPO_SFT_CHECKPOINT}"
  exit 1
fi

if [ -n "${RESUME_FROM_CHECKPOINT}" ] && [ ! -d "${RESUME_FROM_CHECKPOINT}" ]; then
  echo "Error: resume checkpoint directory does not exist: ${RESUME_FROM_CHECKPOINT}"
  exit 1
fi

echo "GRPO_MODEL=${GRPO_MODEL}"
echo "RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-<empty>}"
echo "DATA=${DATA}"
echo "DATA_SEED=${DATA_SEED}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "TRAIN_CUDA_DEVICES=${TRAIN_CUDA_DEVICES} TRAIN_NPROC=${TRAIN_NPROC}"
echo "VLLM_SERVER_HOST=${VLLM_SERVER_HOST} VLLM_SERVER_PORT=${VLLM_SERVER_PORT}"
echo "NUM_GENERATIONS=${NUM_GENERATIONS} GENERATION_BATCH_SIZE=${GENERATION_BATCH_SIZE}"

mkdir -p "${OUTPUT_DIR}"

if ! command -v swift >/dev/null 2>&1; then
  echo "Error: could not find the swift command. Activate an environment with swift installed, or add swift to PATH."
  exit 127
fi

deadline=$(( $(date +%s) + 120 ))
while :; do
  if curl -sf "http://${VLLM_SERVER_HOST}:${VLLM_SERVER_PORT}/health/" >/dev/null 2>&1; then
    break
  fi
  if [ "$(date +%s)" -ge "${deadline}" ]; then
    echo "Timeout while waiting for rollout health check: http://${VLLM_SERVER_HOST}:${VLLM_SERVER_PORT}/health/"
    exit 1
  fi
  sleep 1
done

swift rlhf \
  --rlhf_type grpo \
  --model "${GRPO_MODEL}" \
  --adapters "${GRPO_SFT_CHECKPOINT}" \
  --ref_adapters "${GRPO_SFT_CHECKPOINT}" \
  --train_type lora \
  --lora_rank 16 \
  --lora_alpha 32 \
  --external_plugins "${PLUGIN}" \
  --multi_turn_scheduler sotopia_native \
  --reward_funcs sotopia_total_reward \
  --dataset "${DATA}" \
  --split_dataset_ratio 0 \
  --data_seed "${DATA_SEED}" \
  --torch_dtype bfloat16 \
  --use_vllm true \
  --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --per_device_eval_batch_size "${PER_DEVICE_EVAL_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --num_generations "${NUM_GENERATIONS}" \
  --generation_batch_size "${GENERATION_BATCH_SIZE}" \
  --num_iterations 1 \
  --learning_rate 1e-5 \
  --warmup_ratio 0.05 \
  --max_length 4096 \
  --max_completion_length 512 \
  --temperature 1.0 \
  --top_p 0.9 \
  --top_k 50 \
  --beta 0.04 \
  --deepspeed zero2 \
  --logging_steps 10 \
  --log_level warning \
  --log_level_replica warning \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 10 \
  --dataloader_num_workers 2 \
  --dataset_num_proc 2 \
  --output_dir "${OUTPUT_DIR}" \
  --add_version false \
  --report_to tensorboard \
  --log_completions false \
  --async_generate false \
  --vllm_mode server \
  --vllm_server_host "${VLLM_SERVER_HOST}" \
  --vllm_server_port "${VLLM_SERVER_PORT}" \
  --vllm_server_timeout 1200 \
  ${RESUME_FROM_CHECKPOINT:+--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}"}
