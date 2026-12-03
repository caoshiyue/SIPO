#!/usr/bin/env sh
# Graph-GRPO training script.
# Reads the dataset produced by `10_build_graph_grpo_data.py` and runs colocate training with graph rewards.
# When moving to a new machine, first check the checkpoint path, dataset path, GPU split, and cache directory.
set -eu

PROJECT="$(cd "$(dirname "$0")" && pwd)"

GRPO_MODEL="${GRPO_MODEL:-LLM-Research/Meta-Llama-3.1-8B-Instruct}"
GRPO_SFT_CHECKPOINT="${GRPO_SFT_CHECKPOINT:-${PROJECT}/output/grpo_phase_6/checkpoint-512}"

PLUGIN="${PROJECT}/sotopia_fast/graph_reward_plugin.py"
DATA="${DATA:-${PROJECT}/data_prepare/graph_grpo_dataset.jsonl}"
DATA_SEED="${DATA_SEED:-$(date +%s)}"

NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
SAVE_STEPS="${SAVE_STEPS:-50}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT}/output/graph_grpo_$(date +%Y%m%d_%H%M)}"

# GPU list used for training; this usually needs to be updated on a new machine.
TRAIN_CUDA_DEVICES="${TRAIN_CUDA_DEVICES:-0,1,2,3}"
TRAIN_NPROC="${TRAIN_NPROC:-4}"
VLLM_TP="${VLLM_TP:-4}"
VLLM_DP="${VLLM_DP:-1}"

PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
GENERATION_BATCH_SIZE="${GENERATION_BATCH_SIZE:-64}"


export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${PROJECT}/../shared_data/modelscope}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export PYTHONFAULTHANDLER=1
export PYTHONPATH="${PROJECT}:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_DEVICES}"
export NPROC_PER_NODE="${TRAIN_NPROC}"

if [ ! -f "${DATA}" ]; then
  echo "micro GRPO dataset not found: ${DATA}"
  exit 1
fi
if [ ! -d "${GRPO_SFT_CHECKPOINT}" ]; then
  echo "SFT checkpoint dir not found: ${GRPO_SFT_CHECKPOINT}"
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

echo "DATA_SEED=${DATA_SEED}"

swift rlhf \
  --rlhf_type grpo \
  --model "${GRPO_MODEL}" \
  --adapters "${GRPO_SFT_CHECKPOINT}" \
  --ref_adapters "${GRPO_SFT_CHECKPOINT}" \
  --ignore_data_skip true \
  --train_type lora \
  --lora_rank 16 \
  --lora_alpha 32 \
  --external_plugins "${PLUGIN}" \
  --reward_funcs schema_transition_reward schema_consistency_reward \
  --reward_weights 0.7 0.3 \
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
  --learning_rate 5e-6 \
  --warmup_ratio 0.05 \
  --max_length 4096 \
  --vllm_max_model_len 4096 \
  --max_completion_length 512 \
  --temperature 1.0 \
  --top_p 0.9 \
  --top_k 50 \
  --beta 0.04 \
  --deepspeed zero3 \
  --logging_steps 10 \
  --log_level warning \
  --log_level_replica warning \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 50 \
  --dataloader_num_workers 1 \
  --dataset_num_proc 1 \
  --output_dir "${OUTPUT_DIR}" \
  --report_to tensorboard \
  --log_completions false \
  --async_generate false \
  --vllm_mode colocate \
  --sleep_level 1 \
  --offload_model true \
  --offload_optimizer true \
  --vllm_gpu_memory_utilization 0.6 \
  --vllm_tensor_parallel_size "${VLLM_TP}" \
  --vllm_data_parallel_size "${VLLM_DP}" \
  --move_model_batches 4 
