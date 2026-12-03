# Sotopia Execution and Environment Guide

## 1. Installation and Base Environment

### 1.1 Core dependencies

Install the two fixed versions first:

```bash
pip install "ms_swift==4.0.0"
pip install "sotopia==0.1.4"
```

### 1.2 Remaining dependencies

Install the rest from `requirements.txt`:

```bash
pip install -r requirements.txt
```

If some packages are already present in your environment, you can install only what is missing.

### 1.3 Redis and base variables

```bash
export REDIS_OM_URL="redis://127.0.0.1:6379"
export SOTOPIA_STORAGE_BACKEND=redis
```

`REDIS_OM_URL` is required. `SOTOPIA_STORAGE_BACKEND` is usually kept as `redis`.

### 1.4 Repository layout

The `sotopia/` directory contains the main implementation and experiment artifacts for this project:

- `data_prepare/`: generated datasets and intermediate training data used by the pipeline.
- `stepwise_gym/`: the environment abstraction and rollout-related adapters.
- `sotopia_fast/`: project-specific agents, prompts, response helpers, graph utilities, and evaluation helpers.
- `train_utils/`: training presets and entry points for SFT / GRPO runs.
- `agentic grpo/`: notes and patches for the agentic GRPO variant.
- `cluster/`: graph construction outputs, including cluster assignments and graph artifacts.
- `reflections/`: reflection outputs and node extraction results.
- `output/`: rollout logs, training logs, and other runtime artifacts.
- `Sotopia results/`: retained benchmark and evaluation outputs.

The scripts `01` to `12` form the training and evaluation pipeline:

- `01` to `07`: episode running, reflection generation, node extraction, clustering, graph construction, and SFT data preparation.
- `08` to `11`: rollout service startup, GRPO training, graph update, Graph-GRPO data construction, and colocate training.
- `12`: final test / evaluation script.

### 1.5 Variables to check on a new machine

These variables often need to be reviewed or overridden when moving to another machine:

| Variable | Meaning | Often changed on a new machine |
|---|---|---|
| `REDIS_OM_URL` | Redis address used to store episode logs | Yes |
| `SOTOPIA_STORAGE_BACKEND` | Storage backend, usually `redis` | Usually no |
| `LOCAL_BASE_URL` | Local vLLM/OpenAI-compatible endpoint | Depends on deployment |
| `REMOTE_BASE_URL` | Remote vLLM/OpenAI-compatible endpoint | Depends on deployment |
| `MODELSCOPE_CACHE` | ModelScope cache directory | Yes |
| `NCCL_SOCKET_IFNAME` | Network interface for multi-GPU communication | Yes |
| `GLOO_SOCKET_IFNAME` | Network interface for multi-process communication | Yes |
| `CUDA_VISIBLE_DEVICES` | GPU list for training or rollout | Yes |
| `TRAIN_CUDA_DEVICES` | GPU list actually used by the training scripts | Yes |
| `GRPO_MODEL` | Base model used in the GRPO stage | Usually experiment-specific |
| `GRPO_SFT_CHECKPOINT` | SFT checkpoint loaded in the GRPO stage | Yes |
| `SOTOPIA_ENV_MODEL` | Environment-side model during rollout | Yes |
| `SOTOPIA_TEST_MODEL` | Test-side model during rollout | Yes |
| `SOTOPIA_PARTNER_MODEL` | Partner-side model during rollout | Yes |
| `SOTOPIA_TEST_AGENT_TYPE` | Test-side agent type | Usually no |
| `SOTOPIA_PARTNER_AGENT_TYPE` | Partner-side agent type | Usually no |

### 1.6 Environment variable categories

- **Usually must be updated when moving machines**: `REDIS_OM_URL`, `OPENAI_BASE_URL`, `OPENAI_API_KEYS`, `MODELSCOPE_CACHE`, `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, `CUDA_VISIBLE_DEVICES`, `TRAIN_CUDA_DEVICES`
- **Strongly tied to the experiment setup**: `GRPO_MODEL`, `GRPO_SFT_CHECKPOINT`, `SOTOPIA_ENV_MODEL`, `SOTOPIA_TEST_MODEL`, `SOTOPIA_PARTNER_MODEL`, `VLLM_TP`, `VLLM_DP`
- **Usually safe to keep default**: `SOTOPIA_STORAGE_BACKEND=redis`, `VLLM_LOGGING_LEVEL=WARNING`, `PYTHONFAULTHANDLER=1`

### 1.7 Agentic GRPO

If you want to run the `agentic grpo` variant, start with:

`agentic grpo/agentic grpo.md`

This variant switches the GRPO / rollout pipeline to a trajectory-level training mode for agent tasks. Its main properties are:

- Aggregate reward / advantage over the full trajectory
- Share credit assignment across steps in the same trajectory
- Treat each step as an independent sample during training

Enable it with:

```bash
export SWIFT_AGENT_TRAJECTORY_MODE=1
```

For trajectory debugging, also refer to `AGENT_DEBUG_PATH` in the documentation.

## 2. Minimal Pipeline (01 -> 07)

### Step A: Run a small batch of episodes (01)

```bash
python3 01_run_batch.py \
  --scenario-file data_prepare/train_test_split.json \
  --split train \
  --play-mode self_play \
  --env-model custom/gpt-4o@https://openai.com/v1 \
  --test-model openai:gpt-4o \
  --test-agent llm \
  --partner-model openai:gpt-4o \
  --partner-agent llm \
  --limit 20 \
  --max-concurrency 2 \
  --max-turn-number 8 \
  --tag llm_min_test \
  --push-to-db
```

### Step B: Read score summaries

```bash
python3 sotopia_fast/read_score.py \
  --tag llm_min_test \
  --test-model openai:gpt-4o \
```

### Step C: Turn-by-turn reflection (02)

> This pipeline currently uses `train_set` as the execution order source.

```bash
python3 02_reflection_turn_by_turn.py \
  --tag llm_min_test \
  --test-model openai:gpt-4o \
  --run-order data_prepare/train_test_split.json \
  --limit 20 \
  --workers 4 \
  --turn-workers 4 \
  --turn-sample-prob 0.5 \
  --output reflections/turn_reflections.jsonl
```

### Step D: Node extraction (03)

```bash
python3 03_node_extract.py \
  --input reflections/turn_reflections.jsonl \
  --output reflections/reflections_nodes.jsonl \
  --workers 4 \
  --limit 200
```

### Step E: Node clustering (04)

```bash
python3 04_node_cluster.py \
  --nodes reflections/reflections_nodes.jsonl \
  --output-clusters cluster/clusters.json \
  --batch-size 20 \
  --num-rounds 3 \
  --max-concurrency 4
```

### Step F: Graph construction (05)

```bash
python3 05_graph_construct.py \
  --nodes reflections/reflections_nodes.jsonl \
  --clusters cluster/clusters.json \
  --output-json cluster/graph_schema.json \
  --output-png cluster/graph_schema.png \
  --output-assignment-debug cluster/cluster_assignment_debug.json
```

### Step G: Sample SFT inputs (06)

> This pipeline currently uses `train_set` as the execution order source.

```bash
python3 06_sample_sft_input.py \
  --tag llm_min_test \
  --test-model openai:gpt-4o \
  --run-order data_prepare/train_test_split.json \
  --test-side model \
  --limit 200 \
  --turn-sample-prob 0.5 \
  --output data_prepare/sft_input.jsonl
```

### Step H: Build SFT data (07)

```bash
python3 07_build_sft_data.py \
  --input data_prepare/sft_input.jsonl \
  --output data_prepare/sft_data.jsonl \
  --graph cluster/graph_schema.json \
  --clusters cluster/clusters.json \
  --embeddings-path cluster/node_embeddings.npz \
  --limit 100 \
  --workers 4 \
  --top-paths 3
```

### Step I: Run SFT

```bash
torchrun --nproc_per_node=<GPU_COUNT> -m train_utils.entry --mode sft --preset y01
```

SFT inputs and outputs:

- Input data: `./sft_data.jsonl` (can be overridden with `DATASET_PATH`)
- Default output directory (`y01` preset): `./output_llama31_8b/`
- Main artifact: `./output_llama31_8b/checkpoint-*/`

### Step J: Run the two 08 scripts on different GPUs

Start the rollout service:

```bash
sh 08_rollout.sh
```

Then start GRPO training:

```bash
export GRPO_SFT_CHECKPOINT=./output_llama31_8b/checkpoint-<your-SFT-step>
sh 08_grpo.sh
```

08-stage inputs and outputs:

- `08_rollout.sh` input:
  - Plugin: `sotopia_fast/plugin.py`
  - Model: environment variable `GRPO_MODEL` (default Llama)
- `08_rollout.sh` outputs:
  - Rollout service log: `output/rollout_server_*.log`
  - LLM request log: `output/llm_io_rollout.jsonl`
  - Rollout traces: `output/rollout_traces/*.jsonl` (written by the scheduler pipeline)
- `08_grpo.sh` input:
  - Initial checkpoint: `GRPO_SFT_CHECKPOINT`
  - Training data: `data_prepare/grpo_dataset_from_train_test_split.jsonl`
- `08_grpo.sh` output:
  - GRPO checkpoints: `output/grpo_task1_*/checkpoint-*`

### Step K: Run 09 and 10 (graph update + Graph-GRPO data construction)

First run 09, which updates the graph from rollout traces and writes rewarded step data:

```bash
python3 09_update_graph_from_rollouts.py \
  --trace-dir output/rollout_traces \
  --name macro_update \
  --set-latest
```

Then run 10, which builds `graph_grpo_dataset.jsonl`:

```bash
python3 10_build_graph_grpo_data.py \
  --input cluster/graph_versions/graph_update__macro_update__<timestamp>/rewarded_rollout_steps.jsonl \
  --output data_prepare/graph_grpo_dataset.jsonl \
  --selection-summary-out output/graph_grpo_selection_summary.jsonl
```

Main artifact from step 10:

- `data_prepare/graph_grpo_dataset.jsonl`

### Step L: Run 11 (Graph-GRPO training)

```bash
export GRPO_SFT_CHECKPOINT=./output/grpo_task1_<your-08-output-dir>/checkpoint-<step>
sh 11_graph_grpo_colocate.sh
```

11-stage inputs and outputs:

- Input data: `data_prepare/graph_grpo_dataset.jsonl`
- Input checkpoint: `GRPO_SFT_CHECKPOINT`
- Output directory: `output/graph_grpo_*/`
- Main artifact: `output/graph_grpo_*/checkpoint-*`

### Repeat 08 -> 09 -> 10 -> 11

### Step M: Final evaluation (`test.sh`)

```bash
sh test.sh
```

`test.sh` runs:

- `self_play` / `partner_play`
- `test_all` / `test_hard`

Each batch calls:

- `01_run_batch.py` for episode execution
- `sotopia_fast/read_score.py` for score aggregation

Outputs:

- Results directory: `results/<TAG>/`
- LLM request log: `<TAG>.jsonl` in the current directory (generated by the renaming logic in `test.sh`)

