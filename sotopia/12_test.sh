
# Change the model and task here.
MODEL="local:SIPO"
PLAY_MODE="self_play"

MAX_TURN_NUMBER="${MAX_TURN_NUMBER:-20}"
REQUEST_LOG_FILE="${SOTOPIA_LLM_IO_LOG:-llm_log.jsonl}"

run_batch_with_tagged_log() {
  # Clear the default log before each run to avoid stale files polluting the result.
  rm -f "${REQUEST_LOG_FILE}" "${TAG}.jsonl"

  set +e
  python3 01_run_batch.py "$@"
  status=$?
  set -e

  # After the run, rename the default log to the current TAG for batch-level tracking.
  if [ -f "${REQUEST_LOG_FILE}" ]; then
    mv -f "${REQUEST_LOG_FILE}" "${TAG}.jsonl"
  fi

  return "${status}"
}

# ---------------------------------------------------------------------------------------------------------

TASK="test_hard"
TAG="Qwen_$MODEL-$PLAY_MODE-$TASK"

run_batch_with_tagged_log \
  --env-model custom/gpt-4o@https://openai.com/v1 \
  --split $TASK \
  --play-mode $PLAY_MODE \
  --test-model    "$MODEL" \
  --test-agent sipo_v2 \
  --limit 70 \
  --max-concurrency 70 \
  --tag "$TAG" \

python3 sotopia_fast/read_score.py \
  --tag "$TAG" \
  --test-model "$MODEL"

#----------------------------------------------------------------------------------------------------------

TASK="test_all"
TAG="Qwen_$MODEL-$PLAY_MODE-$TASK"

run_batch_with_tagged_log \
  --env-model custom/gpt-4o@https://openai.com/v1 \
  --split $TASK \
  --play-mode $PLAY_MODE \
  --test-model    "$MODEL" \
  --test-agent sipo_v2 \
  --limit 400 \
  --max-concurrency 50 \
  --tag "$TAG" \
  --max-turn-number "$MAX_TURN_NUMBER" \


python3 sotopia_fast/read_score.py \
  --tag "$TAG" \
  --test-model "$MODEL"

#----------------------------------------------------------------------------------------------------------


PLAY_MODE="partner_play"
TASK="test_all"
TAG="Qwen_$MODEL-$PLAY_MODE-$TASK"

run_batch_with_tagged_log \
  --env-model custom/gpt-4o@https://openai.com/v1 \
  --split $TASK \
  --play-mode $PLAY_MODE \
  --test-model    "$MODEL" \
  --test-agent sipo_v2 \
  --limit 800 \
  --max-concurrency 50 \
  --tag "$TAG" \
  --max-turn-number "$MAX_TURN_NUMBER" \
  --partner-model openai:gpt-4o \
  --partner-agent llm \

python3 sotopia_fast/read_score.py \
  --tag "$TAG" \
  --test-model "$MODEL"


PLAY_MODE="partner_play"
TASK="test_hard"
TAG="Qwen_$MODEL-$PLAY_MODE-$TASK"

run_batch_with_tagged_log \
  --env-model custom/gpt-4o@https://openai.com/v1 \
  --split $TASK \
  --play-mode $PLAY_MODE \
  --test-model    "$MODEL" \
  --test-agent sipo_v2 \
  --limit 140 \
  --max-concurrency 50 \
  --tag "$TAG" \
  --max-turn-number "$MAX_TURN_NUMBER" \
  --partner-model openai:gpt-4o \
  --partner-agent llm \

python3 sotopia_fast/read_score.py \
  --tag "$TAG" \
  --test-model "$MODEL"

