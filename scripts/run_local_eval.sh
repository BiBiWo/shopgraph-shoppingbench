#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
    echo "Usage: $0 MODEL DATASET OUTPUT_DIR [ADAPTER]" >&2
    exit 2
fi

model=$1 dataset=$2 run=$3
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON_BIN:-"$repo_dir/.venv/bin/python"}
if ! command -v "$python_bin" >/dev/null; then
    echo "Python is unavailable at $python_bin. Set PYTHON_BIN to the project Python." >&2
    exit 2
fi
if [[ ! -d "$model" || ! -f "$dataset" || ! -r "$dataset" ]]; then
    echo "MODEL must be a local model directory and DATASET a readable file." >&2
    exit 2
fi

args=()
if (( $# == 4 )); then
    if [[ ! -r "$4/adapter_config.json" ]]; then
        echo "Cannot read adapter config: $4/adapter_config.json" >&2
        exit 2
    fi
    args+=(--adapter-path "$4")
fi

mkdir -p -- "$run"
exec 9<"$run"
if ! flock -n 9; then
    echo "Run directory is locked by another evaluation: $run" >&2
    exit 1
fi
if [[ ${RESUME:-0} == 1 ]]; then
    args+=(--resume)
elif [[ -n "$(find "$run/." -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Run directory is nonempty: $run. Use RESUME=1 or a new directory." >&2
    exit 2
fi

exec "$python_bin" -u -m shopgraph.training.rollout \
    --model-path "$model" --dataset "$dataset" \
    --output "$run/traces.jsonl" --official-output "$run/official.jsonl" \
    --generation-policy bounded-v1 --group-size 1 \
    --base-url "${SHOPPINGBENCH_BASE_URL:-${SHOPPINGBENCH_URL:-http://127.0.0.1:5631}}" \
    --max-new-tokens "${MAX_NEW_TOKENS:-1024}" --max-steps "${MAX_STEPS:-12}" \
    --temperature "${TEMPERATURE:-0}" --limit "${TASK_LIMIT:-150}" \
    --seed "${SEED:-42}" "${args[@]}"
