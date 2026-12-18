#!/usr/bin/env bash
# Run the upstream synthesizer from its own directory so its Lucene index resolves.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_dir"
bench_dir=$(cd -- "${SHOPPINGBENCH_ROOT:-../ShoppingBench}" && pwd)
output_dir=${OUTPUT_DIR:-output/taskbank-qwen-v1}
python_bin=${PYTHON_BIN:-python3}
if [[ -n ${OPENAI_API_KEY:-} ]]; then
    : "${OPENAI_BASE_URL:?Set OPENAI_BASE_URL for the supplied OPENAI_API_KEY}"
else
    export OPENAI_API_KEY=${SJTU_API_KEY:?Set SJTU_API_KEY or an OpenAI-compatible key and URL}
    export OPENAI_BASE_URL=${MODEL_BASE_URL:-https://models.sjtu.edu.cn/api/v1}
fi
export OPENAI_TIMEOUT=${OPENAI_TIMEOUT:-30}
export OPENAI_MAX_RETRIES=${OPENAI_MAX_RETRIES:-0}
export OPENAI_MIN_INTERVAL_SECONDS=${OPENAI_MIN_INTERVAL_SECONDS:-8}

"$python_bin" - "$bench_dir" "$output_dir" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

bench, output = map(Path, sys.argv[1:])
for task in ("product", "voucher", "shop"):
    path = Path("configs/taskbank-qwen-v1") / f"{task}.qwen.json"
    config = json.loads(path.read_text())
    directory = (output / task).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    config["synthesize_prompt_file"] = str(bench / "src/agent/prompt/synthesize.md")
    config["documents_file"] = str(bench / "resources/documents.jsonl")
    config["synthesize_file"] = str(directory / "raw.jsonl")
    run_config = directory / "config.json"
    run_config.write_text(json.dumps(config, indent=2))
    subprocess.run([sys.executable, "src/agent/run_synthesize.py", str(run_config)],
                   cwd=bench, check=True)
PY
