from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

_METRIC_PATTERN = re.compile(r"^The (.+?)(?:\(rate\))? is ([0-9]+(?:\.[0-9]+)?)$")


def parse_official_metrics(output: str) -> dict[str, float]:
    metrics = {}
    for raw_line in output.splitlines():
        match = _METRIC_PATTERN.search(raw_line.strip())
        if not match:
            continue
        name = re.sub(r"[^a-z0-9]+", "_", match.group(1).lower()).strip("_")
        metrics[name] = float(match.group(2))
    return metrics


def run_official_evaluator(
    *,
    shoppingbench_root: Path,
    python: Path,
    task_type: str,
    dataset: Path,
    rollout: Path,
    output: Path,
) -> dict[str, float]:
    root = shoppingbench_root.resolve()
    evaluator = root / "src/agent/run_evaluate.py"
    for path in (evaluator, dataset, rollout, python):
        if not path.exists():
            raise FileNotFoundError(path)
    config = {
        "task": task_type,
        "synthesize_file": str(dataset.resolve()),
        "rollout_file": str(rollout.resolve()),
        "model_config": {"model": "shopgraph"},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".json",
        dir=output.parent,
        encoding="utf-8",
        delete=False,
    ) as handle:
        json.dump(config, handle)
        config_path = Path(handle.name)
    try:
        process = subprocess.run(
            [str(python.resolve()), str(evaluator.resolve()), str(config_path.resolve())],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
    finally:
        config_path.unlink(missing_ok=True)
    combined = process.stdout + ("\n" + process.stderr if process.stderr else "")
    output.with_suffix(".log").write_text(combined, encoding="utf-8")
    if process.returncode != 0:
        raise RuntimeError(
            f"ShoppingBench evaluator exited with {process.returncode}; "
            f"see {output.with_suffix('.log')}"
        )
    metrics = parse_official_metrics(process.stdout)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
