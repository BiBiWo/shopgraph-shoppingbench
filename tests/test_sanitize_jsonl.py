import json
import subprocess
import sys
from pathlib import Path


def test_unicode_line_separator_is_not_treated_as_jsonl_boundary(tmp_path: Path) -> None:
    source = tmp_path / "source.jsonl"
    output = tmp_path / "output.jsonl"
    record = {"task_id": "one", "model_output": "before\u2028after"}
    source.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/sanitize_jsonl.py",
            str(source),
            "--output",
            str(output),
            "--unique-key",
            "task_id",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(result.stdout)["valid"] == 1
    assert json.loads(output.read_text(encoding="utf-8")) == record
