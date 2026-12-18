#!/usr/bin/env python3
"""Validate a JSONL artifact and optionally write its valid, unique records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--unique-key")
    args = parser.parse_args()

    valid: list[dict] = []
    invalid_lines: list[int] = []
    duplicate_lines: list[int] = []
    seen: set[object] = set()
    # JSON strings may legally contain Unicode line separators such as U+2028.
    # JSONL records are separated only by the file's physical ``\n`` bytes, so
    # str.splitlines() would incorrectly split otherwise valid model outputs.
    with args.input.open(encoding="utf-8") as stream:
        physical_lines = list(stream)
    for line_number, line in enumerate(physical_lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            invalid_lines.append(line_number)
            continue
        if not isinstance(record, dict):
            invalid_lines.append(line_number)
            continue
        if args.unique_key:
            value = record.get(args.unique_key)
            if value in seen:
                duplicate_lines.append(line_number)
                continue
            seen.add(value)
        valid.append(record)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as stream:
            for record in valid:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output) if args.output else None,
                "valid": len(valid),
                "invalid_lines": invalid_lines,
                "duplicate_lines": duplicate_lines,
            }
        )
    )


if __name__ == "__main__":
    main()
