"""Durable request reservations: failures keep their allowance until reconciled."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

# Historical pilot estimates in USD per million tokens. Check provider pricing before use.
RATES = {
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6.1-sol": (2.0, 10.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.3-astra": (8.0, 40.0),
}


class BudgetExhausted(RuntimeError):
    pass


def validate_teacher(model: str, paid: bool) -> None:
    if "astra" in model.lower() and not paid:
        raise ValueError("Astra requires paid accounting")
    if paid and model not in RATES:
        raise ValueError("Unapproved paid teacher")


class Budget:
    def __init__(self, path: Path, limit: float | None = 3.0, *, standard_30m=False):
        self.standard_30m = standard_30m
        if limit is not None and not 0 < limit <= 26:
            raise ValueError("Pilot budget must be in (0, 26] USD")
        self.path, self.limit = path, limit
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, model TEXT, "
                "reserved REAL, charged REAL, state TEXT, usage TEXT, created REAL)"
            )

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def reserve(self, model: str, input_bound: int, max_output: int) -> int:
        validate_teacher(model, True)
        a, b = RATES[model]
        # Byte-based input upper estimate plus framing overhead; 25% extra margin.
        amount = (
            1.25 * (input_bound * a * (1.25 if self.standard_30m else 3.5) + max_output * b) / 1e6
        )
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            used = db.execute(
                "SELECT COALESCE(SUM(COALESCE(charged,reserved)),0) FROM calls"
            ).fetchone()[0]
            if self.limit is not None and used + amount > self.limit:
                raise BudgetExhausted("OpenAI pilot budget reservation would exceed limit")
            cursor = db.execute(
                "INSERT INTO calls(model,reserved,state,created) VALUES(?,?,?,?)",
                (model, amount, "reserved", time.time()),
            )
            return cursor.lastrowid

    def settle(self, call_id: int, usage: dict | None):
        if not usage or "input_tokens" not in usage or "output_tokens" not in usage:
            return  # Unknown billing keeps the full reservation, including timeouts.
        with self.connect() as db:
            model, reserved = db.execute(
                "SELECT model,reserved FROM calls WHERE id=?", (call_id,)
            ).fetchone()
            a, b = RATES[model]
            details = usage.get("input_token_details") or {}
            creation = details.get("cache_creation", 0)
            inputs = usage["input_tokens"]
            if self.standard_30m:
                # Standard short context. Cache reads, writes and ordinary inputs are disjoint.
                read = details.get("cache_read", 0)
                if min(creation, read, inputs - creation - read, usage["output_tokens"]) < 0:
                    return  # Keep the reservation for malformed provider usage.
                inputs = inputs - creation - read + creation * 1.25 + read * 0.05
            else:
                # Retain the conservative accounting of historical collectors.
                inputs += creation * 2.5
            charged = (inputs * a + usage["output_tokens"] * b) / 1e6
            db.execute(
                "UPDATE calls SET charged=?,state=?,usage=? WHERE id=?",
                (charged, "settled", json.dumps(usage), call_id),
            )
            if charged > reserved:
                raise BudgetExhausted("Usage exceeded conservative reservation; stop and review")

    def summary(self):
        with self.connect() as db:
            rows = db.execute(
                "SELECT model,COUNT(*),SUM(COALESCE(charged,reserved)),"
                "SUM(CASE WHEN charged IS NULL THEN 1 ELSE 0 END) FROM calls GROUP BY model"
            ).fetchall()
        return {
            "limit_usd": self.limit,
            "accounted_usd": sum(r[2] for r in rows),
            "by_model": {
                r[0]: {"calls": r[1], "accounted_usd": r[2], "unsettled": r[3]} for r in rows
            },
        }
