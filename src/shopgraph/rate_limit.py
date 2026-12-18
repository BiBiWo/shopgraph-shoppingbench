"""Rate limiting that remains effective when rollout tasks use child processes."""

from __future__ import annotations

import asyncio
import fcntl
import os
import time
from pathlib import Path

from langchain_core.rate_limiters import BaseRateLimiter


class SharedFileRateLimiter(BaseRateLimiter):
    """Reserve one request slot at a time across all local rollout workers.

    ``InMemoryRateLimiter`` is reset whenever ``--isolate-tasks`` creates a
    child process.  This small file-backed limiter retains the next permitted
    request time under an advisory lock, so every child respects the same RPM
    budget.  A process crash releases the lock automatically.
    """

    def __init__(self, path: str | Path, *, requests_per_second: float) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be positive")
        self.path = Path(path)
        self.interval = 1 / requests_per_second

    def acquire(self, *, blocking: bool = True) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0)
                try:
                    next_allowed = float(handle.read().strip() or 0)
                except ValueError:
                    next_allowed = 0
                now = time.time()
                delay = max(0.0, next_allowed - now)
                if delay and not blocking:
                    return False
                if delay:
                    time.sleep(delay)
                granted_at = time.time()
                handle.seek(0)
                handle.truncate()
                handle.write(f"{granted_at + self.interval:.9f}")
                handle.flush()
                os.fsync(handle.fileno())
                return True
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    async def aacquire(self, *, blocking: bool = True) -> bool:
        return await asyncio.to_thread(self.acquire, blocking=blocking)
