from shopgraph.common.rate_limit import SharedFileRateLimiter


def test_shared_limiter_reserves_slots_across_instances(tmp_path):
    path = tmp_path / "model.lock"
    first = SharedFileRateLimiter(path, requests_per_second=1)
    second = SharedFileRateLimiter(path, requests_per_second=1)

    assert first.acquire()
    assert not second.acquire(blocking=False)
    path.write_text("0")
    assert second.acquire(blocking=False)
