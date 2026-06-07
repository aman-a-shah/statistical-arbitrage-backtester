from stat_arb.benchmark import benchmark_event_loop


def test_benchmark_event_loop_returns_throughput():
    result = benchmark_event_loop(events=2_000, warmup_events=500)

    assert result.events > 0
    assert result.elapsed_seconds >= 0
    assert result.events_per_second > 0
