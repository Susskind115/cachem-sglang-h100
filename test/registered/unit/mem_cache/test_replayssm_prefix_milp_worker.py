import os
import signal
import time

from sglang.srt.mem_cache.replayssm_prefix_cluster_planner import (
    ReplaySSMClusterPath,
)
from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
    ReplaySSMMILPClusterSnapshot,
    ReplaySSMMILPPartialTarget,
    ReplaySSMMILPPlanningSnapshot,
    ReplaySSMMILPWorkerConfig,
)
from sglang.srt.mem_cache.replayssm_prefix_milp_solver import solve_snapshot
from sglang.srt.mem_cache.replayssm_prefix_milp_worker import (
    ReplaySSMMILPWorkerClient,
)


def _snapshot(epoch: int) -> ReplaySSMMILPPlanningSnapshot:
    blocks = tuple(
        tuple(range(index * 16, (index + 1) * 16)) for index in range(6)
    )
    path = ReplaySSMClusterPath(blocks, (0, 0, 0, 0, 0, 0, 1))
    return ReplaySSMMILPPlanningSnapshot(
        snapshot_epoch=epoch,
        control_epoch=epoch,
        topology_hash=f"topology-{epoch}",
        cost_version=1,
        clusters=(ReplaySSMMILPClusterSnapshot("cluster", (path,)),),
        state_stride_blocks=4,
        state_bytes=64,
        factor_bytes=16,
        hbm_budget_bytes=80,
        state_budget_bytes=64,
        factor_budget_bytes=16,
        state_load_ms=1.0,
        factor_replay_ms=1.0,
        recompute_ms=10.0,
        time_limit_seconds=5.0,
    )


def _wait_for(client, predicate, timeout=30.0):
    deadline = time.monotonic() + timeout
    results = []
    while time.monotonic() < deadline:
        results.extend(client.poll())
        if predicate(results):
            return results
        time.sleep(0.01)
    raise TimeoutError("MILP worker test timed out")


def test_milp_backend_uses_partial_factor_under_tight_budget():
    result = solve_snapshot(_snapshot(1))

    assert result.status == "optimal"
    assert result.relative_gap == 0
    assert result.expected_restore_ms == 12
    assert result.state_count == 1
    assert result.factor_count == 1


def test_milp_backend_places_exact_partial_factor_span():
    blocks = tuple(
        tuple(range(index * 16, (index + 1) * 16)) for index in range(4)
    )
    parent = tuple(token for block in blocks for token in block)
    child = parent + tuple(range(1000, 1007))
    path = ReplaySSMClusterPath(blocks, (0, 0, 0, 0, 0))
    snapshot = ReplaySSMMILPPlanningSnapshot(
        snapshot_epoch=1,
        control_epoch=1,
        topology_hash="partial",
        cost_version=1,
        clusters=(
            ReplaySSMMILPClusterSnapshot(
                "cluster",
                (path,),
                partial_targets=(
                    ReplaySSMMILPPartialTarget(parent, child, 1.0),
                ),
            ),
        ),
        state_stride_blocks=4,
        state_bytes=64,
        factor_bytes=16,
        hbm_budget_bytes=80,
        state_budget_bytes=64,
        factor_budget_bytes=16,
        state_load_ms=1.0,
        factor_replay_ms=1.0,
        recompute_ms=10.0,
    )

    result = solve_snapshot(snapshot)

    assert result.status == "optimal"
    assert result.expected_restore_ms == 1.4375
    assert result.state_count == 1
    assert result.factor_count == 1
    assert len(result.candidates[0].factor_edges[0][1]) == 71


def test_worker_coalesces_to_latest_before_ready_and_shuts_down():
    client = ReplaySSMMILPWorkerClient(
        ReplaySSMMILPWorkerConfig(thread_count=2, shutdown_timeout_seconds=5)
    )
    try:
        client.submit(_snapshot(1))
        client.submit(_snapshot(2))
        client.submit(_snapshot(3))
        results = _wait_for(client, lambda values: len(values) == 1)

        assert [result.snapshot_epoch for result in results] == [3]
        assert client.telemetry.coalesced == 2
        assert client.telemetry.completed == 1
    finally:
        client.shutdown()

    assert client.telemetry.worker_pid is None
    assert not client.telemetry.inflight
    assert not client.telemetry.pending


def test_worker_keeps_inflight_and_coalesces_waiting_snapshots():
    client = ReplaySSMMILPWorkerClient(
        ReplaySSMMILPWorkerConfig(thread_count=2, shutdown_timeout_seconds=5)
    )
    try:
        client.start()
        _wait_for(client, lambda _values: client.telemetry.ready)
        client.submit(_snapshot(4))
        client.submit(_snapshot(5))
        client.submit(_snapshot(6))
        results = _wait_for(client, lambda values: len(values) == 2)

        assert [result.snapshot_epoch for result in results] == [4, 6]
        assert client.telemetry.coalesced >= 1
        assert client.telemetry.submitted == 2
    finally:
        client.shutdown()


def test_worker_suspends_inflight_solve_until_resumed():
    client = ReplaySSMMILPWorkerClient(
        ReplaySSMMILPWorkerConfig(thread_count=1, shutdown_timeout_seconds=5)
    )
    try:
        client.start()
        _wait_for(client, lambda _values: client.telemetry.ready)
        client.suspend()
        client.submit(_snapshot(7))
        time.sleep(0.05)

        assert client.telemetry.suspended
        assert client.telemetry.inflight
        assert client.poll() == ()
        assert client.telemetry.completed == 0

        client.resume()
        results = _wait_for(client, lambda values: len(values) == 1)

        assert [result.snapshot_epoch for result in results] == [7]
        assert client.telemetry.suspends == 1
        assert client.telemetry.resumes == 1
        assert not client.telemetry.suspended
    finally:
        client.shutdown()


def test_worker_ignores_group_sigint_and_restarts_once_after_crash():
    client = ReplaySSMMILPWorkerClient(
        ReplaySSMMILPWorkerConfig(
            thread_count=2,
            shutdown_timeout_seconds=5,
            restart_limit=1,
        )
    )
    try:
        client.start()
        _wait_for(client, lambda _values: client.telemetry.ready)
        first_pid = client.telemetry.worker_pid
        assert first_pid is not None
        os.kill(first_pid, signal.SIGINT)
        time.sleep(0.05)
        assert client._process.poll() is None

        client._process.terminate()
        client._process.wait(5)
        client.submit(_snapshot(7))
        results = _wait_for(client, lambda values: len(values) == 1)

        assert results[0].snapshot_epoch == 7
        assert client.telemetry.restarts == 1
        assert client.telemetry.worker_pid != first_pid
        assert client.telemetry.last_roundtrip_ms >= client.telemetry.last_solve_ms
    finally:
        client.shutdown()
