import os
import signal
import time
from dataclasses import replace

import pytest
from sglang.srt.mem_cache.replayssm_prefix_cluster_planner import (
    ReplaySSMClusterPath,
)
from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
    ReplaySSMLatencyProfilePoint,
    ReplaySSMLatencyV3Model,
    ReplaySSMMILPClusterCandidate,
    ReplaySSMMILPClusterSnapshot,
    ReplaySSMMILPPartialTarget,
    ReplaySSMMILPPlanningSnapshot,
    ReplaySSMMILPRequestTarget,
    ReplaySSMMILPWorkerConfig,
    estimate_latency_v3,
    estimate_profile_latency,
    evaluate_latency_candidate,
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


def test_latency_profile_interpolates_recovery_factor_and_suffix_axes():
    points = tuple(
        ReplaySSMLatencyProfilePoint(recovery, factor, suffix, False, latency)
        for recovery, factor, suffix, latency in (
            (16, 0, 64, 20.0),
            (16, 16, 64, 12.0),
            (32, 0, 64, 40.0),
            (32, 32, 64, 16.0),
            (16, 0, 128, 30.0),
            (16, 16, 128, 22.0),
            (32, 0, 128, 50.0),
            (32, 32, 128, 26.0),
        )
    )

    assert estimate_profile_latency(
        points,
        recovery_tokens=24,
        factor_tokens=12,
        new_tokens=96,
        state_loaded=False,
    ) == 27.0


def _latency_snapshot(*, factor_budget: int, points, paths, targets, current_state):
    return ReplaySSMMILPPlanningSnapshot(
        snapshot_epoch=1,
        control_epoch=1,
        topology_hash="latency-v2",
        cost_version=2,
        clusters=(
            ReplaySSMMILPClusterSnapshot(
                "cluster",
                paths,
                current_state_prefixes=(current_state,),
                request_targets=targets,
            ),
        ),
        state_stride_blocks=4,
        state_bytes=64,
        factor_bytes=16,
        hbm_budget_bytes=64 + factor_budget,
        state_budget_bytes=64,
        factor_budget_bytes=factor_budget,
        state_load_ms=0.0,
        factor_replay_ms=1.0,
        recompute_ms=1.0,
        state_admission_ms=1000.0,
        objective_mode="latency_v2",
        latency_profile=points,
        time_limit_seconds=5.0,
    )


def _latency_v3_model():
    return ReplaySSMLatencyV3Model(
        endpoint_state_ms=((1, 30.0), (8, 32.0)),
        state_bucket_coefficients=(10.0, 2.0, -4.0, -2.0, 1.0),
        max_state_recovery_tokens=256,
        p95_error_ms=2.0,
    )


def test_latency_v2_prefers_factor_that_avoids_expensive_long_recompute():
    shared = tuple(
        tuple(range(index * 16, (index + 1) * 16)) for index in range(4)
    )
    short_tail = (tuple(range(1000, 1016)),)
    long_tail = tuple(
        tuple(range(2000 + index * 16, 2016 + index * 16)) for index in range(4)
    )
    short_path = ReplaySSMClusterPath(shared + short_tail, (0, 0, 0, 0, 0, 10))
    long_path = ReplaySSMClusterPath(shared + long_tail, (0, 0, 0, 0, 0, 0, 0, 0, 1))
    short_prefix = tuple(token for block in shared + short_tail for token in block)
    long_prefix = tuple(token for block in shared + long_tail for token in block)
    current_state = tuple(token for block in shared for token in block)
    points = tuple(
        ReplaySSMLatencyProfilePoint(recovery, factor, 0, True, latency)
        for recovery, factor, latency in (
            (16, 0, 5.0),
            (16, 16, 5.0),
            (64, 0, 100.0),
            (64, 16, 40.0),
            (64, 64, 20.0),
        )
    ) + tuple(
        ReplaySSMLatencyProfilePoint(recovery, 0, 0, False, 1000.0)
        for recovery in (80, 128)
    )
    snapshot = _latency_snapshot(
        factor_budget=16,
        points=points,
        paths=(short_path, long_path),
        targets=(
            ReplaySSMMILPRequestTarget(short_prefix, 0, 10.0),
            ReplaySSMMILPRequestTarget(long_prefix, 0, 1.0),
        ),
        current_state=current_state,
    )

    result = solve_snapshot(snapshot)

    assert result.status == "optimal"
    assert result.factor_count == 1
    parent, child = result.candidates[0].factor_edges[0]
    assert parent == current_state
    assert child == current_state + long_tail[0]


def test_latency_v2_can_stop_before_nonmonotonic_full_factor_coverage():
    blocks = tuple(
        tuple(range(index * 16, (index + 1) * 16)) for index in range(8)
    )
    path = ReplaySSMClusterPath(blocks, (0, 0, 0, 0, 0, 0, 0, 0, 1))
    prefix = tuple(token for block in blocks for token in block)
    current_state = tuple(token for block in blocks[:4] for token in block)
    points = tuple(
        ReplaySSMLatencyProfilePoint(64, factor, 0, True, latency)
        for factor, latency in ((0, 100.0), (32, 20.0), (64, 40.0))
    ) + (ReplaySSMLatencyProfilePoint(128, 0, 0, False, 1000.0),)
    snapshot = _latency_snapshot(
        factor_budget=64,
        points=points,
        paths=(path,),
        targets=(ReplaySSMMILPRequestTarget(prefix, 0, 1.0),),
        current_state=current_state,
    )

    result = solve_snapshot(snapshot)

    assert result.status == "optimal"
    assert result.factor_count == 2
    assert result.expected_restore_ms == 20.0


def test_latency_v3_accepts_bucket_state_and_intermediate_factor_profile():
    blocks = tuple(
        tuple(range(index * 16, (index + 1) * 16)) for index in range(8)
    )
    path = ReplaySSMClusterPath(blocks, (0, 0, 0, 0, 0, 0, 0, 0, 1))
    prefix = tuple(token for block in blocks for token in block)
    current_state = prefix[:64]
    points = tuple(
        ReplaySSMLatencyProfilePoint(64, factor, suffix, True, latency)
        for factor, suffix, latency in (
            (0, 1, 80.0),
            (32, 1, 60.0),
            (64, 1, 40.0),
            (0, 8, 82.0),
            (32, 8, 62.0),
            (64, 8, 42.0),
        )
    ) + tuple(
        ReplaySSMLatencyProfilePoint(0, 0, suffix, True, latency)
        for suffix, latency in ((1, 30.0), (8, 32.0))
    ) + tuple(
        ReplaySSMLatencyProfilePoint(128, factor, suffix, False, latency)
        for factor, suffix, latency in (
            (0, 1, 100.0),
            (64, 1, 70.0),
            (0, 8, 102.0),
            (64, 8, 72.0),
        )
    )
    snapshot = ReplaySSMMILPPlanningSnapshot(
        snapshot_epoch=1,
        control_epoch=1,
        topology_hash="latency-v3",
        cost_version=3,
        clusters=(
            ReplaySSMMILPClusterSnapshot(
                "cluster",
                (path,),
                current_state_prefixes=(current_state,),
                request_targets=(ReplaySSMMILPRequestTarget(prefix, 1, 1.0),),
            ),
        ),
        state_stride_blocks=4,
        state_bytes=64,
        factor_bytes=16,
        hbm_budget_bytes=96,
        state_budget_bytes=64,
        factor_budget_bytes=32,
        state_load_ms=0.0,
        factor_replay_ms=1.0,
        recompute_ms=1.0,
        objective_mode="latency_v3",
        latency_profile=points,
        latency_v3_model=_latency_v3_model(),
    )

    result = solve_snapshot(snapshot)

    assert result.status == "optimal"
    assert result.cost_version == 3


def test_latency_v3_rejects_renamed_latency_v2_profile():
    snapshot = _snapshot(1)
    old_points = (
        ReplaySSMLatencyProfilePoint(64, 0, 64, False, 80.0),
        ReplaySSMLatencyProfilePoint(64, 64, 64, False, 60.0),
    )

    with pytest.raises(ValueError, match="new-token points at 1 and 8"):
        replace(
            snapshot,
            objective_mode="latency_v3",
            cost_version=3,
            latency_profile=old_points,
        )


def test_latency_v3_interpolates_state_backed_recovery_without_v2_fallback():
    points = (
        ReplaySSMLatencyProfilePoint(32, 0, 1, True, 50.0),
        ReplaySSMLatencyProfilePoint(64, 0, 1, True, 70.0),
        ReplaySSMLatencyProfilePoint(48, 0, 1, False, 100.0),
    )

    assert estimate_profile_latency(
        points,
        recovery_tokens=48,
        factor_tokens=0,
        new_tokens=1,
        state_loaded=True,
    ) == 100.0
    assert estimate_profile_latency(
        points,
        recovery_tokens=48,
        factor_tokens=0,
        new_tokens=1,
        state_loaded=True,
        allow_state_recovery_interpolation=True,
    ) == 60.0


def test_latency_v3_uses_compact_state_bucket_model():
    points = (
        ReplaySSMLatencyProfilePoint(64, 0, 1, False, 100.0),
        ReplaySSMLatencyProfilePoint(64, 64, 1, False, 70.0),
    )

    latency = estimate_latency_v3(
        points,
        _latency_v3_model(),
        recovery_tokens=64,
        factor_tokens=32,
        new_tokens=1,
        state_loaded=True,
    )

    assert latency == 38.515625


def test_latency_evaluator_does_not_credit_factor_after_a_chain_gap():
    blocks = tuple(
        tuple(range(index * 16, (index + 1) * 16)) for index in range(8)
    )
    prefix = tuple(token for block in blocks for token in block)
    source = tuple(token for block in blocks[:4] for token in block)
    cluster = ReplaySSMMILPClusterSnapshot(
        "cluster",
        (ReplaySSMClusterPath(blocks, (0, 0, 0, 0, 0, 0, 0, 0, 1)),),
        request_targets=(ReplaySSMMILPRequestTarget(prefix, 0, 1.0),),
    )
    profile = tuple(
        ReplaySSMLatencyProfilePoint(64, factor, 0, True, latency)
        for factor, latency in ((0, 100.0), (16, 80.0), (64, 20.0))
    )
    candidate = ReplaySSMMILPClusterCandidate(
        "cluster",
        (source,),
        ((prefix[:80], prefix[:96]),),
    )

    cost = evaluate_latency_candidate(
        cluster,
        candidate,
        profile=profile,
        state_load_ms=0.0,
        joint_recompute_ms_per_token=1.0,
    )

    assert cost == 164.0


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


def test_worker_keeps_new_snapshot_pending_while_suspended():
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
        assert not client.telemetry.inflight
        assert client.telemetry.pending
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


def test_worker_resumes_snapshot_that_was_already_inflight():
    client = ReplaySSMMILPWorkerClient(
        ReplaySSMMILPWorkerConfig(thread_count=1, shutdown_timeout_seconds=5)
    )
    try:
        client.start()
        _wait_for(client, lambda _values: client.telemetry.ready)
        client.submit(_snapshot(8))
        assert client.telemetry.inflight
        client.suspend()
        time.sleep(0.05)

        assert client.telemetry.inflight
        assert client.poll() == ()

        client.resume()
        results = _wait_for(client, lambda values: len(values) == 1)
        assert [result.snapshot_epoch for result in results] == [8]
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
