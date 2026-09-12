import unittest
from types import SimpleNamespace

from sglang.srt.mem_cache.replayssm_prefix_cluster_online_runtime import (
    ReplaySSMClusterOnlinePlannerRuntime,
)
from sglang.srt.mem_cache.replayssm_prefix_bootstrap import (
    _option_restores_recurrent_prefix,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _snapshot(paths, *, states=(), factors=()):
    return SimpleNamespace(
        namespace="cluster",
        paths=[
            SimpleNamespace(token_blocks=value)
            for value in paths
        ],
        partial_targets=[],
        request_targets=[],
        current_state_prefixes=tuple(states),
        current_factor_edges=tuple(factors),
    )


def _context(snapshot, trajectories):
    planner = object.__new__(ReplaySSMClusterOnlinePlannerRuntime)
    return {
        "history_ids": {"cluster": tuple(sorted(trajectories))},
        "topologies": {
            snapshot.namespace: planner._snapshot_topology_shape(snapshot)
        },
        "residents": {
            snapshot.namespace: planner._snapshot_resident_shape(snapshot)
        },
    }


class TestReplaySSMTopologyStaleClassifier(unittest.TestCase):
    def test_classifies_history_eviction(self):
        planner = object.__new__(ReplaySSMClusterOnlinePlannerRuntime)
        submitted = _snapshot(((1,), (1, 2)))
        current = _snapshot(((1,), (1, 2)))
        cluster = SimpleNamespace(namespace="cluster", trajectories={"new"})
        context = _context(submitted, {"old"})

        reasons = planner._classify_topology_stale(
            context, (cluster,), (current,)
        )

        self.assertEqual(reasons, ("history_evicted",))

    def test_classifies_path_change(self):
        planner = object.__new__(ReplaySSMClusterOnlinePlannerRuntime)
        submitted = _snapshot(((1,), (1, 2)))
        current = _snapshot(((1,), (1, 3)))
        cluster = SimpleNamespace(namespace="cluster", trajectories={"same"})
        context = _context(submitted, {"same"})

        reasons = planner._classify_topology_stale(
            context, (cluster,), (current,)
        )

        self.assertEqual(reasons, ("path_changed",))

    def test_classifies_resident_change(self):
        planner = object.__new__(ReplaySSMClusterOnlinePlannerRuntime)
        submitted = _snapshot(((),), states=((1,),))
        current = _snapshot(((),), states=((1,), (2,)))
        cluster = SimpleNamespace(namespace="cluster", trajectories={"same"})
        context = _context(submitted, {"same"})

        reasons = planner._classify_topology_stale(
            context, (cluster,), (current,)
        )

        self.assertEqual(reasons, ("resident_changed",))

    def test_records_multiple_reasons(self):
        planner = object.__new__(ReplaySSMClusterOnlinePlannerRuntime)
        planner.telemetry = SimpleNamespace(
            milp_topology_stale_reasons={},
            milp_last_topology_stale_reasons=(),
        )

        planner._record_topology_stale_reasons(
            ("history_evicted", "path_changed", "history_evicted")
        )

        self.assertEqual(
            planner.telemetry.milp_topology_stale_reasons,
            {"history_evicted": 1, "path_changed": 1},
        )
        self.assertEqual(
            planner.telemetry.milp_last_topology_stale_reasons,
            ("history_evicted", "path_changed"),
        )

    def test_reprice_accepts_candidate_objects_in_current_topology(self):
        planner = object.__new__(ReplaySSMClusterOnlinePlannerRuntime)
        snapshot = _snapshot((((1,), (2,)),))
        candidate = SimpleNamespace(
            namespace="cluster",
            state_prefixes=((1,),),
            factor_edges=(((1,), (1, 2)),),
        )

        result, reason = planner._reprice_milp_candidates(
            (snapshot,), (candidate,)
        )

        self.assertEqual(result, (candidate,))
        self.assertEqual(reason, "passed_current_topology")

    def test_reprice_rejects_missing_state(self):
        planner = object.__new__(ReplaySSMClusterOnlinePlannerRuntime)
        snapshot = _snapshot((((1,), (2,)),))
        candidate = SimpleNamespace(
            namespace="cluster",
            state_prefixes=((9,),),
            factor_edges=(),
        )

        result, reason = planner._reprice_milp_candidates(
            (snapshot,), (candidate,)
        )

        self.assertIsNone(result)
        self.assertEqual(reason, "candidate_state_missing")

    def test_reprice_rejects_retiring_resident_state(self):
        planner = object.__new__(ReplaySSMClusterOnlinePlannerRuntime)
        snapshot = _snapshot((((1,), (2,)),), states=((1,),))
        candidate = SimpleNamespace(
            namespace="cluster",
            state_prefixes=(),
            factor_edges=(),
        )

        result, reason = planner._reprice_milp_candidates(
            (snapshot,), (candidate,)
        )

        self.assertIsNone(result)
        self.assertEqual(reason, "repricing_removes_resident_state")

    def test_root_only_recovery_option_is_rejected(self):
        root_only = SimpleNamespace(source_prefix=(), restored_prefix=())
        factor_only = SimpleNamespace(
            source_prefix=(), restored_prefix=(1, 2, 3)
        )

        self.assertFalse(_option_restores_recurrent_prefix(root_only))
        self.assertTrue(_option_restores_recurrent_prefix(factor_only))


if __name__ == "__main__":
    unittest.main()
