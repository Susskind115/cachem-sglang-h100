import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorSpan
from sglang.srt.mem_cache.replayssm_prefix_replica import (
    ReplaySSMFactorBlockRef,
    ReplaySSMPrefixRuntime,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMLogicalEdgeId,
    ReplaySSMLogicalNodeId,
    ReplaySSMReplicaHandle,
    ReplaySSMReplicaKind,
    ReplaySSMReplicaRecord,
    ReplaySSMReplicaTier,
    ReplaySSMRestoreMode,
    ReplaySSMRestoreStep,
    ReplaySSMRestoreProgram,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestReplaySSMSelectedRecoveryTelemetry(unittest.TestCase):
    def test_selected_recovery_diagnostic_reaches_customized_info(self):
        namespace = "selected-recovery"
        state = ReplaySSMLogicalNodeId(namespace, "state", 384)
        parent = ReplaySSMLogicalNodeId(namespace, "factor-parent", 384)
        child = ReplaySSMLogicalNodeId(namespace, "factor-child", 400)
        edge = ReplaySSMLogicalEdgeId(parent, child)
        state_handle = ReplaySSMReplicaHandle(
            1, 2, ReplaySSMReplicaKind.STATE, ReplaySSMReplicaTier.HBM
        )
        factor_handle = ReplaySSMReplicaHandle(
            3, 4, ReplaySSMReplicaKind.FACTOR, ReplaySSMReplicaTier.HBM
        )
        factor_record = ReplaySSMReplicaRecord(
            factor_handle,
            edge,
            "compatibility",
            ReplaySSMFactorBlockRef(
                (ReplaySSMFactorSpan(7, 1, 0, 16),),
            ),
        )
        program = ReplaySSMRestoreProgram(
            catalog_epoch=9,
            compatibility="compatibility",
            target=child,
            steps=(
                ReplaySSMRestoreStep(
                    ReplaySSMRestoreMode.LOAD_STATE,
                    state,
                    state,
                    ReplaySSMReplicaTier.HBM,
                    (state_handle,),
                ),
                ReplaySSMRestoreStep(
                    ReplaySSMRestoreMode.FOLD_FACTORS,
                    parent,
                    child,
                    ReplaySSMReplicaTier.HBM,
                    (factor_handle,),
                    (edge,),
                ),
            ),
            expected_cost=1.0,
        )
        request = SimpleNamespace(
            execution=SimpleNamespace(program=program, records=(factor_record,)),
            attention_prefix_length=400,
            token_ids=torch.arange(500),
            selected_recovery_diagnostic_recipient=None,
        )
        recipient = SimpleNamespace(customized_info=None)
        request.selected_recovery_diagnostic_recipient = recipient

        runtime = object.__new__(ReplaySSMPrefixRuntime)
        runtime._telemetry = {
            "selected_recovery_graph_replays": 0,
            "selected_recovery_eager_forwards": 0,
            "selected_recovery_last_graph_bucket": 0,
            "selected_recovery_workspace_peak_tokens": 0,
        }

        runtime.record_selected_recovery_diagnostic(request)
        runtime.record_selected_forward(
            graph=True,
            bucket=128,
            workspace_tokens=400,
            request=request,
        )

        info = recipient.customized_info["replayssm_selected_recovery"][0]
        self.assertEqual(info["source_tokens"], 384)
        self.assertEqual(info["restored_tokens"], 400)
        self.assertEqual(info["factor_tokens"], 16)
        self.assertEqual(info["recompute_tokens"], 0)
        self.assertEqual(info["prefix_tokens"], 500)
        self.assertEqual(info["factor_page_ids"], [7])
        self.assertEqual(info["factor_view_tokens"], 16)
        self.assertTrue(info["graph_replay"])
        self.assertEqual(info["graph_bucket"], 128)


if __name__ == "__main__":
    unittest.main()
