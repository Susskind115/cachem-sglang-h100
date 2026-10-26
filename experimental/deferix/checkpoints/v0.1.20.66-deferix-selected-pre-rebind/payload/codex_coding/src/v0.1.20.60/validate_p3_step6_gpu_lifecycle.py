"""Exercise managed Factor publication and restore with small real CUDA pools."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(ROOT / "main_lib/sglang/test/registered/unit/mem_cache"))

import torch
from test_convreplay_factor_transition import fixture, desire, binding
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayPhysicalFactorPool,
    ReplaySSMConvReplayTensorSpec,
)
from sglang.srt.mem_cache.replayssm_convreplay_install_graph import (
    ReplaySSMConvReplayInstallGraphState,
    capture_staging_scatter_graph,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import ReplaySSMStateReplicaPool

OUT = (
    ROOT
    / "codex_coding/results/v0.1.20.60/p3_step6_factor_transition/gpu_lifecycle.json"
)


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "4"
    torch.manual_seed(9401)
    manager, _, tree = fixture()
    spec = ReplaySSMConvReplayTensorSpec(
        layers=1,
        conv_dim=12,
        heads_v=2,
        head_dim=2,
        conv_window=3,
        beta_dtype=torch.float32,
    )
    states = ReplaySSMStateReplicaPool(
        capacity=8,
        active_temporal=torch.zeros(1, 8, 2, 2, 2, device="cuda", dtype=torch.bfloat16),
        active_conv=[torch.zeros(1, 8, 12, 3, device="cuda", dtype=torch.bfloat16)],
    )
    source_ref = states.capture(active_slot=0)
    manager.materialized_state_pool = states
    manager._state_transition.pool = states
    manager._state_transition.entries[("g", 64)].ref = source_ref
    manager._state_replica_refs[("g", 64)] = source_ref
    slot = states.storage_index(source_ref)
    manager._states[("g", 64)] = (states.temporal[:, slot], states.conv[0][:, slot])
    pool = ReplaySSMConvReplayPhysicalFactorPool(
        page_capacity=32, spec=spec, device="cuda"
    )
    manager.shared_factor_pool = pool
    desire(manager, 128)
    staging = ReplaySSMConvReplayInstallGraphState.allocate(
        spec=spec, max_tokens=64, device="cuda"
    )
    graph = capture_staging_scatter_graph(state=staging, pool=pool)
    manager.install_graph_states = [staging]
    manager._install_scatter_graphs = [graph]
    manager.model_runner.server_args.tp_size = 1
    manager.model_runner.req_to_token_pool.mamba_pool.mamba_cache = SimpleNamespace(
        temporal=states.active_temporal,
        conv=states.active_conv,
    )
    batch = SimpleNamespace(
        convreplay_capture_source=64,
        convreplay_capture_stop=128,
        convreplay_capture_groups=["g"],
        convreplay_capture_rows=[0],
        convreplay_capture_sources=[64],
        convreplay_capture_stops=[128],
        convreplay_capture_endpoint_rows=[(128,)],
        convreplay_profile_capture=False,
        batch_size=1,
        extend_prefix_lens_cpu=[64],
        extend_seq_lens=torch.tensor([64]),
        extend_start_loc=torch.tensor([0]),
        convreplay_prefix_tokens=[list(range(128))],
        rids=["producer"],
    )
    manager._begin_selected_captures(batch)
    pending = manager._pending_graph_installs.pop()
    manager._pending_graph_install = None
    ticket = pending.ticket
    assert ticket.phase == "reserved" and pending.materialize_endpoints == ()
    staging.conv_inputs.normal_(mean=0, std=0.1)
    staging.factor_g.fill_(-0.01)
    staging.factor_beta.fill_(0.1)
    expected = staging.conv_inputs.clone()
    # Restore-graph prewarming is separate from this scatter/lifecycle probe.
    manager._prewarm_restore_graphs = lambda **kwargs: None
    manager._finish_graph_install(None, pending)
    assert ticket.phase == "captured" and not manager.has_logical_span(
        binding(ticket), 128
    )
    torch.testing.assert_close(
        pool.gather(ticket.ref).conv_inputs, expected, rtol=0, atol=0
    )
    assert manager._bind_online_factor(tree, ("g", 128), ticket, range(128), None)
    assert manager.ensure_logical_factor_view(binding(ticket), 96)
    assert manager.acquire_route_lease("consumer", "g", 96)
    manager._restore_library = lambda pool: None
    manager._grouped_install_weights = lambda: (
        torch.full((1, 12, 3), 0.05, device="cuda", dtype=torch.bfloat16),
        torch.zeros(1, 12, device="cuda", dtype=torch.bfloat16),
    )
    state, conv = manager._restore_factor_state("g", 96, materialize=False)
    assert torch.isfinite(state).all() and torch.isfinite(conv).all()
    before = pool.available_pages
    desire(manager, None)
    manager._factor_transition.settle()
    assert not manager.has_logical_span(binding(ticket), 128)
    assert pool.available_pages == before
    manager.release_route_lease("consumer")
    assert pool.available_pages == 32 and not manager._factors
    torch.cuda.synchronize()
    report = {
        "physical_gpu": 4,
        "production_install_entry": True,
        "cuda_scatter_graph": True,
        "payload_exact_copy": True,
        "captured_requires_tree_binding": True,
        "interior_endpoint_restored": 96,
        "restore_state_shape": list(state.shape),
        "restore_finite": True,
        "pages_kept_while_reader_active": 32 - before,
        "pages_after_reader_release": 32 - pool.available_pages,
        "limits": [
            "Specified layout with synthetic payload validates the lifecycle; it does not override production planner decisions.",
            "Finite restore output is not a numerical equivalence certification or a serving benchmark.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
