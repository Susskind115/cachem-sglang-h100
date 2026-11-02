"""Correctness test for the buffered output-only linear-attention decode kernel
(ReplaySSM Part A), implemented in
``python/sglang/srt/layers/attention/fla/fused_recurrent_linear_replayssm.py``.

One kernel, two gate granularities (selected by ``is_kda``):
  * GDN (``is_kda=False``): per-head SCALAR gate. Ground truth =
    ``fused_recurrent_gated_delta_rule_packed_decode`` (fused_recurrent.py:186).
  * KDA (``is_kda=True``):  per-K-channel gate. Ground truth =
    ``fused_recurrent_kda_packed_decode`` (fused_recurrent.py:406). The KDA
    baseline takes the per-K gate flattened (``a``=[B, HV*K], ``dt_bias``=[HV*K]);
    the ReplaySSM kernel takes it as [B, HV, K] / [HV, K]. Same memory layout,
    so we build [B, HV, K] / [HV, K] and reshape for the baseline.

We run a multi-step decode through BOTH kernels and assert:
  * per-step outputs ``y`` match, AND
  * the ground-truth full state matches the ReplaySSM checkpoint *after a flush*
    (folding the ring buffer into S0). At a non-flush step the ReplaySSM
    checkpoint legitimately lags (the update lives in the ring), so we only
    compare state at flush boundaries / after a forced flush.

L sweep:
  * L=1 (flush every step): the ring is always empty and ``write_pos == L-1``
    every step, so the reconstruction term is zero, the total decay is 1, and
    the kernel reduces to the packed decode. For GDN the only fp difference is a
    scalar ``alpha*(sum x)`` vs ``sum(alpha*x)`` reorder, so we assert ~bit-exact
    (atol 2e-6). For KDA the analogous reorder is per-K (``alpha[k]`` folded into
    q/k vs into S0), bounded by ~K*eps, so KDA uses the same (tighter-than-L>1)
    tensor-core tolerances rather than 2e-6.
  * L in {4,8,16}: algebraically equivalent but floating-point reordered (cumsum
    of gates, replay-decay scaling, the d@k reconstruction dot on tensor cores
    vs. the materialized recurrence). Tight fp tolerance, see ``_tols``.

Runnable as ``pytest`` and as ``__main__``.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.test.test_utils import CustomTestCase

# Mirror sibling GDN unittests: register for CUDA/AMD CI. This is a kernel-math
# unit test; it lives with the other linear-attention kernel correctness tests.
# The registry calls MUST be module-level (the CI collector / check-registered-
# tests hook parses them statically via AST and only scans top-level statements
# -- a try/except wrapper hides them and fails the hook).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=20, suite="stage-b-test-1-gpu-large-amd")


def _build_inputs(B, H, HV, K, V, dtype, device, seed=0, is_kda=False):
    """Random packed-decode inputs for one step.

    Returns a packed ``mixed_qkv`` [B, 2*H*K + HV*V] plus the per-row gate
    inputs. ``b`` (beta) is [B, HV] for both gate types. ``a`` is [B, HV] for
    the GDN scalar gate and [B, HV, K] for the KDA per-K gate.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    qk_dim = 2 * H * K
    v_dim = HV * V
    mixed_qkv = torch.randn(B, qk_dim + v_dim, generator=g, device=device, dtype=dtype)
    # Keep gate input `a` modest so softplus / decay stay in a stable range.
    if is_kda:
        a = (
            torch.randn(B, HV, K, generator=g, device=device, dtype=dtype) * 0.5
        ).contiguous()
    else:
        a = torch.randn(B, HV, generator=g, device=device, dtype=dtype) * 0.5
    b = torch.randn(B, HV, generator=g, device=device, dtype=dtype)
    return mixed_qkv, a, b


def _tols(dtype):
    # L>1 reconstructs the state via a tensor-core tl.dot (TF32 for fp32 inputs,
    # bf16 tensor cores for bf16) -- the performance-critical path that keeps the
    # L-deep reconstruction hidden under the reduced memory traffic. TF32 carries
    # ~4e-4 error, bf16 ~1e-3, both benign end-to-end (ReplaySSM GSM8K parity);
    # vLLM's own ReplaySSM test uses fp32 atol 1e-4. GDN L=1 has an empty buffer
    # (dot == 0) and is asserted bit-exact separately.
    if dtype == torch.float32:
        return dict(atol=1e-4, rtol=1e-3)
    return dict(atol=1e-3, rtol=1e-2)  # bf16


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestLinearReplaySSMDecode(CustomTestCase):
    # Small config: HV=8 or 16 heads, K=V=128, batch B=4.
    CONFIGS = (
        dict(B=4, H=4, HV=8, K=128, V=128),
        dict(B=4, H=8, HV=16, K=128, V=128),
    )
    NUM_STEPS = 40  # > 16 -> multiple flush cycles for L in {4,8,16}
    L_SWEEP = (1, 4, 8, 16)

    def _run_one(self, cfg, L, dtype, force_flush_steps=(), is_kda=False):
        from sglang.kernels.ops.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule_packed_decode,
            fused_recurrent_kda_packed_decode,
        )
        from sglang.kernels.ops.attention.fla.fused_recurrent_linear_replayssm import (
            fused_recurrent_linear_replayssm_decode,
        )

        device = "cuda"
        B, H, HV, K, V = (cfg[x] for x in ("B", "H", "HV", "K", "V"))
        scale = K**-0.5

        # Shared static params across steps. A_log is per-head [HV] for both
        # gate types; dt_bias is per-head [HV] (GDN) or per-K [HV, K] (KDA).
        A_log = (torch.randn(HV, device=device, dtype=torch.float32) * 0.3).contiguous()
        if is_kda:
            dt_bias = (
                torch.randn(HV, K, device=device, dtype=torch.float32) * 0.1
            ).contiguous()
        else:
            dt_bias = (
                torch.randn(HV, device=device, dtype=torch.float32) * 0.1
            ).contiguous()

        # Two independent state pools (same init), one per kernel. One slot/req.
        num_slots = B
        # Seed the state init so the marginal bf16 flush-state element is
        # reproducible run-to-run (otherwise the pass/fail at the tolerance
        # boundary flickers with the global RNG).
        sg = torch.Generator(device=device).manual_seed(2024)
        ref_state = torch.randn(
            num_slots, HV, V, K, generator=sg, device=device, dtype=torch.float32
        )
        rep_state = ref_state.clone()
        cache_indices = torch.arange(B, device=device, dtype=torch.int32)

        # ReplaySSM ring tensors (caller-owned; this increment's caller == test).
        # g_cache is per-step scalar [HV, L] for GDN, per-K [HV, L, K] for KDA.
        d_cache = torch.zeros(num_slots, HV, L, V, device=device, dtype=dtype)
        k_cache = torch.zeros(num_slots, H, L, K, device=device, dtype=dtype)
        if is_kda:
            g_cache = torch.zeros(
                num_slots, HV, L, K, device=device, dtype=torch.float32
            )
        else:
            g_cache = torch.zeros(num_slots, HV, L, device=device, dtype=torch.float32)
        write_pos = torch.zeros(B, device=device, dtype=torch.int32)

        tols = _tols(dtype)
        flush_step_seen = False

        for step in range(self.NUM_STEPS):
            mixed_qkv, a, b = _build_inputs(
                B, H, HV, K, V, dtype, device, seed=1000 + step, is_kda=is_kda
            )

            # ---- ground truth: packed decode, full-state write every step ----
            ref_out = mixed_qkv.new_empty(B, 1, HV, V)
            if is_kda:
                # KDA baseline takes the per-K gate flattened: a=[B, HV*K],
                # dt_bias=[HV*K] (same memory as our [B, HV, K] / [HV, K]).
                fused_recurrent_kda_packed_decode(
                    mixed_qkv=mixed_qkv,
                    a=a.reshape(B, HV * K).contiguous(),
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias.reshape(HV * K).contiguous(),
                    scale=scale,
                    initial_state=ref_state,
                    out=ref_out,
                    ssm_state_indices=cache_indices,
                    use_qk_l2norm_in_kernel=True,
                )
            else:
                fused_recurrent_gated_delta_rule_packed_decode(
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    scale=scale,
                    initial_state=ref_state,
                    out=ref_out,
                    ssm_state_indices=cache_indices,
                    use_qk_l2norm_in_kernel=True,
                )

            # ---- ReplaySSM buffered decode for this L ----
            rep_out = mixed_qkv.new_empty(B, 1, HV, V)
            # slice 2: force a flush at a radix track boundary even mid-buffer.
            force_now = step in force_flush_steps
            ff_tensor = (
                torch.ones(B, device=device, dtype=torch.int32) if force_now else None
            )
            is_flush = bool((write_pos[0].item()) == L - 1) or force_now
            flush_step_seen = flush_step_seen or is_flush
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=rep_state,
                d_cache=d_cache,
                k_cache=k_cache,
                g_cache=g_cache,
                out=rep_out,
                ssm_state_indices=cache_indices,
                write_pos=write_pos,
                force_flush=ff_tensor,
                use_qk_l2norm_in_kernel=True,
                is_kda=is_kda,
                # nk=1 at L=1 keeps the K-reduction in a single tile (no
                # K-tiling), matching the reference's single-pass reduction;
                # nk=2 for L>1 exercises the K-tiled reconstruction path.
                nk=1 if L == 1 else 2,
            )

            # Output must match every step.
            if dtype == torch.float32 and L == 1 and not is_kda:
                # GDN L=1: essentially bit-exact -- only an alpha*(sum) vs
                # sum(alpha*) scalar-multiply reordering separates this from the
                # reference. (KDA L=1 has the analogous per-K reorder, bounded by
                # ~K*eps, so it uses the regular tensor-core tolerance below.)
                torch.testing.assert_close(
                    rep_out,
                    ref_out,
                    atol=2e-6,
                    rtol=1e-5,
                    msg=f"GDN L=1 step={step} out",
                )
            else:
                torch.testing.assert_close(
                    rep_out,
                    ref_out,
                    msg=f"is_kda={is_kda} L={L} step={step} out",
                    **tols,
                )

            # On a flush step the ReplaySSM checkpoint is brought fully
            # up-to-date and the ring logically clears -> compare states.
            if is_flush:
                if dtype == torch.float32 and L == 1 and not is_kda:
                    torch.testing.assert_close(
                        rep_state,
                        ref_state,
                        atol=2e-6,
                        rtol=1e-5,
                        msg=f"GDN L=1 step={step} state",
                    )
                else:
                    # The flush state is reconstructed via the tensor-core dot,
                    # so it carries tensor-core precision: ~tf32 (~4e-4, measured
                    # max_abs ~7e-4) for fp32, ~bf16 (measured max_abs ~1.9e-3)
                    # for bf16 -- looser than the per-step OUTPUT, which passes at
                    # the tighter output tol because the tf32/bf16 error partly
                    # cancels in the q-reduction. The per-step decay (alpha<1)
                    # attenuates old reconstruction error so it does not
                    # accumulate across flushes over a long decode; e2e accuracy
                    # is unaffected (ReplaySSM GSM8K parity).
                    state_tols = (
                        dict(atol=1.5e-3, rtol=1e-3)
                        if dtype == torch.float32
                        else dict(atol=3e-3, rtol=1e-2)
                    )
                    torch.testing.assert_close(
                        rep_state,
                        ref_state,
                        msg=f"is_kda={is_kda} L={L} step={step} state(flush)",
                        **state_tols,
                    )

            # Advance the ring cursor (caller's responsibility in this phase):
            # wrap to 0 after a flush (natural L-1 OR a forced track-boundary
            # flush), otherwise increment.
            if force_now:
                write_pos = torch.zeros_like(write_pos)
            else:
                write_pos = torch.where(
                    write_pos == L - 1,
                    torch.zeros_like(write_pos),
                    write_pos + 1,
                )

        # Explicit wrap/flush boundary must have been exercised for L>1; for
        # L=1 every step is a flush.
        self.assertTrue(flush_step_seen, f"flush boundary never hit for L={L}")

    # ---- GDN (scalar gate) ----
    def test_replayssm_matches_gdn_packed_decode_fp32(self):
        for cfg in self.CONFIGS:
            for L in self.L_SWEEP:
                with self.subTest(cfg=cfg, L=L, dtype="fp32"):
                    self._run_one(cfg, L, torch.float32)

    def test_replayssm_matches_gdn_packed_decode_bf16(self):
        for cfg in self.CONFIGS:
            for L in self.L_SWEEP:
                with self.subTest(cfg=cfg, L=L, dtype="bf16"):
                    self._run_one(cfg, L, torch.bfloat16)

    # ---- KDA (per-K gate) ----
    def test_replayssm_matches_kda_packed_decode_fp32(self):
        for cfg in self.CONFIGS:
            for L in self.L_SWEEP:
                with self.subTest(cfg=cfg, L=L, dtype="fp32"):
                    self._run_one(cfg, L, torch.float32, is_kda=True)

    def test_replayssm_matches_kda_packed_decode_bf16(self):
        for cfg in self.CONFIGS:
            for L in self.L_SWEEP:
                with self.subTest(cfg=cfg, L=L, dtype="bf16"):
                    self._run_one(cfg, L, torch.bfloat16, is_kda=True)

    # ---- forced (radix track-boundary) flush, both gate types ----
    def test_force_flush_matches_reference(self):
        """A radix track-boundary forces a flush mid-buffer (write_pos != L-1).
        The kernel must fold the partial ring + current token into the
        checkpoint so an external snapshot reads an up-to-date state; output
        every step and the forced-flush checkpoint must still match the running
        recurrence -- for both the GDN scalar gate and the KDA per-K gate."""
        cfg = dict(B=4, H=8, HV=16, K=128, V=128)
        for is_kda in (False, True):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(is_kda=is_kda, dtype=str(dtype)):
                    self._run_one(
                        cfg,
                        L=8,
                        dtype=dtype,
                        force_flush_steps=(3, 5, 11, 20),
                        is_kda=is_kda,
                    )

    def test_flush_boundary_state_exact_l1(self):
        """At L=1 (GDN) every step is a flush; the kernel is algebraically the
        packed decode. Each step reproduces the reference output AND the full
        state to atol 2e-6 / rtol 1e-5 (essentially bit-exact) in fp32. This also
        exercises the ``write_pos == L-1`` flush boundary on every step."""
        self._run_one(dict(B=4, H=4, HV=8, K=128, V=128), L=1, dtype=torch.float32)

    def test_separate_factor_pages_match_fixed_ring_bitwise(self):
        """Changing only the physical factor page must not change arithmetic."""
        from sglang.kernels.ops.attention.fla.fused_recurrent_linear_replayssm import (
            fused_recurrent_linear_replayssm_decode,
        )

        B, H, HV, K, V, L = 4, 4, 8, 128, 128, 16
        device = "cuda"
        dtype = torch.float32
        scale = K**-0.5

        state_gen = torch.Generator(device=device).manual_seed(2025)
        fixed_state = torch.randn(
            B, HV, V, K, generator=state_gen, device=device, dtype=torch.float32
        )
        paged_state = fixed_state.clone()
        state_indices = torch.arange(B, device=device, dtype=torch.int32)
        # Page 0 is the padding sentinel. Reverse real page IDs so state and factor
        # addresses differ for every row, matching the independent LIFO allocator.
        factor_page_indices = torch.arange(B, 0, -1, device=device, dtype=torch.int32)

        fixed_d = torch.zeros(B, HV, L, V, device=device, dtype=dtype)
        fixed_k = torch.zeros(B, H, L, K, device=device, dtype=dtype)
        fixed_g = torch.zeros(B, HV, L, device=device, dtype=torch.float32)
        paged_d = torch.zeros(B + 1, HV, L, V, device=device, dtype=dtype)
        paged_k = torch.zeros(B + 1, H, L, K, device=device, dtype=dtype)
        paged_g = torch.zeros(B + 1, HV, L, device=device, dtype=torch.float32)
        write_pos = torch.zeros(B, device=device, dtype=torch.int32)

        A_log = (
            torch.randn(HV, generator=state_gen, device=device, dtype=torch.float32)
            * 0.3
        ).contiguous()
        dt_bias = (
            torch.randn(HV, generator=state_gen, device=device, dtype=torch.float32)
            * 0.1
        ).contiguous()

        for step in range(2 * L + 1):
            mixed_qkv, a, b = _build_inputs(
                B, H, HV, K, V, dtype, device, seed=3000 + step
            )
            fixed_out = mixed_qkv.new_empty(B, 1, HV, V)
            paged_out = mixed_qkv.new_empty(B, 1, HV, V)

            common = dict(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                write_pos=write_pos,
                use_qk_l2norm_in_kernel=True,
            )
            fused_recurrent_linear_replayssm_decode(
                **common,
                initial_state=fixed_state,
                d_cache=fixed_d,
                k_cache=fixed_k,
                g_cache=fixed_g,
                out=fixed_out,
                ssm_state_indices=state_indices,
            )
            fused_recurrent_linear_replayssm_decode(
                **common,
                initial_state=paged_state,
                d_cache=paged_d,
                k_cache=paged_k,
                g_cache=paged_g,
                out=paged_out,
                ssm_state_indices=state_indices,
                factor_page_indices=factor_page_indices,
            )

            self.assertTrue(torch.equal(paged_out, fixed_out), f"step={step} output")
            self.assertTrue(torch.equal(paged_state, fixed_state), f"step={step} state")
            self.assertTrue(
                torch.equal(paged_d[factor_page_indices.long()], fixed_d),
                f"step={step} d cache",
            )
            self.assertTrue(
                torch.equal(paged_k[factor_page_indices.long()], fixed_k),
                f"step={step} k cache",
            )
            self.assertTrue(
                torch.equal(paged_g[factor_page_indices.long()], fixed_g),
                f"step={step} g cache",
            )

            write_pos = torch.where(
                write_pos == L - 1,
                torch.zeros_like(write_pos),
                write_pos + 1,
            )

    def test_logical_siblings_share_checkpoint_with_private_factor_debt(self):
        """Logical siblings must not mutate their shared temporal checkpoint."""
        from sglang.kernels.ops.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule_packed_decode,
        )
        from sglang.kernels.ops.attention.fla.fused_recurrent_linear_replayssm import (
            fused_recurrent_linear_replayssm_decode,
        )
        from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
            recover_replayssm_factor_suffix_all_layers,
        )

        B, H, HV, K, V, L = 2, 2, 4, 32, 32, 16
        device, dtype = "cuda", torch.float32
        reference_indices = torch.arange(B, device=device, dtype=torch.int32)
        shared_indices = torch.ones(B, device=device, dtype=torch.int32)
        private_pages = torch.tensor([1, 2], device=device, dtype=torch.int32)
        generator = torch.Generator(device=device).manual_seed(1201)
        checkpoint = torch.randn(
            HV, V, K, generator=generator, device=device, dtype=dtype
        )
        reference_state = checkpoint.unsqueeze(0).repeat(B, 1, 1, 1)
        shared_state = torch.zeros(2, HV, V, K, device=device, dtype=dtype)
        shared_state[1].copy_(checkpoint)
        d_cache = torch.zeros(3, HV, L, V, device=device, dtype=dtype)
        k_cache = torch.zeros(3, H, L, K, device=device, dtype=dtype)
        g_cache = torch.zeros(3, HV, L, device=device, dtype=torch.float32)
        A_log = (torch.randn(HV, generator=generator, device=device) * 0.2).contiguous()
        dt_bias = (
            torch.randn(HV, generator=generator, device=device) * 0.1
        ).contiguous()

        for pending_len in (4, 8):
            reference_state.copy_(checkpoint.unsqueeze(0).expand_as(reference_state))
            shared_state[1].copy_(checkpoint)
            d_cache.zero_()
            k_cache.zero_()
            g_cache.zero_()

            for step in range(pending_len + 1):
                mixed, a, b = _build_inputs(
                    B, H, HV, K, V, dtype, device, seed=1210 + pending_len * 10 + step
                )
                reference_out = mixed.new_empty(B, 1, HV, V)
                fused_recurrent_gated_delta_rule_packed_decode(
                    mixed_qkv=mixed,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    scale=K**-0.5,
                    initial_state=reference_state,
                    out=reference_out,
                    ssm_state_indices=reference_indices,
                    use_qk_l2norm_in_kernel=True,
                )
                logical_out = mixed.new_empty(B, 1, HV, V)
                fused_recurrent_linear_replayssm_decode(
                    mixed_qkv=mixed,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    scale=K**-0.5,
                    initial_state=shared_state,
                    d_cache=d_cache,
                    k_cache=k_cache,
                    g_cache=g_cache,
                    out=logical_out,
                    ssm_state_indices=shared_indices,
                    write_pos=torch.full((B,), step, device=device, dtype=torch.int32),
                    factor_page_indices=private_pages,
                    use_qk_l2norm_in_kernel=True,
                )
                torch.testing.assert_close(
                    logical_out,
                    reference_out,
                    atol=2e-3,
                    rtol=2e-3,
                    msg=f"pending_len={pending_len} step={step}",
                )
                self.assertTrue(torch.equal(shared_state[1], checkpoint))

            materialized = torch.zeros(1, B + 1, HV, V, K, device=device, dtype=dtype)
            materialized[:, 1:].copy_(checkpoint)
            recover_replayssm_factor_suffix_all_layers(
                checkpoint_state=materialized,
                d_cache=d_cache.unsqueeze(0),
                k_cache=k_cache.unsqueeze(0),
                g_cache=g_cache.unsqueeze(0),
                state_indices=torch.tensor([1, 2], device=device, dtype=torch.int32),
                factor_page_indices=private_pages,
                factor_lengths=torch.full(
                    (B,), pending_len + 1, device=device, dtype=torch.int32
                ),
            )
            torch.testing.assert_close(
                materialized[0, 1:], reference_state, atol=3e-3, rtol=3e-3
            )

    def test_factor_short_extend_reads_frozen_page_and_writes_private_tail(self):
        for state_dtype in (torch.float32, torch.bfloat16):
            for suffix_len in (1, 2, 3, 4):
                with self.subTest(state_dtype=state_dtype, suffix_len=suffix_len):
                    self._assert_factor_short_extend_suffix(suffix_len, state_dtype)

    def _assert_factor_short_extend_suffix(self, suffix_len, state_dtype):
        from sglang.kernels.ops.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule_packed_decode,
        )
        from sglang.kernels.ops.attention.fla.fused_recurrent_linear_replayssm import (
            fused_recurrent_gdn_replayssm_short_extend,
            fused_recurrent_linear_replayssm_decode,
        )
        from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
            recover_replayssm_factor_suffix_all_layers,
        )

        B, H, HV, K, V, L = 2, 2, 4, 32, 32, 4
        device, dtype = "cuda", torch.float32
        state_indices = torch.tensor([1, 2], device=device, dtype=torch.int32)
        frozen_pages = torch.tensor([4, 3], device=device, dtype=torch.int32)
        private_pages = torch.tensor([2, 1], device=device, dtype=torch.int32)
        generator = torch.Generator(device=device).manual_seed(901)
        initial = torch.zeros(3, HV, V, K, device=device, dtype=state_dtype)
        initial[1:].normal_(generator=generator)
        ref_state = initial.clone()
        continuation_state = initial.clone()
        d_cache = torch.zeros(5, HV, L, V, device=device, dtype=dtype)
        k_cache = torch.zeros(5, H, L, K, device=device, dtype=dtype)
        g_cache = torch.zeros(5, HV, L, device=device, dtype=torch.float32)
        A_log = (torch.randn(HV, generator=generator, device=device) * 0.2).contiguous()
        dt_bias = (
            torch.randn(HV, generator=generator, device=device) * 0.1
        ).contiguous()

        # Produce an immutable L-1 factor suffix while the checkpoint stays at
        # its original value, and advance the materialized reference in parallel.
        for step in range(L - 1):
            mixed, a, b = _build_inputs(B, H, HV, K, V, dtype, device, seed=910 + step)
            ref_out = mixed.new_empty(B, 1, HV, V)
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=K**-0.5,
                initial_state=ref_state,
                out=ref_out,
                ssm_state_indices=state_indices,
                use_qk_l2norm_in_kernel=True,
            )
            replay_out = mixed.new_empty(B, 1, HV, V)
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=K**-0.5,
                initial_state=continuation_state,
                d_cache=d_cache,
                k_cache=k_cache,
                g_cache=g_cache,
                out=replay_out,
                ssm_state_indices=state_indices,
                write_pos=torch.full((B,), step, device=device, dtype=torch.int32),
                factor_page_indices=frozen_pages,
                use_qk_l2norm_in_kernel=True,
            )

        frozen_d = d_cache[frozen_pages.long()].clone()
        frozen_k = k_cache[frozen_pages.long()].clone()
        frozen_g = g_cache[frozen_pages.long()].clone()

        suffix_inputs = [
            _build_inputs(B, H, HV, K, V, dtype, device, seed=920 + step)
            for step in range(suffix_len)
        ]
        expected_steps = []
        for mixed, a, b in suffix_inputs:
            out = mixed.new_empty(B, 1, HV, V)
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=K**-0.5,
                initial_state=ref_state,
                out=out,
                ssm_state_indices=state_indices,
                use_qk_l2norm_in_kernel=True,
            )
            expected_steps.append(out[:, 0])

        mixed = torch.stack([item[0] for item in suffix_inputs], dim=1).reshape(
            B * suffix_len, -1
        )
        a = torch.stack([item[1] for item in suffix_inputs], dim=1).reshape(
            B * suffix_len, HV
        )
        b = torch.stack([item[2] for item in suffix_inputs], dim=1).reshape(
            B * suffix_len, HV
        )
        token_indices = (
            torch.arange(B * suffix_len, device=device, dtype=torch.int64)
            .reshape(B, suffix_len)
            .T.contiguous()
        )
        write_pos = torch.tensor(
            [[L - 1] * B] + [[step] * B for step in range(max(0, suffix_len - 1))],
            device=device,
            dtype=torch.int32,
        )
        sequential_state = continuation_state.clone()
        sequential_d = d_cache.clone()
        sequential_k = k_cache.clone()
        sequential_g = g_cache.clone()
        sequential_out = mixed.new_empty(1, B * suffix_len, HV, V)
        for step in range(suffix_len):
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=K**-0.5,
                initial_state=sequential_state,
                d_cache=sequential_d,
                k_cache=sequential_k,
                g_cache=sequential_g,
                out=sequential_out,
                ssm_state_indices=state_indices,
                write_pos=write_pos[step],
                factor_page_indices=(frozen_pages if step == 0 else private_pages),
                token_indices=token_indices[step],
                use_qk_l2norm_in_kernel=True,
            )
        actual = fused_recurrent_gdn_replayssm_short_extend(
            mixed_qkv=mixed,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=K**-0.5,
            initial_state=continuation_state,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            ssm_state_indices=state_indices,
            frozen_factor_page_indices=frozen_pages,
            private_factor_page_indices=private_pages,
            token_indices=token_indices,
            write_pos=write_pos,
        )
        self.assertTrue(torch.equal(actual, sequential_out))
        self.assertTrue(torch.equal(continuation_state, sequential_state))
        self.assertTrue(torch.equal(d_cache, sequential_d))
        self.assertTrue(torch.equal(k_cache, sequential_k))
        self.assertTrue(torch.equal(g_cache, sequential_g))
        expected = torch.stack(expected_steps, dim=1).reshape(1, B * suffix_len, HV, V)
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
        self.assertTrue(torch.equal(d_cache[frozen_pages.long()], frozen_d))
        self.assertTrue(torch.equal(k_cache[frozen_pages.long()], frozen_k))
        self.assertTrue(torch.equal(g_cache[frozen_pages.long()], frozen_g))

        # Step zero is materialized into the checkpoint. Any remaining suffix
        # tokens live on the private page and must recover the reference state.
        pending_factors = suffix_len - 1
        if pending_factors:
            recover_replayssm_factor_suffix_all_layers(
                checkpoint_state=continuation_state.unsqueeze(0),
                d_cache=d_cache.unsqueeze(0),
                k_cache=k_cache.unsqueeze(0),
                g_cache=g_cache.unsqueeze(0),
                state_indices=state_indices,
                factor_page_indices=private_pages,
                factor_lengths=torch.full(
                    (B,), pending_factors, device=device, dtype=torch.int32
                ),
            )
        state_atol = 4e-3 if state_dtype == torch.bfloat16 else 2e-3
        state_rtol = 2e-2 if state_dtype == torch.bfloat16 else 2e-3
        torch.testing.assert_close(
            continuation_state[state_indices.long()],
            ref_state[state_indices.long()],
            atol=state_atol,
            rtol=state_rtol,
        )

    def test_mixed_logical_physical_pool_selection_matches_split_dispatch(self):
        from sglang.kernels.ops.attention.fla.fused_recurrent_linear_replayssm import (
            fused_recurrent_linear_replayssm_decode,
        )

        B, H, HV, K, V, L = 4, 4, 8, 128, 128, 8
        device = "cuda"
        gen = torch.Generator(device=device).manual_seed(2048)
        mixed, a, b = _build_inputs(B, H, HV, K, V, torch.float32, device, seed=17)
        A_log = torch.randn(HV, generator=gen, device=device) * 0.2
        dt_bias = torch.randn(HV, generator=gen, device=device) * 0.1
        physical_state = torch.randn(
            6, HV, V, K, generator=gen, device=device, dtype=torch.float32
        )
        logical_state = torch.randn(
            7, HV, V, K, generator=gen, device=device, dtype=torch.float32
        )
        physical_state_ref = physical_state.clone()
        logical_state_ref = logical_state.clone()
        physical_indices = torch.tensor([1, -1, 3, -1], device=device, dtype=torch.int32)
        logical_indices = torch.tensor([0, 2, 0, 4], device=device, dtype=torch.int32)
        logical_mask = torch.tensor([False, True, False, True], device=device)
        factor_pages = torch.tensor([1, 2, 3, 4], device=device, dtype=torch.int32)
        write_pos = torch.tensor([L - 1, 2, 3, 4], device=device, dtype=torch.int32)
        d_cache = torch.randn(
            6, HV, L, V, generator=gen, device=device, dtype=torch.float32
        )
        k_cache = torch.randn(
            6, H, L, K, generator=gen, device=device, dtype=torch.float32
        )
        g_cache = -torch.rand(
            6, HV, L, generator=gen, device=device, dtype=torch.float32
        )
        d_cache_ref, k_cache_ref, g_cache_ref = (
            d_cache.clone(),
            k_cache.clone(),
            g_cache.clone(),
        )
        unified_out = mixed.new_empty(B, 1, HV, V)

        fused_recurrent_linear_replayssm_decode(
            mixed_qkv=mixed,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=K**-0.5,
            initial_state=physical_state,
            logical_initial_state=logical_state,
            logical_state_indices=logical_indices,
            logical_mask=logical_mask,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            out=unified_out,
            ssm_state_indices=physical_indices,
            factor_page_indices=factor_pages,
            write_pos=write_pos,
            use_qk_l2norm_in_kernel=True,
        )

        split_out = mixed.new_empty(B, 1, HV, V)
        for rows, state, indices in (
            ([0, 2], physical_state_ref, torch.tensor([1, 3], device=device, dtype=torch.int32)),
            ([1, 3], logical_state_ref, torch.tensor([2, 4], device=device, dtype=torch.int32)),
        ):
            row_indices = torch.tensor(rows, device=device, dtype=torch.long)
            subset_out = mixed.new_empty(len(rows), 1, HV, V)
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed[row_indices].contiguous(),
                a=a[row_indices].contiguous(),
                b=b[row_indices].contiguous(),
                A_log=A_log,
                dt_bias=dt_bias,
                scale=K**-0.5,
                initial_state=state,
                d_cache=d_cache_ref,
                k_cache=k_cache_ref,
                g_cache=g_cache_ref,
                out=subset_out,
                ssm_state_indices=indices,
                factor_page_indices=factor_pages[row_indices].contiguous(),
                write_pos=write_pos[row_indices].contiguous(),
                use_qk_l2norm_in_kernel=True,
            )
            split_out[row_indices] = subset_out

        self.assertTrue(torch.equal(unified_out, split_out))
        self.assertTrue(torch.equal(physical_state, physical_state_ref))
        self.assertTrue(torch.equal(logical_state, logical_state_ref))
        self.assertTrue(torch.equal(d_cache, d_cache_ref))
        self.assertTrue(torch.equal(k_cache, k_cache_ref))
        self.assertTrue(torch.equal(g_cache, g_cache_ref))

    def test_graph_replay_switches_from_physical_to_logical_pool(self):
        from sglang.kernels.ops.attention.fla.fused_recurrent_linear_replayssm import (
            fused_recurrent_linear_replayssm_decode,
        )

        B, H, HV, K, V, L = 4, 4, 8, 128, 128, 16
        device = "cuda"
        gen = torch.Generator(device=device).manual_seed(4096)
        mixed, a, b = _build_inputs(B, H, HV, K, V, torch.float32, device, seed=29)
        A_log = torch.randn(HV, generator=gen, device=device) * 0.2
        dt_bias = torch.randn(HV, generator=gen, device=device) * 0.1
        physical_seed = torch.randn(
            6, HV, V, K, generator=gen, device=device, dtype=torch.float32
        )
        logical_seed = torch.randn(
            7, HV, V, K, generator=gen, device=device, dtype=torch.float32
        )
        d_seed = torch.randn(
            6, HV, L, V, generator=gen, device=device, dtype=torch.float32
        )
        k_seed = torch.randn(
            6, H, L, K, generator=gen, device=device, dtype=torch.float32
        )
        g_seed = -torch.rand(
            6, HV, L, generator=gen, device=device, dtype=torch.float32
        )
        physical_state = physical_seed.clone()
        logical_state = logical_seed.clone()
        d_cache, k_cache, g_cache = d_seed.clone(), k_seed.clone(), g_seed.clone()
        physical_indices = torch.tensor([1, 2, 3, 4], device=device, dtype=torch.int32)
        logical_indices = torch.tensor([0, 2, 0, 4], device=device, dtype=torch.int32)
        logical_mask = torch.zeros(B, dtype=torch.bool, device=device)
        factor_pages = torch.tensor([1, 2, 3, 4], device=device, dtype=torch.int32)
        write_pos = torch.tensor([3, 6, 2, 7], device=device, dtype=torch.int32)
        graph_out = mixed.new_empty(B, 1, HV, V)

        # Compile before capture; the graph itself sees the all-physical mask
        # used by SGLang's synthetic capture batch.
        warmup_out = torch.empty_like(graph_out)
        fused_recurrent_linear_replayssm_decode(
            mixed_qkv=mixed,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=K**-0.5,
            initial_state=physical_state.clone(),
            logical_initial_state=logical_state.clone(),
            logical_state_indices=logical_indices,
            logical_mask=logical_mask,
            d_cache=d_cache.clone(),
            k_cache=k_cache.clone(),
            g_cache=g_cache.clone(),
            out=warmup_out,
            ssm_state_indices=physical_indices,
            factor_page_indices=factor_pages,
            write_pos=write_pos,
            use_qk_l2norm_in_kernel=True,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=K**-0.5,
                initial_state=physical_state,
                logical_initial_state=logical_state,
                logical_state_indices=logical_indices,
                logical_mask=logical_mask,
                d_cache=d_cache,
                k_cache=k_cache,
                g_cache=g_cache,
                out=graph_out,
                ssm_state_indices=physical_indices,
                factor_page_indices=factor_pages,
                write_pos=write_pos,
                use_qk_l2norm_in_kernel=True,
            )

        physical_state.copy_(physical_seed)
        logical_state.copy_(logical_seed)
        d_cache.copy_(d_seed)
        k_cache.copy_(k_seed)
        g_cache.copy_(g_seed)
        physical_indices.copy_(
            torch.tensor([1, -1, 3, -1], device=device, dtype=torch.int32)
        )
        logical_mask.copy_(torch.tensor([False, True, False, True], device=device))
        ref_physical = physical_seed.clone()
        ref_logical = logical_seed.clone()
        ref_d, ref_k, ref_g = d_seed.clone(), k_seed.clone(), g_seed.clone()
        ref_out = torch.empty_like(graph_out)
        fused_recurrent_linear_replayssm_decode(
            mixed_qkv=mixed,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=K**-0.5,
            initial_state=ref_physical,
            logical_initial_state=ref_logical,
            logical_state_indices=logical_indices,
            logical_mask=logical_mask,
            d_cache=ref_d,
            k_cache=ref_k,
            g_cache=ref_g,
            out=ref_out,
            ssm_state_indices=physical_indices,
            factor_page_indices=factor_pages,
            write_pos=write_pos,
            use_qk_l2norm_in_kernel=True,
        )
        graph.replay()
        torch.cuda.synchronize()

        self.assertTrue(torch.equal(graph_out, ref_out))
        self.assertTrue(torch.equal(physical_state, ref_physical))
        self.assertTrue(torch.equal(logical_state, ref_logical))
        self.assertTrue(torch.equal(d_cache, ref_d))
        self.assertTrue(torch.equal(k_cache, ref_k))
        self.assertTrue(torch.equal(g_cache, ref_g))

    def test_graph_replay_composes_logical_metadata_conv_and_gdn(self):
        from sglang.kernels.ops.attention.fla.fused_recurrent_linear_replayssm import (
            fused_recurrent_linear_replayssm_decode,
        )
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
        from sglang.kernels.ops.mamba.mamba_state_indices_triton import (
            fused_replayssm_replay_metadata,
        )
        from sglang.srt.layers.attention.linear.gdn_backend import (
            _capture_replayssm_conv_decode,
        )

        B, H, HV, K, V, L = 8, 4, 8, 128, 128, 16
        dim = 2 * H * K + HV * V
        device = "cuda"
        dtype = torch.bfloat16
        gen = torch.Generator(device=device).manual_seed(8192)

        raw_mixed = torch.randn(B, dim, generator=gen, device=device, dtype=dtype)
        a = torch.randn(B, HV, generator=gen, device=device, dtype=dtype) * 0.5
        b = torch.randn(B, HV, generator=gen, device=device, dtype=dtype)
        A_log = torch.randn(HV, generator=gen, device=device) * 0.2
        dt_bias = torch.randn(HV, generator=gen, device=device) * 0.1
        conv_weight = torch.randn(dim, 4, generator=gen, device=device, dtype=dtype)
        conv_bias = torch.randn(dim, generator=gen, device=device, dtype=dtype)

        physical_state_seed = torch.randn(
            48, HV, V, K, generator=gen, device=device, dtype=dtype
        )
        logical_state_seed = torch.randn(
            8, HV, V, K, generator=gen, device=device, dtype=dtype
        )
        physical_conv_seed = torch.randn(
            48, dim, 3, generator=gen, device=device, dtype=dtype
        )
        logical_conv_seed = torch.randn(
            100, dim, 3, generator=gen, device=device, dtype=dtype
        )
        d_seed = torch.randn(
            128, HV, L, V, generator=gen, device=device, dtype=dtype
        )
        k_seed = torch.randn(
            128, H, L, K, generator=gen, device=device, dtype=dtype
        )
        g_seed = -torch.rand(
            128, HV, L, generator=gen, device=device, dtype=torch.float32
        )
        conv_inputs_seed = torch.randn(
            128, dim, L, generator=gen, device=device, dtype=dtype
        )
        base_conv_seed = torch.randn(
            128, dim, 3, generator=gen, device=device, dtype=dtype
        )

        mapping = torch.arange(160, dtype=torch.int32, device=device) + 20
        factor_mapping = torch.zeros(160, dtype=torch.int32, device=device)
        factor_mapping[torch.tensor([4, 2, 7, 5, 8], device=device)] = torch.tensor(
            [124, 123, 122, 121, 120], dtype=torch.int32, device=device
        )
        checkpoint_table = torch.zeros(128, dtype=torch.int32, device=device)
        conv_table = torch.zeros(128, dtype=torch.int32, device=device)
        cursor_factor_table = torch.zeros(128, dtype=torch.int32, device=device)
        checkpoint_table[95] = checkpoint_table[96] = 4
        conv_table[95], conv_table[96] = 95, 96
        cursor_factor_table[95], cursor_factor_table[96] = 121, 124

        def make_runtime():
            return SimpleNamespace(
                req_pool=torch.arange(1, B + 1, dtype=torch.int64, device=device),
                seq_lens=torch.arange(1, B + 1, dtype=torch.int32, device=device),
                cursor_slots=torch.zeros(B, dtype=torch.int32, device=device),
                pending_table=torch.zeros(128, dtype=torch.int32, device=device),
                write_pos_table=torch.zeros(64, dtype=torch.int32, device=device),
                state_indices=torch.full(
                    (B,), -99, dtype=torch.int32, device=device
                ),
                write_pos=torch.full((B,), -99, dtype=torch.int32, device=device),
                force_flush=torch.full(
                    (B,), -99, dtype=torch.int32, device=device
                ),
                factor_pages=torch.full(
                    (B,), -99, dtype=torch.int32, device=device
                ),
                logical_mask=torch.ones(B, dtype=torch.bool, device=device),
                logical_checkpoints=torch.full(
                    (B,), -99, dtype=torch.int32, device=device
                ),
                logical_conv_indices=torch.full(
                    (B,), -99, dtype=torch.int32, device=device
                ),
                query_start=torch.full(
                    (B + 1,), -99, dtype=torch.int32, device=device
                ),
                physical_state=physical_state_seed.clone(),
                logical_state=logical_state_seed.clone(),
                physical_conv=physical_conv_seed.clone(),
                logical_conv=logical_conv_seed.clone(),
                d_cache=d_seed.clone(),
                k_cache=k_seed.clone(),
                g_cache=g_seed.clone(),
                conv_inputs=conv_inputs_seed.clone(),
                base_conv=base_conv_seed.clone(),
                out=torch.empty(B, 1, HV, V, dtype=dtype, device=device),
            )

        def dispatch(runtime):
            fused_replayssm_replay_metadata(
                req_pool_indices=runtime.req_pool,
                mamba_index_mapping=mapping,
                write_pos=runtime.write_pos_table,
                force_flush=None,
                seq_lens=runtime.seq_lens,
                factor_page_mapping=factor_mapping,
                logical_cursor_slots=runtime.cursor_slots,
                logical_checkpoint_table=checkpoint_table,
                logical_conv_table=conv_table,
                logical_factor_page_table=cursor_factor_table,
                logical_pending_table=runtime.pending_table,
                out_state_indices=runtime.state_indices,
                out_write_pos=runtime.write_pos,
                out_force_flush=runtime.force_flush,
                out_factor_page_indices=runtime.factor_pages,
                out_logical_mask=runtime.logical_mask,
                out_logical_checkpoint_indices=runtime.logical_checkpoints,
                out_logical_conv_indices=runtime.logical_conv_indices,
                out_query_start_loc=runtime.query_start,
                valid_bs=B,
                total_bs=B,
                cache_len=L,
                track_interval=256,
                advance_cursor=True,
                factor_pool_mode="dynamic",
                valid_from_req_pool_indices=True,
            )
            layer_cache = SimpleNamespace(
                replayssm_conv_inputs=runtime.conv_inputs,
                replayssm_base_conv=runtime.base_conv,
            )
            _capture_replayssm_conv_decode(
                layer_cache=layer_cache,
                raw_mixed_qkv=raw_mixed,
                page_indices=runtime.factor_pages,
                write_pos=runtime.write_pos,
                conv_states=runtime.physical_conv,
                conv_indices=runtime.state_indices,
                logical_conv_states=runtime.logical_conv,
                logical_conv_indices=runtime.logical_conv_indices,
                logical_mask=runtime.logical_mask,
            )
            mixed = causal_conv1d_update(
                raw_mixed,
                runtime.physical_conv,
                conv_weight,
                conv_bias,
                activation="silu",
                conv_state_indices=runtime.state_indices,
                logical_conv_state=runtime.logical_conv,
                logical_conv_state_indices=runtime.logical_conv_indices,
                logical_mask=runtime.logical_mask,
            )
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=K**-0.5,
                initial_state=runtime.physical_state,
                logical_initial_state=runtime.logical_state,
                logical_state_indices=runtime.logical_checkpoints,
                logical_mask=runtime.logical_mask,
                d_cache=runtime.d_cache,
                k_cache=runtime.k_cache,
                g_cache=runtime.g_cache,
                out=runtime.out,
                ssm_state_indices=runtime.state_indices,
                factor_page_indices=runtime.factor_pages,
                write_pos=runtime.write_pos,
                use_qk_l2norm_in_kernel=True,
            )

        graph_runtime = make_runtime()
        dispatch(graph_runtime)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dispatch(graph_runtime)

        def install_mixed_descriptors(runtime):
            runtime.req_pool.copy_(
                torch.tensor([4, 2, 7, 5, 8, 0, 0, 0], device=device)
            )
            runtime.seq_lens.copy_(
                torch.tensor([199, 97, 209, 204, 195, 1, 1, 1], device=device)
            )
            runtime.cursor_slots.copy_(
                torch.tensor([96, 0, 0, 95, 0, 0, 0, 0], device=device)
            )
            runtime.pending_table.zero_()
            runtime.pending_table[95], runtime.pending_table[96] = 11, 6

        def reset_storage(runtime):
            runtime.physical_state.copy_(physical_state_seed)
            runtime.logical_state.copy_(logical_state_seed)
            runtime.physical_conv.copy_(physical_conv_seed)
            runtime.logical_conv.copy_(logical_conv_seed)
            runtime.d_cache.copy_(d_seed)
            runtime.k_cache.copy_(k_seed)
            runtime.g_cache.copy_(g_seed)
            runtime.conv_inputs.copy_(conv_inputs_seed)
            runtime.base_conv.copy_(base_conv_seed)
            runtime.write_pos_table.zero_()

        reset_storage(graph_runtime)
        install_mixed_descriptors(graph_runtime)
        reference_runtime = make_runtime()
        install_mixed_descriptors(reference_runtime)
        dispatch(reference_runtime)
        graph.replay()
        torch.cuda.synchronize()

        for name in (
            "out",
            "state_indices",
            "write_pos",
            "force_flush",
            "factor_pages",
            "logical_mask",
            "logical_checkpoints",
            "logical_conv_indices",
            "query_start",
            "pending_table",
            "physical_state",
            "logical_state",
            "physical_conv",
            "logical_conv",
            "d_cache",
            "k_cache",
            "g_cache",
            "base_conv",
        ):
            self.assertTrue(
                torch.equal(getattr(graph_runtime, name), getattr(reference_runtime, name)),
                msg=name,
            )
        # Conv-recovery recording is intentionally excluded here: its dynamic
        # advanced-index writes have a separate graph-padding contract and do not
        # feed this decode step. This test isolates metadata -> conv -> GDN output
        # composition and all state/factor mutations consumed by the current step.


if __name__ == "__main__":
    unittest.main()
