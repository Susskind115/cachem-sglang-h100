import pytest
import torch
from sglang.kernels.ops.attention.fla.replayssm_factor_recovery import (
    recover_replayssm_factor_run_all_layers,
    recover_replayssm_factor_suffix_all_layers,
)


def _reference(
    checkpoint, d_cache, k_cache, g_cache, states, pages, offsets, lengths, kda
):
    out = checkpoint.clone()
    layers, _, hv, _, _ = checkpoint.shape
    heads = k_cache.shape[2]
    for row, (state, page, offset, length) in enumerate(
        zip(states, pages, offsets, lengths)
    ):
        del row
        for layer in range(layers):
            for head_v in range(hv):
                head_k = head_v // (hv // heads)
                factor_range = slice(offset, offset + length)
                d = d_cache[layer, page, head_v, factor_range].float()
                k = k_cache[layer, page, head_k, factor_range].float()
                g = g_cache[layer, page, head_v, factor_range].float()
                if kda:
                    weights = torch.exp(g.sum(dim=0, keepdim=True) - g.cumsum(dim=0))
                    total_decay = torch.exp(g.sum(dim=0))
                    suffix = torch.einsum("tv,tk->vk", d, k * weights)
                    out[layer, state, head_v] = (
                        out[layer, state, head_v].float() * total_decay + suffix
                    )
                else:
                    weights = torch.exp(g.sum() - g.cumsum(dim=0))
                    total_decay = torch.exp(g.sum())
                    suffix = torch.einsum("tv,tk,t->vk", d, k, weights)
                    out[layer, state, head_v] = (
                        out[layer, state, head_v].float() * total_decay + suffix
                    )
    return out


@pytest.mark.parametrize("kda", [False, True])
@pytest.mark.parametrize("use_offsets", [False, True])
def test_replayssm_factor_recovery(kda, use_offsets):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    torch.manual_seed(7)
    layers, slots, pages = 2, 5, 6
    hv, heads, cache_len, v_dim, k_dim = 4, 2, 8, 24, 32
    checkpoint = torch.randn(
        layers, slots, hv, v_dim, k_dim, device="cuda", dtype=torch.float32
    )
    d_cache = (
        torch.randn(
            layers, pages, hv, cache_len, v_dim, device="cuda", dtype=torch.float32
        )
        * 0.05
    )
    k_cache = (
        torch.randn(
            layers, pages, heads, cache_len, k_dim, device="cuda", dtype=torch.float32
        )
        * 0.05
    )
    g_shape = (
        (layers, pages, hv, cache_len, k_dim) if kda else (layers, pages, hv, cache_len)
    )
    g_cache = -torch.rand(g_shape, device="cuda", dtype=torch.float32) * 0.05
    state_indices = torch.tensor([1, 4], device="cuda", dtype=torch.int64)
    factor_pages = torch.tensor([5, 2], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([3, 7], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    reference_offsets = offsets if use_offsets else torch.zeros_like(offsets)

    expected = _reference(
        checkpoint,
        d_cache,
        k_cache,
        g_cache,
        state_indices.tolist(),
        factor_pages.tolist(),
        reference_offsets.tolist(),
        lengths.tolist(),
        kda,
    )
    recover_replayssm_factor_suffix_all_layers(
        checkpoint_state=checkpoint,
        d_cache=d_cache,
        k_cache=k_cache,
        g_cache=g_cache,
        state_indices=state_indices,
        factor_page_indices=factor_pages,
        factor_offsets=(offsets if use_offsets else None),
        factor_lengths=lengths,
        is_kda=kda,
    )
    torch.testing.assert_close(checkpoint, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("span_count", [1, 4, 8])
def test_replayssm_factor_run_matches_ordered_single_span_recovery(span_count):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    torch.manual_seed(41 + span_count)
    layers, slots, pages = 2, 3, span_count + 1
    hv, heads, cache_len, v_dim, k_dim = 4, 2, 16, 24, 32
    initial = torch.randn(
        layers, slots, hv, v_dim, k_dim, device="cuda", dtype=torch.float32
    )
    expected = initial.clone()
    actual = initial.clone()
    d_cache = (
        torch.randn(
            layers, pages, hv, cache_len, v_dim, device="cuda", dtype=torch.float32
        )
        * 0.03
    )
    k_cache = (
        torch.randn(
            layers, pages, heads, cache_len, k_dim, device="cuda", dtype=torch.float32
        )
        * 0.03
    )
    g_cache = (
        -torch.rand(layers, pages, hv, cache_len, device="cuda", dtype=torch.float32)
        * 0.03
    )
    state_indices = torch.tensor([1], device="cuda", dtype=torch.int64)
    factor_pages = torch.arange(1, span_count + 1, device="cuda", dtype=torch.int32)
    offsets = torch.tensor(
        [index % 3 for index in range(span_count)],
        device="cuda",
        dtype=torch.int32,
    )
    lengths = torch.tensor(
        [cache_len - int(offset) for offset in offsets.tolist()],
        device="cuda",
        dtype=torch.int32,
    )

    for index in range(span_count):
        recover_replayssm_factor_suffix_all_layers(
            checkpoint_state=expected,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            state_indices=state_indices,
            factor_page_indices=factor_pages[index : index + 1],
            factor_offsets=offsets[index : index + 1],
            factor_lengths=lengths[index : index + 1],
            dot_dtype=torch.float32,
        )
    recover_replayssm_factor_run_all_layers(
        checkpoint_state=actual,
        d_cache=d_cache,
        k_cache=k_cache,
        g_cache=g_cache,
        state_indices=state_indices,
        factor_page_indices=factor_pages,
        factor_offsets=offsets,
        factor_lengths=lengths,
        dot_dtype=torch.float32,
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gdn_factor_capture_reconstructs_materialized_state():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    from sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    torch.manual_seed(23)
    batch, tokens, heads, value_heads = 2, 5, 2, 4
    k_dim, v_dim, pages, cache_len = 32, 24, 3, 16
    total_tokens = batch * tokens
    device = "cuda"

    query = torch.randn(
        1, total_tokens, heads, k_dim, device=device, dtype=torch.float32
    )
    key = torch.randn_like(query)
    value = torch.randn(
        1, total_tokens, value_heads, v_dim, device=device, dtype=torch.float32
    )
    a = torch.randn(total_tokens, value_heads, device=device, dtype=torch.float32)
    b = torch.randn_like(a)
    a_log = torch.randn(value_heads, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(value_heads, device=device, dtype=torch.float32) * 0.1
    state_indices = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    cu_seqlens = torch.arange(
        0, total_tokens + 1, tokens, device=device, dtype=torch.int32
    )

    checkpoint = torch.randn(
        batch + 1,
        value_heads,
        v_dim,
        k_dim,
        device=device,
        dtype=torch.float32,
    )
    materialized = checkpoint.clone()
    captured = checkpoint.clone()
    expected_output = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=query,
        k=key,
        v=value,
        b=b,
        initial_state_source=materialized,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    factor_d = torch.zeros(
        pages,
        value_heads,
        cache_len,
        v_dim,
        device=device,
        dtype=torch.float32,
    )
    factor_k = torch.zeros(
        pages,
        heads,
        cache_len,
        k_dim,
        device=device,
        dtype=torch.float32,
    )
    factor_g = torch.zeros(
        pages,
        value_heads,
        cache_len,
        device=device,
        dtype=torch.float32,
    )
    factor_pages = torch.tensor([2, 1], device=device, dtype=torch.int32)
    captured_output = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=query,
        k=key,
        v=value,
        b=b,
        initial_state_source=captured,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        disable_state_update=True,
        cache_factor=True,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        factor_page_indices=factor_pages,
    )

    torch.testing.assert_close(captured_output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(captured, checkpoint, rtol=0, atol=0)
    expected_g = -torch.exp(a_log)[None, None, :] * torch.nn.functional.softplus(
        a.view(batch, tokens, value_heads) + dt_bias[None, None, :]
    )
    expected_k = key.view(batch, tokens, heads, k_dim)
    expected_k = expected_k / torch.sqrt(
        torch.sum(expected_k * expected_k, dim=-1, keepdim=True) + 1e-6
    )
    expected_d = torch.empty(
        batch, tokens, value_heads, v_dim, device=device, dtype=torch.float32
    )
    manual_state = checkpoint[state_indices].clone()
    values = value.view(batch, tokens, value_heads, v_dim)
    betas = torch.sigmoid(b.view(batch, tokens, value_heads))
    for row in range(batch):
        for token in range(tokens):
            for value_head in range(value_heads):
                key_head = value_head // (value_heads // heads)
                manual_state[row, value_head] *= torch.exp(
                    expected_g[row, token, value_head]
                )
                delta = betas[row, token, value_head] * (
                    values[row, token, value_head]
                    - manual_state[row, value_head] @ expected_k[row, token, key_head]
                )
                expected_d[row, token, value_head] = delta
                manual_state[row, value_head] += (
                    delta[:, None] * expected_k[row, token, key_head][None, :]
                )
    for row, page in enumerate(factor_pages.tolist()):
        torch.testing.assert_close(
            factor_g[page, :, :tokens].transpose(0, 1),
            expected_g[row],
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            factor_k[page, :, :tokens].permute(1, 0, 2),
            expected_k[row],
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            factor_d[page, :, :tokens].permute(1, 0, 2),
            expected_d[row],
            rtol=1e-4,
            atol=1e-4,
        )
    torch.testing.assert_close(
        manual_state, materialized[state_indices], rtol=1e-4, atol=1e-4
    )

    recovered = captured.unsqueeze(0)
    recover_replayssm_factor_suffix_all_layers(
        checkpoint_state=recovered,
        d_cache=factor_d.unsqueeze(0),
        k_cache=factor_k.unsqueeze(0),
        g_cache=factor_g.unsqueeze(0),
        state_indices=state_indices,
        factor_page_indices=factor_pages,
        factor_lengths=torch.full((batch,), tokens, device=device, dtype=torch.int32),
        is_kda=False,
        dot_dtype=torch.float32,
    )
    torch.testing.assert_close(recovered.squeeze(0), materialized, rtol=1e-3, atol=2e-3)


def test_gdn_factor_capture_reconstructs_every_partial_prefix_and_offset():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    from sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    torch.manual_seed(31)
    tokens, heads, value_heads = 16, 1, 2
    k_dim, v_dim, pages = 32, 16, 2
    device = "cuda"
    query = torch.randn(1, tokens, heads, k_dim, device=device)
    key = torch.randn_like(query)
    value = torch.randn(1, tokens, value_heads, v_dim, device=device)
    a = torch.randn(tokens, value_heads, device=device)
    b = torch.randn_like(a)
    a_log = torch.randn(value_heads, device=device) * 0.2
    dt_bias = torch.randn(value_heads, device=device) * 0.1
    state_indices = torch.tensor([1], device=device, dtype=torch.int32)
    cu_seqlens = torch.tensor([0, tokens], device=device, dtype=torch.int32)
    checkpoint = torch.randn(2, value_heads, v_dim, k_dim, device=device)
    materialized = checkpoint.clone()
    captured = checkpoint.clone()

    expected_output = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=query,
        k=key,
        v=value,
        b=b,
        initial_state_source=materialized,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    factor_d = torch.zeros(pages, value_heads, tokens, v_dim, device=device)
    factor_k = torch.zeros(pages, heads, tokens, k_dim, device=device)
    factor_g = torch.zeros(pages, value_heads, tokens, device=device)
    factor_pages = torch.tensor([1], device=device, dtype=torch.int32)
    captured_output = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=query,
        k=key,
        v=value,
        b=b,
        initial_state_source=captured,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        disable_state_update=True,
        cache_factor=True,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        factor_page_indices=factor_pages,
    )
    torch.testing.assert_close(captured_output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(captured, checkpoint, rtol=0, atol=0)

    canonical_states = [checkpoint[1].clone()]
    current = checkpoint[1].clone()
    for token in range(tokens):
        for value_head in range(value_heads):
            key_head = value_head // (value_heads // heads)
            decay = torch.exp(factor_g[1, value_head, token])
            delta = factor_d[1, value_head, token]
            normalized_key = factor_k[1, key_head, token]
            current[value_head] = (
                current[value_head] * decay + delta[:, None] * normalized_key[None, :]
            )
        canonical_states.append(current.clone())
    torch.testing.assert_close(
        canonical_states[-1], materialized[1], rtol=1e-4, atol=1e-4
    )

    for length in range(1, tokens + 1):
        recovered = checkpoint.clone().unsqueeze(0)
        recover_replayssm_factor_suffix_all_layers(
            checkpoint_state=recovered,
            d_cache=factor_d.unsqueeze(0),
            k_cache=factor_k.unsqueeze(0),
            g_cache=factor_g.unsqueeze(0),
            state_indices=state_indices,
            factor_page_indices=factor_pages,
            factor_offsets=torch.tensor([0], device=device, dtype=torch.int32),
            factor_lengths=torch.tensor([length], device=device, dtype=torch.int32),
            is_kda=False,
            dot_dtype=torch.float32,
        )
        torch.testing.assert_close(
            recovered[0, 1], canonical_states[length], rtol=1e-3, atol=2e-3
        )

    for offset, end in ((1, 2), (3, 7), (7, 16), (15, 16)):
        recovered = checkpoint.clone()
        recovered[1].copy_(canonical_states[offset])
        recovered = recovered.unsqueeze(0)
        recover_replayssm_factor_suffix_all_layers(
            checkpoint_state=recovered,
            d_cache=factor_d.unsqueeze(0),
            k_cache=factor_k.unsqueeze(0),
            g_cache=factor_g.unsqueeze(0),
            state_indices=state_indices,
            factor_page_indices=factor_pages,
            factor_offsets=torch.tensor([offset], device=device, dtype=torch.int32),
            factor_lengths=torch.tensor(
                [end - offset], device=device, dtype=torch.int32
            ),
            is_kda=False,
            dot_dtype=torch.float32,
        )
        torch.testing.assert_close(
            recovered[0, 1], canonical_states[end], rtol=1e-3, atol=2e-3
        )


def test_gdn_multi_page_factor_capture_reconstructs_long_extend():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    from sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    torch.manual_seed(47)
    tokens, heads, value_heads = 37, 1, 2
    k_dim, v_dim, cache_len, pages = 32, 16, 16, 4
    device = "cuda"
    query = torch.randn(1, tokens, heads, k_dim, device=device)
    key = torch.randn_like(query)
    value = torch.randn(1, tokens, value_heads, v_dim, device=device)
    a = torch.randn(tokens, value_heads, device=device)
    b = torch.randn_like(a)
    a_log = torch.randn(value_heads, device=device) * 0.2
    dt_bias = torch.randn(value_heads, device=device) * 0.1
    state_indices = torch.tensor([1], device=device, dtype=torch.int32)
    cu_seqlens = torch.tensor([0, tokens], device=device, dtype=torch.int32)
    checkpoint = torch.randn(2, value_heads, v_dim, k_dim, device=device)
    materialized = checkpoint.clone()
    captured = checkpoint.clone()

    expected_output = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=query,
        k=key,
        v=value,
        b=b,
        initial_state_source=materialized,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    factor_d = torch.zeros(pages, value_heads, cache_len, v_dim, device=device)
    factor_k = torch.zeros(pages, heads, cache_len, k_dim, device=device)
    factor_g = torch.zeros(pages, value_heads, cache_len, device=device)
    factor_pages = torch.tensor([[1, 2, 3]], device=device, dtype=torch.int32)
    captured_output = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=query,
        k=key,
        v=value,
        b=b,
        initial_state_source=captured,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        cache_factor=True,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        factor_page_indices=factor_pages,
    )
    captured_bv8 = checkpoint.clone()
    factor_d_bv8 = torch.zeros_like(factor_d)
    factor_k_bv8 = torch.zeros_like(factor_k)
    factor_g_bv8 = torch.zeros_like(factor_g)
    captured_output_bv8 = fused_sigmoid_gating_delta_rule_update(
        A_log=a_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=query,
        k=key,
        v=value,
        b=b,
        initial_state_source=captured_bv8,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        cache_factor=True,
        factor_d=factor_d_bv8,
        factor_k=factor_k_bv8,
        factor_g=factor_g_bv8,
        factor_page_indices=factor_pages,
        block_v=8,
    )

    torch.testing.assert_close(captured_output, expected_output, rtol=0, atol=0)
    torch.testing.assert_close(captured, materialized, rtol=0, atol=0)
    torch.testing.assert_close(captured_output_bv8, captured_output, rtol=0, atol=0)
    torch.testing.assert_close(captured_bv8, captured, rtol=0, atol=0)
    torch.testing.assert_close(factor_d_bv8, factor_d, rtol=0, atol=0)
    torch.testing.assert_close(factor_k_bv8, factor_k, rtol=0, atol=0)
    torch.testing.assert_close(factor_g_bv8, factor_g, rtol=0, atol=0)
    recovered = checkpoint.clone().unsqueeze(0)
    recover_replayssm_factor_run_all_layers(
        checkpoint_state=recovered,
        d_cache=factor_d.unsqueeze(0),
        k_cache=factor_k.unsqueeze(0),
        g_cache=factor_g.unsqueeze(0),
        state_indices=state_indices,
        factor_page_indices=factor_pages.flatten(),
        factor_lengths=torch.tensor(
            [cache_len, cache_len, tokens - 2 * cache_len],
            device=device,
            dtype=torch.int32,
        ),
        dot_dtype=torch.float32,
    )
    torch.testing.assert_close(recovered[0, 1], materialized[1], rtol=1e-3, atol=2e-3)


def test_single_page_factor_capture_allows_a_longer_recurrent_extend():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    from sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    torch.manual_seed(59)
    tokens, cache_len, heads, value_heads = 37, 16, 1, 2
    key_dim, value_dim = 32, 16
    query = torch.randn(1, tokens, heads, key_dim, device="cuda")
    key = torch.randn_like(query)
    value = torch.randn(1, tokens, value_heads, value_dim, device="cuda")
    a = torch.randn(tokens, value_heads, device="cuda")
    b = torch.randn_like(a)
    state = torch.randn(2, value_heads, value_dim, key_dim, device="cuda")
    factor_d = torch.zeros(2, value_heads, cache_len, value_dim, device="cuda")
    factor_k = torch.zeros(2, heads, cache_len, key_dim, device="cuda")
    factor_g = torch.zeros(2, value_heads, cache_len, device="cuda")
    output = fused_sigmoid_gating_delta_rule_update(
        A_log=torch.randn(value_heads, device="cuda"),
        a=a,
        dt_bias=torch.randn(value_heads, device="cuda"),
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=query,
        k=key,
        v=value,
        b=b,
        initial_state_source=state,
        initial_state_indices=torch.tensor([1], device="cuda", dtype=torch.int32),
        cu_seqlens=torch.tensor([0, tokens], device="cuda", dtype=torch.int32),
        use_qk_l2norm_in_kernel=True,
        cache_factor=True,
        factor_d=factor_d,
        factor_k=factor_k,
        factor_g=factor_g,
        factor_page_indices=torch.tensor([1], device="cuda", dtype=torch.int32),
        block_v=8,
    )

    assert output.shape == value.shape
    assert torch.count_nonzero(factor_d[1]).item() > 0
