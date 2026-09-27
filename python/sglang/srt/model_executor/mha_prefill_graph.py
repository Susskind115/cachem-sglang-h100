"""Capture ordinary FA2 prefill with stable metadata and valid-token KV writes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _clear_attention_padding(
    output, valid_tokens, width: tl.constexpr, rows: tl.constexpr, BLOCK: tl.constexpr
):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = tl.load(valid_tokens)
    tl.store(output + indices, 0, (indices < rows * width) & (indices >= valid * width))


def mha_prefill_graph_forward(q, k, v, layer, batch, backend, save_kv_cache):
    """Run the existing paged attention math; padding never commits KV."""
    pool = backend.token_to_kv_pool
    valid_tokens = batch.gdn_prefill_graph_metadata.query_start_loc[-1:]
    if save_kv_cache and k is not None:
        pool.full_kv_pool.set_kv_buffer_prefix_valid(
            layer,
            batch.out_cache_loc.view(1, -1),
            valid_tokens,
            k,
            v,
            layer_id_override=pool._transfer_full_attention_id(layer.layer_id),
        )
    query = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
    output = torch.empty_like(query)
    wrapper = backend.full_cg_prefill_wrappers[0]
    # Match the legacy forward() attributes while using run(out=...).
    wrapper._causal = True
    wrapper._sm_scale = layer.scaling
    wrapper._logits_soft_cap = layer.logit_cap
    wrapper._window_left = layer.sliding_window_size
    wrapper.run(
        query,
        pool.get_kv_buffer(layer.layer_id),
        out=output,
        k_scale=layer.k_scale_float,
        v_scale=layer.v_scale_float,
    )
    _clear_attention_padding[(triton.cdiv(output.numel(), 1024),)](
        output, valid_tokens, output.shape[1] * output.shape[2], output.shape[0], 1024
    )
    return output.view(q.shape[0], -1)
