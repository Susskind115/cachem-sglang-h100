"""Copy planner-selected prefill checkpoints into Mamba scratch slots."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["raw_tokens"])
def _capture_flattened_state(
    raw_conv,
    checkpoints,
    conv_pool,
    ssm_pool,
    valid_ptr,
    conv_end_ptr,
    checkpoint_source_ptr,
    dst_ptr,
    raw_conv_stride_0: tl.constexpr,
    raw_conv_stride_1: tl.constexpr,
    checkpoint_stride_0: tl.constexpr,
    checkpoint_stride_1: tl.constexpr,
    checkpoint_stride_2: tl.constexpr,
    checkpoint_stride_3: tl.constexpr,
    conv_stride_0: tl.constexpr,
    conv_stride_1: tl.constexpr,
    conv_stride_2: tl.constexpr,
    ssm_stride_0: tl.constexpr,
    ssm_stride_1: tl.constexpr,
    ssm_stride_2: tl.constexpr,
    ssm_stride_3: tl.constexpr,
    conv_channels: tl.constexpr,
    conv_window: tl.constexpr,
    ssm_heads: tl.constexpr,
    ssm_dim_1: tl.constexpr,
    ssm_dim_2: tl.constexpr,
    raw_tokens,
    BLOCK: tl.constexpr,
):
    item = tl.program_id(0)
    if not tl.load(valid_ptr + item):
        return
    block = tl.program_id(1)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    dst = tl.load(dst_ptr + item).to(tl.int64)

    if block * BLOCK < conv_channels * conv_window:
        mask = offsets < conv_channels * conv_window
        channel = offsets // conv_window
        position = offsets % conv_window
        end = tl.load(conv_end_ptr + item).to(tl.int64)
        source_token = tl.minimum(
            tl.maximum(end - conv_window + position, 0), raw_tokens - 1
        )
        value = tl.load(
            raw_conv + channel * raw_conv_stride_0 + source_token * raw_conv_stride_1,
            mask=mask,
            other=0,
        )
        tl.store(
            conv_pool
            + dst * conv_stride_0
            + channel * conv_stride_1
            + position * conv_stride_2,
            value,
            mask=mask,
        )

    if block * BLOCK < ssm_heads * ssm_dim_1 * ssm_dim_2:
        mask = offsets < ssm_heads * ssm_dim_1 * ssm_dim_2
        head = offsets // (ssm_dim_1 * ssm_dim_2)
        dim_1 = offsets // ssm_dim_2 % ssm_dim_1
        dim_2 = offsets % ssm_dim_2
        source = tl.load(checkpoint_source_ptr + item).to(tl.int64)
        value = tl.load(
            checkpoints
            + source * checkpoint_stride_0
            + head * checkpoint_stride_1
            + dim_1 * checkpoint_stride_2
            + dim_2 * checkpoint_stride_3,
            mask=mask,
            other=0,
        )
        tl.store(
            ssm_pool
            + dst * ssm_stride_0
            + head * ssm_stride_1
            + dim_1 * ssm_stride_2
            + dim_2 * ssm_stride_3,
            value,
            mask=mask,
        )


def capture_flattened_state(
    raw_conv: torch.Tensor,
    checkpoints: torch.Tensor,
    conv_pool: torch.Tensor,
    ssm_pool: torch.Tensor,
    valid: torch.Tensor,
    conv_ends: torch.Tensor,
    checkpoint_sources: torch.Tensor,
    destinations: torch.Tensor,
) -> None:
    """One masked launch per GDN layer; invalid items never read or write payloads."""
    if checkpoints.ndim == 5:
        checkpoints = checkpoints.squeeze(0)
    assert checkpoints.ndim == 4 and checkpoints.shape[1:] == ssm_pool.shape[1:]
    assert raw_conv.shape[0] == conv_pool.shape[1]
    conv_elements = conv_pool.shape[1] * conv_pool.shape[2]
    ssm_elements = ssm_pool.shape[1] * ssm_pool.shape[2] * ssm_pool.shape[3]
    block = 256
    _capture_flattened_state[
        (valid.numel(), triton.cdiv(max(conv_elements, ssm_elements), block))
    ](
        raw_conv,
        checkpoints,
        conv_pool,
        ssm_pool,
        valid,
        conv_ends,
        checkpoint_sources,
        destinations,
        *raw_conv.stride(),
        *checkpoints.stride(),
        *conv_pool.stride(),
        *ssm_pool.stride(),
        conv_pool.shape[1],
        conv_pool.shape[2],
        ssm_pool.shape[1],
        ssm_pool.shape[2],
        ssm_pool.shape[3],
        raw_conv.shape[1],
        block,
    )
