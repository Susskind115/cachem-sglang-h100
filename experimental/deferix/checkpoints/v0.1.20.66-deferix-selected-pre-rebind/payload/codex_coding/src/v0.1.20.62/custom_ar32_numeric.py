"""Numerical checks and activation reuse for the custom AR32 microbenchmark."""

import math

import torch


def compare(actual: torch.Tensor, reference: torch.Tensor) -> dict:
    """Return full-tensor error metrics as Python scalars, without tolerances.

    Detached inputs are copied to CPU for FP64 metric calculation. For GPU
    inputs this transfer can wait for device work; call outside timed regions.
    No CUDA synchronization API or forced execution mode is used. Nonfinite
    values are not filtered: finite is false and errors propagate NaN/Inf.
    Relative L2 is ||actual-reference|| / ||reference||; a zero reference gives
    zero for zero error and infinity otherwise. NaNs compare unequal.
    """
    if actual.shape != reference.shape:
        raise ValueError("actual and reference must have the same shape")
    a = actual.detach().to(device="cpu", dtype=torch.float64)
    r = reference.detach().to(device="cpu", dtype=torch.float64)
    finite = bool(torch.isfinite(a).all() & torch.isfinite(r).all())
    unequal = a.ne(r)
    if a.numel() == 0:
        return dict(finite=finite, max_abs=0.0, mean_abs=0.0,
                    relative_l2=0.0, unequal_fraction=0.0, exact_equal=True)
    difference = a - r
    absolute = difference.abs()
    error_norm = torch.linalg.vector_norm(difference).item()
    reference_norm = torch.linalg.vector_norm(r).item()
    if reference_norm == 0.0:
        relative_l2 = (0.0 if error_norm == 0.0 else
                       math.nan if math.isnan(error_norm) else math.inf)
    else:
        relative_l2 = error_norm / reference_norm
    return dict(
        finite=finite,
        max_abs=absolute.max().item(),
        mean_abs=absolute.mean().item(),
        relative_l2=relative_l2,
        unequal_fraction=unequal.to(torch.float64).mean().item(),
        exact_equal=not bool(unequal.any()),
    )


def reference_sum(inputs: list[torch.Tensor]) -> torch.Tensor:
    """Accumulate ranks in list order in FP32, then cast once to input dtype.

    Inputs must share shape, dtype and device; none are modified. In particular,
    four real BF16 rank activations are summed without intermediate BF16 casts.
    """
    if not inputs:
        raise ValueError("inputs must contain at least one rank")
    first = inputs[0]
    for tensor in inputs:
        if tensor.shape != first.shape or tensor.dtype != first.dtype:
            raise ValueError("rank inputs must have the same shape and dtype")
        if tensor.device != first.device:
            raise ValueError("rank inputs must have the same device")
    total = torch.zeros_like(first, dtype=torch.float32)
    for tensor in inputs:
        total.add_(tensor.to(dtype=torch.float32))
    return total.to(dtype=first.dtype)


def resize_activation(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    """Copy/slice or cyclically reuse tokens along axis 0 into contiguous data.

    Reusing real [5981, 2048] rows for 4096/6144/8192 tokens constructs a
    communication workload; it does not represent a real new prompt.
    The output owns its storage so modifying it cannot change the raw input.
    """
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError("rows must be a nonnegative integer")
    if tensor.ndim == 0:
        raise ValueError("activation must have a token axis")
    if rows <= tensor.shape[0]:
        return tensor[:rows].clone(memory_format=torch.contiguous_format)
    if tensor.shape[0] == 0:
        raise ValueError("cannot reuse an empty token axis")
    indices = torch.arange(rows, device=tensor.device) % tensor.shape[0]
    return tensor.index_select(0, indices).contiguous()
