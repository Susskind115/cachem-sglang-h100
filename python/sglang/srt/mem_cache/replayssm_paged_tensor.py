"""Typed accessors for independently allocated per-layer prefix components.

These are deliberately not torch.Tensor subclasses: an unadapted consumer fails
instead of silently interpreting the shared arena as a dense tensor.
"""

import math

import torch
import triton
from sglang.kernels.ops.attention.fla.replayssm_paged_access import (
    copy_layers_kernel,
    copy_tail_layers_kernel,
    gather_pages_kernel,
    page_offsets,
    scatter_columns_kernel,
    scatter_pages_kernel,
    storage_tensor,
)


class ReplaySSMPagedTensor:
    def __init__(
        self, backing, dtype, trailing_shape, offsets, host_offsets, *, layer=None
    ):
        self.storage_tensor = backing.view(dtype)
        self.page_offsets = offsets if layer is None else offsets[layer]
        self.host_offsets = host_offsets
        self.layer = layer
        self.dtype = dtype
        self.device = backing.device
        self.trailing_shape = tuple(trailing_shape)
        component_bytes = math.prod(trailing_shape) * self.storage_tensor.element_size()
        self.page_alignment = min(
            16,
            (component_bytes & -component_bytes) // self.storage_tensor.element_size(),
        )
        self.shape = torch.Size(
            (*offsets.shape, *trailing_shape)
            if layer is None
            else (offsets.shape[1], *trailing_shape)
        )
        self.ndim = len(self.shape)
        self.is_cuda = backing.is_cuda
        self.requires_grad = False
        self._strides = tuple(math.prod(self.shape[i + 1 :]) for i in range(self.ndim))
        self._layers = {}
        self._backing = backing
        self._all_offsets = offsets

    def stride(self, index=None):
        return self._strides if index is None else self._strides[index]

    def numel(self):
        return math.prod(self.shape)

    nelement = numel

    def element_size(self):
        return self.storage_tensor.element_size()

    def is_contiguous(self):
        return False

    def page(self, layer, page):
        offset = int(self.host_offsets[layer, page])
        if offset < 0:
            raise ValueError("unallocated component page")
        return self.storage_tensor.narrow(
            0, offset, math.prod(self.trailing_shape)
        ).view(self.trailing_shape)

    def __getitem__(self, key):
        if isinstance(key, int):
            if self.layer is not None:
                return self.page(self.layer, key)
            if key not in self._layers:
                self._layers[key] = ReplaySSMPagedTensor(
                    self._backing,
                    self.dtype,
                    self.trailing_shape,
                    self._all_offsets,
                    self.host_offsets,
                    layer=key,
                )
                if hasattr(self, "active_view"):
                    self._layers[key].active_view = self.active_view[key]
            return self._layers[key]
        if self.layer is not None and isinstance(key, torch.Tensor):
            return self.gather(key)
        if (
            isinstance(key, tuple)
            and self.layer is None
            and key[0] == slice(None)
            and isinstance(key[1], int)
        ):
            page = key[1]
            result = torch.empty(
                (self.shape[0], *self.trailing_shape),
                dtype=self.dtype,
                device=self.device,
            )
            if self.is_cuda:
                copy_component_layers(self, result[:, None], page, 0)
            else:
                for layer in range(self.shape[0]):
                    result[layer].copy_(self.page(layer, page))
            return result[(slice(None), *key[2:])]
        raise TypeError(f"unsupported paged component indexing: {key!r}")

    def gather(self, pages):
        result = torch.empty(
            (*pages.shape, *self.trailing_shape), dtype=self.dtype, device=self.device
        )
        gather_pages_kernel[
            (triton.cdiv(math.prod(self.trailing_shape), 256), pages.numel())
        ](
            self.storage_tensor,
            self.page_offsets,
            pages.contiguous(),
            result,
            math.prod(self.trailing_shape),
            256,
        )
        return result

    def copy_tail_to(self, destination, *, page, active_slot, end):
        window = destination.shape[-1]
        if self.layer is not None or len(self.trailing_shape) != 2:
            raise ValueError("conv tail copy requires an all-layer component")
        channels, width = self.trailing_shape
        if destination.shape[2] != channels or not window <= end <= width:
            raise ValueError("invalid conv tail extent")
        if not self.is_cuda:
            for layer in range(self.shape[0]):
                destination[layer, active_slot].copy_(
                    self.page(layer, page)[:, end - window : end]
                )
            return
        copy_tail_layers_kernel[(triton.cdiv(channels * window, 256), self.shape[0])](
            self.storage_tensor,
            self.page_offsets,
            destination,
            page,
            active_slot,
            end - window,
            self.shape[1],
            channels,
            width,
            window,
            destination.stride(0),
            destination.stride(1),
            256,
        )

    def __setitem__(self, key, value):
        if self.layer is None:
            raise TypeError("paged writes require an explicit layer")
        if isinstance(key, torch.Tensor):
            elements = math.prod(self.trailing_shape)
            scatter_pages_kernel[(triton.cdiv(elements, 256), key.numel())](
                value.contiguous(),
                self.page_offsets,
                key.contiguous(),
                self.storage_tensor,
                elements,
                256,
            )
            return
        if isinstance(key, tuple) and len(key) == 3 and key[1] == slice(None):
            pages, _, columns = key
            channels, width = self.trailing_shape
            scatter_columns_kernel[(triton.cdiv(channels, 256), pages.numel())](
                value,
                self.page_offsets,
                pages.contiguous(),
                columns.contiguous(),
                self.storage_tensor,
                channels,
                width,
                value.stride(0),
                value.stride(1),
                256,
            )
            return
        raise TypeError("unsupported paged write")


def copy_component_layers(source, destination, source_slot, destination_slot):
    elements = math.prod(source.shape[2:])
    if (
        source.shape[0] != destination.shape[0]
        or source.shape[2:] != destination.shape[2:]
    ):
        raise ValueError("component copy shapes disagree")
    if source.device.type != "cuda":
        for layer in range(source.shape[0]):
            src = (
                source.page(layer, source_slot)
                if isinstance(source, ReplaySSMPagedTensor)
                else source[layer, source_slot]
            )
            dst = (
                destination.page(layer, destination_slot)
                if isinstance(destination, ReplaySSMPagedTensor)
                else destination[layer, destination_slot]
            )
            dst.copy_(src)
        return
    copy_layers_kernel[(triton.cdiv(elements, 1024), source.shape[0])](
        storage_tensor(source),
        storage_tensor(destination),
        page_offsets(source),
        page_offsets(destination),
        source_slot,
        destination_slot,
        source.stride(0),
        source.stride(1),
        destination.stride(0),
        destination.stride(1),
        source.shape[1],
        destination.shape[1],
        isinstance(source, ReplaySSMPagedTensor),
        isinstance(destination, ReplaySSMPagedTensor),
        elements,
        1024,
    )
