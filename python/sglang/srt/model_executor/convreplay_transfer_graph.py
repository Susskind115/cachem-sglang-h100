"""Fixed-shape State/conv copies with dynamic pointers and destination slots."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_pair(meta, TEMP: tl.constexpr, CONV: tl.constexpr, BLOCK: tl.constexpr):
    request, layer, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = meta + request * 12
    src_t = tl.load(row)
    if src_t == 0:
        return
    slot_value = tl.load(row + 10)
    slot_pointer = tl.load(row + 11)
    if slot_pointer != 0:
        slot_value = tl.load(slot_pointer.to(tl.pointer_type(tl.int64)) + slot_value)
    if block < tl.cdiv(TEMP, BLOCK):
        offsets = block * BLOCK + tl.arange(0, BLOCK)
        temporal_source = src_t.to(tl.pointer_type(tl.float32))
        temporal_destination = tl.load(row + 1).to(tl.pointer_type(tl.float32))
        temporal_value = tl.load(temporal_source + layer * tl.load(row + 2) + offsets, offsets < TEMP, other=0)
        tl.store(temporal_destination + layer * tl.load(row + 3) + slot_value * tl.load(row + 4) + offsets, temporal_value, offsets < TEMP)
    else:
        offsets = (block - tl.cdiv(TEMP, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
        conv_source = tl.load(row + 5).to(tl.pointer_type(tl.bfloat16))
        conv_destination = tl.load(row + 6).to(tl.pointer_type(tl.bfloat16))
        conv_value = tl.load(conv_source + layer * tl.load(row + 7) + offsets, offsets < CONV, other=0)
        tl.store(conv_destination + layer * tl.load(row + 8) + slot_value * tl.load(row + 9) + offsets, conv_value, offsets < CONV)


class ConvReplayTransferGraph:
    """One transient metadata plane per request-capacity bucket, same stream."""

    def __init__(self, temporal, conv, max_requests=8):
        if not temporal.is_cuda or temporal.dtype != torch.float32 or conv.dtype != torch.bfloat16 or conv.device != temporal.device:
            raise ValueError("ConvReplay copy graphs require CUDA FP32 State and BF16 conv")
        if max_requests not in (1, 2, 4, 8):
            raise ValueError("State transfer capacity must be one of1,2,4,8")
        self.device = temporal.device
        self.layers = temporal.shape[0]
        self.temporal_shape = tuple(temporal.shape[2:])
        self.conv_shape = tuple(conv.shape[2:])
        self.temporal_elements = temporal[0, 0].numel()
        self.conv_elements = conv[0, 0].numel()
        self.graphs = {}
        self.max_requests = max_requests
        for capacity in (1, 2, 4, 8):
            if capacity > max_requests:
                continue
            metadata = torch.zeros((capacity, 12), dtype=torch.int64, device=self.device)
            def run():
                _copy_pair[(capacity, self.layers, triton.cdiv(self.temporal_elements, 1024) + triton.cdiv(self.conv_elements, 1024))](
                    metadata, self.temporal_elements, self.conv_elements, 1024
                )
            for _ in range(2):
                run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            self.graphs[capacity] = (metadata, graph)

    @staticmethod
    def _inner_contiguous(tensor, first):
        stride = 1
        for dimension in range(tensor.ndim - 1, first - 1, -1):
            if tensor.shape[dimension] != 1 and tensor.stride(dimension) != stride:
                return False
            stride *= tensor.shape[dimension]
        return True

    def copy(self, temporal, conv, destination_t, destination_c, rows, gpu_slots=None):
        if not 0 < len(rows) <= self.max_requests:
            raise ValueError("State transfer exceeds its captured request capacity")
        for source, destination, shape, dtype in (
            (temporal, destination_t, self.temporal_shape, torch.float32),
            (conv, destination_c, self.conv_shape, torch.bfloat16),
        ):
            if (source.device != self.device or destination.device != self.device
                or source.dtype != dtype or destination.dtype != dtype
                or tuple(source.shape) != (self.layers, *shape)
                or destination.shape[0] != self.layers or tuple(destination.shape[2:]) != shape
                or not self._inner_contiguous(source, 1) or not self._inner_contiguous(destination, 2)):
                raise ValueError("State transfer layout does not match the captured geometry")
        if gpu_slots is not None and (gpu_slots.device != self.device or gpu_slots.dtype != torch.int64
                                      or gpu_slots.ndim != 1 or not gpu_slots.is_contiguous()):
            raise ValueError("State transfer slots must be contiguous CUDA int64")
        limit = gpu_slots.numel() if gpu_slots is not None else destination_t.shape[1]
        if len(set(rows)) != len(rows) or any(r < 0 or r >= limit for r in rows):
            raise ValueError("State transfer rows must be valid and distinct")
        capacity = triton.next_power_of_2(len(rows))
        metadata, graph = self.graphs[capacity]
        common = [temporal.data_ptr(), destination_t.data_ptr(), temporal.stride(0), destination_t.stride(0), destination_t.stride(1),
                  conv.data_ptr(), destination_c.data_ptr(), conv.stride(0), destination_c.stride(0), destination_c.stride(1)]
        values = [common + [r, 0 if gpu_slots is None else gpu_slots.data_ptr()] for r in rows]
        values += [[0] * 12 for _ in range(capacity - len(rows))]
        host = torch.tensor(values, dtype=torch.int64, pin_memory=True)
        metadata.copy_(host, non_blocking=True)
        graph.replay()
        stream = torch.cuda.current_stream(self.device)
        for tensor in (temporal, conv, destination_t, destination_c):
            tensor.record_stream(stream)
        if gpu_slots is not None:
            gpu_slots.record_stream(stream)
