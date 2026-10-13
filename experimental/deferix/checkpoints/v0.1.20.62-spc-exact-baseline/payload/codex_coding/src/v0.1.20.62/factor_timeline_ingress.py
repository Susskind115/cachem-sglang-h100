"""One-run host ingress/egress boundaries for the Factor-aware launcher.

Call ``install(base)`` after importing ``launch_factor_aware_planner``. The
caller supplies ``factor_timeline_events.emit(kind, **fields)`` and ``flush()``;
that common writer owns the monotonic clock, PID and JSONL persistence.

Each event has ``rid`` (a string) and ``rank`` (-1 outside distributed ranks).
Only life_* requests are recorded, except control_stop's first response, which
emits a control_stop event and flushes the frontend writer before yielding.
Any observed control_stop RID flushes that process immediately (including the
detokenizer, whose SIGTERM shutdown may skip atexit).
Batch messages emit one row per business RID.
Boundaries are after the named operation unless suffixed ``_begin`` or
``_entry``. ``scheduler_socket_read`` is after decoding the socket message on
the receiving rank; ``receiver_ready`` is after broadcast/unwrapping;
``waitqueue_enter`` follows queue append and time_stats update; output-sent
events are after the local send returns, *not* remote receipt. Outputs may be
streamed repeatedly for one RID. ``first_response`` is immediately before the
first yield from generate_request (not before the client's network receive).
``frontend_end`` records the yielded response count and completion_state:
exhausted, closed (caller closed the generator), or error. A missing end event
does not imply exhaustion: an unresumed generator may not execute its finally.
``first_response.nonempty_output_ids`` checks the first yielded dict; the first
yield with nonempty output_ids also emits ``first_nonempty_output`` with its
1-based yield_index. Neither event inspects or consumes future responses.
"""

import functools

_installed = False


def _rids(obj):
    rid = getattr(obj, "rid", None)
    if isinstance(rid, str):
        return (rid,)
    rids = getattr(obj, "rids", None)
    if rids is not None:
        return rids
    batch = getattr(obj, "batch", None)
    return (getattr(item, "rid", None) for item in batch) if batch is not None else ()


def install(base):
    """Patch the current SGLang process once; never starts threads or waits."""
    global _installed
    if _installed:
        return

    import factor_timeline_events as events
    from sglang.srt.managers import detokenizer_manager as detok_module
    from sglang.srt.managers import tokenizer_manager as tokenizer_module
    from sglang.srt.managers import multi_tokenizer_mixin as multi_module
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components import request_receiver as receiver_module
    from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper

    def emit(kind, obj, **fields):
        stop = False
        for rid in _rids(obj):
            if isinstance(rid, str) and rid.startswith("life_"):
                events.emit(kind, rid=rid, rank=base.hooks.rank(), **fields)
            elif rid == "control_stop":
                stop = True
        if stop:
            events.flush()

    manager = tokenizer_module.TokenizerManager
    original_generate = manager.generate_request

    @functools.wraps(original_generate)
    async def generate(self, obj, *args, **kwargs):
        emit("frontend_entry", obj)
        count = 0
        first_nonempty_seen = False
        state = "closed"
        try:
            async for response in original_generate(self, obj, *args, **kwargs):
                output_ids = response.get("output_ids") if isinstance(response, dict) else None
                nonempty = output_ids is not None and len(output_ids) > 0
                if count == 0:
                    emit("first_response", obj, nonempty_output_ids=nonempty)
                    if getattr(obj, "rid", None) == "control_stop":
                        events.emit("control_stop", rid="control_stop", rank=base.hooks.rank())
                        events.flush()
                if nonempty and not first_nonempty_seen:
                    emit("first_nonempty_output", obj, yield_index=count + 1)
                    first_nonempty_seen = True
                count += 1
                yield response
            state = "exhausted"
        except GeneratorExit:
            raise
        except BaseException:
            state = "error"
            raise
        finally:
            emit("frontend_end", obj, completion_state=state, yielded=count,
                 first_nonempty_seen=first_nonempty_seen)
            if getattr(obj, "rid", None) == "control_stop":
                events.flush()

    manager.generate_request = generate

    original_send = manager._send_one_request

    @functools.wraps(original_send)
    def send(self, obj, *args, **kwargs):
        emit("send_prepare", obj)
        return original_send(self, obj, *args, **kwargs)

    manager._send_one_request = send

    original_dispatch = manager._dispatch_to_scheduler

    @functools.wraps(original_dispatch)
    def dispatch(self, obj, *args, **kwargs):
        emit("dispatch_begin", obj)
        result = original_dispatch(self, obj, *args, **kwargs)
        emit("dispatch_done", obj)
        return result

    manager._dispatch_to_scheduler = dispatch

    original_sock_recv = receiver_module.sock_recv

    @functools.wraps(original_sock_recv)
    def scheduler_recv(*args, **kwargs):
        obj = original_sock_recv(*args, **kwargs)
        emit("scheduler_socket_read", obj)
        return obj

    receiver_module.sock_recv = scheduler_recv
    receiver = receiver_module.SchedulerRequestReceiver
    original_receive = receiver.recv_requests

    @functools.wraps(original_receive)
    def receive(self, *args, **kwargs):
        objects = original_receive(self, *args, **kwargs)
        for obj in objects:
            emit("receiver_ready", obj)
        return objects

    receiver.recv_requests = receive
    original_handle = Scheduler.handle_generate_request

    @functools.wraps(original_handle)
    def handle(self, obj, *args, **kwargs):
        emit("scheduler_handle_begin", obj)
        try:
            return original_handle(self, obj, *args, **kwargs)
        finally:
            emit("scheduler_handle_end", obj)

    Scheduler.handle_generate_request = handle
    original_enqueue = Scheduler._add_request_to_queue

    @functools.wraps(original_enqueue)
    def enqueue(self, req, *args, **kwargs):
        previous_length = len(self.waiting_queue)
        result = original_enqueue(self, req, *args, **kwargs)
        queue = self.waiting_queue
        if len(queue) > previous_length and queue[-1] is req:
            emit("waitqueue_enter", req)
        return result

    Scheduler._add_request_to_queue = enqueue

    original_output = SenderWrapper.send_output

    @functools.wraps(original_output)
    def send_output(self, output, *args, **kwargs):
        result = original_output(self, output, *args, **kwargs)
        if self.socket is not None and isinstance(output, tokenizer_module.BatchTokenIDOutput):
            emit("scheduler_output_sent", output)
        return result

    SenderWrapper.send_output = send_output
    original_detok_send = detok_module.sock_send

    @functools.wraps(original_detok_send)
    def detok_send(socket, output, *args, **kwargs):
        result = original_detok_send(socket, output, *args, **kwargs)
        emit("detokenizer_output_sent", output)
        return result

    detok_module.sock_send = detok_send
    original_mapped_send = multi_module.SocketMapping.send_output

    @functools.wraps(original_mapped_send)
    def mapped_send(self, ipc_name, output, *args, **kwargs):
        result = original_mapped_send(self, ipc_name, output, *args, **kwargs)
        if kwargs.get("is_tokenizer", False) and ipc_name is not None:
            emit("detokenizer_output_sent", output)
        return result

    multi_module.SocketMapping.send_output = mapped_send
    original_tokenizer_recv = tokenizer_module.async_sock_recv

    @functools.wraps(original_tokenizer_recv)
    async def tokenizer_recv(*args, **kwargs):
        obj = await original_tokenizer_recv(*args, **kwargs)
        emit("tokenizer_output_received", obj)
        return obj

    tokenizer_module.async_sock_recv = tokenizer_recv
    original_batch_output = manager._handle_batch_output

    @functools.wraps(original_batch_output)
    async def batch_output(self, obj, *args, **kwargs):
        result = await original_batch_output(self, obj, *args, **kwargs)
        emit("tokenizer_response_ready", obj)
        return result

    manager._handle_batch_output = batch_output
    _installed = True
