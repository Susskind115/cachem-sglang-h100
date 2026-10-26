"""Full-Factor launcher with optional host-only ingress boundary tracing."""

import functools
import json
import os
from pathlib import Path
import sys
import time

PREVIOUS = Path(__file__).resolve().parents[1] / "v0.1.20.61"
sys.path.insert(0, str(PREVIOUS))
import launch_full_factor as full

ROWS = []
TRACE = os.environ.get("FACTOR_INGRESS_TRACE") == "1"


def flush():
    if ROWS:
        path = Path(os.environ["LIFECYCLE_OUTPUT"]) / f"ingress_pid{os.getpid()}.jsonl"
        with path.open("a") as stream:
            stream.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in ROWS)
        ROWS.clear()


def emit(kind, obj, **values):
    rid = getattr(obj, "rid", None)
    if isinstance(rid, str) and rid.startswith("life_"):
        ROWS.append(dict(kind=kind, rid=rid, time_ns=time.perf_counter_ns(),
                         pid=os.getpid(), rank=full.hooks.rank(), **values))
    if rid == "control_stop":
        flush()


if TRACE:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.managers.scheduler_components import request_receiver as receiver_module

    original_generate = TokenizerManager.generate_request

    @functools.wraps(original_generate)
    async def generate(manager, obj, *args, **kwargs):
        emit("frontend_entry", obj)
        async for response in original_generate(manager, obj, *args, **kwargs):
            yield response

    TokenizerManager.generate_request = generate
    original_send = TokenizerManager._send_one_request

    @functools.wraps(original_send)
    def send(manager, obj, *args, **kwargs):
        emit("send_prepare", obj)
        return original_send(manager, obj, *args, **kwargs)

    TokenizerManager._send_one_request = send
    original_dispatch = TokenizerManager._dispatch_to_scheduler

    @functools.wraps(original_dispatch)
    def dispatch(manager, obj):
        emit("dispatch_begin", obj)
        result = original_dispatch(manager, obj)
        emit("dispatch_done", obj)
        return result

    TokenizerManager._dispatch_to_scheduler = dispatch
    original_recv = receiver_module.sock_recv

    @functools.wraps(original_recv)
    def socket_recv(*args, **kwargs):
        obj = original_recv(*args, **kwargs)
        emit("scheduler_socket_read", obj)
        return obj

    receiver_module.sock_recv = socket_recv
    original_receive = receiver_module.SchedulerRequestReceiver.recv_requests

    @functools.wraps(original_receive)
    def receive(receiver):
        started = time.perf_counter_ns()
        objects = original_receive(receiver)
        for obj in objects:
            emit("receiver_ready", obj, receive_call_start_ns=started)
        return objects

    receiver_module.SchedulerRequestReceiver.recv_requests = receive


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        flush()
        full.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
