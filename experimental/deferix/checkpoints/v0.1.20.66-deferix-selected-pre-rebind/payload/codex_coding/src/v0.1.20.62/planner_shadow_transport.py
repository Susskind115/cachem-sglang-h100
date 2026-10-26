"""Bounded, CPU-only shadow IPC, independent of the active planner.

Use from one serving thread. A worker loops over request_queue.get() and writes
one non-None result per job with result_queue.put(). Jobs must be dictionaries
of plain Python data and CPU dataclass instances; tensors, handles, callbacks,
and arbitrary live objects are rejected. No torch/CUDA imports are needed.
"""

import atexit
from collections import deque
from dataclasses import fields, is_dataclass
import multiprocessing as mp
import pickle
import queue
import socket
import struct
import sys
import time


def _check_data(value, seen=None):
    """Fail closed before pickle can invoke a live object's reducer."""
    if type(value) in (type(None), bool, int, float, complex, str, bytes, bytearray):
        return
    # NumPy is already loaded when these scalars can occur. Accept numeric
    # scalars only, never object arrays, GPU arrays, or arbitrary subclasses.
    numpy = sys.modules.get("numpy")
    if numpy is not None and type(value).__module__ == "numpy" and isinstance(
        value, (numpy.bool_, numpy.integer, numpy.floating, numpy.complexfloating)
    ):
        return
    if seen is None:
        seen = set()
    if id(value) in seen:
        return
    seen.add(id(value))
    if type(value) is dict:
        for key, item in value.items():
            _check_data(key, seen)
            _check_data(item, seen)
    elif type(value) in (tuple, list, set, frozenset):
        for item in value:
            _check_data(item, seen)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _check_data(getattr(value, field.name), seen)
        # Include non-field state, which pickle also preserves.
        for item in getattr(value, "__dict__", {}).values():
            _check_data(item, seen)
        for cls in type(value).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot not in ("__dict__", "__weakref__") and hasattr(value, slot):
                    _check_data(getattr(value, slot), seen)
    else:
        raise TypeError(f"shadow payload contains non-data object: {type(value).__name__}")


def _freeze(value):
    _check_data(value)
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


def _error_text(exc):
    try:
        return f"{type(exc).__name__}: {exc}"[:2048]
    except Exception:
        return type(exc).__name__


class _Requests:
    def __init__(self, channel):
        self.channel = channel

    def get(self, block=True, timeout=None):
        return pickle.loads(self.channel.get(block=block, timeout=timeout))

    def get_nowait(self):
        return self.get(block=False)


class _Results:
    def __init__(self, channel):
        self.channel = channel

    def put(self, result, block=True, timeout=None):
        if result is None:
            raise ValueError("shadow worker must return a non-None result")
        # Serialize here so reducer errors reach the child exception handler,
        # rather than disappearing in multiprocessing.Queue's feeder thread.
        payload = _freeze(result)
        self.channel.put(("result", payload), block=block, timeout=timeout)

    def put_nowait(self, result):
        self.put(result, block=False)


class _ResultSender:
    """A one-slot result channel; only the child may block on sending."""

    def __init__(self, connection, available):
        self.connection = connection
        self.available = available

    def put(self, value, block=True, timeout=None):
        payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        if not self.available.acquire(block, timeout):
            raise queue.Full
        self.connection.sendall(struct.pack("!Q", len(payload)))
        self.connection.sendall(payload)

    def put_nowait(self, value):
        self.put(value, block=False)

    def close(self):
        self.connection.close()


class _ResultReceiver:
    """Incremental reads avoid Queue.get_nowait's partial-frame blocking.

    Even a child dying halfway through a frame cannot hold up advance(). The
    semaphore bounds complete and partially transmitted results together to one.
    """

    def __init__(self, connection, available):
        self.connection = connection
        self.connection.setblocking(False)
        self.available = available
        self.buffer = bytearray()
        self.length = None
        self._closed = False

    def get_nowait(self):
        return self.get(block=False)

    def get(self, block=False, timeout=None):
        if block:
            raise ValueError("parent result reads must be nonblocking")
        try:
            data = self.connection.recv(65536)
        except BlockingIOError:
            raise queue.Empty from None
        if not data:
            raise EOFError("shadow result channel closed during receive")
        self.buffer.extend(data)
        if self.length is None and len(self.buffer) >= 8:
            self.length = struct.unpack("!Q", self.buffer[:8])[0]
            del self.buffer[:8]
        if self.length is None or len(self.buffer) < self.length:
            raise queue.Empty
        value = pickle.loads(self.buffer)
        self.buffer.clear()
        self.length = None
        self.available.release()
        return value

    def empty(self):
        if self.buffer:
            return False
        try:
            return not self.connection.recv(1, socket.MSG_PEEK)
        except BlockingIOError:
            return True

    def cancel_join_thread(self):
        pass

    def close(self):
        self._closed = True
        self.connection.close()
        self.buffer.clear()


def _run_worker(target, requests, results, frozen_args):
    try:
        target(_Requests(requests), _Results(results), *pickle.loads(frozen_args))
    except BaseException as exc:
        try:
            results.put_nowait(("error", _error_text(exc)))
        except Exception:
            pass
    finally:
        requests.close()
        results.close()


class ShadowWorker:
    """One in-flight job and at most one replaceable, frozen pending job.

    submit() returns whether the snapshot was accepted. stats['submitted']
    counts accepted snapshots, including subsequently replaced pending ones;
    completed counts results delivered by advance(). submit_cpu_ns is the
    cumulative calling-thread CPU time, including rejected submissions.
    max_pending may be 0 (drop while busy) or 1 (latest pending snapshot wins).
    Failures latch disabled=True with bounded errors; close() may wait briefly
    to reap the process, but submit()/advance() never join or wait for it.
    """

    def __init__(self, worker_target, worker_args=(), max_pending=1):
        self.max_pending = max_pending
        self.pending = None
        self.busy = False
        self.disabled = False
        self.closed = False
        self._queues_closed = False
        self.process = None
        self.requests = None
        self.results = None
        self.errors = deque(maxlen=8)
        self.stats = dict(submitted=0, completed=0, replaced=0, disabled=0,
                          submit_cpu_ns=0)
        atexit.register(self.close)
        sender = None
        receiving = sending = None
        try:
            if type(max_pending) is not int or max_pending not in (0, 1):
                raise ValueError("max_pending must be 0 or 1")
            frozen_args = _freeze(tuple(worker_args))
            context = mp.get_context("spawn")
            self.requests = context.Queue(maxsize=1)
            self.requests._ignore_epipe = True
            available = context.BoundedSemaphore(1)
            receiving, sending = socket.socketpair()
            sender = _ResultSender(sending, available)
            self.results = _ResultReceiver(receiving, available)
            self.process = context.Process(
                target=_run_worker,
                args=(worker_target, self.requests, sender, frozen_args),
                name="planner-shadow", daemon=True,
            )
            self.process.start()
        except Exception as exc:
            self._disable(_error_text(exc))
            self.close()
        finally:
            for connection in (sending, receiving if self.results is None else None):
                if connection is not None:
                    try:
                        connection.close()
                    except Exception as exc:
                        self.errors.append(_error_text(exc))

    def _disable(self, error):
        if not self.disabled:
            self.disabled = True
            self.stats["disabled"] += 1
            self.errors.append(error[:2048])
        self.pending = None
        self.busy = False
        # Cleanup here must not wait on the worker or a queue feeder.
        if self.process is not None:
            try:
                if self.process.is_alive():
                    self.process.terminate()
            except Exception:
                pass
        self._close_queues()

    def _close_queues(self):
        if self._queues_closed:
            return
        self._queues_closed = True
        # Close the reader before Queue.close() posts the sentinel. This
        # unblocks a stalled send with EPIPE without racing reader_close() in
        # the feeder. Repeated cleanup must not touch either endpoint again.
        if self.requests is not None:
            try:
                self.requests._reader.close()
            except Exception as exc:
                self.errors.append(_error_text(exc))
        for channel in (self.requests, self.results):
            if channel is not None:
                try:
                    channel.cancel_join_thread()
                    channel.close()
                except Exception as exc:
                    self.errors.append(_error_text(exc))
        # A live feeder owns the writer. Before the first put (including
        # startup failure), no feeder exists to close it for us.
        if self.requests is not None:
            feeder = self.requests._thread
            if feeder is None or not feeder.is_alive():
                try:
                    self.requests._writer.close()
                except Exception as exc:
                    self.errors.append(_error_text(exc))

    def _finish_request_close(self):
        if self.requests is None:
            return
        feeder = self.requests._thread
        if feeder is not None:
            feeder.join(timeout=1)
            if feeder.is_alive():
                self.errors.append("shadow request feeder did not stop during close")
                return
        # Queue's ignore_epipe path exits without writer_close(). Reclaim
        # that endpoint only after the feeder has stopped using it.
        self.requests._writer.close()

    def _alive(self):
        if self.process is None or not self.process.is_alive():
            code = None if self.process is None else self.process.exitcode
            self._disable(f"shadow worker exited with code {code}")
            return False
        return True

    def _dispatch(self):
        if self.pending is not None and not self.busy:
            try:
                self.requests.put_nowait(self.pending)
            except queue.Full:
                return
            self.pending = None
            self.busy = True

    def submit(self, job):
        started = time.thread_time_ns()
        try:
            if self.closed or self.disabled or not self._alive():
                return False
            if type(job) is not dict:
                raise TypeError("shadow job must be a dictionary")
            payload = _freeze(job)
            if self.busy and not self.max_pending:
                return False
            if self.pending is not None:
                self.stats["replaced"] += 1
            self.pending = payload
            self.stats["submitted"] += 1
            self._dispatch()
            return True
        except Exception as exc:
            self._disable(_error_text(exc))
            return False
        finally:
            self.stats["submit_cpu_ns"] += time.thread_time_ns() - started

    def advance(self):
        if self.closed or self.disabled:
            return None
        try:
            try:
                kind, payload = self.results.get_nowait()
            except queue.Empty:
                if self._alive():
                    self._dispatch()
                return None
            except EOFError as exc:
                self._disable(f"shadow worker exited with code {self.process.exitcode}: "
                              f"{_error_text(exc)}")
                return None
            if kind == "error":
                self._disable(payload)
                return None
            if kind != "result" or not self.busy:
                raise RuntimeError("unexpected shadow result")
            result = pickle.loads(payload)
            if isinstance(result, dict) and "error" in result:
                self._disable(str(result["error"]))
                return None
            self.busy = False
            self.stats["completed"] += 1
            # Deliver an already received result even if a one-shot worker
            # exited immediately after putting it; latch death on the next poll.
            if self._alive():
                self._dispatch()
            return result
        except Exception as exc:
            self._disable(_error_text(exc))
            return None

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.pending = None
        self.busy = False
        try:
            if self.process is not None and self.process.pid is not None:
                if self.process.is_alive():
                    self.process.terminate()
                self.process.join(timeout=1)
                if self.process.is_alive():
                    self.process.kill()
                    self.process.join(timeout=1)
        except Exception as exc:
            self.errors.append(_error_text(exc))
        finally:
            self._close_queues()
            try:
                self._finish_request_close()
            except Exception as exc:
                self.errors.append(_error_text(exc))
            atexit.unregister(self.close)
