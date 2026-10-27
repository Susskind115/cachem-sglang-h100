"""Single CPU worker with one running snapshot and one replaceable pending job."""

import atexit
import multiprocessing as mp
import queue
import time
import traceback


def solve_snapshot(solver, job):
    from sglang.srt.mem_cache.convreplay_global_allocator import allocate_options_exact

    started = time.perf_counter()
    cpu = time.process_time()
    menus = solver.build_menus(
        job["inputs"], budget=job["budget"], current_layouts=job["layouts"]
    )
    allocation = allocate_options_exact(
        menus,
        global_budget_state_equivalents=job["budget"],
        current_layouts=job["layouts"],
    )
    return dict(
        epoch=job["epoch"],
        revision=job["revision"],
        budget=job["budget"],
        observed=job["observed"],
        prefixes=job["prefixes"],
        allocation=allocation,
        solve_ms=(time.perf_counter() - started) * 1000,
        cpu_ms=(time.process_time() - cpu) * 1000,
    )


def _worker(requests, results, config, cost_path):
    try:
        import torch

        torch.set_num_threads(1)
        from sglang.srt.mem_cache.convreplay_ab_planner import ABIntervalPlanner
        from sglang.srt.mem_cache.convreplay_unified_value import (
            UnifiedValuePlanner,
            RESTORE_CURVE,
        )

        solver = ABIntervalPlanner(
            UnifiedValuePlanner(restore_table=RESTORE_CURVE, config=config), cost_path
        )
        while True:
            job = requests.get()
            if job is None:
                return
            results.put(solve_snapshot(solver, job))
    except BaseException:
        results.put(dict(error=traceback.format_exc()))


class AsyncABWorker:
    def __init__(self, config, cost_path, *, worker_target=None):
        context = mp.get_context("spawn")
        self.requests = context.Queue(maxsize=1)
        self.results = context.Queue(maxsize=1)
        self.process = context.Process(
            target=_worker if worker_target is None else worker_target,
            args=(self.requests, self.results, config, cost_path),
            name="convreplay-ab-planner",
            daemon=True,
        )
        self.process.start()
        self.busy = False
        self.pending = None
        self.replaced = 0
        self.submitted = 0
        atexit.register(self.close)

    def submit(self, job):
        if self.pending is not None:
            self.replaced += 1
        self.pending = job
        self._dispatch()

    def _dispatch(self):
        if self.pending is not None and not self.busy:
            self.requests.put_nowait(self.pending)
            self.pending = None
            self.busy = True
            self.submitted += 1

    def advance(self):
        result = None
        try:
            result = self.results.get_nowait()
            self.busy = False
        except queue.Empty:
            pass
        if result is None and not self.process.is_alive():
            return dict(error=f"A/B worker exited with code {self.process.exitcode}")
        self._dispatch()
        return result

    def clear_pending(self):
        self.pending = None

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=2)
        for channel in (self.requests, self.results):
            channel.cancel_join_thread()
            channel.close()
        atexit.unregister(self.close)
