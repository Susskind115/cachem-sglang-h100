"""Targeted CPU-only observations of the actual State admission branches.

Records are appended only when their real terminal branch executes. A null
value means that execution never observed it, not that a later gate passed.
"""

from collections import Counter
from contextvars import ContextVar
from copy import deepcopy
import functools
import hashlib
from pathlib import Path


TARGETS = {
    "A": dict(route=("online-2ad3d9cd8236edb9", 12928),
              rids=("life_state_9", "life_state_17")),
    "B": dict(route=("online-55824b625fff2e3d", 8192),
              rids=("life_state_4", "life_state_20", "life_state_59", "life_state_85")),
}
EXPECTED_RIDS = tuple(f"life_state_{i}" for i in range(132))


class StateCaptureProbe:
    def __init__(self, *, targets=None, expected_rids=EXPECTED_RIDS, manifest=None):
        self.targets = deepcopy(TARGETS if targets is None else targets)
        self.by_rid = {rid: name for name, spec in self.targets.items() for rid in spec["rids"]}
        self.expected_rids = tuple(expected_rids)
        self.manifest = dict(
            targets=self.targets, expected_rids=list(self.expected_rids),
            configuration_segments=[], null_means="not_observed",
            scope_bits=dict(custom_online_group=1, event_producer_group=2, frontier=4),
            at_fields=["prepare_sequence", "request_row"],
            span_fields=["prefix", "end", "input_length"],
            used_semantics="batch middle quota before this route; endpoints bypass quota",
            capacity_witness="actual operands in original allocation attempt order",
        )
        self.manifest.update(manifest or {})
        self.records = []
        self.admission_rids = []
        self.admissions_by_rid = {}
        self.completed_rids = []
        self.errors = []
        self.batch_sequence = 0
        self.target_admissions = 0
        self._rows = {}
        self._current = None
        self._pending = None
        self._transition = None
        self._active = None
        self._unresolved = {}
        self._stage = None
        self._reserve_diagnostic = None

    def _record(self, request, *, span=None, scope=None, used=None):
        return dict(
            at=[self.batch_sequence, self._rows[id(request)]], rid=request.rid,
            target=self.by_rid[request.rid],
            generation=None if self._transition is None else self._transition.generation,
            span=span, scope=scope, used=used, decision=None,
        )

    def begin_batch(self, requests):
        self.batch_sequence += 1
        self._current = self._pending = None
        self._transition = None
        self._active = None
        self._unresolved = {}
        self.stage("get_state_transition")
        self._rows = {}
        for row, request in enumerate(requests):
            custom = request.sampling_params.custom_params
            if isinstance(custom, dict) and custom.get("lifecycle_control"):
                continue
            self.admission_rids.append(request.rid)
            self.admissions_by_rid.setdefault(request.rid, []).append([self.batch_sequence, row])
            if request.rid in self.by_rid:
                self._rows[id(request)] = row
                self.target_admissions += 1
                record = self._record(request)
                self._unresolved[tuple(record["at"])] = record

    def set_transition(self, transition):
        self._transition = transition
        if transition is None:
            for record in tuple(self._unresolved.values()):
                self.finish(record, "NO_TRANSITION")
        self.stage("configuration")

    def stage(self, name, diagnostic=None):
        self._stage = name
        self._reserve_diagnostic = diagnostic

    def enter_request(self, request):
        self._active = self._record(request) if request.rid in self.by_rid else None
        self.stage("request_metadata")

    def configure(self, chunk, kmax, policy, transition):
        config = dict(chunk=chunk, kmax=kmax, policy=policy,
                      budget=transition.budget, capacity=transition.pool.capacity)
        segments = self.manifest["configuration_segments"]
        if not segments or segments[-1]["config"] != config:
            segments.append(dict(at=self.batch_sequence, config=config))
        if policy != "exact":
            self.errors.append(dict(stage="configuration", exception="non_exact_policy",
                                    target_admissions=self.target_admissions))

    def disabled(self, request):
        self._current = None
        if request.rid in self.by_rid:
            self.finish(self._record(request), "OBS_DISABLED")

    def request(self, request, prefix, end, length, groups, custom, event, catalog, transition):
        self._current = None
        if request.rid not in self.by_rid:
            return
        group, boundary = self.targets[self.by_rid[request.rid]]["route"]
        scope = (int(custom.get("convreplay_online_group") == group)
                 | (2 if event and event.get("producer_group") == group else 0)
                 | (4 if group.startswith("online-frontier-") and group in catalog else 0))
        record = self._record(request, span=[prefix, end, length], scope=scope)
        self._active = record
        if (group, boundary) not in transition.desired:
            self.finish(record, "TARGET_ABSENT")
        else:
            self._current = record

    def route(self, route, used, legacy_used):
        if self._current is None:
            return None
        target = self.targets[self._current["target"]]["route"]
        if tuple(route) != tuple(target):
            return None
        record = dict(self._current, used=used)
        self._pending = record
        self.stage("group")
        return record

    def finish(self, record, code, witness=None):
        decision = dict(code=code)
        if witness:
            decision["witness"] = witness
        self.records.append(dict(record, decision=decision))
        self._unresolved.pop(tuple(record["at"]), None)
        self._pending = None

    def error(self, exception):
        stage = self._stage
        if self._reserve_diagnostic is not None:
            stage += "." + self._reserve_diagnostic.get("stage", "unknown")
        witness = dict(exception=type(exception).__name__, stage=stage,
                       target_admissions=self.target_admissions,
                       unresolved_target_admissions=[dict(at=r["at"], rid=r["rid"], target=r["target"])
                                                     for r in self._unresolved.values()])
        self.errors.append(witness)
        record = self._pending if self._pending is not None else self._active
        if record is not None and tuple(record["at"]) in self._unresolved:
            self.finish(record, "ERROR", witness)

    def completed(self, request):
        custom = request.sampling_params.custom_params
        if not (isinstance(custom, dict) and custom.get("lifecycle_control")):
            self.completed_rids.append(request.rid)

    def snapshot(self, *, payload):
        admitted, completed = Counter(self.admission_rids), Counter(self.completed_rids)
        expected = set(self.expected_rids)
        target_counts = Counter(record["rid"] for record in self.records)
        coverage = dict(
            prepare_count=self.batch_sequence, admission_count=len(self.admission_rids),
            completed_count=len(self.completed_rids), unique_admitted_count=len(admitted),
            unique_completed_count=len(completed), target_admissions=self.target_admissions,
            record_count=len(self.records), dropped=0, error_count=len(self.errors),
            admission_rids=list(self.admission_rids) if payload else [],
            completed_rids=list(self.completed_rids) if payload else [],
            target_record_counts=dict(target_counts),
        )
        if payload:
            expected_target_admissions = {
                (tuple(at), rid) for rid in self.by_rid
                for at in self.admissions_by_rid.get(rid, ())
            }
            actual_target_admissions = {(tuple(record["at"]), record["rid"])
                                        for record in self.records}
            coverage.update(
                missing_admitted_rids=sorted(expected - admitted.keys()),
                missing_completed_rids=sorted(expected - completed.keys()),
                unexpected_admitted_rids=sorted(admitted.keys() - expected),
                unexpected_completed_rids=sorted(completed.keys() - expected),
                duplicate_completed_rids=sorted(rid for rid, count in completed.items() if count != 1),
                admitted_without_completion=sorted(admitted.keys() - completed.keys()),
                completed_without_admission=sorted(completed.keys() - admitted.keys()),
                target_coverage_complete=(not self.errors
                                          and len(self.records) == self.target_admissions
                                          and actual_target_admissions == expected_target_admissions
                                          and all(self.admissions_by_rid.get(rid) and completed[rid] == 1
                                                  for rid in self.by_rid)),
            )
            coverage["workload_complete"] = (
                not self.errors and set(admitted) == set(completed) == expected
                and len(self.completed_rids) == len(expected)
            )
        return deepcopy(dict(
            schema_version=1, mode="targeted", rank=0, enabled=True, observation_rank=0,
            payload_included=payload, manifest=self.manifest, coverage=coverage,
            records=self.records if payload else [], errors=self.errors,
            admissions_by_rid=self.admissions_by_rid if payload else {},
            completed_rids=self.completed_rids if payload else [], dropped=0,
        ))


def disabled_snapshot(mode, rank):
    return dict(schema_version=1, mode="disabled", requested_mode=mode, rank=rank,
                enabled=False, observation_rank=0, payload_included=False, manifest={}, coverage={},
                records=[], admissions_by_rid={}, completed_rids=[], errors=[], dropped=0)


def _provenance(argv):
    root = Path(__file__).resolve().parents[3]
    paths = [Path(__file__), Path(__file__).with_name("launch_state_capture_probe.py")]
    paths += [root / "main_lib/sglang/python/sglang/srt/mem_cache" / name for name in (
        "replayssm_convreplay_runtime.py", "convreplay_plan_transition.py")]
    return dict(argv=list(argv), sources={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                         for path in paths})


def install(base, mode, *, argv=()):
    """Compose with existing control snapshots; never write a second log stream."""
    if mode not in ("off", "targeted"):
        raise ValueError("State capture probe mode must be off or targeted")
    hooks, accounting = base.base.budget.hooks, base.base.budget.accounting
    runtime_cls = hooks.Runtime
    previous = getattr(runtime_cls.__init__, "_state_capture_probe_mode", None)
    if previous is not None:
        if previous != mode:
            raise ValueError("State capture probe mode is already installed")
        return
    stage = ContextVar("state_capture_probe_snapshot_stage", default=None)
    original_init = runtime_cls.__init__

    @functools.wraps(original_init)
    def initialize(runtime, *args, **kwargs):
        original_init(runtime, *args, **kwargs)
        runtime._state_capture_probe = None
        runtime._state_capture_probe_buffer = None
        if mode == "targeted":
            planner = runtime._online_planner
            server_args = runtime.model_runner.server_args
            if (server_args.convreplay_state_capture != "exact"
                    or planner.policy != "unified" or planner.enable_factors
                    or planner.async_planning or planner.global_allocator != "greedy"
                    or planner._unified_planner.config.max_local_budget_state_equivalents not in (4, 272)):
                raise ValueError("targeted probe requires exact synchronous State-only greedy local4/local272")

    initialize._state_capture_probe_mode = mode
    runtime_cls.__init__ = initialize

    if mode == "targeted":
        original_prepare = hooks.Req.init_next_round_input

        @functools.wraps(original_prepare)
        def prepare(request, *args, **kwargs):
            custom = request.sampling_params.custom_params
            command = custom.get("lifecycle_control") if isinstance(custom, dict) else None
            runtime = hooks.RUNTIME
            token = None
            if command in ("start", "stop"):
                token = stage.set(command)
                if command == "start" and hooks.rank() == 0:
                    probe = StateCaptureProbe(manifest=_provenance(argv))
                    runtime._state_capture_probe_buffer = runtime._state_capture_probe = probe
            try:
                return original_prepare(request, *args, **kwargs)
            finally:
                if token is not None:
                    stage.reset(token)
                if command == "stop":
                    runtime._state_capture_probe = None

        hooks.Req.init_next_round_input = prepare
        original_finish = hooks.UnifiedRadixCache.cache_finished_req

        @functools.wraps(original_finish)
        def finish(cache, request, *args, **kwargs):
            result = original_finish(cache, request, *args, **kwargs)
            probe = getattr(hooks.RUNTIME, "_state_capture_probe", None)
            if probe is not None:
                probe.completed(request)
            return result

        hooks.UnifiedRadixCache.cache_finished_req = finish
        original_batch = runtime_cls.prepare_state_only_batch

        @functools.wraps(original_batch)
        def batch(runtime, *args, **kwargs):
            try:
                return original_batch(runtime, *args, **kwargs)
            except Exception as exception:
                probe = getattr(runtime, "_state_capture_probe", None)
                if probe is not None:
                    probe.error(exception)
                raise

        runtime_cls.prepare_state_only_batch = batch

    original_snapshot = accounting.memory_snapshot

    @functools.wraps(original_snapshot)
    def snapshot(runtime, *args, **kwargs):
        result = original_snapshot(runtime, *args, **kwargs)
        probe = getattr(runtime, "_state_capture_probe_buffer", None)
        if mode == "targeted" and hooks.rank() == 0:
            # No measured data is stored inside planner stats: their existing
            # deepcopy also runs at intermediate inventory snapshots.
            if probe is None:
                probe = StateCaptureProbe()
            payload = probe.snapshot(payload=stage.get() == "stop")
        else:
            payload = disabled_snapshot(mode, hooks.rank())
        result["spc_relax"]["state_capture_probe"] = payload
        return result

    accounting.memory_snapshot = snapshot
