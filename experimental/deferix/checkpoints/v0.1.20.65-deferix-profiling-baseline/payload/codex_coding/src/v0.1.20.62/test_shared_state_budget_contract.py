"""CPU fixtures run the real prepare chain; never prepare production data or launch."""

import asyncio
from contextlib import ExitStack, contextmanager, redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import run_shared_state_budget as target


class SharedBudgetContract(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(subprocess, "Popen", side_effect=AssertionError("No services")))
        self.stack.enter_context(patch.object(target.guard, "resource_snapshot",
                                             side_effect=AssertionError("No GPU queries")))
        self.stack.enter_context(patch.object(signal, "signal"))
        self.stack.enter_context(redirect_stdout(io.StringIO()))

    @contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory(prefix="shared-budget-cpu-", dir=target.BASE) as directory:
            root = Path(directory)
            here = root / "codex_coding/src/v0.1.20.62"
            here.mkdir(parents=True)
            for name in target.SOURCES:
                (here / name).write_text("# Synthetic archive fixture.\n")
            engine = root / "main_lib/sglang/python/core.py"
            engine.parent.mkdir(parents=True)
            engine.write_text("# Synthetic engine.\n")
            source = root / "input/workload.json"
            source.parent.mkdir()
            target.driver.save(source, dict(jobs=[dict(index=i) for i in range(132)]))
            target.driver.save(source.with_name("manifest.json"), dict(fixture=True))
            for path in (root / "prefill.json", root / "restore.json",
                         root / "codex_coding/results/v0.1.20.60/ab_skeleton_budget_serving/planning_fast.json",
                         root / "codex_coding/results/v0.1.20.62/factor_aware_planner/recovery_cost.json"):
                path.parent.mkdir(parents=True, exist_ok=True)
                target.driver.save(path, dict(fixture=True))
            templates = {}
            for method in ("spc_state_only", "full_factor"):
                full = method == "full_factor"
                flags = {
                    "--model-path": "/home/wuhang/models/Qwen3.5-35B-A3B", "--tp-size": "4",
                    "--random-seed": "42", "--max-total-tokens": "524288",
                    "--chunked-prefill-size": "8192", "--max-prefill-tokens": "8192",
                    "--convreplay-online-cache-budget": "16" if full else "528",
                    "--convreplay-materialized-state-capacity": "16" if full else "528",
                    "--convreplay-online-global-allocator": "dp" if full else "greedy",
                    "--convreplay-online-refresh-interval": "8",
                    "--convreplay-online-refresh-warmup-requests": "8" if full else "1",
                    "--convreplay-factor-pool-pages": "4096",
                }
                argv = ["fixture-python", "fixture-launcher"]
                for flag, value in flags.items():
                    argv.extend([flag, value])
                if not full:
                    argv.extend(["--cuda-graph-bs-prefill", *map(str, target.guard.BUCKETS)])
                argv.extend(["--disable-overlap-schedule", "--skip-server-warmup",
                             "--convreplay-online-state-only"])
                if full:
                    argv.extend(["--convreplay-state-capture", "leftsnap",
                                 "--convreplay-full-factor-token-capacity", "65536",
                                 "--convreplay-online-ab-cost-path", str(root / "prefill.json"),
                                 "--convreplay-online-async-planner", "--reclaim-policy", "tail8",
                                 "--prefill-graph-cap", "8192"])
                templates[method] = dict(argv=argv, environment=dict(
                    CUDA_VISIBLE_DEVICES="4,5,6,7", MEMORY_LOCAL_CAP="4",
                    FULL_FACTOR_CAPACITY="65536", FULL_FACTOR_RECLAIM_MODE="tree",
                    FULL_FACTOR_EVICTION="lru", LIFECYCLE_INSTRUMENT="0",
                    FULL_FACTOR_PROFILE="0", FACTOR_INGRESS_TRACE="0"))
            history = root / "history"
            history.mkdir()
            target.driver.save(history / "configuration.json", dict(
                name="historical", model="Qwen3.5-35B-A3B", tp=4, gpus=[4, 5, 6, 7],
                requests=132, rate=8, arrival_seed=25402, input=str(source),
                input_sha256=target.guard.sha(source), source_hashes={},
                prefill_cost=str(root / "prefill.json"), restore_cost=str(root / "restore.json"),
                warmup_shapes=deepcopy(target.WARMUP), state_equivalent_budget=528,
                launch_templates=templates, methods={
                    "spc_state_only": dict(state_budget=528, factor_capacity=0),
                    "full_factor": dict(state_budget=16, factor_capacity=65536)},
                limits=["Nominal528 State equivalents; historical quota."]))
            target.driver.save(history / "arrival_contract.json", dict(
                input=str(source), rate=8, seed=25402,
                offsets=target.lazy.pressure.serving.baseline.offsets_for(8, 132)))
            reference = root / "reference.json"
            target.driver.save(reference, dict(template=templates["full_factor"]))

            def git(command, **kwargs):
                if command[1] == "ls-files":
                    return "python/core.py\n"
                if command[1] == "rev-parse":
                    return "fixture-head\n"
                if command[1] == "diff":
                    return b"fixture-patch"
                raise AssertionError(command)

            with ExitStack() as stack:
                for module in (target, target.lazy, target.lazy.current, target.driver):
                    stack.enter_context(patch.object(module, "ROOT", root))
                    stack.enter_context(patch.object(module, "HERE", here))
                    stack.enter_context(patch.object(module, "BASE", root / "results"))
                stack.enter_context(patch.object(target.driver, "HISTORY", history))
                stack.enter_context(patch.object(target.lazy.current, "REFERENCE", reference))
                stack.enter_context(patch.object(subprocess, "check_output", side_effect=git))
                yield root, here, source

    def test_real_prepare_all_arms_and_exact_archive(self):
        with self.fixture() as (root, here, source):
            for arm in target.ARMS:
                output = root / arm
                config = target.prepare_trial(output, arm)
                self.assertEqual(target.verify_prepared(output), config)
                self.assertEqual(config["state_planner_budget"], target.ARMS[arm])
                self.assertEqual(config["state_equivalent_budget"], 272)
                self.assertEqual(config["warmup_shapes"], target.WARMUP)
                self.assertNotIn("528", " ".join(config["limits"]))
                self.assertIn(str(here / "test_shared_state_budget_contract.py"), config["source_hashes"])
                self.assertIn(str(source.with_name("manifest.json")), config["source_hashes"])
                for path, digest in config["source_hashes"].items():
                    archived = output / "sources" / Path(path).relative_to(root)
                    self.assertEqual(target.guard.sha(archived), digest)
                    self.assertNotEqual(archived.stat().st_ino, Path(path).stat().st_ino)

    def test_prepare_only_order_hardlinks_and_shared_budget_only(self):
        with self.fixture() as (root, _, source), patch.object(
                target, "execute", side_effect=AssertionError("No execution")):
            target.main(["--tag", "matrix", "--prepare-only"])
            target.main(["--tag", "matrix", "--prepare-only"])
            matrix = target.driver.read(target.BASE / "matrix/matrix.json")
            self.assertEqual([(r["arm"], r["repeat"]) for r in matrix["runs"]], [
                ("spc", 1), ("shared16", 1), ("shared272", 1),
                ("shared272", 2), ("spc", 2), ("shared16", 2),
                ("shared16", 3), ("shared272", 3), ("spc", 3)])
            first, second = [Path(r["path"]) for r in matrix["runs"][:2]]
            relative = Path("sources") / source.relative_to(root)
            self.assertEqual((first / relative).stat().st_ino, (second / relative).stat().st_ino)
            self.assertNotEqual((first / relative).stat().st_ino, source.stat().st_ino)
            a, b = [target.driver.read(Path(matrix["runs"][i]["path"]) / "configuration.json")
                    for i in (1, 2)]
            self.assertEqual(target.control_contract(a), target.control_contract(b))
            self.assertEqual(a["source_hashes"], b["source_hashes"])

    def test_drift_fails_closed(self):
        for kind in ("source", "input", "manifest", "archive", "config", "arrival", "patch", "warmup"):
            with self.subTest(kind=kind), self.fixture() as (root, here, source):
                output = root / "trial"
                target.prepare_trial(output, "shared272")
                if kind == "warmup":
                    config = target.driver.read(output / "configuration.json")
                    config["warmup_shapes"] = [[1, 1]]
                    target.driver.save(output / "configuration.json", config)
                else:
                    path = {"source": here / target.SOURCES[0], "input": source,
                            "manifest": source.with_name("manifest.json"),
                            "archive": output / "sources" / source.relative_to(root),
                            "config": output / "configuration.json", "arrival": output / "arrival_contract.json",
                            "patch": output / "engine.patch"}[kind]
                    path.write_bytes(path.read_bytes() + b" \n")
                with self.assertRaises((ValueError, RuntimeError)):
                    target.verify_prepared(output)

    def snapshots(self, arm):
        full = arm != "spc"
        budget = target.ARMS[arm]
        rows = {}
        for rank in range(4):
            for edge in ("start", "stop"):
                snap = dict(rank=rank, method="full_factor" if full else "spc_state_only",
                    state_capacity=272, kv_token_capacity=524288, local_state_cap=4,
                    allocator="dp" if full else "greedy", asynchronous=full,
                    planned_states_per_family={"family": [128, 256]},
                    arena=dict(frame_capacity=2176, state_frames=8, reserved_hot_frames=16),
                    budget_accounting=dict(dominant_capacity_state_equivalents=272,
                        state_temporal_bytes_per_slot=100, dominant_capacity_bytes=27200),
                    replay_execution=dict(state_capture="leftsnap" if full else "exact",
                        buckets=list(target.guard.BUCKETS), graph_max_tokens=8192,
                        ar=dict(max_pull_size=33554432), ar_disabled=False, async_planner=full,
                        ab_enabled=full, candidate_maintenance="lazy" if full else "spc",
                        state_planner="linear_hull" if full else "spc",
                        planner_execution="async" if full else "sync", audited=False,
                        linear_state_prior=dict(mode="tail", strength=2.0) if full else None))
                if full:
                    snap.update(shared_storage=dict(same_raw_and_state_storage=True,
                        protected_state_slots=0, total_state_equivalents=272, state_handle_capacity=272,
                        state_planning_budget=budget, factor_page_capacity=2176,
                        ownership=dict(reader_refs=0), capacity_snapshot=dict(config=dict(
                            frame_capacity=2176, state_capacity=272, factor_page_capacity=2176,
                            protected_state_slots=0))), full_factor=dict(capacity_tokens=34816,
                        chunk_continuations=0, tail_reclaim_enabled=True, tail_reclaim_headroom_pages=8,
                        reclaim_selection="sequential", reclaim_context="reuse_candidates_eligible"))
                rows[f"memory_rank{rank}_{edge}.json"] = snap
            if full:
                rows[f"factor_aware_rank{rank}.json"] = dict(accepted=[dict(
                    accepted=True, budget=budget, states={"family": [128, 256]},
                    allocation={"family": dict(states=[128, 256], factors=[], resource_eighths=16)})])
        return rows

    def test_existing_receipts_all_arms(self):
        for arm in target.ARMS:
            with self.subTest(arm=arm):
                rows = self.snapshots(arm)
                with patch.object(target.driver, "read", side_effect=lambda path: deepcopy(rows[path.name])):
                    self.assertEqual(len(target.verify_receipts(Path("/unused"), dict(
                        experiment_arm=arm, state_planner_budget=target.ARMS[arm]))), 4)

    def test_receipt_budget_local_physical_and_worker_failures(self):
        for kind in ("worker_budget", "empty", "worker_local", "worker_total", "resource",
                     "memory_budget", "local", "group", "frames", "handles", "factor", "reader",
                     "prior", "capture", "timer"):
            with self.subTest(kind=kind):
                rows = self.snapshots("shared272")
                snap = rows["memory_rank3_start.json"]
                worker = rows["factor_aware_rank3.json"]["accepted"][0]
                if kind == "worker_budget": worker["budget"] = 16
                elif kind == "empty": rows["factor_aware_rank3.json"]["accepted"] = []
                elif kind == "worker_local": worker["allocation"]["family"]["states"] = list(range(5))
                elif kind == "worker_total":
                    states = {str(i): list(range(4)) for i in range(69)}
                    worker.update(states=states, allocation={g: dict(states=s, factors=[], resource_eighths=32)
                                                            for g, s in states.items()})
                elif kind == "resource": worker["allocation"]["family"]["resource_eighths"] = 2184
                elif kind == "memory_budget": snap["shared_storage"]["state_planning_budget"] = 16
                elif kind == "local": snap["local_state_cap"] = 272
                elif kind == "group": snap["planned_states_per_family"]["family"] = list(range(5))
                elif kind == "frames": snap["arena"]["frame_capacity"] = 2304
                elif kind == "handles": snap["shared_storage"]["state_handle_capacity"] = 16
                elif kind == "factor": snap["full_factor"]["capacity_tokens"] = 32768
                elif kind == "reader": snap["shared_storage"]["ownership"]["reader_refs"] = 1
                elif kind == "prior": snap["replay_execution"]["linear_state_prior"]["strength"] = 4
                elif kind == "capture": snap["replay_execution"]["state_capture"] = "exact"
                elif kind == "timer": snap["spc_relax"] = {}
                with patch.object(target.driver, "read", side_effect=lambda path: deepcopy(rows[path.name])):
                    with self.assertRaises((ValueError, KeyError)):
                        target.verify_receipts(Path("/unused"), dict(
                            experiment_arm="shared272", state_planner_budget=272))

    def test_existing_outputs_preserved_and_matrix_drift_rejected(self):
        with self.fixture() as (root, _, _):
            output = root / "matrix"
            trial = Path(target.planned_runs(output)[0]["path"])
            trial.mkdir()
            with self.assertRaisesRegex(ValueError, "retained"):
                target.prepare_matrix(output)
            self.assertFalse(output.exists())
        for kind in ("results", "status", "log", "order", "matrix", "control"):
            with self.subTest(kind=kind), self.fixture():
                output = target.BASE / "matrix"
                matrix = target.prepare_matrix(output)
                trial = Path(matrix["runs"][0]["path"])
                if kind == "results": (trial / "rate8").mkdir()
                elif kind == "status": target.driver.save(trial / "status.json", dict(status="complete"))
                elif kind == "log": (output / "spc_r1.log").write_text("retain\n")
                elif kind == "order": matrix["runs"].reverse()
                elif kind == "matrix": matrix["kv_tokens"] = 123
                else:
                    config = target.driver.read(Path(matrix["runs"][2]["path"]) / "configuration.json")
                    config["launch_templates"]["full_factor"]["environment"]["EXTRA_CONTROL"] = "1"
                    target.driver.save(Path(matrix["runs"][2]["path"]) / "configuration.json", config)
                with self.assertRaises(ValueError): target.verify_matrix_prepared(output, matrix)

    def test_child_reuses_lazy_child_and_does_not_complete_on_bad_receipt(self):
        with self.fixture() as (root, _, _):
            output = root / "trial"
            target.prepare_trial(output, "shared272")
            async def inherited(path, method, repeat):
                self.assertEqual((method, repeat), ("full_factor", 1))
            with patch.object(target.lazy, "child", side_effect=inherited) as child, patch.object(
                    target, "verify_receipts", side_effect=ValueError("bad receipt")):
                with self.assertRaisesRegex(ValueError, "bad receipt"):
                    asyncio.run(target.run_trial(output, "shared272", 272))
            child.assert_awaited_once()
            self.assertEqual(target.driver.read(output / "status.json")["status"], "failed")

    def test_duplicate_child_preserves_existing_status(self):
        with self.fixture() as (root, _, _):
            output = root / "trial"
            target.prepare_trial(output, "shared272")
            status = dict(status="complete", completed=[dict(retained=True)])
            target.driver.save(output / "status.json", status)
            with patch.object(target.lazy, "child") as child:
                with self.assertRaisesRegex(ValueError, "Existing trial/results retained"):
                    asyncio.run(target.run_trial(output, "shared272", 272))
            child.assert_not_called()
            self.assertEqual(target.driver.read(output / "status.json"), status)

    def test_child_success_and_actual_launch_warmup_drift(self):
        for kind in ("valid", "launch", "warmup", "sources"):
            with self.subTest(kind=kind), self.fixture() as (root, _, _):
                output = root / "trial"
                config = target.prepare_trial(output, "shared272")
                async def inherited(path, method, repeat):
                    folder = path / "rate8/full_factor_r1"
                    lane = folder / "state_plain"
                    lane.mkdir(parents=True)
                    for name, row in self.snapshots("shared272").items():
                        target.driver.save(lane / name, row)
                    launch = deepcopy(config["launch_templates"][method])
                    launch["experiment_sources"] = config["source_hashes"]
                    warmup = dict(shapes=target.WARMUP, rows=[{}] * 9,
                                  cache_flush_follows=True, observation_disabled=True)
                    if kind == "launch": launch["environment"]["MEMORY_LOCAL_CAP"] = "272"
                    elif kind == "warmup": warmup["cache_flush_follows"] = False
                    elif kind == "sources": launch["experiment_sources"] = {}
                    (lane / "server").mkdir()
                    target.driver.save(lane / "server/launch.json", launch)
                    target.driver.save(folder / "execution_warmup.json", warmup)
                    target.driver.save(folder / "validation.json", dict(status="passed", metrics={}))
                with patch.object(target.lazy, "child", side_effect=inherited):
                    if kind == "valid":
                        asyncio.run(target.run_trial(output, "shared272", 272))
                    else:
                        with self.assertRaises(ValueError):
                            asyncio.run(target.run_trial(output, "shared272", 272))
                self.assertEqual(target.driver.read(output / "status.json")["status"],
                                 "complete" if kind == "valid" else "failed")

    def test_owned_cleanup_first_failure_and_explicit_budget(self):
        with self.fixture():
            output = target.BASE / "matrix"
            matrix = target.prepare_matrix(output)
            with patch.object(target.guard, "resource_snapshot", return_value={}), patch.object(
                    target.guard, "require_idle"), patch.object(target.guard, "run_owned_child", return_value=7) as child:
                with self.assertRaisesRegex(ValueError, "failed: 7"):
                    target.execute(output, matrix)
            self.assertEqual(child.call_count, 1)
            self.assertEqual(target.guard.value(child.call_args.args[0], "--state-planner-budget"), "272")
            self.assertEqual(target.driver.read(output / "status.json")["status"], "failed")

    def test_nine_serial_children_and_no_rerun(self):
        with self.fixture():
            output = target.BASE / "matrix"
            matrix = target.prepare_matrix(output)
            seen = []
            def child(command, stream):
                trial = output.parent / target.guard.value(command, "--tag")
                config = target.driver.read(trial / "configuration.json")
                arm = config["experiment_arm"]
                self.assertEqual(target.guard.value(command, "--state-planner-budget"), str(target.ARMS[arm]))
                seen.append(arm)
                target.driver.save(trial / "status.json", dict(status="complete", experiment_arm=arm,
                    shared_state_budget_receipts_verified=True,
                    completed=[dict(metrics=dict(ttft_ms=dict(mean=1.0)))]))
                return 0
            with patch.object(target.guard, "resource_snapshot", return_value={}), patch.object(
                    target.guard, "require_idle"), patch.object(target.guard, "run_owned_child", side_effect=child):
                target.main(["--tag", "matrix"])
            self.assertEqual(seen, [r["arm"] for r in matrix["runs"]])
            self.assertEqual(len(target.driver.read(output / "status.json")["completed"]), 9)
            with self.assertRaisesRegex(ValueError, "already executed"):
                target.main(["--tag", "matrix", "--prepare-only"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
