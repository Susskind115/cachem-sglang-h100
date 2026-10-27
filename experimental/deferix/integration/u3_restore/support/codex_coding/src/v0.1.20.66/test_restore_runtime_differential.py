"""U3: real legacy FullFactor host restoration through old/new runtime entries.

Run from the project root (native sglang_uint32 compilation needs ninja):
CUDA_VISIBLE_DEVICES='' SGLANG_CONVREPLAY_IDENTITY_MODE=sglang_uint32 \
  PATH=/home/wuhang/miniconda3/envs/cachem/bin:$PATH \
  python -B codex_coding/src/v0.1.20.66/test_restore_runtime_differential.py -v

State pools, transitions, FullFactor source selection/promotion and releases are
real. Arithmetic, streams and transfers use the existing .65 CPU fixture stubs.
This does not cover selected native information end to end, GPU execution,
asynchronous lifetime safety, or performance. No timing experiment is run.
"""

import ast
import copy
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from types import MethodType
import unittest

ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "main_lib/sglang"
BASE = "2a1466ad0"
RUNTIME = "python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"
LAUNCHER = ("experimental/deferix/integration/u2_leases/support/"
            "codex_coding/src/v0.1.20.61/launch_full_factor.py")
sys.path.insert(0, str(ROOT / "codex_coding/src/v0.1.20.65"))

from test_lease_entry_contract import functions, methods


class RestoreRuntimeDifferential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise RuntimeError("Run with CUDA_VISIBLE_DEVICES=''; CPU only")
        import test_restore_identity_reuse as fixture
        from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode
        if prefix_identity_mode() != "sglang_uint32":
            raise RuntimeError("Require the native sglang_uint32 identity mode")
        cls.fixture = fixture
        old_source = subprocess.run(
            ["git", "show", f"{BASE}:{RUNTIME}"], cwd=CORE,
            check=True, capture_output=True, text=True,
        ).stdout
        cls.old_nodes = methods(old_source, ("restore",))
        cls.new_nodes = methods((CORE / RUNTIME).read_text(),
                                ("restore", "_restore_runtime_batch"))
        tree = ast.parse((CORE / LAUNCHER).read_text())
        cls.wrappers = [node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "restore"]
        if len(cls.wrappers) != 1:
            raise AssertionError("Expected exactly one U2 restore wrapper")

    def test_original_runtime_body_preserved(self):
        old = copy.deepcopy(self.old_nodes["restore"])
        old.name = "_restore_runtime_batch"
        self.assertEqual(ast.dump(old),
                         ast.dump(self.new_nodes["_restore_runtime_batch"]))

    def run_path(self, variant, *, fail=False):
        api = self.fixture
        fixture = api.build_restore_fixture(length=4096)
        self.addCleanup(api.cleanup_restore, fixture)
        runtime, batch = fixture.runtime, fixture.batch
        runtime._full_factor_store = fixture.cache
        batch.batch_size = len(batch.rids)
        batch.convreplay_profile_restore = False
        for name in ("mamba_track_indices", "mamba_recovery_state_indices",
                     "mamba_cow_src_indices", "mamba_cow_dst_indices"):
            setattr(batch, name, None)
        namespace = dict(vars(sys.modules[type(runtime).__module__]))
        if variant == "old":
            original = functions(self.old_nodes.values(), namespace)["restore"]
            wrapper_ns = dict(namespace, STORE=fixture.cache,
                              restore_original=original, ExitStack=ExitStack,
                              copy=copy)
            entry = functions(self.wrappers, wrapper_ns)["restore"]
        else:
            compiled = functions(self.new_nodes.values(), namespace)
            entry = compiled["restore"]
            runtime._restore_runtime_batch = MethodType(
                compiled["_restore_runtime_batch"], runtime)
        runtime.restore = MethodType(entry, runtime)

        releases, fallback = [], []
        release = runtime.release_route_lease
        restore_impl = runtime._restore_impl

        def release_observed(rid):
            releases.append(rid)
            return release(rid)

        def fallback_observed(view):
            # The wrapper's reader ExitStack must drain before fallback.
            self.assertEqual(runtime.materialized_state_pool.ref_counts(
                fixture.transition.entries[fixture.source_route].ref)[1], 0)
            fallback.append((tuple(view.convreplay_restore_endpoints),
                             tuple(view.convreplay_restore_groups)))
            return restore_impl(view)

        runtime.release_route_lease = release_observed
        runtime._restore_impl = fallback_observed
        if fail:
            recover = fixture.kernel.restore

            def fail_after_promotion(temporal, conv, slots):
                result = recover(temporal, conv, slots)
                if len(fixture.kernel.calls) == 2:
                    raise RuntimeError("U3 failure after promotion")
                return result

            fixture.kernel.restore = fail_after_promotion

        error = None
        with api.support._device_submission():
            for rid, endpoint in zip(batch.rids, batch.convreplay_restore_endpoints):
                self.assertTrue(fixture.cache.acquire(rid, fixture.record.group, endpoint))
            try:
                runtime.restore(batch)
            except RuntimeError as exc:
                error = (type(exc).__name__, str(exc))
            if not fail:
                for ticket in tuple(fixture.transition.entries.values()):
                    if ticket.phase == "captured":
                        self.assertTrue(fixture.transition.publish(ticket))

        # Take the receipt before fixture cleanup can hide leaked request readers.
        receipt = api.receipt_restore(fixture)
        receipt.update(error=error, releases=releases, fallback=fallback,
                       batch_metadata=(batch.convreplay_restore_endpoints,
                                       batch.convreplay_restore_groups))
        self.assertEqual(error, ("RuntimeError", "U3 failure after promotion")
                         if fail else None)
        self.assertEqual(receipt["readers"], 0)
        self.assertEqual(receipt["leases"], [])
        self.assertEqual(releases, batch.rids)
        self.assertEqual(receipt["batch_metadata"], (None, None))
        self.assertTrue(receipt["traces"])
        self.assertEqual(receipt["traces"][0][3:5], (1024, fixture.source_route))
        self.assertTrue(receipt["traces"][0][5], "Must actually attempt promotion")
        self.assertEqual(len(receipt["states"]), 2)
        for state in receipt["states"]:
            self.assertEqual(state[6][1], 0, "State reader leaked before cleanup")
            self.assertEqual(state[2], "captured" if fail and state[0] !=
                             fixture.source_route else "ready")
        self.assertEqual(fallback, [] if fail else [
            ((None, None), (fixture.record.group, fixture.record.group))])
        destination = runtime.model_runner.req_to_token_pool.mamba_pool.mamba_cache
        for target in (destination.temporal, destination.conv[0]):
            self.assertTrue(api.torch.all(target[:, :2] == (0 if fail else 4096)))
        api.cleanup_restore(fixture)
        return receipt

    def compare(self, *, fail):
        old = self.run_path("old", fail=fail)
        new = self.run_path("new", fail=fail)
        print(json.dumps({"case": "failure_cleanup" if fail else "promotion",
                          "old": old, "new": new}, sort_keys=True), flush=True)
        self.assertEqual(old, new)

    def test_real_fullfactor_ready_and_promotion(self):
        self.compare(fail=False)

    def test_real_fullfactor_failure_reader_cleanup(self):
        self.compare(fail=True)


if __name__ == "__main__":
    unittest.main()
