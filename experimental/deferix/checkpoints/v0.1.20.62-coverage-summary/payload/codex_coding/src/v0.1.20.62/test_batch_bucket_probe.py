"""Small CPU contracts for the paired snapshot and trace accounting helpers."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch
import batch_bucket_probe as probe
import run_batch_bucket_probe as driver
from batch_bucket_contract import MODES, ORDERS, REPEATS, WARMUPS, validate_samples


class SamplingTests(unittest.TestCase):
    def report(self,repeats):
        return dict(rounds=len(ORDERS),repeats_per_mode_per_round=repeats,
            rows=[dict(mode=mode,round=round_id,repeat=repeat)
                  for round_id,order in enumerate(ORDERS)
                  for mode in order for repeat in range(repeats)])

    def test_three_timed_samples_per_mode_with_rotating_order(self):
        report=self.report(REPEATS)
        validate_samples(report)
        self.assertEqual(WARMUPS,2)
        self.assertEqual(len(report["rows"]),9)
        for mode in MODES:
            self.assertEqual(sum(row["mode"]==mode for row in report["rows"]),3)
            self.assertEqual({order.index(mode) for order in ORDERS},{0,1,2})

    def test_historical_fifteen_sample_contract_remains_valid(self):
        report=self.report(5)
        validate_samples(report)
        self.assertEqual(len(report["rows"]),45)

    def test_missing_or_duplicate_samples_are_rejected(self):
        report=self.report(REPEATS)
        report["rows"].pop()
        with self.assertRaises(AssertionError):
            validate_samples(report)
        report=self.report(REPEATS)
        report["rows"][-1]=report["rows"][0].copy()
        with self.assertRaises(AssertionError):
            validate_samples(report)

    def test_summary_uses_recorded_counts_for_new_and_historical_runs(self):
        for repeats in (1,5):
            with self.subTest(repeats=repeats),tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp)
                (base/"configuration.json").write_text("{}")
                report=self.report(repeats)
                for row in report["rows"]:
                    row.update({key:1.0 for key in (
                        "cpu_submit_ms","submit_wall_ms","gpu_stream_ms","forward_wall_ms")})
                report.update(batch=1,tokens=5981,lengths=[5981],prefixes=[0],rids=["test"],
                    correctness={mode:{} for mode in MODES},
                    kernel_profiles={mode:dict(kernel_busy_union_ms=1.0) for mode in MODES},
                    native_eager_capture_check={},capture_stats=[])
                for case in driver.CASES:
                    folder=base/case/"state_plain"
                    folder.mkdir(parents=True)
                    for rank in range(4):
                        (folder/f"probe_rank{rank}.json").write_text(json.dumps(report))
                driver.summarize(base)
                summary=json.loads((base/"analysis/summary.json").read_text())
                for case in summary["cases"].values():
                    self.assertEqual({m["samples"] for m in case["modes"].values()},{3*repeats})


class SnapshotTests(unittest.TestCase):
    def test_factor_diagnostic_reports_first_different_layer(self):
        reference={key:torch.ones(2,3,4) for key in ("factor_raw","factor_g","factor_beta")}
        actual={key:value.clone() for key,value in reference.items()}
        self.assertIsNone(probe.factor_layer_errors(actual,reference)["first_different_gdn_layer"])
        actual["factor_g"][0,1,2]+=0.5
        actual["factor_raw"][0,2,1]+=1
        result=probe.factor_layer_errors(actual,reference)
        self.assertEqual(result["first_different_gdn_layer"],1)
        self.assertEqual([row["exact_equal"] for row in result["layers"]],[True,False,False])
        self.assertEqual(result["layers"][1]["errors"]["factor_g"]["max_abs"],0.5)

    def test_restores_all_cache_views_and_nan_bits_without_replacing_storage(self):
        state=torch.arange(32,dtype=torch.float32).reshape(2,2,2,4)
        state[0,0,0,0]=float("nan")
        cache=NS(temporal=state,conv=[torch.ones(2,2,3,2)])
        kv=NS(is_quantized_kv_cache=False,use_hnd=False,k_buffer=[torch.randn(10,2,4)],v_buffer=[torch.randn(10,2,4)])
        req=NS(mamba_pool=NS(mamba_cache=cache),req_to_token=torch.arange(20).reshape(2,10))
        runner=NS(req_to_token_pool=req,token_to_kv_pool=NS(full_kv_pool=kv))
        store=NS(raw=torch.randn(4,2,3,16),g=torch.randn(4,2,1,16),beta=torch.randn(4,2,1,16),
                 slots=torch.arange(16),gate_slots=torch.arange(16))
        snap=probe.CacheSnapshot(runner,store)
        pointers=[value.data_ptr() for _,value,_ in snap.items]
        for _,value,_ in snap.items:
            value.zero_()
        self.assertFalse(snap.equal())
        snap.restore()
        self.assertTrue(snap.equal())
        self.assertEqual(pointers,[v.data_ptr() for _,v,_ in snap.items])

    def test_batch_clone_has_independent_tensors_and_forces_metadata_replan(self):
        source=NS(input_ids=torch.tensor([1,2]),rids=["r"],forward_metadata_ready=True,
                  nested={"x":torch.tensor([5])})
        copied=probe.clone_batch(source)
        copied.input_ids.zero_()
        copied.nested["x"].zero_()
        copied.rids.append("b")
        self.assertEqual(source.input_ids.tolist(),[1,2])
        self.assertEqual(source.nested["x"].tolist(),[5])
        self.assertEqual(source.rids,["r"])
        self.assertFalse(copied.forward_metadata_ready)

    def test_kernel_busy_union_does_not_double_count_overlapping_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"trace.json"
            path.write_text(json.dumps(dict(traceEvents=[dict(cat="kernel",ph="X",ts=0,dur=1000),
                dict(cat="kernel",ph="X",ts=500,dur=100),dict(cat="kernel",ph="X",ts=1500,dur=500)])))
            result=probe.kernel_trace_summary(path)
            self.assertEqual(result["summed_kernel_ms"],1.6)
            self.assertEqual(result["kernel_busy_union_ms"],1.5)
            self.assertEqual(result["first_to_last_kernel_ms"],2.0)


if __name__=="__main__":
    unittest.main()
