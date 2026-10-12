"""CPU contract checks for the graph-only serving comparison."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_prefill8192_serving as trial
from launch_reclaim_strategy_confirmation import parse_experiment


class ContractTests(unittest.TestCase):
    def test_only_graph_cap_and_port_change(self):
        old=trial.read(trial.HISTORY/"configuration.json")
        normalized=[]
        self.assertEqual([l["graph_cap"] for l in trial.lanes()],[4096,8192,8192,4096])
        for lane in trial.lanes():
            receipt=trial.template(old,{},lane)
            policy,args=parse_experiment(receipt["argv"][2:])
            self.assertEqual(policy,"tail8")
            index=args.index("--cuda-graph-bs-prefill")
            self.assertEqual(max(map(int,args[index+1:])),lane["graph_cap"])
            argv=receipt["argv"]
            argv[argv.index("--port")+1]="PORT"
            argv[argv.index("--prefill-graph-cap")+1]="CAP"
            if lane["graph_cap"]==8192:
                begin=argv.index("--cuda-graph-bs-prefill")
                argv.pop(argv.index("8192",begin))
            normalized.append(receipt)
        self.assertTrue(all(x==normalized[0] for x in normalized))

    def test_freeze_and_drift_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"frozen"
            trial.prepare(base)
            config,_,_=trial.verify(base)
            original=trial.read
            for key,value in (("rate",32),("serial_order",[]),("engine_tracked_diff_sha256","wrong")):
                changed=deepcopy(config)
                changed[key]=value
                with patch.object(trial,"read",side_effect=lambda p: changed if p==base/"configuration.json" else original(p)):
                    with self.assertRaises(AssertionError):
                        trial.verify(base)
            with self.assertRaises(FileExistsError):
                trial.prepare(base)

    def test_real_historical_large_batches_are_eager(self):
        base=trial.HISTORY
        config=trial.read(base/"configuration.json")
        jobs=trial.read(Path(config["input"]))["jobs"]
        offsets=trial.read(base/"arrival_contract.json")["offsets"]
        lane=dict(arm="full_factor_stability_1_tail8",policy="tail8",round=1,graph_cap=4096)
        checked=trial.validate_lane(base,config,lane,jobs,offsets)
        self.assertTrue(checked["large_batches"])
        self.assertTrue(all(not b["graph"] for b in checked["large_batches"]))
        lane["graph_cap"]=8192
        with self.assertRaises(AssertionError):
            trial.validate_lane(base,config,lane,jobs,offsets)


if __name__=="__main__":
    unittest.main()
