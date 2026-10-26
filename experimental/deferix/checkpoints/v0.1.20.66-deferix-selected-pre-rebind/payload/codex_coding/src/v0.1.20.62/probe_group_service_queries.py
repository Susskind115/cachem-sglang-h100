"""Count exact native service inputs without replacing guarded functions."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import profile_factor_dynamic as profile
from factor_reclaim_value import FactorReclaimValueAdapter
from reclaim_group_reuse import calculate_group_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CPU only")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    bench = profile.benchmark
    bench.transaction.fixtures.torch.set_num_threads(1)
    fixture = profile.new_fixture(bench.Config())
    counts = {"group_rows": Counter(), "other": Counter()}
    code = FactorReclaimValueAdapter._service.__code__
    group_code = calculate_group_rows.__code__

    def observe(frame, event, arg):
        if event == "call" and frame.f_code is code:
            values = frame.f_locals
            key = (id(values["costs"]), values["total"], values["coverage"], values["source"])
            origin = "group_rows" if frame.f_back.f_code is group_code else "other"
            counts[origin][key] += 1

    before = bench.transaction.provenance()
    try:
        sys.setprofile(observe)
        try:
            geometry = bench.execute(fixture, "S", bench.Config())
        finally:
            sys.setprofile(None)
        receipt = bench.digest(bench.receipt(fixture, geometry, "S"))
        after = bench.transaction.provenance()
        # Lazy imports may add files; existing loaded sources cannot change.
        for path, digest in before["sources_sha256"].items():
            assert after["sources_sha256"].get(path) == digest
        result = dict(status="complete", scenario="fixed S diagnostic only",
                      receipt_sha256=receipt, provenance=after,
                      groups={name: dict(calls=sum(rows.values()), unique=len(rows),
                          inputs=[dict(total=key[1], coverage=key[2], source=key[3], calls=n)
                                  for key, n in rows.items()]) for name, rows in counts.items()},
                      timing_claim=False)
        profile.write(args.output_dir / "queries.json", result)
        print(json.dumps({name: {k: v for k, v in row.items() if k != "inputs"}
                          for name, row in result["groups"].items()}))
    finally:
        bench.support.cleanup(fixture)


if __name__ == "__main__":
    main()
