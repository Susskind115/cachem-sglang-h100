"""Check fixed-cost arithmetic, sharing cardinality, and finite support."""

import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"codex_coding/results/v0.1.20.60/factor_bucket_breakeven_20260926_interleaved"


def main():
    data=json.loads((OUT/"sweep.json").read_text())
    keys=("width","batch","suffix","sharing","baseline","length","restore_fixed_ms","reuse_batches")
    index={tuple(r[k] for k in keys):r for r in data}
    assert len(index)==len(data)
    fixed_cost_checks=sharing_checks=plateau_checks=0
    for row in data:
        expected=row["gross_forward_saved_ms"]-row["restore_fixed_ms"]*row["mean_restore_calls"]
        groups=row["batch"] if row["sharing"]=="dense_distinct_groups" else 1
        expected-=groups/row["reuse_batches"]
        assert math.isclose(expected,row["net_saved_ms"],abs_tol=1e-9)
        fixed_cost_checks+=1
        width,batch,length=row["width"],row["batch"],row["length"]
        if row["sharing"]=="same_endpoint":
            assert row["mean_restore_calls"]==1
        elif row["sharing"]=="dense_distinct_groups":
            assert row["mean_restore_calls"]==batch
        else:
            distinct=min(length,width)
            expected=(distinct-1)*(1-(1-1/width)**batch)+1-((distinct-1)/width)**batch
            assert abs(expected-row["mean_restore_calls"])<.1,(row,expected)
        sharing_checks+=1
        last=16*math.ceil(width/16)
        if length>last and row["baseline"]!="matched_memory":
            key=tuple(last if k=="length" else row[k] for k in keys)
            assert math.isclose(row["net_saved_ms"],index[key]["net_saved_ms"],abs_tol=1e-9)
            plateau_checks+=1
    report=dict(fixed_cost_checks=fixed_cost_checks,sharing_checks=sharing_checks,
        finite_support_plateau_checks=plateau_checks,
        exact_vs_mc="Shared endpoints and B=1 use exact discrete sums; dense cases use common random batches",
        passed=True)
    (OUT/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
