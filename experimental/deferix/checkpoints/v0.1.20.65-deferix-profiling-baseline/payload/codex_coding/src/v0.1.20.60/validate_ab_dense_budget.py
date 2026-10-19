"""Independent enumeration of A-preserving layouts and scalar request costs."""

from itertools import combinations, product
import json

from plan_ab_dense_budget import Costs, FIXTURE, OUT, local_menu, resume
from sglang.srt.mem_cache.convreplay_unified_value import FactorCandidate


def main():
    report = json.loads((OUT/"planning.json").read_text())
    jobs = json.loads(FIXTURE.read_text())["jobs"]
    costs = Costs()
    checks = []
    for budget in ("16", "10"):
        for group, a in report["budgets"][budget]["A"].items():
            rows = [r for r in jobs if r["group"] == group]
            sites = tuple(report["sites"][group])
            menu, _ = local_menu(rows, sites, costs, mandatory=tuple(a["states"]))
            oracle = {}
            candidates = 0
            for count in range(len(sites)+1):
                for states in combinations(sites,count):
                    domains = []
                    for i, source in enumerate(states):
                        stop = states[i+1] if i+1<len(states) else 1008
                        domains.append(range((stop-source)//16+1))
                    for lengths in product(*domains):
                        factors = tuple(FactorCandidate(s,s+16*p,p,()) for s,p in zip(states,lengths) if p)
                        units = 8*len(states)+sum(lengths)
                        if units>32 or any(s not in states and not any(f.source<=s<=f.stop for f in factors) for s in a["states"]):
                            continue
                        cost = 2*len(states)+.15*sum(lengths)
                        for row in rows:
                            target, distance = resume(states,factors,row["endpoint"])
                            cost += costs.prefill(len(row["tokens"])-target)+(costs.restore(distance) if distance else 0)
                        oracle[units] = min(oracle.get(units,float("inf")),cost)
                        candidates += 1
            assert set(oracle) == {o.resource_eighths for o in menu}
            assert all(abs(o.score_ms-oracle[o.resource_eighths])<1e-7 for o in menu)
            checks.append(dict(budget=budget,group=group,enumerated=candidates,occupancies=len(oracle)))
    output = dict(status="completed", checks=checks, limits="Exact for the supplied useful A/B sites and additive mature B=1 costs, not all online cache layouts.")
    (OUT/"validation.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
