"""Bounded CPU mechanism proof; measured costs, synthetic fixed inventory.

This is not a serving benchmark or a replay of historical retirement decisions.
Only the requested fresh results directory is written. No GPU imports are needed.
"""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENGINE = ROOT / "main_lib/sglang/python/sglang"
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
TOKENS = tuple(range(5981))
CUT = 33
PROMPT = 6045
FORECAST_REQUEST_HORIZON = 1

# Import just the CPU mem_cache modules, without sglang's GPU-heavy __init__.
for name, directory in (("sglang", ENGINE), ("sglang.srt", ENGINE / "srt"),
                        ("sglang.srt.mem_cache", ENGINE / "srt/mem_cache")):
    if name not in sys.modules:
        module = ModuleType(name)
        module.__path__ = [str(directory)]
        sys.modules[name] = module

from factor_reclaim_value import (  # noqa: E402
    CostCalibration, FactorReclaimValueAdapter,
)
from sglang.srt.mem_cache.convreplay_demand_posterior import (  # noqa: E402
    DemandPosteriorConfig, build_demand_posterior,
)
from chunk_prefill_cost import ChunkPrefillCost  # noqa: E402
from chunk_restore_cost import ChunkRestoreCost  # noqa: E402
from test_factor_reclaim_value import Store, family, record  # noqa: E402


def defaults():
    with patch.dict(os.environ, {}, clear=True):
        return DemandPosteriorConfig.from_env()


def measured_costs():
    paths = (RESULTS / "chunk_prefill_cost/prefill_cost.json",
             RESULTS / "chunk_restore_cost/restore_cost.json")
    prefill, chain = ChunkPrefillCost(paths[0]), ChunkRestoreCost(paths[1])
    costs = CostCalibration.from_estimator(NS(buckets=()), prefill=prefill, chain=chain)
    return costs, paths


def observed_family(samples=1, *, tokens=TOKENS, endpoint=CUT,
                    prompt=PROMPT, unavailable=0):
    result = family(tokens, ((endpoint, prompt - endpoint, samples),))
    for _ in range(unavailable):
        result.demand_profile.observe(None, prompt)
    result.prompt_lengths = [prompt] * (samples + unavailable)
    return result


def forecast(profile, config, prefix_limit=len(TOKENS), lengths=(PROMPT,)):
    result = build_demand_posterior(profile.snapshot(), prefix_limit,
                                  config=config, prompt_lengths=lengths)
    return dict(rows=list(result.rows), weighted_rows=list(result.weighted_rows),
                report=result.report(), snapshot=asdict(profile.snapshot()))


def evaluate(name, config, costs, families=None, records=None, keep=CUT):
    families = families if families is not None else {"local": observed_family()}
    records = records if records is not None else [record("victim", TOKENS)]
    store = Store(records, families)
    adapter = FactorReclaimValueAdapter(store, costs=costs, demand_config=config)
    adapter.refresh()
    loss = adapter.loss(store.records["victim"], keep)
    witnesses = []
    index = adapter._indices.get("victim")
    if index is not None:
        for row in adapter.snapshot.rows_by_record[index]:
            after = max(min(row.depth, keep), row.alternative_depth)
            skipped = (after == row.depth or after >= row.endpoint
                       or row.ready_source >= row.depth)
            after_ms = None if skipped else (
                row.fallback_ms if after <= row.ready_source else
                adapter._service(costs, row.endpoint + row.suffix, after, row.ready_source))
            raw = (after_ms - row.covered_ms if after_ms is not None
                   and row.covered_ms is not None else None)
            witnesses.append(dict(**asdict(row), after_depth=after,
                                  after_ms=after_ms, raw_delta_ms=raw,
                                  contribution=0.0 if skipped else
                                  row.count * max(0.0, raw) if raw is not None else None))
    prediction = {group: forecast(item.demand_profile, config,
                                  len(item.planning_prefix), item.prompt_lengths)
                  for group, item in families.items()}
    def contributes_to_tail(group):
        prefix = families[group].planning_prefix
        return (len(prefix) > CUT and prefix[:CUT + 1] == list(TOKENS[:CUT + 1]))

    probability_tail = math.fsum(p for item in prediction.values()
                                for e, _, p in item["rows"] if e > CUT)
    weighted_tail = math.fsum(p for item in prediction.values()
                             for e, _, p in item["weighted_rows"] if e > CUT)
    forecast_mass = math.fsum(item["report"]["forecast_mass"] for item in prediction.values())
    per_request_value = loss / forecast_mass if loss is not None and forecast_mass else None
    return dict(name=name, keep_tokens=keep, loss_ms=loss, reason=adapter.last_reason,
                absolute_N_weighted_loss_ms=loss, forecast_mass=forecast_mass,
                cold_tail_probability=probability_tail, cold_tail_weighted_mass=weighted_tail,
                per_forecast_unit_loss_ms=per_request_value,
                per_forecast_request_value_ms=per_request_value,
                fixed_horizon_value_ms=(FORECAST_REQUEST_HORIZON * per_request_value
                                        if per_request_value is not None else None),
                victim_tail_probability=math.fsum(p for group, item in prediction.items()
                                                  if contributes_to_tail(group)
                                                  for e, _, p in item["rows"] if e > CUT),
                forecasts=prediction, witnesses=witnesses, adapter_report=adapter.report())


def run_experiment():
    config = defaults()
    frequency = replace(config, mode="frequency")
    costs, calibration_paths = measured_costs()
    early = evaluate("frequency_shallow_only", frequency, costs)
    posterior = evaluate("posterior_shallow_only", config, costs)
    redundant = evaluate("posterior_fully_redundant", config, costs,
                         records=[record("victim", TOKENS), record("alternate", TOKENS)])
    later = evaluate("posterior_64_shallow_observations", config, costs,
                     families={"local": observed_family(64)})
    unrelated = (*TOKENS[:CUT], *(t + 100000 for t in TOKENS[CUT:]))
    cross = evaluate("posterior_plus_unrelated_group", config, costs,
                     families={"local": observed_family(),
                               "unrelated": observed_family(64, tokens=unrelated)})
    duplicate_nodes = evaluate("posterior_add_redundant_nodes", config, costs,
                              records=[record("victim", TOKENS),
                                       *(record(f"short{i}", TOKENS[:CUT]) for i in range(3))])

    miss_family = observed_family(0)
    miss_family.demand_profile.observe(0, PROMPT)
    miss_family.prompt_lengths = [PROMPT]
    missing_family = observed_family(0, unavailable=1)
    first = evaluate("first_observation_no_hit", config, costs,
                     families={"local": miss_family})
    missing = evaluate("first_observation_unavailable", config, costs,
                       families={"local": missing_family})
    unavailable_added = evaluate("shallow_plus_unavailable", config, costs,
                                families={"local": observed_family(unavailable=8)})
    repeated_miss = observed_family(0)
    for _ in range(9):
        repeated_miss.demand_profile.observe(0, PROMPT)
    repeated_miss.prompt_lengths = [PROMPT] * 9
    misses = evaluate("first_no_hit_then_eight_real_misses", config, costs,
                      families={"local": repeated_miss})
    other_only = evaluate("I2_other_family_only_shared33", config, costs,
                          families={"other": observed_family(tokens=unrelated)},
                          records=[record("victim", TOKENS), record("other", unrelated)])

    # A measured graph-bucket discontinuity gives a negative raw delta.
    clipped = evaluate("measured_negative_delta", frequency, costs, keep=0,
                       families={"local": observed_family(endpoint=16, prompt=49)})
    probes = [early, posterior, redundant, later, cross, duplicate_nodes,
              first, missing, unavailable_added, misses, other_only, clipped]
    checks = dict(
        empirical_shallow_tail_zero=early["loss_ms"] == 0,
        posterior_deep_tail_positive=(posterior["cold_tail_probability"] > 0
                                      and posterior["loss_ms"] is not None
                                      and posterior["loss_ms"] > 0),
        fully_redundant_zero=redundant["loss_ms"] == 0,
        later_shallow_tail_probability_reduced=(later["cold_tail_probability"]
                                               < posterior["cold_tail_probability"]),
        later_shallow_fixed_horizon_value_reduced=(later["fixed_horizon_value_ms"] is not None
                                                  and posterior["fixed_horizon_value_ms"] is not None
                                                  and later["fixed_horizon_value_ms"]
                                                  < posterior["fixed_horizon_value_ms"]),
        shallow_tail_probability_matches_fixed_alpha_law=all(
            math.isclose(item["cold_tail_probability"], config.strength / (count + config.strength))
            and item["forecast_mass"] == count
            for count, item in ((1, posterior), (64, later))),
        unrelated_group_does_not_add_victim_loss=(cross["loss_ms"] == posterior["loss_ms"]),
        redundant_node_count_does_not_scale_prior=(duplicate_nodes["loss_ms"]
                                                  == posterior["loss_ms"]),
        first_no_hit_uses_seed_prior=(first["loss_ms"] is not None and first["loss_ms"] > 0
                                     and first["forecasts"]["local"]["report"]["seed_miss_mass"] == 1),
        unavailable_is_not_miss=(missing["forecasts"]["local"]["report"]["miss_mass"] == 0
                                 and missing["forecasts"]["local"]["report"]["seed_miss_mass"] == 0),
        genuine_misses_reduce_tail=(misses["loss_ms"] is not None and first["loss_ms"] is not None
                                    and misses["loss_ms"] < first["loss_ms"]),
        other_path_prior_cannot_create_victim_unique_depth=other_only["loss_ms"] == 0,
        unavailable_does_not_change_known_value=(unavailable_added["loss_ms"]
                                                == posterior["loss_ms"]),
        measured_negative_delta_clipped=(clipped["loss_ms"] == 0 and
                                        any(r["raw_delta_ms"] is not None and
                                            r["raw_delta_ms"] < 0 for r in clipped["witnesses"])),
    )
    prior_audit = []
    empty = observed_family(0).demand_profile
    for positions, length_bins, prefix in ((1, 1, 128), (16, 4, 5981), (32, 8, 5981)):
        tested = replace(config, position_bins=positions, length_bins=length_bins)
        predicted = forecast(empty, tested, prefix, (64, 128, 256, 512, 1024, 6045, 8192))
        prior_audit.append(dict(config=asdict(tested), prefix_limit=prefix, **predicted))
    checks["alpha_total_fixed_across_bins_and_lengths"] = all(
        math.isclose(item["report"]["prior_mass"], config.strength) and
        math.isclose(math.fsum(p for _, _, p in item["rows"]), 1.0) and
        all(0 < e <= item["prefix_limit"] and s >= 0 for e, s, _ in item["rows"])
        for item in prior_audit)
    for item in probes:
        contributions = [r["contribution"] for r in item["witnesses"]]
        checks[f"{item['name']}_row_clipping_sum"] = (
            item["loss_ms"] is None or
            all(v is not None and v >= 0 for v in contributions)
            and math.isclose(item["loss_ms"], math.fsum(contributions), abs_tol=1e-10))

    source_paths = (Path(__file__), HERE / "factor_reclaim_value.py",
                    HERE / "test_factor_reclaim_value.py", HERE / "chunk_prefill_cost.py",
                    HERE / "chunk_restore_cost.py",
                    ENGINE / "srt/mem_cache/convreplay_demand_posterior.py",
                    ENGINE / "srt/mem_cache/convreplay_demand_profile.py", *calibration_paths)
    if (HERE / "test_posterior_reclaim.py").exists():
        source_paths += (HERE / "test_posterior_reclaim.py",)
    return dict(scope="CPU mechanism proof only; no historical trace or E2E claim",
                configuration=asdict(config),
                measurement_contract=dict(
                    forecast_request_horizon=FORECAST_REQUEST_HORIZON,
                    acceptance="Same-group per-forecast-request value decreases with concentrated shallow evidence at a fixed horizon.",
                    forecast_mass="Count-scale proxy max(empirical_mass,1), not a probability or a measured future arrival count.",
                    absolute_score="Production N-weighted score is preserved for controlled cross-group comparison; its decline is not an acceptance criterion.",
                    monotonic_mechanism="For this fixed same-group length/cost geometry, per-request cold-tail value = constant*alpha/(N+alpha)."),
                fixed_inventory=dict(token_recipe="tuple(range(5981))", cold_interval=[CUT, len(TOKENS)],
                                     other_path_recipe="same first 33 tokens, then add 100000 to each token",
                                     shallow_endpoint=CUT, prompt_tokens=PROMPT,
                                     ready_states=[], namespace=None, decay=1.0),
                calibration=dict(paths=[str(p) for p in calibration_paths],
                                 provenance=costs.provenance,
                                 prefill_execution=json.loads(calibration_paths[0].read_text())["execution"],
                                 restore_provenance=json.loads(calibration_paths[1].read_text())["provenance"]),
                probes=probes, prior_audit=prior_audit, checks=checks, passed=all(checks.values()),
                absolute_score_observation=dict(
                    early_N=1, later_N=64,
                    early_loss_ms=posterior["absolute_N_weighted_loss_ms"],
                    later_loss_ms=later["absolute_N_weighted_loss_ms"],
                    increased=later["loss_ms"] > posterior["loss_ms"],
                    acceptance_criterion=False),
                review_findings=[
                    dict(severity="measurement_limitation", issue="Cold-tail probability falls but absolute N-weighted score rises",
                         mechanism="weighted prior tail = alpha*N/(N+alpha); forecast_mass=max(empirical_mass,1)",
                         evidence=[posterior["loss_ms"], later["loss_ms"]],
                         implication="Forecast mass is a count-scale proxy, not probability; confidence decay is assessed at a fixed request horizon."),
                    dict(severity="coverage_limit", issue="Prior support follows each observer family's token path",
                         evidence=other_only["loss_ms"],
                         implication="Shared depth33 from another family cannot establish demand on the victim's unique tail."),
                    dict(severity="semantic_assumption", issue="The first-arrival no-hit is exempted as seed censoring",
                         implication="This assumes the first miss is structural; unavailable remains distinct metadata but uses the same positive prior with fixed lengths."),
                ],
                limitations=["Synthetic host geometry cannot prove live tree route reachability.",
                             "Absolute N-weighted loss rises as forecast count scale grows; fixed-horizon value decline does not imply absolute score decline.",
                             "Costs reuse standalone B1 prefill and single-rank TP4 restore surrogate measurements.",
                             "No end-to-end latency, GPU execution, wallclock overhead or policy ranking measured.",
                             "SPC State-only and previous Deferix performance controls are not measured here."],
                source_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="demand_posterior_minimal_r1")
    args = parser.parse_args()
    if Path(args.tag).is_absolute() or any(p in (".", "..") for p in Path(args.tag).parts):
        parser.error("tag must name a fresh directory within .62 results")
    output = RESULTS / args.tag
    if not output.resolve().is_relative_to(RESULTS.resolve()) or output.resolve() == RESULTS.resolve():
        parser.error("tag must stay within .62 results and cannot name its root")
    output.mkdir(exist_ok=False)
    result = run_experiment()
    result["command"] = "PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' " + " ".join(
        [sys.executable, *sys.argv])
    with (output / "summary.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for item in result["probes"]:
        print(item["name"], "absolute_N_weighted_loss_ms=", item["absolute_N_weighted_loss_ms"],
              "per_forecast_request_value_ms=", item["per_forecast_request_value_ms"],
              "forecast_mass=", item["forecast_mass"],
              "tail_p=", item["cold_tail_probability"],
              "tail_weight=", item["cold_tail_weighted_mass"], "reason=", item["reason"])
    for name, passed in result["checks"].items():
        print("PASS" if passed else "FAIL", name)
    print("result:", output / "summary.json")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
