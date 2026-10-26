#!/usr/bin/env python3
"""Audit the historical ToolBench comb artifacts without running a server."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "codex_coding/src/v0.1.20.45"))
from build_toolbench_comb_dataset import (  # noqa: E402
    find_system_end,
    first_sentence,
    normalize_query,
    parse_system,
    render_prompt,
    sha256_bytes,
)

DEFAULT_DATASET = Path(
    "/data-aisoft/zhujianian/Uneed/huggingface_download/toolbench-comb-v1"
)
DEFAULT_WORKLOAD = ROOT / (
    "codex_coding/results/v0.1.20.45/toolbench_comb_serving_20260911/"
    "workload_2to4_w8.json"
)
DEFAULT_ONLINE = [
    ROOT / (
        "codex_coding/results/v0.1.20.45/toolbench_comb_serving_20260911/"
        f"full2to4_b160_{mode}_r{run}/online_r0.json"
    )
    for mode in ("buddy_h16_d0_e16", "no_replan") for run in range(3)
]


def distribution(values: list[int]) -> dict:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty distribution")
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p50": ordered[(len(ordered) - 1) // 2],
        "p90": ordered[(9 * len(ordered) + 9) // 10 - 1],
        "p95": ordered[(95 * len(ordered) + 99) // 100 - 1],
        "max": ordered[-1],
    }


def provenance(source_paths: list[Path], source_group_id: str, questions: list[str], suffix: str):
    outstanding = set(questions)
    answers = {}
    source_system = None
    suffix_origin = None
    for path in source_paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=["id", "conversations"], batch_size=2048):
            for row in batch.to_pylist():
                conv = row["conversations"]
                roles, values = conv["from"], conv["value"]
                if not roles or roles[0] != "system" or "user" not in roles:
                    continue
                system = values[0]
                origin = sha256_bytes(system.encode("utf-8"))[:16]
                if origin == source_group_id:
                    source_system = system
                query = values[roles.index("user")]
                sentence = first_sentence(query)
                if sentence in outstanding:
                    answers[sentence] = {"request_id": str(row["id"]), "group_id": origin}
                    outstanding.remove(sentence)
                if suffix_origin is None and normalize_query(query) == suffix:
                    suffix_origin = {"request_id": str(row["id"]), "group_id": origin}
            if source_system is not None and not outstanding and suffix_origin is not None:
                return source_system, answers, suffix_origin
    if source_system is None or outstanding or suffix_origin is None:
        raise ValueError(f"unmatched source, questions, or suffix: {sorted(outstanding)}")
    return source_system, answers, suffix_origin


def audit_online(paths: list[Path], jobs: list[dict]) -> list[dict]:
    results = []
    for path in paths:
        rows = json.loads(path.read_text())["rows"]
        if len(rows) != len(jobs):
            raise ValueError(f"job count mismatch: {path}")
        actual = {}
        for index, (row, job) in enumerate(zip(rows, jobs)):
            if (row["index"], row["key"], row["prompt_tokens"]) != (
                index, job["key"], len(job["tokens"])
            ):
                raise ValueError(f"online row does not match schedule: {path}, {index}")
            if not job["warmup"]:
                actual[job["comb_group_id"], job["target_index"], job["wave"]] = row
        for (group, target, wave), row in actual.items():
            if wave < 4:
                assert row["input_digest"] == actual[group, target, wave + 4]["input_digest"]
        passes = []
        for pass_id in (0, 1):
            current = [row for (group, target, wave), row in actual.items()
                       if wave // 4 == pass_id]
            passes.append({
                "pass": pass_id + 1,
                "rows": len(current),
                "cached_at_least_prompt": sum(
                    r["cached_tokens"] >= r["prompt_tokens"] for r in current
                ),
                "cached_within_16_of_prompt": sum(
                    r["cached_tokens"] >= r["prompt_tokens"] - 16 for r in current
                ),
                "cached_at_least_target": sum(
                    r["cached_tokens"] >= r["target_token_depth"] for r in current
                ),
                "mean_cached_tokens": round(
                    sum(r["cached_tokens"] for r in current) / len(current), 2
                ),
            })
        results.append({"path": str(path), "passes": passes})
    return results


def audit(dataset: Path, workload_path: Path, online_paths: list[Path]) -> dict:
    metadata = json.loads((dataset / "metadata.json").read_text())
    parquet_path = dataset / "data/train-00000-of-00001.parquet"
    dataset_rows = pq.read_table(parquet_path).to_pylist()
    dataset_by_id = {row["id"]: row for row in dataset_rows}
    workload = json.loads(workload_path.read_text())
    jobs = workload["jobs"]
    group_ids = {group["comb_group_id"] for group in workload["groups"]}
    groups = [group for group in metadata["groups"] if group["comb_group_id"] in group_ids]
    if len(groups) != workload["summary"]["groups"]:
        raise ValueError("serving group count disagrees with dataset metadata")
    if len(jobs) != workload["summary"]["jobs"] or len(dataset_rows) != metadata["validation"]["rows"]:
        raise ValueError("row counts disagree with artifacts")

    source_paths = [Path(item["path"]) for item in metadata["sources"]["toolbench"]]
    tokenizer = AutoTokenizer.from_pretrained(
        metadata["tokenizer"]["model_path"], trust_remote_code=True, local_files_only=True
    )
    sample = jobs[0]
    group = next(g for g in groups if g["comb_group_id"] == sample["comb_group_id"])
    row_meta = next(
        r for r in metadata["rows"]
        if r["comb_group_id"] == sample["comb_group_id"]
        and r["target_index"] == sample["target_index"] and r["repeat"] == 0
    )
    row = dataset_by_id[row_meta["id"]]
    system, user = row["conversations"]["value"]
    suffix = user.removesuffix("\nBegin!")
    assert user == suffix + "\nBegin!"
    source_system, question_origins, suffix_origin = provenance(
        source_paths, group["source_group_id"], group["checkpoint_questions"], suffix
    )
    parsed = parse_system(source_system)
    assert parsed is not None
    assert sha256_bytes(source_system.encode("utf-8")) == group["source_system_sha256"]
    expected_system = parsed.header + "".join(
        segment + f"Tool question {i}: {question}\n\n"
        for i, (segment, question) in enumerate(
            zip(parsed.tool_segments[:sample["target_index"]],
                group["checkpoint_questions"][:sample["target_index"]]), start=1
        )
    )
    assert system == expected_system
    prompt = render_prompt(tokenizer, system, user)
    tokens = tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"]
    assert tokens == sample["tokens"]
    assert sha256_bytes(prompt.encode("utf-8")) == row_meta["prompt_sha256"]
    assert len(tokens) == sample["prompt_token_count"] == row_meta["prompt_token_count"]
    assert find_system_end(tokenizer, tokens) == sample["target_token_depth"]
    assert len(tokens) - sample["target_token_depth"] == sample["suffix_token_count"]

    warm = [job for job in jobs if job["warmup"]]
    measured = [job for job in jobs if not job["warmup"]]
    by_group = defaultdict(list)
    for job in jobs:
        assert len(job["tokens"]) == job["prompt_token_count"]
        assert len(job["tokens"]) - job["target_token_depth"] == job["suffix_token_count"]
        by_group[job["comb_group_id"]].append(job)
    assert len(warm) == len(groups)
    assert all(len(by_group[g["comb_group_id"]]) == 1 + 8 * len(g["tools"]) for g in groups)
    assert all(by_group[g["comb_group_id"]][0]["tokens"] ==
               by_group[g["comb_group_id"]][len(g["tools"])]["tokens"] for g in groups)

    all_depths = [d for g in metadata["groups"] for d in g["target_token_depths"]]
    main_depths = [d for g in groups for d in g["target_token_depths"]]
    dataset_questions = [q for g in metadata["groups"] for q in g["checkpoint_questions"]]
    dataset_suffixes = [r["conversations"]["value"][1] for r in dataset_rows]
    assert len(set(dataset_questions)) == len(dataset_questions)
    assert len(set(dataset_suffixes)) == len(dataset_suffixes)
    target_counts = Counter(job["target_index"] for job in measured)
    distinct_inputs = {
        (job["comb_group_id"], job["target_index"], job["key"].rsplit(":", 1)[-1])
        for job in jobs
    }
    by_wave_target = {
        (j["comb_group_id"], j["target_index"], j["wave"]): j
        for j in measured
    }
    assert len(by_wave_target) == len(measured)
    for job in measured:
        if job["wave"] < 4:
            second = by_wave_target[
                job["comb_group_id"], job["target_index"], job["wave"] + 4
            ]
            assert job["tokens"] == second["tokens"]
            assert job["key"].rsplit(":", 1)[-1] == second["key"].rsplit(":", 1)[-1]
    schema_position = parsed.tail.find("'parameters':")
    api_header = "Specifically, you have access to the following APIs: "
    assert parsed.tail.startswith(api_header)
    api_definitions = ast.literal_eval(parsed.tail.removeprefix(api_header))
    assert isinstance(api_definitions, list) and all(isinstance(api, dict) for api in api_definitions)
    return {
        "scope": "Historical offline artifact audit; no new performance measurement",
        "artifacts": {
            "dataset_parquet": str(parquet_path),
            "dataset_metadata": str(dataset / "metadata.json"),
            "workload": str(workload_path),
            "workload_sha256": hashlib.sha256(workload_path.read_bytes()).hexdigest(),
            "source_shards": [str(p) for p in source_paths],
            "model_path": metadata["tokenizer"]["model_path"],
        },
        "dataset": {
            "source_rows": metadata["source_rows"],
            "source_groups": metadata["source_groups_total"],
            "selected_groups": len(metadata["groups"]),
            "rows": len(dataset_rows),
            "tool_count_distribution": metadata["group_summary"]["source_tool_count_distribution"],
            "unique_checkpoint_questions": len(set(dataset_questions)),
            "unique_suffix_texts": len(set(dataset_suffixes)),
            "unique_tool_names": len({t for g in metadata["groups"] for t in g["tools"]}),
            "target_depth_tokens": distribution(all_depths),
            "deepest_depth_tokens": distribution([g["target_token_depths"][-1] for g in metadata["groups"]]),
            "adjacent_target_gap_tokens": metadata["group_summary"]["adjacent_target_token_gaps"],
        },
        "serving": {
            "selection": workload["selection"],
            "groups": len(groups), "jobs": len(jobs), "warmup_jobs": len(warm),
            "measured_jobs": len(measured), "distinct_inputs_by_group_target_hash": len(distinct_inputs),
            "identical_measured_wave_pairs_0to3_vs_4to7": len(measured) // 2,
            "measured_target_counts": dict(sorted(target_counts.items())),
            "group_deepest_depth_tokens": distribution([g["target_token_depths"][-1] for g in groups]),
            "unique_target_depth_tokens": distribution(main_depths),
            "measured_job_target_depth_tokens": distribution([j["target_token_depth"] for j in measured]),
            "job_prompt_tokens": distribution([len(j["tokens"]) for j in jobs]),
            "job_suffix_tokens_including_template": distribution([j["suffix_token_count"] for j in jobs]),
            "targets_in_2048_to_4096": sum(2048 <= d <= 4096 for d in main_depths),
            "groups_with_two_targets_near_2048_4096": sum(
                any(1536 <= d <= 2560 for d in g["target_token_depths"])
                and any(3584 <= d <= 4608 for d in g["target_token_depths"])
                for g in groups
            ),
            "jobs_at_least_8192_tokens": sum(len(j["tokens"]) >= 8192 for j in jobs),
        },
        "example": {
            "job_key": sample["key"], "dataset_row_id": row_meta["id"],
            "source_group_id": group["source_group_id"],
            "tool_names_in_source_order": list(parsed.tool_names),
            "source_system_chars": len(source_system),
            "source_header_chars": len(parsed.header),
            "source_tool_segment_chars": [len(s) for s in parsed.tool_segments],
            "source_tail_chars_not_in_boundary_system": len(parsed.tail),
            "source_tail_excerpt": parsed.tail[:250],
            "source_tail_end_excerpt": parsed.tail[-250:],
            "source_tail_api_name_fields": parsed.tail.count("'name':"),
            "removed_api_definitions": len(api_definitions),
            "removed_api_names": [api["name"] for api in api_definitions],
            "removed_api_top_level_fields": sorted({key for api in api_definitions for key in api}),
            "removed_api_parameters_count": sum("parameters" in api for api in api_definitions),
            "removed_api_first_parameters_fields": sorted(api_definitions[0]["parameters"]),
            "source_tail_parameter_schema_excerpt": (
                parsed.tail[schema_position:schema_position + 300]
                if schema_position >= 0 else None
            ),
            "source_tool_segment_excerpt": parsed.tool_segments[0][:250],
            "source_sha256_matches": True,
            "checkpoint_question_origins": [
                {"text": q, **question_origins[q]} for q in group["checkpoint_questions"]
            ],
            "suffix_origin": suffix_origin, "suffix_excerpt": suffix[:150],
            "boundary_system_chars": len(system), "target_depths": group["target_token_depths"],
            "target_index": sample["target_index"], "wave": sample["wave"],
            "prompt_tokens": len(tokens), "target_token_depth": sample["target_token_depth"],
            "suffix_token_count": sample["suffix_token_count"],
            "token_ids_head": tokens[:8], "token_ids_tail": tokens[-8:],
            "prompt_sha256_matches": True, "all_token_ids_match_workload": True,
        },
        "historical_online_cache_observations": audit_online(online_paths, jobs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--workload", type=Path, default=DEFAULT_WORKLOAD)
    parser.add_argument("--online", type=Path, action="append", default=None,
                        help="Historical online JSON; repeat for multiple runs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset, args.workload, args.online or DEFAULT_ONLINE)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output), "jobs": result["serving"]["jobs"],
        "max_prompt_tokens": result["serving"]["job_prompt_tokens"]["max"],
        "max_target_depth": result["serving"]["unique_target_depth_tokens"]["max"],
        "sample_tokens_match": result["example"]["all_token_ids_match_workload"],
    }))


if __name__ == "__main__":
    main()
