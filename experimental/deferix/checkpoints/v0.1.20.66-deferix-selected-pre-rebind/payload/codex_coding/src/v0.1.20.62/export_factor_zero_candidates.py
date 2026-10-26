"""Export every unique scored candidate without changing the captured run."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from analyze_factor_zero_diagnostic import action_key, class_bucket, hydrate_snapshot, read
from factor_zero_classifier import SnapshotClassifier


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stop = read(args.base / "rate8/full_factor_cost_r1/state_plain/memory_rank0_stop.json")
    trace_path = Path(stop["full_factor"]["zero_diagnostic"]["path"])
    trace = read(trace_path)
    by_snapshot = defaultdict(list)
    for score in trace["scores"]:
        by_snapshot[score["snapshot_id"]].append(score)
    selected = {action_key(a) for a in trace["actions"]}
    fields = ("snapshot_id", "group", "generation", "keep_tokens", "loss_ms",
              "selected", "class", "dominant_reason", "tags", "score_match",
              "related_weight", "max_observed_depth", "victim_length",
              "unobserved_tail_tokens", "cache_hits", "calls", "error")
    counts, zeros, errors = Counter(), Counter(), []
    with args.output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for raw in trace["snapshots"]:
            classifier = SnapshotClassifier(hydrate_snapshot(raw, trace))
            for score in by_snapshot[raw["id"]]:
                result = classifier.classify(score)
                kind = "unknown" if score["loss_ms"] is None else "zero" if score["loss_ms"] == 0 else "positive"
                counts[kind] += 1
                category = class_bucket(result)
                if kind == "zero":
                    zeros[category] += 1
                if result["score_match"] is False:
                    errors.append(action_key(score))
                row = dict(score, selected=action_key(score) in selected,
                           **{"class": category}, dominant_reason=result["primary"],
                           tags="|".join(result["tags"]))
                row.update({key: result.get(key) for key in fields if key not in row})
                writer.writerow(row)
    receipt = dict(rows=sum(counts.values()), counts=counts, zero_classes=zeros,
                   score_errors=errors, diagnostic_only=True,
                   source=str(trace_path), source_sha256=hashlib.sha256(trace_path.read_bytes()).hexdigest(),
                   exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with args.output.with_suffix(".receipt.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(json.dumps(receipt, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
