"""CPU-only SCROLLS validation survey with explicit sampling and layout scope."""

from array import array
from bisect import bisect_left, insort_right
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import zipfile

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/data-aisoft/zhujianian/Uneed/huggingface_download/scrolls")
MODEL = Path("/home/wuhang/models/Qwen3.5-35B-A3B")
OUT = ROOT / "codex_coding/results/v0.1.20.62/scrolls_seven"
SEED = 20261009
PROMPT_SAMPLE = 256
GROUP_SAMPLE = 32
QUERIES_PER_GROUP = 4


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def stats(values):
    if not values:
        return {"count": 0}
    values = sorted(values)
    return {
        "count": len(values), "min": values[0], "mean": statistics.fmean(values),
        "p50": statistics.median(values),
        "p90": values[int(.90 * (len(values) - 1))],
        "p99": values[int(.99 * (len(values) - 1))], "max": values[-1],
    }


def lcp(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def doc_first(document, query):
    return document + "\n\n" + query if query else document


def ordered_geometry(items):
    """Find exact maximum LCP with earlier sampled inputs, not cache residents."""
    ordered = []
    records = []
    for sample_index, item in enumerate(items):
        tokens = item["tokens"]
        pos = bisect_left(ordered, (tokens, -1))
        neighbors = ordered[max(0, pos - 1):pos] + ordered[pos:pos + 1]
        best = max(((lcp(tokens, t), j) for t, j in neighbors), default=(0, -1))
        x, prior_index = best
        prior = items[prior_index] if prior_index >= 0 else None
        records.append({
            "row_index": item["row_index"], "input_sha256": item["input_sha256"],
            "document_sha256": item["document_sha256"], "input_tokens": len(tokens),
            "prior_row_index": prior["row_index"] if prior else None,
            "max_prior_lcp_tokens": x, "tail_tokens": len(tokens) - x,
            "strict_interior_selected_donor": bool(prior and x < len(tokens)
                                                    and x < len(prior["tokens"])),
            "same_document_selected_donor": bool(prior and prior["document_sha256"]
                                                   == item["document_sha256"]),
        })
        insort_right(ordered, (tokens, sample_index))
    return {
        "requests": len(records), "max_prior_lcp_tokens": stats([
            row["max_prior_lcp_tokens"] for row in records[1:]]),
        "prior_lcp_ge_1024": sum(r["max_prior_lcp_tokens"] >= 1024 for r in records),
        "prior_lcp_ge_4096": sum(r["max_prior_lcp_tokens"] >= 4096 for r in records),
        "strict_interior_lcp_ge_1024": sum(r["max_prior_lcp_tokens"] >= 1024
            and r["strict_interior_selected_donor"] for r in records),
        "lcp_ge_1024_tail_le_256": sum(r["max_prior_lcp_tokens"] >= 1024
            and r["tail_tokens"] <= 256 for r in records),
        "tail_tokens": stats([r["tail_tokens"] for r in records[1:]]),
    }, records


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_dataset(name, split_row_func):
    from transformers import AutoTokenizer

    target = OUT / name
    target.mkdir(parents=True, exist_ok=True)
    if (target / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite {target / 'summary.json'}")
    archive = DATA / f"{name}.zip"
    source_stat = archive.stat()
    with archive.open("rb") as stream:
        prefix_sha = hashlib.sha256(stream.read(65536)).hexdigest()
    seed = random.Random(SEED)
    groups, selected_groups = {}, {}
    seen, ids = set(), {}
    id_conflicts, layouts = Counter(), Counter()
    input_chars, reference_chars = [], []
    sample = []
    stream_digest = hashlib.sha256()
    row_count = 0
    members = []
    with zipfile.ZipFile(archive) as packed:
        for info in packed.infolist():
            if info.filename.endswith(".jsonl") and not info.filename.startswith("__MACOSX/"):
                members.append({"path": info.filename, "bytes": info.file_size,
                                "compressed_bytes": info.compress_size, "crc32": info.CRC})
        member = f"{name}/validation.jsonl"
        with packed.open(member) as stream:
            for index, line in enumerate(stream):
                stream_digest.update(line)
                row = json.loads(line)
                row_count += 1
                prompt = row["input"]
                output = row.get("output", "")
                if not isinstance(prompt, str) or not isinstance(output, str):
                    raise ValueError(f"Non-text row {name}:{index}")
                input_key = digest(prompt)
                id_key = str(row.get("id", ""))
                if id_key in ids and ids[id_key] != input_key:
                    id_conflicts["rows_with_same_id_different_input"] += 1
                ids.setdefault(id_key, input_key)
                reference_chars.append(len(output))
                if input_key in seen:
                    continue
                seen.add(input_key)
                parts = split_row_func(name, row)
                document, query = parts["document"], parts["query"]
                if not isinstance(document, str) or not document or not isinstance(query, str):
                    raise ValueError(f"Invalid document/query at {name}:{index}")
                doc_key = digest(document)
                layouts[parts["layout"]] += 1
                input_chars.append(len(prompt))
                if doc_key not in groups:
                    score = digest(f"{SEED}:{doc_key}")
                    groups[doc_key] = {"document_sha256": doc_key, "score": score,
                                       "document_chars": len(document), "unique_prompts": 0,
                                       "first_row_index": index, "last_row_index": index}
                    if (len(selected_groups) < GROUP_SAMPLE
                            or score < max(groups[k]["score"] for k in selected_groups)):
                        selected_groups[doc_key] = {"document": document, "queries": []}
                        if len(selected_groups) > GROUP_SAMPLE:
                            del selected_groups[max(selected_groups, key=lambda k: groups[k]["score"])]
                groups[doc_key]["unique_prompts"] += 1
                groups[doc_key]["last_row_index"] = index
                if doc_key in selected_groups:
                    queries = selected_groups[doc_key]["queries"]
                    if len(queries) < QUERIES_PER_GROUP:
                        queries.append({"query": query, "row_index": index,
                                        "input_sha256": input_key, "input": prompt})
                item = {"input": prompt, "output": output, "document": document,
                        "query": query, "row_index": index, "input_sha256": input_key,
                        "document_sha256": doc_key}
                if len(sample) < PROMPT_SAMPLE:
                    sample.append(item)
                else:
                    slot = seed.randrange(len(seen))
                    if slot < PROMPT_SAMPLE:
                        sample[slot] = item
                if row_count % 1000 == 0:
                    print(f"{name}: scanned {row_count} raw rows, {len(seen)} inputs, "
                          f"{len(groups)} documents", flush=True)
    sample.sort(key=lambda r: r["row_index"])
    print(f"{name}: scan complete, tokenizing {len(sample)} sampled prompts", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                             trust_remote_code=False)
    tokenizer.model_max_length = 1 << 60

    def encode(text):
        return array("I", tokenizer.encode(text, add_special_tokens=False, truncation=False))

    raw_items, token_rows = [], []
    for index, item in enumerate(sample):
        tokens = encode(item["input"])
        row = {"row_index": item["row_index"], "input_sha256": item["input_sha256"],
               "document_sha256": item["document_sha256"], "raw_input_tokens": len(tokens),
               "document_tokens": len(encode(item["document"])),
               "query_tokens": len(encode(item["query"])),
               "first_reference_output_tokens": len(encode(item["output"]))}
        token_rows.append(row)
        raw_items.append({**{k: item[k] for k in ("row_index", "input_sha256", "document_sha256")},
                          "tokens": tokens})
        if (index + 1) % 64 == 0:
            print(f"{name}: raw tokenized {index + 1}", flush=True)
    raw_geo, raw_records = ordered_geometry(raw_items)
    del raw_items
    alternate_items = []
    for item, row in zip(sample, token_rows):
        tokens = encode(doc_first(item["document"], item["query"]))
        row["document_first_input_tokens"] = len(tokens)
        alternate_items.append({**{k: item[k] for k in ("row_index", "input_sha256", "document_sha256")},
                                "tokens": tokens})
    doc_geo, doc_records = ordered_geometry(alternate_items)
    del alternate_items
    print(f"{name}: checking {len(selected_groups)} sampled document groups", flush=True)
    group_rows, group_examples = [], []
    raw_pair_lcps, doc_pair_lcps, doc_gaps, new_tails = [], [], [], []
    for key, selected in sorted(selected_groups.items()):
        n_doc_tokens = len(encode(selected["document"]))
        raw_tokens, ordered_tokens, queries = [], [], selected["queries"]
        for query in queries:
            raw_tokens.append(encode(query["input"]))
            ordered_tokens.append(encode(doc_first(selected["document"], query["query"])))
        current_raw, current_doc = [], []
        for i in range(1, len(queries)):
            # Adjacent distinct inputs from one document, in file order only.
            x = lcp(raw_tokens[i - 1], raw_tokens[i])
            y = lcp(ordered_tokens[i - 1], ordered_tokens[i])
            current_raw.append(x)
            current_doc.append(y)
            raw_pair_lcps.append(x)
            doc_pair_lcps.append(y)
            doc_gaps.append(y - n_doc_tokens)
            new_tails.append(len(ordered_tokens[i]) - y)
        group_rows.append({
            **{k: v for k, v in groups[key].items() if k != "score"},
            "sampled_queries": len(queries), "document_tokens": n_doc_tokens,
            "raw_adjacent_lcp_median": statistics.median(current_raw) if current_raw else None,
            "doc_first_adjacent_lcp_median": statistics.median(current_doc) if current_doc else None,
            "doc_first_lcp_depth_spread": max(current_doc) - min(current_doc) if current_doc else None,
            "doc_first_distinct_64_token_buckets": len({x // 64 for x in current_doc}),
        })
        if len(group_examples) < 5 and current_doc:
            group_examples.append({"document_sha256": key, "document_tokens": n_doc_tokens,
                "row_indices": [r["row_index"] for r in queries],
                "raw_adjacent_lcp_tokens": current_raw, "doc_first_adjacent_lcp_tokens": current_doc,
                "doc_first_input_tokens": [len(t) for t in ordered_tokens]})
    token_fields = ("raw_input_tokens", "document_tokens", "query_tokens",
                    "first_reference_output_tokens", "document_first_input_tokens")
    repeated = [g for g in groups.values() if g["unique_prompts"] > 1]
    report = {
        "dataset": name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract": {
            "scope": "entire local validation split metadata; bounded exact-token samples",
            "no_gpu_or_serving": True, "no_truncation": True,
            "source": str(archive), "source_bytes": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns, "source_sha256_first_65536": prefix_sha,
            "zip_members": members, "validation_member": member,
            "validation_uncompressed_sha256": stream_digest.hexdigest(),
            "tokenizer": str(MODEL),
            "tokenizer_json_sha256": hashlib.sha256((MODEL / "tokenizer.json").read_bytes()).hexdigest(),
            "tokenization": "encode(add_special_tokens=False, truncation=False); no chat template",
            "prompt_sample": {"method": "reservoir over first occurrences of exact unique input",
                              "seed": SEED, "limit": PROMPT_SAMPLE, "actual": len(sample)},
            "document_sample": {"method": "32 smallest sha256(seed:document_hash), uniform hash sample",
                                "seed": SEED, "limit": GROUP_SAMPLE,
                                "queries": "first at most 4 distinct inputs per sampled document"},
            "document_first": "document + '\\n\\n' + query; pure documents remain unchanged",
            "ordering": "file order within sampled inputs, not observed arrivals",
            "limits": ["No cache placement, readiness, residency, or State miss measurement",
                       "Prompt sample LCP excludes unsampled historical requests",
                       "Document-first is a declared prompt transformation",
                       "Input uniqueness removes multiple answers as artificial repeat requests",
                       "First reference output per sampled prompt is not serving output length"],
        },
        "full_validation": {"raw_rows": row_count, "unique_input_requests": len(seen),
            "duplicate_input_reference_rows": row_count - len(seen), "unique_ids": len(ids),
            "id_anomalies": dict(id_conflicts), "layout_counts_unique_inputs": dict(layouts),
            "unique_documents": len(groups), "documents_with_multiple_queries": len(repeated),
            "unique_requests_in_repeated_documents": sum(g["unique_prompts"] for g in repeated),
            "questions_per_document": stats([g["unique_prompts"] for g in groups.values()]),
            "document_characters_document_weighted": stats([g["document_chars"] for g in groups.values()]),
            "input_characters_unique_request_weighted": stats(input_chars),
            "reference_characters_raw_row_weighted": stats(reference_chars)},
        "prompt_token_sample": {field: stats([r[field] for r in token_rows]) for field in token_fields},
        "input_length_thresholds_sample": {str(t): sum(r["raw_input_tokens"] > t for r in token_rows)
                                           for t in (8192, 32768, 131072, 262144)},
        "raw_sample_order_geometry": raw_geo, "document_first_sample_order_geometry": doc_geo,
        "within_document_sample": {"sampled_documents": len(group_rows),
            "sampled_documents_with_multiple_queries": sum(r["sampled_queries"] > 1 for r in group_rows),
            "raw_adjacent_lcp_tokens": stats(raw_pair_lcps),
            "document_first_adjacent_lcp_tokens": stats(doc_pair_lcps),
            "document_first_lcp_minus_document_tokens": stats(doc_gaps),
            "document_first_new_tail_tokens": stats(new_tails),
            "groups_with_lcp_spread_over_128": sum((r["doc_first_lcp_depth_spread"] or 0) > 128 for r in group_rows),
            "examples": group_examples},
    }
    write_csv(target / "sample_tokens.csv", token_rows)
    write_csv(target / "sample_raw_geometry.csv", raw_records)
    write_csv(target / "sample_document_first_geometry.csv", doc_records)
    write_csv(target / "sample_document_groups.csv", group_rows)
    write_csv(target / "all_document_groups.csv", [
        {k: v for k, v in g.items() if k != "score"} for g in groups.values()])
    (target / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"dataset": name, "raw_rows": row_count, "unique_inputs": len(seen),
                      "documents": len(groups), "result": str(target)}, ensure_ascii=False), flush=True)
    return report
