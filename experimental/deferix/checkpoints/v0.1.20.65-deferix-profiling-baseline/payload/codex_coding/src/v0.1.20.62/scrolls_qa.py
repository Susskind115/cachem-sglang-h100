"""Inspect the local SCROLLS QA validation inputs without model/GPU access."""

import argparse
import json
import re
import zipfile
from collections import Counter
from pathlib import Path


DATA_ROOT = Path("/data-aisoft/zhujianian/Uneed/huggingface_download/scrolls")
DATASETS = ("quality", "qasper")
QUALITY_HEADER = re.compile(
    r"\A[^\n]+\n{2,3} \(A\) (.+?)\n \(B\) (.+?)\n \(C\) (.+?)\n \(D\) (.+?)\n{3,}",
    re.DOTALL,
)
QASPER_HEADER = re.compile(r"\A[^\n]+\n\n")


def split_row(dataset_name, row):
    """Return an exact, reversible question-first split.

    The layout records the count of boundary LFs: original input is
    query + ("\\n" * count) + document. A doc-first prompt is separately
    defined as document + "\\n\\n" + query.
    """
    if dataset_name not in DATASETS:
        raise ValueError(f"unsupported dataset: {dataset_name!r}")
    text = row.get("input")
    if not isinstance(text, str):
        raise ValueError(f"{dataset_name}: input must be a string")
    header = (QUALITY_HEADER if dataset_name == "quality" else QASPER_HEADER).match(text)
    if header is None:
        raise ValueError(f"{dataset_name}: unrecognized question-first input template, id={row.get('id')!r}")
    if dataset_name == "quality" and any(
        not option.strip() or "\n\n\n" in option or re.search(r"\n \([A-D]\) ", option)
        for option in header.groups()
    ):
        raise ValueError(f"{dataset_name}: ambiguous option boundaries, id={row.get('id')!r}")
    boundary = header.end()
    query = text[:boundary].rstrip("\n")
    separator = text[len(query):boundary]
    document = text[boundary:]
    if not document or document.startswith("\n") or not query.strip():
        raise ValueError(f"{dataset_name}: invalid document/query boundary, id={row.get('id')!r}")
    if query + separator + document != text or not separator or set(separator) != {"\n"}:
        raise ValueError(f"{dataset_name}: input reconstruction failed, id={row.get('id')!r}")
    return {"document": document, "query": query,
            "layout": f"question_first:LFx{len(separator)}"}


def iter_validation(name):
    if name not in DATASETS:
        raise ValueError(f"unsupported dataset: {name!r}")
    with zipfile.ZipFile(DATA_ROOT / f"{name}.zip") as archive:
        with archive.open(f"{name}/validation.jsonl") as stream:
            for number, line in enumerate(stream, 1):
                yield number, json.loads(line)


def inspect(limit, verify_all):
    for name in DATASETS:
        print(f"DATASET {name} source={DATA_ROOT / (name + '.zip')} member={name}/validation.jsonl")
        inputs = {}
        ids = Counter()
        row_count = 0
        checked = 0
        separators = Counter()
        bad_rows = []
        for number, row in iter_validation(name):
            if number > limit and not verify_all:
                break
            row_count += 1
            text = row["input"]
            try:
                parts = split_row(name, row)
            except ValueError as exc:
                triple = text.find("\n\n\n")
                bad_rows.append({
                    "line": number, "error": str(exc), "prefix_repr": repr(text[:560]),
                    "first_triple_lf": triple,
                    "first_triple_boundary_repr": repr(text[max(0, triple - 80):triple + 90])
                    if triple >= 0 else None,
                })
                if len(bad_rows) > 8:
                    raise ValueError(f"more than eight invalid {name} rows; first errors: {bad_rows}") from exc
                continue
            checked += 1
            separator = int(parts["layout"].split("LFx", 1)[1])
            separators[separator] += 1
            if number > limit:
                continue
            ids[row["id"]] += 1
            inputs.setdefault(text, []).append((row["id"], row["pid"]))
            line_end = text.find("\n")
            double_end = text.find("\n\n")
            triple_end = text.find("\n\n\n")
            print(json.dumps({
                "line": number, "id": row["id"], "pid": row["pid"],
                "fields": sorted(row), "output_preview": row.get("output", "")[:80],
                "input_chars": len(text), "first_line_end": line_end,
                "first_double_lf": double_end, "first_triple_lf": triple_end,
                "prefix_repr": repr(text[:420]),
                "first_triple_boundary_repr": repr(text[max(0, triple_end - 90):triple_end + 100])
                if triple_end >= 0 else None,
                "document_prefix_repr": repr(parts["document"][:100]),
                "document_chars": len(parts["document"]),
                "query_chars": len(parts["query"]),
                "separator_newlines": separator,
                "roundtrip": parts["query"] + "\n" * separator + parts["document"] == text,
            }, ensure_ascii=False))
        print(json.dumps({
            "sample_rows": sum(ids.values()), "unique_ids": len(ids),
            "unique_inputs": len(inputs),
            "repeated_ids": [[key, count] for key, count in ids.items() if count > 1][:8],
            "repeated_input_groups": [group[:4] for group in inputs.values() if len(group) > 1][:8],
            "inspected_rows": row_count, "roundtrip_rows": checked,
            "separator_newlines_histogram": dict(sorted(separators.items())),
            "parse_errors": bad_rows,
        }, ensure_ascii=False))
        if bad_rows:
            raise ValueError(f"{name}: {len(bad_rows)} validation inputs could not be parsed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--verify-all", action="store_true", help="Validate every row's split, without tokenizing")
    args = parser.parse_args()
    if args.inspect == args.analyze:
        parser.error("specify exactly one of --inspect and --analyze")
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.inspect:
        inspect(args.limit, args.verify_all)
    else:
        from scrolls_survey_common import analyze_dataset

        for name in DATASETS:
            analyze_dataset(name, split_row)


if __name__ == "__main__":
    main()
