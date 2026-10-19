"""Inspect SCROLLS summarization validation data; delegate token analysis to the shared tool.

Run: PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false python -B \
    codex_coding/src/v0.1.20.62/scrolls_summarization.py --inspect
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import statistics
import zipfile


DATA = Path('/data-aisoft/zhujianian/Uneed/huggingface_download/scrolls')
DATASETS = ('gov_report', 'summ_screen_fd')


def split_row(dataset_name, row):
    """Return the naturally occurring document/query without adding a prompt template."""
    if dataset_name not in DATASETS:
        raise ValueError(f'Unsupported SCROLLS summarization dataset: {dataset_name}')
    document = row['input']
    if not isinstance(document, str) or not document:
        raise ValueError(f'Invalid input for {dataset_name}')
    return {
        'document': document,
        'query': '',
        'layout': f'{dataset_name}:document_only',
    }


def describe_sizes(values):
    return {
        'min': min(values),
        'median': statistics.median(values),
        'max': max(values),
    } if values else None


def inspect_dataset(name):
    archive_path = DATA / f'{name}.zip'
    member = f'{name}/validation.jsonl'
    schema_counts = Counter()
    ids = Counter()
    pids = Counter()
    id_inputs = defaultdict(set)
    id_pids = defaultdict(set)
    input_ids = defaultdict(set)
    input_rows = Counter()
    input_outputs = defaultdict(set)
    output_digests = defaultdict(set)
    lengths = []
    examples = []
    sampled = []
    rng = random.Random(20261009)
    last_example = None
    with zipfile.ZipFile(archive_path) as archive:
        info = archive.getinfo(member)
        with archive.open(member) as raw, io.TextIOWrapper(raw, encoding='utf-8') as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f'{name} row {index}: expected an object')
                schema_counts[tuple(sorted(row))] += 1
                identifier, pid, output = row['id'], row['pid'], row['output']
                if not all(isinstance(value, str) for value in (identifier, pid, output)):
                    raise ValueError(f'{name} row {index}: id/pid/output must be strings')
                parsed = split_row(name, row)
                document = parsed['document']
                reconstructed = (document + '\n\n' + parsed['query']
                                 if parsed['query'] else document)
                if reconstructed != row['input']:
                    raise ValueError(f'{name} row {index}: original input is not recoverable')
                digest = hashlib.sha256(document.encode('utf-8')).hexdigest()
                ids[identifier] += 1
                pids[pid] += 1
                id_inputs[identifier].add(digest)
                id_pids[identifier].add(pid)
                input_ids[digest].add(identifier)
                input_rows[digest] += 1
                output_digest = hashlib.sha256(output.encode('utf-8')).hexdigest()
                output_digests[identifier].add(output_digest)
                input_outputs[digest].add(output_digest)
                lengths.append(len(document))
                sample = {
                    'row_index': index, 'id': identifier, 'pid': pid,
                    'input_chars': len(document), 'output_chars': len(output),
                    'input_head': document[:260], 'input_tail': document[-120:],
                    'layout': parsed['layout'], 'query': parsed['query'],
                }
                if index < 3:
                    examples.append(sample)
                else:
                    if len(sampled) < 4:
                        sampled.append(sample)
                    else:
                        slot = rng.randrange(index - 2)
                        if slot < 4:
                            sampled[slot] = sample
                last_example = sample
    if last_example and last_example['row_index'] >= 3:
        examples.append(last_example)
    return {
        'dataset': name, 'source_zip': str(archive_path), 'member': member,
        'member_uncompressed_bytes': info.file_size, 'member_crc32': f'{info.CRC:08x}',
        'rows': len(lengths), 'schemas': [
            {'keys': list(keys), 'rows': count} for keys, count in sorted(schema_counts.items())
        ],
        'all_rows_original_input_recovered': True,
        'unique_ids': len(ids), 'unique_pids': len(pids), 'unique_inputs_sha256': len(input_rows),
        'ids_repeated_rows': sum(count > 1 for count in ids.values()),
        'ids_with_multiple_pids': sum(len(values) > 1 for values in id_pids.values()),
        'ids_with_multiple_outputs': sum(len(values) > 1 for values in output_digests.values()),
        'ids_with_multiple_input_hashes': sum(len(values) > 1 for values in id_inputs.values()),
        'pids_repeated_rows': sum(count > 1 for count in pids.values()),
        'inputs_repeated_rows': sum(count > 1 for count in input_rows.values()),
        'inputs_shared_by_distinct_ids': sum(len(values) > 1 for values in input_ids.values()),
        'inputs_with_multiple_output_hashes': sum(len(values) > 1 for values in input_outputs.values()),
        'repeated_input_examples': [
            {'ids': sorted(input_ids[digest]), 'rows': count,
             'distinct_output_hashes': len(input_outputs[digest])}
            for digest, count in input_rows.items() if count > 1
        ][:5],
        'rows_per_id': describe_sizes(list(ids.values())),
        'input_chars': describe_sizes(lengths),
        'examples_first_three_and_last': examples,
        'additional_reservoir_examples_seed_20261009': sorted(sampled, key=lambda item: item['row_index']),
        'caveat': 'Input SHA256 equality is exact text equality, not shared token prefix. '
                  'Different episodes of the same show are separate documents; file order is not arrival order.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--inspect', action='store_true', help='Inspect full validation metadata and sample layout')
    action.add_argument('--analyze', action='store_true', help='Run the shared token analysis')
    parser.add_argument('--dataset', choices=DATASETS, help='One dataset (default: both)')
    args = parser.parse_args()
    names = (args.dataset,) if args.dataset else DATASETS
    if args.inspect:
        for name in names:
            print(json.dumps(inspect_dataset(name), indent=2, ensure_ascii=False))
    else:
        from scrolls_survey_common import analyze_dataset

        for name in names:
            analyze_dataset(name, split_row)


if __name__ == '__main__':
    main()
