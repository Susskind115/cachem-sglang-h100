"""Inspect SCROLLS query tasks and supply their lossless input split to the survey."""

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile


DATA_ROOT = Path('/data-aisoft/zhujianian/Uneed/huggingface_download/scrolls')
TASKS = ('qmsum', 'contract_nli')
SEPARATOR = '\n\n'


def split_row(dataset_name, row):
    """Preserve the exact SCROLLS input bytes after JSON decoding.

    Both local validation archives put the query/hypothesis first,
    followed by a blank line and the unmodified long document. Reject an
    unfamiliar shape instead of guessing which text is the document.
    """
    if dataset_name not in TASKS:
        raise ValueError(f'Unsupported SCROLLS query task: {dataset_name!r}')
    raw = row.get('input')
    if not isinstance(raw, str) or SEPARATOR not in raw:
        raise ValueError(f'{dataset_name}: missing string input or query/document separator')
    query, document = raw.split(SEPARATOR, 1)
    if ('\n' in query or '\r' in query) and not all(
            line.strip().endswith(('.', '?', '!')) for line in query.splitlines()
    ):
        raise ValueError(f'{dataset_name}: ambiguous multiline query/document boundary')
    if (not query.strip() or len(query) > 2048 or len(document) < 256 or
            len(document) <= len(query) * 2):
        raise ValueError(f'{dataset_name}: input is not a short query followed by a long document')
    if query + SEPARATOR + document != raw:
        raise ValueError(f'{dataset_name}: input cannot be reconstructed exactly')
    layout = 'query_first' if dataset_name == 'qmsum' else 'hypothesis_first'
    return {'document': document, 'query': query, 'layout': layout}


def inspect_dataset(name, sample_rows):
    path = DATA_ROOT / f'{name}.zip'
    member = f'{name}/validation.jsonl'
    seen_ids = Counter()
    seen_pids = Counter()
    id_pids = defaultdict(set)
    id_documents = defaultdict(set)
    raw_inputs = Counter()
    documents = {}
    groups = defaultdict(lambda: {'ids': set(), 'queries': set(), 'rows': 0})
    prefix_rows = []
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)
        with archive.open(member) as source:
            for number, line in enumerate(io.TextIOWrapper(source, encoding='utf-8'), 1):
                if number > sample_rows:
                    break
                row = json.loads(line)
                try:
                    parts = split_row(name, row)
                except ValueError as error:
                    raise ValueError(f'{path}:{member}:{number}: {error}') from error
                raw = row['input']
                if parts['query'] + SEPARATOR + parts['document'] != raw:
                    raise AssertionError(f'Non-reconstructible input at row {number}')
                document = parts['document']
                digest = hashlib.sha256(document.encode('utf-8')).hexdigest()
                if digest in documents and documents[digest] != document:
                    raise ValueError(f'SHA-256 collision at row {number}')
                documents[digest] = document
                row_id, pid = row['id'], row['pid']
                seen_ids[row_id] += 1
                seen_pids[pid] += 1
                id_pids[row_id].add(pid)
                id_documents[row_id].add(digest)
                raw_inputs[hashlib.sha256(raw.encode('utf-8')).hexdigest()] += 1
                group = groups[digest]
                group['ids'].add(row_id)
                group['queries'].add(parts['query'])
                group['rows'] += 1
                if len(prefix_rows) < 3:
                    prefix_rows.append({
                        'row': number, 'id': row_id, 'pid': pid,
                        'query': parts['query'], 'document_sha256': digest,
                        'document_chars': len(document),
                        'document_start': document[:100], 'layout': parts['layout'],
                    })
    if not seen_ids:
        raise ValueError(f'{name}: no validation rows inspected')
    leading_groups = sorted(groups.items(), key=lambda entry: -entry[1]['rows'])[:3]
    return {
        'dataset': name, 'zip': str(path), 'member': member,
        'member_uncompressed_bytes': info.file_size, 'member_crc32': f'{info.CRC:08x}',
        'sampling': f'first {sample_rows} validation rows (not a random sample)',
        'sampled_rows': sum(seen_ids.values()), 'unique_raw_inputs': len(raw_inputs),
        'repeated_raw_input_groups': sum(count > 1 for count in raw_inputs.values()),
        'unique_ids': len(seen_ids), 'repeated_id_groups': sum(count > 1 for count in seen_ids.values()),
        'ids_with_multiple_pids': sum(len(pids) > 1 for pids in id_pids.values()),
        'ids_with_multiple_documents': sum(len(hashes) > 1 for hashes in id_documents.values()),
        'unique_pids': len(seen_pids), 'repeated_pid_groups': sum(count > 1 for count in seen_pids.values()),
        'unique_documents_by_exact_sha256': len(documents),
        'documents_with_multiple_ids': sum(len(group['ids']) > 1 for group in groups.values()),
        'documents_with_multiple_queries': sum(len(group['queries']) > 1 for group in groups.values()),
        'example_rows': prefix_rows,
        'example_document_groups': [
            {'sha256': digest, 'rows': group['rows'],
             'ids': sorted(group['ids'])[:20], 'queries': sorted(group['queries'])[:3]}
            for digest, group in leading_groups
        ],
    }


def self_test():
    for name, layout in [('qmsum', 'query_first'), ('contract_nli', 'hypothesis_first')]:
        query = ('Summarize the meeting?\nConsider the outcome.' if name == 'qmsum'
                 else 'Party may share information.\nConsider the exception.')
        document = 'Heading\n' + ('body\n\nmore body ' * 25)
        raw = query + SEPARATOR + document
        parts = split_row(name, {'input': raw})
        assert parts == {'document': document, 'query': query, 'layout': layout}
        assert parts['query'] + SEPARATOR + parts['document'] == raw
        for invalid in (document + SEPARATOR + query, query + 'Heading\n' + 'body ' * 60,
                        query + SEPARATOR + 'x'):
            try:
                split_row(name, {'input': invalid})
            except ValueError:
                pass
            else:
                raise AssertionError(f'{name}: accepted malformed layout')
    print('split_row self-test: PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--inspect', action='store_true', help='Inspect the first validation rows without a tokenizer')
    mode.add_argument('--analyze', action='store_true', help='Delegate the full survey to scrolls_survey_common')
    mode.add_argument('--self-test', action='store_true', help='Check lossless splitting and rejection of malformed inputs')
    parser.add_argument('--dataset', choices=(*TASKS, 'both'), default='both')
    parser.add_argument('--sample-rows', type=int, default=85)
    args = parser.parse_args()
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    if args.sample_rows <= 0:
        parser.error('--sample-rows must be positive')
    if args.self_test:
        self_test()
        return
    names = TASKS if args.dataset == 'both' else (args.dataset,)
    if args.inspect:
        for name in names:
            print(json.dumps(inspect_dataset(name, args.sample_rows), indent=2, ensure_ascii=False))
        return
    # The common analyzer owns full validation scans, reservoir sampling and tokenization.
    from scrolls_survey_common import analyze_dataset
    for name in names:
        analyze_dataset(name, split_row)


if __name__ == '__main__':
    main()
