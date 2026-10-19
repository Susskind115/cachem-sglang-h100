"""Inspect NarrativeQA SCROLLS validation without extracting the archive.

Run: python codex_coding/src/v0.1.20.62/scrolls_narrative.py --inspect
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import zipfile


ARCHIVE = Path('/data-aisoft/zhujianian/Uneed/huggingface_download/scrolls/narrative_qa.zip')
MEMBER = 'narrative_qa/validation.jsonl'
MAX_LINE_BYTES = 16 * 1024 * 1024
LAYOUT = 'question\\n\\ndocument'
MAX_QUERY_CHARS = 2048
MIN_DOCUMENT_CHARS = 128


def split_row(dataset_name, row):
    """Preserve the raw document/question; reject unverified input layouts."""
    if dataset_name != 'narrative_qa' or not isinstance(row, dict):
        raise ValueError('Expected a narrative_qa JSONL object')
    text = row.get('input')
    if not isinstance(text, str):
        raise ValueError('NarrativeQA input must be a string')
    query, separator, document = text.partition('\n\n')
    if (not separator or not query.strip() or len(query) > MAX_QUERY_CHARS
            or len(document) < MIN_DOCUMENT_CHARS or len(document) <= len(query)
            or not document.strip()):
        raise ValueError('Unverified NarrativeQA question\\n\\ndocument layout: '
                         f'id={row.get("id")!r} pid={row.get("pid")!r} '
                         f'query_chars={len(query)} document_chars={len(document)} '
                         f'input_head={text[:120]!r}')
    if query + separator + document != text:
        raise ValueError('NarrativeQA split did not reproduce the original input')
    return {'document': document, 'query': query, 'layout': LAYOUT}


def check_parser_contract():
    document = 'A BUNDLE OF LETTERS\n\nCHAPTER I\n' + 'A narrative sentence. ' * 12
    example = {'input': 'Where is the boarding-house located?\n\n' + document}
    parts = split_row('narrative_qa', example)
    if (parts != {'query': 'Where is the boarding-house located?',
                  'document': document, 'layout': LAYOUT}
            or parts['query'] + '\n\n' + parts['document'] != example['input']):
        raise AssertionError('NarrativeQA reconstruction failed')
    for query in ('No question mark', 'Whitespace kept? '):
        preserved = split_row('narrative_qa', {'input': query + '\n\n' + document})
        if preserved['query'] != query or preserved['document'] != document:
            raise AssertionError('NarrativeQA question or document text was modified')
    for broken in ('No separator?', 'Question?\n\n', '\n\n' + document,
                   'X' * (MAX_QUERY_CHARS + 1) + '\n\n' + document,
                   'Document\n\nQuestion?'):
        try:
            split_row('narrative_qa', {'input': broken})
        except ValueError:
            continue
        raise AssertionError(f'Accepted an unverified layout: {broken!r}')
    print(json.dumps({'parser_contract': 'passed',
                      'checks': 'round-trip, punctuation/space preservation, five unsupported layouts rejected'}))


def inspect(limit):
    """Read at most the first `limit` complete JSONL records."""
    ids = Counter()
    pids = Counter()
    prefixes = Counter()
    docs = Counter()
    id_docs = {}
    answers_by_id = {}
    with zipfile.ZipFile(ARCHIVE) as archive, archive.open(MEMBER) as stream:
        info = archive.getinfo(MEMBER)
        print(json.dumps({'archive': str(ARCHIVE), 'member': MEMBER,
                          'uncompressed_bytes': info.file_size, 'crc32': f'{info.CRC:08x}',
                          'sample': 'first rows in archive order', 'limit': limit}))
        for index in range(limit):
            line = stream.readline(MAX_LINE_BYTES + 1)
            if not line:
                break
            if len(line) > MAX_LINE_BYTES or not line.endswith(b'\n'):
                raise ValueError(f'row {index}: incomplete or larger than {MAX_LINE_BYTES} bytes')
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'row {index}: expected an object')
            ids[str(row.get('id'))] += 1
            pids[str(row.get('pid'))] += 1
            text = row.get('input')
            if not isinstance(text, str):
                raise ValueError(f'row {index}: input is not a string')
            parts = split_row('narrative_qa', row)
            doc_hash = hashlib.sha256(parts['document'].encode('utf-8')).hexdigest()
            docs[doc_hash] += 1
            prefix = str(row.get('id')).rsplit('_', 1)[0]
            prefixes[prefix] += 1
            id_docs.setdefault(str(row.get('id')), set()).add(doc_hash)
            answers_by_id.setdefault(str(row.get('id')), set()).add(str(row.get('output')))
            overview = {key: {'type': type(value).__name__, 'chars': len(value)
                              if isinstance(value, (str, list, dict)) else None}
                        for key, value in row.items()}
            print(json.dumps({'row': index, 'id': row.get('id'), 'pid': row.get('pid'),
                              'fields': overview,
                              'layout': parts['layout'], 'query': parts['query'],
                              'document_chars': len(parts['document']),
                              'document_sha256': doc_hash,
                              'input_first_240': text[:240], 'input_last_800': text[-800:],
                              'output_first_180': str(row.get('output'))[:180]},
                             ensure_ascii=False))
    print(json.dumps({'sampled': sum(ids.values()),
                      'repeated_exact_ids': {key: n for key, n in ids.items() if n > 1},
                      'repeated_exact_pids': {key: n for key, n in pids.items() if n > 1},
                      'id_prefix_counts': dict(prefixes), 'document_hash_counts': dict(docs),
                      'ids_with_multiple_document_hashes': [key for key, values in id_docs.items()
                                                            if len(values) > 1],
                      'ids_with_multiple_reference_answers': [key for key, values
                                                             in answers_by_id.items()
                                                             if len(values) > 1]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--inspect', action='store_true')
    mode.add_argument('--analyze', action='store_true')
    parser.add_argument('--limit', type=int, default=8, help='--inspect only (1..32 rows)')
    args = parser.parse_args()
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    if args.inspect:
        if not 1 <= args.limit <= 32:
            parser.error('--inspect --limit must be 1..32')
        check_parser_contract()
        inspect(args.limit)
    else:
        if args.limit != 8:
            parser.error('--limit is for --inspect only')
        from scrolls_survey_common import analyze_dataset

        analyze_dataset('narrative_qa', split_row)


if __name__ == '__main__':
    main()
