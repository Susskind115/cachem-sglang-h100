"""Bounded survey of production request prefix geometry, without prompt text.

Sample the first 1,000 JSONL records per source, reading at most 10 MiB from
each pinned upstream file. Hash matches are block-resolution lower bounds, not
token-level LCPs or measured cache misses. No GPU or third-party packages.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = ROOT / 'codex_coding/results/v0.1.20.62/natural_workload_survey/public_traces'
MAX_RECORDS = 1000
MAX_BYTES = 10 * 1024 * 1024
MAX_LINE = 1 * 1024 * 1024

MOONCAKE_SHA = 'dcddb56c0cddc96f41eeb8dd82e5bd9f497183a2'
BAILIAN_SHA = '5f7439c51ec248a0c585f7d90a41a6f57773b912'
SOURCES = {
    'mooncake_toolagent': {
        'repo': 'kvcache-ai/Mooncake', 'commit': MOONCAKE_SHA,
        'path': 'FAST25-release/traces/toolagent_trace.jsonl',
        'base': 'https://raw.githubusercontent.com', 'block_size': 512,
        'time_unit': 'milliseconds',
        'documentation': 'https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md',
        'hash_semantics': 'remapped cumulative prefix block hashes',
    },
    'bailian_traceB': {
        'repo': 'alibaba-edu/qwen-bailian-usagetraces-anon', 'commit': BAILIAN_SHA,
        'path': 'qwen_traceB_blksz_16.jsonl', 'base': 'https://media.githubusercontent.com/media',
        'block_size': 16, 'time_unit': 'seconds',
        'documentation': 'https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/docs/qa-context-growth-pattern.md',
        'hash_semantics': 'salted hashes of individual 16-token blocks after chat template',
    },
    'bailian_coder': {
        'repo': 'alibaba-edu/qwen-bailian-usagetraces-anon', 'commit': BAILIAN_SHA,
        'path': 'qwen_coder_blksz_16.jsonl', 'base': 'https://media.githubusercontent.com/media',
        'block_size': 16, 'time_unit': 'seconds',
        'documentation': 'https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/main/docs/qa-context-growth-pattern.md',
        'hash_semantics': 'salted hashes of individual 16-token blocks after chat template',
    },
}


def source_urls(source):
    repo, sha, path = source['repo'], source['commit'], source['path']
    return {
        'artifact': f'https://github.com/{repo}/blob/{sha}/{path}',
        'download': f"{source['base']}/{repo}/{sha}/{path}",
        'commit': f'https://github.com/{repo}/commit/{sha}',
    }


def fetch_sample(source, target, *, opener=urlopen, record_limit=MAX_RECORDS,
                 byte_cap=MAX_BYTES):
    """Stop reading at either hard limit; never retain an incomplete JSONL row."""
    if not 0 < record_limit <= MAX_RECORDS or not 0 < byte_cap <= MAX_BYTES:
        raise ValueError('Sample limits cannot exceed 1000 records or 10 MiB')
    url = source_urls(source)['download']
    req = Request(url, headers={
        'Range': f'bytes=0-{byte_cap - 1}', 'Accept-Encoding': 'identity',
        'User-Agent': 'bounded-public-prefix-survey/1.0',
    })
    rows = []
    read_bytes = 0
    saved_digest = hashlib.sha256()
    with opener(req, timeout=30) as response, target.open('wb') as sample:
        status_code = getattr(response, 'status', None)
        headers = getattr(response, 'headers', {})
        content_range = headers.get('Content-Range')
        if status_code not in (200, 206, None):
            raise ValueError(f'Unexpected HTTP status {status_code}')
        if status_code == 206 and content_range and not content_range.startswith('bytes 0-'):
            raise ValueError(f'Range did not start at byte zero: {content_range}')
        stop_reason = 'end_of_file'
        while len(rows) < record_limit and read_bytes < byte_cap:
            line = response.readline(min(MAX_LINE, byte_cap - read_bytes))
            read_bytes += len(line)
            if not line:
                break
            if not line.endswith(b'\n'):
                if read_bytes >= byte_cap:
                    stop_reason = 'byte_cap_mid_line'
                    break
                raise ValueError('JSONL line exceeds 1 MiB or is truncated')
            row = json.loads(line)
            if not isinstance(row, dict) or 'hash_ids' not in row:
                raise ValueError('Expected a decoded production JSONL row, not an LFS pointer')
            sample.write(line)
            saved_digest.update(line)
            rows.append(row)
        if len(rows) >= record_limit:
            stop_reason = 'record_limit'
        elif read_bytes >= byte_cap and stop_reason != 'byte_cap_mid_line':
            stop_reason = 'byte_cap'
    return rows, {
        'source': source_urls(source), 'fetched_utc': datetime.now(timezone.utc).isoformat(),
        'http_status': status_code, 'content_range': content_range,
        'bytes_read': read_bytes, 'bytes_saved': target.stat().st_size,
        'saved_sample_sha256': saved_digest.hexdigest(),
        'records_saved': len(rows), 'stop_reason': stop_reason,
        'sample_rule': 'first records in file order, complete JSONL lines only',
        'requested_range_bytes': [0, byte_cap - 1],
        'block_size': source['block_size'], 'time_unit': source['time_unit'],
        'hash_semantics': source['hash_semantics'], 'documentation': source['documentation'],
    }


def prepare_rows(raw_rows, block_size):
    records = []
    anomalies = Counter()
    for index, raw in enumerate(raw_rows):
        length, hashes = raw['input_length'], raw['hash_ids']
        timestamp = raw['timestamp']
        if (type(length) is not int or length < 0 or not isinstance(hashes, list)
                or not all(type(value) is int for value in hashes)
                or type(timestamp) not in (int, float)):
            raise ValueError(f'Invalid length, hash list or timestamp at file row {index}')
        full_count = length // block_size
        if len(hashes) < full_count:
            anomalies['missing_full_input_hashes'] += 1
            # Do not treat a missing block as a known mismatch or a full prefix.
            usable = 0
        else:
            usable = full_count
        if len(hashes) > full_count:
            anomalies['ignored_partial_or_extra_hashes'] += 1
        if 'parent_chat_id' in raw and (type(raw.get('parent_chat_id')) is not int
                                        or type(raw.get('chat_id')) is not int):
            raise ValueError(f'Invalid parent/chat ID at file row {index}')
        records.append({
            'file_index': index, 'timestamp': timestamp, 'input_length': length,
            'full_blocks': usable, 'hashes': tuple(hashes[:usable]),
            'chat_id': raw.get('chat_id'), 'parent_chat_id': raw.get('parent_chat_id'),
        })
    return records, anomalies


def ordered_lcp(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def stats(values):
    if not values:
        return {'count': 0}
    values = sorted(values)
    return {
        'count': len(values), 'min': values[0], 'median': statistics.median(values),
        'p90': values[int(.9 * (len(values) - 1))], 'max': values[-1],
    }


def pair(current, prior, block_size, *, lcp=None, require_interior=True):
    if not current['full_blocks'] or not prior['full_blocks']:
        return None
    x = ordered_lcp(current['hashes'], prior['hashes']) if lcp is None else lcp
    strict_interior = x < min(current['full_blocks'], prior['full_blocks'])
    if require_interior and not strict_interior:
        return None  # Append / identical at complete-block resolution is inconclusive.
    shared = x * block_size
    upper_exclusive = (shared + block_size if strict_interior
                       else min(current['input_length'], prior['input_length']) + 1)
    return {
        'file_index': current['file_index'], 'prior_file_index': prior['file_index'],
        'timestamp': current['timestamp'], 'prior_timestamp': prior['timestamp'],
        'prior_timestamp_strictly_earlier': prior['timestamp'] < current['timestamp'],
        'known_parent': current['parent_chat_id'] == prior['chat_id']
        if current['parent_chat_id'] not in (None, -1) else None,
        'chat_id': current['chat_id'], 'parent_chat_id': current['parent_chat_id'],
        'input_length': current['input_length'], 'prior_input_length': prior['input_length'],
        'lcp_full_blocks': x, 'shared_tokens_lower_bound': shared,
        'lcp_tokens_upper_bound_exclusive': upper_exclusive,
        'strict_interior_at_block_resolution': strict_interior,
        'match_exhausts_current_full_blocks': x == current['full_blocks'],
        'match_exhausts_prior_full_blocks': x == prior['full_blocks'],
        'current_tail_tokens_upper_bound': current['input_length'] - shared,
        'current_tail_tokens_lower_bound': max(
            0, current['input_length'] - (upper_exclusive - 1)),
        'prior_input_longer_than_current': prior['input_length'] > current['input_length'],
    }


def summarize_pairs(pairs):
    deep = [r for r in pairs if r['shared_tokens_lower_bound'] >= 1024]
    return {
        'strict_interior_pairs': len(pairs),
        'shared_at_least_512': sum(r['shared_tokens_lower_bound'] >= 512 for r in pairs),
        'shared_at_least_1024': len(deep),
        'shared_at_least_1024_prior_input_longer_than_current': sum(
            r['prior_input_longer_than_current'] for r in deep),
        'shared_at_least_1024_selected_witness_strictly_earlier': sum(
            r['prior_timestamp_strictly_earlier'] for r in deep),
        'shared_at_least_1024_selected_witness_longer_and_strictly_earlier': sum(
            r['prior_input_longer_than_current'] and r['prior_timestamp_strictly_earlier']
            for r in deep),
        'shared_tokens_lower_bound': stats([r['shared_tokens_lower_bound'] for r in pairs]),
        'current_tail_tokens_upper_bound': stats([
            r['current_tail_tokens_upper_bound'] for r in pairs]),
        'current_tail_upper_bound_given_shared_ge_1024': stats([
            r['current_tail_tokens_upper_bound'] for r in deep]),
        'current_tail_upper_le_512_shared_ge_1024': sum(
            r['current_tail_tokens_upper_bound'] <= 512
            and r['shared_tokens_lower_bound'] >= 1024 for r in pairs),
        'current_tail_upper_le_1024_shared_ge_1024': sum(
            r['current_tail_tokens_upper_bound'] <= 1024
            and r['shared_tokens_lower_bound'] >= 1024 for r in pairs),
    }


def summarize_max_prefix(pairs):
    deep = [r for r in pairs if r['shared_tokens_lower_bound'] >= 1024]
    return {
        'requests_with_earlier_full_block_request': len(pairs),
        'matched_at_least_512': sum(r['shared_tokens_lower_bound'] >= 512 for r in pairs),
        'matched_at_least_1024': len(deep),
        'max_match_strict_interior_at_least_1024': sum(
            r['strict_interior_at_block_resolution'] for r in deep),
        'max_match_exhausts_current_full_blocks_at_least_1024': sum(
            r['match_exhausts_current_full_blocks'] for r in deep),
        'max_match_exhausts_prior_full_blocks_at_least_1024': sum(
            r['match_exhausts_prior_full_blocks'] for r in deep),
        'matched_tokens_lower_bound': stats([r['shared_tokens_lower_bound'] for r in pairs]),
        'current_tail_upper_bound_given_matched_ge_1024': stats([
            r['current_tail_tokens_upper_bound'] for r in deep]),
    }


def analyze(raw_rows, source):
    block_size = source['block_size']
    records, anomalies = prepare_rows(raw_rows, block_size)
    inversions = sum(records[i]['timestamp'] < records[i-1]['timestamp']
                     for i in range(1, len(records)))
    equal_adjacent = sum(records[i]['timestamp'] == records[i-1]['timestamp']
                         for i in range(1, len(records)))
    # Stable timestamp sorting applies ONLY to the fixed first-N file records.
    chronological = sorted(records, key=lambda r: (r['timestamp'], r['file_index']))
    any_prior_interior, max_prior_prefix, parent_pairs = [], [], []
    earlier_interior, earlier_max_prefix, earlier_parent_pairs = [], [], []
    dominated, earlier_dominated = Counter(), Counter()
    parent_counts = Counter()
    latest_by_chat, earliest_by_chat = {}, {}
    # A branch is evidenced only when the NEXT complete block differs. A prior
    # ending at the shared node, or sharing an additional block, cannot qualify.
    trie = {'children': {}, 'latest_seen': None, 'earliest_seen': None}
    for time_index, current in enumerate(chronological):
        current['time_index'] = time_index
        if current['full_blocks']:
            node = trie
            selected, selected_earlier = None, None
            max_selected = (0, node['latest_seen']) if node['latest_seen'] is not None else None
            max_earlier = ((0, node['earliest_seen']) if node['earliest_seen'] is not None
                           and node['earliest_seen']['timestamp'] < current['timestamp'] else None)
            for depth, h in enumerate(current['hashes']):
                alternatives = (child['latest_seen'] for key, child in node['children'].items()
                                if key != h and child['latest_seen'] is not None)
                latest_alternative = max(alternatives, key=lambda r: r['time_index'],
                                         default=None)
                if latest_alternative is not None:
                    selected = (depth, latest_alternative)
                earlier_alternatives = (
                    child['earliest_seen'] for key, child in node['children'].items()
                    if key != h and child['earliest_seen'] is not None
                    and child['earliest_seen']['timestamp'] < current['timestamp'])
                earlier_alternative = max(earlier_alternatives,
                                          key=lambda r: r['time_index'], default=None)
                if earlier_alternative is not None:
                    selected_earlier = (depth, earlier_alternative)
                next_node = node['children'].get(h)
                if next_node is None:
                    break
                node = next_node
                max_selected = (depth + 1, node['latest_seen'])
                if (node['earliest_seen'] is not None
                        and node['earliest_seen']['timestamp'] < current['timestamp']):
                    max_earlier = (depth + 1, node['earliest_seen'])
            any_result, earlier_result = None, None
            if selected is not None:
                any_result = pair(current, selected[1], block_size, lcp=selected[0])
                if any_result is not None:
                    any_prior_interior.append(any_result)
            if selected_earlier is not None:
                earlier_result = pair(current, selected_earlier[1], block_size,
                                      lcp=selected_earlier[0])
                if earlier_result is not None:
                    earlier_interior.append(earlier_result)
            if max_selected is not None:
                max_result = pair(current, max_selected[1], block_size,
                                  lcp=max_selected[0], require_interior=False)
                max_prior_prefix.append(max_result)
                if (any_result is not None
                        and any_result['shared_tokens_lower_bound'] >= 1024):
                    if max_result['lcp_full_blocks'] > any_result['lcp_full_blocks']:
                        dominated['any_interior_ge_1024_deeper_max_prefix'] += 1
                    elif max_result['strict_interior_at_block_resolution']:
                        dominated['any_interior_ge_1024_equal_max_strict'] += 1
                    else:
                        dominated['any_interior_ge_1024_equal_max_nonstrict_donor'] += 1
            if max_earlier is not None:
                earlier_max_result = pair(current, max_earlier[1], block_size,
                                          lcp=max_earlier[0], require_interior=False)
                earlier_max_prefix.append(earlier_max_result)
                if (earlier_result is not None
                        and earlier_result['shared_tokens_lower_bound'] >= 1024):
                    if earlier_max_result['lcp_full_blocks'] > earlier_result['lcp_full_blocks']:
                        earlier_dominated['earlier_interior_ge_1024_deeper_earlier_max'] += 1
                    else:
                        earlier_dominated['earlier_interior_ge_1024_at_earlier_max'] += 1

        parent_id = current['parent_chat_id']
        if parent_id is not None:
            if parent_id == -1:
                parent_counts['root_rows'] += 1
            elif parent_id in latest_by_chat:
                parent_counts['resolved_prior_parent_rows'] += 1
                result = pair(current, latest_by_chat[parent_id], block_size)
                if result is not None:
                    parent_pairs.append(result)
                earliest_parent = earliest_by_chat[parent_id]
                if earliest_parent['timestamp'] < current['timestamp']:
                    parent_counts['parent_strictly_earlier_timestamp_rows'] += 1
                    earlier_result = pair(current, earliest_parent, block_size)
                    if earlier_result is not None:
                        earlier_parent_pairs.append(earlier_result)
            else:
                parent_counts['parent_not_earlier_in_sample'] += 1
        chat_id = current['chat_id']
        if chat_id is not None:
            if chat_id in latest_by_chat:
                parent_counts['duplicate_chat_id_rows'] += 1
            else:
                earliest_by_chat[chat_id] = current
            latest_by_chat[chat_id] = current

        if current['full_blocks']:
            node = trie
            node['latest_seen'] = current
            if node['earliest_seen'] is None:
                node['earliest_seen'] = current
            for h in current['hashes']:
                node = node['children'].setdefault(
                    h, {'children': {}, 'latest_seen': None, 'earliest_seen': None})
                node['latest_seen'] = current
                if node['earliest_seen'] is None:
                    node['earliest_seen'] = current

    return {
        'rows': len(records), 'block_size': block_size,
        'file_order_timestamp_inversions': inversions,
        'file_order_adjacent_timestamp_ties': equal_adjacent,
        'comparison_order': 'stable timestamp order within the first-N file rows only',
        'sample_scope': ('first-N file rows only; strict earlier timestamp proves arrival '
                         'precedence, not request completion, cache installation, '
                         'SPC placement/residency, or cache misses'),
        'anomalies': dict(anomalies),
        'any_prior_strict_interior': summarize_pairs(any_prior_interior),
        'any_prior_strict_interior_strict_earlier_timestamp': summarize_pairs(earlier_interior),
        'maximum_available_prior_prefix': summarize_max_prefix(max_prior_prefix),
        'maximum_available_prior_prefix_strict_earlier_timestamp': summarize_max_prefix(
            earlier_max_prefix),
        'strict_interior_vs_maximum_prefix': dict(dominated),
        'strict_earlier_interior_vs_strict_earlier_maximum_prefix': dict(earlier_dominated),
        'known_parent': dict(parent_counts, **summarize_pairs(parent_pairs)),
        'known_parent_strict_earlier_timestamp': summarize_pairs(earlier_parent_pairs),
        'examples_any_prior_interior': [r for r in any_prior_interior
                                        if r['shared_tokens_lower_bound'] >= 1024][:12],
        'examples_any_prior_interior_strict_earlier_timestamp': [
            r for r in earlier_interior if r['shared_tokens_lower_bound'] >= 1024][:12],
        'examples_maximum_prefix': [r for r in max_prior_prefix
                                    if r['shared_tokens_lower_bound'] >= 1024][:12],
        'examples_known_parent': [r for r in parent_pairs if r['shared_tokens_lower_bound'] >= 512][:12],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--sources', nargs='+', choices=tuple(SOURCES),
                        default=list(SOURCES))
    parser.add_argument('--records', type=int, default=MAX_RECORDS)
    parser.add_argument('--byte-cap', type=int, default=MAX_BYTES)
    parser.add_argument('--reanalyze-existing', action='store_true',
                        help='Verify saved samples and recompute derived summaries offline')
    args = parser.parse_args()
    if not 0 < args.records <= MAX_RECORDS or not 0 < args.byte_cap <= MAX_BYTES:
        parser.error('Hard caps: at most 1000 records and 10 MiB per source')
    if args.reanalyze_existing and not args.out.is_dir():
        parser.error('Existing sample directory is required for offline reanalysis')
    if args.reanalyze_existing and any(
            (args.out / f'{name}.summary.v2.json').exists() for name in args.sources):
        parser.error('v2 derived summary already exists; preserve it and use another output')
    if not args.reanalyze_existing and args.out.exists() and any(args.out.iterdir()):
        parser.error('Output directory is nonempty; choose a new --out to preserve raw samples')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.reanalyze_existing:
        manifest = json.loads((args.out / 'manifest.json').read_text())
        manifest['reanalyzed_utc'] = datetime.now(timezone.utc).isoformat()
    else:
        manifest = {'started_utc': datetime.now(timezone.utc).isoformat(), 'results': {}}
    failed = False
    for name in args.sources:
        source = SOURCES[name]
        try:
            sample_path = args.out / f'{name}.jsonl'
            if args.reanalyze_existing:
                previous = json.loads((args.out / f'{name}.summary.json').read_text())
                provenance = previous['provenance']
                if (source_urls(source) != provenance['source']
                        or sample_path.stat().st_size > args.byte_cap):
                    raise ValueError('Saved sample provenance or byte cap mismatch')
                raw = sample_path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != provenance['saved_sample_sha256']:
                    raise ValueError('Saved sample SHA256 mismatch')
                if raw and not raw.endswith(b'\n'):
                    raise ValueError('Saved sample contains an incomplete JSONL line')
                rows = [json.loads(line) for line in raw.splitlines()]
                if len(rows) != provenance['records_saved'] or len(rows) > args.records:
                    raise ValueError('Saved sample record count mismatch')
            else:
                rows, provenance = fetch_sample(source, sample_path,
                                                record_limit=args.records, byte_cap=args.byte_cap)
            summary = analyze(rows, source)
            summary['provenance'] = provenance
            if args.reanalyze_existing:
                summary['reanalyzed_utc'] = manifest['reanalyzed_utc']
            summary_name = f'{name}.summary.v2.json' if args.reanalyze_existing else f'{name}.summary.json'
            (args.out / summary_name).write_text(
                json.dumps(summary, indent=2, sort_keys=True) + '\n')
            manifest['results'][name] = {
                'status': provenance['stop_reason'], 'records': len(rows),
                'summary': summary_name, 'sample': f'{name}.jsonl',
            }
            print(f'{name}: {len(rows)} records; {provenance["bytes_read"]} bytes read; '
                  f'any interior >=1024: '
                  f'{summary["any_prior_strict_interior"]["shared_at_least_1024"]}; '
                  f'max match >=1024: '
                  f'{summary["maximum_available_prior_prefix"]["matched_at_least_1024"]}')
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            failed = True
            manifest['results'][name] = {'status': 'error', 'error': str(exc)}
            print(f'{name}: ERROR {exc}')
    manifest_name = 'manifest.v2.json' if args.reanalyze_existing else 'manifest.json'
    (args.out / manifest_name).write_text(json.dumps(manifest, indent=2) + '\n')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
