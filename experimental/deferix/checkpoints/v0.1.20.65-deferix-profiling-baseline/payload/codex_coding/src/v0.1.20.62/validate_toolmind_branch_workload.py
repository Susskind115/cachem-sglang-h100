"""Independent, offline audit of the bounded ToolMind branch workload.

Use --fixture-only before the builder output exists. No full-dataset scan is
performed: source replay reads at most 2048 rows / 64 MiB per selected file.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / 'codex_coding/results/v0.1.20.60/quality_comb_suffix64/workload.json'
OUT = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_v1'
DATA = Path('/data-aisoft/zhujianian/Uneed/huggingface_download/ToolMind')
MODEL = Path('/home/wuhang/models/Qwen3.5-35B-A3B')
OLD_SHA256 = '386c26c0b780e03c421067df5c776c6d3087c665bc00914bd245242219ceb98a'
SOURCE_ORDER = ('graph_syn_datasets/graphsyn.jsonl',
                'open_datasets/APIGen-MT-5k-query.jsonl',
                'open_datasets/tau-train-query.jsonl')
SOURCE_ROW_LIMIT = 2048
SOURCE_BYTE_LIMIT = 64 * 1024 * 1024
SOURCE_HEAD_LIMIT = 65536
SUFFIX_FIELDS = ('sharegpt_id', 'sharegpt_row_index',
                 'sharegpt_message_index', 'suffix_text_sha256', 'original_suffix_tokens')
SEEDS = {'source': 20261009, 'endpoints': 20261010,
         'order': 20261011, 'suffix_assignment': 20261012}


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def json_sha(value):
    return sha_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                separators=(',', ':')).encode())


def workload_hash(value):
    return sha_bytes(json.dumps(value, sort_keys=True, ensure_ascii=True).encode())


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)))


def fixture():
    raw = OLD.read_bytes()
    digest = sha_bytes(raw)
    if digest != OLD_SHA256:
        raise ValueError(f'Old fixture changed: {digest}, expected {OLD_SHA256}')
    fixture_workload = json.loads(raw)
    jobs = fixture_workload['jobs']
    if len(jobs) != 1024:
        raise ValueError(f'Old fixture job count is {len(jobs)}, expected 1024')
    suffixes = []
    for job in jobs:
        suffix = job['tokens'][job['endpoint']:]
        if len(suffix) != job['suffix_tokens'] or not 1 <= len(suffix) <= 64:
            raise ValueError(f'Invalid old fixture suffix at {job["original_index"]}')
        suffixes.append((tuple(suffix), *(job[field] for field in SUFFIX_FIELDS)))
    if len(set(suffixes)) != 1024:
        raise ValueError('Old fixture has duplicate suffix/provenance identities')
    lengths = [len(x[0]) for x in suffixes]
    stats = (min(lengths), statistics.mean(lengths), statistics.median(lengths), max(lengths))
    if stats != (1, 33.0888671875, 25, 64):
        raise ValueError(f'Old fixture suffix distribution changed: {stats}')
    tokenizer_hashes = fixture_workload['contract']['tokenizer']['files_sha256']
    if set(tokenizer_hashes) != {'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'}:
        raise ValueError('Old fixture tokenizer hash fields changed')
    return jobs, Counter(suffixes), {'file_sha256': digest, 'jobs': len(jobs),
                               'suffix_min': stats[0], 'suffix_mean': stats[1],
                               'suffix_p50': stats[2], 'suffix_max': stats[3],
                               'tokenizer_files_sha256': tokenizer_hashes,
                               'fixture_jobs_sha256': workload_hash(jobs),
                               'suffix_identity_multiset_sha256': json_sha(sorted(suffixes))}


class Audit:
    def __init__(self):
        self.errors = []
        self.checks = {}

    def check(self, name, valid, detail=None):
        self.checks[name] = bool(valid)
        if not valid:
            self.errors.append({'check': name, 'detail': str(detail)[:400]})


def histogram(values):
    edges = (1024, 2048, 3072, 4096, 5120, 6144, 7169)
    return [sum(lo <= n < hi for n in values)
            for lo, hi in zip(edges, edges[1:])]


def check_jobs(workload, old_jobs, old_suffixes, audit):
    jobs = workload['jobs']
    # The appended suffix starts with the trunk token at endpoint: claimed vs actual differ.
    audit.check('first_token_collision_negative_control',
                lcp([3, 4, 7, 8], [3, 4, 7, 9]) == 3 != 2)
    audit.check('total_jobs_1032', len(jobs) == 1032, len(jobs))
    producers = [(i, j) for i, j in enumerate(jobs) if j.get('role') == 'producer']
    consumers = [(i, j) for i, j in enumerate(jobs) if j.get('role') == 'consumer']
    audit.check('roles_and_counts', len(producers) == 8 and len(consumers) == 1024,
                Counter(j.get('role') for j in jobs))
    audit.check('original_index_sequential',
                all(j.get('original_index') == i for i, j in enumerate(jobs)))
    audit.check('producer_first_eight', all(j.get('role') == 'producer' for j in jobs[:8])
                and all(j.get('role') == 'consumer' for j in jobs[8:]))
    if len(producers) != 8 or len(consumers) != 1024:
        return {}
    by_family = {j['family']: (i, j) for i, j in producers}
    audit.check('producer_family_once', set(by_family) == set(range(8)))
    if set(by_family) != set(range(8)):
        return {}
    trunks = {family: job['tokens'] for family, (_, job) in by_family.items()}
    audit.check('producer_trunks_8192', all(len(t) == 8192 for t in trunks.values()))
    audit.check('producer_fields_and_index', all(
        i == f and j.get('family_ordinal') == -1 and j.get('endpoint') == 8192
        and j.get('suffix_tokens') == 0 and set(j) == {
            'tokens', 'family', 'family_ordinal', 'role', 'endpoint', 'suffix_tokens',
            'original_index'} for f, (i, j) in by_family.items()))
    overlaps = {(a, b): lcp(trunks[a], trunks[b]) for a in range(8) for b in range(a + 1, 8)}
    audit.check('trunk_pairwise_lcp_lt_256', all(n < 256 for n in overlaps.values()), overlaps)
    suffixes = Counter()
    counts = Counter()
    endpoints = defaultdict(list)
    actual_lcp_mismatches = []
    prefix_mismatches = []
    suffix_size_mismatches = []
    dependency_mismatches = []
    seen = set()
    duplicates = []
    ordinal_errors = []
    fixture_indices = []
    wrong_fixture_records = []
    unexpected_fields = []
    expected_consumer_fields = {'tokens', 'family', 'family_ordinal', 'role', 'consumer',
        'endpoint', 'suffix_tokens', 'producer_original_index',
        'suffix_fixture_original_index', 'original_index', *SUFFIX_FIELDS}
    for index, job in consumers:
        family = job.get('family')
        if family not in trunks:
            audit.errors.append({'check': 'consumer_family', 'detail': str((index, family))})
            continue
        ordinal = counts[family]
        counts[family] += 1
        if job.get('family_ordinal') != ordinal:
            ordinal_errors.append((index, job.get('family_ordinal'), ordinal))
        if job.get('consumer') != ordinal or job.get('producer_original_index') != family:
            dependency_mismatches.append((index, family, job.get('consumer'),
                                          job.get('producer_original_index')))
        if set(job) != expected_consumer_fields:
            unexpected_fields.append((index, sorted(set(job) ^ expected_consumer_fields)))
        fixture_index = job.get('suffix_fixture_original_index')
        if not isinstance(fixture_index, int) or isinstance(fixture_index, bool) or not 0 <= fixture_index < 1024:
            wrong_fixture_records.append((index, fixture_index))
            continue
        fixture_indices.append(fixture_index)
        end = job.get('endpoint')
        tokens = job.get('tokens')
        if not isinstance(end, int) or isinstance(end, bool) or not isinstance(tokens, list):
            prefix_mismatches.append((index, 'invalid endpoint or tokens'))
            continue
        endpoints[family].append(end)
        if not 1024 <= end <= 7168 or tokens[:end] != trunks[family][:end]:
            prefix_mismatches.append((index, end))
            continue
        suffix = tuple(tokens[end:])
        if not 1 <= len(suffix) <= 64 or job.get('suffix_tokens') != len(suffix):
            suffix_size_mismatches.append((index, len(suffix), job.get('suffix_tokens')))
        suffixes[(suffix, *(job.get(field) for field in SUFFIX_FIELDS))] += 1
        old = old_jobs[fixture_index]
        if (old.get('original_index') != fixture_index
                or tuple(old['tokens'][old['endpoint']:]) != suffix
                or any(job.get(field) != old[field] for field in SUFFIX_FIELDS)):
            wrong_fixture_records.append((index, fixture_index))
        # A first-token collision is a real LCP error, not an endpoint.
        actual = lcp(tokens, trunks[family])
        if actual != end:
            actual_lcp_mismatches.append((index, end, actual, suffix[0] if suffix else None,
                                          trunks[family][end]))
        identity = tuple(tokens)
        if identity in seen:
            duplicates.append(index)
        seen.add(identity)
        producer_index = by_family[family][0]
        if producer_index >= index:
            dependency_mismatches.append((index, producer_index, 'producer not earlier'))
    audit.check('consumer_family_counts', counts == Counter({f: 128 for f in range(8)}), counts)
    audit.check('family_ordinal_in_order', not ordinal_errors, ordinal_errors[:10])
    audit.check('consumer_fields_no_quality_id', not unexpected_fields, unexpected_fields[:10])
    audit.check('fixture_index_bijection_and_exact_record',
                sorted(fixture_indices) == list(range(1024)) and not wrong_fixture_records,
                wrong_fixture_records[:10])
    audit.check('endpoints_in_range_unique', all(len(v) == len(set(v)) == 128 for v in endpoints.values()),
                {f: (len(v), len(set(v))) for f, v in endpoints.items()})
    endpoint_rng = random.Random(SEEDS['endpoints'])
    expected_endpoints = {f: endpoint_rng.sample(range(1024, 7169), 128) for f in range(8)}
    audit.check('seeded_endpoint_order_exact',
                all(endpoints[f] == expected_endpoints[f] for f in range(8)),
                {f: next(((i, a, b) for i, (a, b) in
                          enumerate(zip(endpoints[f], expected_endpoints[f])) if a != b), None)
                 for f in range(8) if endpoints[f] != expected_endpoints[f]})
    order_rng = random.Random(SEEDS['order'])
    expected_order = []
    for ordinal in range(128):
        shuffled = list(range(8))
        order_rng.shuffle(shuffled)
        expected_order.extend((f, ordinal) for f in shuffled)
    actual_order = [(j['family'], j['family_ordinal']) for _, j in consumers]
    audit.check('seeded_family_round_order_exact', actual_order == expected_order,
                next(((i, a, b) for i, (a, b) in enumerate(zip(actual_order, expected_order))
                      if a != b), None))
    audit.check('exact_trunk_prefix', not prefix_mismatches, prefix_mismatches[:10])
    audit.check('suffix_len_1_to_64_unpadded', not suffix_size_mismatches, suffix_size_mismatches[:10])
    audit.check('suffix_and_provenance_multiset_matches_fixture', suffixes == old_suffixes,
                {'missing': list((old_suffixes - suffixes).items())[:2],
                 'extra': list((suffixes - old_suffixes).items())[:2]})
    audit.check('actual_lcp_is_endpoint', not actual_lcp_mismatches, actual_lcp_mismatches[:10])
    audit.check('unique_consumer_prompts', not duplicates and len(seen) == 1024, duplicates[:10])
    audit.check('producer_precedes_consumers', not dependency_mismatches, dependency_mismatches[:10])
    audit.check('no_64_token_grid', sum(end % 64 != 0 for values in endpoints.values()
                                        for end in values) > 0)
    return {'trunk_pairwise_lcp': {f'{a}-{b}': n for (a, b), n in overlaps.items()},
            'actual_lcp_mismatches': actual_lcp_mismatches[:20],
            'first_token_collision_count': sum(actual > end for _, end, actual, _, _
                                               in actual_lcp_mismatches),
            'premature_lcp_mismatch_count': sum(actual < end for _, end, actual, _, _
                                               in actual_lcp_mismatches),
            'endpoints_by_family': {str(f): {'count': len(v), 'unique': len(set(v)),
                'min': min(v), 'max': max(v), 'histogram_1024_to_7168': histogram(v),
                'sha256_sorted': json_sha(sorted(v)), 'sorted_values': sorted(v)}
                for f, v in sorted(endpoints.items()) if v},
            'suffix_identity_multiset_sha256': json_sha(sorted(suffixes.elements())),
            'suffix_length_distribution': {'min': min(j['suffix_tokens'] for _, j in consumers),
                'mean': statistics.mean(j['suffix_tokens'] for _, j in consumers),
                'p50': statistics.median(j['suffix_tokens'] for _, j in consumers),
                'max': max(j['suffix_tokens'] for _, j in consumers)},
            'consumer_prompt_count_unique': len(seen)}


def check_contract(payloads, old_report, audit):
    contract = payloads['workload']['contract']
    construction = payloads['construction']
    sources = payloads['sources']
    builder = payloads['builder_validation']
    jobs = payloads['workload']['jobs']
    expected_shape = {'families': 8, 'requests_per_family': 128,
                      'consumer_requests': 1024, 'producer_requests': 8,
                      'total_requests': 1032, 'requests': 1032, 'source_requests': 8}
    audit.check('contract_1032_not_fixture_1024',
                all(contract.get(k) == value for k, value in expected_shape.items()),
                {k: contract.get(k) for k in expected_shape})
    audit.check('contract_seeds', contract.get('seeds') == SEEDS
                and construction.get('seeds') == SEEDS)
    audit.check('contract_geometry', contract.get('family_shape') == {
        'trunk_tokens': 8192, 'endpoint_low_inclusive': 1024,
        'endpoint_high_inclusive': 7168,
        'endpoint_sampling': 'uniform_without_replacement_per_family',
        'suffix': 'unmodified_capped_ShareGPT_fixture_token_ids',
        'suffix_max_tokens': 64, 'short_suffix_padding': False})
    audit.check('offline_synthetic_contract',
                all(obj.get('synthetic') is True and obj.get('no_inference') is True
                    for obj in (contract, construction)) and contract.get('cold_start') is True
                and contract.get('business_warmup_requests') == 0)
    fixture_contract = contract.get('fixture', {})
    audit.check('fixture_file_and_job_hash',
                fixture_contract.get('file') == str(OLD)
                and fixture_contract.get('tokens_sha256') == old_report['fixture_jobs_sha256']
                and construction.get('suffix_fixture_tokens_sha256') == old_report['fixture_jobs_sha256'])
    tokenizer_meta = contract.get('tokenizer', {})
    audit.check('model_tokenizer_contract', tokenizer_meta.get('path') == str(MODEL)
                and all(meta == old_report['tokenizer_files_sha256'] for meta in (
                    tokenizer_meta.get('files_sha256'), sources.get('model_tokenizer_files_sha256'))))
    actual_hashes = {}
    for name in old_report['tokenizer_files_sha256']:
        with (MODEL / name).open('rb') as stream:
            actual_hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    audit.check('model_tokenizer_files_local_sha256',
                actual_hashes == old_report['tokenizer_files_sha256'], actual_hashes)
    template_digest = sha_bytes((MODEL / 'chat_template.jinja').read_bytes())
    audit.check('chat_template_file_sha256',
                template_digest == tokenizer_meta.get('chat_template_sha256')
                == sources.get('model_chat_template_sha256'))
    token_digest = workload_hash(jobs)
    ids_digest = workload_hash([j['tokens'] for j in jobs])
    audit.check('workload_jobs_sha256', token_digest == contract.get('tokens_sha256')
                == construction.get('tokens_sha256') == builder.get('tokens_sha256'))
    audit.check('workload_tokens_only_sha256', ids_digest == construction.get('token_ids_only_sha256')
                == builder.get('token_ids_only_sha256'))
    audit.check('source_limits_manifest', construction.get('limits') == {
        'rows_per_file': SOURCE_ROW_LIMIT, 'bytes_per_file': SOURCE_BYTE_LIMIT,
        'minimum_line_bytes_prefilter': 8192})
    audit.check('cross_file_scans_match', sources.get('scans') == construction.get('scans')
                and sources.get('rejected') == construction.get('source_rejections'))
    audit.check('builder_summary_shape', builder.get('shape') == {
        'families': 8, 'consumer_requests': 1024, 'producer_requests': 8,
        'total_requests': 1032, 'requests_per_family': 128})
    return {'workload_jobs_sha256': token_digest, 'token_ids_only_sha256': ids_digest,
            'tokenizer_files_sha256': actual_hashes,
            'chat_template_file_sha256': template_digest,
            'fixture_file_sha256': old_report['file_sha256']}


def bounded_source(path):
    lines, count, stop = [], 0, 'eof'
    with path.open('rb') as stream:
        while len(lines) < SOURCE_ROW_LIMIT:
            remaining = SOURCE_BYTE_LIMIT - count
            if remaining <= 0:
                stop = 'byte_limit'
                break
            line = stream.readline(remaining)
            if not line:
                break
            if len(line) == remaining and not line.endswith(b'\n'):
                stop = 'byte_limit_before_complete_line'
                break
            lines.append(line)
            count += len(line)
        else:
            stop = 'row_limit'
    return lines, count, stop


def check_sources(workload, sources, construction, audit):
    from transformers import AutoTokenizer

    families = sources.get('families', [])
    scans = sources.get('scans', [])
    audit.check('eight_source_metadata_records', len(families) == 8)
    audit.check('source_priority_and_limits',
                1 <= len(scans) <= 3
                and [s.get('file') for s in scans]
                == [str(DATA / name) for name in SOURCE_ORDER[:len(scans)]])
    if len(families) != 8 or not scans:
        return []
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                               trust_remote_code=False)
    audit.check('loaded_template_matches_file',
                sha_bytes(tokenizer.chat_template.encode())
                == sources.get('model_chat_template_sha256'))
    records = []
    selected_by_file = defaultdict(list)
    for f, item in enumerate(families):
        relative = item.get('file_relative')
        audit.check(f'source_{f}_identity', item.get('family') == f
                    and relative in SOURCE_ORDER
                    and item.get('file') == str(DATA / relative)
                    and item.get('truncation_tokens') == 8192)
        if relative in SOURCE_ORDER:
            selected_by_file[relative].append((f, item))
    audit.check('source_fallback_only_if_needed',
                all(not selected_by_file.get(SOURCE_ORDER[i])
                    or sum(len(selected_by_file.get(n, [])) for n in SOURCE_ORDER[:i]) < 8
                    for i in range(1, 3)))
    rng = random.Random(SEEDS['source'])
    total_evaluated = 0
    scan_report = []
    for scan in scans:
        relative = Path(scan['file']).relative_to(DATA).as_posix()
        if relative not in SOURCE_ORDER:
            audit.check('source_scan_valid_path', False, relative)
            continue
        path = DATA / relative
        lines, n_bytes, stop = bounded_source(path)
        audit.check(f'source_scan_{relative}_limits_and_counts',
                    scan.get('max_rows') == SOURCE_ROW_LIMIT
                    and scan.get('max_bytes') == SOURCE_BYTE_LIMIT
                    and scan.get('rows_read') == len(lines)
                    and scan.get('bytes_read') == n_bytes
                    and scan.get('stop') == stop, (len(lines), n_bytes, stop))
        permutation = list(range(len(lines)))
        rng.shuffle(permutation)
        n = scan.get('candidate_rows_evaluated')
        audit.check(f'source_scan_{relative}_evaluated_bound',
                    isinstance(n, int) and 0 <= n <= len(lines), n)
        n = min(len(lines), max(0, n)) if isinstance(n, int) else 0
        ranks = {row: rank for rank, row in enumerate(permutation[:n])}
        selected = selected_by_file.get(relative, [])
        selected_rows = [item.get('row_index_0based') for _, item in selected]
        selected_ranks = [ranks.get(row, -1) for row in selected_rows]
        audit.check(f'source_scan_{relative}_seeded_selection_order',
                    all(rank >= 0 for rank in selected_ranks)
                    and selected_ranks == sorted(selected_ranks)
                    and (not selected_ranks or selected_ranks[-1] == n - 1),
                    {'rows': selected_rows, 'ranks': selected_ranks, 'evaluated': n})
        total_evaluated += n
        audit.check(f'source_scan_{relative}_selected_so_far',
                    scan.get('selected_so_far') == sum(len(selected_by_file.get(key, []))
                    for key in SOURCE_ORDER[:SOURCE_ORDER.index(relative) + 1]))
        for f, item in selected:
            row_index = item.get('row_index_0based')
            if not isinstance(row_index, int) or not 0 <= row_index < len(lines):
                audit.check(f'source_{f}_bounded_row', False, row_index)
                continue
            line = lines[row_index]
            row = json.loads(line)
            messages, tools = row['conversations'], row['tools']
            last = max((i for i, msg in enumerate(messages) if isinstance(msg, dict)
                        and msg.get('role') == 'assistant'), default=-1)
            audit.check(f'source_{f}_last_assistant_exists', last >= 0)
            rendered = tokenizer.apply_chat_template(messages[:last], tools=tools,
                                                       tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(rendered, add_special_tokens=False)
            trunk = workload['jobs'][f]['tokens']
            expected_meta = {'line_sha256': sha_bytes(line),
                'rendered_prompt_sha256': sha_bytes(rendered.encode()),
                'source_input_tokens': len(ids), 'truncation_tokens': 8192,
                'last_assistant_index_0based': last, 'prefix_message_count': last,
                'tool_count': len(tools), 'tool_call_count_before_last_assistant': sum(
                    len(msg['tool_calls']) for msg in messages[:last]
                    if isinstance(msg, dict) and isinstance(msg.get('tool_calls'), list)),
                'trunk_tokens_sha256': workload_hash(trunk)}
            audit.check(f'source_{f}_metadata_and_content',
                        all(item.get(k) == value for k, value in expected_meta.items())
                        and len(ids) >= 8192 and trunk == ids[:8192],
                        {k: [item.get(k), v] for k, v in expected_meta.items()
                         if item.get(k) != v})
            records.append({'family': f, 'file': relative, 'row_index_0based': row_index,
                'line_sha256': expected_meta['line_sha256'],
                'rendered_prompt_sha256': expected_meta['rendered_prompt_sha256'],
                'source_input_tokens': len(ids), 'trunk_sha256': expected_meta['trunk_tokens_sha256'],
                'exact_8192_tokens': trunk == ids[:8192]})
        scan_report.append({'file': relative, 'rows_read': len(lines), 'bytes_read': n_bytes,
                            'stop': stop, 'head_64k_sha256': sha_bytes(b''.join(lines)[:SOURCE_HEAD_LIMIT]),
                            'selected_ranks_in_seeded_order': selected_ranks})
    audit.check('all_eight_sources_rerendered', len(records) == 8, len(records))
    audit.check('scan_rejections_account_for_candidates',
                total_evaluated == len(records) + sum(sources.get('rejected', {}).values()),
                {'evaluated': total_evaluated, 'selected': len(records),
                 'reported_rejections': sources.get('rejected')})
    return {'replayed': records, 'scans': scan_report,
            'limitation': 'Earlier rejected >=8192-byte candidates were not rerendered; '
                          'their eligibility and first-eight selection cannot be independently certified '
                          'under the eight-source render cap.'}


def check_builder_summary(workload, builder, geometry, audit):
    jobs = workload['jobs']
    consumers = jobs[8:]
    endpoints = [j['endpoint'] for j in consumers]
    suffix_lengths = [len(j['tokens']) - j['endpoint'] for j in consumers]
    prompt_lengths = [len(j['tokens']) for j in consumers]
    bins = {f'{lo}-{hi - 1}': sum(lo <= end < hi for end in endpoints)
            for lo, hi in zip((1024, 2048, 3072, 4096, 5120, 6144),
                              (2048, 3072, 4096, 5120, 6144, 7169))}
    def describe(values):
        return {'min': min(values), 'mean': statistics.mean(values),
                'median': statistics.median(values), 'max': max(values)}
    audit.check('builder_endpoint_summary_matches_independent',
                builder.get('endpoint_tokens') == describe(endpoints)
                and builder.get('endpoint_bins') == bins
                and builder.get('endpoints_mod64_nonzero')
                == sum(end % 64 != 0 for end in endpoints), bins)
    audit.check('builder_suffix_and_prompt_summary_matches_independent',
                builder.get('suffix_tokens') == describe(suffix_lengths)
                and builder.get('consumer_prompt_tokens') == describe(prompt_lengths))
    audit.check('builder_unique_prompts_matches_independent',
                builder.get('unique_prompts') == len({tuple(j['tokens']) for j in jobs}) == 1032)
    trunks = [j['tokens'] for j in jobs[:8]]
    pairwise = [[lcp(left, right) for right in trunks] for left in trunks]
    audit.check('builder_pairwise_lcp_matches_independent',
                builder.get('pairwise_trunk_lcp') == pairwise)
    audit.check('builder_assertion_manifest_complete',
                builder.get('assertions_passed') == len(builder.get('assertions', {})) == 147
                and all(value is True for value in builder.get('assertions', {}).values()))
    audit.check('builder_status_is_consistent_but_not_trusted',
                builder.get('status') == 'validated' and not audit.errors)
    return {'global_endpoint_bins': bins, 'global_endpoints_mod64_nonzero':
            sum(end % 64 != 0 for end in endpoints),
            'global_endpoint_distribution': describe(endpoints),
            'consumer_prompt_distribution': describe(prompt_lengths),
            'builder_assertions_reported': len(builder.get('assertions', {})),
            'max_pairwise_trunk_lcp': max(pairwise[i][j] for i in range(8) for j in range(i))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture-only', action='store_true')
    args = parser.parse_args()
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    old_jobs, old_suffixes, old_report = fixture()
    if args.fixture_only:
        print(json.dumps({'fixture': old_report, 'note': 'Builder output not examined'}, indent=2))
        return
    required = [OUT / n for n in ('workload.json', 'construction.json', 'sources.json',
                                   'builder_validation.json')]
    absent = [str(p) for p in required if not p.exists()]
    if absent:
        parser.error('Builder output not ready: ' + ', '.join(absent))
    payloads = {p.stem: json.loads(p.read_text()) for p in required}
    audit = Audit()
    report = {'fixture': old_report,
              'input_sha256': {p.name: sha_bytes(p.read_bytes()) for p in required},
              'geometry': check_jobs(payloads['workload'], old_jobs, old_suffixes, audit)}
    report['contract'] = check_contract(payloads, old_report, audit)
    report['source_evidence'] = check_sources(payloads['workload'], payloads['sources'],
                                              payloads['construction'], audit)
    report['summary_crosscheck'] = check_builder_summary(payloads['workload'],
        payloads['builder_validation'], report['geometry'], audit)
    report['checks'] = audit.checks
    report['issues'] = audit.errors
    report['status'] = 'validated' if not audit.errors else 'failed'
    output = OUT / 'independent_validation.json'
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'status': report['status'], 'issues': report['issues'],
                      'evidence': str(output)}, indent=2))
    if audit.errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
