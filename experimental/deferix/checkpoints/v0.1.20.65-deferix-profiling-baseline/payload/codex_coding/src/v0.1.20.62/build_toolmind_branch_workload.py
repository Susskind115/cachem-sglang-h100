"""Build a bounded, offline ToolMind prefix-replay workload; no inference."""

import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import random
import statistics


ROOT = Path(__file__).resolve().parents[3]
DATA = Path('/data-aisoft/zhujianian/Uneed/huggingface_download/ToolMind')
MODEL = Path('/home/wuhang/models/Qwen3.5-35B-A3B')
FIXTURE = ROOT / 'codex_coding/results/v0.1.20.60/quality_comb_suffix64/workload.json'
OUTPUT = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_v1'
FILES = ('graph_syn_datasets/graphsyn.jsonl',
         'open_datasets/APIGen-MT-5k-query.jsonl',
         'open_datasets/tau-train-query.jsonl')
SEEDS = {'source': 20261009, 'endpoints': 20261010,
         'order': 20261011, 'suffix_assignment': 20261012}
TRUNK = 8192
FAMILIES = 8
PER_FAMILY = 128
LOW, HIGH = 1024, 7168
MAX_ROWS, MAX_BYTES = 2048, 64 * 1024 * 1024
MIN_LINE_BYTES = 8192
OUTPUT_NAMES = ('workload.json', 'construction.json', 'sources.json',
                'builder_validation.json')


def sha(data):
    if isinstance(data, str):
        data = data.encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def canonical_hash(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=True).encode())


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lcp(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def distribution(values):
    ordered = sorted(values)
    return {'min': ordered[0], 'mean': statistics.mean(ordered),
            'median': statistics.median(ordered), 'max': ordered[-1]}


def bounded_lines(path):
    """Return complete physical lines within both limits, without reading past the byte cap."""
    lines = []
    read = 0
    stop = 'eof'
    with path.open('rb') as stream:
        while len(lines) < MAX_ROWS:
            remaining = MAX_BYTES - read
            if not remaining:
                stop = 'byte_limit'
                break
            line = stream.readline(remaining)
            if not line:
                break
            if not line.endswith(b'\n') and len(line) == remaining:
                stop = 'byte_limit_before_complete_line'
                break
            lines.append(line)
            read += len(line)
        else:
            stop = 'row_limit'
    return lines, {'file': str(path), 'rows_read': len(lines),
                   'bytes_read': read, 'stop': stop,
                   'max_rows': MAX_ROWS, 'max_bytes': MAX_BYTES}


def choose_sources(tokenizer):
    selected, scans = [], []
    rejected = Counter()
    rng = random.Random(SEEDS['source'])
    for relative in FILES:
        if len(selected) == FAMILIES:
            break
        path = DATA / relative
        lines, scan = bounded_lines(path)
        scan['candidate_order'] = 'seeded shuffle of bounded 0-based physical row indices'
        scan['candidate_rows_evaluated'] = 0
        scans.append(scan)
        indices = list(range(len(lines)))
        rng.shuffle(indices)
        for index in indices:
            if len(selected) == FAMILIES:
                break
            line = lines[index]
            scan['candidate_rows_evaluated'] += 1
            # This conservative byte-length screen saves tokenization, but biases source selection.
            if len(line) < MIN_LINE_BYTES:
                rejected['line_bytes_below_8192_prefilter'] += 1
                continue
            try:
                row = json.loads(line)
            except (UnicodeDecodeError, ValueError):
                rejected['invalid_json'] += 1
                continue
            if not isinstance(row, dict) or not isinstance(row.get('conversations'), list) or not isinstance(row.get('tools'), list):
                rejected['invalid_structure'] += 1
                continue
            messages = row['conversations']
            last = max((i for i, msg in enumerate(messages)
                        if isinstance(msg, dict) and msg.get('role') == 'assistant'), default=-1)
            if last < 0:
                rejected['no_existing_assistant'] += 1
                continue
            try:
                rendered = tokenizer.apply_chat_template(
                    messages[:last], tools=row['tools'], tokenize=False,
                    add_generation_prompt=True)
                ids = tokenizer.encode(rendered, add_special_tokens=False)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                rejected['template_or_encode_error'] += 1
                if len(scan.get('error_samples', [])) < 3:
                    scan.setdefault('error_samples', []).append(
                        {'row': index, 'error': f'{type(exc).__name__}: {str(exc)[:180]}'})
                continue
            if len(ids) < TRUNK:
                rejected['source_input_below_8192'] += 1
                continue
            trunk = ids[:TRUNK]
            if any(lcp(trunk, prior['tokens']) >= 256 for prior in selected):
                rejected['pairwise_lcp_at_least_256'] += 1
                continue
            selected.append({'file': str(path), 'file_relative': relative,
                             'row_index_0based': index, 'line_sha256': sha(line),
                             'rendered_prompt_sha256': sha(rendered),
                             'source_input_tokens': len(ids), 'truncation_tokens': TRUNK,
                             'last_assistant_index_0based': last,
                             'prefix_message_count': last,
                             'tool_count': len(row['tools']),
                             'tool_call_count_before_last_assistant': sum(
                                 len(msg.get('tool_calls') or []) for msg in messages[:last]
                                 if isinstance(msg, dict) and isinstance(msg.get('tool_calls'), list)),
                             'tokens': trunk})
        scan['selected_so_far'] = len(selected)
    if len(selected) != FAMILIES:
        raise RuntimeError(f'Only {len(selected)}/8 independent >=8192-token sources within bounded files; '
                           f'scans={scans}; rejected={dict(rejected)}')
    return selected, scans, dict(sorted(rejected.items()))


def assign_suffixes(forbidden, suffixes):
    """Deterministic augmenting-path matching; endpoints are never resampled."""
    n = len(forbidden)
    if n != len(suffixes) or any(not s for s in suffixes):
        raise ValueError('Suffix supply must equal slots and all suffixes must be nonempty')
    first = [s[0] for s in suffixes]
    counts = Counter(first)
    slot_counts = Counter(forbidden)
    for token, count in counts.items():
        if count > n - slot_counts[token]:
            raise ValueError(f'No valid suffix matching: token {token}, supply {count}, '
                             f'allowed slots {n - slot_counts[token]}')
    indices = list(range(n))
    random.Random(SEEDS['suffix_assignment']).shuffle(indices)
    owner = [-1] * n
    assigned = [-1] * n
    for start in range(n):
        queue = deque([start])
        visited_slots = {start}
        visited_suffixes = set()
        parents = {}
        free = None
        while queue and free is None:
            slot = queue.popleft()
            for suffix in indices:
                if first[suffix] == forbidden[slot] or suffix in visited_suffixes:
                    continue
                visited_suffixes.add(suffix)
                parents[suffix] = slot
                previous = owner[suffix]
                if previous < 0:
                    free = suffix
                    break
                if previous not in visited_slots:
                    visited_slots.add(previous)
                    queue.append(previous)
        if free is None:
            raise ValueError(f'No perfect suffix matching at slot {start}')
        while free is not None:
            slot = parents[free]
            old = assigned[slot]
            owner[free] = slot
            assigned[slot] = free
            free = old if old >= 0 else None
    assert sorted(assigned) == list(range(n))
    assert all(first[suffix] != forbidden[slot] for slot, suffix in enumerate(assigned))
    return assigned


def build_jobs(sources, fixture):
    trunks = [s['tokens'] for s in sources]
    rng = random.Random(SEEDS['endpoints'])
    endpoints = [rng.sample(range(LOW, HIGH + 1), PER_FAMILY) for _ in trunks]
    order_rng = random.Random(SEEDS['order'])
    ordered = []
    for ordinal in range(PER_FAMILY):
        families = list(range(FAMILIES))
        order_rng.shuffle(families)
        for family in families:
            ordered.append((family, ordinal, endpoints[family][ordinal]))
    suffixes = [j['tokens'][j['endpoint']:] for j in fixture['jobs']]
    forbidden = [trunks[family][end] for family, _, end in ordered]
    assignment = assign_suffixes(forbidden, suffixes)
    jobs = []
    for family, trunk in enumerate(trunks):
        jobs.append({'tokens': trunk, 'family': family, 'family_ordinal': -1,
                     'role': 'producer', 'endpoint': TRUNK, 'suffix_tokens': 0,
                     'original_index': len(jobs)})
    for (family, ordinal, end), suffix_index in zip(ordered, assignment):
        old = fixture['jobs'][suffix_index]
        suffix = suffixes[suffix_index]
        job = {'tokens': trunks[family][:end] + suffix,
               'family': family, 'family_ordinal': ordinal, 'role': 'consumer',
               'consumer': ordinal, 'endpoint': end, 'suffix_tokens': len(suffix),
               'producer_original_index': family,
               'suffix_fixture_original_index': old['original_index'],
               'original_index': len(jobs)}
        job.update({key: value for key, value in old.items()
                    if key.startswith('sharegpt_') or key in ('suffix_text_sha256', 'original_suffix_tokens')})
        jobs.append(job)
    return jobs, assignment


def validate(workload, sources, fixture, assignment, scans, rejected):
    jobs = workload['jobs']
    producers, consumers = jobs[:FAMILIES], jobs[FAMILIES:]
    trunks = [job['tokens'] for job in producers]
    checks = {}

    def check(name, predicate):
        assert predicate, name
        checks[name] = True

    check('shape_8_1024_1032', len(jobs) == 1032 and len(producers) == 8 and len(consumers) == 1024)
    check('original_index_and_roles', all(job['original_index'] == i for i, job in enumerate(jobs))
          and all(p['role'] == 'producer' and len(p['tokens']) == TRUNK and p['endpoint'] == TRUNK
                  and p['family'] == i and p['suffix_tokens'] == 0 for i, p in enumerate(producers))
          and all(j['role'] == 'consumer' for j in consumers))
    check('source_lengths_and_truncation', all(src['source_input_tokens'] >= TRUNK
          and src['truncation_tokens'] == TRUNK for src in sources))
    pairwise = [[lcp(a, b) for b in trunks] for a in trunks]
    check('independent_trunks', all(pairwise[i][j] < 256 for i in range(8) for j in range(i)))
    endpoint_rng = random.Random(SEEDS['endpoints'])
    for family in range(FAMILIES):
        expected = endpoint_rng.sample(range(LOW, HIGH + 1), PER_FAMILY)
        check(f'family_{family}_sample_and_order',
              [j['endpoint'] for j in consumers if j['family'] == family] == expected
              and [j['family_ordinal'] for j in consumers if j['family'] == family] == list(range(PER_FAMILY)))
    order_rng = random.Random(SEEDS['order'])
    for round_id in range(PER_FAMILY):
        expected = list(range(FAMILIES))
        order_rng.shuffle(expected)
        check(f'round_{round_id}_ordering', [j['family'] for j in consumers[round_id * 8:(round_id + 1) * 8]] == expected)
    check('all_endpoint_bounds_and_non_page_alignment', all(LOW <= j['endpoint'] <= HIGH for j in consumers)
          and any(j['endpoint'] % 64 for j in consumers))
    check('suffix_bijection', sorted(assignment) == list(range(1024)) and
          sorted(j['suffix_fixture_original_index'] for j in consumers) == list(range(1024)))
    check('consumer_prefix_and_true_lcp', all(
        j['producer_original_index'] == j['family'] and j['producer_original_index'] < j['original_index']
        and j['tokens'][:j['endpoint']] == trunks[j['family']][:j['endpoint']]
        and lcp(j['tokens'], trunks[j['family']]) == j['endpoint']
        for j in consumers))
    check('suffix_exact_and_source_fields', all(
        j['tokens'][j['endpoint']:] == fixture['jobs'][index]['tokens'][fixture['jobs'][index]['endpoint']:]
        and all(j.get(key) == value for key, value in fixture['jobs'][index].items()
                if key.startswith('sharegpt_') or key in ('suffix_text_sha256', 'original_suffix_tokens'))
        and 1 <= j['suffix_tokens'] <= 64 and len(j['tokens']) == j['endpoint'] + j['suffix_tokens']
        for j, index in zip(consumers, assignment)))
    check('all_prompts_unique', len({tuple(j['tokens']) for j in jobs}) == len(jobs))
    check('scan_caps', all(s['rows_read'] <= MAX_ROWS and s['bytes_read'] <= MAX_BYTES for s in scans))
    check('contract_digest', workload['contract']['tokens_sha256'] == canonical_hash(jobs))
    endpoints = [j['endpoint'] for j in consumers]
    bins = {f'{a}-{b}': sum(a <= e <= b for e in endpoints)
            for a, b in ((1024, 2047), (2048, 3071), (3072, 4095),
                         (4096, 5119), (5120, 6143), (6144, 7168))}
    return {'status': 'validated', 'assertions_passed': len(checks), 'assertions': checks,
            'shape': {'families': 8, 'consumer_requests': 1024, 'producer_requests': 8,
                      'total_requests': 1032, 'requests_per_family': 128},
            'endpoint_tokens': distribution(endpoints), 'endpoint_bins': bins,
            'endpoints_mod64_nonzero': sum(e % 64 != 0 for e in endpoints),
            'suffix_tokens': distribution([j['suffix_tokens'] for j in consumers]),
            'consumer_prompt_tokens': distribution([len(j['tokens']) for j in consumers]),
            'unique_prompts': len(jobs), 'pairwise_trunk_lcp': pairwise,
            'source_rejections': rejected,
            'tokens_sha256': workload['contract']['tokens_sha256'],
            'token_ids_only_sha256': canonical_hash([j['tokens'] for j in jobs])}


def build():
    from transformers import AutoTokenizer

    fixture = json.loads(FIXTURE.read_text())
    assert len(fixture['jobs']) == 1024
    assert canonical_hash(fixture['jobs']) == fixture['contract']['tokens_sha256']
    names = ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')
    hashes = {name: file_sha(MODEL / name) for name in names}
    assert hashes == fixture['contract']['tokenizer']['files_sha256'], 'Tokenizer differs from suffix fixture'
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)
    template_hash = sha(tokenizer.chat_template)
    assert template_hash == file_sha(MODEL / 'chat_template.jinja'), 'Loaded template differs from disk'
    sources, scans, rejected = choose_sources(tokenizer)
    jobs, assignment = build_jobs(sources, fixture)
    contract = {'name': 'toolmind-branch',
                'variant': 'trunk8192_uniform1024to7168_suffix64_v1',
                'families': 8, 'requests_per_family': 128,
                'consumer_requests': 1024, 'producer_requests': 8,
                'total_requests': 1032, 'requests': 1032,
                'seeds': SEEDS, 'synthetic': True, 'no_inference': True,
                'cold_start': True, 'business_warmup_requests': 0,
                'source_requests': 8,
                'family_shape': {'trunk_tokens': TRUNK, 'endpoint_low_inclusive': LOW,
                                 'endpoint_high_inclusive': HIGH,
                                 'endpoint_sampling': 'uniform_without_replacement_per_family',
                                 'suffix': 'unmodified_capped_ShareGPT_fixture_token_ids',
                                 'suffix_max_tokens': 64, 'short_suffix_padding': False},
                'ordering': '8 full-trunk producers, then 128 rounds of seeded shuffled 8-family consumers',
                'tokenizer': {'path': str(MODEL), 'files_sha256': hashes,
                              'chat_template_sha256': template_hash,
                              'render': 'messages before last existing assistant + original tools; add_generation_prompt=True; encode add_special_tokens=False',
                              'suffix_concatenation': 'existing fixture token IDs appended without re-encoding'},
                'fixture': {'file': str(FIXTURE),
                            'tokens_sha256': fixture['contract']['tokens_sha256']},
                'semantics': 'controlled offline synthetic prefix replay; truncation may occur inside a message; not native API requests or semantic QA',
                'tokens_sha256': canonical_hash(jobs)}
    workload = {'contract': contract, 'jobs': jobs}
    sources_output = {'selection': 'seeded shuffle of bounded physical rows within each file, first 8 eligible independent trunks; graphsyn then APIGen then tau; stop as soon as filled',
                      'bias': 'line-byte prefilter >=8192 plus length/independence filtering and early stop; not a natural-traffic distribution',
                      'scans': scans, 'rejected': rejected,
                      'model_tokenizer_files_sha256': hashes,
                      'model_chat_template_sha256': template_hash,
                      'families': [{**{k: v for k, v in s.items() if k != 'tokens'},
                                    'family': f, 'trunk_tokens_sha256': canonical_hash(s['tokens'])}
                                   for f, s in enumerate(sources)]}
    validation = validate(workload, sources, fixture, assignment, scans, rejected)
    construction = {'name': contract['name'], 'variant': contract['variant'],
                    'seeds': SEEDS, 'synthetic': True, 'no_inference': True,
                    'limits': {'rows_per_file': MAX_ROWS, 'bytes_per_file': MAX_BYTES,
                               'minimum_line_bytes_prefilter': MIN_LINE_BYTES},
                    'selection': sources_output['selection'], 'selection_bias': sources_output['bias'],
                    'source_rejections': rejected, 'scans': scans,
                    'suffix_assignment': 'seeded candidate order, deterministic augmenting-path perfect matching; endpoints fixed',
                    'suffix_fixture_tokens_sha256': fixture['contract']['tokens_sha256'],
                    'tokens_sha256': contract['tokens_sha256'],
                    'token_ids_only_sha256': validation['token_ids_only_sha256']}
    return dict(zip(OUTPUT_NAMES, (workload, construction, sources_output, validation)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    values = build()
    if args.verify_only:
        for name, value in values.items():
            assert json.loads((args.output_dir / name).read_text()) == value, f'Reproduction mismatch: {name}'
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, value in values.items():
            path = args.output_dir / name
            if path.exists():
                assert json.loads(path.read_text()) == value, f'Refusing to overwrite different {path}'
            else:
                with path.open('x') as stream:
                    json.dump(value, stream, indent=2, ensure_ascii=True)
                    stream.write('\n')
    print(json.dumps({'verify_only': args.verify_only, 'output_dir': str(args.output_dir),
                      **{k: values['builder_validation.json'][k] for k in
                         ('shape', 'endpoint_tokens', 'endpoint_bins', 'endpoints_mod64_nonzero',
                          'suffix_tokens', 'source_rejections', 'tokens_sha256',
                          'token_ids_only_sha256', 'assertions_passed')}}, indent=2))


if __name__ == '__main__':
    main()
