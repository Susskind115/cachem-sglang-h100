"""Build full-length ToolMind trunks and globally shuffled branches, offline."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import build_toolmind_branch_workload as v1


ROOT = v1.ROOT
PREVIOUS = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_v1'
OUTPUT = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_v2'
SEEDS = dict(v1.SEEDS)
MARGIN = 1024


def restore_sources(tokenizer, manifest, previous_jobs):
    """Pin v1 source identities instead of selecting a different length sample."""
    lines_by_file = {}
    restored = []
    for old in manifest['families']:
        path = Path(old['file'])
        if path not in lines_by_file:
            lines_by_file[path] = v1.bounded_lines(path)[0]
        line = lines_by_file[path][old['row_index_0based']]
        assert v1.sha(line) == old['line_sha256'], 'Source row changed'
        row = json.loads(line)
        last = max(i for i, msg in enumerate(row['conversations'])
                   if msg.get('role') == 'assistant')
        assert last == old['last_assistant_index_0based']
        rendered = tokenizer.apply_chat_template(
            row['conversations'][:last], tools=row['tools'],
            tokenize=False, add_generation_prompt=True)
        assert v1.sha(rendered) == old['rendered_prompt_sha256']
        tokens = tokenizer.encode(rendered, add_special_tokens=False)
        assert len(tokens) == old['source_input_tokens']
        assert tokens[:8192] == previous_jobs[old['family']]['tokens']
        restored.append({**old, 'truncation_tokens': None,
                         'retained_tokens': len(tokens),
                         'trunk_tokens_sha256': v1.canonical_hash(tokens),
                         'tokens': tokens})
    assert [s['family'] for s in restored] == list(range(8))
    return restored


def build_jobs(sources, fixture):
    rng = random.Random(SEEDS['endpoints'])
    slots = [(family, ordinal, endpoint)
             for family, source in enumerate(sources)
             for ordinal, endpoint in enumerate(rng.sample(
                 range(MARGIN, len(source['tokens']) - MARGIN + 1), 128))]
    suffixes = [j['tokens'][j['endpoint']:] for j in fixture['jobs']]
    assignment = v1.assign_suffixes(
        [sources[f]['tokens'][p] for f, _, p in slots], suffixes)
    jobs = []
    for family, source in enumerate(sources):
        jobs.append({'tokens': source['tokens'], 'family': family,
                     'family_ordinal': -1, 'role': 'full_trunk',
                     'endpoint': len(source['tokens']), 'suffix_tokens': 0,
                     'construction_index': len(jobs)})
    for (family, ordinal, endpoint), suffix_index in zip(slots, assignment):
        old = fixture['jobs'][suffix_index]
        suffix = suffixes[suffix_index]
        job = {'tokens': sources[family]['tokens'][:endpoint] + suffix,
               'family': family, 'family_ordinal': ordinal, 'consumer': ordinal,
               'role': 'branch', 'endpoint': endpoint,
               'suffix_tokens': len(suffix),
               'suffix_fixture_original_index': old['original_index'],
               'construction_index': len(jobs)}
        job.update({k: value for k, value in old.items()
                    if k.startswith('sharegpt_') or k in
                    ('suffix_text_sha256', 'original_suffix_tokens')})
        jobs.append(job)
    random.Random(SEEDS['order']).shuffle(jobs)
    for index, job in enumerate(jobs):
        job['original_index'] = index
    return jobs


def validate(jobs, sources, fixture):
    checks = {}

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks[name] = True

    branches = [j for j in jobs if j['role'] == 'branch']
    full = [j for j in jobs if j['role'] == 'full_trunk']
    check('counts', len(jobs) == 1032 and len(branches) == 1024 and len(full) == 8)
    check('full_lengths', all(len(j['tokens']) == sources[j['family']]['source_input_tokens']
                               and j['tokens'] == sources[j['family']]['tokens'] for j in full))
    check('no_dependencies', all('producer_original_index' not in j for j in jobs))
    check('sequential_index', all(j['original_index'] == i for i, j in enumerate(jobs)))
    expected_order = list(range(1032))
    random.Random(SEEDS['order']).shuffle(expected_order)
    check('global_seeded_shuffle', [j['construction_index'] for j in jobs] == expected_order)
    check('all_unique', len({tuple(j['tokens']) for j in jobs}) == 1032)
    check('suffix_bijection', sorted(j['suffix_fixture_original_index'] for j in branches)
          == list(range(1024)))
    rng = random.Random(SEEDS['endpoints'])
    for family, source in enumerate(sources):
        group = sorted((j for j in branches if j['family'] == family),
                       key=lambda j: j['family_ordinal'])
        check(f'family_{family}_ordinals', [j['family_ordinal'] for j in group] == list(range(128)))
        check(f'family_{family}_endpoints', [j['endpoint'] for j in group] == rng.sample(
            range(MARGIN, len(source['tokens']) - MARGIN + 1), 128))
    for j in branches:
        trunk = sources[j['family']]['tokens']
        old = fixture['jobs'][j['suffix_fixture_original_index']]
        check(f"branch_{j['construction_index']}_lcp_suffix",
              v1.lcp(trunk, j['tokens']) == j['endpoint']
              and j['tokens'][j['endpoint']:] == old['tokens'][old['endpoint']:]
              and len(j['tokens']) == j['endpoint'] + j['suffix_tokens']
              and 1 <= j['suffix_tokens'] <= 64)
    pairwise = [[v1.lcp(a['tokens'], b['tokens']) for b in sources] for a in sources]
    check('independent_families', all(pairwise[a][b] < 256 for a in range(8) for b in range(a)))
    # Geometry only: arrival order cannot prove completion, residency, or a cache hit.
    seen = {}
    geometry = Counter()
    family_first = []
    for j in jobs:
        family, endpoint = j['family'], j['endpoint']
        if family not in seen:
            geometry['first_in_family'] += 1
            family_first.append({k: j[k] for k in ('original_index', 'family', 'role', 'endpoint')})
        elif endpoint < seen[family]:
            geometry['internal_branch_after_deeper_input'] += 1
        else:
            geometry['extends_previous_trunk_coverage'] += 1
        seen[family] = max(endpoint, seen.get(family, 0))
    return {'status': 'validated', 'assertions_passed': len(checks),
            'assertions': checks,
            'shape': {'families': 8, 'branches': 1024, 'full_trunks': 8, 'total': 1032},
            'trunk_lengths': [len(s['tokens']) for s in sources],
            'total_trunk_tokens': sum(len(s['tokens']) for s in sources),
            'branch_endpoint_tokens': v1.distribution([j['endpoint'] for j in branches]),
            'branch_prompt_tokens': v1.distribution([len(j['tokens']) for j in branches]),
            'suffix_tokens': v1.distribution([j['suffix_tokens'] for j in branches]),
            'endpoints_mod64_nonzero': sum(j['endpoint'] % 64 != 0 for j in branches),
            'pairwise_trunk_lcp': pairwise,
            'full_trunk_positions_0based': sorted(j['original_index'] for j in full),
            'first_request_per_family': family_first,
            'arrival_geometry_not_cache_hits': dict(geometry),
            'first_16_requests': [{k: j[k] for k in
                ('original_index', 'family', 'role', 'endpoint', 'suffix_tokens')} for j in jobs[:16]],
            'tokens_sha256': v1.canonical_hash(jobs),
            'token_ids_only_sha256': v1.canonical_hash([j['tokens'] for j in jobs])}


def build():
    from transformers import AutoTokenizer

    manifest = json.loads((PREVIOUS / 'sources.json').read_text())
    previous = json.loads((PREVIOUS / 'workload.json').read_text())
    fixture = json.loads(v1.FIXTURE.read_text())
    assert v1.canonical_hash(previous['jobs']) == previous['contract']['tokens_sha256']
    assert v1.canonical_hash(fixture['jobs']) == fixture['contract']['tokens_sha256']
    hashes = {name: v1.file_sha(v1.MODEL / name)
              for name in manifest['model_tokenizer_files_sha256']}
    assert hashes == manifest['model_tokenizer_files_sha256']
    assert hashes == fixture['contract']['tokenizer']['files_sha256']
    tokenizer = AutoTokenizer.from_pretrained(str(v1.MODEL), local_files_only=True,
                                              trust_remote_code=False)
    template_hash = v1.sha(tokenizer.chat_template)
    assert template_hash == manifest['model_chat_template_sha256']
    sources = restore_sources(tokenizer, manifest, previous['jobs'])
    jobs = build_jobs(sources, fixture)
    validation = validate(jobs, sources, fixture)
    contract = {
        'name': 'toolmind-branch', 'variant': 'fulltrunk_uniform_internal_suffix64_globalshuffle_v2',
        'families': 8, 'requests_per_family': 128, 'branch_requests': 1024,
        'full_trunk_requests': 8, 'total_requests': 1032, 'requests': 1032,
        'seeds': SEEDS, 'synthetic': True, 'no_inference': True, 'cold_start': True,
        'business_warmup_requests': 0, 'producer_dependencies': False,
        'family_shape': {'trunk_tokens': validation['trunk_lengths'],
                         'truncation': None, 'endpoint_low_inclusive': MARGIN,
                         'endpoint_high_inclusive': 'family_trunk_length - 1024',
                         'endpoint_sampling': 'uniform_without_replacement_per_family',
                         'endpoint_alignment': None, 'suffix_max_tokens': 64,
                         'short_suffix_padding': False},
        'ordering': 'single seeded global shuffle of all full_trunk and branch requests',
        'canonical_order': '8 full trunks in family order, then branches in family-major ordinal order',
        'arrival_timing': 'not assigned; random content order is independent of interarrival timing',
        'tokenizer': {**previous['contract']['tokenizer'], 'files_sha256': hashes},
        'fixture': dict(previous['contract']['fixture']),
        'semantics': 'controlled token-level prefix replay, not a natural traffic trace or semantic QA; all full trunks are ordinary measured requests',
        'tokens_sha256': validation['tokens_sha256']}
    sources_output = {
        'selection': 'same eight pinned source rows as v1, full rendered input retained',
        'bias': manifest['bias'], 'v1_manifest': str(PREVIOUS / 'sources.json'),
        'v1_manifest_sha256': v1.file_sha(PREVIOUS / 'sources.json'),
        'model_tokenizer_files_sha256': hashes, 'model_chat_template_sha256': template_hash,
        'families': [{k: value for k, value in s.items() if k != 'tokens'} for s in sources]}
    construction = {
        'contract': contract,
        'suffix_assignment': 'v1 deterministic augmenting-path matching, applied to family-major slots; endpoints never resampled',
        'v1_workload_sha256': v1.file_sha(PREVIOUS / 'workload.json'),
        'suffix_fixture_file_sha256': v1.file_sha(v1.FIXTURE),
        'source_replay_limits': {'rows_per_file': v1.MAX_ROWS, 'bytes_per_file': v1.MAX_BYTES},
        'builder_sha256': v1.file_sha(Path(__file__)),
        'helper_sha256': v1.file_sha(Path(v1.__file__)),
        'token_ids_only_sha256': validation['token_ids_only_sha256']}
    return {'workload.json': {'contract': contract, 'jobs': jobs},
            'sources.json': sources_output, 'construction.json': construction,
            'builder_validation.json': validation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.output_dir.resolve() == PREVIOUS.resolve():
        parser.error('v1 output is immutable')
    values = build()
    if not args.verify_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in values.items():
        path = args.output_dir / name
        if args.verify_only or path.exists():
            assert json.loads(path.read_text()) == value, f'Reproduction mismatch: {path}'
        else:
            with path.open('x') as stream:
                json.dump(value, stream, indent=2, ensure_ascii=True)
                stream.write('\n')
    print(json.dumps({k: value for k, value in values['builder_validation.json'].items()
                      if k not in ('assertions', 'pairwise_trunk_lcp')}, indent=2))


if __name__ == '__main__':
    main()
