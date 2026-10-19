"""Freeze 4 x (32 branches + 1 full trunk) from ToolMind v2, CPU stdlib only.

Run without arguments to create missing outputs or verify existing exact bytes.
--check requires all three outputs to exist and never writes. Seeds are fixed.
"""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_v2/workload.json'
OUTPUT = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_four_family'
SOURCE_SHA256 = 'c66687e747430a609fba569224b8145195de4097fbd0300a516b44e45a02edde'
FAMILY_SEED = 20261013
BRANCH_SEED_BASE = 20261014
OUTPUT_NAMES = ('workload.json', 'manifest.json', 'validation.json')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical_hash(value):
    # Match the existing serving runner's full-job hash convention.
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=True).encode('utf-8'))


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=True) + '\n').encode('utf-8')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lcp(a, b):
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b))


def unique_prefix_tokens(prompts):
    """Count nonempty trie prefixes, including duplicate and nested prompts."""
    ordered = sorted(prompts)
    if not ordered:
        return 0
    return len(ordered[0]) + sum(
        len(right) - lcp(left, right)
        for left, right in zip(ordered, ordered[1:]))


def distribution(values):
    ordered = sorted(values)

    def quantile(q):
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    return {'count': len(values), 'distinct': len(set(values)),
            'min': ordered[0], 'max': ordered[-1],
            'mean': sum(values) / len(values),
            'p50': quantile(0.5), 'p95': quantile(0.95),
            'quantile_method': 'linear interpolation at (count - 1) * q'}


def validate_source(source):
    require(set(source) == {'contract', 'jobs'}, 'Expected nested contract/jobs source')
    jobs = source['jobs']
    require(len(jobs) == 1032, 'Source must contain 1032 jobs')
    require(canonical_hash(jobs) == source['contract']['tokens_sha256'],
            'Source full-job hash mismatch')
    require(Counter(j['role'] for j in jobs) == Counter(branch=1024, full_trunk=8),
            'Source role counts mismatch')
    require(all(type(j['family']) is int for j in jobs), 'Noninteger family ID')
    ids = sorted({j['family'] for j in jobs})
    require(ids == list(range(8)), 'Expected source family IDs 0..7')
    full = {}
    branches = {}
    for family in ids:
        group = [j for j in jobs if j['family'] == family]
        trunks = [j for j in group if j['role'] == 'full_trunk']
        branch = sorted((j for j in group if j['role'] == 'branch'),
                        key=lambda j: j['family_ordinal'])
        require(len(trunks) == 1 and len(branch) == 128,
                f'Family {family}: expected 1 full trunk and 128 branches')
        require([j['family_ordinal'] for j in branch] == list(range(128)),
                f'Family {family}: branch ordinal mismatch')
        full[family] = trunks[0]
        branches[family] = branch
    for index, job in enumerate(jobs):
        require(type(job['original_index']) is int and job['original_index'] == index,
                f'Source original_index mismatch at {index}')
        require('source_original_index' not in job,
                'Source already has subset provenance indices')
        require(isinstance(job['tokens'], list) and job['tokens']
                and all(type(t) is int and t >= 0 for t in job['tokens']),
                f'Invalid token IDs at {index}')
        require(all(type(job[k]) is int for k in
                    ('endpoint', 'suffix_tokens', 'family_ordinal')),
                f'Invalid geometry metadata at {index}')
        trunk = full[job['family']]['tokens']
        end = job['endpoint']
        if job['role'] == 'full_trunk':
            require(end == len(trunk) and job['suffix_tokens'] == 0
                    and job['family_ordinal'] == -1, f'Invalid full trunk at {index}')
        else:
            require(1024 <= end <= len(trunk) - 1024
                    and 1 <= job['suffix_tokens'] <= 64
                    and len(job['tokens']) == end + job['suffix_tokens']
                    and job['tokens'][:end] == trunk[:end]
                    and lcp(job['tokens'], trunk) == end,
                    f'Invalid branch prefix/endpoint/suffix at {index}')
    return ids, full, branches


def geometry(jobs):
    full = [j for j in jobs if j['role'] == 'full_trunk']
    branches = [j for j in jobs if j['role'] == 'branch']
    trunk_sum = sum(len(j['tokens']) for j in full)
    suffix_sum = sum(j['suffix_tokens'] for j in branches)
    union = unique_prefix_tokens([j['tokens'] for j in jobs])
    trunk_union = unique_prefix_tokens([j['tokens'] for j in full])
    require(trunk_union <= union <= trunk_union + suffix_sum <= trunk_sum + suffix_sum,
            'Unique prefix token union exceeds trunk + suffix bound')
    return {'unique_prefix_tokens': union,
            'unique_trunk_prefix_tokens': trunk_union,
            'total_trunk_tokens': trunk_sum, 'total_suffix_tokens': suffix_sum,
            'trunk_plus_suffix_upper_bound_tokens': trunk_sum + suffix_sum,
            'trunk_union_plus_suffix_upper_bound_tokens': trunk_union + suffix_sum,
            'sum_prompt_tokens_not_union': sum(len(j['tokens']) for j in jobs),
            'branch_endpoint_tokens': distribution([j['endpoint'] for j in branches]),
            'branch_prompt_tokens': distribution([len(j['tokens']) for j in branches]),
            'branch_suffix_tokens': distribution([j['suffix_tokens'] for j in branches]),
            'endpoints_mod64_nonzero': sum(j['endpoint'] % 64 != 0 for j in branches),
            'full_trunk_positions_0based': [j['original_index'] for j in full]}


def build(source_bytes):
    require(sha(source_bytes) == SOURCE_SHA256, 'Immutable source file SHA-256 changed')
    source = json.loads(source_bytes)
    ids, full, branches = validate_source(source)
    shuffled_ids = list(ids)
    random.Random(FAMILY_SEED).shuffle(shuffled_ids)
    selected_ids = shuffled_ids[:4]
    samples = {family: random.Random(BRANCH_SEED_BASE + family).sample(
        branches[family], 32) for family in selected_ids}
    selected = {full[f]['original_index'] for f in selected_ids}
    selected.update(j['original_index'] for group in samples.values() for j in group)
    jobs = []
    for old in source['jobs']:
        if old['original_index'] in selected:
            jobs.append({**old, 'source_original_index': old['original_index'],
                         'original_index': len(jobs)})
    indices = [j['source_original_index'] for j in jobs]
    checks = {}

    def check(name, condition):
        require(condition, name)
        checks[name] = True

    check('132_jobs_with_nested_source_roles', len(jobs) == 132
          and Counter(j['role'] for j in jobs) == Counter(branch=128, full_trunk=4))
    check('source_shuffled_relative_order', indices == sorted(selected))
    check('original_index_reindexed', [j['original_index'] for j in jobs] == list(range(132)))
    check('all_other_source_fields_exact', all(
        {k: v for k, v in j.items() if k not in ('original_index', 'source_original_index')}
        == {k: v for k, v in source['jobs'][j['source_original_index']].items()
            if k != 'original_index'} for j in jobs))
    check('token_ids_exact_in_source_order', [j['tokens'] for j in jobs]
          == [source['jobs'][i]['tokens'] for i in indices])
    check('construction_index_preserved_if_present', all(
        j.get('construction_index') == source['jobs'][j['source_original_index']].get(
            'construction_index') for j in jobs))
    check('suffix_max64', all(0 <= j['suffix_tokens'] <= 64 for j in jobs))
    for f in selected_ids:
        check(f'family_{f}_exact_sample_and_trunk',
              Counter(j['role'] for j in jobs if j['family'] == f)
              == Counter(branch=32, full_trunk=1)
              and sorted(j['family_ordinal'] for j in jobs
                         if j['family'] == f and j['role'] == 'branch')
              == sorted(j['family_ordinal'] for j in samples[f]))
    fixtures = [[], [[1, 2], [1, 2], [1]],
                [[1, 2, 3], [1, 2, 4], [1], [2, 1]],
                [[3, 2, 1], [3, 4], [3, 2]]]
    check('lcp_union_matches_explicit_prefix_sets_on_controls', all(
        unique_prefix_tokens(prompts) == len({tuple(p[:n]) for p in prompts
                                             for n in range(1, len(p) + 1)})
        for prompts in fixtures))
    global_stats = geometry(jobs)
    per_family = {str(f): geometry([j for j in jobs if j['family'] == f])
                  for f in selected_ids}
    check('global_union_not_sum_family_unions', global_stats['unique_prefix_tokens']
          <= sum(s['unique_prefix_tokens'] for s in per_family.values()))
    seeds = {'families': FAMILY_SEED, 'branch_seed_base': BRANCH_SEED_BASE,
             'branches_by_family': {str(f): BRANCH_SEED_BASE + f for f in selected_ids}}
    selection = {
        'source_file': str(SOURCE), 'source_file_sha256': SOURCE_SHA256,
        'source_jobs_sha256': source['contract']['tokens_sha256'],
        'source_seeds': source['contract']['seeds'], 'seeds': seeds,
        'source_family_ids_sorted': ids, 'family_shuffle_result': shuffled_ids,
        'selected_family_ids': selected_ids,
        'family_selection': 'Random(20261013).shuffle(sorted(source family IDs)); first 4',
        'branch_selection': 'Random(20261014 + family).sample(branches sorted by family_ordinal, 32)',
        'ordering': 'filter source jobs in their existing globally shuffled relative order',
        'indexing': 'source_original_index = old original_index; original_index = 0..131',
        'selected_original_indices': indices,
        'role_counts': dict(Counter(j['role'] for j in jobs)),
        'role_counts_by_family': {str(f): {'branch': 32, 'full_trunk': 1} for f in selected_ids},
        'tokens_sha256': canonical_hash(jobs),
        'token_ids_only_sha256': canonical_hash([j['tokens'] for j in jobs]),
        'suffix_max_tokens': 64}
    contract = deepcopy(source['contract'])
    contract.update(selection)
    contract.update({'variant': 'frozen_four_family_32branch_subset_v2',
                     'families': 4, 'requests_per_family': 32,
                     'total_requests_per_family': 33, 'branch_requests': 128,
                     'full_trunk_requests': 4, 'total_requests': 132, 'requests': 132,
                     'canonical_order': 'retained source order; no new shuffle',
                     'prefix_union_method': 'lexicographic sort; len(first) + sum(len(next) - adjacent LCP)',
                     'unique_prefix_tokens': global_stats['unique_prefix_tokens'],
                     'unique_prefix_tokens_by_family': {
                         f: s['unique_prefix_tokens'] for f, s in per_family.items()},
                     'trunk_plus_suffix_upper_bound_tokens': global_stats[
                         'trunk_plus_suffix_upper_bound_tokens']})
    contract['family_shape'].update({
        'family_ids': selected_ids,
        'trunk_tokens': [len(full[f]['tokens']) for f in selected_ids],
        'trunk_tokens_by_family': {str(f): len(full[f]['tokens']) for f in selected_ids},
        'endpoint_sampling': 'frozen source endpoints of uniformly sampled branch ordinals; no resampling'})
    workload = {'contract': contract, 'jobs': jobs}
    manifest = {**selection, 'workload_file': str(OUTPUT / 'workload.json'),
                'workload_file_sha256': sha(encode(workload)),
                'hash_encoding': 'SHA-256 of json.dumps(value, sort_keys=True, ensure_ascii=True), UTF-8',
                'hash_definitions': {'tokens_sha256': 'entire jobs list including metadata',
                                     'token_ids_only_sha256': 'ordered list of job token lists'},
                'families': [{
                    'family': f, 'branch_seed': BRANCH_SEED_BASE + f,
                    'sampled_family_ordinals_draw_order': [j['family_ordinal'] for j in samples[f]],
                    'sampled_source_original_indices_draw_order': [j['original_index'] for j in samples[f]],
                    'full_trunk_source_original_index': full[f]['original_index'],
                    'full_trunk_tokens_sha256': canonical_hash(full[f]['tokens']),
                    'retained_jobs_source_order': [{k: j[k] for k in
                        ('original_index', 'source_original_index', 'role', 'family_ordinal',
                         'endpoint', 'suffix_tokens')} for j in jobs if j['family'] == f]
                } for f in selected_ids]}
    validation = {'status': 'validated', 'checks': checks,
                  'cpu_only_stdlib_no_tokenizer_no_inference': True,
                  'deterministic_double_build_byte_exact': True,
                  'source_file_sha256': SOURCE_SHA256,
                  'workload_file_sha256': manifest['workload_file_sha256'],
                  'tokens_sha256': selection['tokens_sha256'],
                  'token_ids_only_sha256': selection['token_ids_only_sha256'],
                  'shape': {'families': 4, 'branches': 128, 'full_trunks': 4, 'total': 132},
                  'prefix_union_method': contract['prefix_union_method'],
                  'prefix_union_definition': 'number of distinct nonempty token prefixes, not sum of prompt lengths',
                  'global': global_stats, 'per_family': per_family,
                  'limitation': 'Token-prefix geometry only; no GPU, cache residency, hits or serving performance measured.'}
    return dict(zip(OUTPUT_NAMES, (workload, manifest, validation)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='verify all existing exact bytes; no writes')
    args = parser.parse_args()
    source_bytes = SOURCE.read_bytes()
    values = build(source_bytes)
    artifacts = {name: encode(value) for name, value in values.items()}
    repeated = {name: encode(value) for name, value in build(source_bytes).items()}
    require(artifacts == repeated, 'Two independent builds differ in exact bytes')
    require(sha(SOURCE.read_bytes()) == SOURCE_SHA256, 'Source changed during build')
    # Preflight every existing artifact before creating any missing output.
    missing = []
    for name, expected in artifacts.items():
        path = OUTPUT / name
        if path.exists():
            require(path.read_bytes() == expected, f'Refusing overwrite: exact bytes differ: {path}')
        else:
            require(not args.check, f'--check requires existing file: {path}')
            missing.append(name)
    if missing:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name in missing:
            with (OUTPUT / name).open('xb') as stream:
                stream.write(artifacts[name])
    print(json.dumps({'mode': 'check' if args.check else 'build_or_verify',
                      'created': missing,
                      'selected_family_ids': values['manifest.json']['selected_family_ids'],
                      'shape': values['validation.json']['shape'],
                      'global': values['validation.json']['global'],
                      'tokens_sha256': values['manifest.json']['tokens_sha256'],
                      'token_ids_only_sha256': values['manifest.json']['token_ids_only_sha256'],
                      'artifact_sha256': {name: sha(data) for name, data in artifacts.items()},
                      'deterministic_double_build_byte_exact': True}, indent=2))


if __name__ == '__main__':
    main()
