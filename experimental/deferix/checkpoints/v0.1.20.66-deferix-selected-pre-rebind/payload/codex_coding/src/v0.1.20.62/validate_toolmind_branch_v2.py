"""Independent CPU-only validation; never imports either workload builder.

Default writes only toolmind_branch_v2/independent_validation.json.
--report-stdout emits the same evidence without writing any files.
"""

import argparse
from collections import Counter
import json
import os
import random
import sys
from pathlib import Path

from validate_toolmind_branch_workload import (
    Audit, DATA, MODEL, ROOT, SEEDS, SOURCE_ORDER, SUFFIX_FIELDS,
    bounded_source, fixture, json_sha, lcp, sha_bytes, workload_hash,
)


OUT = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_v2'
V1 = ROOT / 'codex_coding/results/v0.1.20.62/toolmind_branch_v1/sources.json'
V1_SHA = 'f9ca3728665c2fb206c2e0fc1c709b5516dddf717f3281c6b3e22c0cb1ef045a'
LENGTHS = [9988, 9861, 11097, 10183, 10270, 11191, 14957, 8591]
COMMON = {'role', 'family', 'family_ordinal', 'endpoint', 'suffix_tokens',
          'tokens', 'construction_index', 'original_index'}
BRANCH = COMMON | {'consumer', 'suffix_fixture_original_index', *SUFFIX_FIELDS}


def integer(value):
    return type(value) is int


def check_jobs(workload, old_jobs, old_suffixes, audit):
    jobs = workload['jobs']
    audit.check('total_jobs_1032', len(jobs) == 1032, len(jobs))
    audit.check('job_objects', all(isinstance(j, dict) for j in jobs))
    if not audit.checks['job_objects']:
        return {}
    audit.check('roles_and_counts', Counter(j.get('role') for j in jobs)
                == Counter(full_trunk=8, branch=1024))
    audit.check('original_index_final_position', all(integer(j.get('original_index'))
                and j['original_index'] == i for i, j in enumerate(jobs)))
    audit.check('construction_index_bijection',
                all(integer(j.get('construction_index')) for j in jobs)
                and sorted(j['construction_index'] for j in jobs) == list(range(1032)))
    expected_order = list(range(1032))
    random.Random(20261011).shuffle(expected_order)
    audit.check('single_global_seeded_shuffle',
                [j.get('construction_index') for j in jobs] == expected_order)
    audit.check('no_dependencies_or_warmup_fields', all(
        set(j) == (COMMON if j.get('role') == 'full_trunk' else BRANCH) for j in jobs))
    audit.check('integer_metadata', all(
        all(integer(j.get(k)) for k in ('family', 'family_ordinal', 'endpoint',
                                       'suffix_tokens', 'construction_index', 'original_index'))
        and (j.get('role') != 'branch' or all(integer(j.get(k)) for k in
             ('consumer', 'suffix_fixture_original_index'))) for j in jobs))
    audit.check('nonempty_integer_token_lists', all(isinstance(j.get('tokens'), list)
                and j['tokens'] and all(integer(t) and t >= 0 for t in j['tokens'])
                for j in jobs))
    if not all(audit.checks[k] for k in ('roles_and_counts', 'integer_metadata',
                                         'nonempty_integer_token_lists')):
        return {}
    full = {j['family']: j for j in jobs if j['role'] == 'full_trunk'}
    audit.check('one_full_trunk_per_family', set(full) == set(range(8)))
    if set(full) != set(range(8)):
        return {}
    trunks = {f: j['tokens'] for f, j in full.items()}
    audit.check('full_trunk_lengths_untruncated', [len(trunks[f]) for f in range(8)] == LENGTHS)
    audit.check('full_trunk_fields', all(j['family_ordinal'] == -1
                and j['construction_index'] == f and j['endpoint'] == LENGTHS[f]
                and j['suffix_tokens'] == 0 for f, j in full.items()))
    branches = [j for j in jobs if j['role'] == 'branch']
    audit.check('128_branches_each_family', Counter(j['family'] for j in branches)
                == Counter({f: 128 for f in range(8)}))
    audit.check('family_ordinal_pairs_bijection',
                Counter((j['family'], j['family_ordinal']) for j in branches)
                == Counter((f, n) for f in range(8) for n in range(128)))
    rng = random.Random(20261010)
    expected_endpoints = [rng.sample(range(1024, length - 1024 + 1), 128)
                          for length in LENGTHS]
    suffixes, fixture_indices = Counter(), []
    mismatches = {name: [] for name in ('canonical_family_major_index', 'consumer_is_ordinal',
        'seeded_endpoint_by_ordinal', 'exact_trunk_prefix', 'actual_lcp_is_endpoint',
        'first_suffix_token_differs', 'suffix_length_unpadded', 'exact_fixture_record')}
    for j in branches:
        index, f, n, end = j['original_index'], j['family'], j['family_ordinal'], j['endpoint']
        if not 0 <= f < 8 or not 0 <= n < 128:
            continue
        tokens, trunk = j['tokens'], trunks[f]
        suffix = tuple(tokens[end:]) if 1024 <= end <= LENGTHS[f] - 1024 else ()
        fx = j['suffix_fixture_original_index']
        fixture_indices.append(fx)
        original = old_jobs[fx] if 0 <= fx < len(old_jobs) else None
        valid = {
            'canonical_family_major_index': j['construction_index'] == 8 + f * 128 + n,
            'consumer_is_ordinal': j['consumer'] == n,
            'seeded_endpoint_by_ordinal': end == expected_endpoints[f][n],
            'exact_trunk_prefix': 1024 <= end <= LENGTHS[f] - 1024
                and len(tokens) > end and tokens[:end] == trunk[:end],
            'actual_lcp_is_endpoint': lcp(tokens, trunk) == end,
            'first_suffix_token_differs': bool(suffix) and end < len(trunk)
                and suffix[0] != trunk[end],
            'suffix_length_unpadded': 1 <= len(suffix) <= 64 and len(suffix) == j['suffix_tokens'],
            'exact_fixture_record': original is not None and original['original_index'] == fx
                and suffix == tuple(original['tokens'][original['endpoint']:])
                and all(j.get(k) == original[k] for k in SUFFIX_FIELDS),
        }
        for name, passed in valid.items():
            if not passed:
                mismatches[name].append(index)
        suffixes[(suffix, *(j.get(k) for k in SUFFIX_FIELDS))] += 1
    for name, indices in mismatches.items():
        audit.check(name, not indices, {'count': len(indices), 'positions': indices[:12]})
    audit.check('fixture_index_bijection', sorted(fixture_indices) == list(range(1024)))
    audit.check('suffix_provenance_multiset_exact', suffixes == old_suffixes)
    audit.check('all_1032_prompts_unique', len({tuple(j['tokens']) for j in jobs}) == 1032)
    audit.check('lcp_collision_negative_control', lcp([3, 4, 7, 8], [3, 4, 7, 9]) == 3)
    positions = sorted(j['original_index'] for j in full.values())
    audit.check('full_trunks_not_forced_first', positions != list(range(8)))
    prior = {f: 0 for f in range(8)}
    covered, partial, before_full = 0, 0, 0
    for j in jobs:
        f, end = j['family'], j['endpoint']
        if f not in prior:
            continue
        if j['role'] == 'branch':
            covered += prior[f] >= end
            partial += min(prior[f], end)
            before_full += j['original_index'] < full[f]['original_index']
        prior[f] = max(prior[f], end)
    return {'full_trunk_lengths': [len(trunks[f]) for f in range(8)],
        'full_trunk_positions_0based': positions,
        'full_trunk_positions_by_family': [full[f]['original_index'] for f in range(8)],
        'seeded_endpoint_sha256_by_family': [json_sha(e) for e in expected_endpoints],
        'suffix_identity_multiset_sha256': json_sha(sorted(suffixes.elements())),
        'suffix_assignment_sha256': json_sha(sorted(
            (j['construction_index'], j['suffix_fixture_original_index']) for j in branches)),
        'geometric_prior_coverage': {'branches_with_prior_same_family_prefix_covering_endpoint': covered,
            'sum_min_endpoint_prior_same_family_max_endpoint_tokens': partial,
            'branches_before_own_full_trunk': before_full,
            'limitation': 'Content-order geometry only; assumes all earlier same-family prefixes '
                'remain available. No cache residency, completion timing, cache hits or performance measured.'}}


def check_sources(workload, sources, pinned, audit):
    from transformers import AutoTokenizer

    families = sources.get('families', [])
    audit.check('eight_source_records', isinstance(families, list) and len(families) == 8)
    if not audit.checks['eight_source_records']:
        return []
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                               trust_remote_code=False)
    audit.check('loaded_qwen_template_hash', sha_bytes(tokenizer.chat_template.encode())
                == pinned['model_chat_template_sha256'])
    full = {j['family']: j['tokens'] for j in workload['jobs']
            if isinstance(j, dict) and j.get('role') == 'full_trunk'}
    cache, evidence = {}, []
    for f, old in enumerate(pinned['families']):
        item = families[f]
        retained = {k: v for k, v in old.items()
                    if k not in ('truncation_tokens', 'trunk_tokens_sha256')}
        audit.check(f'source_{f}_v1_metadata_preserved',
                    set(item) == set(old) | {'retained_tokens'}
                    and all(item.get(k) == v for k, v in retained.items()))
        relative = old['file_relative']
        if relative not in SOURCE_ORDER or old['file'] != str(DATA / relative):
            audit.check(f'source_{f}_pinned_path', False, relative)
            continue
        if relative not in cache:
            cache[relative] = bounded_source(DATA / relative)
        lines, nbytes, stop = cache[relative]
        line = lines[old['row_index_0based']]
        row = json.loads(line)
        messages, tools = row['conversations'], row['tools']
        last = max(i for i, msg in enumerate(messages) if msg.get('role') == 'assistant')
        rendered = tokenizer.apply_chat_template(messages[:last], tools=tools,
            tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        expected = dict(retained, line_sha256=sha_bytes(line),
            rendered_prompt_sha256=sha_bytes(rendered.encode()), source_input_tokens=len(ids),
            truncation_tokens=None, retained_tokens=len(ids),
            last_assistant_index_0based=last, prefix_message_count=last, tool_count=len(tools),
            tool_call_count_before_last_assistant=sum(len(m['tool_calls']) for m in messages[:last]
                if isinstance(m.get('tool_calls'), list)), trunk_tokens_sha256=workload_hash(ids))
        audit.check(f'source_{f}_rerendered_metadata_exact', item == expected,
                    {k: [item.get(k), v] for k, v in expected.items() if item.get(k) != v})
        audit.check(f'source_{f}_full_token_replay', len(ids) == LENGTHS[f] and full.get(f) == ids)
        audit.check(f'source_{f}_pinned_render_and_line_hash',
                    expected['line_sha256'] == old['line_sha256']
                    and expected['rendered_prompt_sha256'] == old['rendered_prompt_sha256'])
        evidence.append({'family': f, 'file_relative': relative,
            'row_index_0based': old['row_index_0based'], 'source_input_tokens': len(ids),
            'line_sha256': expected['line_sha256'],
            'rendered_prompt_sha256': expected['rendered_prompt_sha256'],
            'full_trunk_tokens_sha256': expected['trunk_tokens_sha256'],
            'bounded_rows_read': len(lines), 'bounded_bytes_read': nbytes, 'scan_stop': stop})
    audit.check('all_eight_source_rows_rerendered', len(evidence) == 8)
    return evidence


def check_contract(workload, sources, pinned, old_report, audit):
    c = workload['contract']
    audit.check('workload_top_level_schema', set(workload) == {'contract', 'jobs'})
    shape = {'families': 8, 'requests_per_family': 128, 'branch_requests': 1024,
             'full_trunk_requests': 8, 'total_requests': 1032, 'requests': 1032}
    audit.check('contract_request_counts', all(type(c.get(k)) is int and c[k] == v
                                              for k, v in shape.items()))
    audit.check('contract_seeds', c.get('seeds') == SEEDS)
    audit.check('contract_cold_offline_no_warmup_or_dependencies',
                c.get('synthetic') is True and c.get('no_inference') is True
                and c.get('cold_start') is True and type(c.get('business_warmup_requests')) is int
                and c['business_warmup_requests'] == 0 and c.get('producer_dependencies') is False
                and 'prerequisites' not in c and 'producer_original_index' not in c)
    audit.check('contract_family_geometry', c.get('family_shape') == {
        'trunk_tokens': LENGTHS, 'truncation': None, 'endpoint_low_inclusive': 1024,
        'endpoint_high_inclusive': 'family_trunk_length - 1024',
        'endpoint_sampling': 'uniform_without_replacement_per_family', 'endpoint_alignment': None,
        'suffix_max_tokens': 64, 'short_suffix_padding': False})
    digest = workload_hash(workload['jobs'])
    audit.check('workload_jobs_hash', c.get('tokens_sha256') == digest, digest)
    audit.check('fixture_contract', c.get('fixture') == {
        'file': str(ROOT / 'codex_coding/results/v0.1.20.60/quality_comb_suffix64/workload.json'),
        'tokens_sha256': old_report['fixture_jobs_sha256']})
    hashes = {name: sha_bytes((MODEL / name).read_bytes())
              for name in old_report['tokenizer_files_sha256']}
    template = sha_bytes((MODEL / 'chat_template.jinja').read_bytes())
    t = c.get('tokenizer', {})
    audit.check('tokenizer_path_and_local_hashes', t.get('path') == str(MODEL)
                and hashes == old_report['tokenizer_files_sha256']
                == pinned['model_tokenizer_files_sha256'] == t.get('files_sha256')
                == sources.get('model_tokenizer_files_sha256'))
    audit.check('template_local_hash', template == pinned['model_chat_template_sha256']
                == t.get('chat_template_sha256') == sources.get('model_chat_template_sha256'))
    audit.check('v1_manifest_reference_hash', sources.get('v1_manifest') == str(V1)
                and sources.get('v1_manifest_sha256') == V1_SHA)
    return {'workload_jobs_sha256': digest,
        'token_ids_only_sha256': workload_hash([j['tokens'] for j in workload['jobs']]),
        'tokenizer_files_sha256': hashes, 'chat_template_sha256': template}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-stdout', action='store_true')
    args = parser.parse_args()
    os.environ.update(TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    required = [OUT / 'workload.json', OUT / 'sources.json', V1]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        parser.error('Data not ready (no report written): ' + ', '.join(missing))
    raw = {p: p.read_bytes() for p in required}
    audit = Audit()
    report = {'validator_sha256': sha_bytes(Path(__file__).read_bytes()),
              'helper_sha256': sha_bytes(Path(sys.modules[fixture.__module__].__file__).read_bytes()),
              'input_sha256': {str(p): sha_bytes(b) for p, b in raw.items()},
              'limitations': ['Offline token/content validation only; no inference or cache/performance claims.',
                  'Suffix matching is checked as an exact collision-free provenance bijection. '
                  'The builder augmenting-path algorithm is not reproduced or certified.']}
    try:
        audit.check('pinned_v1_manifest_hash', sha_bytes(raw[V1]) == V1_SHA)
        if not audit.checks['pinned_v1_manifest_hash']:
            raise ValueError('Pinned v1 manifest changed; source replay refused')
        old_jobs, old_suffixes, old_report = fixture()
        report['fixture'] = old_report
        workload, sources, pinned = (json.loads(raw[p]) for p in required)
        report['geometry'] = check_jobs(workload, old_jobs, old_suffixes, audit)
        report['contract'] = check_contract(workload, sources, pinned, old_report, audit)
        report['source_evidence'] = check_sources(workload, sources, pinned, audit)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError) as exc:
        audit.check('validation_completed_without_exception', False, f'{type(exc).__name__}: {exc}')
    report.update(checks=audit.checks, issues=audit.errors,
                  status='failed' if audit.errors else 'validated',
                  checks_passed=sum(audit.checks.values()), checks_total=len(audit.checks))
    if args.report_stdout:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    else:
        output = OUT / 'independent_validation.json'
        output.write_text(json.dumps(report, indent=2, ensure_ascii=True) + '\n')
        print(json.dumps({'status': report['status'], 'checks_passed': report['checks_passed'],
                          'checks_total': report['checks_total'], 'issues': report['issues'],
                          'evidence': str(output)}, indent=2))
    return int(bool(audit.errors))


if __name__ == '__main__':
    raise SystemExit(main())
