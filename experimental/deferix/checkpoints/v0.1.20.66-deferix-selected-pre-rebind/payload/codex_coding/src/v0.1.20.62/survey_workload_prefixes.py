"""Bounded, CPU-only survey of native ToolBench prompt prefix geometry.

Parquet order is a deterministic dataset slice, NOT an observed arrival trace.
The longer-prior-prompt test is a geometry proxy, NOT a cache/State miss policy.
"""

import argparse
from bisect import bisect_left, bisect_right, insort_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

import pyarrow.parquet as pq
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[3]
DATA = Path('/data-aisoft/zhujianian/Uneed/huggingface_download/toolbench-v1')
MODEL = Path('/home/wuhang/models/Qwen3.5-35B-A3B')
FIXTURE = ROOT / 'drafts/0925/datas/toolbench/toolbench_workload.json'
OUT = ROOT / 'codex_coding/results/v0.1.20.62/natural_workload_survey/toolbench'
MIN_SHARED = 256


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def lcp(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def describe(values):
    if not values:
        return {'count': 0}
    ordered = sorted(values)
    return {
        'count': len(values), 'min': ordered[0], 'median': statistics.median(ordered),
        'p90': ordered[round(.9 * (len(ordered) - 1))],
        'p95': ordered[round(.95 * (len(ordered) - 1))],
        'max': ordered[-1], 'mean': statistics.fmean(ordered),
    }


def read_native(path, limit):
    parquet = pq.ParquetFile(path)
    if set(parquet.schema_arrow.names) != {'id', 'conversations'}:
        raise ValueError(f'Unexpected native ToolBench schema: {parquet.schema_arrow}')
    rows = []
    message_keys = Counter()
    role_counts = Counter()
    invalid = Counter()
    for batch in parquet.iter_batches(columns=['id', 'conversations'], batch_size=128):
        for row in batch.to_pylist():
            original_index = len(rows)
            conversation = row['conversations']
            if isinstance(conversation, dict):
                roles, values = conversation['from'], conversation['value']
                message_keys.update(conversation.keys())
            else:
                roles = [message['from'] for message in conversation]
                values = [message['value'] for message in conversation]
                for message in conversation:
                    message_keys.update(message.keys())
            role_counts.update(roles or [])
            if not roles or roles[0] != 'system' or 'user' not in roles:
                invalid['missing_system_or_user'] += 1
            rows.append({
                'original_index': original_index, 'source_id': str(row['id']),
                'roles': roles, 'system': values[0] if roles else None,
                'user': values[roles.index('user')] if roles and 'user' in roles else None,
            })
            if len(rows) == limit:
                return rows, {
                    'schema': str(parquet.schema_arrow), 'shard_rows': parquet.metadata.num_rows,
                    'message_keys': dict(message_keys), 'roles': dict(role_counts),
                    'invalid': dict(invalid),
                }
    raise ValueError(f'Shard contains fewer than {limit} rows')


def render(rows, tokenizer):
    result = []
    end_id = tokenizer.convert_tokens_to_ids('<|im_end|>')
    for row in rows:
        if row['system'] is None or row['user'] is None:
            continue
        text = tokenizer.apply_chat_template(
            [dict(role='system', content=row['system']),
             dict(role='user', content=row['user'])],
            tokenize=False, add_generation_prompt=True,
        )
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if not tokens or end_id not in tokens:
            raise ValueError(f'Unexpected rendered prompt at row {row["original_index"]}')
        result.append({
            'original_index': row['original_index'], 'source_id': row['source_id'],
            'system_sha256': hashlib.sha256(row['system'].encode()).hexdigest(),
            'prompt_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'system_end': tokens.index(end_id) + 1, 'tokens': tokens,
            'message_count': len(row['roles']),
        })
    return result


def check_fixture(rows, fixture_path):
    fixture = json.loads(fixture_path.read_text())
    contract = fixture['contract']
    if contract['prompt_layout'] != 'system-api-then-first-user-v1':
        raise ValueError('Unexpected fixture rendering contract')
    jobs = fixture['jobs']
    if len(rows) < len(jobs):
        raise ValueError('Not enough rows to check fixture')
    for row, job in zip(rows, jobs):
        for field in ('original_index', 'source_id', 'prompt_sha256'):
            if row[field] != job[field]:
                raise ValueError(f'Fixture mismatch {field} at {row["original_index"]}')
        if row['tokens'] != job['tokens']:
            raise ValueError(f'Fixture tokens differ at {row["original_index"]}')
    return {'path': str(fixture_path), 'verified_rows': len(jobs),
            'prompt_and_token_match': True, 'contract': contract['variant']}


def geometry(rows):
    # Lexicographic neighbors locate the deepest past-only LCP exactly; the
    # prefix interval then finds a past prompt whose endpoint is deepest.
    ordered = []
    first_seen = {}
    output = []
    for item in rows:
        tokens = tuple(item['tokens'])
        pos = bisect_left(ordered, (tokens, -1))
        neighbors = ordered[max(pos - 1, 0):pos] + ordered[pos:pos + 1]
        x = max((lcp(tokens, prior[0]) for prior in neighbors), default=0)
        previous = None
        if x:
            prefix = tokens[:x]
            start = bisect_left(ordered, (prefix, -1))
            stop = bisect_right(ordered, (prefix + (1 << 62,), 1 << 62))
            matching = [entry for entry in ordered[start:stop]
                        if entry[0][:x] == prefix]
            if not matching:
                raise AssertionError('Nonempty LCP without matching predecessor')
            previous = max(matching, key=lambda entry: (len(entry[0]), -entry[1]))
        prior = rows[previous[1]] if previous is not None else None
        exact_repeat = tokens in first_seen
        deep_delta = len(prior['tokens']) - x if prior is not None else None
        strict_branch = prior is not None and x < len(tokens) and x < len(prior['tokens'])
        candidate = strict_branch and not exact_repeat and x >= MIN_SHARED
        output.append({
            'sample_position': len(output), 'original_index': item['original_index'],
            'source_id_sha256': hashlib.sha256(item['source_id'].encode()).hexdigest(),
            'system_sha256': item['system_sha256'],
            'prompt_tokens': len(tokens), 'system_end': item['system_end'],
            'past_only_max_lcp': x,
            'prior_original_index': prior['original_index'] if prior else None,
            'prior_source_id_sha256': hashlib.sha256(prior['source_id'].encode()).hexdigest() if prior else None,
            'prior_prompt_tokens': len(prior['tokens']) if prior else None,
            'deep_endpoint_minus_lcp': deep_delta,
            'current_tail_after_lcp': len(tokens) - x,
            'same_full_system': prior['system_sha256'] == item['system_sha256'] if prior else None,
            'lcp_before_system_end': x < item['system_end'] if prior else None,
            'exact_repeat': exact_repeat, 'strict_branch': strict_branch,
            'deeper_prior_proxy': candidate,
        })
        first_seen.setdefault(tokens, len(output) - 1)
        insort_right(ordered, (tokens, len(output) - 1))
    return output


def within_system(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['system_sha256']].append(row)
    measured = {}
    for group_rows in groups.values():
        measured.update({record['original_index']: record
                         for record in geometry(group_rows)})
    return [{**measured[row['original_index']],
             'sample_position': position} for position, row in enumerate(rows)]


def strata(records):
    return {
        str(depth): {
            str(tail): sum(r['past_only_max_lcp'] >= depth and
                           r['current_tail_after_lcp'] <= tail and
                           r['deep_endpoint_minus_lcp'] > 0 for r in records)
            for tail in (128, 256)
        }
        for depth in (512, 1024, 2048)
    }


def summarize(rows, measured, same_system):
    candidates = [r for r in measured if r['deeper_prior_proxy']]
    same_revisits = [r for r in same_system if r['prior_original_index'] is not None]
    same_branches = [r for r in same_revisits if r['strict_branch'] and not r['exact_repeat']
                     and r['past_only_max_lcp'] >= r['system_end']]
    by_system = defaultdict(list)
    for row in rows:
        by_system[row['system_sha256']].append(row)
    depth_by_system = defaultdict(set)
    for record in measured:
        if record['strict_branch'] and record['same_full_system']:
            depth_by_system[record['system_sha256']].add(record['past_only_max_lcp'])
    return {
        'requests': len(rows), 'full_system_groups': len(by_system),
        'conversation_message_counts': describe([r['message_count'] for r in rows]),
        'group_sizes': describe([len(v) for v in by_system.values()]),
        'groups_with_multiple_past_branch_depths': sum(len(v) >= 2 for v in depth_by_system.values()),
        'prompt_tokens': describe([len(r['tokens']) for r in rows]),
        'system_end': describe([r['system_end'] for r in rows]),
        'past_only_max_lcp': describe([r['past_only_max_lcp'] for r in measured[1:]]),
        'past_lcp_at_least_256': sum(r['past_only_max_lcp'] >= 256 for r in measured),
        'past_lcp_at_least_512': sum(r['past_only_max_lcp'] >= 512 for r in measured),
        'exact_repeat_requests': sum(r['exact_repeat'] for r in measured),
        'strict_branches': sum(r['strict_branch'] for r in measured),
        'deeper_prior_proxy_count': len(candidates),
        'proxy_same_full_system': sum(r['same_full_system'] for r in candidates),
        'proxy_cross_full_system': sum(not r['same_full_system'] for r in candidates),
        'proxy_before_system_end': sum(r['lcp_before_system_end'] for r in candidates),
        'proxy_lcp': describe([r['past_only_max_lcp'] for r in candidates]),
        'proxy_prior_endpoint': describe([r['prior_prompt_tokens'] for r in candidates]),
        'proxy_deeper_delta': describe([r['deep_endpoint_minus_lcp'] for r in candidates]),
        'proxy_current_tail': describe([r['current_tail_after_lcp'] for r in candidates]),
        'global_strict_branch_long_prefix_short_tail': strata(candidates),
        'same_system_past_revisits': len(same_revisits),
        'same_system_branch_after_system_end': len(same_branches),
        'same_system_branch_lcp': describe([r['past_only_max_lcp'] for r in same_branches]),
        'same_system_branch_prior_minus_lcp': describe([
            r['deep_endpoint_minus_lcp'] for r in same_branches]),
        'same_system_branch_current_tail': describe([
            r['current_tail_after_lcp'] for r in same_branches]),
        'same_system_long_prefix_short_tail': strata(same_branches),
        'same_system_two_sided_tail_at_least': {
            str(depth): sum(r['deep_endpoint_minus_lcp'] >= depth and
                            r['current_tail_after_lcp'] >= depth for r in same_branches)
            for depth in (16, 32, 64, 128)
        },
        'same_system_example_indices': [
            {key: row[key] for key in ('original_index', 'source_id_sha256',
             'prior_original_index', 'prior_source_id_sha256', 'past_only_max_lcp',
             'prior_prompt_tokens', 'prompt_tokens', 'current_tail_after_lcp')}
            for row in sorted(same_branches, key=lambda r: (-r['past_only_max_lcp'],
                                                           r['original_index']))[:8]
        ],
    }


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write empty table')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_test():
    rows = [
        {'original_index': i, 'source_id': str(i), 'system_sha256': 's',
         'system_end': 3, 'message_count': 2, 'tokens': tokens}
        for i, tokens in enumerate((list(range(300)), list(range(256)) + [900] * 200,
                                    list(range(256)) + [901] * 200,
                                    list(range(300))))]
    records = geometry(rows)
    assert records[1]['past_only_max_lcp'] == 256
    assert records[1]['prior_prompt_tokens'] == 300
    assert records[1]['deeper_prior_proxy']  # Only X < prior input length is required.
    assert records[2]['past_only_max_lcp'] == 256
    assert records[2]['prior_prompt_tokens'] == 456
    assert records[2]['deeper_prior_proxy']
    assert records[3]['exact_repeat'] and not records[3]['deeper_prior_proxy']
    assert [r['past_only_max_lcp'] for r in within_system(rows)] == [0, 256, 256, 300]
    extended = rows + [dict(rows[0], original_index=4, tokens=list(range(300)) + [777])]
    for index, record in enumerate(geometry(extended)):
        past = extended[:index]
        expected = max((lcp(extended[index]['tokens'], r['tokens']) for r in past),
                       default=0)
        assert record['past_only_max_lcp'] == expected
        if expected:
            expected_depth = max(len(r['tokens']) for r in past
                                 if lcp(extended[index]['tokens'], r['tokens']) == expected)
            assert record['prior_prompt_tokens'] == expected_depth
    assert geometry([extended[0], extended[-1]])[1]['past_only_max_lcp'] == 300
    assert geometry([extended[1], extended[-1]])[1]['past_only_max_lcp'] == 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows', type=int, default=4096)
    parser.add_argument('--max-native-tokens', type=int, default=1024)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    parser.add_argument('--refresh', action='store_true',
                        help='Replace only this survey script\'s own result files')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print('self-test OK')
        return
    if not 1024 <= args.rows <= 8192 or args.max_native_tokens != 1024:
        parser.error('Use 1024..8192 source rows and the unmodified 1024-token cut')
    owned = {'summary.json', 'all_rows.csv', 'native_le1024_rows.csv',
             'native_le1024_proxy_candidates.csv', 'same_system_rows.csv',
             'same_system_le1024_rows.csv'}
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        existing = {path.name for path in args.output_dir.iterdir()}
        if not args.refresh or not existing <= owned or 'summary.json' not in existing:
            raise FileExistsError('Refusing to overwrite existing survey without --refresh')
        previous = json.loads((args.output_dir / 'summary.json').read_text())
        if previous['contract']['source'] != str(DATA / 'data/train-00000-of-00004.parquet'):
            raise ValueError('Existing results are not from the expected source')
    source = DATA / 'data/train-00000-of-00004.parquet'
    raw, schema = read_native(source, args.rows)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                               trust_remote_code=False)
    fixture = json.loads(FIXTURE.read_text())['contract']
    if sha256_file(MODEL / 'tokenizer.json') != fixture['tokenizer_sha256']:
        raise ValueError('Tokenizer differs from native fixture')
    if hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != fixture['chat_template_sha256']:
        raise ValueError('Chat template differs from native fixture')
    rendered = render(raw, tokenizer)
    fixture_check = check_fixture(rendered, FIXTURE)
    print(f'Fixture verified; tokenized {len(rendered)} untruncated prompts', flush=True)
    full = geometry(rendered)
    full_same = within_system(rendered)
    short_rows = [r for r in rendered if len(r['tokens']) <= args.max_native_tokens]
    short = geometry(short_rows)
    short_same = within_system(short_rows)
    benchmark = {}
    for path in sorted((DATA / 'benchmark').glob('*.parquet')):
        table = pq.ParquetFile(path)
        benchmark[path.name] = {'rows': table.metadata.num_rows,
                                 'columns': table.schema_arrow.names}
    report = {
        'contract': {
            'source': str(source), 'source_sha256': sha256_file(source),
            'raw_rows': args.rows, 'selection': 'first N rows in first sorted train shard',
            'order_semantics': 'parquet storage order only; no request arrival timestamp',
            'conversations_semantics': 'SFT records contain system/user/assistant/function turns, but are not timestamped serving request graphs; only system and first user are rendered',
            'rendering': 'system + first user + add_generation_prompt; encode(add_special_tokens=False)',
            'tokenizer': str(MODEL), 'tokenizer_json_sha256': fixture['tokenizer_sha256'],
            'chat_template_sha256': fixture['chat_template_sha256'],
            'no_truncation': True, 'short_cut': 'complete rendered prompt length <=1024',
            'short_order': 'original subsequence; excluded long prompts do not contribute to short past',
            'past_only': 'lexicographic LCP with earlier rows only; deepest prior full prompt endpoint among ties',
            'proxy': f'strict non-exact branch; X>={MIN_SHARED}; 0<X<prior input length; X<current input length; strata X>=512/1024/2048 and current tail<=128/256',
            'proxy_limit': 'prior input length is NOT observed cached State depth; len(prior)-X is NOT Factor savings; ignores budget, admission, eviction, recurrent boundary and arrival time',
            'fixture': fixture_check,
        },
        'native_fields': schema, 'benchmark_static_splits': benchmark,
        'all_complete_prompts': summarize(rendered, full, full_same),
        'fixture_first1024_full_prompts': summarize(rendered[:1024], full[:1024], full_same[:1024]),
        'complete_prompts_at_most_1024': summarize(short_rows, short, short_same),
        'fixture_first1024_prompts_at_most_1024': sum(len(r['tokens']) <= 1024
                                                       for r in rendered[:1024]),
        'long_prompts_excluded_from_short_subset': len(rendered) - len(short_rows),
        'related_sources': {
            'native_builder': str(ROOT / 'codex_coding/src/v0.1.20.60/build_toolbench_native_1024.py'),
            'comb_generator': str(ROOT / 'codex_coding/src/v0.1.20.45/build_toolbench_comb_dataset.py'),
            'comb_readme': str(DATA.parent / 'toolbench-comb-v1/README.md'),
            'tool_environment_readme': str(DATA.parent / 'ToolEnv2404/README.md'),
            'prior_full_distribution_audit': str(ROOT / 'codex_coding/results/v0.1.20.56/e95_toolbench_full_distribution/e95a_full_distribution_audit.json'),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    write_csv(args.output_dir / 'all_rows.csv', full)
    write_csv(args.output_dir / 'same_system_rows.csv', full_same)
    if short:
        write_csv(args.output_dir / 'native_le1024_rows.csv', short)
        write_csv(args.output_dir / 'same_system_le1024_rows.csv', short_same)
    examples = [r for r in short if r['deeper_prior_proxy']]
    if examples:
        write_csv(args.output_dir / 'native_le1024_proxy_candidates.csv', examples)
    print(json.dumps({
        'output_dir': str(args.output_dir), 'fixture_verified': fixture_check['verified_rows'],
        'all_rows': len(rendered), 'fixture_first1024_le1024': report['fixture_first1024_prompts_at_most_1024'],
        'short_rows': len(short_rows),
        'same_system_X1024_tail128_full': report['all_complete_prompts']['same_system_long_prefix_short_tail']['1024']['128'],
        'same_system_X512_tail128_short': report['complete_prompts_at_most_1024']['same_system_long_prefix_short_tail']['512']['128'],
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
