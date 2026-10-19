"""Cap existing ShareGPT suffixes without resampling the quality-comb workload."""

import hashlib
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'codex_coding/results/v0.1.20.60/quality_comb/workload.json'
OUT = ROOT / 'codex_coding/results/v0.1.20.60/quality_comb_suffix64'


def main():
    original = json.loads(SOURCE.read_text())
    workload = json.loads(SOURCE.read_text())
    for job in workload['jobs']:
        endpoint = job['endpoint']
        job['original_suffix_tokens'] = job['suffix_tokens']
        job['tokens'] = job['tokens'][:endpoint + 64]
        job['suffix_tokens'] = len(job['tokens']) - endpoint
        assert 1 <= job['suffix_tokens'] <= 64
    for before, after in zip(original['jobs'], workload['jobs']):
        assert all(before[key] == after[key] for key in (
            'family', 'family_ordinal', 'original_index', 'endpoint',
            'quality_id', 'sharegpt_id', 'sharegpt_row_index',
        ))
        assert after['tokens'] == before['tokens'][:before['endpoint'] + 64]
    jobs = workload['jobs']
    assert len(jobs) == len({tuple(j['tokens']) for j in jobs}) == 1024
    contract = workload['contract']
    contract['variant'] = 'sharegpt_suffix_max64'
    contract['derived_from'] = str(SOURCE)
    contract['parent_tokens_sha256'] = original['contract']['tokens_sha256']
    contract['family_shape'].update(
        suffix='first_human_message_capped_at_64_tokens',
        suffix_tokens='min(original_suffix_tokens,64)', suffix_max_tokens=64,
        short_suffix_padding=False,
    )
    contract['tokens_sha256'] = hashlib.sha256(
        json.dumps(jobs, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()
    report = dict(
        status='validated', requests=len(jobs),
        truncated_requests=sum(j['original_suffix_tokens'] > 64 for j in jobs),
        suffix_min=min(j['suffix_tokens'] for j in jobs),
        suffix_mean=statistics.mean(j['suffix_tokens'] for j in jobs),
        suffix_median=statistics.median(j['suffix_tokens'] for j in jobs),
        suffix_max=max(j['suffix_tokens'] for j in jobs),
        prompt_min=min(len(j['tokens']) for j in jobs),
        prompt_mean=statistics.mean(len(j['tokens']) for j in jobs),
        prompt_max=max(len(j['tokens']) for j in jobs),
        tokens_sha256=contract['tokens_sha256'],
        same_trunks_endpoints_order_and_source_records=True,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for name, value in (('workload.json', workload), ('validation.json', report)):
        path = OUT / name
        if path.exists():
            assert json.loads(path.read_text()) == value, 'Refusing to overwrite a different workload'
        else:
            path.write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
