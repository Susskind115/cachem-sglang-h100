"""Validate TP4 KV ownership and report output parity separately."""

import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'codex_coding/results/v0.1.20.62'
SPC = RESULTS / 'toolmind_chunk_kv_fixed/spc_state_only'
FULL = RESULTS / 'toolmind_chunk_kv_fixed_full/full_factor'
OUT = RESULTS / 'chunk_kv_ownership'


def read(path):
    return json.loads(path.read_text())


def main():
    for folder in (SPC, FULL):
        assert read(folder / 'status.json') == {'status': 'completed', 'requests': 2}
        log = (folder / 'server/server.log').read_text()
        assert 'pool memory leak detected' not in log
        assert 'Scheduler hit an exception' not in log
    evidence = []
    for rank in range(4):
        rows = [json.loads(line) for line in (SPC / f'chunk_kv_rank{rank}.jsonl').read_text().splitlines()]
        stages = {r['stage']: r for r in rows if r['rid'] == 'life_chunk_0'}
        before = stages['cache_unfinished_req:before']
        after = stages['cache_unfinished_req:after']
        final = stages['cache_finished_req:before']
        released = stages['cache_finished_req:after']
        assert after['cache_protected_len'] == after['prefix_indices_len'] == 8192
        assert final['cache_protected_len'] == 8192
        assert before['mamba_slot'] is not None
        assert before['mamba_slot'] == after['mamba_slot'] == final['mamba_slot']
        assert released['mamba_slot'] is None
        assert final['available'] == released['available']
        for folder in (SPC, FULL):
            assert (folder / f'memory_rank{rank}_stop.json').is_file()
        evidence.append(dict(rank=rank, stages=stages))
    full_validation = read(FULL.parent / 'validation.json')
    assert full_validation['status'] == 'passed'
    output_pairs = []
    for index in range(2):
        a, b = (read(folder / f'request_{index}.json') for folder in (SPC, FULL))
        assert a['original_index'] == b['original_index']
        assert a['prompt_tokens'] == b['prompt_tokens']
        output_pairs.append(dict(index=index, spc=a['output_token_ids'], full=b['output_token_ids'],
                                 equal=a['output_token_ids'] == b['output_token_ids'],
                                 spc_cached_tokens=a['cached_tokens'], full_cached_tokens=b['cached_tokens']))
    engine = ROOT / 'main_lib/sglang'
    changed = engine / 'python/sglang/srt/mem_cache/unified_radix_cache.py'
    report = dict(kv_ownership='passed', tp_ranks=4, requests_each=2,
        evidence=evidence, full_capture='passed_with_planning_disabled', outputs=output_pairs,
        output_parity='passed' if all(r['equal'] for r in output_pairs) else 'mismatch',
        engine_file_sha256=hashlib.sha256(changed.read_bytes()).hexdigest(),
        limitation='KV ownership validation is independent of Factor numerical correctness; no performance claim.')
    OUT.mkdir(exist_ok=True)
    (OUT / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    (OUT / 'engine_diff.patch').write_bytes(subprocess.check_output(
        ['git', 'diff', '--', 'python/sglang/srt/mem_cache/unified_radix_cache.py'], cwd=engine))
    print(json.dumps({k: report[k] for k in ('kv_ownership', 'output_parity', 'outputs')}, indent=2))


if __name__ == '__main__':
    main()
