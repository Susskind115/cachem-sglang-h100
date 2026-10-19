"""Build an original-order native ToolBench slice using the historical prompt layout."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
DATA = Path('/data-aisoft/zhujianian/Uneed/huggingface_download/toolbench-v1/data')
MODEL = Path('/home/wuhang/models/Qwen3.5-35B-A3B')
OUT = ROOT / 'drafts/0925/datas/toolbench'


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True,
                                             trust_remote_code=False)
    jobs, files, groups = [], [], {}
    ordinal = Counter()
    rejected = Counter()
    original_index = 0
    for path in sorted(DATA.glob('train-*.parquet')):
        files.append(dict(path=str(path), sha256=file_hash(path)))
        row_index = 0
        for batch in pq.ParquetFile(path).iter_batches(columns=['id', 'conversations'], batch_size=128):
            for row in batch.to_pylist():
                index, local_index = original_index, row_index
                original_index += 1
                row_index += 1
                conversation = row['conversations']
                if isinstance(conversation, dict):
                    roles, values = conversation['from'], conversation['value']
                else:
                    roles = [m['from'] for m in conversation]
                    values = [m['value'] for m in conversation]
                if not roles or roles[0] != 'system' or 'user' not in roles:
                    rejected['missing_system_or_user'] += 1
                    continue
                system, user = values[0], values[roles.index('user')]
                text = tokenizer.apply_chat_template(
                    [dict(role='system', content=system), dict(role='user', content=user)],
                    tokenize=False, add_generation_prompt=True)
                tokens = tokenizer.encode(text, add_special_tokens=False)
                if not tokens:
                    rejected['empty_tokens'] += 1
                    continue
                if len(tokens) > 32768:
                    raise ValueError(f'Input {row["id"]} exceeds current full-prefill limit: {len(tokens)}; do not silently truncate')
                group = hashlib.sha256(system.encode()).hexdigest()[:16]
                if group not in groups:
                    groups[group] = len(groups)
                jobs.append(dict(
                    original_index=index, source_id=str(row['id']), source_file=str(path),
                    source_row_index=local_index, family=groups[group], group_id=group,
                    family_ordinal=ordinal[group], role='consumer', endpoint=None,
                    suffix_tokens=None, user_message_tokens=len(tokenizer.encode(user, add_special_tokens=False)),
                    tokens=tokens, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                ))
                ordinal[group] += 1
                if len(jobs) == 1024:
                    break
            if len(jobs) == 1024:
                break
        if len(jobs) == 1024:
            break
    assert len(jobs) == 1024
    assert len({j['original_index'] for j in jobs}) == 1024
    digest = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()
    contract = dict(
        name='toolbench-native', variant='original_order_first1024_system_firstuser',
        requests=len(jobs), families=len(groups), sources=files, tokenizer=str(MODEL),
        tokenizer_sha256=file_hash(MODEL/'tokenizer.json'),
        chat_template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        prompt_layout='system-api-then-first-user-v1', native_order=True,
        selection='First 1024 valid train rows in sorted shard order; no group/overlap/length-benefit selection',
        cold_start=True, business_warmup_requests=0, tokens_sha256=digest,
        text_truncation=False, artificial_repetition=False,
        endpoint_semantics='No synthetic fork E; real X and C are recorded at runtime',
    )
    lengths=[len(j['tokens']) for j in jobs]
    report=dict(status='validated', requests=1024, families=len(groups),
        prompt_tokens=dict(min=min(lengths),mean=statistics.mean(lengths),
                           median=statistics.median(lengths),max=max(lengths)),
        natural_exact_prompt_repeats=1024-len({j['prompt_sha256'] for j in jobs}),
        requests_per_group=dict(sorted(ordinal.items())), rejected=dict(rejected),
        tokens_sha256=digest)
    OUT.mkdir(parents=True, exist_ok=True)
    for name,value in [('toolbench_workload.json',dict(contract=contract,jobs=jobs)),
                       ('workload_validation.json',report)]:
        path=OUT/name
        if path.exists():
            assert json.loads(path.read_text()) == value, 'Existing workload differs'
        else:
            path.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='requests_per_group'},indent=2))


if __name__=='__main__':
    main()
