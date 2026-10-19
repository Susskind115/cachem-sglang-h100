"""Build a reproducible QuALITY/ShareGPT comb without launching inference."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import zipfile

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[3]
DATA = Path('/data-aisoft/zhujianian/Uneed/huggingface_download')
DEFAULT_OUTPUT = ROOT / 'codex_coding/results/v0.1.20.60/quality_comb'
SEEDS = dict(quality=9401, sharegpt=9402, endpoints=9403, order=9404)
FAMILIES = 8
PER_FAMILY = 128
TRUNK = 1024
WINDOW = 128


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def object_hash(value):
    # JSON converts integer histogram keys to strings on disk.
    value = json.loads(json.dumps(value))
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()


def lcp(left, right):
    return next(
        (i for i, (a, b) in enumerate(zip(left, right)) if a != b),
        min(len(left), len(right)),
    )


def distribution(values):
    ordered = sorted(values)
    return dict(
        count=len(values), min=min(values), mean=statistics.mean(values),
        p50=statistics.median(values),
        p95=ordered[round((len(ordered) - 1) * .95)], max=max(values),
    )


def build(args):
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer), local_files_only=True, trust_remote_code=False
    )
    with zipfile.ZipFile(args.quality) as archive:
        with archive.open('quality/train.jsonl') as stream:
            quality_rows = [json.loads(line) for line in stream]
    quality_order = list(range(len(quality_rows)))
    random.Random(SEEDS['quality']).shuffle(quality_order)
    trunks, sources, article_keys = [], [], set()
    for index in quality_order:
        row = quality_rows[index]
        # SCROLLS QuALITY IDs repeat the article prefix across question IDs.
        article_key = row['id'].split('_')[0]
        if article_key in article_keys:
            continue
        full = tokenizer.encode(row['input'], add_special_tokens=False)
        if len(full) < TRUNK:
            continue
        tokens = full[:TRUNK]
        if any(lcp(tokens, prior) >= 256 for prior in trunks):
            continue
        trunks.append(tokens)
        article_keys.add(article_key)
        sources.append(dict(
            family=len(trunks) - 1, row_index=index, id=row['id'], pid=row['pid'],
            article_key=article_key, original_tokens=len(full),
            input_sha256=hashlib.sha256(row['input'].encode()).hexdigest(),
            trunk_tokens=tokens,
        ))
        if len(trunks) == FAMILIES:
            break
    assert len(trunks) == FAMILIES, 'Not enough independent QuALITY trunks'
    print('Selected eight QuALITY trunks; loading ShareGPT.', flush=True)
    with args.sharegpt.open() as stream:
        share_rows = json.load(stream)
    share_order = list(range(len(share_rows)))
    random.Random(SEEDS['sharegpt']).shuffle(share_order)
    share_cursor = iter(share_order)
    endpoint_rng = random.Random(SEEDS['endpoints'])
    seen_texts = set()
    rejected = Counter()
    families = []
    for family, trunk in enumerate(trunks):
        jobs = []
        for ordinal in range(PER_FAMILY):
            endpoint = endpoint_rng.randrange(TRUNK - WINDOW, TRUNK)
            for index in share_cursor:
                record = share_rows[index]
                first_human = next(
                    ((i, m) for i, m in enumerate(record['conversations'])
                     if m['from'] == 'human'), None,
                )
                if first_human is None:
                    rejected['no_human_message'] += 1
                    continue
                message_index, message = first_human
                text = message['value']
                text_hash = hashlib.sha256(text.encode()).hexdigest()
                if text_hash in seen_texts:
                    rejected['duplicate_human_text'] += 1
                    continue
                suffix = tokenizer.encode(text, add_special_tokens=False)
                if not suffix:
                    rejected['empty_human_tokens'] += 1
                    continue
                if suffix[0] == trunk[endpoint]:
                    rejected['first_token_does_not_fork'] += 1
                    continue
                seen_texts.add(text_hash)
                break
            else:
                raise RuntimeError('Not enough distinct ShareGPT suffixes')
            tokens = trunk[:endpoint] + suffix
            assert lcp(tokens, trunk) == endpoint
            assert tokens[endpoint:] == tokenizer.encode(
                message['value'], add_special_tokens=False
            ), 'Suffix must preserve the complete first human message'
            jobs.append(dict(
                family=family, family_ordinal=ordinal, role='consumer',
                consumer=ordinal, endpoint=endpoint, tokens=tokens,
                suffix_tokens=len(suffix), quality_id=sources[family]['id'],
                sharegpt_id=record['id'], sharegpt_row_index=index,
                sharegpt_message_index=message_index, suffix_text_sha256=text_hash,
            ))
        families.append(jobs)
    order_rng = random.Random(SEEDS['order'])
    jobs = []
    for ordinal in range(PER_FAMILY):
        order = list(range(FAMILIES))
        order_rng.shuffle(order)
        for family in order:
            jobs.append({**families[family][ordinal], 'original_index': len(jobs)})
    assert len(jobs) == FAMILIES * PER_FAMILY
    assert len({tuple(j['tokens']) for j in jobs}) == len(jobs)
    assert len({j['suffix_text_sha256'] for j in jobs}) == len(jobs)
    assert len({j['sharegpt_row_index'] for j in jobs}) == len(jobs)
    assert Counter(j['family'] for j in jobs) == dict.fromkeys(range(FAMILIES), PER_FAMILY)
    assert all(j['original_index'] == i for i, j in enumerate(jobs))
    pairwise = [[lcp(a, b) for b in trunks] for a in trunks]
    assert all(pairwise[i][j] < 256 for i in range(FAMILIES) for j in range(i))
    assert any(j['endpoint'] % 16 for j in jobs), 'Endpoints must not be page aligned'
    tokenizer_hashes = {
        name: file_hash(args.tokenizer / name)
        for name in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')
        if (args.tokenizer / name).is_file()
    }
    contract = dict(
        name='quality-comb', families=FAMILIES, requests=len(jobs),
        requests_per_family=PER_FAMILY, seeds=SEEDS, min_join_tokens=256,
        cold_start=True, business_warmup_requests=0, source_requests=0,
        producer_requests=0, pairwise_lcp=pairwise,
        rate_global=None, budget_state_equivalents=None, max_running_requests=None,
        generation_max_new_tokens=None,
        family_shape=dict(
            trunk_tokens=TRUNK, endpoint_low_inclusive=TRUNK-WINDOW,
            endpoint_high_exclusive=TRUNK, endpoint_sampling='uniform_with_replacement',
            suffix='complete_first_human_message', suffix_tokens='variable_untruncated',
        ),
        source=dict(quality=str(args.quality), quality_split='train',
                    quality_field='input', quality_sha256=file_hash(args.quality),
                    sharegpt=str(args.sharegpt), sharegpt_sha256=file_hash(args.sharegpt)),
        tokenizer=dict(path=str(args.tokenizer), files_sha256=tokenizer_hashes,
                       add_special_tokens=False, chat_template=False,
                       concatenation='tokenize trunk and suffix separately, concatenate IDs'),
        ordering='one request per family per round; shuffle family order each round',
        tokens_sha256=object_hash(jobs),
    )
    report = dict(
        status='validated', requests=len(jobs),
        suffix_tokens=distribution([j['suffix_tokens'] for j in jobs]),
        prompt_tokens=distribution([len(j['tokens']) for j in jobs]),
        endpoint_tokens=distribution([j['endpoint'] for j in jobs]),
        source_rejections=dict(rejected), pairwise_trunk_lcp=pairwise,
        unique_jobs=len(jobs), unique_suffixes=len(seen_texts),
        families=[],
        notes=[
            'No length filtering or truncation of selected ShareGPT human messages.',
            'Non-forking first tokens, duplicate texts and empty messages are rejected.',
            'Endpoints describe divergence from the reference trunk, not current cache hits.',
            'Suffixes at the same endpoint can share additional natural-language tokens.',
            'Article keys are the leading component of local QuALITY record IDs.',
            'No source/producer seed requests. All 1024 requests are measured consumers.',
            'Serving rate, resource budget and generation length remain unset.',
        ],
    )
    for family, rows in enumerate(families):
        histogram = Counter(row['endpoint'] for row in rows)
        report['families'].append(dict(
            family=family, quality_id=sources[family]['id'],
            requests=len(rows), unique_endpoints=len(histogram),
            endpoint_histogram=dict(sorted(histogram.items())),
            suffix_tokens=distribution([r['suffix_tokens'] for r in rows]),
            prompt_tokens=distribution([len(r['tokens']) for r in rows]),
        ))
    return dict(contract=contract, jobs=jobs), dict(families=sources), report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quality', type=Path, default=DATA / 'scrolls/quality.zip')
    parser.add_argument('--sharegpt', type=Path, default=DATA /
                        'ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json')
    parser.add_argument('--tokenizer', type=Path,
                        default=Path('/home/wuhang/models/Qwen3.5-35B-A3B'))
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    names = ('workload.json', 'sources.json', 'validation.json')
    if not args.verify_only and any((args.output_dir / name).exists() for name in names):
        raise FileExistsError('Output exists; use --verify-only or a fresh output directory')
    values = build(args)
    if args.verify_only:
        for name, value in zip(names, values):
            with (args.output_dir / name).open() as stream:
                stored = json.load(stream)
            assert object_hash(stored) == object_hash(value), f'Reproduction mismatch: {name}'
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, value in zip(names, values):
            (args.output_dir / name).write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(dict(
        verify_only=args.verify_only, output_dir=str(args.output_dir),
        tokens_sha256=values[0]['contract']['tokens_sha256'],
        requests=values[2]['requests'], suffix_tokens=values[2]['suffix_tokens'],
        prompt_tokens=values[2]['prompt_tokens'],
        unique_endpoints=[r['unique_endpoints'] for r in values[2]['families']],
        source_rejections=values[2]['source_rejections'],
    ), indent=2), flush=True)


if __name__ == '__main__':
    main()
