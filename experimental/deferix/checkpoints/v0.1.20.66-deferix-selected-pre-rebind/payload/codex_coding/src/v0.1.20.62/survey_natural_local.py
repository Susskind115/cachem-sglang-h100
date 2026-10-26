"""Bounded, CPU-only local inventory for natural hybrid-State-miss workloads.

Run: python codex_coding/src/v0.1.20.62/survey_natural_local.py
No source text, token IDs, request IDs, or conversation IDs are saved.
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile


DATA = Path('/data-aisoft/zhujianian/Uneed/huggingface_download')
OUTPUT = Path('codex_coding/results/v0.1.20.62/natural_workload_survey/local')
KIMI = 'kimi-k25-workers-5p3d-all-decodes_finish_fullids_redacted_2026-04-07'
LIMIT = 2000


def fingerprint(path):
    with path.open('rb') as stream:
        prefix = stream.read(65536)
    stat = path.stat()
    return dict(path=str(path), bytes=stat.st_size,
                mtime_utc=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                sha256_first_65536_bytes=hashlib.sha256(prefix).hexdigest(),
                fingerprint_scope='first min(file_size, 65536) bytes only')


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def replay_pair_stats(groups):
    """Compare adjacent rows within each group in file order (a constructed replay)."""
    count = Counter()
    examples = []
    lcps = []
    for prompts in groups.values():
        for previous, current in zip(prompts, prompts[1:]):
            x = lcp(previous, current)
            lcps.append(x)
            count['within_group_adjacent_pairs'] += 1
            if previous == current:
                count['identical_prompt_pairs'] += 1
            elif current.startswith(previous):
                count['append_only_pairs'] += 1
            elif x < len(previous):
                count['rollback_like_pairs'] += 1
                if x >= 4096 and len(previous) >= 8192:
                    count['rollback_like_pairs_lcp_ge_4096_prior_ge_8192_chars'] += 1
                    if len(examples) < 3:
                        examples.append(dict(prior_chars=len(previous), later_chars=len(current),
                                             lcp_chars=x))
            else:
                count['other_pairs'] += 1
    return dict(counts=dict(count), lcp_chars_min_max=[min(lcps), max(lcps)] if lcps else [],
                anonymized_examples=examples)


def jsonl(stream, limit):
    for i, line in enumerate(stream):
        if i >= limit:
            break
        yield json.loads(line)


def array_prefix(path, limit):
    """Incrementally decode a bounded prefix of a large JSON array."""
    decoder = json.JSONDecoder()
    with path.open(encoding='utf-8') as stream:
        buf = stream.read(65536)
        assert buf.lstrip().startswith('['), 'Expected top-level JSON array'
        buf = buf[buf.index('[') + 1:]
        for _ in range(limit):
            while True:
                buf = buf.lstrip(' \n\r\t,')
                if buf.startswith(']'):
                    return
                try:
                    row, end = decoder.raw_decode(buf)
                    buf = buf[end:]
                    yield row
                    break
                except json.JSONDecodeError:
                    more = stream.read(65536)
                    if not more:
                        raise ValueError('Truncated JSON array')
                    buf += more


def oasst(path, limit):
    trees = defaultdict(list)
    order = []
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for row in jsonl(stream, limit):
            tree = row['message_tree_id']
            if tree not in trees:
                order.append(tree)
            trees[tree].append(row)
    # Last tree may be cut off by the row cap; never evaluate its branch structure.
    complete = order[:-1]
    out = Counter()
    roles = Counter()
    dates = []
    examples = []
    max_prompt_chars = 0
    for tree in complete:
        rows = trees[tree]
        by_id = {r['message_id']: r for r in rows}
        out['complete_trees'] += 1
        out['messages'] += len(rows)
        out['file_order_timestamp_descents'] += sum(
            rows[i]['created_date'] > rows[i + 1]['created_date']
            for i in range(len(rows) - 1)
            if rows[i]['created_date'] and rows[i + 1]['created_date'])
        roles.update(r['role'] for r in rows)
        dates.extend(r['created_date'] for r in rows if r['created_date'])
        children = Counter(r['parent_id'] for r in rows if r['parent_id'])
        out['branched_parent_nodes'] += sum(n > 1 for n in children.values())
        out['assistant_sibling_pairs'] += sum(
            n * (n - 1) // 2 for parent in children
            if (n := sum(r['parent_id'] == parent and r['role'] == 'assistant' for r in rows)) > 1)
        prompts = []
        for r in rows:
            if r['role'] != 'assistant' or not r.get('parent_id'):
                continue
            chain = []
            parent = r['parent_id']
            visited = set()
            while parent in by_id and parent not in visited:
                visited.add(parent)
                p = by_id[parent]
                chain.append(p)
                parent = p['parent_id']
            if parent is not None or not chain:
                out['incomplete_paths'] += 1
                continue
            chain.reverse()
            # A request to generate r includes its ancestors, not r's answer.
            prompt = ''.join(f"\n<{p['role']}>\n{p['text']}" for p in chain)
            prompts.append((r, prompt, len(chain)))
            max_prompt_chars = max(max_prompt_chars, len(prompt))
        prompts.sort(key=lambda item: (item[0]['created_date'] or '', item[0]['message_id']))
        out['assistant_request_proxies'] += len(prompts)
        for prior, later in zip(prompts, prompts[1:]):
            p, s, depth = prior
            q, t, next_depth = later
            out['chronological_adjacent_request_proxy_pairs'] += 1
            x = lcp(s, t)
            if s == t:
                out['identical_prompt_pairs_direct_hit'] += 1
                if p['parent_id'] == q['parent_id']:
                    out['identical_prompt_pairs_same_parent'] += 1
            elif t.startswith(s):
                out['append_only_prompt_pairs'] += 1
            elif x < len(s) and x >= 2048:
                out['rollback_like_pairs_lcp_ge_2048_chars'] += 1
                if len(s) >= 4096:
                    out['rollback_like_pairs_prior_ge_4096_chars'] += 1
                    if len(examples) < 4:
                        examples.append(dict(prior_chars=len(s), later_chars=len(t),
                                             lcp_chars=x, prior_depth=depth,
                                             later_depth=next_depth,
                                             prior_answer_synthetic=p.get('synthetic'),
                                             later_answer_synthetic=q.get('synthetic')))
            else:
                out['other_divergent_pairs'] += 1
                if x < len(s) and x >= 256:
                    out['other_divergent_pairs_lcp_ge_256_chars'] += 1
    return dict(source=fingerprint(path), sample_limit_rows=limit,
                sampled_rows_including_incomplete_final_tree=sum(map(len, trees.values())),
                schema=sorted(trees[order[0]][0]) if order else [],
                counts=dict(out), max_assistant_request_proxy_chars=max_prompt_chars,
                roles=dict(roles), dates_lexical_min_max=[min(dates), max(dates)] if dates else [],
                anonymized_examples=examples,
                caveat='Created date is per message, not a log of actual model inference/cache residency. '
                       'Consecutive assistant creation events may be independent human/model contributions; '
                       'prompt proxies include dataset answer text and no model chat template. '
                       'LCP is in characters, NOT tokens.')


def sharegpt(path, limit):
    rows = list(array_prefix(path, limit))
    lengths = [len(r.get('conversations', [])) for r in rows]
    speakers = Counter(m.get('from') for r in rows for m in r.get('conversations', []))
    return dict(source=fingerprint(path), sample_limit_rows=limit, sampled_rows=len(rows),
                schema=sorted(rows[0]) if rows else [],
                conversation_entry_schema=sorted(rows[0]['conversations'][0]) if rows and rows[0].get('conversations') else [],
                speakers=dict(speakers), multi_turn=sum(n >= 4 for n in lengths),
                max_messages=max(lengths, default=0),
                with_timestamp=sum(bool(r.get('timestamp') or r.get('created_at')) for r in rows),
                caveat='Conversation order is within a record; cross-conversation arrival order/cache retention unavailable. '
                       'Split/cleaned records are not rollback traces.')


def loogle(path, limit):
    docs = Counter()
    context_hashes = defaultdict(set)
    lengths = []
    rows = []
    replay = defaultdict(list)
    with path.open(encoding='utf-8') as stream:
        for row in jsonl(stream, limit):
            rows.append(row)
            docs[row['doc_id']] += 1
            context_hashes[row['doc_id']].add(hashlib.sha256(row['context'].encode()).hexdigest())
            lengths.append(len(row['context']))
            replay[row['doc_id']].append(row['context'] + '\nQuestion: ' + row['question'])
    return dict(source=fingerprint(path), sample_limit_rows=limit, sampled_rows=len(rows),
                schema=sorted(rows[0]) if rows else [], unique_docs=len(docs),
                docs_with_multiple_questions=sum(n > 1 for n in docs.values()),
                docs_with_changed_context=sum(len(v) > 1 for v in context_hashes.values()),
                context_char_min_max=[min(lengths), max(lengths)] if lengths else [],
                constructed_replay=replay_pair_stats(replay),
                caveat='Same document plus several questions yields a shared-root template, not observed rollback '
                       'or a timed serving sequence; file order is not user request arrival order.')


def scrolls(path, member, limit):
    rows = []
    with zipfile.ZipFile(path) as archive, archive.open(member) as stream:
        for row in jsonl(io.TextIOWrapper(stream, encoding='utf-8'), limit):
            rows.append(row)
    ids = Counter(r['id'].split('_')[0] for r in rows)
    replay = defaultdict(list)
    for row in rows:
        replay[row['id'].split('_')[0]].append(row['input'])
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(member)
        member_fingerprint = dict(uncompressed_bytes=info.file_size, crc32=f'{info.CRC:08x}')
    return dict(source=fingerprint(path), member=member, member_fingerprint=member_fingerprint,
                sample_limit_rows=limit,
                sampled_rows=len(rows), schema=sorted(rows[0]) if rows else [],
                article_key_rule='id.split("_")[0], as used in build_quality_comb.py',
                article_keys=len(ids), keys_with_multiple_rows=sum(n > 1 for n in ids.values()),
                input_chars_min_max=[min(len(r['input']) for r in rows), max(len(r['input']) for r in rows)] if rows else [],
                constructed_replay=replay_pair_stats(replay),
                caveat='Repeated article text with distinct questions is a shared-root template; no '
                       'request chronology, rollback, or cache state in benchmark rows.')


def azure(path, limit):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = [row for _, row in zip(range(limit), reader)]
    timestamps = [r['TIMESTAMP'] for r in rows if r.get('TIMESTAMP')]
    context = [int(r['ContextTokens']) for r in rows if r.get('ContextTokens', '').isdigit()]
    return dict(source=fingerprint(path), sample_limit_rows=limit, sampled_rows=len(rows),
                schema=columns, first_last_timestamp=[min(timestamps), max(timestamps)] if timestamps else [],
                timestamp_in_file_order=sum(a <= b for a, b in zip(timestamps, timestamps[1:])),
                adjacent_timestamp_pairs=max(0, len(timestamps) - 1),
                context_token_min_max=[min(context), max(context)] if context else [],
                caveat='Real arrival times and lengths only; no prompt bytes/token IDs, session/parent ID, '
                       'LCP or cache residency. Cannot prove shared prefixes from this file.')


def kimi(path, limit):
    count = Counter()
    lens = []
    with path.open(encoding='utf-8', errors='replace') as stream:
        for _, line in zip(range(limit), stream):
            count['sampled_lines'] += 1
            count['finish_lines'] += line.startswith('Finish:')
            count['redacted_input_id_lines'] += '<REDACTED_INPUT_IDS>' in line
            count['redacted_output_id_lines'] += '<REDACTED_OUTPUT_IDS>' in line
            count['rid_field_lines'] += bool(re.search(r"\brid=", line))
            count['iso_timestamp_prefix_lines'] += bool(re.match(r'^\d{4}-\d\d-\d\d', line))
            m = re.search(r'input_ids_len=(\d+)', line)
            if m:
                lens.append(int(m.group(1)))
    return dict(source=fingerprint(path), sample_limit_lines=limit, counts=dict(count),
                input_ids_len_min_max=[min(lens), max(lens)] if lens else [],
                caveat='Finish line position is not a reliable arrival timestamp. IDs/prefix comparisons '
                       'cannot be reconstructed from redacted input_ids; rid is not a parent/session link.')


def render(result):
    lines = ['# Local natural-workload inventory', '',
             'Bounded prefix sample; counts are sample counts, not full-dataset prevalence. '
             'No GPU, model inference, installs, or dataset-wide scan. Character LCP is not token LCP.', '',
             '| Source | Sample | What the local file establishes | Hybrid-State-miss status |',
             '| --- | ---: | --- | --- |']
    o = result['oasst2']
    c = o['counts']
    lines.append(f"| OASST2 ready.messages | {o['sampled_rows_including_incomplete_final_tree']} rows "
                 f"({c.get('complete_trees', 0)} complete trees) | "
                 f"{c.get('assistant_request_proxies', 0)} assistant request proxies, "
                 f"{c.get('rollback_like_pairs_prior_ge_4096_chars', 0)} adjacent chronological "
                 f"rollback-like pairs (prior >=4096 chars; LCP >=2048 chars); "
                 f"{c.get('identical_prompt_pairs_same_parent', 0)} identical-prompt same-parent siblings | "
                 'Natural tree text, synthetic request replay; not observed cache miss |')
    s = result['sharegpt']
    lines.append(f"| ShareGPT cleaned split | {s['sampled_rows']} records | "
                 f"{s['multi_turn']} with >=4 messages; no timestamp in {s['sampled_rows']} sampled records | "
                 'Natural chat; extension usually append-only; no observed rollback |')
    for key in ('loogle_longdep', 'loogle_shortdep'):
        r = result[key]
        lines.append(f"| {key} | {r['sampled_rows']} rows | {r['docs_with_multiple_questions']} "
                     'docs with >1 question; '
                     f"{r['constructed_replay']['counts'].get('rollback_like_pairs_lcp_ge_4096_prior_ge_8192_chars', 0)} "
                     'long-LCP pairs in file-order-within-doc template | '
                     'Natural document, synthetic shared-root replay only |')
    r = result['scrolls_quality']
    lines.append(f"| SCROLLS QuALITY | {r['sampled_rows']} rows | "
                 f"{r['keys_with_multiple_rows']} article keys with >1 row; "
                 f"{r['constructed_replay']['counts'].get('rollback_like_pairs_lcp_ge_4096_prior_ge_8192_chars', 0)} "
                 'long-LCP pairs in file-order-within-article template | '
                 'Natural article, no sampled long shared prefix in given input order |')
    for key in ('azure_code', 'azure_conv'):
        r = result[key]
        lines.append(f"| {key} | {r['sampled_rows']} rows | timestamp + context/generated lengths | "
                     'Real arrival trace; no prompt/LCP or session |')
    r = result['kimi']
    lines.append(f"| Redacted Kimi log | {r['counts']['sampled_lines']} lines | "
                 f"{r['counts']['redacted_input_id_lines']} input and "
                 f"{r['counts']['redacted_output_id_lines']} output ID arrays redacted; "
                 f"{r['counts']['iso_timestamp_prefix_lines']} ISO timestamp prefixes | "
                 'Real completion trace; no reconstructible LCP |')
    lines.extend(['', '## Recommendation', '',
                  '1. Prefer LooGLE as a natural-text fixture: each sampled doc has unchanged context '
                  'and multiple authentic questions. A fixed document-plus-question prompt template '
                  'creates long structural LCP; file-order-within-doc pairs are a chosen replay, '
                  'not traffic. To test hybrid miss, verify model-token LCP x < prior retained State '
                  'depth d, no reusable State at or before x, Factor retention and actual '
                  'restore path. A State at the document boundary would instead be a direct '
                  'State hit; retention after the first request is not implied by the dataset.',
                  '2. OASST2 preserves parent/branch/timestamp metadata for branch-derived prompts, '
                  'but the bounded sample has zero adjacent long rollback-like pairs under the '
                  'stated thresholds; multiple assistant responses to one identical parent prompt '
                  'are direct State-reuse candidates only if a prompt State is retained, not rollback. '
                  'Any reordered branch replay must be labeled synthetic. '
                  'QuALITY sampled same-article pairs have only 0-64 character LCP in '
                  'file order; their input formatting is not a long-prefix fixture.',
                  '3. None of the inspected local files proves a natural observed hybrid State miss: '
                  'Azure lacks prompts, Kimi redacts token IDs, conversation datasets lack '
                  'serving/cache state. Do not claim measured FullFactor recovery from this survey.',
                  '', '## Provenance and limitations', '',
                  'OASST2 analyzed raw ready.messages JSONL gzip; its local train/validation '
                  'parquet files were inventoried only. /home/wuhang/models/LooGLE and '
                  'Qwen3.5-35B-A3B are independent directories, not symlinks to the dataset root. '
                  'See survey.json inventory for exact paths.', '',
                  'Exact source paths, byte sizes, modification times, 64 KiB-prefix SHA-256 hashes, '
                  'schema, bounds and caveats are in survey.json. Prefix hashes are not full-file hashes. '
                  'No tokenizer package was used; all reported LCP thresholds are characters, '
                  'not model tokens. Samples use the first N rows only, not random draws. '
                  'Constructed-replay pair counts group rows by doc/article in file order, '
                  'which does not imply real arrival order or State/Factor retention. '
                  'The long-LCP cutoff in this report is x >=4096 characters and previous '
                  'prompt >=8192 characters; LooGLE uses context + "\\nQuestion: " + question.'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--limit', type=int, default=LIMIT)
    args = parser.parse_args()
    if not 1 <= args.limit <= LIMIT:
        parser.error('limit must be 1..2000')
    share = DATA / 'ShareGPT_Vicuna_unfiltered'
    oasst_dir = DATA / 'oasst2'
    home_models = [Path('/home/wuhang/models/LooGLE'),
                   Path('/home/wuhang/models/Qwen3.5-35B-A3B')]
    result = dict(sample_strategy='first N records/lines (non-random)', limit=args.limit,
                  measured_at_utc=datetime.now(timezone.utc).isoformat(),
                  inventory=dict(oasst2_analyzed='raw ready.messages.jsonl.gz, not parquet',
                                 oasst2_parquet_inventory_only=[fingerprint(p) for p in sorted((oasst_dir / 'data').glob('*.parquet'))],
                                 home_models_directories=[dict(path=str(p), is_directory=p.is_dir(),
                                                               is_symlink=p.is_symlink(), realpath=str(p.resolve()))
                                                          for p in home_models],
                                 loogle_analyzed_root=str(DATA / 'LooGLE/data'),
                                 loogle_home_models_used=False),
                  oasst2=oasst(oasst_dir / '2023-11-05_oasst2_ready.messages.jsonl.gz', args.limit),
                  sharegpt=sharegpt(share / 'ShareGPT_V3_unfiltered_cleaned_split.json', min(args.limit, 200)),
                  loogle_longdep=loogle(DATA / 'LooGLE/data/longdep_qa.jsonl', min(args.limit, 100)),
                  loogle_shortdep=loogle(DATA / 'LooGLE/data/shortdep_qa.jsonl', min(args.limit, 100)),
                  scrolls_quality=scrolls(DATA / 'scrolls/quality.zip', 'quality/train.jsonl', min(args.limit, 150)),
                  azure_code=azure(DATA / 'AzureLLMInferenceTrace/AzureLLMInferenceTrace_code_1week.csv', args.limit),
                  azure_conv=azure(DATA / 'AzureLLMInferenceTrace/AzureLLMInferenceTrace_conv_1week.csv', args.limit),
                  kimi=kimi(DATA / KIMI / '00.redacted.log', args.limit))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'survey.json').write_text(json.dumps(result, indent=2, ensure_ascii=True) + '\n')
    (args.output / 'survey.md').write_text(render(result))
    print(f"Wrote {args.output / 'survey.json'} and {args.output / 'survey.md'}")


if __name__ == '__main__':
    main()
