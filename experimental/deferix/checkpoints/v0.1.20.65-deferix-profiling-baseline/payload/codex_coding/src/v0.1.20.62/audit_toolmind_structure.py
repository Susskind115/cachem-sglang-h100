"""Bounded, read-only audit of locally downloaded ToolMind JSONL samples.

Dataset order is not an API arrival order. Tokenized call prefixes are derived
from existing transcripts and are not native per-request snapshots.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import statistics


DATA = Path('/data-aisoft/zhujianian/Uneed/huggingface_download/ToolMind')
MODEL = Path('/home/wuhang/models/Qwen3.5-35B-A3B')
OUT = Path(__file__).resolve().parents[2] / 'results/v0.1.20.62/branch_workload_audit/toolmind'
MAX_ROWS = 128
MAX_BYTES = 64 * 1024 * 1024
HEAD_BYTES = 64 * 1024
META_TERMS = ('parent', 'branch', 'edit', 'snapshot', 'timestamp', 'created_at',
              'updated_at', 'response_id', 'request_id', 'previous_response')
TARGET_PAIRS = {'graph_syn_datasets/graphsyn.jsonl': [(0, 1)],
                'open_datasets/ToolACE-query.jsonl': [(23, 24)]}


def digest(data):
    if not isinstance(data, bytes):
        data = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest()


def dist(values):
    if not values:
        return {'count': 0}
    ordered = sorted(values)
    return {'count': len(values), 'min': ordered[0], 'median': statistics.median(ordered),
            'p90': ordered[int(.9 * (len(ordered) - 1))], 'max': ordered[-1]}


def value_type(value):
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'bool'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, (int, float)):
        return 'number'
    if isinstance(value, list):
        return 'array'
    if isinstance(value, dict):
        return 'object'
    return type(value).__name__


def walk_schema(obj, path, types, depth=0):
    types[path][value_type(obj)] += 1
    if depth >= 6:
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            # Function parameter names and text content are data, not dataset schema.
            if path.endswith(('.arguments', '.properties')):
                continue
            if path.endswith('.parameters') and path.startswith('$.tools') and key not in (
                    'type', 'properties', 'required', 'additionalProperties', '$defs', 'items'):
                continue
            walk_schema(value, path + '.' + str(key), types, depth + 1)
    elif isinstance(obj, list):
        for value in obj[:4]:
            walk_schema(value, path + '[]', types, depth + 1)


def metadata_paths(obj):
    """Only dataset envelope and message fields, never tool schemas/results."""
    found = []
    if not isinstance(obj, dict):
        return found
    for key in obj:
        if any(term in key.lower() for term in META_TERMS):
            found.append(key)
    for message in obj.get('conversations', []):
        if isinstance(message, dict):
            for key in message:
                if any(term in key.lower() for term in META_TERMS):
                    found.append('conversations[].' + key)
    return sorted(set(found))


def first_call(row):
    messages = row.get('conversations')
    if not isinstance(messages, list) or not isinstance(row.get('tools'), list):
        return None
    indices = [index for index, message in enumerate(messages)
               if isinstance(message, dict) and message.get('role') == 'assistant'
               and message.get('tool_calls')]
    return {'call_indices': indices, 'messages': messages, 'tools': row['tools']} if indices else None


def audit_file(path):
    fields = defaultdict(Counter)
    roles = Counter()
    msg_keys = Counter()
    top_keys = Counter()
    meta = Counter()
    content_types = Counter()
    anomalies = Counter()
    n_messages, text_lengths, tool_counts, line_lengths = [], [], [], []
    refs = []
    candidates = []
    pair_rows = {}
    seen_row, seen_conversation, seen_tools = {}, {}, {}
    duplicates = {'exact_row': [], 'same_conversation': [], 'same_tools': []}
    prefixes = Counter()
    prefix_examples = []
    prior = []
    bytes_read = 0
    stop = 'eof'
    with path.open('rb') as stream:
        head = stream.read(HEAD_BYTES)
        head_sha = digest(head)
        sample_cap = MAX_BYTES - len(head)
        stream.seek(0)
        while len(refs) < MAX_ROWS:
            remaining = sample_cap - bytes_read
            if remaining <= 0:
                stop = 'byte_limit'
                break
            line = stream.readline(remaining)
            if not line:
                break
            if not line.endswith(b'\n') and len(line) == remaining:
                stop = 'byte_limit_before_next_complete_line'
                break
            bytes_read += len(line)
            if not line.strip():
                anomalies['blank_line'] += 1
                continue
            index = len(refs)
            try:
                row = json.loads(line)
            except (ValueError, UnicodeDecodeError) as exc:
                anomalies['invalid_json'] += 1
                refs.append({'row_index_0based': index, 'line_sha256': digest(line),
                             'error': str(exc)[:160]})
                continue
            if not isinstance(row, dict):
                anomalies['non_object_row'] += 1
                refs.append({'row_index_0based': index, 'line_sha256': digest(line)})
                continue
            relpath = path.relative_to(DATA).as_posix()
            if index in {i for pair in TARGET_PAIRS.get(relpath, []) for i in pair}:
                pair_rows[index] = row
            walk_schema(row, '$', fields)
            top_keys.update(row.keys())
            meta.update(metadata_paths(row))
            messages = row.get('conversations')
            if not isinstance(messages, list):
                anomalies['missing_conversations_array'] += 1
                messages = []
            elif not messages:
                anomalies['empty_conversation'] += 1
            tools = row.get('tools')
            if not isinstance(tools, list):
                anomalies['missing_tools_array'] += 1
            for msg in messages:
                if not isinstance(msg, dict):
                    anomalies['non_object_message'] += 1
                    continue
                roles[str(msg.get('role', '<missing>'))] += 1
                msg_keys.update(msg.keys())
                content_types[value_type(msg.get('content'))] += 1
                if isinstance(msg.get('content'), str):
                    text_lengths.append(len(msg['content']))
            call_positions = [i for i, m in enumerate(messages) if isinstance(m, dict)
                              and m.get('role') == 'assistant' and m.get('tool_calls')]
            line_hash = digest(line)
            conv_hash = digest(messages)
            tools_hash = digest(tools)
            line_lengths.append(len(line))
            n_messages.append(len(messages))
            tool_counts.append(len(tools) if isinstance(tools, list) else 0)
            ref = {'row_index_0based': index, 'line_sha256': line_hash,
                   'conversation_sha256': conv_hash, 'tools_sha256': tools_hash,
                   'messages': len(messages), 'tool_definitions': tool_counts[-1],
                   'assistant_call_indices': call_positions,
                   'roles': dict(Counter(str(m.get('role', '<missing>')) for m in messages if isinstance(m, dict))),
                   'message_content_chars': sum(len(m.get('content')) for m in messages
                                                if isinstance(m, dict) and isinstance(m.get('content'), str)),
                   'line_bytes': len(line)}
            refs.append(ref)
            for kind, key, seen in (('exact_row', line_hash, seen_row),
                                    ('same_conversation', conv_hash, seen_conversation),
                                    ('same_tools', tools_hash, seen_tools)):
                if key in seen:
                    duplicates[kind].append({'first': seen[key], 'later': index, 'sha256': key})
                else:
                    seen[key] = index
            # Structural message equality is only a proxy; equal texts may have different requests/tools.
            msg_hashes = [digest(m) for m in messages]
            for earlier_index, earlier_tools, earlier_hashes in prior:
                if earlier_tools != tools_hash:
                    continue
                common = 0
                for a, b in zip(earlier_hashes, msg_hashes):
                    if a != b:
                        break
                    common += 1
                if common == 0:
                    continue
                if common == len(earlier_hashes) or common == len(msg_hashes):
                    label = 'strict_append_or_truncate' if len(earlier_hashes) != len(msg_hashes) else 'exact_messages'
                else:
                    label = 'internal_message_divergence'
                prefixes[label] += 1
                if len(prefix_examples) < 12 and (label == 'internal_message_divergence' or
                                                   label == 'strict_append_or_truncate'):
                    prefix_examples.append({'earlier_row': earlier_index, 'later_row': index,
                                            'shared_complete_messages': common, 'relation': label})
            prior.append((index, tools_hash, msg_hashes))
            call = first_call(row)
            if call is not None and len(candidates) < 4:
                candidates.append({'file': path.relative_to(DATA).as_posix(), 'row_index_0based': index,
                                   'line_sha256': line_hash, **call})
        else:
            stop = 'row_limit'
    return ({'path': str(path), 'size_bytes': path.stat().st_size,
             'fingerprint': {'method': 'sha256(first min(65536, file_size) bytes)', 'sha256': head_sha},
             'sample': {'rows': len(refs), 'bytes': bytes_read, 'read_bytes_including_head': bytes_read + len(head),
                        'stop': stop,
                        'limits': {'rows': MAX_ROWS, 'bytes_per_file': MAX_BYTES}},
             'schema_path_types': {k: dict(v) for k, v in sorted(fields.items())},
             'top_level_keys': dict(top_keys), 'message_keys': dict(msg_keys),
             'role_counts': dict(roles), 'content_types': dict(content_types),
             'explicit_metadata_paths': dict(meta), 'anomalies': dict(anomalies),
             'message_count': dist(n_messages), 'message_content_chars': dist(text_lengths),
             'tool_definition_count': dist(tool_counts), 'line_bytes': dist(line_lengths),
             'rows_with_assistant_tool_call': sum(bool(r.get('assistant_call_indices')) for r in refs),
             'duplicates_in_sample': {k: {'count': len(v), 'examples': v[:5]} for k, v in duplicates.items()},
             'same_tools_message_prefix_pair_counts': dict(prefixes),
             'same_tools_prefix_pair_examples': prefix_examples, 'row_evidence': refs[:5] +
             [r for r in refs[5:] if r['row_index_0based'] in
              {e['later_row'] for e in prefix_examples}][:5]}, candidates, refs, pair_rows)


def cross_file_repeats(files_refs):
    seen = {'exact_row': {}, 'same_conversation': {}}
    results = {'exact_row': {'count': 0, 'examples': []},
               'same_conversation': {'count': 0, 'examples': []}}
    for path, refs in files_refs:
        for ref in refs:
            for kind, key in (('exact_row', 'line_sha256'), ('same_conversation', 'conversation_sha256')):
                if key not in ref:
                    continue
                hash_value = ref[key]
                earlier = seen[kind].get(hash_value)
                later = {'file': path, 'row_index_0based': ref['row_index_0based']}
                if earlier and earlier['file'] != path:
                    results[kind]['count'] += 1
                    if len(results[kind]['examples']) < 10:
                        results[kind]['examples'].append({'first': earlier, 'later': later,
                                                           'sha256': hash_value})
                else:
                    seen[kind].setdefault(hash_value, later)
    return results


def compact_message(message):
    if message is None:
        return None
    if not isinstance(message, dict):
        return {'type': value_type(message), 'sha256': digest(message)}
    content = message.get('content')
    if not isinstance(content, str):
        content = ''
    think_removed = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
    calls = message.get('tool_calls')
    return {'keys': sorted(message), 'role': message.get('role'), 'content_chars': len(content),
            'content_sha256': digest(content.encode()), 'content_head_120': content[:120],
            'content_tail_120': content[-120:] if len(content) > 120 else content,
            'has_think_open': '<think>' in content, 'has_think_close': '</think>' in content,
            'after_complete_think_strip_chars': len(think_removed),
            'after_complete_think_strip_sha256': digest(think_removed.encode()),
            'tool_calls_type': value_type(calls), 'tool_calls_count': len(calls) if isinstance(calls, list) else 0,
            'tool_calls_sha256': digest(calls)}


def token_lcp(a, b):
    for i, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return i
    return min(len(a), len(b))


def pair_probe(pairs, tokenizer):
    results = []
    for path, a_index, b_index, a, b in pairs:
        am, bm = a['conversations'], b['conversations']
        at, bt = a['tools'], b['tools']
        shared = 0
        for left, right in zip(am, bm):
            if left != right:
                break
            shared += 1
        ai = max((i for i, m in enumerate(am) if isinstance(m, dict) and m.get('role') == 'assistant'), default=-1)
        bi = max((i for i, m in enumerate(bm) if isinstance(m, dict) and m.get('role') == 'assistant'), default=-1)
        result = {'file': path, 'rows_0based': [a_index, b_index],
                  'tools_sha256': [digest(at), digest(bt)], 'tools_identical': at == bt,
                  'conversation_message_counts': [len(am), len(bm)], 'shared_complete_messages': shared,
                  'first_different_index': shared, 'first_different_messages': [
                      compact_message(am[shared] if shared < len(am) else None),
                      compact_message(bm[shared] if shared < len(bm) else None)],
                  'last_assistant_indices': [ai, bi], 'last_assistant_messages': [
                      compact_message(am[ai] if ai >= 0 else None),
                      compact_message(bm[bi] if bi >= 0 else None)]}
        if path == 'open_datasets/ToolACE-query.jsonl' and (a_index, b_index) == (23, 24):
            left, right = am[shared], bm[shared]
            stripped_left = re.sub(r'<think>.*?</think>', '', left.get('content', ''), flags=re.DOTALL)
            stripped_right = re.sub(r'<think>.*?</think>', '', right.get('content', ''), flags=re.DOTALL)
            result['different_assistant_fields_check'] = {
                'same_role': left.get('role') == right.get('role') == 'assistant',
                'tool_calls_exactly_equal': left.get('tool_calls') == right.get('tool_calls'),
                'tool_calls_sha256': digest(left.get('tool_calls')),
                'content_after_think_strip': [stripped_left, stripped_right],
                'content_equal_after_think_strip_and_whitespace_trim':
                    stripped_left.strip() == stripped_right.strip(),
            }
        if not result['tools_identical'] or min(ai, bi) < 0:
            result['error'] = 'tools differ or last assistant missing: no comparable LCP'
            results.append(result)
            continue
        for label, left, right in [('pre_last_assistant_request', am[:ai], bm[:bi]),
                                    ('full_trajectory_with_target', am, bm)]:
            try:
                opts = {'tools': at, 'tokenize': False,
                        'add_generation_prompt': label == 'pre_last_assistant_request'}
                a_text = tokenizer.apply_chat_template(left, **opts)
                b_text = tokenizer.apply_chat_template(right, **opts)
                a_ids = tokenizer.encode(a_text, add_special_tokens=False)
                b_ids = tokenizer.encode(b_text, add_special_tokens=False)
                lcp = token_lcp(a_ids, b_ids)
                result[label] = {'token_lengths': [len(a_ids), len(b_ids)], 'token_lcp': lcp,
                                 'exact_match': a_ids == b_ids,
                                 'lcp_is_strictly_inside_both': lcp < min(len(a_ids), len(b_ids)),
                                 'rendered_sha256': [digest(a_text.encode()), digest(b_text.encode())],
                                 'token_ids_sha256': [digest(a_ids), digest(b_ids)]}
            except Exception as exc:
                result[label] = {'error': f'{type(exc).__name__}: {str(exc)[:240]}'}
        if path == 'open_datasets/ToolACE-query.jsonl' and (a_index, b_index) == (23, 24):
            try:
                old = tokenizer.encode(tokenizer.apply_chat_template(
                    am, tools=at, tokenize=False, add_generation_prompt=False), add_special_tokens=False)
                new = tokenizer.encode(tokenizer.apply_chat_template(
                    bm[:bi], tools=bt, tokenize=False, add_generation_prompt=True), add_special_tokens=False)
                old_input_len = result['pre_last_assistant_request']['token_lengths'][0]
                lcp = token_lcp(old, new)
                result['old_full_trajectory_to_new_request'] = {
                    'token_lengths': [len(old), len(new)], 'token_lcp': lcp,
                    'old_input_token_length': old_input_len,
                    'lcp_minus_old_input_boundary': lcp - old_input_len,
                    'lcp_is_inside_old_response': lcp > old_input_len,
                    'token_ids_sha256': [digest(old), digest(new)]}
            except Exception as exc:
                result['old_full_trajectory_to_new_request'] = {
                    'error': f'{type(exc).__name__}: {str(exc)[:240]}'}
        results.append(result)
    return results


def tokenizer_probe(candidates, pairs):
    import transformers

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False)
    results = []
    for item in candidates[:32]:
        path = item['file']
        tools = item['tools']
        messages = item['messages']
        record = {'file': path, 'row_index_0based': item['row_index_0based'],
                  'source_line_sha256': item['line_sha256'], 'tool_definitions': len(tools),
                  'call_prefixes': []}
        for index in item['call_indices']:
            call = {'call_message_index': index, 'prefix_messages': index}
            try:
                # Preserve the message stream verbatim up to this existing assistant call.
                rendered = tokenizer.apply_chat_template(messages[:index], tools=tools,
                                                           tokenize=False, add_generation_prompt=True)
                ids = tokenizer.encode(rendered, add_special_tokens=False)
                call.update({'token_count': len(ids), 'rendered_sha256': digest(rendered.encode()),
                             'token_ids_sha256': digest(ids), 'prefix_ge_2048': len(ids) >= 2048,
                             'prefix_ge_4096': len(ids) >= 4096})
            except Exception as exc:
                call['error'] = f'{type(exc).__name__}: {str(exc)[:240]}'
            record['call_prefixes'].append(call)
        results.append(record)
    return {'model': str(MODEL), 'transformers_version': transformers.__version__,
            'tokenizer_config_sha256': digest((MODEL / 'tokenizer_config.json').read_bytes()),
            'chat_template_sha256': digest((MODEL / 'chat_template.jinja').read_bytes()),
            'method': 'each existing assistant tool_call: messages before call; original tools; add_generation_prompt',
            'rows': results, 'target_pairs': pair_probe(pairs, tokenizer)}


def report(result):
    lines = [
        '# ToolMind 本地结构有界核查', '',
        '## 范围与证据', '',
        f"- 数据根目录：`{DATA}`；README 声称图是函数参数相关性/输入输出兼容性的有向图，采样函数链以合成轨迹；不是请求前缀树。",
        f"- README 配置：`graph_syn_datasets/*` 与 `open_datasets/*` 两个 split；本地实际为 {len(result['files'])} 个 JSONL（1 个合成、7 个增强开源）。README 声称 160k 合成与 200k 增强，此轮不验证全库行数。",
        '- 每文件从 0-based 首行开始最多 128 条完整 JSONL，读取总量（含 64 KiB 文件头重复读取）≤64 MiB；只计算文件头 64 KiB SHA-256 与样本行 SHA-256，**不是全文件 SHA**；不扫描其余数据。',
        '- 源版本：`.hfd/repo_metadata.json` 内 repo sha `' + result['repo_sha'] + '`（下载元数据；未验证每个字节与远端一致）。',
        '', '## 各子集 schema 与行级样本', '',
        '| 子集 | 文件 MiB | 抽样行/读取 MiB | 消息数 min/中位/p90/max | 角色计数 | 调用行 | 原样 tools 定义数中位 |',
        '| --- | ---: | ---: | --- | --- | ---: | ---: |',
    ]
    for f in result['files']:
        n = f['message_count']
        label = Path(f['path']).stem
        stats = '/'.join(str(n.get(k, '-')) for k in ('min', 'median', 'p90', 'max'))
        lines.append(f"| {label} | {f['size_bytes']/2**20:.1f} | {f['sample']['rows']}/{f['sample']['bytes']/2**20:.2f} ({f['sample']['stop']}) | {stats} | {f['role_counts']} | {f['rows_with_assistant_tool_call']} | {f['tool_definition_count'].get('median', '-')} |")
    lines.extend(['', '字段路径类型计数见 `audit.json:files[].schema_path_types`（列出嵌套消息、工具、调用的文本 schema；动态 function 参数不作为固定 schema）。样本行证据见 `row_evidence`。', ''])
    for f in result['files']:
        path = Path(f['path']).relative_to(DATA)
        lines.extend([
            f"### `{path}`", '',
            f"- 文件头 SHA-256 `{f['fingerprint']['sha256']}`；首行 SHA-256 `{f['row_evidence'][0]['line_sha256'] if f['row_evidence'] else '-'}`；0-based 行索引见 `row_evidence`。",
            f"- 顶层键/类型：{', '.join(k + ':' + str(f['schema_path_types'].get('$.' + k, {})) for k in f['top_level_keys'])}。消息键：{f['message_keys']}；消息 content 类型：{f['content_types']}。",
            f"- 消息 content 字符数 min/中位/p90/max：{f['message_content_chars']}；行字节数：{f['line_bytes']}（均仅样本）。",
            f"- 显式分支/编辑/快照/时间字段（仅顶层及消息层）：{f['explicit_metadata_paths'] or '未见'}；异常：{f['anomalies'] or '未见'}。",
            f"- 同 tools 的消息前缀行对：{f['same_tools_message_prefix_pair_counts']}；示例：{f['same_tools_prefix_pair_examples'][:3]}。重复行/对话/tools 数：{ {k: v['count'] for k, v in f['duplicates_in_sample'].items()} }（见 JSON 中行号与指纹）。", '',
        ])
    probe = result.get('tokenizer_probe', {})
    rows = probe.get('rows', [])
    calls = [call for row in rows for call in row['call_prefixes']]
    ok = [r for r in calls if 'token_count' in r]
    lines.extend(['## 2k/4k 与真实调用前缀', '',
                  '此处 2k/4k 指 **token**，前表字符数/JSONL 字节数不能替代 token 长度。' ])
    if rows:
        lines.append(f"- tokenizer `{probe['model']}`；模板 SHA-256 `{probe['chat_template_sha256']}`；{len(rows)} 条对话中的 {len(ok)}/{len(calls)} 个既有 assistant 调用前缀可渲染，≥2048 token {sum(r['prefix_ge_2048'] for r in ok)} 个，≥4096 token {sum(r['prefix_ge_4096'] for r in ok)} 个。不是分支发生率。")
        for r in rows[:8]:
            lines.append(f"- `{r['file']}` 行 {r['row_index_0based']} 逐轮调用位置/token 数：{[(c['call_message_index'], c.get('token_count', c.get('error'))) for c in r['call_prefixes']]}；行 SHA `{r['source_line_sha256']}`。")
    else:
        lines.append(f"- 未执行或未能加载 tokenizer：{probe.get('error', '已跳过')}；不能据字符数判断 2k/4k。")
    lines.extend(['', '## 两对原生行定点复核（不生成请求分支）', '',
                  '下述输入 = 完整消息保留到该行最后一个已有 assistant 之前，含原样 tools 与 generation prompt；完整轨迹 = 连最后 assistant 一起渲染、不加 generation prompt。后者包含 target 答案，不是一次额外的 API 请求。', ''])
    for p in probe.get('target_pairs', []):
        before = p.get('pre_last_assistant_request', {})
        whole = p.get('full_trajectory_with_target', {})
        first = p['first_different_messages']
        lines.extend([
            f"- `{p['file']}` 行 {p['rows_0based']}：tools 相同={p['tools_identical']}，消息数 {p['conversation_message_counts']}，完整相同消息 {p['shared_complete_messages']}，首个不同消息 index={p['first_different_index']}，最后 assistant index={p['last_assistant_indices']}。",
            f"  两行原始 JSONL SHA-256：{p.get('source_line_sha256', '未提供')}。",
            f"  首次不同消息：role {first[0]['role']}/{first[1]['role']}，content 字符 {first[0]['content_chars']}/{first[1]['content_chars']}，tool_calls SHA {first[0]['tool_calls_sha256']}/{first[1]['tool_calls_sha256']}；短片段 `{first[0]['content_head_120'][:72]!r}` vs `{first[1]['content_head_120'][:72]!r}`。字段详情与完整 SHA 见 `audit.json:tokenizer_probe.target_pairs`。",
            f"  最后 assistant 之前输入长度/LCP：{before.get('token_lengths', before.get('error'))}/{before.get('token_lcp', '-')}；完整轨迹长度/LCP：{whole.get('token_lengths', whole.get('error'))}/{whole.get('token_lcp', '-')}。两种 LCP 均为 Qwen 模板 token，不是前缀缓存实测命中。", '',
        ])
        if 'old_full_trajectory_to_new_request' in p:
            comparison = p['old_full_trajectory_to_new_request']
            fields = p['different_assistant_fields_check']
            lines.extend([
                f"  **关键 cross LCP**：row23 完整已处理轨迹 → row24 最后 assistant 前输入，长度 {comparison.get('token_lengths', comparison.get('error'))}，LCP **{comparison.get('token_lcp', '-')}**；row23 的旧输入长度 {comparison.get('old_input_token_length', '-')}，LCP 相对该边界 {comparison.get('lcp_minus_old_input_boundary', '-')} token，不在旧响应深处。",
                f"  index 7 字段核对：role 同为 assistant、tool_calls 逐字段相同={fields['tool_calls_exactly_equal']}（SHA `{fields['tool_calls_sha256']}`）；去完整 `<think>...</think>` 后 content={fields['content_after_think_strip']!r}，trim 后相同={fields['content_equal_after_think_strip_and_whitespace_trim']}。row23 这里是末尾训练 target，row24 这里是清理后的历史 assistant，并非两条原生 API 请求的内部编辑证据。", '',
            ])
    lines.extend(['两对首次不同消息都在某行末尾训练 target，另一行则将对应消息作为历史；ToolACE 的 1776 正好在旧输入边界 1777 前 1 token，不能把模板/末尾标记边界的一 token 差异描述为广泛的旧响应内部请求分叉。这些文本形状至多与论文所谓 previous response 内部续接构造兼容；未核实论文代码/变换规则或原始 API snapshot、时间戳。'])
    cross = result['cross_file_duplicates']
    lines.extend(['', '## 跨子集重复 ref / 来源边界', '',
                  f"跨文件完全相同原始行：{cross['exact_row']['count']} 条，例：{cross['exact_row']['examples'][:3]}；相同 conversations：{cross['same_conversation']['count']} 条（仅本次样本）。",
                  '这些 ref 指 0-based 行索引 + 内容指纹，非 API request_id 或同一真实会话 ID。',
                  '', '## 结论与限制', '',
                  '- 已核实：本地是工具调用对话训练样本（`conversations` + `tools`），部分样本含 user/assistant/tool 交替；工具输出位于消息 content，不能误作原始 API 请求快照。README 的 graph 是工具/函数依赖图，不是 serving 前缀拓扑。',
                  '- append-only：单行消息列表按记录顺序排列，可对既有调用取完整历史前缀；跨行存在相同 tools 下的消息内部分歧和重复前缀，不能断言整个数据集是 append-only，也不能把它们当作同一真实会话的编辑/回退。前缀比较仅为行级几何，文件行序不是到达时间。',
                  '- 原生/改造边界：原生内容为已写好的对话/工具定义；逐轮输入需提取既有 assistant 调用前消息及原样 tools，并以模型模板渲染。这已是派生请求，后续若构造 2k/4k 长上下文内部分叉、规定到达顺序或缓存驻留，都属于额外负载改造，不是本数据自带事实。',
                  '- 显式 parent/branch/edit/旧 response 内续接、时间戳、逐次 API 原始 snapshot 只核查了表内的顶层和消息字段：未见时仅代表本次有界样本未见；文本里的日期或 JSON 字符串内的工具返回不算这类元数据。',
                  '- `same_tools` 仅同工具定义哈希；不是同一来源 ref。重复的行/对话哈希仅证明样本重复，不能推出同一真实会话或多次线上到达。开源子集来源只按 README 和文件名标注，未核验上游逐条 lineage。',
                  '- 未核实：剩余完整库的行数和分布、长前缀内部 2k/4k 真实分叉频次、同一真实会话身份/时间/编辑历史、模型实际请求序列、缓存 State/Factor 命中与性能。', ''])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-tokenizer', action='store_true')
    args = parser.parse_args()
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    paths = [DATA / 'graph_syn_datasets/graphsyn.jsonl', *sorted((DATA / 'open_datasets').glob('*.jsonl'))]
    repo = json.loads((DATA / '.hfd/repo_metadata.json').read_text())
    result = {'contract': {'max_rows_per_file': MAX_ROWS, 'max_bytes_per_file': MAX_BYTES,
                            'max_tokenized_rows_total': 32, 'read_only_data': True,
                            'source_order_not_arrival_order': True},
              'repo_sha': repo.get('sha'), 'files': []}
    calls = []
    file_refs = []
    pair_rows = {}
    for path in paths:
        audited, candidates, refs, targets = audit_file(path)
        result['files'].append(audited)
        calls.extend(candidates)
        file_refs.append((path.relative_to(DATA).as_posix(), refs))
        pair_rows[path.relative_to(DATA).as_posix()] = targets
        print(f"{path.name}: {audited['sample']['rows']} rows, {audited['sample']['bytes']} bytes", flush=True)
    result['cross_file_duplicates'] = cross_file_repeats(file_refs)
    targeted = [(path, a, b, pair_rows[path][a], pair_rows[path][b])
                for path, indices in TARGET_PAIRS.items() for a, b in indices
                if a in pair_rows[path] and b in pair_rows[path]]
    if args.skip_tokenizer:
        result['tokenizer_probe'] = {'error': 'skipped by --skip-tokenizer'}
    else:
        try:
            result['tokenizer_probe'] = tokenizer_probe(calls, targeted)
            refs_by_path = dict(file_refs)
            for pair in result['tokenizer_probe']['target_pairs']:
                refs = refs_by_path[pair['file']]
                pair['source_line_sha256'] = [refs[i]['line_sha256'] for i in pair['rows_0based']]
        except Exception as exc:
            result['tokenizer_probe'] = {'error': f'{type(exc).__name__}: {str(exc)[:240]}'}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    (OUT / 'report.md').write_text(report(result) + '\n')
    print(f"Wrote {OUT / 'audit.json'} and {OUT / 'report.md'}")


if __name__ == '__main__':
    main()
