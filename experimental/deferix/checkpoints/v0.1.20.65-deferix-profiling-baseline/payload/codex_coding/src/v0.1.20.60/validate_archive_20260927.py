"""Check recovery paths, archive identity and evidence without running models."""

import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
NAME = "v0.1.20.60-deferix_online_planner_factor_execution_and_cpu_bottleneck"


def main():
    history = ROOT / "history-chat.txt"
    archive = ROOT / "code_building/history_chat/v0.1-init-project" / (NAME + ".txt")
    process = ROOT / "code_building/process_docs/v0.1-init-project" / (NAME + ".md")
    assert history.read_bytes() == archive.read_bytes()
    content = history.read_text()
    process_content = process.read_text()
    assert all(f"## 附录{letter}：" in process_content for letter in "ABCDEFGHIJKLM")
    assert "二次增强附录C/D/F/G/L" in content
    assert content.startswith("【\n上一轮信息：")
    assert "这一轮：\n请你先回顾一下上一轮我们做了什么" in content
    assert content.rstrip().endswith("】")
    checked = set()
    for line in content.splitlines():
        line = line.removeprefix("- ")
        if not line.startswith("/home/"):
            continue
        path = re.split(r"\s|（", line, maxsplit=1)[0]
        assert Path(path).exists(), path
        checked.add(path)
    docs = [process, history, archive] + [ROOT / path for path in (
        "code_building/progress_diff_summary.md", "code_building/key_files_index.md",
        "code_building/key_conclusion.md", "docx/context_index/00_document_registry.md",
        "docx/context_index/01_stage_summary.md", "docx/context_index/02_active_threads.md",
        "docx/context_index/03_current_required_process_docs.md",
    )]
    for doc in docs[3:]:
        text = doc.read_text()
        assert "v0.1.20.60" in "\n".join(text.splitlines()[:8]), doc
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT / "main_lib/sglang", text=True).strip()
    status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT / "main_lib/sglang", text=True)
    assert head == "02c3fe04d7213dea983f442a6d05796cdef2f70b" and not status
    evidence = ROOT / "codex_coding/results/v0.1.20.60"
    serving = json.loads((evidence / "ab_skeleton_budget_serving/summary.json").read_text())
    trace = json.loads((evidence / "ab_budget_breakdown_20260927/summary.json").read_text())
    clock = json.loads((evidence / "ab_budget_breakdown_20260927_clock/summary.json").read_text())
    assert serving["status"] == trace["status"] == clock["status"] == "completed"
    assert serving["budgets"]["10"]["lanes"]["ab10"]["factor_route_requests"] == 1000
    assert clock["lanes"]["ab16"]["gdn_count"] == 30
    trace_log = (evidence / "ab_budget_breakdown_20260927/budget16/server/server.log").read_text()
    for lane, raw, bucket, cached in (("state16",65,128,896),("ab16",17,32,944)):
        expected = f"AB_TRACE_META rid=qc_trace_{lane}_16 raw={raw} batch=1 graph=True bucket={bucket}"
        assert expected in trace_log and expected in process_content
        expected = f"DENSE_MATCH rid=qc_trace_{lane}_16 full=944 recurrent={cached}"
        assert expected in trace_log and expected in process_content
        phase = 0 if lane == "state16" else 1
        rows = json.loads((evidence / f"ab_budget_breakdown_20260927_clock/budget16/phase{phase}_samples.json").read_text())
        row = next(r for r in rows if r["original_index"]==16 and r["mode"]=="clock")
        assert (row["prompt_tokens"],row["endpoint"],row["suffix_tokens"],row["cached_tokens"]) == (961,944,17,cached)
    report = dict(status="passed", history_identical_to_archive=True, checked_absolute_paths=len(checked),
                  detailed_appendices_checked=13, representative_request_rechecked=True,
                  engine_head=head, engine_worktree_clean=True, model_experiments_run=False,
                  files=[dict(path=str(doc.relative_to(ROOT)), lines=len(doc.read_text().splitlines()),
                              sha256=hashlib.sha256(doc.read_bytes()).hexdigest()) for doc in docs])
    (evidence / "archive_20260927_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
