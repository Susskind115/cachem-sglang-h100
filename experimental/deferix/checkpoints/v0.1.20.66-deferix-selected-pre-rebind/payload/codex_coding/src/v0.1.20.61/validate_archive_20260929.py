"""Validate the .61 handoff and mechanically snapshot uncommitted engine work.

No model execution, source mutation, git staging, commits or archival reflow.
"""

import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "main_lib/sglang"
BASE = ROOT / "codex_coding/results/v0.1.20.61"
OUT = BASE / "archive_20260929"
NAME = "v0.1.20.61-deferix_full_factor_async_ab_graphs_and_online_breakdown"
PROCESS = ROOT / "code_building/process_docs/v0.1-init-project" / (NAME + ".md")
ARTICLE = ROOT / "docx/articles/2026-09-29_deferix_full_factor_async_ab_baselines_and_costs.md"
HISTORY = ROOT / "history-chat.txt"
COPY = ROOT / "code_building/history_chat/v0.1-init-project" / (NAME + ".txt")


def read(path):
    return json.loads(path.read_text())


def command(argv, cwd=ROOT):
    return subprocess.check_output(argv, cwd=cwd, text=True)


def digest(path):
    return dict(path=str(path), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def snapshot(path, content):
    raw = content.encode() if isinstance(content, str) else content
    if path.exists():
        assert path.read_bytes() == raw, f"Existing archive differs: {path}"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return digest(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs = [PROCESS, ARTICLE, HISTORY, COPY,
            ROOT / "code_building/progress_diff_summary.md",
            ROOT / "code_building/key_files_index.md", ROOT / "code_building/key_conclusion.md",
            *sorted((ROOT / "docx/context_index").glob("0[0-3]_*.md"))]
    assert len(docs) == 11
    assert HISTORY.read_bytes() == COPY.read_bytes()
    assert HISTORY.read_text().startswith("【\n上一轮信息：")
    assert "这一轮：\n请你先回顾一下上一轮我们做了什么" in HISTORY.read_text()
    assert HISTORY.read_text().rstrip().endswith("】")
    experiments = re.findall(r"^## \d+\. 实验(E61-\d+)", PROCESS.read_text(), re.M)
    assert experiments == [f"E61-{i:02}" for i in range(1, 17)], experiments
    appendices = re.findall(r"^## 附录 ([A-N])：", PROCESS.read_text(), re.M)
    assert appendices == list("ABCDEFGHIJKLMN"), appendices
    initial_report = read(OUT / "validation_initial.json")
    assert initial_report["status"] == "passed"

    head = command(["git", "rev-parse", "HEAD"], ENGINE).strip()
    assert head == "6a97218c81db9c65fa1d00fbc3d83621115784ec"
    engine_status = command(["git", "status", "--short"], ENGINE)
    patch = command(["git", "diff", "--binary"], ENGINE)
    snapshots = [snapshot(OUT / "engine_worktree.patch", patch)]
    for name in ("convreplay_ab_planner.py", "convreplay_async_planner.py"):
        original = ENGINE / "python/sglang/srt/mem_cache" / name
        snapshots.append(snapshot(OUT / "engine_untracked" / name, original.read_bytes()))

    absolute_paths, markdown_links = set(), set()
    for doc in (HISTORY, PROCESS, ARTICLE):
        body = doc.read_text()
        for token in re.findall(r"/home/wuhang/wuhang/cachem_wh[^\s`<>|)（，。；\]]*", body):
            absolute_paths.add(token.rstrip(".,:;"))
        for target in re.findall(r"\[[^\]\n]+\]\(([^)\n]+)\)", body):
            if "://" not in target:
                markdown_links.add(str((doc.parent / target.split("#", 1)[0]).resolve()))
    pending_report = str(OUT / "validation.json")
    missing = [p for p in sorted(absolute_paths | markdown_links)
               if p != pending_report and not Path(p).exists()]
    assert not missing, missing

    tail = read(BASE / "current_best_rates/tail_analysis.json")
    rates = {r: {m: values[m]["mean"]["ttft_ms"] for m in ("state_only", "current")}
             for r, values in tail["rates"].items()}
    assert abs(rates["32"]["state_only"] - 63.153537) < 1e-5
    assert abs(rates["32"]["current"] - 51.269855) < 1e-5
    methods = read(BASE / "state_method_breakdown/comparison.json")
    expected = {"naive_state_only": 60.064485, "optimized_state_only": 63.165453,
                "full_factor": 49.775487}
    for method, mean in expected.items():
        assert abs(methods["methods"][method]["ttft_ms"]["mean"] - mean) < 1e-5
    assert all(c["allocator"] == "greedy" and not c["asynchronous"]
               for c in methods["historical_configs"])
    reuse = read(BASE / "factor_batch_reuse/comparison.json")
    assert all(p["mean_ttft_saving_ms"] < 0 for p in reuse["pairs"])
    assert [r["full_factor"]["replay_tokens"] for r in reuse["runs"]] == [28358, 29155, 31046, 28323]
    cold = read(BASE / "cold_factor_diagnosis/diagnosis.json")["clock"]
    request7 = next(r for r in cold["request_paths"] if r["rid"] == "life_state_7")
    assert abs(request7["ttft_ms"] - 236.1792589072138) < 1e-7
    route7 = cold["families"]["7"]["first_ready_route_lifecycle"]
    assert route7["route"][1] == 896
    assert abs(route7["ready_ms"] - route7["desired_ms"] - 149.516929) < 1e-6
    batch7 = next(b for b in cold["batches"] if "life_state_7" in b["rids"])
    duplicates = [r for r in batch7["restores"] if r["rid"] in ("life_state_7", "life_state_8")]
    assert len(duplicates) == 2
    assert {(r["record"], r["generation"], r["endpoint"], r["source"]) for r in duplicates} == {
        ("fullfactor-life_state_1", 2, 931, 0)}
    valuation = read(BASE / "factor_state_valuation/comparison.json")
    assert valuation["status"] == "completed" and len(valuation["cases"]) == 18
    assert all(c["production_ab_recompute_menu"] and c["local_enumeration"] and
               c["global_enumeration"] for c in valuation["checks"])

    statuses = []
    for tag in ("current_best_rates", "cold_factor_diagnosis", "factor_batch_reuse", "state_method_breakdown"):
        for path in sorted((BASE / tag).rglob("status.json")):
            state = read(path)
            assert state["status"] == "completed", (str(path), state)
            statuses.append(str(path))
    assert len(statuses) == 26, len(statuses)

    evidence = [BASE / name for name in (
        "gdn_graph_tp4_full800/summary.json", "p0_p3_summary.json", "p0_p3_profile/summary.json",
        "online_lifecycle/summary.json", "ab_async_online/comparison.json",
        "full_factor_direct_eval/comparison.json", "full_factor_gpu_options/comparison.json",
        "current_best_rates/summary.json", "current_best_rates/tail_analysis.json",
        "factor_state_valuation/comparison.json", "factor_state_valuation/gpu_validation.json",
        "cold_factor_diagnosis/diagnosis.json", "cold_factor_diagnosis/cuda_first_use.json",
        "factor_batch_reuse/comparison.json", "state_method_breakdown/comparison.json")]
    for p in evidence:
        read(p)
    tracked_docs = [str(p.relative_to(ROOT)) for p in docs if p not in (PROCESS, ARTICLE, COPY)]
    diff_check = subprocess.run(["git", "diff", "--check", "--", *tracked_docs], cwd=ROOT,
                                text=True, capture_output=True)
    assert diff_check.returncode == 0, diff_check.stdout + diff_check.stderr
    for doc in (PROCESS, ARTICLE, HISTORY, COPY):
        assert not any(line.rstrip() != line for line in doc.read_text().splitlines()), doc
    gpu_state = command(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv"])
    report = dict(status="passed", date="2026-09-29", development="v0.1.20.61",
        engine_head=head, engine_status=engine_status,
        engine_diff_sha256=hashlib.sha256(patch.encode()).hexdigest(), engine_snapshots=snapshots,
        documents=[digest(p) | {"lines": len(p.read_text().splitlines())} for p in docs],
        evidence=[digest(p) for p in evidence], absolute_paths_checked=len(absolute_paths),
        markdown_links_checked=len(markdown_links), history_copy_identical=True,
        experiment_sections=experiments, completed_run_receipts=len(statuses),
        enrichment_appendices=appendices, initial_validation=digest(OUT / "validation_initial.json"),
        original_request_evidence_checked=True, validator_source=digest(Path(__file__)),
        rates_mean_ttft_ms=rates, latest_methods_mean_ttft_ms=expected,
        nvidia_smi=gpu_state, tracked_document_diff_check="passed",
        limits=["Archival read/validation only; no serving, GPU kernels, tests or benchmarks rerun.",
                "Engine patch and untracked source files preserve current dirty work; this is not a git commit.",
                "GPU state is a read-only point-in-time observation; future occupancy may differ."])
    (OUT / "validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "development", "absolute_paths_checked",
                     "markdown_links_checked", "history_copy_identical", "completed_run_receipts")}, indent=2))
    print(gpu_state)


if __name__ == "__main__":
    main()
