"""Check actual full-Factor server arguments without bypassing overlap guards."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
from sglang.srt.server_args import prepare_server_args


def main():
    receipt = ROOT / "codex_coding/results/v0.1.20.62/execution_warmup_plain/primed_r1/state_plain/server/launch.json"
    launch = json.loads(receipt.read_text())
    argv = launch["argv"]
    argv = argv[argv.index("--model-path"):]
    assert "--disable-overlap-schedule" in argv
    report = dict(source=str(receipt), cases={}, model_launched=False, engine_guard_modified=False)
    cases = {
        "current_non_overlap": set(),
        "requested_overlap": {"--disable-overlap-schedule"},
        "without_prefill_graphs_for_guard_audit": {"--disable-overlap-schedule", "--enable-prefill-gdn-graph",
                                                  "--enable-prefill-mha-graph", "--enable-prefill-state-capture-graph"},
    }
    for mode, removed in cases.items():
        candidate = [a for a in argv if a not in removed]
        try:
            parsed = prepare_server_args(candidate)
            report["cases"][mode] = dict(accepted=True, disable_overlap_schedule=parsed.disable_overlap_schedule)
        except (ValueError, AssertionError) as exc:
            report["cases"][mode] = dict(accepted=False, error_type=type(exc).__name__, error=str(exc))
    out = ROOT / "codex_coding/results/v0.1.20.62/overlap_contract"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    assert report["cases"]["current_non_overlap"]["accepted"], report
    assert not report["cases"]["requested_overlap"]["accepted"], report
    assert "prefill GDN graph requires" in report["cases"]["requested_overlap"]["error"], report
    assert "non-overlap breakable prefill" in report["cases"]["without_prefill_graphs_for_guard_audit"]["error"], report
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
