"""CPU-only stage-one contract checks; no models or serving processes."""

from copy import deepcopy

import pytest

import run_stage1_fair_baseline as stage


@pytest.fixture
def templates():
    full = stage.read(stage.HISTORY / "configuration.json")["template"]
    return deepcopy(full), stage.spc_template()


def set_value(template, flag, value):
    argv = template["argv"]
    argv[argv.index(flag) + 1] = value


def test_spc_transform_preserves_policy_and_original(monkeypatch):
    old = stage.read(stage.SPC_TEMPLATE)
    original = deepcopy(old)
    monkeypatch.setattr(stage, "read", lambda path: old)
    transformed = stage.spc_template()

    assert old == original
    assert transformed["argv"][0] == original["argv"][0]
    assert transformed["argv"][1] == str(stage.HERE / "launch_stage1_spc.py")
    expected = list(original["argv"])
    expected[1] = transformed["argv"][1]
    for flag, setting in (("--port", "31900"), ("--chunked-prefill-size", "8192"),
                          ("--max-prefill-tokens", "8192")):
        expected[expected.index(flag) + 1] = setting
    start = expected.index("--cuda-graph-bs-prefill")
    end = expected.index("--prefill-cuda-graph-allow-smallest-bucket-padding")
    assert expected[start + 1:end] == [str(2 ** i) for i in range(4, 13)]
    expected = expected[:start] + expected[end:] + ["--prefill-graph-cap", "8192"]
    assert transformed["argv"] == expected
    assert transformed["environment"] == dict(
        original["environment"], LIFECYCLE_REQUESTS="132", PYTHONDONTWRITEBYTECODE="1")
    assert "--convreplay-online-state-only" in transformed["argv"]
    assert "--factor-management-candidate" not in transformed["argv"]


@pytest.mark.parametrize("flag,setting", [
    ("--convreplay-online-refresh-warmup-requests", "8"),
    ("--convreplay-online-refresh-interval", "1"),
    ("--convreplay-online-global-allocator", "dp"),
    ("--convreplay-materialized-state-capacity", "528"),
    ("--convreplay-online-cache-budget", "16"),
])
def test_spc_rejects_policy_drift(monkeypatch, flag, setting):
    old = stage.read(stage.SPC_TEMPLATE)
    set_value(old, flag, setting)
    monkeypatch.setattr(stage, "read", lambda path: old)
    with pytest.raises(AssertionError):
        stage.spc_template()


@pytest.mark.parametrize("extra", [
    ["--convreplay-online-async-planner"],
    ["--convreplay-online-ab-cost-path", "unexpected.json"],
    ["--convreplay-full-factor-token-capacity", "32768"],
])
def test_spc_rejects_full_factor_flags(monkeypatch, extra):
    old = stage.read(stage.SPC_TEMPLATE)
    old["argv"].extend(extra)
    monkeypatch.setattr(stage, "read", lambda path: old)
    with pytest.raises(AssertionError):
        stage.spc_template()


def test_recorded_common_configuration_matches(templates):
    full, spc = templates
    before = deepcopy(templates)
    stage.verify_common_templates(full, spc)
    assert templates == before
    assert stage.value(full["argv"], "--convreplay-online-refresh-warmup-requests") == "8"
    assert stage.value(spc["argv"], "--convreplay-online-refresh-warmup-requests") == "1"
    assert "--convreplay-online-async-planner" in full["argv"]
    assert "--convreplay-online-async-planner" not in spc["argv"]


@pytest.mark.parametrize("flag", [
    "--model-path", "--tp-size", "--max-running-requests", "--max-mamba-cache-size",
    "--max-total-tokens", "--chunked-prefill-size", "--mem-fraction-static",
    "--linear-attn-decode-backend", "--linear-attn-prefill-backend", "--random-seed",
    "--cuda-graph-backend-prefill", "--max-prefill-tokens", "--prefill-max-requests",
    "--convreplay-multi-state-capture-kmax", "--stream-interval",
])
def test_common_rejects_execution_value_drift(templates, flag):
    full, spc = templates
    set_value(spc, flag, "unexpected")
    with pytest.raises(AssertionError, match=flag):
        stage.verify_common_templates(full, spc)


@pytest.mark.parametrize("flag", [
    "--disable-overlap-schedule", "--disable-decode-cuda-graph", "--enable-fp32-lm-head",
    "--enable-prefill-moe-padding-mask", "--enable-prefill-gdn-graph",
    "--enable-prefill-state-capture-graph", "--enable-prefill-mha-graph",
    "--enable-convreplay-transfer-graph", "--skip-server-warmup",
])
@pytest.mark.parametrize("arm", [0, 1])
def test_common_requires_execution_toggles(templates, flag, arm):
    templates[arm]["argv"].remove(flag)
    with pytest.raises(AssertionError, match=flag):
        stage.verify_common_templates(*templates)


@pytest.mark.parametrize("key", [
    "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MEMORY_LOCAL_CAP", "TRITON_CACHE_DIR",
])
def test_common_rejects_resource_drift(templates, key):
    full, spc = templates
    spc["environment"][key] = "unexpected"
    with pytest.raises(AssertionError, match=key):
        stage.verify_common_templates(full, spc)


def test_arrivals_reject_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(stage, "BASE", tmp_path)
    recorded = tmp_path / "historical.json"
    live = tmp_path / "batch_bucket_probe_r3/arrival_contract.json"
    live.parent.mkdir()
    for path in (recorded, live):
        stage.save(path, dict(offsets=[0.1, 0.2]))
    contract = dict(arrivals=str(recorded), arrival_sources={str(p): stage.sha(p) for p in (recorded, live)})
    assert stage.check_arrivals(contract)["offsets"] == [0.1, 0.2]
    stage.save(live, dict(offsets=[0.1, 0.3]))
    with pytest.raises(AssertionError, match="Arrival source drift"):
        stage.check_arrivals(contract)


def test_owned_descendant_stops_after_abrupt_runner_exit(tmp_path):
    import psutil
    import sys

    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text("import time\ntime.sleep(60)\n")
    parent = tmp_path / "parent.py"
    pidfile = tmp_path / "child.pid"
    parent.write_text(
        "import os, subprocess, sys, time\nfrom pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, sys.argv[1]], start_new_session=True)\n"
        "Path(sys.argv[2]).write_text(str(child.pid))\ntime.sleep(2)\nos._exit(7)\n")
    with (tmp_path / "child.log").open("w") as log:
        assert stage.run_owned_child([sys.executable, str(parent), str(sleeper), str(pidfile)], log) == 7
    pid = int(pidfile.read_text())
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
