"""CPU contract checks for the bounded two-arm execution comparison."""

from copy import deepcopy

import pytest

import run_spc_execution_replay as replay


def test_modes_only_change_execution_selector():
    a, b = replay.template("legacy"), replay.template("current")
    assert a["argv"][-2:] == ["--spc-execution-mode", "legacy"]
    assert b["argv"][-2:] == ["--spc-execution-mode", "current"]
    a["argv"][-1] = b["argv"][-1] = "mode"
    assert a == b
    assert "--prefill-graph-cap" not in a["argv"]
    for flag, expected in (("--chunked-prefill-size", "8192"), ("--max-prefill-tokens", "8192"),
                           ("--convreplay-online-refresh-warmup-requests", "1"),
                           ("--convreplay-online-global-allocator", "greedy"),
                           ("--convreplay-online-cache-budget", "272")):
        assert replay.stage.value(a["argv"], flag) == expected


def test_template_does_not_mutate_reference(monkeypatch):
    reference = replay.read(replay.REFERENCE / "contract.json")
    before = deepcopy(reference)
    monkeypatch.setattr(replay, "read", lambda path: reference)
    replay.template("legacy")
    replay.template("current")
    assert reference == before


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        replay.template("other")


def test_exact_six_trial_order():
    assert replay.ORDER == (("legacy", 1), ("current", 1), ("current", 2),
                            ("legacy", 2), ("legacy", 3), ("current", 3))
