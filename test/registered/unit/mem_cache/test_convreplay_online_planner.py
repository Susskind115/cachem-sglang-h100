"""Unit tests for the strict-online ConvReplay planner."""

from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner


def tokens(length: int, seed: int = 100):
    return [seed + index for index in range(length)]


def observe_stable_family(planner):
    seed = tokens(512)
    long_consumer = tokens(640)
    fork_consumer = tokens(640)
    fork_consumer[576] = 999999
    planner.observe(seed)
    planner.observe(long_consumer)
    for _ in range(4):
        envelope = planner.observe(fork_consumer)
    return next(iter(planner.families.values())), envelope


def test_stable_family_creates_factor():
    planner = ConvReplayOnlinePlanner()
    _family, envelope = observe_stable_family(planner)
    assert envelope.plans[0].factors
    assert [(view.endpoint, view.suffix_tokens) for view in envelope.plans[0].endpoint_views] == [
        (576, 64),
        (512, 128),
    ]


def test_state_only_mode_suppresses_factors():
    planner = ConvReplayOnlinePlanner(enable_factors=False)
    family, envelope = observe_stable_family(planner)
    assert family.observed_endpoint == 576
    assert not envelope.plans[0].factors
    assert envelope.plans[0].selected_lattice_states
