"""Sampling contract shared by the fixed-batch probe and its driver."""

MODES = ("eager", "graph8", "graph6_8")
ORDERS = (MODES, ("graph8", "graph6_8", "eager"), ("graph6_8", "eager", "graph8"))
WARMUPS = 2
REPEATS = 1


def validate_samples(report):
    # Read each report's contract so historical fifteen-sample runs stay valid.
    expected = {(mode, round_id, repeat)
                for mode in MODES for round_id in range(report["rounds"])
                for repeat in range(report["repeats_per_mode_per_round"])}
    actual = [(row["mode"], row["round"], row["repeat"]) for row in report["rows"]]
    assert len(actual) == len(expected) and set(actual) == expected, "Sample contract mismatch"
