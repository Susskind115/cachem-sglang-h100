"""The adopted default is tail8; explicit comparison policies remain available."""

import unittest
from launch_reclaim_strategy_confirmation import parse_experiment, install, POLICIES
from test_tail_headroom_serving import fake_cache


class Tail8DefaultTests(unittest.TestCase):
    def test_omitted_policy_selects_tail8_and_preserves_server_arguments(self):
        policy, remaining = parse_experiment(["--port", "31400"])
        self.assertEqual(policy, "tail8")
        self.assertEqual(remaining, ["--port", "31400"])
        cache_type = fake_cache()
        install(cache_type, policy)
        self.assertEqual(cache_type().kwargs, dict(reclaim_selection="sequential",
            tail_reclaim=True, tail_reclaim_headroom_pages=8))

    def test_explicit_controls_override_the_default(self):
        for policy, (enabled, headroom) in POLICIES.items():
            with self.subTest(policy=policy):
                parsed, remaining = parse_experiment(["--reclaim-policy", policy])
                self.assertEqual(parsed, policy)
                self.assertEqual(remaining, [])
                cache_type = fake_cache()
                install(cache_type, parsed)
                self.assertEqual(cache_type().kwargs, dict(reclaim_selection="sequential",
                    tail_reclaim=enabled, tail_reclaim_headroom_pages=headroom))


if __name__ == "__main__":
    unittest.main()
