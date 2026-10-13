"""Check effective bucket configuration without importing or launching a server."""

import unittest
from launch_reclaim_strategy_confirmation import parse_experiment


class LaunchTests(unittest.TestCase):
    def test_default_extends_existing_list_and_preserves_other_arguments(self):
        policy, args = parse_experiment(["--enable-prefill-gdn-graph", "--cuda-graph-bs-prefill",
                                        "16", "4096", "--port", "31500"])
        self.assertEqual(policy, "tail8")
        self.assertEqual(args, ["--enable-prefill-gdn-graph", "--port", "31500",
                                "--cuda-graph-bs-prefill", "16", "4096", "8192"])
        self.assertEqual(parse_experiment(args), (policy, args))

    def test_explicit_control_does_not_extend_above_4096(self):
        policy, args = parse_experiment(["--prefill-graph-cap", "4096", "--enable-prefill-gdn-graph",
                                        "--cuda-graph-bs-prefill", "16", "4096"])
        self.assertEqual(args[-2:], ["16", "4096"])
        self.assertNotIn("--prefill-graph-cap", args)
        self.assertEqual(policy, "tail8")

    def test_non_gdn_arguments_and_explicit_conflict(self):
        self.assertEqual(parse_experiment(["--port", "31500"]), ("tail8", ["--port", "31500"]))
        with self.assertRaises(ValueError):
            parse_experiment(["--enable-prefill-gdn-graph", "--prefill-graph-cap", "4096",
                              "--cuda-graph-bs-prefill", "8192"])


if __name__ == "__main__":
    unittest.main()
