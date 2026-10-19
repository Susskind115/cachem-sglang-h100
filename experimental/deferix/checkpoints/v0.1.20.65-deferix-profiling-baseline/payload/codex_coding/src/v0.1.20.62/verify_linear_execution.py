"""Focused regression plus recorded provenance for sync/async linear execution."""

import verify_linear_state_prior as verification

verification.TESTS += ("test_linear_planner_execution.py",)
verification.SOURCES += ("linear_planner_job.py", "linear_planner_execution.py",
                         "verify_linear_execution.py", "run_linear_execution_online.py")

if __name__ == "__main__":
    verification.main()
