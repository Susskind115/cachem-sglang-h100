"""Diagnostic observers on the existing shared-budget launch contract."""

import os

import launch_lazy_candidate_pressure as entry
import shared_diagnostic_observer


directory = os.environ["DEFERIX_SHARED_DIAGNOSTIC_DIR"]
observer = shared_diagnostic_observer.install(
    entry.base, directory, "shared272" if entry.full else "spc")
if entry.full:
    from shared_factor_diagnostic import install

    install(entry.base, observer)


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(entry.serving_argv))
    finally:
        observer.flush()
        if entry.full:
            entry.base.configured.reuse.save()
        entry.base.budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
