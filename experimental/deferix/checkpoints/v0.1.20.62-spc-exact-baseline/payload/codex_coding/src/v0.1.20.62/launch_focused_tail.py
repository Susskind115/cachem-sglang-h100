"""Optional timing observers around the unchanged AR32 serving bootstrap."""

import os
import sys

from launch_reclaim_strategy_confirmation import bootstrap


if __name__ in ("__main__", "__mp_main__"):
    base, serving_argv = bootstrap(sys.argv[1:])
    import focused_tail_observer

    focused_tail_observer.install(base)
    if __name__ == "__main__":
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree

        load_plugins()
        try:
            run_server(prepare_server_args(serving_argv))
        finally:
            base.configured.reuse.save()
            base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
