"""Import each real spawn launch chain without loading a model or using GPUs."""

import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HISTORY = ROOT / "codex_coding/results/v0.1.20.62/reclaim_strategy_confirmation_r1/configuration.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("baseline", "diagnostics_off", "common_off"))
    args = parser.parse_args()
    if args.worker:
        config = json.loads(HISTORY.read_text())
        template = config["launch_templates"]["full_factor_whole_round1"]
        os.environ.update(template["environment"])
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["LIFECYCLE_OUTPUT"] = "/tmp/whole_common_import_only"
        argv = list(template["argv"])
        launcher = HERE / "launch_whole_common_path.py"
        argv[1] = str(launcher)
        index = argv.index("--reclaim-policy")
        argv[index:index + 2] = ["--whole-common-mode", args.worker, "--whole-common-profile"]
        sys.argv = argv[1:]
        loaded = runpy.run_path(str(launcher), run_name="__mp_main__")
        import launch_cold_tail_factor as existing
        import torch
        cls = existing.cache_class
        assert cls._whole_common_contract == (args.worker, True)
        assert not torch.cuda.is_initialized()
        assert "--whole-common-mode" not in loaded["serving_argv"]
        assert "--whole-common-profile" not in loaded["serving_argv"]
        assert bool(getattr(cls, "_whole_common_fastpath_installed", False)) == (args.worker == "common_off")
        print(json.dumps(dict(mode=args.worker, status="passed", gpu_initialized=False,
                              engine_module=__import__("sglang").__file__)))
        return
    for mode in ("baseline", "diagnostics_off", "common_off"):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", mode],
                       env=env, check=True)


if __name__ == "__main__":
    main()
