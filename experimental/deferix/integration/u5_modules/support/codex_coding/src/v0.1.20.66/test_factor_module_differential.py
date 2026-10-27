"""U5: compare unchanged CPU workers against frozen E2 U4 and current core."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
FROZEN = ROOT / ("codex_coding/results/v0.1.20.66/"
                 "e2_lifecycle_20261027_gpu0_3_r1/candidate/workspace")
WORKERS = (
    ("publication", "test_publication_runtime_differential.py", "--publication-side", "new"),
    ("lease", "test_lease_factor_differential.py", "--lease-side", "new"),
    ("prepare", "test_prepare_factor_differential.py", "--factor-path", "current"),
)
LIMIT = "prepare pressure fixture: no-online-observer; candidate/valuation need separate tests"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(root):
    return [root / "main_lib/sglang/python", root / "scripts/internal",
            *(root / "codex_coding/src" / version for version in
              ("v0.1.20.66", "v0.1.20.65", "v0.1.20.62", "v0.1.20.61"))]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def child(root, index, evidence):
    # Remove the driver workspace before exposing only this side's helpers/core.
    sys.path[:] = [str(p) for p in paths(root)] + [p for p in sys.path if p and
                    not Path(p).resolve().is_relative_to(ROOT)]
    sys.dont_write_bytecode = True
    _, filename, flag, side = WORKERS[index]
    target = root / "codex_coding/src/v0.1.20.66" / filename
    sys.argv = [str(target), flag, side]
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        runpy.run_path(str(target), run_name="__main__")
    finally:
        sources = {}
        escaped = []
        for name, module in tuple(sys.modules.items()):
            if name in ("__main__", "__mp_main__"):
                continue
            source = getattr(module, "__file__", None)
            if not source:
                continue
            source = Path(source).resolve()
            if not source.is_file():
                continue
            if source.is_relative_to(root):
                sources[name] = {"path": str(source), "sha256": sha(source)}
            elif (source.is_relative_to(ROOT) or name.split(".")[0] == "sglang"):
                escaped.append({"module": name, "path": str(source)})
        dump(evidence, {"root": str(root), "sys_path": sys.path,
                        "sources": sources, "escaped": escaped})
        if escaped:
            raise RuntimeError(f"Imports escaped selected workspace: {escaped}")


class PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("sglang.srt.mem_cache.replayssm_convreplay_factor",
                              "ReplaySSMConvReplayLifecycle"):
            # Keep the existing enum type tag and value without importing a
            # serving module into the comparison coordinator.
            return lambda value: (module + "." + name, value)
        raise ValueError(f"Nonprimitive pickle: {module}.{name}")


def primitive(value):
    if type(value) in (type(None), bool, int, float, str, bytes):
        return
    if type(value) not in (dict, list, tuple, set, frozenset):
        raise ValueError(f"Nonprimitive receipt: {type(value)}")
    for item in (list(value.items()) if type(value) is dict else value):
        primitive(item)


def compare(old, new, location="receipt"):
    if type(old) is not type(new):
        raise AssertionError(f"{location}: type mismatch")
    if isinstance(old, dict):
        if tuple(old) != tuple(new):
            raise AssertionError(f"{location}: checkpoint/key order mismatch")
        for key in old:
            compare(old[key], new[key], f"{location}.{key}")
    elif isinstance(old, (tuple, list)):
        if len(old) != len(new):
            raise AssertionError(f"{location}: length mismatch")
        for index, (left, right) in enumerate(zip(old, new)):
            compare(left, right, f"{location}[{index}]")
    elif old != new:
        raise AssertionError(f"{location}: {old!r} != {new!r}")


def main(output, reference):
    output.mkdir(parents=True, exist_ok=False)
    summary = {"status": "incomplete", "reference": str(reference),
               "limitation": LIMIT, "workers": {}}
    try:
        for index, (name, filename, flag, side) in enumerate(WORKERS):
            receipts = []
            worker_paths = [r / "codex_coding/src/v0.1.20.66" / filename
                            for r in (reference, ROOT)]
            if sha(worker_paths[0]) != sha(worker_paths[1]):
                raise RuntimeError(f"Worker source differs: {filename}")
            for label, root in (("old", reference), ("new", ROOT)):
                prefix = output / f"{name}.{label}"
                env = {k: v for k, v in os.environ.items() if not
                       k.startswith(("PYTHON", "SGLANG", "CONVREPLAY"))}
                env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                           MAX_JOBS="1",
                           PYTHONNOUSERSITE="1", PYTHONHASHSEED="0",
                           PYTHONPATH=os.pathsep.join(map(str, paths(root))),
                           SGLANG_CONVREPLAY_IDENTITY_MODE="sglang_uint32")
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                    env[key] = "1"
                sources = {str(p.relative_to(root)): sha(p) for directory in paths(root)
                           if directory.is_dir() for p in directory.rglob("*.py")}
                dump(prefix.with_suffix(f".{label}.sources.json"), sources)
                command = [sys.executable, "-B", "-s", str(Path(__file__).resolve()),
                           "--child-root", str(root), "--index", str(index),
                           "--evidence", str(prefix) + ".imports.json"]
                dump(Path(str(prefix) + ".command.json"),
                     {"argv": command, "cwd": str(root), "env": {k: v for k, v in
                      env.items() if k.startswith(("PYTHON", "SGLANG")) or k in
                      ("CUDA_VISIBLE_DEVICES", "MAX_JOBS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                       "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                      "worker": [str(worker_paths[len(receipts)]), flag, side]})
                with Path(str(prefix) + ".stdout.pickle").open("wb") as stdout, \
                        Path(str(prefix) + ".stderr.log").open("wb") as stderr:
                    result = subprocess.run(command, cwd=root, env=env, stdout=stdout,
                                            stderr=stderr, timeout=180, check=False)
                if result.returncode:
                    raise RuntimeError(f"{name}.{label}: exit {result.returncode}; see stderr.log")
                stream = io.BytesIO(Path(str(prefix) + ".stdout.pickle").read_bytes())
                receipt = PrimitiveUnpickler(stream).load()
                primitive(receipt)
                if stream.read() or type(receipt) is not dict or not receipt:
                    raise ValueError(f"{name}.{label}: invalid or empty receipt")
                if any(type(v) is not dict or not v for v in receipt.values()):
                    raise ValueError(f"{name}.{label}: empty checkpoint")
                receipts.append(receipt)
            compare(*receipts)
            summary["workers"][name] = {"equal": True, "checkpoints": list(receipts[0])}
            print(f"PASS {name}: {len(receipts[0])} nonempty checkpoints", flush=True)
        summary["status"] = "pass"
    except Exception as error:
        summary.update(status="insufficient_or_failed", error=str(error))
        raise
    finally:
        dump(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "codex_coding/results/v0.1.20.66/u5")
    parser.add_argument("--reference", type=Path, default=FROZEN)
    parser.add_argument("--child-root", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.child_root:
        child(args.child_root.resolve(), args.index, args.evidence)
    else:
        main(args.output.resolve(), args.reference.resolve())
