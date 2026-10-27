"""U5: serial CPU import identity, isolated core imports, and pickle compatibility."""

import base64
import importlib
import inspect
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
CODEX = ROOT / "codex_coding"
CORE = ROOT / "main_lib/sglang/python"
PACKAGE = "sglang.srt.mem_cache.full_factor."
MANIFEST = CODEX / "results/v0.1.20.66/u5_stable_modules_20261027/dependencies.json"
CLASSES = (
    ("full_factor_cache", "Record"),
    ("factor_reclaim_value", "SnapshotLimits"),
    ("factor_reclaim_value", "CostCalibration"),
    ("factor_reclaim_candidates", "ReclaimAction"),
)


def modules():
    with MANIFEST.open() as stream:
        result = json.load(stream)["modules"]
    assert len(result) == 33, f"expected 33 stable modules, got {len(result)}"
    return result


def under_codex(path):
    return Path(path).resolve().is_relative_to(CODEX)


def configure(mode, inventory):
    sys.path[:] = [str(CORE)] + [
        p for p in sys.path if p and not under_codex(p) and Path(p).resolve() != CORE
    ]
    if mode != "core-only":
        parents = dict.fromkeys(str((ROOT / item["path"]).parent)
                                for item in inventory.values())
        sys.path[1:1] = list(parents)
    assert not any(name in sys.modules or PACKAGE + name in sys.modules
                   for name in inventory), "factor modules preloaded"


def samples():
    classes = [getattr(importlib.import_module(PACKAGE + mod), name)
               for mod, name in CLASSES]
    return [classes[0]("u5", (1, 2), (3, 4), 7, valid=True),
            classes[1](), classes[2](((1, 0.5),), ((1, 0.25),)),
            classes[3]("u5", 7, 1, 1, 0.5)]


def encode_samples():
    result = {"canonical": [], "legacy": []}
    for (module, name), value in zip(CLASSES, samples()):
        assert type(value).__module__ == PACKAGE + module, (module, name)
        blob = pickle.dumps(value, protocol=0)
        canonical = f"c{PACKAGE}{module}\n{name}\n".encode()
        legacy = f"c{module}\n{name}\n".encode()
        assert blob.count(canonical) == 1, (module, name, "pickle class reference")
        # Change the wire reference only; never mutate a live class's __module__.
        for key, payload in (("canonical", blob),
                             ("legacy", blob.replace(canonical, legacy, 1))):
            result[key].append(base64.b64encode(payload).decode("ascii"))
    return result


def load_samples(payloads):
    assert len(payloads) == len(CLASSES)
    loaded = [pickle.loads(base64.b64decode(blob)) for blob in payloads]
    for (module, name), value, expected in zip(CLASSES, loaded, samples()):
        cls = getattr(importlib.import_module(PACKAGE + module), name)
        assert type(value) is cls, (module, name, "unpickled type")
        assert value == expected, (module, name, "unpickled fields")


def verify_identity(old, core):
    patched, without_functions, globals_checked = 0, [], 0
    for name in old:
        left, right = old[name], core[name]
        assert left is right, (name, "module identity")
        assert sys.modules[name] is sys.modules[PACKAGE + name] is right, name
        assert Path(right.__file__).resolve() == CORE / Path(
            *PACKAGE.rstrip(".").split(".")) / f"{name}.py", name
        for attr, value in vars(left).items():
            assert getattr(right, attr) is value, (name, attr, "global identity")
            globals_checked += 1
        functions = [attr for attr, value in vars(right).items()
                     if inspect.isfunction(value)]
        if not functions:
            without_functions.append(name)
            continue
        attr = functions[0]
        original = getattr(left, attr)
        for source, target in ((left, right), (right, left)):
            sentinel = object()
            with patch.object(source, attr, sentinel):
                assert getattr(target, attr) is sentinel, (name, attr, "patch")
            assert getattr(left, attr) is getattr(right, attr) is original, name
        patched += 1
    for module, name in CLASSES:
        cls = getattr(core[module], name)
        assert getattr(old[module], name) is cls, (module, name)
        assert cls.__module__ == PACKAGE + module, (module, name, "canonical class")
    return {"modules": len(old), "globals": globals_checked,
            "patched_modules": patched, "without_functions": without_functions}


def child(mode):
    inventory = modules()
    configure(mode, inventory)
    payloads = json.load(sys.stdin)
    if mode == "core-only":
        assert not any(under_codex(p) for p in sys.path), sys.path
        load_samples(payloads["canonical"])
        core = {name: importlib.import_module(PACKAGE + name) for name in inventory}
        assert not set(inventory).intersection(sys.modules), "bare factor import"
        leaked = {name: mod.__file__ for name, mod in tuple(sys.modules.items())
                  if mod is not sys.modules["__main__"] and getattr(mod, "__file__", None)
                  and under_codex(mod.__file__)}
        assert not leaked, leaked
        assert not any(under_codex(p) for p in sys.path), sys.path
        result = {"modules": len(core), "canonical_pickles": len(CLASSES),
                  "codex_imports": leaked}
    else:
        first = "" if mode == "old-first" else PACKAGE
        initial = {name: importlib.import_module(first + name) for name in inventory}
        if mode == "core-first":
            assert not set(inventory).intersection(sys.modules), "core loaded bare names"
            load_samples(payloads["legacy"])
            for module, _ in CLASSES:
                assert sys.modules[module] is initial[module], (module, "legacy shim")
            load_samples(payloads["canonical"])
        second = PACKAGE if mode == "old-first" else ""
        following = {name: importlib.import_module(second + name) for name in inventory}
        old, core = ((initial, following) if mode == "old-first"
                     else (following, initial))
        result = verify_identity(old, core)
        if mode == "old-first":
            result["payloads"] = encode_samples()
        else:
            result.update(legacy_pickles=len(CLASSES), canonical_pickles=len(CLASSES))
    torch = sys.modules.get("torch")
    assert torch is None or not torch.cuda.is_initialized(), "CUDA initialized"
    print("U5_RESULT " + json.dumps(result), flush=True)


class FactorModuleIdentityTest(unittest.TestCase):
    def test_serial_imports_and_cross_process_pickle(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                   MAX_JOBS="1", PYTHONDONTWRITEBYTECODE="1")
        payloads = {}
        for mode in ("old-first", "core-first", "core-only"):
            with self.subTest(mode=mode):
                proc = subprocess.run(
                    [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                     "--child", mode], input=json.dumps(payloads),
                    text=True, capture_output=True, cwd=CORE, env=env, timeout=120,
                )
                self.assertEqual(proc.returncode, 0,
                                 f"{mode}\n{proc.stdout}\n{proc.stderr}")
                lines = [line.removeprefix("U5_RESULT ")
                         for line in proc.stdout.splitlines()
                         if line.startswith("U5_RESULT ")]
                self.assertEqual(len(lines), 1, proc.stdout)
                result = json.loads(lines[0])
                payloads = result.pop("payloads", payloads)
                print(f"{mode}: {json.dumps(result, sort_keys=True)}", flush=True)
            if mode == "old-first" and not payloads:
                break


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        unittest.main(verbosity=2)
