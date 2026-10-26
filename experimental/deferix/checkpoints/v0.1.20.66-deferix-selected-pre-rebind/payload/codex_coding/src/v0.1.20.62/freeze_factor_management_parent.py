"""Preserve the current source parent for bounded Factor management experiments."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", default="Step1 nonleaf page-scan short circuit; CPU only; report before any E2E")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    engine = ROOT / "main_lib/sglang"
    paths = set()
    for name in ("v0.1.20.60", "v0.1.20.61", "v0.1.20.62"):
        paths.update((HERE.parent / name).glob("*.py"))
    paths.update(engine / name for name in subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "python"],
        cwd=engine, text=True).splitlines() if name.endswith(".py"))
    reference = ROOT / "codex_coding/results/v0.1.20.62/shared_state_budget_20261017_shared272_r1/configuration.json"
    config = json.loads(reference.read_text())
    paths.add(reference)
    for key in ("input", "prefill_cost", "restore_cost"):
        paths.add(Path(config[key]))
    paths.update(Path(name) for name in config["source_hashes"]
                 if Path(name).suffix == ".json" and Path(name).is_file())
    manifest = {}
    for path in sorted(paths):
        target = output / "sources" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(path)
        shutil.copyfile(path, target)
        if digest(path) != before or digest(target) != before:
            raise RuntimeError(f"Source changed during freeze: {path}")
        manifest[str(path)] = before
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=engine)
    (output / "engine.patch").write_bytes(patch)
    result = dict(status="frozen", sources=manifest,
        engine_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=engine, text=True).strip(),
        engine_patch_sha256=hashlib.sha256(patch).hexdigest(), reference_configuration=str(reference),
        target_mode="reuse_candidates_eligible", state_planning_budget=272,
        scope=args.scope)
    (output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="frozen", files=len(manifest), output=str(output))))


if __name__ == "__main__":
    main()
