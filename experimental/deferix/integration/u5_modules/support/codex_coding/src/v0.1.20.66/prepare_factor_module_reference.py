"""Build a disposable U4 reference with missing CPU fixtures filled separately."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "codex_coding/results/v0.1.20.66/u5_stable_modules_20261027"
FROZEN = ROOT / "codex_coding/results/v0.1.20.66/e2_lifecycle_20261027_gpu0_3_r1/candidate/workspace"
REFERENCE = RESULTS / "reference_workspace"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    commit = "8bb22b79ee93dd767d963957d0136aed17072130"
    if not REFERENCE.exists():
        subprocess.run(["git", "-C", str(ROOT / "main_lib/sglang"), "worktree", "add",
                        "--detach", str(REFERENCE / "main_lib/sglang"), commit], check=True)
        if (FROZEN / "codex_coding/src").is_dir():
            shutil.copytree(FROZEN / "codex_coding/src", REFERENCE / "codex_coding/src")
        else:
            (REFERENCE / "codex_coding/src").mkdir(parents=True)
    assert subprocess.check_output(["git", "-C", str(REFERENCE / "main_lib/sglang"),
                                    "rev-parse", "HEAD"], text=True).strip() == commit
    fixtures = {}
    for version in ("v0.1.20.60", "v0.1.20.61", "v0.1.20.62", "v0.1.20.65", "v0.1.20.66"):
        for source in (ROOT / "codex_coding/src" / version).glob("*.py"):
            relative = source.relative_to(ROOT)
            target = REFERENCE / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                fixtures[str(relative)] = sha(target)
    modules = json.loads((RESULTS / "dependencies.json").read_text())["modules"]
    # Editable installation generates this metadata outside Git. Keep it local
    # so the reference namespace cannot fall through to the current checkout.
    version = ROOT / "main_lib/sglang/python/sglang/_version.py"
    generated_metadata = {}
    if version.exists():
        target = REFERENCE / version.relative_to(ROOT)
        if not target.exists():
            shutil.copy2(version, target)
        assert sha(target) == sha(version)
        generated_metadata[str(version.relative_to(ROOT))] = sha(target)
    for name, row in modules.items():
        target = REFERENCE / row["path"]
        if not (FROZEN / row["path"]).exists():
            source = RESULTS / "source_before" / row["path"]
            assert sha(source) == row["sha256"]
            shutil.copy2(source, target)
        if not target.exists() or sha(target) != row["sha256"]:
            raise RuntimeError(f"Reference business source drift: {name}")
    (RESULTS / "reference_sources.json").write_text(json.dumps(dict(
        core_commit=commit, reference=str(REFERENCE), frozen=str(FROZEN),
        generated_metadata=generated_metadata,
        missing_cpu_fixture_files=fixtures,
        verified_original_modules={name: row["sha256"] for name, row in modules.items()},
    ), indent=2) + "\n")
    print(REFERENCE)


if __name__ == "__main__":
    main()
