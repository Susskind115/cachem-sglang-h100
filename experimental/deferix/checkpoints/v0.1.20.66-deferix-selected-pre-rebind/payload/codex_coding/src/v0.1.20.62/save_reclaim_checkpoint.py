"""Freeze the tested engine and external serving helpers before further edits."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "main_lib/sglang"
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ENGINE)


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="whole_tail_base_checkpoint")
    parser.add_argument("--attach-commit", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        raise ValueError("Invalid tag")
    output = RESULTS / args.tag
    if args.attach_commit:
        saved = json.loads((output / "checkpoint.json").read_text())
        for name, entry in saved["engine_files"].items():
            payload = git("show", "HEAD:" + name)
            if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                raise ValueError("Commit differs from frozen engine: " + name)
        save(output / "commit.json", dict(head=git("rev-parse", "HEAD").decode().strip(),
             message=git("show", "-s", "--format=%B", "HEAD").decode(),
             engine_files_verified=len(saved["engine_files"])))
        print(output / "commit.json")
        return
    history = RESULTS / "reclaim_strategy_confirmation_r1/configuration.json"
    config = json.loads(history.read_text())
    paths = set(config["source_hashes"])
    engine_names = set(git("diff", "--name-only", "HEAD").decode().splitlines())
    engine_names.update(git("ls-files", "--others", "--exclude-standard").decode().splitlines())
    paths.update(str(ENGINE / name) for name in engine_names)
    payloads = {p: Path(p).read_bytes() for p in sorted(paths)}
    for p, digest in config["source_hashes"].items():
        if hashlib.sha256(payloads[p]).hexdigest() != digest:
            raise ValueError("Source differs from last measured version: " + p)
    output.mkdir(parents=True, exist_ok=False)
    (output / "source_snapshots").mkdir()
    manifest = {}
    for p, payload in payloads.items():
        digest = hashlib.sha256(payload).hexdigest()
        relative = "source_snapshots/" + digest
        target = output / relative
        if not target.exists():
            target.write_bytes(payload)
        manifest[p] = dict(sha256=digest, snapshot=relative)
    save(output / "source_manifest.json", manifest)
    save(output / "checkpoint.json", dict(
        purpose="Preserve current whole-leaf, tail and headroom implementation before common-path audit",
        engine_head_before=git("rev-parse", "HEAD").decode().strip(),
        engine_status=git("status", "--short").decode(),
        engine_diff=git("diff", "--binary", "HEAD").decode(),
        engine_files={name: manifest[str(ENGINE/name)] for name in sorted(engine_names)},
        tested_configuration=str(history), source_count=len(manifest),
        precision_certified=False, environment_image=False))
    print(output)


if __name__ == "__main__":
    main()
