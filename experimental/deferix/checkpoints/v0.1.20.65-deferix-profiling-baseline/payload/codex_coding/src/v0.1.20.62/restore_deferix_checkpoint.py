"""Read-only schema-2 checkpoint verification and guarded payload restoration.

Manifest: schema_version=2, engine_base_commit (full Git object ID),
engine_source_sha256 (engine-relative paths), payload_sha256 (workspace-relative
paths), ancillary_sha256 (checkpoint-relative paths), entrypoint (payload path).
Extra descriptive metadata is allowed. No payload code is imported or executed.
"""

import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile


ENGINE_RELATIVE = "main_lib/sglang"


class CheckpointError(RuntimeError):
    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _relative(value):
    if (not isinstance(value, str) or not value or "\\" in value
            or "\x00" in value or value.startswith("/")
            or any(part in ("", ".", "..", ".git") for part in value.split("/"))):
        raise CheckpointError(f"Unsafe relative path: {value!r}")
    return PurePosixPath(value)


def _root(value):
    path = Path(os.path.abspath(value))
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        if current.is_symlink():
            raise CheckpointError(f"Symlink path rejected: {current}")
    return path


def _path(root, relative):
    parts = _relative(relative).parts
    current = root
    for index, part in enumerate(parts):
        current /= part
        if current.is_symlink():
            raise CheckpointError(f"Symlink path rejected: {current}")
        if current.exists() and index < len(parts) - 1 and not current.is_dir():
            raise CheckpointError(f"Path collision: {current}")
    return current


def _overlap(a, b):
    return a == b or a in b.parents or b in a.parents


@dataclass(frozen=True)
class Snapshot:
    data: bytes
    mode: int
    device: int
    inode: int
    mtime_ns: int

    def record(self):
        return {"exists": True, "sha256": sha256(self.data), "mode": self.mode}


def _read_at(directory, name):
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    except FileNotFoundError:
        return None
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode):
        os.close(fd)
        raise CheckpointError(f"Not a regular readable file: {name}")
    with os.fdopen(fd, "rb") as stream:
        data = stream.read()
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise CheckpointError(f"File changed during read: {name}")
    return Snapshot(data, stat.S_IMODE(after.st_mode), after.st_dev,
                    after.st_ino, after.st_mtime_ns)


def _snapshot(root, relative):
    _path(root, relative)
    try:
        directory = _parent_fd(root, relative, [], create=False)
    except FileNotFoundError:
        return None
    try:
        return _read_at(directory, PurePosixPath(relative).name)
    finally:
        os.close(directory)


def _checked_file(root, relative, expected):
    snapshot = _snapshot(root, relative)
    if snapshot is None:
        raise CheckpointError(f"Missing file: {root / relative}")
    if sha256(snapshot.data) != expected:
        raise CheckpointError(f"SHA256 mismatch: {root / relative}")
    if relative.endswith(".py"):
        try:
            ast.parse(snapshot.data, filename=str(root / relative))
        except (SyntaxError, ValueError) as exc:
            raise CheckpointError(f"Invalid Python: {relative}: {exc}") from exc
    return snapshot


def _hash_map(manifest, key, nonempty=False):
    mapping = manifest.get(key)
    if not isinstance(mapping, dict) or (nonempty and not mapping):
        raise CheckpointError(f"Invalid or empty manifest field: {key}")
    for relative, digest in mapping.items():
        _relative(relative)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise CheckpointError(f"Invalid SHA256: {key}/{relative}")
    paths = set(mapping)
    for relative in paths:
        if any(str(parent) in paths for parent in PurePosixPath(relative).parents):
            raise CheckpointError(f"Path collision in {key}: {relative}")
    return mapping


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _git(engine, *args, check=True):
    result = subprocess.run(["git", "--no-optional-locks", "-C", str(engine), *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if check and result.returncode:
        raise CheckpointError(f"Git check failed: {' '.join(args)}: "
                              + result.stderr.decode(errors="replace").strip())
    return result


def _engine_check(workspace, manifest):
    engine = _path(workspace, ENGINE_RELATIVE)
    base = manifest.get("engine_base_commit")
    if not isinstance(base, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", base):
        raise CheckpointError("engine_base_commit must be a full Git object ID")
    top = Path(os.fsdecode(_git(engine, "rev-parse", "--show-toplevel").stdout).strip())
    if top != engine:
        raise CheckpointError("Engine must be its own Git repository")
    head = _git(engine, "rev-parse", "HEAD").stdout.decode().strip()
    ancestor = _git(engine, "merge-base", "--is-ancestor", base, head, check=False)
    if ancestor.returncode != 0:
        raise CheckpointError("Engine base is not an ancestor of current HEAD",
                              engine_head=head, engine_base_commit=base)
    changed = [name for name in os.fsdecode(
        _git(engine, "diff", "--name-only", "-z", base, head, "--").stdout).split("\x00")
        if name and not name.startswith("experimental/deferix/checkpoints/")]
    if changed:
        raise CheckpointError("Engine HEAD changes files outside checkpoints relative to base",
                              engine_head=head, changed_engine_paths=changed)
    pinned = manifest["engine_source_sha256"]
    tracked = set(os.fsdecode(_git(engine, "ls-files", "-z").stdout).split("\x00"))
    for relative, digest in pinned.items():
        if relative not in tracked:
            raise CheckpointError(f"Pinned engine file is not tracked: {relative}")
        _checked_file(engine, relative, digest)
    dirty = [name for name in os.fsdecode(
        _git(engine, "diff", "--name-only", "-z", "HEAD", "--").stdout).split("\x00")
        if name and not name.startswith("experimental/deferix/checkpoints/")]
    if dirty:
        raise CheckpointError("Engine tracked files are dirty", dirty_engine_paths=dirty)
    return {"engine_head": head, "engine_base_commit": base,
            "engine_base_is_ancestor": True, "engine_head_matches_base": head == base,
            "engine_base_execution_matches_head": True,
            "engine_tracked_execution_clean": True}


def _preflight(checkpoint, workspace):
    checkpoint, workspace = _root(checkpoint), _root(workspace)
    if not checkpoint.is_dir() or not workspace.is_dir():
        raise CheckpointError("Checkpoint and workspace must be existing directories")
    manifest_snapshot = _snapshot(checkpoint, "manifest.json")
    if manifest_snapshot is None:
        raise CheckpointError("Missing manifest.json")
    manifest = json.loads(manifest_snapshot.data, object_pairs_hook=_unique_object)
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest.get("schema_version") != 2):
        raise CheckpointError("Expected manifest schema_version=2")
    payload = _hash_map(manifest, "payload_sha256", nonempty=True)
    _hash_map(manifest, "engine_source_sha256", nonempty=True)
    ancillary = _hash_map(manifest, "ancillary_sha256")
    entrypoint = manifest.get("entrypoint")
    _relative(entrypoint)
    if entrypoint not in payload:
        raise CheckpointError("Entrypoint must be included in payload_sha256")
    sources, targets = {}, {}
    for relative, digest in payload.items():
        if _relative(relative).parts[0] == "main_lib":
            raise CheckpointError(f"Payload cannot replace engine/core files: {relative}")
        target = _path(workspace, relative)
        if _overlap(target, checkpoint):
            raise CheckpointError(f"Payload target overlaps checkpoint: {relative}")
        sources[relative] = _checked_file(checkpoint, "payload/" + relative, digest)
        targets[relative] = _snapshot(workspace, relative)
    for relative, digest in ancillary.items():
        if _relative(relative).parts[0] in ("payload", "manifest.json"):
            raise CheckpointError(f"Ancillary path overlaps manifest/payload: {relative}")
        _checked_file(checkpoint, relative, digest)
    report = {"ok": True, "verified": True, "checkpoint": str(checkpoint),
              "workspace": str(workspace), "schema_version": 2,
              "payload_files": len(payload), "ancillary_files": len(ancillary),
              "engine_files": len(manifest["engine_source_sha256"]),
              "entrypoint": entrypoint, **_engine_check(workspace, manifest)}
    return checkpoint, workspace, sources, targets, manifest, report


def verify_checkpoint(checkpoint, workspace):
    """Validate all pins and destination paths without writing anything."""
    return {**_preflight(checkpoint, workspace)[-1], "action": "verify"}


def _backup_path(backup, checkpoint, workspace, relatives):
    backup = _root(backup)
    if backup.exists() or backup.is_symlink():
        raise CheckpointError("Backup path must be fresh (not already exist)")
    if _overlap(backup, checkpoint) or _overlap(backup, workspace / ENGINE_RELATIVE):
        raise CheckpointError("Backup must be outside checkpoint and engine")
    if any(_overlap(backup, workspace / relative) for relative in relatives):
        raise CheckpointError("Backup overlaps payload targets")
    return backup


def _write_backup(backup, checkpoint, workspace, sources, targets):
    backup.mkdir(parents=True, exist_ok=False)
    records = {}
    for relative, original in targets.items():
        record = original.record() if original else {"exists": False}
        record.update(expected_replaced_sha256=sha256(sources[relative].data),
                      expected_replaced_mode=sources[relative].mode & 0o777)
        records[relative] = record
        if original is not None:
            path = backup / "originals" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(original.data)
                stream.flush()
                os.fchmod(stream.fileno(), original.mode)
                os.fsync(stream.fileno())
    with (backup / "manifest.json").open("x") as stream:
        json.dump({"schema_version": 1, "checkpoint": str(checkpoint),
                   "workspace": str(workspace), "targets": records}, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _parent_fd(root, relative, created, *, create=True):
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    current = root
    try:
        for part in _relative(relative).parts[:-1]:
            current /= part
            try:
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                  dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(part, dir_fd=fd)
                next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                                  dir_fd=fd)
                info = os.fstat(next_fd)
                created.append((current, info.st_dev, info.st_ino))
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _replace_checked(root, relative, expected, data, mode, created, *, create=True):
    """Stage bytes, then recheck bytes/mode/inode immediately before replacement."""
    _path(root, relative)
    directory = _parent_fd(root, relative, created, create=create)
    name = PurePosixPath(relative).name
    temporary = None
    try:
        if data is not None:
            # The pinned descriptor prevents a swapped symlink parent redirecting writes.
            fd, temp_path = tempfile.mkstemp(prefix=".checkpoint-", dir=f"/proc/self/fd/{directory}")
            temporary = Path(temp_path).name
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fchmod(stream.fileno(), mode)
                os.fsync(stream.fileno())
            owned = _read_at(directory, temporary)
        path = _path(root, relative)
        parent_stat = path.parent.stat()
        opened_stat = os.fstat(directory)
        if (parent_stat.st_dev, parent_stat.st_ino) != (opened_stat.st_dev, opened_stat.st_ino):
            raise CheckpointError(f"Concurrent parent change: {relative}")
        if _read_at(directory, name) != expected:
            raise CheckpointError(f"Concurrent target change: {relative}")
        if data is None:
            os.unlink(name, dir_fd=directory)
            return None
        os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
        temporary = None
        return owned
    finally:
        if temporary is not None:
            os.unlink(temporary, dir_fd=directory)
        os.close(directory)


def restore_checkpoint(checkpoint, workspace, backup, *, dry_run=False):
    """Restore payload only; errors include rollback conflicts and backup location."""
    if workspace is None or backup is None:
        raise CheckpointError("Restore requires explicit workspace and backup")
    checkpoint, workspace, sources, targets, manifest, report = _preflight(checkpoint, workspace)
    backup = _backup_path(backup, checkpoint, workspace, targets)
    report.update(action="restore", dry_run=dry_run, backup=str(backup),
                  restore_paths=sorted(targets))
    if dry_run:
        return {**report, "restored": False}
    _write_backup(backup, checkpoint, workspace, sources, targets)
    owned, created = {}, []
    try:
        # Check the entire set again after backup before the first replacement.
        for relative, expected in targets.items():
            if _snapshot(workspace, relative) != expected:
                raise CheckpointError(f"Concurrent target change: {relative}")
        _engine_check(workspace, manifest)
        for relative, source in sources.items():
            owned[relative] = _replace_checked(workspace, relative, targets[relative],
                                               source.data, source.mode & 0o777, created)
    except BaseException as exc:
        conflicts = []
        for relative, written in reversed(list(owned.items())):
            original = targets[relative]
            try:
                _replace_checked(workspace, relative, written,
                                 original.data if original else None,
                                 original.mode if original else 0, [], create=False)
            except Exception as rollback_error:
                conflicts.append({"path": relative, "error": str(rollback_error)})
        for directory, device, inode in reversed(created):
            try:
                info = _root(directory).stat()
                if (info.st_dev, info.st_ino) == (device, inode):
                    directory.rmdir()
            except OSError:
                pass
            except CheckpointError:
                pass
        raise CheckpointError(f"Restore failed: {exc}", backup=str(backup),
                              rollback_complete=not conflicts,
                              rollback_conflicts=conflicts) from exc
    return {**report, "restored": True, "restored_files": len(owned)}


def _default_workspace():
    script = Path(__file__).absolute()
    if "payload" in script.parts or "checkpoints" in script.parts:
        raise CheckpointError("Packaged checkpoint tool requires explicit --workspace")
    return script.parents[3]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--workspace", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--verify", action="store_true", help="Read-only default")
    actions.add_argument("--restore", action="store_true")
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.restore:
            result = restore_checkpoint(args.checkpoint, args.workspace, args.backup,
                                        dry_run=args.dry_run)
        else:
            result = verify_checkpoint(args.checkpoint, args.workspace or _default_workspace())
            result["dry_run"] = args.dry_run
        print(json.dumps(result, sort_keys=True))
        return 0
    except (CheckpointError, OSError, ValueError, TypeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc),
                          **getattr(exc, "details", {})}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
