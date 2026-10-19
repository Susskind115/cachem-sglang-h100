"""CPU-only checkpoint safety tests; every Git repository/workspace is temporary."""

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

import pytest

import restore_deferix_checkpoint as tool


def git(engine, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=CPU Test", "-c", "user.email=cpu@test.invalid",
         "-C", str(engine), *args], stderr=subprocess.PIPE).decode().strip()


def put(root, relative, data, mode=0o644):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)
    return path


def save_manifest(fixture):
    put(fixture["checkpoint"], "manifest.json",
        (json.dumps(fixture["manifest"], indent=2) + "\n").encode())


@pytest.fixture
def case(tmp_path):
    workspace = tmp_path / "workspace"
    engine = workspace / "main_lib/sglang"
    engine.mkdir(parents=True)
    git(engine, "init", "-q")
    source = put(engine, "python/engine.py", b"VALUE = 1\n")
    put(engine, "python/unpinned.py", b"VALUE = 2\n")
    git(engine, "add", ".")
    git(engine, "commit", "-qm", "base")
    base = git(engine, "rev-parse", "HEAD")
    checkpoint = engine / "experimental/deferix/checkpoints/test"
    payload = {"codex_coding/src/example/launch.py": b"print('checkpoint')\n",
               "codex_coding/src/example/values.json": b'{"value": 3}\n'}
    for relative, data in payload.items():
        put(checkpoint, "payload/" + relative, data, 0o750 if relative.endswith(".py") else 0o640)
    put(checkpoint, "tools/README.txt", b"fixture\n")
    manifest = {"schema_version": 2, "engine_base_commit": base,
                "engine_source_sha256": {"python/engine.py": tool.sha256(source.read_bytes())},
                "payload_sha256": {relative: tool.sha256(data) for relative, data in payload.items()},
                "ancillary_sha256": {"tools/README.txt": tool.sha256(b"fixture\n")},
                "entrypoint": "codex_coding/src/example/launch.py"}
    result = {"workspace": workspace, "engine": engine, "checkpoint": checkpoint,
              "manifest": manifest, "payload": payload, "backup": tmp_path / "backup"}
    save_manifest(result)
    return result


def verify(case):
    return tool.verify_checkpoint(case["checkpoint"], case["workspace"])


def restore(case, **kwargs):
    return tool.restore_checkpoint(case["checkpoint"], case["workspace"], case["backup"], **kwargs)


def inventory(root):
    return {str(path.relative_to(root)): (path.read_bytes(), stat.S_IMODE(path.stat().st_mode))
            for path in root.rglob("*") if path.is_file() and not path.is_symlink()}


def test_verify_and_restore_plan_are_readonly(case):
    before = inventory(case["workspace"])
    assert verify(case)["engine_head_matches_base"]
    result = restore(case, dry_run=True)
    assert result["verified"] and not result["restored"]
    assert result["restore_paths"] == sorted(case["payload"])
    assert not case["backup"].exists()
    assert before == inventory(case["workspace"])


def test_checkpoint_only_descendant_is_accepted(case):
    git(case["engine"], "add", "experimental/deferix/checkpoints")
    git(case["engine"], "commit", "-qm", "checkpoint")
    result = verify(case)
    assert not result["engine_head_matches_base"]
    assert result["engine_base_is_ancestor"]
    assert result["engine_head"] == git(case["engine"], "rev-parse", "HEAD")
    put(case["checkpoint"], "tools/untracked_future.txt", b"future\n")
    assert verify(case)["ok"]


@pytest.mark.parametrize("commit", [False, True])
def test_reject_unpinned_engine_changes(case, commit):
    put(case["engine"], "python/unpinned.py", b"VALUE = 99\n")
    if commit:
        git(case["engine"], "add", "python/unpinned.py")
        git(case["engine"], "commit", "-qm", "unrelated execution change")
    with pytest.raises(tool.CheckpointError, match="outside checkpoints|dirty"):
        verify(case)
    assert not case["backup"].exists()


def test_reject_changed_pinned_engine(case):
    put(case["engine"], "python/engine.py", b"VALUE = 99\n")
    with pytest.raises(tool.CheckpointError, match="SHA256 mismatch"):
        restore(case)


def test_reject_staged_engine_changes(case):
    put(case["engine"], "python/unpinned.py", b"VALUE = 99\n")
    git(case["engine"], "add", "python/unpinned.py")
    with pytest.raises(tool.CheckpointError, match="dirty"):
        verify(case)


def test_reject_nonancestor_base(case):
    git(case["engine"], "checkout", "--orphan", "other")
    git(case["engine"], "commit", "-qm", "unrelated history")
    with pytest.raises(tool.CheckpointError, match="not an ancestor"):
        verify(case)


@pytest.mark.parametrize("relative", ["payload/codex_coding/src/example/launch.py", "tools/README.txt"])
def test_reject_corrupt_or_missing_checkpoint_files(case, relative):
    path = case["checkpoint"] / relative
    path.write_bytes(b"corrupt\n")
    with pytest.raises(tool.CheckpointError, match="SHA256 mismatch"):
        verify(case)
    path.unlink()
    with pytest.raises(tool.CheckpointError, match="Missing file"):
        verify(case)


def test_reject_invalid_python_even_when_hash_matches(case):
    relative = case["manifest"]["entrypoint"]
    data = b"if (\n"
    put(case["checkpoint"], "payload/" + relative, data)
    case["manifest"]["payload_sha256"][relative] = tool.sha256(data)
    save_manifest(case)
    with pytest.raises(tool.CheckpointError, match="Invalid Python"):
        verify(case)


@pytest.mark.parametrize("field", ["payload_sha256", "engine_source_sha256", "ancillary_sha256"])
@pytest.mark.parametrize("relative", ["../escape", "/absolute", "a/../escape", "a//b", "a/./b",
                                      "a\\b", "a/.git/config"])
def test_reject_unsafe_paths(case, field, relative):
    case["manifest"][field][relative] = "0" * 64
    save_manifest(case)
    with pytest.raises(tool.CheckpointError, match="Unsafe relative path"):
        verify(case)


@pytest.mark.parametrize("relative", ["main_lib/sglang/python/engine.py", "main_lib/another/core.py"])
def test_reject_core_payload(case, relative):
    case["manifest"]["payload_sha256"][relative] = "0" * 64
    save_manifest(case)
    with pytest.raises(tool.CheckpointError, match="engine/core"):
        restore(case)


def test_reject_manifest_and_payload_ancillary_overlap(case):
    for relative in ("manifest.json", "payload/extra.txt"):
        case["manifest"]["ancillary_sha256"] = {relative: "0" * 64}
        save_manifest(case)
        with pytest.raises(tool.CheckpointError, match="overlaps manifest/payload"):
            verify(case)


@pytest.mark.parametrize("where", ["source", "target", "source_parent", "target_parent", "engine"])
def test_reject_symlinks_even_inside_root(case, where):
    relative = case["manifest"]["entrypoint"]
    source = case["checkpoint"] / "payload" / relative
    target = case["workspace"] / relative
    put(case["workspace"], relative, b"old\n")
    if where in ("source", "target"):
        path = source if where == "source" else target
        data = path.read_bytes()
        other = put(case["workspace"].parent, "external.txt", data)
        path.unlink()
        path.symlink_to(other)
    elif where == "engine":
        path = case["engine"] / "python/engine.py"
        path.unlink()
        path.symlink_to("unpinned.py")
    else:
        path = source.parent if where == "source_parent" else target.parent
        other = path.with_name("moved")
        path.rename(other)
        path.symlink_to(other, target_is_directory=True)
    with pytest.raises(tool.CheckpointError, match="Symlink"):
        restore(case)
    assert not case["backup"].exists()


@pytest.mark.parametrize("collision", ["directory", "parent_file", "manifest_prefix"])
def test_reject_path_collisions(case, collision):
    relative = case["manifest"]["entrypoint"]
    if collision == "directory":
        (case["workspace"] / relative).mkdir(parents=True)
    elif collision == "parent_file":
        put(case["workspace"], "codex_coding/src", b"file\n")
    else:
        case["manifest"]["payload_sha256"]["codex_coding/src/example"] = "0" * 64
        save_manifest(case)
    with pytest.raises(tool.CheckpointError, match="regular|collision"):
        verify(case)


def test_duplicate_json_and_missing_entrypoint_rejected(case):
    path = case["checkpoint"] / "manifest.json"
    path.write_text('{"schema_version": 2, "schema_version": 2}')
    with pytest.raises(tool.CheckpointError, match="Duplicate JSON key"):
        verify(case)
    case["manifest"]["entrypoint"] = "missing.py"
    save_manifest(case)
    with pytest.raises(tool.CheckpointError, match="Entrypoint"):
        verify(case)


def test_successful_restore_has_complete_backup_preserves_future_files(case):
    relative = case["manifest"]["entrypoint"]
    original = put(case["workspace"], relative, b"original\x00bytes\n", 0o711)
    future = put(case["workspace"], "codex_coding/src/example/future.py", b"future = 9\n", 0o600)
    put(case["engine"], "python/untracked_future.py", b"future = 1\n")
    engine_before = inventory(case["engine"])
    result = restore(case)
    assert result["restored_files"] == 2 and result["restored"]
    assert original.read_bytes() == case["payload"][relative]
    assert stat.S_IMODE(original.stat().st_mode) == 0o750
    assert future.read_bytes() == b"future = 9\n"
    assert engine_before == inventory(case["engine"])
    backup = json.loads((case["backup"] / "manifest.json").read_text())
    records = backup["targets"]
    assert records[relative]["sha256"] == tool.sha256(b"original\x00bytes\n")
    assert records[relative]["mode"] == 0o711
    assert records[relative]["expected_replaced_sha256"] == case["manifest"]["payload_sha256"][relative]
    assert not records["codex_coding/src/example/values.json"]["exists"]
    saved = case["backup"] / "originals" / relative
    assert saved.read_bytes() == b"original\x00bytes\n"
    assert stat.S_IMODE(saved.stat().st_mode) == 0o711


@pytest.mark.parametrize("kind", ["exists", "payload", "target", "engine", "ancestor", "symlink"])
def test_backup_must_be_fresh_and_disjoint(case, kind):
    if kind == "exists":
        case["backup"].mkdir()
    elif kind == "payload":
        case["backup"] = case["checkpoint"] / "payload/new-backup"
    elif kind == "target":
        case["backup"] = case["workspace"] / case["manifest"]["entrypoint"]
    elif kind == "engine":
        case["backup"] = case["engine"] / "new-backup"
    elif kind == "ancestor":
        case["backup"] = case["workspace"] / "codex_coding"
    else:
        case["backup"].symlink_to(case["workspace"])
    with pytest.raises(tool.CheckpointError, match="Backup|Symlink"):
        restore(case, dry_run=True)


@pytest.mark.parametrize("change", ["bytes", "mode", "inode", "previously_absent"])
def test_changes_during_backup_abort_before_writes(case, monkeypatch, change):
    relative = case["manifest"]["entrypoint"]
    path = case["workspace"] / relative
    if change != "previously_absent":
        put(case["workspace"], relative, b"old\n", 0o600)
    write_backup = tool._write_backup

    def raced(*args):
        write_backup(*args)
        if change == "mode":
            path.chmod(0o700)
        elif change == "inode":
            temporary = put(case["workspace"], relative + ".tmp", b"old\n", 0o600)
            os.replace(temporary, path)
        else:
            put(case["workspace"], relative, b"concurrent\n")

    monkeypatch.setattr(tool, "_write_backup", raced)
    with pytest.raises(tool.CheckpointError, match="Concurrent") as caught:
        restore(case)
    assert caught.value.details["rollback_complete"]
    assert path.read_bytes() != case["payload"][relative]
    assert not (case["workspace"] / "codex_coding/src/example/values.json").exists()
    assert (case["backup"] / "manifest.json").exists()


@pytest.mark.parametrize("original_exists", [True, False])
def test_failure_rolls_back_owned_bytes_modes_and_absence(case, monkeypatch, original_exists):
    relative = case["manifest"]["entrypoint"]
    path = case["workspace"] / relative
    if original_exists:
        put(case["workspace"], relative, b"old\n", 0o711)
    replace = tool._replace_checked
    writes = 0

    def failing(*args, **kwargs):
        nonlocal writes
        if kwargs.get("create", True):
            writes += 1
            assert (case["backup"] / "manifest.json").is_file()
            if writes == 2:
                raise OSError("injected disk failure")
        return replace(*args, **kwargs)

    monkeypatch.setattr(tool, "_replace_checked", failing)
    with pytest.raises(tool.CheckpointError, match="disk failure") as caught:
        restore(case)
    assert caught.value.details["rollback_complete"]
    if original_exists:
        assert path.read_bytes() == b"old\n"
        assert stat.S_IMODE(path.stat().st_mode) == 0o711
    else:
        assert not path.exists()
        assert not (case["workspace"] / "codex_coding").exists()
    assert not list(case["workspace"].rglob(".checkpoint-*"))


@pytest.mark.parametrize("change", ["bytes", "mode", "inode", "symlink"])
def test_rollback_preserves_unexpected_edits_and_reports_conflict(case, monkeypatch, change):
    relative = case["manifest"]["entrypoint"]
    path = put(case["workspace"], relative, b"old\n")
    replace = tool._replace_checked
    writes = 0

    def failing(*args, **kwargs):
        nonlocal writes
        if kwargs.get("create", True):
            writes += 1
            if writes == 2:
                if change == "bytes":
                    path.write_bytes(b"user edit\n")
                elif change == "mode":
                    path.chmod(0o777)
                elif change == "inode":
                    temp = put(case["workspace"], relative + ".tmp", path.read_bytes(), 0o750)
                    os.replace(temp, path)
                else:
                    path.unlink()
                    path.symlink_to("values.json")
                raise OSError("second write failed")
        return replace(*args, **kwargs)

    monkeypatch.setattr(tool, "_replace_checked", failing)
    with pytest.raises(tool.CheckpointError) as caught:
        restore(case)
    assert not caught.value.details["rollback_complete"]
    assert caught.value.details["rollback_conflicts"][0]["path"] == relative
    if change == "bytes":
        assert path.read_bytes() == b"user edit\n"
    elif change == "mode":
        assert stat.S_IMODE(path.stat().st_mode) == 0o777
    elif change == "symlink":
        assert path.is_symlink()
    else:
        assert path.read_bytes() == case["payload"][relative]


def test_parent_symlink_change_before_write_is_rejected(case, monkeypatch):
    relative = case["manifest"]["entrypoint"]
    path = put(case["workspace"], relative, b"old\n")
    replace = tool._replace_checked
    outside = case["workspace"].parent / "outside"
    outside.mkdir()

    def raced(*args, **kwargs):
        path.parent.rename(path.parent.with_name("saved"))
        path.parent.symlink_to(outside, target_is_directory=True)
        return replace(*args, **kwargs)

    monkeypatch.setattr(tool, "_replace_checked", raced)
    with pytest.raises(tool.CheckpointError, match="Symlink"):
        restore(case)
    assert not list(outside.iterdir())


def test_cli_json_and_restore_requires_explicit_arguments(case, capsys):
    common = ["--checkpoint", str(case["checkpoint"]), "--workspace", str(case["workspace"])]
    assert tool.main(common + ["--verify", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["action"] == "verify"
    assert tool.main(common + ["--restore"]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]
    assert tool.main(["--checkpoint", str(case["checkpoint"]), "--restore",
                      "--backup", str(case["backup"])]) == 1
    assert "explicit workspace" in json.loads(capsys.readouterr().out)["error"]
    assert tool.main(common + ["--restore", "--dry-run", "--backup", str(case["backup"])]) == 0
    assert not json.loads(capsys.readouterr().out)["restored"]
    assert not case["backup"].exists()


def test_cli_default_workspace_outside_payload_only(case, monkeypatch, capsys):
    monkeypatch.setattr(tool, "__file__", str(case["workspace"] / "codex_coding/src/v/tool.py"))
    assert tool.main(["--checkpoint", str(case["checkpoint"])]) == 0
    assert json.loads(capsys.readouterr().out)["workspace"] == str(case["workspace"])
    monkeypatch.setattr(tool, "__file__", str(case["checkpoint"] / "payload/codex_coding/src/v/tool.py"))
    assert tool.main(["--checkpoint", str(case["checkpoint"])]) == 1
    assert "explicit --workspace" in json.loads(capsys.readouterr().out)["error"]
    monkeypatch.setattr(tool, "__file__", str(case["checkpoint"] / "tools/tool.py"))
    assert tool.main(["--checkpoint", str(case["checkpoint"])]) == 1
    assert "explicit --workspace" in json.loads(capsys.readouterr().out)["error"]


def test_real_cli_subprocess_and_payload_copy(case):
    copied = case["checkpoint"] / "payload/tool.py"
    shutil.copyfile(tool.__file__, copied)
    result = subprocess.run([os.sys.executable, "-B", str(copied), "--checkpoint",
                             str(case["checkpoint"])], capture_output=True, text=True)
    assert result.returncode == 1
    assert not json.loads(result.stdout)["ok"]
    result = subprocess.run([os.sys.executable, "-B", str(copied), "--checkpoint",
                             str(case["checkpoint"]), "--workspace", str(case["workspace"])],
                            capture_output=True, text=True)
    assert result.returncode == 0 and json.loads(result.stdout)["verified"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
