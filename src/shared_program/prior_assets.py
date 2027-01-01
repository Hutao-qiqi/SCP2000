"""Stages the byte-pinned public human CORUM protein-complex dataset into the project workspace
intermediates directory for guarded training reads. It verifies exact file size and SHA-256
checksums, writes atomically under a file lock, and emits a pinned staging receipt. This
guarantees reproducible, tamper-evident access to curated protein-complex priors.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import stat
import tempfile

from .inventory import ROOT
from .sealing import (_need, call_guard, canonical_json, is_within, lexical_path,
                      resolve_workspace_path, sha256_bytes)


CORUM_SHA256 = "5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282"
CORUM_BYTES = 6268940
CORUM_RELATIVE = Path("01_data/pathway_prior/raw/corum/humanComplexes.txt")
PROGRAM_INTERMEDIATES_REL = Path("experiments/bulk/human_shared_program_20261123/intermediates")
CORUM_REPLICA_SUBPATH = Path("public_priors") / CORUM_SHA256 / "humanComplexes.txt"
CORUM_REPLICA_RELATIVE = PROGRAM_INTERMEDIATES_REL / CORUM_REPLICA_SUBPATH


def _resolve_workspace_root(workspace_root: Path | str | None = None) -> Path:
    if workspace_root is not None:
        return lexical_path(workspace_root)
    env_root = (
        os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
        or os.environ.get("SCP_ROOT", "").strip()
    )
    if env_root:
        return Path(env_root).expanduser().resolve()
    return ROOT


def _corum_replica_path(workspace_root: Path | str | None = None) -> Path:
    root = _resolve_workspace_root(workspace_root)
    default_candidate = root / CORUM_REPLICA_RELATIVE
    env_val = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if env_val:
        env_root = Path(env_val).expanduser()
        env_candidate = (
            (env_root / CORUM_REPLICA_SUBPATH)
            if env_root.is_absolute()
            else (root / env_root / CORUM_REPLICA_SUBPATH)
        )
        if env_candidate.exists():
            return env_candidate
        if default_candidate.exists():
            return default_candidate
        return env_candidate
    return default_candidate


def corum_origin(workspace_root: Path | str | None = None) -> dict:
    root = _resolve_workspace_root(workspace_root)
    origin_path = root / CORUM_RELATIVE
    return {
        "path": str(origin_path),
        "resolved_path": str(origin_path.resolve(strict=False)),
        "sha256": CORUM_SHA256,
        "bytes": CORUM_BYTES,
    }


def corum_source(workspace_root: Path | str | None = None) -> dict:
    return {
        "path": str(_corum_replica_path(workspace_root)),
        "sha256": CORUM_SHA256,
        "bytes": CORUM_BYTES,
    }


CORUM_ORIGIN = corum_origin()
CORUM_SOURCE = corum_source()


def corum_stage_record(workspace_root: Path | str | None = None) -> dict:
    """Return the canonical CORUM staging provenance record using workspace-relative paths."""
    root = _resolve_workspace_root(workspace_root)
    replica_path = _corum_replica_path(root)
    try:
        replica_rel = replica_path.relative_to(root).as_posix()
    except ValueError:
        replica_rel = CORUM_REPLICA_RELATIVE.as_posix()
    origin_rel = CORUM_RELATIVE.as_posix()
    return {
        "schema": "shared_program_public_corum_asset_v1",
        "taxon_id": 9606,
        "source_class": "public_human_corum_reference",
        "origin": {
            "path": origin_rel,
            "resolved_path": origin_rel,
            "sha256": CORUM_SHA256,
            "bytes": CORUM_BYTES,
        },
        "replica": {
            "path": replica_rel,
            "sha256": CORUM_SHA256,
            "bytes": CORUM_BYTES,
        },
    }


def corum_legacy_stage_record(workspace_root: Path | str | None = None) -> dict:
    """Return the pre-d40a80e CORUM staging provenance record using absolute paths."""
    root = _resolve_workspace_root(workspace_root)
    return {
        "schema": "shared_program_public_corum_asset_v1",
        "taxon_id": 9606,
        "source_class": "public_human_corum_reference",
        "origin": corum_origin(root),
        "replica": corum_source(root),
    }


def corum_accepted_stage_records(workspace_root: Path | str | None = None) -> tuple[dict, ...]:
    """Return accepted canonical CORUM staging records (workspace-relative and legacy absolute-path)."""
    root = _resolve_workspace_root(workspace_root)
    canonical = corum_stage_record(root)
    legacy = corum_legacy_stage_record(root)
    records = [canonical, legacy]
    lexical_origin = {
        "path": str(root / CORUM_RELATIVE),
        "resolved_path": str(root / CORUM_RELATIVE),
        "sha256": CORUM_SHA256,
        "bytes": CORUM_BYTES,
    }
    if lexical_origin != legacy["origin"]:
        records.append({**legacy, "origin": lexical_origin})
    seen = set()
    unique = []
    for record in records:
        digest = sha256_bytes(canonical_json(record))
        if digest not in seen:
            seen.add(digest)
            unique.append(record)
    return tuple(unique)


def corum_receipt_ref(workspace_root: Path | str | None = None) -> dict:
    content = canonical_json(corum_stage_record(workspace_root))
    replica_path = _corum_replica_path(workspace_root)
    return {
        "path": str(replica_path.with_name("source_receipt.json")),
        "sha256": sha256_bytes(content),
        "bytes": len(content),
    }


def corum_accepted_receipt_refs(workspace_root: Path | str | None = None) -> tuple[dict, ...]:
    """Return accepted CORUM staging receipt refs (workspace-relative first, then legacy absolute-path)."""
    receipt_path = str(_corum_replica_path(workspace_root).with_name("source_receipt.json"))
    refs = []
    for record in corum_accepted_stage_records(workspace_root):
        content = canonical_json(record)
        refs.append({
            "path": receipt_path,
            "sha256": sha256_bytes(content),
            "bytes": len(content),
        })
    return tuple(refs)


def _file_identity(value):
    return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _stable_file_bytes(path, size, digest, *, immutable=False):
    before = path.lstat()
    _need(stat.S_ISREG(before.st_mode), f"Expected a regular file, without symlinks: {path}")
    _need(before.st_size == size, f"Public CORUM asset byte count differs: {path}")
    if immutable:
        _need(before.st_nlink == 1, f"Public CORUM replica has an unexpected hard link: {path}")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        identity = _file_identity(os.fstat(stream.fileno()))
        _need(identity == _file_identity(before), f"Public CORUM asset changed before reading: {path}")
        content = stream.read(size + 1)
        _need(len(content) == size and sha256_bytes(content) == digest,
              f"Public CORUM asset SHA256 differs: {path}")
        _need(_file_identity(os.fstat(stream.fileno())) == identity == _file_identity(path.lstat()),
              f"Public CORUM asset changed while reading: {path}")
    return content


def _stable_receipt_bytes(path, accepted_refs, *, immutable=False):
    before = path.lstat()
    _need(stat.S_ISREG(before.st_mode), f"Expected a regular file, without symlinks: {path}")
    by_size = {}
    for ref in accepted_refs:
        by_size.setdefault(ref["bytes"], []).append(ref)
    _need(before.st_size in by_size, f"Public CORUM staging receipt byte count differs: {path}")
    if immutable:
        _need(before.st_nlink == 1, f"Public CORUM replica has an unexpected hard link: {path}")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        identity = _file_identity(os.fstat(stream.fileno()))
        _need(identity == _file_identity(before), f"Public CORUM asset changed before reading: {path}")
        content = stream.read(before.st_size + 1)
        digest = sha256_bytes(content)
        matched = next(
            (ref for ref in by_size.get(len(content), ()) if ref["sha256"] == digest),
            None,
        )
        _need(len(content) == before.st_size and matched is not None,
              f"Public CORUM staging receipt SHA256 differs: {path}")
        _need(_file_identity(os.fstat(stream.fileno())) == identity == _file_identity(path.lstat()),
              f"Public CORUM asset changed while reading: {path}")
    return content, matched


def _read_exact_origin(root, guard):
    origin_ref = corum_origin(root)
    original = lexical_path(origin_ref["path"])
    _need(is_within(original, root), "Public CORUM origin is outside its exact lexical source workspace")
    call_guard(guard, [original], required=True)
    resolved = original.resolve(strict=True)
    _need(resolved == lexical_path(origin_ref["resolved_path"]), "Public CORUM origin changed its observed physical path")
    call_guard(guard, [resolved], required=True)
    content = _stable_file_bytes(resolved, origin_ref["bytes"], origin_ref["sha256"])
    _need(original.resolve(strict=True) == resolved, "Public CORUM origin changed while staging")
    return content


def _publish_new(path, content):
    # Publish complete bytes without replacing any existing name.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".corum-stage-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fchmod(stream.fileno(), 0o444)
            os.fsync(stream.fileno())
            os.link(temporary, path, follow_symlinks=False)
        finally:
            temporary.unlink()


def stage_corum(verified, guard, *, allow_create=True):
    """Verify or create the one public source replica under the sealed layout."""
    receipt, manifest, training = (verified[name] for name in ("receipt", "manifest", "training_access"))
    root = lexical_path(training["workspace_root"])
    layout = training["workspace_layout"]
    _need(receipt.get("status") == "sealed" and receipt.get("m0_pass") is True
          and receipt.get("m1_authorized") is True and receipt.get("holdout_eval_authorized") is False
          and manifest.get("purpose") == "production"
          and receipt.get("seal_manifest_sha256") == sha256_bytes(canonical_json(manifest))
          and receipt.get("workspace_layout") == layout
          and receipt.get("workspace_layout_sha256") == sha256_bytes(canonical_json(layout)),
          "Staging public CORUM requires the verified production seal layout")
    origin_ref = corum_origin(root)
    source_ref = corum_source(root)
    _need(all(source_ref[key] == origin_ref[key] for key in ("sha256", "bytes")),
          "Public CORUM replica does not preserve the source identity")
    destination = lexical_path(source_ref["path"])
    stage_record = corum_stage_record(root)
    stage_receipt = corum_receipt_ref(root)
    receipt_path = lexical_path(stage_receipt["path"])

    for directory in (destination.parent.parent, destination.parent):
        call_guard(guard, [directory], required=True)
        physical = resolve_workspace_path(directory, root, layout=layout, strict=False)
        call_guard(guard, [physical], required=True)
        _need(not directory.is_symlink(), f"Public CORUM staging directory is a symlink: {directory}")
        if not directory.exists() and allow_create:
            directory.mkdir(exist_ok=True)
        _need(directory.is_dir(), f"Public CORUM staging directory is missing: {directory}")

    physical_directory = resolve_workspace_path(destination.parent, root, layout=layout)
    directory_fd = os.open(physical_directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        for path in (destination, receipt_path):
            call_guard(guard, [path], required=True)
            _need(not path.is_symlink(), f"Public CORUM staging file is a symlink: {path}")
            resolved = resolve_workspace_path(path, root, layout=layout, strict=False)
            _need(resolved == physical_directory / path.name, "Public CORUM staged path changed its physical identity")
            call_guard(guard, [resolved], required=True)
        replica = physical_directory / destination.name
        provenance = physical_directory / receipt_path.name
        data_exists, receipt_exists = replica.exists(), provenance.exists()
        matched_receipt = stage_receipt
        if receipt_exists:
            _, matched_receipt = _stable_receipt_bytes(
                provenance,
                corum_accepted_receipt_refs(root),
                immutable=True,
            )
        if data_exists:
            _stable_file_bytes(replica, source_ref["bytes"], source_ref["sha256"], immutable=True)
        if not (data_exists and receipt_exists):
            _need(allow_create, "A complete staged public CORUM replica and source receipt are required")
            public_bytes = _read_exact_origin(root, guard)
            if not data_exists:
                _publish_new(replica, public_bytes)
                _stable_file_bytes(replica, source_ref["bytes"], source_ref["sha256"], immutable=True)
            if not receipt_exists:
                _publish_new(provenance, canonical_json(stage_record))
                _stable_file_bytes(provenance, stage_receipt["bytes"], stage_receipt["sha256"], immutable=True)
            os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return {"status": "reused" if data_exists and receipt_exists else "created", "replica": source_ref.copy(),
            "staging_receipt": matched_receipt}


def main():
    from .functional_launch import load_controls, validate_m0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True)
    parser.add_argument("--control-sha256", required=True)
    arguments = parser.parse_args()
    control = load_controls(arguments.control, arguments.control_sha256)
    if control["stage"] == "aggregate":
        print(json.dumps({"status": "not_requested", "assets": 0}))
        return 0
    _, _, _, guard, verified = validate_m0(control["m0_receipt"])
    result = stage_corum(verified, guard, allow_create=control["stage"] == "prepare")
    print(json.dumps({**result, "assets": 1}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
