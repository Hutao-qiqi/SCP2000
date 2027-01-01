"""Discover workspace registration and metadata path records for the human program.

Inspects directory namespaces up to bounded depth and entry limits while
excluding rodent, validation, and unrelated cohorts, computes file digests for
guard verification, and reports package metadata status without opening patient
expression, protein, or post-translational modification arrays. Supports
explicitly scoped sealing requests while preserving strict data isolation.
"""
from __future__ import annotations
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from types import SimpleNamespace


def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


def _workspace_cli() -> str:
    return shutil.which("workspace") or "/usr/local/bin/workspace"


ROOT = _scp2000_raw_cohorts_root()
GUARD_SOURCE_PATH = "src/shared_program/final_release_guard.py"
MAX_CATALOGUE_BYTES = 64 * 1024 * 1024
MAX_ENTRIES = 40000
MAX_DEPTH = 7
MAX_CANDIDATES = 1500
DATASET_PATTERN = re.compile(r"pxd0(?:68672|70680)|cptac.{0,24}nat|nat.{0,24}cptac|(?:^|[/_-])nat(?:[/_.-]|$)", re.I)
PACKAGE_PATTERN = re.compile(r"shared.?program|human.{0,24}(?:architect|program)|scp2000.{0,24}(?:v2|architect)|v2.{0,24}(?:human|scp2000)", re.I)
EXCLUDED = re.compile(r"motrpac|(?:^|[_-])rat(?:s|[_-]|$)|mouse|mus_musculus|rattus|10116|VAL|val793|new_sealed_val", re.I)
STATIC_NAMES = frozenset(("SITE_CONTEXT.npz", "MASKED_LLR.npz", "site_evidence_v1.npz", "STRUCTURE_CONTINUOUS_v1.npz", "residues.f16", "proteins.tsv"))
METADATA_SUFFIXES = frozenset((".json", ".tsv", ".csv", ".md", ".txt", ".yaml", ".yml"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_guard_source_path() -> Path:
    candidate = ROOT / GUARD_SOURCE_PATH
    if candidate.is_file():
        return candidate.resolve()
    return Path(__file__).resolve().with_name("final_release_guard.py")


def load_guard(expected_sha256: str | None = None):
    from .audit import CONTRACT, _load_original_guard

    path = _resolve_guard_source_path()
    if not path.is_file():
        raise FileNotFoundError(f"Holdout guard source file not found: {path}")
    expected = (
        str(CONTRACT["guard_source_sha256"]).strip().lower()
        if expected_sha256 is None
        else str(expected_sha256).strip().lower()
    )
    guard_fn = _load_original_guard(expected, guard_path=path)
    actual_sha = sha256_file(path)
    if expected and actual_sha != expected:
        raise ValueError(f"Holdout guard SHA-256 mismatch for {path}: expected {expected}, got {actual_sha}")
    guard_module = SimpleNamespace(
        assert_no_val_access=guard_fn,
        guard_source_path=str(path),
        guard_source_sha256=actual_sha,
    )
    return guard_module, {"path": str(path), "sha256": actual_sha}


def path_metadata(path: Path) -> dict:
    """Inspect the namespace only; do not open the named file."""
    result = {"path": str(path), "exists": path.exists(), "symlink": path.is_symlink()}
    if result["exists"]:
        stat = path.stat()
        result.update(is_directory=path.is_dir(), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    return result


def discover_paths(root: Path) -> dict:
    entries = 0
    candidates = []
    feature_paths = []
    omitted = 0
    truncated = False
    truncated_roots = []
    for relative in ("01_data", "experiments/bulk"):
        start = root / relative
        if not start.is_dir():
            continue
        stack = deque([(start, 0)])
        root_entries = 0
        root_truncated = False
        while stack:
            parent, depth = stack.popleft()
            try:
                children = sorted(parent.iterdir(), key=lambda p: p.name)
            except (PermissionError, OSError):
                continue
            for path in children:
                entries += 1
                root_entries += 1
                if root_entries > MAX_ENTRIES:
                    root_truncated = True
                    break
                if EXCLUDED.search(path.name):
                    omitted += 1
                    continue
                relative_path = path.relative_to(root).as_posix()
                is_directory = path.is_dir()
                is_link = path.is_symlink()
                if is_directory and not is_link and depth < MAX_DEPTH:
                    stack.append((path, depth + 1))
                if relative == "01_data" and DATASET_PATTERN.search(relative_path):
                    if is_directory or path.suffix.lower() in METADATA_SUFFIXES:
                        candidates.append({**path_metadata(path), "content_opened": False,
                                           "read_approved_by_inventory": False})
                elif relative == "experiments/bulk" and path.name in STATIC_NAMES:
                    feature_paths.append({**path_metadata(path), "content_opened": False})
                if (relative == "01_data" and len(candidates) >= MAX_CANDIDATES) or (relative == "experiments/bulk" and len(feature_paths) >= MAX_CANDIDATES):
                    root_truncated = True
                    break
            if root_truncated:
                break
        if root_truncated:
            truncated = True
            truncated_roots.append(relative)
    return {"namespace_entries_examined": entries, "excluded_entries": omitted,
            "truncated": truncated, "candidate_identity_paths": candidates,
            "truncated_roots": truncated_roots,
            "candidate_static_paths": feature_paths, "directory_symlinks_followed": False,
            "candidate_file_contents_opened": 0}


def package_status(out: Path) -> dict:
    command = [_workspace_cli(), "package", "status", "--json"]
    stdout, stderr = out / "package_catalogue.stdout.json", out / "package_catalogue.stderr.txt"
    result = {"command": command, "candidates": [], "registration_changed": False}
    try:
        with stdout.open("xb") as so, stderr.open("xb") as se:
            completed = subprocess.run(command, cwd=ROOT, stdout=so, stderr=se, timeout=60, check=False)
        result.update(returncode=completed.returncode,
                      stdout={"path": str(stdout), "bytes": stdout.stat().st_size,
                              "sha256": sha256_file(stdout)},
                      stderr_excerpt=stderr.read_bytes()[:8000].decode("utf-8", errors="replace"))
        if completed.returncode:
            raise RuntimeError("Official package status failed")
        if stdout.stat().st_size > MAX_CATALOGUE_BYTES:
            raise ValueError("Official catalogue exceeds the metadata limit")
        catalogue = json.loads(stdout.read_text())
        packages = catalogue["packages"]
        if not isinstance(packages, list) or catalogue["package_count"] != len(packages):
            raise ValueError("Official package population is inconsistent")
        result["package_count"] = len(packages)
        for package in packages:
            searchable = json.dumps({key: package.get(key) for key in
                                     ("package_id", "purpose", "title", "topic", "code", "outputs")},
                                    ensure_ascii=False)
            if PACKAGE_PATTERN.search(searchable):
                result["candidates"].append({key: package.get(key) for key in
                                             ("package_id", "purpose", "status", "nature", "topic",
                                              "code", "inputs", "outputs", "management")})
        result.update(status="completed", scope_certified=False)
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    if request.get("schema") != "human_program_metadata_request_v1" or request.get("phase") != "m0_metadata":
        raise ValueError("This command only accepts an M0 metadata inventory request")
    if request.get("taxon_id") != 9606 or request.get("allowed_seeds") != [1, 2, 3]:
        raise ValueError("Human-only identity or permitted seeds differ")
    guard, guard_identity = load_guard()
    guard.assert_no_val_access([str(ROOT), str(args.out)], [])
    args.out.mkdir(parents=True, exist_ok=False)
    documents = {}
    for relative in ("README.md", "00_planning/workspace_governance/workspace_policy.json"):
        path = ROOT / relative
        guard.assert_no_val_access([str(path)], [])
        entry = path_metadata(path)
        if path.is_file() and path.stat().st_size <= 256 * 1024:
            entry["sha256"] = sha256_file(path)
            if path.suffix == ".json":
                entry["write_mode"] = json.loads(path.read_text()).get("write_mode")
        documents[relative] = entry
    known_static = []
    for source in request.get("known_static_assets", []):
        path = ROOT / source["relative_path"]
        if path.is_absolute() and not source["relative_path"].startswith("/") and ".." not in Path(source["relative_path"]).parts:
            guard.assert_no_val_access([str(path)], [])
            known_static.append({**source, **path_metadata(path), "content_opened": False,
                                 "declared_sha_independently_rechecked": False})
        else:
            raise ValueError("A known static path escaped the canonical project")
    receipt = {
        "schema": "human_program_metadata_inventory_v1", "phase": "m0_metadata",
        "status": "completed", "m0_pass": False, "m1_authorized": False,
        "design_commit": request["design_commit"], "design_sha256": request["design_sha256"],
        "brief_sha256": request["brief_sha256"], "request_sha256": sha256_file(args.request),
        "code_commit": os.environ.get("GITHUB_SHA"), "workflow_run_id": os.environ.get("GITHUB_RUN_ID"),
        "guard": guard_identity, "governance_metadata": documents,
        "known_static_assets": known_static, "official_package_status": package_status(args.out),
        "source_path_inventory": discover_paths(ROOT),
        "patient_numeric_files_opened": 0, "assay_target_values_read": 0,
        "historical_val_arrays_opened": 0, "sealed_arrays_opened": 0,
        "training_performed": False, "prediction_performed": False, "registration_changed": False,
    }
    destination = args.out / "metadata_inventory.json"
    raw = (json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("Metadata inventory exceeds its publication bound")
    destination.write_bytes(raw)
    print(json.dumps({"receipt": str(destination), "sha256": hashlib.sha256(raw).hexdigest(),
                      "bytes": len(raw), "package_query_status": receipt["official_package_status"]["status"],
                      "source_paths": len(receipt["source_path_inventory"]["candidate_identity_paths"]),
                      "m0_pass": False, "m1_authorized": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
