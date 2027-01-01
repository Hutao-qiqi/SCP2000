"""Model bundle path resolution and cryptographic SHA-256 integrity verification utilities.

Resolves the active frozen SCP2000 checkpoint from command-line arguments,
environment variables, or standard workspace locations, computes streaming
SHA-256 digests, and enforces constant-time fail-closed verification against the
expected digest. These safeguards guarantee artifact provenance and exact
reproducibility across inference and benchmarking workflows.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
from typing import Optional, Union

DEFAULT_BUNDLE_FLAT = Path("scp2000_frozen_ensemble.pt")
DEFAULT_BUNDLE_REL = Path("weights/scp2000_frozen_ensemble.pt")
DEFAULT_BUNDLE_SHA256 = "091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"
_SHA256_CHUNK_BYTES = 4 * 1024 * 1024


def _default_root() -> Path:
    for key in ("SCP2000_DATA_ROOT", "SCP2000_RAW_COHORTS_ROOT"):
        val = os.environ.get(key, "").strip()
        if val:
            return Path(val).expanduser().resolve()
    return Path.cwd().resolve()


def resolve_bundle_path(
    cli_bundle: Optional[Union[str, Path]] = None,
    *,
    root: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve the active model bundle path: --bundle > $SCP2000_BUNDLE_PATH > ./scp2000_frozen_ensemble.pt > ./weights/scp2000_frozen_ensemble.pt."""
    base_root = Path(root).expanduser() if root is not None else _default_root()
    if cli_bundle is not None and str(cli_bundle).strip():
        p = Path(cli_bundle).expanduser()
        return p if p.is_absolute() else (base_root / p)

    env_val = os.environ.get("SCP2000_BUNDLE_PATH", "").strip()
    if env_val:
        p = Path(env_val).expanduser()
        return p if p.is_absolute() else (base_root / p)

    flat_p = base_root / DEFAULT_BUNDLE_FLAT
    if flat_p.is_file():
        return flat_p
    return base_root / DEFAULT_BUNDLE_REL


def compute_bundle_sha256(bundle_path: Union[str, Path]) -> str:
    """Compute the full 64-character lowercase SHA-256 hex digest of a bundle file."""
    path = Path(bundle_path)
    if not path.is_file():
        raise FileNotFoundError(f"Bundle file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Bundle file is empty (0 bytes): {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def verify_active_bundle_sha256(
    bundle_path: Union[str, Path],
    expected_sha256: Optional[str] = None,
    *,
    root: Optional[Union[str, Path]] = None,
) -> str:
    """Strictly verify bundle SHA-256 fail-closed."""
    _ = root
    path = Path(bundle_path)
    expected = (
        str(expected_sha256).strip().lower()
        if expected_sha256 is not None and str(expected_sha256).strip()
        else os.environ.get("SCP2000_BUNDLE_SHA256", DEFAULT_BUNDLE_SHA256).strip().lower()
    )
    sibling_manifest = path.parent / "FROZEN_V2_RELEASE_MANIFEST.json"
    if not expected and sibling_manifest.is_file():
        man = json.loads(sibling_manifest.read_text(encoding="utf-8"))
        expected = str(man.get("frozen_bundle_sha256", DEFAULT_BUNDLE_SHA256)).strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError(f"Expected bundle SHA-256 must be 64 hex chars, got: {expected!r}")
    actual = compute_bundle_sha256(path)
    if not hmac.compare_digest(actual, expected):
        raise ValueError(f"Bundle SHA-256 mismatch for {path}: expected={expected}, actual={actual}")
    return actual
