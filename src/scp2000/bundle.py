"""Resolve file paths and verify SHA-256 digests for frozen ensemble checkpoints and companion inference assets.

Searches CLI overrides, environment variables, and default workspace locations, validates non-empty binaries against manifest or caller-supplied checksums, and raises explicit errors on mismatch. This enforces bit-level artifact integrity and reproducible phosphoproteome inference across compute environments."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Mapping, Optional, Union

from .manifest import load_model_manifest

DEFAULT_BUNDLE_FLAT = Path("scp2000_frozen_ensemble.pt")
DEFAULT_BUNDLE_REL = Path("weights/scp2000_frozen_ensemble.pt")
LEGACY_BUNDLE_FLAT = Path("FROZEN_V2_RELEASE_BUNDLE.pt")
LEGACY_BUNDLE_REL = Path("weights/FROZEN_V2_RELEASE_BUNDLE.pt")
DEFAULT_ASSETS_FLAT = Path("scp2000_inference_assets.npz")
DEFAULT_ASSETS_REL = Path("weights/scp2000_inference_assets.npz")
DEFAULT_BUNDLE_SHA256 = "091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"
DEFAULT_ASSETS_SHA256 = "8c6d77311ede839252c901fa7e5137057286c3b7e9d4c51fd3d7dd05180750df"
DEFAULT_PHOENIX_FLOW_SHA256 = "48f1b43e87e660ab74ee7474f5575ef131800f75b5ee07fd3673be08db29c6a0"
_CHUNK_BYTES = 4 * 1024 * 1024


class BundleVerificationError(ValueError):
    """Raised when a checkpoint checksum does not match."""


def _resolve_explicit_path(
    raw_path: Union[str, Path],
    eff_root: Path,
    *,
    explicit_root_supplied: bool,
) -> Path:
    """Resolve an explicit user/env path, preferring an existing CWD-relative path before SCP2000_DATA_ROOT."""
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return p
    if not explicit_root_supplied:
        if p.exists():
            return p
        return eff_root / p
    cand_root = eff_root / p
    if cand_root.exists():
        return cand_root
    if p.exists():
        return p
    return cand_root


def resolve_bundle_path(
    cli_bundle: Optional[Union[str, Path]] = None,
    *,
    root: Optional[Union[str, Path]] = None,
    base_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve checkpoint path from CLI flag, environment variable, or local directory."""
    explicit_root = root is not None or base_root is not None
    eff_root = Path(root or base_root or os.environ.get("SCP2000_DATA_ROOT", "."))
    if cli_bundle is not None and str(cli_bundle).strip():
        return _resolve_explicit_path(cli_bundle, eff_root, explicit_root_supplied=explicit_root)

    env_val = os.environ.get("SCP2000_BUNDLE_PATH", "").strip()
    if env_val:
        return _resolve_explicit_path(env_val, eff_root, explicit_root_supplied=explicit_root)

    for rel_cand in (DEFAULT_BUNDLE_FLAT, DEFAULT_BUNDLE_REL, LEGACY_BUNDLE_FLAT, LEGACY_BUNDLE_REL):
        cand = eff_root / rel_cand
        if cand.is_file():
            return cand
    return eff_root / DEFAULT_BUNDLE_REL


def resolve_assets_path(
    cli_assets: Optional[Union[str, Path]] = None,
    *,
    bundle_path: Optional[Union[str, Path]] = None,
    root: Optional[Union[str, Path]] = None,
    base_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve companion static inference assets (`scp2000_inference_assets.npz`)."""
    explicit_root = root is not None or base_root is not None
    eff_root = Path(root or base_root or os.environ.get("SCP2000_DATA_ROOT", "."))
    if cli_assets is not None and str(cli_assets).strip():
        return _resolve_explicit_path(cli_assets, eff_root, explicit_root_supplied=explicit_root)

    env_val = os.environ.get("SCP2000_ASSETS_PATH", "").strip()
    if env_val:
        return _resolve_explicit_path(env_val, eff_root, explicit_root_supplied=explicit_root)

    if bundle_path is not None and str(bundle_path).strip():
        resolved_b = _resolve_explicit_path(bundle_path, eff_root, explicit_root_supplied=explicit_root)
        sib = resolved_b.resolve().parent / DEFAULT_ASSETS_FLAT.name
        if sib.is_file():
            return sib

    env_bundle = os.environ.get("SCP2000_BUNDLE_PATH", "").strip()
    if env_bundle:
        resolved_env_b = _resolve_explicit_path(env_bundle, eff_root, explicit_root_supplied=explicit_root)
        sib_env = resolved_env_b.resolve().parent / DEFAULT_ASSETS_FLAT.name
        if sib_env.is_file():
            return sib_env

    flat_cand = eff_root / DEFAULT_ASSETS_FLAT
    if flat_cand.is_file():
        return flat_cand
    rel_cand = eff_root / DEFAULT_ASSETS_REL
    if rel_cand.is_file():
        return rel_cand

    if bundle_path is not None and str(bundle_path).strip():
        resolved_b = _resolve_explicit_path(bundle_path, eff_root, explicit_root_supplied=explicit_root)
        return resolved_b.resolve().parent / DEFAULT_ASSETS_FLAT.name
    return rel_cand


def get_expected_assets_sha256(expected_sha256: Optional[str] = None) -> str:
    """Resolve expected SHA-256 digest for `scp2000_inference_assets.npz`."""
    if expected_sha256 is not None:
        cand = str(expected_sha256).strip().lower()
        if not cand:
            raise ValueError("expected_assets_sha256 must be a non-empty SHA-256 hex digest.")
        return cand

    env_sha = os.environ.get("SCP2000_ASSETS_SHA256", "").strip().lower()
    if env_sha:
        return env_sha

    try:
        manifest = load_model_manifest()
    except FileNotFoundError:
        manifest = {}
    for section, key in (("inference_assets", "sha256"), ("assets", "sha256"), ("checkpoint", "assets_sha256")):
        sec = manifest.get(section)
        if isinstance(sec, Mapping):
            val = str(sec.get(key, "") or "").strip().lower()
            if val:
                return val
    return DEFAULT_ASSETS_SHA256


def compute_sha256(file_path: Union[str, Path]) -> str:
    """Compute SHA-256 hex digest of a file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")
    if path.stat().st_size == 0:
        raise BundleVerificationError(f"Checkpoint file is empty: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def _get_expected_bundle_sha256(expected_sha256: Optional[str] = None) -> str:
    if expected_sha256 is not None and str(expected_sha256).strip():
        return str(expected_sha256).strip().lower()
    env_sha = os.environ.get("SCP2000_BUNDLE_SHA256", "").strip().lower()
    if env_sha:
        return env_sha
    try:
        manifest = load_model_manifest()
    except FileNotFoundError:
        manifest = {}
    ckpt = manifest.get("checkpoint")
    if isinstance(ckpt, Mapping):
        val = str(ckpt.get("sha256", "") or "").strip().lower()
        if val:
            return val
    return DEFAULT_BUNDLE_SHA256


def verify_bundle_sha256(
    bundle_path: Union[str, Path],
    expected_sha256: Optional[str] = None,
) -> str:
    """Verify checkpoint SHA-256 against expected digest."""
    exp = _get_expected_bundle_sha256(expected_sha256)
    actual = compute_sha256(bundle_path)
    if actual != exp:
        raise BundleVerificationError(f"SHA-256 mismatch for {bundle_path}: expected {exp}, got {actual}")
    return actual


def verify_assets_sha256(
    assets_path: Union[str, Path],
    expected_sha256: Optional[str] = None,
) -> str:
    """Verify companion inference assets SHA-256 against manifest or explicit digest."""
    exp = get_expected_assets_sha256(expected_sha256)
    return verify_bundle_sha256(assets_path, expected_sha256=exp)
