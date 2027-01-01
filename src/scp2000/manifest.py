"""Locate and load the canonical SCP2000 model manifest JSON containing metadata and checksum specifications.

Resolves the manifest from an explicit argument, environment variable, source checkout configuration directory, or packaged wheel resource without mutating files. Centralizing this lookup guarantees consistent checkpoint verification and reproducible runtime configuration across standalone scripts and installed package deployments."""
from __future__ import annotations

from importlib import resources
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

MANIFEST_ENV_VAR = "SCP2000_MANIFEST_PATH"
_PACKAGED_MANIFEST_RELPATH = "data/model_manifest.json"


def get_repo_root() -> Path:
    """Locate the repository root when running from a source checkout."""
    return Path(__file__).resolve().parents[2]


def _load_json_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Model manifest not found at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_model_manifest(manifest_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load canonical SCP2000 model metadata and SHA-256 specifications.

    Resolution order:
      1. Explicit ``manifest_path`` argument.
      2. ``SCP2000_MANIFEST_PATH`` environment variable (if set).
      3. Repository checkout path ``<repo_root>/configs/model_manifest.json``.
      4. Packaged wheel resource ``scp2000/data/model_manifest.json``.
    """
    if manifest_path is not None:
        return _load_json_file(Path(manifest_path).expanduser())

    env_path = os.environ.get(MANIFEST_ENV_VAR, "").strip()
    if env_path:
        return _load_json_file(Path(env_path).expanduser())

    repo_manifest = get_repo_root() / "configs" / "model_manifest.json"
    if repo_manifest.is_file():
        return _load_json_file(repo_manifest)

    packaged = resources.files("scp2000").joinpath(_PACKAGED_MANIFEST_RELPATH)
    if packaged.is_file():
        return json.loads(packaged.read_text(encoding="utf-8"))

    raise FileNotFoundError(
        "Model manifest not found via explicit path, "
        f"{MANIFEST_ENV_VAR}, {repo_manifest}, or packaged resource "
        f"scp2000/{_PACKAGED_MANIFEST_RELPATH}"
    )
