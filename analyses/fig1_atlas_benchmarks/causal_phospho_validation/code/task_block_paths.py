"""Run-local paths for the causal validation stages."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[4]


def validate_path(path: Path | str | None, workspace: Path | str) -> Path:
    supplied = os.environ.get("REPRO_OUT_DIR", "").strip()
    if not path and not supplied:
        raise ValueError("Pass --out-dir or set REPRO_OUT_DIR to an isolated run directory")
    raw_target = path if path is not None else supplied
    root = Path(raw_target).expanduser().resolve()
    ws = Path(workspace).expanduser().resolve()
    if supplied and root != Path(supplied).expanduser().resolve():
        raise ValueError("--out-dir and REPRO_OUT_DIR must agree")

    forbidden = [
        (ws / "experiments/bulk").resolve(),
        (ws / "release").resolve(),
    ]
    for bad in forbidden:
        if root == bad or bad in root.parents:
            raise ValueError(f"Refusing canonical archive directory as mutable output: {root}")

    allowed = [
        (ws / "tmp").resolve(),
        (ws / "experiments/expert_runs").resolve(),
        (REPO_ROOT / "outputs").resolve(),
        Path(tempfile.gettempdir()).resolve(),
    ]
    override = os.environ.get("SLURM_TMPDIR", "").strip()
    if override:
        allowed.append(Path(override).expanduser().resolve())
    if not any(d in root.parents for d in allowed):
        raise ValueError(f"Use a new project tmp, expert_runs, outputs, or system temp directory: {root}")
    return root


def run_root(path: Path | str | None, workspace: Path | str, *, fresh: bool = False) -> Path:
    root = validate_path(path, workspace)
    if fresh:
        root.mkdir(parents=True, exist_ok=True)
        # Imported plotting helpers may create these two empty directories.
        if any(
            x.name not in {"tables", "figures"}
            or x.is_symlink()
            or not x.is_dir()
            or any(x.iterdir())
            for x in root.iterdir()
        ):
            raise FileExistsError(f"Output directory must be empty: {root}")
        (root / ".module21").touch(exist_ok=False)
    elif not (root / ".module21").is_file():
        raise ValueError(f"Missing module 21 run marker in {root}")
    for directory in ("tables", "site_level", "metrics.json", "figures", "scripts"):
        sub = root / directory
        if sub.is_symlink() or (sub.is_dir() and any(p.is_symlink() for p in sub.iterdir())):
            raise ValueError(f"Refusing linked output: {sub}")
    return root
