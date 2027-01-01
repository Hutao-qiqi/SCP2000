"""Re-exports the atlas shard GPU decoder engine and command-line entry point that generate uncentered phosphosite and enzyme activity matrices from the frozen ensemble checkpoint. Providing this shared import path enables consistent, checksum-verified inference across pan-tissue bulk, single-cell, and spatial transcriptomics cohort shards."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
_SHARED_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_SHARED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_TARGET = _REPO_ROOT / "analyses/fig1_atlas_benchmarks/pan_tissue_atlas/code/00b_run_atlas_v2_shard.py"
_SPEC = importlib.util.spec_from_file_location("_scp2000_shim_" + _TARGET.stem, _TARGET)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load module spec from {_TARGET}")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

for _k, _v in vars(_MOD).items():
    if not _k.startswith("__"):
        globals()[_k] = _v

if __name__ == "__main__" and hasattr(_MOD, "main"):
    raise SystemExit(_MOD.main())
