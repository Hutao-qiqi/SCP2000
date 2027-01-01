"""Re-export the shared stratified Cox regression implementation for local survival-analysis scripts in the signaling-programs benchmark.

Loads the shared module dynamically via importlib so pan-cancer, per-cancer, and clinical-trial scripts share identical numerical solvers, convergence criteria, and concordance calculations, ensuring consistency and reproducibility across reported survival tables."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SHARED_DIR = Path(__file__).resolve().parents[3] / "_shared"
if str(_SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(_SHARED_DIR))

_TARGET = _SHARED_DIR / "fast_stratified_cox.py"
_SPEC = importlib.util.spec_from_file_location("_scp2000_shared_fast_stratified_cox", _TARGET)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load module spec from {_TARGET}")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

for _k, _v in vars(_MOD).items():
    if not _k.startswith("__"):
        globals()[_k] = _v
