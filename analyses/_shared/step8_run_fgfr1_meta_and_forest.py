"""Compatibility re-export shim for FGFR1 meta-analysis and survival-modeling utilities.

Dynamically loads the renal-cell-carcinoma bypass meta-analysis script and
exports its DerSimonian-Laird random-effects, Cox regression, and odds-ratio
helpers into this shared namespace. It preserves reproducible imports for
cross-cohort analyses testing FGFR1 signaling bypass during anti-VEGF targeted
therapy.
"""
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

_TARGET = _REPO_ROOT / "analyses/fig7_target_discordance/ccrcc_fgfr1_vegf_bypass/code/02_step8_run_fgfr1_meta_and_forest.py"
_SPEC = importlib.util.spec_from_file_location("_scp2000_shim_" + _TARGET.stem, _TARGET)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load module spec from {_TARGET}")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

for _k, _v in vars(_MOD).items():
    if not _k.startswith("__"):
        globals()[_k] = _v
