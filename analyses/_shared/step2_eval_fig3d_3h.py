"""Compatibility re-export shim for intra-genotype clinical trial stratification utilities.

Dynamically loads the clinical stratification evaluation module and exposes its
analysis routines in this shared namespace. It provides stable import paths for
downstream clinical-outcome workflows assessing whether inferred phosphoproteomic
signaling states refine therapeutic response prediction among patients sharing
the same driver genotype.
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

_TARGET = _REPO_ROOT / "analyses/fig6_clinical_trials/intra_genotype_rct_stratification/code/step2_eval_fig3d_3h.py"
_SPEC = importlib.util.spec_from_file_location("_scp2000_shim_" + _TARGET.stem, _TARGET)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load module spec from {_TARGET}")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

for _k, _v in vars(_MOD).items():
    if not _k.startswith("__"):
        globals()[_k] = _v
