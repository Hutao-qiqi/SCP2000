"""Compatibility re-export shim for Perturb-seq virtual phosphoproteomics decoding utilities.

Dynamically loads the Perturb-seq provenance decoding script and exposes its
construct aggregation, gemgroup batch-design, and readout calibration helpers in
this shared namespace. It maintains reproducible import interfaces for genetic
perturbation analyses linking CRISPR gene knockdowns to inferred downstream
protein phosphorylation responses.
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

_TARGET = _REPO_ROOT / "analyses/fig2_perturbation_feedback/perturbseq_decryptm/code/00_gpu_decode_perturbseq_provenance.py"
_SPEC = importlib.util.spec_from_file_location("_scp2000_shim_" + _TARGET.stem, _TARGET)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load module spec from {_TARGET}")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)

for _k, _v in vars(_MOD).items():
    if not _k.startswith("__"):
        globals()[_k] = _v
