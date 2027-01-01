"""Configure deterministic float32 execution and store immutable training-split calibration scalars for SCP2000 inference.

Disables TF32 acceleration, caps numerical thread pools, fixes Python, NumPy, and PyTorch random seeds, and records frozen variance, scaling, shrinkage, and cohort-size constants. Together these settings ensure reproducible, numerically consistent predictions of phosphorylation states and kinase activity."""
from __future__ import annotations

from dataclasses import dataclass
import os
import random
import numpy as np
import torch


def configure_deterministic_float32(seed: int = 20261128, max_threads: int = 8) -> None:
    """Set float32 defaults and random seeds."""
    for env_key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_key, str(max_threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)
    if hasattr(os, "sched_getaffinity"):
        n_cpu = min(max_threads, max(1, len(os.sched_getaffinity(0))))
    else:
        n_cpu = max(1, min(max_threads, os.cpu_count() or 4))
    torch.set_num_threads(n_cpu)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class BundleCalibrationParams:
    """Calibration scalars fitted on the training/development split."""

    fit_f0_within_sd: float = 0.20493
    f0_var_cap: float = 2.96573
    alpha_ext: float = 0.09174
    alpha_dw: float = 0.58068
    alpha_rtk: float = 0.0
    gamma_nn_dsh: float = 1.0
    gamma_nn_dw: float = 0.8346
    rtk_sh_scale: float = 0.25
    sd_floor: float = 0.05
    ref_sd_min: float = 1e-4
    min_valid_cols: int = 64
    eb_prior_n: float = 8.0
    min_cohort_n: int = 6
