"""Compute read-only structural diagnostics and orthogonal three-seed factor alignment metrics on shared-program phosphoproteome model outputs.

Evaluates singular-value common-mode dominance, parent-level mean energy fractions, spectral-entropy effective rank of latent program factors, and training-fitted Procrustes sign consistency across random seeds. These diagnostics detect representation collapse, batch-driven drift, and instability in learned phosphorylation signaling programs."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
from pathlib import Path
try:
    from .soft_checks import check as soft_check
except ImportError:  # module loaded by file path, outside the package
    import importlib.util as _soft_util
    _soft_spec = _soft_util.spec_from_file_location("shared_program_soft_checks",
                                                    Path(__file__).with_name("soft_checks.py"))
    _soft_mod = _soft_util.module_from_spec(_soft_spec)
    _soft_spec.loader.exec_module(_soft_mod)
    soft_check = _soft_mod.check


PROGRAM_WIDTH = 64
REFERENCE_EFFECTIVE_RANK = 16.4
ENSEMBLE_SEEDS = (1, 2, 3)


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def matrix(value, label, *, width=None):
    result = np.asarray(array(value), dtype=np.float64)
    if (result.ndim != 2 or not all(result.shape)
            or (width is not None and result.shape[1] != width)):
        raise ValueError(f"{label} must be a nonempty matrix on its declared axis")
    nonfinite = int((~np.isfinite(result)).sum())
    soft_check(f"diagnostics.finite.{label}", nonfinite == 0, value=nonfinite, detail="non-finite entries")
    return result


def common_mode_sensors(value, parent_ids):
    """Measure the uncentered matrix on the supplied sample and site support."""
    value = matrix(value, "Dynamic output")
    parents = array(parent_ids)
    if parents.shape != (value.shape[1],) or parents.dtype.kind not in "iuUS":
        raise ValueError("Parent IDs must identify every scored site")
    groups, inverse, counts = np.unique(parents, return_inverse=True, return_counts=True)
    info = {"sample_rows": value.shape[0], "scored_sites": value.shape[1], "parent_groups": len(groups)}
    if not np.isfinite(value).all():
        return info | {"status": "nonfinite", "sv1_energy_fraction": float("nan"),
                       "sv1_majority_sign_fraction": float("nan"),
                       "parent_mean_energy_fraction": float("nan")}
    scale = np.abs(value).max()
    if scale == 0:
        return info | {"status": "inactive", "sv1_energy_fraction": None,
                       "sv1_majority_sign_fraction": None, "parent_mean_energy_fraction": None}

    scaled = value / scale
    total = float(np.einsum("ij,ij->", scaled, scaled))
    if not np.isfinite(total) or total <= 0.0:
        return info | {"status": "nonfinite", "sv1_energy_fraction": float("nan"),
                       "sv1_majority_sign_fraction": float("nan"),
                       "parent_mean_energy_fraction": float("nan")}
    try:
        _, singular, right = np.linalg.svd(scaled, full_matrices=False)
    except np.linalg.LinAlgError:
        return info | {"status": "nonfinite", "sv1_energy_fraction": float("nan"),
                       "sv1_majority_sign_fraction": float("nan"),
                       "parent_mean_energy_fraction": float("nan")}
    top = right[0]
    majority = max(np.count_nonzero(top > 0), np.count_nonzero(top < 0))
    parent_sums = np.zeros((len(groups), scaled.shape[0]), dtype=np.float64)
    np.add.at(parent_sums, inverse, scaled.T)
    parent_energy = np.sum(np.square(parent_sums) / counts[:, None])
    return info | {"status": "measured", "sv1_energy_fraction": float((singular[0] ** 2) / total),
                   "sv1_majority_sign_fraction": float(majority / len(top)),
                   "parent_mean_energy_fraction": float(parent_energy / total)}


def spectral_entropy_rank(value, *, retain_spectrum=False):
    """Compute exp(entropy(s / sum(s))); an all-zero branch has no spectrum."""
    value = matrix(value, "K=64 program factor", width=PROGRAM_WIDTH)
    live_columns = int(np.count_nonzero(np.any(value != 0, axis=0)))
    info = {"rows": value.shape[0], "program_width": PROGRAM_WIDTH, "nonzero_columns": live_columns}
    if not np.isfinite(value).all():
        if retain_spectrum:
            info["normalized_singular_values"] = []
        return info | {"status": "nonfinite", "effective_rank": float("nan"), "numerical_rank": 0}
    scale = np.abs(value).max()
    if scale == 0:
        if retain_spectrum:
            info["normalized_singular_values"] = [0.0] * min(value.shape)
        return info | {"status": "inactive", "effective_rank": None, "numerical_rank": 0}

    try:
        singular = np.linalg.svd(value / scale, compute_uv=False)
    except np.linalg.LinAlgError:
        if retain_spectrum:
            info["normalized_singular_values"] = []
        return info | {"status": "nonfinite", "effective_rank": float("nan"), "numerical_rank": 0}
    tolerance = singular[0] * max(value.shape) * np.finfo(singular.dtype).eps
    s_sum = float(singular.sum())
    if not np.isfinite(s_sum) or s_sum <= 0.0:
        if retain_spectrum:
            info["normalized_singular_values"] = []
        return info | {"status": "nonfinite", "effective_rank": float("nan"), "numerical_rank": 0}
    distribution = singular / s_sum
    weights = distribution[distribution > 0]
    rank = np.exp(-np.dot(weights, np.log(weights)))
    if retain_spectrum:
        info["normalized_singular_values"] = distribution.tolist()
    return info | {"status": "measured", "effective_rank": float(rank),
                   "numerical_rank": int(np.count_nonzero(singular > tolerance))}


def structural_diagnostics(D, Dcondition, parent_ids, *, Usteady, Lstatic, deltaU=None, stage="M1",
                           retain_spectrum=False):
    """Return observed metrics and explicitly defer the three-seed diagnostic."""
    dynamic = matrix(D, "D")
    conditional = matrix(Dcondition, "Dcondition")
    u_steady = matrix(Usteady, "Usteady", width=PROGRAM_WIDTH)
    l_static = matrix(Lstatic, "Lstatic", width=PROGRAM_WIDTH)
    delta_u = None if deltaU is None else matrix(deltaU, "deltaU", width=PROGRAM_WIDTH)
    if (dynamic.shape != conditional.shape or dynamic.shape != (len(u_steady), len(l_static))
            or (delta_u is not None and delta_u.shape != u_steady.shape)):
        raise ValueError("Output and K=64 factors disagree on the scored sample/site axes")
    if stage not in ("M1", "M2", "M3", "M4"):
        raise ValueError("Unknown structural diagnostic stage")
    return {
        "D": common_mode_sensors(dynamic, parent_ids),
        "Dcondition": common_mode_sensors(conditional, parent_ids),
        "effective_rank": {
            "weighting": "singular_values", "historical_reference": REFERENCE_EFFECTIVE_RANK,
            "reference_use": "context_only" if stage == "M1" else "whole_program_comparison",
            "Usteady": spectral_entropy_rank(u_steady, retain_spectrum=retain_spectrum),
            "Lstatic": spectral_entropy_rank(l_static, retain_spectrum=retain_spectrum),
            "deltaU": (spectral_entropy_rank(delta_u, retain_spectrum=retain_spectrum)
                       if delta_u is not None else {"status": "unavailable"}),
        },
        "three_seed_convergence": {"status": "not_due" if stage in ("M1", "M2") else "unavailable"},
    }


@dataclass(frozen=True)
class ProgramFactors:
    Usteady: np.ndarray
    Lstatic: np.ndarray
    deltaU: np.ndarray | None = None
    deltaL: np.ndarray | None = None

    def rotated(self, rotation):
        return ProgramFactors(self.Usteady @ rotation, self.Lstatic @ rotation,
                              None if self.deltaU is None else self.deltaU @ rotation,
                              None if self.deltaL is None else self.deltaL @ rotation)


def _checked_factors(factors):
    u_steady = matrix(factors.Usteady, "Usteady", width=PROGRAM_WIDTH)
    l_static = matrix(factors.Lstatic, "Lstatic", width=PROGRAM_WIDTH)
    delta_u = None if factors.deltaU is None else matrix(factors.deltaU, "deltaU", width=PROGRAM_WIDTH)
    delta_l = None if factors.deltaL is None else np.asarray(array(factors.deltaL), dtype=np.float64)
    if delta_u is not None and delta_u.shape != u_steady.shape:
        raise ValueError("deltaU must share the Usteady sample axis")
    if delta_l is not None and (delta_u is None or delta_l.shape != (len(u_steady), *l_static.shape) or not np.isfinite(delta_l).all()):
        raise ValueError("deltaL must be a finite AOI/sample by site by K=64 conditional loading")
    return ProgramFactors(u_steady, l_static, delta_u, delta_l)


def _axis_values(values, size, label):
    values = tuple(values)
    if len(values) != size or len(set(values)) != size:
        raise ValueError(f"{label} must identify every row exactly once")
    return values


def _scaled_cross(current, reference):
    if not (np.isfinite(current).all() and np.isfinite(reference).all()):
        return np.full((PROGRAM_WIDTH, PROGRAM_WIDTH), np.nan, dtype=np.float64)
    current_scale, reference_scale = np.linalg.norm(current), np.linalg.norm(reference)
    if not np.isfinite(current_scale) or not np.isfinite(reference_scale) or current_scale == 0 or reference_scale == 0:
        return np.zeros((PROGRAM_WIDTH, PROGRAM_WIDTH), dtype=np.float64)
    return (current / current_scale).T @ (reference / reference_scale)


def _sign_consistency(values):
    """Choose fixed regions by seed 1 magnitude, then compare all three signs."""
    signs = np.sign(values).reshape(len(ENSEMBLE_SEEDS), -1)
    size = signs.shape[1]
    order = np.argsort(np.abs(values[0]).ravel(), kind="stable")
    subsets = {"top_10_percent": order[-ceil(size * 0.10):], "bottom_50_percent": order[:ceil(size * 0.50)]}
    outcomes = {}
    for label, indices in subsets.items():
        observed = signs[:, indices]
        nonzero = np.all(observed != 0, axis=0)
        agree = nonzero & np.all(observed == observed[0], axis=0)
        outcomes[label] = {"entries": len(indices), "all_nonzero_entries": int(np.count_nonzero(nonzero)),
                           "same_sign_fraction": float(np.mean(agree))}
    return outcomes


def _matched_factors(seed_factors, sample_ids_by_seed, site_keys_by_seed):
    checked = {seed: _checked_factors(seed_factors[seed]) for seed in ENSEMBLE_SEEDS}
    reference = checked[1]
    samples = _axis_values(sample_ids_by_seed[1], len(reference.Usteady), "Sample IDs")
    sites = _axis_values(site_keys_by_seed[1], len(reference.Lstatic), "Site keys")
    for seed, factors in checked.items():
        if (_axis_values(sample_ids_by_seed[seed], len(factors.Usteady), "Sample IDs") != samples
                or _axis_values(site_keys_by_seed[seed], len(factors.Lstatic), "Site keys") != sites
                or (factors.deltaU is None) != (reference.deltaU is None)
                or (factors.deltaL is None) != (reference.deltaL is None)):
            raise ValueError("Seeds must share ordered sample/site identities and the same factors")
    return checked


def align_three_seeds(stage, fit_factors, *, fit_sample_ids_by_seed, fit_site_keys_by_seed):
    """Fit one shared orthogonal transform per seed on the fixed FIT geometry."""
    if stage in ("M1", "M2"):
        return {"status": "not_due"}, {}, {}
    if stage != "M3":
        raise ValueError("Three-seed rotation is fitted at M3 on FIT only")
    if set(fit_factors) != set(ENSEMBLE_SEEDS) or any(type(seed) is not int for seed in fit_factors):
        return {"status": "blocked", "reason": "Measured seeds 1, 2 and 3 are required"}, {}, {}

    checked = _matched_factors(fit_factors, fit_sample_ids_by_seed, fit_site_keys_by_seed)
    reference = checked[1]
    aligned, rotations, alignment_ranks = {}, {}, {}
    for seed, factors in checked.items():
        rotation = np.eye(PROGRAM_WIDTH)
        if seed != 1:
            cross = (_scaled_cross(factors.Usteady, reference.Usteady)
                     + _scaled_cross(factors.Lstatic, reference.Lstatic))
            if not np.isfinite(cross).all():
                alignment_ranks[seed] = 0
            else:
                try:
                    left, singular, right = np.linalg.svd(cross, full_matrices=False)
                    rotation = left @ right
                    tolerance = singular[0] * PROGRAM_WIDTH * np.finfo(singular.dtype).eps
                    alignment_ranks[seed] = int(np.count_nonzero(singular > tolerance))
                except np.linalg.LinAlgError:
                    alignment_ranks[seed] = 0
        rotations[seed] = rotation
        aligned[seed] = factors.rotated(rotation)

    fields = ("Usteady", "Lstatic", "deltaU") if reference.deltaU is not None else ("Usteady", "Lstatic")
    signs = {key: _sign_consistency(np.stack([getattr(aligned[seed], key) for seed in ENSEMBLE_SEEDS])) for key in fields}
    return {"status": "measured", "seeds": list(ENSEMBLE_SEEDS), "reference_seed": 1, "alignment_role": "FIT",
            "fit_cross_covariance_rank": alignment_ranks, "sign_consistency": signs}, aligned, rotations


def _readout(factors):
    steady = factors.Usteady @ factors.Lstatic.T
    conditional = None
    if factors.deltaU is not None:
        conditional = factors.deltaU @ factors.Lstatic.T
        if factors.deltaL is not None:
            conditional += np.einsum("ik,isk->is", factors.deltaU, factors.deltaL)
    return steady, conditional


@dataclass(frozen=True)
class ConsensusReadout:
    ordinary_ensemble: dict
    factor_consensus: dict
    consensus_factors: ProgramFactors
    per_seed_dot_product_max_abs_change: dict


def _checked_rotation(value):
    rotation = matrix(value, "FIT rotation", width=PROGRAM_WIDTH)
    if rotation.shape[0] != PROGRAM_WIDTH:
        raise ValueError("FIT rotation must be a K=64 by K=64 map")
    err = float(np.max(np.abs(rotation.T @ rotation - np.eye(PROGRAM_WIDTH))))
    soft_check("diagnostics.fit_rotation_orthogonal", err <= 1e-6, value=err, detail="max |R^T R - I|")
    return rotation


def compare_core_mappings(stage, seed_mappings, fit_rotations, *, row_keys_by_seed):
    """Compare named shared-program weight matrices after the same FIT rotations."""
    if stage in ("M1", "M2"):
        return {"status": "not_due"}
    if (stage not in ("M3", "M4") or set(seed_mappings) != set(ENSEMBLE_SEEDS)
            or set(row_keys_by_seed) != set(ENSEMBLE_SEEDS) or set(fit_rotations) != set(ENSEMBLE_SEEDS)):
        raise ValueError("Core mapping comparison needs all three seeds, weights, row axes and FIT rotations")
    names = set(seed_mappings[1])
    if (not names or any(not isinstance(name, str) or not name for name in names)
            or any(set(seed_mappings[seed]) != names or set(row_keys_by_seed[seed]) != names
                   for seed in ENSEMBLE_SEEDS)):
        raise ValueError("Seeds must supply the same named core mapping matrices and row identities")
    rotations = {seed: _checked_rotation(fit_rotations[seed]) for seed in ENSEMBLE_SEEDS}
    outcomes = {}
    for name in sorted(names):
        axes = [tuple(row_keys_by_seed[seed][name]) for seed in ENSEMBLE_SEEDS]
        weights = [matrix(seed_mappings[seed][name], name, width=PROGRAM_WIDTH) for seed in ENSEMBLE_SEEDS]
        if any(_axis_values(axis, len(weight), name) != axes[0] for axis, weight in zip(axes, weights)):
            raise ValueError(f"Core mapping {name} differs in ordered rows across the three seeds")
        aligned = [weights[index] @ rotations[seed] for index, seed in enumerate(ENSEMBLE_SEEDS)]
        outcomes[name] = _sign_consistency(np.stack(aligned))
    return {"status": "measured", "seeds": list(ENSEMBLE_SEEDS), "reference_seed": 1,
            "sign_consistency": outcomes}


def zero_refit_consensus(stage, seed_factors, fit_rotations, *, sample_ids_by_seed, site_keys_by_seed):
    """Compare separate prediction averaging and a readout from mean aligned factors."""
    if stage in ("M1", "M2"):
        return None
    if stage not in ("M3", "M4") or set(seed_factors) != set(ENSEMBLE_SEEDS) or set(fit_rotations) != set(ENSEMBLE_SEEDS):
        raise ValueError("Consensus needs all three measured seeds and their fixed FIT rotations")
    checked = _matched_factors(seed_factors, sample_ids_by_seed, site_keys_by_seed)
    aligned, originals, parity = {}, {}, {}
    for seed, factors in checked.items():
        rotation = _checked_rotation(fit_rotations[seed])
        aligned[seed] = factors.rotated(rotation)
        originals[seed] = _readout(factors)
        rotated = _readout(aligned[seed])
        parity[seed] = {name: float(np.max(np.abs(before - after)))
                        for name, before, after in zip(("steady", "conditional"), originals[seed], rotated)
                        if before is not None}

    fields = ("Usteady", "Lstatic", "deltaU", "deltaL")
    means = {}
    for name in fields:
        values = [getattr(aligned[seed], name) for seed in ENSEMBLE_SEEDS]
        means[name] = sum(values) / len(values) if values[0] is not None else None
    consensus = ProgramFactors(**means)
    predicted = dict(zip(("steady", "conditional"), _readout(consensus)))
    ordinary = {name: sum(originals[seed][col] for seed in ENSEMBLE_SEEDS) / len(ENSEMBLE_SEEDS)
                for col, name in enumerate(("steady", "conditional")) if originals[1][col] is not None}
    return ConsensusReadout(ordinary, {name: value for name, value in predicted.items() if value is not None},
                            consensus, parity)
