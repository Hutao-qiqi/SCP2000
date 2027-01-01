"""Run frozen zero-shot spatial inference and outer-fold calibration over AOI-conditioned phosphosite loadings. Clips spatial RNA inputs using bulk fit quantile bounds, anchors latent states within each slide and compartment without using assay values, evaluates indexed conditional covariance blocks, fits nonnegative simplex-ridge blend weights, and applies generalized least-squares transfer from measured antibodies to unmeasured sites."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from .diagnostics import PROGRAM_WIDTH, array, matrix
from .soft_checks import check as soft_check


@dataclass(frozen=True)
class FitP995Bounds:
    """Frozen per-gene FIT quantile bounds for clipping spatial RNA inputs."""

    feature_keys: tuple[str, ...]
    lower: np.ndarray
    upper: np.ndarray
    fit_population_sha256: str

    def __post_init__(self):
        keys = tuple(self.feature_keys)
        if not keys or len(keys) != len(set(keys)) or any(not isinstance(key, str) or not key for key in keys):
            raise ValueError("FIT bounds require an ordered, unique RNA feature axis")
        if not isinstance(self.fit_population_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.fit_population_sha256):
            raise ValueError("FIT bounds require the authorized FIT population SHA256")
        lower, upper = (np.asarray(value, dtype=np.float64).copy() for value in (self.lower, self.upper))
        if (lower.shape != (len(keys),) or upper.shape != lower.shape or not np.isfinite(lower).all()
                or not np.isfinite(upper).all() or np.any(lower > upper)):
            raise ValueError("FIT RNA bounds are invalid")
        lower.flags.writeable = upper.flags.writeable = False
        object.__setattr__(self, "feature_keys", keys)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)


def fit_p995_bounds(fit_rna, feature_keys, *, fit_population_sha256):
    """Freeze per-gene P0.5/P99.5 using only authorized bulk FIT expression."""
    values = matrix(fit_rna, "FIT RNA for spatial range protection")
    lower, upper = np.percentile(values, (0.5, 99.5), axis=0)
    return FitP995Bounds(tuple(feature_keys), lower, upper, fit_population_sha256)


def spatial_groups(slide_ids, compartments=None):
    """Keep compartments scoped to their own slide."""
    slides = tuple(slide_ids)
    labels = tuple(compartments) if compartments is not None else (None,) * len(slides)
    if (not slides or len(labels) != len(slides) or any(not isinstance(slide, str) or not slide.strip() for slide in slides)
            or (compartments is not None and any(not isinstance(label, str) or not label.strip() for label in labels))):
        raise ValueError("Spatial anchors require an observed slide and optional compartment per AOI")
    groups = {}
    return np.asarray([groups.setdefault(key, len(groups)) for key in zip(slides, labels)], dtype=np.int64)


@dataclass(frozen=True)
class SpatialPrediction:
    """Chunked zero-shot spatial prediction with per-AOI loading accessor."""

    aoi_indices: np.ndarray
    output: object
    clipped_rna_cells: int

    def conditional_loadings(self, local_aoi):
        """Return the site x K loading for one AOI for a restricted kernel call."""
        return self.output.Lstatic + self.output.deltaL[local_aoi]


def zero_shot_spatial(model, rna, sites, F0, delta_protein, *, bounds, feature_keys, slide_ids, mode,
                      compartments=None, condition_priors=None, geometry=None, aoi_chunk_size=4):
    """Yield frozen AOI predictions with complete within-group RNA anchors.

    The model stays in eval mode and each batch runs without autograd. RNA
    from the entire slide/compartment remains visible to its latent anchor
    irrespective of the AOI batch size. No assay values are used for anchoring.
    """
    import torch
    from .model import AnchorReference, ConditionPriors

    if any(module.training for module in model.modules()) or type(aoi_chunk_size) is not int or aoi_chunk_size < 1:
        raise ValueError("Spatial inference requires an eval-mode backbone and positive AOI batch size")
    if tuple(feature_keys) != bounds.feature_keys:
        raise ValueError("AOI RNA and bulk FIT bounds have different ordered features")
    group_ids = spatial_groups(slide_ids, compartments)
    if (not torch.is_tensor(rna) or not rna.is_floating_point() or rna.shape != (len(group_ids), len(bounds.feature_keys))
            or not bool(torch.isfinite(rna).all()) or len(F0) != len(rna) or len(delta_protein) != len(rna)):
        raise ValueError("RNA and F components must share the finite AOI axis")
    if (condition_priors is not None and
            (len(condition_priors.pathway) != len(rna) or len(condition_priors.corum) != len(rna))):
        raise ValueError("Spatial condition priors must share the authorized AOI axis")

    with torch.inference_mode():
        lower = torch.tensor(bounds.lower, device=rna.device, dtype=rna.dtype)
        upper = torch.tensor(bounds.upper, device=rna.device, dtype=rna.dtype)
        clipped = torch.minimum(torch.maximum(rna, lower), upper)
        group_ids = torch.as_tensor(group_ids, device=rna.device)
        anchor = AnchorReference(clipped, group_ids, mode, priors=condition_priors)

    for start in range(0, len(rna), aoi_chunk_size):
        stop = min(start + aoi_chunk_size, len(rna))
        rows = slice(start, stop)
        with torch.inference_mode():
            priors = None if condition_priors is None else ConditionPriors(
                condition_priors.pathway[rows], condition_priors.corum[rows])
            output = model(clipped[rows], sites, F0[rows], delta_protein[rows], mode=mode,
                           sample_groups=group_ids[rows], anchor_reference=anchor, condition_priors=priors,
                           geometry=geometry, return_loadings=True)
            changed = int(torch.count_nonzero(clipped[rows] != rna[rows]).item())
        yield SpatialPrediction(np.arange(start, stop, dtype=np.int64), output, changed)


def _indices(values, size, label):
    values = array(values)
    if (values.ndim != 1 or not values.size or values.dtype.kind not in "iu"
            or np.unique(values).size != values.size or values.min() < 0 or values.max() >= size):
        raise ValueError(f"{label} requires distinct positions on the loading axis")
    return values.astype(np.int64, copy=False)


def _noise_variance(value):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
        raise ValueError("Observation variance must be positive and fixed before spatial evaluation")
    return float(value)


def conditional_covariance(loadings, row_sites, column_sites, *, sigma_obs_squared):
    """Evaluate only an indexed block of L(aoi)L(aoi)^T + sigma_obs^2 I."""
    loadings = matrix(loadings, "AOI-conditioned site loadings", width=PROGRAM_WIDTH)
    rows = _indices(row_sites, len(loadings), "Kernel rows")
    columns = _indices(column_sites, len(loadings), "Kernel columns")
    variance = _noise_variance(sigma_obs_squared)
    return loadings[rows] @ loadings[columns].T + variance * (rows[:, None] == columns[None, :])


def _simplex(values):
    ordered = np.sort(values)[::-1]
    offsets = (np.cumsum(ordered) - 1) / np.arange(1, len(values) + 1)
    cutoff = offsets[np.flatnonzero(ordered > offsets)[-1]]
    projection = np.maximum(values - cutoff, 0)
    return projection / projection.sum()


@dataclass(frozen=True)
class SpatialBlend:
    """Fitted nonnegative simplex weights for outer-fold spatial calibration."""

    weights: np.ndarray
    calibration_keys: tuple
    evaluation_keys: tuple
    ridge: float

    def predict(self, predictions, *, evaluation_keys):
        """Apply frozen simplex weights to held-out outer-fold predictions."""
        values = matrix(predictions, "Frozen spatial evaluation predictions", width=len(self.weights))
        if tuple(evaluation_keys) != self.evaluation_keys or len(values) != len(self.evaluation_keys):
            raise ValueError("Evaluation differs from the fixed outer-fold identity")
        return values @ self.weights


def e4_01_simplex_ridge(calibration_predictions, calibration_target, *, calibration_keys, evaluation_keys, ridge):
    """Fit nonnegative weights summing to one on the outer calibration fold."""
    design = matrix(calibration_predictions, "Spatial calibration predictors")
    truth = np.asarray(array(calibration_target), dtype=np.float64)
    fit, held = tuple(calibration_keys), tuple(evaluation_keys)
    if (truth.shape != (len(design),) or not np.isfinite(truth).all() or len(fit) != len(design)
            or not held or len(set(fit)) != len(fit) or len(set(held)) != len(held) or set(fit) & set(held)):
        raise ValueError("E4-01 calibration and evaluation require disjoint fixed observation keys")
    if isinstance(ridge, (bool, np.bool_)) or not np.isfinite(ridge) or ridge < 0:
        raise ValueError("E4-01 ridge must be fixed and nonnegative")

    width = design.shape[1]
    prior = np.full(width, 1 / width)
    hessian = design.T @ design / len(design) + ridge * np.eye(width)
    linear = design.T @ truth / len(design) + ridge * prior
    lipschitz = np.linalg.eigvalsh(hessian)[-1]
    weights = prior
    if lipschitz > 0:
        iterate, momentum = weights, 1.0
        for _ in range(10_000):
            update = _simplex(iterate - (hessian @ iterate - linear) / lipschitz)
            optimal = _simplex(update - (hessian @ update - linear) / lipschitz)
            if np.max(np.abs(update - optimal)) <= 1e-10:
                weights = update
                break
            next_momentum = (1 + np.sqrt(1 + 4 * momentum ** 2)) / 2
            iterate = update + (momentum - 1) / next_momentum * (update - weights)
            weights, momentum = update, next_momentum
        else:
            soft_check("spatial.e4_01_simplex_converged", False,
                       value=float(np.max(np.abs(update - optimal))), detail="simplex solver hit its iteration cap")

    weights.flags.writeable = False
    return SpatialBlend(weights, fit, held, float(ridge))


def e4_02_gls(loadings, baseline, observed_sites, observed_signal, query_sites, *, sigma_obs_squared,
              fixed_effects=None):
    """Transfer same-AOI antibody residuals to distinct unmeasured site positions.

    Optional fixed-effect columns are declared on the site axis and estimated
    by GLS using observed antibodies only. No full site-square kernel is formed.
    """
    factors = matrix(loadings, "AOI-conditioned site loadings", width=PROGRAM_WIDTH)
    observed = _indices(observed_sites, len(factors), "Observed antibody sites")
    query = _indices(query_sites, len(factors), "Unmeasured query sites")
    truth = np.asarray(array(observed_signal), dtype=np.float64)
    base = np.asarray(array(baseline), dtype=np.float64)
    if (np.intersect1d(observed, query).size or truth.shape != (len(observed),) or not np.isfinite(truth).all()
            or base.shape != (len(factors),) or not np.isfinite(base).all()):
        raise ValueError("E4-02 requires observed and held-out site positions on a finite frozen baseline")
    variance = _noise_variance(sigma_obs_squared)
    measured_loadings = factors[observed]
    observation_kernel = measured_loadings @ measured_loadings.T + variance * np.eye(len(observed))
    residual = truth - base[observed]
    prediction = base[query].copy()
    if fixed_effects is not None:
        effects = matrix(fixed_effects, "Prespecified GLS fixed effects")
        if len(effects) != len(factors):
            raise ValueError("GLS fixed effects have a different physical site axis")
        observed_design = effects[observed]
        chol = np.linalg.cholesky(observation_kernel)
        whitened_design = np.linalg.solve(chol, observed_design)
        whitened_residual = np.linalg.solve(chol, residual)
        coefficients, _, rank, _ = np.linalg.lstsq(whitened_design, whitened_residual, rcond=None)
        if rank != effects.shape[1]:
            raise ValueError("Measured antibodies do not identify the declared GLS fixed effects")
        residual -= observed_design @ coefficients
        prediction += effects[query] @ coefficients
    cross_kernel = factors[query] @ measured_loadings.T
    return prediction + cross_kernel @ np.linalg.solve(observation_kernel, residual)
