"""Define masked training losses and ordered condition-difference objectives for phosphosites.

Implements observation-support weighting, vectorized masked group means, weighted
mean-squared error, within-parent centering, within-study centering with a mild
sample-mean penalty, and an ordered state-contrast loss combining magnitude,
directional margin, and cosine terms. Separates intra-protein regulation from
batch and study shifts across partially observed human phosphoproteomics matrices.
"""
from __future__ import annotations

import torch
from torch import Tensor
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


def fit_support_weights(fit_observed: Tensor) -> tuple[Tensor, Tensor]:
    """Freeze n_s on the verified FIT observation mask before batching."""
    if fit_observed.ndim != 2 or fit_observed.dtype != torch.bool or not fit_observed.numel():
        raise ValueError("FIT support requires a nonempty boolean observation matrix")
    counts = fit_observed.sum(dim=0)
    weights = (counts.to(torch.float32) / 200).sqrt().clamp(max=1)
    return counts, weights


def masked_group_mean(values: Tensor, support: Tensor, groups: Tensor) -> tuple[Tensor, Tensor]:
    """Return means and valid counts broadcast to the original matrix (exact vectorized scatter_add)."""
    if values.numel() == 0:
        return torch.zeros_like(values), torch.zeros_like(values, dtype=torch.long)
    uniq, inv = torch.unique(groups, return_inverse=True)
    bsz = values.shape[0]
    g_cnt = uniq.numel()
    idx = inv.unsqueeze(0).expand(bsz, -1)
    obs_val = torch.where(support, values, torch.zeros_like(values))
    group_sums = values.new_zeros((bsz, g_cnt)).scatter_add_(1, idx, obs_val)
    group_counts = torch.zeros((bsz, g_cnt), dtype=torch.long, device=values.device).scatter_add_(
        1, idx, support.long()
    )
    group_means = group_sums / group_counts.clamp_min(1).to(values.dtype)
    return group_means.gather(1, idx), group_counts.gather(1, idx)


def weighted_masked_mse(prediction: Tensor, target: Tensor, support: Tensor, weights: Tensor) -> Tensor:
    """Compute weighted mean squared error restricted to observed support entries."""
    active = support.to(prediction.dtype) * weights.to(prediction)
    error = torch.where(support, prediction - target, 0)
    return (error.square() * active).sum() / active.sum().clamp_min(1e-12)


def within_mother(prediction: Tensor, target: Tensor, support: Tensor,
                  parent_ids: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """Center observed supervision in the loss, independently of the full-axis loading projection."""
    parent_target, counts = masked_group_mean(target, support, parent_ids)
    parent_prediction, _ = masked_group_mean(prediction, support, parent_ids)
    loss = weighted_masked_mse(prediction - parent_prediction, target - parent_target,
                               support & (counts >= 2), weights)
    return loss, parent_target - parent_prediction.detach()


def within_study(prediction: Tensor, target: Tensor, support: Tensor, study_ids: Tensor) -> Tensor:
    """Fit the common term with study-centered MSE and a mild sample-mean penalty."""
    difference = prediction - target
    centre, counts = masked_group_mean(difference.T, support.T, study_ids)
    keep = support & (counts.T >= 2)
    centered_error = torch.where(keep, difference - centre.T, 0)
    error = torch.where(support, difference, 0)
    sample_mean = error.sum(dim=1) / support.sum(dim=1).clamp_min(1)
    return centered_error.square().sum() / keep.sum().clamp_min(1) + 0.1 * sample_mean.square().mean()



def ordered_state_difference_loss(prediction: Tensor, target: Tensor,
                                  direction_weight: float = 0.1,
                                  cosine_weight: float = 0.1) -> Tensor:
    """FIT-only ordered contrast loss: magnitude, directional margin, and cosine.

    The confidence terms are scaled by the target's detached FIT-batch power,
    so response amplitude MSE remains the primary learning task. The margin
    makes confident opposite-direction predictions expensive; no DEV, NAT, or
    measured target is used as an encoder input.
    """
    if prediction.shape != target.shape or prediction.ndim != 2 or not target.numel():
        raise ValueError("Ordered contrast requires a nonempty same-shaped [pairs, sites] target")
    nonfinite = int((~torch.isfinite(prediction)).sum() + (~torch.isfinite(target)).sum())
    soft_check("losses.state_contrast_finite_inputs", nonfinite == 0, value=nonfinite,
               detail="non-finite FIT tensors in state contrast loss")
    power = target.detach().square().mean().clamp_min(1e-8)
    magnitude = (prediction - target).square().mean()
    signed = prediction * target.detach().sign() / power.sqrt()
    directional = torch.relu(0.5 - signed).square().mean()
    dot = (prediction * target).sum(dim=-1)
    norm = ((prediction.square().sum(dim=-1) + 1e-6) *
            (target.square().sum(dim=-1) + 1e-6)).sqrt()
    cosine = (1 - dot / norm).mean()
    return magnitude + power * (direction_weight * directional + cosine_weight * cosine)
