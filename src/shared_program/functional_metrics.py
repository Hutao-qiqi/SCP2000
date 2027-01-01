"""Compute fixed-support evaluation metrics and training-only linear projections.

Provides deterministic array hashing, correlation and coefficient-of-determination
scoring, root-mean-square and teacher-projection ratios, signed rank-checked
principal-component projections fit strictly on training data, drift ratios,
and paired parent-and-donor block bootstrap intervals. These utilities support
statistically valid comparison of human phosphosite models under shared support
and clustered biological replication.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import pairwise
from math import sqrt

import numpy as np
import torch


class TaskBlocked(ValueError):
    """The declared scientific task has missing or inadequate eligible support."""


def identity_of_array(value):
    if torch.is_tensor(value):
        tensor = value.detach()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        array = np.ascontiguousarray(tensor.cpu().numpy())
    else:
        array = np.ascontiguousarray(value)
    header = f"{array.dtype.str}:{array.shape}".encode()
    digest = hashlib.sha256(header)
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def finite_view(value):
    return value.detach().double().cpu().numpy()


def rms(value):
    values = np.asarray(value, dtype=np.float64)
    return float(np.sqrt(np.square(values).mean()))


def power_ratio(numerator, denominator):
    return None if denominator <= 0 else float(numerator / denominator)


def scores(prediction, target):
    left, right = np.asarray(prediction, np.float64).ravel(), np.asarray(target, np.float64).ravel()
    if not left.size or left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise TaskBlocked("Scoring requires nonempty, equally shaped finite predictions and targets")
    left_centered, right_centered = left - left.mean(), right - right.mean()
    left_power, right_power = left_centered @ left_centered, right_centered @ right_centered
    error = left - right
    denominator = sqrt(left_power * right_power) if np.ptp(left) > 0 and np.ptp(right) > 0 else 0.0
    return {"r2": None if right_power == 0 else float(1 - (error @ error) / right_power),
            "pcc": None if denominator == 0 else float(np.clip(left_centered @ right_centered / denominator, -1, 1)),
            "rmse": rms(error), "prediction_rms": rms(left), "target_rms": rms(right),
            "rms_relative_to_teacher": power_ratio(rms(left), rms(right)),
            "projection_on_teacher": power_ratio(left @ right, right @ right)}


@dataclass(frozen=True)
class FitProjection:
    mean: torch.Tensor
    components: torch.Tensor
    scale: torch.Tensor

    def apply(self, values):
        return ((values - self.mean.to(values)) @ self.components.to(values)) / self.scale.to(values)

    def identity(self):
        return {key: identity_of_array(getattr(self, key)) for key in ("mean", "components", "scale")}


def fit_projection(values, directions, tolerance):
    """Signed principal directions and unit FIT variance, with an explicit rank check."""
    fit = finite_view(values).copy()
    if not np.isfinite(fit).all() or min(fit.shape[0] - 1, fit.shape[1]) < directions:
        raise TaskBlocked(f"FIT requires at least {directions} independent observations and features")
    mean = fit.mean(axis=0)
    fit -= mean
    if fit.shape[0] <= fit.shape[1]:
        eigenvalues, eigenvectors = np.linalg.eigh(fit @ fit.T)
        eigenvalues = eigenvalues[::-1]
        singular = np.sqrt(np.maximum(eigenvalues, 0))
        if singular[0] <= 0 or singular[directions - 1] <= singular[0] * tolerance:
            raise TaskBlocked(f"FIT effective rank below {directions}")
        components = fit.T @ eigenvectors[:, ::-1][:, :directions] / singular[:directions]
    else:
        _, singular, right = np.linalg.svd(fit, full_matrices=False)
        if singular[0] <= 0 or singular[directions - 1] <= singular[0] * tolerance:
            raise TaskBlocked(f"FIT effective rank below {directions}")
        components = right[:directions].T
    largest = np.abs(components).argmax(axis=0)
    components *= np.sign(components[largest, np.arange(directions)])
    scale = singular[:directions] / sqrt(fit.shape[0])
    return FitProjection(*(torch.as_tensor(x.copy()) for x in (mean, components, scale)))


def paired_bootstrap(full, terminal, target, parents, states, donors, spec):
    """Paired interval with parent and whole-donor weights within fixed states."""
    full, terminal, target = (np.asarray(x, np.float64) for x in (full, terminal, target))
    error_gain = np.square(terminal - target) - np.square(full - target)
    parents = np.asarray(parents)
    states, donors = np.asarray(states), np.asarray(donors)
    unique_parents, parent_indices = np.unique(parents, return_inverse=True)
    if len(unique_parents) < 2 or len(np.unique(donors)) < 2:
        raise TaskBlocked("Paired interval requires at least two parents and donor blocks")
    rng = np.random.default_rng(spec["seed"])
    boot = []
    block_signatures = {}
    for donor in np.unique(donors):
        support = donors == donor
        signature = tuple(sorted(states[support]))
        block_signatures.setdefault(signature, []).append(support)
    for _ in range(spec["replicates"]):
        parent_choices = rng.integers(len(unique_parents), size=len(unique_parents))
        columns = np.bincount(parent_choices, minlength=len(unique_parents))[parent_indices]
        rows = np.zeros(len(states), dtype=int)
        for signatures in block_signatures.values():
            choices = rng.integers(len(signatures), size=len(signatures))
            for choice in choices:
                rows[signatures[choice]] += 1
        weight = rows[:, None] * columns[None, :]
        mean = np.sum(weight * target) / weight.sum()
        denominator = np.sum(weight * np.square(target - mean))
        if denominator > 0:
            boot.append(float(np.sum(weight * error_gain) / denominator))
    observed_denominator = np.square(target - target.mean()).sum()
    if not observed_denominator > 0 or len(boot) != spec["replicates"]:
        raise TaskBlocked("Required paired intervals have degenerate target variance")
    low, high = np.quantile(boot, [0.025, 0.975])
    return {"ci_low": float(low), "ci_high": float(high),
            "delta_r2": float(error_gain.sum() / observed_denominator)}


def drift_ratio(values, studies, state_pairs):
    studies = np.asarray(studies)
    states = np.asarray(state_pairs)
    values = np.asarray(values, dtype=np.float64)
    between, within = 0.0, 0.0
    supported = []
    for state in np.unique(states):
        select = states == state
        if len(np.unique(studies[select])) < 2:
            continue
        supported.append(str(state))
        pooled_mean = values[select].mean(axis=0)
        for study in np.unique(studies[select]):
            block = values[select & (studies == study)]
            group_mean = block.mean(axis=0)
            between += float(np.square(group_mean - pooled_mean).sum() * len(block))
            within += float(np.square(block - group_mean).sum())
    if not supported:
        raise TaskBlocked("No ordered state transition spans at least two DEV studies")
    return {"ratio": None if within <= 0 else sqrt(between / within),
            "supported_transitions": supported, "between_study_squares": between,
            "within_study_squares": within}


def rms_diagnostics(program, residual, dynamic, target, studies, states):
    components = {"shared_program": program, "bounded_residual": residual, "dynamic": dynamic}
    studies, states = np.asarray(studies), np.asarray(states)
    details = {}
    for name, values in components.items():
        within = values.copy()
        transitions = []
        for study in np.unique(studies):
            rows = studies == study
            within[rows] -= values[rows].mean(axis=0)
            levels = np.unique(states[rows])
            for left, right in pairwise(levels):
                transitions.append(values[rows & (states == right)].mean(axis=0) -
                                   values[rows & (states == left)].mean(axis=0))
        details[name] = {"raw_rms": rms(values), "centered_rms": rms(values - values.mean()),
                         "within_study_rms": rms(within),
                         "state_difference_rms": rms(np.stack(transitions)) if transitions else None,
                         "teacher_pcc": scores(values, target)["pcc"],
                         "teacher_projection": scores(values, target)["projection_on_teacher"]}
    details["program_residual_pcc"] = scores(program, residual)["pcc"]
    return details
