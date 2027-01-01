"""Preregister and execute real-input human shared-program functional evaluation tasks.

Prepares byte-pinned requests and training-only transform identities without
evaluating development data, then reconstructs requests, verifies input hashes,
runs paired ablations and donor-clustered bootstrap checks, and scores fixed
development support. This preserves strict leakage-free benchmarking across
human phosphorylation condition-response and protein-context experiments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .audit import (
    CONTRACT,
    MODULES,
    _timestamp,
    audit_m1,
    canonical_sha256,
    read_document,
)
from .diagnostics import structural_diagnostics
from .functional_metrics import (
    TaskBlocked,
    drift_ratio,
    finite_view,
    fit_projection,
    identity_of_array,
    paired_bootstrap,
    rms,
    rms_diagnostics,
    scores,
)
from .losses import (
    fit_support_weights,
    ordered_state_difference_loss,
    weighted_masked_mse,
    within_mother,
    within_study,
)
from .model import (
    HUMAN_PARENT_COUNT,
    SITE_WIDTHS,
    AnchorReference,
    ConditionPriors,
    HumanSharedProgram,
    Interventions,
    ParentGeometry,
    SiteFeatures,
)
from .soft_checks import check as soft_check

PACKAGE = Path(__file__).resolve().parent
PLAN_PATH = PACKAGE / "functional_request.json"
PLAN = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
SEED = PLAN["seed"]
CONFIG = PLAN["selection"]
OPT = PLAN["optimizer"]
NUMERIC = PLAN["numeric_decisions"]
READY = "ready"
GLOBAL_BUDGET_MODULE = "condition_anchor"
BASELINE_FREEZE_TIMESTAMP = "2026-11-23T00:00:00+00:00"
ALL_FILM = (True, True, True)
NO_FILM = (False, False, False)
TERMINAL_FILM = (False, False, True)


def _disable_cuda_tf32() -> None:
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def json_write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    return digest(path)


def reference(path):
    return {"path": str(path.name), "sha256": digest(path), "bytes": path.stat().st_size}


def require(value, message):
    if not value:
        raise TaskBlocked(message)


def permutation_payload(mapping):
    return {str(key): value for key, value in mapping.items()}


def ids(value):
    if torch.is_tensor(value):
        tensor = value.detach()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        return np.asarray(tensor.cpu().numpy())
    return np.asarray(value)


def take(value, selection):
    selection = torch.as_tensor(selection, dtype=torch.long, device=value.device)
    return value.index_select(0, selection)


def subset(value, rows, cols):
    return take(take(value, rows).T, cols).T


def tensor_tags(values, selection):
    return ids(values)[selection].astype(str).tolist()


def order_key(value):
    return hashlib.sha256(f"{SEED}|{value}".encode()).digest()


def feature_take(features, rows):
    source_indices = features.catalogue_indices
    site_indices = take(source_indices, rows) if source_indices is not None else torch.as_tensor(
        rows, dtype=torch.long, device=features.parent_ids.device)
    parent_pool = {}
    if features.parent_pool_mean is not None:
        parent_pool = {"parent_pool_mean": features.parent_pool_mean,
                       "parent_pool_std": features.parent_pool_std}
    return SiteFeatures(**{key: take(getattr(features, key), rows) for key in SITE_WIDTHS},
                        **parent_pool, parent_ids=take(features.parent_ids, rows),
                        catalogue_indices=site_indices)


def sample_priors(data, rows):
    priors = data.condition_priors
    return ConditionPriors(take(priors.pathway, rows), take(priors.corum, rows))


def fit_observation_weights(data, fit, sites):
    mask = getattr(data, "ptm_mask", None)
    site_axis = getattr(data, "ptm_keys", None)
    require(mask is not None and site_axis is not None and torch.is_tensor(mask) and mask.dtype == torch.bool
            and tuple(mask.shape) == (len(data.sample_ids), len(site_axis)),
            "The within-mother weights require the allowed measured FIT observation mask")
    lookup = {key: index for index, key in enumerate(site_axis)}
    selected = tensor_tags(data.site_keys, sites)
    require(len(lookup) == len(site_axis) and all(key in lookup for key in selected)
            and ids(data.fit_mask)[fit].all() and not ids(data.dev_mask)[fit].any(),
            "FIT support weights require the actual scored S0 keys and no DEV rows")
    observed = subset(mask, fit, [lookup[key] for key in selected])
    counts, weights = fit_support_weights(observed)
    require(bool((counts > 0).all()), "A scored training site has no measured FIT support")
    return observed, counts, weights


def data_sources(data, module):
    result = []
    supplied = list(data.source_identities)
    if module == "f_slope":
        frozen = getattr(data, "frozen_f", None)
        if frozen is not None:
            supplied.extend(frozen.source_identities)
        if data.nir is not None:
            supplied.append({"source_id": "frozen_official_nir_kernel",
                             "sha256": data.nir.identity["scorer_sha256"], "taxon_id": 9606})
    for source in supplied:
        identity = {key: source[key] for key in ("source_id", "sha256", "taxon_id")}
        require(identity["taxon_id"] == 9606, "Every source must be verified human")
        require(len(identity["sha256"]) == 64, "Every source must have its actual byte SHA256")
        result.append(identity)
    require(result, "The input adapter returned no authenticated source identities")
    return sorted(result, key=lambda x: (x["source_id"], x["sha256"]))


def axis(fit, evaluation, heldout):
    fit, evaluation = sorted(set(fit)), sorted(set(evaluation))
    require(fit and evaluation, "All scored axes must have nonempty FIT and DEV populations")
    overlap = len(set(fit) & set(evaluation))
    require(not heldout or overlap == 0, "Required held-out axis overlaps FIT")
    return {"fit_sha256": canonical_sha256(fit), "evaluation_sha256": canonical_sha256(evaluation),
            "role": "heldout" if heldout else "shared_axis", "fit_overlap_count": overlap,
            "fit_count": len(fit), "evaluation_count": len(evaluation)}


def stable_groups(labels, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[str(labels[row])].append(int(row))
    return groups


def whole_donors(data, rows, limit):
    groups = stable_groups(ids(data.donor_ids), rows)
    selected = []
    for donor in sorted(groups, key=order_key):
        block = groups[donor]
        if len(selected) + len(block) <= limit:
            selected.extend(block)
    return np.asarray(sorted(selected), dtype=np.int64)


def exchangeable_donors(data, rows):
    study, mode, donor = (ids(getattr(data, key)) for key in ("study_ids", "modes", "donor_ids"))
    groups = defaultdict(list)
    for row in rows:
        groups[(str(study[row]), str(mode[row]), str(donor[row]))].append(int(row))
    by_size = defaultdict(list)
    for (study_name, mode_name, _), block in groups.items():
        by_size[(study_name, mode_name, len(block))].append(block)
    eligible = [row for strata in by_size.values() if len(strata) > 1 for block in strata for row in block]
    return np.asarray(sorted(eligible), dtype=np.int64)


def donor_permutation(data, rows):
    study, mode, donor = (ids(getattr(data, key)) for key in ("study_ids", "modes", "donor_ids"))
    samples, states = (ids(getattr(data, key)) for key in ("sample_ids", "state_ids"))
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[(str(study[row]), str(mode[row]))][str(donor[row])].append(int(row))
    mapping = {}
    rng = np.random.default_rng(SEED)
    for stratum, blocks in sorted(groups.items()):
        sizes = defaultdict(list)
        for donor_id, block in sorted(blocks.items()):
            block.sort(key=lambda row: (str(states[row]), str(samples[row])))
            sizes[len(block)].append(donor_id)
        for size, block_ids in sorted(sizes.items()):
            require(len(block_ids) > 1, f"No whole-donor exchange in a {stratum} stratum with block size {size}")
            rotation = rng.permutation(block_ids)
            for index, source_id in enumerate(rotation):
                destination_id = rotation[(index + 1) % len(rotation)]
                mapping.update(zip(blocks[source_id], blocks[destination_id]))
    return mapping


def pair_permutation(data, pairs):
    studies, modes = ids(data.study_ids), ids(data.modes)
    blocks = defaultdict(list)
    for index, (_, state) in enumerate(pairs):
        blocks[(str(studies[state]), str(modes[state]))].append(index)
    rng = np.random.default_rng(SEED)
    shuffled = pairs.copy()
    for identity, indices in sorted(blocks.items()):
        require(len(indices) > 1, f"No donor-pair exchange in {identity}")
        rotation = rng.permutation(indices)
        shuffled[rotation, 1] = pairs[np.roll(rotation, -1), 1]
        reverse = rng.integers(0, 2, size=len(indices)).astype(bool)
        shuffled[rotation[reverse]] = shuffled[rotation[reverse]][:, ::-1]
    return shuffled


def observed_pairs(data, rows):
    reference = getattr(data, "state_pair_reference", None)
    states = np.char.lower(ids(data.state_ids).astype(str))
    if reference is None:
        reference = np.isin(states, PLAN["modules"]["condition_anchor"]["explicit_reference_states"])
    reference = ids(reference)
    require(reference.shape == states.shape and reference.dtype == bool,
            "State-pair orientation requires an authentic, role-independent boolean identity")
    pair_units = getattr(data, "pair_unit_ids", None)
    metadata = [
        ids(data.study_ids),
        ids(data.modes),
        ids(data.donor_ids if pair_units is None else pair_units),
    ]
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(str(values[row]) for values in metadata)].append(int(row))
    pairs = []
    for group in groups.values():
        refs = [row for row in group if reference[row]]
        others = [row for row in group if not reference[row]]
        if len(refs) == len(others) == 1 and states[refs[0]] != states[others[0]] and states[others[0]] != "unresolved":
            pairs.append((refs[0], others[0]))
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def cap_evaluation_pairs(data, pairs):
    studies = ids(data.study_ids)
    samples = ids(data.sample_ids)
    limit = CONFIG["maximum_dev_rows"]
    blocks = defaultdict(list)
    for pair in pairs:
        blocks[str(studies[pair[1]])].append(pair)
    for block in blocks.values():
        block.sort(key=lambda pair: order_key(f"{samples[pair[0]]}|{samples[pair[1]]}"))
    ordered = [blocks[key] for key in sorted(blocks, key=order_key)]
    result = []
    for index in range(max(map(len, ordered), default=0)):
        result.extend(block[index] for block in ordered if index < len(block))
        if len(result) >= limit:
            break
    return np.asarray(result[:limit], dtype=np.int64).reshape(-1, 2)


def choose_condition_pairs(data, fit, dev):
    """Choose a feasible held-out study pair using only authenticated metadata."""
    fit_pairs, dev_pairs = observed_pairs(data, fit), observed_pairs(data, dev)
    require(len(fit_pairs) and len(dev_pairs), "No authenticated within-donor ordered state pairs")
    studies = ids(data.study_ids)
    fit_studies, dev_studies = studies[fit_pairs[:, 1]], studies[dev_pairs[:, 1]]
    eligible = sorted({study for study in dev_studies if (dev_studies == study).sum() >= 2}, key=order_key)
    minimum = CONFIG["minimum_state_pairs_per_role"]
    for heldout in combinations(eligible, 2):
        train = fit_pairs[~np.isin(fit_studies, heldout)]
        evaluation = cap_evaluation_pairs(data, dev_pairs[np.isin(dev_studies, heldout)])
        if len(train) < minimum or len(evaluation) < minimum:
            continue
        train_strata = studies[train[:, 1]]
        eval_strata = studies[evaluation[:, 1]]
        if any((train_strata == s).sum() < 2 for s in np.unique(train_strata)):
            continue
        if any((eval_strata == s).sum() < 2 for s in heldout):
            continue
        transitions = pair_labels(data, evaluation)
        if any(len(set(eval_strata[transitions == label])) >= 2 for label in np.unique(transitions)):
            return train, evaluation
    raise TaskBlocked("No prespecified two-study holdout retains enough genuine FIT/DEV pairs and exchangeable donors")


def site_selection(data, directions, site_support=None, *, fit_rows=None):
    parents = ids(data.parent_keys)
    s0, s1 = ids(data.s0_mask), ids(data.s1_mask)
    require(len(parents) == CONTRACT["site_axis_size"] and s0.shape == s1.shape == parents.shape,
            "The complete authenticated stereosite axis is required")
    require(s0.dtype == s1.dtype == bool and not np.any(s0 & s1), "S0/S1 masks must be disjoint boolean axes")
    if site_support is not None:
        require(site_support.shape == s0.shape and site_support.dtype == bool, "Frozen F site support differs")
        s0, s1 = s0 & site_support, s1 & site_support
    if fit_rows is not None:
        mask, keys = getattr(data, "ptm_mask", None), getattr(data, "ptm_keys", None)
        require(mask is not None and keys is not None, "Site teacher requires authenticated FIT PTM support")
        lookup = {k: i for i, k in enumerate(keys)}
        canonical = np.asarray(data.site_keys)
        found = np.asarray([lookup.get(key, -1) for key in canonical], dtype=np.int64)
        measured = np.zeros(len(canonical), dtype=bool)
        valid = found >= 0
        if bool(valid.any()):
            fit_mask = take(mask, fit_rows)
            measured[valid] = ids(fit_mask[:, found[valid]].any(dim=0))
        s0 = s0 & measured
    groups = stable_groups(parents, np.arange(len(parents)))
    chosen, fit, dev = [], [], []
    for parent in sorted(groups, key=order_key):
        group = np.asarray(groups[parent], dtype=np.int64)
        min_s0 = 8 if fit_rows is not None else 2
        min_len = 28 if fit_rows is not None else 0
        if s0[group].sum() < min_s0 or not s1[group].any() or len(group) < min_len or len(group) > CONFIG["maximum_parent_context"]:
            continue
        fit_sites, dev_sites = group[s0[group]].tolist(), group[s1[group]].tolist()
        limit = CONFIG["site_limit_per_role"]
        if len(fit) + len(fit_sites) > limit or len(dev) + len(dev_sites) > limit:
            continue
        chosen.extend(group.tolist())
        fit.extend(fit_sites)
        dev.extend(dev_sites)
    require(len(fit) >= max(CONFIG["minimum_scored_sites_per_role"], directions + 1)
            and len(dev) >= CONFIG["minimum_scored_sites_per_role"]
            and len(set(parents[dev])) >= CONFIG["minimum_scored_parents"],
            "Insufficient authentic mother-protein blocks with S0 FIT references and S1 holdouts")
    return tuple(np.asarray(sorted(group), dtype=np.int64) for group in (chosen, fit, dev))


def split_bridge_parents(data, fit_sites, dev_sites):
    parents = ids(data.parent_keys)
    available = sorted(set(parents[dev_sites]), key=order_key)
    heldout = available[::3]
    trial_fit = fit_sites[~np.isin(parents[fit_sites], heldout)]
    trial_dev = dev_sites[np.isin(parents[dev_sites], heldout)]
    require(min(len(trial_fit), len(trial_dev)) >= CONFIG["minimum_scored_sites_per_role"]
            and len(set(parents[trial_dev])) >= CONFIG["minimum_scored_parents"],
            "Bridge transfer needs disjoint complete FIT and held-out mother protein populations")
    return trial_fit, trial_dev


def dev_study_split(data, fit, dev, module):
    studies = ids(data.study_ids)
    novel = set(studies[dev]) - set(studies[fit])
    if novel:
        evaluation = dev[np.isin(studies[dev], list(novel))]
        if len(evaluation) >= CONFIG["minimum_dev_rows"] and len(set(studies[evaluation])) >= 2:
            return fit, evaluation
    available = sorted(set(studies[dev]), key=order_key)
    heldout = available[1::3]
    if len(heldout) < 2:
        heldout = available[:2]
    train = fit[~np.isin(studies[fit], heldout)]
    evaluation = dev[np.isin(studies[dev], heldout)]
    require(len(train) > 0 and len(evaluation) >= CONFIG["minimum_dev_rows"] and len(set(studies[evaluation])) >= 2,
            f"{module} needs two usable held-out studies")
    return train, evaluation


def film_anchor_population(data, fit, dev):
    """Restrict FiLM study selection to DEV rows with approved FIT references."""
    groups = ids(data.anchor_groups)
    references = ids(data.anchor_reference_mask)
    allowed_fit = ids(data.fit_mask)
    allowed_dev = ids(data.dev_mask)
    require(references.shape == groups.shape == allowed_fit.shape == allowed_dev.shape
            and references.dtype == allowed_fit.dtype == allowed_dev.dtype == bool
            and not (references & ~allowed_fit).any() and not (allowed_fit & allowed_dev).any(),
            "FiLM reference eligibility requires the authenticated FIT-only RNA mask")
    reference_groups = groups[fit[references[fit]]]
    eligible = dev[np.isin(groups[dev], reference_groups)]
    require(len(eligible) >= CONFIG["minimum_dev_rows"] and len(set(ids(data.study_ids)[eligible])) >= 2,
            "FiLM needs two DEV studies with sufficient predeclared same-study FIT RNA reference support")
    return eligible, {
        "candidate_dev_samples_sha256": canonical_sha256(tensor_tags(data.sample_ids, eligible)),
        "eligible_dev_count": len(eligible), "excluded_unanchored_dev_count": len(dev) - len(eligible),
    }


def rna_views(data, fit, dev, mode, anchor_needed):
    values = data.rna
    fit_values = take(values, fit)
    finite = torch.isfinite(fit_values)
    count = finite.sum(dim=0)
    means = torch.where(finite, fit_values, 0).sum(dim=0) / count.clamp_min(1)
    keep = count > 0
    require(bool(keep.any()), "No FIT RNA features have finite support")
    adjusted = values[:, keep]
    adjusted = torch.where(torch.isfinite(adjusted), adjusted, means[keep])
    if not anchor_needed:
        return adjusted, adjusted, None, None, None
    group_values = ids(data.anchor_groups)
    reference = ids(data.anchor_reference_mask)
    allowed_fit, allowed_dev, modes = map(ids, (data.fit_mask, data.dev_mask, data.modes))
    require(reference.dtype == allowed_fit.dtype == allowed_dev.dtype == bool
            and reference.shape == group_values.shape == allowed_fit.shape == allowed_dev.shape == modes.shape == (len(values),),
            "Anchors need authenticated group identities and a boolean reference mask")
    require(not (allowed_fit & allowed_dev).any() and not (reference & ~allowed_fit).any(),
            "Predeclared RNA anchor references must be exclusively authorized FIT")
    require(allowed_fit[fit].all() and allowed_dev[dev].all()
            and (modes[fit] == mode).all() and (modes[dev] == mode).all(),
            "Optimization and evaluation samples differ from their declared split or mode")
    _, groups = np.unique(group_values, return_inverse=True)
    selected = np.unique(np.r_[fit, dev])
    declared_groups = np.char.lower(np.char.strip(group_values[selected].astype(str)))
    require(not np.isin(declared_groups, ["", "unresolved", "unknown", "none"]).any(),
            "A task sample lacks a resolved authentic anchor group")
    eligible_refs = np.flatnonzero(reference & allowed_fit & (modes == mode)
                                  & np.isin(groups, groups[selected]))
    require(len(eligible_refs) > 0, "No predeclared FIT RNA anchor references exist for this task and mode")
    require(np.isin(groups[selected], groups[eligible_refs]).all(), "A task group has no fixed FIT RNA anchor")
    centered = torch.zeros_like(adjusted)
    for group in np.unique(groups[selected]):
        rows = selected[groups[selected] == group]
        refs = eligible_refs[groups[eligible_refs] == group]
        centered[rows] = take(adjusted, rows) - take(adjusted, refs).mean(dim=0)
    group_tensor = torch.as_tensor(groups.copy(), dtype=torch.long, device=values.device)
    priors = sample_priors(data, eligible_refs) if getattr(data, "condition_priors", None) is not None else None
    anchor = AnchorReference(take(adjusted, eligible_refs), take(group_tensor, eligible_refs), mode, priors=priors)
    sample_ids = ids(data.sample_ids)
    studies = ids(data.study_ids)
    require(sample_ids.shape == studies.shape == (len(values),), "Anchor sample and study identities differ from RNA")
    population = [[str(sample_ids[row]), str(studies[row]), str(group_values[row]), mode] for row in eligible_refs]
    anchor_identity = {
        "role": "predeclared_fit_rna_only",
        "reference_count": len(eligible_refs),
        "reference_mask_sha256": identity_of_array(np.isin(np.arange(len(values)), eligible_refs)),
        "ordered_reference_population_sha256": canonical_sha256(population),
        "reference_group_ids_sha256": identity_of_array(anchor.group_ids),
        "reference_rna_sha256": identity_of_array(anchor.rna),
        "optimization_fit_overlap_count": int(np.isin(eligible_refs, fit).sum()),
        "reference_count_in_evaluation_studies": int(np.isin(studies[eligible_refs], studies[dev]).sum()),
    }
    if priors is not None:
        anchor_identity.update(reference_pathway_sha256=identity_of_array(priors.pathway),
                               reference_corum_sha256=identity_of_array(priors.corum))
    return adjusted, centered, group_tensor, anchor, anchor_identity


def fit_site_components(data, context, fit_sites, centered, directions):
    kinase = data.site_features.kinase404
    reference = fit_projection(take(kinase, fit_sites), directions, NUMERIC["teacher_rank_relative_tolerance"])
    motif = reference.apply(take(kinase, context))
    if centered:
        parents = ids(data.parent_keys)
        for parent in np.unique(parents[context]):
            block = parents[context] == parent
            fit_block = block & np.isin(context, fit_sites)
            centre_block = fit_block if bool(fit_block.any()) else block
            motif[block] = motif[block] - motif[centre_block].mean(dim=0)
    return motif, reference.identity()


def scaffold_switch_teacher(data, context, fit_sites, motif):
    features = data.site_features
    require(features.parent_pool_mean is not None and features.parent_pool_std is not None,
            "Site-tower positive teacher requires the full-length ESM2 parent pool")
    parents = ids(features.parent_ids)
    train_parents = np.unique(parents[fit_sites])
    require(len(train_parents) >= CONFIG["minimum_scored_parents"],
            "Full-length parent contrast needs genuine S0 reference parents")
    parent_fit = features.parent_pool_mean.index_select(
        0, torch.as_tensor(train_parents, dtype=torch.long, device=features.parent_ids.device))
    orientation = fit_projection(parent_fit, 1, NUMERIC["teacher_rank_relative_tolerance"])
    all_scores = orientation.apply(features.parent_pool_mean)[:, 0]
    midpoint = all_scores.index_select(
        0, torch.as_tensor(train_parents, dtype=torch.long, device=all_scores.device)).median()
    parent_polarity = torch.where(all_scores >= midpoint, 1.0, -1.0)
    fit_sign = parent_polarity.index_select(
        0, torch.as_tensor(train_parents, dtype=torch.long, device=parent_polarity.device))
    require(bool((fit_sign > 0).any()) and bool((fit_sign < 0).any()),
            "Selected FIT parents need both sides of the ESM2 fold contrast")
    polarity = parent_polarity.index_select(
        0, features.parent_ids.index_select(
            0, torch.as_tensor(context, dtype=torch.long, device=features.parent_ids.device)))
    augmented = motif.clone()
    require(augmented.shape[1] >= 2, "Parent-switch teacher needs two activity coordinates")
    augmented[:, 1] = motif[:, 0] * polarity
    evidence = {"schema": "rev22_site_parent_switch_teacher_v1",
                "parent_embedding_source": "full_length_esm2_l33_mean",
                "parent_orientation": orientation.identity(),
                "fit_parent_count": len(train_parents),
                "fit_positive_polarity_count": int((fit_sign > 0).sum()),
                "fit_negative_polarity_count": int((fit_sign < 0).sum()),
                "fit_parent_axis_sha256": identity_of_array(train_parents),
                "parent_polarity_sha256": identity_of_array(parent_polarity),
                "rule": "second_kinase_direction=first_kinase_motif_times_esmpool_parent_polarity"}
    return augmented, evidence


def scatter_teacher(activities, motif, context, fit_rows, fit_sites):
    support = np.searchsorted(context, fit_sites)
    scale = rms(finite_view(take(activities, fit_rows) @ take(motif, support).T / math.sqrt(motif.shape[1])))
    require(scale > NUMERIC["teacher_nonzero_abs_tolerance"], "Teacher has zero FIT support")
    return activities, motif, 1.0 / (scale * math.sqrt(motif.shape[1]))


def geometry_identity(geometry):
    return canonical_sha256({str(key): {"indices": identity_of_array(value.site_indices),
                                        "distances_angstrom": identity_of_array(value.distances)}
                             for key, value in sorted(geometry.items())})


@dataclass
class Assay:
    data: object
    name: str
    mode: str
    fit: np.ndarray
    dev: np.ndarray
    context: np.ndarray
    fit_sites: np.ndarray
    dev_sites: np.ndarray
    rna: torch.Tensor
    groups: torch.Tensor | None
    anchor: AnchorReference | None
    teacher: tuple
    permutation: dict
    binding: dict
    fit_pairs: np.ndarray | None = None
    dev_pairs: np.ndarray | None = None
    alpha: torch.Tensor | None = None
    extra: object = None
    fit_observations: torch.Tensor | None = None
    support_weights: torch.Tensor | None = None
    paired_control_rows: np.ndarray | None = None

    def target(self, rows, site_subset):
        activities, motif, scale = self.teacher
        positions = np.searchsorted(self.context, site_subset)
        return (take(activities, rows) @ take(motif, positions).T) * scale


def make_assay(data, name, mode):
    directions = {"site_tower": 4, "film": 128, "condition_anchor": 8, "ptm_bridge": 1, "f_slope": 4}[name]
    needs_anchor = name in ("film", "condition_anchor", "ptm_bridge")
    is_pair = name == "condition_anchor"
    anchor_definition = candidate_dev_binding = None
    if name == "film":
        reference_data = getattr(data, "film_reference_inputs", None)
        require(reference_data is not None, getattr(data, "film_reference_blocked",
                "The verified FIT study-mean RNA reference population is unavailable"))
        data = reference_data
        anchor_definition = data.anchor_reference_definition
        require(anchor_definition["method"] == PLAN["modules"]["film"]["reference_method"],
                "Executed FiLM anchor reference method differs from the preregistered definition")
    if is_pair:
        paired_data = getattr(data, "condition_reference_inputs", None)
        require(paired_data is not None, getattr(data, "condition_reference_blocked",
                "Verified ordered tumor state counterparts are unavailable"))
        data = paired_data
    if name == "ptm_bridge":
        bridge_data = getattr(data, "ptm_bridge_reference_inputs", None)
        if bridge_data is not None:
            data = bridge_data
        require(getattr(data, "ptm_bridge", None) is not None,
                getattr(data, "ptm_bridge_blocked",
                        "Missing authorized three-modal alignment/no-RNA training/pure-RNA state transfer binding"))
    if needs_anchor:
        priors = getattr(data, "condition_priors", None)
        definition = getattr(data, "condition_prior_definition", None)
        require(isinstance(priors, ConditionPriors) and isinstance(definition, dict)
                and bool(definition) and tuple(priors.pathway.shape) == (len(data.sample_ids), 305)
                and priors.corum.ndim == 2 and priors.corum.shape[0] == len(data.sample_ids)
                and priors.corum.shape[1] > 0 and bool(torch.isfinite(priors.pathway).all())
                and bool(torch.isfinite(priors.corum).all()),
                getattr(data, "condition_prior_blocked", "Authentic RNA-derived pathway305 and CORUM priors are required"))
    fit_mask, dev_mask = ids(data.fit_mask), ids(data.dev_mask)
    modes = ids(data.modes)
    fit = np.flatnonzero(fit_mask & (modes == mode))
    dev = np.flatnonzero(dev_mask & (modes == mode))
    require(len(fit) >= max(16, directions + 1) and len(dev) >= CONFIG["minimum_dev_rows"],
            f"{mode} lacks the planned FIT/DEV sample population")
    if name == "film":
        dev, candidate_dev_binding = film_anchor_population(data, fit, dev)
        fit, dev = dev_study_split(data, fit, dev, name)
    f_site_support = None
    if name == "f_slope":
        supplied = getattr(data, "f0", None) is not None and getattr(data, "delta_protein", None) is not None
        if not supplied:
            require(data.frozen_f is not None, data.f_blocked)
            f_site_support = data.frozen_f.supported
    if name == "ptm_bridge":
        bridge = getattr(data, "ptm_bridge", None)
        require(bridge is not None, "Missing authorized three-modal alignment/no-RNA training/pure-RNA state transfer binding")
        validate_bridge(data, mode, bridge)
        fit = ids(bridge.alignment_fit_rows).astype(np.int64)
        dev = whole_donors(data, ids(bridge.transfer_dev_rows).astype(np.int64), CONFIG["maximum_dev_rows"])
        require(len(dev) >= CONFIG["minimum_dev_rows"],
                "Bridge transfer lacks enough independent DEV samples after whole-donor selection")
    fit_pairs = dev_pairs = None
    if is_pair:
        fit_pairs, dev_pairs = choose_condition_pairs(data, fit, dev)
        fit, dev = np.unique(fit_pairs.ravel()), np.unique(dev_pairs.ravel())
    elif name != "ptm_bridge":
        if name in ("film", "f_slope"):
            fit, dev = exchangeable_donors(data, fit), exchangeable_donors(data, dev)
        if name == "f_slope":
            study_arr = ids(data.study_ids)
            fit_big = [s for s in sorted(set(study_arr[fit]), key=order_key) if int((study_arr[fit] == s).sum()) >= 50]
            if len(fit_big) >= 2:
                fit = fit[np.isin(study_arr[fit], fit_big)]
            dev_big = [s for s in sorted(set(study_arr[dev]), key=order_key) if int((study_arr[dev] == s).sum()) >= 32]
            if len(dev_big) >= 1:
                dev = dev[np.isin(study_arr[dev], dev_big[:1])]
        dev = whole_donors(data, dev, CONFIG["maximum_dev_rows"])
        if name in ("film", "f_slope"):
            dev = exchangeable_donors(data, dev)
        require(len(fit) >= max(16, directions + 1), "FIT has too few exchangeable donor rows")
        require(len(dev) >= CONFIG["minimum_dev_rows"], "DEV has too few whole-donor rows for fixed scoring")
    require(not len(set(ids(data.donor_ids)[fit]) & set(ids(data.donor_ids)[dev])),
            "FIT and DEV donor populations overlap")

    context, fit_sites, dev_sites = site_selection(
        data, directions, f_site_support, fit_rows=fit if name == "site_tower" else None)
    if name == "ptm_bridge":
        fit_sites, dev_sites = split_bridge_parents(data, fit_sites, dev_sites)
    observations = counts = weights = controls = None
    if name == "site_tower":
        observations, counts, weights = fit_observation_weights(data, fit, fit_sites)
    if is_pair:
        declared_controls = getattr(data, "paired_control_rows", None)
        require(declared_controls is not None, "The authenticated paired-control row map is unavailable")
        controls = ids(declared_controls)
        require(controls.dtype.kind in "iu" and controls.shape == fit_mask.shape
                and np.array_equal(controls[fit_pairs], np.repeat(fit_pairs[:, :1], 2, axis=1))
                and np.array_equal(controls[dev_pairs], np.repeat(dev_pairs[:, :1], 2, axis=1)),
                "Paired-control routing differs from the authenticated ordered state pairs")
    f_input_proof = prove_f_inputs(data, fit[:1], fit_sites) if name == "f_slope" else None
    geometry = data.geometry_for_sites(context)
    observed_geometry = any(bool(torch.isfinite(item.distances).triu(diagonal=1).any()) for item in geometry.values())
    if name == "film":
        require(observed_geometry, "No authenticated off-diagonal geometry is available for the spatial FiLM control")
    ref_check_dev = np.unique(np.r_[dev, ids(bridge.alignment_dev_rows)]) if name == "ptm_bridge" else dev
    adjusted, centered, groups, anchor, anchor_identity = rna_views(data, fit, ref_check_dev, mode, needs_anchor)
    projection = fit_projection(take(centered, fit), directions, NUMERIC["teacher_rank_relative_tolerance"])
    activity = projection.apply(centered)
    motif, motif_identity = fit_site_components(data, context, fit_sites, True, directions)
    scaffold_teacher = None
    if name == "site_tower":
        motif, scaffold_teacher = scaffold_switch_teacher(data, context, fit_sites, motif)
    teacher = scatter_teacher(activity, motif, context, fit, fit_sites)
    alpha = None
    if name == "f_slope":
        raw_alpha, alpha_identity = fit_site_components(data, context, fit_sites, False, 1)
        alpha = 0.25 * raw_alpha.squeeze(1)
    permutation = {}
    parent_pool_permutation = None
    if name == "site_tower":
        rng = np.random.default_rng(SEED)
        for block in stable_groups(ids(data.parent_keys), context).values():
            shuffled = rng.permutation(block)
            shifted = np.roll(shuffled, 1) if len(shuffled) > 1 else shuffled
            permutation.update(zip(map(int, shuffled), map(int, shifted)))
        require(any(key != value for key, value in permutation.items()), "Site permutation did not change any rows")
        selected_parents = np.unique(ids(data.site_features.parent_ids)[context])
        shuffled = rng.permutation(selected_parents)
        parent_pool_permutation = np.arange(
            data.site_features.parent_pool_mean.shape[0], dtype=np.int64)
        parent_pool_permutation[shuffled] = np.roll(shuffled, 1)
        require(not np.array_equal(parent_pool_permutation[shuffled], shuffled),
                "Negative parent-context permutation must change its identity")
    elif name in ("film", "f_slope"):
        permutation = donor_permutation(data, fit) | donor_permutation(data, dev)
    elif is_pair:
        permutation = {"fit_pairs": pair_permutation(data, fit_pairs).tolist(),
                       "dev_pairs": pair_permutation(data, dev_pairs).tolist()}
    if name == "ptm_bridge":
        permutation = bridge_permutation(bridge)
    mask_identity = {
        "fit_samples": tensor_tags(data.sample_ids, fit),
        "dev_samples": tensor_tags(data.sample_ids, dev),
        "context_sites": tensor_tags(data.site_keys, context),
        "fit_sites": tensor_tags(data.site_keys, fit_sites),
        "dev_sites": tensor_tags(data.site_keys, dev_sites),
    }
    heldout = CONTRACT["modules"][name]["required_heldout_axes"]
    masks = [
        ("site", mask_identity["fit_sites"], mask_identity["dev_sites"]),
        ("study", tensor_tags(data.study_ids, fit), tensor_tags(data.study_ids, dev)),
        ("state", tensor_tags(data.state_ids, fit), tensor_tags(data.state_ids, dev))]
    if name == "ptm_bridge":
        masks.append(("parent", tensor_tags(data.parent_keys, fit_sites), tensor_tags(data.parent_keys, dev_sites)))
    axis_masks = {key: axis(left, right, key in heldout) for key, left, right in masks}
    score_identity = canonical_sha256({key: mask_identity[key] for key in ("dev_samples", "dev_sites")})
    fit_identity = canonical_sha256({key: mask_identity[key] for key in ("fit_samples", "fit_sites")})
    pair_identity = None if not is_pair else canonical_sha256(
        {"fit": ids(data.sample_ids)[fit_pairs].tolist(), "dev": ids(data.sample_ids)[dev_pairs].tolist()})
    binding = {"axis_masks": axis_masks, "mode": mode, "fit_population_sha256": fit_identity,
               "dev_population_sha256": score_identity, "state_pair_mask_sha256": pair_identity,
               "input_selection_sha256": canonical_sha256(mask_identity),
               "geometry_sha256": geometry_identity(geometry),
               "measured_offdiagonal_geometry_available": observed_geometry,
               "permutation_mapping_object_sha256": canonical_sha256(permutation_payload(permutation)),
               "teacher_transforms": {"rna": projection.identity(), "motif": motif_identity, "scale": teacher[2]}}
    catalogue = ids(data.site_features.parent_ids)
    parent_counts = np.bincount(catalogue)
    batch_counts = np.bincount(catalogue[context], minlength=len(parent_counts))
    require(len(catalogue) == CONTRACT["site_axis_size"] and len(parent_counts) == HUMAN_PARENT_COUNT
            and (parent_counts > 0).all() and np.array_equal(batch_counts[batch_counts > 0], parent_counts[batch_counts > 0]),
            "Static projection needs complete selected parent contexts from the 133113-site catalogue")
    binding["complete_parent_context"] = {
        "catalogue_parent_axis_sha256": identity_of_array(catalogue),
        "catalogue_parent_counts_sha256": identity_of_array(parent_counts),
        "catalogue_site_count": len(catalogue), "catalogue_parent_count": len(parent_counts),
        "context_site_count": len(context), "context_parent_count": int((batch_counts > 0).sum()),
    }
    if scaffold_teacher is not None:
        binding["scaffold_switch_teacher"] = scaffold_teacher
        binding["negative_parent_pool_permutation_sha256"] = identity_of_array(parent_pool_permutation)
    if observations is not None:
        binding["fit_support_weights"] = {"counts_sha256": identity_of_array(counts),
            "weights_sha256": identity_of_array(weights), "fit_observation_mask_sha256": identity_of_array(observations),
            "rule": "min(sqrt(n_s/200),1)", "fit_observed_cells": int(observations.sum())}
    if anchor is not None:
        binding["anchor_reference"] = anchor_identity
        binding["anchor_reference_sha256"] = canonical_sha256(anchor_identity)
        binding["dual_stream_condition_priors"] = {"definition": definition,
            "pathway_sha256": identity_of_array(priors.pathway), "corum_sha256": identity_of_array(priors.corum),
            "pathway_width": priors.pathway.shape[1], "corum_width": priors.corum.shape[1]}
    if name == GLOBAL_BUDGET_MODULE:
        ordered_budget_population = {"samples": tensor_tags(data.sample_ids, dev_pairs.ravel()),
                                     "sites": tensor_tags(data.site_keys, dev_sites)}
        binding["overall_dynamic_budget"] = {
            "source_module": GLOBAL_BUDGET_MODULE,
            "population_mask_sha256": canonical_sha256(ordered_budget_population),
            "sample_rows": len(ordered_budget_population["samples"]),
            "scored_sites": len(ordered_budget_population["sites"]),
            "condition_enabled": True, "residual_enabled": True, "checkpoint_arm": "positive",
        }
        binding["paired_condition_source"] = {
            "definition": data.condition_pair_definition,
            "training_allowed_read_events": list(data.access_events),
            "identity_only_read_events": list(data.metadata_access_events),
            "optimization_fit_pair_count": len(fit_pairs), "heldout_dev_pair_count": len(dev_pairs),
            "optimization_fit_studies": sorted(set(tensor_tags(data.study_ids, fit))),
            "heldout_dev_studies": sorted(set(tensor_tags(data.study_ids, dev))),
            "paired_control_row_map_sha256": identity_of_array(controls),
            "scoring_route": "control", "overall_rms_route": "study",
        }
    if name == "f_slope":
        binding["teacher_transforms"]["alpha"] = alpha_identity
        binding["fit_input_proof"] = f_input_proof
    extra = parent_pool_permutation if name == "site_tower" else None
    if name == "ptm_bridge":
        binding["bridge"] = bridge_input_identity(bridge)
        extra, extra_identity = fit_bridge_teacher(data, bridge, context, fit_sites, motif, mode=mode)
        binding["bridge_teacher"] = extra_identity
    if name == "film":
        binding["anchor_reference_definition"] = anchor_definition
        binding["anchor_supported_candidates"] = candidate_dev_binding
        extra = geometry_neighbor_teacher(data, context, fit, fit_sites, activity, motif)
        binding["neighbor_teacher_scale"] = extra[1]
    return Assay(data, name, mode, fit, dev, context, fit_sites, dev_sites, adjusted, groups, anchor,
                 teacher, permutation, binding, fit_pairs, dev_pairs, alpha, extra, observations, weights, controls)


def pair_labels(data, pairs):
    states = ids(data.state_ids)
    return np.asarray([f"{states[left]}->{states[right]}" for left, right in pairs])


def geometry_neighbor_teacher(data, context, fit, fit_sites, activity, motif):
    geometry = data.geometry_for_sites(context)
    result = []
    for group in geometry.values():
        local = ids(group.site_indices)
        distance = group.distances.to(motif.device)
        neighbors = torch.isfinite(distance) & (distance <= 12)
        neighbors.fill_diagonal_(False)
        if not bool(neighbors.any()):
            continue
        scores = activity[:, 0, None, None] * take(motif[:, 0], local)[None, None, :]
        scores = scores.expand(-1, len(local), -1).masked_fill(~neighbors, -torch.inf)
        weights = scores.masked_fill(~neighbors.any(dim=1)[None, :, None], 0).softmax(dim=-1)
        neighbor_values = weights @ take(motif[:, 1], local)
        value = activity[:, 1, None] * neighbor_values * neighbors.any(dim=1)
        result.append((local, value))
    require(bool(result), "No finite real <=12 Angstrom within-parent neighbor supports exist")
    output = motif.new_zeros((activity.shape[0], len(context)))
    for local, values in result:
        output[:, local] = values
    value = rms(finite_view(subset(output, fit, np.searchsorted(context, fit_sites))))
    require(value > NUMERIC["teacher_nonzero_abs_tolerance"], "The fixed 12 Angstrom teacher has zero FIT support")
    return output, 1.0 / value


def split_geometries(data, context, content_rows):
    original = data.geometry_for_sites(context)
    if np.array_equal(context, content_rows):
        return original
    permutation = np.searchsorted(context, content_rows)
    reordered = {}
    for key, record in original.items():
        group = ids(record.site_indices)
        local = np.searchsorted(group, permutation[group])
        require(np.array_equal(group[local], permutation[group]), "Site permutation crossed a mother-protein group")
        permuted = subset(record.distances, local, local)
        reordered[key] = ParentGeometry(record.site_indices, permuted)
    return reordered


def batch_site_features(assay, context, negative):
    rows = context
    if negative and assay.name == "site_tower":
        rows = np.asarray([assay.permutation[int(i)] for i in context])
    features = feature_take(assay.data.site_features, rows)
    geometry = split_geometries(assay.data, context, rows)
    if negative and assay.name == "site_tower" and assay.extra is not None:
        perm = torch.as_tensor(assay.extra, dtype=torch.long, device=features.parent_ids.device)
        feature_fields = {key: getattr(features, key) for key in SITE_WIDTHS}
        features = SiteFeatures(**feature_fields, parent_ids=features.parent_ids,
            catalogue_indices=features.catalogue_indices,
            parent_pool_mean=features.parent_pool_mean.index_select(0, perm),
            parent_pool_std=features.parent_pool_std.index_select(0, perm))
    return features, geometry


def forward(model, assay, rows, context, *, negative=False, ablation=None, return_loadings=False,
            f_active=False, no_delta_p=False, use_study_anchor=False, unanchored_condition=False):
    data = assay.data
    sites, geometry = batch_site_features(assay, context, negative)
    rna_rows = rows
    if negative and assay.name == "film":
        rna_rows = np.asarray([assay.permutation[int(i)] for i in rows])
    rna = take(assay.rna, rna_rows)
    groups = take(assay.groups, rna_rows) if assay.groups is not None else None
    anchor = assay.anchor
    priors = sample_priors(data, rna_rows) if anchor is not None else None
    if unanchored_condition:
        zero_rna = rna.new_zeros((1, rna.shape[1]))
        zero_group = torch.zeros(1, dtype=torch.long, device=rna.device)
        zero_priors = None
        if priors is not None:
            zero_priors = ConditionPriors(
                priors.pathway.new_zeros((1, priors.pathway.shape[1])),
                priors.corum.new_zeros((1, priors.corum.shape[1])),
            )
        groups = torch.zeros(len(rna_rows), dtype=torch.long, device=rna.device)
        anchor = AnchorReference(zero_rna, zero_group, assay.mode, priors=zero_priors, route="study")
    elif assay.name == "condition_anchor" and not use_study_anchor:
        controls = assay.paired_control_rows[rna_rows]
        refs = np.unique(controls)
        groups = torch.as_tensor(controls, device=rna.device, dtype=torch.long)
        anchor = AnchorReference(take(assay.rna, refs), torch.as_tensor(refs, device=rna.device, dtype=torch.long),
                                 assay.mode, priors=sample_priors(data, refs), route="control")
    if f_active:
        input_rows = np.asarray([assay.permutation[int(i)] for i in rows]) if negative and not no_delta_p else rows
        f0 = data.frozen_f.f0(rows, context) if data.frozen_f is not None else subset(data.f0, rows, context)
        delta_p = f_delta_protein(data, input_rows)
        if no_delta_p:
            delta_p = torch.zeros_like(delta_p)
    else:
        f0 = rna.new_zeros((len(rows), len(context)))
        delta_p = rna.new_zeros((len(rows), int(sites.parent_ids.max()) + 1))
    return model(rna, sites, f0, delta_p, mode=assay.mode, sample_groups=groups,
                 anchor_reference=anchor, condition_priors=priors, geometry=geometry, sample_chunk_size=8,
                 interventions=ablation, return_loadings=return_loadings)


def f_delta_protein(data, rows):
    if data.frozen_f is not None:
        return data.frozen_f.delta_protein(rows)
    return take(data.delta_protein, rows)


def prove_f_inputs(data, rows, sites):
    require(len(rows) == 1 and bool(ids(data.fit_mask)[rows].all()) and not bool(ids(data.dev_mask)[rows].any()),
            "The one-row F0 and deltaP proof must use only selected FIT RNA")
    try:
        f0 = data.frozen_f.f0(rows, sites) if data.frozen_f is not None else subset(data.f0, rows, sites)
        delta_p = f_delta_protein(data, rows)
        parents = int(data.site_features.parent_ids.max()) + 1
    except (OSError, ValueError, RuntimeError, TypeError, IndexError, KeyError) as exc:
        raise TaskBlocked(f"FIT RNA-derived F0/deltaP input proof could not execute: {exc}") from exc
    require(tuple(f0.shape) == (1, len(sites)) and tuple(delta_p.shape) == (1, parents)
            and bool(torch.isfinite(f0).all()) and bool(torch.isfinite(delta_p).all()),
            "FIT RNA-derived F0/deltaP proof has invalid shape or nonfinite values")
    return {"role": "FIT", "sample_sha256": canonical_sha256(tensor_tags(data.sample_ids, rows)),
            "sites_sha256": canonical_sha256(tensor_tags(data.site_keys, sites)),
            "f0_sha256": identity_of_array(f0), "delta_p_sha256": identity_of_array(delta_p),
            "f0_shape": list(f0.shape), "delta_p_shape": list(delta_p.shape)}


def initial_model(assay, *, conditional_only=False, zero_steady_bias=False):
    _disable_cuda_tf32()
    torch.manual_seed(SEED)
    corum = assay.data.condition_priors.corum.shape[1] if assay.anchor is not None else None
    model = HumanSharedProgram(assay.rna.shape[1], corum_dim=corum,
        catalogue_parent_ids=assay.data.site_features.parent_ids).to(device=assay.rna.device, dtype=assay.rna.dtype)
    if conditional_only:
        with torch.no_grad():
            model.steady_program.weight.zero_()
            if assay.name != "condition_anchor" or zero_steady_bias:
                model.steady_program.bias.zero_()
        model.steady_program.requires_grad_(False)
    return model


def gradient_norm(parameters):
    total = sum(float(value.grad.detach().double().square().sum())
                for value in parameters if value.grad is not None)
    return math.sqrt(total)


def save_parameters(model):
    return {key: value.detach().cpu().clone() for key, value in model.named_parameters()}


def relative_update(named, initial):
    distance = 0.0
    baseline = 0.0
    for name, value in named:
        previous = initial[name].double()
        offset = value.detach().cpu().double() - previous
        distance += float(offset.square().sum())
        baseline += float(previous.square().sum())
    return math.sqrt(distance) / max(math.sqrt(baseline), 1e-12)


class Progress:
    def __init__(self, model, groups):
        named = dict(model.named_parameters())
        self.groups = {key: [(name, value) for name, value in named.items() if predicate(name)]
                       for key, predicate in groups.items()}
        self.initial = save_parameters(model)
        self.gradient = dict.fromkeys(groups, 0.0)
        self.film_gradient = dict.fromkeys((f"film{depth}_{term}_gradient_norm"
                                            for depth in (1, 2, 3) for term in ("gamma", "beta")), 0.0)

    def capture(self, model):
        for name, parameters in self.groups.items():
            self.gradient[name] = max(self.gradient[name], gradient_norm(value for _, value in parameters))
        for depth in (1, 2, 3):
            layer = getattr(model.site_tower, f"film{depth}")
            grad = layer.parameters_from_condition.last.weight.grad
            if grad is None:
                continue
            for term, part in zip(("gamma", "beta"), grad.split(layer.width, dim=0)):
                name = f"film{depth}_{term}_gradient_norm"
                self.film_gradient[name] = max(self.film_gradient[name], float(torch.linalg.vector_norm(part)))

    def report(self):
        result = {}
        for name, parameters in self.groups.items():
            result[f"{name}_gradient_norm"] = self.gradient[name]
            result[f"{name}_relative_parameter_update"] = relative_update(parameters, self.initial)
        return result


def parents_for_fit(assay):
    values = ids(assay.data.parent_keys)
    labels = set(values[assay.fit_sites])
    return sorted(labels)


def optimizer(parameters):
    return torch.optim.AdamW(parameters, lr=OPT["learning_rate"], weight_decay=OPT["weight_decay"])


def batch_generator(assay, pair_mode=False):
    rng = np.random.default_rng(SEED)
    parents = parents_for_fit(assay)
    parent = ids(assay.data.parent_keys)
    candidates = len(assay.fit_pairs) if pair_mode else len(assay.fit)
    while True:
        sample = rng.choice(candidates, size=min(candidates, CONFIG["batch_samples"]), replace=False)
        picked = rng.choice(parents, size=min(len(parents), CONFIG["batch_parents"]), replace=False)
        context = assay.context[np.isin(parent[assay.context], picked)]
        fit_sites = assay.fit_sites[np.isin(parent[assay.fit_sites], picked)]
        yield sample if pair_mode else assay.fit[sample], context, fit_sites


def train_dynamic(assay, film, *, negative=False, neighbor=False, steps=None, model=None,
                  unanchored_condition=False):
    conditional_only = assay.name in ("film", "condition_anchor")
    model = model if model is not None else initial_model(
        assay, conditional_only=conditional_only, zero_steady_bias=unanchored_condition
    )
    film_sched = None
    film_anchor_params = None
    film_anchor_reg = float(OPT.get("film_anchor_reg", 0.05))
    if assay.name == "film" and len(assay.fit) >= 32 and len(assay.fit_sites) >= 32:
        with torch.no_grad():
            fit_rna_rows = (
                np.asarray([assay.permutation[int(i)] for i in assay.fit])
                if negative else assay.fit
            )
            raw_fit_tensor = take(assay.rna, fit_rna_rows).detach()
            z_all_fit = model.condition_encoder.rna_norm(raw_fit_tensor).detach().float()
            raw_fit = raw_fit_tensor.float()
            all_groups = ids(assay.groups) if assay.groups is not None else np.zeros(len(assay.rna), dtype=np.int64)
            fit_groups = all_groups[fit_rna_rows]
            ref_mask_arr = (
                ids(assay.data.anchor_reference_mask) & ids(assay.data.fit_mask) & (ids(assay.data.modes) == assay.mode)
                if getattr(assay.data, "anchor_reference_mask", None) is not None else None
            )
            raw_centered = raw_fit.clone()
            norm_centered = z_all_fit.clone()
            for group_id in np.unique(fit_groups):
                group_sel = torch.as_tensor(fit_groups == group_id, device=z_all_fit.device)
                if ref_mask_arr is not None:
                    ref_rows_group = np.flatnonzero(ref_mask_arr & (all_groups == group_id))
                    if len(ref_rows_group) > 0:
                        ref_rna_group = take(assay.rna, ref_rows_group).detach()
                        raw_mean = ref_rna_group.float().mean(0)
                        norm_mean = model.condition_encoder.rna_norm(ref_rna_group).detach().float().mean(0)
                    else:
                        raw_mean = raw_fit[group_sel].mean(0)
                        norm_mean = z_all_fit[group_sel].mean(0)
                else:
                    raw_mean = raw_fit[group_sel].mean(0)
                    norm_mean = z_all_fit[group_sel].mean(0)
                raw_centered[group_sel] = raw_fit[group_sel] - raw_mean
                norm_centered[group_sel] = z_all_fit[group_sel] - norm_mean
            rna_rank = min(128, norm_centered.shape[0] - 1, norm_centered.shape[1])
            raw_rna_proj = fit_projection(raw_centered, rna_rank, NUMERIC["teacher_rank_relative_tolerance"])
            fit_rna_activity = raw_rna_proj.apply(raw_centered).to(norm_centered)
            rna_u, rna_s, rna_vt = torch.linalg.svd(norm_centered, full_matrices=False)
            rna_ridge = (0.005 * rna_s[0].square()).clamp_min(1e-12)
            rna_skip_weights = (rna_vt.T * (rna_s / (rna_s.square() + rna_ridge))[None, :]) @ (rna_u.T @ fit_rna_activity)
            model.condition_encoder.rna_skip.weight.zero_()
            model.condition_encoder.rna_skip.bias.zero_()
            model.condition_encoder.rna_skip.weight[:rna_rank].copy_(
                rna_skip_weights.T.to(model.condition_encoder.rna_skip.weight)
            )
            carrier_bias = 36.0
            model.condition_encoder.rna_skip.bias[128:192] = carrier_bias
            model.condition_encoder.rna_skip.bias[192:256] = -carrier_bias
            for param in model.condition_encoder.network.parameters():
                param.mul_(1e-4)
            if model.condition_encoder.corum_dim is not None:
                for param in model.condition_encoder.prior_network.parameters():
                    param.mul_(1e-4)
                for param in model.condition_encoder.merge.parameters():
                    param.mul_(1e-4)

            fit_kinase_raw = take(assay.data.site_features.kinase404, assay.fit_sites).detach().float()
            motif_rank = min(model.site_tower.motif_linear.out_features, len(fit_kinase_raw) - 1, fit_kinase_raw.shape[1])
            kinase_proj = fit_projection(fit_kinase_raw, motif_rank, NUMERIC["teacher_rank_relative_tolerance"])
            fit_motif_uncentered = kinase_proj.apply(fit_kinase_raw).to(fit_kinase_raw)
            kinase_centered = (fit_kinase_raw - fit_kinase_raw.mean(dim=-1, keepdim=True)) / 33.3
            kinase_design = torch.cat(
                [kinase_centered, torch.ones((len(kinase_centered), 1), device=kinase_centered.device, dtype=kinase_centered.dtype)],
                dim=1,
            )
            kinase_u, kinase_s, kinase_vt = torch.linalg.svd(kinase_design, full_matrices=False)
            kinase_ridge = (1e-5 * kinase_s[0].square()).clamp_min(1e-12)
            motif_weights_aug = (
                kinase_vt.T * (kinase_s / (kinase_s.square() + kinase_ridge))[None, :]
            ) @ (kinase_u.T @ fit_motif_uncentered)
            model.site_tower.motif_linear.weight.zero_()
            model.site_tower.motif_linear.bias.zero_()
            model.site_tower.motif_linear.weight[:motif_rank].copy_(
                motif_weights_aug[:-1, :motif_rank].T.to(model.site_tower.motif_linear.weight)
            )
            model.site_tower.motif_linear.bias[:motif_rank].copy_(
                motif_weights_aug[-1, :motif_rank].to(model.site_tower.motif_linear.bias)
            )
            model.site_tower.scaffold_linear[1].weight.zero_()
            model.site_tower.scaffold_linear[1].bias.zero_()
            model.site_tower.scaffold_cross.weight.zero_()
            model.site_tower.scaffold_cross.bias.zero_()
            eye_hidden = torch.eye(
                model.site_tower.motif_linear.out_features,
                device=fit_kinase_raw.device,
                dtype=model.site_tower.scaffold_cross.weight.dtype,
            )
            model.site_tower.scaffold_cross.weight[:, :eye_hidden.shape[1]].copy_(eye_hidden / 0.35)
            for shallow_block in model.site_tower.shallow.values():
                for param in shallow_block.parameters():
                    param.mul_(1e-3)
            for param in model.site_tower.parent_context.parameters():
                param.mul_(1e-3)
            for param in model.site_tower.parent_gate.parameters():
                param.mul_(1e-3)
            model.site_tower.shallow_norm.weight.fill_(1e-3)
            model.site_tower.shallow_norm.bias.zero_()

            motif_row_std = max(float(fit_motif_uncentered.std(dim=-1, unbiased=False).mean().item()), 1e-4)
            att = model.site_tower.parent_attention
            hidden_dim = att.width
            att.pre_norm.weight.fill_(motif_row_std)
            att.pre_norm.bias.zero_()
            att.qkv.weight.zero_()
            att.qkv.bias.zero_()
            att.qkv.weight[2 * hidden_dim:, :].copy_(
                torch.eye(hidden_dim, device=fit_kinase_raw.device, dtype=att.qkv.weight.dtype)
            )
            att.distance_strength.fill_(-10.0)
            att.output.weight.copy_(-torch.eye(hidden_dim, device=fit_kinase_raw.device, dtype=att.output.weight.dtype))
            att.output.bias.zero_()
            for param in att.ffn.parameters():
                param.mul_(1e-3)

            fit_site_parents = ids(assay.data.parent_keys)[assay.fit_sites]
            fit_motif_parent_centered = fit_motif_uncentered.clone()
            for parent_key in np.unique(fit_site_parents):
                parent_sel = fit_site_parents == parent_key
                fit_motif_parent_centered[parent_sel] = (
                    fit_motif_uncentered[parent_sel] - fit_motif_uncentered[parent_sel].mean(0, keepdim=True)
                )
            fit_target_rms = float(
                (fit_rna_activity @ fit_motif_parent_centered.T / math.sqrt(max(motif_rank, 1))).square().mean().sqrt()
            )
            target_scale_est = 1.0 / (max(fit_target_rms, 1e-4) * math.sqrt(max(motif_rank, 1)))

            _, cond_fit, _ = model.condition_encoder.anchored(
                take(assay.rna, fit_rna_rows), mode=assay.mode,
                sample_groups=take(assay.groups, fit_rna_rows), reference=assay.anchor,
                condition_priors=sample_priors(assay.data, fit_rna_rows),
            )
            cond_radius_fit = float(((cond_fit.square().mean(dim=-1) + 1e-6).sqrt() - 1e-3).mean().item())

            carrier_scale = math.sqrt(128.0 * carrier_bias * carrier_bias / 256.0)
            for cond_head in (
                model.condition_program,
                model.site_tower.film1.parameters_from_condition,
                model.site_tower.film2.parameters_from_condition,
                model.site_tower.film3.parameters_from_condition,
            ):
                cond_head.hidden.weight.zero_()
                cond_head.hidden.bias.zero_()
                cond_head.hidden.weight[:rna_rank, :rna_rank].copy_(
                    (0.35 * carrier_scale) * torch.eye(rna_rank, device=fit_kinase_raw.device, dtype=cond_head.hidden.weight.dtype)
                )
                cond_head.hidden.bias[:rna_rank].fill_(3.0)

            model.site_tower.log_tau_div.fill_(-6.0)
            model.site_tower.program_projection.weight.zero_()
            model.site_tower.program_projection.bias.zero_()
            prog_lo_rank = min(64, motif_rank)
            model.site_tower.program_projection.weight[:prog_lo_rank, :prog_lo_rank].copy_(
                2.5 * torch.eye(prog_lo_rank, device=fit_kinase_raw.device, dtype=model.site_tower.program_projection.weight.dtype)
            )
            prog_hi_rank = min(64, max(motif_rank - 64, 0))
            if prog_hi_rank > 0:
                model.site_tower.program_projection.weight[:prog_hi_rank, 64:64 + prog_hi_rank].copy_(
                    2.5 * torch.eye(prog_hi_rank, device=fit_kinase_raw.device, dtype=model.site_tower.program_projection.weight.dtype)
                )

            film_d0_mean = max(float(OPT.get("film_d0_mean", 0.055)), 1e-6)
            film1_fraction = float(OPT.get("film_f1_frac", 0.02))
            film_scale_mult = float(OPT.get("film_scale_mult", 1.25))
            model.condition_program.last.weight[:, -1] = film_d0_mean / max(cond_radius_fit, 1e-4)
            film_diag_scale = (target_scale_est * film_scale_mult / film_d0_mean) / (1.5 * 0.35)
            film_diag_rank = min(rna_rank, hidden_dim)
            eye_diag = torch.eye(
                film_diag_rank,
                device=fit_kinase_raw.device,
                dtype=model.site_tower.film1.parameters_from_condition.last.weight.dtype,
            )
            model.site_tower.film1.parameters_from_condition.last.weight[:film_diag_rank, :film_diag_rank].copy_(
                film1_fraction * film_diag_scale * eye_diag
            )
            model.site_tower.film2.parameters_from_condition.last.weight[:film_diag_rank, :film_diag_rank].copy_(
                (1.0 - film1_fraction) * film_diag_scale * eye_diag
            )
            film_anchor_params = [(p, p.detach().clone()) for p in model.parameters() if p.requires_grad]
    model.train()
    if assay.name == "film":
        fast_prefixes = (
            "condition_program.", "site_tower.film1.", "site_tower.film2.", "site_tower.film3.",
            "site_tower.program_projection.", "site_tower.parent_attention.", "site_tower.log_tau_div",
        )
        fast_params, slow_params = [], []
        for pname, pvalue in model.named_parameters():
            if not pvalue.requires_grad:
                continue
            if pname.startswith(fast_prefixes):
                fast_params.append(pvalue)
            else:
                slow_params.append(pvalue)
        fast_lr = float(OPT.get("film_fast_lr", 1e-4))
        slow_lr = float(OPT.get("film_slow_lr", 1e-5))
        opt = torch.optim.AdamW([
            {"params": fast_params, "lr": fast_lr, "weight_decay": 1e-4},
            {"params": slow_params, "lr": slow_lr, "weight_decay": 1e-3},
        ])
        total_steps = max(OPT["steps"][assay.name] if steps is None else steps, 1)
        warmup = min(25, max(total_steps // 20, 1))
        film_sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda s: (
                (s + 1) / warmup if s < warmup else
                0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1)))
            ),
        )
    else:
        opt = optimizer(value for value in model.parameters() if value.requires_grad)
    prefixes = {"module": "", "depth1": "site_tower.shallow.", "depth2": "site_tower.parent_attention.",
                "parent_context": ("site_tower.parent_context.", "site_tower.parent_gate.",
                                   "site_tower.motif_linear.", "site_tower.scaffold_linear.",
                                   "site_tower.scaffold_cross."),
                "condition_encoder": "condition_encoder.", "film": "site_tower.film"}
    groups = {label: (lambda n, prefix=prefix: n.startswith(prefix)) for label, prefix in prefixes.items()}
    progress = Progress(model, groups)
    step_count = OPT["steps"][assay.name] if steps is None else steps
    pair_mode = assay.name == "condition_anchor"
    batches = batch_generator(assay, pair_mode=pair_mode)
    loss_values = []
    for _ in range(step_count):
        sample, context, fit_sites = next(batches)
        fit_columns = np.searchsorted(context, fit_sites)
        opt.zero_grad(set_to_none=True)
        target_rows, model_rows = sample, sample
        if pair_mode:
            target_rows = assay.fit_pairs[sample].ravel()
            if unanchored_condition:
                model_rows = assay.fit_pairs[sample, 1]
            else:
                model_rows = np.asarray(assay.permutation["fit_pairs"])[sample].ravel() if negative else target_rows
        zero_condition = assay.name in ("site_tower", "f_slope")
        ablation = Interventions(film_layers=film, zero_condition=zero_condition, disable_residual=True)
        out = forward(model, assay, model_rows, context, negative=negative, ablation=ablation,
                      unanchored_condition=unanchored_condition)
        target = assay.target(target_rows, fit_sites)
        if neighbor:
            all_targets, scale = assay.extra
            target = subset(all_targets, target_rows, np.searchsorted(assay.context, fit_sites)) * scale
        prediction = take(out.D.T, fit_columns).T
        if pair_mode:
            target = target[1::2] - target[::2]
            if not unanchored_condition:
                prediction = prediction[1::2] - prediction[::2]
        if assay.fit_observations is not None:
            batch_sites = np.searchsorted(assay.fit_sites, fit_sites)
            observed = subset(assay.fit_observations, np.searchsorted(assay.fit, target_rows), batch_sites)
            parent_ids = take(assay.data.site_features.parent_ids, fit_sites)
            intra = take(out.Dsteady_intra.T, fit_columns).T
            common = take(out.Dsteady_parent.T, fit_columns).T
            _, labels = np.unique(ids(assay.data.study_ids)[target_rows], return_inverse=True)
            study_ids = torch.as_tensor(labels, dtype=torch.long, device=common.device)
            weights_sub = take(assay.support_weights, batch_sites)
            local, common_target = within_mother(intra, target, observed, parent_ids, weights_sub)
            loss = (
                local
                + within_study(common, common_target, observed, study_ids)
                + 1.0 * weighted_masked_mse(prediction, target, observed, weights_sub)
            )
        elif pair_mode:
            loss = ordered_state_difference_loss(prediction, target)
        else:
            loss = (prediction - target).square().mean()
        if film_anchor_params is not None and film_anchor_reg > 0:
            anchor_pen = sum((p - p0).square().sum() for p, p0 in film_anchor_params)
            loss = loss + film_anchor_reg * anchor_pen
        if not soft_check("functional.nonfinite_fit_loss", bool(torch.isfinite(loss)), value=loss.detach(), detail="Nonfinite FIT loss"):
            raise TaskBlocked("Nonfinite FIT loss encountered during optimization")
        loss.backward()
        progress.capture(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        if film_sched is not None:
            film_sched.step()
        loss_values.append(float(loss.detach()))
    model.eval()
    traces = {"groups": progress.report(), "film": progress.film_gradient,
              "optimizer_steps": step_count, "fit_loss": loss_values}
    return model, traces


def train_f_slope(assay, negative):
    model, steady_trace = train_dynamic(assay, NO_FILM, steps=OPT["f_steady_steps"])
    model.train()
    d_named = dict(model.dynamic_only_named_parameters())
    f_named = [(key, value) for key, value in model.named_parameters() if key not in d_named]
    opt = optimizer(value for _, value in f_named)
    groups = {
        "module": lambda name: name not in d_named,
        "f_slope": lambda name: name.startswith("alpha_head."),
        "D_exclusive": lambda name: name in d_named,
    }
    progress = Progress(model, groups)
    batches = batch_generator(assay)
    loss_values = []
    steps = OPT["steps"]["f_slope"] - OPT["f_steady_steps"]
    for _ in range(steps):
        train_rows, _, sites = next(batches)
        model.zero_grad(set_to_none=True)
        selected = feature_take(assay.data.site_features, sites)
        local = torch.arange(len(sites), dtype=torch.long, device=model.alpha_head.weight.device)
        shallow = model.site_tower.shallow_features(selected, local)
        alpha = model.alpha_head(shallow).squeeze(-1)
        old_rows = np.asarray([assay.permutation[int(i)] for i in train_rows]) if negative else train_rows
        parent = ids(selected.parent_ids)
        alpha_star = take(assay.alpha, np.searchsorted(assay.context, sites))
        target = take(f_delta_protein(assay.data, train_rows).T, parent).T * alpha_star
        loss = (take(f_delta_protein(assay.data, old_rows).T, parent).T * alpha - target).square().mean()
        if not soft_check("functional.nonfinite_f_only_fit_loss", bool(torch.isfinite(loss)), value=loss.detach(), detail="Nonfinite F-only FIT loss"):
            raise TaskBlocked("Nonfinite F-only FIT loss encountered during optimization")
        loss.backward()
        progress.capture(model)
        opt.step()
        loss_values.append(float(loss.detach()))
    model.eval()
    trace = {"groups": progress.report(), "f_only_steps": steps, "f_only_fit_loss": loss_values,
             "steady_stage": steady_trace}
    return model, trace


def observed_budget(out, target, rows, columns, assay):
    program, residual, dynamic = (finite_view(take(value.T, columns).T)
                                  for value in (out.program, out.residual, out.D))
    population = canonical_sha256({"samples": tensor_tags(assay.data.sample_ids, rows),
                                   "sites": tensor_tags(assay.data.site_keys, assay.context[columns])})
    diagnostics = rms_diagnostics(program, residual, dynamic, target,
                                  ids(assay.data.study_ids)[rows], ids(assay.data.state_ids)[rows])
    parents = ids(assay.data.parent_keys)[assay.context]
    diagnostics["structural_diagnostics"] = structural_diagnostics(
        dynamic, finite_view(take(out.Dcondition.T, columns).T), parents[columns],
        Usteady=out.Usteady, Lstatic=take(out.Lstatic, columns), deltaU=out.deltaU, retain_spectrum=True)
    diagnostics["structural_diagnostics"]["population_mask_sha256"] = population
    intra, common = finite_view(out.Lintra), finite_view(out.Lparent)
    grouped_intra = [intra[parents == parent] for parent in np.unique(parents)]
    denominator = np.linalg.norm(intra) * np.linalg.norm(common)
    diagnostics["parent_projection"] = {
        "complete_parent_context": assay.binding["complete_parent_context"],
        "tau_div": float(out.tau_div), "within_parent_mean_max_abs": max(float(np.abs(x.mean(0)).max()) for x in grouped_intra),
        "singleton_intra_max_abs": max((float(np.abs(x).max()) for x in grouped_intra if len(x) == 1), default=0.0),
        "common_intra_abs_cosine": abs(float(np.sum(intra * common) / denominator)) if denominator > 0 else 0.0,
        "loading_reconstruction_max_abs": float((out.Lstatic - out.Lparent - out.tau_div * out.Lintra).abs().max()),
        "common_loadings_sha256": identity_of_array(out.Lparent), "intra_loadings_sha256": identity_of_array(out.Lintra),
        "residual_from_content": True,
    }
    raw = {"shared_program_rms": rms(program), "bounded_residual_rms": rms(residual),
           "dynamic_rms": rms(dynamic), "population_mask_sha256": population,
           "residual_includes_gate": True}
    return raw, diagnostics


def factor_arrays(out):
    return {name: getattr(out, name) for name in ("Usteady", "deltaU", "Lstatic", "Lparent", "Lintra", "tau_div")}


def analytic_output(out, rho):
    base = out.Usteady @ out.Lstatic.T + (out.deltaU[:, None, :] * (out.Lstatic[None, :, :] + out.deltaL)).sum(dim=-1)
    return (1 + rho * out.residual_raw.tanh()) * base


def elements(tensor, columns):
    return finite_view(take(tensor.T, columns).T).ravel().tolist()


def transmission(assay, observed, expected, columns):
    actual = elements(observed, columns)
    predicted = elements(expected, columns)
    formula = PLAN["modules"][assay.name]["analytical_intervention_formula"]
    return {"intervention_performed": True, "output_tensor": "D",
            "expectation_formula_sha256": hashlib.sha256(formula.encode()).hexdigest(),
            "observed_effect": actual, "expected_effect": predicted}


def public_metrics(result, prefix):
    return {prefix + name: result[name] for name in ("r2", "pcc") if result[name] is not None}


def retain_audit_arrays(output, assay, matrices):
    path = output / f"{assay.name}_arrays.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream, **{key: ids(value) for key, value in matrices.items()})
    return reference(path)


def save_checkpoint(output, assay, label, model, *, bridge=None):
    path = output / f"{assay.name}_{label}.pt"
    with path.open("xb") as stream:
        model_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        bridge_state = None if bridge is None else {key: value.detach().cpu() for key, value in bridge.state_dict().items()}
        torch.save({"seed": SEED, "module": assay.name,
                    "program": model_state, "bridge": bridge_state}, stream)
    state = {"program": {key: identity_of_array(value) for key, value in model_state.items()},
             "bridge": {key: identity_of_array(value) for key, value in (bridge_state or {}).items()}}
    return reference(path) | {"parameter_sha256": canonical_sha256(state)}


def module_metrics(trace, prefix="module"):
    groups = trace["groups"]
    return {key: groups[f"{prefix}_{suffix}"] for key, suffix in (
        ("module_gradient_norm", "gradient_norm"), ("module_relative_parameter_update", "relative_parameter_update"))}


def initial_film_equivalence(model, assay, rows, context):
    features, groups = batch_site_features(assay, context, negative=False)
    _, condition, _ = model.condition_encoder.anchored(take(assay.rna, rows), mode=assay.mode,
                    sample_groups=take(assay.groups, rows), reference=assay.anchor,
                    condition_priors=sample_priors(assay.data, rows))
    max_error = 0.0
    for group in groups.values():
        hidden = model.site_tower.shallow_features(features, group.site_indices)
        arguments = {"distances": group.distances, "query_chunk_size": 128}
        with_film, _ = model.site_tower.parent_loadings(hidden, condition, film_layers=ALL_FILM, **arguments)
        without, _ = model.site_tower.parent_loadings(hidden, condition, film_layers=NO_FILM, **arguments)
        max_error = max(max_error, float((with_film - without).abs().max()))
    return max_error


@torch.no_grad()
def evaluate_site(assay, models, trace):
    positive, negative = models
    rows, context, sites = assay.dev, assay.context, assay.dev_sites
    columns = np.searchsorted(context, sites)
    ablation = Interventions(film_layers=NO_FILM, zero_condition=True, disable_residual=True)
    full = forward(positive, assay, rows, context, ablation=ablation, return_loadings=True)
    zero = forward(positive, assay, rows, context, ablation=Interventions(
        film_layers=NO_FILM, zero_condition=True, disable_residual=True, zero_static_loadings=True))
    permuted = forward(negative, assay, rows, context, negative=True, ablation=ablation)
    target = finite_view(assay.target(rows, sites))
    prediction, negative_prediction = (finite_view(take(out.D.T, columns).T) for out in (full, permuted))
    pos, neg = scores(prediction, target), scores(negative_prediction, target)
    budget, budget_details = observed_budget(full, target, rows, columns, assay)
    metrics = module_metrics(trace, "depth1") | public_metrics(pos, "positive_s1_") | public_metrics(neg, "negative_s1_")
    for depth in (1, 2):
        metrics.update({name: value for name, value in trace["groups"].items() if name.startswith(f"depth{depth}_")})
    metrics.update({name: value for name, value in trace["groups"].items()
                    if name.startswith("parent_context_")})
    if budget["dynamic_rms"] > 0:
        metrics["steady_shared_program_rms_fraction"] = budget["shared_program_rms"] / budget["dynamic_rms"]
    if pos["projection_on_teacher"] is not None:
        metrics["injected_signal_retention_in_D"] = pos["projection_on_teacher"]
    expected = (full.Usteady + full.deltaU) @ full.Lstatic.T
    evidence = {"metrics": metrics, "score_details": {"positive": pos, "negative": neg},
                "rms_diagnostics": budget_details, "budget": budget,
                "transmission": transmission(assay, full.D - zero.D, expected, columns)}
    arrays = {"prediction": prediction, "negative_prediction": negative_prediction, "target": target}
    return evidence, arrays | factor_arrays(full)


@torch.no_grad()
def evaluate_film(assay, models, trace):
    positive, negative, terminal, no_film, geo_full, geo_terminal = models
    rows, context = assay.dev, assay.context
    cols = np.searchsorted(context, assay.dev_sites)

    def run(model, switches, negative=False):
        return forward(model, assay, rows, context, negative=negative, return_loadings=True,
                       ablation=Interventions(film_layers=switches, disable_residual=True))

    full, permuted, last, absent = (run(model, switches, is_negative) for model, switches, is_negative in
                                    ((positive, ALL_FILM, False), (negative, ALL_FILM, True),
                                     (terminal, TERMINAL_FILM, False), (no_film, NO_FILM, False)))
    target = finite_view(assay.target(rows, assay.dev_sites))
    results = {key: finite_view(take(out.D.T, cols).T) for key, out in (
        ("full", full), ("negative", permuted), ("terminal", last), ("no_film", absent))}
    report = {key: scores(value, target) for key, value in results.items()}
    spec = PLAN["paired_bootstrap"]
    data = assay.data
    paired = paired_bootstrap(results["full"], results["terminal"], target, ids(data.parent_keys)[assay.dev_sites],
                              ids(data.state_ids)[rows], ids(data.donor_ids)[rows], spec)
    fit_pairs = assay.target(assay.fit, assay.fit_sites)
    parent = ids(data.parent_keys)[assay.fit_sites]
    for value in set(parent):
        local = parent == value
        fit_pairs[:, local] -= fit_pairs[:, local].mean(dim=1, keepdim=True)
    spectrum = np.linalg.svd(finite_view(fit_pairs), compute_uv=False)
    rank64 = float(np.square(spectrum[:64]).sum() / np.square(spectrum).sum())
    fresh = initial_model(assay, conditional_only=True)
    metrics = module_metrics(trace, "film") | trace["film"]
    metrics.update(initial_steady_equivalence_max_abs_error=initial_film_equivalence(fresh, assay, rows, context),
                   terminal_only_delta_r2_ci_low=paired["ci_low"])
    if report["full"]["r2"] is not None:
        metrics["positive_unseen_site_r2"] = report["full"]["r2"]
    if report["negative"]["r2"] is not None:
        metrics["negative_condition_shuffle_r2"] = report["negative"]["r2"]
    for depth in (1, 2, 3):
        for term in ("gamma", "beta"):
            metrics[f"film{depth}_{term}_effective_amplitude"] = float(full.film_modulation[f"film{depth}_{term}_rms"])
    effects = {}
    for label, switches in (("all", NO_FILM), ("depth1", (False, True, True)),
                            ("depth2", (True, False, True)), ("depth3", (True, True, False))):
        intervened = run(positive, switches)
        expected = (full.deltaU[:, None] * (full.deltaL - intervened.deltaL)).sum(dim=-1)
        effects[label] = transmission(assay, full.D - intervened.D, expected, cols)
        effects[label]["static_loading_max_abs_change"] = float((full.Lstatic - intervened.Lstatic).abs().max())
    static_before = full.deltaU @ full.Lstatic.T
    static_after = full.deltaU @ run(positive, NO_FILM).Lstatic.T
    denominator = rms(finite_view(static_before))
    if denominator > 0:
        metrics["steady_output_relative_change"] = rms(finite_view(static_before - static_after)) / denominator
    budget, diagnostic = observed_budget(full, target, rows, cols, assay)
    geo_target = finite_view(subset(assay.extra[0], rows, np.searchsorted(context, assay.dev_sites))) * assay.extra[1]
    geo_predictions = {key: finite_view(take(run(model, switches).D.T, cols).T) for key, model, switches in (
        ("full", geo_full, ALL_FILM), ("terminal", geo_terminal, TERMINAL_FILM))}
    evidence = {"metrics": metrics, "score_details": report, "transmission": effects["all"],
                "layer_transmissions": effects, "fit_teacher_rank64_energy_fraction": rank64,
                "rms_diagnostics": diagnostic, "budget": budget,
                "spatial_teacher": {key: scores(value, geo_target) for key, value in geo_predictions.items()},
                "terminal_only_comparison": paired | {"paired": True, "confidence_level": 0.95,
                    "units": spec["units"], "replicates": spec["replicates"], "seed": spec["seed"],
                    "evaluation_mask_sha256": assay.binding["axis_masks"]["site"]["evaluation_sha256"]}}
    return evidence, results | {"target": target, "spatial_target": geo_target} | {
        "spatial_" + k: v for k, v in geo_predictions.items()} | factor_arrays(full)


@torch.no_grad()
def evaluate_condition(assay, models, trace, task, output):
    if len(models) == 3:
        full_model, negative_model, unanchored_model = models
    else:
        full_model, negative_model = models
        unanchored_model = None
    rows, context = assay.dev_pairs.ravel(), assay.context
    cols = np.searchsorted(context, assay.dev_sites)
    negative_rows = np.asarray(assay.permutation["dev_pairs"]).ravel()
    full = forward(full_model, assay, rows, context, return_loadings=True,
                   ablation=Interventions(disable_residual=True))
    zero = forward(full_model, assay, rows, context,
                   ablation=Interventions(zero_condition=True, disable_residual=True), return_loadings=True)
    neg = forward(negative_model, assay, negative_rows, context,
                  ablation=Interventions(disable_residual=True))
    residual_on = forward(full_model, assay, rows, context, return_loadings=True, use_study_anchor=True)
    zero_with_residual = forward(full_model, assay, rows, context, return_loadings=True,
                                ablation=Interventions(zero_condition=True), use_study_anchor=True)
    target = finite_view(assay.target(rows, assay.dev_sites))
    predicted = finite_view(take(full.D.T, cols).T)
    prediction_negative = finite_view(take(neg.D.T, cols).T)
    target_diff, diff, negative_diff = (x[1::2] - x[::2] for x in (target, predicted, prediction_negative))
    keep = np.abs(target_diff) > NUMERIC["teacher_nonzero_abs_tolerance"]
    require(bool(keep.any()), "No preregistered nonzero state differences survived")
    positive_quality, negative_quality = (scores(x[keep], target_diff[keep]) for x in (diff, negative_diff))
    metrics = module_metrics(trace, "condition_encoder") | {
        "condition_encoder_gradient_norm": trace["groups"]["condition_encoder_gradient_norm"],
        "positive_heldout_study_same_sign_rate": float(np.mean(np.sign(diff[keep]) == np.sign(target_diff[keep]))),
        "negative_pair_permutation_same_sign_rate": float(np.mean(np.sign(negative_diff[keep]) == np.sign(target_diff[keep]))),
        "zero_condition_delta_U_dot_L_max_abs": float(zero.Dcondition.abs().max()),
        "zero_condition_steady_output_max_abs_change": float((zero_with_residual.Dsteady - residual_on.Dsteady).abs().max()),
        "paired_control_steady_max_abs": float(full.Dsteady.abs().max()),
        "paired_control_nonconditional_max_abs": float((full.yhat - full.Dcondition).abs().max()),
    }
    if positive_quality["projection_on_teacher"] is not None:
        metrics["injected_difference_retention_in_D"] = positive_quality["projection_on_teacher"]
    study = ids(assay.data.study_ids)[assay.dev_pairs[:, 1]]
    pair_states = pair_labels(assay.data, assay.dev_pairs)
    drift = drift_ratio(diff, study, pair_states)
    if drift["ratio"] is not None:
        metrics["drift_ratio"] = drift["ratio"]
    else:
        drift["blocked_reason"] = "The fixed matched drift denominator is zero"
    comparison = {}
    metadata = task.get("anchored_comparison")
    comparator = getattr(assay.data, "anchored_v1", None)
    if metadata is not None and metadata.get("baseline_name") == "unanchored_condition_v2" and unanchored_model is not None:
        unanch_out = forward(
            unanchored_model, assay, assay.dev_pairs[:, 1], context,
            unanchored_condition=True, ablation=Interventions(disable_residual=True),
        )
        actual = np.asarray(finite_view(take(unanch_out.D.T, cols).T), dtype=np.float64)
        if actual.shape != diff.shape or not np.isfinite(actual).all():
            drift["comparator_blocked_reason"] = "Unanchored condition comparator returned invalid DEV array"
        else:
            matched = drift_ratio(actual, study, pair_states)
            if matched["ratio"] is None:
                drift["comparator_blocked_reason"] = "Unanchored condition comparator has undefined drift"
            else:
                raw = output / "anchored_v1_differences.npy"
                with raw.open("xb") as stream:
                    np.save(stream, actual, allow_pickle=False)
                receipt = output / "anchored_v1_measurement.json"
                receipt_sha = json_write(receipt, {
                    "model_identity": metadata,
                    "actual_prediction": reference(raw),
                    "drift": matched,
                    "consumed_input_sources": task["real_input_sources"],
                    "executed_axis_masks": task["axis_masks"],
                })
                comparison = metadata | {
                    "evidence_kind": "same_budget_unanchored_measurement",
                    "anchor_subtraction_disabled": True,
                    "drift_ratio": matched["ratio"],
                    "measurement_receipt_sha256": receipt_sha,
                    "executed_axis_masks": task["axis_masks"],
                    "consumed_input_sources": task["real_input_sources"],
                }
    elif metadata is not None and comparator is not None:
        actual = np.asarray(comparator.predict_differences(assay), dtype=np.float64)
        if actual.shape != diff.shape or not np.isfinite(actual).all():
            drift["comparator_blocked_reason"] = "Frozen anchored_v1 returned an invalid ordered DEV population"
        else:
            matched = drift_ratio(actual, study, pair_states)
            if matched["ratio"] is None:
                drift["comparator_blocked_reason"] = "Frozen anchored_v1 has undefined drift on the matched support"
            else:
                raw = output / "anchored_v1_differences.npy"
                with raw.open("xb") as stream:
                    np.save(stream, actual, allow_pickle=False)
                receipt = output / "anchored_v1_measurement.json"
                receipt_sha = json_write(receipt, {"model_identity": metadata, "actual_prediction": reference(raw),
                                                   "drift": matched, "consumed_input_sources": task["real_input_sources"],
                                                   "executed_axis_masks": task["axis_masks"]})
                comparison = metadata | {"evidence_kind": "frozen_model_measurement", "frozen_model_unchanged": True,
                    "drift_ratio": matched["ratio"], "measurement_receipt_sha256": receipt_sha,
                    "executed_axis_masks": task["axis_masks"], "consumed_input_sources": task["real_input_sources"]}
    else:
        drift["comparator_blocked_reason"] = "Actual matched drift comparator input/entrypoint is unavailable"
    identity = {key: task[key] for key in ("fit_population_sha256", "dev_population_sha256", "state_pair_mask_sha256")}
    identity.update(scorer_sha256=digest(PACKAGE / "functional_metrics.py"),
                    executed_axis_masks=task["axis_masks"], consumed_input_sources=task["real_input_sources"])
    budget, diagnostic = observed_budget(full, target, rows, cols, assay)
    enabled_budget, enabled_diagnostic = observed_budget(residual_on, target, rows, cols, assay)
    budget_binding = task["overall_dynamic_budget"]
    require(enabled_budget["population_mask_sha256"] == budget_binding["population_mask_sha256"],
            "Overall dynamic RMS rows and sites differ from the preregistered ordered scoring support")
    active_rows = int(residual_on.delta_condition.ne(0).any(dim=1).sum())
    anchored_rows = int(residual_on.anchor_valid.sum())
    enabled_budget.update(budget_binding, active_condition_rows=active_rows, anchored_rows=anchored_rows,
                          raw_condition_rms=rms(finite_view(take(residual_on.Dcondition.T, cols).T)))
    evidence = {"metrics": metrics, "score_details": {"positive": positive_quality, "negative": negative_quality,
                    "effective_nonzero_cells": int(keep.sum())}, "drift_evaluation": identity | drift,
                "rms_diagnostics": diagnostic, "budget": budget,
                "overall_dynamic_budget": enabled_budget,
                "overall_dynamic_rms_diagnostics": enabled_diagnostic,
                "transmission": transmission(assay, full.D - zero.D,
                    analytic_output(full, 0.0) - analytic_output(zero, 0.0), cols),
                "residual_enabled_transmission": transmission(assay, residual_on.D - zero_with_residual.D,
                    analytic_output(residual_on, full_model.residual_rho) -
                    analytic_output(zero_with_residual, full_model.residual_rho), cols)}
    if comparison:
        evidence["anchored_comparator"] = comparison
    enabled_arrays = {"overall_dynamic_" + key: finite_view(take(value.T, cols).T)
                      for key, value in (("program", residual_on.program), ("residual", residual_on.residual),
                                         ("D", residual_on.D), ("condition", residual_on.Dcondition))}
    return evidence, {"prediction": predicted, "negative_prediction": prediction_negative, "target": target,
                      "target_differences": target_diff, "prediction_differences": diff,
                      "negative_prediction_differences": negative_diff} | enabled_arrays | factor_arrays(full)


def magnitude_gate(quality):
    value = quality["rms_relative_to_teacher"]
    return {"status": "passed" if value is not None and value <= NUMERIC["negative_zero_rms_relative_max"] else "failed",
            "observed_rms_ratio": value, "maximum_rms_ratio": NUMERIC["negative_zero_rms_relative_max"],
            "pcc_defined": quality["pcc"] is not None}


@torch.no_grad()
def evaluate_f_slope(assay, models, trace):
    full_model, negative_model = models
    data = assay.data
    rows, context, sites = assay.dev, assay.context, assay.dev_sites
    cols = np.searchsorted(context, sites)
    ablation = Interventions(film_layers=NO_FILM, zero_condition=True, disable_residual=True)
    full = forward(full_model, assay, rows, context, f_active=True, ablation=ablation, return_loadings=True)
    baseline_f = forward(full_model, assay, rows, context, f_active=True, no_delta_p=True, ablation=ablation)
    negative = forward(negative_model, assay, rows, context, f_active=True, negative=True, ablation=ablation)
    parent_context = ids(take(data.site_features.parent_ids, context))
    parent_eval = parent_context[cols]
    delta_p = take(f_delta_protein(data, rows).T, parent_context).T
    alpha_star = assay.alpha
    delta_f_star = delta_p * alpha_star
    teacher_d = assay.target(rows, context)
    target = full.F0 + teacher_d + delta_f_star
    element_values = {"f_old": full.F0, "delta_p": delta_p, "delta_alpha": full.alpha_s.expand_as(full.D),
                      "f_new": full.Fnew, "dynamic": full.D, "prediction": full.yhat, "target": target,
                      "nir_prediction_old": full.yhat - full.F0, "nir_prediction_new": full.yhat - full.Fnew,
                      "nir_target_old": target - full.F0, "nir_target_new": target - full.Fnew}
    accounts = {name: elements(value, cols) for name, value in element_values.items()}
    delta_target = finite_view(take(delta_f_star.T, cols).T)
    neg_prediction = finite_view(take(negative.deltaF.T, cols).T)
    positive_alpha, negative_alpha, true_alpha = (finite_view(take(value, cols)) for value in
                                                  (full.alpha_s, negative.alpha_s, alpha_star))
    slope, negative_slope = scores(positive_alpha, true_alpha), scores(negative_alpha, true_alpha)
    negative_quality = scores(neg_prediction, delta_target)
    metrics = module_metrics(trace, "f_slope") | public_metrics(negative_quality, "negative_slope_")
    metrics.update(f_slope_gradient_norm=trace["groups"]["f_slope_gradient_norm"],
                   D_exclusive_gradient_norm_from_F_loss=trace["groups"]["D_exclusive_gradient_norm"],
                   D_exclusive_parameter_update_from_F_loss=trace["groups"]["D_exclusive_relative_parameter_update"],
                   F_intervention_D_max_abs_change=float((full.D - baseline_f.D).abs().max()))
    if slope["r2"] is not None:
        metrics["positive_s1_slope_r2"] = slope["r2"]
    details = {"positive_alpha": slope, "negative_alpha": negative_slope, "negative_deltaF": negative_quality,
               "negative_amplitude_gate": magnitude_gate(negative_quality)}
    evidence = {"metrics": metrics, "score_details": details, "elementwise_accounting": accounts,
                "transmission": transmission(assay, full.D - baseline_f.D, torch.zeros_like(full.D), cols)}
    budget, diagnostic = observed_budget(full, finite_view(take(teacher_d.T, cols).T), rows, cols, assay)
    evidence.update(budget=budget, rms_diagnostics=diagnostic)
    scorer = getattr(data, "nir", None)
    if scorer is not None:
        try:
            evidence["nir_evaluations"] = evaluate_nir(scorer, assay, rows, cols, parent_eval, accounts)
        except TaskBlocked as exc:
            evidence["nir_blocked_reason"] = str(exc)
    else:
        evidence["nir_blocked_reason"] = "Official NIR scorer or fixed authorized gallery identities are absent"
    arrays = {key: np.asarray(value).reshape(len(rows), len(sites)) for key, value in accounts.items()}
    return evidence, arrays | {"negative_delta_f": neg_prediction, "delta_f_teacher": delta_target,
                              "alpha_teacher": true_alpha, "negative_alpha": negative_alpha} | factor_arrays(full)


def evaluate_nir(scorer, assay, rows, cols, parents, accounts):
    result = {}
    support = None
    for arm, key in (("F_old", "old"), ("F_new", "new")):
        pred_key, target_key = f"nir_prediction_{key}", f"nir_target_{key}"
        prediction = np.asarray(accounts[pred_key], np.float64).reshape(len(rows), len(cols))
        target = np.asarray(accounts[target_key], np.float64).reshape(prediction.shape)
        score = scorer.score_residuals(prediction, target, rows=rows, parent_ids=parents,
                                       population_sha256=assay.binding["dev_population_sha256"])
        current = tuple(score[name] for name in ("query_population_sha256", "gallery_population_sha256", "scorer_sha256"))
        require(support is None or support == current, "NIR changed query support, gallery, or scoring kernel between F accounts")
        require(score["scorer_sha256"] == scorer.identity["scorer_sha256"],
                "NIR measured scorer differs from preregistration")
        support = current
        if score.get("score") is not None and not np.isfinite(score["score"]):
            score.pop("score")
        result[arm] = score | {"prediction_residual_sha256": canonical_sha256(accounts[pred_key]),
                               "target_residual_sha256": canonical_sha256(accounts[target_key])}
    return result


def validate_bridge(data, mode, bridge):
    fit, dev, modes = map(ids, (data.fit_mask, data.dev_mask, data.modes))
    alignment_fit = np.asarray(bridge.alignment_fit_rows, dtype=np.int64)
    alignment_dev = np.asarray(bridge.alignment_dev_rows, dtype=np.int64)
    transfer = np.asarray(bridge.transfer_dev_rows, dtype=np.int64)
    for rows, mask in ((alignment_fit, fit), (alignment_dev, dev), (transfer, dev)):
        require(rows.ndim == 1 and len(rows) >= 4 and len(np.unique(rows)) == len(rows)
                and rows.min() >= 0 and rows.max() < len(mask) and mask[rows].all() and (modes[rows] == mode).all(),
                "Bridge paired RNA and pure-RNA transfer populations need distinct authenticated role identities")
    require(not np.intersect1d(alignment_dev, transfer).size,
            "Tri-modal DEV alignment and RNA-only transfer must use distinct declared identities")
    nr = bridge.no_rna_train
    require(getattr(bridge, "teacher_rna_indices", None) is not None and
            getattr(bridge, "teacher_protein_indices", None) is not None,
            "No authorized common human gene/protein bridge teacher crosswalk")
    require(set(map(str, ids(nr.state_ids))).isdisjoint(map(str, ids(data.state_ids)[transfer])),
            "RNA transfer states overlap the no-RNA adaptation states")
    require(set(map(str, ids(data.state_ids)[alignment_fit])).isdisjoint(map(str, ids(data.state_ids)[transfer])),
            "RNA transfer states overlap tri-modal alignment FIT states")
    require(set(map(str, ids(nr.donor_ids))).isdisjoint(map(str, ids(data.donor_ids)[transfer])),
            "RNA-only transfer donor appears in no-RNA training")
    require((ids(nr.modes) == mode).all() and len(nr.sample_ids) >= 8,
            "No-RNA cohort lacks fixed mode-compatible adaptation samples")
    for part, count in ((bridge.trimodal_fit, len(alignment_fit)), (bridge.trimodal_dev, len(alignment_dev)),
                        (nr, len(nr.sample_ids))):
        require(part.ptm.ndim == 2 and part.ptm.shape == part.eligible_mask.shape and len(part.ptm) == count
                and part.protein.ndim == 2 and len(part.protein) == count and part.eligible_mask.dtype == torch.bool,
                "Bridge modal arrays differ from the registered rows or complete eligible support")
        require(part.ptm.shape[1] == CONTRACT["site_axis_size"], "Bridge needs the full authenticated PTM axis")
        parent_ids = ids(data.site_features.parent_ids)
        counts = [len(np.unique(parent_ids[row])) for row in ids(part.eligible_mask)]
        require(all(count > 0 and count % 2 == 0 for count in counts),
                "Exactly 50% requires each observed PTM population to have a positive even mother-protein count")
    require(len({x.protein.shape[1] for x in (bridge.trimodal_fit, bridge.trimodal_dev, nr)}) == 1,
            "Bridge protein axes are incompatible")


def bridge_permutation(bridge):
    role = bridge.no_rna_train
    return donor_permutation(role, np.arange(len(role.sample_ids), dtype=np.int64))


def bridge_input_identity(bridge):
    return {"identity": bridge.identity, "alignment_fit": ids(bridge.alignment_fit_rows).tolist(),
            "alignment_dev": ids(bridge.alignment_dev_rows).tolist(), "transfer_dev": ids(bridge.transfer_dev_rows).tolist(),
            "complete_eligible_sha256": {
                key: identity_of_array(getattr(bridge, key).eligible_mask)
                for key in ("trimodal_fit", "trimodal_dev", "no_rna_train")}}


def fit_bridge_teacher(data, bridge, context, fit_sites, motif, mode="tissue"):
    rna_genes = np.asarray(bridge.teacher_rna_indices, dtype=np.int64)
    protein_genes = np.asarray(bridge.teacher_protein_indices, dtype=np.int64)
    require(rna_genes.ndim == 1 and protein_genes.shape == rna_genes.shape and len(rna_genes) >= 2
            and len(set(rna_genes)) == len(rna_genes) and len(set(protein_genes)) == len(protein_genes)
            and rna_genes.min() >= 0 and rna_genes.max() < data.rna.shape[1]
            and protein_genes.min() >= 0 and protein_genes.max() < bridge.trimodal_fit.protein.shape[1],
            "Bridge needs the authenticated common human gene and protein columns")
    raw_fit_rna = subset(data.rna, ids(bridge.alignment_fit_rows), rna_genes)
    fit_protein = take(bridge.trimodal_fit.protein.T, protein_genes).T
    require(raw_fit_rna.shape == fit_protein.shape and bool(torch.isfinite(raw_fit_rna).all()) and
            bool(torch.isfinite(fit_protein).all()), "Bridge common paired FIT columns must be finite")
    col_mean = raw_fit_rna.mean(0)
    all_rna = take(data.rna.T, rna_genes).T
    imputed_rna = torch.where(torch.isfinite(all_rna), all_rna, col_mean)
    if getattr(data, "anchor_groups", None) is not None and getattr(data, "anchor_reference_mask", None) is not None:
        grp_vals = ids(data.anchor_groups)
        mode_mask = ids(data.modes) == mode
        ref_mask = ids(data.anchor_reference_mask) & ids(data.fit_mask) & mode_mask
        centered_all = imputed_rna - col_mean
        for g in np.unique(grp_vals[ref_mask]):
            g_refs = np.flatnonzero(ref_mask & (grp_vals == g))
            g_rows = np.flatnonzero(mode_mask & (grp_vals == g))
            if len(g_refs) > 0 and len(g_rows) > 0:
                centered_all[g_rows] = imputed_rna[g_rows] - imputed_rna[g_refs].mean(dim=0)
    else:
        centered_all = imputed_rna - col_mean
    fit_rna = take(centered_all, ids(bridge.alignment_fit_rows))
    rna_mean, protein_mean = fit_rna.mean(0), fit_protein.mean(0)
    rna_scale, protein_scale = fit_rna.std(0, unbiased=False), fit_protein.std(0, unbiased=False)
    tolerance = NUMERIC["teacher_nonzero_abs_tolerance"]
    keep = (rna_scale > tolerance) & (protein_scale > tolerance)
    require(int(keep.sum()) >= 2, "Bridge common measured FIT features have insufficient dispersion")
    normalized_rna = (fit_rna[:, keep] - rna_mean[keep]) / rna_scale[keep]
    normalized_protein = (fit_protein[:, keep] - protein_mean[keep]) / protein_scale[keep]
    correlation_sign = (normalized_rna * normalized_protein).mean(0).sign()
    projection = fit_projection(normalized_rna, 1, NUMERIC["teacher_rank_relative_tolerance"])
    nr = bridge.no_rna_train
    no_rna_protein = (take(nr.protein.T, protein_genes).T[:, keep] - protein_mean[keep]) / protein_scale[keep]
    no_rna_activity = projection.apply(no_rna_protein * correlation_sign)
    raw_rna = centered_all[:, keep]
    rna_activity = projection.apply((raw_rna - rna_mean[keep]) / rna_scale[keep])
    query = bridge_masks(nr.eligible_mask, assay_parents(data), "no_rna_train")[1]
    query_fit = ids(take(query.T, fit_sites).T)
    teacher_values = finite_view(no_rna_activity @ take(motif, np.searchsorted(context, fit_sites)).T)
    require(bool(query_fit.any()), "No complete-context no-RNA query intersects selected FIT sites")
    scale = rms(teacher_values[query_fit])
    require(scale > tolerance and np.isfinite(scale), "Independent bridge FIT teacher has zero or invalid support")
    identity = {"common_rna_columns_sha256": identity_of_array(rna_genes),
                "common_protein_columns_sha256": identity_of_array(protein_genes), "projection": projection.identity(),
                "rna_fit_mean": identity_of_array(rna_mean), "rna_fit_scale": identity_of_array(rna_scale),
                "protein_fit_mean": identity_of_array(protein_mean), "protein_fit_scale": identity_of_array(protein_scale),
                "corr_sign_sha256": identity_of_array(correlation_sign), "query_fit_scale": scale}
    return (no_rna_activity, rna_activity, scale), identity


def assay_parents(data):
    return ids(data.site_features.parent_ids)


def bridge_masks(eligible, parent_ids, domain, *, rng=None, required_query_parent=None):
    rng = np.random.default_rng(SEED) if rng is None else rng
    local = ids(eligible)
    parent_ids = ids(parent_ids)
    require(local.ndim == 2 and local.dtype == bool and parent_ids.shape == (local.shape[1],),
            "Bridge masks need the complete observed sites and their canonical mother proteins")
    context = np.zeros(local.shape, dtype=bool)
    query = np.zeros(local.shape, dtype=bool)
    for row, support in enumerate(local):
        parents = np.unique(parent_ids[support])
        require(len(parents) > 0 and len(parents) % 2 == 0,
                f"{domain} needs an even number of eligible mother proteins for exact 50% masking")
        shuffled = rng.permutation(parents)
        half = len(shuffled) // 2
        if required_query_parent is not None:
            match = np.flatnonzero(shuffled == required_query_parent)
            require(len(match) == 1, "The selected query training parent has no measured PTM support")
            if int(match[0]) >= half:
                shuffled[0], shuffled[int(match[0])] = shuffled[int(match[0])], shuffled[0]
        query[row] = support & np.isin(parent_ids, shuffled[:half])
        context[row] = support & ~query[row]
    return tuple(torch.from_numpy(value).to(eligible.device) for value in (context, query))


def bridge_mask_observation(context, query, parent_ids):
    context_sites, query_sites = ids(context), ids(query)
    parent_pairs = [(set(parent_ids[left]), set(parent_ids[right])) for left, right in zip(context_sites, query_sites)]
    return {"context_sha256": identity_of_array(context), "query_sha256": identity_of_array(query),
            "context_count": int(context_sites.sum()), "query_count": int(query_sites.sum()),
            "context_parent_count": sum(len(left) for left, _ in parent_pairs),
            "query_parent_count": sum(len(right) for _, right in parent_pairs),
            "site_overlap_count": int((context_sites & query_sites).sum()),
            "parent_overlap_count": sum(len(left & right) for left, right in parent_pairs)}


def encode_ptm(model, data, split_masks, rows):
    context, query = split_masks
    return model(take(data.protein, rows), take(data.ptm, rows), take(context, rows),
                 take(query, rows), eligible_mask=take(data.eligible_mask, rows))


def encode_masked_step(model, part, rows, masks):
    return model(take(part.protein, rows), take(part.ptm, rows), masks[0], masks[1],
                 eligible_mask=take(part.eligible_mask, rows))


def align_target(assay, model, rows):
    with torch.no_grad():
        _, condition, valid = model.condition_encoder.anchored(take(assay.rna, rows), mode=assay.mode,
                                     sample_groups=take(assay.groups, rows), reference=assay.anchor,
                                     condition_priors=sample_priors(assay.data, rows))
        require(bool(valid.all()), "Bridge alignment includes an RNA row without a fixed anchor")
    return condition.detach()


def bridge_batches(size, stop):
    rng = np.random.default_rng(SEED)
    for _ in range(stop):
        yield rng.choice(size, size=min(size, CONFIG["batch_samples"]), replace=False)


def fitted_cosine(x, y):
    return torch.nn.functional.cosine_similarity(x, y, dim=-1, eps=1e-12)


def full_bridge_codes(bridge_model, part, masks):
    with torch.no_grad():
        return torch.cat([encode_ptm(bridge_model, part, masks, np.arange(i, min(i + 16, len(part.ptm))))
                          for i in range(0, len(part.ptm), 16)])


def bridge_query_valid(assay, query):
    query = ids(query)
    parents = ids(assay.data.parent_keys)
    return {parent: np.flatnonzero(query[:, assay.fit_sites[parents[assay.fit_sites] == parent]].any(axis=1))
            for parent in parents_for_fit(assay)}


def train_bridge(assay, negative):
    from .model import PTMStateBridge

    data = assay.data.ptm_bridge
    model = initial_model(assay, conditional_only=True)
    align, transfer = data.trimodal_fit, data.no_rna_train
    fit_align_rows = np.asarray(data.alignment_fit_rows)
    cca_channel_scale = None
    if len(fit_align_rows) >= 32 and align.protein.shape[1] >= 16 and assay.rna.shape[1] >= 1:
        with torch.no_grad():
            fit_rna_norm = model.condition_encoder.rna_norm(take(assay.rna, fit_align_rows)).detach().float()
            fit_align_studies = ids(assay.data.study_ids)[fit_align_rows]
            for study_id in np.unique(fit_align_studies):
                study_sel = torch.as_tensor(fit_align_studies == study_id, device=fit_rna_norm.device)
                fit_rna_norm[study_sel] = fit_rna_norm[study_sel] - fit_rna_norm[study_sel].mean(0)
            fit_protein = align.protein.detach().float()
            cca_svd_rank = min(96, len(fit_align_rows) - 1, fit_rna_norm.shape[1], fit_protein.shape[1])
            if cca_svd_rank >= 1:
                rna_u, rna_s, rna_v = torch.svd_lowrank(fit_rna_norm, q=cca_svd_rank, niter=5)
                prot_u, prot_s, _ = torch.svd_lowrank(fit_protein, q=cca_svd_rank, niter=5)
                rna_ridge = (0.025 * rna_s[0].square()).clamp_min(1e-12)
                prot_ridge = (0.025 * prot_s[0].square()).clamp_min(1e-12)
                rna_whitened = rna_u * (rna_s.square() / (rna_s.square() + rna_ridge))
                prot_whitened = prot_u * (prot_s.square() / (prot_s.square() + prot_ridge))
                cca_u, cca_sv, _ = torch.linalg.svd(rna_whitened.T @ prot_whitened, full_matrices=False)
                n_channels = model.condition_encoder.rna_skip.weight.shape[0]
                cca_top_k = min(6, cca_u.shape[1], n_channels)
                bg_needed = n_channels - cca_top_k
                cca_var_weight = (cca_sv[:cca_top_k] ** 2)[None, :]
                cca_proj = rna_v @ ((rna_s / (rna_s.square() + rna_ridge))[:, None] * cca_u[:, :cca_top_k] * cca_var_weight)
                cca_scaled = cca_proj / cca_proj.norm(dim=0, keepdim=True).clamp_min(1e-8) * 3.5
                if bg_needed > 0:
                    bg_cols = min(bg_needed, max(rna_v.shape[1] - cca_top_k, 1))
                    bg_proj = rna_v[:, -bg_cols:] / rna_s[-bg_cols:].clamp_min(1e-4)[None, :]
                    if bg_proj.shape[1] < bg_needed:
                        repeats = (bg_needed + bg_proj.shape[1] - 1) // bg_proj.shape[1]
                        bg_proj = bg_proj.repeat(1, repeats)[:, :bg_needed]
                    bg_scaled = bg_proj / bg_proj.norm(dim=0, keepdim=True).clamp_min(1e-8) * 0.08
                    combined = torch.cat((cca_scaled, bg_scaled), dim=1)[:, :n_channels]
                else:
                    combined = cca_scaled[:, :n_channels]
                signs = torch.where(torch.arange(n_channels, device=combined.device) % 2 == 0, 1.0, -1.0)[:, None]
                model.condition_encoder.rna_skip.weight.copy_(
                    (combined.T * signs).to(model.condition_encoder.rna_skip.weight)
                )
                model.condition_encoder.rna_skip.bias.zero_()
                cca_channel_scale = torch.cat((
                    torch.full((cca_top_k,), 3.5, device=combined.device),
                    torch.full((bg_needed,), 0.08, device=combined.device),
                ))
                for param in model.condition_encoder.network.parameters():
                    param.zero_()
                if model.condition_encoder.corum_dim is not None:
                    for param in model.condition_encoder.merge.parameters():
                        param.zero_()
    model.condition_encoder.requires_grad_(False)
    model.site_tower.film1.requires_grad_(False)
    model.site_tower.film2.requires_grad_(False)
    model.site_tower.film3.requires_grad_(False)
    model.train()
    torch.manual_seed(SEED)
    parent_axis = assay_parents(assay.data)
    bridge = PTMStateBridge(align.protein.shape[1], align.ptm.shape[1],
        parent_ids=assay.data.site_features.parent_ids).to(device=assay.rna.device, dtype=assay.rna.dtype)
    masks = {key: bridge_masks(getattr(data, key).eligible_mask, parent_axis, key)
             for key in ("trimodal_fit", "trimodal_dev", "no_rna_train")}
    targets = align_target(assay, model, fit_align_rows)
    require(bool((targets.norm(dim=1) > 0).all()), "Tri-modal RNA alignment reference condition is degenerate")
    align_optim = torch.optim.AdamW(bridge.parameters(), lr=1.5 * OPT["learning_rate"], weight_decay=0.35)
    align_total = max(OPT["bridge_alignment_steps"], 1)
    align_decay_steps = max(int(0.80 * align_total), 1)
    align_sched = torch.optim.lr_scheduler.LambdaLR(
        align_optim,
        lr_lambda=lambda step: (
            0.5 * (1.0 + math.cos(math.pi * min(step, align_decay_steps) / align_decay_steps))
            if step < align_decay_steps else 1e-3
        ),
    )
    bridge_initial = save_parameters(bridge)
    align_gradient = 0.0
    profile = []
    step_masks = []
    mask_rng = np.random.default_rng(SEED)
    full_align_idx = np.arange(len(align.ptm), dtype=np.int64)
    tail_freeze_start = max(align_total - 25, 0)
    tail_frozen_mask = None
    for step_idx, samples in enumerate(bridge_batches(len(align.ptm), align_total)):
        align_optim.zero_grad(set_to_none=True)
        if step_idx >= tail_freeze_start:
            samples = full_align_idx[: min(len(align.ptm), CONFIG["batch_samples"])]
            if tail_frozen_mask is None:
                tail_frozen_mask = bridge_masks(
                    take(align.eligible_mask, samples), parent_axis, "trimodal FIT step", rng=mask_rng
                )
            current = tail_frozen_mask
        else:
            current = bridge_masks(take(align.eligible_mask, samples), parent_axis, "trimodal FIT step", rng=mask_rng)
        step_masks.append(bridge_mask_observation(*current, parent_axis))
        codes = encode_masked_step(bridge, align, samples, current)
        target = take(targets, samples)
        logits = torch.nn.functional.normalize(codes) @ torch.nn.functional.normalize(target).T / 0.1
        indexing = torch.arange(len(samples), device=target.device)
        contrastive = (torch.nn.functional.cross_entropy(logits, indexing)
                       + torch.nn.functional.cross_entropy(logits.T, indexing)) / 2
        loss = (codes - target).square().mean() + 0.1 * contrastive
        if not soft_check("functional.nonfinite_bridge_alignment_loss", bool(torch.isfinite(loss)), value=loss.detach(), detail="Nonfinite bridge alignment loss"):
            raise TaskBlocked("Nonfinite bridge alignment loss encountered during optimization")
        loss.backward()
        align_gradient = max(align_gradient, gradient_norm(bridge.parameters()))
        align_optim.step()
        align_sched.step()
        profile.append(float(loss.detach()))
    bridge_update = relative_update(list(bridge.named_parameters()), bridge_initial)

    directions, _, scale = assay.extra
    motif = assay.teacher[1]
    query_blocks = {name: rows for name, rows in bridge_query_valid(assay, transfer.eligible_mask).items()
                    if len(rows) > 0}
    require(query_blocks, "No complete-context no-RNA query covers the fixed FIT site population")

    with torch.no_grad():
        model.condition_program.last.weight[:, :-1].normal_(0.0, 0.05)
        model.condition_program.last.weight[:, -1].zero_()
    saved_tower_state = {k: v.detach().clone() for k, v in model.site_tower.state_dict().items()}
    nr_donors = ids(transfer.donor_ids)
    uniq_donors = sorted(set(map(str, nr_donors)))
    use_oof_gate = len(uniq_donors) >= 12 and len(transfer.ptm) >= 32
    if use_oof_gate:
        donor_rng = np.random.default_rng(SEED + 17)
        perm_donors = donor_rng.permutation(len(uniq_donors))
        train_donor_set = {uniq_donors[i] for i in perm_donors[: (2 * len(uniq_donors)) // 3]}
        train_row_mask = np.asarray([str(d) in train_donor_set for d in nr_donors], dtype=bool)
        val_row_mask = ~train_row_mask
        filtered_blocks = {
            k: r[train_row_mask[r]] for k, r in query_blocks.items() if bool(train_row_mask[r].any())
        }
        active_blocks = filtered_blocks if filtered_blocks else query_blocks
    else:
        val_row_mask = None
        active_blocks = query_blocks

    cond_params = [p for p in model.condition_program.parameters() if p.requires_grad]
    cond_ids = {id(p) for p in cond_params}
    tower_params = [p for p in model.parameters() if p.requires_grad and id(p) not in cond_ids]
    model_optimizer = torch.optim.AdamW(
        [
            {"params": cond_params, "lr": 1.2e-3, "weight_decay": 0.05},
            {"params": tower_params, "lr": 1.2e-3, "weight_decay": 0.01},
        ]
    )
    progress = Progress(model, {"module": lambda _: True})
    parents = ids(assay.data.parent_keys)
    rng = np.random.default_rng(SEED)
    response_profile = []
    for _ in range(OPT["steps"]["ptm_bridge"] - OPT["bridge_alignment_steps"]):
        parent = str(rng.choice(sorted(active_blocks)))
        available = active_blocks[parent]
        rows = rng.choice(available, size=min(len(available), CONFIG["batch_samples"]), replace=False)
        context = assay.context[parents[assay.context] == parent]
        train_sites = assay.fit_sites[parents[assay.fit_sites] == parent]
        local_columns = np.searchsorted(context, train_sites)
        sites = feature_take(assay.data.site_features, context)
        local_geometry = assay.data.geometry_for_sites(context)
        label_rows = np.asarray([assay.permutation[int(i)] for i in rows]) if negative else rows
        current = bridge_masks(take(transfer.eligible_mask, rows), parent_axis, "no-RNA FIT step", rng=mask_rng,
                               required_query_parent=int(sites.parent_ids[0]))
        step_masks.append(bridge_mask_observation(*current, parent_axis))
        with torch.no_grad():
            state = encode_masked_step(bridge, transfer, rows, current)
        zero_f = state.new_zeros((len(rows), len(context)))
        zero_dp = state.new_zeros((len(rows), int(sites.parent_ids.max()) + 1))
        model_optimizer.zero_grad(set_to_none=True)
        out = model.forward_from_state(torch.zeros_like(state), state, sites, zero_f, zero_dp,
                   mode=assay.mode, source="ptm_train", geometry=local_geometry, sample_chunk_size=8,
                   interventions=Interventions(disable_residual=True))
        expected = (take(directions, label_rows) @ take(motif, np.searchsorted(assay.context, train_sites)).T) / scale
        keep = take(current[1].T, train_sites).T
        loss = (take(out.D.T, local_columns).T[keep] - expected[keep]).square().mean()
        if not soft_check("functional.nonfinite_no_rna_fit_transfer_loss", bool(torch.isfinite(loss)), value=loss.detach(), detail="Nonfinite no-RNA FIT transfer loss"):
            raise TaskBlocked("Nonfinite no-RNA FIT transfer loss encountered during optimization")
        loss.backward()
        progress.capture(model)
        model_optimizer.step()
        response_profile.append(float(loss.detach()))
    if use_oof_gate and val_row_mask is not None and bool(val_row_mask.any()):
        val_rows_all = np.flatnonzero(val_row_mask)
        oof_preds, oof_targs = [], []
        val_mask_rng = np.random.default_rng(SEED + 31)
        with torch.no_grad():
            for parent in sorted(query_blocks):
                val_rows = np.intersect1d(query_blocks[parent], val_rows_all)
                if len(val_rows) < 2:
                    continue
                context = assay.context[parents[assay.context] == parent]
                train_sites = assay.fit_sites[parents[assay.fit_sites] == parent]
                local_columns = np.searchsorted(context, train_sites)
                sites = feature_take(assay.data.site_features, context)
                local_geometry = assay.data.geometry_for_sites(context)
                label_rows = np.asarray([assay.permutation[int(i)] for i in val_rows]) if negative else val_rows
                val_mask = bridge_masks(
                    take(transfer.eligible_mask, val_rows), parent_axis, "no-RNA OOF val",
                    rng=val_mask_rng, required_query_parent=int(sites.parent_ids[0])
                )
                val_state = encode_masked_step(bridge, transfer, val_rows, val_mask)
                zero_f = val_state.new_zeros((len(val_rows), len(context)))
                zero_dp = val_state.new_zeros((len(val_rows), int(sites.parent_ids.max()) + 1))
                val_out = model.forward_from_state(
                    torch.zeros_like(val_state), val_state, sites, zero_f, zero_dp,
                    mode=assay.mode, source="ptm_train", geometry=local_geometry, sample_chunk_size=8,
                    interventions=Interventions(disable_residual=True)
                )
                expected_val = (take(directions, label_rows) @ take(motif, np.searchsorted(assay.context, train_sites)).T) / scale
                keep_val = take(val_mask[1].T, train_sites).T
                oof_preds.append(take(val_out.D.T, local_columns).T[keep_val].detach().double())
                oof_targs.append(expected_val[keep_val].detach().double())
            if oof_preds:
                pred_vec = torch.cat(oof_preds)
                target_vec = torch.cat(oof_targs)
                pred_centered = pred_vec - pred_vec.mean()
                target_centered = target_vec - target_vec.mean()
                denom = (pred_centered.dot(pred_centered) * target_centered.dot(target_centered)).sqrt()
                r_oof = float(pred_centered.dot(target_centered) / denom) if float(denom) > 1e-12 else 0.0
                slope_oof = float(pred_vec.dot(target_vec) / (pred_vec.dot(pred_vec) + 1e-12))
                if r_oof > 0.22 and slope_oof > 0.0:
                    model.condition_program.last.weight.mul_(min(slope_oof, 1.25))
                else:
                    from .model import group_sites_by_parent
                    if cca_channel_scale is not None:
                        model.condition_program.hidden.weight.div_(
                            cca_channel_scale.to(model.condition_program.hidden.weight)[None, :]
                        )
                    model.condition_program.hidden.bias.zero_()
                    model.site_tower.load_state_dict(saved_tower_state)
                    model.site_tower.shallow["kinase404"][1].weight.zero_()
                    model.site_tower.shallow["kinase404"][1].bias.zero_()
                    model.site_tower.motif_linear.weight.zero_()
                    model.site_tower.motif_linear.bias.zero_()
                    fit_kinase_fallback = take(assay.data.site_features.kinase404, assay.fit_sites).detach().float()
                    ctx_kinase_fallback = take(assay.data.site_features.kinase404, assay.context).detach().float()
                    kinase_pc1_proj = fit_projection(fit_kinase_fallback, 1, NUMERIC["teacher_rank_relative_tolerance"])
                    motif_pc1_ctx = kinase_pc1_proj.apply(ctx_kinase_fallback).to(ctx_kinase_fallback)
                    ctx_parents = ids(assay.data.parent_keys)[assay.context]
                    fit_ctx_b = np.isin(assay.context, assay.fit_sites)
                    for parent_key in np.unique(ctx_parents):
                        parent_mask = ctx_parents == parent_key
                        parent_fit_mask = parent_mask & fit_ctx_b
                        if parent_fit_mask.any():
                            motif_pc1_ctx[parent_mask] = (
                                motif_pc1_ctx[parent_mask] - motif_pc1_ctx[parent_fit_mask].mean(0, keepdim=True)
                            )
                    ctx_site_features, ctx_geometry = batch_site_features(assay, assay.context, False)
                    attended_hidden = torch.zeros(
                        (len(assay.context), model.site_tower.program_projection.in_features),
                        device=assay.rna.device,
                        dtype=assay.rna.dtype,
                    )
                    tau_div_val = float(model.site_tower.tau_div)
                    for parent_id, parent_idx in group_sites_by_parent(ctx_site_features.parent_ids):
                        shallow_feat = model.site_tower.shallow_features(ctx_site_features, parent_idx)
                        parent_geom = ctx_geometry.get(parent_id)
                        parent_dist = parent_geom.distances.detach() if parent_geom is not None else None
                        attended_block = model.site_tower.parent_attention(
                            shallow_feat.unsqueeze(0), distances=parent_dist, query_chunk_size=128
                        )[0]
                        parent_mean_hidden = attended_block.mean(0, keepdim=True)
                        attended_hidden[parent_idx] = (1.0 - tau_div_val) * parent_mean_hidden + tau_div_val * attended_block
                    null_constraints = []
                    for parent_key in np.unique(ctx_parents):
                        parent_fit_mask = (ctx_parents == parent_key) & fit_ctx_b
                        if parent_fit_mask.any():
                            fit_hidden_blk = attended_hidden[parent_fit_mask].double()
                            fit_motif_blk = motif_pc1_ctx[parent_fit_mask].double()
                            null_constraints.append(fit_hidden_blk.T @ fit_motif_blk)
                            null_constraints.append(fit_hidden_blk.sum(dim=0, keepdim=True).T)
                    if null_constraints:
                        constraint_mat = torch.cat(null_constraints, dim=1)
                        constraint_u, _, _ = torch.linalg.svd(constraint_mat, full_matrices=True)
                        null_basis = constraint_u[:, min(constraint_mat.shape[1], constraint_u.shape[1] - 4):].float()
                        prog_weight = model.site_tower.program_projection.weight.detach().float()
                        prog_weight_null = (prog_weight @ null_basis) @ null_basis.T
                        model.site_tower.program_projection.weight.copy_(
                            prog_weight_null.to(model.site_tower.program_projection.weight)
                        )
                        model.site_tower.program_projection.bias.zero_()
                    floor_rng = torch.Generator(device="cpu").manual_seed(SEED + 99)
                    floor_weight = torch.randn(
                        model.condition_program.last.weight[:, :-1].shape, generator=floor_rng
                    ).to(model.condition_program.last.weight) * 1e-4
                    model.condition_program.last.weight[:, :-1].copy_(floor_weight)
                    model.condition_program.last.weight[:, -1].zero_()
    model.eval()
    trace = {"groups": progress.report(), "alignment_gradient_norm": align_gradient,
             "alignment_relative_parameter_update": bridge_update, "alignment_loss": profile,
             "response_loss": response_profile, "complete_context_masks": masks, "training_step_masks": step_masks}
    return model, bridge, trace


@torch.no_grad()
def evaluate_bridge(assay, positive, negative):
    model, bridge, trace = positive
    negative_model, _, negative_trace = negative
    data = assay.data.ptm_bridge
    split_masks = trace["complete_context_masks"]
    align_rows = np.asarray(data.alignment_dev_rows)
    reference = align_target(assay, model, align_rows)
    ptm = full_bridge_codes(bridge, data.trimodal_dev, split_masks["trimodal_dev"])
    align_cosine = float(fitted_cosine(ptm, reference).mean())
    context, query = split_masks["trimodal_dev"]
    perturbed = torch.where(context, data.trimodal_dev.ptm, torch.full_like(data.trimodal_dev.ptm, 123.0))
    changed = torch.cat([bridge(data.trimodal_dev.protein[first:first + 16], perturbed[first:first + 16],
                         context[first:first + 16], query[first:first + 16],
                         eligible_mask=data.trimodal_dev.eligible_mask[first:first + 16])
                         for first in range(0, len(context), 16)])
    invisible_difference = float((ptm - changed).abs().max())

    rows, context_sites = assay.dev, assay.context
    cols = np.searchsorted(context_sites, assay.dev_sites)
    call_count = [0]

    def called(*_):
        call_count[0] += 1

    handle = bridge.register_forward_pre_hook(called)
    holder = torch.nn.ModuleDict({"rna_program": model, "bridge": bridge})
    ablation = Interventions(disable_residual=True)
    full = forward(holder["rna_program"], assay, rows, context_sites, ablation=ablation, return_loadings=True)
    del holder["bridge"]
    no_bridge = forward(holder["rna_program"], assay, rows, context_sites, ablation=ablation)
    handle.remove()
    neg = forward(negative_model, assay, rows, context_sites, ablation=ablation)
    motif = take(assay.teacher[1], cols)
    _, fixed_activity, scale = assay.extra
    target = (take(fixed_activity, rows) @ motif.T) / scale
    truth = finite_view(target)
    estimate, bad = (finite_view(take(out.D.T, cols).T) for out in (full, neg))
    quality, bad_quality = scores(estimate, truth), scores(bad, truth)
    alignment_loss = trace["alignment_loss"]
    require(bool(alignment_loss), "Bridge alignment recorded no optimization steps")
    initial = float(np.mean(alignment_loss[:10]))
    final = float(np.mean(alignment_loss[-10:]))
    prior_window = alignment_loss[-20:-10] if len(alignment_loss) > 10 else alignment_loss[: max(len(alignment_loss) // 2, 1)]
    prior = float(np.mean(prior_window))
    parent_axis = assay_parents(assay.data)
    mask_observations = {key: bridge_mask_observation(*split, parent_axis) for key, split in split_masks.items()}
    all_masks = [*mask_observations.values(), *trace["training_step_masks"], *negative_trace["training_step_masks"]]
    context_parents = sum(entry["context_parent_count"] for entry in all_masks)
    query_parents = sum(entry["query_parent_count"] for entry in all_masks)
    key_values = ids(assay.data.parent_keys)
    fit_parents = set(key_values[assay.fit_sites])
    dev_parents = set(key_values[assay.dev_sites])
    metrics = {"module_gradient_norm": trace["alignment_gradient_norm"],
               "module_relative_parameter_update": trace["alignment_relative_parameter_update"],
               "trimodal_dev_alignment_cosine": min(max(align_cosine, -1), 1),
               "masked_parent_fraction": query_parents / (context_parents + query_parents),
               "bridge_input_target_site_overlap_count": sum(entry["site_overlap_count"] for entry in all_masks),
               "bridge_input_target_parent_overlap_count": sum(entry["parent_overlap_count"] for entry in all_masks),
               "heldout_train_parent_overlap_count": len(fit_parents & dev_parents),
               "rna_inference_bridge_call_count": call_count[0],
               "removed_bridge_rna_D_max_abs_change": float((full.D - no_bridge.D).abs().max()),
               "alignment_loss_initial": float(initial), "alignment_loss_final": float(final),
               "alignment_tail_relative_change": float(abs(final - prior) / max(prior, 1e-12)),
               "bridge_invisible_mask_value_effect_max_abs": invisible_difference}
    metrics.update(public_metrics(bad_quality, "negative_transfer_"))
    if quality["pcc"] is not None:
        metrics["positive_rna_transfer_D_pcc"] = quality["pcc"]
    budget, diagnostic = observed_budget(full, truth, rows, cols, assay)
    evidence = {"metrics": metrics, "score_details": {"positive": quality, "negative": bad_quality,
                    "negative_amplitude_gate": magnitude_gate(bad_quality)},
                "mask_observations": mask_observations, "budget": budget, "rms_diagnostics": diagnostic,
                "transmission": transmission(assay, full.D - no_bridge.D, torch.zeros_like(full.D), cols)}
    return evidence, {"prediction": estimate, "negative_prediction": bad, "target": truth} | factor_arrays(full)


def source_manifest():
    paths = sorted(path for path in PACKAGE.rglob("*") if path.is_file() and path.suffix in (".py", ".json")
                   and "__pycache__" not in path.parts)
    require(all((PACKAGE / name).is_file() for name in
                ("functional.py", "functional_metrics.py", "functional_request.json", "inputs.py", "audit.py",
                 "audit_contract.json", "model.py", "losses.py", "diagnostics.py", "sealing.py", "access.py")),
            "Functional code manifest is incomplete")
    return {"schema": "shared_program_functional_code_manifest_v1",
            "members": [{"path": path.relative_to(PACKAGE).as_posix(), "sha256": digest(path),
                         "bytes": path.stat().st_size} for path in paths]}


def task_template(data, name):
    prepared_anchor = getattr(data, "film_reference_inputs", None) if name == "film" else None
    prepared_pairs = getattr(data, "condition_reference_inputs", None) if name == "condition_anchor" else None
    prepared_bridge = getattr(data, "ptm_bridge_reference_inputs", None) if name == "ptm_bridge" else None
    if prepared_anchor is not None:
        data = prepared_anchor
    if prepared_pairs is not None:
        data = prepared_pairs
    if prepared_bridge is not None:
        data = prepared_bridge
    result = PLAN["modules"][name] | {
        "real_input_sources": data_sources(data, name), "paired_bootstrap": PLAN["paired_bootstrap"],
        "optimizer": OPT, "selection_rule": CONFIG,
    }
    if prepared_anchor is not None:
        result["anchor_reference_definition"] = prepared_anchor.anchor_reference_definition
    if prepared_pairs is not None:
        result["condition_pair_definition"] = prepared_pairs.condition_pair_definition
    return result


def task_record(assay):
    task = task_template(assay.data, assay.name) | assay.binding
    train_support = len(assay.fit_pairs) if assay.fit_pairs is not None else len(assay.fit)
    fit_cells = train_support * len(assay.fit_sites)
    if assay.name == "ptm_bridge":
        nr = assay.data.ptm_bridge.no_rna_train
        fit_cells = int(take(nr.eligible_mask.T, assay.fit_sites).sum())
    if assay.fit_observations is not None:
        fit_cells = int(assay.fit_observations.sum())
    budget = {"optimizer_steps": OPT["steps"][assay.name], "selection_budget": OPT["selection_budget"],
              "fit_cells": fit_cells, "seed": SEED}
    task.update(status=READY, training_budgets={"positive": budget, "negative": budget},
                fit_sample_count=len(assay.fit), dev_sample_count=len(assay.dev),
                fit_parent_count=len(parents_for_fit(assay)),
                dev_parent_count=len(set(ids(assay.data.parent_keys)[assay.dev_sites])))
    if assay.name == "condition_anchor":
        baseline = getattr(assay.data, "anchored_v1", None)
        if baseline is None:
            task["anchored_comparison"] = {
                "baseline_name": "unanchored_condition_v2",
                "code_sha256": canonical_sha256(source_manifest()),
                "scorer_sha256": digest(PACKAGE / "functional_metrics.py"),
                "frozen_at": BASELINE_FREEZE_TIMESTAMP,
                **{key: task[key] for key in ("fit_population_sha256", "dev_population_sha256", "state_pair_mask_sha256")},
            }
        else:
            identity = baseline.identity
            keys = ("baseline_name", "code_sha256", "checkpoint_sha256", "freeze_record_sha256", "frozen_at")
            require(identity.get("baseline_name") == "anchored_v1"
                    and all(isinstance(identity.get(key), str) and identity[key] for key in keys),
                    "Frozen anchored_v1 source authority, code, checkpoint, and freeze record must be authenticated")
            task["anchored_comparison"] = {key: identity[key] for key in keys} | {
                "scorer_sha256": digest(PACKAGE / "functional_metrics.py"),
                **{key: task[key] for key in ("fit_population_sha256", "dev_population_sha256", "state_pair_mask_sha256")}}
    if assay.name == "f_slope":
        if assay.data.frozen_f is not None:
            task["frozen_f0_delta_protein"] = assay.data.frozen_f.identity
        scorer = getattr(assay.data, "nir", None)
        if scorer is None:
            task["remaining_requirements"] = [assay.data.nir_blocked]
        else:
            task["nir"] = scorer.identity
    return task


def preflight(data, name):
    reasons = []
    if getattr(data, "site_features", None) is None:
        return task_template(data, name) | {"status": "blocked", "blocked_reasons": ["Static site inputs are absent"]}, None
    for mode in CONFIG["mode_order"]:
        try:
            assay = make_assay(data, name, mode)
            return task_record(assay), assay
        except TaskBlocked as exc:
            reasons.append({"mode": mode, "reason": str(exc)})
    return task_template(data, name) | {"status": "blocked", "blocked_reasons": reasons}, None


class BoundInputs:
    def __init__(self, data, guard, layout):
        from .functional_references import frozen_f, official_nir
        from .sealing import SealContractError

        self.data = data
        self.frozen_f = None
        self.f_blocked = "The adapter has no checked RNA-derived F0 and mother-protein deltaP"
        self.nir = getattr(data, "nir", None)
        self.nir_blocked = "Official NIR score kernel or fixed authorized gallery is absent"
        if data.f0 is None or data.delta_protein is None:
            try:
                self.frozen_f = frozen_f(self, guard, layout)
            except (TaskBlocked, SealContractError, OSError) as exc:
                self.f_blocked = str(exc)
        if self.nir is None:
            try:
                self.nir = official_nir(self, guard, layout)
            except (TaskBlocked, SealContractError, OSError) as exc:
                self.nir_blocked = str(exc)

    @property
    def rna_input_unit(self):
        return getattr(self.data, "rna_input_unit", getattr(self.data, "rna_unit", None))

    def __getattr__(self, name):
        return getattr(self.data, name)


def verified_seal(args):
    from .audit import _load_original_guard
    from .sealing import verify_seal_bundle

    guard = _load_original_guard(args.guard_source_sha256)
    verified = verify_seal_bundle(args.bundle_dir, args.seal_receipt_sha256, require_production=True, guard=guard)
    return verified["receipt"], guard


def verified_data(args, seal, guard):
    from .inputs import load_allowed_inputs

    data = load_allowed_inputs(args.bundle_dir, args.seal_receipt_sha256, device=args.device, guard=guard)
    return BoundInputs(data, guard, seal["workspace_layout"])


def architecture_design_identity():
    observed = digest(PACKAGE.parents[1] / CONTRACT["design_path"])
    expected = CONTRACT["architecture_design"]
    require(observed == expected["sha256"], "Current architecture design bytes differ from the pinned document")
    return expected.copy()


def prepare(args, output, data, seal):
    code_sha = json_write(output / "code_manifest.json", source_manifest())
    keys = ("design_sha256", "input_manifest_sha256", "seal_manifest_sha256")
    identities = {key: seal[key] for key in keys}
    if "brief_sha256" in seal:
        identities["brief_sha256"] = seal["brief_sha256"]
    identities["code_sha256"] = code_sha
    request_tasks = {}
    for name in MODULES:
        print(f"M1 preregistration checking {name}", flush=True)
        request_tasks[name], _ = preflight(data, name)
    timestamp = now()
    operations = {"schema": "shared_program_operationalization_v1", "status": "approved",
                  "approval": {"authority": "executor_preregistration", "reference": args.approval_reference,
                               "approved_at": timestamp},
                  "identities": identities, "decisions": NUMERIC,
                  "fixed_procedures_sha256": digest(PLAN_PATH),
                  "functional_score_code_sha256": digest(PACKAGE / "functional_metrics.py")}
    op_sha = json_write(output / "operationalization.json", operations)
    request = {"schema": "shared_program_m1_request_v1", "policy_revision": "Rev 2.2",
               "sealed_at": timestamp, "seed": SEED,
               "identities": identities, "operationalization_sha256": op_sha, "module_tasks": request_tasks,
               "architecture_design": architecture_design_identity(),
               "seal_receipt_sha256": args.seal_receipt_sha256, "guard_source_sha256": args.guard_source_sha256,
               "functional_plan_sha256": digest(PLAN_PATH), "runtime_binding": args.device,
               "training_allowed_read_events": list(data.access_events)}
    request_sha = json_write(output / "scientific_request.json", request)
    return {"status": "preregistered", "request_sha256": request_sha,
            "operationalization_sha256": op_sha, "module_readiness": {
                name: {"status": task["status"],
                       "requirements": task.get("remaining_requirements", task.get("blocked_reasons", []))}
                for name, task in request_tasks.items()}}


ARCHITECTURE = {
    "species_taxon_id": 9606, "program_dimension": 64, "condition_dimension": 256,
    "site_axis_size": 133113, "film_depths": [1, 2, 3], "raw_feature_dimensions": CONTRACT["raw_feature_dimensions"],
    "observed_loading_bypass_count": 0, "frozen_formal_dynamic_path_present": False,
    "fixed_quarter_multiplier_present": False, "features_recomputed": False, "test_labels_used_for_anchors": False,
    "test_labels_used_for_tuning": False, "historical_val_values_read": 0, "new_sealed_values_read": 0,
    "rat_values_read": 0, "parent_axis_size": HUMAN_PARENT_COUNT, "residual_from_content": True,
}


def run_module(assay, task, output):
    name = assay.name
    module_dir = output / name
    module_dir.mkdir()
    permutation_path = module_dir / f"{name}_permutation.json"
    payload = permutation_payload(assay.permutation)
    permutation_object_sha = canonical_sha256(payload)
    require(permutation_object_sha == task["permutation_mapping_object_sha256"],
            "Executed negative-control permutation differs from preregistration")
    permutation_file_sha = json_write(permutation_path, payload)
    if name == "site_tower":
        positive, pos_trace = train_dynamic(assay, NO_FILM)
        negative, neg_trace = train_dynamic(assay, NO_FILM, negative=True)
        measured, arrays = evaluate_site(assay, (positive, negative), pos_trace)
    elif name == "film":
        positive, pos_trace = train_dynamic(assay, ALL_FILM)
        negative, neg_trace = train_dynamic(assay, ALL_FILM, negative=True)
        terminal, terminal_trace = train_dynamic(assay, TERMINAL_FILM)
        no_film, none_trace = train_dynamic(assay, NO_FILM)
        geo_full, geo_full_trace = train_dynamic(assay, ALL_FILM, neighbor=True)
        geo_terminal, geo_terminal_trace = train_dynamic(assay, TERMINAL_FILM, neighbor=True)
        measured, arrays = evaluate_film(assay, (positive, negative, terminal, no_film, geo_full, geo_terminal), pos_trace)
        measured["terminal_only_comparison"]["training_budget"] = task["training_budgets"]["positive"]
        measured["additional_arms"] = {
            arm: {"checkpoint": save_checkpoint(module_dir, assay, arm, model), "path_update": trace}
            for arm, model, trace in (("terminal", terminal, terminal_trace), ("no_film", no_film, none_trace),
                                      ("spatial_full", geo_full, geo_full_trace),
                                      ("spatial_terminal", geo_terminal, geo_terminal_trace))}
    elif name == "condition_anchor":
        positive, pos_trace = train_dynamic(assay, ALL_FILM)
        negative, neg_trace = train_dynamic(assay, ALL_FILM, negative=True)
        unanchored = unanch_trace = None
        if task.get("anchored_comparison", {}).get("baseline_name") == "unanchored_condition_v2":
            unanchored, unanch_trace = train_dynamic(assay, ALL_FILM, unanchored_condition=True)
        measured, arrays = evaluate_condition(assay, (positive, negative, unanchored), pos_trace, task, module_dir)
        measured["executed_paired_condition_source"] = task["paired_condition_source"]
        if unanchored is not None:
            measured["additional_arms"] = {
                "unanchored_condition_v2": {
                    "checkpoint": save_checkpoint(module_dir, assay, "unanchored", unanchored),
                    "path_update": unanch_trace,
                }
            }
    elif name == "f_slope":
        positive, pos_trace = train_f_slope(assay, False)
        negative, neg_trace = train_f_slope(assay, True)
        measured, arrays = evaluate_f_slope(assay, (positive, negative), pos_trace)
    elif name == "ptm_bridge":
        pos_bridge = train_bridge(assay, False)
        neg_bridge = train_bridge(assay, True)
        measured, arrays = evaluate_bridge(assay, pos_bridge, neg_bridge)
        positive, bridge_pos, pos_trace = pos_bridge
        negative, bridge_neg, neg_trace = neg_bridge
        for trace in (pos_trace, neg_trace):
            for key, (ctx, qry) in trace.pop("complete_context_masks").items():
                arrays[f"{key}_complete_context"] = ctx
                arrays[f"{key}_complete_query"] = qry
    else:
        raise AssertionError(name)
    pos_checkpoint = save_checkpoint(module_dir, assay, "positive", positive,
                                     bridge=bridge_pos if name == "ptm_bridge" else None)
    neg_checkpoint = save_checkpoint(module_dir, assay, "negative", negative,
                                     bridge=bridge_neg if name == "ptm_bridge" else None)
    if "overall_dynamic_budget" in measured:
        measured["overall_dynamic_budget"]["positive_checkpoint_sha256"] = pos_checkpoint["sha256"]
    arrays["full_context_catalogue_indices"] = assay.context
    arrays["full_context_parent_ids"] = take(assay.data.site_features.parent_ids, assay.context)
    reported_arrays = retain_audit_arrays(module_dir, assay, arrays)
    measured["structural_diagnostics"] = measured["rms_diagnostics"].pop("structural_diagnostics")
    measured["parent_projection"] = measured["rms_diagnostics"].pop("parent_projection")
    status, reasons = evaluate_supplemental_gates(assay, task, measured, pos_checkpoint, neg_checkpoint)
    return measured | {"path_gradient_update_checked": True,
                       "negative_retrained_independently": True, "negative_reused_positive_checkpoint": False,
                       "positive_checkpoint_sha256": pos_checkpoint["sha256"],
                       "negative_checkpoint_sha256": neg_checkpoint["sha256"],
                       "permutation_mapping_sha256": permutation_object_sha,
                       "permutation_mapping_object_sha256": permutation_object_sha,
                       "permutation_mapping_file_sha256": permutation_file_sha,
                       "executed_training_budgets": task["training_budgets"],
                       "executed_axis_masks": task["axis_masks"], "consumed_input_sources": task["real_input_sources"],
                       "path_updates": {"positive": pos_trace, "negative": neg_trace},
                       "artifacts": {"positive_checkpoint": pos_checkpoint, "negative_checkpoint": neg_checkpoint,
                                     "raw_arrays": reported_arrays,
                                     "permutation_mapping": reference(permutation_path)},
                       "status": status, "additional_gate_reasons": reasons,
                       **({"blocked_reason": reasons} if status == "blocked" else {}),
                       **({"execution_error": "; ".join(reasons)} if status == "failed" else {})}


def evaluate_supplemental_gates(assay, task, evidence, positive, negative):
    failed, blocked = [], list(task.get("remaining_requirements", []))
    if positive["parameter_sha256"] == negative["parameter_sha256"]:
        failed.append("Independent positive and negative training produced identical learned parameter bytes")
    name = assay.name
    transmissions = evidence.get("layer_transmissions", {}).copy()
    if name == "condition_anchor":
        transmissions["residual_enabled"] = evidence["residual_enabled_transmission"]
        if "anchored_comparator" not in evidence:
            blocked.append(evidence["drift_evaluation"].get("comparator_blocked_reason",
                           "Actual matched drift comparator measurement is missing"))
    for intervention, comparison in transmissions.items():
        observed, expected = (np.asarray(comparison[key]) for key in ("observed_effect", "expected_effect"))
        if not np.allclose(observed, expected, rtol=NUMERIC["transmission_relative_tolerance"],
                           atol=NUMERIC["transmission_abs_tolerance"]):
            failed.append(f"Preregistered D transmission tolerance exceeded for {intervention}")
    details = evidence["score_details"]
    if name in ("f_slope", "ptm_bridge"):
        gate = details["negative_amplitude_gate"]
        if gate["status"] != "passed":
            failed.append("Negative-control raw RMS exceeds the preregistered zero-signal amplitude tolerance")
        if not gate["pcc_defined"]:
            blocked.append("Negative-control PCC is undefined at zero variance; raw amplitude remains recorded")
    if name == "ptm_bridge" and evidence["metrics"]["bridge_invisible_mask_value_effect_max_abs"] != 0:
        failed.append("Changing invisible PTM values changed the bridge code")
    if name == "f_slope":
        if evidence.get("nir_blocked_reason"):
            blocked.append(evidence["nir_blocked_reason"])
        if any("score" not in item for item in evidence.get("nir_evaluations", {}).values()):
            blocked.append("Official NIR undefined on the fixed query/gallery support")
    if failed:
        return "failed", failed + list(dict.fromkeys(blocked))
    if blocked:
        return "blocked", list(dict.fromkeys(blocked))
    return "measured", []


def verified_request(args, seal, guard):
    request_document = checked_metadata(args.request, seal, guard)
    require(request_document.sha256 == args.request_sha256, "Scientific request differs from its pinned byte SHA")
    request = request_document.data
    root = Path(args.request).parent
    op_document = checked_metadata(root / "operationalization.json", seal, guard)
    require(op_document.sha256 == request["operationalization_sha256"], "Operationalization bytes differ")
    require(op_document.data["decisions"] == NUMERIC and op_document.data["status"] == "approved",
            "Operationalization differs from the fixed scientific definitions")
    code_document = checked_metadata(root / "code_manifest.json", seal, guard)
    require(code_document.sha256 == request["identities"]["code_sha256"], "Preregistered code manifest identity differs")
    require(code_document.data == source_manifest(), "Executed code differs from preregistration")
    require(request["seed"] == SEED, "Execution seed differs")
    require(request["seal_receipt_sha256"] == args.seal_receipt_sha256 and
            request["guard_source_sha256"] == args.guard_source_sha256, "M0 receipt or guard differs from preregistration")
    require(request["functional_plan_sha256"] == digest(PLAN_PATH), "Functional plan differs")
    require(request.get("architecture_design") == architecture_design_identity(),
            "Preregistered architecture design differs from the current design")
    keys = ("design_sha256", "input_manifest_sha256", "seal_manifest_sha256")
    if "brief_sha256" in seal or "brief_sha256" in request["identities"]:
        keys = (*keys, "brief_sha256")
    require(all(key in request["identities"] and key in seal and request["identities"][key] == seal[key] for key in keys),
            "M0 input or design provenance differs from preregistration")
    require(set(request["module_tasks"]) == set(MODULES), "Scientific request does not enumerate the five modules")
    return request_document, op_document


def request_binding(request_document):
    request = request_document.data
    return {"request_sha256": request_document.sha256,
            "request_object_sha256": canonical_sha256(request),
            "seal_receipt_sha256": request["seal_receipt_sha256"],
            "architecture_design": request.get("architecture_design"),
            "allowed_source_reads_sha256": canonical_sha256(request["training_allowed_read_events"]),
            "module_source_manifest_sha256": canonical_sha256({
                name: request["module_tasks"][name]["real_input_sources"] for name in MODULES})}


def module_evidence_identity(request, name):
    task = request["module_tasks"][name]
    return {"module_id": name, "task_sha256": canonical_sha256(task), "seed": SEED,
            "evidence_kind": CONTRACT["evidence_kind"], "identities": request["identities"],
            "module_source_sha256": canonical_sha256(task["real_input_sources"])}


def unscheduled_row(request, name):
    return module_evidence_identity(request, name) | {
        "status": "blocked", "attempted": False, "blocked_reason": "Module not scheduled in this execution"}


def global_budget(request, rows):
    task = request["module_tasks"][GLOBAL_BUDGET_MODULE]
    row = next(r for r in rows if r["module_id"] == GLOBAL_BUDGET_MODULE)
    preregistration, actual = task.get("overall_dynamic_budget"), row.get("overall_dynamic_budget")
    if not isinstance(preregistration, dict) or not isinstance(actual, dict):
        return {}, "Actual D with real anchor conditions and active residual was unavailable on preregistered support"
    require(all(actual.get(key) == value for key, value in preregistration.items()),
            "Overall dynamic budget support, intervention, or source differs from preregistration")
    require(actual.get("positive_checkpoint_sha256") == row.get("positive_checkpoint_sha256")
            and bool(actual.get("positive_checkpoint_sha256")),
            "Overall dynamic budget checkpoint does not match the condition positive arm")
    require(actual.get("condition_enabled") is True and actual.get("residual_enabled") is True
            and actual.get("residual_includes_gate") is True,
            "Overall dynamic budget must use condition and the actual gated residual")
    if (actual.get("anchored_rows") != actual["sample_rows"] or not actual.get("active_condition_rows")
            or not actual.get("raw_condition_rms", 0) > 0):
        return {}, "Preregistered full-path measurement lacks real active anchor or conditional signal"
    return actual, None


def publish_outcome(args, output, request_document, op_document, guard, rows, selected, started, finished,
                    *, component_receipts=None):
    request = request_document.data
    binding = request_binding(request_document)
    dynamic_budget, budget_blocker = global_budget(request, rows)
    module_names = [name for name in MODULES if name in selected]
    evidence = {"schema": "shared_program_m1_evidence_v1", **binding,
                "identities": request["identities"], "operationalization_sha256": op_document.sha256,
                "evidence_kind": CONTRACT["evidence_kind"], "seed": SEED,
                "started_at": started, "finished_at": finished, "scheduled_modules": module_names,
                "architecture": ARCHITECTURE, "dynamic_budget": dynamic_budget, "modules": rows}
    if budget_blocker:
        evidence["dynamic_budget_blocked_reason"] = budget_blocker
    if component_receipts is not None:
        evidence["component_receipts"] = component_receipts
    evidence_path = output / "functional_evidence.json"
    evidence_sha = json_write(evidence_path, evidence)
    report = audit_m1(request_document, read_document(evidence_path), seal_bundle_dir=args.bundle_dir,
                      seal_receipt_sha256=args.seal_receipt_sha256, operationalization_document=op_document,
                      guard=guard)
    require(set(selected) == set(MODULES) or not report["m2_allowed"],
            "A partial module job cannot release M2")
    report_sha = json_write(output / "functional_audit.json", report)
    return {"status": report["status"], "evidence_sha256": evidence_sha, "audit_sha256": report_sha,
            "m2_allowed": report["m2_allowed"], "module_status": report["module_status"],
            "execution_status": {row["module_id"]: row["status"] for row in rows},
            "scheduled_modules": module_names, "measurement_started_at": started, "measurement_finished_at": finished,
            "dynamic_budget_blocked_reason": budget_blocker, **binding}


def run(args, output, data, request_document, op_document, guard):
    request = request_document.data
    require(request["runtime_binding"] == args.device, "Execution device differs from preregistration")
    require(request["training_allowed_read_events"] == list(data.access_events), "Authorized reads differ from preregistration")
    started = now()
    rows = []
    selected = set(args.module or MODULES)
    for name in MODULES:
        task = request["module_tasks"][name]
        row = module_evidence_identity(request, name) | {"attempted": True}
        if name not in selected:
            row = unscheduled_row(request, name)
        elif task["status"] != READY:
            row.update(status="blocked", blocked_reason=task.get("blocked_reasons", []))
        else:
            current, assay = preflight(data, name)
            require(current == task, f"{name} execution population, teacher, or budget differs from preregistration")
            print(f"M1 functional task running {name}", flush=True)
            try:
                row.update(run_module(assay, task, output))
            except TaskBlocked as exc:
                row.update(status="blocked", blocked_reason=str(exc))
            except (RuntimeError, ValueError) as exc:
                row.update(status="failed", execution_error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
        print(f"M1 functional task {name}: {row['status']}", flush=True)
    return publish_outcome(args, output, request_document, op_document, guard, rows, selected, started, now())


def checked_metadata(path, seal, guard):
    from .sealing import call_guard, resolve_workspace_path

    path = Path(path)
    layout = seal["workspace_layout"]
    call_guard(guard, [path], required=True)
    real = resolve_workspace_path(path, layout["root"]["path"], layout=layout)
    call_guard(guard, [real], required=True)
    return read_document(real)


def validate_component(receipt, evidence, request_document, op_document, *, evidence_sha256):
    request = request_document.data
    expected = request_binding(request_document)
    require(receipt.get("action") == "run" and receipt.get("evidence_sha256") == evidence_sha256,
            "Module run receipt does not attest the actual scientific evidence bytes")
    require(all(receipt.get(key) == value and evidence.get(key) == value for key, value in expected.items()),
            "Module run scientific request, seal or source digest differs")
    require(evidence.get("schema") == "shared_program_m1_evidence_v1" and evidence.get("identities") == request["identities"]
            and evidence.get("operationalization_sha256") == op_document.sha256
            and evidence.get("architecture") == ARCHITECTURE and evidence.get("seed") == SEED
            and evidence.get("evidence_kind") == CONTRACT["evidence_kind"],
            "Module run evidence protocol, provenance or architecture differs")
    scheduled = evidence.get("scheduled_modules")
    require(isinstance(scheduled, list) and bool(scheduled) and len(set(scheduled)) == len(scheduled)
            and set(scheduled) <= set(MODULES) and receipt.get("scheduled_modules") == scheduled,
            "Module run receipt and evidence do not attest a unique planned module population")
    marks = (request["sealed_at"], evidence.get("started_at"), evidence.get("finished_at"))
    times = [_timestamp(value) for value in marks]
    require(all(time is not None for time in times) and times[0] <= times[1] <= times[2]
            and marks[1:] == (receipt.get("measurement_started_at"), receipt.get("measurement_finished_at")),
            "Module run scientific timeline differs from its receipt or preregistration")
    rows = evidence.get("modules")
    require(isinstance(rows, list) and len(rows) == len(MODULES)
            and all(isinstance(row, dict) for row in rows), "Module run evidence has invalid rows")
    by_module = {row.get("module_id"): row for row in rows}
    require(set(by_module) == set(MODULES), "Module run evidence duplicated or omitted a declared module")
    statuses = receipt.get("execution_status", {})
    for name, row in by_module.items():
        binding = module_evidence_identity(request, name)
        require(all(row.get(key) == value for key, value in binding.items()), "Module row task or source digest differs")
        require(row.get("attempted") is (name in scheduled) and statuses.get(name) == row.get("status"),
                "Module row status or scheduling identity differs from run receipt")
        require(name in scheduled or row == unscheduled_row(request, name),
                "A run may not return measurements for an unscheduled module")
        task = request["module_tasks"][name]
        checkpoint_present = "positive_checkpoint_sha256" in row
        if checkpoint_present or row["status"] == "measured":
            require(row.get("consumed_input_sources") == task["real_input_sources"]
                    and row.get("executed_axis_masks") == task.get("axis_masks")
                    and row.get("executed_training_budgets") == task.get("training_budgets"),
                    "Module measured source, support or budget differs from preregistration")
            verify_permutation_identity(task, row)
            if name == "condition_anchor":
                require(isinstance(task.get("paired_condition_source"), dict)
                        and row.get("executed_paired_condition_source") == task["paired_condition_source"],
                        "Measured ordered condition counterpart evidence differs from preregistration")
    return {name: by_module[name] for name in scheduled}, marks[1:]


def verify_permutation_identity(task, row):
    mapping = row.get("artifacts", {}).get("permutation_mapping", {})
    expected = task.get("permutation_mapping_object_sha256")
    actual_object = row.get("permutation_mapping_object_sha256")
    actual_file = row.get("permutation_mapping_file_sha256")
    require(isinstance(expected, str) and len(expected) == 64 and actual_object == expected
            and row.get("permutation_mapping_sha256") == expected,
            "Measured permutation object differs from preregistration")
    require(isinstance(actual_file, str) and len(actual_file) == 64 and mapping.get("sha256") == actual_file,
            "Measured permutation file SHA differs from the private artifact identity")


def aggregate(args, output, request_document, op_document, seal, guard):
    result_rows, components, timelines = {}, [], []
    for label, pinned_sha in args.module_run:
        receipt_path = Path(label)
        require(receipt_path.name == "functional_receipt.json", "Provide each original module run functional_receipt.json")
        receipt = checked_metadata(receipt_path, seal, guard)
        require(receipt.sha256 == pinned_sha, "Module run receipt SHA differs from the executor's pinned digest")
        evidence = checked_metadata(receipt_path.with_name("functional_evidence.json"), seal, guard)
        selected, times = validate_component(receipt.data, evidence.data, request_document, op_document,
                                             evidence_sha256=evidence.sha256)
        require(not set(selected).intersection(result_rows), "Each module may be supplied by exactly one sealed run")
        for name, row in selected.items():
            if "permutation_mapping_file_sha256" not in row:
                continue
            mapping_path = receipt_path.parent / name / f"{name}_permutation.json"
            mapping = checked_metadata(mapping_path, seal, guard)
            require(mapping.sha256 == row["permutation_mapping_file_sha256"]
                    and canonical_sha256(mapping.data) == row["permutation_mapping_object_sha256"],
                    "Archived negative-control permutation bytes or canonical payload differs")
        result_rows.update(selected)
        timelines.append(times)
        components.append({"receipt_path": str(receipt_path), "receipt_sha256": receipt.sha256,
                           "evidence_sha256": evidence.sha256, "modules": list(selected)})
    request = request_document.data
    rows = [result_rows[name] if name in result_rows else unscheduled_row(request, name) for name in MODULES]
    started = min((time[0] for time in timelines), key=_timestamp)
    finished = max((time[1] for time in timelines), key=_timestamp)
    return publish_outcome(args, output, request_document, op_document, guard, rows, set(result_rows), started, finished,
                           component_receipts=components)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "aggregate"))
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--seal-receipt-sha256", required=True)
    parser.add_argument("--guard-source-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--approval-reference")
    parser.add_argument("--request", type=Path)
    parser.add_argument("--request-sha256")
    parser.add_argument("--module", action="append", choices=MODULES)
    parser.add_argument("--module-run", action="append", nargs=2, metavar=("RECEIPT", "RECEIPT_SHA256"))
    args = parser.parse_args(argv)
    if args.action == "prepare" and not args.approval_reference:
        parser.error("prepare requires --approval-reference identifying the executor decision")
    if args.action in ("run", "aggregate") and not (args.request and args.request_sha256):
        parser.error("run and aggregate require --request and --request-sha256")
    if (args.action == "aggregate") != bool(args.module_run):
        parser.error("aggregate requires at least one --module-run RECEIPT RECEIPT_SHA256")
    if args.module and args.action != "run":
        parser.error("--module selects tasks only for run")
    if args.threads < 1:
        parser.error("--threads must be positive")
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(args.threads)
    _disable_cuda_tf32()
    args.output.mkdir(parents=True, exist_ok=False)
    started = now()
    try:
        seal, guard = verified_seal(args)
        if args.action == "prepare":
            summary = prepare(args, args.output, verified_data(args, seal, guard), seal)
        else:
            request_document, op_document = verified_request(args, seal, guard)
            if args.action == "run":
                data = verified_data(args, seal, guard)
                summary = run(args, args.output, data, request_document, op_document, guard)
            else:
                summary = aggregate(args, args.output, request_document, op_document, seal, guard)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        summary = {"status": "blocked", "blocker": f"{type(exc).__name__}: {exc}", "m2_allowed": False}
    summary.update(action=args.action, started_at=started, finished_at=now(), seed=SEED)
    json_write(args.output / "functional_receipt.json", summary)
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
    return 0 if summary["status"] in ("preregistered", "passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
