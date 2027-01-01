"""Bind the predeclared RNA-only fit study-mean anchor population to authenticated training rows and sealed access events. Verifies exclusive fit and dev splits, donor disjointness, and isolated RNA read provenance, maps tissue samples by study and single-lineage samples by validated lineage metadata, and records a hashed reference definition without inferring biological state from held-out assay values."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from typing import Any

import numpy as np

from .inputs import _open_bound
from .sealing import NAT_STUDY_TISSUES, _digest, _need, _token, canonical_json, lexical_path, sha256_bytes


REFERENCE_METHOD = "fit_study_mean"
EVENT_FIELDS = ("artifact_id", "role", "path", "sha256", "bytes")
ROLES = ("FIT", "DEV")
MODES = {"tissue", "single_lineage"}


@dataclass(frozen=True)
class StudyAnchorInputs:
    """The original data with only the reference membership supplied."""

    data: Any
    anchor_groups: tuple[str, ...]
    anchor_reference_mask: Any
    anchor_reference_definition: dict
    source_identities: tuple[dict, ...]
    anchor_routes: tuple[str, ...]

    def __getattr__(self, name):
        return getattr(self.data, name)


def _mask(value, count):
    """Convert a boolean role mask to a validated 1D numpy bool array of length `count`."""
    observed = np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value)
    _need(observed.shape == (count,) and observed.dtype.kind == "b", "Study anchor role mask differs from the row axis")
    return observed


def _study(row: dict) -> str:
    """Resolve the canonical study identifier for a reference row."""
    accession = row["accession"]
    if accession != "CPTAC_NAT":
        return _token(accession, "native source study")
    parts = row["sample_id"].split(":")
    _need(len(parts) == 3 and parts[0] == accession and parts[1] in NAT_STUDY_TISSUES
          and parts[2] == row["donor_id"], "NAT source study does not follow the sealed sample identity")
    return parts[1]


def _rna_membership(data, training: dict, sample_ids: tuple[str, ...]) -> tuple[dict, list[dict]]:
    """Verify RNA access events against the sealed training allowlist and return role coverage."""
    entities = {item["artifact_id"]: item for item in training["allowed_entities"]}
    relevant_samples = set(sample_ids)
    proven = {role: set() for role in ROLES}
    events = []
    seen = set()
    for event in data.access_events:
        artifact = event.get("artifact_id")
        entity = entities.get(artifact)
        _need(entity is not None, "An M1 input event has no sealed source")
        if "RNA" not in entity["modalities"] or not relevant_samples.intersection(entity["sample_ids"]):
            continue
        identity = {key: entity[key] for key in EVENT_FIELDS}
        role = identity["role"]
        _need(role in ROLES and entity["physically_isolated"] is True and event == identity | {"stage": "M1"}
              and artifact not in seen, "Study anchor RNA source differs from the isolated M1 read event")
        _digest(identity["sha256"], "FIT/DEV RNA source")
        proven[role].update(entity["sample_ids"])
        seen.add(artifact)
        events.append(identity)
    return proven, events


def _lineage_groups(data, manifest, training, guard):
    """Load and validate sealed lineage labels for single-lineage RNA samples."""
    samples = {sample for sample, mode in zip(data.sample_ids, data.modes) if mode == "single_lineage"}
    source = manifest.get("input_alignment", {}).get("lineage_reference_asset")
    if not samples or source is None:
        return {}, None
    with _open_bound(source, lexical_path(training["workspace_root"]), guard,
                     layout=training["workspace_layout"]) as (stream, identity):
        document = json.load(stream)
    _need(isinstance(document, dict) and document.get("schema") == "shared_program_lineage_reference_metadata_v1"
          and document.get("taxon_id") == 9606 and isinstance(document.get("rows"), list),
          "The sealed lineage reference metadata schema differs")
    references = {row["sample_id"]: (row["donor_id"], row["accession"])
                  for role in ROLES for row in training["reference_rows"][role]}
    labels = {}
    for row in document["rows"]:
        _need(isinstance(row, dict), "Lineage reference row must be identity metadata")
        sample = row.get("sample_id")
        _need(sample in samples and sample not in labels and references.get(sample) ==
              (row.get("donor_id"), row.get("study_id")), "Lineage identity does not match an allowed RNA sample")
        labels[sample] = _token(row.get("lineage_id"), "lineage ID")
    _need(set(labels) == samples, "The sealed lineage metadata does not cover the single-lineage RNA axis")
    return labels, identity


def bind_fit_study_mean(data, verified_bundle: dict, *, reference_method: str, guard=None) -> StudyAnchorInputs:
    """Derive fixed RNA-only references from the verified production FIT roster."""
    _need(reference_method == REFERENCE_METHOD, "The requested anchor method is not the predeclared FIT study mean")
    receipt, manifest, training = (verified_bundle[name] for name in ("receipt", "manifest", "training_access"))
    seal_manifest_sha = sha256_bytes(canonical_json(manifest))
    _need(receipt.get("status") == "sealed" and receipt.get("m0_pass") is True
          and receipt.get("m1_authorized") is True and receipt.get("holdout_eval_authorized") is False
          and manifest.get("purpose") == "production" and receipt.get("seal_manifest_sha256") == seal_manifest_sha,
          "Study anchors require the verified production M0 seal")

    sample_ids, donor_ids, studies, modes = map(tuple, (data.sample_ids, data.donor_ids, data.study_ids, data.modes))
    count = len(sample_ids)
    _need(count > 0 and data.rna.shape[0] == count == len(set(sample_ids)) == len(donor_ids) == len(studies) == len(modes)
          and set(modes) <= MODES, "Study anchor metadata does not follow the authenticated RNA rows")
    fit, dev = _mask(data.fit_mask, count), _mask(data.dev_mask, count)
    _need(np.all(fit ^ dev) and fit.any() and dev.any(), "RNA rows must be exclusively assigned to FIT or DEV")
    covered, access = _rna_membership(data, training, sample_ids)
    lineage, lineage_source = _lineage_groups(data, manifest, training, guard)
    routes = tuple("study" if mode == "tissue" else "lineage" if sample in lineage else "lineage_unavailable"
                   for mode, sample in zip(modes, sample_ids))
    groups = tuple(f"tissue:{_token(study, 'anchor study')}" if route == "study" else
                   f"single_lineage:{lineage[sample]}" if route == "lineage" else "single_lineage:unavailable"
                   for route, study, sample in zip(routes, studies, sample_ids))
    usable = np.asarray(routes) != "lineage_unavailable"
    references_fit = fit & usable
    population = []
    for role, mask in (("FIT", fit), ("DEV", dev)):
        reference = {row["sample_id"]: (row["donor_id"], _study(row)) for row in training["reference_rows"][role]}
        actual = {sample_ids[index] for index in np.flatnonzero(mask)}
        _need(actual == covered[role] and actual <= set(reference),
              f"{role} RNA population differs from its sealed physically isolated entity")
        for index in np.flatnonzero(mask):
            sample, donor, study = sample_ids[index], donor_ids[index], studies[index]
            _need(reference[sample] == (donor, study),
                  f"{role} RNA sample, donor and study binding differs from the verified seal")
            if references_fit[index]:
                population.append([sample, donor, study, modes[index], groups[index], routes[index]])
    _need(not {donor_ids[index] for index in np.flatnonzero(fit)}
          & {donor_ids[index] for index in np.flatnonzero(dev)}, "FIT and DEV anchor populations share a donor")

    fit_groups = Counter(groups[index] for index in np.flatnonzero(references_fit))
    dev_groups = {groups[index] for index in np.flatnonzero(dev)}
    mask_sha = sha256_bytes(canonical_json(references_fit.tolist()))
    population_sha = sha256_bytes(canonical_json(population))
    source_rows = [identity for identity in access if identity["role"] == "FIT"]
    definition = {"schema": "shared_program_m1_study_anchor_v1", "method": reference_method,
                  "reference_population_sha256": population_sha, "reference_mask_sha256": mask_sha,
                  "seal_manifest_sha256": seal_manifest_sha, "isolated_fit_rna_sources": source_rows,
                  "reference_rows": len(population), "fit_rows_by_study_mode": dict(sorted(fit_groups.items())),
                  "dev_groups_without_fit_reference": sorted(dev_groups - set(fit_groups)),
                  "reference_group_rule": "same study for tissue or same authenticated lineage for single_lineage, eligible FIT RNA rows",
                  "anchor_routes": dict(sorted(Counter(routes).items())), "lineage_reference_source": lineage_source,
                  "encoder_prototype": "mean of reference latent encodings",
                  "teacher_centering": "mean of RNA over the same fixed FIT reference rows",
                  "dev_reference_rows": 0, "biological_state_inferred": False}
    identity = sha256_bytes(canonical_json(definition))
    source = {"source_id": "m1_fit_study_mean_anchor_population", "sha256": identity, "taxon_id": 9606}
    original = tuple(data.source_identities)
    _need(all(item["source_id"] != source["source_id"] for item in original), "FIT study anchors are already attached")
    anchor_mask = data.fit_mask.new_tensor(references_fit) if hasattr(data.fit_mask, "new_tensor") else references_fit
    additional = (() if lineage_source is None else
                  ({"source_id": "m1_lineage_reference_metadata", "sha256": lineage_source["sha256"], "taxon_id": 9606},))
    return StudyAnchorInputs(
        data, groups, anchor_mask, {**definition, "sha256": identity}, (*original, *additional, source), routes,
    )
