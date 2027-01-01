"""Bind auxiliary functional evaluation inputs to verified training and development identities.

Checks manifest digests, access events, sample axes, donor identifiers, and
study provenance before attaching biological condition priors or wrapping the
development nearest-neighbor retrieval gallery scorer. This ensures evaluation
residuals and prior annotations are computed strictly over authorized human
cohorts without holdout contamination or mismatched sample metadata.
"""

from dataclasses import dataclass

import numpy as np

from .sealing import _need, canonical_json, sha256_bytes


@dataclass(frozen=True)
class _Gallery:
    sample_ids: tuple[str, ...]
    nir_gallery_clusters: tuple[str, ...]
    nir_gallery_source_sha256: str
    permitted_rows: frozenset[int]
    identity: dict


def _bind_dev_gallery(data, verified: dict) -> _Gallery:
    receipt = verified["receipt"]
    manifest = verified["manifest"]
    manifest_sha = sha256_bytes(canonical_json(manifest))
    _need(receipt.get("status") == "sealed" and receipt.get("m0_pass") is True
          and receipt.get("m1_authorized") is True and receipt.get("holdout_eval_authorized") is False
          and manifest.get("purpose") == "production" and manifest_sha == receipt.get("seal_manifest_sha256"),
          "The DEV retrieval gallery requires a verified production M0 manifest")

    artifact = "human_dev_inputs"
    entities = [item for item in verified["training_access"]["allowed_entities"]
                if item["artifact_id"] == artifact and item["role"] == "DEV"]
    _need(len(entities) == 1, "The verified seal lacks the unique isolated DEV inputs")
    entity = entities[0]
    identity = {key: entity[key] for key in ("role", "artifact_id", "path", "sha256", "bytes")}
    events = [event for event in data.access_events if event.get("artifact_id") == artifact]
    _need(events == [identity | {"stage": "M1"}],
          "The DEV retrieval gallery differs from the isolated source opened by M1")

    sample_ids, donor_ids, studies = map(tuple, (data.sample_ids, data.donor_ids, data.study_ids))
    mask = data.dev_mask
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask)
    _need(mask.dtype.kind == "b" and mask.shape == (len(sample_ids),)
          and len(sample_ids) == len(set(sample_ids)) == len(donor_ids) == len(studies),
          "DEV gallery axes differ from the verified sample axis")
    indices = np.flatnonzero(mask)
    rows = [(sample_ids[i], donor_ids[i], studies[i]) for i in indices]
    populations = [population for population in manifest["reference_populations"]
                   if population["role"] == "DEV" and population["population_id"] == "native_dev"]
    _need(len(populations) == 1, "The verified seal lacks the unique native DEV reference population")
    population = populations[0]
    reference_rows = {(row["sample_id"], row["donor_id"], row["accession"]) for row in population["rows"]}
    _need(len(rows) == population["expected_rows"] == len(reference_rows) and set(rows) == reference_rows
          and {sample for sample, _, _ in rows} == set(entity["sample_ids"])
          and {donor for _, donor, _ in rows} == set(entity["donor_ids"])
          and {study for _, _, study in rows} == set(entity["accessions"]),
          "DEV retrieval sample, donor and study rows differ from the sealed native DEV population")

    closure = {"schema": "shared_program_m1_dev_nir_gallery_v1", "seal_manifest_sha256": manifest_sha,
               "dev_source": identity, "sample_donor_study_rows": rows}
    gallery_identity = {
        "gallery_source_sha256": sha256_bytes(canonical_json(closure)),
        "gallery_clusters_sha256": sha256_bytes(canonical_json([donor for _, donor, _ in rows])),
        "gallery_input_sha256": identity["sha256"],
        "gallery_seal_manifest_sha256": manifest_sha,
        "gallery_dev_rows": len(rows),
        "gallery_rule": "M0 native DEV canonical donors on fixed M1 scoring rows with official total centering and min_shared=20",
    }
    return _Gallery(sample_ids, donor_ids, gallery_identity["gallery_source_sha256"],
                    frozenset(indices.tolist()), gallery_identity)


@dataclass(frozen=True)
class DevNIR:
    scorer: object
    permitted_rows: frozenset[int]
    identity: dict

    def score_residuals(self, prediction, target, *, rows, parent_ids, population_sha256):
        indices = np.asarray(rows)
        _need(indices.ndim == 1 and indices.dtype.kind in "iu" and len(indices) > 0,
              "NIR requires an ordered population of active DEV rows")
        selected = set(indices.tolist())
        _need(len(selected) == len(indices) and selected <= self.permitted_rows
              and len(prediction) == len(target) == len(indices),
              "NIR rows differ from the fixed authorized DEV population")
        return self.scorer.score_residuals(prediction, target, rows=indices, parent_ids=parent_ids,
                                           population_sha256=population_sha256)


def bind_dev_nir(data, verified_bundle: dict, guard) -> DevNIR:
    """Use the bundle returned by verify_seal_bundle and its matching AllowedInputs."""
    from .functional_references import official_nir

    gallery = _bind_dev_gallery(data, verified_bundle)
    scorer = official_nir(gallery, guard, verified_bundle["receipt"]["workspace_layout"])
    return DevNIR(scorer, gallery.permitted_rows, scorer.identity | gallery.identity)


def attach_condition_priors(data, verified_bundle: dict, guard):
    """Bind native and optionally paired priors before constructing study anchors."""
    from .biological_prior import bind_condition_priors

    try:
        native = bind_condition_priors(data, verified_bundle, guard=guard)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        data.condition_priors = None
        data.condition_prior_definition = None
        data.condition_prior_blocked = str(exc)
        if getattr(data, "condition_reference_inputs", None) is not None:
            data.condition_reference_inputs = None
            data.condition_reference_blocked = "Biological prior binding: " + str(exc)
        return
    data.condition_priors = native.condition_priors
    data.condition_prior_definition = native.condition_prior_definition
    data.condition_prior_runtime = native.condition_prior_runtime
    data.source_identities = native.source_identities
    paired = getattr(data, "condition_reference_inputs", None)
    if paired is not None:
        try:
            data.condition_reference_inputs = bind_condition_priors(
                paired, verified_bundle, guard=guard, fit_prior=native.condition_prior_runtime,
            )
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            data.condition_reference_inputs = None
            data.condition_reference_blocked = "Paired biological prior binding: " + str(exc)
