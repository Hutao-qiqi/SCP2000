"""Bind authenticated, ordered RNA sample pairs representing contrasting cellular states for condition-response evaluation with zero normal-tissue exposure.

Cross-checks sample, donor, and study metadata across pinned manifests, ranks pure-tumor rows by cell-cycle holoenzyme prior activity, and emits paired control-versus-proliferative index structures without reusing native rows. This isolates genuine proliferation-associated signaling shifts from donor or tissue confounding."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import io
import os
from pathlib import Path
from typing import Any

import numpy as np

from .access import TrainingAccess
from .inputs import _donor_identity, _open_bound
from .nat204_lock import assert_zero_normal_tissue_studies
from .nat_rna import NAT_SAMPLE, ROLES, NatDonorMatch, load_nat_rna
from .sealing import Guard, _need, canonical_json, lexical_path, sha256_bytes
from .study_anchors import _mask, _rna_membership


_NATIVE_TISSUE_SOURCE_SPECS = (
    {
        "source_id": "condition_native_calibration_metadata",
        "rel_path": "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/retrain_v1/calibration/sample_manifest.tsv",
        "sha256": "1ac473f3c28a12fa8ec99bbd742d338aeeb3119d6fcbb4ab72a394614bc77490",
        "bytes": 2242083,
    },
    {
        "source_id": "condition_native_deconvolution_metadata",
        "rel_path": "experiments/bulk/cell_composition_branch_v1_20261103/results/final_deconvolution_20261103/sample_metadata.tsv",
        "sha256": "18121968a4d3ae88eadb3c2fe17b2f1e9a27d1ac32f9b37a78332e5fb22673e8",
        "bytes": 2111112,
    },
)


def _resolve_workspace_root(workspace_root: Path | str | None = None) -> Path:
    if workspace_root is not None:
        return lexical_path(workspace_root)
    env_root = (
        os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
        or os.environ.get("SCP_ROOT", "").strip()
    )
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


def native_tissue_sources(workspace_root: Path | str | None = None) -> tuple[dict[str, Any], ...]:
    """Resolve pinned native tissue metadata sources dynamically against workspace_root."""
    root = _resolve_workspace_root(workspace_root)
    return tuple(
        {
            "source_id": spec["source_id"],
            "path": str(root / spec["rel_path"]),
            "sha256": spec["sha256"],
            "bytes": spec["bytes"],
        }
        for spec in _NATIVE_TISSUE_SOURCE_SPECS
    )


NATIVE_TISSUE_SOURCES = native_tissue_sources()
PAIR_COUNTS = {"FIT": {"PDC000128": 49, "PDC000149": 53, "PDC000271": 11},
               "DEV": {"PDC000128": 7, "PDC000149": 16, "PDC000271": 2}}
PAIR_REFERENCE_METHOD = "same_study_fit_nat"
TUMOR_PAIR_REFERENCE_METHOD = "same_study_fit_tumor_cellcycle_holoenzyme_baseline"
CELLCYCLE_HOLOENZYMES = ("holo:CDK4_6", "holo:CDK2", "holo:CDK1", "holo:AURKA", "holo:PLK1")
COMMON_FIELDS = {"sample_id", "study", "donor_group", "tissue_class", "phenotype_evidence",
                 "rna_reused_from_sample"}


@dataclass(frozen=True)
class ConditionInputs:
    data: Any
    rna: Any
    fit_mask: Any
    dev_mask: Any
    sample_ids: tuple[str, ...]
    donor_ids: tuple[str, ...]
    study_ids: tuple[str, ...]
    state_ids: tuple[str, ...]
    modes: tuple[str, ...]
    anchor_groups: tuple[str, ...]
    anchor_reference_mask: Any
    state_pair_reference: Any
    paired_control_rows: Any
    source_identities: tuple[dict, ...]
    access_events: tuple[dict, ...]
    metadata_access_events: tuple[dict, ...]
    condition_pair_definition: dict
    pair_unit_ids: tuple[str, ...] | None = None
    anchor_route: str = "control"
    rna_input_unit: str = "fit_z"
    ptm: None = None
    ptm_keys: None = None
    ptm_mask: None = None
    protein: None = None
    f0: None = None
    delta_protein: None = None
    ptm_bridge: None = None
    nir: None = None

    def __getattr__(self, name):
        return getattr(self.data, name)


def _selected_metadata(reference, training, guard, expected, fields):
    with _open_bound(reference, lexical_path(training["workspace_root"]), guard,
                     layout=training["workspace_layout"]) as (stream, identity):
        reader = csv.DictReader(io.StringIO(stream.read().decode("utf-8-sig")), delimiter="\t")
        _need(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
              and fields <= set(reader.fieldnames), "Native condition metadata columns differ")
        selected = {}
        for row in reader:
            _need(None not in row and None not in row.values(), "Native condition metadata row schema differs")
            sample = row["sample_id"]
            if sample in expected:
                _need(sample not in selected, "Native condition metadata has a duplicate counterpart")
                selected[sample] = {field: row[field].strip() for field in fields}
    _need(set(selected) == expected, "Native condition metadata is missing a sealed counterpart")
    return selected, {"source_id": reference["source_id"], **identity, "access_class": "identity_metadata"}


def bind_tumor_condition_pairs(
    data,
    verified_bundle: dict,
    *,
    guard: Guard,
    base_source_identities: tuple[dict, ...],
) -> Any:
    """Construct pure-tumor ordered cell-cycle state pairs with zero NAT exposure."""
    import torch
    from .biological_prior import bind_condition_priors

    receipt, manifest, training = (verified_bundle[name] for name in ("receipt", "manifest", "training_access"))
    manifest_sha = sha256_bytes(canonical_json(manifest))
    _need(receipt.get("status") == "sealed" and receipt.get("m0_pass") is True
          and receipt.get("m1_authorized") is True and receipt.get("holdout_eval_authorized") is False
          and manifest.get("purpose") == "production" and receipt.get("seal_manifest_sha256") == manifest_sha,
          "Tumor condition pairs require the verified production seal")
    prior_runtime = getattr(data, "condition_prior_runtime", None)
    priors = getattr(data, "condition_priors", None)
    _need(prior_runtime is not None and priors is not None,
          "Tumor condition pairs require the FIT-only biological prior runtime")
    sample_ids = tuple(data.sample_ids)
    donor_ids = tuple(data.donor_ids)
    study_ids = tuple(data.study_ids)
    modes = tuple(data.modes)
    count = len(sample_ids)
    fit_mask_np = _mask(data.fit_mask, count)
    dev_mask_np = _mask(data.dev_mask, count)
    _need(np.all(fit_mask_np ^ dev_mask_np), "Native FIT and DEV masks must partition the RNA axis")
    covered, _ = _rna_membership(data, training, sample_ids)
    expected_samples = set(sample_ids)
    sources = native_tissue_sources(training["workspace_root"])
    first, calibration = _selected_metadata(
        sources[0], training, guard, expected_samples, COMMON_FIELDS | {"row_index", "rna_measured"}
    )
    second, deconvolution = _selected_metadata(
        sources[1], training, guard, expected_samples, COMMON_FIELDS | {"model_row"}
    )
    axis = prior_runtime.pathway_axis
    holo_cols = [axis.index(name) for name in CELLCYCLE_HOLOENZYMES if name in axis]
    _need(len(holo_cols) == len(CELLCYCLE_HOLOENZYMES), "Frozen cell-cycle holoenzyme prior columns are incomplete")
    pathway_np = priors.pathway.detach().cpu().numpy()
    cellcycle_score = pathway_np[:, holo_cols].mean(axis=1, dtype=np.float64)

    # Deduplicate to at most one genuine measured tumor row per canonical donor.
    by_role_study: dict[tuple[str, str], list[int]] = defaultdict(list)
    seen_donors: set[str] = set()
    used_source_rows: set[int] = set()
    for idx in sorted(range(count), key=lambda row_idx: sample_ids[row_idx]):
        sample = sample_ids[idx]
        donor = donor_ids[idx]
        study = study_ids[idx]
        role = "FIT" if fit_mask_np[idx] else "DEV"
        _need(sample in covered[role] and modes[idx] == "tissue", "Unexpected mode or uncovered RNA row")
        calibration_row, deconvolution_row = first[sample], second[sample]
        row_position = calibration_row["row_index"]
        _need(row_position.isascii() and row_position.isdecimal() and row_position == deconvolution_row["model_row"]
              and calibration_row["donor_group"] == deconvolution_row["donor_group"]
              and _donor_identity(calibration_row["donor_group"]) == donor
              and calibration_row["study"] == deconvolution_row["study"] == study,
              "Tumor condition metadata study/donor/row alignment differs")
        if (calibration_row["tissue_class"] != "tumor" or deconvolution_row["tissue_class"] != "tumor"
                or calibration_row["rna_measured"] != "True"
                or calibration_row["rna_reused_from_sample"] != ""
                or deconvolution_row["rna_reused_from_sample"] != ""):
            continue
        if donor in seen_donors or int(row_position) in used_source_rows:
            continue
        seen_donors.add(donor)
        used_source_rows.add(int(row_position))
        by_role_study[(role, study)].append(idx)

    assert_zero_normal_tissue_studies(
        [study_ids[idx] for rows in by_role_study.values() for idx in rows],
        ["tumor" for rows in by_role_study.values() for _ in rows],
    )
    eligible_studies = sorted(
        study for study in {study_name for _, study_name in by_role_study}
        if len(by_role_study[("FIT", study)]) >= 12 and len(by_role_study[("DEV", study)]) >= 8
    )
    _need(len(eligible_studies) >= 4, "Insufficient pure-tumor studies with FIT and DEV cell-cycle state contrast")

    ordered_indices: list[int] = []
    pair_units: list[str] = []
    pair_states: list[str] = []
    pair_roles: list[bool] = []
    pair_counts_by_study: dict[str, dict[str, int]] = {"FIT": {}, "DEV": {}}
    proof_rows: list[list[Any]] = []
    for role in ROLES:
        cap = 16 if role == "FIT" else 8
        for study in eligible_studies:
            candidates = sorted(
                by_role_study[(role, study)],
                key=lambda row_idx: (float(cellcycle_score[row_idx]), sample_ids[row_idx]),
            )
            pair_count = min(len(candidates) // 3, cap)
            _need(pair_count >= 2, f"Insufficient ordered state pairs in {role} {study}")
            controls = candidates[:pair_count]
            actives = candidates[-pair_count:]
            pair_counts_by_study[role][study] = pair_count
            for pair_idx, (ctrl_idx, act_idx) in enumerate(zip(controls, actives)):
                unit = f"{role}:{study}:pair_{pair_idx:03d}"
                ordered_indices.extend((ctrl_idx, act_idx))
                pair_units.extend((unit, unit))
                pair_states.extend(("control", "proliferative"))
                pair_roles.extend((role == "FIT", role == "FIT"))
                proof_rows.append([
                    role, study, unit,
                    sample_ids[ctrl_idx], donor_ids[ctrl_idx], int(first[sample_ids[ctrl_idx]]["row_index"]),
                    sample_ids[act_idx], donor_ids[act_idx], int(first[sample_ids[act_idx]]["row_index"]),
                ])

    total_rows = len(ordered_indices)
    total_pairs = total_rows // 2
    _need(len(set(ordered_indices)) == total_rows, "Tumor state pairing reused a native RNA row")
    device = data.rna.device
    rna = data.rna.index_select(0, torch.as_tensor(ordered_indices, dtype=torch.long, device=device))
    fit_mask = torch.as_tensor(pair_roles, dtype=torch.bool, device=device)
    paired_reference = torch.arange(total_rows, device=device) % 2 == 0
    paired_control_rows = torch.arange(0, total_rows, 2, device=device).repeat_interleave(2)
    metadata_events = (calibration, deconvolution)
    definition = {
        "schema": "shared_program_m1_condition_pairs_v2_tumor_only",
        "policy_revision": "Rev 2.2",
        "reference_method": TUMOR_PAIR_REFERENCE_METHOD,
        "state_axis_holoenzymes": list(CELLCYCLE_HOLOENZYMES),
        "seal_manifest_sha256": manifest_sha,
        "pair_counts": {role: sum(pair_counts_by_study[role].values()) for role in ROLES},
        "pair_counts_by_study": pair_counts_by_study,
        "paired_roster_sha256": sha256_bytes(canonical_json(proof_rows)),
        "metadata_witness_sha256": sha256_bytes(canonical_json(metadata_events)),
        "metadata_sources": list(metadata_events),
        "nat_cases_opened": 0,
        "native_rna_reused": False,
        "fit_anchor_rows": int(fit_mask.sum().item()),
        "dev_anchor_rows": 0,
        "anchor_route": "control",
        "paired_control_rows_sha256": sha256_bytes(
            canonical_json([index for index in range(0, total_rows, 2) for _ in range(2)])
        ),
        "paired_control_scope": "same-study, same-role quiescent cell-cycle baseline tumor RNA input only (0 NAT)",
        "state_comparison": ["control", "proliferative"],
    }
    definition["sha256"] = sha256_bytes(canonical_json(definition))
    source_ids = (
        *base_source_identities,
        *({"source_id": event["source_id"], "sha256": event["sha256"], "taxon_id": 9606}
          for event in metadata_events),
        {"source_id": "m1_matched_condition_population", "sha256": definition["sha256"], "taxon_id": 9606},
    )
    _need(len({item["source_id"] for item in source_ids}) == len(source_ids),
          "Condition source identities are duplicated")
    paired = ConditionInputs(
        data=data,
        rna=rna,
        fit_mask=fit_mask,
        dev_mask=~fit_mask,
        sample_ids=tuple(sample_ids[i] for i in ordered_indices),
        donor_ids=tuple(donor_ids[i] for i in ordered_indices),
        study_ids=tuple(study_ids[i] for i in ordered_indices),
        state_ids=tuple(pair_states),
        modes=("tissue",) * total_rows,
        anchor_groups=tuple(f"tissue:{study_ids[i]}" for i in ordered_indices),
        anchor_reference_mask=fit_mask,
        state_pair_reference=paired_reference,
        paired_control_rows=paired_control_rows,
        pair_unit_ids=tuple(pair_units),
        source_identities=source_ids,
        access_events=tuple(data.access_events),
        metadata_access_events=metadata_events,
        condition_pair_definition=definition,
    )
    _need(total_pairs >= 24, "Insufficient total pure-tumor ordered state pairs")
    return bind_condition_priors(paired, verified_bundle, guard=guard, fit_prior=prior_runtime)


def _expected_pairs(data, training):
    sample_ids = tuple(data.sample_ids)
    sample_count = len(sample_ids)
    _need(sample_count == len(set(sample_ids)) == len(data.donor_ids) == len(data.study_ids) == len(data.modes)
          and data.rna.shape == (sample_count, len(data.rna_keys)) and data.rna_input_unit == "fit_z",
          "Native RNA and its sealed sample and gene axes differ")
    masks = {role: _mask(getattr(data, f"{role.lower()}_mask"), sample_count) for role in ROLES}
    _need(np.all(masks["FIT"] ^ masks["DEV"]), "Native FIT and DEV assignments differ")
    row_index = {sample: index for index, sample in enumerate(sample_ids)}
    covered, _ = _rna_membership(data, training, sample_ids)
    pairs = []
    for role in ROLES:
        roster = training["reference_rows"][role]
        actual = {sample_ids[index] for index in np.flatnonzero(masks[role])}
        _need(actual == covered[role], f"{role} native RNA rows differ from the physical allowlist")
        native = {(row["sample_id"], row["donor_id"], row["accession"]) for row in roster if row["accession"] != "CPTAC_NAT"}
        counts = Counter()
        for row in sorted((row for row in roster if row["accession"] == "CPTAC_NAT"), key=lambda row: row["sample_id"]):
            match = NAT_SAMPLE.fullmatch(row["sample_id"])
            _need(match is not None, "The sealed NAT sample namespace differs")
            study, donor = match.groups()
            counterpart = f"{study}:{donor}"
            _need(row["donor_id"] == donor and (counterpart, donor, study) in native and counterpart in actual,
                  f"A sealed NAT case lacks its same-role native RNA counterpart in {role}")
            index = row_index[counterpart]
            _need((data.donor_ids[index], data.study_ids[index], data.modes[index]) == (donor, study, "tissue"),
                  f"The {role} native counterpart RNA row has different donor, study or mode")
            pairs.append(NatDonorMatch(role, study, donor, row["sample_id"], counterpart, "tumor"))
            counts[study] += 1
        _need(counts == PAIR_COUNTS[role], f"{role} same-donor condition pair counts differ from the source roster")
    _need(len({pair.donor_id for pair in pairs}) == len(pairs), "Condition donors repeat across matched pairs")
    return tuple(pairs), row_index


def _prove_native_states(pairs, calibration, deconvolution):
    states, rows = {}, []
    for pair in pairs:
        sample = pair.native_sample_id
        first, second = calibration[sample], deconvolution[sample]
        position = first["row_index"]
        _need(position.isascii() and position.isdecimal() and position == second["model_row"]
              and first["donor_group"] == second["donor_group"]
              and _donor_identity(first["donor_group"]) == pair.donor_id
              and first["study"] == second["study"] == pair.study_id,
              "Native condition sample, study, donor or source row evidence differs")
        _need(all(row["tissue_class"] == "tumor" and row["phenotype_evidence"].split(";", 1)[0].strip()
                  == "historical tumor cohort" and row["rna_reused_from_sample"] == "" for row in (first, second))
              and first["rna_measured"] == "True", "Native condition RNA lacks agreeing measured tumor evidence")
        states[sample] = first["tissue_class"]
        rows.append([pair.role, pair.study_id, pair.donor_id, pair.nat_sample_id, sample, int(position)])
    _need(len({row[-1] for row in rows}) == len(rows), "Native condition metadata reuses a source RNA row")
    return states, rows


def bind_condition_pairs(data, verified_bundle: dict, *, access: TrainingAccess, guard: Guard) -> ConditionInputs:
    """Legacy NAT-tumor RNA binder; blocked by TrainingAccess under NAT zero-touch policy."""
    import torch

    receipt, manifest, training = (verified_bundle[name] for name in ("receipt", "manifest", "training_access"))
    contract = access.input_contract()
    manifest_sha = sha256_bytes(canonical_json(manifest))
    _need(access.stage == "M1" and contract["receipt"] == receipt and receipt.get("status") == "sealed"
          and receipt.get("m0_pass") is True and receipt.get("m1_authorized") is True
          and receipt.get("holdout_eval_authorized") is False and manifest.get("purpose") == "production"
          and receipt.get("seal_manifest_sha256") == manifest_sha
          and all(contract[key] == training[key] for key in ("workspace_root", "workspace_layout", "reference_rows", "allowed_entities")),
          "Condition pairs require the original production seal and an authorized reader")
    pairs, native_rows = _expected_pairs(data, training)
    expected = {pair.native_sample_id for pair in pairs}
    sources = native_tissue_sources(training["workspace_root"])
    first, calibration = _selected_metadata(sources[0], training, guard, expected,
                                           COMMON_FIELDS | {"row_index", "rna_measured"})
    second, deconvolution = _selected_metadata(sources[1], training, guard, expected,
                                             COMMON_FIELDS | {"model_row"})
    states, proof = _prove_native_states(pairs, first, second)
    nat = load_nat_rna(access, tuple(data.rna_keys), guard=guard, native_states=states)
    count = len(pairs)
    nat_rows = {sample: index for index, sample in enumerate(nat.sample_ids)}
    ordered_nat = tuple(nat_rows[pair.nat_sample_id] for pair in pairs)
    ordered_native = tuple(native_rows[pair.native_sample_id] for pair in pairs)
    fit_pairs = tuple(pair.role == "FIT" for pair in pairs)
    device = data.rna.device
    native_matrix = data.rna.index_select(0, torch.as_tensor(ordered_native, dtype=torch.long, device=device))
    nat_matrix = torch.as_tensor(nat.rna[list(ordered_nat)], dtype=data.rna.dtype, device=device)
    rna = torch.stack((nat_matrix, native_matrix), dim=1).flatten(0, 1)
    fit_mask = torch.as_tensor(fit_pairs, dtype=torch.bool, device=device).repeat_interleave(2)
    paired_reference = torch.arange(2 * count, device=device) % 2 == 0
    paired_control_rows = torch.arange(0, 2 * count, 2, device=device).repeat_interleave(2)
    metadata_events = (calibration, deconvolution)
    definition = {"schema": "shared_program_m1_condition_pairs_v1", "reference_method": PAIR_REFERENCE_METHOD,
                  "seal_manifest_sha256": manifest_sha, "pair_counts": {role: sum(PAIR_COUNTS[role].values()) for role in ROLES},
                  "pair_counts_by_study": PAIR_COUNTS, "paired_roster_sha256": sha256_bytes(canonical_json(proof)),
                  "metadata_witness_sha256": sha256_bytes(canonical_json(metadata_events)),
                  "metadata_sources": list(metadata_events), "nat_fit_z_receipt_sha256": sha256_bytes(canonical_json(nat.receipt)),
                  "native_rna_reused": False, "fit_anchor_rows": sum(fit_pairs), "dev_anchor_rows": 0,
                  "anchor_route": "control", "paired_control_rows_sha256": sha256_bytes(canonical_json(
                      [index for index in range(0, 2 * count, 2) for _ in range(2)])),
                  "paired_control_scope": "the same-donor, same-study, same-role NAT RNA input only",
                  "state_comparison": ["NAT", "tumor"]}
    definition["sha256"] = sha256_bytes(canonical_json(definition))
    source_ids = (*data.source_identities, *nat.source_identities,
                  *({"source_id": event["source_id"], "sha256": event["sha256"], "taxon_id": 9606}
                    for event in metadata_events),
                  {"source_id": "m1_matched_condition_population", "sha256": definition["sha256"], "taxon_id": 9606})
    _need(len({item["source_id"] for item in source_ids}) == len(source_ids), "Condition source identities are duplicated")
    return ConditionInputs(
        data=data, rna=rna, fit_mask=fit_mask, dev_mask=~fit_mask,
        sample_ids=tuple(sample for pair in pairs for sample in (pair.nat_sample_id, pair.native_sample_id)),
        donor_ids=tuple(pair.donor_id for pair in pairs for _ in range(2)),
        study_ids=tuple(pair.study_id for pair in pairs for _ in range(2)),
        state_ids=("NAT", "tumor") * count, modes=("tissue",) * (2 * count),
        anchor_groups=tuple(pair.study_id for pair in pairs for _ in range(2)),
        anchor_reference_mask=fit_mask & paired_reference, state_pair_reference=paired_reference,
        paired_control_rows=paired_control_rows,
        source_identities=source_ids, access_events=(*data.access_events, *nat.access_events),
        metadata_access_events=metadata_events, condition_pair_definition=definition,
    )
