"""Binds pinned tri-modal tumor data for aligned training, protein-plus-phosphoproteome cohorts
lacking RNA, and held-out RNA-to-state transfer evaluation. It validates SHA-256 checksums,
enforces exclusion of normal-tissue studies, indexes matched study-center modalities, and
returns structured cohort containers. This enables cross-modal signaling inference while
preserving strict separation between tumor training cohorts and excluded tissues.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
from typing import Any

import numpy as np

from .inputs import _open_bound, _ordered_indices
from .nat204_lock import PTM_ONLY_NORMAL_TISSUE_STUDIES, assert_zero_normal_tissue_studies
from .sealing import Guard, _need, canonical_json, lexical_path, sha256_bytes
from .study_anchors import _mask


PARENT_ABUNDANCE_REL = Path("experiments/bulk/stage2d_statistical_calibration_20261120/inputs/PARENT_ABUNDANCE")
CPTAC_TUMOR_INDEX_REL = Path("experiments/atlas/v2_m1_input_bindings_20261123/CPTAC_FIT_DEV_INDEX.tsv")
_PTM_BRIDGE_PINNED_SPECS = (
    (
        "ptm_bridge_parent_abundance_fit",
        "PARENT_ABUNDANCE_FIT.npy",
        "bd382491935a27809315da45127ba65022addeb261ba5809b45f0feadd868e2e",
    ),
    (
        "ptm_bridge_parent_abundance_dev",
        "PARENT_ABUNDANCE_DEV.npy",
        "55595ad04f2e04f40eb30af901057b6bd965b57377e4e219186230f4c1fab542",
    ),
    (
        "ptm_bridge_parents_table",
        "PARENTS.tsv",
        "4f11f3aecb6d3266271f7405455195fcb21a4f8d291044ae219fdce430e1f59f",
    ),
    (
        "ptm_bridge_rows_table",
        "ROWS.tsv",
        "a48afc7c1d92fff68bc6f0a4c18f87908dd2bb9cade1816b1c49f5f7f4bbcbe1",
    ),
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


def ptm_bridge_pinned_sources(workspace_root: Path | str | None = None) -> tuple[dict[str, str], ...]:
    """Resolve SHA-pinned parent abundance sources dynamically against workspace_root."""
    parent_dir = _resolve_workspace_root(workspace_root) / PARENT_ABUNDANCE_REL
    return tuple(
        {"source_id": source_id, "path": str(parent_dir / filename), "sha256": digest}
        for source_id, filename, digest in _PTM_BRIDGE_PINNED_SPECS
    )


def cptac_tumor_index_path(workspace_root: Path | str | None = None) -> Path:
    """Resolve the CPTAC FIT/DEV index TSV dynamically against workspace_root."""
    return _resolve_workspace_root(workspace_root) / CPTAC_TUMOR_INDEX_REL


SERVER_ROOT = _resolve_workspace_root()
PARENT_ABUNDANCE_DIR = SERVER_ROOT / PARENT_ABUNDANCE_REL
PTM_BRIDGE_PINNED_SOURCES = ptm_bridge_pinned_sources(SERVER_ROOT)
CPTAC_TUMOR_INDEX_PATH = cptac_tumor_index_path(SERVER_ROOT)


def ptm_bridge_source_paths(workspace_root: Path | str | None = None) -> tuple[Path, ...]:
    sources = ptm_bridge_pinned_sources(workspace_root)
    return (*(Path(item["path"]) for item in sources), cptac_tumor_index_path(workspace_root))


@dataclass(frozen=True)
class ModalSplit:
    protein: Any
    ptm: Any
    eligible_mask: Any


@dataclass(frozen=True)
class NoRnaCohort:
    protein: Any
    ptm: Any
    eligible_mask: Any
    sample_ids: tuple[str, ...]
    donor_ids: tuple[str, ...]
    study_ids: tuple[str, ...]
    state_ids: tuple[str, ...]
    modes: tuple[str, ...]


@dataclass(frozen=True)
class PTMBridgeBundle:
    alignment_fit_rows: np.ndarray
    alignment_dev_rows: np.ndarray
    transfer_dev_rows: np.ndarray
    trimodal_fit: ModalSplit
    trimodal_dev: ModalSplit
    no_rna_train: NoRnaCohort
    teacher_rna_indices: np.ndarray
    teacher_protein_indices: np.ndarray
    identity: dict


@dataclass(frozen=True)
class PTMBridgeReferenceInputs:
    data: Any
    state_ids: tuple[str, ...]
    ptm_bridge: PTMBridgeBundle
    source_identities: tuple[dict, ...]

    def __getattr__(self, name):
        return getattr(self.data, name)


def _seed_key(value: str) -> bytes:
    return hashlib.sha256(f"1|{value}".encode("utf-8")).digest()


def _study_center_modalities(
    protein_raw: np.ndarray,
    ptm_raw: np.ndarray,
    eligible_mask: np.ndarray,
    studies: np.ndarray,
    fit_studies_protein: np.ndarray,
    fit_studies_ptm: np.ndarray,
    fit_studies_elig: np.ndarray,
    fit_studies_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Center measured protein and PTM per study using FIT-only study means; fill unmeasured with 0."""
    prot_means: dict[str, np.ndarray] = {}
    ptm_means: dict[str, np.ndarray] = {}
    for study in np.unique(fit_studies_labels):
        sel = fit_studies_labels == study
        p_block = fit_studies_protein[sel]
        p_fin = np.isfinite(p_block)
        p_count = p_fin.sum(axis=0)
        p_sum = np.where(p_fin, p_block, 0.0).sum(axis=0, dtype=np.float64)
        prot_means[str(study)] = (p_sum / np.maximum(p_count, 1)).astype(np.float32)

        m_block = fit_studies_ptm[sel]
        m_fin = fit_studies_elig[sel] & np.isfinite(m_block)
        m_count = m_fin.sum(axis=0)
        m_sum = np.where(m_fin, m_block, 0.0).sum(axis=0, dtype=np.float64)
        ptm_means[str(study)] = (m_sum / np.maximum(m_count, 1)).astype(np.float32)

    global_p_fin = np.isfinite(fit_studies_protein)
    global_prot = (
        np.where(global_p_fin, fit_studies_protein, 0.0).sum(axis=0, dtype=np.float64)
        / np.maximum(global_p_fin.sum(axis=0), 1)
    ).astype(np.float32)
    global_m_fin = fit_studies_elig & np.isfinite(fit_studies_ptm)
    global_ptm = (
        np.where(global_m_fin, fit_studies_ptm, 0.0).sum(axis=0, dtype=np.float64)
        / np.maximum(global_m_fin.sum(axis=0), 1)
    ).astype(np.float32)

    out_prot = np.zeros_like(protein_raw, dtype=np.float32)
    out_ptm = np.zeros_like(ptm_raw, dtype=np.float32)
    for idx in range(len(protein_raw)):
        study = str(studies[idx])
        p_mean = prot_means.get(study, global_prot)
        m_mean = ptm_means.get(study, global_ptm)
        p_obs = np.isfinite(protein_raw[idx])
        out_prot[idx, p_obs] = protein_raw[idx, p_obs] - p_mean[p_obs]
        m_obs = eligible_mask[idx]
        out_ptm[idx, m_obs] = ptm_raw[idx, m_obs] - m_mean[m_obs]
    return out_prot, out_ptm


def bind_ptm_bridge_inputs(data, verified_bundle: dict, *, guard: Guard) -> PTMBridgeReferenceInputs:
    """Attach authenticated CPTAC tri-modal alignment, held-out no-RNA training, and pure-RNA transfer."""
    import torch

    receipt, manifest, training = (verified_bundle[name] for name in ("receipt", "manifest", "training_access"))
    manifest_sha = sha256_bytes(canonical_json(manifest))
    _need(receipt.get("status") == "sealed" and receipt.get("m0_pass") is True
          and receipt.get("m1_authorized") is True and receipt.get("holdout_eval_authorized") is False
          and manifest.get("purpose") == "production" and receipt.get("seal_manifest_sha256") == manifest_sha,
          "PTM bridge binding requires the verified production seal")
    root = lexical_path(training["workspace_root"])
    layout = training["workspace_layout"]

    blobs = {}
    pinned_identities = []
    for ref in ptm_bridge_pinned_sources(root):
        with _open_bound(ref, root, guard, layout=layout) as (stream, identity):
            blobs[ref["source_id"]] = stream.read()
            pinned_identities.append({"source_id": ref["source_id"], "sha256": identity["sha256"], "taxon_id": 9606})

    index_ref = {"path": str(cptac_tumor_index_path(root))}
    with _open_bound(index_ref, root, guard, layout=layout, require_sha256=False) as (stream, index_identity):
        index_raw = stream.read()
    pinned_identities.append({
        "source_id": "ptm_bridge_cptac_tumor_index",
        "sha256": index_identity["sha256"],
        "taxon_id": 9606,
    })

    fit_prot = np.load(io.BytesIO(blobs["ptm_bridge_parent_abundance_fit"]), allow_pickle=False)
    dev_prot = np.load(io.BytesIO(blobs["ptm_bridge_parent_abundance_dev"]), allow_pickle=False)
    canonical_parents = np.unique(np.asarray(data.parent_keys).astype(str))
    _need(fit_prot.shape == (1890, len(canonical_parents)) and dev_prot.shape == (475, len(canonical_parents))
          and fit_prot.dtype == np.float32 and dev_prot.dtype == np.float32,
          "Parent abundance FIT/DEV matrices differ from the canonical 9989-parent axis")

    parents_reader = csv.DictReader(
        io.StringIO(blobs["ptm_bridge_parents_table"].decode("utf-8-sig")), delimiter="\t"
    )
    parent_rows = list(parents_reader)
    _need(len(parent_rows) == len(canonical_parents)
          and np.array_equal(np.asarray([row["accession"].strip() for row in parent_rows]), canonical_parents),
          "PARENTS.tsv accessions differ from the canonical static parent axis")
    parent_genes = [row["protein_entity"].strip().upper() for row in parent_rows]

    rows_reader = csv.DictReader(
        io.StringIO(blobs["ptm_bridge_rows_table"].decode("utf-8-sig")), delimiter="\t"
    )
    row_map: dict[tuple[str, str], int] = {}
    for row in rows_reader:
        split = row["split"].strip().upper()
        sample = row["sample_id"].strip()
        matrix_row = int(row["matrix_row"])
        key = (split, sample)
        if key in row_map:
            _need(row_map[key] == matrix_row, f"Conflicting duplicate row in PARENT_ABUNDANCE ROWS.tsv: {key}")
            continue
        row_map[key] = matrix_row

    sample_ids = tuple(data.sample_ids)
    donor_ids = np.asarray(data.donor_ids).astype(str)
    study_ids = np.asarray(data.study_ids).astype(str)
    modes = np.asarray(data.modes).astype(str)
    count = len(sample_ids)
    fit_mask = _mask(data.fit_mask, count)
    dev_mask = _mask(data.dev_mask, count)
    _need(np.all(fit_mask ^ dev_mask), "PTM bridge requires disjoint FIT and DEV masks")

    protein_aligned = np.full((count, len(canonical_parents)), np.nan, dtype=np.float32)
    for idx, sample in enumerate(sample_ids):
        role = "FIT" if fit_mask[idx] else "DEV"
        key = (role, sample)
        _need(key in row_map, f"Sample missing from PARENT_ABUNDANCE ROWS.tsv: {key}")
        src = fit_prot if role == "FIT" else dev_prot
        protein_aligned[idx] = src[row_map[key]]

    cancer_by_sample: dict[str, str] = {}
    type_by_sample: dict[str, str] = {}
    index_reader = csv.DictReader(io.StringIO(index_raw.decode("utf-8-sig")), delimiter="\t")
    _need(
        index_reader.fieldnames is not None
        and {"sample_uid", "cancer", "sample_type"} <= set(index_reader.fieldnames),
        "CPTAC_FIT_DEV_INDEX.tsv lacks required sample_uid/cancer/sample_type columns",
    )
    for row in index_reader:
        _need(None not in row and None not in row.values(), "CPTAC_FIT_DEV_INDEX.tsv contains a malformed row")
        uid = row["sample_uid"].strip()
        sample = uid.removeprefix("paired:")
        cancer = row["cancer"].strip()
        sample_type = row["sample_type"].strip()
        if sample in cancer_by_sample:
            _need(
                cancer_by_sample[sample] == cancer and type_by_sample[sample] == sample_type,
                f"Conflicting duplicate sample_uid row in CPTAC_FIT_DEV_INDEX.tsv: {uid}",
            )
            continue
        cancer_by_sample[sample] = cancer
        type_by_sample[sample] = sample_type
    _need(set(sample_ids) <= set(cancer_by_sample), "CPTAC_FIT_DEV_INDEX.tsv does not cover all FIT/DEV samples")
    state_ids = tuple(cancer_by_sample[s] for s in sample_ids)
    sample_types = tuple(type_by_sample[s] for s in sample_ids)
    assert_zero_normal_tissue_studies(study_ids.tolist(), sample_types)

    _need(data.ptm is not None and data.ptm_keys is not None, "PTM bridge requires isolated measured PTM matrices")
    ptm_cols = _ordered_indices(np.asarray(data.site_keys), np.asarray(data.ptm_keys), "bridge PTM site axis", exact=False)
    ptm_sub = data.ptm.detach().cpu().numpy().astype(np.float32, copy=False)
    ptm_full = np.full((count, len(data.site_keys)), np.nan, dtype=np.float32)
    ptm_full[:, ptm_cols] = ptm_sub

    parent_ids = data.site_features.parent_ids.detach().cpu().numpy()
    eligible_mask = np.zeros_like(ptm_full, dtype=bool)
    trimodal_row = np.zeros(count, dtype=bool)
    for row_idx in range(count):
        if int(np.isfinite(protein_aligned[row_idx]).sum()) < 64:
            continue
        obs = np.isfinite(ptm_full[row_idx])
        obs_parents = np.unique(parent_ids[obs])
        if len(obs_parents) < 4:
            continue
        if len(obs_parents) % 2 == 1:
            obs = obs & (parent_ids != obs_parents[-1])
            obs_parents = np.unique(parent_ids[obs])
        _need(len(obs_parents) > 0 and len(obs_parents) % 2 == 0, "Odd eligible parent count survived parity trim")
        eligible_mask[row_idx] = obs
        trimodal_row[row_idx] = True

    # Identify FIT anchor-supported studies so all DEV evaluations have valid study anchors.
    anchor_refs = _mask(data.anchor_reference_mask, count)
    anchor_groups = np.asarray(data.anchor_groups).astype(str)
    supported_groups = set(anchor_groups[fit_mask & anchor_refs])

    states_arr = np.asarray(state_ids, dtype=object)
    all_states = sorted(set(state_ids), key=_seed_key)

    # 1. Select 2 held-out transfer cancer states with >=12 unique anchored DEV donors.
    transfer_candidates = []
    for state in all_states:
        dev_rows_state = np.flatnonzero(dev_mask & (modes == "tissue") & (states_arr == state)
                                        & np.isin(anchor_groups, list(supported_groups)))
        unique_donors = len(set(donor_ids[dev_rows_state]))
        if unique_donors >= 12:
            transfer_candidates.append((state, dev_rows_state))
    _need(len(transfer_candidates) >= 2, "Insufficient cancer states for held-out pure-RNA transfer")
    transfer_states = {transfer_candidates[0][0], transfer_candidates[1][0]}
    transfer_dev_rows = np.sort(np.concatenate([transfer_candidates[0][1], transfer_candidates[1][1]])).astype(np.int64)

    # 2. Select 3 no-RNA adaptation cancer states from remaining states (FIT tri-modal, unique donors, >1 per study).
    remaining_states = [s for s in all_states if s not in transfer_states]
    no_rna_states: list[str] = []
    no_rna_rows_list: list[int] = []
    seen_nr_donors: set[str] = set()
    used_other_donors = set(donor_ids[transfer_dev_rows])
    for state in remaining_states:
        cand = np.flatnonzero(fit_mask & trimodal_row & (modes == "tissue") & (states_arr == state))
        by_study: dict[str, list[int]] = defaultdict(list)
        local_donors: set[str] = set()
        for row_idx in cand:
            donor = donor_ids[row_idx]
            if donor in used_other_donors or donor in seen_nr_donors or donor in local_donors:
                continue
            local_donors.add(donor)
            by_study[study_ids[row_idx]].append(int(row_idx))
        valid_rows = [row_idx for rows in by_study.values() if len(rows) >= 4 for row_idx in rows]
        if len(valid_rows) >= 20:
            no_rna_states.append(state)
            no_rna_rows_list.extend(valid_rows)
            seen_nr_donors.update(donor_ids[valid_rows])
        if len(no_rna_states) == 3 and len(no_rna_rows_list) >= 80:
            break
    _need(len(no_rna_states) >= 2 and len(no_rna_rows_list) >= 32,
          "Insufficient disjoint cancer states for no-RNA Prot+PTM adaptation")
    no_rna_rows = np.asarray(sorted(no_rna_rows_list), dtype=np.int64)
    no_rna_state_set = set(no_rna_states)

    # 3. Remaining cancer states form tri-modal FIT and DEV alignment cohorts.
    align_states = set(remaining_states) - no_rna_state_set
    blocked_donors = set(donor_ids[transfer_dev_rows]) | set(donor_ids[no_rna_rows])
    alignment_fit_rows = np.asarray([
        int(row_idx)
        for row_idx in np.flatnonzero(fit_mask & trimodal_row & (modes == "tissue") & np.isin(states_arr, list(align_states)))
        if donor_ids[row_idx] not in blocked_donors
    ], dtype=np.int64)
    blocked_donors |= set(donor_ids[alignment_fit_rows])
    alignment_dev_rows = np.asarray([
        int(row_idx)
        for row_idx in np.flatnonzero(
            dev_mask & trimodal_row & (modes == "tissue")
            & np.isin(states_arr, list(align_states))
            & np.isin(anchor_groups, list(supported_groups))
        )
        if donor_ids[row_idx] not in blocked_donors
    ], dtype=np.int64)
    _need(len(alignment_fit_rows) >= 128 and len(alignment_dev_rows) >= 32,
          "Insufficient tri-modal FIT/DEV alignment populations")

    # FIT-only study centering of protein and PTM modalities.
    align_fit_prot, align_fit_ptm = _study_center_modalities(
        protein_aligned[alignment_fit_rows], ptm_full[alignment_fit_rows], eligible_mask[alignment_fit_rows],
        study_ids[alignment_fit_rows],
        protein_aligned[alignment_fit_rows], ptm_full[alignment_fit_rows], eligible_mask[alignment_fit_rows],
        study_ids[alignment_fit_rows],
    )
    align_dev_prot, align_dev_ptm = _study_center_modalities(
        protein_aligned[alignment_dev_rows], ptm_full[alignment_dev_rows], eligible_mask[alignment_dev_rows],
        study_ids[alignment_dev_rows],
        protein_aligned[alignment_fit_rows], ptm_full[alignment_fit_rows], eligible_mask[alignment_fit_rows],
        study_ids[alignment_fit_rows],
    )
    nr_prot, nr_ptm = _study_center_modalities(
        protein_aligned[no_rna_rows], ptm_full[no_rna_rows], eligible_mask[no_rna_rows],
        study_ids[no_rna_rows],
        protein_aligned[no_rna_rows], ptm_full[no_rna_rows], eligible_mask[no_rna_rows],
        study_ids[no_rna_rows],
    )

    # Authenticated 1-to-1 human gene/parent crosswalk with nonzero dispersion in FIT and no-RNA cohorts.
    rna_lookup = {str(gene).strip().upper(): idx for idx, gene in enumerate(data.rna_keys)}
    rna_numpy = data.rna.detach().cpu().numpy()
    fit_rna_raw = rna_numpy[alignment_fit_rows].astype(np.float64, copy=True)
    fit_studies_sub = study_ids[alignment_fit_rows]
    fit_rna_sub = np.zeros_like(fit_rna_raw, dtype=np.float32)
    for study_name in np.unique(fit_studies_sub):
        study_sel = fit_studies_sub == study_name
        study_block = fit_rna_raw[study_sel]
        finite_mask = np.isfinite(study_block)
        study_mean = np.where(finite_mask, study_block, 0.0).sum(axis=0) / np.maximum(finite_mask.sum(axis=0), 1)
        fit_rna_sub[study_sel] = np.where(finite_mask, study_block - study_mean, 0.0).astype(np.float32)
    candidates = []
    used_rna: set[int] = set()
    for prot_idx, gene in enumerate(parent_genes):
        rna_idx = rna_lookup.get(gene)
        if rna_idx is None or rna_idx in used_rna:
            continue
        rna_std = float(np.std(fit_rna_sub[:, rna_idx]))
        prot_std = float(np.std(align_fit_prot[:, prot_idx]))
        no_rna_std = float(np.std(nr_prot[:, prot_idx]))
        if rna_std > 1e-3 and prot_std > 1e-3 and no_rna_std > 1e-3:
            used_rna.add(rna_idx)
            rna_z = (fit_rna_sub[:, rna_idx] - float(np.mean(fit_rna_sub[:, rna_idx]))) / rna_std
            prot_z = (align_fit_prot[:, prot_idx] - float(np.mean(align_fit_prot[:, prot_idx]))) / prot_std
            corr = float(np.mean(rna_z * prot_z))
            candidates.append((corr, rna_idx, prot_idx))
    candidates.sort(key=lambda item: (-item[0], item[2]))
    chosen_pairs = sorted(candidates[:64], key=lambda item: item[2])
    teacher_rna = [item[1] for item in chosen_pairs]
    teacher_prot = [item[2] for item in chosen_pairs]
    _need(len(teacher_rna) >= 64, "Insufficient common variable human gene/parent bridge teacher columns")

    device = data.rna.device
    dtype = data.rna.dtype

    def _to_float_tensor(arr: np.ndarray):
        return torch.as_tensor(arr, device=device, dtype=dtype)

    def _to_bool_tensor(arr: np.ndarray):
        return torch.as_tensor(arr, device=device, dtype=torch.bool)

    trimodal_fit = ModalSplit(
        _to_float_tensor(align_fit_prot),
        _to_float_tensor(align_fit_ptm),
        _to_bool_tensor(eligible_mask[alignment_fit_rows]),
    )
    trimodal_dev = ModalSplit(
        _to_float_tensor(align_dev_prot),
        _to_float_tensor(align_dev_ptm),
        _to_bool_tensor(eligible_mask[alignment_dev_rows]),
    )
    no_rna_cohort = NoRnaCohort(
        protein=_to_float_tensor(nr_prot),
        ptm=_to_float_tensor(nr_ptm),
        eligible_mask=_to_bool_tensor(eligible_mask[no_rna_rows]),
        sample_ids=tuple(f"no_rna:{sample_ids[row_idx]}" for row_idx in no_rna_rows),
        donor_ids=tuple(donor_ids[no_rna_rows].tolist()),
        study_ids=tuple(study_ids[no_rna_rows].tolist()),
        state_ids=tuple(states_arr[no_rna_rows].astype(str).tolist()),
        modes=("tissue",) * len(no_rna_rows),
    )
    bridge_identity = {
        "schema": "shared_program_m1_ptm_bridge_v2_tumor_only",
        "policy_revision": "Rev 2.2",
        "seal_manifest_sha256": manifest_sha,
        "nat_cases_opened": 0,
        "ptm_only_excluded_normal_studies": sorted(PTM_ONLY_NORMAL_TISSUE_STUDIES),
        "alignment_fit_count": int(len(alignment_fit_rows)),
        "alignment_dev_count": int(len(alignment_dev_rows)),
        "no_rna_train_count": int(len(no_rna_rows)),
        "transfer_dev_candidate_count": int(len(transfer_dev_rows)),
        "transfer_heldout_states": sorted(transfer_states),
        "no_rna_states": sorted(no_rna_state_set),
        "alignment_states": sorted(align_states),
        "teacher_crosswalk_count": len(teacher_rna),
        "modality_centering": "fit_only_study_mean",
    }
    bridge_identity["sha256"] = sha256_bytes(canonical_json(bridge_identity))
    bundle = PTMBridgeBundle(
        alignment_fit_rows=alignment_fit_rows,
        alignment_dev_rows=alignment_dev_rows,
        transfer_dev_rows=transfer_dev_rows,
        trimodal_fit=trimodal_fit,
        trimodal_dev=trimodal_dev,
        no_rna_train=no_rna_cohort,
        teacher_rna_indices=np.asarray(teacher_rna, dtype=np.int64),
        teacher_protein_indices=np.asarray(teacher_prot, dtype=np.int64),
        identity=bridge_identity,
    )
    source_ids = (
        *data.source_identities,
        *pinned_identities,
        {"source_id": "m1_ptm_bridge_population", "sha256": bridge_identity["sha256"], "taxon_id": 9606},
    )
    _need(len({item["source_id"] for item in source_ids}) == len(source_ids), "PTM bridge source_ids are duplicated")
    return PTMBridgeReferenceInputs(data=data, state_ids=state_ids, ptm_bridge=bundle, source_identities=source_ids)
