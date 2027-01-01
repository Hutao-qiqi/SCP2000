"""Load verified normal-adjacent-tissue transcriptomes projected into frozen bulk coordinates.

Verifies training-access authorization, resolves the archived calibration bundle,
parses linear transcript-per-million gene-count tables, applies frozen quantile
and coordinate transforms, and aligns matched donor and study metadata for
authorized training and development splits. Ensures tumor-versus-normal tissue
contrasts enter downstream models on a consistent, leakage-free expression scale.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
from types import ModuleType, SimpleNamespace
import zipfile

import numpy as np

from .access import TrainingAccess
from .inputs import _array_sha, _named_vector, _open_bound, _ordered_indices
from .sealing import (NAT_SPLITS, NAT_STUDY_TISSUES, Guard, _need,
                      canonical_json, lexical_path, sha256_bytes)


EXPERT_RUNS_REL = Path("experiments/expert_runs")
PORTABLE_MANIFEST_SUBPATH = Path(
    "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/BUNDLE.json"
)


def _default_workspace_root() -> Path:
    env_root = (
        os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
        or os.environ.get("SCP_ROOT", "").strip()
    )
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


def portable_manifest_path(workspace_root: Path | str | None = None) -> Path:
    """Resolve the frozen V11 bundle manifest dynamically against workspace_root."""
    root = lexical_path(workspace_root) if workspace_root is not None else _default_workspace_root()
    default_candidate = root / EXPERT_RUNS_REL / PORTABLE_MANIFEST_SUBPATH
    for env_var in ("SCP2000_EXPERT_RUNS_ROOT", "SCP2000_INTERMEDIATES_ROOT"):
        env_val = os.environ.get(env_var, "").strip()
        if not env_val:
            continue
        env_root = Path(env_val).expanduser()
        candidate = (
            (env_root / PORTABLE_MANIFEST_SUBPATH)
            if env_root.is_absolute()
            else (root / env_root / PORTABLE_MANIFEST_SUBPATH)
        )
        if candidate.exists():
            return candidate
        if env_var == "SCP2000_EXPERT_RUNS_ROOT" and not default_candidate.exists():
            return candidate
    return default_candidate


PORTABLE_MANIFEST = portable_manifest_path()
PORTABLE_SHA256 = "f68eecadd808ac84ad5c9c70e2e34bcdf04735a606b47eee40708fa39f556595"
FROZEN_SOURCE_SHA256 = "1f3f36418ae8ec6a9e30355d3baf17e153463f11111269b7938ee6bc471bba1b"
FROZEN_SOURCE_COMMIT = "d142eacc"
RNA_ASSETS = {
    "calibration": ("rna_adapter/RNA_QUANTILES.npz",
                    "c85d5d7870d95d663c52be909bb8ff0ed38b189f5aad3d8c642b05353895a169"),
    "coordinate": ("rna_adapter/RNA_COORDINATES.npz",
                   "df3070ebf958eafebc9ec82fc4c1752ee33750efb08530457f373db017422817"),
}
GDC_SUFFIX = ".rna_seq.augmented_star_gene_counts.tsv"
GDC_HEADER = {"gene_id", "gene_name", "tpm_unstranded"}
GDC_SUMMARY_ROWS = {"N_unmapped", "N_multimapping", "N_noFeature", "N_ambiguous"}
GENE_ID = re.compile(r"ENSG[0-9]+(?:\.[0-9]+)?(?:_PAR_Y)?\Z")
NAT_SAMPLE = re.compile(r"CPTAC_NAT:(PDC[0-9]{6}):((?:C3L|C3N)-[0-9]+)\Z")
ROLES = ("FIT", "DEV")
MINIMUM_OBSERVED_GENES = 128


@dataclass(frozen=True)
class NatDonorMatch:
    role: str
    study_id: str
    donor_id: str
    nat_sample_id: str
    native_sample_id: str
    native_state: str | None


@dataclass(frozen=True)
class NatRNAInputs:
    rna: np.ndarray
    rna_observed: np.ndarray
    rna_keys: tuple[str, ...]
    fit_mask: np.ndarray
    dev_mask: np.ndarray
    sample_ids: tuple[str, ...]
    donor_ids: tuple[str, ...]
    study_ids: tuple[str, ...]
    state_ids: tuple[str, ...]
    modes: tuple[str, ...]
    anchor_groups: tuple[str, ...]
    anchor_reference_mask: np.ndarray
    state_pair_reference: np.ndarray
    donor_matches: tuple[NatDonorMatch, ...]
    source_identities: tuple[dict, ...]
    access_events: tuple[dict, ...]
    receipt: dict
    rna_input_unit: str = "fit_z"


def _frozen_quantile_class():
    path = Path(__file__).with_name("references") / "frozen_rna_calibration.py"
    body = path.read_bytes()
    _need(sha256_bytes(body) == FROZEN_SOURCE_SHA256, "Original frozen RNA calibration source bytes differ")
    module = ModuleType("shared_program.references.frozen_rna_calibration_runtime")
    module.__file__ = str(path)
    exec(compile(body, str(path), "exec"), module.__dict__)
    return module.FrozenRNAQuantile, module.SCHEMA


def _read_frozen_assets(root: Path, guard: Guard, layout: dict, genes: np.ndarray):
    frozen_class, schema = _frozen_quantile_class()
    manifest_path = portable_manifest_path(root)
    manifest_ref = {"path": str(manifest_path), "sha256": PORTABLE_SHA256}
    with _open_bound(manifest_ref, root, guard, layout=layout) as (stream, _):
        manifest = json.load(stream)
    spec = manifest["rna_adapter"]
    _need(spec["schema"] == "s1_frozen_RNA_T2_adapter_v1", "Portable RNA coordinate version differs")

    arrays = {}
    for key, (relative, sha) in RNA_ASSETS.items():
        _need(spec[key] == {"path": relative, "sha256": sha} and manifest["package_members"].get(relative) == sha,
              "Frozen RNA asset identity differs from its published member manifest")
        ref = {"path": str(manifest_path.parent / relative), "sha256": sha}
        with _open_bound(ref, root, guard, layout=layout) as (stream, _), np.load(stream, allow_pickle=False) as archive:
            arrays[key] = {field: archive[field] for field in archive.files}

    raw, coordinate = arrays["calibration"], arrays["coordinate"]
    _need(raw["schema"].ndim == 0 and raw["schema"].item() == schema,
          "Frozen quantile artifact schema differs")
    group_names = _named_vector(raw["group_names"], len(raw["group_names"]), "RNA scale groups", unique=True)
    study = _named_vector(raw["study_names"], len(raw["study_names"]), "frozen RNA studies", unique=True)
    groups = _named_vector(raw["study_scale_groups"], len(study), "frozen study scale groups")
    _need(raw["default_scale_group"].ndim == 0, "Frozen default RNA scale group differs")
    source_quantiles = {name: raw[f"group_{index:04d}_source_quantile"] for index, name in enumerate(group_names)}
    calibrator = frozen_class(genes=raw["genes"], probability=raw["probability"],
        reference_quantile=raw["reference_quantile"], source_quantiles=source_quantiles,
        study_scale_groups=dict(zip(study.tolist(), groups.tolist())),
        default_scale_group=raw["default_scale_group"].item(),
        receipt={"sha256": RNA_ASSETS["calibration"][1]}, guard=SimpleNamespace(assert_no_val_access=guard))

    # These moments and precision follow the original RNAInputCoordinates.
    frozen_genes = _named_vector(coordinate["genes"], len(genes), "frozen FIT-z genes", unique=True)
    _need(np.array_equal(np.char.upper(genes), frozen_genes),
          "Baseline FIT-z RNA and portable FIT-z gene order differ")
    mean = np.asarray(coordinate["mean"], dtype=np.float32)
    scale = np.asarray(coordinate["scale"], dtype=np.float32)
    _need(mean.shape == scale.shape == frozen_genes.shape
          and np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all(),
          "Frozen FIT-z RNA moments are invalid")
    fit_order = _ordered_indices(calibrator.genes, frozen_genes, "calibrated RNA genes", exact=False)
    ids = ({"source_id": "nat_frozen_rna_manifest", "sha256": PORTABLE_SHA256, "taxon_id": 9606},
           {"source_id": "nat_frozen_rna_calibration_code", "sha256": FROZEN_SOURCE_SHA256, "taxon_id": 9606},
           *({"source_id": f"nat_frozen_rna_{key}", "sha256": sha, "taxon_id": 9606}
             for key, (_, sha) in RNA_ASSETS.items()))
    return calibrator, fit_order, mean, scale, ids


def _parse_linear_tpm(raw: bytes, vocabulary: dict[str, int]) -> tuple[np.ndarray, int]:
    stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    reader = csv.reader(stream, delimiter="\t")
    header = next((row for row in reader if row and not row[0].startswith("#")), [])
    _need(GDC_HEADER <= set(header) and len(set(header)) == len(header),
          "Allowed GDC RNA member lacks the declared STAR gene_name/tpm_unstranded header")
    id_col, symbol_col, tpm_col = (header.index(key) for key in ("gene_id", "gene_name", "tpm_unstranded"))
    values = np.full(len(vocabulary), np.nan, dtype=np.float64)
    identities = set()
    duplicate_symbols = 0
    for row in reader:
        _need(len(row) == len(header), "Allowed GDC RNA row width differs from its header")
        gene = row[id_col]
        if gene in GDC_SUMMARY_ROWS:
            continue
        _need(GENE_ID.fullmatch(gene) and gene not in identities,
              "Allowed GDC RNA has a malformed or duplicate Ensembl record")
        identities.add(gene)
        symbol = row[symbol_col].strip().upper()
        index = vocabulary.get(symbol)
        if index is None or row[tpm_col].strip() in {"", "NA", "NaN"}:
            continue
        tpm = float(row[tpm_col])
        _need(np.isfinite(tpm) and tpm >= 0, "GDC linear TPM must be finite and nonnegative")
        if np.isfinite(values[index]):
            duplicate_symbols += 1
            values[index] += tpm
        else:
            values[index] = tpm
    _need(len(identities) > 0 and not np.isinf(values).any(), "No usable finite GDC STAR gene records")
    return values, duplicate_symbols


def _rna_index(archive: zipfile.ZipFile, entity: dict, references: list[dict], role: str) -> list[dict]:
    names = archive.namelist()
    _need(len(names) == len(set(names)) and "rna_identity.json" in names,
          f"{role} NAT archive lacks a unique RNA identity index")
    with archive.open("rna_identity.json") as stream:
        index = json.load(stream)
    _need(set(index) == {"role", "rows"} and index["role"] == role and isinstance(index["rows"], list),
          f"{role} NAT RNA index role or schema differs")
    expected = {row["sample_id"]: row["donor_id"] for row in references if row["accession"] == "CPTAC_NAT"}
    _need(set(expected) == set(entity["sample_ids"]) and set(expected.values()) == set(entity["donor_ids"])
          and len(expected) == NAT_SPLITS[role] and len(set(expected.values())) == len(expected),
          f"{role} NAT raw archive differs from the full sealed allowed cohort")
    members, observed, result = set(), set(), []
    for row in index["rows"]:
        _need(set(row) == {"sample_id", "donor_id", "members"} and isinstance(row["members"], list)
              and row["members"], f"{role} NAT RNA index row schema differs")
        sample, donor = row["sample_id"], row["donor_id"]
        matched = NAT_SAMPLE.fullmatch(sample)
        _need(matched is not None and matched[1] in NAT_STUDY_TISSUES and matched[2] == donor
              and expected.get(sample) == donor and sample not in observed,
              f"{role} NAT RNA sample, donor, study or split differs from the seal")
        observed.add(sample)
        for member in row["members"]:
            path = PurePosixPath(member)
            _need(path.parts == ("rna", path.name) and member == path.as_posix()
                  and path.name.endswith(GDC_SUFFIX) and member in names and member not in members,
                  f"{role} NAT RNA member is unsafe, unindexed or assigned more than once")
            members.add(member)
        result.append({**row, "study": matched[1]})
    _need(observed == set(expected) and members == {name for name in names if name.startswith("rna/")},
          f"{role} NAT RNA archive has unassigned or missing members")
    return sorted(result, key=lambda row: row["sample_id"])


def _case_fit_z(raw_members, study, calibrator, vocabulary, fit_order, mean, scale):
    rows, duplicate_symbols, hashes = [], 0, []
    for block in raw_members:
        values, duplicates = _parse_linear_tpm(block, vocabulary)
        rows.append(values)
        duplicate_symbols += duplicates
        hashes.append(sha256_bytes(block))
    transformed = calibrator.transform(np.stack(rows), calibrator.genes, study_ids=study, input_unit="linear_tpm")
    reference = transformed["reference_rna"][:, fit_order]
    valid = np.isfinite(reference)
    _need((valid.sum(axis=1) >= MINIMUM_OBSERVED_GENES).all(),
          f"A NAT RNA replicate has inadequate frozen FIT-z gene coverage in {study}")
    z = (reference - mean) / scale
    observed = valid.any(axis=0)
    output = np.zeros(len(mean), dtype=np.float32)
    output[observed] = np.nanmedian(z[:, observed], axis=0)
    _need(np.isfinite(output).all(), "NAT case reduction returned a nonfinite FIT-z coordinate")
    return output, observed, duplicate_symbols, hashes, transformed["scale_group"].tolist()


def _donor_matches(rows_by_role: dict, references: dict, native_states) -> tuple[NatDonorMatch, ...]:
    matches = []
    for role, rows in rows_by_role.items():
        native = {(row["sample_id"], row["donor_id"], row["accession"])
                  for row in references[role] if row["accession"] in NAT_STUDY_TISSUES}
        for row in rows:
            study, donor = row["study"], row["donor_id"]
            expected = (f"{study}:{donor}", donor, study)
            if expected not in native:
                continue
            state = None if native_states is None else native_states.get(expected[0])
            if state in {None, "", "UNRESOLVED", "unresolved"}:
                state = None
            matches.append(NatDonorMatch(role, study, donor, row["sample_id"], expected[0], state))
    return tuple(matches)


def load_nat_rna(access: TrainingAccess, rna_keys: tuple[str, ...], *, guard: Guard,
                 native_states: dict[str, str] | None = None) -> NatRNAInputs:
    """Load CPTAC NAT tissue RNA under verified production training access.

    Sealing verifies that the indexed RNA members of a case share the same
    Solid Tissue Normal state. The caller may provide native sample state
    annotations from separately authenticated FIT/DEV metadata.
    """
    contract = access.input_contract()
    _need(access.stage == "M1" and contract["receipt"]["status"] == "sealed"
          and contract["receipt"]["m1_authorized"] is True, "NAT RNA requires a production M1 seal")
    genes = _named_vector(np.asarray(rna_keys), len(rna_keys), "requested FIT-z genes", unique=True)
    root = lexical_path(contract["workspace_root"])
    references = contract["reference_rows"]
    calibrator, order, mean, scale, frozen = _read_frozen_assets(root, guard, contract["workspace_layout"], genes)
    vocabulary = {name: index for index, name in enumerate(calibrator.genes)}
    entities = {entity["artifact_id"]: entity for entity in contract["allowed_entities"]}
    first_event = len(access.events)
    rows_by_role, values, masks, role_reports = {}, [], [], {}
    with ExitStack() as stack:
        archives = {}
        for role in ROLES:
            artifact = f"nat_{role.lower()}_inputs"
            _need(artifact in entities, f"M0 did not allow the {role} NAT raw assay archive")
            entity = entities[artifact]
            _need(entity["role"] == role and entity["accessions"] == ["CPTAC_NAT"]
                  and "RNA" in entity["modalities"] and entity["physically_isolated"] is True,
                  f"{role} raw archive is not the isolated NAT RNA-bearing entity")
            stream = stack.enter_context(access.open(artifact, role=role))
            archives[role] = stack.enter_context(zipfile.ZipFile(stream))
            rows_by_role[role] = _rna_index(archives[role], entity, references[role], role)
        rows = rows_by_role["FIT"] + rows_by_role["DEV"]
        donor_set = {row["donor_id"] for row in rows}
        member_names = [member for row in rows for member in row["members"]]
        _need(len(donor_set) == len(rows) and len(set(member_names)) == len(member_names),
              "An NAT donor or RNA source member occurs in multiple allowed rows or roles")
        for role in ROLES:
            role_rows = rows_by_role[role]
            guard([], [identity for row in role_rows for identity in (row["sample_id"], row["donor_id"])])
        for role in ROLES:
            duplicates, file_count, groups, bindings = 0, 0, Counter(), []
            for row in rows_by_role[role]:
                z, mask, duplicate, hashes, selected_groups = _case_fit_z(
                    (archives[role].read(member) for member in row["members"]), row["study"], calibrator,
                    vocabulary, order, mean, scale)
                values.append(z)
                masks.append(mask)
                duplicates += duplicate
                file_count += len(hashes)
                groups.update(selected_groups)
                bindings.append([row["sample_id"], *zip(row["members"], hashes)])
            role_reports[role] = {"cases": len(rows_by_role[role]), "rna_members": file_count,
                                  "duplicate_symbols_collapsed": duplicates,
                                  "member_case_sha256": sha256_bytes(canonical_json(bindings)),
                                  "frozen_group_counts": dict(groups)}
    role_masks = np.arange(len(values)) < len(rows_by_role["FIT"])
    events = tuple(access.events[first_event:])
    _need(tuple((item["artifact_id"], item["role"]) for item in events)
          == tuple((f"nat_{role.lower()}_inputs", role) for role in ROLES), "Unexpected NAT RNA access events")
    source_ids = tuple(frozen) + tuple({"source_id": event["artifact_id"], "sha256": event["sha256"], "taxon_id": 9606}
                                      for event in events)
    studies = tuple(row["study"] for row in rows)
    rna, observed = np.stack(values), np.stack(masks)
    receipt = {"schema": "human_program_nat_frozen_rna_inputs_v1", "input_unit": "linear_tpm",
               "rna_input_unit": "fit_z", "nat_state": "Solid Tissue Normal",
               "duplicate_symbol_reduction": "sum_linear_tpm", "per_case_reduction": "median_frozen_fit_z_per_gene",
               "missing_imputation": "frozen_fit_mean_after_case_reduction",
               "rna_sha256": _array_sha(rna), "observed_genes_mask_sha256": _array_sha(observed),
               "frozen_calibration_commit": FROZEN_SOURCE_COMMIT, "roles": role_reports,
               "ptm_members_decoded": 0, "transform_parameters_refitted": False,
               "source_identities": source_ids, "access_events": events}
    return NatRNAInputs(
        rna=rna, rna_observed=observed, rna_keys=tuple(rna_keys), fit_mask=role_masks, dev_mask=~role_masks,
        sample_ids=tuple(row["sample_id"] for row in rows), donor_ids=tuple(row["donor_id"] for row in rows),
        study_ids=studies, state_ids=("NAT",) * len(rows), modes=("tissue",) * len(rows), anchor_groups=studies,
        anchor_reference_mask=role_masks.copy(), state_pair_reference=np.ones(len(rows), dtype=bool),
        donor_matches=_donor_matches(rows_by_role, references, native_states), source_identities=source_ids,
        access_events=events, receipt=receipt)
