"""Prepare sealed human cohorts and load verified training and development entities.

Opens source tables and numerical archives through guard-checked file descriptors
with continuous digest, size, and inode verification, validating sample, donor,
study, tissue-state, and static phosphosite feature axes while checking pairing
metadata and blocking protected accessions. Guarantees reproducible, leak-free
ingestion of human multi-omic assays without exposing holdout populations.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import Any
import zipfile

import numpy as np

from .access import TrainingAccess
from .sealing import (NAT_SPLITS, NAT_TISSUES, REFERENCE_ROLES, STATIC_SHAPES,
                      Guard, SealBlockedError, _digest, _need, _token,
                      call_guard, canonical_json, is_within, lexical_path,
                      resolve_workspace_path, sha256_bytes)

NAT_PAIRING_SHA256 = "ccc0b22a958fcd0d226f1f9ce26f02a269284227cdb7c76c81b50d62dedd7d90"
NAT_STUDIES = {"PDC000128": "CCRCC", "PDC000149": "LUAD", "PDC000271": "PDAC"}
NAT_PAIRING_COLUMNS = ("study", "case", "nat_phospho_aliquots", "nat_rna_files", "paired",
                       "split", "sealed")
IDENTITY_FIELDS = ("sample_id", "donor_id", "study", "state", "mode", "anchor_group")
SITE_FIELDS = {"site_context": "site_context", "masked_llr": "masked_llr",
               "kinase404": "kinase404", "af27": "af27", "esm2_l33_residues": "esm2"}
ASSAY_FIELDS = ("rna", "f0", "delta_protein", "protein", "ptm", "ptm_mask")
PROTECTED_ACCESSION = re.compile(r"PXD068672|PXD070680", re.IGNORECASE)


def _time() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fd_identity(stream) -> tuple[int, ...]:
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _sha_stream(stream) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(8 << 20), b""):
        digest.update(block)
    stream.seek(0)
    return digest.hexdigest()


@contextmanager
def _open_bound(
    ref: Mapping[str, Any],
    root: Path,
    guard: Guard,
    *,
    layout=None,
    require_sha256: bool = True,
):
    path, resolved = _path_for_source(ref, root, guard, layout=layout)
    expected_sha = _digest(ref["sha256"], str(path)) if (require_sha256 or "sha256" in ref) else None
    with path.open("rb") as stream:
        opened = _fd_identity(stream)
        _need(opened[:2] == (resolved.stat().st_dev, resolved.stat().st_ino),
              f"Source changed before it opened: {path}")
        if "bytes" in ref:
            _need(type(ref["bytes"]) is int and opened[2] == ref["bytes"], f"Source size differs: {path}")
        observed_sha = _sha_stream(stream)
        _need((expected_sha is None or observed_sha == expected_sha) and _fd_identity(stream) == opened,
              f"Source hash or file identity differs: {path}")
        yield stream, {"path": str(path), "sha256": observed_sha, "bytes": opened[2]}
        _need(_fd_identity(stream) == opened, f"Source changed while open: {path}")


def _bound_tsv(ref, root, guard) -> tuple[list[dict[str, str]], dict]:
    with _open_bound(ref, root, guard) as (stream, identity):
        raw = stream.read()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t")
    _need(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "TSV header differs")
    rows = list(reader)
    _need(rows and all(None not in row and None not in row.values() for row in rows),
          f"Metadata TSV contains missing or extra columns: {identity['path']}")
    return rows, identity


def _bound_json(ref, root, guard) -> tuple[dict, dict]:
    with _open_bound(ref, root, guard) as (stream, identity):
        value = json.load(stream)
    _need(isinstance(value, dict), "Source JSON must contain an object")
    return value, identity


def _write_json(path: Path, data: dict) -> dict:
    with path.open("xb") as stream:
        stream.write(canonical_json(data))
        stream.flush()
    return _identity(path)


def _write_arrays(path: Path, arrays: Mapping[str, np.ndarray]) -> dict:
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    return _identity(path)


def _identity(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"path": str(path), "sha256": _sha_stream(stream), "bytes": _fd_identity(stream)[2]}


def _array_sha(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(canonical_json({"dtype": array.dtype.str, "shape": list(array.shape)}))
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _bool(value: str, label: str) -> bool:
    value = value.strip().lower()
    _need(value in {"true", "false", "1", "0", "yes", "no"}, f"Unknown Boolean token in {label}")
    return value in {"true", "1", "yes"}


def _split(value: str) -> str:
    split = value.strip().upper()
    return "HISTORICAL_VAL" if split == "VAL" else split


def read_nat_pairing(ref, root: Path, guard: Guard) -> tuple[list[dict], dict]:
    """Read only the authorized, immutable NAT pairing identity table."""
    _need(ref["sha256"] == NAT_PAIRING_SHA256 and Path(ref["path"]).name == "NAT_CASE_PAIRING.tsv",
          "NAT pairing identity does not match the approved source")
    rows, identity = _bound_tsv(ref, root, guard)
    _need(tuple(rows[0]) == NAT_PAIRING_COLUMNS, "NAT pairing table columns differ")
    paired = []
    seen = set()
    for row in rows:
        _need(_bool(row["sealed"], "historical NAT seal") == (_split(row["split"]) == "HISTORICAL_VAL"),
              "Source pairing historical VAL flag differs")
        if not _bool(row["paired"], "NAT paired"):
            continue
        study, case, split = row["study"], _token(row["case"], "NAT case"), _split(row["split"])
        _need(study in NAT_STUDIES and split in NAT_SPLITS, "Unexpected NAT study or split")
        _need((study, case) not in seen, "Duplicate NAT pairing identity")
        seen.add((study, case))
        paired.append({**row, "study": study, "case": case, "split": split})
    _need(Counter(row["split"] for row in paired) == NAT_SPLITS, "Paired NAT split counts differ")
    _need(Counter(NAT_STUDIES[row["study"]] for row in paired if row["split"] == "NOT_IN_SPLIT") == NAT_TISSUES,
          "NAT28 tissue counts differ")
    return paired, identity


def verify_population(nat: Sequence[dict], populations: Mapping[str, Sequence[dict]]) -> dict:
    """Check canonical sample and donor identities before any numerical read."""
    _need(set(populations) == set(REFERENCE_ROLES), "FIT/DEV/historical VAL/EXT population closure differs")
    nat_members = [row for row in nat if row["split"] == "NOT_IN_SPLIT"]
    _need(len(nat_members) == 28, "The sealed NAT population needs 28 canonical rows")
    holdout = {column: {row[column] for row in nat_members} for column in ("sample_id", "donor_id")}
    _need(all(len(ids) == 28 for ids in holdout.values()), "NAT28 samples and donors must be unique")
    counts = {}
    for role, rows in populations.items():
        counts[role] = {}
        for column, protected in holdout.items():
            population = {row[column] for row in rows}
            counts[role][column] = len(protected & population)
            _need(not counts[role][column], f"NAT28 {column} aliases overlap {role}")
        samples = {row["sample_id"] for row in rows}
        _need(len(samples) == len(rows), f"Canonical sample IDs are duplicated in {role}")
        _need(all(row["split"] == role for row in rows), f"Population split differs in {role}")
    return counts


def _named_vector(values, count: int, label: str, *, unique: bool = False) -> np.ndarray:
    array = np.asarray(values)
    _need(array.shape == (count,) and array.dtype.kind == "U", f"{label} is not a UTF-8 string axis")
    _need(all(value.strip() == value and value for value in array.tolist()), f"{label} contains empty or padded IDs")
    if unique:
        _need(len(set(array.tolist())) == count, f"{label} contains duplicate IDs")
    return array


def _ordered_indices(source: np.ndarray, target: np.ndarray, field: str, *, exact: bool = True) -> np.ndarray:
    source = _named_vector(source, len(source), f"{field} source", unique=True)
    target = _named_vector(target, len(target), f"{field} target", unique=True)
    lookup = {value: index for index, value in enumerate(source.tolist())}
    _need(all(value in lookup for value in target.tolist()) and (not exact or len(source) == len(target)),
          f"{field} source and requested axes do not align")
    return np.asarray([lookup[value] for value in target.tolist()], dtype="<i8")


@dataclass(frozen=True)
class AllowedInputs:
    rna: Any
    rna_keys: tuple[str, ...]
    fit_mask: Any
    dev_mask: Any
    sample_ids: tuple[str, ...]
    donor_ids: tuple[str, ...]
    study_ids: tuple[str, ...]
    state_ids: tuple[str, ...]
    modes: tuple[str, ...]
    anchor_groups: tuple[str, ...]
    anchor_reference_mask: Any
    site_features: Any
    site_keys: tuple[str, ...]
    parent_keys: tuple[str, ...]
    s0_mask: Any
    s1_mask: Any
    static_missing: Mapping[str, Any]
    source_identities: tuple[dict, ...]
    access_events: tuple[dict, ...]
    rna_input_unit: str | None = None
    f0: Any = None
    delta_protein: Any = None
    protein: Any = None
    ptm: Any = None
    ptm_mask: Any = None
    ptm_keys: tuple[str, ...] | None = None
    state_pair_reference: Any = None
    ptm_bridge: Any = None
    anchored_v1: Any = None
    nir: Any = None
    _xyz: Any = None
    _frames: tuple[str, ...] | None = None
    _geometry_pair_keys: np.ndarray | None = None
    _geometry_pair_distances: np.ndarray | None = None

    def geometry_for_sites(self, global_site_indices) -> dict:
        """Return empirical Angstrom distances within the exact selected parent groups."""
        import torch
        from .model import ParentGeometry, group_sites_by_parent

        if self._xyz is None and self._geometry_pair_keys is None:
            return {}
        indices = torch.as_tensor(global_site_indices, device=self.site_features.parent_ids.device)
        if indices.dtype != torch.long or indices.ndim != 1 or not bool(((indices >= 0) &
                (indices < len(self.site_keys))).all()) or indices.unique().numel() != indices.numel():
            raise ValueError("Geometry requires unique canonical global site indices")
        geometry = {}
        for parent, local in group_sites_by_parent(self.site_features.parent_ids.index_select(0, indices)):
            selected = indices.index_select(0, local)
            if self._geometry_pair_keys is not None:
                sites = selected.detach().cpu().numpy()
                left, right = sites[:, None], sites[None, :]
                query = np.minimum(left, right) * len(self.site_keys) + np.maximum(left, right)
                positions = np.searchsorted(self._geometry_pair_keys, query)
                safe = np.minimum(positions, len(self._geometry_pair_keys) - 1)
                matched = (positions < len(self._geometry_pair_keys)) & (self._geometry_pair_keys[safe] == query)
                values = np.where(matched, self._geometry_pair_distances[safe], np.nan)
                np.fill_diagonal(values, 0)
                distances = torch.as_tensor(values, dtype=torch.float32, device=selected.device)
            else:
                frames = [self._frames[index] for index in selected.detach().cpu().tolist()]
                coords = self._xyz.index_select(0, selected)
                distances = torch.cdist(coords, coords)
                matched = torch.as_tensor([[bool(a) and a == b for b in frames] for a in frames],
                                          device=coords.device, dtype=torch.bool)
                distances = distances.masked_fill(~matched, float("nan"))
            geometry[parent] = ParentGeometry(local, distances)
        return geometry


def _read_training_rows(access: TrainingAccess, entity: dict, role: str, reference_rows: list[dict]) -> dict:
    artifact_id = entity["artifact_id"]
    with access.open(artifact_id, role=role) as stream:
        with np.load(stream, allow_pickle=False) as arrays:
            fields = set(IDENTITY_FIELDS) | set(ASSAY_FIELDS) | {"rna_keys", "anchor_reference", "accession",
                                                                 "protein_keys", "site_keys", "ptm_keys", "state_pair_reference", "rna_input_unit"}
            _need(set(arrays.files) <= fields, "Isolated training entity includes undeclared arrays")
            rows = {name: arrays[name] for name in arrays.files}
    count = len(entity["sample_ids"])
    for field in (*IDENTITY_FIELDS, "accession"):
        rows[field] = _named_vector(rows[field], count, field, unique=field == "sample_id")
    _need(set(rows["sample_id"]) == set(entity["sample_ids"])
          and set(rows["donor_id"]) == set(entity["donor_ids"])
          and set(rows["accession"]) == set(entity["accessions"]), "Isolated bytes differ from the sealed row allowlist")
    reference = {row["sample_id"]: (row["donor_id"], row["accession"]) for row in reference_rows}
    _need(all(reference.get(sample) == (donor, accession)
              for sample, donor, accession in zip(rows["sample_id"], rows["donor_id"], rows["accession"])),
          "Isolated sample, donor and accession row bindings differ from the seal")
    _need(not any(PROTECTED_ACCESSION.search(value) for value in rows["accession"]),
          "Deferred accessions are prohibited in isolated inputs")
    _need(set(rows["mode"]) <= {"tissue", "single_lineage"}, "Undeclared training mode")
    references = rows["anchor_reference"]
    _need(references.shape == (count,) and references.dtype.kind == "b"
          and (role == "FIT" or not references.any()), "Anchor references must be explicitly FIT-only")
    state_reference = rows.get("state_pair_reference")
    if state_reference is not None:
        _need(state_reference.shape == (count,) and state_reference.dtype.kind == "b",
              "Observed treatment-pair reference flags differ from the isolated row axis")
    unit = rows.get("rna_input_unit")
    if unit is not None:
        _need(unit.ndim == 0 and unit.dtype.kind == "U" and unit.item() == "fit_z",
              "Isolated RNA coordinate provenance differs")
    rna = rows["rna"]
    _need(rna.ndim == 2 and rna.shape[0] == count and rna.shape[1] > 0
          and rna.dtype.kind == "f" and np.isfinite(rna).all(), "RNA inputs have invalid rows, shape or values")
    _named_vector(rows["rna_keys"], rna.shape[1], "RNA genes", unique=True)
    for key in ("f0", "delta_protein", "protein", "ptm"):
        if key in rows:
            matrix = rows[key]
            _need(matrix.ndim == 2 and matrix.shape[0] == count and matrix.dtype.kind == "f"
                  and not np.isinf(matrix).any(), f"Invalid isolated {key} assay")
    _need(("ptm" in rows) == ("ptm_mask" in rows) == ("ptm_keys" in rows),
          "Measured PTM requires an explicit cell mask and measured site keys")
    if "ptm" in rows:
        values, mask = rows["ptm"], rows["ptm_mask"]
        _named_vector(rows["ptm_keys"], values.shape[1], "measured PTM sites", unique=True)
        _need(mask.shape == values.shape and mask.dtype.kind == "b"
              and np.array_equal(mask, np.isfinite(values)), "PTM cell coverage differs from isolated values")
    return rows


def load_allowed_inputs(bundle_dir: str | Path, receipt_sha256: str, *, device="cpu",
                        guard: Guard | None = None) -> AllowedInputs:
    """Production training reader. Every patient file is opened through the verified allowlist."""
    import torch
    from .model import SiteFeatures

    access = TrainingAccess(bundle_dir, receipt_sha256, stage="M1", guard=guard)
    contract = access.input_contract()
    alignment = contract["input_alignment"]
    static = alignment.get("adapter_asset")
    _need(isinstance(static, dict), "The production seal does not bind aligned static input bytes")
    root = lexical_path(contract["workspace_root"])
    with _open_bound(static, root, guard, layout=contract["workspace_layout"]) as (stream, _):
        with np.load(stream, allow_pickle=False) as arrays:
            _need(set(arrays.files) <= {"site_keys", "parent_keys", "parent_ids", "tier", "xyz", "frames",
                  "geometry_pair_keys", "geometry_pair_distances", "parent_pool_mean", "parent_pool_std",
                  *SITE_FIELDS.values(), *(name + "_missing" for name in SITE_FIELDS.values())},
                  "Static entity contains an undeclared array")
            blocks = {field: arrays[field] for field in arrays.files}
    n_sites = STATIC_SHAPES["site_context"][0]
    site_keys = _named_vector(blocks["site_keys"], n_sites, "site", unique=True)
    parent_keys = _named_vector(blocks["parent_keys"], n_sites, "canonical parents")
    parent_ids = blocks["parent_ids"]
    _need(parent_ids.shape == (n_sites,) and parent_ids.dtype == np.dtype("<i8")
          and np.array_equal(parent_ids, np.unique(parent_keys, return_inverse=True)[1]),
          "Parent IDs differ from the canonical static axis")
    tier = blocks.get("tier", np.full(n_sites, "UNASSIGNED"))
    _need(tier.shape == (n_sites,) and set(tier) <= {"S0", "S1", "S2", "UNASSIGNED"}, "Unknown site tier")
    features, missing = {}, {}
    for raw, field in SITE_FIELDS.items():
        value, mask = blocks[field], blocks[field + "_missing"]
        _need(value.shape == (n_sites, STATIC_SHAPES[raw][1]) and value.dtype == np.dtype("<f4")
              and mask.shape in {(n_sites,), value.shape} and mask.dtype.kind == "b" and np.isfinite(value).all(),
              f"Aligned {field} has invalid dimensions or missingness mask")
        features[field] = torch.as_tensor(value, dtype=torch.float32, device=device)
        missing[field] = torch.as_tensor(mask, dtype=torch.bool, device=device)
    parent_pool = {}
    if "parent_pool_mean" in blocks or "parent_pool_std" in blocks:
        parent_count = len(np.unique(parent_keys))
        for field in ("parent_pool_mean", "parent_pool_std"):
            value = blocks[field]
            _need(value.shape == (parent_count, 1280) and value.dtype == np.dtype("<f4")
                  and np.isfinite(value).all(), f"Full-length ESM parent {field} has invalid shape")
            parent_pool[field] = torch.as_tensor(value, dtype=torch.float32, device=device)
    features = SiteFeatures(**features, **parent_pool, parent_ids=torch.as_tensor(parent_ids, device=device))
    entities = contract["allowed_entities"]
    by_role = {}
    for role in ("FIT", "DEV"):
        candidates = [entity for entity in entities if entity["role"] == role
                      and entity["artifact_id"] == f"human_{role.lower()}_inputs"]
        _need(len(candidates) == 1, f"The M0 seal lacks a unique isolated {role} adapter entity")
        by_role[role] = _read_training_rows(access, candidates[0], role, contract["reference_rows"][role])
    fit, dev = by_role["FIT"], by_role["DEV"]
    _need(("rna_input_unit" in fit) == ("rna_input_unit" in dev)
          and ("rna_input_unit" not in fit or fit["rna_input_unit"].item() == dev["rna_input_unit"].item()),
          "FIT/DEV RNA coordinates differ")
    for field in ("rna_keys", "site_keys", "protein_keys", "ptm_keys"):
        _need((field in fit) == (field in dev) and
              (field not in fit or np.array_equal(fit[field], dev[field])), f"FIT/DEV {field} order differs")
    _need(not set(fit["sample_id"]) & set(dev["sample_id"])
          and not set(fit["donor_id"]) & set(dev["donor_id"]), "FIT/DEV overlap")
    if "site_keys" in fit:
        _need(np.array_equal(fit["site_keys"], site_keys), "Assay site axis differs from static axis")
    if "ptm_keys" in fit:
        _ordered_indices(site_keys, fit["ptm_keys"], "measured and canonical PTM sites", exact=False)
    if "protein_keys" in fit:
        _need(np.array_equal(fit["protein_keys"], np.unique(parent_keys)), "Assay protein axis differs from parent IDs")
    for field in ("f0", "delta_protein", "ptm", "protein", "ptm_mask", "state_pair_reference"):
        _need((field in fit) == (field in dev), f"{field} exists for only one permitted role")
    _need(("f0" in fit) == ("delta_protein" in fit), "F0 and delta protein must be supplied together")
    if "f0" in fit:
        _need("protein_keys" in fit and fit["f0"].shape[1] == dev["f0"].shape[1] == len(site_keys)
              and fit["delta_protein"].shape[1] == dev["delta_protein"].shape[1] == len(fit["protein_keys"])
              and all(np.isfinite(rows[field]).all() for rows in (fit, dev) for field in ("f0", "delta_protein")),
              "RNA-derived F0 or delta protein differs from the canonical site/protein axis")

    def join(field):
        return np.concatenate((fit[field], dev[field]), axis=0)

    def tensor(field):
        if field in fit:
            dtype = torch.bool if field in {"anchor_reference", "ptm_mask", "state_pair_reference"} else torch.float32
            return torch.as_tensor(join(field), device=device, dtype=dtype)
        return None

    fit_mask = torch.arange(len(fit["sample_id"]) + len(dev["sample_id"]), device=device) < len(fit["sample_id"])
    identities = [{"source_id": "aligned_static_inputs", "sha256": static["sha256"], "taxon_id": 9606},
                  *({"source_id": f"static_{name}", "sha256": item["source"]["sha256"], "taxon_id": 9606}
                    for name, item in alignment["assets"].items()),
                  *({"source_id": event["artifact_id"], "sha256": event["sha256"], "taxon_id": 9606}
                    for event in access.events)]
    xyz = blocks.get("xyz")
    frames = blocks.get("frames")
    _need((xyz is None) == (frames is None), "Geometry requires coordinates and structural frames")
    if xyz is not None:
        _need(xyz.shape == (n_sites, 3) and xyz.dtype.kind == "f" and not np.isinf(xyz).any()
              and frames.shape == (n_sites,) and frames.dtype.kind == "U", "Geometry static axis differs")
    geometry_pair_keys, geometry_pair_distances = blocks.get("geometry_pair_keys"), blocks.get("geometry_pair_distances")
    _need((geometry_pair_keys is None) == (geometry_pair_distances is None)
          and (xyz is None or geometry_pair_keys is None), "Ambiguous geometry representation")
    if geometry_pair_keys is not None:
        _need(geometry_pair_keys.dtype == np.dtype("<i8") and geometry_pair_keys.ndim == 1 and len(geometry_pair_keys)
              and np.all(np.diff(geometry_pair_keys) > 0) and geometry_pair_keys[0] >= 0
              and geometry_pair_keys[-1] < n_sites * n_sites
              and geometry_pair_distances.shape == geometry_pair_keys.shape
              and np.isfinite(geometry_pair_distances).all() and (geometry_pair_distances >= 0).all(),
              "Sparse Angstrom geometry differs from the canonical axis")
    return AllowedInputs(
        rna=tensor("rna"), rna_keys=tuple(fit["rna_keys"].tolist()), fit_mask=fit_mask, dev_mask=~fit_mask,
        sample_ids=tuple(join("sample_id").tolist()),
        donor_ids=tuple(join("donor_id").tolist()), study_ids=tuple(join("study").tolist()),
        state_ids=tuple(join("state").tolist()), modes=tuple(join("mode").tolist()),
        anchor_groups=tuple(join("anchor_group").tolist()), anchor_reference_mask=tensor("anchor_reference"),
        site_features=features, site_keys=tuple(site_keys.tolist()), parent_keys=tuple(parent_keys.tolist()),
        s0_mask=torch.as_tensor(tier == "S0", device=device), s1_mask=torch.as_tensor(tier == "S1", device=device),
        static_missing=missing, source_identities=tuple(identities), access_events=tuple(access.events),
        rna_input_unit=fit["rna_input_unit"].item() if "rna_input_unit" in fit else None,
        f0=tensor("f0"), delta_protein=tensor("delta_protein"), protein=tensor("protein"),
        ptm=tensor("ptm"), ptm_mask=tensor("ptm_mask"),
        ptm_keys=tuple(fit["ptm_keys"].tolist()) if "ptm_keys" in fit else None,
        state_pair_reference=tensor("state_pair_reference"),
        _xyz=torch.as_tensor(xyz, dtype=torch.float32, device=device) if xyz is not None else None,
        _frames=tuple(frames.tolist()) if frames is not None else None,
        _geometry_pair_keys=geometry_pair_keys, _geometry_pair_distances=geometry_pair_distances,
    )


def _npy_header(stream) -> dict:
    version = np.lib.format.read_magic(stream)
    readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
    _need(version in readers, f"Unsupported NumPy header version {version}")
    shape, fortran, dtype = readers[version](stream)
    return {"shape": list(shape), "dtype": dtype.str, "fortran_order": fortran,
            "data_offset": stream.tell(), "has_object_dtype": dtype.hasobject}


def _path_for_source(ref: Mapping[str, Any], root: Path, guard: Guard, *, layout=None) -> tuple[Path, Path]:
    path = lexical_path(ref["path"])
    _need(is_within(path, root), "Source path is outside the canonical workspace")
    _need(not PROTECTED_ACCESSION.search(str(path)), "Deferred accession paths are prohibited")
    call_guard(guard, [path], required=True)
    resolved = resolve_workspace_path(path, root, layout=layout)
    _need(not PROTECTED_ACCESSION.search(str(resolved)), "Source resolves to a deferred accession")
    call_guard(guard, [resolved], required=True)
    return path, resolved


def _inspect_array(ref: dict, root: Path, guard: Guard, *, hash_bytes: bool = False) -> dict:
    """Inspect exact guarded array headers; never decode their value payloads."""
    path, resolved = _path_for_source(ref, root, guard)
    with path.open("rb") as stream:
        identity = _fd_identity(stream)
        stat_info = resolved.stat()
        _need(identity[:2] == (stat_info.st_dev, stat_info.st_ino), "Source changed before header open")
        result = {"path": str(path), "bytes": identity[2], "fields": {}, "arrays_decoded": 0}
        if "bytes" in ref:
            _need(identity[2] == ref["bytes"], f"Unexpected source size: {path.name}")
        if hash_bytes:
            result["sha256"] = _sha_stream(stream)
            if "sha256" in ref:
                _need(result["sha256"] == ref["sha256"], f"SHA256 differs: {path.name}")
        if path.suffix == ".npz":
            with zipfile.ZipFile(stream) as archive:
                names = [m.filename for m in archive.infolist()]
                _need(names and len(set(names)) == len(names)
                      and all("/" not in name and name.endswith(".npy") for name in names),
                      "NumPy archive member set differs")
                for name in names:
                    with archive.open(name) as member:
                        result["fields"][name[:-4]] = _npy_header(member)
        elif path.suffix == ".npy":
            header = _npy_header(stream)
            if not header["has_object_dtype"]:
                _need(header["data_offset"] + int(np.prod(header["shape"])) * np.dtype(header["dtype"]).itemsize
                      == identity[2], "NumPy data bytes disagree with the array header")
            result["fields"]["array"] = header
        else:
            _need(path.suffix == ".f16" and ref.get("shape") == STATIC_SHAPES["esm2_l33_residues"],
                  "Unknown raw static format")
            shape = ref["shape"]
            _need(shape[0] * shape[1] * 2 == identity[2], "ESM cache byte length differs")
            result["fields"]["residues"] = {"shape": shape, "dtype": "<f2", "fortran_order": False,
                                             "has_object_dtype": False}
        _need(identity == _fd_identity(stream), "Array file changed during inspection")
    return result


def _row_lookup(rows: list[dict], key: str) -> dict[str, list[dict]]:
    output: dict[str, list[dict]] = {}
    for row in rows:
        output.setdefault(_token(row[key], key), []).append(row)
    return output


def _donor_identity(value: str) -> str:
    """Replay the frozen external producer's cross-study patient identity rule."""
    value = _token(value, "donor ID").upper()
    if value.startswith("HISTORICAL:"):
        value = value.removeprefix("HISTORICAL:")
    tail = value.rsplit(":", 1)[-1]
    if tail.startswith(("C3L-", "C3N-")):
        return tail
    if tail.startswith("TCGA-"):
        return tail[:12]
    return value


def _external_donor_rows(spec: dict | None, axes: dict, root: Path, guard: Guard) -> tuple[list[dict], dict | None]:
    if spec is None:
        return [], None
    rows, identity = _bound_tsv(spec, root, guard)
    fields = spec["columns"]
    _need(set(fields) == {"id", "study", "donor", "role"} and set(fields.values()) <= set(rows[0]),
          "External cohort metadata lacks its documented sample/study/donor/role binding")
    normalized = [{key: _token(row[field], f"EXT {key}") for key, field in fields.items()} for row in rows]
    known = {"test106", "historical_calibration247_unused"}
    _need({row["role"] for row in normalized} == known
          and Counter(row["role"] for row in normalized) == {"test106": 106, "historical_calibration247_unused": 247},
          "Frozen external benchmark role membership differs")
    test = [row for row in normalized if row["role"] == "test106"]
    _need({row["id"] for row in test} == set(axes["ext_ids"]) and len(set(axes["ext_ids"])) == 106,
          "Official axes EXT differs from the producer's fixed test106 roster")
    return test, identity


def _native_populations(axes: dict, materials: list[dict], paired_rows: list[dict],
                        ext_rows: list[dict]) -> tuple[dict[str, list[dict]], dict]:
    roles = {"FIT": ("fit_ids", "fit_rows", 1890), "DEV": ("dev_ids", "dev_rows", 475),
             "HISTORICAL_VAL": ("val_ids", "val_rows", 793), "EXT": ("ext_ids", None, 106)}
    materials_by_id = _row_lookup(materials, "material_id")
    paired_by_id = _row_lookup(paired_rows, "id")
    external_by_id = _row_lookup(ext_rows, "id")
    native = {role: [] for role in roles}
    unresolved = {}
    for role, (ids_key, rows_key, count) in roles.items():
        ids = _named_vector(np.asarray(axes[ids_key]), count, f"{role} axes", unique=True).tolist()
        positions = axes[rows_key] if rows_key else [None] * count
        _need(len(positions) == count and (not rows_key or (len(set(positions)) == count
              and all(type(index) is int and index >= 0 for index in positions))), f"Invalid {role} row axis")
        missing = 0
        for key, index in zip(ids, positions):
            primary = materials_by_id.get(key, [])
            secondary = paired_by_id.get(key, [])
            if role == "EXT":
                observed = external_by_id.get(key, [])
                if observed:
                    secondary = observed
                if not secondary:
                    missing += 1
                    continue
            else:
                row_at_index = [row for row in primary if int(row["row_index"]) == index]
                _need(len(row_at_index) == 1 and secondary, f"{role} native ID/row metadata does not align")
                primary = row_at_index
            records = {(row["study"], row["donor_id"]) for row in primary}
            records.update((row["study"], row["donor"]) for row in secondary)
            _need(len(records) == 1, f"Native study and donor aliases conflict in {role}")
            study, donor = records.pop()
            _need(not PROTECTED_ACCESSION.search(study + key + donor), f"Deferred accession is present in {role}")
            native[role].append({"sample_id": key, "donor_id": _donor_identity(donor),
                                 "donor_alias": _token(donor, "native donor"),
                                 "study": _token(study, "native study"), "accession": study, "taxon_id": 9606,
                                 "split": role, "rows_index": index})
        unresolved[role] = missing
    return native, unresolved


def _normal_pdc_aliquots(rows: Sequence[dict]) -> list[dict]:
    normal = []
    for row in rows:
        _need(isinstance(row.get("type"), str), "PDC aliquot tissue class is malformed")
        tissue = row["type"].strip().casefold()
        if tissue == "normal":
            normal.append(row)
    return normal


def _nat_aliases(pairing: list[dict], aliquots: list[dict], rna_files: list[dict],
                 native: Mapping[str, list[dict]]) -> tuple[list[dict], dict]:
    # The official native sample axis uses PDC accession:case. Materials and
    # paired_rows independently pin the donor string for that same case.
    native_samples = {row["sample_id"]: row for rows in native.values() for row in rows}
    phospho: dict[tuple[str, str], list[dict]] = {}
    for row in _normal_pdc_aliquots(aliquots):
        phospho.setdefault((row["study"], row["case"]), []).append(row)
    rna_by_case = _row_lookup(rna_files, "case")
    donors_by_suffix = {}
    for row in native_samples.values():
        if row["study"] in NAT_STUDIES:
            study, sep, case = row["sample_id"].partition(":")
            _need(sep and study == row["study"] and row["donor_id"] == _donor_identity(f"{study}:{case}"),
                  "Native PDC sample/donor join disagrees with the official case suffix: "
                  + json.dumps({key: row[key] for key in ("sample_id", "study", "donor_id", "donor_alias")},
                               ensure_ascii=False, sort_keys=True))
            donors_by_suffix.setdefault(case, set()).add(row["donor_id"])
    aliases: dict[str, dict[str, str]] = {"sample": {}, "donor": {}}

    def bind(kind: str, key: str, value: str) -> None:
        key = _token(key, f"{kind} alias")
        present = aliases[kind].setdefault(key, value)
        _need(present == value, f"Conflicting {kind} alias")

    output = []
    for row in pairing:
        study, case, split = row["study"], row["case"], row["split"]
        pdc = phospho.get((study, case), [])
        rna = rna_by_case.get(case, [])
        _need(len(pdc) == int(row["nat_phospho_aliquots"]) > 0
              and len(rna) == int(row["nat_rna_files"]) > 0,
              "NAT per-case modality counts differ from pinned pairing metadata: "
              + json.dumps({"study": study, "case": case, "pairing_aliquots": row["nat_phospho_aliquots"],
                  "pairing_rna_files": row["nat_rna_files"], "aliquot_rows": len(pdc), "rna_rows": len(rna),
                  "unique_aliquots": len({x['aliquot'] for x in pdc}),
                  "unique_rna_files": len({x['file'] for x in rna}),
                  "unique_rna_samples": len({x['sample'] for x in rna})}, sort_keys=True))
        _need(all(_split(item["split"]) == split for item in [*pdc, *rna])
              and all(item["sample_type"] == "Solid Tissue Normal" for item in rna),
              "NAT aliquot or GDC identity has a mismatched state or split")
        native_sample = native_samples.get(f"{study}:{case}")
        if native_sample:
            _need(native_sample["split"] == split, "NAT case split differs from the official axes")
        elif split != "NOT_IN_SPLIT":
            raise SealBlockedError(f"NAT {split} case is absent from its official native study axis")
        donor = _donor_identity(case)
        _need(donor == case.upper() and donor.startswith(("C3L-", "C3N-")),
              "The scoped NAT dataset must carry a stable CPTAC case submitter ID")
        observed = donors_by_suffix.get(case, {donor})
        _need(observed == {donor}, "NAT case aliases resolve to multiple canonical donors")
        sample = f"CPTAC_NAT:{study}:{case}"
        bind("sample", sample, sample)
        bind("donor", case, donor)
        bind("donor", donor, donor)
        for item in pdc:
            bind("sample", f"PDC_ALIQUOT:{item['aliquot']}", sample)
        for item in rna:
            bind("sample", f"GDC_SAMPLE:{item['sample']}", sample)
            bind("sample", f"GDC_FILE:{item['file']}", sample)
        output.append({"sample_id": sample, "donor_id": donor, "study": study, "accession": "CPTAC_NAT",
                       "taxon_id": 9606, "split": split, "tissue": NAT_STUDIES[study], "condition": "NAT",
                       "pair_id": case, "modalities": ["RNA", "PHOSPHO"], "phospho_aliquots": pdc,
                       "rna_files": rna})
    for row in native_samples.values():
        bind("sample", row["sample_id"], row["sample_id"])
        bind("donor", row["donor_id"], row["donor_id"])
        bind("donor", row["donor_alias"], row["donor_id"])
    return output, aliases


def _pdc_tokens(header: str) -> tuple[str, ...]:
    """Tokens with the producer's explicit technical suffixes stripped."""
    label = re.sub(r"^Log | Log Ratio$", "", header.strip())
    label = re.sub(r"\.\d+$", "", label)
    candidates = [label, *label.split(":")]
    return tuple(dict.fromkeys(re.sub(r"(?:\.rep\d+|-rep\d+|-cl)$", "", value.strip(), flags=re.IGNORECASE)
                               for value in candidates if value.strip()))


def _first_tsv_row(ref: dict, root: Path, guard: Guard, *, hash_bytes: bool = False) -> tuple[list[str], dict]:
    path, resolved = _path_for_source(ref, root, guard)
    with path.open("rb") as stream:
        identity = _fd_identity(stream)
        stat = resolved.stat()
        _need(identity[:2] == (stat.st_dev, stat.st_ino), "Header file identity changed before opening")
        if "bytes" in ref:
            _need(identity[2] == ref["bytes"], "Configured TSV source size differs")
        measured = {}
        if hash_bytes or "sha256" in ref:
            observed = _sha_stream(stream)
            _need("sha256" not in ref or observed == _digest(ref["sha256"], str(path)),
                  "Configured TSV source SHA256 differs")
            measured = {"sha256": observed, "verification_method": "stream_sha256_no_array_decode"}
        raw = stream.readline(1 << 20)
        _need(raw.endswith(b"\n") and len(raw) < 1 << 20, "TSV header is absent or exceeds 1 MiB")
        fields = next(csv.reader([raw.decode("utf-8-sig")], delimiter="\t"))
        _need(fields and all(field.strip() for field in fields), "Source TSV header has blank fields")
        _need(identity == _fd_identity(stream), "Source TSV identity changed during header inspection")
        return fields, {"path": str(path), "bytes": identity[2], "header_sha256": sha256_bytes(raw),
                        "data_rows_decoded": 0, "columns": len(fields), **measured}


def _nat_phospho_header(spec: dict, aliquots: list[dict], root: Path, guard: Guard) -> dict:
    result = {}
    normal = _normal_pdc_aliquots(aliquots)
    for study, sources in spec.get("phosphosite_sources", {}).items():
        _need(study in NAT_STUDIES, "Unexpected NAT quantitative study header")
        hash_bytes = spec.get("inspect_phosphosite_bytes", False)
        raw_header, raw_id = _first_tsv_row(sources["values"], root, guard, hash_bytes=hash_bytes)
        sample_header, sample_id = _first_tsv_row(sources["samples"], root, guard, hash_bytes=hash_bytes)
        aliases: dict[str, set[tuple[str, str]]] = {}
        for row in normal:
            if row["study"] == study:
                aliases.setdefault(row["aliquot"], set()).add((row["case"], _split(row["split"])))
        selected = Counter()
        selected_cases: dict[str, set[str]] = {}
        ambiguous = 0
        for header in raw_header[1:]:
            matches = {identity for token in _pdc_tokens(header) for identity in aliases.get(token, ())}
            if len(matches) > 1:
                ambiguous += 1
            if len(matches) == 1:
                case, role = matches.pop()
                selected[role] += 1
                selected_cases.setdefault(role, set()).add(case)
        semantic_fields = [field for field in sample_header
                           if re.fullmatch(r"[A-Za-z _./-]{1,60}", field)]
        result[study] = {"matrix_header": raw_id, "sample_header": {**sample_id, "fields": semantic_fields},
                         "first_matrix_field": raw_header[0], "direct_aliquot_match_counts": dict(selected),
                         "direct_case_match_counts": {role: len(cases) for role, cases in selected_cases.items()},
                         "ambiguous_direct_match_columns": ambiguous,
                         "pdc_aliquot_scope": "normal_tissue_only"}
    return result


def _pdc_reuse_metadata(reused, spec: dict) -> dict:
    """Report NAT intake's known PDC path references without copying patient metadata."""
    known_names = {Path(source[role]["path"]).name for source in spec["phosphosite_sources"].values()
                   for role in ("values", "samples")}

    def paths(value):
        if isinstance(value, str) and Path(value).name in known_names and "/" in value:
            yield value
        elif isinstance(value, Mapping):
            for key, item in value.items():
                yield from paths(key)
                yield from paths(item)
        elif isinstance(value, list):
            for item in value:
                yield from paths(item)

    if isinstance(reused, dict):
        entries = []
        for key, value in reused.items():
            entry = {"receipt_key": key if key in NAT_STUDIES or Path(key).name in known_names else None,
                     "value_type": type(value).__name__, "pdc_paths": sorted(set(paths(value)) | set(paths(key)))}
            if key in NAT_STUDIES and isinstance(value, str):
                entry.update(declared_reference=value[:2048], reference_truncated=len(value) > 2048)
            entries.append(entry)
    else:
        entries = [{"value_type": type(value).__name__, "pdc_paths": sorted(set(paths(value)))}
                   for value in reused]
    return {"container": type(reused).__name__, "items": len(reused), "entries": entries}


def inspect_inputs(request: dict, root: Path, guard: Guard) -> dict:
    """Collect header and identity observations without decoding assay values."""
    sources = request["identity_sources"]
    axes, axes_id = _bound_json(sources["axes"], root, guard)
    materials, materials_id = _bound_tsv(sources["materials"], root, guard)
    paired_rows, paired_rows_id = _bound_tsv(sources["paired_rows"], root, guard)
    ext_source = sources.get("external_rows")
    ext_rows, ext_id = _external_donor_rows(ext_source, axes, root, guard)
    pairing, pairing_id = read_nat_pairing(sources["nat_pairing"], root, guard)
    aliquots, aliquot_id = _bound_tsv(sources["nat_aliquots"], root, guard)
    rna_files, rna_id = _bound_tsv(sources["nat_rna_files"], root, guard)
    intake, intake_id = _bound_json(sources["nat_intake"], root, guard)
    report = {"schema": "human_program_input_inspection_v1", "origin": "observed_metadata",
              "assay_values_decoded": 0, "m0_pass": False, "m1_authorized": False,
              "source_identities": [ref for ref in (axes_id, materials_id, paired_rows_id, ext_id,
                  pairing_id, aliquot_id, rna_id, intake_id) if ref], "issues": {},
              "nat_case_counts": {study: dict(Counter(row["split"] for row in pairing if row["study"] == study))
                                  for study in NAT_STUDIES}}
    files = intake["files"]
    _need(isinstance(files, (list, dict)), "Intake source inventory must be a list or object")
    report["nat_intake"] = {"cohorts": sorted(intake["cohorts"]) if isinstance(intake["cohorts"], dict) else [],
                            "file_inventory_type": type(files).__name__, "file_inventory_count": len(files),
                            "first_item_fields": sorted(next(iter(files.values()))) if isinstance(files, dict)
                                                 and files and isinstance(next(iter(files.values())), dict)
                                                 else sorted(files[0]) if isinstance(files, list) and files
                                                 and isinstance(files[0], dict) else [],
                            "container_fields": sorted(intake)}
    report["pdc_specimen_type_counts"] = dict(Counter(row["type"].strip() for row in aliquots))
    reused = intake.get("reused_external_sources", [])
    if isinstance(reused, (dict, list)):
        report["nat_intake"]["reused_sources"] = _pdc_reuse_metadata(reused, request["nat_source_binding"])
    try:
        native, unresolved = _native_populations(axes, materials, paired_rows, ext_rows)
        report["native_populations"] = {role: len(rows) for role, rows in native.items()}
        report["unresolved_native_population"] = unresolved
        nat, aliases = _nat_aliases(pairing, aliquots, rna_files, native)
        report["nat_alias_counts"] = {kind: len(entries) for kind, entries in aliases.items()}
        report["overlaps_resolved_population"] = verify_population(nat, native)
        report["all_alias_populations_certified"] = not any(unresolved.values())
        source_binding = request["nat_source_binding"]
        candidates = _intake_sources(intake, lexical_path(source_binding["raw_root"]), source_binding.get("mirrors", {}))
        report["nat_source_bindings"] = {"rna_missing_cases_by_split": {
            role: sum(any(file["file"] not in candidates for file in row["rna_files"])
                      for row in nat if row["split"] == role) for role in NAT_SPLITS}}
        pdc_bound, pdc_unbound = [], []
        for study in NAT_STUDIES:
            try:
                _nat_public_refs(source_binding, candidates, study, intake)
                pdc_bound.append(study)
            except (ValueError, KeyError):
                pdc_unbound.append(study)
        report["nat_source_bindings"].update(pdc_phosphosite_studies_bound=sorted(pdc_bound),
                                             pdc_phosphosite_studies_unbound=sorted(pdc_unbound))

    except (ValueError, KeyError, TypeError) as exc:
        report["issues"]["identity"] = str(exc)
    try:
        report["nat_phospho_headers"] = _nat_phospho_header(request["nat_source_binding"], aliquots, root, guard)
    except (OSError, ValueError, KeyError) as exc:
        report["issues"]["nat_phospho_headers"] = str(exc)
    report["static_headers"], report["assay_headers"] = {}, {}
    for name, ref in request["static_sources"]["arrays"].items():
        try:
            report["static_headers"][name] = _inspect_array(ref, root, guard,
                                                           hash_bytes=ref.get("inspect_sha256", False))
        except (OSError, ValueError, KeyError) as exc:
            report["issues"]["static_" + name] = str(exc)
    if "fit_cell_permission" in request:
        try:
            report["fit_cell_permission_header"] = _inspect_array(request["fit_cell_permission"], root, guard,
                                                                  hash_bytes=True)
        except (OSError, ValueError, KeyError) as exc:
            report["issues"]["fit_cell_permission"] = str(exc)
    for role, specs in request["training_sources"].items():
        _need(role in ("FIT", "DEV"), "Only exact FIT/DEV entities may be inspected")
        for modality, ref in specs.items():
            _need(Path(ref["path"]).name == f"{role.lower()}_{modality}.npy"
                  and modality in {"rna", "target"}, "Unexpected FIT/DEV independent assay input basename")
            try:
                header = _inspect_array(ref, root, guard, hash_bytes=True)
                _need(header["fields"]["array"]["shape"][0] == len(axes[role.lower() + "_ids"]),
                      "Assay row count differs from its official axis")
                report["assay_headers"][f"{role.lower()}_{modality}"] = header
            except (OSError, ValueError, KeyError) as exc:
                report["issues"][f"{role.lower()}_{modality}"] = str(exc)
    return report


def _canonical_axis(config: dict, root: Path, guard: Guard) -> tuple[list[dict], np.ndarray, np.ndarray, dict]:
    axis, identity = _bound_tsv(config["axis"], root, guard)
    axis.sort(key=lambda row: int(row["col"]))
    count = STATIC_SHAPES["site_context"][0]
    _need(len(axis) == count and all(int(row["col"]) == index for index, row in enumerate(axis)),
          "Full SITE_AXIS columns are incomplete or repeated")
    keys = _named_vector(np.asarray([row["site_key"] for row in axis]), count, "site keys", unique=True)
    parents = _named_vector(np.asarray([row["protein_id"] for row in axis]), count, "parents")
    _need(len(set(parents)) == 9989
          and all(key.rpartition(":")[0] == parent for key, parent in zip(keys, parents)),
          "SITE_AXIS site identifiers and parents disagree")
    global_indices = [int(row["global_site_index"]) for row in axis]
    _need(set(global_indices) == set(range(count)), "SITE_AXIS does not cover the exact ESM mapping index")
    return axis, keys, parents, identity


def _human_taxon(config: dict, parents: np.ndarray, root: Path, guard: Guard) -> dict:
    """Require independent taxon membership for each canonical parent."""
    spec = config["protein_taxon"]
    found: dict[str, set[str]] = {}
    if spec["format"] == "reviewed_human_uniprot_tsv":
        manifest, manifest_identity = _bound_json(config["esm_producer_manifest"], root, guard)
        rows, identity = _bound_tsv(spec, root, guard)
        protein_rows, offset_identity = _bound_tsv(config["esm_proteins"], root, guard)
        root_relative = lexical_path(spec["path"]).relative_to(root)
        declared = Path(manifest["source_paths"]["sequences"])
        residue = manifest["residue_config"]
        _need(spec["path"].endswith("/uniprot_reviewed_human.tsv")
              and tuple(declared.parts[-len(root_relative.parts):]) == tuple(root_relative.parts)
              and residue["sequence_sha256"] == identity["sha256"]
              and residue["layer"] == 33 and residue["dimension"] == 1280
              and residue["shape"] == STATIC_SHAPES["esm2_l33_residues"],
              "ESM producer manifest does not bind the human sequence release")
        by_entry = _row_lookup(rows, "Entry")
        expected = {row["protein_id"]: row for row in protein_rows}
        _need(len(expected) == len(protein_rows) and set(expected) == set(parents.tolist()),
              "ESM protein ownership and the canonical site parent axis disagree")
        for parent, asset in expected.items():
            # This is the original ESM producer's accession-to-sequence rule.
            releases = by_entry.get(parent.split("-", 1)[0], [])
            _need(len(releases) == 1, "A canonical ESM parent lacks a unique reviewed human sequence")
            sequence = _token(releases[0]["Sequence"], "reviewed human UniProt sequence")
            _need(int(asset["length"]) == len(sequence)
                  and asset["seq_sha256"] == sha256_bytes(sequence.encode("ascii")),
                  "ESM protein offset sequence identity differs from the human source")
        return {"sequence_descriptor": identity, "producer_manifest": manifest_identity,
                "protein_offsets": offset_identity, "verified_reviewed_human_proteins": len(expected)}
    if spec["format"] == "tsv":
        rows, identity = _bound_tsv(spec, root, guard)
        for row in rows:
            found.setdefault(row["protein_id"], set()).add(row["taxon_id"])
    else:
        _need(spec["format"] == "uniprot_fasta_gz", "Unrecognized protein taxon source")
        with _open_bound(spec, root, guard) as (stream, identity), gzip.GzipFile(fileobj=stream) as fasta:
            for line in fasta:
                if line.startswith(b">"):
                    header = line.decode("utf-8").strip()
                    tokens = header.split("|", 2)
                    taxon = re.search(r"(?:^| )OX=(\d+)(?: |$)", header)
                    if len(tokens) == 3 and taxon:
                        found.setdefault(tokens[1], set()).add(taxon.group(1))
    _need(all(found.get(parent) == {"9606"} for parent in set(parents.tolist())),
          "Canonical parent taxon is absent or nonhuman")
    return identity


def _kinase_axis(config: dict, axis: list[dict], keys: np.ndarray, root: Path, guard: Guard) -> tuple[np.ndarray, dict]:
    rows, identity = _bound_tsv(config["esm_site_map"], root, guard)
    indexed = {int(row["global_site_index"]): row for row in axis}
    _need(len(rows) == len(keys) and set(indexed) == set(range(len(rows))), "Kinase source axis size differs")
    measured = []
    for index, row in enumerate(rows):
        source = indexed[index]
        _need(int(row["site_index"]) == index and row["protein_id"] == source["protein_id"]
              and int(row["residue_pos"]) + 1 == int(source["position_1based"])
              and row["expected_aa"] == source["expected_aa"], "Kinase original site id/parent/residue axis differs")
        measured.append(source["site_key"])
    return np.asarray(measured), identity


def _static_npz(name: str, spec: dict, keys: np.ndarray, parents: np.ndarray,
                root: Path, guard: Guard, *, external_sites=None) -> tuple[np.ndarray, np.ndarray, dict, dict, dict]:
    field = spec["value_field"]
    expected = tuple(STATIC_SHAPES[name])
    with _open_bound(spec, root, guard) as (stream, identity):
        with np.load(stream, allow_pickle=False) as data:
            values = data[field]
            _need(values.dtype.kind == "f" and values.shape == expected, f"Original {name} field dimensions differ")
            source_axis_id = None
            if "site_field" in spec:
                source_keys = data[spec["site_field"]]
            else:
                _need(external_sites is not None, f"{name} lacks a witnessed source row axis")
                source_keys, source_axis_id = external_sites
            index = _ordered_indices(source_keys, keys, name)
            if "parent_field" in spec:
                _need(np.array_equal(data[spec["parent_field"]][index], parents), f"Original {name} parents differ")
            else:
                _need(all(key.rpartition(":")[0] == parent for key, parent in zip(source_keys[index], parents)),
                      f"Original {name} site-parent mapping differs")
            rule = spec["mask_rule"]
            if rule in {"explicit", "present"}:
                original_mask = data[spec["mask_field"]]
                mask = original_mask
                if mask.dtype.kind != "b":
                    _need(mask.dtype.kind in "iu" and np.isin(mask, (0, 1)).all(),
                          f"Original {name} mask is not Boolean or binary")
                    mask = mask.astype(bool)
                if rule == "present":
                    mask = ~mask
            elif rule == "kinase_site_row_available":
                mask = ~(np.isfinite(values).all(axis=1) & (values != 0).any(axis=1))
                original_mask = mask
            else:
                _need(rule == "nonfinite_nan", f"Missing mask semantics were not declared for {name}")
                mask = np.isnan(values)
                original_mask = mask
            _need(mask.shape in {(len(keys),), (len(keys), 1), values.shape},
                  f"Original {name} mask axis differs")
            if mask.shape == (len(keys), 1):
                mask = mask[:, 0]
            full_mask = mask if mask.ndim == 2 else mask[:, None]
            _need(not np.any(~np.isfinite(values) & ~full_mask), f"{name} has undeclared non-finite cells")
            aligned = np.where(full_mask[index], 0, values[index]).astype("<f4", copy=False)
            mask_meta = {"domain": "site", "shape": list(original_mask.shape), "sha256": _array_sha(original_mask),
                         "missing_values": int(mask.sum()), "source_sha256": identity["sha256"],
                         "rule": rule}
            header = {"fields": {field: {"shape": list(values.shape), "dtype": values.dtype.str}},
                      "layout": "numpy_zip", "mask": mask_meta}
            mapping = {"source_axis_sha256": _array_sha(source_keys), "reindexer_sha256": _array_sha(index),
                       "mask_sha256": mask_meta["sha256"]}
            if source_axis_id:
                mapping["original_row_axis"] = source_axis_id
            return aligned, mask[index], identity, header, mapping


def _static_esm(config: dict, spec: dict, axis: list[dict], keys: np.ndarray, parents: np.ndarray,
                root: Path, guard: Guard) -> tuple[np.ndarray, np.ndarray, dict, dict, dict]:
    proteins, protein_id = _bound_tsv(config["esm_proteins"], root, guard)
    site_map, map_id = _bound_tsv(config["esm_site_map"], root, guard)
    raw_shape = tuple(STATIC_SHAPES["esm2_l33_residues"])
    spans = {}
    cursor = 0
    for row in sorted(proteins, key=lambda row: int(row["row_offset"])):
        parent, offset, length = row["protein_id"], int(row["row_offset"]), int(row["length"])
        _need(parent not in spans and offset == cursor and length > 0, "ESM protein spans overlap or leave a gap")
        spans[parent] = offset, length
        cursor += length
    _need(set(spans) == set(parents.tolist()) and cursor == raw_shape[0], "ESM parent or residue scope differs")
    by_index = {int(row["site_index"]): row for row in site_map}
    _need(len(site_map) == len(by_index) == len(axis) and set(by_index) == set(range(len(axis))),
          "ESM index metadata is incomplete or duplicated")
    positions = np.full(len(axis), -1, dtype="<i8")
    mapped_site_order = np.empty_like(keys)
    for col, site in enumerate(axis):
        global_index = int(site["global_site_index"])
        row = by_index[global_index]
        parent = site["protein_id"]
        _need(row["protein_id"] == parent and row["expected_aa"] == site["expected_aa"],
              "ESM indexed parent or expected residue differs from the canonical axis")
        mapped_site_order[global_index] = keys[col]
        offset, length = spans[parent]
        position = int(row["residue_pos"])
        absolute = int(row["cache_row"])
        match = _bool(row["aa_match"], "ESM aa_match")
        if absolute >= 0:
            _need(0 <= position < length and absolute == offset + position,
                  "ESM residue row is out of its exact protein span")
        if match and absolute >= 0:
            _need(position + 1 == int(site["position_1based"]) and row["residue_aa"] == row["expected_aa"],
                  "ESM matched residue disagrees with the canonical coordinate or amino acid")
            positions[col] = absolute
    mask = positions < 0
    with _open_bound(spec, root, guard) as (stream, identity):
        _need(identity["bytes"] == raw_shape[0] * raw_shape[1] * 2, "ESM cache byte length differs")
        raw = np.memmap(stream, mode="r", dtype="<f2", shape=raw_shape)
        aligned = np.zeros((len(axis), raw_shape[1]), dtype="<f4")
        for start in range(0, len(axis), 8192):
            end = min(start + 8192, len(axis))
            indices = positions[start:end]
            available = indices >= 0
            aligned[start:end][available] = raw[indices[available]]
        # Pool every residue of each full parent, not S0 or detected sites.
        parent_axis = np.unique(parents)
        pool_mean = np.empty((len(parent_axis), raw_shape[1]), dtype="<f4")
        pool_std = np.empty_like(pool_mean)
        for index, name in enumerate(parent_axis):
            offset, length = spans[str(name)]
            full_sequence = np.asarray(raw[offset:offset + length], dtype=np.float32)
            _need(np.isfinite(full_sequence).all(), "Full protein ESM embedding has nonfinite values")
            pool_mean[index] = full_sequence.mean(axis=0)
            pool_std[index] = full_sequence.std(axis=0)
        del raw
    _need(np.isfinite(aligned).all(), "An available ESM residue has nonfinite embedding values")
    mask_meta = {"domain": "site", "shape": list(mask.shape), "sha256": _array_sha(mask),
                 "missing_values": int(mask.sum()), "source_sha256": identity["sha256"],
                 "rule": "negative_cache_row_or_aa_mismatch"}
    header = {"fields": {"residues": {"shape": list(raw_shape), "dtype": "<f2"}},
              "layout": "raw_f16_with_parent_offsets", "mask": mask_meta}
    mapping = {"full_parent_pool_mean_sha256": _array_sha(pool_mean),
               "full_parent_pool_std_sha256": _array_sha(pool_std),
               "full_parent_count": len(parent_axis),
               "full_parent_pool_rule": "all_residues_per_parent_mean_std",
               "source_axis_sha256": _array_sha(mapped_site_order),
               "reindexer_sha256": _array_sha(np.asarray([int(row["global_site_index"]) for row in axis], dtype="<i8")),
               "mask_sha256": mask_meta["sha256"], "missing_parents": 0, "positions_out_of_range": 0,
               "parent_offsets_sha256": protein_id["sha256"], "site_to_residue_sha256": _array_sha(positions),
               "original_site_map": map_id, "original_protein_offsets": protein_id}
    return aligned, mask, identity, header, mapping, {"parent_pool_mean": pool_mean,
                                                    "parent_pool_std": pool_std}


def _pair_geometry(spec: dict, keys: np.ndarray, parents: np.ndarray, root: Path, guard: Guard) -> tuple[dict, dict]:
    with _open_bound(spec["axis"], root, guard) as (stream, axis_identity):
        source_axis = np.load(stream, allow_pickle=False)
    to_canonical = _ordered_indices(keys, source_axis, "S1 pair geometry axis")
    with _open_bound(spec, root, guard) as (stream, identity):
        with np.load(stream, allow_pickle=False) as data:
            a, b, codes = (data[field] for field in ("site_a", "site_b", "site_parent_code"))
            cols, values = data["columns"], data["values"]
    _need(a.dtype.kind in "iu" and b.dtype.kind in "iu" and a.ndim == 1 and b.shape == a.shape
          and np.all((a >= 0) & (a < len(keys))) and np.all((b >= 0) & (b < len(keys)))
          and codes.shape == keys.shape and codes.dtype.kind in "iu" and np.all(codes >= 0)
          and cols.shape == (6,) and cols[4:6].tolist() == ["af_ca_distance_A", "af_ca_missing"]
          and values.shape == (len(a), 6), "Original pair geometry fields differ")
    source_parents = parents[to_canonical]
    anchors = set(zip(codes.tolist(), source_parents.tolist()))
    _need(len(anchors) == len(set(codes.tolist())) == len(set(source_parents.tolist()))
          and np.array_equal(codes[a], codes[b]), "Pair geometry parent assignment differs")
    _need(np.isin(values[:, 5], (0, 1)).all(), "Original pair geometry missingness is not binary")
    have = (values[:, 5] == 0) & (a != b)
    distance = values[have, 4].astype("<f4", copy=False)
    _need(len(distance) and np.isfinite(distance).all() and (distance >= 0).all(),
          "Pair geometry has no verified nonnegative Angstrom edges")
    left, right = to_canonical[a[have]], to_canonical[b[have]]
    pair_keys = (np.minimum(left, right) * len(keys) + np.maximum(left, right)).astype("<i8")
    order = np.argsort(pair_keys, kind="stable")
    pair_keys, distance = pair_keys[order], distance[order]
    same_key = pair_keys[:-1] == pair_keys[1:]
    _need(np.allclose(distance[:-1][same_key], distance[1:][same_key], rtol=0, atol=1e-6),
          "The same site pair has inconsistent physical distances")
    first = np.r_[True, ~same_key]
    return {"geometry_pair_keys": pair_keys[first], "geometry_pair_distances": distance[first]}, {
        "source": identity, "named_axis": axis_identity, "observed_pairs": int(first.sum()),
        "distance_unit": "Angstrom", "unknown_pairs_preserved": True}


def _optional_geometry(config: dict, keys: np.ndarray, parents: np.ndarray, root: Path, guard: Guard) -> tuple[dict, dict]:
    spec = config.get("geometry")
    if spec is None:
        return {}, {}
    if spec.get("format") == "pair_distance_npz":
        return _pair_geometry(spec, keys, parents, root, guard)
    with _open_bound(spec, root, guard) as (stream, identity):
        with np.load(stream, allow_pickle=False) as data:
            declared_keys = data[spec["site_field"]]
            selected = _ordered_indices(keys, declared_keys, "geometry source", exact=False)
            _need(np.array_equal(data[spec["parent_field"]], parents[selected]),
                  "Geometry parent assignments disagree with the canonical axis")
            values = data[spec["xyz_field"]]
            frames = data[spec["frame_field"]]
            _need(values.dtype.kind == "f" and values.shape == (len(selected), 3)
                  and frames.shape == (len(selected),) and frames.dtype.kind == "U"
                  and not np.isinf(values).any(), "Geometry coordinates and frames are malformed")
            present = np.isfinite(values).all(axis=1)
            _need(np.array_equal(present, frames != ""), "Geometry frame availability differs from coordinates")
            output_coords = np.full((len(keys), 3), np.nan, dtype="<f4")
            output_frames = np.full(len(keys), "", dtype=frames.dtype)
            output_coords[selected], output_frames[selected] = values, frames
            return {"xyz": output_coords, "frames": output_frames}, identity


def prepare_static(request: dict, inspection: dict, out: Path, root: Path, guard: Guard, *,
                   execution_id: str, code_sha: str) -> dict:
    """Reindex all original features and write one independent static-only artifact."""
    config = request["static_sources"]
    axis, keys, parents, axis_id = _canonical_axis(config, root, guard)
    taxon = _human_taxon(config, parents, root, guard)
    axes, axes_id = _bound_json(request["identity_sources"]["axes"], root, guard)
    tier_axes, labels = np.asarray(axes["site_keys"]), np.asarray(axes["tier"])
    indices = _ordered_indices(keys, tier_axes, "frozen tier catalogue", exact=False)
    _need(labels.shape == indices.shape and np.isin(labels, ("S0", "S1", "S2", "none")).all(),
          "Official tier metadata differs")
    tier = np.full(len(keys), "UNASSIGNED")
    tier[indices] = np.where(labels == "none", "UNASSIGNED", labels)
    geometry, geometry_id = _optional_geometry(config, keys, parents, root, guard)
    blocks = {"site_keys": keys, "parent_keys": parents, "tier": tier,
              "parent_ids": np.unique(parents, return_inverse=True)[1].astype("<i8"),
              **geometry}
    common = {"origin": "observed_metadata", "execution_id": execution_id, "code_sha256": code_sha}
    site_sha, parent_sha = _array_sha(keys), _array_sha(parents)
    canon = _write_json(out / "canonical_axis.json", {**common, "schema": "human_canonical_axis_receipt_v1",
        "source": axis_id, "taxon_source": taxon, "sites": len(keys), "parents": len(set(parents)),
        "taxon_counts": {"9606": len(keys)}, "duplicate_site_keys": 0, "unmapped_parents": 0,
        "ordered_site_keys_sha256": site_sha, "site_parent_mapping_sha256": parent_sha,
        "tier_source": axes_id, "tier_counts": dict(Counter(tier.tolist()))})
    evidence, assets = [canon], {}
    for name, adapter_field in SITE_FIELDS.items():
        original_spec = config["arrays"][name]
        inspected = inspection["static_headers"][name]
        _need(inspected["path"] == original_spec["path"]
              and ("sha256" not in original_spec or inspected.get("sha256", original_spec["sha256"])
                   == original_spec["sha256"]), "Static inspection byte locator differs")
        spec = {**original_spec, "bytes": inspected["bytes"],
                "sha256": original_spec.get("sha256") or inspected.get("sha256")}
        if name == "esm2_l33_residues":
            values, mask, identity, header, mapping, parent_pool = _static_esm(
                config, spec, axis, keys, parents, root, guard)
            blocks.update(parent_pool)
        else:
            witnessed = _kinase_axis(config, axis, keys, root, guard) if name == "kinase404" else None
            values, mask, identity, header, mapping = _static_npz(name, spec, keys, parents, root, guard,
                                                                external_sites=witnessed)
        blocks[adapter_field], blocks[adapter_field + "_missing"] = values, mask
        header_id = _write_json(out / (name + "_header.json"), {**common,
            "schema": "human_static_header_receipt_v1", "source": identity, **header})
        row_id = _write_json(out / (name + "_rows.json"), {**common,
            "schema": "human_static_row_alignment_receipt_v1", "source": identity,
            "verification_method": "full_ordered_axis_and_parent_mapping",
            "canonical_site_keys_sha256": site_sha, "canonical_parent_mapping_sha256": parent_sha,
            "verified_site_count": len(keys), "verified_parent_count": 9989, "missing_site_keys": 0,
            "duplicate_site_keys": 0, "parent_mismatch_count": 0, "assay_target_values_read": 0, **mapping})
        evidence.extend((header_id, row_id))
        field = "residues" if name == "esm2_l33_residues" else spec["value_field"]
        assets[name] = {"source": identity, "shape": STATIC_SHAPES[name], "field": field,
                        "header_evidence": header_id, "row_alignment_evidence": row_id, "mask": header["mask"]}
    adapter = _write_arrays(out / "static_inputs.npz", blocks)
    receipt = {**common, "schema": "human_input_alignment_receipt_v1",
               "verification_method": "full_human_static_axis_and_headers", "assay_target_values_read": 0,
               "data_scope": "independent_static_no_patient_axis", "checked_at": _time(), "assets": assets,
               "axis_evidence": canon, "adapter_asset": adapter, "geometry_source": geometry_id}
    return {"alignment": _write_json(out / "input_alignment.json", receipt), "evidence": evidence}


def _identity_inputs(request: dict, root: Path, guard: Guard) -> dict:
    refs = request["identity_sources"]
    axes, axes_id = _bound_json(refs["axes"], root, guard)
    materials, material_id = _bound_tsv(refs["materials"], root, guard)
    paired, paired_id = _bound_tsv(refs["paired_rows"], root, guard)
    ext_source = refs.get("external_rows")
    ext_rows, ext_id = _external_donor_rows(ext_source, axes, root, guard)
    pairing, pairing_id = read_nat_pairing(refs["nat_pairing"], root, guard)
    aliquots, aliquot_id = _bound_tsv(refs["nat_aliquots"], root, guard)
    rna_files, rna_id = _bound_tsv(refs["nat_rna_files"], root, guard)
    intake, intake_id = _bound_json(refs["nat_intake"], root, guard)
    native, unresolved = _native_populations(axes, materials, paired, ext_rows)
    if any(unresolved.values()):
        raise SealBlockedError(f"Native donor identity remains unresolved: {unresolved}")
    nat, aliases = _nat_aliases(pairing, aliquots, rna_files, native)
    overlaps = verify_population(nat, native)
    return {"axes": axes, "native": native, "nat": nat, "intake": intake, "aliases": aliases,
            "nat_pairing": pairing_id, "overlaps": overlaps,
            "input_metadata": [ref for ref in (axes_id, material_id, paired_id, ext_id,
                                                pairing_id, aliquot_id, rna_id, intake_id) if ref]}


def _source_identity(path_id: dict, artifact: str, rows: Sequence[dict], modalities: Sequence[str],
                     *, isolated: bool) -> dict:
    return {**path_id, "artifact_id": artifact, "taxon_id": 9606,
            "sample_ids": sorted({row["sample_id"] for row in rows}),
            "donor_ids": sorted({row["donor_id"] for row in rows}),
            "accessions": sorted({row["accession"] for row in rows}),
            "modalities": list(modalities), "physically_isolated": isolated}


def _read_role_rna(ref: dict, root: Path, guard: Guard, count: int, genes: np.ndarray) -> tuple[np.ndarray, dict]:
    with _open_bound(ref, root, guard) as (stream, identity):
        header = _npy_header(stream)
        _need(header["shape"] == [count, len(genes)] and np.dtype(header["dtype"]).kind == "f"
              and not header["has_object_dtype"], "RNA header does not match the reviewed official axes")
        stream.seek(0)
        rna = np.load(stream, allow_pickle=False)
    _need(np.isfinite(rna).all(), "Role-specific RNA matrix has non-finite values")
    return rna, identity


def _permitted_roster(identity: dict, role: str) -> list[dict]:
    rows = identity["native"][role]
    forbidden_rows = [row for split in REFERENCE_ROLES if split != role for row in identity["native"][split]]
    forbidden_rows += [row for row in identity["nat"] if row["split"] in ("NOT_IN_SPLIT", "HISTORICAL_VAL")]
    for column in ("sample_id", "donor_id"):
        _need(not {row[column] for row in rows} & {row[column] for row in forbidden_rows},
              f"{role} numerical input has {column} shared with a protected or different split")
    return rows


def _read_fit_permission(ref: dict, axes: dict, root: Path, guard: Guard) -> tuple[np.ndarray, dict]:
    with _open_bound(ref, root, guard) as (stream, identity):
        with np.load(stream, allow_pickle=False) as data:
            for field, axis in (("fit_rows", "fit_rows"), ("fit_sample_ids", "fit_ids"),
                                ("score_cols", "cols"), ("site_keys", "site_keys")):
                expected = np.asarray(axes[axis])
                _need(np.array_equal(data[field], expected), f"FIT permission {field} axis differs")
            mask = data["cell_mask"]
    _need(mask.shape == (len(axes["fit_ids"]), len(axes["site_keys"])) and mask.dtype.kind == "b",
          "FIT permission cell mask is invalid")
    return mask, identity


def _role_target(ref, dimensions, permission, root, guard):
    with _open_bound(ref, root, guard) as (stream, identity):
        header = _npy_header(stream)
        dtype = np.dtype(header["dtype"])
        _need(header["shape"] == list(dimensions) and dtype.kind == "f" and not header["has_object_dtype"],
              "Target header does not match the reviewed sample/site axes")
        target = np.memmap(stream, mode="r", dtype=dtype, offset=header["data_offset"], shape=dimensions,
                           order="F" if header["fortran_order"] else "C")
        output = np.full(dimensions, np.nan, dtype="<f4")
        if permission is not None:
            mask, permission_identity = permission
            for start in range(0, dimensions[0], 64):
                end = min(start + 64, dimensions[0])
                rows, cols = np.nonzero(mask[start:end])
                values = target[rows + start, cols]
                _need(not np.isinf(values).any(), "Permitted FIT target contains infinity")
                output[rows + start, cols] = values
        else:
            permission_identity = None
            for start in range(0, dimensions[0], 64):
                end = min(start + 64, dimensions[0])
                values = target[start:end]
                _need(not np.isinf(values).any(), "Observed DEV target contains infinity")
                output[start:end] = values
        del target
    observed = np.isfinite(output)
    return output, observed, {**identity, "observed_cells": int(observed.sum()),
                             "fit_cell_permission": permission_identity}


def prepare_isolated_fitdev(request: dict, inspection: dict, identity_inputs: dict, out: Path,
                         root: Path, guard: Guard) -> dict:
    """Copy guarded, already separate assays to role-exclusive adapter NPZs."""
    axes = identity_inputs["axes"]
    genes = _named_vector(np.asarray(axes["genes"]), len(axes["genes"]), "baseline RNA genes", unique=True)
    training = []
    files = []
    prior = []
    manifest, manifest_id = _bound_tsv(request["baseline_asset_manifest"], root, guard)
    baseline_provenance = _row_lookup(manifest, "path")
    grouping = request.get("anchor_metadata")
    anchor_rows, anchor_id = _bound_tsv(grouping, root, guard) if grouping else ([], None)
    anchor_by_sample = _row_lookup(anchor_rows, "sample_id")
    for role in ("FIT", "DEV"):
        rows = _permitted_roster(identity_inputs, role)
        exact = request["training_sources"][role]["rna"]
        header = inspection["assay_headers"][role.lower() + "_rna"]
        _need(header["path"] == exact["path"] and header["bytes"] == exact["bytes"]
              and Path(exact["path"]).name == f"{role.lower()}_rna.npy",
              f"Inspection did not independently bind the canonical {role} RNA matrix")
        catalogue = baseline_provenance.get(exact["path"], [])
        _need(len(catalogue) == 1 and catalogue[0]["role"] == f"{role}_FIT_standardized_RNA"
              and catalogue[0]["sha256"] == header["sha256"] == exact["sha256"]
              and int(catalogue[0]["bytes"]) == exact["bytes"], "RNA coordinate provenance is absent or different")
        rna, previous = _read_role_rna(exact, root, guard, len(rows), genes)
        arrays = {field: np.asarray([row[field] for row in rows])
                  for field in ("sample_id", "donor_id", "study", "accession")}
        if grouping:
            mapped = [anchor_by_sample.get(row["sample_id"], []) for row in rows]
            _need(all(len(choices) == 1 for choices in mapped), "Authoritative anchor metadata has incomplete rows")
            facets = [choices[0] for choices in mapped]
            arrays.update({field: np.asarray([row[field] for row in facets])
                           for field in ("state", "mode", "anchor_group")})
            reference = np.asarray([_bool(row["anchor_reference"], "anchor reference") for row in facets])
            _need(role == "FIT" or not reference.any(), "Non-FIT anchor references are prohibited")
            if "state_pair_reference" in facets[0]:
                arrays["state_pair_reference"] = np.asarray(
                    [_bool(row["state_pair_reference"], "state pair reference") for row in facets])
        else:
            # Current vial metadata carries study/donor but no authoritative
            # per-sample reference/control role. Do not assign one.
            arrays.update(state=np.full(len(rows), "UNRESOLVED"), mode=np.full(len(rows), "tissue"),
                          anchor_group=arrays["study"])
            reference = np.zeros(len(rows), dtype=bool)
        arrays.update(rna=rna, rna_keys=genes, anchor_reference=reference, rna_input_unit=np.asarray("fit_z"))
        modalities = ["RNA"]
        target_provenance = None
        if "fit_cell_permission" in request:
            ptm_keys = _named_vector(np.asarray(axes["site_keys"]), len(axes["site_keys"]), "target site keys", unique=True)
            permission = _read_fit_permission(request["fit_cell_permission"], axes, root, guard) if role == "FIT" else None
            target_ref = request["training_sources"][role]["target"]
            target_header = inspection["assay_headers"][role.lower() + "_target"]
            _need(target_header["path"] == target_ref["path"] and target_header["bytes"] == target_ref["bytes"]
                  and Path(target_ref["path"]).name == f"{role.lower()}_target.npy",
                  f"Inspection did not bind the canonical {role} target matrix")
            catalogue = baseline_provenance.get(target_ref["path"], [])
            _need(len(catalogue) == 1 and catalogue[0]["role"] == f"{role}_targets"
                  and catalogue[0]["sha256"] == target_header["sha256"] == target_ref["sha256"]
                  and int(catalogue[0]["bytes"]) == target_ref["bytes"], "PTM source provenance differs")
            target, mask, target_provenance = _role_target(target_ref,
                (len(rows), len(ptm_keys)), permission, root, guard)
            arrays.update(ptm=target, ptm_mask=mask, ptm_keys=ptm_keys)
            modalities.append("PHOSPHO")
        artifact = f"human_{role.lower()}_inputs"
        destination = out / (role.lower() + "_inputs.npz")
        isolated = _write_arrays(destination, arrays)
        _need(destination.stat().st_nlink == 1 and destination.resolve() != Path(previous["path"]).resolve(),
              "Isolated RNA file aliases its original physical container")
        src = _source_identity(isolated, artifact, rows, modalities, isolated=True)
        prior.append({"role": role, **previous, "rows": len(rows), "target": target_provenance,
                      "ordered_sample_ids_sha256": _array_sha(arrays["sample_id"]),
                      "ordered_donor_ids_sha256": _array_sha(arrays["donor_id"])})
        files.append(src)
        training.append({key: src[key] for key in ("artifact_id", "sample_ids", "donor_ids")} | {"role": role})
    provenance = _write_json(out / "isolation.json", {"schema": "human_program_isolated_fitdev_receipt_v1",
        "origin": "observed_metadata", "sources": prior, "anchor_metadata": anchor_id,
        "official_input_catalogue": manifest_id, "rna_input_unit": "fit_z", "deferred_assay_sources": [],
        "nat_quantitation_included": False, "heldout_assay_values_read": 0, "historical_val_assay_values_read": 0,
        "method": "copy_separate_fit_dev_matrices_with_verified_axes_and_cell_permission", "checked_at": _time()})
    return {"sources": files, "training": training, "isolation_provenance": provenance}


def _intake_sources(intake: dict, raw_root: Path, mirrors: Mapping[str, str]) -> dict[str, dict]:
    """Resolve exact source byte identities from the pinned NAT intake receipt."""
    def descriptors(section):
        if isinstance(section, list):
            for row in section:
                if isinstance(row, dict):
                    if "path" in row:
                        yield row["path"], row
                    else:
                        yield from descriptors(row)
        elif isinstance(section, dict):
            if "path" in section:
                yield section["path"], section
            else:
                for key, value in section.items():
                    if isinstance(value, dict) and key.endswith(".tsv") and (
                            "sha" in value or "sha256" in value):
                        yield value.get("path", key), value
                    elif isinstance(value, (dict, list)):
                        yield from descriptors(value)
                    elif isinstance(value, str) and key.endswith(".tsv") and re.fullmatch(r"[0-9a-f]{64}", value):
                        yield key, {"sha256": value}

    candidates = [*descriptors(intake["files"]), *descriptors(intake.get("reused_external_sources", []))]
    result = {}
    for locator, descriptor in candidates:
        declared_sha = descriptor.get("sha256", descriptor.get("sha"))
        declared = Path(str(locator))
        if not declared.is_absolute():
            _need(".." not in declared.parts, "NAT intake receipt contains a traversing path")
            declared = raw_root / declared
        path = Path(mirrors.get(str(declared), str(declared)))
        filename = path.name
        if not (filename.endswith(".rna_seq.augmented_star_gene_counts.tsv")
                or ".phosphosite.tmt" in filename):
            continue
        if not isinstance(declared_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", declared_sha):
            continue
        entry = {"path": str(path), "sha256": declared_sha}
        size = descriptor.get("bytes", descriptor.get("size"))
        if type(size) is int:
            entry["bytes"] = size
        old = result.setdefault(filename, entry)
        _need(old["sha256"] == entry["sha256"],
              "NAT intake inventory assigns incompatible physical identities to one assay filename")
    return result


def _nat_aliquot_lookup(cases: Sequence[dict], study: str) -> dict[str, dict]:
    aliases = {}
    for case in cases:
        if case["study"] != study:
            continue
        for row in case["phospho_aliquots"]:
            alias = _token(row["aliquot"], "NAT aliquot")
            existing = aliases.setdefault(alias, case)
            _need(existing["sample_id"] == case["sample_id"], "A PDC aliquot aliases multiple NAT cases")
    return aliases


def _phospho_columns(header: list[str], aliases: dict, linkage: dict[str, str]) -> dict[str, list[tuple[int, dict]]]:
    by_role: dict[str, list[tuple[int, dict]]] = {"FIT": [], "DEV": []}
    for ordinal, native in enumerate(header[1:], 1):
        candidates = {token for token in _pdc_tokens(native)}
        candidates.update(linkage[token] for token in tuple(candidates) if token in linkage)
        matches = {aliases[token]["sample_id"]: aliases[token] for token in candidates if token in aliases}
        if len(matches) > 1:
            raise SealBlockedError("A PDC column aliases multiple NAT cases")
        if matches:
            case = next(iter(matches.values()))
            if case["split"] in by_role:
                by_role[case["split"]].append((ordinal, case))
    return by_role


def _pdc_source_identity(item: dict) -> dict:
    path = lexical_path(item["path"])
    digest = _digest(item["sha256"], str(path))
    _need(type(item["bytes"]) is int and item["bytes"] > 0, "PDC source byte count is absent")
    return {"path": str(path), "sha256": digest, "bytes": item["bytes"]}


def _receipt_has_exact_locator(value, locator: str) -> bool:
    if isinstance(value, str):
        return value == locator
    if isinstance(value, Mapping):
        return locator in value or any(_receipt_has_exact_locator(item, locator) for item in value.values())
    if isinstance(value, list):
        return any(_receipt_has_exact_locator(item, locator) for item in value)
    return False


def _nat_public_refs(spec: dict, candidates: dict, study: str, intake: dict) -> tuple[dict, dict]:
    configured = spec["phosphosite_sources"][study]
    values = _pdc_source_identity(configured["values"])
    samples = _pdc_source_identity(configured["samples"])
    path = Path(values["path"])
    basename = spec["phosphosite_names"][study]
    _need(path.name == basename and path.parent.name == study and Path(samples["path"]).parent == path.parent,
          "PDC source path does not match the named study and sample companion")
    direct = candidates.get(basename, {})
    if direct.get("path") == values["path"]:
        _need(direct.get("sha256") == values["sha256"]
              and ("bytes" not in direct or direct["bytes"] == values["bytes"]),
              "Native PDC file receipt and observed source identity disagree")
    else:
        reuse = configured.get("intake_reuse_source_id")
        recorded = intake.get("reused_external_sources")
        _need(isinstance(recorded, dict) and isinstance(reuse, str)
              and re.fullmatch(r"[0-9a-f]{24}", reuse) is not None and recorded.get(study) == reuse,
              "PDC study lacks its exact pinned NAT intake reuse source ID")
        _need(all(_receipt_has_exact_locator(intake, item["path"]) for item in (values, samples)),
              "Pinned NAT intake does not declare both exact original PDC file locators")
    return values, samples


def _require_observed_pdc_source(measured: dict, expected: dict) -> None:
    _need(all(measured.get(key) == value for key, value in expected.items())
          and measured.get("data_rows_decoded") == 0
          and measured.get("verification_method") == "stream_sha256_no_array_decode",
          "PDC source lacks an independent full byte identity observation")


def _nat_linkage(sample_spec: dict, spec: dict, root: Path, guard: Guard) -> tuple[dict[str, str], dict | None]:
    fields = spec.get("linkage_columns")
    if fields is None:
        return {}, None
    rows, identity = _bound_tsv(sample_spec, root, guard)
    mapping = {}
    for row in rows:
        if not row[fields["label"]] or not row[fields["aliquot"]]:
            continue
        label = _token(row[fields["label"]], "PDC source column label")
        aliquot = _token(row[fields["aliquot"]], "PDC source column aliquot")
        existing = mapping.setdefault(label, aliquot)
        _need(existing == aliquot, "PDC label-to-aliquot linkage is ambiguous")
    return mapping, identity


def _copy_numerical_nat_rna(archives: dict, roles: dict, candidates: dict, root: Path, guard: Guard) -> dict:
    provenance = {}
    for role, cases in roles.items():
        archive = archives[role]
        copied = {}
        rows = []
        for case in cases:
            member_names = []
            for row in case["rna_files"]:
                filename = _token(row["file"], "NAT RNA source file")
                _need(Path(filename).name == filename and filename in candidates, "NAT RNA raw file binding is absent")
                if filename not in copied:
                    member = "rna/" + filename
                    with _open_bound(candidates[filename], root, guard) as (source, identity):
                        with archive.open(member, "w", force_zip64=True) as target:
                            for block in iter(lambda: source.read(4 << 20), b""):
                                target.write(block)
                    copied[filename] = {**identity, "archive_member": member}
                member_names.append(copied[filename]["archive_member"])
            rows.append({"sample_id": case["sample_id"], "donor_id": case["donor_id"],
                         "members": sorted(set(member_names))})
        archive.writestr("rna_identity.json", canonical_json({"role": role, "rows": rows}))
        provenance[role] = {"raw_files": list(copied.values()), "cases": len(rows)}
    return provenance


def _copy_numerical_nat_phospho(archives: dict, roles: dict, cases: list[dict], request: dict,
                               inspection: dict, candidates: dict, intake: dict, root: Path, guard: Guard) -> dict:
    spec = request["nat_source_binding"]
    receipts = {}
    for study in NAT_STUDIES:
        values_ref, sample_ref = _nat_public_refs(spec, candidates, study, intake)
        inspected = inspection["nat_phospho_headers"][study]
        observed = inspected["matrix_header"]
        _require_observed_pdc_source(observed, values_ref)
        _require_observed_pdc_source(inspected["sample_header"], sample_ref)
        linkage, linkage_id = _nat_linkage(sample_ref, spec["phosphosite_sources"][study], root, guard)
        aliases = _nat_aliquot_lookup(cases, study)
        with _open_bound(values_ref, root, guard) as (source, identity):
            raw_header = source.readline(1 << 20)
            _need(sha256_bytes(raw_header) == observed["header_sha256"], "NAT mixed PDC matrix header changed")
            stream = io.TextIOWrapper(source, encoding="utf-8", newline="")
            header = next(csv.reader([raw_header.decode("utf-8-sig")], delimiter="\t"))
            selection = _phospho_columns(header, aliases, linkage)
            report = {}
            for role, chosen in selection.items():
                expected = {row["sample_id"] for row in roles[role] if row["study"] == study}
                actual = {row["sample_id"] for _, row in chosen}
                _need(actual == expected,
                      f"{study} {role} PDC matrix aliases cover {len(actual)}/{len(expected)} legal NAT cases")
                report[role] = {"cases": len(actual), "columns": len(chosen)}
            lines = 0
            try:
                with ExitStack() as stack:
                    # ZipFile permits only one writable member per archive.
                    writers = {}
                    for role, chosen in selection.items():
                        member = stack.enter_context(archives[role].open(f"phospho/{study}.tsv", "w", force_zip64=True))
                        text = stack.enter_context(io.TextIOWrapper(member, encoding="utf-8", newline=""))
                        writer = csv.writer(text, delimiter="\t", lineterminator="\n")
                        writer.writerow([header[0], *(header[index] for index, _ in chosen)])
                        writers[role] = writer
                    for row in csv.reader(stream, delimiter="\t"):
                        _need(len(row) == len(header), f"{study} phosphosite row width differs from its header")
                        for role, chosen in selection.items():
                            writers[role].writerow([row[0], *(row[index] for index, _ in chosen)])
                        lines += 1
            finally:
                stream.detach()
        for role, chosen in selection.items():
            rows = [{"column": column + 1, "source_column": index, "sample_id": case["sample_id"],
                     "donor_id": case["donor_id"]} for column, (index, case) in enumerate(chosen)]
            archives[role].writestr(f"phospho/{study}_identity.json", canonical_json({"role": role, "rows": rows}))
        receipts[study] = {**identity, "metadata_linkage": linkage_id, "isolated_by_role": report,
                           "independent_matrix_observation": observed,
                           "independent_sample_observation": inspected["sample_header"],
                           "mixed_source_rows_streamed": lines, "assay_values_converted_to_numeric": 0}
    return receipts


def prepare_isolated_nat(
    request: dict,
    inspection: dict,
    identity_inputs: dict,
    out: Path,
    root: Path,
    guard: Guard,
    *,
    allow_isolated_nat: bool = False,
) -> dict:
    """Physically isolate legacy NAT raw assay bytes only when explicitly opted in."""
    if not allow_isolated_nat:
        raise SealBlockedError(
            "NAT-204 zero-touch policy blocks prepare_isolated_nat() by default "
            "(pass allow_isolated_nat=True explicitly to override)."
        )

    spec = request["nat_source_binding"]
    raw_root = lexical_path(spec["raw_root"])
    candidates = _intake_sources(identity_inputs["intake"], raw_root, spec.get("mirrors", {}))
    cases = identity_inputs["nat"]
    roles = {role: [row for row in cases if row["split"] == role] for role in ("FIT", "DEV")}
    for role, rows in roles.items():
        forbidden = [row for row in cases if row["split"] != role]
        forbidden += [row for other in REFERENCE_ROLES if other != role for row in identity_inputs["native"][other]]
        _need(not {row["donor_id"] for row in rows} & {row["donor_id"] for row in forbidden},
              f"{role} NAT raw archive has donors shared with absent roles")
    results = {role: out / f"nat_{role.lower()}_inputs.zip" for role in roles}
    with ExitStack() as stack:
        archives = {role: stack.enter_context(zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED))
                    for role, path in results.items()}
        phospho = _copy_numerical_nat_phospho(archives, roles, cases, request, inspection, candidates,
                                                identity_inputs["intake"], root, guard)
        rna = _copy_numerical_nat_rna(archives, roles, candidates, root, guard)
    files, training = [], []
    for role, path in results.items():
        _need(path.stat().st_nlink == 1, "An isolated NAT raw archive cannot share a physical inode")
        item = _source_identity(_identity(path), f"nat_{role.lower()}_inputs", roles[role],
                                ["RNA", "PHOSPHO"], isolated=True)
        files.append(item)
        training.append({key: item[key] for key in ("artifact_id", "sample_ids", "donor_ids")} | {"role": role})
    receipt = _write_json(out / "nat_isolation.json", {"schema": "human_program_nat_raw_isolation_receipt_v1",
        "origin": "observed_metadata", "rna_sources": rna, "phosphosite_sources": phospho,
        "normalization_applied": False, "fit_cases": len(roles["FIT"]), "dev_cases": len(roles["DEV"]),
        "isolated_artifact_ids": [item["artifact_id"] for item in files],
        "not_in_split_archive_columns": 0, "historical_val_archive_columns": 0, "checked_at": _time()})
    return {"sources": files, "training": training, "nat_isolation_provenance": receipt}


def _prepare_nat_sources(identity_inputs: dict, request: dict, isolation: dict,
                         root: Path, guard: Guard) -> tuple[list[dict], list[dict]]:
    spec = request["nat_source_binding"]
    source_root = lexical_path(spec["raw_root"])
    _need(is_within(source_root, root), "NAT intake raw root is outside the workspace")
    candidates = _intake_sources(identity_inputs["intake"], source_root, spec.get("mirrors", {}))
    names = spec["phosphosite_names"]
    _need(set(names) == set(NAT_STUDIES)
          and set(isolation["phosphosite_sources"]) == set(names), "NAT phosphosite source locator study set differs")
    for study in names:
        ref, samples = _nat_public_refs(spec, candidates, study, identity_inputs["intake"])
        previous = isolation["phosphosite_sources"][study]
        _need(all(previous.get(key) == value for key, value in ref.items()),
              "The sealed quantitative source differs from the physical isolation input")
        _require_observed_pdc_source(previous["independent_matrix_observation"], ref)
        _require_observed_pdc_source(previous["independent_sample_observation"], samples)
        candidates[names[study]] = ref
    dependencies: dict[str, dict[int, dict]] = {}
    nat_rows = []
    for index, case in enumerate(identity_inputs["nat"]):
        phospho = names[case["study"]]
        rna = sorted({row["file"] for row in case["rna_files"]})
        _need(phospho in candidates and rna and all(name in candidates for name in rna),
              "Pinned NAT intake receipt does not bind all RNA/phosphosite source bytes")
        artifacts = []
        for name in (phospho, *rna):
            artifact = "nat_source_" + sha256_bytes(str(candidates[name]["path"]).encode())[:20]
            dependencies.setdefault(name, {})[index] = case
            artifacts.append(artifact)
        nat_rows.append({key: case[key] for key in ("sample_id", "donor_id", "accession", "taxon_id",
                 "split", "tissue", "condition", "pair_id", "modalities")} | {"artifact_ids": artifacts})
    files = []
    for filename, membership in dependencies.items():
        ref = candidates[filename]
        path, resolved = _path_for_source(ref, root, guard)
        size = resolved.stat().st_size
        _need("bytes" not in ref or ref["bytes"] == size, "NAT receipt source size differs")
        source = {"path": str(path), "sha256": ref["sha256"], "bytes": size}
        modality = "PHOSPHO" if filename in names.values() else "RNA"
        artifact = "nat_source_" + sha256_bytes(source["path"].encode())[:20]
        files.append(_source_identity(source, artifact, list(membership.values()), [modality], isolated=False))
    return nat_rows, files


def write_seal_request(request: dict, identity_inputs: dict, static: dict, isolated: dict,
                       out: Path, root: Path, guard: Guard, *, execution_id: str,
                       code_ref: dict, documents: dict) -> dict:
    """Assemble the independent NAT-only seal request and byte-identity closure."""
    observed = {"origin": "observed_metadata"}
    isolation, isolation_identity = _bound_json(isolated["nat_isolation_provenance"], root, guard)
    _need(isolation["schema"] == "human_program_nat_raw_isolation_receipt_v1"
          and isolation["origin"] == "observed_metadata", "NAT raw isolation provenance differs")
    nat_rows, nat_sources = _prepare_nat_sources(identity_inputs, request, isolation, root, guard)
    aliases = _write_json(out / "aliases.json", {"schema": "human_identity_aliases_v1", **observed,
        "normalization": "exact_utf8_nfc_strip", **identity_inputs["aliases"]})
    nat = _write_json(out / "nat_identity_rows.json", {"schema": "human_identity_rows_v1",
        **observed, "rows": nat_rows})
    references = []
    for role, rows in identity_inputs["native"].items():
        entries = [{key: row[key] for key in ("sample_id", "donor_id", "accession", "taxon_id", "split")}
                   for row in rows]
        filename_role = "history" if role == "HISTORICAL_VAL" else role.lower()
        path = out / (filename_role + "_reference_identities.json")
        ref = _write_json(path, {"schema": "human_identity_rows_v1", **observed, "rows": entries})
        references.append({"population_id": "native_" + role.lower(), "role": role, "expected_rows": len(rows), "file": ref})
    all_sources = nat_sources + isolated["sources"]
    sources = _write_json(out / "source_identities.json", {"schema": "human_source_identities_v1",
        **observed, "files": all_sources})
    training = _write_json(out / "training_entities.json", {"schema": "human_training_entities_v1",
        **observed, "entities": isolated["training"]})
    # Verify both original and prepared files without array decoding in this
    # stage. Isolated RNA decoding belongs to the earlier isolation receipt.
    verified = []
    for item in all_sources:
        with _open_bound(item, root, guard) as (_, source):
            verified.append({"artifact_id": item["artifact_id"], **source})
    metadata_files = [aliases, nat, sources, training, static["alignment"], *static["evidence"],
                      *(ref["file"] for ref in references), *identity_inputs["input_metadata"],
                      isolated["isolation_provenance"], isolation_identity]
    verification = _write_json(out / "source_verification.json", {
        "schema": "human_source_identity_receipt_v1", **observed,
        "verification_method": "stream_sha256_no_array_decode", "arrays_decoded": 0,
        "execution_id": execution_id, "code_sha256": code_ref["sha256"], "checked_at": _time(),
        "files": verified, "metadata_files": metadata_files})
    sealed_roots = [str(lexical_path(path)) for path in request["sealed_roots"]]
    value = {"schema": "shared_program_seal_request_v1", "purpose": "production",
             "seal_name": "NEW_SEALED_VAL", "seal_scope": request["seal_scope"],
             "sealed_at": _time(), "seeds": [1, 2, 3], "workspace_root": str(root),
             "deferred_accessions": request["deferred_accessions"], "sealed_roots": sealed_roots,
             "training_roots": sorted({str(Path(item["path"]).parent) for item in isolated["sources"]}),
             "documents": documents, "code_manifest": code_ref,
             "metadata": {"aliases": aliases, "nat": nat, "references": references, "sources": sources,
                          "training": training, "input_alignment": static["alignment"],
                          "input_alignment_evidence": static["evidence"],
                          "nat_pairing_source": identity_inputs["nat_pairing"], "verification": verification}}
    return _write_json(out / "seal_request.json", value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "prepare-static", "prepare-fitdev", "prepare-seal"))
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inspection", type=Path)
    parser.add_argument("--inspection-sha256")
    parser.add_argument("--static-result", type=Path)
    parser.add_argument("--static-result-sha256")
    parser.add_argument("--rna-result", type=Path)
    parser.add_argument("--rna-result-sha256")
    parser.add_argument("--code-manifest", type=Path)
    parser.add_argument("--code-manifest-sha256")
    parser.add_argument(
        "--allow-isolated-nat",
        action="store_true",
        default=False,
        help="Explicit opt-in to run legacy NAT raw isolation during prepare-fitdev (disabled by default under NAT-204 zero-touch).",
    )

    args = parser.parse_args()
    # The original lock is loaded by the existing inventory controller.
    from .inventory import ROOT, load_guard

    request = json.loads(args.request.read_bytes())
    _need(request["schema"] == "human_program_input_request_v1" and request["taxon_id"] == 9606
          and request["seal_scope"] == "CPTAC_NAT_not_in_split"
          and request["deferred_accessions"] == ["PXD068672", "PXD070680"], "Input request scope differs")
    guard, guard_identity = load_guard()
    _need(guard_identity["sha256"] == request["original_guard_sha256"], "The original guard identity differs")
    out = lexical_path(args.out)
    call_guard(guard.assert_no_val_access, [out], required=True)
    resolved_out = resolve_workspace_path(out, ROOT, strict=False)
    call_guard(guard.assert_no_val_access, [resolved_out], required=True)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    guarded = guard.assert_no_val_access
    execution_id = os.environ.get("GITHUB_RUN_ID", "local")
    if args.command == "inspect":
        report = inspect_inputs(request, ROOT, guarded)
        report.update(guard=guard_identity, checked_at=_time(), execution_id=execution_id)
        identity = _write_json(out / "inspection.json", report)
        summary = {"inspection": identity, "issues": sorted(report["issues"]),
                   "all_alias_populations_certified": report.get("all_alias_populations_certified", False),
                   "static_headers": sorted(report["static_headers"])}
    else:
        def prior(path, digest):
            _need(path is not None and digest is not None, "An independently pinned stage result is required")
            return _bound_json({"path": str(path), "sha256": digest}, ROOT, guarded)
        inspection, _ = prior(args.inspection, args.inspection_sha256)
        _need(inspection["schema"] == "human_program_input_inspection_v1"
              and inspection["guard"] == guard_identity, "Inspection baseline differs")
        if args.command == "prepare-static":
            code_sha = sha256_bytes(Path(__file__).read_bytes())
            result = prepare_static(request, inspection, out, ROOT, guarded, execution_id=execution_id,
                                    code_sha=code_sha)
            summary = {"static_result": _write_json(out / "static_result.json", result)}
        elif args.command == "prepare-fitdev":
            identity_inputs = _identity_inputs(request, ROOT, guarded)
            result = prepare_isolated_fitdev(request, inspection, identity_inputs, out, ROOT, guarded)
            if args.allow_isolated_nat:
                raw_nat = prepare_isolated_nat(
                    request,
                    inspection,
                    identity_inputs,
                    out,
                    ROOT,
                    guarded,
                    allow_isolated_nat=True,
                )
                result["nat_isolation_provenance"] = raw_nat["nat_isolation_provenance"]
                result["sources"].extend(raw_nat["sources"])
                result["training"].extend(raw_nat["training"])
            else:
                result["nat_isolation_provenance"] = None
            summary = {"rna_result": _write_json(out / "rna_result.json", result),
                       "allowed_rows": {item["artifact_id"]: len(item["sample_ids"]) for item in result["training"]}}
        else:
            identity_inputs = _identity_inputs(request, ROOT, guarded)
            static, _ = prior(args.static_result, args.static_result_sha256)
            isolated, _ = prior(args.rna_result, args.rna_result_sha256)
            _, code_ref = prior(args.code_manifest, args.code_manifest_sha256)
            ref = write_seal_request(request, identity_inputs, static, isolated, out, ROOT, guarded,
                                     execution_id=execution_id, code_ref=code_ref, documents=request["documents"])
            summary = {"seal_request": ref, "overlaps": identity_inputs["overlaps"]}
    print(canonical_json({**summary, "m0_pass": False, "m1_authorized": False}).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
