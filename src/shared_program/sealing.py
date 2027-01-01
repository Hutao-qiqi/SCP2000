"""Enforces metadata-only sealing contracts for human holdout benchmarks without opening
expression, target, checkpoint, or feature matrices. It validates canonical JSON receipts,
SHA-256 pinned identities, workspace path confinement, and recomputed split-membership and
alias checks using the project guard. This protects sealed holdout integrity and prevents
unauthorized data access or leakage during development.
"""
from __future__ import annotations

import csv
from contextvars import ContextVar
from datetime import datetime
import hashlib
import inspect
import io
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Mapping


REQUEST_SCHEMA = "shared_program_seal_request_v1"
RECEIPT_SCHEMA = "shared_program_seal_receipt_v1"
MANIFEST_SCHEMA = "shared_program_seal_manifest_v1"
PRODUCTION_NAME = "NEW_SEALED_VAL"
SEAL_SCOPE = "CPTAC_NAT_not_in_split"
DEFERRED_ACCESSIONS = ("PXD068672", "PXD070680")
NAT_PAIRING_SHA256 = "ccc0b22a958fcd0d226f1f9ce26f02a269284227cdb7c76c81b50d62dedd7d90"
NAT_SPLITS = {"FIT": 113, "DEV": 25, "HISTORICAL_VAL": 38, "NOT_IN_SPLIT": 28}
NAT_TISSUES = {"LUAD": 10, "PDAC": 12, "CCRCC": 6}
NAT_PAIRING_COLUMNS = ("study", "case", "nat_phospho_aliquots", "nat_rna_files", "paired", "split", "sealed")
NAT_STUDY_TISSUES = {"PDC000128": "CCRCC", "PDC000149": "LUAD", "PDC000271": "PDAC"}
STATIC_SHAPES = {"site_context": [133113, 63], "masked_llr": [133113, 7],
                 "kinase404": [133113, 404], "af27": [133113, 27],
                 "esm2_l33_residues": [7103684, 1280]}
REFERENCE_ROLES = ("FIT", "DEV", "HISTORICAL_VAL", "EXT")
MANAGED_LAYOUT_TOP_LEVELS = ("00_planning", "01_data", "experiments")
MAX_METADATA_BYTES = 32 * 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}\Z")
Guard = Callable[[list[str], list[str]], Any] | Callable[[Path], Any]


class SealContractError(ValueError):
    """A required identity, isolation property, or membership check failed."""


class SealBlockedError(SealContractError):
    """Required evidence is absent, refused, or cannot be verified."""


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise SealContractError(message)


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest(value: Any, label: str) -> str:
    _need(isinstance(value, str) and _SHA.fullmatch(value) is not None,
          f"{label} requires a lowercase SHA256")
    return value


def _token(value: Any, label: str) -> str:
    _need(isinstance(value, str), f"{label} requires a string")
    value = unicodedata.normalize("NFC", value).strip()
    _need(bool(value) and not any(c in value for c in "\x00\t\r\n"),
          f"{label} is empty or contains control characters")
    return value


def _timestamp(value: Any, label: str) -> datetime:
    value = _token(value, label)
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SealContractError(f"{label} requires an ISO timestamp") from exc
    _need(stamp.tzinfo is not None, f"{label} requires an explicit timezone")
    return stamp


def lexical_path(value: Any) -> Path:
    value = _token(str(value), "path")
    path = Path(value)
    _need(path.is_absolute() and ".." not in path.parts,
          "Paths must be explicit absolute paths without parent traversal")
    return path


def is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def capture_workspace_layout(root: str | Path) -> dict:
    """Record the canonical directory and its existing managed top-level roots."""
    root = lexical_path(root)

    def directory_identity(path: Path) -> dict:
        resolved = path.resolve(strict=True)
        _need(resolved.is_dir(), f"Workspace layout anchor is not a directory: {path}")
        entry, physical = path.lstat(), resolved.stat()
        target = os.readlink(path) if path.is_symlink() else None
        return {"path": str(path), "resolved": str(resolved), "symlink_target": target,
                "entry_device_inode": [entry.st_dev, entry.st_ino],
                "physical_device_inode": [physical.st_dev, physical.st_ino]}

    return {"root": directory_identity(root),
            "anchors": {name: directory_identity(root / name) for name in MANAGED_LAYOUT_TOP_LEVELS
                        if (root / name).exists() or (root / name).is_symlink()}}


_ACTIVE_TRANSPORT = ContextVar("shared_program_active_transport", default=None)


def resolve_workspace_path(path: str | Path, root: str | Path | None = None, *,
                           layout: Mapping[str, Any] | None = None, strict: bool = True) -> Path:
    """Resolve a workspace path and enforce containment within `root` when `root` or `layout` is bound."""
    candidate = Path(path)
    active_tr = _ACTIVE_TRANSPORT.get()
    if root is not None:
        root_resolved = Path(os.path.abspath(str(root))).resolve(strict=False)
        target = candidate if candidate.is_absolute() else (root_resolved / candidate)
        resolved = target.resolve(strict=strict)
        _need(is_within(resolved, root_resolved), f"Path escapes workspace root {root_resolved}: {path}")
        if layout is not None and isinstance(layout, Mapping):
            layout_root = layout.get("root")
            if isinstance(layout_root, Mapping) and layout_root.get("resolved"):
                layout_root_resolved = Path(str(layout_root["resolved"])).resolve(strict=False)
                _need(
                    is_within(resolved, layout_root_resolved),
                    f"Path escapes workspace layout root {layout_root_resolved}: {path}",
                )
        if active_tr is not None:
            active_tr.authorize_resolution(target, root_resolved, layout, resolved, strict=strict)
            active_tr.check_resolved(target, resolved)
        return resolved
    resolved = Path(os.path.abspath(str(candidate))).resolve(strict=strict)
    if active_tr is not None:
        active_tr.check_resolved(candidate, resolved)
    return resolved


def _guard_accepts_two_args(fn: Callable[..., Any]) -> bool | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
    return positional >= 2


def call_guard(guard: Guard | None, paths: list[Path], *, required: bool) -> None:
    """Invoke the holdout guard callable on candidate paths; fail closed when required and missing."""
    if guard is None:
        if required:
            raise SealBlockedError("Production seal operation requires an active holdout guard callable")
        return None
    if not callable(guard):
        raise SealBlockedError(f"Holdout guard is not callable: {type(guard).__name__}")
    accepts_two = _guard_accepts_two_args(guard)
    if accepts_two is True:
        guard([str(p) for p in paths], [])
        return None
    if accepts_two is False:
        for p in paths:
            guard(Path(p))
        return None
    try:
        guard([str(p) for p in paths], [])
    except TypeError:
        for p in paths:
            guard(Path(p))
    return None


def _read_bytes(path: Path, *, guard: Guard | None, required: bool,
                layout: Mapping[str, Any] | None = None) -> bytes:
    """Read a metadata file after enforcing workspace containment, holdout guard, transport declaration, and size cap."""
    target = Path(path)
    layout_root = layout.get("root") if isinstance(layout, Mapping) else None
    root_val = (layout_root.get("path") or layout_root.get("resolved")) if isinstance(layout_root, Mapping) else None
    if root_val:
        resolved = resolve_workspace_path(target, root_val, layout=layout, strict=False)
    else:
        resolved = target.resolve(strict=False)
    call_guard(guard, [target, resolved], required=required)
    active = _ACTIVE_TRANSPORT.get()
    if active is not None:
        active.require_declared(target)
    try:
        resolved = resolved.resolve(strict=True)
        if root_val:
            root_resolved = Path(os.path.abspath(str(root_val))).resolve(strict=False)
            _need(is_within(resolved, root_resolved), f"Path escapes workspace root {root_resolved}: {path}")
        size = resolved.stat().st_size
        _need(size <= MAX_METADATA_BYTES, f"Metadata exceeds {MAX_METADATA_BYTES} bytes: {path}")
        raw = resolved.read_bytes()
    except SealContractError:
        raise
    except OSError as exc:
        raise SealBlockedError(f"Metadata could not be read: {path}: {exc}") from exc
    _need(len(raw) <= MAX_METADATA_BYTES, f"Metadata exceeds {MAX_METADATA_BYTES} bytes: {path}")
    return raw


def _pinned(ref: Mapping[str, Any], *, guard: Guard | None, required: bool,
            extensions: tuple[str, ...] = (".json", ".tsv"),
            layout: Mapping[str, Any] | None = None) -> tuple[bytes, dict]:
    _need(isinstance(ref, Mapping), "Metadata references must be mappings")
    path = lexical_path(ref.get("path", ""))
    _need(path.suffix.lower() in extensions and path.resolve().suffix.lower() in extensions,
          f"Only explicit metadata/document formats may be opened: {path}")
    expected = _digest(ref.get("sha256"), str(path))
    raw = _read_bytes(path, guard=guard, required=required, layout=layout)
    _need(sha256_bytes(raw) == expected, f"Metadata SHA256 mismatch: {path}")
    if "bytes" in ref:
        _need(type(ref["bytes"]) is int and ref["bytes"] == len(raw),
              f"Metadata byte count mismatch: {path}")
    return raw, {"path": str(path), "sha256": expected, "bytes": len(raw)}


def _json(raw: bytes, label: str) -> dict:
    try:
        value = json.loads(raw)
    except (UnicodeError, ValueError) as exc:
        raise SealContractError(f"Invalid metadata JSON: {label}") from exc
    _need(isinstance(value, dict), f"Metadata JSON must be an object: {label}")
    return value


def _load_json(ref: Mapping[str, Any], **kw: Any) -> tuple[dict, dict]:
    raw, identity = _pinned(ref, extensions=(".json",), **kw)
    return _json(raw, identity["path"]), identity


def _origin(value: Mapping[str, Any], production: bool) -> None:
    expected = "observed_metadata" if production else "engineering_fixture"
    _need(value.get("origin") == expected, f"Metadata origin must be {expected}")


def _aliases(data: dict, production: bool) -> dict[str, dict[str, str]]:
    _need(data.get("schema") == "human_identity_aliases_v1", "Alias schema differs")
    _origin(data, production)
    _need(data.get("normalization") == "exact_utf8_nfc_strip", "Alias normalization must be explicit")
    result = {}
    for kind in ("sample", "donor"):
        entries = data.get(kind)
        _need(isinstance(entries, dict) and bool(entries), f"Missing explicit {kind} aliases")
        normalized: dict[str, str] = {}
        for key, value in entries.items():
            key, value = _token(key, kind), _token(value, kind)
            _need(key not in normalized or normalized[key] == value, f"Ambiguous {kind} alias")
            normalized[key] = value
        resolved = {}
        for key in normalized:
            seen, value = set(), key
            while value in normalized and normalized[value] != value:
                _need(value not in seen, f"Cyclic {kind} alias")
                seen.add(value)
                value = normalized[value]
            resolved[key] = value
        result[kind] = resolved
    return result


def _canonical(value: Any, kind: str, aliases: dict) -> str:
    value = _token(value, kind)
    _need(value in aliases[kind], f"No explicit canonical {kind} alias for {value}")
    return aliases[kind][value]


def _list(value: Any, label: str) -> list:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise SealContractError(f"{label} TSV cells require JSON arrays") from exc
    _need(isinstance(value, list), f"{label} requires a list")
    return value


def _split(value: Any) -> str:
    value = _token(value, "split").upper()
    value = {"VAL": "HISTORICAL_VAL", "HISTORICAL_VAL793": "HISTORICAL_VAL"}.get(value, value)
    _need(value in (*REFERENCE_ROLES, "NOT_IN_SPLIT", "SEALED"), f"Unknown split: {value}")
    return value


def _scope(data: Mapping[str, Any]) -> None:
    _need(data.get("seal_scope") == SEAL_SCOPE and data.get("deferred_accessions") == list(DEFERRED_ACCESSIONS),
          "M0 requires the NAT-only seal scope and both deferred training exclusions")


def _deferred_name(value: str) -> bool:
    return any(accession in value.upper() for accession in DEFERRED_ACCESSIONS)


def _pairing_flag(value: str, label: str) -> bool:
    _need(value in ("True", "False"), f"Invalid NAT pairing {label} flag")
    return value == "True"


def _bind_nat_pairing(raw: bytes, nat: list[dict], *, production: bool) -> None:
    _need(not production or sha256_bytes(raw) == NAT_PAIRING_SHA256, "Observed NAT pairing source SHA256 differs")
    try:
        table = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t")
        _need(table.fieldnames == list(NAT_PAIRING_COLUMNS), "Original NAT pairing columns differ")
        matched = {}
        seen = set()
        for row in table:
            _need(None not in row and all(value is not None for value in row.values()),
                  "Malformed original NAT pairing row")
            tissue = NAT_STUDY_TISSUES.get(row["study"])
            _need(tissue is not None, "Unknown PDC study in original NAT pairing source")
            key = (tissue, _token(row["case"], "NAT pairing case"))
            _need(key not in seen, "Duplicate study/case identity in original NAT pairing source")
            seen.add(key)
            paired = _pairing_flag(row["paired"], "paired")
            historical_sealed = _pairing_flag(row["sealed"], "sealed")
            split = _split(row["split"])
            _need(split in NAT_SPLITS and historical_sealed == (split == "HISTORICAL_VAL"),
                  "Original NAT archived flag must match historical VAL")
            if paired:
                counts = (row["nat_phospho_aliquots"], row["nat_rna_files"])
                _need(all(count.isdecimal() and int(count) > 0 for count in counts),
                      "Paired NAT case is missing an assay source")
                matched[key] = split
    except (UnicodeError, csv.Error) as exc:
        raise SealContractError("Invalid original NAT pairing TSV") from exc
    represented = {(row["tissue"], row["pair_id"]): row["split"] for row in nat}
    _need(len(represented) == len(nat) and represented == matched,
          "Canonical NAT identity rows differ from original pairing study/case and split membership")


_ROW_KEYS = {"sample_id", "donor_id", "accession", "taxon_id", "split", "tissue",
             "modalities", "artifact_ids", "condition", "pair_id"}


def _rows(ref: Mapping[str, Any], aliases: dict, *, production: bool,
          guard: Guard | None, layout: Mapping[str, Any], require_sources: bool = True) -> tuple[list[dict], dict]:
    raw, identity = _pinned(ref, guard=guard, required=production, layout=layout)
    if identity["path"].endswith(".tsv"):
        _need(ref.get("origin") == ("observed_metadata" if production else "engineering_fixture"),
              "TSV metadata requires an explicit origin")
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t"))
    else:
        data = _json(raw, identity["path"])
        _need(data.get("schema") == "human_identity_rows_v1", "Identity row schema differs")
        _origin(data, production)
        rows = data.get("rows")
    _need(isinstance(rows, list) and bool(rows), "Identity metadata must contain rows")
    result, seen = [], set()
    for row in rows:
        _need(isinstance(row, dict) and set(row) <= _ROW_KEYS,
              "Identity rows contain non-metadata or unsupported columns")
        _need(str(row.get("taxon_id")) == "9606", "Only human taxon 9606 is eligible")
        item = {"sample_id": _canonical(row.get("sample_id"), "sample", aliases),
                "donor_id": _canonical(row.get("donor_id"), "donor", aliases),
                "accession": _token(row.get("accession"), "accession"),
                "taxon_id": 9606, "split": _split(row.get("split")),
                "tissue": str(row.get("tissue", "")).upper(),
                "modalities": sorted({_token(x, "modality").upper() for x in
                                      _list(row.get("modalities", []), "modalities")}),
                "artifact_ids": sorted({_token(x, "artifact_id") for x in
                                        _list(row.get("artifact_ids", []), "artifact_ids")}),
                "condition": str(row.get("condition", "")), "pair_id": str(row.get("pair_id", ""))}
        _need(item["sample_id"] not in seen, "Duplicate canonical sample within identity metadata")
        _need(not require_sources or bool(item["artifact_ids"]),
              "Every assay sample needs explicit source artifact identities")
        _need(set(item["modalities"]) <= {"RNA", "PROTEIN", "PHOSPHO"}, "Unknown assay modality")
        seen.add(item["sample_id"])
        result.append(item)
    return sorted(result, key=lambda row: row["sample_id"]), identity


def _source_files(data: dict, aliases: dict, *, production: bool, root: Path) -> dict:
    _need(data.get("schema") == "human_source_identities_v1", "Source identity schema differs")
    _origin(data, production)
    _need(isinstance(data.get("files"), list) and bool(data["files"]), "Missing source identities")
    result, paths = {}, set()
    for source in data["files"]:
        artifact = _token(source.get("artifact_id"), "artifact_id")
        path = lexical_path(source.get("path", ""))
        _need(is_within(path, root), "Source identities must retain the canonical workspace root")
        _need(artifact not in result and str(path) not in paths, "Duplicate source artifact or path")
        _need(str(source.get("taxon_id")) == "9606", "Nonhuman source identity")
        _need(type(source.get("bytes")) is int and source["bytes"] > 0, "Invalid source byte count")
        result[artifact] = {
            "artifact_id": artifact, "path": str(path), "sha256": _digest(source.get("sha256"), artifact),
            "bytes": source["bytes"], "taxon_id": 9606,
            "sample_ids": sorted({_canonical(x, "sample", aliases) for x in _list(source.get("sample_ids"), "sample_ids")}),
            "donor_ids": sorted({_canonical(x, "donor", aliases) for x in _list(source.get("donor_ids"), "donor_ids")}),
            "accessions": sorted({_token(x, "accession") for x in _list(source.get("accessions"), "accessions")}),
            "modalities": sorted({_token(x, "modality").upper() for x in _list(source.get("modalities"), "modalities")}),
            "physically_isolated": source.get("physically_isolated") is True,
        }
        _need(result[artifact]["sample_ids"] and result[artifact]["donor_ids"], "Source row identities are empty")
        paths.add(str(path))
    return result


def _bind_rows(rows: list[dict], sources: dict) -> None:
    for row in rows:
        modes = set()
        for artifact in row["artifact_ids"]:
            _need(artifact in sources, f"Unverified source artifact: {artifact}")
            src = sources[artifact]
            _need(row["sample_id"] in src["sample_ids"] and row["donor_id"] in src["donor_ids"]
                  and row["accession"] in src["accessions"], "Sample identity is absent from its source binding")
            modes.update(src["modalities"])
        _need(set(row["modalities"]) <= modes, "Assay pairing lacks a bound modality source")


def _verification(data: dict, sources: dict, metadata: list[dict], *, production: bool) -> None:
    _need(data.get("schema") == "human_source_identity_receipt_v1", "Missing source verification receipt")
    _origin(data, production)
    _need(data.get("verification_method") == "stream_sha256_no_array_decode"
          and data.get("arrays_decoded") == 0, "Source verification must be a prior byte-identity operation")
    _token(data.get("execution_id"), "source verification execution_id")
    _digest(data.get("code_sha256"), "source verification code_sha256")
    _timestamp(data.get("checked_at"), "source verification checked_at")
    entries = data.get("files")
    _need(isinstance(entries, list), "Source verification has no file identities")
    bound = {entry.get("artifact_id"): entry for entry in entries}
    _need(len(bound) == len(entries) and set(bound) == set(sources), "Source verification coverage differs")
    for key, source in sources.items():
        _need(all(bound[key].get(field) == source[field] for field in ("path", "sha256", "bytes")),
              f"Preverified source identity differs: {key}")
    entries = data.get("metadata_files")
    _need(isinstance(entries, list), "Source verification lacks metadata identity bindings")
    bound_meta = {entry.get("path"): entry for entry in entries}
    _need(len(bound_meta) == len(entries), "Duplicate metadata identity in source verification")
    for identity in metadata:
        _need(identity["path"] in bound_meta and all(bound_meta[identity["path"]].get(k) == identity[k]
              for k in ("path", "sha256", "bytes")), "Source verification does not bind actual metadata bytes")


def _static_alignment(alignment: dict, evidence: dict, *, production: bool,
                      root: Path, sealed_at: str) -> dict:
    """Verify pinned header/mask/full-axis receipts, without opening matrices."""
    _need(alignment.get("schema") == "human_input_alignment_receipt_v1",
          "Full human input alignment receipt is required")
    _origin(alignment, production)
    _need(alignment.get("verification_method") == "full_human_static_axis_and_headers"
          and alignment.get("assay_target_values_read") == 0
          and alignment.get("data_scope") == "independent_static_no_patient_axis",
          "Static alignment must use full-axis metadata/header verification without assay targets")
    execution = _token(alignment.get("execution_id"), "alignment execution_id")
    producer = _digest(alignment.get("code_sha256"), "alignment producer SHA256")
    _need(_timestamp(alignment.get("checked_at"), "alignment checked_at")
          <= _timestamp(sealed_at, "sealed_at"), "Input alignment must precede sealing")
    _need(set(alignment.get("assets", {})) == set(STATIC_SHAPES),
          "All five original static feature assets are required")

    def document(ref: dict, schema: str) -> dict:
        path = str(lexical_path(ref.get("path", "")))
        _need(path in evidence, "Independent static metadata evidence is missing")
        item = evidence[path]
        raw = item.get("raw_utf8", "").encode("utf-8")
        ident = item.get("identity", {})
        _need(ident.get("path") == path and sha256_bytes(raw) == ref.get("sha256") == ident.get("sha256")
              and len(raw) == ident.get("bytes"), "Static evidence raw bytes or SHA differ")
        data = _json(raw, path)
        _need(data.get("schema") == schema, "Independent static evidence schema differs")
        _origin(data, production)
        _need(data.get("execution_id") == execution and data.get("code_sha256") == producer,
              "Static source/header/axis evidence execution identities differ")
        return data

    def source(value: dict) -> dict:
        _need(set(value) == {"path", "sha256", "bytes"},
              "Static source identities cannot carry patient/sample identities")
        path = lexical_path(value.get("path", ""))
        _need(is_within(path, root) and type(value.get("bytes")) is int and value["bytes"] > 0,
              "Static source identity is outside the workspace or incomplete")
        _digest(value.get("sha256"), "static original source SHA256")
        return {key: value[key] for key in ("path", "sha256", "bytes")}

    axis = document(alignment["axis_evidence"], "human_canonical_axis_receipt_v1")
    axis_source = source(axis["source"])
    _need(axis.get("sites") == 133113 and axis.get("parents") == 9989
          and axis.get("taxon_counts") == {"9606": 133113}
          and axis.get("duplicate_site_keys") == 0 and axis.get("unmapped_parents") == 0,
          "Human canonical site/parent axis is incomplete")
    site_sha = _digest(axis.get("ordered_site_keys_sha256"), "canonical ordered site keys")
    parent_sha = _digest(axis.get("site_parent_mapping_sha256"), "canonical site parent mapping")
    original_sources = {}
    expected_evidence = {alignment["axis_evidence"]["path"]}
    for name, shape in STATIC_SHAPES.items():
        asset = alignment["assets"][name]
        original = source(asset["source"])
        _need(asset.get("shape") == shape, f"Original feature shape differs: {name}")
        header = document(asset["header_evidence"], "human_static_header_receipt_v1")
        mapping = document(asset["row_alignment_evidence"], "human_static_row_alignment_receipt_v1")
        expected_evidence.update((asset["header_evidence"]["path"], asset["row_alignment_evidence"]["path"]))
        _need(header.get("source") == original and mapping.get("source") == original,
              f"Static feature evidence does not bind original file identity: {name}")
        field = _token(asset.get("field"), "static feature field")
        measured = header.get("fields", {}).get(field, {})
        _need(measured.get("shape") == shape and measured.get("dtype") in ("float16", "float32", "float64", "<f2", "<f4", "<f8"),
              f"Feature shape must match an independent header receipt: {name}")
        _need(mapping.get("verification_method") == "full_ordered_axis_and_parent_mapping"
              and mapping.get("canonical_site_keys_sha256") == site_sha
              and mapping.get("canonical_parent_mapping_sha256") == parent_sha
              and mapping.get("verified_site_count") == 133113 and mapping.get("verified_parent_count") == 9989
              and mapping.get("missing_site_keys") == 0 and mapping.get("duplicate_site_keys") == 0
              and mapping.get("parent_mismatch_count") == 0 and mapping.get("assay_target_values_read") == 0,
              f"Full-axis/parent alignment is incomplete: {name}")
        _digest(mapping.get("source_axis_sha256"), "source axis SHA256")
        _digest(mapping.get("reindexer_sha256"), "full-axis reindexer SHA256")
        mask = asset.get("mask", {})
        domain_count = {"site": 133113, "parent": 9989, "residue": 7103684}.get(mask.get("domain"))
        _need(domain_count is not None and isinstance(mask.get("shape"), list) and mask["shape"]
              and mask["shape"][0] == domain_count and mask.get("source_sha256") == original["sha256"],
              f"Original missingness mask provenance is absent: {name}")
        _digest(mask.get("sha256"), "original mask array SHA256")
        _need(header.get("mask") == mask and mapping.get("mask_sha256") == mask["sha256"],
              f"Mask identity is not bound by both header and alignment evidence: {name}")
        _need(type(mask.get("missing_values")) is int and mask["missing_values"] >= 0,
              "Mask missing-value count is invalid")
        if name == "esm2_l33_residues":
            _need(measured["dtype"] in ("float16", "<f2") and original["bytes"] == 7103684 * 1280 * 2
                  and header.get("layout") == "raw_f16_with_parent_offsets"
                  and mapping.get("missing_parents") == 0 and mapping.get("positions_out_of_range") == 0,
                  "Original ESM residue file/parent offset coverage differs")
            _digest(mapping.get("parent_offsets_sha256"), "ESM parent offsets SHA256")
            _digest(mapping.get("site_to_residue_sha256"), "ESM site-to-residue SHA256")
        original_sources[name] = original
    _need(set(evidence) == expected_evidence, "Static evidence closure contains missing or unrelated files")
    checks = {"static_inputs_verified": True, "static_sites": 133113, "static_parents": 9989,
              "static_feature_shapes": STATIC_SHAPES, "static_original_sources": original_sources,
              "static_axis_source": axis_source, "static_site_keys_sha256": site_sha,
              "static_parent_mapping_sha256": parent_sha}
    if "adapter_asset" in alignment:
        checks["static_adapter_asset"] = source(alignment["adapter_asset"])
    return checks


def _derive(manifest: dict, nat_pairing_source: bytes) -> tuple[dict, dict, dict]:
    """Recompute membership and scopes from canonical metadata, never verdict flags."""
    _scope(manifest)
    _need("external_rows" not in manifest, "Only CPTAC NAT identity rows may enter this seal")
    _need(_timestamp(manifest["source_verification"]["checked_at"], "source verification checked_at")
          <= _timestamp(manifest["sealed_at"], "sealed_at"), "Source verification must precede sealing")
    production = manifest["purpose"] == "production"
    static_checks = _static_alignment(manifest["input_alignment"], manifest["input_alignment_evidence"],
                                      production=production,
                                      root=lexical_path(manifest["workspace_root"]), sealed_at=manifest["sealed_at"])
    nat, populations = manifest["nat_rows"], manifest["reference_populations"]
    _need(len(nat) == 204, "NAT must contain all 204 paired identity rows")
    counts = {key: sum(row["split"] == key for row in nat) for key in NAT_SPLITS}
    _need(counts == NAT_SPLITS, "NAT split counts differ from 113/25/38/28")
    _need(all(row["accession"] == "CPTAC_NAT" and {"RNA", "PHOSPHO"} <= set(row["modalities"])
              and row["taxon_id"] == 9606 for row in nat), "NAT human paired assay contract differs")
    held = [row for row in nat if row["split"] == "NOT_IN_SPLIT"]
    tissues = {key: sum(row["tissue"] == key for row in held) for key in NAT_TISSUES}
    _need(tissues == NAT_TISSUES and len({row["donor_id"] for row in held}) == 28,
          "NAT sealed donor/tissue population differs from 10/12/6")
    _bind_nat_pairing(nat_pairing_source, nat, production=production)
    samples = {row["sample_id"] for row in held}
    donors = {row["donor_id"] for row in held}
    _need(len(samples) == len(held), "Duplicate sample identity within the NAT holdout")
    _need(set(pop["role"] for pop in populations) == set(REFERENCE_ROLES),
          "Reference identity coverage must include FIT/DEV/HISTORICAL_VAL/EXT")
    ref_by_role = {role: [] for role in REFERENCE_ROLES}
    for pop in populations:
        _need(type(pop["expected_rows"]) is int and len(pop["rows"]) == pop["expected_rows"] and pop["expected_rows"] > 0,
              "Reference population count differs")
        _need(all(row["split"] == pop["role"] and row["taxon_id"] == 9606 for row in pop["rows"]),
              "Reference population role or species differs")
        ref_by_role[pop["role"]].extend(pop["rows"])
    for row in nat:
        if row["split"] in REFERENCE_ROLES:
            ref_by_role[row["split"]].append(row)
    training_roles = ("FIT", "DEV")
    training_rows = {role: {} for role in training_roles}
    for role in training_roles:
        for row in ref_by_role[role]:
            item = {key: row[key] for key in ("sample_id", "donor_id", "accession")}
            previous = training_rows[role].setdefault(row["sample_id"], item)
            _need(previous == item, "Training reference has conflicting canonical sample identity")
    overlaps = {role: {"sample": len(samples & {r["sample_id"] for r in rows}),
                       "donor": len(donors & {r["donor_id"] for r in rows})}
                for role, rows in ref_by_role.items()}
    _need(all(value == 0 for metrics in overlaps.values() for value in metrics.values()),
          "Sealed donor/sample overlaps an existing reference population")
    sources = manifest["source_files"]
    _need(all(src.get("taxon_id") == 9606 for src in sources.values()), "Source species differs")
    _bind_rows(nat, sources)
    protected_artifacts = {key for key, src in sources.items()
                           if samples & set(src["sample_ids"]) or donors & set(src["donor_ids"])}
    deferred_artifacts = {key for key, src in sources.items()
                          if _deferred_name(key) or _deferred_name(src["path"])
                          or any(_deferred_name(accession) for accession in src["accessions"])}
    root = lexical_path(manifest["workspace_root"])
    layout = manifest["workspace_layout"]
    train_roots = [lexical_path(p) for p in manifest["training_roots"]]
    seal_roots = [lexical_path(p) for p in manifest["sealed_roots"]]
    _need(train_roots and seal_roots and all(is_within(p, root) and p != root for p in train_roots + seal_roots),
          "Training/sealed roots must be explicit subdirectories of the canonical workspace")
    _need(not any(is_within(a, b) or is_within(b, a) for a in train_roots for b in seal_roots),
          "Training and sealed directory scopes overlap")
    train_physical = [resolve_workspace_path(p, root, layout=layout, strict=False) for p in train_roots]
    seal_physical = [resolve_workspace_path(p, root, layout=layout, strict=False) for p in seal_roots]
    _need(not any(is_within(a, b) or is_within(b, a) for a in train_physical for b in seal_physical),
          "Training and sealed physical directory scopes overlap")
    allowed = []
    for entity in manifest["training_entities"]:
        key, role = entity["artifact_id"], entity["role"]
        _need(role in ("FIT", "DEV") and key in sources, "Only verified FIT/DEV entities are readable")
        src = sources[key]
        _need(key not in deferred_artifacts, "A deferred PXD accession cannot be a training entity")
        _need(key not in protected_artifacts and src["physically_isolated"],
              "A shared or sealed container cannot be a training entity")
        _need(set(entity["sample_ids"]) == set(src["sample_ids"])
              and set(entity["donor_ids"]) == set(src["donor_ids"]),
              "Training entity narrows a source container instead of physically isolating it")
        permitted = training_rows[role]
        _need(set(src["sample_ids"]) <= set(permitted), "Training entity includes a sample outside its role")
        excluded = [r for other, rows in ref_by_role.items() if other != role for r in rows]
        _need(not set(src["sample_ids"]) & {r["sample_id"] for r in excluded}
              and not set(src["donor_ids"]) & {r["donor_id"] for r in excluded},
              "Training entity overlaps another role, historical validation, or external references")
        _need(set(src["donor_ids"]) == {permitted[s]["donor_id"] for s in src["sample_ids"]},
              "Training entity donor coverage differs")
        _need(set(src["accessions"]) == {permitted[s]["accession"] for s in src["sample_ids"]},
              "Training entity accession coverage differs")
        path = lexical_path(src["path"])
        _need(any(is_within(path, p) for p in train_roots) and not any(is_within(path, p) for p in seal_roots),
              "Training entity path is outside its declared isolated scope")
        resolved = resolve_workspace_path(path, root, layout=layout, strict=False)
        _need(any(is_within(resolved, p) for p in train_physical)
              and not any(is_within(resolved, p) for p in seal_physical) and not _deferred_name(str(resolved)),
              "Training entity resolves outside its declared isolated physical scope")
        allowed.append({**src, "role": role})
    _need(allowed and {item["role"] for item in allowed} == {"FIT", "DEV"},
          "Both FIT and DEV need isolated allowed entities")
    _need(len({e["artifact_id"] for e in allowed}) == len(allowed), "Duplicate training entity")
    masks = {"schema": "shared_program_sealed_masks_v1", "sample_ids": sorted(samples),
             "donor_ids": sorted(donors), "whole_accessions": [], "seal_scope": SEAL_SCOPE,
             "deferred_accessions": list(DEFERRED_ACCESSIONS), "deferred_artifact_ids": sorted(deferred_artifacts),
             "sample_subset_accessions": ["CPTAC_NAT"], "protected_artifact_ids": sorted(protected_artifacts),
             "nat_not_in_split_sample_ids": sorted(r["sample_id"] for r in held)}
    access = {"schema": "shared_program_training_access_v1", "workspace_root": str(root),
              "workspace_layout": layout,
              "training_roots": sorted(map(str, train_roots)), "sealed_roots": sorted(map(str, seal_roots)),
              "allowed_stages": ["M1", "M2", "M3"], "allowed_roles": ["FIT", "DEV"],
              "deferred_accessions": list(DEFERRED_ACCESSIONS),
              "allowed_entities": sorted(allowed, key=lambda e: e["artifact_id"]),
              "reference_rows": {role: [rows[sample] for sample in sorted(rows)]
                                 for role, rows in training_rows.items()},
              "protected_paths": sorted(sources[k]["path"] for k in protected_artifacts | deferred_artifacts),
              "m4_requires_new_explicit_authorization": True}
    checks = {"human_only": True, "taxon_id": 9606, "nat_split_counts": counts,
              "nat_heldout_tissues": tissues, "overlaps": overlaps,
              "seal_scope": SEAL_SCOPE, "deferred_accessions": list(DEFERRED_ACCESSIONS),
              "nat_pairing_source_verified": True, "training_shared_containers": 0,
              "source_identity_bindings_verified": True, "holdout_eval_authorized": False, **static_checks}
    return checks, masks, access


def _seal_metadata(request_path: str | Path, output_dir: str | Path, *,
                   expected_request_sha256: str, expected_documents: Mapping[str, str],
                   guard: Guard | None = None) -> dict:
    """Seal explicit metadata; source numerical files are never opened.

    ``expected_documents`` must come from the reviewed design contract, with
    keys ``design_sha256`` and ``brief_sha256``.  All numerical file identities
    must be bound by ``human_source_identity_receipt_v1`` from a prior job.
    """
    path = lexical_path(request_path)
    raw, request_identity = _pinned({"path": str(path), "sha256": expected_request_sha256},
                                    guard=guard, required=False, extensions=(".json",))
    request = _json(raw, str(path))
    _need(request.get("schema") == REQUEST_SCHEMA, "Seal request schema differs")
    _scope(request)
    production = request.get("purpose") == "production"
    _need(request.get("purpose") in ("production", "engineering_fixture"), "Unknown sealing purpose")
    call_guard(guard, [path], required=production)
    workspace_root = lexical_path(request["workspace_root"])
    layout = capture_workspace_layout(workspace_root)
    resolve_workspace_path(path, workspace_root, layout=layout)
    def check_refs(value: Any) -> None:
        if isinstance(value, dict):
            if "path" in value and "sha256" in value:
                _need(is_within(lexical_path(value["path"]), workspace_root),
                      "Metadata reference is outside the declared workspace")
            for item in value.values():
                check_refs(item)
        elif isinstance(value, list):
            for item in value:
                check_refs(item)
    check_refs(request)
    _token(request.get("seal_name"), "seal_name")
    _need(request.get("seal_name") == PRODUCTION_NAME if production
          else request.get("seal_name") != PRODUCTION_NAME, "Engineering fixtures cannot use the production seal name")
    _need(request.get("seeds") == [1, 2, 3], "Only seeds 1/2/3 are authorized")
    _timestamp(request.get("sealed_at"), "sealed_at")
    identities = {}
    documents = request["documents"]
    _need(isinstance(documents, Mapping) and "design" in documents, "Seal request requires a reviewed design document")
    for key in ("design", "brief"):
        if key == "brief" and not documents.get(key):
            continue
        _, ident = _pinned(documents[key], guard=guard, required=production,
                           extensions=(".md",), layout=layout)
        expected = _digest(expected_documents.get(key + "_sha256"), key)
        _need(ident["sha256"] == expected, f"Reviewed {key} identity differs")
        identities[key + "_sha256"] = expected
    code, code_id = _load_json(request["code_manifest"], guard=guard, required=production, layout=layout)
    _need(code.get("schema") == "shared_program_source_manifest_v1" and code.get("files"),
          "A pinned tested-source manifest is required")
    _need(isinstance(code["files"], list), "Tested-source manifest files must be a list")
    code_paths = []
    for item in code["files"]:
        code_paths.append(_token(item.get("path"), "source code path"))
        _digest(item.get("sha256"), "source code SHA256")
    _need(len(code_paths) == len(set(code_paths)), "Duplicate tested-source manifest path")
    identities["code_sha256"] = code_id["sha256"]
    identities["sealed_by_code_sha256"] = code_id["sha256"]
    identities["input_manifest_sha256"] = request_identity["sha256"]
    identities["workspace_layout_sha256"] = sha256_bytes(canonical_json(layout))
    meta = request["metadata"]
    _need("external" not in meta, "Only CPTAC NAT identity rows may enter this seal")
    aliases_data, alias_id = _load_json(meta["aliases"], guard=guard, required=production, layout=layout)
    aliases = _aliases(aliases_data, production)
    metadata_ids = [alias_id]
    _need(not production or meta["nat_pairing_source"].get("sha256") == NAT_PAIRING_SHA256,
          "Observed NAT pairing source SHA256 differs")
    pairing_raw, pairing_id = _pinned(meta["nat_pairing_source"], guard=guard, required=production,
                                     extensions=(".tsv",), layout=layout)
    metadata_ids.append(pairing_id)
    identities["nat_pairing_source_sha256"] = pairing_id["sha256"]
    nat, ident = _rows(meta["nat"], aliases, production=production, guard=guard, layout=layout)
    _need(all(_canonical(row["pair_id"], "donor", aliases) == row["donor_id"] for row in nat),
          "Original NAT donor case aliases disagree with canonical donors")
    metadata_ids.append(ident)
    populations = []
    for item in meta["references"]:
        role = _split(item["role"])
        rows, ident = _rows(item["file"], aliases, production=production, guard=guard,
                            layout=layout, require_sources=False)
        populations.append({"population_id": _token(item["population_id"], "population_id"),
                            "role": role, "expected_rows": item["expected_rows"], "rows": rows})
        metadata_ids.append(ident)
    _need(len({p["population_id"] for p in populations}) == len(populations), "Duplicate reference population")
    source_data, ident = _load_json(meta["sources"], guard=guard, required=production, layout=layout)
    metadata_ids.append(ident)
    sources = _source_files(source_data, aliases, production=production, root=lexical_path(request["workspace_root"]))
    training_data, ident = _load_json(meta["training"], guard=guard, required=production, layout=layout)
    metadata_ids.append(ident)
    _need(training_data.get("schema") == "human_training_entities_v1", "Training entity schema differs")
    _origin(training_data, production)
    entities = []
    for item in training_data.get("entities", []):
        entities.append({"artifact_id": _token(item["artifact_id"], "artifact_id"), "role": _split(item["role"]),
                         "sample_ids": sorted({_canonical(s, "sample", aliases) for s in item["sample_ids"]}),
                         "donor_ids": sorted({_canonical(s, "donor", aliases) for s in item["donor_ids"]})})
    alignment_raw, alignment_id = _pinned(meta["input_alignment"], guard=guard, required=production,
                                          extensions=(".json",), layout=layout)
    alignment = _json(alignment_raw, alignment_id["path"])
    metadata_ids.append(alignment_id)
    evidence = {}
    alignment_refs = [alignment["axis_evidence"]]
    for asset in alignment["assets"].values():
        alignment_refs.extend((asset["header_evidence"], asset["row_alignment_evidence"]))
    for ref in alignment_refs:
        _need(is_within(lexical_path(ref["path"]), workspace_root), "Static metadata is outside the workspace")
        evidence_raw, evidence_id = _pinned(ref, guard=guard, required=production,
                                            extensions=(".json",), layout=layout)
        _need(evidence_id["path"] not in evidence, "Each static evidence file must have one explicit role")
        evidence[evidence_id["path"]] = {"identity": evidence_id, "raw_utf8": evidence_raw.decode("utf-8")}
        metadata_ids.append(evidence_id)
    identities["input_alignment_sha256"] = alignment_id["sha256"]
    verification_raw, verification_id = _pinned(meta["verification"], guard=guard,
                                               required=production, extensions=(".json",), layout=layout)
    verified = _json(verification_raw, verification_id["path"])
    _verification(verified, sources, metadata_ids, production=production)
    manifest = {"schema": MANIFEST_SCHEMA, "seal_name": request["seal_name"],
                "purpose": request["purpose"], "sealed_at": request["sealed_at"], "seeds": [1, 2, 3],
                "seal_scope": SEAL_SCOPE, "deferred_accessions": list(DEFERRED_ACCESSIONS),
                **identities, "workspace_root": request["workspace_root"], "workspace_layout": layout,
                "training_roots": request["training_roots"], "sealed_roots": request["sealed_roots"],
                "nat_rows": nat, "nat_pairing_source_identity": pairing_id, "reference_populations": populations,
                "input_alignment": alignment, "input_alignment_evidence": evidence,
                "input_alignment_identity": alignment_id,
                "source_files": sources, "training_entities": entities,
                "input_metadata": sorted(metadata_ids, key=lambda x: x["path"]),
                "source_verification_identity": verification_id,
                "source_verification": verified, "source_identity_method": "pinned_external_byte_identity_receipt"}
    checks, masks, access = _derive(manifest, pairing_raw)
    payloads = {"input_manifest": raw, "manifest": canonical_json(manifest),
                "masks": canonical_json(masks), "training_access": canonical_json(access),
                "source_verification": verification_raw, "input_alignment": alignment_raw,
                "nat_pairing_source": pairing_raw,
                "input_alignment_evidence": canonical_json(evidence)}
    artifacts = {key: {"path": key + (".tsv" if key == "nat_pairing_source" else ".json"),
                       "sha256": sha256_bytes(value), "bytes": len(value)}
                 for key, value in payloads.items()}
    receipt = {"schema": RECEIPT_SCHEMA, "seal_name": request["seal_name"],
               "seal_scope": SEAL_SCOPE, "deferred_accessions": list(DEFERRED_ACCESSIONS),
               "workspace_layout": layout,
               "status": "sealed" if production else "engineering_fixture",
               "m0_pass": production, "m1_authorized": production, "sealed": True,
               "holdout_eval_authorized": False, **identities,
               "seal_manifest_sha256": artifacts["manifest"]["sha256"],
               "checks": checks, "artifacts": artifacts,
               "source_verification_identity": verification_id,
               "numerical_files_opened_by_sealer": 0, "historical_or_sealed_arrays_decoded": 0}
    receipt_raw = canonical_json(receipt)
    destination = lexical_path(output_dir)
    resolved_destination = resolve_workspace_path(destination, workspace_root, layout=layout, strict=False)
    call_guard(guard, [destination, resolved_destination], required=production)
    try:
        resolved_destination.mkdir(parents=True, exist_ok=False)
        for key, value in payloads.items():
            with (resolved_destination / artifacts[key]["path"]).open("xb") as stream:
                stream.write(value)
        with (resolved_destination / "receipt.json").open("xb") as stream:
            stream.write(receipt_raw)
        receipt_sha = sha256_bytes(receipt_raw)
        with (resolved_destination / "receipt.sha256").open("x", encoding="ascii") as stream:
            stream.write(receipt_sha + "  receipt.json\n")
    except OSError as exc:
        raise SealBlockedError(f"Exclusive seal publication failed; existing output was not overwritten: {exc}") from exc
    return {"receipt": receipt, "receipt_sha256": receipt_sha, "bundle_dir": str(destination)}


def seal_metadata(request_path: str | Path, output_dir: str | Path, *,
                  expected_request_sha256: str, expected_documents: Mapping[str, str],
                  guard: Guard | None = None) -> dict:
    """Create an exclusive metadata seal; missing evidence leaves M0 blocked.

    Request schema ``shared_program_seal_request_v1`` names SHA-pinned design,
    brief, source-code manifest and metadata files: aliases, NAT identity rows
    bound to the original NAT pairing TSV by study and case, complete reference
    populations for four roles, source identities, isolated training entities,
    full static alignment with independent evidence, and a prior verification
    receipt. Deferred accessions are training exclusions. JSON identity files use
    ``human_identity_rows_v1``. TSV identity cells for modalities/artifact_ids
    contain JSON lists. See ``test_sealing_and_paths.py`` for an engineering-only example.
    """
    try:
        return _seal_metadata(request_path, output_dir,
                              expected_request_sha256=expected_request_sha256,
                              expected_documents=expected_documents, guard=guard)
    except (KeyError, TypeError, AttributeError) as exc:
        raise SealBlockedError(f"Required sealing metadata is incomplete or malformed: {exc}") from exc


def verify_seal_bundle(bundle_dir: str | Path, expected_receipt_sha256: str = "", *,
                       require_production: bool = True, guard: Guard | None = None) -> dict:
    """Verify a seal bundle's receipt digest, artifact SHA-256 hashes, and production holdout lock."""
    directory = Path(os.path.abspath(str(bundle_dir)))
    directory_resolved = directory.resolve()
    req_guard = bool(require_production)
    receipt_path = directory / "receipt.json"
    _need(
        is_within(receipt_path.resolve(), directory_resolved),
        "Seal receipt path escapes bundle directory",
    )
    receipt_raw = _read_bytes(receipt_path, guard=guard, required=req_guard)
    expected_sha = _digest(expected_receipt_sha256, "seal receipt")
    _need(
        sha256_bytes(receipt_raw) == expected_sha,
        "Seal bundle receipt SHA256 differs from expected digest",
    )
    receipt = _json(receipt_raw, "receipt")
    artifacts = receipt.get("artifacts") or {}
    _need(isinstance(artifacts, Mapping), "Seal receipt artifacts must be a mapping")

    def artifact(key: str, default: str) -> tuple[Any, bytes]:
        entry = artifacts.get(key)
        _need(isinstance(entry, Mapping), f"Seal receipt missing artifact entry for {key}")
        name = entry.get("path") or default
        _need(isinstance(name, str) and bool(name.strip()), f"Seal artifact path missing for {key}")
        artifact_path = directory / name
        _need(
            is_within(artifact_path.resolve(), directory_resolved),
            f"Seal artifact path escapes bundle directory for {key}: {name}",
        )
        raw = _read_bytes(artifact_path, guard=guard, required=req_guard)
        expected_art_sha = _digest(entry.get("sha256"), f"seal artifact {key}")
        _need(
            sha256_bytes(raw) == expected_art_sha,
            f"Seal artifact SHA256 mismatch for {key} ({name})",
        )
        parsed = raw if str(name).endswith(".tsv") else _json(raw, key)
        return parsed, raw

    manifest, manifest_raw = artifact("manifest", "manifest.json")
    masks, _ = artifact("masks", "masks.json")
    access, _ = artifact("training_access", "training_access.json")
    manifest_sha = sha256_bytes(manifest_raw)
    seal_manifest_sha = receipt.get("seal_manifest_sha256")
    if require_production or seal_manifest_sha is not None:
        _need(
            _digest(seal_manifest_sha, "seal receipt manifest") == manifest_sha,
            "Seal receipt manifest SHA256 mismatch",
        )
    if require_production:
        _need(
            receipt.get("status") == "sealed"
            and receipt.get("m0_pass") is True
            and receipt.get("m1_authorized") is True
            and receipt.get("holdout_eval_authorized") is False
            and isinstance(manifest, Mapping)
            and manifest.get("purpose") == "production",
            "Production seal bundle verification failed (unsealed, holdout_eval_authorized!=False, or non-production purpose)",
        )
    return {"receipt": receipt, "manifest": manifest, "masks": masks, "training_access": access}
