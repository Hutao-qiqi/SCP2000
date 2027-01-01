"""Construct frozen pathway-activity features and human CORUM protein-complex RNA stoichiometry proxies from authenticated reference tables.

Resolves pinned feature standardizers, transcription-factor regulons, UniProt gene mappings, and copy-number-aware complex memberships to compute limiting-subunit and imbalance signals normalized strictly on the training split. These mechanistic priors anchor downstream phosphorylation modeling in curated human signaling and protein-assembly biology."""

from __future__ import annotations

import ast
from collections import Counter
import csv
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import numpy as np

from .inputs import _array_sha, _open_bound, _ordered_indices
from .nat_rna import (
    PORTABLE_MANIFEST as PORTABLE_MANIFEST,
    PORTABLE_SHA256,
    RNA_ASSETS,
    portable_manifest_path,
)
from .prior_assets import (
    CORUM_SOURCE as CORUM_SOURCE,
    corum_accepted_stage_records,
    corum_receipt_ref,
    corum_source,
    corum_stage_record,
)
from .sealing import _need, canonical_json, lexical_path, sha256_bytes
from .study_anchors import ROLES, _mask, _rna_membership, _study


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


PATHWAY_DIM = 305
PATHWAY_FAMILIES = ("holoenzyme", "ligand_rec", "tf_footprint")
PATHWAY_FAMILY_WIDTHS = (18, 32, 255)
PATHWAY_MEMBERS = {
    "feature_standardizer": ("rna_adapter/seed1/feature_standardiser.npz", "f6663ba70311a4269c9c722e328ee9f0b53f9e0fbfcd84db5854df1c730ac2a4"),
    "dorothea": ("rna_adapter/dorothea/dorothea_hs.tsv", "fdfc5928e0b46d8e0b28f77ce71796117234f912cd94eeb8d852ae674fca9d4f"),
}
_TRANS_BYPASS_SHA256 = "aaa64d43a8a6bfd68cceb0e1b04452117754e1af76b165d676df112d3d93d833"
_TRANS_FEATURES_SHA256 = "892c257cd7652cecea13db5d1fa7023527d4cf344365adbe5a25f602cd17d632"
_TRANS_BYPASS_CANDIDATES = (
    Path("experiments/bulk/trans_sample_tower_20261121/code/trans_bypass.py"),
    Path("src/shared_program/references/trans_bypass.py"),
    Path("03_code/common/trans_bypass.py"),
)
_TRANS_FEATURES_REL = Path("experiments/bulk/trans_sample_tower_20261121/code/features.py")
_PARENT_GENE_REL = Path(
    "01_data/01_raw/atlas/reference_atlas/"
    "reference_atlas/gastrointestinal/processed_ready/reference/uniprot_reviewed_human.tsv"
)
_PARENT_GENE_SHA256 = "31222914eaf5a413e3440a43e0a37f906c319f204246b6be8e7f98903b014d33"


def pathway_code_paths(workspace_root: Path | str | None = None) -> dict[str, tuple[Path, str]]:
    """Resolve pinned TransBypass source files dynamically against workspace_root."""
    root = _resolve_workspace_root(workspace_root)
    trans_path = root / _TRANS_BYPASS_CANDIDATES[0]
    for rel in _TRANS_BYPASS_CANDIDATES:
        candidate = root / rel
        if candidate.is_file():
            trans_path = candidate
            break
    return {
        "trans": (trans_path, _TRANS_BYPASS_SHA256),
        "trans_features": (root / _TRANS_FEATURES_REL, _TRANS_FEATURES_SHA256),
    }


def parent_gene_source(workspace_root: Path | str | None = None) -> dict[str, str]:
    """Resolve the pinned reviewed human UniProt table dynamically against workspace_root."""
    root = _resolve_workspace_root(workspace_root)
    return {"path": str(root / _PARENT_GENE_REL), "sha256": _PARENT_GENE_SHA256}


SERVER_ROOT = _resolve_workspace_root()
PATHWAY_CODE = pathway_code_paths(SERVER_ROOT)
PARENT_GENE_SOURCE = parent_gene_source(SERVER_ROOT)


def _ref(path, digest):
    return {"path": str(path), "sha256": digest}


def biological_prior_refs(workspace_root: Path | str | None = None):
    """Exact static host declarations resolved against workspace_root. No model checkpoint or assay source."""
    root = _resolve_workspace_root(workspace_root)
    manifest_path = portable_manifest_path(root)
    members = tuple(_ref(manifest_path.parent / name, digest) for name, digest in PATHWAY_MEMBERS.values())
    code = tuple(_ref(path, digest) for path, digest in pathway_code_paths(root).values())
    relative, digest = RNA_ASSETS["coordinate"]
    return (
        _ref(manifest_path, PORTABLE_SHA256),
        *members,
        *code,
        _ref(manifest_path.parent / relative, digest),
        corum_source(root),
        corum_receipt_ref(root),
        parent_gene_source(root),
    )


@dataclass(frozen=True)
class CorumComplex:
    key: str
    genes: tuple[str, ...]
    columns: tuple[int, ...]
    copy_numbers: tuple[int, ...] | None


def _gene_axis(values):
    genes = np.char.upper(np.asarray(values, dtype=str))
    _need(genes.ndim == 1 and len(genes) > 0 and (np.char.str_len(genes) > 0).all()
          and len(set(genes.tolist())) == len(genes), "Biological priors require a unique canonical RNA gene axis")
    return genes


def _corum_memberships(raw, genes):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t")
    fields = {"complex_id", "organism", "subunits_gene_name", "subunits_stoechiometrie"}
    _need(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames)
          and fields <= set(reader.fieldnames), "The original human CORUM complex table columns differ")
    positions = {gene: i for i, gene in enumerate(genes.tolist())}
    unique, supported, counts = set(), [], Counter()
    for row in reader:
        _need(None not in row and None not in row.values(), "CORUM complex row has an invalid field count")
        key = row["complex_id"].strip()
        _need(key.isdecimal() and key not in unique, "CORUM complex identity is empty, invalid or repeated")
        unique.add(key)
        _need(row["organism"].strip().casefold() in {"human", "homo sapiens", "9606"}, "CORUM source is not the human release")
        raw_members = [gene.strip().upper() for gene in row["subunits_gene_name"].split(";")]
        members = tuple(sorted(set(raw_members) - {""}))
        if len(members) < 2:
            counts["fewer_than_two_named_genes"] += 1
        elif not set(members) <= positions.keys():
            counts["incomplete_rna_gene_axis"] += 1
        else:
            tokens = [token.strip() for token in row["subunits_stoechiometrie"].split(";")]
            explicitly_measured = len(tokens) == len(raw_members) and all(raw_members) and all(
                re.fullmatch(r"[1-9][0-9]*(?:\.0+)?", token) for token in tokens)
            copies = None
            if explicitly_measured:
                by_gene = Counter()
                for gene, token in zip(raw_members, tokens):
                    by_gene[gene] += int(token.partition(".")[0])
                copies = tuple(by_gene[gene] for gene in members)
            counts["curated_copy_number_complexes" if copies else "membership_only_complexes"] += 1
            supported.append(CorumComplex(key, members, tuple(positions[gene] for gene in members), copies))
    counts["source_complexes"] = len(unique)
    counts["rna_axis_complete_complexes"] = len(supported)
    _need(supported, "No complete human CORUM complex maps to the authenticated RNA coordinate")
    return tuple(sorted(supported, key=lambda complex_: int(complex_.key))), dict(counts)


def _complex_rna_features(rna, complexes, gene_mean=None, gene_scale=None):
    """Limiting subunit and imbalance from RNA and curated copy numbers where present."""
    values = np.empty((len(rna), 2 * len(complexes)), dtype=np.float32)
    for column, complex_ in enumerate(complexes):
        member_rna = rna[:, complex_.columns]
        if complex_.copy_numbers is not None:
            _need(gene_mean is not None and gene_scale is not None, "CORUM copy-aware proxies need the frozen RNA coordinate")
            cols = list(complex_.columns)
            log_rna = member_rna.astype(np.float64) * gene_scale[cols] + gene_mean[cols]
            linear = np.maximum(np.exp2(log_rna) - 1.0, 0.0)
            member_rna = np.log2(1.0 + linear / np.asarray(complex_.copy_numbers, dtype=np.float64))
        low, high = member_rna.min(axis=1), member_rna.max(axis=1)
        values[:, 2 * column] = low
        values[:, 2 * column + 1] = high - low
    return values


def _fit_normalizer(values, fit):
    _need(fit.dtype.kind == "b" and fit.ndim == 1 and len(fit) == len(values) and fit.sum() > 1,
          "CORUM normalization requires a bound FIT mask")
    training = values[fit].astype(np.float64)
    mean, scale = training.mean(axis=0), training.std(axis=0)
    active = scale > 1e-7
    _need(active.any() and np.isfinite(mean).all() and np.isfinite(scale).all(),
          "No finite variable CORUM RNA stoichiometry feature on the authorized FIT population")
    return mean.astype(np.float32), np.where(active, scale, 1.0).astype(np.float32), active


def _bound_read(ref, root, layout, guard):
    with _open_bound(ref, root, layout=layout, guard=guard) as (stream, identity):
        return stream.read(), identity


def _pathway_sources(root, layout, guard):
    manifest_path = portable_manifest_path(root)
    raw, manifest_id = _bound_read(_ref(manifest_path, PORTABLE_SHA256), root, layout, guard)
    manifest = json.loads(raw)
    spec = manifest["rna_adapter"]
    _need(spec["schema"] == "s1_frozen_RNA_T2_adapter_v1", "Frozen TransBypass adapter schema differs")
    sources = {"transbypass_manifest": manifest_id}
    members = {}
    for label, (path, digest) in PATHWAY_MEMBERS.items():
        _need(spec["seeds"]["1"][label] == _ref(path, digest) and manifest["package_members"].get(path) == digest,
              f"TransBypass member differs from the published V11 closure: {label}")
        members[label], sources[label] = _bound_read(_ref(manifest_path.parent / path, digest), root, layout, guard)
    for label, (path, digest) in pathway_code_paths(root).items():
        declared = spec["external_code"].get(label)
        _need(
            isinstance(declared, dict)
            and declared.get("sha256") == digest
            and Path(str(declared.get("path", ""))).name == path.name,
            f"TransBypass numerical source identity differs: {label}",
        )
        if not path.is_file():
            raise FileNotFoundError(
                f"Frozen TransBypass source {label!r} not found under workspace {root}: {path}"
            )
        members[label], sources[label] = _bound_read(_ref(path, digest), root, layout, guard)
    relative, digest = RNA_ASSETS["coordinate"]
    _need(spec["coordinate"] == _ref(relative, digest) and manifest["package_members"].get(relative) == digest,
          "CORUM copy-aware RNA coordinate differs from the published V11 closure")
    members["coordinate"], sources["coordinate"] = _bound_read(_ref(manifest_path.parent / relative, digest), root, layout, guard)
    return members, sources


def _class_definition(payload, name):
    module = ast.parse(payload)
    definitions = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name == name]
    _need(len(definitions) == 1, f"The frozen TransBypass numerical class is missing: {name}")
    return definitions[0]


def _full_axis_substrates(payload, parent_keys):
    _need(len(parent_keys) == 133113 and len(set(parent_keys)) == 9989,
          "TF exclusion requires the complete sealed 133113-site and 9989-parent axes")
    entries = {parent.split("-", 1)[0] for parent in parent_keys}
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")), delimiter="\t")
    fields = reader.fieldnames or ()
    names = tuple(field for field in ("Gene Names (primary)", "Gene Names", "Gene Names (synonym)") if field in fields)
    _need("Entry" in fields and names and len(fields) == len(set(fields)),
          "The pinned reviewed human UniProt table does not identify named genes for the sealed parents")
    mapped = {}
    for row in reader:
        _need(None not in row and None not in row.values(), "Pinned reviewed human UniProt row schema differs")
        entry = row["Entry"].strip()
        if entry not in entries:
            continue
        _need(entry not in mapped, "A canonical parent has ambiguous reviewed UniProt gene identities")
        mapped[entry] = {gene.upper() for field in names for gene in row[field].split()}
    covered = {entry for entry in entries if mapped.get(entry)}
    missing = len(entries - covered)
    excluded = set().union(*(mapped[entry] for entry in covered))
    return excluded, {"canonical_site_rows": len(parent_keys), "canonical_parents": len(set(parent_keys)),
                      "reviewed_accessions": len(entries), "unmapped_reviewed_accessions": missing,
                      "alias_policy": "skip_unresolved_accessions_without_synthesizing_gene_names"}


def _safe_tf_footprint_fn(regulons):
    """Exact reproduction of Transform.tf_footprint with zero columns for empty regulons."""
    def strict_tf_footprint(values):
        z_scores = np.asarray(values)
        names, cols = [], []
        for tf_name, targets in regulons.items():
            names.append(f"tf:{tf_name}")
            if not targets or not any(weight for _, weight in targets):
                cols.append(np.zeros(len(z_scores), dtype=np.float32))
            else:
                target_indices = np.asarray([target_idx for target_idx, _ in targets], dtype=np.int64)
                weights = np.asarray([weight for _, weight in targets], dtype=np.float64)
                denom = float(np.abs(weights).sum())
                cols.append((z_scores[:, target_indices] @ weights / denom).astype(np.float32))
        return names, np.stack(cols, axis=1) if cols else np.zeros((len(z_scores), 0), dtype=np.float32)

    return strict_tf_footprint


def _frozen_extractor(sources, genes, full_exclude, fit_rna):
    with np.load(io.BytesIO(sources["feature_standardizer"]), allow_pickle=False) as archive:
        params = {key: archive[key] for key in archive.files}
    standard_genes = _gene_axis(params["genes"])
    order = _ordered_indices(genes, standard_genes, "TransBypass FIT-z gene axis")
    families = tuple(params["families"].tolist())
    _need(len(standard_genes) == 19_938 and families == PATHWAY_FAMILIES
          and params["exclude_from_targets"].shape == (6557,), "The published TransBypass standardizer schema differs")
    means, scales = params["gene_mean"], params["gene_sd"]
    _need(means.shape == scales.shape == standard_genes.shape and np.isfinite(means).all() and (scales > 0).all(),
          "The published TransBypass gene moments are invalid")
    for family, width in zip(families, PATHWAY_FAMILY_WIDTHS):
        mean, scale = params[family + "_mean"], params[family + "_sd"]
        _need(mean.shape == scale.shape == (width,) and np.isfinite(mean).all()
              and np.isfinite(scale).all() and (scale > 0).all(), "A frozen TransBypass output block is invalid")

    transform_class = _class_definition(sources["trans_features"], "Transform")
    transform_class.body = [node for node in transform_class.body if getattr(node, "name", None) != "__init__"]
    source_tree = ast.parse(sources["trans_features"])
    constants = [node for node in source_tree.body if isinstance(node, ast.Assign) and len(node.targets) == 1
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in {"HOLOENZYME", "LIGAND_RECEPTOR"}]
    _need(len(constants) == 2, "The original holoenzyme or ligand/receptor definitions are missing")

    def dorothea_reader(ref):
        _need(ref == "verified_DoRothEA", "Original TF transform requested a different DoRothEA source")
        return SimpleNamespace(open=lambda: io.StringIO(sources["dorothea"].decode("utf-8-sig")))

    feature_class = _class_definition(sources["trans"], "_Features")
    feature_class.body = [node for node in feature_class.body if getattr(node, "name", None) == "__call__"]
    bypass_class = _class_definition(sources["trans"], "TransBypass")
    bypass_class.body = [node for node in bypass_class.body if getattr(node, "name", None) in {"__init__", "features"}]
    namespace = {"np": np, "Path": dorothea_reader}
    pure_code = ast.Module(body=[*constants, transform_class, feature_class, bypass_class], type_ignores=[])
    exec(compile(pure_code, "<SHA-pinned TransBypass features>", "exec"), namespace)

    transform = namespace["Transform"]()
    transform.genes = params["genes"].tolist()
    transform.index = {gene: i for i, gene in enumerate(transform.genes)}
    transform.mu, transform.sd = means, scales
    excluded = set(params["exclude_from_targets"].tolist())
    original = transform._regulons("verified_DoRothEA", excluded, 5)
    strict = {gene.upper() for gene in excluded} | full_exclude
    transform.regulons = {tf: [(index, sign) for index, sign in targets if transform.genes[index].upper() not in strict]
                         for tf, targets in original.items()}
    empty_tf = [tf for tf, targets in transform.regulons.items()
                if not targets or not any(sign for _, sign in targets)]
    # Genuinely empty DoRothEA footprints are masked observations, not reasons
    # to disable all 305 condition-prior dimensions. Avoid indexing into z with
    # an empty float64 array when a regulon has zero surviving targets.
    if empty_tf:
        transform.tf_footprint = _safe_tf_footprint_fn(transform.regulons)
    remaining = [transform.genes[index].upper() for targets in transform.regulons.values() for index, _ in targets]
    remaining_overlap = len(set(remaining) & strict)
    _need(remaining_overlap == 0, "TransBypass TF inputs contain a strictly excluded substrate gene")
    removed = sum(map(len, original.values())) - len(remaining)
    if removed:
        fitted = np.concatenate([transform.tf_footprint(transform.z(fit_rna[first:first + 128, order]))[1]
                                 for first in range(0, len(fit_rna), 128)], axis=0)
        mean, scale = fitted.mean(axis=0), fitted.std(axis=0)
        _need(np.isfinite(mean).all() and np.isfinite(scale).all(), "Updated strict TF FIT moments are nonfinite")
        params["tf_footprint_mean"], params["tf_footprint_sd"] = mean, np.where(scale > 1e-8, scale, 1.0)
    feature_builder = namespace["_Features"]()
    feature_builder.t, feature_builder.s, feature_builder.families = transform, params, families
    bypass = namespace["TransBypass"](SimpleNamespace(arm="joint", rna_clip="none"), features=feature_builder)
    dummy = np.zeros((1, len(genes)), dtype=np.float32)
    names = [getattr(transform, family)(dummy)[0] for family in families]
    axis = tuple(name for block in names for name in block)
    _need(tuple(map(len, names)) == PATHWAY_FAMILY_WIDTHS and len(set(axis)) == PATHWAY_DIM,
          "The original TF, ligand/receptor and holoenzyme pathway axis does not contain 305 authentic features")

    def extract(matrix):
        if not len(matrix):
            return np.empty((0, PATHWAY_DIM), dtype=np.float32)
        return np.concatenate([bypass.features(matrix[first:first + 128, order])
                               for first in range(0, len(matrix), 128)], axis=0)

    evidence = {"archived_excluded_gene_count": len(excluded), "full_axis_substrate_gene_count": len(full_exclude),
                "strict_excluded_gene_count": len(strict), "strict_excluded_gene_sha256": sha256_bytes(canonical_json(sorted(strict))),
                "strict_tf_substrate_overlap": remaining_overlap, "strict_tf_target_edges_removed": removed,
                "strict_tf_target_edges_retained": len(remaining),
                "strict_tf_masked_unsupported_count": len(empty_tf),
                "strict_tf_masked_unsupported_axis": sorted(empty_tf),
                "strict_tf_minimum_retained_targets": min(map(len, transform.regulons.values())),
                "strict_tf_fit_moments_updated": bool(removed), "strict_tf_fit_moments_sha256": sha256_bytes(canonical_json(
                    [_array_sha(params["tf_footprint_mean"]), _array_sha(params["tf_footprint_sd"])]))}
    return extract, axis, evidence


def _production_population(data, verified):
    receipt, manifest, training = (verified[key] for key in ("receipt", "manifest", "training_access"))
    manifest_sha = sha256_bytes(canonical_json(manifest))
    purpose = manifest.get("purpose")
    allow_engineering = (
        purpose == "engineering"
        and os.environ.get("SCP2000_ALLOW_ENGINEERING_SEAL") == "1"
    )
    _need(
        receipt.get("status") == "sealed"
        and receipt.get("m0_pass") is True
        and receipt.get("m1_authorized") is True
        and receipt.get("holdout_eval_authorized") is False
        and receipt.get("seal_manifest_sha256") == manifest_sha
        and (purpose == "production" or allow_engineering),
        "Biological priors require a verified seal receipt with holdout_eval_authorized=False",
    )
    samples, donors, studies = map(tuple, (data.sample_ids, data.donor_ids, data.study_ids))
    count = len(samples)
    _need(count == len(set(samples)) == len(donors) == len(studies)
          and data.rna.shape == (count, len(data.rna_keys)) and data.rna_input_unit == "fit_z",
          "Biological prior RNA must use the authenticated human FIT-z coordinate")
    fit, dev = _mask(data.fit_mask, count), _mask(data.dev_mask, count)
    _need((fit ^ dev).all() and not {donors[i] for i in np.flatnonzero(fit)} & {donors[i] for i in np.flatnonzero(dev)},
          "Biological prior populations overlap across FIT and DEV")
    allowed, _ = _rna_membership(data, training, samples)
    for role, mask in zip(ROLES, (fit, dev)):
        reference = {row["sample_id"]: (row["donor_id"], _study(row)) for row in training["reference_rows"][role]}
        _need(all(samples[i] in allowed[role] and reference.get(samples[i]) == (donors[i], studies[i])
                  for i in np.flatnonzero(mask)), "Biological prior RNA identities differ from their isolated entity")
    return fit, manifest_sha, training


@dataclass(frozen=True)
class PriorRuntime:
    rna_keys: tuple[str, ...]
    seal_manifest_sha256: str
    extractor: Any
    pathway_axis: tuple[str, ...]
    complexes: tuple[CorumComplex, ...]
    corum_mean: np.ndarray
    corum_scale: np.ndarray
    gene_mean: np.ndarray
    gene_scale: np.ndarray
    reference: dict

    def arrays(self, rna):
        matrix = np.asarray(rna, np.float32)
        _need(matrix.ndim == 2 and matrix.shape[1] == len(self.rna_keys) and np.isfinite(matrix).all(),
              "Biological prior transform received a different or nonfinite RNA gene axis")
        pathway = self.extractor(matrix)
        raw = _complex_rna_features(matrix, self.complexes, self.gene_mean, self.gene_scale)
        corum = (raw - self.corum_mean) / self.corum_scale
        _need(pathway.shape == (len(rna), PATHWAY_DIM) and np.isfinite(pathway).all()
              and np.isfinite(corum).all(), "Biological prior features differ from their authenticated dimensions")
        return pathway, corum


def prepare_prior_runtime(data, verified, guard):
    fit, seal_sha, training = _production_population(data, verified)
    root = lexical_path(training["workspace_root"])
    layout = training["workspace_layout"]
    rna = data.rna.detach().cpu().numpy()
    fit_rna = rna[fit]
    _need(len(fit_rna) > 1 and np.isfinite(fit_rna).all(), "Biological prior fitting requires finite authorized FIT RNA")
    genes = _gene_axis(data.rna_keys)
    pathway_sources, identities = _pathway_sources(root, layout, guard)
    parent_map, identities["parent_gene_mapping"] = _bound_read(parent_gene_source(root), root, layout, guard)
    full_substrates, parent_evidence = _full_axis_substrates(parent_map, tuple(data.parent_keys))
    extractor, pathway_axis, pathway_evidence = _frozen_extractor(pathway_sources, genes, full_substrates, fit_rna)
    with np.load(io.BytesIO(pathway_sources["coordinate"]), allow_pickle=False) as coordinate:
        ordered = _ordered_indices(_gene_axis(coordinate["genes"]), genes, "CORUM frozen RNA gene axis")
        gene_mean = np.asarray(coordinate["mean"], dtype=np.float32)[ordered]
        gene_scale = np.asarray(coordinate["scale"], dtype=np.float32)[ordered]
    _need(gene_mean.shape == gene_scale.shape == genes.shape and np.isfinite(gene_mean).all()
          and np.isfinite(gene_scale).all() and (gene_scale > 0).all(), "CORUM frozen RNA gene moments are invalid")
    receipt_ref = corum_receipt_ref(root)
    with _open_bound(
        {"path": receipt_ref["path"]},
        root,
        layout=layout,
        guard=guard,
        require_sha256=False,
    ) as (stream, staging_id):
        staging = stream.read()
    accepted_records = {canonical_json(record): record for record in corum_accepted_stage_records(root)}
    _need(staging in accepted_records, "Staged public CORUM source provenance differs")
    identities["corum_staging_receipt"] = staging_id
    origin = corum_stage_record(root)
    corum, identities["corum"] = _bound_read(corum_source(root), root, layout, guard)
    complexes, coverage = _corum_memberships(corum, genes)
    _need(coverage["source_complexes"] == 5628, "The pinned human CORUM table population differs")
    training_features = _complex_rna_features(fit_rna, complexes, gene_mean, gene_scale)
    mean, scale, active = _fit_normalizer(training_features, np.ones(int(fit.sum()), dtype=bool))
    reference = {"schema": "shared_program_condition_prior_reference_v1", "taxon_id": 9606,
                 "seal_manifest_sha256": seal_sha, "source_assets": identities,
                 "rna_gene_axis_sha256": sha256_bytes(canonical_json(genes.tolist())),
                 "pathway_features": len(pathway_axis), "pathway_axis_sha256": sha256_bytes(canonical_json(pathway_axis)),
                 "pathway_family_counts": dict(sorted(Counter(key.split(":", 1)[0] for key in pathway_axis).items())),
                 "pathway_method": "Archived seed-1 TransBypass.features with full-axis DoRothEA substrate exclusion",
                 "pathway_supervised_weights_opened": 0, "pathway_parameters_refitted": pathway_evidence["strict_tf_fit_moments_updated"],
                 "full_parent_gene_mapping": parent_evidence, "tf_exclusion": pathway_evidence,
                 "corum_features": 2 * len(complexes), "corum_coverage": coverage,
                 "corum_origin": origin["origin"],
                 "corum_order_sha256": sha256_bytes(canonical_json([[item.key, item.genes, item.copy_numbers] for item in complexes])),
                 "corum_features_per_complex": ["limiting_subunit", "maximum_minus_limiting_subunit"],
                 "corum_copy_aware_units": "log2(1 + frozen-reference linear RNA divided by curated subunit copy number)",
                 "corum_membership_only_units": "per-gene FIT-z RNA without copy number adjustment",
                 "corum_quantity": "RNA proxies of relative subunit supply and imbalance",
                 "physical_subunit_copy_number_inferred": False,
                 "corum_fit_variable_columns": int(active.sum()),
                 "corum_fit_moments_sha256": sha256_bytes(canonical_json([_array_sha(mean), _array_sha(scale)])),
                 "fit_normalization_rows": int(fit.sum()),
                 "fit_normalization_population_sha256": sha256_bytes(canonical_json(
                     [data.sample_ids[i] for i in np.flatnonzero(fit)])),
                 "normalization_dev_rows": 0, "labels_used": False}
    reference["sha256"] = sha256_bytes(canonical_json(reference))
    return PriorRuntime(tuple(data.rna_keys), seal_sha, extractor, pathway_axis, complexes, mean, scale,
                        gene_mean, gene_scale, reference)


@dataclass(frozen=True)
class ConditionPriorInputs:
    data: Any
    condition_priors: Any
    condition_prior_runtime: PriorRuntime
    condition_prior_definition: dict
    source_identities: tuple[dict, ...]

    def __getattr__(self, name):
        return getattr(self.data, name)


def bind_condition_priors(data, verified, *, guard, fit_prior=None) -> ConditionPriorInputs:
    """Attach the two real condition feature lanes to the actual RNA row order."""
    import torch

    from .model import ConditionPriors

    if fit_prior is None:
        fit_prior = prepare_prior_runtime(data, verified, guard)
    else:
        _, manifest_sha, _ = _production_population(data, verified)
        _need(isinstance(fit_prior, PriorRuntime) and fit_prior.seal_manifest_sha256 == manifest_sha
              and fit_prior.rna_keys == tuple(data.rna_keys), "Condition prior FIT reference does not match this seal or gene axis")
    pathway, corum = fit_prior.arrays(data.rna.detach().cpu().numpy())
    _need((np.ptp(pathway, axis=0) > 1e-7).any() and (np.ptp(corum, axis=0) > 1e-7).any(),
          "A real condition RNA prior lane has no variation")
    priors = ConditionPriors(pathway=torch.as_tensor(pathway, device=data.rna.device, dtype=data.rna.dtype),
                            corum=torch.as_tensor(corum, device=data.rna.device, dtype=data.rna.dtype))
    definition = {**fit_prior.reference, "reference_sha256": fit_prior.reference["sha256"],
                  "population_sha256": sha256_bytes(canonical_json(list(data.sample_ids))),
                  "pathway_values_sha256": _array_sha(pathway), "corum_values_sha256": _array_sha(corum)}
    definition.pop("sha256")
    definition["sha256"] = sha256_bytes(canonical_json(definition))
    source_ids = (*data.source_identities,
                  *({"source_id": "condition_prior_" + label, "sha256": identity["sha256"], "taxon_id": 9606}
                    for label, identity in fit_prior.reference["source_assets"].items()),
                  {"source_id": "m1_condition_biological_priors", "sha256": definition["sha256"], "taxon_id": 9606})
    _need(len({identity["source_id"] for identity in source_ids}) == len(source_ids), "Condition priors were already attached")
    return ConditionPriorInputs(data, priors, fit_prior, definition, source_ids)
