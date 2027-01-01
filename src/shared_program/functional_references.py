"""Load read-only frozen reference predictors and retrieval scorers for evaluation.

Validates canonical workspace paths, holdout guards, manifest memberships, and
SHA-256 digests before loading archived protein abundance baselines and the
nearest-neighbor residual retrieval kernel. Provides runtime wrappers that
enforce immutable reference outputs, ensuring downstream comparisons of human
phosphosite predictions against baseline protein and retrieval controls remain
reproducible and tamper-evident.
"""
from __future__ import annotations
import ast
import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from .audit import canonical_sha256
from .functional_metrics import TaskBlocked, identity_of_array
from .sealing import call_guard, is_within, resolve_workspace_path


def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


def _resolve_intermediates_root(base: Path, default_rel: str = "experiments/expert_runs") -> Path:
    raw = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if not raw:
        return base / default_rel
    candidate = Path(raw).expanduser()
    if ".." in candidate.parts:
        return base / default_rel
    base_res = base.resolve(strict=False)
    if candidate.is_absolute():
        if is_within(candidate, base) and is_within(candidate.resolve(strict=False), base_res):
            return candidate
        return base / default_rel
    joined = base / candidate
    if is_within(joined, base) and is_within(joined.resolve(strict=False), base_res):
        return joined
    return base / default_rel


def _resolve_nir_kernel(workspace: Path) -> Path:
    override = os.environ.get("SCP2000_NIR_KERNEL_PATH", "").strip()
    if override:
        candidate = Path(override).expanduser()
        return candidate if candidate.is_absolute() else (workspace / candidate)
    canonical = workspace / "reference/nir/calibrate.py"
    legacy = workspace / "03_code/baselines_v4split_vma_20261118/bl4/vendor_d/calibrate.py"
    if canonical.is_file():
        return canonical
    if legacy.is_file():
        return legacy
    return canonical


WORKSPACE = _scp2000_raw_cohorts_root()
PORTABLE_MANIFEST = (
    _resolve_intermediates_root(WORKSPACE)
    / "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/BUNDLE.json"
)
PORTABLE_SHA256 = "f68eecadd808ac84ad5c9c70e2e34bcdf04735a606b47eee40708fa39f556595"
FROZEN_TEACHER_FUNCTIONS_SHA256 = "5f533bee89d058c4b20ed8b6986a1612e1aeed6f1cf144553c24b7c97827d554"
NIR_KERNEL = _resolve_nir_kernel(WORKSPACE)
NIR_KERNEL_SHA256 = "a003542aa1266a1dad444be5a578a44015d8e8bd71bc5c2b6aee3ca179ae3d42"


def require(value, message):
    if not value:
        raise TaskBlocked(message)


def source_bytes(path, expected_sha256, guard, layout):
    path = Path(path)
    require(path.is_absolute() and ".." not in path.parts and is_within(path, WORKSPACE),
            "Frozen reference path is outside the canonical human workspace")
    call_guard(guard, [path], required=True)
    real = resolve_workspace_path(path, WORKSPACE, layout=layout)
    call_guard(guard, [real], required=True)
    payload = real.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected_sha256,
            f"Frozen reference byte identity differs for {path.name}")
    return payload


def bundle_member(manifest, spec, key, guard, layout):
    item = spec[key]
    member = Path(item["path"])
    root = PORTABLE_MANIFEST.parent
    if not member.is_absolute():
        member = root / member
        require(is_within(member.resolve(strict=True), root.resolve(strict=True)), "Frozen bundle member escaped its manifest root")
    sha = item["sha256"]
    listed = manifest.get("package_members", {})
    try:
        relative = member.relative_to(root).as_posix()
    except ValueError:
        relative = None
    if relative is not None:
        require(listed.get(relative) == sha, "Frozen portable file is absent from the published member manifest")
    return source_bytes(member, sha, guard, layout), sha


def numpy_archive(payload):
    import io

    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {field: archive[field] for field in archive.files}


def predictor_from_source(payload):
    source = payload.decode("utf-8")
    nodes = ast.parse(source)
    names = {"_study_index", "_local_branch", "predict_array"}
    functions = [node for node in nodes.body if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in functions} == names, "Frozen protein predictor functions are incomplete")
    text = "\n\n".join(ast.get_source_segment(source, node) for node in functions)
    require(hashlib.sha256(text.encode()).hexdigest() == FROZEN_TEACHER_FUNCTIONS_SHA256,
            "Frozen RNA-derived protein predictor numerical definitions differ")
    namespace = {"np": np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<frozen RNA-derived protein predictor>", "exec"), namespace)
    return namespace["predict_array"]


def mapped_names(names, wanted, normalize=lambda x: x):
    keys = [normalize(str(value)) for value in names]
    require(len(set(keys)) == len(keys), "Frozen reference axis has duplicated canonical identities")
    index = {value: row for row, value in enumerate(keys)}
    return np.asarray([index.get(normalize(str(value)), -1) for value in wanted], dtype=np.int64)


def canonical_gene(value):
    return re.sub(r"^(ENSG\d+)\.\d+$", r"\1", value.strip().upper())


def _np_mask(value):
    return np.asarray(value.detach().cpu().numpy() if torch.is_tensor(value) else value, dtype=bool)


@dataclass
class FrozenFRuntime:
    identity: dict
    supported: np.ndarray
    source_identities: list
    data: object
    reference: dict
    coordinates: dict
    protein_teacher: dict
    predict: object
    site_indices: np.ndarray
    parents: np.ndarray
    row_protein_delta: dict
    row_raw_protein_delta: dict = field(default_factory=dict)
    fit_study_offsets: dict | None = None
    fit_global_offset: np.ndarray | None = None

    def _predict_raw_dp(self, rows):
        pending = sorted(set(map(int, rows)) - self.row_raw_protein_delta.keys())
        if not pending:
            return
        data = self.data
        axis = np.asarray(data.rna_keys).astype(str)
        vocab = self.protein_teacher["rna_vocabulary"]
        if data.rna_input_unit == "fit_z":
            coordinates = self.coordinates
            source = mapped_names(axis, coordinates["genes"], str.upper)
            active = source >= 0
            require(int(active.sum()) >= 128, "FIT-z input has inadequate overlap with frozen RNA coordinates")
        else:
            source, active = None, None
        gene_from = self.coordinates["genes"] if source is not None else axis
        teacher_axis = mapped_names(gene_from, vocab, canonical_gene)
        genes_matched = teacher_axis >= 0
        require(bool(genes_matched.any()), "Permitted RNA has no verified frozen protein-teacher gene overlap")
        parent_names = np.asarray(self.reference["parent_names"]).astype(str)
        teacher_columns = np.asarray(self.reference["teacher_columns"], np.int64)
        means = np.asarray(self.reference["parent_mean"], np.float32)
        unique, first = np.unique(np.asarray(data.parent_keys).astype(str), return_index=True)
        require(
            np.array_equal(data.site_features.parent_ids.detach().cpu().numpy()[first], np.arange(len(unique))),
            "Site parent IDs do not match canonical sorted parent_keys order",
        )
        lookup = mapped_names(parent_names, unique)
        parent_support = lookup >= 0
        expected_cols = teacher_columns[lookup[parent_support]]
        require(bool((expected_cols >= 0).any()), "No canonical protein parent is covered by the frozen teacher")
        for begin in range(0, len(pending), 32):
            chosen = pending[begin:begin + 32]
            rows_tensor = torch.as_tensor(chosen, dtype=torch.long, device=data.rna.device)
            rna = data.rna.index_select(0, rows_tensor).detach().float().cpu().numpy().astype(np.float32, copy=False)
            if source is not None:
                decoded = np.full((len(rna), len(source)), np.nan, np.float32)
                decoded[:, active] = rna[:, source[active]] * coordinates["scale"][active] + coordinates["mean"][active]
            else:
                decoded = rna
            aligned = np.full((len(rna), len(vocab)), np.nan, np.float32)
            aligned[:, genes_matched] = decoded[:, teacher_axis[genes_matched]]
            observed = np.isfinite(aligned)
            require(bool(observed.any(axis=1).all()), "One allowed RNA row has no mappable teacher gene evidence")
            predicted = np.asarray(self.predict(self.protein_teacher, aligned, observed,
                                                np.repeat("<unknown>", len(rna))), np.float32)
            require(predicted.ndim == 2 and len(predicted) == len(rna) and predicted.shape[1] > expected_cols.max(),
                    "Frozen protein teacher output does not cover its declared canonical parent positions")
            dp = np.zeros((len(rna), len(unique)), np.float32)
            available = parent_support.copy()
            available[parent_support] = expected_cols >= 0
            local_index = lookup[available]
            dp[:, available] = predicted[:, teacher_columns[local_index]] - means[local_index]
            require(bool(np.isfinite(dp).all()), "Frozen RNA-derived deltaP is nonfinite")
            self.row_raw_protein_delta.update(zip(chosen, dp))

    def _ensure_fit_offsets(self):
        if self.fit_study_offsets is not None:
            return
        fit_mask = _np_mask(self.data.fit_mask)
        dev_mask = _np_mask(self.data.dev_mask)
        require(not (fit_mask & dev_mask).any() and bool(fit_mask.any()),
                "FIT-only deltaP centering requires a valid disjoint FIT mask")
        fit_rows = np.flatnonzero(fit_mask).tolist()
        self._predict_raw_dp(fit_rows)
        studies = np.asarray(self.data.study_ids).astype(str)
        modes = np.asarray(self.data.modes).astype(str)
        grouped = defaultdict(list)
        all_fit = []
        for row in fit_rows:
            vec = self.row_raw_protein_delta[int(row)]
            grouped[(studies[row], modes[row])].append(vec)
            all_fit.append(vec)
        self.fit_global_offset = np.mean(np.stack(all_fit, axis=0), axis=0, dtype=np.float64).astype(np.float32)
        self.fit_study_offsets = {
            key: np.mean(np.stack(vecs, axis=0), axis=0, dtype=np.float64).astype(np.float32)
            for key, vecs in grouped.items()
        }

    def materialize(self, rows):
        self._ensure_fit_offsets()
        pending = sorted(set(map(int, rows)) - self.row_protein_delta.keys())
        if not pending:
            return
        self._predict_raw_dp(pending)
        studies = np.asarray(self.data.study_ids).astype(str)
        modes = np.asarray(self.data.modes).astype(str)
        for row in pending:
            raw = self.row_raw_protein_delta[row]
            offset = self.fit_study_offsets.get((studies[row], modes[row]), self.fit_global_offset)
            centered = (raw - offset).astype(np.float32)
            require(bool(np.isfinite(centered).all()), "FIT-study-centered deltaP is nonfinite")
            self.row_protein_delta[row] = centered

    def delta_protein(self, rows):
        self.materialize(rows)
        return torch.as_tensor(np.stack([self.row_protein_delta[int(row)] for row in rows]),
                               device=self.data.rna.device, dtype=self.data.rna.dtype)

    def f0(self, rows, context):
        self.materialize(rows)
        valid = self.supported[context]
        output = self.data.rna.new_zeros((len(rows), len(context)))
        if valid.any():
            selected = self.site_indices[context[valid]]
            raw_dp = torch.as_tensor(np.stack([self.row_raw_protein_delta[int(row)] for row in rows]),
                                     device=self.data.rna.device, dtype=self.data.rna.dtype)
            device = self.data.rna.device
            parents = torch.as_tensor(self.parents[context[valid]], dtype=torch.long, device=device)
            mean = torch.as_tensor(self.reference["F_mean"][selected], device=device, dtype=raw_dp.dtype)
            beta = torch.as_tensor(self.reference["F_beta"][selected], device=device, dtype=raw_dp.dtype)
            output[:, valid] = mean + raw_dp.index_select(1, parents) * beta
        return output


def frozen_f(data, guard, layout):
    require(getattr(data, "rna_input_unit", None) in {"fit_z", "frozen_bulk_reference"}
            and getattr(data, "rna_keys", None) is not None,
            "Frozen F requires the authenticated input RNA gene axis and declared biological coordinate")
    raw = source_bytes(PORTABLE_MANIFEST, PORTABLE_SHA256, guard, layout)
    bundle = json.loads(raw)
    spec = bundle.get("rna_adapter", {})
    require(spec.get("schema") == "s1_frozen_RNA_T2_adapter_v1", "Frozen portable RNA bundle schema differs")
    blobs = {key: bundle_member(bundle, spec, key, guard, layout)
             for key in ("F_reference", "coordinate", "protein_teacher", "protein_predictor")}
    reference, coordinates, protein_teacher = (numpy_archive(blobs[key][0])
                                               for key in ("F_reference", "coordinate", "protein_teacher"))
    names = np.asarray(reference["parent_names"]).astype(str)
    native_parents = np.asarray(reference["site_parent_index"], np.int64)
    require(np.all((native_parents >= 0) & (native_parents < len(names))), "Frozen F site-parent mapping is invalid")
    site_indices = mapped_names(reference["site_keys"], data.site_keys)
    site_match = site_indices >= 0
    position = np.flatnonzero(site_match)
    parent_ref = native_parents[site_indices[position]]
    parent_match = names[parent_ref] == np.asarray(data.parent_keys).astype(str)[position]
    require(bool(parent_match.all()), "Frozen F and the current complete human site-axis parent identities differ")
    parent_available = np.asarray(reference["teacher_columns"], np.int64)[parent_ref] >= 0
    supported = site_match.copy()
    supported[position] = parent_available
    require(bool(supported.any()), "Frozen F has no canonical scored site support")
    sources = [{"source_id": "frozen_rna_reference_bundle", "sha256": PORTABLE_SHA256, "taxon_id": 9606}]
    sources.extend({"source_id": f"frozen_rna_{key}", "sha256": sha, "taxon_id": 9606}
                   for key, (_, sha) in blobs.items())
    identity = {"bundle_sha256": PORTABLE_SHA256, "rna_coordinate": data.rna_input_unit,
                "delta_protein_centering": "fit_only_study_mode_mean",
                "frozen_reference_supported_sites_sha256": identity_of_array(supported),
                "reference_source_sha256": {key: sha for key, (_, sha) in blobs.items()}}
    return FrozenFRuntime(identity, supported, sources, data, reference, coordinates, protein_teacher,
                          predictor_from_source(blobs["protein_predictor"][0]), site_indices,
                          data.site_features.parent_ids.detach().cpu().numpy(), {})


@dataclass
class OfficialNIR:
    kernel: ModuleType
    clusters: tuple
    sample_ids: tuple
    identity: dict

    def score_residuals(self, prediction, target, *, rows, parent_ids, population_sha256):
        cluster = np.asarray(self.clusters)[rows]
        sample_ids = np.asarray(self.sample_ids)[rows]
        mask = np.isfinite(target)
        lab, weights = np.zeros(len(target), int), np.ones(len(target))
        centered_prediction = self.kernel.centre(prediction, mask, lab, weights)
        centered_target = self.kernel.centre(target, mask, lab, weights)
        nir, _ = self.kernel.retrieval_rows(centered_prediction, centered_target, mask, cluster, min_shared=20)
        queries = np.isfinite(nir)
        require(queries.shape == sample_ids.shape, "Official NIR query array differs from the predeclared DEV population")
        result = {"query_population_sha256": canonical_sha256({"population": population_sha256,
                                                              "queries": sample_ids[queries].tolist()}),
                  "gallery_population_sha256": canonical_sha256(list(zip(sample_ids.tolist(), cluster.tolist()))),
                  "scorer_sha256": self.identity["scorer_sha256"],
                  "finite_query_count": int(queries.sum())}
        if bool(queries.any()):
            result["score"] = float(np.mean(nir[queries]))
        return result


def official_nir(data, guard, layout):
    clusters = getattr(data, "nir_gallery_clusters", None)
    lineage = getattr(data, "nir_gallery_source_sha256", None)
    require(clusters is not None and len(clusters) == len(data.sample_ids) and
            isinstance(lineage, str) and re.fullmatch(r"[0-9a-f]{64}", lineage),
            "Official NIR needs SHA-bound native donor_keys gallery identities")
    raw = source_bytes(NIR_KERNEL, NIR_KERNEL_SHA256, guard, layout)
    module = ModuleType("_shared_program_official_nir")
    syntax = ast.parse(raw)
    required = {"centre", "masked_corr_matrix", "retrieval_rows"}
    functions = [node for node in syntax.body if isinstance(node, ast.FunctionDef) and node.name in required]
    require({item.name for item in functions} == required, "Official NIR scorer retrieval functions differ")
    eps = [node for node in syntax.body if isinstance(node, ast.Assign)
           and any(isinstance(target, ast.Name) and target.id == "EPS" for target in node.targets)]
    module.__dict__.update(np=np)
    if eps:
        module.__dict__["EPS"] = ast.literal_eval(eps[0].value)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(NIR_KERNEL), "exec"), module.__dict__)
    identity = {"scorer_sha256": NIR_KERNEL_SHA256, "gallery_source_sha256": lineage,
                "gallery_clusters_sha256": canonical_sha256(list(map(str, clusters))),
                "gallery_rule": "Native DEV donor_keys, frozen full assay population, official total centering, min_shared=20"}
    return OfficialNIR(module, tuple(map(str, clusters)), tuple(data.sample_ids), identity)
