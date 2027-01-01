"""Apply saved RNA-only reference-quantile parameters to declared RNA units.

This is the fixed-parameter branch of the original extcohort/chain.py
``calibrate`` function: unique source knots, the corresponding reference knots,
and NumPy linear interpolation with fixed endpoints.  Every parameter comes
from the existing QPARAM ``rna`` group.  Cohort moments are never estimated.

The normal v1 ``frozen_bulk_reference`` entry remains unchanged.  This helper
serves an explicitly selected ``linear_tpm`` or ``log2_tpm_plus_one`` input.
For an unknown source, the release explicitly chooses ``__reference__``:
identity on log2(TPM+1) within the frozen reference range, with its fixed endpoint
clipping.  Known frozen studies use their saved source-scale-group parameters.
"""
from __future__ import annotations
import os

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


SCHEMA = "s1_frozen_RNA_quantile_calibration_v1"
REFERENCE_GROUP = "__reference__"
INPUT_UNITS = ("linear_tpm", "log2_tpm_plus_one")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(value):
    value = np.ascontiguousarray(value)
    header = json.dumps(dict(dtype=value.dtype.str, shape=value.shape), sort_keys=True).encode()
    return hashlib.sha256(header + value.tobytes()).hexdigest()


def _guard(value):
    if value is not None:
        return value
    path = (Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT")) / "03_code/common/lab_guard.py")
    name = "_s1_frozen_RNA_shared_lab_guard"
    if name in sys.modules:
        if Path(sys.modules[name].__file__).resolve() != path.resolve():
            raise ImportError("The RNA calibration guard must retain its shared source")
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _axis(values, label):
    values = np.asarray(values).astype(str)
    if (values.ndim != 1 or len(values) == 0 or len(np.unique(values)) != len(values)
            or np.any(values == "")):
        raise ValueError(f"The {label} requires a nonempty unique named axis")
    return values


def _labels(values, size, label):
    if values is None:
        return None
    result = np.asarray(values).astype(str)
    if result.ndim == 0:
        result = np.repeat(result.item(), size)
    if result.shape != (size,):
        raise ValueError(f"The {label} must follow the RNA sample axis")
    return result


def fixed_quantile_map(values, source_quantile, reference_quantile):
    """Numerically identical to ext_chain.calibrate's given-quantile branch."""
    values = np.asarray(values, np.float32)
    source = np.asarray(source_quantile)
    reference = np.asarray(reference_quantile, np.float32)
    if (source.ndim != 1 or source.shape != reference.shape or len(source) < 2
            or not np.isfinite(source).all() or not np.isfinite(reference).all()
            or np.any(np.diff(source) < 0) or np.any(np.diff(reference) < 0)):
        raise ValueError("Frozen quantile knots must be finite, monotone and paired")
    unique, first = np.unique(source, return_index=True)
    target = reference[first]
    observed = np.isfinite(values)
    return np.where(observed,
        np.interp(values, unique, target, left=target[0], right=target[-1]), np.nan).astype(np.float32)


def read_rna_quantile_parameters(path, *, guard=None):
    """Decode only QPARAM/rna and return its frozen source and reference knots."""
    import h5py

    path = Path(path)
    if not path.is_absolute():
        raise ValueError("The frozen RNA parameter source requires an absolute path")
    guard = _guard(guard)
    guard.assert_no_val_access([str(path)], [])
    groups, parameter_arrays = {}, {}
    with h5py.File(path, "r") as archive:
        rna = archive["rna"]
        for key in rna:
            group = rna[key]
            raw_name = group["name"][()]
            name = raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)
            if name in groups:
                raise ValueError("Frozen RNA quantile group identities must be unique")
            values = {}
            for field in ("probability", "reference_quantile", "source_quantile"):
                if field in group:
                    values[field] = np.asarray(group[field][()])
                    parameter_arrays[f"rna/{key}/{field}"] = _array_sha(values[field])
            groups[name] = values
            parameter_arrays[f"rna/{key}/name"] = _array_sha(np.asarray(name))
    reference = groups.pop(REFERENCE_GROUP)
    probability = np.asarray(reference["probability"], np.float64)
    reference_quantile = np.asarray(reference["reference_quantile"], np.float32)
    source_quantiles = {name: values["source_quantile"] for name, values in groups.items()
                        if "source_quantile" in values}
    source_quantiles[REFERENCE_GROUP] = reference_quantile.copy()
    receipt = dict(path=str(path), decoded_h5_groups=["rna"],
        rna_parameter_array_sha256=parameter_arrays,
        rna_parameter_digest=hashlib.sha256(json.dumps(parameter_arrays, sort_keys=True).encode()).hexdigest(),
        parameter_source="original trainfit_reference_quantile_parameters.h5/rna",
        parameters_refitted=False, patient_RNA_rows_read=0, assay_target_arrays_read=0)
    return dict(probability=probability, reference_quantile=reference_quantile,
                source_quantiles=source_quantiles, receipt=receipt)


class FrozenRNAQuantile:
    def __init__(self, *, genes, probability, reference_quantile, source_quantiles,
                 study_scale_groups=None, default_scale_group=REFERENCE_GROUP, receipt=None, guard=None):
        self.genes = _axis(np.char.upper(np.char.strip(np.asarray(genes).astype(str))), "RNA vocabulary")
        self.probability = np.asarray(probability, np.float64)
        self.reference_quantile = np.asarray(reference_quantile, np.float32)
        self.source_quantiles = {str(name): np.asarray(values).copy() for name, values in source_quantiles.items()}
        self.study_scale_groups = {} if study_scale_groups is None else {
            str(name): str(value) for name, value in study_scale_groups.items()}
        self.default_scale_group = str(default_scale_group)
        self.receipt = {} if receipt is None else dict(receipt)
        self.guard = guard
        if (self.probability.shape != self.reference_quantile.shape or self.probability.ndim != 1
                or not np.isfinite(self.probability).all() or np.any(np.diff(self.probability) < 0)
                or np.any(self.probability < 0) or np.any(self.probability > 1)):
            raise ValueError("The saved probability and reference quantile axes must agree")
        for source in self.source_quantiles.values():
            fixed_quantile_map(np.empty((0, 1), np.float32), source, self.reference_quantile)
        if (self.default_scale_group not in self.source_quantiles
                or any(value not in self.source_quantiles for value in self.study_scale_groups.values())):
            raise ValueError("Every declared source group must have frozen RNA quantile parameters")

    @classmethod
    def from_artifact(cls, path, expected_sha256, *, guard=None):
        path = Path(path)
        if not path.is_absolute():
            raise ValueError("The RNA-only calibration artifact path must be absolute")
        guard = _guard(guard)
        guard.assert_no_val_access([str(path)], [])
        if _sha(path) != expected_sha256:
            raise ValueError("The frozen RNA calibration artifact SHA256 differs")
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["schema"].item()) != SCHEMA:
                raise ValueError("The RNA calibration artifact schema differs")
            groups = archive["group_names"].astype(str)
            source = {name: archive[f"group_{index:04d}_source_quantile"]
                      for index, name in enumerate(groups)}
            studies, scale_groups = archive["study_names"].astype(str), archive["study_scale_groups"].astype(str)
            if studies.shape != scale_groups.shape or len(np.unique(studies)) != len(studies):
                raise ValueError("The frozen RNA study-to-scale map must be unique")
            return cls(genes=archive["genes"], probability=archive["probability"],
                reference_quantile=archive["reference_quantile"], source_quantiles=source,
                study_scale_groups=dict(zip(studies.tolist(), scale_groups.tolist())),
                default_scale_group=str(archive["default_scale_group"].item()),
                receipt=dict(path=str(path), sha256=expected_sha256,
                             provenance=json.loads(str(archive["provenance_json"].item()))), guard=guard)

    def transform(self, rna, genes, *, sample_ids=None, study_ids=None, scale_groups=None,
                  input_unit="linear_tpm"):
        if input_unit not in INPUT_UNITS:
            raise ValueError("Select linear_tpm or log2_tpm_plus_one for this explicit calibration route")
        genes = _axis(np.char.upper(np.char.strip(np.asarray(genes).astype(str))), "input RNA genes")
        source = np.asarray(rna)
        if source.ndim != 2 or source.shape[1] != len(genes) or len(source) == 0 or np.isinf(source).any():
            raise ValueError("RNA must be a nonempty sample by gene matrix with NaN marking missing values")
        if input_unit == "linear_tpm" and np.any(source[np.isfinite(source)] < 0):
            raise ValueError("Linear TPM values must be nonnegative")
        ids = None if sample_ids is None else _axis(sample_ids, "RNA sample identities")
        if ids is not None and ids.shape != (len(source),):
            raise ValueError("RNA sample identities must follow the supplied rows")
        if self.guard is not None:
            self.guard.assert_no_val_access([], [] if ids is None else ids.tolist())
        positions = {name: index for index, name in enumerate(genes)}
        column = np.asarray([positions.get(name, -1) for name in self.genes], np.int64)
        present = column >= 0
        aligned = np.full((len(source), len(self.genes)), np.nan, np.float64)
        aligned[:, present] = source[:, column[present]]
        if input_unit == "linear_tpm":
            raw_tpm = aligned
            log_rna = np.log2(aligned + 1.).astype(np.float32)
        else:
            log_rna = aligned.astype(np.float32)
            raw_tpm = np.exp2(aligned) - 1.
        observed = np.isfinite(log_rna)
        studies = _labels(study_ids, len(source), "study labels")
        if studies is None:
            studies = np.repeat("", len(source)) if ids is None else np.asarray([value.split(":", 1)[0] for value in ids])
        explicit = _labels(scale_groups, len(source), "scale group labels")
        selected, origins = [], []
        for index, study in enumerate(studies):
            if explicit is not None and explicit[index] != "":
                group, origin = str(explicit[index]), "explicit_frozen_platform_group"
            elif str(study) in self.study_scale_groups:
                group, origin = self.study_scale_groups[str(study)], "frozen_study_scale_group"
            else:
                group, origin = self.default_scale_group, "declared_fixed_default_group"
            if group not in self.source_quantiles:
                raise ValueError(f"The requested platform group has no frozen quantile parameters: {group}")
            selected.append(group)
            origins.append(origin)
        selected, origins = np.asarray(selected, dtype=str), np.asarray(origins, dtype=str)
        calibrated = np.empty_like(log_rna)
        for group in np.unique(selected):
            take = selected == group
            calibrated[take] = fixed_quantile_map(log_rna[take], self.source_quantiles[group], self.reference_quantile)
        report = dict(schema=SCHEMA, source=self.receipt, input_unit=input_unit,
            output_unit="frozen_bulk_reference", source_scale_operation="log2(TPM+1)" if input_unit == "linear_tpm" else "given log2(TPM+1)",
            input_genes=len(genes), vocabulary_genes=len(self.genes), matched_genes=int(present.sum()),
            rows=len(source), observed_values=int(observed.sum()),
            group_counts={str(group): int(np.sum(selected == group)) for group in np.unique(selected)},
            group_resolution_counts={str(name): int(np.sum(origins == name)) for name in np.unique(origins)},
            default_scale_group=self.default_scale_group,
            reference_group_semantics="identity on log2(TPM+1) within frozen reference endpoints; fixed endpoint clipping",
            interpolation="unique source knots retaining first paired reference knot; numpy.interp; float32 output",
            cohort_statistics_fitted=False, parameters_refitted=False, target_values_read=0)
        return dict(reference_rna=calibrated, observed=observed, genes=self.genes.copy(), raw_tpm=raw_tpm,
                    log2_tpm_plus_one=log_rna, scale_group=selected, scale_group_resolution=origins, receipt=report)


def export_calibration(quantile_h5, out, *, genes, study_scale_groups,
                       default_scale_group=REFERENCE_GROUP, guard=None):
    """Create a compact RNA-only deployment artifact from existing parameters."""
    guard = _guard(guard)
    saved = read_rna_quantile_parameters(quantile_h5, guard=guard)
    value = FrozenRNAQuantile(genes=genes, probability=saved["probability"],
        reference_quantile=saved["reference_quantile"], source_quantiles=saved["source_quantiles"],
        study_scale_groups=study_scale_groups, default_scale_group=default_scale_group, receipt=saved["receipt"])
    out = Path(out)
    if not out.is_absolute():
        raise ValueError("The RNA calibration export path must be absolute")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError("Use a new output path for the frozen RNA calibration artifact")
    names = np.asarray(sorted(value.source_quantiles), dtype=str)
    studies = np.asarray(sorted(value.study_scale_groups), dtype=str)
    arrays = dict(schema=np.asarray(SCHEMA), genes=value.genes, probability=value.probability,
        reference_quantile=value.reference_quantile, group_names=names,
        study_names=studies, study_scale_groups=np.asarray([value.study_scale_groups[name] for name in studies], dtype=str),
        default_scale_group=np.asarray(value.default_scale_group),
        provenance_json=np.asarray(json.dumps(saved["receipt"], sort_keys=True)))
    arrays.update({f"group_{index:04d}_source_quantile": value.source_quantiles[name]
                   for index, name in enumerate(names)})
    with out.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    return dict(path=str(out), sha256=_sha(out), schema=SCHEMA, RNA_groups=len(names),
        frozen_study_groups=len(studies), input_units=list(INPUT_UNITS),
        default_scale_group=value.default_scale_group, parameter_source=saved["receipt"])


__all__ = ["SCHEMA", "REFERENCE_GROUP", "INPUT_UNITS", "FrozenRNAQuantile",
           "fixed_quantile_map", "read_rna_quantile_parameters", "export_calibration"]
