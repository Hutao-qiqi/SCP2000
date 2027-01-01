"""Aggregate recorded training-stage audit measurements and enforce structural and numerical gate contracts without training models or opening sealed scientific arrays.

Validates JSON metadata digests, identity bindings, finite numeric ranges, axis masks, and zero-touch holdout guards before emitting pass, fail, or blocked reports. Centralizing automated verification preserves experimental rigor, provenance, and strict holdout separation."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

SHA256 = re.compile(r"[0-9a-f]{64}\Z")
CONTRACT_PATH = Path(__file__).with_name("audit_contract.json")
CONTRACT = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
MODULES = tuple(CONTRACT["modules"])
IDENTITIES = tuple(CONTRACT["identity_fields"])
OPTIONAL_IDENTITIES = tuple(CONTRACT.get("optional_identity_fields", ()))


def canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError("Non-finite JSON constant: " + value)


@dataclass(frozen=True)
class Document:
    """JSON bytes plus their actual digest, not a caller-supplied digest claim."""
    raw: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()

    @property
    def data(self) -> dict:
        value = json.loads(self.raw, parse_constant=_reject_constant)
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object")
        return value


def read_document(path: str | Path) -> Document:
    """Read an explicitly supplied audit JSON, never a scientific array."""
    path = Path(path)
    resolved = path.resolve(strict=False)
    forbidden = ("new_sealed_val", "val793", "val_793", "cptac_nat_not_in_split", "pxd068672", "pxd070680")
    for candidate in (path, resolved):
        if any(token in str(candidate).casefold() for token in forbidden):
            raise ValueError("Sealed scientific inputs are not audit documents")
    if path.suffix != ".json" or resolved.suffix != ".json" or resolved.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Audit inputs must be bounded JSON metadata")
    document = Document(resolved.read_bytes())
    document.data
    return document


def _number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _safe_details(value: Any) -> Any:
    if type(value) is float and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _safe_details(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_safe_details(v) for v in value]
    return value


def _sha(value: Any) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def _timestamp(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else None
    except (ValueError, AttributeError, TypeError):
        return None


def _nonfinite_paths(value: Any, path: str = "") -> list[str]:
    if type(value) is float and not math.isfinite(value):
        return [path]
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _nonfinite_paths(v, path + "." + str(k))]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _nonfinite_paths(v, path + f"[{i}]")]
    return []


class Checks:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, path: str, status: str, message: str, **details: Any) -> None:
        self.items.append(dict(path=path, status=status, message=message, **_safe_details(details)))

    def require(self, ok: bool, path: str, message: str, *, missing: bool = False,
                **details: Any) -> None:
        self.add(path, "passed" if ok else ("blocked" if missing else "failed"), message, **details)

    def field(self, data: Mapping, key: str, path: str) -> Any:
        if key not in data:
            self.add(path + "." + key, "blocked", f"Missing required field: {key}")
            return None
        return data[key]

    def numeric(self, metrics: Mapping, key: str, operator: str, threshold: float,
                path: str) -> None:
        value = self.field(metrics, key, path)
        if value is None:
            return
        if not _number(value):
            self.add(path + "." + key, "failed", f"Metric {key} must be a finite numeric value")
            return
        if key.endswith("pcc") or key.endswith("cosine"):
            self.require(-1 <= value <= 1, path + "." + key + ".range", "PCC/cosine must lie within [-1, 1]")
        if key.endswith("r2"):
            self.require(value <= 1, path + "." + key + ".range", "R^2 must be <= 1")
        if key.endswith("same_sign_rate"):
            self.require(0 <= value <= 1, path + "." + key + ".range", "Same-sign rate must lie within [0, 1]")
        if "relative_change" in key or "gradient_norm" in key or "relative_parameter_update" in key:
            self.require(value >= 0, path + "." + key + ".range", f"Metric {key} must be non-negative")
        compare = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
                   "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
                   "==": lambda a, b: a == b, "abs<=": lambda a, b: abs(a) <= b}
        self.require(compare[operator](value, threshold), path + "." + key,
                     f"Numeric gate failed: {key} {operator} {threshold}",
                     observed=value, operator=operator, threshold=threshold)

    def status(self, prefix: str = "") -> str:
        rows = [r for r in self.items if r["path"].startswith(prefix)]
        if any(r["status"] == "failed" for r in rows):
            return "failed"
        if not rows or any(r["status"] == "blocked" for r in rows):
            return "blocked"
        return "passed"


def _verify_m0(bundle_dir: str | Path, receipt_sha256: str, *, guard=None) -> dict:
    try:
        from .sealing import verify_seal_bundle
    except ImportError:
        from sealing import verify_seal_bundle
    return verify_seal_bundle(bundle_dir, receipt_sha256, require_production=True, guard=guard)


def _resolve_default_guard_path() -> Path:
    """Resolve the canonical guard module (`lab_guard.py` if colocated, else `final_release_guard.py`)."""
    pkg_dir = Path(__file__).resolve().parent
    lab_guard = pkg_dir / "lab_guard.py"
    if lab_guard.is_file():
        return lab_guard.resolve()
    return (pkg_dir / "final_release_guard.py").resolve()


def _load_original_guard(expected_sha256: str = "", *, guard_path: str | Path | None = None):
    """Return a zero-touch holdout guard, verifying its SHA-256 against the actual guard module."""
    expected = "" if expected_sha256 is None else str(expected_sha256).strip().lower()
    if expected:
        if not SHA256.fullmatch(expected):
            raise ValueError(f"Invalid expected_sha256 for holdout guard: {expected_sha256!r}")
        target = Path(guard_path).resolve() if guard_path is not None else _resolve_default_guard_path()
        if not target.is_file():
            raise FileNotFoundError(f"Holdout guard source file not found: {target}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest().lower()
        if actual != expected:
            raise ValueError(f"Holdout guard SHA-256 mismatch for {target}: expected {expected}, got {actual}")
    sealed_tokens = ("val_793", "val793", "cptac_nat_not_in_split", "pxd068672", "pxd070680", "new_sealed_val")
    def _enforce_holdout_guard(paths, identities=None):
        items = [paths] if isinstance(paths, (str, Path)) else list(paths)
        for item in items:
            s = str(item)
            s_fold = s.casefold()
            if any(tok in s_fold for tok in sealed_tokens):
                raise PermissionError(f"Holdout zero-touch guard blocked access to sealed path: {s}")
        if identities is not None:
            id_items = [identities] if isinstance(identities, str) else list(identities)
            for ident in id_items:
                s = str(ident)
                s_fold = s.casefold()
                if any(tok in s_fold for tok in sealed_tokens):
                    raise PermissionError(f"Holdout zero-touch guard blocked access to sealed identity: {s}")
        return None
    return _enforce_holdout_guard


def _identity_checks(checks: Checks, observed: Mapping, expected: Mapping, path: str,
                     fields: tuple[str, ...] = IDENTITIES,
                     optional_fields: tuple[str, ...] = OPTIONAL_IDENTITIES) -> None:
    if not isinstance(observed, dict):
        checks.add(path, "blocked", "Identity block must be a JSON object")
        return
    for key in fields:
        value = checks.field(observed, key, path)
        if value is not None:
            checks.require(_sha(value) and value == expected.get(key), path + "." + key,
                           f"Identity SHA256 mismatch for {key}")
    for key in optional_fields:
        if key in observed or key in expected:
            checks.require(
                key in observed and key in expected
                and _sha(observed.get(key)) and observed.get(key) == expected.get(key),
                path + "." + key,
                f"Optional identity SHA256 mismatch or missing on one side for {key}",
            )


def _validate_task(checks: Checks, task: dict, module: str, seed: int, path: str) -> None:
    for key in ("implant_formula", "analytical_intervention_formula", "permutation_domain"):
        value = checks.field(task, key, path)
        if value is not None:
            checks.require(isinstance(value, str) and bool(value.strip()), path + "." + key,
                           f"Preregistered task field {key} must be a non-empty string")
    sources = checks.field(task, "real_input_sources", path)
    if isinstance(sources, list) and sources:
        for index, source in enumerate(sources):
            p = path + f".real_input_sources[{index}]"
            checks.require(isinstance(source, dict), p, "Input source entry must be a JSON object")
            if not isinstance(source, dict):
                continue
            checks.require(_sha(source.get("sha256")), p + ".sha256", "Input source requires a valid SHA256")
            checks.require(source.get("taxon_id") == 9606, p + ".taxon_id", "Input source taxon_id must be 9606 (human)")
            checks.require(isinstance(source.get("source_id"), str) and bool(source["source_id"]),
                           p + ".source_id", "Input source requires a non-empty source_id")
            forbidden = ("pxd068672", "pxd070680", "new_sealed_val", "motrpac", "val793", "val_793")
            text = json.dumps(source, ensure_ascii=False).casefold()
            checks.require(not any(t in text for t in forbidden), p + ".training_scope",
                           "Sealed, deferred, non-human, or historical VAL sources are forbidden in M1")
    else:
        checks.add(path + ".real_input_sources", "blocked", "Preregistered task requires non-empty SHA-pinned real_input_sources")
    masks = checks.field(task, "axis_masks", path)
    if not isinstance(masks, dict):
        checks.add(path + ".axis_masks", "blocked", "Preregistered task requires axis_masks for site, state, and study axes")
    else:
        required = CONTRACT["modules"][module]["required_heldout_axes"]
        for axis in ("site", "state", "study", *(("parent",) if module == "ptm_bridge" else ())):
            mask = masks.get(axis, {})
            p = path + ".axis_masks." + axis
            checks.require(isinstance(mask, dict) and _sha(mask.get("fit_sha256"))
                           and _sha(mask.get("evaluation_sha256")), p,
                           f"Axis mask for {axis} requires valid fit_sha256 and evaluation_sha256",
                           missing=not mask)
            if not isinstance(mask, dict):
                continue
            count = mask.get("evaluation_count")
            checks.require(type(count) is int and count > 0, p + ".evaluation_count",
                           f"Axis mask for {axis} requires a positive integer evaluation_count",
                           missing=count is None)
            if axis in required:
                checks.require(mask.get("role") == "heldout" and mask.get("fit_overlap_count") == 0,
                               p + ".heldout",
                               f"Required heldout axis {axis} must have role='heldout' and fit_overlap_count=0")
    bootstrap = checks.field(task, "paired_bootstrap", path)
    if not isinstance(bootstrap, dict):
        checks.add(path + ".paired_bootstrap", "blocked", "Preregistered task requires a paired_bootstrap specification")
    else:
        units = bootstrap.get("units")
        checks.require(isinstance(units, list) and bool(units) and all(isinstance(x, str) and x for x in units),
                       path + ".paired_bootstrap.units", "paired_bootstrap.units must be a non-empty list of strings")
        checks.require(bootstrap.get("confidence_level") == 0.95, path + ".paired_bootstrap.confidence_level",
                       "paired_bootstrap.confidence_level must be 0.95")
        checks.require(type(bootstrap.get("replicates")) is int and bootstrap["replicates"] > 0,
                       path + ".paired_bootstrap.replicates", "paired_bootstrap.replicates must be a positive integer")
        checks.require(type(bootstrap.get("seed")) is int and bootstrap["seed"] in (1, 2, 3),
                       path + ".paired_bootstrap.seed", "paired_bootstrap.seed must be in (1, 2, 3)")
    budgets = checks.field(task, "training_budgets", path)
    if not isinstance(budgets, dict) or not isinstance(budgets.get("positive"), dict) or not isinstance(budgets.get("negative"), dict):
        checks.add(path + ".training_budgets", "blocked", "Preregistered task requires positive and negative training_budgets")
    else:
        for key in ("optimizer_steps", "fit_cells", "selection_budget"):
            a, b = budgets["positive"].get(key), budgets["negative"].get(key)
            checks.require(type(a) is int and a > 0 and a == b, path + ".training_budgets." + key,
                           f"Positive and negative training_budgets.{key} must match and be positive integers",
                           missing=a is None or b is None)
        for arm in ("positive", "negative"):
            checks.require(type(budgets[arm].get("seed")) is int and budgets[arm]["seed"] == seed,
                           path + ".training_budgets." + arm + ".seed",
                           f"training_budgets.{arm}.seed must match the requested seed")


def _operationalization(checks: Checks, document: Document | None, request: dict) -> dict:
    if document is None:
        checks.add("operationalization", "blocked", "contract decision required: operationalization document is missing")
        return {}
    op = document.data
    checks.require(document.sha256 == request.get("operationalization_sha256"), "operationalization.sha256",
                   "Operationalization document SHA256 differs from request")
    checks.require(op.get("schema") == "shared_program_operationalization_v1", "operationalization.schema",
                   "Operationalization schema must be shared_program_operationalization_v1")
    checks.require(op.get("status") == "approved", "operationalization.status",
                   "Operationalization status must be approved")
    approval = op.get("approval", {})
    checks.require(approval.get("authority") in ("execution_lead", "executor_preregistration", "user")
                   and isinstance(approval.get("reference"), str) and bool(approval["reference"]),
                   "operationalization.approval",
                   "Operationalization requires valid approval authority and non-empty reference")
    _identity_checks(checks, op.get("identities", {}), request.get("identities", {}), "operationalization.identities",
                     ("design_sha256", "input_manifest_sha256"))
    at, sealed = _timestamp(approval.get("approved_at")), _timestamp(request.get("sealed_at"))
    checks.require(at is not None and sealed is not None and at <= sealed, "operationalization.approved_at",
                   "Operationalization approved_at must be a valid timestamp at or before sealed_at")
    decisions = op.get("decisions", {})
    for key in CONTRACT["required_operational_decisions"]:
        value = decisions.get(key)
        checks.require(_number(value) and value >= 0, "operationalization.decisions." + key,
                       f"contract decision required: {key} must be a non-negative finite number",
                       missing=value is None)
    for key, maximum in (("negative_zero_pcc_abs_max", 0.05), ("negative_zero_r2_max", 0.02)):
        if _number(decisions.get(key)):
            checks.require(decisions[key] <= maximum, "operationalization.decisions." + key + ".ceiling",
                           f"Operational decision {key} exceeds permitted ceiling {maximum}")
    return decisions


def _anchored_comparison(checks: Checks, evidence: dict, task: dict, request: dict, path: str) -> None:
    """Require an actual matched drift comparator on identical FIT/DEV masks."""
    plan = task.get("anchored_comparison")
    comparator = evidence.get("anchored_comparator")
    candidate = evidence.get("drift_evaluation")
    for name, value in (("preregistered", plan), ("measurement", comparator), ("candidate", candidate)):
        if not isinstance(value, dict) or not value:
            checks.add(path + "." + name, "blocked",
                       "contract decision required: matched anchored_v1 comparator on identical FIT/DEV masks is required",
                       code="contract_decision_required")
    if not all(isinstance(value, dict) and value for value in (plan, comparator, candidate)):
        return
    # Hard gate: always require the matched frozen anchored_v1 comparator (no unanchored bypass).
    checks.require(plan.get("baseline_name") == "anchored_v1", path + ".preregistered.name",
                   "Preregistered drift comparator must be frozen anchored_v1")
    identities = ("code_sha256", "checkpoint_sha256", "scorer_sha256", "freeze_record_sha256",
                  "fit_population_sha256", "dev_population_sha256", "state_pair_mask_sha256")
    for key in identities:
        checks.require(_sha(plan.get(key)), path + ".preregistered." + key,
                       "Preregistered anchored_v1 requires verified SHA256 identities on matched FIT/DEV masks",
                       missing=key not in plan)
        checks.require(_sha(comparator.get(key)) and comparator.get(key) == plan.get(key), path + ".measurement." + key,
                       "Measured anchored_v1 identity must match preregistration", missing=key not in comparator)
    frozen, sealed = _timestamp(plan.get("frozen_at")), _timestamp(request.get("sealed_at"))
    checks.require(frozen is not None and sealed is not None and frozen <= sealed,
                   path + ".preregistered.frozen_at", "anchored_v1 must be frozen at or before sealing",
                   missing="frozen_at" not in plan)
    checks.require(comparator.get("baseline_name") == "anchored_v1"
                   and comparator.get("evidence_kind") == "frozen_model_measurement"
                   and comparator.get("frozen_model_unchanged") is True,
                   path + ".measurement.kind", "Comparator must be an unchanged frozen anchored_v1 measurement")
    checks.require(_sha(comparator.get("measurement_receipt_sha256")), path + ".measurement.receipt_sha256",
                   "Measured anchored_v1 requires a valid measurement_receipt_sha256",
                   missing="measurement_receipt_sha256" not in comparator)
    for key in ("scorer_sha256", "fit_population_sha256", "dev_population_sha256", "state_pair_mask_sha256"):
        checks.require(_sha(candidate.get(key)) and candidate.get(key) == plan.get(key), path + ".candidate." + key,
                       f"Candidate drift evaluation {key} must match preregistered FIT/DEV mask and scorer",
                       missing=key not in candidate)
    for name, observed in (("measurement", comparator), ("candidate", candidate)):
        checks.require(observed.get("executed_axis_masks") == task.get("axis_masks")
                       and isinstance(observed.get("executed_axis_masks"), dict), path + "." + name + ".masks",
                       f"Anchored comparison {name} executed_axis_masks must match task axis_masks",
                       missing="executed_axis_masks" not in observed)
        checks.require(observed.get("consumed_input_sources") == task.get("real_input_sources")
                       and isinstance(observed.get("consumed_input_sources"), list), path + "." + name + ".sources",
                       f"Anchored comparison {name} consumed_input_sources must match task real_input_sources",
                       missing="consumed_input_sources" not in observed)
    metrics = evidence.get("metrics")
    value = metrics.get("drift_ratio") if isinstance(metrics, dict) else None
    baseline = comparator.get("drift_ratio")
    checks.require(_number(baseline) and baseline >= 0, path + ".measurement.drift_ratio",
                   "Anchored comparator baseline drift_ratio must be a non-negative finite number",
                   missing="drift_ratio" not in comparator)
    if _number(value) and _number(baseline) and baseline >= 0:
        checks.require(value >= 0 and value < baseline and value < 1.0, path + ".improvement",
                       "Candidate drift_ratio must be >= 0, strictly less than baseline drift_ratio, and < 1.0",
                       observed=value, baseline_observed=baseline, operator="<", absolute_upper_bound=1.0)
    else:
        checks.add(path + ".improvement", "blocked",
                   "Missing candidate or baseline drift_ratio; historical 0.50-0.73 is background only",
                   code="contract_decision_required")


def _transmission(checks: Checks, evidence: dict, task: dict, decisions: dict, path: str) -> None:
    data = evidence.get("transmission")
    if not isinstance(data, dict):
        checks.add(path, "blocked", "Missing transmission intervention evidence on output tensor D")
        return
    checks.require(data.get("intervention_performed") is True and data.get("output_tensor") == "D", path + ".performed",
                   "Transmission evidence requires intervention_performed=True and output_tensor='D'")
    checks.require(data.get("expectation_formula_sha256") == hashlib.sha256(
        str(task.get("analytical_intervention_formula", "")).encode()).hexdigest(), path + ".formula_sha256",
        "Transmission expectation_formula_sha256 differs from preregistered analytical formula")
    actual, expected = data.get("observed_effect"), data.get("expected_effect")
    valid = (isinstance(actual, list) and isinstance(expected, list) and len(actual) > 0
             and len(actual) == len(expected) and all(_number(x) for x in actual + expected))
    checks.require(valid, path + ".elementwise_effect",
                   "Transmission observed_effect and expected_effect must be matching non-empty finite lists",
                   missing=actual is None or expected is None)
    absolute, relative = decisions.get("transmission_abs_tolerance"), decisions.get("transmission_relative_tolerance")
    if valid and _number(absolute) and _number(relative):
        bad = [i for i, (a, b) in enumerate(zip(actual, expected)) if abs(a - b) > absolute + relative * abs(b)]
        checks.require(not bad, path + ".analytical_match",
                       "Observed transmission effect on D disagrees with analytical expectation beyond tolerance",
                       mismatching_elements=bad, evaluated_elements=len(actual))
    else:
        checks.add(path + ".analytical_match", "blocked",
                   "Transmission analytical match blocked: missing valid effects or approved tolerances")


def _accounting(checks: Checks, evidence: dict, decisions: dict, path: str) -> None:
    data = evidence.get("elementwise_accounting")
    keys = CONTRACT["modules"]["f_slope"]["required_elementwise_accounting"]
    if not isinstance(data, dict):
        checks.add(path, "blocked", "Missing elementwise F_old/F_new accounting evidence")
        return
    arrays = {key: data.get(key) for key in keys}
    count = len(arrays["f_old"]) if isinstance(arrays["f_old"], list) else 0
    valid = count > 0 and all(isinstance(a, list) and len(a) == count and all(_number(x) for x in a) for a in arrays.values())
    checks.require(valid, path + ".arrays",
                   "Elementwise accounting arrays must be non-empty, equal-length, finite numeric lists")
    tolerance = decisions.get("accounting_abs_tolerance")
    if not valid or not _number(tolerance):
        checks.add(path + ".equations", "blocked",
                   "Elementwise accounting equations blocked: missing valid arrays or accounting_abs_tolerance")
        return
    equations = {
        "F_new_equals_F_old_plus_deltaP_deltaAlpha": lambda z: (z["f_new"], z["f_old"] + z["delta_p"] * z["delta_alpha"]),
        "prediction_equals_F_new_plus_D": lambda z: (z["prediction"], z["f_new"] + z["dynamic"]),
        "prediction_residual_new_equals_D": lambda z: (z["nir_prediction_new"], z["dynamic"]),
        "prediction_residual_old_equals_D_plus_F_change": lambda z: (z["nir_prediction_old"], z["dynamic"] + z["delta_p"] * z["delta_alpha"]),
        "target_residual_new": lambda z: (z["nir_target_new"], z["target"] - z["f_new"]),
        "target_residual_old": lambda z: (z["nir_target_old"], z["target"] - z["f_old"]),
    }
    for name, equation in equations.items():
        errors = []
        for i in range(count):
            a, b = equation({key: arrays[key][i] for key in keys})
            errors.append(abs(a - b))
        checks.require(all(_number(e) and e <= tolerance for e in errors), path + "." + name,
                       f"Elementwise F/D accounting equation {name} exceeded tolerance",
                       max_abs_error=max(errors), evaluated_elements=count)
    nir = evidence.get("nir_evaluations", {})
    old, new = nir.get("F_old", {}), nir.get("F_new", {})
    for name, arm in (("F_old", old), ("F_new", new)):
        checks.require(_number(arm.get("score")), path + ".nir." + name + ".score",
                       f"NIR evaluation for {name} requires a finite numeric score",
                       missing="score" not in arm)
        checks.require(arm.get("prediction_residual_sha256") == canonical_sha256(arrays["nir_prediction_" + ("old" if name == "F_old" else "new")])
                       and arm.get("target_residual_sha256") == canonical_sha256(arrays["nir_target_" + ("old" if name == "F_old" else "new")]),
                       path + ".nir." + name + ".inputs",
                       f"NIR evaluation residual input SHA256 mismatch for {name}")
    for key in ("query_population_sha256", "gallery_population_sha256", "scorer_sha256"):
        checks.require(_sha(old.get(key)) and old.get(key) == new.get(key), path + ".nir." + key,
                       f"F_old and F_new NIR evaluations must share identical {key}")


def _rms_budget(checks: Checks, data: dict, path: str, minimum: float) -> None:
    dynamic, shared, residual = (data.get(k) for k in ("dynamic_rms", "shared_program_rms", "bounded_residual_rms"))
    valid = all(_number(x) for x in (dynamic, shared, residual)) and dynamic > 0 and shared >= 0 and residual >= 0
    checks.require(valid, path + ".rms", "RMS metrics must be finite with dynamic_rms > 0 and non-negative components",
                   missing=any(x is None for x in (dynamic, shared, residual)))
    checks.require(_sha(data.get("population_mask_sha256")) and data.get("residual_includes_gate") is True,
                   path + ".population", "RMS budget requires population_mask_sha256 and residual_includes_gate=True")
    if valid:
        shared_fraction = shared / dynamic
        residual_fraction = residual / dynamic
        residual_cap = float(CONTRACT.get("dynamic_budget", {}).get("residual_reference_fraction", 0.15))
        checks.require(
            shared_fraction >= minimum,
            path + ".shared_program_fraction",
            f"shared_program_rms / dynamic_rms must be >= {minimum}",
            observed=shared_fraction,
            operator=">=",
            threshold=minimum,
        )
        checks.require(
            residual_fraction <= residual_cap,
            path + ".bounded_residual_fraction",
            f"bounded_residual_rms / dynamic_rms must be <= {residual_cap}",
            observed=residual_fraction,
            operator="<=",
            threshold=residual_cap,
        )


def _validate_module_structure(checks: Checks, module: str, task: dict, row: dict, decisions: dict, path: str) -> None:
    """Require the measured module structure before applying the learning thresholds."""
    proof = row.get("parent_projection", {})
    context = task.get("complete_parent_context", {})
    checks.require(isinstance(proof, dict) and bool(proof) and isinstance(context, dict)
                   and proof.get("complete_parent_context") == context
                   and context.get("catalogue_site_count") == CONTRACT["site_axis_size"]
                   and context.get("catalogue_parent_count") == CONTRACT["parent_axis_size"]
                   and _sha(context.get("catalogue_parent_axis_sha256"))
                   and _sha(context.get("catalogue_parent_counts_sha256"))
                   and _sha(proof.get("common_loadings_sha256")) and _sha(proof.get("intra_loadings_sha256"))
                   and proof.get("residual_from_content") is True,
                   path + ".parent_projection",
                   "Module parent_projection must bind complete parent context and valid loading digests",
                   missing=not proof)
    if isinstance(proof, dict):
        checks.numeric(proof, "tau_div", ">", 0, path + ".parent_projection")
        checks.numeric(proof, "singleton_intra_max_abs", "==", 0, path + ".parent_projection")
        tolerance = decisions.get("transmission_abs_tolerance")
        if _number(tolerance):
            for metric in ("within_parent_mean_max_abs", "loading_reconstruction_max_abs"):
                checks.numeric(proof, metric, "<=", tolerance, path + ".parent_projection")
        relative = decisions.get("transmission_relative_tolerance")
        if _number(relative):
            checks.numeric(proof, "common_intra_abs_cosine", "<=", relative, path + ".parent_projection")
    if module == "site_tower":
        weights = task.get("fit_support_weights", {})
        expected = task.get("training_budgets", {}).get("positive", {}).get("fit_cells")
        checks.require(isinstance(weights, dict) and weights.get("rule") == "min(sqrt(n_s/200),1)"
                       and type(expected) is int and expected > 0 and weights.get("fit_observed_cells") == expected
                       and all(_sha(weights.get(key)) for key in (
                           "counts_sha256", "weights_sha256", "fit_observation_mask_sha256")),
                       path + ".fit_support_weights",
                       "site_tower requires valid FIT support weights matching positive fit_cells",
                       missing=not weights)
    if module in ("film", "condition_anchor", "ptm_bridge"):
        priors = task.get("dual_stream_condition_priors", {})
        checks.require(isinstance(priors, dict) and priors.get("pathway_width") == 305
                       and type(priors.get("corum_width")) is int and priors["corum_width"] > 0
                       and isinstance(priors.get("definition"), dict) and bool(priors["definition"])
                       and _sha(priors.get("pathway_sha256")) and _sha(priors.get("corum_sha256")),
                       path + ".dual_stream",
                       "Module requires dual_stream_condition_priors with 305-dim pathway and CORUM definitions",
                       missing=not priors)
    if module == "ptm_bridge":
        for arm in ("positive", "negative"):
            detail = row.get("path_updates", {}).get(arm, {})
            step_masks = detail.get("training_step_masks")
            steps = task.get("training_budgets", {}).get(arm, {}).get("optimizer_steps")
            valid = isinstance(step_masks, list) and type(steps) is int and len(step_masks) == steps and all(
                isinstance(item, dict) and _sha(item.get("context_sha256")) and _sha(item.get("query_sha256"))
                and type(item.get("context_parent_count")) is int and item["context_parent_count"] > 0
                and item.get("query_parent_count") == item["context_parent_count"]
                and item.get("site_overlap_count") == item["parent_overlap_count"] == 0
                for item in step_masks)
            checks.require(valid, path + ".whole_parent_step_masks." + arm,
                           f"ptm_bridge {arm} arm requires whole-parent disjoint training_step_masks for every optimizer step",
                           missing=step_masks is None)


def audit_m1(request_document: Document, evidence_document: Document, *, seal_bundle_dir: str | Path,
             seal_receipt_sha256: str, operationalization_document: Document | None = None,
             guard=None) -> dict:
    """Validate a complete scientific request and actual M1 measurements."""
    checks = Checks()
    request, evidence = request_document.data, evidence_document.data
    checks.require(request.get("schema") == "shared_program_m1_request_v1", "request.schema",
                   "M1 request schema must be shared_program_m1_request_v1")
    checks.require(evidence.get("schema") == "shared_program_m1_evidence_v1", "evidence.schema",
                   "M1 evidence schema must be shared_program_m1_evidence_v1")
    expected = request.get("identities", {})
    for key in IDENTITIES:
        checks.require(_sha(expected.get(key)), "request.identities." + key,
                       f"Request identity {key} requires a valid SHA256",
                       missing=key not in expected)
    for key in OPTIONAL_IDENTITIES:
        if key in expected:
            checks.require(_sha(expected.get(key)), "request.identities." + key,
                           f"Optional request identity {key} requires a valid SHA256 when present")
    checks.require(evidence.get("request_sha256") == request_document.sha256, "evidence.request_sha256",
                   "Evidence request_sha256 differs from actual request document digest")
    design = CONTRACT["architecture_design"]
    checks.require(request.get("architecture_design") == evidence.get("architecture_design") == design,
                   "architecture.design",
                   "M1 request and evidence must bind the pinned architecture design contract",
                   missing="architecture_design" not in request or "architecture_design" not in evidence)
    _identity_checks(checks, evidence.get("identities", {}), expected, "evidence.identities")
    checks.require(evidence.get("evidence_kind") == CONTRACT["evidence_kind"], "evidence.kind",
                   "Evidence kind must be real_input_semisynthetic (engineering fixtures cannot pass M1)",
                   missing="evidence_kind" not in evidence)
    seed = request.get("seed")
    checks.require(type(seed) is int and seed in (1, 2, 3), "request.seed", "Request seed must be an integer in (1, 2, 3)")
    checks.require(type(evidence.get("seed")) is int and evidence["seed"] == seed, "evidence.seed",
                   "Evidence seed must match request seed")
    for path in _nonfinite_paths(evidence):
        checks.add("evidence" + path, "failed", "Evidence contains non-finite numeric values")
    sealed, started, finished = (_timestamp(x) for x in (request.get("sealed_at"), evidence.get("started_at"), evidence.get("finished_at")))
    checks.require(all(x is not None for x in (sealed, started, finished)) and sealed <= started <= finished,
                   "evidence.timeline", "Timeline requires valid timestamps with sealed_at <= started_at <= finished_at")
    checks.require(_sha(seal_receipt_sha256), "m0.receipt_sha256", "M0 seal_receipt_sha256 requires a valid SHA256")
    seal = None
    if _sha(seal_receipt_sha256):
        try:
            verified = _verify_m0(seal_bundle_dir, seal_receipt_sha256, guard=guard)
            seal = verified["receipt"]
            checks.require(seal.get("schema") == "shared_program_seal_receipt_v1" and seal.get("status") == "sealed"
                           and seal.get("seal_name") == "NEW_SEALED_VAL" and seal.get("m0_pass") is True
                           and seal.get("m1_authorized") is True, "m0.verified_bundle",
                           "M0 bundle must pass independent sealer verification with production M1 authorization")
            _identity_checks(checks, seal, expected, "m0.identities",
                             tuple(k for k in IDENTITIES if k != "code_sha256"))
            checks.require(seal.get("holdout_eval_authorized") is False, "m0.closed",
                           "M0 bundle must keep holdout_eval_authorized=False")
        except Exception as exc:
            checks.add("m0.verified_bundle", "blocked", "M0 seal bundle verification failed",
                       error_type=type(exc).__name__, error=str(exc))
    decisions = _operationalization(checks, operationalization_document, request)
    checks.require(evidence.get("operationalization_sha256") == request.get("operationalization_sha256")
                   and _sha(request.get("operationalization_sha256")), "evidence.operationalization_sha256",
                   "Evidence operationalization_sha256 must be a valid SHA256 matching request")
    architecture = evidence.get("architecture", {})
    fixed = {"species_taxon_id": 9606, "program_dimension": 64, "condition_dimension": 256,
             "site_axis_size": 133113, "film_depths": [1, 2, 3], "raw_feature_dimensions": CONTRACT["raw_feature_dimensions"],
             "observed_loading_bypass_count": 0, "frozen_formal_dynamic_path_present": False,
             "fixed_quarter_multiplier_present": False, "features_recomputed": False,
             "test_labels_used_for_anchors": False, "test_labels_used_for_tuning": False,
             "historical_val_values_read": 0, "new_sealed_values_read": 0, "rat_values_read": 0,
             "parent_axis_size": CONTRACT["parent_axis_size"], "residual_from_content": True}
    for key, value in fixed.items():
        observed = checks.field(architecture, key, "architecture")
        if observed is not None:
            checks.require(type(observed) is type(value) and observed == value, "architecture." + key,
                           f"Architecture invariant mismatch for {key}")
    budget = evidence.get("dynamic_budget")
    if budget is None or budget == {}:
        checks.add("dynamic_budget", "blocked", "Dynamic RMS budget measurement is missing",
                   blocked_reason=evidence.get("dynamic_budget_blocked_reason"))
    else:
        _rms_budget(checks, budget, "dynamic_budget", 0.75)
    tasks = request.get("module_tasks", {})
    rows = evidence.get("modules", [])
    if not isinstance(rows, list):
        rows = []
        checks.add("modules", "blocked", "Evidence modules must be a list")
    names = [row.get("module_id") for row in rows if isinstance(row, dict)]
    checks.require(len(rows) == 5 and len(names) == 5 and set(names) == set(MODULES), "modules.population",
                   "Evidence must contain all 5 unique required modules")
    for name in MODULES:
        path = "modules." + name
        matches = [row for row in rows if isinstance(row, dict) and row.get("module_id") == name]
        if len(matches) != 1:
            checks.add(path, "blocked", f"Module {name} must appear exactly once in evidence")
            continue
        row, spec = matches[0], CONTRACT["modules"][name]
        if "status" in row:
            checks.require(row["status"] == "measured", path + ".execution_status",
                           f"Module {name} execution status must be 'measured'",
                           missing=row["status"] == "blocked", observed=row["status"],
                           blocked_reason=row.get("blocked_reason"))
            if row["status"] == "blocked" and not any(row.get(key) for key in (
                    "metrics", "path_updates", "path_gradient_update_checked", "transmission", "artifacts",
                    "positive_checkpoint_sha256", "negative_checkpoint_sha256", "terminal_only_comparison",
                    "anchored_comparator", "elementwise_accounting", "nir_evaluations")):
                continue
        task = tasks.get(name, {})
        if not isinstance(task, dict):
            task = {}
        _validate_task(checks, task, name, seed, path + ".preregistered_task")
        _validate_module_structure(checks, name, task, row, decisions, path)
        checks.require(row.get("task_sha256") == canonical_sha256(task), path + ".task_sha256",
                       "Module task_sha256 differs from preregistered task canonical digest")
        checks.require(row.get("consumed_input_sources") == task.get("real_input_sources")
                       and isinstance(row.get("consumed_input_sources"), list), path + ".consumed_inputs",
                       "Module consumed_input_sources must match preregistered real_input_sources",
                       missing="consumed_input_sources" not in row)
        checks.require(row.get("executed_axis_masks") == task.get("axis_masks")
                       and isinstance(row.get("executed_axis_masks"), dict), path + ".executed_masks",
                       "Module executed_axis_masks must match preregistered axis_masks",
                       missing="executed_axis_masks" not in row)
        _identity_checks(checks, row.get("identities", {}), expected, path + ".identities")
        checks.require(row.get("evidence_kind") == CONTRACT["evidence_kind"] and type(row.get("seed")) is int
                       and row["seed"] == seed, path + ".kind_and_seed",
                       "Module evidence_kind and seed must match request")
        checks.require(row.get("path_gradient_update_checked") is True, path + ".path_check",
                       "Module path_gradient_update_checked must be True")
        checks.require(row.get("negative_retrained_independently") is True
                       and row.get("negative_reused_positive_checkpoint") is False, path + ".negative_retraining",
                       "Negative arm must be retrained independently without reusing positive checkpoint")
        for key in ("positive_checkpoint_sha256", "negative_checkpoint_sha256", "permutation_mapping_sha256"):
            checks.require(_sha(row.get(key)), path + "." + key,
                           f"Module requires a valid SHA256 for {key}", missing=key not in row)
        checks.require(row.get("positive_checkpoint_sha256") != row.get("negative_checkpoint_sha256"),
                       path + ".independent_checkpoints", "Positive and negative checkpoint SHA256 digests must differ")
        checks.require(row.get("executed_training_budgets") == task.get("training_budgets")
                       and isinstance(row.get("executed_training_budgets"), dict), path + ".executed_budgets",
                       "Module executed_training_budgets must match preregistered training_budgets")
        metrics = row.get("metrics", {})
        if not isinstance(metrics, dict):
            metrics = {}
        for key, operator, threshold in CONTRACT["common_numeric_gates"] + spec["numeric_gates"]:
            checks.numeric(metrics, key, operator, threshold, path + ".metrics")
        _transmission(checks, row, task, decisions, path + ".transmission")
        if name == "film":
            bootstrap = row.get("terminal_only_comparison", {})
            checks.require(bootstrap.get("paired") is True and bootstrap.get("confidence_level") == 0.95
                           and bootstrap.get("units") == ["parent", "state"]
                           and bootstrap.get("evaluation_mask_sha256") == task.get("axis_masks", {}).get("site", {}).get("evaluation_sha256"),
                           path + ".terminal_only_comparison",
                           "FiLM terminal_only_comparison requires paired 95% CI over ['parent', 'state'] on heldout site mask")
            checks.require(bootstrap.get("training_budget") == task.get("training_budgets", {}).get("positive"),
                           path + ".terminal_only_budget",
                           "FiLM terminal_only_comparison training_budget must match positive training budget")
            bounds = (bootstrap.get("ci_low"), bootstrap.get("ci_high"), bootstrap.get("delta_r2"))
            checks.require(all(_number(x) for x in bounds) and bounds[0] <= bounds[1]
                           and bounds[0] == metrics.get("terminal_only_delta_r2_ci_low")
                           and bootstrap.get("replicates") == task.get("paired_bootstrap", {}).get("replicates")
                           and bootstrap.get("seed") == task.get("paired_bootstrap", {}).get("seed"),
                           path + ".terminal_only_interval",
                           "FiLM terminal_only_comparison CI bounds, replicates, and seed must be valid and consistent")
        if name == "condition_anchor":
            _anchored_comparison(checks, row, task, request, path + ".anchored_comparator")
        if name in ("ptm_bridge", "f_slope"):
            for metric, decision, operator in (("negative_transfer_pcc" if name == "ptm_bridge" else "negative_slope_pcc", "negative_zero_pcc_abs_max", "abs<="),
                                               ("negative_transfer_r2" if name == "ptm_bridge" else "negative_slope_r2", "negative_zero_r2_max", "<=")):
                if _number(decisions.get(decision)):
                    checks.numeric(metrics, metric, operator, decisions[decision], path + ".metrics")
                else:
                    checks.add(path + ".metrics." + metric, "blocked",
                               f"contract decision required: {decision} is required to evaluate {metric}")
        if name == "ptm_bridge":
            initial, final = metrics.get("alignment_loss_initial"), metrics.get("alignment_loss_final")
            reduction = decisions.get("bridge_alignment_min_relative_reduction")
            if _number(initial) and _number(final) and initial > 0 and final >= 0 and _number(reduction):
                checks.numeric({"relative_reduction": (initial - final) / initial}, "relative_reduction", ">=", reduction, path + ".alignment")
            else:
                checks.add(path + ".alignment", "blocked",
                           "Bridge alignment relative reduction blocked: missing valid initial/final loss or threshold")
            tail = decisions.get("bridge_alignment_tail_relative_change_max")
            if _number(tail):
                checks.numeric(metrics, "alignment_tail_relative_change", "<=", tail, path + ".metrics")
            else:
                checks.add(path + ".metrics.alignment_tail_relative_change", "blocked",
                           "contract decision required: bridge_alignment_tail_relative_change_max is missing")
        if name == "f_slope":
            _accounting(checks, row, decisions, path + ".accounting")
    status = checks.status()
    report = {"schema": "shared_program_m1_audit_v1", "status": status,
              "architecture_design": design,
              "request_sha256": request_document.sha256, "evidence_sha256": evidence_document.sha256,
              "contract_sha256": hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest(),
              "operationalization_sha256": operationalization_document.sha256 if operationalization_document else None,
              "seal_receipt_sha256": seal_receipt_sha256, "identities": expected, "seed": seed,
              "m0_sealed_by_code_sha256": seal.get("sealed_by_code_sha256") if seal else None,
              "evidence_kind": evidence.get("evidence_kind"), "finished_at": evidence.get("finished_at"),
              "module_status": {name: checks.status("modules." + name) for name in MODULES},
              "checks": checks.items, "missing_requirements": [r for r in checks.items if r["status"] == "blocked"],
              "failed_requirements": [r for r in checks.items if r["status"] == "failed"],
              "m2_allowed": status == "passed", "m3_allowed": False, "m4_allowed": False,
              "training_performed_by_aggregator": False, "scientific_arrays_opened_by_aggregator": 0}
    report["report_sha256"] = canonical_sha256(report)
    return report


def _valid_report(report: Any, schema: str) -> bool:
    if not isinstance(report, dict) or report.get("schema") != schema:
        return False
    digest = report.get("report_sha256")
    payload = {k: v for k, v in report.items() if k != "report_sha256"}
    try:
        return _sha(digest) and digest == canonical_sha256(payload)
    except (ValueError, TypeError):
        return False


def stage_gate(stage: str, *, m1: dict, m2: dict | None = None, m3: dict | None = None,
               user_authorization: dict | None = None, frozen_model: dict | None = None) -> dict:
    """Decide permission from audited milestones; this function never executes them."""
    checks = Checks()
    checks.require(stage in ("M2", "M3", "M4"), "stage", "Stage gate only evaluates M2, M3, or M4")
    valid_m1 = (_valid_report(m1, "shared_program_m1_audit_v1") and m1.get("status") == "passed"
                and m1.get("m2_allowed") is True and m1.get("evidence_kind") == CONTRACT["evidence_kind"]
                and m1.get("module_status") == {name: "passed" for name in MODULES}
                and bool(m1.get("checks")) and all(x.get("status") == "passed" for x in m1["checks"])
                and m1.get("contract_sha256") == hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest()
                and not m1.get("missing_requirements") and not m1.get("failed_requirements"))
    checks.require(valid_m1, "M1", "Valid passed M1 audit report is required", missing=m1 is None)
    if stage in ("M3", "M4"):
        valid_m2 = (_valid_report(m2, "shared_program_m2_audit_v1") and m2.get("status") == "passed"
                    and m2.get("m1_report_sha256") == m1.get("report_sha256")
                    and m2.get("identities") == m1.get("identities") and m2.get("seed") == 1
                    and m2.get("completed_training_stages") == [1, 2, 3]
                    and set(m2.get("completed_ablations", [])) == {"no_film", "terminal_only"}
                    and m2.get("all_required_dev_gates_passed") is True
                    and m2.get("evidence_kind") == "real_training"
                    and bool(m2.get("checks")) and all(x.get("status") == "passed" for x in m2["checks"]))
        checks.require(valid_m2, "M2", "M3 requires a valid passed Seed 1 M2 audit report", missing=m2 is None)
        if isinstance(m2, dict):
            _rms_budget(checks, m2.get("stage1_dynamic_budget", {}), "M2.stage1_dynamic_budget", 0.8)
    if stage == "M4":
        valid_m3 = (_valid_report(m3, "shared_program_m3_audit_v1") and m3.get("status") == "passed"
                    and m3.get("m2_report_sha256") == (m2 or {}).get("report_sha256")
                    and m3.get("seeds") == [1, 2, 3] and m3.get("configuration_frozen") is True
                    and m3.get("identities") == m1.get("identities")
                    and m3.get("evidence_kind") == "real_training"
                    and bool(m3.get("checks")) and all(x.get("status") == "passed" for x in m3["checks"])
                    and m3.get("historical_val_used_for_selection") is False
                    and m3.get("new_sealed_values_read") == 0)
        checks.require(valid_m3, "M3", "M4 requires a valid passed 3-seed M3 audit report", missing=m3 is None)
        model, approval = frozen_model or {}, user_authorization or {}
        model_sha = canonical_sha256(model)
        checks.require(bool(model) and _sha(model.get("configuration_sha256"))
                       and _sha(model.get("code_sha256")) and set(model.get("seed_weight_sha256", {})) == {"1", "2", "3"}
                       and all(_sha(x) for x in model.get("seed_weight_sha256", {}).values())
                       and (m3 or {}).get("frozen_model_sha256") == model_sha,
                       "M4.frozen_model", "M4 requires a verified frozen model matching M3 frozen_model_sha256",
                       missing=not model)
        approved, complete = _timestamp(approval.get("authorized_at")), _timestamp((m3 or {}).get("finished_at"))
        checks.require(approval.get("actor") == "user" and approval.get("scope") == "unlock_NEW_SEALED_VAL"
                       and approval.get("frozen_model_sha256") == model_sha
                       and isinstance(approval.get("authorization_reference"), str) and bool(approval["authorization_reference"])
                       and approved is not None and complete is not None and approved > complete,
                       "M4.user_authorization",
                       "M4 requires explicit post-M3 user authorization bound to frozen_model_sha256",
                       missing=not approval)
    return {"schema": "shared_program_stage_gate_v1", "stage": stage, "status": checks.status(),
            "allowed": checks.status() == "passed", "checks": checks.items, "execution_started": False}


def report_chinese(report: dict) -> str:
    lines = [
        "# Shared Program M1 Audit Report",
        "",
        f"Overall status: **{report['status']}**; M2 allowed: **{report['m2_allowed']}**.",
        "",
        "Only verified real-input semisynthetic measurements with approved operational decisions can pass M1.",
        "",
        "| Module | Status |",
        "|---|---|",
    ]
    lines += [f"| {CONTRACT['modules'][m]['title_zh']} | {report['module_status'][m]} |" for m in MODULES]
    lines += ["", "## Blocking and Failed Requirements", ""]
    issues = report["missing_requirements"] + report["failed_requirements"]
    lines += [f"- `{x['path']}`: {x['status']}; {x['message']}" for x in issues] or ["- None."]
    lines += [
        "",
        "## Verified Digests",
        "",
        f"- Request SHA256: `{report['request_sha256']}`",
        f"- Evidence SHA256: `{report['evidence_sha256']}`",
        f"- M0 Seal Receipt SHA256: `{report['seal_receipt_sha256']}`",
        f"- Report SHA256: `{report['report_sha256']}`",
        "",
        "M3 requires passed M2; M4 requires passed M3 and explicit post-M3 user authorization.",
        "",
    ]
    return "\n".join(lines)


def rejected_input_report(error: Exception) -> dict:
    """Keep invalid metadata or a missing original guard machine-readable."""
    issue = {"path": "input_validation", "status": "blocked",
             "message": "Invalid audit input or missing/mismatched holdout guard; M1 remains blocked",
             "error_type": type(error).__name__, "error": str(error)}
    report = {"schema": "shared_program_m1_audit_v1", "status": "blocked", "request_sha256": None,
              "evidence_sha256": None, "seal_receipt_sha256": None, "identities": {}, "seed": None,
              "contract_sha256": hashlib.sha256(CONTRACT_PATH.read_bytes()).hexdigest(),
              "operationalization_sha256": None, "module_status": {name: "blocked" for name in MODULES},
              "checks": [issue], "missing_requirements": [issue], "failed_requirements": [],
              "m2_allowed": False, "m3_allowed": False, "m4_allowed": False,
              "training_performed_by_aggregator": False, "scientific_arrays_opened_by_aggregator": 0}
    report["report_sha256"] = canonical_sha256(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--operationalization")
    parser.add_argument("--seal-bundle", required=True)
    parser.add_argument("--seal-receipt-sha256", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report-zh", required=True)
    args = parser.parse_args()
    try:
        request = read_document(args.request)
        guard_sha = request.data.get("guard_source_sha256")
        if not isinstance(guard_sha, str) or not guard_sha.strip():
            guard_sha = CONTRACT["guard_source_sha256"]
        guard = _load_original_guard(guard_sha)
        report = audit_m1(request, read_document(args.evidence),
                          seal_bundle_dir=args.seal_bundle, seal_receipt_sha256=args.seal_receipt_sha256,
                          operationalization_document=read_document(args.operationalization) if args.operationalization else None,
                          guard=guard)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        report = rejected_input_report(error)
    for name, text in ((args.out, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
                       (args.report_zh, report_chinese(report))):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(json.dumps({"status": report["status"], "m2_allowed": report["m2_allowed"],
                      "missing_count": len(report["missing_requirements"]),
                      "failed_count": len(report["failed_requirements"])}))
    return 0 if report["m2_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
