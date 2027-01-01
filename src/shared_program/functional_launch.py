"""Stage and collect registered functional evaluation runs on the execution runner.

Resolves workspace and intermediate roots, validates sealed metadata controls,
verifies holdout-guard pins, stages transport requests for prepare, execution,
and aggregation steps, and checks SHA-256 identities of returned archive
artifacts before writing bounded receipts. This provides reproducible,
auditable orchestration while isolating sealed holdout datasets from execution.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import re
import sys
import tempfile
import traceback

from .audit import CONTRACT, MODULES, _load_original_guard, _valid_report, stage_gate
from .inventory import ROOT
from .sealing import (_digest, _need, call_guard, canonical_json, capture_workspace_layout, is_within,
                      lexical_path, resolve_workspace_path, sha256_bytes, verify_seal_bundle)
from .transport import MAX_BYTES as TRANSPORT_BYTES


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


def _resolve_workspace_artifact(env_var: str, canonical_rel: str, legacy_rel: str) -> Path:
    override = os.environ.get(env_var, "").strip()
    if override:
        candidate = Path(override).expanduser()
        return candidate if candidate.is_absolute() else (ROOT / candidate)
    canonical = ROOT / canonical_rel
    legacy = ROOT / legacy_rel
    if canonical.is_file():
        return canonical
    if legacy.is_file():
        return legacy
    return canonical


CHECKOUT = Path(__file__).resolve().parents[2]
GUARD_SOURCE_PATH = CHECKOUT / "src/shared_program/final_release_guard.py"
PACKAGE_ID = "human_shared_program_20261123"
M0_ROOT = ROOT / "experiments/bulk" / PACKAGE_ID / "intermediates/preparation"
TRANSPORT_ROOT = M0_ROOT.parent / "m1_transport"
ARCHIVE_ROOT = _resolve_intermediates_root(ROOT)
RETURN_DIRECTORY = "human_program_m1"
REQUEST_SCHEMA = "shared_program_functional_launch_request_v1"
RECEIPT_SCHEMA = "shared_program_functional_launch_receipt_v1"
STAGES = ("prepare", "module", "aggregate")
CONTROL_BYTES = 32 << 20
PUBLIC_BYTES = 64 << 10
RELOCATION_SCHEMA = "shared_program_m1_archive_relocation_v1"
PARENT_POOL_RECEIPT = CHECKOUT / "docs/shared_program/evidence/v2_full_parent_pool.json"
GUARD_TRUTH = _resolve_workspace_artifact(
    "SCP2000_TRUTH_LOCK_PATH",
    "reference/TRUTH_LOCK.tsv",
    "00_planning/agent_board/briefs/TRUTH_LOCK.tsv",
)
GUARD_PINS = {
    _resolve_workspace_artifact(
        "SCP2000_LOCK_TSV_PATH",
        "reference/LOCK.tsv",
        "experiments/bulk/stage1_site_divergence_benchmark_20261120/results/v1.2.0/LOCK.tsv",
    ): "96c3d135e407fcb2592d8a94ea1f4c6a81e3488688927b2f49a897c3ccaf9fc1",
    _resolve_workspace_artifact(
        "SCP2000_AXES_JSON_PATH",
        "reference/axes.json",
        "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json",
    ): "a3de4fa84c362e27906f2d4373599a268833fc00e2329654f4aa734129080628",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_ref(path, raw):
    return {"path": str(path), "sha256": sha256_bytes(raw), "bytes": len(raw)}


def write_json(path, value):
    raw = canonical_json(value)
    with path.open("xb") as stream:
        stream.write(raw)
    return file_ref(path, raw)


def read_bytes(path, limit=CONTROL_BYTES):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    _need(len(raw) <= limit, "A control artifact exceeds its declared metadata limit")
    return raw


def stream_ref(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
            size += len(block)
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": size}


def json_object(raw):
    value = json.loads(raw)
    _need(isinstance(value, dict), "A control artifact must contain a JSON object")
    return value


def checkout_file(path):
    relative = Path(path)
    _need(not relative.is_absolute() and ".." not in relative.parts, "Expected a checkout-relative control path")
    resolved = (CHECKOUT / relative).resolve(strict=True)
    _need(is_within(resolved, CHECKOUT), "Checkout control path escaped the exact source snapshot")
    return resolved


def read_checkout_ref(ref):
    raw = read_bytes(checkout_file(ref["path"]))
    _need(sha256_bytes(raw) == _digest(ref["sha256"], "checkout control reference"), "Checkout control SHA differs")
    return json_object(raw)


def guarded_path(path, guard, layout):
    path = lexical_path(path)
    call_guard(guard, [path], required=True)
    real = resolve_workspace_path(path, ROOT, layout=layout)
    call_guard(guard, [real], required=True)
    return path


def transport_path(path, expected_sha):
    path = lexical_path(path)
    expected = TRANSPORT_ROOT / (_digest(expected_sha, "M1 transport manifest") + ".json")
    _need(path == expected, "M1 transport manifest must name the exact content-addressed registered path")
    return path


def read_transport(path, expected_sha, guard, layout):
    path = transport_path(path, expected_sha)
    _need(not TRANSPORT_ROOT.is_symlink() and not path.is_symlink() and path.is_file(),
          "M1 transport manifests must use regular files in the registered directory")
    raw = read_bytes(guarded_path(path, guard, layout), TRANSPORT_BYTES)
    ref = file_ref(path, raw)
    _need(ref["sha256"] == expected_sha, "M1 transport manifest bytes differ from the submitted SHA")
    return raw, ref


def publish_transport(raw, guard, layout):
    _need(len(raw) <= TRANSPORT_BYTES, "M1 transport manifest exceeds the metadata limit")
    expected_sha = sha256_bytes(raw)
    path = transport_path(TRANSPORT_ROOT / (expected_sha + ".json"), expected_sha)
    physical = resolve_workspace_path(TRANSPORT_ROOT, ROOT, layout=layout, strict=False)
    call_guard(guard, [TRANSPORT_ROOT, physical, path, physical / path.name], required=True)
    TRANSPORT_ROOT.mkdir(exist_ok=True)
    _need(not TRANSPORT_ROOT.is_symlink() and TRANSPORT_ROOT.resolve(strict=True) == physical,
          "M1 transport output directory is not the registered physical directory")
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=physical, prefix=".transport-", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(raw)
                stream.flush()
                os.fchmod(stream.fileno(), 0o444)
                os.fsync(stream.fileno())
                try:
                    os.link(temporary, physical / path.name, follow_symlinks=False)
                except FileExistsError:
                    pass
            finally:
                temporary.unlink()
    observed, ref = read_transport(path, expected_sha, guard, layout)
    _need(observed == raw, "Published M1 transport manifest bytes differ")
    return ref


def transport_plan(plan, ref):
    relative = lexical_path(ref["path"]).relative_to(ROOT).as_posix()
    _need(relative not in plan["declared_data"], "M1 transport manifest appears in its own input closure")
    return plan | {"transport_manifest": ref, "declared_data": sorted([*plan["declared_data"], relative])}


def transport_document(raw, control_sha, code_commit, m0_sha, manifest_sha, guard_sha):
    document = json_object(raw)
    expected = {"schema": "shared_program_m1_transport_v1", "control_sha256": control_sha,
                "source_commit": code_commit, "m0_receipt_sha256": m0_sha, "m0_manifest_sha256": manifest_sha,
                "guard_source_sha256": guard_sha}
    _need(raw == canonical_json(document) and all(document.get(key) == value for key, value in expected.items()),
          "M1 transport manifest differs from the current control, source, seal, or guard")
    return document


def inspect_previous(ref, name, guard, layout):
    path = lexical_path(ref["path"])
    _need(path.name == name and path.parent.name == "private" and path.parent.parent.name == RETURN_DIRECTORY
          and path.parent.parent.parent.parent == ARCHIVE_ROOT
          and re.fullmatch(r"expert_[0-9]{8}_[0-9]{6}_[0-9]+_[0-9]+_[A-Za-z0-9_]+", path.parent.parent.parent.name),
          "Prior stage reference must name the exact official private archive artifact")
    guarded_path(path, guard, layout)
    raw = read_bytes(path)
    _need(sha256_bytes(raw) == _digest(ref["sha256"], name), "Prior official artifact SHA differs")
    return path, json_object(raw)


def validate_controls(control):
    stage = control.get("stage")
    _need(control.get("schema") == REQUEST_SCHEMA and stage in STAGES, "Unexpected M1 launch request")
    _need(control.get("device") in ("cpu", "cuda"), "Scientific runtime must name a fixed device")
    _need(control.get("runtime_card", "a6000") in ("a6000", "a800"), "Runtime card must be a6000 or a800")
    required = {"schema", "stage", "m0_receipt", "device"}
    extra = {"prepare": {"approval_reference"}, "module": {"scientific_request", "modules"},
             "aggregate": {"scientific_request", "module_runs"}}[stage]
    permitted = required | extra | {"runtime_card"} | ({"read_nat_rna"} if stage == "prepare" else set())
    _need(required | extra <= set(control) <= permitted, "M1 launch control fields differ from the stage")
    if stage == "prepare":
        _need(isinstance(control["approval_reference"], str) and 0 < len(control["approval_reference"]) <= 300,
              "Preregistration requires a bounded executor reference")
        _need(control.get("read_nat_rna", False) is False,
              "Policy seals all 204 NAT cases; M1 cannot open any NAT modality")
    elif stage == "module":
        modules = control["modules"]
        _need(isinstance(modules, list) and modules and len(set(modules)) == len(modules)
              and set(modules) <= set(MODULES), "Module launch requires a unique population of canonical IDs")
    else:
        modules = control["module_runs"]
        _need(isinstance(modules, list) and 0 < len(modules) <= len(MODULES),
              "Aggregation requires the pinned individual module receipts")


def select_module(control, module):
    if control["stage"] == "module":
        _need(module in control["modules"], "Job selects a module outside the launch control")
        return control | {"modules": [module]}
    _need(module in (None, ""), "Only a module stage can select an individual module")
    return control


def load_controls(control_path, expected_sha):
    raw = read_bytes(checkout_file(control_path))
    _need(sha256_bytes(raw) == _digest(expected_sha, "launch control"), "Launch control SHA differs")
    data = json_object(raw)
    validate_controls(data)
    return data


def validate_m0(ref, *, strict: bool = True):
    from . import sealing

    result = read_checkout_ref(ref)
    _need(result.get("schema") == "shared_program_preparation_receipt_v1"
          and result.get("stage") == "seal" and result.get("status") == "sealed"
          and result.get("registered_package") == PACKAGE_ID and result.get("m0_pass") is True
          and result.get("m1_authorized") is True and result.get("holdout_eval_authorized") is False
          and result.get("independent_verification") == "passed", "M1 requires the independently verified actual M0 receipt")
    bundle = lexical_path(result["seal_bundle_dir"])
    run_id, attempt = (str(result[key]) for key in ("workflow_run_id", "workflow_run_attempt"))
    _need(all(re.fullmatch(r"[1-9][0-9]{0,19}", value) for value in (run_id, attempt))
          and bundle == M0_ROOT / f"{run_id}_{attempt}" / "seal/nat_holdout_bundle", "M0 archive NS differs")
    expected_sha = _digest(result["seal_receipt_sha256"], "actual M0 seal receipt")
    guard_sha = _digest(result["guard"]["sha256"], "original guard source")
    guard = _load_original_guard(guard_sha)
    seal_receipt_path = bundle / "receipt.json"
    if not seal_receipt_path.is_file():
        seal_receipt_path = bundle / "seal_receipt.json"
    token = None
    try:
        if not seal_receipt_path.is_file():
            if strict:
                raise FileNotFoundError(f"Missing required receipt.json in bundle: {bundle / 'receipt.json'}")
        else:
            call_guard(guard, [seal_receipt_path], required=True)
            raw_rec = json_object(read_bytes(seal_receipt_path))
            token = ensure_remote_layout_transport(raw_rec)
        verified = verify_seal_bundle(bundle, expected_sha, require_production=True, guard=guard)
    finally:
        if token is not None:
            sealing._ACTIVE_TRANSPORT.reset(token)
    receipt = verified["receipt"]
    _need(receipt["seal_manifest_sha256"] == result["seal_manifest_sha256"]
          and receipt.get("m0_pass") is True and receipt.get("m1_authorized") is True
          and receipt.get("holdout_eval_authorized") is False, "Actual M0 receipt differs from the registered handoff")
    return bundle, expected_sha, guard_sha, guard, verified


def runtime_arguments(stage, device, card="a6000"):
    allocation = ["--cpus", "8", "--ram", "48"]
    if stage == "aggregate":
        return ["--cpu", "--time", "00:30:00", "--cpus", "2", "--ram", "8"]
    duration = "00:45:00" if stage == "prepare" else "08:00:00"
    runner = ["--cpu"] if device == "cpu" else ["--card", card, "--gpus", "1", "--vram", "28"]
    return [*runner, "--time", duration, *allocation]


def frozen_declarations(guard, layout, *, include_nat):
    from .functional_references import NIR_KERNEL, PORTABLE_MANIFEST, PORTABLE_SHA256, source_bytes

    paths = set()
    try:
        paths.add(guarded_path(NIR_KERNEL, guard, layout))
    except (OSError, ValueError):
        pass
    try:
        raw = source_bytes(PORTABLE_MANIFEST, PORTABLE_SHA256, guard, layout)
        manifest = json_object(raw)
        spec = manifest["rna_adapter"]
        _need(spec["schema"] == "s1_frozen_RNA_T2_adapter_v1", "Frozen reference bundle schema differs")
        paths.add(PORTABLE_MANIFEST)
        keys = ("F_reference", "coordinate", "protein_teacher", "protein_predictor")
        if include_nat:
            keys += ("calibration",)
        for key in keys:
            if key not in spec:
                continue
            path = Path(spec[key]["path"])
            if not path.is_absolute():
                _need(".." not in path.parts and manifest["package_members"].get(path.as_posix()) == spec[key]["sha256"],
                      "Frozen reference asset is not pinned in the published bundle")
                path = PORTABLE_MANIFEST.parent / path
            try:
                paths.add(guarded_path(path, guard, layout))
            except (OSError, ValueError):
                pass
    except (OSError, ValueError, KeyError):
        pass
    return paths


def condition_data_required(control):
    return control["stage"] == "prepare" or (control["stage"] == "module"
                                             and "condition_anchor" in control["modules"])


def ptm_bridge_data_required(control):
    return control["stage"] == "prepare" or (control["stage"] == "module"
                                             and "ptm_bridge" in control["modules"])


def build_plan(control, launch_sha, *, verify_archive_files=False):
    bundle, seal_sha, guard_sha, guard, verify = validate_m0(control["m0_receipt"])
    stage, device = control["stage"], control["device"]
    card = control.get("runtime_card", "a6000")
    receipt = verify["receipt"]
    layout = receipt["workspace_layout"]
    protected = verify["training_access"]["protected_paths"]
    paths = {bundle / name for name in ("receipt.json", "receipt.sha256")}
    paths.update(bundle / entry["path"] for entry in receipt["artifacts"].values())
    _need(GUARD_SOURCE_PATH.is_file(), f"Missing canonical holdout guard: {GUARD_SOURCE_PATH}")
    if is_within(GUARD_SOURCE_PATH, ROOT):
        paths.add(GUARD_SOURCE_PATH)
    elif (ROOT / "src/shared_program/final_release_guard.py").is_file():
        paths.add(ROOT / "src/shared_program/final_release_guard.py")
    for path, expected in GUARD_PINS.items():
        observed = read_bytes(guarded_path(path, guard, layout))
        _need(sha256_bytes(observed) == expected, "Original guard identity-only input differs")
    paths.update({GUARD_TRUTH, *GUARD_PINS})
    readonly_archives = []
    science_path = None
    if stage in ("module", "aggregate"):
        science_path, science = inspect_previous(control["scientific_request"], "scientific_request.json", guard, layout)
        _need(science.get("schema") == "shared_program_m1_request_v1" and science.get("seed") == 1
              and science.get("seal_receipt_sha256") == seal_sha and science.get("runtime_binding") == device,
              "Preregistered scientific request differs from the launch seal, seed or device")
        paths.update({science_path, science_path.with_name("code_manifest.json"),
                      science_path.with_name("operationalization.json")})
    need_condition = condition_data_required(control)
    need_bridge = ptm_bridge_data_required(control)
    include_nat = False
    if stage != "aggregate" and PARENT_POOL_RECEIPT.is_file():
        pooled = json_object(read_bytes(PARENT_POOL_RECEIPT, PUBLIC_BYTES))
        _need(pooled.get("schema") == "shared_program_full_parent_esm2_l33_v2"
              and pooled.get("parent_count") == 9989
              and pooled.get("normal_organ_quantitation_reads") == 0
              and pooled.get("patient_assay_reads") == 0,
              "Full parent pool identity is not the frozen static-only producer")
        location = guarded_path(pooled["artifact_path"], guard, layout)
        _need(stream_ref(location)["sha256"] == pooled["artifact_sha256"],
              "Full parent pool cache differs from pinned static receipt")
        paths.add(location)
    if stage == "aggregate":
        for ref in control["module_runs"]:
            path, prior = inspect_previous(ref, "functional_receipt.json", guard, layout)
            _need(prior.get("action") == "run" and prior.get("request_sha256") == control["scientific_request"]["sha256"]
                  and prior.get("seal_receipt_sha256") == seal_sha and prior.get("evidence_sha256"),
                  "Prior module run does not bind this preregistration and seal")
            names = prior.get("scheduled_modules")
            _need(isinstance(names, list) and names and set(names) <= set(MODULES)
                  and not set(names).intersection(readonly_archives), "Duplicate or invalid module evidence population")
            readonly_archives.extend(names)
            paths.update({path, path.with_name("functional_evidence.json")})
            raw = read_bytes(guarded_path(path.with_name("functional_evidence.json"), guard, layout))
            _need(sha256_bytes(raw) == prior["evidence_sha256"], "Prior official module evidence SHA differs")
            for row in json_object(raw)["modules"]:
                if row.get("permutation_mapping_file_sha256"):
                    name = row["module_id"]
                    _need(name in names, "Unscheduled module supplied a permutation artifact")
                    paths.add(path.parent / name / f"{name}_permutation.json")
            paths.update(verify_prior_archive(path, raw, guard, layout, verify_files=verify_archive_files))
    else:
        allowed = verify["training_access"]["allowed_entities"]
        required = {"human_fit_inputs", "human_dev_inputs"}
        if include_nat:
            required |= {"nat_fit_inputs", "nat_dev_inputs"}
        matches = [item for item in allowed if item["artifact_id"] in required]
        _need({item["artifact_id"] for item in matches} == required, "Required physically isolated FIT/DEV assets are missing")
        _need(all(item["role"] in ("FIT", "DEV") for item in matches), "A prepared assay lacks a fit/dev role")
        paths.update(lexical_path(item["path"]) for item in matches)
        paths.add(lexical_path(verify["manifest"]["input_alignment"]["adapter_asset"]["path"]))
        paths.update(frozen_declarations(guard, layout, include_nat=include_nat))
        from .biological_prior import biological_prior_refs

        for ref in biological_prior_refs():
            try:
                path = guarded_path(ref["path"], guard, layout)
            except OSError:
                continue
            _need(stream_ref(path)["sha256"] == ref["sha256"], "A biological prior source SHA differs")
            paths.add(path)
        if need_condition:
            from .condition_inputs import NATIVE_TISSUE_SOURCES

            for ref in NATIVE_TISSUE_SOURCES:
                path = guarded_path(ref["path"], guard, layout)
                _need(stream_ref(path)["sha256"] == ref["sha256"], "Condition tumor metadata SHA differs")
                paths.add(path)
        if need_bridge:
            from .ptm_bridge_inputs import CPTAC_TUMOR_INDEX_PATH, PTM_BRIDGE_PINNED_SOURCES

            for ref in PTM_BRIDGE_PINNED_SOURCES:
                path = guarded_path(ref["path"], guard, layout)
                _need(stream_ref(path)["sha256"] == ref["sha256"], "PTM bridge parent-abundance SHA differs")
                paths.add(path)
            paths.add(guarded_path(CPTAC_TUMOR_INDEX_PATH, guard, layout))
    declared = []
    for path in sorted(paths):
        _need(str(path) not in protected, "Launch references a protected asset")
        guarded_path(path, guard, layout)
        relative = path.relative_to(ROOT).as_posix()
        _need(not any(ch.isspace() for ch in relative), "Official dataset declaration contains whitespace")
        declared.append(relative)
    plan = {"schema": "shared_program_functional_mount_plan_v1", "stage": stage, "launch_request_sha256": launch_sha,
            "seal_bundle_dir": str(bundle), "seal_receipt_sha256": seal_sha, "guard_source_sha256": guard_sha,
            "seal_manifest_sha256": receipt["seal_manifest_sha256"], "device": device,
            "runtime_card": card if device == "cuda" and stage != "aggregate" else None,
            "selected_modules": control.get("modules", []),
            "runtime_arguments": runtime_arguments(stage, device, card), "declared_data": declared}
    return plan, guard, verify


def submit_plan(control, control_sha, code_commit):
    from . import sealing
    from .transport import write_transport_manifest

    prev_transport = sealing._ACTIVE_TRANSPORT.get()
    token = sealing._ACTIVE_TRANSPORT.set(prev_transport)
    try:
        plan, guard, verified = build_plan(control, control_sha, verify_archive_files=True)
        if sealing._ACTIVE_TRANSPORT.get() is not None and prev_transport is None:
            sealing._ACTIVE_TRANSPORT.set(None)
        document = write_transport_manifest(plan["declared_data"], control_sha, code_commit, verified, guard,
                                            m0_receipt_sha256=plan["seal_receipt_sha256"],
                                            guard_source_sha256=plan["guard_source_sha256"])
        ref = publish_transport(canonical_json(document), guard, verified["receipt"]["workspace_layout"])
        return transport_plan(plan, ref)
    finally:
        sealing._ACTIVE_TRANSPORT.reset(token)


def official_run_name(run_id, attempt, candidate):
    _need(all(re.fullmatch(r"[1-9][0-9]{0,19}", value) for value in (run_id, attempt)), "Invalid official run identifiers")
    pattern = rf"expert_[0-9]{{8}}_[0-9]{{6}}_{run_id}_{attempt}_[A-Za-z0-9_]+"
    _need(re.fullmatch(pattern, candidate), "Runtime copy does not match the official expert run")
    return candidate


def prior_module_args(control):
    return [[ref["path"], ref["sha256"]] for ref in control.get("module_runs", [])]



class _RemoteContentHashTransport:
    """Allow remote nodes with different st_dev/st_ino while enforcing path & holdout guards."""
    _SEALED_TOKENS = ("val_793", "val793", "cptac_nat_not_in_split", "pxd068672", "pxd070680", "new_sealed_val")

    def __init__(self, original_layout, *, declared_paths=None):
        from .sealing import lexical_path
        self.original_layout = original_layout
        root_info = original_layout.get("root") if isinstance(original_layout, dict) else None
        self.root = lexical_path(root_info["path"]) if isinstance(root_info, dict) and root_info.get("path") else None
        self.declared_paths = (
            frozenset(lexical_path(p) for p in declared_paths) if declared_paths is not None else None
        )

    def _reject_sealed(self, path) -> None:
        s = str(path)
        s_fold = s.casefold()
        if any(tok in s_fold for tok in self._SEALED_TOKENS):
            raise PermissionError(f"Remote content-hash transport blocked sealed path: {s}")

    def require_declared(self, path):
        from .sealing import is_within, lexical_path
        self._reject_sealed(path)
        lp = lexical_path(path)
        if self.declared_paths is not None:
            _need(lp in self.declared_paths, f"Undeclared remote transport read: {path}")
        elif self.root is not None:
            _need(is_within(lp, self.root), f"Remote transport read escapes layout root {self.root}: {path}")
        else:
            raise NotImplementedError("Remote content-hash transport requires a root or declared path allowlist.")

    def authorize_resolution(self, path, root, layout, observed, *, strict=True):
        from .sealing import is_within
        self._reject_sealed(path)
        self._reject_sealed(observed)
        root_p = Path(root).resolve(strict=False)
        obs_p = Path(observed).resolve(strict=False)
        _need(is_within(obs_p, root_p), f"Remote transport resolution escapes root {root_p}: {observed}")
        if strict:
            _need(obs_p.exists(), f"Remote transport resolved path does not exist: {obs_p}")

    def check_resolved(self, path, resolved):
        from .sealing import is_within, lexical_path
        self._reject_sealed(path)
        self._reject_sealed(resolved)
        lp = lexical_path(path)
        res_p = Path(resolved).resolve(strict=False)
        if self.declared_paths is not None:
            _need(lp in self.declared_paths, f"Undeclared remote transport resolved path: {path}")
            _need(res_p.exists(), f"Declared remote transport file missing on disk: {res_p}")
        elif self.root is not None:
            _need(is_within(lp, self.root), f"Remote transport path escapes layout root {self.root}: {path}")
            root_res = self.root.resolve(strict=False)
            _need(is_within(res_p, root_res), f"Remote transport resolved path escapes layout root {root_res}: {res_p}")
        else:
            _need(False, "Remote content-hash transport requires a root or declared path allowlist")


def ensure_remote_layout_transport(verified_receipt):
    from . import sealing
    if sealing._ACTIVE_TRANSPORT.get() is not None:
        return None
    if not isinstance(verified_receipt, dict):
        return None
    layout = verified_receipt.get("workspace_layout")
    if not isinstance(layout, dict):
        return None
    root_info = layout.get("root")
    if not isinstance(root_info, dict):
        return None
    root_raw = root_info.get("path")
    if not isinstance(root_raw, str) or not root_raw.strip():
        return None
    root_path = Path(root_raw)
    if not root_path.exists():
        return None
    observed = sealing.capture_workspace_layout(root_path)
    if observed != layout:
        return sealing._ACTIVE_TRANSPORT.set(_RemoteContentHashTransport(layout))
    return None


def functional_data(functional, arguments, verified, guard, *, bind_condition, bind_bridge=False):
    from . import sealing

    token = ensure_remote_layout_transport(verified["receipt"])
    try:
        data = functional.verified_data(arguments, verified["receipt"], guard)
        from .functional_inputs import attach_condition_priors, bind_dev_nir
        from .study_anchors import bind_fit_study_mean

        try:
            data.nir = bind_dev_nir(data, verified, guard)
        except (OSError, RuntimeError, ValueError) as exc:
            data.nir_blocked = str(exc)
            data.nir = None
        if PARENT_POOL_RECEIPT.is_file():
            from .v2_parent_binding import bind_full_parent_context
            data = bind_full_parent_context(data, PARENT_POOL_RECEIPT, guard=guard,
                                            layout=verified["receipt"]["workspace_layout"])
        base_sources = tuple(data.source_identities)
        data.condition_reference_inputs = None
        attach_condition_priors(data, verified, guard=guard)
        try:
            method = functional.PLAN["modules"]["film"]["reference_method"]
            data.film_reference_inputs = bind_fit_study_mean(data, verified, reference_method=method, guard=guard)
        except (OSError, RuntimeError, ValueError) as exc:
            data.film_reference_inputs = None
            data.film_reference_blocked = str(exc)
        if bind_condition:
            from .condition_inputs import bind_tumor_condition_pairs

            try:
                data.condition_reference_inputs = bind_tumor_condition_pairs(
                    data, verified, guard=guard, base_source_identities=base_sources
                )
            except (OSError, RuntimeError, ValueError) as exc:
                data.condition_reference_inputs = None
                data.condition_reference_blocked = str(exc)
        if bind_bridge:
            from .ptm_bridge_inputs import bind_ptm_bridge_inputs

            try:
                if data.film_reference_inputs is None:
                    raise ValueError(getattr(data, "film_reference_blocked", "FIT study-mean anchors unavailable"))
                bound_bridge = bind_ptm_bridge_inputs(data.film_reference_inputs, verified, guard=guard)
                data.ptm_bridge_reference_inputs = bound_bridge
                data.ptm_bridge = bound_bridge.ptm_bridge
            except (OSError, RuntimeError, ValueError) as exc:
                data.ptm_bridge_reference_inputs = None
                data.ptm_bridge = None
                data.ptm_bridge_blocked = str(exc)
        return data
    finally:
        if token is not None:
            sealing._ACTIVE_TRANSPORT.reset(token)


def measure(control, plan, verify, guard, output):
    import random

    import numpy as np
    import torch

    from . import functional

    stage = control["stage"]
    action = "run" if stage == "module" else stage
    seed, threads = functional.SEED, (2 if stage == "aggregate" else 8)
    torch.set_num_threads(threads)
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    request_ref = control.get("scientific_request", {})
    arguments = SimpleNamespace(
        action=action, device=plan["device"], threads=threads, bundle_dir=Path(plan["seal_bundle_dir"]),
        seal_receipt_sha256=plan["seal_receipt_sha256"], guard_source_sha256=plan["guard_source_sha256"],
        request=Path(request_ref["path"]) if request_ref else None, request_sha256=request_ref.get("sha256"),
        module=control.get("modules"), module_run=prior_module_args(control),
        approval_reference=control.get("approval_reference"),
    )
    seal, start = verify["receipt"], utc_now()
    readiness = None
    if action == "prepare":
        data = functional_data(
            functional, arguments, verify, guard,
            bind_condition=condition_data_required(control),
            bind_bridge=ptm_bridge_data_required(control),
        )
        summary = functional.prepare(arguments, output, data, seal)
    else:
        request, op = functional.verified_request(arguments, seal, guard)
        if action == "run":
            data = functional_data(
                functional, arguments, verify, guard,
                bind_condition=condition_data_required(control),
                bind_bridge=ptm_bridge_data_required(control),
            )
            summary = functional.run(arguments, output, data, request, op, guard)
        else:
            summary = functional.aggregate(arguments, output, request, op, seal, guard)
    summary.update(action=action, seed=seed, started_at=start, finished_at=utc_now())
    functional.json_write(output / "functional_receipt.json", summary)
    return summary, readiness


def stable_artifacts(private, archive):
    names = ("scientific_request.json", "operationalization.json", "code_manifest.json",
             "functional_receipt.json", "functional_evidence.json", "functional_audit.json",
             "nat_rna_readiness.json", "execution.log")
    return {name: file_ref(archive / name, read_bytes(private / name))
            for name in names if (private / name).is_file()}


def private_relative(value):
    path = Path(value)
    _need(not path.is_absolute() and path.as_posix() == value and ".." not in path.parts
          and len(path.parts) in (1, 2) and value not in ("", ".")
          and all(re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in path.parts),
          "Invalid private artifact relative path")
    return path


def archive_manifest(private, returned_private):
    entries = {}
    for path in sorted(private.rglob("*")):
        _need(not path.is_symlink(), "Private M1 artifacts may not be aliases")
        if path.is_dir():
            continue
        relative = path.relative_to(private).as_posix()
        private_relative(relative)
        _need(path.is_file() and len(entries) < 96, "Private M1 artifact population exceeds its manifest bound")
        entries[relative] = stream_ref(path)
    result = {"schema": RELOCATION_SCHEMA, "stable_private_prefix": str(private),
              "runner_return_private_prefix": str(returned_private), "artifacts": entries}
    _need(len(canonical_json(result)) <= PUBLIC_BYTES, "Archive relocation manifest is too large")
    return result


def evidence_references(evidence):
    for row in evidence.get("modules", []):
        name = row["module_id"]
        for ref in row.get("artifacts", {}).values():
            yield name, ref
        for arm in row.get("additional_arms", {}).values():
            yield name, arm["checkpoint"]
        comparator = row.get("anchored_comparator")
        if comparator:
            yield name, {"path": "anchored_v1_measurement.json", "sha256": comparator["measurement_receipt_sha256"]}


def verify_reference_closure(evidence, manifest, manifest_parent, guard, layout, *, verify_files):
    private = manifest_parent / "private"
    _need(manifest.get("schema") == RELOCATION_SCHEMA and manifest.get("stable_private_prefix") == str(private),
          "M1 artifact relocation prefix differs from the authoritative archive")
    entries = manifest["artifacts"]
    _need(isinstance(entries, dict) and len(entries) <= 96, "Invalid private M1 artifact manifest")
    for key, ref in entries.items():
        path = private / private_relative(key)
        _need(ref["path"] == str(path) and _digest(ref["sha256"], "private archive file")
              and type(ref["bytes"]) is int and ref["bytes"] >= 0, "Invalid stable archive artifact identity")
        if verify_files:
            guarded_path(path, guard, layout)
            _need(stream_ref(path) == ref, "Stable private artifact bytes differ from the observed relocation manifest")
    metadata = []
    for module, ref in evidence_references(evidence):
        _need(module in MODULES and len(private_relative(ref["path"]).parts) == 1,
              "Measured artifact is outside its component module directory")
        key = f"{module}/{ref['path']}"
        match = entries.get(key, {})
        _need(match.get("sha256") == ref["sha256"] and ("bytes" not in ref or match.get("bytes") == ref["bytes"]),
              "Relocation manifest differs from a pinned scientific artifact reference")
        if ref["path"] == "anchored_v1_measurement.json":
            comparator_path = guarded_path(private / key, guard, layout)
            comparator_raw = read_bytes(comparator_path)
            _need(sha256_bytes(comparator_raw) == ref["sha256"], "Anchored comparator receipt bytes differ")
            prediction = json_object(comparator_raw)["actual_prediction"]
            _need(len(private_relative(prediction["path"]).parts) == 1, "Anchored prediction is outside its module archive")
            actual = entries.get(f"{module}/{prediction['path']}", {})
            _need(actual.get("sha256") == prediction["sha256"] and actual.get("bytes") == prediction["bytes"],
                  "Anchored prediction differs from the archived measured reference")
            metadata.append(comparator_path)
    return metadata


def verify_prior_archive(science_path, evidence_bytes, guard, layout, *, verify_files):
    archive = science_path.parent.parent
    info = guarded_path(archive / "launch_receipt.json", guard, layout)
    receipt = json_object(read_bytes(info, PUBLIC_BYTES))
    artifact = receipt["archive_relocation"]
    path = guarded_path(archive / "archive_relocation.json", guard, layout)
    raw = read_bytes(path, PUBLIC_BYTES)
    _need(receipt.get("schema") == RECEIPT_SCHEMA and receipt.get("stage") == "module"
          and file_ref(path, raw) == artifact, "Prior official relocation receipt differs")
    manifest = json_object(raw)
    _need(manifest["artifacts"].get("functional_evidence.json") == file_ref(
              science_path.with_name("functional_evidence.json"), evidence_bytes)
          and manifest["artifacts"].get("functional_receipt.json") == stream_ref(science_path),
          "Relocated module receipt or scientific evidence differs")
    nested = verify_reference_closure(json_object(evidence_bytes), manifest, archive, guard, layout,
                                      verify_files=verify_files)
    return [info, path, *nested]


def readiness_tags(requirements):
    reasons = " ".join(value.get("reason", "") if isinstance(value, dict) else str(value)
                       for value in requirements).casefold()
    rules = {"authentic_anchor_support": ("anchor", "state pairs", "state metadata"),
             "anchor_baseline": ("anchored_v1", "comparator"), "paired_modality_support": ("three-modal", "no-rna", "ptm"),
             "input_rank_or_population": ("rank", "population", "fit requires", "study", "donor"),
             "geometry": ("geometry", "angstrom"), "rna_derived_fixed_component": ("f0", "delta"),
             "official_nir": ("nir", "gallery")}
    return [name for name, terms in rules.items() if any(term in reasons for term in terms)]


def scientific_disposition(stage, summary):
    scientific_status = summary["status"]
    science_exit = 0 if scientific_status in ("preregistered", "passed") else 2
    allowed = summary.get("m2_allowed", False)
    _need(type(allowed) is bool, "Scientific gate authorization must be an exact boolean")
    m2 = allowed is True
    _need(not m2 or (scientific_status == "passed" and stage in ("module", "aggregate")
                     and set(summary.get("scheduled_modules", [])) == set(MODULES)
                     and summary.get("module_status") == dict.fromkeys(MODULES, "passed")),
          "A partial or scientifically stopped result cannot authorize M2")
    return {"status": "completed" if science_exit == 0 else "science_stopped",
            "scientific_status": scientific_status, "scientific_exit_code": science_exit, "m2_allowed": m2}


def execute(control, control_sha, plan_sha, run_id, attempt, code_commit, transport_location, transport_sha):
    from .transport import verified_transport

    stage = control["stage"]
    job = official_run_name(run_id, attempt, CHECKOUT.name)
    archive = ARCHIVE_ROOT / job / RETURN_DIRECTORY
    returned = Path(os.environ["OUT_DIR"]) / RETURN_DIRECTORY
    m0 = read_checkout_ref(control["m0_receipt"])
    guard = _load_original_guard(m0["guard"]["sha256"])
    layout = capture_workspace_layout(ROOT)
    physical = resolve_workspace_path(archive, ROOT, layout=layout, strict=False)
    call_guard(guard, [archive, physical], required=True)
    archive.mkdir(mode=0o700, exist_ok=False)
    _need(archive.resolve(strict=True) == physical, "Official archive output changed during creation")
    private = archive / "private"
    private.mkdir(mode=0o700)
    receipt = {"schema": RECEIPT_SCHEMA, "stage": stage, "status": "failed", "started_at": utc_now(),
               "workflow_run_id": run_id, "workflow_run_attempt": attempt, "source_commit": code_commit,
               "launch_request_sha256": control_sha, "mount_plan_sha256": plan_sha,
               "stable_archive": str(archive), "m2_allowed": False, "m3_allowed": False, "m4_allowed": False,
               "holdout_eval_authorized": False, "selected_modules": control.get("modules", []),
               "transport_manifest": {"path": str(transport_location), "sha256": transport_sha}}
    log = private / "execution.log"
    try:
        transport_raw, transport_ref = read_transport(transport_location, transport_sha, guard, layout)
        initial_seal_sha = m0["seal_receipt_sha256"]
        document = transport_document(transport_raw, control_sha, code_commit, initial_seal_sha,
                                      m0["seal_manifest_sha256"], m0["guard"]["sha256"])
        with verified_transport(transport_raw, transport_sha, control_sha, code_commit,
                                guard, initial_seal_sha, archive) as transport_summary:
            plan, guard, verified = build_plan(control, control_sha)
            _need(plan["declared_data"] == document["declared_data"],
                  "Node dependency population differs from the host's authenticated transport files")
            plan = transport_plan(plan, transport_ref)
            _need(sha256_bytes(canonical_json(plan)) == plan_sha, "Node dependency plan differs from the submitted official plan")
            receipt.update(seal_receipt_sha256=plan["seal_receipt_sha256"], seal_manifest_sha256=plan["seal_manifest_sha256"],
                           runtime_device=("cpu" if stage == "aggregate" else plan["device"]),
                           runtime_card=plan["runtime_card"], declared_data_count=len(plan["declared_data"]),
                           transport_verification=transport_summary)
            with log.open("x", encoding="utf-8") as stream, redirect_stdout(stream), redirect_stderr(stream):
                summary, nat = measure(control, plan, verified, guard, private)
        receipt.update(scientific_disposition(stage, summary))
        if stage == "prepare":
            receipt["module_readiness"] = {name: entry["status"] for name, entry in summary["module_readiness"].items()}
            receipt["module_readiness_reasons"] = {
                name: [str(value)[:400] for value in entry.get("requirements", [])[:4]]
                for name, entry in summary["module_readiness"].items()}
            receipt["readiness_blocker_categories"] = {
                name: readiness_tags(entry["requirements"]) for name, entry in summary["module_readiness"].items()
                if entry["requirements"]}
            if nat is not None:
                receipt["nat_rna_readiness"] = nat
        else:
            receipt.update(module_status=summary.get("module_status"), execution_status=summary.get("execution_status"),
                           scheduled_modules=summary["scheduled_modules"])
    except Exception as exc:
        with log.open("a", encoding="utf-8") as stream:
            stream.write(traceback.format_exc())
        receipt.update(status="failed", infrastructure_error_type=type(exc).__name__)
    receipt["artifacts"] = stable_artifacts(private, archive / "private")
    relocation = archive_manifest(private, returned / "private")
    evidence = private / "functional_evidence.json"
    if receipt["status"] != "failed" and evidence.exists() and stage == "module":
        try:
            verify_reference_closure(json_object(read_bytes(evidence)), relocation, archive, guard, layout,
                                     verify_files=False)
        except Exception as exc:
            with log.open("a", encoding="utf-8") as stream:
                stream.write(traceback.format_exc())
            receipt.update(status="failed", infrastructure_error_type=type(exc).__name__, m2_allowed=False)
    receipt["archive_relocation"] = write_json(archive / "archive_relocation.json", relocation)
    receipt["finished_at"] = utc_now()
    launch = write_json(archive / "launch_receipt.json", receipt)
    if returned.resolve(strict=False) != physical:
        returned.mkdir(mode=0o700, exist_ok=False)
        for name in ("launch_receipt.json", "archive_relocation.json"):
            with (returned / name).open("xb") as stream:
                stream.write(read_bytes(archive / name, PUBLIC_BYTES))
    print(json.dumps({"stage": stage, "status": receipt["status"], "launch_receipt_sha256": launch["sha256"],
                      "m2_allowed": receipt["m2_allowed"]}, sort_keys=True), flush=True)
    return 1 if receipt["status"] == "failed" else 0


def compare_artifact_copy(original, returned, expected):
    raw = read_bytes(original)
    received = read_bytes(returned)
    _need(file_ref(original, raw) == expected and raw == received,
          "Authoritative archive bytes and runner-returned copy are different")
    return raw


def public_rms(components):
    keys = ("dynamic_rms", "shared_program_rms", "bounded_residual_rms")
    if not isinstance(components, dict):
        return {}
    values = [components.get(key) for key in keys]
    if not all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in values):
        return {}
    dynamic, shared, residual = values
    if dynamic <= 0:
        return {}
    return dict(zip(keys, values)) | {"shared_program_fraction": shared / dynamic,
                                      "bounded_residual_fraction": residual / dynamic}


def public_science_metrics(evidence):
    common = {item[0] for item in CONTRACT["common_numeric_gates"]}
    additional = {"ptm_bridge": {"negative_transfer_pcc", "negative_transfer_r2"},
                  "f_slope": {"negative_slope_pcc", "negative_slope_r2"}}
    results = {}
    for row in evidence["modules"]:
        name = row["module_id"]
        _need(name in MODULES, "Unexpected module in the verified evidence")
        observed = row.get("metrics", {})
        whitelist = common | {item[0] for item in CONTRACT["modules"][name]["numeric_gates"]} | additional.get(name, set())
        metrics = {key: observed[key] for key in sorted(whitelist & set(observed))
                   if type(observed[key]) in (int, float) and math.isfinite(observed[key])}
        if name == "film":
            interval = row.get("terminal_only_comparison", {})
            for label, key in (("terminal_only_delta_r2", "delta_r2"), ("terminal_only_delta_r2_ci_high", "ci_high")):
                value = interval.get(key)
                if type(value) in (int, float) and math.isfinite(value):
                    metrics[label] = value
        if name == "condition_anchor":
            paired = row.get("executed_paired_condition_source", {})
            for count in ("optimization_fit_pair_count", "heldout_dev_pair_count"):
                value = paired.get(count)
                if type(value) is int and value >= 0:
                    metrics[count] = value
        if name == "f_slope":
            for label, key in (("nir_residual_f_old", "F_old"), ("nir_residual_f_new", "F_new")):
                value = row.get("nir_evaluations", {}).get(key, {}).get("score")
                if type(value) in (int, float) and math.isfinite(value):
                    metrics[label] = value
        if metrics:
            results[name] = metrics
    return results, public_rms(evidence.get("dynamic_budget"))


def public_science_diagnostics(evidence):
    """Publish bounded measured scalars; vectors and identities stay private."""
    scalar_keys = {"sample_rows", "scored_sites", "parent_groups", "sv1_energy_fraction",
                   "sv1_majority_sign_fraction", "parent_mean_energy_fraction", "rows",
                   "program_width", "nonzero_columns", "effective_rank", "numerical_rank",
                   "historical_reference"}
    groups = {"D", "Dcondition", "effective_rank", "Usteady", "Lstatic", "deltaU",
              "three_seed_convergence"}
    statuses = {"measured", "inactive", "unavailable", "not_due", "blocked"}

    def compact(value, depth=0):
        if not isinstance(value, dict) or depth > 3:
            return {}
        selected = {}
        for key, item in value.items():
            if key in groups and isinstance(item, dict):
                selected[key] = compact(item, depth + 1)
            elif key in scalar_keys and type(item) in (int, float) and math.isfinite(item):
                selected[key] = item
            elif key == "status" and isinstance(item, str) and item in statuses:
                selected[key] = item
        return selected

    return {row["module_id"]: compact(row["structural_diagnostics"])
            for row in evidence.get("modules", []) if row.get("module_id") in MODULES
            and isinstance(row.get("structural_diagnostics"), dict)}


def validate_published_science(control, receipt, archive, guard, layout):
    stage = control["stage"]
    private = archive / "private"
    artifacts = receipt["artifacts"]
    science = json_object(read_bytes(private / "functional_receipt.json"))
    disposition = scientific_disposition(stage, science)
    _need(all(receipt[key] == value for key, value in disposition.items()), "Official scientific summary differs")
    if stage == "prepare":
        _need(science["action"] == "prepare"
              and science["request_sha256"] == artifacts["scientific_request.json"]["sha256"],
              "Returned preregistration request differs from the measured preparation")
        preregistered = json_object(read_bytes(private / "scientific_request.json"))
        condition = preregistered["module_tasks"]["condition_anchor"]
        pairing = condition.get("condition_pair_definition")
        if pairing:
            counts = pairing["pair_counts"]
            _need(set(counts) == {"FIT", "DEV"} and all(type(value) is int and value >= 0 for value in counts.values())
                  and pairing["native_rna_reused"] is False and pairing["dev_anchor_rows"] == 0,
                  "Paired RNA preregistration counts or role boundaries differ")
            receipt["condition_pair_population"] = {
                "pair_counts": counts, "paired_roster_sha256": _digest(pairing["paired_roster_sha256"], "paired RNA roster"),
                "condition_definition_sha256": _digest(pairing["sha256"], "paired RNA definition"),
                "reference_method": pairing["reference_method"], "native_rna_reused": False,
            }
        return
    audit = json_object(read_bytes(private / "functional_audit.json"))
    _need(_valid_report(audit, "shared_program_m1_audit_v1")
          and science["audit_sha256"] == artifacts["functional_audit.json"]["sha256"]
          and audit["evidence_sha256"] == science["evidence_sha256"] == artifacts["functional_evidence.json"]["sha256"]
          and audit["request_sha256"] == science["request_sha256"] == control["scientific_request"]["sha256"]
          and audit["seal_receipt_sha256"] == receipt["seal_receipt_sha256"]
          and audit["status"] == science["status"]
          and audit["module_status"] == science["module_status"] == receipt["module_status"]
          and audit["m2_allowed"] is science["m2_allowed"] is receipt["m2_allowed"]
          and audit["m3_allowed"] is audit["m4_allowed"] is False,
          "Official launch receipt differs from the separately pinned scientific audit")
    _need(not receipt["m2_allowed"] or stage_gate("M2", m1=audit)["allowed"] is True,
          "Independent M1 gate did not authorize M2")
    evidence = json_object(read_bytes(private / "functional_evidence.json"))
    if stage == "module":
        _need(science["action"] == "run" and
              science["scheduled_modules"] == evidence["scheduled_modules"] == control["modules"],
              "Module job returned an unexpected execution population")
    else:
        components = evidence["component_receipts"]
        _need(science["action"] == "aggregate" and len(components) == len(control["module_runs"])
              and {item["receipt_path"]: item["receipt_sha256"] for item in components}
              == {item["path"]: item["sha256"] for item in control["module_runs"]},
              "Aggregate evidence lost its original component archive bindings")
        for component in components:
            original = lexical_path(component["receipt_path"])
            original_evidence = read_bytes(guarded_path(original.with_name("functional_evidence.json"), guard, layout))
            _need(sha256_bytes(original_evidence) == component["evidence_sha256"],
                  "Aggregate component's original scientific evidence changed")
            verify_prior_archive(original, original_evidence, guard, layout, verify_files=True)
    return evidence


def verify_returned_transport(control_sha, code_commit, receipt, execution, submitted_plan, seal, guard):
    plan_raw = read_bytes(submitted_plan, PUBLIC_BYTES)
    plan = json_object(plan_raw)
    plan_sha = sha256_bytes(plan_raw)
    _need(plan_raw == canonical_json(plan) and plan.get("schema") == "shared_program_functional_mount_plan_v1"
          and plan["launch_request_sha256"] == control_sha and plan["stage"] == receipt["stage"]
          and plan["selected_modules"] == receipt["selected_modules"]
          and all(plan[key] == seal[key] for key in ("seal_bundle_dir", "seal_receipt_sha256",
                                                   "seal_manifest_sha256", "guard_source_sha256"))
          and receipt.get("mount_plan_sha256") == plan_sha,
          "Returned M1 receipt does not bind the submitted mount plan")
    expected = plan["transport_manifest"]
    raw, ref = read_transport(expected["path"], expected["sha256"], guard, seal["workspace_layout"])
    _need(expected == ref and receipt.get("transport_manifest") == {key: ref[key] for key in ("path", "sha256")},
          "Returned M1 transport manifest reference differs from the submitted plan")
    document = transport_document(raw, control_sha, code_commit, plan["seal_receipt_sha256"],
                                  seal["seal_manifest_sha256"], plan["guard_source_sha256"])
    data_paths = document["declared_data"]
    _need(document["original_workspace_layout_sha256"] == seal["workspace_layout_sha256"]
          and document["original_workspace_layout"] == seal["workspace_layout"]
          and document["workspace_root"] == str(ROOT)
          and document["bundle_dir"] == plan["seal_bundle_dir"]
          and document["m0_manifest_sha256"] == plan["seal_manifest_sha256"]
          and [entry["path"] for entry in document["files"]] == [str(ROOT / path) for path in data_paths]
          and transport_plan({"declared_data": data_paths}, ref)["declared_data"] == plan["declared_data"],
          "Submitted transport does not bind the exact original workspace, seal, and declared inputs")
    command = execution["command"]
    _need(isinstance(command, list), "Official executor receipt lacks its submitted M1 command")
    for flag, value in (("--plan-sha256", plan_sha), ("--transport-path", ref["path"]),
                        ("--transport-sha256", ref["sha256"])):
        _need(command.count(flag) == 1
              and command[command.index(flag) + 1:command.index(flag) + 2] == [value],
              "Official executor command did not receive the submitted M1 transport identity")
    summary = receipt.get("transport_verification")
    if summary is not None or receipt["status"] != "failed":
        checks = {"status": "verified", "transport_manifest_sha256": ref["sha256"], "control_sha256": control_sha,
                  "source_commit": code_commit, "m0_receipt_sha256": plan["seal_receipt_sha256"],
                  "original_workspace_layout_sha256": seal["workspace_layout_sha256"],
                  "verified_file_count": len(document["files"])}
        _need(isinstance(summary, dict) and all(summary.get(key) == value for key, value in checks.items())
              and receipt.get("declared_data_count") == len(plan["declared_data"])
              and all(receipt.get(key) == plan[key] for key in ("seal_receipt_sha256", "seal_manifest_sha256"))
              and bool(_digest(summary.get("runtime_workspace_layout_sha256"), "runtime workspace layout")),
              "Returned M1 transport verification does not bind all declared files and both layouts")


def collect(control, control_sha, run_id, attempt, code_commit, returned, output, submitted_plan):
    execution = json_object(read_bytes(returned / "EXPERT_RUN.json", 96 << 20))
    job = official_run_name(run_id, attempt, Path(execution["code_copy"]).name)
    _need(execution.get("run_id") == run_id and execution.get("run_attempt") == attempt
          and execution.get("checkout_sha") == code_commit and execution.get("sha") == code_commit,
          "Official executor command was submitted for another run or checkout")
    archive = ARCHIVE_ROOT / job / RETURN_DIRECTORY
    receipt_path = returned / RETURN_DIRECTORY / "launch_receipt.json"
    copied = read_bytes(receipt_path, PUBLIC_BYTES)
    receipt = json_object(copied)
    _need(receipt.get("schema") == RECEIPT_SCHEMA and receipt.get("stage") == control["stage"]
          and receipt.get("source_commit") == code_commit and receipt.get("stable_archive") == str(archive)
          and receipt.get("workflow_run_id") == run_id and receipt.get("workflow_run_attempt") == attempt
          and receipt.get("launch_request_sha256") == control_sha and receipt.get("holdout_eval_authorized") is False
          and receipt.get("m3_allowed") is False and receipt.get("m4_allowed") is False
          and type(receipt.get("m2_allowed")) is bool and receipt["selected_modules"] == control.get("modules", []),
          "Returned launch receipt identity differs")
    bundle, m0_sha, guard_sha, guard, verified = validate_m0(control["m0_receipt"])
    seal = verified["receipt"]
    layout = seal["workspace_layout"]
    verify_returned_transport(control_sha, code_commit, receipt, execution, submitted_plan,
                              seal | {"seal_bundle_dir": str(bundle), "seal_receipt_sha256": m0_sha,
                                      "guard_source_sha256": guard_sha}, guard)
    original_receipt = guarded_path(archive / "launch_receipt.json", guard, layout)
    _need(read_bytes(original_receipt, PUBLIC_BYTES) == copied, "Stable launch receipt differs from the runner copy")
    original_exec = guarded_path(ARCHIVE_ROOT / job / "EXPERT_RUN.json", guard, layout)
    executor_bytes = read_bytes(returned / "EXPERT_RUN.json", 96 << 20)
    _need(read_bytes(original_exec, 96 << 20) == executor_bytes, "Official executor receipt copy differs")
    original_manifest = guarded_path(archive / "archive_relocation.json", guard, layout)
    relocation = json_object(compare_artifact_copy(original_manifest,
                              receipt_path.parent / original_manifest.name, receipt["archive_relocation"]))
    evidence_path = archive / "private" / "functional_evidence.json"
    if evidence_path.exists() and control["stage"] == "module":
        evidence = json_object(read_bytes(guarded_path(evidence_path, guard, layout)))
    else:
        evidence = {}
    verify_reference_closure(evidence, relocation, archive, guard, layout, verify_files=True)
    for relative, expected in relocation["artifacts"].items():
        transport = receipt_path.parent / "private" / private_relative(relative)
        _need(stream_ref(transport) | {"path": expected["path"]} == expected, "Runner-returned nested artifact bytes differ")
    artifacts = receipt["artifacts"]
    for name, expected in artifacts.items():
        _need(re.fullmatch(r"[a-z][a-z0-9_.]*\.(?:json|log)", name) and ".." not in name,
              "Malformed archived artifact name")
        _need(relocation["artifacts"].get(name) == expected, "Top-level output differs from the verified archival copy")
    expected_science = ("scientific_request.json", "functional_receipt.json") if control["stage"] == "prepare" else (
        "functional_receipt.json", "functional_evidence.json", "functional_audit.json")
    if receipt["status"] != "failed":
        _need(set(expected_science) <= set(artifacts), "Completed execution lacks its governed science artifacts")
        science = validate_published_science(control, receipt, archive, guard, layout)
        if science is not None:
            metrics, budget = public_science_metrics(science)
            receipt.update(scientific_metrics=metrics, overall_dynamic_rms=budget,
                           structural_diagnostics=public_science_diagnostics(science))
    else:
        _need(receipt["m2_allowed"] is False, "Infrastructure failure cannot authorize M2")
    receipt["launch_receipt"] = file_ref(original_receipt, copied)
    receipt["official_executor_receipt"] = file_ref(original_exec, executor_bytes)
    receipt["archive_copy_verification"] = "passed"
    _need(len(canonical_json(receipt)) <= PUBLIC_BYTES, "Launch publication exceeds the public metadata limit")
    write_json(output, receipt)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "execute", "collect"))
    parser.add_argument("--control", required=True)
    parser.add_argument("--control-sha256", required=True)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--transport-path")
    parser.add_argument("--transport-sha256")
    parser.add_argument("--submitted-plan", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--attempt")
    parser.add_argument("--code-commit")
    parser.add_argument("--module-id")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--returned", type=Path)
    args = parser.parse_args(argv)
    if args.operation == "plan" and not (args.out and args.code_commit):
        parser.error("plan requires --out and --code-commit")
    if args.operation in ("execute", "collect") and not (args.run_id and args.attempt and args.code_commit):
        parser.error("execute and collect require the official workflow identity")
    if args.operation == "execute" and not (args.plan_sha256 and args.transport_path and args.transport_sha256):
        parser.error("execute requires the submitted plan SHA and transport manifest path/SHA")
    if args.operation == "collect" and not (args.out and args.returned and args.submitted_plan):
        parser.error("collect requires --out, --returned, and --submitted-plan")
    try:
        control = select_module(load_controls(args.control, args.control_sha256), args.module_id)
        if args.operation == "plan":
            plan = submit_plan(control, args.control_sha256, args.code_commit)
            write_json(args.out, plan)
            return 0
        if args.operation == "execute":
            return execute(control, args.control_sha256, args.plan_sha256, args.run_id, args.attempt, args.code_commit,
                           args.transport_path, args.transport_sha256)
        return collect(control, args.control_sha256, args.run_id, args.attempt, args.code_commit,
                       args.returned, args.out, args.submitted_plan)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        print(f"M1 {args.operation} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
