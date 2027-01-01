"""Prepares and verifies SHA-bound staging artifacts for registered normal adjacent tissue
human benchmark bundles. It validates registration and inspection receipts, snapshots source
code metadata, writes isolated static and training-split manifests, and invokes independent
metadata sealing before completion. This enforces strict provenance tracking, patient-
identity isolation, and reproducible preparation without exposing held-out records.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import traceback
from typing import Mapping

from .inputs import (_identity_inputs, _open_bound, prepare_isolated_fitdev,
                     prepare_isolated_nat, prepare_static, write_seal_request)
from .inventory import ROOT, load_guard
from .sealing import (DEFERRED_ACCESSIONS, SEAL_SCOPE, STATIC_SHAPES, Guard, _digest,
                      _need, call_guard, canonical_json, capture_workspace_layout,
                      is_within, resolve_workspace_path, seal_metadata,
                      sha256_bytes, verify_seal_bundle)


PACKAGE_ID = "human_shared_program_20261123"
REGISTERED_OUTPUT = Path("experiments/bulk") / PACKAGE_ID
PREPARATION_ROOT = ROOT / REGISTERED_OUTPUT / "intermediates/preparation"
SEAL_METADATA_DIRECTORY = "nat_holdout_bundle"
RUNNING_CHECKOUT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path("src/shared_program")
REQUEST_SCHEMA = "shared_program_preparation_request_v1"
RECEIPT_SCHEMA = "shared_program_preparation_receipt_v1"
STAGES = ("prepare-static", "prepare-fitdev", "seal")
TESTED_CONFIGS = frozenset(("audit_contract.json", "functional_request.json"))
PREPARER_SOURCES = ("access.py", "inputs.py", "inventory.py", "preparation.py", "sealing.py")
REVIEWED_DOCUMENTS = {
    "design": ("docs/v2_architecture/V2_ARCHITECTURE_DESIGN_20261123.md",
               "8ad4e0d3b6b837f926d6c76ad7873daa993bf015111ae8ab6aa1fa8dcdfb4726"),
    "brief": ("docs/v2_architecture/V2_ARCHITECTURE_BRIEF_20261123.md",
              "b3c6dd9be98f77b9b8f87a90a9e67f1cb53d8bb6f6a3d6800df34373e3f80a43"),
}
GUARD_SOURCE_PATH = "src/shared_program/final_release_guard.py"
GUARD_SOURCE_SHA256 = "2e2d45ce92b761ab8a5ae05ce4c3f359799454e095e8c9ef7be64ff9d2f4a67f"
EXPECTED_DOCUMENTS = {key + "_sha256": item[1] for key, item in REVIEWED_DOCUMENTS.items()}
MAX_CONTROL_BYTES = 32 << 20


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def identity(path, raw):
    return {"path": str(path), "bytes": len(raw), "sha256": sha256_bytes(raw)}


def save_bytes(path, raw):
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(raw)
    observed = path.read_bytes()
    _need(observed == raw, f"Saved bytes differ for {path.name}")
    return identity(path, observed)


def save_json(path, value):
    return save_bytes(path, canonical_json(value))


def object_json(raw):
    value = json.loads(raw)
    _need(isinstance(value, dict), "Control file must contain a JSON object")
    return value


def checkout_path(value, checkout):
    declared = Path(value)
    _need(".." not in declared.parts, "Checkout references may not use parent traversal")
    path = declared if declared.is_absolute() else checkout / declared
    _need(is_within(path, checkout), "Checkout reference is outside the running code checkout")
    real = path.resolve(strict=True)
    _need(is_within(real, checkout), "Checkout reference resolves outside the running code checkout")
    return path, real


def bounded_read(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_CONTROL_BYTES + 1)
    _need(len(raw) <= MAX_CONTROL_BYTES, f"Control file is too large: {Path(path).name}")
    return raw


def read_ref(ref, checkout, guard, layout, *, managed_only=False):
    _need(isinstance(ref, Mapping), "A control file needs its explicit path and SHA256")
    raw_path = ref["path"]
    path = Path(raw_path)
    expected = _digest(ref["sha256"], "control file")
    _need(path.suffix == ".json" and ".." not in path.parts, "A control file needs an explicit JSON path")
    if not managed_only and (not path.is_absolute() or is_within(path, checkout)):
        declared, real = checkout_path(path, checkout)
        payload = bounded_read(real)
        observed = identity(declared, payload)
        _need(observed["sha256"] == expected and ("bytes" not in ref or observed["bytes"] == ref["bytes"]),
              f"Checkout control file identity differs: {declared.name}")
    else:
        _need(path.is_absolute(), "Prior host metadata needs an absolute registered path")
        with _open_bound(ref, ROOT, guard, layout=layout) as (stream, observed):
            _need(observed["bytes"] <= MAX_CONTROL_BYTES, f"Control file is too large: {path.name}")
            payload = stream.read()
    return object_json(payload), observed, payload


def make_stage_dir(run_id, attempt, stage, guard, layout):
    package = ROOT / REGISTERED_OUTPUT
    resolved_package = resolve_workspace_path(package, ROOT, layout=layout)
    _need(resolved_package.is_dir(), "The registered package output root is absent")
    destination = PREPARATION_ROOT / f"{run_id}_{attempt}" / stage
    resolved = resolve_workspace_path(destination, ROOT, layout=layout, strict=False)
    call_guard(guard, [destination, resolved], required=True)
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    _need(destination.resolve(strict=True) == resolved, "Managed stage output changed after creation")
    return destination


def validate_registration(receipt, guard_identity):
    registered = receipt.get("registered_package", {})
    management = registered.get("management", {})
    _need(receipt.get("schema") == "human_program_registration_receipt_v1"
          and receipt.get("status") == "registered"
          and receipt.get("returncode") == 0
          and receipt.get("registration_succeeded") is True
          and receipt.get("package_id") == registered.get("package_id") == PACKAGE_ID
          and registered.get("nature") == "bulk_model" and registered.get("status") == "active"
          and management.get("output") == REGISTERED_OUTPUT.as_posix()
          and receipt.get("guard") == guard_identity,
          "Official registration receipt does not bind the active human program and its guarded output")


def validate_input_request(value, guard_identity):
    _need(value.get("schema") == "human_program_input_request_v1" and value.get("taxon_id") == 9606
          and value.get("seal_scope") == SEAL_SCOPE and value.get("deferred_accessions") == list(DEFERRED_ACCESSIONS)
          and value.get("original_guard_sha256") == guard_identity["sha256"],
          "Input request scope or original guard identity differs")


def validate_inspection(inspection, guard_identity, stage):
    _need(inspection.get("schema") == "human_program_input_inspection_v1"
          and inspection.get("origin") == "observed_metadata" and inspection.get("guard") == guard_identity
          and inspection.get("assay_values_decoded") == 0 and inspection.get("m0_pass") is False
          and inspection.get("m1_authorized") is False, "Input inspection provenance differs")
    if stage == "prepare-static":
        _need(set(STATIC_SHAPES) <= set(inspection.get("static_headers", {})),
              "Input inspection lacks a required static header")
    else:
        _need(inspection.get("all_alias_populations_certified") is True,
              "Input inspection lacks fully certified sample and donor alias populations")
        expected = {"fit_rna", "dev_rna"}
        _need(expected <= set(inspection.get("assay_headers", {})), "Input inspection lacks both role-exclusive RNA headers")
        _need(bool(inspection.get("nat_phospho_headers")), "Input inspection lacks real NAT phosphosite header evidence")


def valid_tested_path(name):
    path = Path(name)
    return not path.is_absolute() and path.as_posix() == name and ".." not in path.parts and name not in ("", ".")


def tested_member(name):
    return name.endswith(".py") or name in TESTED_CONFIGS


def engineering_records(receipt):
    tests = receipt.get("tests", {})
    ids = tests.get("test_ids")
    failure_fields = ("failures", "errors", "skipped", "expected_failures", "unexpected_successes")
    _need(receipt.get("schema") == "human_program_engineering_checks_v1" and receipt.get("status") == "passed"
          and receipt.get("evidence_kind") == "engineering_fixture"
          and receipt.get("syntax_and_configuration_validation") == "passed"
          and receipt.get("source_archive", {}).get("integrity") == "passed"
          and receipt.get("declared_scientific_data_inputs") == []
          and all(receipt.get(field) is False for field in (
              "real_patient_inputs_used", "sealed_data_inputs_used", "m0_pass", "m1_pass", "m2_allowed"))
          and all(type(tests.get(field)) is int and tests[field] == 0 for field in failure_fields)
          and type(tests.get("run")) is int and tests["run"] > 0
          and isinstance(ids, list) and all(isinstance(name, str) and name for name in ids)
          and len(ids) == tests["run"] and len(set(ids)) == len(ids),
          "Engineering receipt does not attest a successful, complete run with no skips")
    manifest = receipt.get("source_manifest")
    _need(isinstance(manifest, list) and bool(manifest), "Engineering receipt lacks its tested source manifest")
    expected = _digest(receipt.get("source_manifest_sha256"), "engineering source manifest")
    _need(sha256_bytes(canonical_json(manifest)) == expected, "Engineering source manifest SHA differs")
    records = {}
    for member in manifest:
        name = member.get("path")
        _need(isinstance(name, str) and valid_tested_path(name) and name not in records,
              "Engineering source manifest has a duplicate or invalid member path")
        _digest(member.get("sha256"), "tested member")
        _need(type(member.get("bytes")) is int and member["bytes"] >= 0, "Tested member lacks an actual byte count")
        records[name] = member
    return records


def verified_source_bytes(package, receipt):
    records = engineering_records(receipt)
    checked = {name for name in records if tested_member(name)}
    actual = set(TESTED_CONFIGS)
    actual.update(path.relative_to(package).as_posix() for path in package.rglob("*.py")
                  if path.is_file() and "__pycache__" not in path.parts)
    _need(checked == actual and set(PREPARER_SOURCES) <= checked,
          "Engineering receipt and current checked source membership differ")
    outputs = {}
    for name in sorted(checked):
        _, source = checkout_path(name, package)
        raw = bounded_read(source)
        observed = records[name]
        _need(len(raw) == observed["bytes"] and sha256_bytes(raw) == observed["sha256"],
              f"Current checked source differs from engineering evidence: {name}")
        outputs[name] = raw
    return outputs


def verified_documents(checkout, documents=REVIEWED_DOCUMENTS):
    result = {}
    for key, (filename, expected) in documents.items():
        try:
            _, source = checkout_path(filename, checkout)
        except FileNotFoundError:
            if key == "brief":
                continue
            raise
        if key == "brief" and not source.is_file():
            continue
        raw = bounded_read(source)
        _need(sha256_bytes(raw) == expected, f"Reviewed {key} document SHA differs")
        result[key] = (source.name, raw)
    return result


def producer_identity(package):
    observed = {}
    for name in PREPARER_SOURCES:
        _, path = checkout_path(name, package)
        observed[name] = sha256_bytes(bounded_read(path))
    return sha256_bytes(canonical_json(observed))


def snapshot_sources(checkout, stage_dir, engineering, engineering_ref, engineering_raw, control_files):
    package = (checkout / PACKAGE_DIR).resolve(strict=True)
    source_bytes = verified_source_bytes(package, engineering)
    documents = verified_documents(checkout)
    source_root = stage_dir / "metadata/source"
    source_root.mkdir(parents=True, mode=0o700)
    files = []
    for name, raw in source_bytes.items():
        target = source_root / "shared_program" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        files.append(save_bytes(target, raw) | {"checkout_member": name})
    document_root = source_root / "documents"
    document_root.mkdir()
    document_refs = {key: save_bytes(document_root / filename, raw)
                     for key, (filename, raw) in documents.items()}
    engineering_saved = save_bytes(source_root / "engineering_checks.json", engineering_raw)
    operations = source_root / "operations"
    operations.mkdir()
    operational_refs = {name: {"snapshot": save_bytes(operations / f"{name}.json", raw),
                               "original": ref}
                        for name, (ref, raw) in control_files.items()}
    manifest = {"schema": "shared_program_source_manifest_v1", "files": files,
                "engineering_receipt": engineering_saved, "engineering_original": engineering_ref,
                "engineering_source_manifest_sha256": engineering["source_manifest_sha256"],
                "engineering_code_commit": engineering.get("code_commit"),
                "engineering_workflow_run_id": engineering.get("workflow_run_id"),
                "operational_configs": operational_refs, "reviewed_documents": document_refs}
    return save_json(source_root / "source_manifest.json", manifest), document_refs


def load_prior(stage, key, control, checkout, guard, layout, common):
    prior, prior_id, _ = read_ref(control[key], checkout, guard, layout, managed_only=True)
    path = Path(prior_id["path"])
    _need(path.name == "receipt.json" and path.parent.name == stage and
          path.parent.parent.parent == PREPARATION_ROOT,
          "Prior result is not in its registered stage output")
    _need(prior.get("schema") == RECEIPT_SCHEMA and prior.get("stage") == stage and prior.get("status") == "prepared"
          and prior.get("m0_pass") is False and prior.get("m1_authorized") is False
          and prior.get("holdout_eval_authorized") is False,
          "Prior stage receipt does not attest completed preparation")
    for name in ("input_request", "inspection", "registration_receipt"):
        _need(prior.get(name, {}).get("sha256") == common[name]["sha256"],
              f"Prior stage {name} differs")
    _need(prior.get("producer_source_sha256") == common["producer_source_sha256"],
          "Prior stage preparation implementation differs from the current tested implementation")
    result, result_id, _ = read_ref(prior["result"], checkout, guard, layout, managed_only=True)
    _need(Path(result_id["path"]) == path.parent / "result.json", "Prior stage result escaped its output directory")
    return result, prior_id


def source_configurations(value, checkout, guard, layout):
    refs = value.get("operational_configs", {})
    _need(isinstance(refs, dict), "Operational configs must have named SHA-pinned references")
    files = {}
    for name, descriptor in refs.items():
        _need(re.fullmatch(r"[a-z][a-z0-9_]{0,59}", name) is not None
              and name not in {"preparation_request", "input_request", "registration_receipt"},
              "Invalid supplemental operational config name")
        _, ref, raw = read_ref(descriptor, checkout, guard, layout)
        files[name] = (ref, raw)
    return files


def prepare_fitdev(request, inspection, out, guard, *, allow_isolated_nat: bool = False):
    identities = _identity_inputs(request, ROOT, guard)
    result = prepare_isolated_fitdev(request, inspection, identities, out, ROOT, guard)
    if allow_isolated_nat:
        raw_nat = prepare_isolated_nat(
            request,
            inspection,
            identities,
            out,
            ROOT,
            guard,
            allow_isolated_nat=True,
        )
        result["nat_isolation_provenance"] = raw_nat["nat_isolation_provenance"]
        result["sources"].extend(raw_nat["sources"])
        result["training"].extend(raw_nat["training"])
    else:
        result["nat_isolation_provenance"] = None
    counts = {item["artifact_id"]: len(item["sample_ids"]) for item in result["training"]}
    return result, {"allowed_artifact_rows": counts, "allowed_artifacts": len(counts)}


def prepare_seal(request, config, static, isolated, out, checkout, guard, layout, control_files, execution_id):
    engineering, engine_ref, engine_raw = read_ref(config["engineering_receipt"], checkout, guard, layout)
    code, documents = snapshot_sources(checkout, out, engineering, engine_ref, engine_raw, control_files)
    identities = _identity_inputs(request, ROOT, guard)
    assembly = out / "metadata/assembly"
    assembly.mkdir(mode=0o700)
    seal_request = write_seal_request(request, identities, static, isolated, assembly, ROOT, guard,
                                      execution_id=execution_id, code_ref=code, documents=documents)
    bundle = out / SEAL_METADATA_DIRECTORY
    published = seal_metadata(seal_request["path"], bundle, expected_request_sha256=seal_request["sha256"],
                              expected_documents=EXPECTED_DOCUMENTS, guard=guard)
    verified = verify_seal_bundle(bundle, published["receipt_sha256"], require_production=True, guard=guard)
    receipt = verified["receipt"]
    _need(
        receipt == published["receipt"]
        and receipt.get("status") == "sealed"
        and receipt.get("m0_pass") is True
        and receipt.get("m1_authorized") is True
        and receipt.get("holdout_eval_authorized") is False,
        "Independent verification failed: seal bundle receipt differs from published production receipt or fails M0/M1 holdout lock",
    )
    checks = receipt["checks"]
    allowed = verified["training_access"]["allowed_entities"]
    return {"status": receipt["status"], "m0_pass": bool(receipt["m0_pass"]), "m1_authorized": bool(receipt["m1_authorized"]), "independent_verification": "passed",
            "seal_bundle_dir": str(bundle), "seal_receipt_sha256": published["receipt_sha256"],
            "seal_request": seal_request, "source_manifest": code, "engineering_receipt": engine_ref,
            "seal_manifest_sha256": receipt["seal_manifest_sha256"],
            "allowed_artifact_rows": {item["artifact_id"]: len(item["sample_ids"]) for item in allowed},
            "nat_split_counts": checks["nat_split_counts"], "nat_heldout_tissues": checks["nat_heldout_tissues"],
            "nat_population_overlap_counts": checks["overlaps"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--request", required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--checkout-root", type=Path, default=RUNNING_CHECKOUT)
    args = parser.parse_args(argv)
    for name, field in (("run-id", args.run_id), ("attempt", args.attempt)):
        if re.fullmatch(r"[1-9][0-9]{0,19}", field) is None:
            parser.error(f"--{name} must be a positive canonical decimal identifier")

    out = None
    phase = "guard_and_output"
    receipt = {"schema": RECEIPT_SCHEMA, "stage": args.stage, "workflow_run_id": args.run_id,
               "workflow_run_attempt": args.attempt, "registered_package": PACKAGE_ID,
               "status": "failed", "started_at": utc_now(), "m0_pass": False,
               "m1_authorized": False, "holdout_eval_authorized": False}
    try:
        checkout = args.checkout_root.resolve(strict=True)
        _need(checkout == RUNNING_CHECKOUT, "The checkout root must match the executing source")
        guard_module, guard_identity = load_guard(expected_sha256=GUARD_SOURCE_SHA256)
        _need(guard_identity.get("sha256") == GUARD_SOURCE_SHA256,
              "Loaded holdout guard SHA256 differs from pinned GUARD_SOURCE_SHA256")
        guard: Guard = guard_module.assert_no_val_access
        layout = capture_workspace_layout(ROOT)
        out = make_stage_dir(args.run_id, args.attempt, args.stage, guard, layout)
        phase = "stage_control_inputs"
        config, config_ref, config_raw = read_ref(
            {"path": args.request, "sha256": args.request_sha256}, checkout, guard, layout)
        _need(config.get("schema") == REQUEST_SCHEMA and config.get("stage") == args.stage,
              "Staged preparation request schema or action differs")
        registration, reg_ref, reg_raw = read_ref(config["registration_receipt"], checkout, guard, layout)
        validate_registration(registration, guard_identity)
        request, input_ref, input_raw = read_ref(config["input_request"], checkout, guard, layout)
        validate_input_request(request, guard_identity)
        inspection, inspection_ref, _ = read_ref(config["inspection"], checkout, guard, layout, managed_only=True)
        validate_inspection(inspection, guard_identity, args.stage)
        current_source = producer_identity((checkout / PACKAGE_DIR).resolve(strict=True))
        receipt.update(preparation_request=config_ref, input_request=input_ref, inspection=inspection_ref,
                       registration_receipt=reg_ref, guard=guard_identity, producer_source_sha256=current_source)
        execution_id = f"{args.run_id}_{args.attempt}:{args.stage}"
        if args.stage == "prepare-static":
            phase = "static_inputs"
            result = prepare_static(request, inspection, out, ROOT, guard, execution_id=execution_id,
                                    code_sha=current_source)
            receipt.update(result=save_json(out / "result.json", result), status="prepared",
                           static_asset_count=len(STATIC_SHAPES), static_evidence_file_count=len(result["evidence"]))
        elif args.stage == "prepare-fitdev":
            phase = "isolated_fitdev_inputs"
            result, counts = prepare_fitdev(request, inspection, out, guard, allow_isolated_nat=False)
            receipt.update(counts, result=save_json(out / "result.json", result), status="prepared")
        else:
            phase = "prior_preparation_receipts"
            static, static_ref = load_prior("prepare-static", "static_result", config, checkout, guard, layout, receipt)
            isolated, isolated_ref = load_prior("prepare-fitdev", "rna_result", config, checkout, guard, layout, receipt)
            receipt.update(static_result=static_ref, rna_result=isolated_ref)
            controls = source_configurations(config, checkout, guard, layout)
            controls.update(preparation_request=(config_ref, config_raw), registration_receipt=(reg_ref, reg_raw),
                            input_request=(input_ref, input_raw))
            phase = "assemble_and_verify_production_seal"
            receipt.update(prepare_seal(request, config, static, isolated, out, checkout, guard, layout,
                                        controls, execution_id))
    except Exception as exc:
        receipt.update(failure_phase=phase, error_type=type(exc).__name__,
                       failure_reason=f"{phase} raised {type(exc).__name__}")
        print(f"{phase}: {type(exc).__name__}: {str(exc)[:1200]}", file=sys.stderr)
        if out is not None:
            receipt["private_failure_traceback"] = save_bytes(out / "error_traceback.txt", traceback.format_exc().encode())
        else:
            print(receipt["failure_reason"], file=sys.stderr)
    receipt["finished_at"] = utc_now()
    if out is not None:
        receipt_id = save_json(out / "receipt.json", receipt)
        stdout = {**receipt, "preparation_receipt": receipt_id}
    else:
        stdout = receipt
    print(canonical_json(stdout).decode(), end="")
    return 0 if receipt["status"] in {"prepared", "sealed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
