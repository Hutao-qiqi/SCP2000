"""Registers the human shared-program research purpose through the official workspace package
CLI interface. It queries package population status, detects existing same-purpose entries
to halt initialization for reconciliation, and records registration metadata without reading
biological matrices or starting training. This prevents duplicate namespaces and maintains
auditable governance across experimental runs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from .inventory import ROOT, _workspace_cli, load_guard, path_metadata, sha256_file


PURPOSE_ID = "human_shared_program"


def official_status(package_id=None):
    command = [_workspace_cli(), "package", "status"]
    if package_id:
        command += ["--package", package_id]
    command += ["--json"]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
    if completed.returncode:
        raise RuntimeError("Official package status failed: " + completed.stderr[:4000])
    data = json.loads(completed.stdout)
    if data.get("package_count") != len(data.get("packages", [])):
        raise ValueError("Official package population differs")
    return data


def same_purpose(packages):
    selected = []
    for package in packages:
        management = package.get("management") or {}
        initialization = management.get("initialization") or {}
        request = initialization.get("request") or {}
        if (request.get("purpose_id") == PURPOSE_ID or package.get("package_id", "").startswith(PURPOSE_ID)):
            selected.append({key: package.get(key) for key in
                             ("package_id", "purpose", "status", "nature", "topic", "management", "inputs", "code")})
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    if (request.get("schema") != "human_program_registration_request_v1" or
            request.get("purpose_id") != PURPOSE_ID or request.get("taxon_id") != 9606 or
            request.get("seeds") != [1, 2, 3]):
        raise ValueError("Registration request is outside the human shared-program contract")
    if not isinstance(request.get("inputs"), list) or not isinstance(request.get("purpose"), str):
        raise ValueError("Registration request requires list 'inputs' and string 'purpose'")
    guard, guard_identity = load_guard()
    guard.assert_no_val_access([str(args.out)], [])
    receipt = {"schema": "human_program_registration_receipt_v1", "status": "blocked",
               "code_commit": os.environ.get("GITHUB_SHA", "local"),
               "workflow_run_id": os.environ.get("GITHUB_RUN_ID", "local"),
               "request_sha256": sha256_file(args.request), "guard": guard_identity,
               "started_at": datetime.now(timezone.utc).isoformat(), "purpose_id": PURPOSE_ID,
               "registration_attempted": False, "registration_succeeded": False,
               "m0_pass": False, "m1_authorized": False, "training_performed": False,
               "patient_numeric_files_opened": 0, "assay_target_values_read": 0,
               "sealed_arrays_opened": 0, "historical_val_arrays_opened": 0,
               "shared_governance_source_modified": False, "private_registry_writes": False,
               "namespace_override_used": False}
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        inputs = []
        for relative in request["inputs"]:
            if Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ValueError("Registration inputs require canonical project-relative paths")
            path = ROOT / relative
            guard.assert_no_val_access([str(path)], [])
            entry = path_metadata(path)
            if not entry["exists"]:
                raise ValueError("Declared input is absent: " + str(path))
            inputs.append(entry)
        receipt["input_namespace"] = inputs
        before = official_status()
        receipt["same_purpose_before"] = same_purpose(before["packages"])
        if receipt["same_purpose_before"]:
            raise ValueError("A same-purpose package exists; reconcile it instead of initializing another")
        acceptance = ROOT / "00_planning/workspace_governance/runtime/workspace_system_acceptance.json"
        guard.assert_no_val_access([str(acceptance)], [])
        receipt["official_acceptance_metadata"] = path_metadata(acceptance)
        if acceptance.is_file() and acceptance.stat().st_size <= 1024 * 1024:
            receipt["official_acceptance_metadata"]["sha256"] = sha256_file(acceptance)
            receipt["official_acceptance_metadata"]["document"] = json.loads(acceptance.read_text())
        command = [_workspace_cli(), "package", "init", "--purpose-id", PURPOSE_ID,
                   "--purpose", request["purpose"], "--nature", "bulk_model", "--theme", "bulk",
                   "--topic", PURPOSE_ID]
        for item in inputs:
            command += ["--input", item["path"]]
        receipt.update(command=command, registration_attempted=True)
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)
        receipt.update(returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)
        after = official_status()
        receipt["same_purpose_after"] = same_purpose(after["packages"])
        if completed.returncode:
            raise RuntimeError("Official initialization did not succeed; no retry or alternate namespace was attempted")
        initialized = json.loads(completed.stdout)
        receipt["initialization_result"] = initialized
        if initialized.get("initialized") is not True:
            raise ValueError("Official interface did not return completed initialization")
        package_id = initialized["package_id"]
        checked = official_status(package_id)
        if checked.get("package_count") != 1:
            raise ValueError("Initialized package could not be uniquely re-read")
        package = checked["packages"][0]
        initialization = (package.get("management") or {}).get("initialization") or {}
        if (package.get("package_id") != package_id or package.get("nature") != "bulk_model" or
                initialization.get("state") != "initialized" or
                initialization.get("request", {}).get("purpose_id") != PURPOSE_ID):
            raise ValueError("Read-back registration purpose or state differs")
        receipt.update(status="registered", registration_succeeded=True, package_id=package_id,
                       registered_package=same_purpose([package])[0])
    except Exception as exc:
        receipt.update(error_type=type(exc).__name__, error=str(exc))
    receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
    raw = (json.dumps(receipt, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    (args.out / "registration.json").write_bytes(raw)
    print(json.dumps({"status": receipt["status"], "registration_attempted": receipt["registration_attempted"],
                      "registration_succeeded": receipt["registration_succeeded"],
                      "package_id": receipt.get("package_id"), "m0_pass": False, "m1_authorized": False}))
    return 0 if receipt["registration_succeeded"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
