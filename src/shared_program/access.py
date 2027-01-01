"""Enforce allowlisted read-only access to training and development artifacts and validate external holdout authorization credentials.

Verifies seal bundle digests, blocks protected normal-tissue and deferred holdout paths, checks file inode stability and SHA-256 checksums before yielding read handles, and requires externally verified user approval before holdout evaluation. This safeguards split isolation and scientific integrity."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Callable, Mapping

from .sealing import (Guard, SealContractError, _deferred_name, _need,
                      _pinned, call_guard, is_within, lexical_path,
                      resolve_workspace_path, verify_seal_bundle)


_PROTECTED_NAME = re.compile(r"new[_-]sealed[_-]val|historical[_-]val|(?:^|[/_.-])val[_-]?793(?:$|[/_.-])", re.I)
# Historical NAT FIT/DEV labels are superseded: every normal-organ
# modality is blind until separately authorized M4, regardless of old M0 roles.
_NAT_BLIND_ARTIFACTS = frozenset(("nat_fit_inputs", "nat_dev_inputs"))


def _training_entity_allowed(entity: Mapping[str, Any]) -> bool:
    artifact = str(entity.get("artifact_id", ""))
    if artifact in _NAT_BLIND_ARTIFACTS or artifact.casefold().startswith("nat_"):
        return False
    if str(entity.get("accession", "")).strip().upper() == "CPTAC_NAT":
        return False
    raw_accessions = entity.get("accessions")
    accessions = (raw_accessions,) if isinstance(raw_accessions, str) else (raw_accessions or ())
    if any(str(acc).strip().upper() == "CPTAC_NAT" for acc in accessions):
        return False
    raw_samples = entity.get("sample_ids")
    sample_ids = (raw_samples,) if isinstance(raw_samples, str) else (raw_samples or ())
    if any(str(sid).strip().upper().startswith("CPTAC_NAT:") for sid in sample_ids):
        return False
    return True


class TrainingAccess:
    """A checked allowlist; path/name changes cannot widen row membership.

    An engineering bundle is accepted only with stage ``ENGINEERING_TEST``.
    The default M1/M2/M3 constructor requires a production M0 bundle and guard.
    """

    def __init__(self, bundle_dir: str | Path, expected_receipt_sha256: str, *,
                 stage: str, guard: Guard | None = None,
                 allow_engineering_fixture: bool = False):
        _need(stage in ("M1", "M2", "M3", "ENGINEERING_TEST"),
              "The training reader cannot enter M0 or M4")
        _need(allow_engineering_fixture == (stage == "ENGINEERING_TEST"),
              "Fixture access is confined to ENGINEERING_TEST")
        self._production = not allow_engineering_fixture
        if self._production:
            _need(guard is not None and callable(guard),
                  "Production TrainingAccess requires an active callable holdout guard")
        elif guard is not None:
            _need(callable(guard), "TrainingAccess holdout guard must be callable")
        self._guard = guard
        self._initial_guard = guard
        self._bundle = verify_seal_bundle(bundle_dir, expected_receipt_sha256,
                                         require_production=self._production, guard=guard)
        contract = self._bundle["training_access"]
        self._root = lexical_path(contract["workspace_root"])
        self._layout = contract["workspace_layout"]
        self._roots = [lexical_path(p) for p in contract["training_roots"]]
        self._sealed_roots = [lexical_path(p) for p in contract["sealed_roots"]]
        self._protected = {lexical_path(p) for p in contract["protected_paths"]}
        entities = contract["allowed_entities"]
        self._entities = {e["artifact_id"]: e for e in entities
                          if not self._production or _training_entity_allowed(e)}
        self.stage = stage
        self.events: list[dict] = []

    @property
    def allowed_artifact_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._entities))

    def input_contract(self) -> dict:
        """Return a detached snapshot of the verified FIT/DEV and static identities."""
        contract = self._bundle["training_access"]
        rows = contract["reference_rows"]
        if self._production:
            rows = {role: [row for row in samples
                           if row.get("accession") != "CPTAC_NAT"
                           and not str(row.get("sample_id", "")).startswith("CPTAC_NAT:")]
                    for role, samples in rows.items()}
        return deepcopy({"receipt": self._bundle["receipt"],
                         "workspace_root": contract["workspace_root"],
                         "workspace_layout": contract["workspace_layout"],
                         "allowed_entities": list(self._entities.values()),
                         "reference_rows": rows,
                         "input_alignment": self._bundle["manifest"]["input_alignment"]})

    def _authorize(self, artifact_id: str, role: str) -> tuple[dict, Path]:
        """Authorize an isolated training artifact declared in `training_access.json` and enforce role, guard, and root isolation."""
        _need(isinstance(role, str) and role in ("FIT", "DEV"),
              f"Unauthorized training access role: {role!r}")
        production = getattr(self, "_production", True)
        guard = getattr(self, "_guard", None)
        if hasattr(self, "_initial_guard"):
            _need(guard is self._initial_guard, "TrainingAccess holdout guard integrity violated")
        if production:
            _need(guard is not None and callable(guard),
                  "TrainingAccess requires an active callable holdout guard in production mode")
        elif guard is not None:
            _need(callable(guard), "TrainingAccess holdout guard must be callable")

        _need(artifact_id in self._entities, f"Artifact is not listed in the training access file: {artifact_id}")
        item = self._entities[artifact_id]
        if production:
            _need(_training_entity_allowed(item),
                  f"Artifact {artifact_id!r} is blind/excluded in production training access")
        _need("role" in item and item["role"] == role,
              f"Artifact {artifact_id!r} role mismatch or missing role: requested {role!r}, declared {item.get('role')!r}")

        lex_path = lexical_path(item["path"])
        if hasattr(self, "_root") and self._root is not None:
            resolved = resolve_workspace_path(
                lex_path, self._root, layout=getattr(self, "_layout", None), strict=False
            )
        else:
            resolved = lex_path.resolve(strict=False)

        for candidate in (lex_path, resolved):
            cand_s = str(candidate)
            _need(not _deferred_name(cand_s)
                  and not any(acc in cand_s for acc in ("PXD068672", "PXD070680")),
                  f"Deferred holdout accession blocked during training access: {artifact_id}")
            _need(_PROTECTED_NAME.search(cand_s) is None,
                  f"Protected holdout path blocked during training access: {artifact_id}")

        call_guard(guard, [lex_path, resolved], required=production)

        roots = getattr(self, "_roots", None)
        _need(isinstance(roots, (list, tuple)) and len(roots) > 0,
              "TrainingAccess requires a non-empty training_roots allowlist")
        resolved_roots = [Path(r).resolve(strict=False) for r in roots]
        _need(any(is_within(lex_path, Path(r)) for r in roots)
              and any(is_within(resolved, rr) for rr in resolved_roots),
              f"Training artifact {artifact_id!r} escapes authorized training_roots: {lex_path}")

        sealed_roots = getattr(self, "_sealed_roots", ())
        _need(not any(
            is_within(lex_path, Path(sr)) or is_within(resolved, Path(sr).resolve(strict=False))
            for sr in sealed_roots
        ), f"Training artifact {artifact_id!r} falls inside sealed_roots: {lex_path}")

        protected = getattr(self, "_protected", set())
        protected_resolved = {Path(p).resolve(strict=False) for p in protected}
        _need(lex_path not in protected and resolved not in protected_resolved,
              f"Training artifact {artifact_id!r} targets a protected path: {lex_path}")

        return item, resolved

    @contextmanager
    def open(self, artifact_id: str, *, role: str):
        """Verify an allowed isolated file and yield the same read-only handle."""
        item, path = self._authorize(artifact_id, role)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        try:
            stream = os.fdopen(fd, "rb")
        except Exception:
            os.close(fd)
            raise
        with stream:
            before = os.fstat(stream.fileno())
            resolved = path.lstat()
            _need(
                stat.S_ISREG(before.st_mode)
                and (before.st_dev, before.st_ino) == (resolved.st_dev, resolved.st_ino),
                "Training entity changed or is not the authorized regular file",
            )
            _need(before.st_size == item["bytes"], "Training entity byte count differs")
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            observed = digest.hexdigest()
            after = os.fstat(stream.fileno())
            identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            _need(identity(before) == identity(after) and observed == item["sha256"],
                  "Training file changed or SHA256 differs")
            stream.seek(0)
            self.events.append({"stage": self.stage, "artifact_id": artifact_id, "role": role,
                                "path": item["path"], "sha256": observed, "bytes": before.st_size})
            try:
                yield stream
            finally:
                _need(identity(after) == identity(os.fstat(stream.fileno())),
                      "Training entity changed while the reader was active")


def require_m4_authorization(bundle_dir: str | Path, expected_receipt_sha256: str, *,
                             authorization: Mapping[str, Any] | None = None,
                             authority_check: Callable[[Mapping[str, Any]], bool] | None = None,
                             guard: Guard | None = None) -> dict:
    """Validate a *new* externally authenticated user approval; open no data.

    ``authority_check`` belongs to the execution controller and must verify the
    actual explicit user message.  A JSON ``approved: true`` flag, M0 receipt,
    old session approval, or this function alone does not grant holdout_evaluation.
    """
    _need(authorization is not None and callable(authority_check),
          "M4 requires a new SHA-pinned explicit user authorization and authority verifier")
    bundle = verify_seal_bundle(bundle_dir, expected_receipt_sha256,
                                require_production=True, guard=guard)
    raw, identity = _pinned(authorization, guard=guard, required=True, extensions=(".json",))
    try:
        credential = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise SealContractError("Invalid M4 authorization JSON") from exc
    _need(isinstance(credential, dict) and credential.get("schema") == "shared_program_user_unlock_authorization_v1",
          "M4 authorization schema differs")
    _need(credential.get("action") == "unlock_NEW_SEALED_VAL_once"
          and credential.get("stage") == "M4"
          and credential.get("seal_manifest_sha256") == bundle["receipt"]["seal_manifest_sha256"],
          "M4 authorization scope differs")
    _need(bool(credential.get("user_message_id")) and credential.get("explicit_user_approval") is True,
          "M4 authorization needs an explicit user message")
    try:
        issued = datetime.fromisoformat(credential["issued_at"].replace("Z", "+00:00"))
        sealed = datetime.fromisoformat(bundle["manifest"]["sealed_at"].replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError) as exc:
        raise SealContractError("M4 authorization timestamps are invalid") from exc
    _need(issued.tzinfo is not None and sealed.tzinfo is not None and issued > sealed,
          "M4 needs a new authorization issued after sealing")
    _need(authority_check(credential) is True, "External authority did not verify the explicit user approval")
    return {"stage": "M4", "authorization_identity": identity,
            "seal_manifest_sha256": bundle["receipt"]["seal_manifest_sha256"],
            "numerical_files_opened": 0, "approval_verified": True}
