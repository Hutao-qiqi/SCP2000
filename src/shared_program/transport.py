"""Verify exact authorized training inputs and seal metadata across host-to-worker transfers. Generates canonical transport manifests bound to the workspace layout, source commit, guard hash, and production seal receipt, then enforces runtime path containment, single-link checks, symlink rejection, and byte-level SHA256 verification so workers read only declared non-protected files within approved output roots."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from .access import _PROTECTED_NAME
from .sealing import (MAX_METADATA_BYTES, SealContractError, _ACTIVE_TRANSPORT, _deferred_name, _digest, _need,
                      call_guard, canonical_json, capture_workspace_layout, is_within, lexical_path,
                      resolve_workspace_path, sha256_bytes)


SCHEMA = "shared_program_m1_transport_v1"
MAX_BYTES = 2 << 20
GUARD_PATH = "src/shared_program/final_release_guard.py"
ARCHIVE_NAME = re.compile(r"expert_[0-9]{8}_[0-9]{6}_[0-9]+_[0-9]+_[A-Za-z0-9_]+")


def _stat_id(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _read_identity(resolved, *, single_link=False, metadata=False):
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(resolved, flags), "rb") as stream:
        before = os.fstat(stream.fileno())
        observed = _stat_id(before)
        _need(stat.S_ISREG(before.st_mode) and (not single_link or before.st_nlink == 1)
              and observed == _stat_id(resolved.lstat()), "Transport source is not the bound regular file")
        digest = hashlib.sha256()
        payload = bytearray() if metadata else None
        _need(not metadata or before.st_size <= MAX_METADATA_BYTES, "Transport seal metadata exceeds its size bound")
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
            if payload is not None:
                _need(len(payload) + len(chunk) <= MAX_METADATA_BYTES, "Transport seal metadata grew past its size bound")
                payload.extend(chunk)
        _need(observed == _stat_id(os.fstat(stream.fileno())) == _stat_id(resolved.lstat()),
              "Transport source changed while verifying its bytes")
    return {"bytes": before.st_size, "sha256": digest.hexdigest()}, observed, payload


def _declared_paths(paths, root):
    results = []
    for value in paths:
        candidate = Path(value)
        path = lexical_path(candidate if candidate.is_absolute() else root / candidate)
        _need(value == candidate or str(value) == candidate.as_posix(), "Transport declaration path is not canonical")
        _need(is_within(path, root) and path != root and not any(ch.isspace() for ch in str(path)),
              "Transport declaration is outside the canonical workspace")
        _need(not _PROTECTED_NAME.search(str(path)) and not _deferred_name(str(path)),
              "Protected numerical path cannot be declared for transport")
        results.append(path)
    _need(results and len(set(results)) == len(results), "Transport declarations must be nonempty and unique")
    return sorted(results)


def _targets(contract):
    roots = [lexical_path(p) for p in contract["sealed_roots"]]
    paths = {lexical_path(p) for p in contract["protected_paths"]}
    holding = {lexical_path(p) for p in contract["training_roots"]}
    holding.update(lexical_path(entity["path"]) for entity in contract["allowed_entities"])
    return roots, paths, holding


def _require_identity(entries, path, expectation):
    actual = entries.get(path)
    _need(actual is not None and all(actual.get(key) == expectation.get(key) for key in ("bytes", "sha256")),
          f"Transport identity differs for {path.name}")


def _verify_seal_entries(receipt, entries, bundle, m0_sha):
    _need(entries.get(bundle / "receipt.json", {}).get("sha256") == m0_sha,
          "Transport omitted the exact original M0 receipt")
    sidecar = (m0_sha + "  receipt.json\n").encode("ascii")
    _require_identity(entries, bundle / "receipt.sha256", {"bytes": len(sidecar), "sha256": sha256_bytes(sidecar)})
    for ref in receipt["artifacts"].values():
        _require_identity(entries, bundle / ref["path"], ref)


def write_transport_manifest(paths, control_sha, source_commit, verified, guard, *,
                             m0_receipt_sha256, guard_source_sha256):
    """Use the authoritative host's freshly verified production seal and plan."""
    _digest(control_sha, "M1 control")
    _digest(m0_receipt_sha256, "original M0 receipt")
    _digest(guard_source_sha256, "original guard source")
    _need(re.fullmatch(r"[a-f0-9]{40}", source_commit) is not None, "Invalid M1 source commit")
    _need(_ACTIVE_TRANSPORT.get() is None, "Transport cannot be originated inside a worker context")
    receipt, manifest, contract = (verified[name] for name in ("receipt", "manifest", "training_access"))
    _need(receipt.get("status") == "sealed" and receipt.get("m0_pass") is True
          and receipt.get("m1_authorized") is True and receipt.get("holdout_eval_authorized") is False
          and manifest.get("purpose") == "production", "Transport requires a verified production M0 seal")
    layout = receipt["workspace_layout"]
    root = lexical_path(contract["workspace_root"])
    layout_sha = sha256_bytes(canonical_json(layout))
    manifest_sha = sha256_bytes(canonical_json(manifest))
    _need(layout == contract["workspace_layout"] == manifest["workspace_layout"] == capture_workspace_layout(root)
          and layout_sha == receipt["workspace_layout_sha256"] and manifest_sha == receipt["seal_manifest_sha256"],
          "Transport must originate from the original sealed host layout")
    protected_roots, protected_files, comparisons = _targets(contract)
    blocked_dirs = [resolve_workspace_path(path, root, layout=layout, strict=False) for path in protected_roots]
    blocked_files = {resolve_workspace_path(path, root, layout=layout, strict=False) for path in protected_files}
    names = _declared_paths(paths, root)
    allowed = {lexical_path(item["path"]): item for item in contract["allowed_entities"]}
    static = manifest["input_alignment"].get("adapter_asset")
    static_path = lexical_path(static["path"]) if isinstance(static, dict) and static.get("path") else None
    entries = {}
    for path in names:
        _need(path not in protected_files and not any(is_within(path, blocked) for blocked in protected_roots),
              "Transport declaration overlaps the sealed source scope")
        resolved = resolve_workspace_path(path, root, layout=layout)
        _need(resolved not in blocked_files and not any(is_within(resolved, blocked) for blocked in blocked_dirs),
              "Transport declaration aliases the sealed source scope")
        call_guard(guard, [path, resolved], required=True)
        identity, _, _ = _read_identity(
            resolved,
            single_link=(path in allowed) or (static_path is not None and path == static_path),
        )
        entries[path] = identity
        if path in allowed:
            _require_identity(entries, path, allowed[path])
        if static_path is not None and path == static_path:
            _require_identity(entries, path, static)
    bundles = [p.parent for p, identity in entries.items()
               if p.name == "receipt.json" and identity["sha256"] == m0_receipt_sha256]
    _need(len(bundles) == 1, "Transport requires one exact original M0 bundle")
    _verify_seal_entries(receipt, entries, bundles[0], m0_receipt_sha256)
    _need(entries.get(root / GUARD_PATH, {}).get("sha256") == guard_source_sha256, "Transport guard identity differs")
    return {"schema": SCHEMA, "control_sha256": control_sha, "source_commit": source_commit,
            "m0_receipt_sha256": m0_receipt_sha256, "m0_manifest_sha256": manifest_sha,
            "guard_source_sha256": guard_source_sha256, "workspace_root": str(root), "bundle_dir": str(bundles[0]),
            "original_workspace_layout": layout, "original_workspace_layout_sha256": layout_sha,
            "declared_data": [p.relative_to(root).as_posix() for p in names],
            "files": [{"path": str(p), **entries[p]} for p in names],
            "comparison_only_paths": sorted(map(str, set(protected_roots) | protected_files | comparisons))}


def _physical_path(path, root, layout):
    parts = path.relative_to(root).parts
    anchor = layout["anchors"].get(parts[0] if parts else "", layout["root"])
    return Path(anchor["resolved"]) / path.relative_to(anchor["path"])


@dataclass(frozen=True)
class _Transport:
    root: Path
    original_layout: dict
    runtime_layout: dict
    files: dict
    ancestors: frozenset
    comparisons: frozenset
    output_root: Path

    def _reject_protected(self, candidate) -> None:
        text = str(candidate)
        _need(
            not _PROTECTED_NAME.search(text) and not _deferred_name(text),
            f"Protected or deferred path blocked by M1 transport: {candidate}",
        )

    def _valid_root(self, root) -> bool:
        root_resolved = Path(root).resolve(strict=False)
        allowed_roots = {
            self.root.resolve(strict=False),
            Path(self.runtime_layout["root"]["resolved"]).resolve(strict=False),
            Path(self.original_layout["root"]["resolved"]).resolve(strict=False),
        }
        return root_resolved in allowed_roots

    def require_declared(self, path) -> None:
        lp = lexical_path(path)
        self._reject_protected(lp)
        _need(
            lp in self.files or is_within(lp, self.output_root),
            f"Undeclared M1 transport read outside declared manifest: {path}",
        )

    def authorize_resolution(self, path, root, layout, observed, *, strict) -> None:
        lp = lexical_path(path)
        obs = Path(observed)
        _need(self._valid_root(root), f"Root does not match verified M1 transport workspace root: {root}")
        if layout is not None:
            _need(
                layout == self.original_layout or layout == self.runtime_layout,
                "Workspace layout does not match verified M1 transport layout",
            )
        in_root = is_within(lp, self.root)
        in_output = is_within(lp, self.output_root)
        _need(in_root or in_output, f"Path escapes M1 transport workspace root: {path}")
        is_comparison_only = (not strict) and (lp in self.comparisons) and (lp not in self.files) and (not in_output)
        if not is_comparison_only:
            self._reject_protected(lp)
            self._reject_protected(obs)
        if strict:
            _need(
                lp in self.files or lp in self.ancestors or in_output,
                f"Undeclared strict M1 transport resolution blocked: {path}",
            )
        else:
            _need(
                lp in self.files or lp in self.ancestors or lp in self.comparisons or in_output,
                f"Undeclared M1 transport resolution blocked: {path}",
            )
        if in_root:
            expected_physical = _physical_path(lp, self.root, self.runtime_layout)
            _need(
                obs == expected_physical,
                f"Symlink or path redirect below managed root rejected by M1 transport: {path} -> {observed}",
            )
        elif in_output:
            output_resolved = self.output_root.resolve(strict=False)
            _need(
                is_within(obs, output_resolved) and not lp.is_symlink() and not obs.is_symlink(),
                f"Symlink or path escape inside M1 transport output root rejected: {path} -> {observed}",
            )

    def check_resolved(self, path, resolved) -> None:
        lp = lexical_path(path)
        res = Path(resolved)
        in_output = is_within(lp, self.output_root)
        in_root = is_within(lp, self.root)
        if lp in self.files:
            self._reject_protected(lp)
            self._reject_protected(res)
            _need(not lp.is_symlink() and not res.is_symlink(), f"Symlink rejected for declared M1 transport file: {path}")
            if in_root:
                expected_physical = _physical_path(lp, self.root, self.runtime_layout)
                _need(
                    res == expected_physical,
                    f"Declared M1 transport file redirected below managed root: {path} -> {resolved}",
                )
            try:
                info = res.lstat()
            except OSError as exc:
                raise SealContractError(f"Declared M1 transport file missing on disk: {resolved}") from exc
            _need(
                stat.S_ISREG(info.st_mode) and _stat_id(info) == self.files[lp],
                f"Declared M1 transport file stat identity changed since verification: {path}",
            )
            return
        if in_output:
            self._reject_protected(lp)
            self._reject_protected(res)
            output_resolved = self.output_root.resolve(strict=False)
            _need(
                is_within(res, output_resolved) and not lp.is_symlink() and not res.is_symlink(),
                f"Resolved M1 transport output escapes output root or uses symlink: {path} -> {resolved}",
            )
            return
        if lp in self.ancestors or lp in self.comparisons:
            if lp not in self.comparisons:
                self._reject_protected(lp)
                self._reject_protected(res)
            if in_root:
                expected_physical = _physical_path(lp, self.root, self.runtime_layout)
                _need(
                    res == expected_physical,
                    f"Transport directory or comparison path redirected below managed root: {path} -> {resolved}",
                )
            return
        _need(False, f"Undeclared resolved path blocked by M1 transport: {path}")


@contextmanager
def verified_transport(raw_bytes, expected_sha256, control_sha, source_commit, guard, expected_m0_sha, output_root):
    """Activate an exact worker-side layout only after verifying transported bytes."""
    _need(_ACTIVE_TRANSPORT.get() is None, "M1 transport cannot be nested")
    _need(isinstance(raw_bytes, bytes) and len(raw_bytes) <= MAX_BYTES
          and sha256_bytes(raw_bytes) == _digest(expected_sha256, "M1 transport manifest"),
          "M1 transport manifest bytes differ from the host-pinned SHA256")
    doc = json.loads(raw_bytes)
    _need(isinstance(doc, dict) and canonical_json(doc) == raw_bytes and doc.get("schema") == SCHEMA
          and doc.get("control_sha256") == _digest(control_sha, "M1 control")
          and doc.get("source_commit") == source_commit and re.fullmatch(r"[a-f0-9]{40}", source_commit) is not None
          and doc.get("m0_receipt_sha256") == _digest(expected_m0_sha, "original M0 receipt"),
          "M1 transport belongs to a different code, control, or production seal")
    root = lexical_path(doc["workspace_root"])
    output = lexical_path(output_root)
    inter_env = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if inter_env:
        inter_candidate = Path(inter_env).expanduser()
        inter_root = lexical_path(inter_candidate if inter_candidate.is_absolute() else (root / inter_candidate))
    else:
        inter_root = lexical_path(root / "experiments/expert_runs")
    _need(output.name == "human_program_m1" and output.parent.parent == inter_root
          and ARCHIVE_NAME.fullmatch(output.parent.name) is not None,
          "M1 transport output is outside the official job archive")
    original = doc["original_workspace_layout"]
    _need(original["root"]["path"] == str(root)
          and sha256_bytes(canonical_json(original)) == doc["original_workspace_layout_sha256"],
          "M1 transport documents a different original workspace identity")
    layout = capture_workspace_layout(root)
    names = _declared_paths(doc["declared_data"], root)
    _need(doc["declared_data"] == [p.relative_to(root).as_posix() for p in names]
          and [item["path"] for item in doc["files"]] == list(map(str, names)),
          "Transport file identities do not close the exact declared inputs")
    entries = dict(zip(names, doc["files"]))
    bundle = lexical_path(doc["bundle_dir"])
    _need(entries.get(bundle / "receipt.json", {}).get("sha256") == expected_m0_sha
          and entries.get(bundle / "manifest.json", {}).get("sha256") == doc["m0_manifest_sha256"]
          and entries.get(root / GUARD_PATH, {}).get("sha256") == doc["guard_source_sha256"],
          "Transport omitted required original seal or guard identities")
    comparisons = frozenset(lexical_path(path) for path in doc["comparison_only_paths"])
    _need(all(is_within(p, root) for p in comparisons), "Transport comparison scope has paths outside the workspace")
    file_states = {}
    def verify_file(path, *, single_link=False, metadata=False):
        ref = entries[path]
        _digest(ref["sha256"], "declared file")
        _need(type(ref["bytes"]) is int and ref["bytes"] >= 0, "Transport file size must be a nonnegative integer")
        resolved = resolve_workspace_path(path, root, layout=layout)
        _need(resolved == _physical_path(path, root, layout), "Transport file has a redirect below its managed root")
        call_guard(guard, [path, resolved], required=True)
        identity, file_states[path], payload = _read_identity(resolved, single_link=single_link, metadata=metadata)
        _need(identity == {key: ref[key] for key in ("bytes", "sha256")}, "Transported input byte identity differs")
        return json.loads(payload) if metadata else None

    receipt = verify_file(bundle / "receipt.json", metadata=True)
    _need(receipt.get("status") == "sealed" and receipt.get("m0_pass") is True
          and receipt.get("m1_authorized") is True and receipt.get("holdout_eval_authorized") is False
          and receipt.get("workspace_layout") == original
          and receipt.get("workspace_layout_sha256") == doc["original_workspace_layout_sha256"]
          and receipt.get("seal_manifest_sha256") == doc["m0_manifest_sha256"],
          "Worker transport does not bind the original production M0 receipt")
    _verify_seal_entries(receipt, entries, bundle, expected_m0_sha)
    contract = verify_file(bundle / "training_access.json", metadata=True)
    aligned = verify_file(bundle / "input_alignment.json", metadata=True)
    protected_roots, protected_files, holding = _targets(contract)
    _need(comparisons == frozenset(protected_roots) | protected_files | holding,
          "Transport comparison scope differs from the original sealed policy")
    isolated = {lexical_path(item["path"]): item for item in contract["allowed_entities"]}
    static = aligned.get("adapter_asset")
    if isinstance(static, dict) and static.get("path"):
        isolated[lexical_path(static["path"])] = static
    blocked_dirs = [resolve_workspace_path(path, root, layout=layout, strict=False) for path in protected_roots]
    blocked_files = {resolve_workspace_path(path, root, layout=layout, strict=False) for path in protected_files}
    for path in names:
        physical = _physical_path(path, root, layout)
        _need(path not in protected_files and physical not in blocked_files
              and not any(is_within(path, blocked) for blocked in protected_roots)
              and not any(is_within(physical, blocked) for blocked in blocked_dirs),
              "Worker transport declaration overlaps protected source scope")
        if path in isolated:
            _require_identity(entries, path, isolated[path])
        if path not in file_states:
            verify_file(path, single_link=path in isolated)
    ancestors = frozenset(parent for path in (*names, output) for parent in path.parents if is_within(parent, root))
    active = _Transport(root, original, layout, file_states, ancestors, comparisons, output)
    token = _ACTIVE_TRANSPORT.set(active)
    try:
        yield {"status": "verified", "transport_manifest_sha256": expected_sha256, "control_sha256": control_sha,
               "source_commit": source_commit, "m0_receipt_sha256": expected_m0_sha,
               "original_workspace_layout_sha256": doc["original_workspace_layout_sha256"],
               "runtime_workspace_layout_sha256": sha256_bytes(canonical_json(layout)), "verified_file_count": len(names)}
    finally:
        _ACTIVE_TRANSPORT.reset(token)
