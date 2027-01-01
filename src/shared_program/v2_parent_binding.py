"""Bind pre-derived full-sequence ESM2 parent protein mean and standard-deviation embeddings to the canonical human parent-protein axis. Validates the host receipt schema, read-scope restrictions, file size, SHA256 digest, and array alignment across 9989 parent proteins, attaching pooled protein context tensors and provenance metadata to supply parent-level sequence context for site-specific modeling."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch

from .sealing import _need, call_guard, resolve_workspace_path


def _extract_workspace_root(layout: object) -> str | Path | None:
    """Return the root path embedded in a captured workspace layout, if present."""
    if not isinstance(layout, Mapping):
        return None
    root_info = layout.get("root")
    if isinstance(root_info, Mapping):
        return root_info.get("resolved") or root_info.get("path")
    if isinstance(root_info, (str, Path)):
        return root_info
    return None


def bind_full_parent_context(data, receipt_path, *, guard=None, layout=None):
    """Validate receipt/SHA256 and attach full-sequence parent ESM2 mean/std to `data`."""
    workspace_root = _extract_workspace_root(layout)
    receipt_file = Path(receipt_path)
    resolved_receipt = resolve_workspace_path(
        receipt_file, None, layout=layout, strict=False
    )
    call_guard(guard, [receipt_file, resolved_receipt], required=False)
    _need(resolved_receipt.is_file(), f"Full parent pool receipt not found: {receipt_file}")
    receipt = json.loads(resolved_receipt.read_text(encoding="utf-8"))
    _need(
        receipt.get("schema") == "shared_program_full_parent_esm2_l33_v2"
        and receipt["parent_count"] == 9989
        and receipt["pooled_feature_width"] == 1280
        and receipt["patient_assay_reads"] == 0
        and receipt["normal_organ_quantitation_reads"] == 0,
        "Full parent pool receipt has wrong scope",
    )
    source = Path(receipt["artifact_path"])
    _need(
        source.is_absolute()
        and source.name == "parent_pool.npz"
        and "v2_full_parent_pool" in source.parts,
        "Full parent pool cache is outside pinned static producer",
    )
    resolved_source = resolve_workspace_path(
        source, workspace_root, layout=layout, strict=False
    )
    call_guard(guard, [source, resolved_source], required=False)
    _need(resolved_source.is_file(), f"Full parent pool cache not found: {source}")
    _need(
        resolved_source.stat().st_size == receipt["artifact_bytes"],
        "Full parent pool cache is outside pinned static producer",
    )
    hasher = hashlib.sha256()
    with resolved_source.open("rb") as stream:
        for piece in iter(lambda: stream.read(4 << 20), b""):
            hasher.update(piece)
    _need(
        hasher.hexdigest() == receipt["artifact_sha256"],
        "Derived full-parent pool SHA differs from host receipt",
    )
    with np.load(resolved_source, allow_pickle=False) as block:
        _need(
            set(block.files) == {"parent_keys", "parent_pool_mean", "parent_pool_std"},
            "Parent context source has extra or missing arrays",
        )
        parent_keys = block["parent_keys"]
        parent_mean = block["parent_pool_mean"]
        parent_std = block["parent_pool_std"]
    parents = np.unique(np.asarray(data.parent_keys))
    _need(
        np.array_equal(parent_keys, parents)
        and parent_mean.shape == parent_std.shape == (9989, 1280)
        and parent_mean.dtype == parent_std.dtype == np.float32
        and np.isfinite(parent_mean).all()
        and np.isfinite(parent_std).all()
        and (parent_std >= 0).all(),
        "Full-sequence parent pooled identity differs from authenticated human parent axis",
    )
    origin = data.site_features
    _need(
        (origin.parent_pool_mean is None) == (origin.parent_pool_std is None),
        "Parent context feature pair is incomplete",
    )
    if origin.parent_pool_mean is not None:
        return data
    data.site_features = replace(
        origin,
        parent_pool_mean=torch.as_tensor(
            parent_mean, device=origin.parent_ids.device, dtype=origin.site_context.dtype
        ),
        parent_pool_std=torch.as_tensor(
            parent_std, device=origin.parent_ids.device, dtype=origin.site_context.dtype
        ),
    )
    data.source_identities = (
        *data.source_identities,
        {
            "source_id": "rev22_full_parent_esm2_mean_std",
            "sha256": receipt["artifact_sha256"],
            "taxon_id": 9606,
        },
    )
    data.parent_context_source = receipt
    return data
