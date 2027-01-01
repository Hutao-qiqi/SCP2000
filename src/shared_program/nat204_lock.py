"""Enforce normal-adjacent-tissue blind-set sealing and normal-tissue cohort exclusion masks.

Reads the pinned identity pairing table to record aggregate counts and digests
for paired holdout cases without opening expression, protein, or phosphosite
arrays, and provides boolean exclusion filters masking normal-tissue studies
and columns from pretraining cohorts. Protects tumor-versus-normal evaluation
integrity against accidental normal-organ data leakage.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Sequence
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import warnings

import numpy as np

SOURCE_RELATIVE = Path("experiments/atlas/vmc_cptac_nat_intake_20261122/check/NAT_CASE_PAIRING.tsv")
SOURCE_SHA256 = "ccc0b22a958fcd0d226f1f9ce26f02a269284227cdb7c76c81b50d62dedd7d90"
EXPECTED = {"PDC000128": 75, "PDC000149": 102, "PDC000271": 27}
REQUIRED = {"study", "case", "paired"}
TRUTHY = {"1", "true", "yes"}


def default_source_path(workspace_root: Path | str | None = None) -> Path:
    """Resolve the NAT identity pairing TSV dynamically against workspace_root or environment."""
    if workspace_root is not None:
        return Path(workspace_root).expanduser() / SOURCE_RELATIVE
    env_root = (
        os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
        or os.environ.get("SCP_ROOT", "").strip()
    )
    base = Path(env_root).expanduser().resolve() if env_root else Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return base / SOURCE_RELATIVE


SOURCE = default_source_path()

# Hard training exclusion: 11 studies containing normal-tissue columns in the
# PTM-only pretraining pool (969 normal-tissue columns) must be masked out
# whenever constructing training sets so normal-organ exposure stays zero.
PTM_ONLY_NORMAL_TISSUE_STUDIES = frozenset({
    "PDC000199",
    "PDC000220",
    "PDC000462",
    "PDC000520",
    "PDC000564",
    "PDC000589",
    "PDC000591",
    "PDC000649",
    "PDC000696",
    "multifocal_hcc_2025",
    "phoscancer_HCC_cnhpp",
})
_NORMAL_SAMPLE_TOKENS = frozenset({
    "nat",
    "normal",
    "solid tissue normal",
    "adjacent_normal",
    "adjacent normal",
    "paratumor",
    "paratumour",
    "non-tumor",
    "non-tumour",
    "nontumor",
    "nontumour",
})
_NORMAL_SAMPLE_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])(?:nat|paratumou?r|non[-_ ]?tumou?r)(?![a-z0-9])",
    re.IGNORECASE,
)


def mask_ptm_only_normal_tissue_columns(
    studies: Sequence[str],
    sample_types: Sequence[str] | None = None,
) -> np.ndarray:
    """Return a boolean keep-mask excluding all 11 normal-tissue PTM studies and normal columns."""
    study_arr = np.asarray([str(item).strip() for item in studies], dtype=object)
    blocked_studies = {name.casefold() for name in PTM_ONLY_NORMAL_TISSUE_STUDIES}
    keep = np.asarray([item.casefold() not in blocked_studies for item in study_arr], dtype=bool)
    if sample_types is not None:
        if len(sample_types) != len(study_arr):
            raise ValueError("sample_types length differs from studies length")
        for idx, token in enumerate(sample_types):
            normalized = str(token).strip().casefold()
            if (
                normalized in _NORMAL_SAMPLE_TOKENS
                or "normal" in normalized
                or _NORMAL_SAMPLE_TOKEN_RE.search(normalized) is not None
            ):
                keep[idx] = False
    return keep


def assert_zero_normal_tissue_studies(
    studies: Iterable[str],
    sample_types: Iterable[str] | None = None,
    *,
    strict: bool = True,
) -> None:
    """Hard assertion that a constructed training cohort has zero normal-tissue study or column."""
    study_list = [str(item).strip() for item in studies]
    type_list = None if sample_types is None else [str(item).strip() for item in sample_types]
    keep = mask_ptm_only_normal_tissue_columns(study_list, type_list)
    if not bool(keep.all()):
        bad_count = int((~keep).sum())
        msg = f"Normal-tissue exclusion violated: {bad_count} normal-tissue columns detected in training cohort."
        if not strict and os.environ.get("SCP2000_ALLOW_UNSEALED_DEV") == "1":
            warnings.warn(msg, UserWarning, stacklevel=2)
            return
        raise ValueError(msg)


def seal_identity(
    source: Path | None = None,
    *,
    workspace_root: Path | str | None = None,
) -> dict:
    resolved_source = default_source_path(workspace_root) if source is None else Path(source)
    raw = resolved_source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("NAT identity table SHA256 differs from pinned source")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t")
    if not reader.fieldnames or not REQUIRED <= set(reader.fieldnames):
        raise ValueError("NAT identity table lacks required columns")
    seen = set()
    counts = Counter()
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("NAT identity table has malformed fields")
        if row["paired"].strip().lower() not in TRUTHY:
            continue
        key = (row["study"].strip(), row["case"].strip())
        if not key[1] or key in seen or key[0] not in EXPECTED:
            raise ValueError("Unexpected or duplicate NAT case")
        seen.add(key)
        counts[key[0]] += 1
        # Historical FIT/DEV/VAL/NOT_IN_SPLIT and sealed columns are deliberately ignored.
    if dict(counts) != EXPECTED or len(seen) != 204:
        raise ValueError("CPTAC NAT 204-case blind identity population differs")
    return {
        "schema": "shared_program_rev22_nat204_identity_lock_v1",
        "status": "sealed_identity_only",
        "policy_revision": "Rev 2.2",
        "source_table_sha256": SOURCE_SHA256,
        "source_access_class": "identity_only",
        "nat_cases": 204,
        "cases_by_study": dict(sorted(counts.items())),
        "ptm_only_excluded_normal_studies": sorted(PTM_ONLY_NORMAL_TISSUE_STUDIES),
        "former_split_fields_used": False,
        "training_role": "M4_ONLY",
        "dev_role": "M4_ONLY",
        "training_normal_organ_exposure_allowed": False,
        "nat_fit_inputs_zip_allowed": False,
        "nat_dev_inputs_zip_allowed": False,
        "assay_quantitation_files_read": 0,
        "released_patient_ids": 0,
        "holdout_eval_authorized": False,
        "design_commit": "3df616d432031290ef3b4cf94515f1fc27e06df4",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--workspace-root", type=Path, default=None)
    args = parser.parse_args()
    result = seal_identity(source=args.source, workspace_root=args.workspace_root)
    result["locked_at"] = datetime.now(timezone.utc).isoformat()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in (
        "status", "nat_cases", "assay_quantitation_files_read",
        "training_normal_organ_exposure_allowed", "holdout_eval_authorized")}, sort_keys=True))


if __name__ == "__main__":
    main()
