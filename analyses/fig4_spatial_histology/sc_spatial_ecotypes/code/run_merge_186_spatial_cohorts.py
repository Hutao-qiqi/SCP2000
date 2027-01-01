#!/usr/bin/env python3
"""Merge original and expansion Visium spatial cohorts into one aligned 422-kinase KSEA HDF5 matrix.

Aligns enzyme and HGNC symbol columns, removes duplicate cohort identifiers, intersects valid
kinase coverage masks, and concatenates predicted-phosphosite, shared, parent-baseline KSEA, and
matched mRNA matrices with batch flags and a cohort manifest TSV. Preserves consistent inputs for
downstream spatial ecotype clustering.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import h5py
import numpy as np
import pandas as pd


def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


def _decode_str_arr(arr: np.ndarray) -> np.ndarray:
    return np.array([x.decode("utf-8", "replace") if isinstance(x, (bytes, bytearray)) else str(x) for x in arr], dtype=str)


def merge_spatial_88_and_98(
    orig88_h5: Path,
    orig88_meta_parquet: Path | None,
    new98_h5: Path,
    out_h5: Path,
    enz_ref_tsv: Path,
) -> Dict[str, int]:
    """Merge original 88 spatial cohorts and new 98 Visium cohorts into `all186_spatial_ksea_matrices.h5`."""
    emap = pd.read_csv(enz_ref_tsv, sep="\t")
    ref_hgnc = [str(x).strip().upper() for x in emap["hgnc_symbol"]]
    enz_col = "enzyme_name" if "enzyme_name" in emap.columns else ("enzyme_422_name" if "enzyme_422_name" in emap.columns else "hgnc_symbol")
    ref_enz = [str(x).strip() for x in emap[enz_col]]

    # 1. Load new 98 Visium expansion cohorts from run_c4_spatial_expansion_decode.py output
    with h5py.File(new98_h5, "r") as hf_new:
        new_cids = _decode_str_arr(hf_new["cohort_ids"][:])
        new_sids = _decode_str_arr(hf_new["sample_ids"][:])
        new_hgnc = [s.strip().upper() for s in _decode_str_arr(hf_new["hgnc_symbols"][:]).tolist()]
        new_enz = (
            [s.strip() for s in _decode_str_arr(hf_new["enzyme_names"][:]).tolist()]
            if "enzyme_names" in hf_new
            else (ref_enz[: len(new_hgnc)] if len(new_hgnc) == len(ref_enz) else [])
        )
        new_valid = np.asarray(hf_new["valid_ksea_mask"][:], dtype=bool)
        new_yk = np.asarray(hf_new["Y_KSEA_422"][:], dtype=np.float32)
        new_dk = np.asarray(hf_new["D_KSEA_422"][:], dtype=np.float32)
        new_fk = np.asarray(hf_new["F0_KSEA_422"][:], dtype=np.float32)
        new_mz = np.asarray(hf_new["mRNA_z_422"][:], dtype=np.float32)
        new_mq = np.asarray(hf_new["mRNA_q_422"][:], dtype=np.float32) if "mRNA_q_422" in hf_new else np.full_like(new_mz, np.nan)

    # 2. Load original 88 spatial cohorts (either from atlas_210662_matrices.h5 + meta parquet or standalone spatial H5)
    with h5py.File(orig88_h5, "r") as hf_orig:
        if orig88_meta_parquet is not None and orig88_meta_parquet.is_file():
            meta = pd.read_parquet(orig88_meta_parquet)
            sp_meta = meta[meta["modality"].astype(str).str.lower() == "spatial"].copy()
            row_idx = sp_meta["global_row"].to_numpy(dtype=np.int64) if "global_row" in sp_meta.columns else sp_meta.index.to_numpy(dtype=np.int64)
            orig_cids = sp_meta["cohort_id"].astype(str).to_numpy()
            orig_sids = sp_meta["sample_id"].astype(str).to_numpy() if "sample_id" in sp_meta.columns else np.array([f"sp_{i}" for i in range(len(row_idx))], dtype=str)
            orig_yk = np.asarray(hf_orig["Y_KSEA_422"][:], dtype=np.float32)[row_idx]
            orig_dk = np.asarray(hf_orig["D_KSEA_422"][:], dtype=np.float32)[row_idx] if "D_KSEA_422" in hf_orig else orig_yk.copy()
            fk_key = "F0_KSEA_422" if "F0_KSEA_422" in hf_orig else ("F0_sub_422" if "F0_sub_422" in hf_orig else "Y_KSEA_422")
            orig_fk = np.asarray(hf_orig[fk_key][:], dtype=np.float32)[row_idx]
            orig_mz = np.asarray(hf_orig["mRNA_z_422"][:], dtype=np.float32)[row_idx]
            orig_mq = np.asarray(hf_orig["mRNA_q_422"][:], dtype=np.float32)[row_idx] if "mRNA_q_422" in hf_orig else np.full_like(orig_mz, np.nan)
            orig_hgnc = [s.strip().upper() for s in _decode_str_arr(hf_orig["hgnc_symbols"][:]).tolist()] if "hgnc_symbols" in hf_orig else ref_hgnc
            orig_enz = (
                [s.strip() for s in _decode_str_arr(hf_orig["enzyme_names"][:]).tolist()]
                if "enzyme_names" in hf_orig
                else (ref_enz[: len(orig_hgnc)] if len(orig_hgnc) == len(ref_enz) else [])
            )
            orig_valid = np.asarray(hf_orig["valid_ksea_mask"][:], dtype=bool) if "valid_ksea_mask" in hf_orig else np.isfinite(orig_yk).any(axis=0)
        else:
            orig_cids = _decode_str_arr(hf_orig["cohort_ids"][:])
            orig_sids = _decode_str_arr(hf_orig["sample_ids"][:]) if "sample_ids" in hf_orig else np.array([f"orig_{i}" for i in range(len(orig_cids))], dtype=str)
            orig_hgnc = [s.strip().upper() for s in _decode_str_arr(hf_orig["hgnc_symbols"][:]).tolist()] if "hgnc_symbols" in hf_orig else ref_hgnc
            orig_enz = (
                [s.strip() for s in _decode_str_arr(hf_orig["enzyme_names"][:]).tolist()]
                if "enzyme_names" in hf_orig
                else (ref_enz[: len(orig_hgnc)] if len(orig_hgnc) == len(ref_enz) else [])
            )
            orig_valid = np.asarray(hf_orig["valid_ksea_mask"][:], dtype=bool) if "valid_ksea_mask" in hf_orig else np.isfinite(hf_orig["Y_KSEA_422"][:]).any(axis=0)
            orig_yk = np.asarray(hf_orig["Y_KSEA_422"][:], dtype=np.float32)
            orig_dk = np.asarray(hf_orig["D_KSEA_422"][:], dtype=np.float32) if "D_KSEA_422" in hf_orig else orig_yk.copy()
            fk_key = "F0_KSEA_422" if "F0_KSEA_422" in hf_orig else ("F0_sub_422" if "F0_sub_422" in hf_orig else "Y_KSEA_422")
            orig_fk = np.asarray(hf_orig[fk_key][:], dtype=np.float32)
            orig_mz = np.asarray(hf_orig["mRNA_z_422"][:], dtype=np.float32)
            orig_mq = np.asarray(hf_orig["mRNA_q_422"][:], dtype=np.float32) if "mRNA_q_422" in hf_orig else np.full_like(orig_mz, np.nan)

    def _indexed_keys(syms: Sequence[str]) -> List[tuple[str, int]]:
        counts: Dict[str, int] = {}
        out_k: List[tuple[str, int]] = []
        for s in syms:
            occ = counts.get(s, 0)
            out_k.append((s, occ))
            counts[s] = occ + 1
        return out_k

    # Align columns using unique enzyme_names when available, else (hgnc_symbol, occurrence_idx)
    use_enz_keys = (
        len(orig_enz) == len(orig_hgnc)
        and len(new_enz) == len(new_hgnc)
        and len(set(orig_enz)) == len(orig_enz)
        and len(set(new_enz)) == len(new_enz)
    )
    orig_align_keys = [e.upper() for e in orig_enz] if use_enz_keys else _indexed_keys(orig_hgnc)
    new_align_keys = [e.upper() for e in new_enz] if use_enz_keys else _indexed_keys(new_hgnc)
    if orig_align_keys != new_align_keys:
        n_map = {k: i for i, k in enumerate(new_align_keys)}
        if not all(k in n_map for k in orig_align_keys):
            raise ValueError("Incompatible enzyme/hgnc_symbols between original 88 and new 98 spatial KSEA matrices.")
        perm = [n_map[k] for k in orig_align_keys]
        new_yk, new_dk, new_fk, new_mz, new_mq = new_yk[:, perm], new_dk[:, perm], new_fk[:, perm], new_mz[:, perm], new_mq[:, perm]
        new_valid = new_valid[perm]
        new_hgnc = list(orig_hgnc)

    orig_set = set(orig_cids.tolist())
    new_set = set(new_cids.tolist())
    overlap = orig_set & new_set
    if overlap:
        # Exclude any overlapping cohort from the expansion set so each spatial cohort appears exactly once
        keep_new = np.array([c not in orig_set for c in new_cids], dtype=bool)
        new_cids, new_sids = new_cids[keep_new], new_sids[keep_new]
        new_yk, new_dk, new_fk, new_mz, new_mq = new_yk[keep_new], new_dk[keep_new], new_fk[keep_new], new_mz[keep_new], new_mq[keep_new]

    all_cids = np.concatenate([orig_cids, new_cids])
    all_sids = np.concatenate([orig_sids, new_sids])
    is_new_exp = np.concatenate([np.zeros(len(orig_cids), dtype=bool), np.ones(len(new_cids), dtype=bool)])
    valid_both = orig_valid & new_valid
    out_enz = orig_enz if len(orig_enz) == len(orig_hgnc) else ref_enz[: len(orig_hgnc)]

    out_h5.parent.mkdir(parents=True, exist_ok=True)
    dt_str = h5py.string_dtype("utf-8")
    with h5py.File(out_h5, "w") as ohf:
        ohf.attrs["n_original_cohorts"] = int(len(set(orig_cids.tolist())))
        ohf.attrs["n_new_expansion_cohorts"] = int(len(set(new_cids.tolist())))
        ohf.attrs["n_total_cohorts"] = int(len(set(all_cids.tolist())))
        ohf.attrs["n_total_niches"] = int(len(all_cids))
        ohf.create_dataset("cohort_ids", data=all_cids.astype(object), dtype=dt_str)
        ohf.create_dataset("sample_ids", data=all_sids.astype(object), dtype=dt_str)
        ohf.create_dataset("is_new_expansion", data=is_new_exp, dtype=bool)
        ohf.create_dataset("enzyme_names", data=np.asarray(out_enz, dtype=object), dtype=dt_str)
        ohf.create_dataset("hgnc_symbols", data=np.asarray(orig_hgnc, dtype=object), dtype=dt_str)
        ohf.create_dataset("valid_ksea_mask", data=valid_both, dtype=bool)
        ohf.create_dataset("Y_KSEA_422", data=np.vstack([orig_yk, new_yk]).astype(np.float32), compression="gzip", compression_opts=1)
        ohf.create_dataset("D_KSEA_422", data=np.vstack([orig_dk, new_dk]).astype(np.float32), compression="gzip", compression_opts=1)
        ohf.create_dataset("F0_KSEA_422", data=np.vstack([orig_fk, new_fk]).astype(np.float32), compression="gzip", compression_opts=1)
        ohf.create_dataset("mRNA_z_422", data=np.vstack([orig_mz, new_mz]).astype(np.float32), compression="gzip", compression_opts=1)
        ohf.create_dataset("mRNA_q_422", data=np.vstack([orig_mq, new_mq]).astype(np.float32), compression="gzip", compression_opts=1)

    man_df = pd.DataFrame({
        "cohort_id": all_cids,
        "batch": np.where(is_new_exp, "New_98_Visium_Expansion", "Original_88_Atlas_v2"),
    }).groupby(["cohort_id", "batch"], as_index=False).size().rename(columns={"size": "n_niches"})
    man_df.to_csv(out_h5.parent / "MERGE_186_SPATIAL_MANIFEST.tsv", sep="\t", index=False)

    summary = {
        "n_original_cohorts": int(len(set(orig_cids.tolist()))),
        "n_new_expansion_cohorts": int(len(set(new_cids.tolist()))),
        "n_total_cohorts": int(len(set(all_cids.tolist()))),
        "n_original_niches": int(len(orig_cids)),
        "n_new_expansion_niches": int(len(new_cids)),
        "n_total_niches": int(len(all_cids)),
        "n_valid_ksea_kinases": int(valid_both.sum()),
    }
    print(f"[Merged 88 + 98 Spatial Cohorts -> {out_h5}] {json.dumps(summary)}", flush=True)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    root = _scp2000_raw_cohorts_root()
    repo_root = Path(__file__).resolve().parents[4]
    exp_dir = root / "experiments/bulk/fig4_sc_spatial_phospho_ecotypes_20261201/expansion_20261207"
    ap = argparse.ArgumentParser(description="Merge original 88 Atlas spatial cohorts + 98 new Visium expansion cohorts into all186_spatial_ksea_matrices.h5.")
    ap.add_argument("--orig88-h5", type=Path, default=root / "experiments/bulk/atlas_programs/atlas_210662_matrices.h5", help="Original 88-cohort Atlas KSEA HDF5")
    ap.add_argument("--orig88-meta", type=Path, default=root / "experiments/bulk/atlas_programs/atlas_210662_units_meta.parquet", help="Metadata parquet with modality=='spatial' rows (omit if orig88-h5 is already spatial-only)")
    ap.add_argument("--new98-h5", type=Path, default=exp_dir / "c4_new98_ksea_matrices.h5", help="98-cohort C4 expansion HDF5 from run_c4_spatial_expansion_decode.py")
    ap.add_argument("--out-h5", type=Path, default=exp_dir / "all186_spatial_ksea_matrices.h5", help="Output merged 186-cohort HDF5")
    ap.add_argument("--enz-ref", type=Path, default=repo_root / "src/shared_program/kinase_hgnc_reference.tsv", help="422-kinase HGNC reference TSV")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    meta_p = args.orig88_meta if (args.orig88_meta is not None and args.orig88_meta.is_file()) else None
    merge_spatial_88_and_98(args.orig88_h5, meta_p, args.new98_h5, args.out_h5, args.enz_ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
