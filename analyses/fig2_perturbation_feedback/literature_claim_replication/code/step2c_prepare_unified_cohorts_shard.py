#!/usr/bin/env python3
"""Prepare unified single-study RNA shards for multi-condition tumor-normal and multi-lineage cell-line cohorts.

Maps gene symbols to the frozen vocabulary, quantile-normalizes expression matrices, and assigns one shared cohort identifier per study across paired tumor-normal cohorts, Olsen33, Frejno NCI60, and WiDr. This prevents artificial centering artifacts between tumor, normal, and lineage subsets.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd

ROOT = _scp2000_raw_cohorts_root()
ATLAS_DIR = ROOT / "01_data/03_results/atlas_v2/bulk"
EXP_DIR = ROOT / "experiments/bulk/phospho_rediscovery_20261130"
CACHE_DIR = EXP_DIR / "cache"
CACHE_JSON = (Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT")) / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json")



COHORT_EVALUATION_SPLIT: Dict[str, str] = {
    "Paired.kidney_clark2019": "CPTAC_FIT_InSample",
    "Paired.uterus_dou2020": "CPTAC_FIT_InSample",
    "Paired.lung_gilette2020": "CPTAC_FIT_InSample",
    "Paired.throat_huang2021": "CPTAC_FIT_InSample",
    "Paired.lung_satpathy2021": "CPTAC_FIT_InSample",
    "Paired.pancreas_cao2021": "CPTAC_FIT_InSample",
    "Paired.wilms_2025": "Strictly_External_HeldOut",
    "Paired.liver_gao2019": "Strictly_External_HeldOut",
    "DepMap_Olsen33": "Phase2_Bridge_POOL197",
    "DepMap_Frejno_NCI60": "Phase2_Bridge_POOL197",
    "WiDr_PLX4032": "Strictly_External_HeldOut",
}

def norm_cl(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


def load_tsv_to_rna_q(in_path: Path, target_sids: List[str], vocab: np.ndarray, lookup: Dict[str, int], aliases: Dict[str, str], src_knots: np.ndarray, dst_knots: np.ndarray) -> Tuple[np.ndarray, int, float]:
    hdr_df = pd.read_csv(in_path, sep="\t", nrows=0)
    cols = list(hdr_df.columns)
    if len(cols) >= 3 and cols[1].lower() in ("gene_symbol", "symbol", "hgnc_symbol"):
        sym_col_idx = 1
    else:
        sym_col_idx = 0
    sym_ser = pd.read_csv(in_path, sep="\t", usecols=[sym_col_idx], dtype=str).iloc[:, 0].fillna("")
    symbols = sym_ser.astype(str).to_numpy()
    gene_cols: Dict[int, List[int]] = {}
    for i, sym in enumerate(symbols):
        s_up = sym.strip().upper()
        canon = aliases.get(s_up, aliases.get(s_up.split(".")[0], s_up))
        j = lookup.get(canon)
        if j is not None:
            gene_cols.setdefault(j, []).append(i)

    sub_df = pd.read_csv(in_path, sep="\t", usecols=target_sids, low_memory=False)[target_sids]
    blk = sub_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).T
    raw_nan_frac = float(np.isnan(blk).sum()) / max(blk.size, 1)

    mapped = np.full((len(target_sids), len(vocab)), np.nan, dtype=np.float64)
    for j, ii in gene_cols.items():
        if len(ii) == 1:
            mapped[:, j] = blk[:, ii[0]]
        else:
            with np.errstate(all="ignore"):
                mapped[:, j] = np.nanmedian(blk[:, ii], axis=1)

    ok = np.isfinite(mapped)
    x_log = np.full_like(mapped, np.nan, dtype=np.float32)
    x_log[ok] = np.log2(np.maximum(mapped[ok], 0.0) + 1.0).astype(np.float32)
    rna_q = np.full_like(x_log, np.nan, dtype=np.float32)
    rna_q[ok] = np.interp(x_log[ok], src_knots, dst_knots).astype(np.float32)
    return rna_q, len(symbols), raw_nan_frac


def source_path_from_atlas(adir: Path) -> Tuple[Path, List[str]]:
    readme = (adir / "README.md").read_text(encoding="utf-8")
    in_path = Path(re.search(r"\*\*Source Input Path\*\*:\s*`([^`]+)`", readme).group(1))
    with h5py.File(adir / "Y_total.h5", "r") as hf:
        sids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_ids"][:]]
    return in_path, sids


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c_obj = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    lookup = {g: j for j, g in enumerate(vocab)}
    aliases = c_obj["aliases"]
    src_knots = np.asarray(c_obj["src_knots"], dtype=np.float64)
    dst_knots = np.asarray(c_obj["dst_knots"], dtype=np.float64)

    items: List[Dict[str, Any]] = []
    gid_counter = 6101

    # 1. All 8 Paired Tumor+Normal cohorts (unified single gid per study!)
    tn_cohorts = [
        "Paired.kidney_clark2019",
        "Paired.uterus_dou2020",
        "Paired.lung_gilette2020",
        "Paired.throat_huang2021",
        "Paired.lung_satpathy2021",
        "Paired.pancreas_cao2021",
        "Paired.wilms_2025",
        "Paired.liver_gao2019",
    ]
    for cid in tn_cohorts:
        pt, st_l = source_path_from_atlas(ATLAS_DIR / f"{cid}.tumor")
        pn, sn_l = source_path_from_atlas(ATLAS_DIR / f"{cid}.normal")
        qt, ng_t, nf_t = load_tsv_to_rna_q(pt, st_l, vocab, lookup, aliases, src_knots, dst_knots)
        qn, ng_n, nf_n = load_tsv_to_rna_q(pn, sn_l, vocab, lookup, aliases, src_knots, dst_knots)
        rq = np.vstack([qt, qn])
        s_all = np.asarray(st_l + sn_l, dtype=str)
        items.append({
            "cohort_id": cid,
            "evaluation_split": COHORT_EVALUATION_SPLIT[cid],
            "modality": "bulk",
            "species": "human",
            "sample_ids": s_all,
            "gids": np.full(len(s_all), gid_counter, dtype=np.int64),
            "rna_q": rq,
            "is_direct_z": False,
            "present_vocab_mask": np.isfinite(rq).any(axis=0),
            "n_input_genes_raw": max(ng_t, ng_n),
            "raw_input_nan_fraction": round(0.5 * (nf_t + nf_n), 6),
            "input_path": f"{pt};{pn}",
            "input_sha256": hashlib.sha256(f"{pt};{pn}".encode()).hexdigest(),
        })
        print(f"[Prepared] {cid}: n={len(s_all)} (T={len(st_l)}, N={len(sn_l)}), gid={gid_counter}")
        gid_counter += 1

    # 2. DepMap_Olsen33 & DepMap_Frejno_NCI60 (unified single gid per cell-line panel!)
    dm_lookup: Dict[str, Tuple[str, str]] = {}
    for d in sorted(os.listdir(ATLAS_DIR)):
        if d.startswith("DepMap26Q1."):
            with h5py.File(ATLAS_DIR / d / "Y_total.h5", "r") as hf:
                for raw in hf["sample_ids"][:]:
                    rs = raw.decode()
                    ach, _, cln = rs.split("|")
                    dm_lookup[ach] = (d, rs)
                    dm_lookup[norm_cl(cln)] = (d, rs)

    dm_dir_q_cache: Dict[str, Dict[str, np.ndarray]] = {}
    def get_dm_row_q(dn: str, raw_sid: str) -> np.ndarray:
        if dn not in dm_dir_q_cache:
            p_dm, sids_dm = source_path_from_atlas(ATLAS_DIR / dn)
            q_dm, _, _ = load_tsv_to_rna_q(p_dm, sids_dm, vocab, lookup, aliases, src_knots, dst_knots)
            dm_dir_q_cache[dn] = {s: q_dm[i] for i, s in enumerate(sids_dm)}
        return dm_dir_q_cache[dn][raw_sid]

    olsen_df = pd.read_excel(ROOT / "01_data/external_phosphoproteomics/olsen33_pxd068583/Table5_Cscore.xlsx")
    olsen_aliases = {"MDAMB235": "MDAMB435S", "MIAPACA": "MIAPACA2", "SY5Y": "SHSY5Y", "OVCAR3": "NIHOVCAR3"}
    o_lbls, o_qs = [], []
    for col in [c for c in olsen_df.columns if c.endswith("_Cscore")]:
        nk = norm_cl(col.replace("_Cscore", ""))
        nk_m = nk if nk in dm_lookup else olsen_aliases.get(nk, nk)
        if nk_m in dm_lookup:
            dn, rsid = dm_lookup[nk_m]
            o_lbls.append(nk)
            o_qs.append(get_dm_row_q(dn, rsid))
    rq_o = np.vstack(o_qs)
    items.append({
        "cohort_id": "DepMap_Olsen33",
        "evaluation_split": "Phase2_Bridge_POOL197",
        "modality": "bulk",
        "species": "human",
        "sample_ids": np.asarray(o_lbls, dtype=str),
        "gids": np.full(len(o_lbls), gid_counter, dtype=np.int64),
        "rna_q": rq_o,
        "is_direct_z": False,
        "present_vocab_mask": np.isfinite(rq_o).any(axis=0),
        "n_input_genes_raw": int(np.isfinite(rq_o).any(axis=0).sum()),
        "raw_input_nan_fraction": 0.0,
        "input_path": "DepMap26Q1_Olsen33_Unified",
        "input_sha256": hashlib.sha256("DepMap26Q1_Olsen33_Unified".encode()).hexdigest(),
    })
    print(f"[Prepared] DepMap_Olsen33: n={len(o_lbls)}, gid={gid_counter}")
    gid_counter += 1

    fmap = pd.read_csv(ROOT / "01_data/cell_line_phosphoproteomics/processed/reference_atlas_16_frejno_depmap/frejno_2020_sample_depmap_mapping.tsv", sep="\t")
    f_ph = pd.read_parquet(ROOT / "01_data/cell_line_phosphoproteomics/processed/reference_atlas_16_frejno_depmap/frejno_2020_phosphosite_gene_site_matrix.parquet")
    f_lbls, f_qs, seen_cl = [], [], set()
    for _, r in fmap[fmap["panel"] == "NCI60"].iterrows():
        sid_f = str(r["sample_id"])
        if sid_f not in f_ph.index:
            continue
        mid = str(r["ModelID"]) if pd.notna(r["ModelID"]) else ""
        nk = norm_cl(r["StrippedCellLineName"]) if pd.notna(r["StrippedCellLineName"]) else norm_cl(r["query_name"])
        if nk in seen_cl:
            continue
        hit = dm_lookup.get(mid) or dm_lookup.get(nk)
        if hit:
            seen_cl.add(nk)
            f_lbls.append(nk)
            f_qs.append(get_dm_row_q(hit[0], hit[1]))
    rq_f = np.vstack(f_qs)
    items.append({
        "cohort_id": "DepMap_Frejno_NCI60",
        "evaluation_split": "Phase2_Bridge_POOL197",
        "modality": "bulk",
        "species": "human",
        "sample_ids": np.asarray(f_lbls, dtype=str),
        "gids": np.full(len(f_lbls), gid_counter, dtype=np.int64),
        "rna_q": rq_f,
        "is_direct_z": False,
        "present_vocab_mask": np.isfinite(rq_f).any(axis=0),
        "n_input_genes_raw": int(np.isfinite(rq_f).any(axis=0).sum()),
        "raw_input_nan_fraction": 0.0,
        "input_path": "DepMap26Q1_Frejno_NCI60_Unified",
        "input_sha256": hashlib.sha256("DepMap26Q1_Frejno_NCI60_Unified".encode()).hexdigest(),
    })
    print(f"[Prepared] DepMap_Frejno_NCI60: n={len(f_lbls)}, gid={gid_counter}")
    gid_counter += 1

    # 3. WiDr_PLX4032 (to obtain full Y_total_133113.h5 alongside Y_total.h5 & K_direct.h5!)
    with h5py.File(CACHE_DIR / "WiDr_PLX4032/RNA_log2CPM1.h5", "r") as hf:
        wsids = np.asarray([x.decode() for x in hf["sample_ids"][:]], dtype=str)
        wlog2 = np.asarray(hf["log2_cpm1"][:], dtype=np.float32)
    ok_w = np.isfinite(wlog2)
    rq_w = np.full_like(wlog2, np.nan, dtype=np.float32)
    rq_w[ok_w] = np.interp(wlog2[ok_w], src_knots, dst_knots).astype(np.float32)
    items.append({
        "cohort_id": "WiDr_PLX4032",
        "evaluation_split": "Strictly_External_HeldOut",
        "modality": "bulk",
        "species": "human",
        "sample_ids": wsids,
        "gids": np.full(len(wsids), gid_counter, dtype=np.int64),
        "rna_q": rq_w,
        "is_direct_z": False,
        "present_vocab_mask": np.isfinite(rq_w).any(axis=0),
        "n_input_genes_raw": int(np.isfinite(rq_w).any(axis=0).sum()),
        "raw_input_nan_fraction": 0.0,
        "input_path": str(CACHE_DIR / "WiDr_PLX4032/RNA_log2CPM1.h5"),
        "input_sha256": hashlib.sha256(str(CACHE_DIR / "WiDr_PLX4032/RNA_log2CPM1.h5").encode()).hexdigest(),
    })
    print(f"[Prepared] WiDr_PLX4032: n={len(wsids)}, gid={gid_counter}")

    shard_p = CACHE_DIR / "unified_single_gid_cohorts.h5"
    dt_str = h5py.string_dtype("utf-8")
    with h5py.File(shard_p, "w") as hf:
        hf.create_dataset("cohort_order", data=np.asarray([it["cohort_id"] for it in items], dtype=object), dtype=dt_str)
        grp_root = hf.create_group("cohorts")
        for idx, it in enumerate(items):
            g = grp_root.create_group(f"c_{idx:04d}")
            for k in ("cohort_id", "evaluation_split", "modality", "species", "is_direct_z", "n_input_genes_raw", "raw_input_nan_fraction", "input_path", "input_sha256"):
                g.attrs[k] = it[k]
            rq = it["rna_q"]
            cs = (min(128, max(1, len(rq))), min(4096, rq.shape[1]))
            g.create_dataset("rna_q", data=rq, dtype=np.float32, chunks=cs, compression="gzip", compression_opts=1)
            g.create_dataset("sample_ids", data=it["sample_ids"].astype(object), dtype=dt_str)
            g.create_dataset("gids", data=it["gids"], dtype=np.int64)
            g.create_dataset("present_vocab_mask", data=it["present_vocab_mask"], dtype=bool)
    print(f"[Saved Shard] {shard_p} ({shard_p.stat().st_size/1e6:.2f} MB, total rows={sum(len(x['sample_ids']) for x in items)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
