#!/usr/bin/env python3
"""Step 4B: GEO Treatment & Targeted Perturbation Discovery on Frozen Atlas v1.0.

1. Curated 85 kinase-inhibitor contrasts (36 GEO series, DSH manual curation):
   - Compares v1_0_state (v1_0 - F), v1_0_bypass, v1_0_total, v1_0_F vs RNA-KSEA & Kinase mRNA
   - Stratified by inhibitor family (EGFR/HER, MAPK, PI3K/AKT/mTOR, CDK/Cell-cycle, SRC/ABL/RTK/JAK),
     exposure window (Acute <=24h vs Extended >24h vs Clinical/NA), inference mode, and proliferation coupling
   - Evaluates canonical pharmacodynamic phosphosites (RB1:S780/S807, MAPK1:Y187, RPS6:S235/S236, EIF4EBP1:S65, EGFR:Y1068, STAT3:Y705, etc.)
   - 10,000x target-kinase permutation tests + paired Wilcoxon tests + transcriptional feedback rebound analysis
2. Broad 3_geo_treatment targeted-inhibitor contrast scan + Grade-A longitudinal/resistance trajectories.
"""
from __future__ import annotations
import os

import json
import re
import sys
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step3_paired_multiomics_anchor import build_site_and_kinase_maps

ROOT = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP2000_DATA_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT")
INDEX_TSV = ROOT / "experiments/bulk/atlas_discovery_20261125/01_index_and_overview/ATLAS_INDEX_FULL.tsv"
CURATED_TSV = ROOT / "experiments/bulk/drug_perturbation_readout_20261024/results/curated_contrasts.tsv"
GRADE_A_TSV = ROOT / "01_data/03_results/atlas/bulk/geo_drug_grade_a_v1/GEO_DRUG_GRADE_A_INTERVENTION_CONTEXTS.tsv"
RNA_CACHE_DIR = ROOT / "experiments/atlas/atlas_bulk_phospho_complete_20261024/intermediates/tmp/full_v2/rna"
PRIOR_TSV = ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
BULK_ROOT = ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013"
OUT_DIR = ROOT / "experiments/bulk/atlas_discovery_20261125/05_geo_treatment_perturbations"

TARGETS = {
    "MEK": ["MAPK1", "MAPK3"],
    "BRAF": ["MAPK1", "MAPK3"],
    "ERK": ["MAPK1", "MAPK3"],
    "KRAS": ["MAPK1", "MAPK3"],
    "CDK46": ["CDK4", "CDK6", "CDK2", "CDK1"],
    "CDK7": ["CDK7", "CDK9"],
    "CDK9": ["CDK9"],
    "SRC_ABL": ["SRC", "LYN", "FYN", "YES1", "HCK", "LCK", "ABL1"],
    "ABL": ["ABL1", "SRC"],
    "EGFR": ["EGFR", "ERBB2", "MAPK1", "MAPK3"],
    "EGFR_ERBB2": ["EGFR", "ERBB2", "MAPK1", "MAPK3"],
    "ERBB2": ["ERBB2", "EGFR", "AKT1", "MAPK1"],
    "IGF1R": ["IGF1R", "INSR", "AKT1"],
    "PI3K": ["AKT1", "AKT2", "MTOR", "RPS6KB1"],
    "AKT": ["AKT1", "AKT2", "MTOR", "RPS6KB1"],
    "MTOR": ["MTOR", "RPS6KB1", "RPS6KB2"],
    "PI3K_MTOR": ["AKT1", "AKT2", "MTOR", "RPS6KB1"],
    "MULTI_RTK": ["PDGFRB", "FGFR1", "RAF1", "MAPK1"],
    "JAK": ["JAK1", "JAK2", "SYK"],
    "BTK": ["BTK", "SYK", "LYN"],
    "FLT3": ["PIM1", "MAPK1", "AKT1"],
    "AURKA": ["AURKA", "PLK1"],
    "AURKB": ["AURKB", "AURKA"],
    "PLK1": ["PLK1", "CDK1"],
    "WEE1": ["WEE1", "CDK1"],
    "CHEK1": ["CHEK1", "CDK1"],
    "ATR": ["ATR", "CHEK1"],
}

# Strict direct primary kinase targets (identical to drug_perturbation_readout_20261024)
STRICT_TARGETS = {
    "MEK": ["MAPK1", "MAPK3"], "BRAF": ["MAPK1", "MAPK3"], "ERK": ["MAPK1", "MAPK3"], "KRAS": ["MAPK1", "MAPK3"],
    "CDK46": ["CDK4", "CDK6"], "CDK7": ["CDK7", "CDK9"], "CDK9": ["CDK9"],
    "SRC_ABL": ["SRC", "LYN", "FYN", "YES1", "HCK", "LCK", "FGR", "ABL1"], "ABL": ["ABL1", "PDGFRB"],
    "EGFR": ["EGFR", "ERBB2"], "EGFR_ERBB2": ["EGFR", "ERBB2"], "ERBB2": ["ERBB2", "EGFR"], "IGF1R": ["IGF1R", "INSR"],
    "PI3K": ["AKT1", "AKT2", "AKT3", "PDPK1"], "AKT": ["AKT1", "AKT2", "AKT3"], "MTOR": ["MTOR", "RPS6KB1", "RPS6KB2"],
    "PI3K_MTOR": ["AKT1", "AKT2", "AKT3", "PDPK1", "MTOR", "RPS6KB1"],
    "MULTI_RTK": ["PDGFRB", "FGFR1", "FGFR2", "RAF1", "BRAF"], "JAK": ["JAK2"], "BTK": ["BTK", "SYK"],
    "FLT3": ["PIM1", "PIM2"], "AURKA": ["AURKA"], "AURKB": ["AURKB"], "PLK1": ["PLK1"], "WEE1": ["WEE1"],
    "CHEK1": ["CHEK1"], "ATR": ["ATR"],
}

PATHWAY_FAMILY = {
    "MEK": "MAPK_BRAF_MEK_ERK", "BRAF": "MAPK_BRAF_MEK_ERK", "ERK": "MAPK_BRAF_MEK_ERK", "KRAS": "MAPK_BRAF_MEK_ERK",
    "EGFR": "EGFR_HER_RTK", "EGFR_ERBB2": "EGFR_HER_RTK", "ERBB2": "EGFR_HER_RTK", "IGF1R": "EGFR_HER_RTK",
    "PI3K": "PI3K_AKT_mTOR", "AKT": "PI3K_AKT_mTOR", "MTOR": "PI3K_AKT_mTOR", "PI3K_MTOR": "PI3K_AKT_mTOR",
    "CDK46": "CDK46_and_CellCycle", "CDK7": "CDK46_and_CellCycle", "CDK9": "CDK46_and_CellCycle",
    "AURKA": "CDK46_and_CellCycle", "AURKB": "CDK46_and_CellCycle", "PLK1": "CDK46_and_CellCycle",
    "WEE1": "CDK46_and_CellCycle", "CHEK1": "CDK46_and_CellCycle", "ATR": "CDK46_and_CellCycle",
    "SRC_ABL": "SRC_ABL_JAK_BTK_FLT3", "ABL": "SRC_ABL_JAK_BTK_FLT3", "MULTI_RTK": "SRC_ABL_JAK_BTK_FLT3",
    "JAK": "SRC_ABL_JAK_BTK_FLT3", "BTK": "SRC_ABL_JAK_BTK_FLT3", "FLT3": "SRC_ABL_JAK_BTK_FLT3",
}

PROLIF = [
    "MKI67", "TOP2A", "BIRC5", "CCNB1", "CDK1", "PCNA", "MCM2", "CENPF", "BUB1", "AURKA",
    "TPX2", "CCNA2", "KIF2C", "UBE2C", "PTTG1", "RRM2", "TYMS", "CEP55", "MELK", "NUSAP1",
]

CANONICAL_SITES = {
    "MAPK_BRAF_MEK_ERK": ["MAPK1:Y187", "MAPK3:Y204", "RPS6KA1:S380", "MYC:S62", "JUN:S63", "STMN1:S38"],
    "CDK46_and_CellCycle": ["RB1:S780", "RB1:S807", "RB1:S811", "LMNA:S22", "MCM2:S27", "CDK1:T161"],
    "PI3K_AKT_mTOR": ["RPS6:S235", "RPS6:S236", "RPS6:S240", "EIF4EBP1:T37", "EIF4EBP1:S65", "AKT1S1:T246", "GSK3B:S9"],
    "EGFR_HER_RTK": ["EGFR:Y1068", "EGFR:Y1173", "GAB1:Y627", "SHC1:Y427", "MAPK1:Y187", "RPS6:S235"],
    "SRC_ABL_JAK_BTK_FLT3": ["STAT5A:Y694", "STAT3:Y705", "CRKL:Y207", "PXN:Y118", "LYN:Y397"],
}


def ksea_matrix(X33: np.ndarray, kin_to_cols: dict[str, np.ndarray], kins: list[str]) -> np.ndarray:
    """Fast vectorized KSEA across (n_samples, 33101)."""
    X = X33.astype(np.float64, copy=False)
    mu = X.mean(axis=1, keepdims=True)
    sd = np.maximum(X.std(axis=1, keepdims=True), 1e-8)
    Z = np.empty((X.shape[0], len(kins)), dtype=np.float64)
    for j, k in enumerate(kins):
        idx = kin_to_cols[k]
        Z[:, j] = (X[:, idx].mean(axis=1) - mu[:, 0]) * np.sqrt(len(idx)) / sd[:, 0]
    return Z


def parse_hours(val) -> str:
    if pd.isna(val) or str(val).strip() in ("", "NA", "nan"):
        return "Unannotated_or_Clinical"
    try:
        h = float(str(val).strip())
        return "Acute_<=24h" if h <= 24.0 else "Extended_>24h"
    except Exception:
        s = str(val).lower()
        if any(u in s for u in ["min", "1h", "2h", "4h", "6h", "8h", "12h", "16h", "24h"]):
            return "Acute_<=24h"
        if any(u in s for u in ["day", "wk", "week", "month", "48h", "72h", "96h"]):
            return "Extended_>24h"
        return "Unannotated_or_Clinical"


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx_df = pd.read_csv(INDEX_TSV, sep="\t")
    h5_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["h5_path"]))
    mode_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["v1_0_mode"]))
    cat_by_cohort = dict(zip(idx_df["cohort_id"], idx_df["category"]))

    maps = build_site_and_kinase_maps()
    kin_to_col33 = {k: v[v < 33101] for k, v in maps["kin_edges"].items() if np.sum(v < 33101) >= 10}
    kins = sorted(kin_to_col33.keys())
    kin_idx_map = {k: i for i, k in enumerate(kins)}
    gene_site_to_col = {gs: c for gs, c in maps["gene_site_to_col"].items() if c < 33101}

    # Build RNA substrate gene sets for RNA-KSEA
    pr = pd.read_csv(PRIOR_TSV, sep="\t", dtype=str)
    pr = pr[pr.has_site.str.lower().eq("true")]
    kin_to_sub_genes = {}
    for k in kins:
        kin_to_sub_genes[k] = sorted(set(pr.loc[pr.kinase_gene == k, "substrate_gene"]))

    # Load RNA vocabulary once
    vocab_files = sorted(RNA_CACHE_DIR.glob("*.h5"))
    with h5py.File(vocab_files[0], "r") as vf:
        rna_genes = list(vf["rna_vocabulary"].asstr()[:])
    gene_to_rcol = {g: i for i, g in enumerate(rna_genes)}
    kin_to_rsubs = {
        k: np.array([gene_to_rcol[g] for g in gs if g in gene_to_rcol], dtype=np.int32)
        for k, gs in kin_to_sub_genes.items()
    }
    prolif_cols = np.array([gene_to_rcol[g] for g in PROLIF if g in gene_to_rcol], dtype=np.int32)

    # Helper to load cohort phospho + RNA matrices once per cohort
    cohort_cache = {}

    def get_cohort_data(cohort_id: str):
        if cohort_id in cohort_cache:
            return cohort_cache[cohort_id]
        hp = h5_by_cohort.get(cohort_id)
        if not hp or not Path(hp).exists():
            return None
        with h5py.File(hp, "r") as f:
            sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
            v10 = f["v1_0"][:, :33101].astype(np.float32)
            F = f["F"][:, :33101].astype(np.float32)
            byp = f["bypass"][:, :33101].astype(np.float32)
        state = v10 - F
        Z_state = ksea_matrix(state, kin_to_col33, kins)
        Z_byp = ksea_matrix(byp, kin_to_col33, kins)
        Z_v10 = ksea_matrix(v10, kin_to_col33, kins)
        Z_F = ksea_matrix(F, kin_to_col33, kins)

        # Load RNA from full_v2 cache if present
        rna_p = RNA_CACHE_DIR / f"{cohort_id}.h5"
        R_mat = None
        r_pos = {}
        Z_rnaksea = None
        prolif_z = None
        if rna_p.exists():
            with h5py.File(rna_p, "r") as rf:
                rsids = [s.decode() if isinstance(s, bytes) else str(s) for s in rf["sample_id"][:]]
                R_mat = rf["rna_reference_quantile"][:].astype(np.float64)
            r_pos = {s: i for i, s in enumerate(rsids)}
            Rc = R_mat - np.nanmean(R_mat, axis=0, keepdims=True)
            rmu = np.nanmean(Rc, axis=1, keepdims=True)
            rsd = np.maximum(np.nanstd(Rc, axis=1, keepdims=True), 1e-8)
            Z_rnaksea = np.full((R_mat.shape[0], len(kins)), np.nan, dtype=np.float64)
            for j, k in enumerate(kins):
                rc = kin_to_rsubs[k]
                if len(rc) >= 5:
                    Z_rnaksea[:, j] = (np.nanmean(Rc[:, rc], axis=1) - rmu[:, 0]) * np.sqrt(len(rc)) / rsd[:, 0]
            Psub = R_mat[:, prolif_cols]
            Psd = np.where(np.nanstd(Psub, axis=0) > 1e-8, np.nanstd(Psub, axis=0), 1.0)
            prolif_z = np.nanmean((Psub - np.nanmean(Psub, axis=0)) / Psd, axis=1)

        res = {
            "sids": sids,
            "pos": {s: i for i, s in enumerate(sids)},
            "mode": mode_by_cohort.get(cohort_id, ""),
            "v10": v10,
            "state": state,
            "byp": byp,
            "Z_state": Z_state,
            "Z_byp": Z_byp,
            "Z_v10": Z_v10,
            "Z_F": Z_F,
            "R_mat": R_mat,
            "r_pos": r_pos,
            "Z_rnaksea": Z_rnaksea,
            "prolif_z": prolif_z,
        }
        cohort_cache[cohort_id] = res
        return res

    # =========================================================================
    # PART 1: Curated 85 Kinase-Inhibitor Contrasts
    # =========================================================================
    cur = pd.read_csv(CURATED_TSV, sep="\t")
    print(f"[Step4B] Loaded {len(cur)} curated contrasts across {cur['cohort'].nunique()} cohorts.")

    contrast_rows = []
    delta_mats = {k: [] for k in ["state", "bypass", "v1_0", "F", "rna_ksea", "kinase_mrna"]}
    valid_contrast_ids = []
    site_rows = []

    for _, row in cur.iterrows():
        cid = str(row["contrast_id"])
        cohort = str(row["cohort"])
        cls = str(row["cls"])
        fam = PATHWAY_FAMILY.get(cls, "Other")
        exp_bin = parse_hours(row["exposure_hours"])
        d = get_cohort_data(cohort)
        if d is None:
            continue
        t_ids = [s.strip() for s in str(row["treated_ids"]).split(";") if s.strip() in d["pos"]]
        c_ids = [s.strip() for s in str(row["control_ids"]).split(";") if s.strip() in d["pos"]]
        if not t_ids or not c_ids:
            continue
        ti = [d["pos"][s] for s in t_ids]
        ci = [d["pos"][s] for s in c_ids]

        dz_state = d["Z_state"][ti].mean(axis=0) - d["Z_state"][ci].mean(axis=0)
        dz_byp = d["Z_byp"][ti].mean(axis=0) - d["Z_byp"][ci].mean(axis=0)
        dz_v10 = d["Z_v10"][ti].mean(axis=0) - d["Z_v10"][ci].mean(axis=0)
        dz_F = d["Z_F"][ti].mean(axis=0) - d["Z_F"][ci].mean(axis=0)

        # RNA comparators
        dz_rnaksea = np.full(len(kins), np.nan)
        dz_kmrna = np.full(len(kins), np.nan)
        d_prolif = np.nan
        if d["R_mat"] is not None:
            rti = [d["r_pos"][s] for s in t_ids if s in d["r_pos"]]
            rci = [d["r_pos"][s] for s in c_ids if s in d["r_pos"]]
            if rti and rci:
                dz_rnaksea = d["Z_rnaksea"][rti].mean(axis=0) - d["Z_rnaksea"][rci].mean(axis=0)
                dR = d["R_mat"][rti].mean(axis=0) - d["R_mat"][rci].mean(axis=0)
                for j, k in enumerate(kins):
                    if k in gene_to_rcol:
                        dz_kmrna[j] = dR[gene_to_rcol[k]]
                d_prolif = float(d["prolif_z"][rti].mean() - d["prolif_z"][rci].mean())

        t_strict = [k for k in STRICT_TARGETS.get(cls, []) if k in kin_idx_map]
        t_pathway = [k for k in TARGETS.get(cls, []) if k in kin_idx_map]
        if not t_strict:
            t_strict = t_pathway
        if not t_strict:
            continue

        def target_pct_and_dz(vec, t_list):
            ok = np.isfinite(vec)
            if ok.sum() < 10:
                return np.nan, np.nan
            ranks = stats.rankdata(vec[ok]) / ok.sum()
            ok_kins = [kins[i] for i in range(len(kins)) if ok[i]]
            pos_k = {k: idx for idx, k in enumerate(ok_kins)}
            present = [pos_k[k] for k in t_list if k in pos_k]
            if not present:
                return np.nan, np.nan
            pct = float(np.mean([ranks[p] for p in present]))
            raw_dz = float(np.mean([vec[kin_idx_map[k]] for k in t_list if np.isfinite(vec[kin_idx_map[k]])]))
            return pct, raw_dz

        pct_state, mean_dz_state = target_pct_and_dz(dz_state, t_strict)
        pct_byp, mean_dz_byp = target_pct_and_dz(dz_byp, t_strict)
        pct_v10, mean_dz_v10 = target_pct_and_dz(dz_v10, t_strict)
        pct_F, mean_dz_F = target_pct_and_dz(dz_F, t_strict)
        pct_rnaksea, mean_dz_rnaksea = target_pct_and_dz(dz_rnaksea, t_strict)
        pct_kmrna, mean_dz_kmrna = target_pct_and_dz(dz_kmrna, t_strict)

        # Matched vs unmatched target percentile across other families
        other_t = [k for cl2, ks2 in STRICT_TARGETS.items() if PATHWAY_FAMILY.get(cl2) != fam for k in ks2 if k in kin_idx_map and k not in t_strict]
        other_t = sorted(set(other_t))
        unm_state, _ = target_pct_and_dz(dz_state, other_t)
        unm_rnaksea, _ = target_pct_and_dz(dz_rnaksea, other_t)
        unm_kmrna, _ = target_pct_and_dz(dz_kmrna, other_t)

        valid_contrast_ids.append(cid)
        delta_mats["state"].append(dz_state)
        delta_mats["bypass"].append(dz_byp)
        delta_mats["v1_0"].append(dz_v10)
        delta_mats["F"].append(dz_F)
        delta_mats["rna_ksea"].append(dz_rnaksea)
        delta_mats["kinase_mrna"].append(dz_kmrna)

        # Feedback rebound flag: state suppresses target (dz < -0.3) while target mRNA rises (> +0.05) or pct_kmrna > 0.5
        feedback_rebound = bool(np.isfinite(mean_dz_state) and np.isfinite(mean_dz_kmrna) and (mean_dz_state < -0.25) and (mean_dz_kmrna > 0.05))

        contrast_rows.append({
            "contrast_id": cid,
            "cohort_id": cohort,
            "mode": d["mode"],
            "drug": row["drug"],
            "cls": cls,
            "pathway_family": fam,
            "exposure_hours": row["exposure_hours"],
            "exposure_bin": exp_bin,
            "model": row["model"],
            "model_type": row["model_type"],
            "n_treated": len(ti),
            "n_control": len(ci),
            "target_kinases": ",".join(t_strict),
            "pct_v10_state": pct_state,
            "pct_v10_bypass": pct_byp,
            "pct_v10_total": pct_v10,
            "pct_v10_F": pct_F,
            "pct_rna_ksea": pct_rnaksea,
            "pct_kinase_mrna": pct_kmrna,
            "dz_v10_state": mean_dz_state,
            "dz_v10_bypass": mean_dz_byp,
            "dz_v10_total": mean_dz_v10,
            "dz_v10_F": mean_dz_F,
            "dz_rna_ksea": mean_dz_rnaksea,
            "dz_kinase_mrna": mean_dz_kmrna,
            "matched_minus_unmatched_state": pct_state - unm_state if np.isfinite(pct_state) and np.isfinite(unm_state) else np.nan,
            "matched_minus_unmatched_rnaksea": pct_rnaksea - unm_rnaksea if np.isfinite(pct_rnaksea) and np.isfinite(unm_rnaksea) else np.nan,
            "matched_minus_unmatched_kmrna": pct_kmrna - unm_kmrna if np.isfinite(pct_kmrna) and np.isfinite(unm_kmrna) else np.nan,
            "delta_proliferation_rna": d_prolif,
            "transcriptional_feedback_rebound": feedback_rebound,
        })

        # Canonical biomarker site readout for this family
        d_site_state = d["state"][ti].mean(axis=0) - d["state"][ci].mean(axis=0)
        d_site_byp = d["byp"][ti].mean(axis=0) - d["byp"][ci].mean(axis=0)
        d_site_v10 = d["v10"][ti].mean(axis=0) - d["v10"][ci].mean(axis=0)
        for gs in CANONICAL_SITES.get(fam, []):
            scol = gene_site_to_col.get(gs)
            if scol is None:
                continue
            pgene = gs.split(":")[0]
            d_pmrna = np.nan
            if d["R_mat"] is not None and pgene in gene_to_rcol:
                rti = [d["r_pos"][s] for s in t_ids if s in d["r_pos"]]
                rci = [d["r_pos"][s] for s in c_ids if s in d["r_pos"]]
                if rti and rci:
                    d_pmrna = float(d["R_mat"][rti, gene_to_rcol[pgene]].mean() - d["R_mat"][rci, gene_to_rcol[pgene]].mean())
            site_rows.append({
                "contrast_id": cid,
                "cohort_id": cohort,
                "drug": row["drug"],
                "cls": cls,
                "pathway_family": fam,
                "exposure_bin": exp_bin,
                "biomarker_site": gs,
                "delta_state": float(d_site_state[scol]),
                "delta_bypass": float(d_site_byp[scol]),
                "delta_v1_0": float(d_site_v10[scol]),
                "delta_parent_mrna": d_pmrna,
            })

    cdf = pd.DataFrame(contrast_rows)
    cdf.to_csv(OUT_DIR / "CURATED_85_CONTRASTS_DETAIL.tsv", sep="\t", index=False)

    sdf = pd.DataFrame(site_rows)
    sdf.to_csv(OUT_DIR / "CURATED_CANONICAL_BIOMARKER_SITES.tsv", sep="\t", index=False)
    if not sdf.empty:
        site_sum = (
            sdf.groupby(["pathway_family", "biomarker_site"], as_index=False)
            .agg(
                n_contrasts=("contrast_id", "count"),
                median_delta_state=("delta_state", "median"),
                frac_state_suppressed=("delta_state", lambda x: float((x < 0).mean())),
                median_delta_bypass=("delta_bypass", "median"),
                median_delta_v1_0=("delta_v1_0", "median"),
                median_delta_parent_mrna=("delta_parent_mrna", "median"),
                frac_mrna_suppressed=("delta_parent_mrna", lambda x: float((x.dropna() < 0).mean()) if len(x.dropna()) else np.nan),
                wilcoxon_state_less0_p=("delta_state", lambda x: float(stats.wilcoxon(x, alternative="less").pvalue) if len(x) >= 5 else np.nan),
            )
            .sort_values(["pathway_family", "median_delta_state"])
        )
        site_sum.to_csv(OUT_DIR / "SUMMARY_CANONICAL_BIOMARKER_SITES.tsv", sep="\t", index=False)

    # 10,000x Vectorized Target-Kinase Permutation Test across all contrasts & per pathway family
    rng = np.random.default_rng(20261125)
    n_perm = 10000
    M_state = np.asarray(delta_mats["state"])  # (n_c, n_k)
    M_byp = np.asarray(delta_mats["bypass"])
    M_v10 = np.asarray(delta_mats["v1_0"])
    M_rnaksea = np.asarray(delta_mats["rna_ksea"])
    M_kmrna = np.asarray(delta_mats["kinase_mrna"])

    def rank_matrix(M):
        R = np.full_like(M, np.nan, dtype=np.float64)
        for i in range(M.shape[0]):
            ok = np.isfinite(M[i])
            if ok.sum() >= 10:
                R[i, ok] = stats.rankdata(M[i, ok]) / ok.sum()
        return R

    R_state = rank_matrix(M_state)
    R_byp = rank_matrix(M_byp)
    R_v10 = rank_matrix(M_v10)
    R_rnaksea = rank_matrix(M_rnaksea)
    R_kmrna = rank_matrix(M_kmrna)

    # Precompute target index list per row in cdf
    t_idx_per_row = [[kin_idx_map[k] for k in str(t).split(",") if k in kin_idx_map] for t in cdf["target_kinases"]]

    def perm_p_median_pct(R_mat, row_indices):
        valid_rows, obs_vals, ok_pools, sz_list = [], [], [], []
        for i in row_indices:
            v = np.nanmean(R_mat[i, t_idx_per_row[i]])
            if np.isfinite(v):
                ok_v = R_mat[i][np.isfinite(R_mat[i])]
                sz = len(t_idx_per_row[i])
                if len(ok_v) >= sz and sz > 0:
                    valid_rows.append(i)
                    obs_vals.append(v)
                    ok_pools.append(ok_v)
                    sz_list.append(sz)
        if len(obs_vals) < 3:
            return (float(np.median(obs_vals)) if obs_vals else np.nan), np.nan
        obs_med = float(np.median(obs_vals))
        # Vectorized draw across n_perm for each contrast row
        sim_mat = np.empty((len(obs_vals), n_perm), dtype=np.float64)
        for r_i, (pool, sz) in enumerate(zip(ok_pools, sz_list)):
            idx_draw = rng.integers(0, len(pool), size=(n_perm, sz))
            sim_mat[r_i] = pool[idx_draw].mean(axis=1)
        null_meds = np.median(sim_mat, axis=0)
        p_emp = float((1 + np.sum(null_meds <= obs_med)) / (1 + n_perm))
        return obs_med, p_emp

    def summarize_subset(name: str, stratum_type: str, mask: np.ndarray):
        sub = cdf[mask]
        ridx = np.where(mask)[0]
        if len(sub) == 0:
            return None
        med_st, perm_st = perm_p_median_pct(R_state, ridx)
        med_by, perm_by = perm_p_median_pct(R_byp, ridx)
        med_v1, perm_v1 = perm_p_median_pct(R_v10, ridx)
        med_rk, perm_rk = perm_p_median_pct(R_rnaksea, ridx)
        med_km, perm_km = perm_p_median_pct(R_kmrna, ridx)

        def paired_wilcoxon(col_a, col_b):
            ab = sub[[col_a, col_b]].dropna()
            if len(ab) < 5:
                return np.nan
            diff = ab[col_a].values - ab[col_b].values
            if np.allclose(diff, 0):
                return 1.0
            return float(stats.wilcoxon(diff, alternative="less").pvalue)

        return {
            "stratum_type": stratum_type,
            "stratum": name,
            "n_contrasts": int(len(sub)),
            "n_cohorts": int(sub["cohort_id"].nunique()),
            "median_pct_v10_state": med_st,
            "median_pct_v10_bypass": med_by,
            "median_pct_v10_total": med_v1,
            "median_pct_v10_F": float(sub["pct_v10_F"].median()),
            "median_pct_rna_ksea": med_rk,
            "median_pct_kinase_mrna": med_km,
            "frac_top10pct_state": float((sub["pct_v10_state"] <= 0.10).mean()),
            "frac_top25pct_state": float((sub["pct_v10_state"] <= 0.25).mean()),
            "frac_top25pct_kinase_mrna": float((sub["pct_kinase_mrna"].dropna() <= 0.25).mean()) if len(sub["pct_kinase_mrna"].dropna()) else np.nan,
            "perm_p_v10_state": perm_st,
            "perm_p_v10_bypass": perm_by,
            "perm_p_rna_ksea": perm_rk,
            "perm_p_kinase_mrna": perm_km,
            "wilcoxon_state_vs_kmrna_p": paired_wilcoxon("pct_v10_state", "pct_kinase_mrna"),
            "wilcoxon_state_vs_rnaksea_p": paired_wilcoxon("pct_v10_state", "pct_rna_ksea"),
            "wilcoxon_bypass_vs_kmrna_p": paired_wilcoxon("pct_v10_bypass", "pct_kinase_mrna"),
            "median_matched_minus_unmatched_state": float(sub["matched_minus_unmatched_state"].median()),
            "wilcoxon_matched_vs_unmatched_state_p": float(stats.wilcoxon(sub["matched_minus_unmatched_state"].dropna(), alternative="less").pvalue) if len(sub["matched_minus_unmatched_state"].dropna()) >= 5 else np.nan,
            "n_feedback_rebound": int(sub["transcriptional_feedback_rebound"].sum()),
            "frac_feedback_rebound": float(sub["transcriptional_feedback_rebound"].mean()),
        }

    strat_rows = []
    strat_rows.append(summarize_subset("ALL_CURATED_85", "Overall", np.ones(len(cdf), dtype=bool)))
    for fam in sorted(cdf["pathway_family"].unique()):
        strat_rows.append(summarize_subset(fam, "Pathway_Family", (cdf["pathway_family"] == fam).values))
    for eb in ["Acute_<=24h", "Extended_>24h", "Unannotated_or_Clinical"]:
        if (cdf["exposure_bin"] == eb).sum() > 0:
            strat_rows.append(summarize_subset(eb, "Exposure_Window", (cdf["exposure_bin"] == eb).values))
    for md in sorted(cdf["mode"].unique()):
        strat_rows.append(summarize_subset(md, "Inference_Mode", (cdf["mode"] == md).values))
    # Proliferation-coupled vs non-antiproliferative
    m_antiprolif = (cdf["delta_proliferation_rna"] < -0.30).values
    m_nonprolif = (cdf["delta_proliferation_rna"] >= -0.30).values
    strat_rows.append(summarize_subset("Antiproliferative_dProlif<-0.3", "Proliferation_Regime", m_antiprolif))
    strat_rows.append(summarize_subset("NonAntiproliferative_dProlif>=-0.3", "Proliferation_Regime", m_nonprolif))

    # Residual specificity check (removing cross-family mean delta vector, reproducing diagnostic honesty)
    res_pcts = []
    for i in range(len(cdf)):
        fam_i = cdf.loc[i, "pathway_family"]
        other_mask = (cdf["pathway_family"] != fam_i).values
        bg = np.nanmean(M_state[other_mask], axis=0)
        y = M_state[i]
        ok = np.isfinite(y) & np.isfinite(bg)
        slope = np.cov(y[ok], bg[ok])[0, 1] / max(np.var(bg[ok]), 1e-12)
        resid = y - slope * bg
        rk = stats.rankdata(resid[ok]) / ok.sum()
        ok_kins = [kins[j] for j in range(len(kins)) if ok[j]]
        pk = {k: u for u, k in enumerate(ok_kins)}
        t_here = [pk[k] for k in t_idx_per_row[i] for k in [kins[k]] if k in pk]
        res_pcts.append(float(np.mean([rk[u] for u in t_here])) if t_here else np.nan)
    cdf["pct_state_residual_after_shared_axis"] = res_pcts
    cdf.to_csv(OUT_DIR / "CURATED_85_CONTRASTS_DETAIL.tsv", sep="\t", index=False)

    strat_df = pd.DataFrame([r for r in strat_rows if r is not None])
    strat_df.to_csv(OUT_DIR / "STRATIFIED_CURATED_BENCHMARK.tsv", sep="\t", index=False)

    # =========================================================================
    # PART 2: Grade-A Longitudinal & Resistance Trajectories + Broad 3_geo_treatment Scan
    # =========================================================================
    ga = pd.read_csv(GRADE_A_TSV, sep="\t")
    ga_rows = []
    for _, r in ga.iterrows():
        cohort = f"GEO.{r['study_id']}"
        d = get_cohort_data(cohort)
        if d is None:
            # Check if study_id is in 2_geo_clinical or subseries
            cand = [c for c in h5_by_cohort if str(r["study_id"]) in c]
            if cand:
                cohort = cand[0]
                d = get_cohort_data(cohort)
        if d is None:
            continue
        src_ids = [s.strip() for s in str(r["source_sample_ids"]).split(";") if s.strip() in d["pos"]]
        tgt_ids = [s.strip() for s in str(r["target_sample_ids"]).split(";") if s.strip() in d["pos"]]
        if not src_ids or not tgt_ids:
            continue
        si = [d["pos"][s] for s in src_ids]
        ti = [d["pos"][s] for s in tgt_ids]
        dz_st = d["Z_state"][ti].mean(axis=0) - d["Z_state"][si].mean(axis=0)
        dz_by = d["Z_byp"][ti].mean(axis=0) - d["Z_byp"][si].mean(axis=0)
        top_up_idx = np.argsort(dz_st)[::-1][:3]
        top_dn_idx = np.argsort(dz_st)[:3]
        ga_rows.append({
            "study_id": r["study_id"],
            "cohort_id": cohort,
            "compound_name": r["compound_name"],
            "canonical_target": r["canonical_target"],
            "biological_phase": r["biological_phase"],
            "edge_type": r["edge_type"],
            "model_id": r["model_id"],
            "n_source": len(si),
            "n_target": len(ti),
            "MAPK1_dz_state": float(dz_st[kin_idx_map["MAPK1"]]) if "MAPK1" in kin_idx_map else np.nan,
            "EGFR_dz_state": float(dz_st[kin_idx_map["EGFR"]]) if "EGFR" in kin_idx_map else np.nan,
            "CDK1_dz_state": float(dz_st[kin_idx_map["CDK1"]]) if "CDK1" in kin_idx_map else np.nan,
            "AKT1_dz_state": float(dz_st[kin_idx_map["AKT1"]]) if "AKT1" in kin_idx_map else np.nan,
            "MTOR_dz_state": float(dz_st[kin_idx_map["MTOR"]]) if "MTOR" in kin_idx_map else np.nan,
            "AURKA_dz_state": float(dz_st[kin_idx_map["AURKA"]]) if "AURKA" in kin_idx_map else np.nan,
            "top3_activated_kinases_state": ",".join(f"{kins[i]}({dz_st[i]:+.2f})" for i in top_up_idx),
            "top3_suppressed_kinases_state": ",".join(f"{kins[i]}({dz_st[i]:+.2f})" for i in top_dn_idx),
        })
    ga_df = pd.DataFrame(ga_rows)
    ga_df.to_csv(OUT_DIR / "GRADE_A_TRAJECTORIES_AND_RESISTANCE.tsv", sep="\t", index=False)

    # Broad scan across all targeted kinase-inhibitor cohorts in 3_geo_treatment not in curated_contrasts
    cur_cohorts = set(cur["cohort"].unique())
    trt_idx = idx_df[idx_df["category"] == "3_geo_treatment"].copy()
    DRUG_RULES = [
        ("EGFR_HER_RTK", re.compile(r"\b(osimertinib|erlotinib|gefitinib|afatinib|lapatinib|cetuximab|neratinib|trastuzumab)\b", re.I), ["EGFR", "ERBB2", "MAPK1", "MAPK3"]),
        ("MAPK_BRAF_MEK_ERK", re.compile(r"\b(trametinib|selumetinib|cobimetinib|binimetinib|pd0325901|vemurafenib|dabrafenib|encorafenib|ulixertinib|sch772984|sotorasib|adagrasib)\b", re.I), ["MAPK1", "MAPK3"]),
        ("CDK46_and_CellCycle", re.compile(r"\b(palbociclib|ribociclib|abemaciclib|dinaciclib|thz1|flavopiridol|alisertib|volasertib|adavosertib|azd1775)\b", re.I), ["CDK4", "CDK6", "CDK1", "CDK2"]),
        ("PI3K_AKT_mTOR", re.compile(r"\b(alpelisib|buparlisib|pictilisib|idelalisib|ipatasertib|capivasertib|mk-?2206|rapamycin|everolimus|torin\d*|azd8055|temsirolimus|gedatolisib)\b", re.I), ["MTOR", "RPS6KB1", "AKT1", "AKT2"]),
        ("SRC_ABL_JAK_BTK_FLT3", re.compile(r"\b(dasatinib|imatinib|nilotinib|bosutinib|ponatinib|ruxolitinib|tofacitinib|baricitinib|ibrutinib|acalabrutinib|gilteritinib|quizartinib|midostaurin)\b", re.I), ["SRC", "ABL1", "LYN", "JAK2", "BTK"]),
    ]
    CTRL_RE = re.compile(r"\b(dmso|vehicle|untreated|control|ctrl|mock|wt_untreated|veh|0h|pre[-_ ]?treatment|baseline|pbs)\b", re.I)
    RESIST_RE = re.compile(r"\b(resistant|resistance|persister|tolerant|acquired|long[-_ ]term|chronic)\b", re.I)

    broad_rows = []
    for _, crow in trt_idx.iterrows():
        cid = crow["cohort_id"]
        s_path = BULK_ROOT / "3_geo_treatment" / cid / "samples.tsv"
        c_json = BULK_ROOT / "3_geo_treatment" / cid / "cohort.json"
        if not s_path.exists():
            continue
        title_blob = str(crow.get("display_name_en", "")) + " " + (c_json.read_text(errors="ignore")[:1500] if c_json.exists() else "")
        matched_rule = None
        for fam_name, rx, t_kins in DRUG_RULES:
            m = rx.search(title_blob)
            if m:
                matched_rule = (fam_name, m.group(1).lower(), rx, [k for k in t_kins if k in kin_idx_map])
                break
        if matched_rule is None:
            continue
        fam_name, drug_hit, drug_rx, t_kins = matched_rule
        stbl = pd.read_csv(s_path, sep="\t", dtype=str, encoding_errors="replace")
        if len(stbl) < 4:
            continue
        text_cols = [c for c in ["title", "source_name", "characteristics", "treatment", "ch_treatment"] if c in stbl.columns]
        sample_txt = stbl[text_cols].fillna("").agg(" | ".join, axis=1)
        is_ctrl = sample_txt.str.contains(CTRL_RE) & ~sample_txt.str.contains(drug_rx)
        is_trt = sample_txt.str.contains(drug_rx) & ~sample_txt.str.contains(CTRL_RE) & ~sample_txt.str.contains(RESIST_RE)
        ctrl_sids = stbl.loc[is_ctrl, "sample_id"].tolist()
        trt_sids = stbl.loc[is_trt, "sample_id"].tolist()
        if len(ctrl_sids) < 2 or len(trt_sids) < 2:
            continue
        d = get_cohort_data(cid)
        if d is None:
            continue
        ci = [d["pos"][s] for s in ctrl_sids if s in d["pos"]]
        ti = [d["pos"][s] for s in trt_sids if s in d["pos"]]
        if len(ci) < 2 or len(ti) < 2:
            continue
        dz_st = d["Z_state"][ti].mean(axis=0) - d["Z_state"][ci].mean(axis=0)
        dz_by = d["Z_byp"][ti].mean(axis=0) - d["Z_byp"][ci].mean(axis=0)
        rk_st = stats.rankdata(dz_st) / len(dz_st)
        rk_by = stats.rankdata(dz_by) / len(dz_by)
        pct_st = float(np.mean([rk_st[kin_idx_map[k]] for k in t_kins]))
        pct_by = float(np.mean([rk_by[kin_idx_map[k]] for k in t_kins]))

        pct_km = np.nan
        if d["R_mat"] is not None:
            rti = [d["r_pos"][s] for s in trt_sids if s in d["r_pos"]]
            rci = [d["r_pos"][s] for s in ctrl_sids if s in d["r_pos"]]
            if len(rti) >= 2 and len(rci) >= 2:
                dR = d["R_mat"][rti].mean(axis=0) - d["R_mat"][rci].mean(axis=0)
                km_vec = np.array([dR[gene_to_rcol[k]] if k in gene_to_rcol else np.nan for k in kins])
                ok = np.isfinite(km_vec)
                if ok.sum() >= 20:
                    rk_m = stats.rankdata(km_vec[ok]) / ok.sum()
                    ok_k = {kins[j]: u for u, j in enumerate(np.where(ok)[0])}
                    pres = [ok_k[k] for k in t_kins if k in ok_k]
                    if pres:
                        pct_km = float(np.mean([rk_m[u] for u in pres]))

        broad_rows.append({
            "cohort_id": cid,
            "in_curated_85": cid in cur_cohorts,
            "mode": d["mode"],
            "pathway_family": fam_name,
            "detected_drug": drug_hit,
            "n_treated": len(ti),
            "n_control": len(ci),
            "target_kinases": ",".join(t_kins),
            "pct_v10_state": pct_st,
            "pct_v10_bypass": pct_by,
            "mean_dz_state": float(np.mean([dz_st[kin_idx_map[k]] for k in t_kins])),
            "pct_kinase_mrna": pct_km,
        })

    bdf = pd.DataFrame(broad_rows)
    bdf.to_csv(OUT_DIR / "BROAD_ATLAS_TARGETED_CONTRASTS.tsv", sep="\t", index=False)
    if not bdf.empty:
        bsum = (
            bdf.groupby(["pathway_family"], as_index=False)
            .agg(
                n_cohorts=("cohort_id", "count"),
                n_novel_beyond_curated=("in_curated_85", lambda x: int((~x).sum())),
                median_pct_v10_state=("pct_v10_state", "median"),
                median_pct_v10_bypass=("pct_v10_bypass", "median"),
                median_pct_kinase_mrna=("pct_kinase_mrna", "median"),
                frac_below_0_25_state=("pct_v10_state", lambda x: float((x <= 0.25).mean())),
                wilcoxon_below_0_5_p=("pct_v10_state", lambda x: float(stats.wilcoxon(x - 0.5, alternative="less").pvalue) if len(x) >= 5 else np.nan),
            )
        )
        # Add overall row
        all_p = float(stats.wilcoxon(bdf["pct_v10_state"] - 0.5, alternative="less").pvalue) if len(bdf) >= 5 else np.nan
        novel = bdf[~bdf["in_curated_85"]]
        nov_p = float(stats.wilcoxon(novel["pct_v10_state"] - 0.5, alternative="less").pvalue) if len(novel) >= 5 else np.nan
        bsum = pd.concat([
            pd.DataFrame([{
                "pathway_family": "ALL_BROAD_AUTO_DETECTED",
                "n_cohorts": len(bdf),
                "n_novel_beyond_curated": int(len(novel)),
                "median_pct_v10_state": float(bdf["pct_v10_state"].median()),
                "median_pct_v10_bypass": float(bdf["pct_v10_bypass"].median()),
                "median_pct_kinase_mrna": float(bdf["pct_kinase_mrna"].median()),
                "frac_below_0_25_state": float((bdf["pct_v10_state"] <= 0.25).mean()),
                "wilcoxon_below_0_5_p": all_p,
            }, {
                "pathway_family": "NOVEL_ONLY_EXCLUDING_CURATED36",
                "n_cohorts": int(len(novel)),
                "n_novel_beyond_curated": int(len(novel)),
                "median_pct_v10_state": float(novel["pct_v10_state"].median()) if len(novel) else np.nan,
                "median_pct_v10_bypass": float(novel["pct_v10_bypass"].median()) if len(novel) else np.nan,
                "median_pct_kinase_mrna": float(novel["pct_kinase_mrna"].median()) if len(novel) else np.nan,
                "frac_below_0_25_state": float((novel["pct_v10_state"] <= 0.25).mean()) if len(novel) else np.nan,
                "wilcoxon_below_0_5_p": nov_p,
            }]),
            bsum,
        ], ignore_index=True)
        bsum.to_csv(OUT_DIR / "SUMMARY_BROAD_ATLAS_TARGETED_CONTRASTS.tsv", sep="\t", index=False)

    print(f"[Step4B] Completed in {time.time() - t0:.1f}s.")
    print("\n=== CURATED 85 STRATIFIED SUMMARY ===")
    print(strat_df[["stratum_type", "stratum", "n_contrasts", "median_pct_v10_state", "median_pct_v10_bypass", "median_pct_v10_total", "median_pct_rna_ksea", "median_pct_kinase_mrna", "perm_p_v10_state", "wilcoxon_state_vs_kmrna_p", "n_feedback_rebound"]].to_string(index=False))
    print(f"\nResidual specificity median pct after removing cross-family axis: {np.nanmedian(res_pcts):.4f}")
    if not sdf.empty:
        print("\n=== TOP CANONICAL BIOMARKER PHOSPHOSITES ===")
        print(site_sum.head(18).to_string(index=False))
    if not bdf.empty:
        print("\n=== BROAD 3_GEO_TREATMENT AUTO-DETECTED CONTRASTS ===")
        print(bsum.to_string(index=False))
    if not ga_df.empty:
        print(f"\nGrade-A trajectories evaluated: {len(ga_df)} rows across {ga_df['cohort_id'].nunique()} cohorts.")


if __name__ == "__main__":
    main()
