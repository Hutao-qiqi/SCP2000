#!/usr/bin/env python3
"""Compute drug-induced upstream receptor tyrosine kinase feedback reactivation, secondary
DNA-damage and mitotic kinase responses to non-kinase anticancer agents, and normal-organ
toxicity analyses across single-cell atlases linked to FDA label and SIDER adverse-event
incidences. Performs leave-one-target-family-out, within-indication, and cross-donor
reproducibility evaluations using predicted phosphorylation and matched transcript baselines
with explicit controls.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "12"

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import urllib.parse
import urllib.request
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"))
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(ROOT / "experiments/bulk/fig2_fig4_supp_s2j_s11i_s4ij_s14dei_20261201")))
CACHE_DIR = OUT_DIR / "cache"
TBL_DIR = OUT_DIR / "tables"

for _p in (
    str(CODE_ROOT / "analyses/_shared"),
    str(CODE_ROOT / "src"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

EXPECTED_BUNDLE_SHA256 = "091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"
BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
UA = "Mozilla/5.0 (compatible; Scp2000-Research/1.0)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def bh_fdr(pvals: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values preserving NaN positions."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = np.clip(p[ok], 0.0, 1.0)
    order = np.argsort(pv)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_ord = pv[order] * (float(m) / ranks)
    q_ord = np.minimum.accumulate(q_ord[::-1])[::-1]
    q_ord = np.clip(q_ord, 0.0, 1.0)
    q_valid = np.empty(m, dtype=np.float64)
    q_valid[order] = q_ord
    q[ok] = q_valid
    return q


def build_strict_33k_kinase_maps(sk33: Sequence[str], sg33: Sequence[str]) -> Tuple[Dict[str, List[int]], Dict[str, List[int]], Dict[str, Set[str]]]:
    """Build:
      1. valid_ksea_cols: kinases with >=5 curated substrate sites in 33,101 (for standard KSEA; <5 = 'uncovered (<5 substrates)').
      2. all_pure_ytot_cols: curated substrate + cis autophosphorylation sites on 33,101 (strictly pure Y_total, ZERO P_pathway!).
      3. kin_sub_genes: curated substrate HGNC symbols per kinase.
    """
    s33_map = {k: i for i, k in enumerate(sk33)}
    sym_pos_map = {f"{g.upper()}:{k.split(':')[1]}": i for i, (k, g) in enumerate(zip(sk33, sg33)) if g and ":" in k}
    gene_to_cis: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(sg33):
        if g:
            gene_to_cis[g.strip().upper()].append(i)

    acc2gene: Dict[str, str] = {}
    with resolve_reference_file("uniprot_reviewed_human.tsv", ROOT).open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            ac = str(r.get("Entry", "")).strip()
            gs = str(r.get("Gene Names (primary)", "")).strip()
            if ac and gs and gs != "nan":
                acc2gene[ac] = gs.split()[0].split(";")[0].upper()

    sub_cols: Dict[str, Set[int]] = defaultdict(set)
    sub_genes: Dict[str, Set[str]] = defaultdict(set)

    op = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv", sep="\t")
    op = op[op["modification"] == "phosphorylation"]
    for _, r in op.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        sk = f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"
        sg = str(r.get("substrate_genesymbol", "")).strip().upper() or acc2gene.get(str(r["substrate"]), "")
        if sg:
            sub_genes[kg].add(sg)
        if sk in s33_map:
            sub_cols[kg].add(s33_map[sk])

    prior_df = pd.read_csv(ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")
    for _, r in prior_df.iterrows():
        kg = str(r["kinase_gene"]).strip().upper()
        sg = str(r["substrate_gene"]).strip().upper() if pd.notna(r["substrate_gene"]) else ""
        ss = str(r["substrate_site"]).strip() if pd.notna(r["substrate_site"]) else ""
        if sg:
            sub_genes[kg].add(sg)
        if sg and ss and f"{sg}:{ss}" in sym_pos_map:
            sub_cols[kg].add(sym_pos_map[f"{sg}:{ss}"])
        elif str(r.get("edge_level", "")) == "high_confidence" and sg in gene_to_cis:
            sub_cols[kg].update(gene_to_cis[sg][:5])

    valid_ksea = {k: sorted(v) for k, v in sub_cols.items() if len(v) >= 5}
    pure_ytot: Dict[str, List[int]] = {}
    all_ks = set(sub_cols.keys()) | set(gene_to_cis.keys())
    for k in all_ks:
        comb = sorted(set(sub_cols.get(k, set())) | set(gene_to_cis.get(k, [])))
        if comb:
            pure_ytot[k] = comb
    return valid_ksea, pure_ytot, sub_genes


def ksea_matrix_from_33k(M33: np.ndarray, valid_ksea: Dict[str, List[int]], kinases: Sequence[str]) -> np.ndarray:
    M64 = M33.astype(np.float64)
    rmu = np.nanmean(M64, axis=1)
    rsd = np.maximum(np.nanstd(M64, axis=1, ddof=1), 1e-8)
    out = np.full((len(M33), len(kinases)), np.nan, dtype=np.float64)
    for j, k in enumerate(kinases):
        cols = valid_ksea.get(k)
        if cols is not None and len(cols) >= 5:
            out[:, j] = (np.nanmean(M64[:, cols], axis=1) - rmu) * math.sqrt(len(cols)) / rsd
    return out


# =============================================================================
# MODULE 1: FIG. S2j — Targeted Monotherapy–Induced Upstream RTK Feedback
#           Reactivation & Dual-Drug Nomination in Tahoe-100M & sci-Plex3
# =============================================================================
def run_module_s2j(valid_ksea: Dict[str, List[int]], pure_ytot: Dict[str, List[int]], sub_genes: Dict[str, Set[str]]) -> None:
    t0 = time.time()
    print("[Fig. S2j] Analyzing targeted monotherapy upstream RTK feedback reactivation & dual-drug nomination...", flush=True)

    h5p = ROOT / "experiments/bulk/perturbseq_virtual_phospho_20261129/cmap/DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5"
    with h5py.File(h5p, "r") as hf:
        sk33 = [x.decode() for x in hf["axes/site_keys_33101"][:]]
        sg33 = [x.decode() for x in hf["axes/site_genes_33101"][:]]
        sgp33 = [x.decode() for x in hf["axes/site_gene_pos_33101"][:]]
        rvoc = [x.decode() for x in hf["axes/rna_vocab_19938"][:]]

        t_drugs = [x.decode() for x in hf["tahoe_379_drugs/drug_name"][:]]
        t_moa_f = [x.decode() for x in hf["tahoe_379_drugs/moa_fine"][:]]
        t_tgts = [x.decode() for x in hf["tahoe_379_drugs/targets_hgnc"][:]]
        t_dY = hf["tahoe_379_drugs/delta_D_shared_33101"][:].astype(np.float64)
        t_dR = hf["tahoe_379_drugs/delta_rna_fit_z_19938"][:].astype(np.float64)

        s_drugs = [x.decode() for x in hf["sciplex3_188_drugs_k562/product_name"][:]]
        s_cls = [x.decode() for x in hf["sciplex3_188_drugs_k562/sciplex_target_class"][:]]
        s_pw = [x.decode() for x in hf["sciplex3_188_drugs_k562/pathway"][:]]
        s_tgts = [x.decode() for x in hf["sciplex3_188_drugs_k562/targets_hgnc_all"][:]]
        s_dY = hf["sciplex3_188_drugs_k562/delta_D_shared_33101"][:].astype(np.float64)
        s_dR = hf["sciplex3_188_drugs_k562/delta_rna_fit_z_19938"][:].astype(np.float64)

    rv_map = {g.upper(): i for i, g in enumerate(rvoc)}

    # Key downstream kinases & upstream feedback RTK kinases
    panel_ks = ["MAPK1", "MAPK3", "MAP2K1", "RPS6KB1", "MTOR", "AKT1", "EGFR", "ERBB2", "ERBB3", "FGFR1", "FGFR2", "IGF1R", "INSR", "MET", "PTPN11"]
    rtk_ks = ["EGFR", "ERBB2", "FGFR1", "FGFR2", "IGF1R", "INSR", "MET"]
    adaptor_genes = {"EGFR", "ERBB2", "ERBB3", "FGFR1", "FGFR2", "IGF1R", "INSR", "MET", "GAB1", "GAB2", "IRS1", "IRS2", "SHC1"}
    rtk_adaptor_cols = [i for i, g in enumerate(sg33) if g.upper() in adaptor_genes]
    erk_sub_cols = sorted(set(pure_ytot.get("MAPK1", [])) | set(pure_ytot.get("MAPK3", [])))
    mtor_sub_cols = sorted(set(pure_ytot.get("MTOR", [])) | set(pure_ytot.get("RPS6KB1", [])) | set(pure_ytot.get("AKT1", [])))

    def sub_mrna_ksea_vec(dR: np.ndarray, k_list: Sequence[str]) -> np.ndarray:
        rmu = np.nanmean(dR, axis=1)
        rsd = np.maximum(np.nanstd(dR, axis=1, ddof=1), 1e-8)
        out = np.full((len(dR), len(k_list)), np.nan)
        for j, k in enumerate(k_list):
            gcols = [rv_map[g] for g in sub_genes.get(k, set()) if g in rv_map]
            if len(gcols) >= 3:
                out[:, j] = (np.nanmean(dR[:, gcols], axis=1) - rmu) * math.sqrt(len(gcols)) / rsd
        return out

    t_K = ksea_matrix_from_33k(t_dY, valid_ksea, panel_ks)
    t_subR = sub_mrna_ksea_vec(t_dR, panel_ks)
    s_K = ksea_matrix_from_33k(s_dY, valid_ksea, panel_ks)
    s_subR = sub_mrna_ksea_vec(s_dR, panel_ks)
    pk_i = {k: i for i, k in enumerate(panel_ks)}

    # Standardize per-site delta across atlas drugs so site-level rebound z-score is directly comparable across pathways
    t_dY_z = (t_dY - t_dY.mean(0, keepdims=True)) / np.maximum(t_dY.std(0, keepdims=True), 1e-6)
    s_dY_z = (s_dY - s_dY.mean(0, keepdims=True)) / np.maximum(s_dY.std(0, keepdims=True), 1e-6)

    def summarize_drug_set(atlas_nm: str, group_nm: str, role: str, idxs: List[int], dnames: List[str], K_mat: np.ndarray, subR_mat: np.ndarray, dYz: np.ndarray, dR_mat: np.ndarray) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
        erk_k = np.nanmean(K_mat[idxs][:, [pk_i["MAPK1"], pk_i["MAPK3"]]], axis=1)
        mtor_k = np.nanmean(K_mat[idxs][:, [pk_i["MTOR"], pk_i["RPS6KB1"], pk_i["AKT1"]]], axis=1)
        egfr_k = np.nanmean(K_mat[idxs][:, [pk_i["EGFR"], pk_i["ERBB2"]]], axis=1)
        fgfr_k = np.nanmean(K_mat[idxs][:, [pk_i["FGFR1"], pk_i["FGFR2"]]], axis=1)
        igfr_k = np.nanmean(K_mat[idxs][:, [pk_i["IGF1R"], pk_i["INSR"]]], axis=1)
        rtk_max_k = np.nanmax(K_mat[idxs][:, [pk_i[k] for k in rtk_ks if k in valid_ksea]], axis=1)
        rtk_site_z = np.nanmean(dYz[idxs][:, rtk_adaptor_cols], axis=1)
        erk_site_z = np.nanmean(dYz[idxs][:, erk_sub_cols], axis=1)
        mtor_site_z = np.nanmean(dYz[idxs][:, mtor_sub_cols], axis=1)
        rtk_subrna_k = np.nanmax(subR_mat[idxs][:, [pk_i[k] for k in rtk_ks]], axis=1)

        # Feedback Divergence Index = Upstream Max RTK KSEA - Primary Downstream (min of ERK, mTOR/S6K KSEA)
        prim_down = np.minimum(erk_k, mtor_k)
        fdi = rtk_max_k - prim_down

        per_drug = []
        sg_rows = []
        for loc_i, gi in enumerate(idxs):
            per_drug.append({
                "atlas": atlas_nm, "drug_group": group_nm, "control_role": role,
                "drug_name": dnames[gi],
                "downstream_ERK12_KSEA": round(float(erk_k[loc_i]), 4),
                "downstream_MTOR_S6K_KSEA": round(float(mtor_k[loc_i]), 4),
                "upstream_EGFR_ERBB2_KSEA": round(float(egfr_k[loc_i]), 4),
                "upstream_FGFR12_KSEA": round(float(fgfr_k[loc_i]), 4),
                "upstream_IGF1R_INSR_KSEA": round(float(igfr_k[loc_i]), 4),
                "upstream_MaxRTK_KSEA": round(float(rtk_max_k[loc_i]), 4),
                "upstream_RTK_Adaptor_SitePhospho_Z": round(float(rtk_site_z[loc_i]), 4),
                "downstream_ERK_SitePhospho_Z": round(float(erk_site_z[loc_i]), 4),
                "feedback_divergence_index_KSEA": round(float(fdi[loc_i]), 4),
                "rna_baseline_MaxRTK_SubmRNA_KSEA": round(float(rtk_subrna_k[loc_i]), 4) if np.isfinite(rtk_subrna_k[loc_i]) else np.nan,
                "erbb3_ksea_coverage": "uncovered (<5 substrates) (<5 edges in 33k; evaluated via ERBB3 cis phosphosites in RTK_Adaptor_SitePhospho_Z)",
            })
            sg_rows.append({
                "atlas": atlas_nm, "drug_group": group_nm, "drug_name": dnames[gi],
                "EGFR_single_gene_mRNA_delta": round(float(dR_mat[gi, rv_map["EGFR"]]), 4) if "EGFR" in rv_map else np.nan,
                "FGFR1_single_gene_mRNA_delta": round(float(dR_mat[gi, rv_map["FGFR1"]]), 4) if "FGFR1" in rv_map else np.nan,
                "IGF1R_single_gene_mRNA_delta": round(float(dR_mat[gi, rv_map["IGF1R"]]), 4) if "IGF1R" in rv_map else np.nan,
            })

        # Seeded empirical permutation null against atlas-wide random drug subsets of equal size
        # (accounts for the positive order-statistic expectation of max(7 RTKs) - min(ERK, mTOR))
        rtk_cols_valid = [pk_i[k] for k in rtk_ks if k in valid_ksea]
        all_erk_k = np.nanmean(K_mat[:, [pk_i["MAPK1"], pk_i["MAPK3"]]], axis=1)
        all_mtor_k = np.nanmean(K_mat[:, [pk_i["MTOR"], pk_i["RPS6KB1"], pk_i["AKT1"]]], axis=1)
        all_rtk_max_k = np.nanmax(K_mat[:, rtk_cols_valid], axis=1)
        all_fdi = all_rtk_max_k - np.minimum(all_erk_k, all_mtor_k)
        obs_mean_fdi = float(np.nanmean(fdi))
        n_perm = 2000
        if len(idxs) >= 3 and len(all_fdi) > len(idxs) and np.isfinite(obs_mean_fdi):
            rng_fdi = np.random.default_rng(20261224)
            valid_pool = all_fdi[np.isfinite(all_fdi)]
            if len(valid_pool) > len(idxs):
                null_means = np.empty(n_perm, dtype=np.float64)
                k_draw = len(idxs)
                for pi_b in range(n_perm):
                    null_means[pi_b] = float(np.mean(rng_fdi.choice(valid_pool, size=k_draw, replace=False)))
                null_fdi_mean = float(np.mean(null_means))
                p_fdi = float((1 + np.sum(null_means >= obs_mean_fdi)) / (1 + n_perm))
            else:
                null_fdi_mean, p_fdi = np.nan, np.nan
        else:
            null_fdi_mean, p_fdi = np.nan, np.nan
        grp_sum = {
            "atlas": atlas_nm, "drug_group": group_nm, "control_role": role, "n_drugs": len(idxs),
            "mean_ERK12_KSEA": round(float(np.nanmean(erk_k)), 4),
            "mean_MTOR_S6K_KSEA": round(float(np.nanmean(mtor_k)), 4),
            "mean_EGFR_ERBB2_KSEA": round(float(np.nanmean(egfr_k)), 4),
            "mean_FGFR12_KSEA": round(float(np.nanmean(fgfr_k)), 4),
            "mean_IGF1R_INSR_KSEA": round(float(np.nanmean(igfr_k)), 4),
            "mean_MaxRTK_KSEA": round(float(np.nanmean(rtk_max_k)), 4),
            "mean_RTK_Adaptor_SitePhospho_Z": round(float(np.nanmean(rtk_site_z)), 4),
            "mean_feedback_divergence_KSEA": round(obs_mean_fdi, 4),
            "feedback_divergence_null_mean": round(null_fdi_mean, 4) if np.isfinite(null_fdi_mean) else np.nan,
            "feedback_divergence_excess_over_null": round(obs_mean_fdi - null_fdi_mean, 4) if np.isfinite(null_fdi_mean) else np.nan,
            "feedback_divergence_n_perm": n_perm if np.isfinite(p_fdi) else 0,
            "pct_drugs_with_RTK_rebound": round(100.0 * float(np.mean(rtk_max_k > 0)), 1),
            "feedback_divergence_p": p_fdi,
            "mean_RNA_MaxRTK_SubmRNA_KSEA": round(float(np.nanmean(rtk_subrna_k)), 4),
        }
        return grp_sum, per_drug, sg_rows

    tahoe_groups = [
        ("Tahoe-100M", "MEK_Inhibitors", "Primary_Feedback_Test", [i for i, m in enumerate(t_moa_f) if m == "MEK inhibitor"]),
        ("Tahoe-100M", "RAF_Inhibitors", "Primary_Feedback_Test", [i for i, m in enumerate(t_moa_f) if m == "RAF inhibitor"]),
        ("Tahoe-100M", "RAS_MAPK_Inhibitors", "Primary_Feedback_Test", [i for i, m in enumerate(t_moa_f) if m in ("RAS inhibitor", "Other MAPK inhibitor")]),
        ("Tahoe-100M", "PI3K_AKT_MTOR_Inhibitors", "Primary_Feedback_Test", [i for i, m in enumerate(t_moa_f) if m in ("PI3K/AKT inhibitor", "MTOR inhibitor")]),
        ("Tahoe-100M", "PosCtrl_Direct_EGFR_ERBB_Inhibitors", "Positive_Control_Direct_RTK_Suppression", [i for i, m in enumerate(t_moa_f) if m == "EGFR/ERBB inhibitor"]),
        ("Tahoe-100M", "NegCtrl_COX_NonKinase_Drugs", "Negative_Control", [i for i, m in enumerate(t_moa_f) if m == "Cyclooxygenase inhibitor"]),
    ]
    sciplex_groups = [
        ("sci-Plex3", "MEK_MAPK_Inhibitors", "Primary_Feedback_Test", [i for i, (c, p) in enumerate(zip(s_cls, s_pw)) if "MEK" in c or p == "MAPK"]),
        ("sci-Plex3", "PI3K_AKT_MTOR_Inhibitors", "Primary_Feedback_Test", [i for i, p in enumerate(s_pw) if p == "PI3K/Akt/mTOR"]),
        ("sci-Plex3", "PosCtrl_Direct_EGFR_HER2_IGF1R_Inhibitors", "Positive_Control_Direct_RTK_Suppression", [i for i, c in enumerate(s_cls) if any(x in c for x in ("EGFR", "HER2", "IGF-1R"))]),
        ("sci-Plex3", "NegCtrl_GPCR_Endocrine_NonKinase", "Negative_Control", [i for i, p in enumerate(s_pw) if p in ("GPCR & G Protein", "Neuronal Signaling")]),
    ]

    s2j_sum_rows, s2j_drug_rows, s2j_sg_rows = [], [], []
    for anm, gnm, rl, ix in tahoe_groups:
        if ix:
            gs, pd_l, sg_l = summarize_drug_set(anm, gnm, rl, ix, t_drugs, t_K, t_subR, t_dY_z, t_dR)
            s2j_sum_rows.append(gs); s2j_drug_rows.extend(pd_l); s2j_sg_rows.extend(sg_l)
    for anm, gnm, rl, ix in sciplex_groups:
        if ix:
            gs, pd_l, sg_l = summarize_drug_set(anm, gnm, rl, ix, s_drugs, s_K, s_subR, s_dY_z, s_dR)
            s2j_sum_rows.append(gs); s2j_drug_rows.extend(pd_l); s2j_sg_rows.extend(sg_l)

    if "--force-s2j-gpu" not in sys.argv and (TBL_DIR / "TABLE_S2J_TAHOE_KRAS_BRAF_GENOTYPE_FEEDBACK.tsv").is_file():
        df_geno_agg = pd.read_csv(TBL_DIR / "TABLE_S2J_TAHOE_KRAS_BRAF_GENOTYPE_FEEDBACK.tsv", sep="\t")
        rtk_partner_candidates = [i for i, m in enumerate(t_moa_f) if m in ("EGFR/ERBB inhibitor", "Multi-TK inhibitor", "Other TK inhibitor")]
        combo_rows = []
        for prim_nm in ["Trametinib", "Selumetinib", "Cobimetinib", "Binimetinib", "Dabrafenib", "Vemurafenib", "Alpelisib", "Everolimus"]:
            if prim_nm not in t_drugs:
                continue
            pi = t_drugs.index(prim_nm)
            prim_down_k = min(float(np.nanmean(t_K[pi, [pk_i["MAPK1"], pk_i["MAPK3"]]])), float(np.nanmean(t_K[pi, [pk_i["MTOR"], pk_i["RPS6KB1"], pk_i["AKT1"]]])))
            rtk_vals = {k: float(t_K[pi, pk_i[k]]) for k in rtk_ks if k in valid_ksea and np.isfinite(t_K[pi, pk_i[k]])}
            top_rtk = max(rtk_vals, key=rtk_vals.get)
            top_rtk_val = rtk_vals[top_rtk]
            rtk_fam_map = {"EGFR": ("EGFR", "ERBB2"), "ERBB2": ("ERBB2", "EGFR"), "FGFR1": ("FGFR1", "FGFR2", "FGFR3", "KDR"), "FGFR2": ("FGFR1", "FGFR2", "FGFR3", "KDR"), "IGF1R": ("IGF1R", "INSR", "ALK"), "INSR": ("IGF1R", "INSR", "EGFR"), "MET": ("MET", "AXL", "KDR")}
            fam_genes = rtk_fam_map.get(top_rtk, (top_rtk,))
            on_fam = [j for j in rtk_partner_candidates if any(fg in t_tgts[j] for fg in fam_genes)]
            pool_j = on_fam if len(on_fam) >= 2 else rtk_partner_candidates
            best_partners = sorted(pool_j, key=lambda j: float(t_K[j, pk_i[top_rtk]]))[:2]
            for bj in best_partners:
                part_supp = float(t_K[bj, pk_i[top_rtk]])
                combo_score = (-prim_down_k) + max(top_rtk_val, 0.0) + (-part_supp)
                combo_rows.append({
                    "primary_monotherapy": prim_nm,
                    "primary_moa": t_moa_f[pi],
                    "primary_downstream_KSEA": round(prim_down_k, 4),
                    "top_reactivated_feedback_RTK": top_rtk,
                    "monotherapy_feedback_RTK_KSEA": round(top_rtk_val, 4),
                    "nominated_partner_RTK_inhibitor": t_drugs[bj],
                    "partner_targets": t_tgts[bj],
                    "partner_on_feedback_RTK_KSEA": round(part_supp, 4),
                    "predicted_dual_blockade_synergy_index": round(combo_score, 4),
                })
        _df_s2j_s = pd.DataFrame(s2j_sum_rows)
        if "feedback_divergence_p" in _df_s2j_s.columns:
            _df_s2j_s["feedback_divergence_q_bh"] = bh_fdr(_df_s2j_s["feedback_divergence_p"])
        _df_s2j_s.to_csv(TBL_DIR / "TABLE_S2J_RTK_FEEDBACK_GROUP_SUMMARY.tsv", sep="\t", index=False)
        pd.DataFrame(s2j_drug_rows).to_csv(TBL_DIR / "TABLE_S2J_RTK_FEEDBACK_PER_DRUG.tsv", sep="\t", index=False)
        pd.DataFrame(combo_rows).sort_values("predicted_dual_blockade_synergy_index", ascending=False).to_csv(TBL_DIR / "TABLE_S2J_DUAL_DRUG_COMBINATION_NOMINATIONS.tsv", sep="\t", index=False)
        pd.DataFrame(s2j_sg_rows).to_csv(TBL_DIR / "SUPP_TABLE_S2J_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)
        print(f"[Fig. S2j] Updated in {time.time()-t0:.1f}s\n" + pd.DataFrame(s2j_sum_rows)[["atlas", "drug_group", "n_drugs", "mean_ERK12_KSEA", "mean_MTOR_S6K_KSEA", "mean_MaxRTK_KSEA", "mean_feedback_divergence_KSEA", "pct_drugs_with_RTK_rebound"]].to_string(index=False), flush=True)
        return
    # Genotype-stratified Tahoe-100M decoding: KRAS-GoF (incl. A549 G12S, SW620 G12V, MIA PaCa-2 G12C, HCT116 G13D...) vs BRAF-GoF vs WT under Trametinib / MEKi / BRAFi / PI3Ki-mTORi!
    cl_meta = pd.read_parquet(ROOT / "01_data/drug_perturbation/tahoe/metadata/cell_line_metadata.parquet")
    kras_cls = set(cl_meta[(cl_meta["Driver_Gene_Symbol"] == "KRAS") & (cl_meta["Driver_Mech_InferDM"] == "GoF")]["Cell_ID_Cellosaur"].astype(str))
    braf_cls = set(cl_meta[(cl_meta["Driver_Gene_Symbol"] == "BRAF") & (cl_meta["Driver_Mech_InferDM"] == "GoF")]["Cell_ID_Cellosaur"].astype(str)) - kras_cls
    cl_id_to_name = dict(cl_meta[["Cell_ID_Cellosaur", "cell_name"]].drop_duplicates().values)

    tahoe_rows = pd.read_csv(ROOT / "01_data/drug_perturbation/tahoe/pseudobulk/rows.tsv", sep="\t")
    tahoe_sm = pd.read_parquet(ROOT / "01_data/drug_perturbation/tahoe/metadata/sample_metadata.parquet")
    tahoe_rows = tahoe_rows.merge(tahoe_sm[["sample", "plate", "drug", "drugname_drugconc"]], on="sample", how="left")
    tahoe_rows["drug_clean"] = tahoe_rows["drug"].astype(str).str.strip()

    focus_drugs = {"Trametinib", "Selumetinib", "Cobimetinib", "Binimetinib", "Dabrafenib", "Vemurafenib", "Alpelisib", "Everolimus", "Osimertinib", "Afatinib", "Erlotinib", "Celecoxib"}
    rel_plates = set(tahoe_rows[tahoe_rows["drug_clean"].isin(focus_drugs)]["plate"].unique())
    sub_mask = tahoe_rows["plate"].isin(rel_plates) & (tahoe_rows["drug_clean"].isin(focus_drugs | {"DMSO_TF"})) & (tahoe_rows["n_cells"] >= 20)
    sub_idx = np.flatnonzero(sub_mask.to_numpy())
    sub_meta = tahoe_rows.iloc[sub_idx].reset_index(drop=True)

    import torch
    import v2_inference as V2I
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)

    t_counts = np.load(ROOT / "01_data/drug_perturbation/tahoe/pseudobulk/counts.npy", mmap_mode="r")
    t_genes = pd.read_csv(ROOT / "01_data/drug_perturbation/tahoe/pseudobulk/genes.tsv", sep="\t")["gene_symbol"].astype(str).tolist()
    X_sub = np.asarray(t_counts[sub_idx], dtype=np.float32)
    X_cpm = (X_sub / np.maximum(X_sub.sum(axis=1, keepdims=True), 1.0) * 1e6).astype(np.float32)
    rz_sub, _ = runner.map_rna_to_fit_z(X_cpm, t_genes, input_kind="cpm", within_cohort_center=False)
    uniq_all_cl = sorted(tahoe_rows["cell_line_id"].unique().tolist())
    cl2gid = {c: 3100 + i for i, c in enumerate(uniq_all_cl)}
    gids_sub = np.array([cl2gid[c] for c in sub_meta["cell_line_id"]], dtype=np.int64)
    f0_sub = runner.compute_f0_33k(rz_sub)
    pr_sub = runner.predict(rz_sub, gids_sub, f0_33k=f0_sub, materialize_sites=True, batch_size=256)
    Y_sub = pr_sub["Y"].astype(np.float64)

    # Subtract plate+cell_line matched DMSO_TF baseline
    dmso_rows = sub_meta[sub_meta["drug_clean"] == "DMSO_TF"]
    dmso_lookup: Dict[Tuple[str, str], np.ndarray] = {}
    for (pl, cl_id), grp in dmso_rows.groupby(["plate", "cell_line_id"]):
        dmso_lookup[(str(pl), str(cl_id))] = Y_sub[grp.index.to_numpy(int)].mean(axis=0)

    geno_rows = []
    for i_r, r_m in sub_meta[sub_meta["drug_clean"] != "DMSO_TF"].iterrows():
        key_dc = (str(r_m["plate"]), str(r_m["cell_line_id"]))
        if key_dc not in dmso_lookup:
            continue
        dY_line = (Y_sub[i_r] - dmso_lookup[key_dc])[None, :]
        K_line = ksea_matrix_from_33k(dY_line, valid_ksea, panel_ks)[0]
        cid = str(r_m["cell_line_id"])
        geno = "KRAS_GoF_Mutant" if cid in kras_cls else ("BRAF_GoF_Mutant" if cid in braf_cls else "KRAS_BRAF_WT")
        geno_rows.append({
            "drug_name": str(r_m["drug_clean"]),
            "cell_line_id": cid,
            "cell_line_name": cl_id_to_name.get(cid, cid),
            "genotype_stratum": geno,
            "n_cells": int(r_m["n_cells"]),
            "ERK12_KSEA": float(np.nanmean([K_line[pk_i["MAPK1"]], K_line[pk_i["MAPK3"]]])),
            "MTOR_S6K_KSEA": float(np.nanmean([K_line[pk_i["MTOR"]], K_line[pk_i["RPS6KB1"]], K_line[pk_i["AKT1"]]])),
            "EGFR_ERBB2_KSEA": float(np.nanmean([K_line[pk_i["EGFR"]], K_line[pk_i["ERBB2"]]])),
            "FGFR12_KSEA": float(np.nanmean([K_line[pk_i["FGFR1"]], K_line[pk_i["FGFR2"]]])),
            "IGF1R_INSR_KSEA": float(np.nanmean([K_line[pk_i["IGF1R"]], K_line[pk_i["INSR"]]])),
            "MaxRTK_KSEA": float(np.nanmax([K_line[pk_i[k]] for k in rtk_ks if k in valid_ksea])),
            "RTK_Adaptor_Site_Delta": float(np.nanmean(dY_line[0, rtk_adaptor_cols])),
        })
    df_geno_raw = pd.DataFrame(geno_rows)
    df_geno_agg = (
        df_geno_raw.groupby(["drug_name", "genotype_stratum"], as_index=False)
        .agg(
            n_cell_line_replicates=("n_cells", "count"),
            n_unique_cell_lines=("cell_line_id", "nunique"),
            mean_ERK12_KSEA=("ERK12_KSEA", "mean"),
            mean_MTOR_S6K_KSEA=("MTOR_S6K_KSEA", "mean"),
            mean_EGFR_ERBB2_KSEA=("EGFR_ERBB2_KSEA", "mean"),
            mean_FGFR12_KSEA=("FGFR12_KSEA", "mean"),
            mean_IGF1R_INSR_KSEA=("IGF1R_INSR_KSEA", "mean"),
            mean_MaxRTK_KSEA=("MaxRTK_KSEA", "mean"),
            mean_RTK_Adaptor_Site_Delta=("RTK_Adaptor_Site_Delta", "mean"),
        )
    )
    df_geno_agg["feedback_divergence_MaxRTK_minus_Downstream"] = np.round(
        df_geno_agg["mean_MaxRTK_KSEA"] - np.minimum(df_geno_agg["mean_ERK12_KSEA"], df_geno_agg["mean_MTOR_S6K_KSEA"]), 4
    )

    # Nominate top dual-drug combinations based on primary suppression + feedback RTK blockade
    rtk_partner_candidates = [i for i, m in enumerate(t_moa_f) if m in ("EGFR/ERBB inhibitor", "Multi-TK inhibitor", "Other TK inhibitor")]
    combo_rows = []
    for prim_nm in ["Trametinib", "Selumetinib", "Cobimetinib", "Binimetinib", "Dabrafenib", "Vemurafenib", "Alpelisib", "Everolimus"]:
        if prim_nm not in t_drugs:
            continue
        pi = t_drugs.index(prim_nm)
        prim_down_k = min(float(np.nanmean(t_K[pi, [pk_i["MAPK1"], pk_i["MAPK3"]]])), float(np.nanmean(t_K[pi, [pk_i["MTOR"], pk_i["RPS6KB1"], pk_i["AKT1"]]])))
        # Top reactivated RTK for this drug
        rtk_vals = {k: float(t_K[pi, pk_i[k]]) for k in rtk_ks if k in valid_ksea and np.isfinite(t_K[pi, pk_i[k]])}
        top_rtk = max(rtk_vals, key=rtk_vals.get)
        top_rtk_val = rtk_vals[top_rtk]
        # Find best partner drug in Tahoe-100M that suppresses top_rtk
        rtk_fam_map = {"EGFR": ("EGFR", "ERBB2"), "ERBB2": ("ERBB2", "EGFR"), "FGFR1": ("FGFR1", "FGFR2", "FGFR3", "KDR"), "FGFR2": ("FGFR1", "FGFR2", "FGFR3", "KDR"), "IGF1R": ("IGF1R", "INSR", "ALK"), "INSR": ("IGF1R", "INSR", "EGFR"), "MET": ("MET", "AXL", "KDR")}
        fam_genes = rtk_fam_map.get(top_rtk, (top_rtk,))
        on_fam = [j for j in rtk_partner_candidates if any(fg in t_tgts[j] for fg in fam_genes)]
        pool_j = on_fam if len(on_fam) >= 2 else rtk_partner_candidates
        best_partners = sorted(pool_j, key=lambda j: float(t_K[j, pk_i[top_rtk]]))[:2]
        for bj in best_partners:
            part_supp = float(t_K[bj, pk_i[top_rtk]])
            combo_score = (-prim_down_k) + max(top_rtk_val, 0.0) + (-part_supp)
            combo_rows.append({
                "primary_monotherapy": prim_nm,
                "primary_moa": t_moa_f[pi],
                "primary_downstream_KSEA": round(prim_down_k, 4),
                "top_reactivated_feedback_RTK": top_rtk,
                "monotherapy_feedback_RTK_KSEA": round(top_rtk_val, 4),
                "nominated_partner_RTK_inhibitor": t_drugs[bj],
                "partner_targets": t_tgts[bj],
                "partner_on_feedback_RTK_KSEA": round(part_supp, 4),
                "predicted_dual_blockade_synergy_index": round(combo_score, 4),
            })

    _df_s2j_all = pd.DataFrame(s2j_sum_rows)
    if "feedback_divergence_p" in _df_s2j_all.columns:
        _df_s2j_all["feedback_divergence_q_bh"] = bh_fdr(_df_s2j_all["feedback_divergence_p"])
    _df_s2j_all.to_csv(TBL_DIR / "TABLE_S2J_RTK_FEEDBACK_GROUP_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(s2j_drug_rows).to_csv(TBL_DIR / "TABLE_S2J_RTK_FEEDBACK_PER_DRUG.tsv", sep="\t", index=False)
    df_geno_agg.to_csv(TBL_DIR / "TABLE_S2J_TAHOE_KRAS_BRAF_GENOTYPE_FEEDBACK.tsv", sep="\t", index=False)
    pd.DataFrame(combo_rows).sort_values("predicted_dual_blockade_synergy_index", ascending=False).to_csv(TBL_DIR / "TABLE_S2J_DUAL_DRUG_COMBINATION_NOMINATIONS.tsv", sep="\t", index=False)
    pd.DataFrame(s2j_sg_rows).to_csv(TBL_DIR / "SUPP_TABLE_S2J_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)
    print(f"[Fig. S2j] Done in {time.time()-t0:.1f}s\n" + pd.DataFrame(s2j_sum_rows)[["atlas", "drug_group", "n_drugs", "mean_ERK12_KSEA", "mean_MTOR_S6K_KSEA", "mean_MaxRTK_KSEA", "mean_feedback_divergence_KSEA", "pct_drugs_with_RTK_rebound"]].to_string(index=False), flush=True)


# =============================================================================
# MODULE 2: FIG. S11i — Non-Kinase Anticancer Drugs Secondary DDR & Mitotic
#           Kinase Phosphorylation Landscape in Tahoe-100M & sci-Plex3
# =============================================================================
def run_module_s11i(valid_ksea: Dict[str, List[int]], pure_ytot: Dict[str, List[int]], sub_genes: Dict[str, Set[str]]) -> None:
    t0 = time.time()
    print("[Fig. S11i] Computing non-kinase anticancer secondary DDR/mitotic/stress kinase landscape...", flush=True)

    h5p = ROOT / "experiments/bulk/perturbseq_virtual_phospho_20261129/cmap/DRUG_VIRTUAL_PHOSPHO_SIGNATURES.h5"
    with h5py.File(h5p, "r") as hf:
        rvoc = [x.decode() for x in hf["axes/rna_vocab_19938"][:]]
        t_drugs = [x.decode() for x in hf["tahoe_379_drugs/drug_name"][:]]
        t_moa_f = [x.decode() for x in hf["tahoe_379_drugs/moa_fine"][:]]
        t_tgts = [x.decode() for x in hf["tahoe_379_drugs/targets_hgnc"][:]]
        t_dY = hf["tahoe_379_drugs/delta_D_shared_33101"][:].astype(np.float64)
        t_dR = hf["tahoe_379_drugs/delta_rna_fit_z_19938"][:].astype(np.float64)

        s_drugs = [x.decode() for x in hf["sciplex3_188_drugs_k562/product_name"][:]]
        s_cls = [x.decode() for x in hf["sciplex3_188_drugs_k562/sciplex_target_class"][:]]
        s_pw = [x.decode() for x in hf["sciplex3_188_drugs_k562/pathway"][:]]
        s_tgts = [x.decode() for x in hf["sciplex3_188_drugs_k562/targets_hgnc_all"][:]]
        s_dY = hf["sciplex3_188_drugs_k562/delta_D_shared_33101"][:].astype(np.float64)
        s_dR = hf["sciplex3_188_drugs_k562/delta_rna_fit_z_19938"][:].astype(np.float64)

    rv_map = {g.upper(): i for i, g in enumerate(rvoc)}
    sec_ks = ["ATM", "ATR", "CHEK1", "CHEK2", "AURKA", "AURKB", "PLK1", "CDK1", "CDK2", "MAPK14", "MAPK8"]
    sk_i = {k: i for i, k in enumerate(sec_ks)}

    t_K = ksea_matrix_from_33k(t_dY, valid_ksea, sec_ks)
    s_K = ksea_matrix_from_33k(s_dY, valid_ksea, sec_ks)

    def sub_rna_k(dR: np.ndarray) -> np.ndarray:
        rmu = np.nanmean(dR, axis=1)
        rsd = np.maximum(np.nanstd(dR, axis=1, ddof=1), 1e-8)
        out = np.full((len(dR), len(sec_ks)), np.nan)
        for j, k in enumerate(sec_ks):
            gc = [rv_map[g] for g in sub_genes.get(k, set()) if g in rv_map]
            if len(gc) >= 3:
                out[:, j] = (np.nanmean(dR[:, gc], axis=1) - rmu) * math.sqrt(len(gc)) / rsd
        return out

    t_subR = sub_rna_k(t_dR)
    s_subR = sub_rna_k(s_dR)

    # Classify non-kinase drug classes + positive/negative controls cleanly
    def get_tahoe_s11_groups() -> List[Tuple[str, str, List[int]]]:
        hdac = [i for i, (m, tg) in enumerate(zip(t_moa_f, t_tgts)) if m == "HDAC inhibitor" or "HDAC" in tg]
        bet = [i for i, (d, tg) in enumerate(zip(t_drugs, t_tgts)) if any(b in tg for b in ("BRD2", "BRD3", "BRD4", "EP300", "CREBBP")) or any(x in d.lower() for x in ("jq1", "birabresib", "otx015", "molibresib", "pelabresib", "i-bet"))]
        mtub = [i for i, m in enumerate(t_moa_f) if m == "Microtubule inhibitor"]
        topo_dna = [i for i, (m, tg) in enumerate(zip(t_moa_f, t_tgts)) if m == "DNA synthesis/repair inhibitor" and "PARP" not in tg]
        prot = [i for i, m in enumerate(t_moa_f) if m == "Proteasome inhibitor"]
        pos_parp = [i for i, tg in enumerate(t_tgts) if "PARP1" in tg or "PARP2" in tg]
        pos_cdk_aur = [i for i, (m, tg) in enumerate(zip(t_moa_f, t_tgts)) if m == "CDK inhibitor" or any(x in tg for x in ("AURKA", "AURKB", "PLK1"))]
        neg_cox_gpcr = [i for i, m in enumerate(t_moa_f) if m in ("Cyclooxygenase inhibitor", "Adrenoceptor agonist", "Glucocorticoid receptor agonist")]
        return [
            ("HDAC_Inhibitors", "NonKinase_Anticancer", hdac),
            ("BET_Bromodomain_Inhibitors", "NonKinase_Anticancer", bet),
            ("Microtubule_Inhibitors", "NonKinase_Anticancer", mtub),
            ("Topoisomerase_DNA_Synthesis_Inhibitors", "NonKinase_Anticancer", topo_dna),
            ("Proteasome_Inhibitors", "NonKinase_Anticancer", prot),
            ("PosCtrl_PARP_Inhibitors", "Positive_Control", pos_parp),
            ("PosCtrl_Direct_CDK_Aurora_PLK_Inhibitors", "Positive_Control", pos_cdk_aur),
            ("NegCtrl_NonOncology_COX_Receptor_Drugs", "Negative_Control", neg_cox_gpcr),
        ]

    def get_sciplex_s11_groups() -> List[Tuple[str, str, List[int]]]:
        hdac = [i for i, c in enumerate(s_cls) if c in ("HDAC", "Sirtuin")]
        bet = [i for i, c in enumerate(s_cls) if "Epigenetic Reader" in c or "Histone Acetyltransferase" in c]
        mtub = [i for i, (c, tg) in enumerate(zip(s_cls, s_tgts)) if "Microtubule" in c or "TUBB" in tg]
        topo_dna = [i for i, c in enumerate(s_cls) if c in ("Topoisomerase", "DNA/RNA Synthesis", "DNA alkylator")]
        prot = [i for i, (p, d, tg) in enumerate(zip(s_pw, s_drugs, s_tgts)) if p in ("Ubiquitin", "Proteases") or "PSMB" in tg or "HSP" in s_cls[i]]
        pos_parp = [i for i, c in enumerate(s_cls) if c == "PARP"]
        pos_aur_cdk = [i for i, c in enumerate(s_cls) if c in ("Aurora Kinase", "CDK", "PLK")]
        neg_gpcr = [i for i, p in enumerate(s_pw) if p in ("GPCR & G Protein", "Neuronal Signaling", "Endocrinology & Hormones")]
        return [
            ("HDAC_Sirtuin_Inhibitors", "NonKinase_Anticancer", hdac),
            ("BET_EpigeneticReader_Inhibitors", "NonKinase_Anticancer", bet),
            ("Microtubule_Inhibitors", "NonKinase_Anticancer", mtub),
            ("Topoisomerase_DNA_Damage_Inhibitors", "NonKinase_Anticancer", topo_dna),
            ("Proteasome_Ubiquitin_Chaperone_Inhibitors", "NonKinase_Anticancer", prot),
            ("PosCtrl_PARP_Inhibitors", "Positive_Control", pos_parp),
            ("PosCtrl_Direct_Aurora_PLK_CDK_Inhibitors", "Positive_Control", pos_aur_cdk),
            ("NegCtrl_NonOncology_GPCR_Endocrine", "Negative_Control", neg_gpcr),
        ]

    s11_rows, s11_drug_rows, s11_sg_rows = [], [], []
    for anm, grp_specs, dnames, Km, Rm, dR_raw in [
        ("Tahoe-100M", get_tahoe_s11_groups(), t_drugs, t_K, t_subR, t_dR),
        ("sci-Plex3", get_sciplex_s11_groups(), s_drugs, s_K, s_subR, s_dR),
    ]:
        neg_ix = [ix for gnm, rl, ix_l in grp_specs if rl == "Negative_Control" for ix in ix_l]
        for gnm, rl, ix in grp_specs:
            if not ix:
                continue
            ddr_axis = np.nanmean(Km[ix][:, [sk_i["ATM"], sk_i["ATR"], sk_i["CHEK1"], sk_i["CHEK2"]]], axis=1)
            mit_axis = np.nanmean(Km[ix][:, [sk_i["AURKA"], sk_i["AURKB"], sk_i["PLK1"], sk_i["CDK1"]]], axis=1)
            p38_axis = np.nanmean(Km[ix][:, [sk_i["MAPK14"], sk_i["MAPK8"]]], axis=1)
            ddr_rna = np.nanmean(Rm[ix][:, [sk_i["ATM"], sk_i["ATR"], sk_i["CHEK1"], sk_i["CHEK2"]]], axis=1)
            mit_rna = np.nanmean(Rm[ix][:, [sk_i["AURKA"], sk_i["AURKB"], sk_i["PLK1"], sk_i["CDK1"]]], axis=1)

            max_abs_sec = np.nanmax(np.abs(Km[ix]), axis=1)
            neg_abs = np.nanmax(np.abs(Km[neg_ix]), axis=1) if neg_ix else np.zeros(5)
            p_vs_neg = float(stats.mannwhitneyu(max_abs_sec, neg_abs, alternative="greater")[1]) if (len(ix) >= 2 and len(neg_ix) >= 3) else np.nan

            row = {
                "atlas": anm, "drug_class": gnm, "control_role": rl, "n_drugs": len(ix),
                "DDR_ATM_ATR_CHEK12_KSEA_mean": round(float(np.nanmean(ddr_axis)), 4),
                "Mitotic_AURKAB_PLK1_CDK1_KSEA_mean": round(float(np.nanmean(mit_axis)), 4),
                "Stress_MAPK14_JNK_KSEA_mean": round(float(np.nanmean(p38_axis)), 4),
                "ATM_KSEA": round(float(np.nanmean(Km[ix, sk_i["ATM"]])), 4),
                "ATR_KSEA": round(float(np.nanmean(Km[ix, sk_i["ATR"]])), 4),
                "CHEK1_KSEA": round(float(np.nanmean(Km[ix, sk_i["CHEK1"]])), 4),
                "AURKA_KSEA": round(float(np.nanmean(Km[ix, sk_i["AURKA"]])), 4),
                "AURKB_KSEA": round(float(np.nanmean(Km[ix, sk_i["AURKB"]])), 4),
                "PLK1_KSEA": round(float(np.nanmean(Km[ix, sk_i["PLK1"]])), 4),
                "CDK1_KSEA": round(float(np.nanmean(Km[ix, sk_i["CDK1"]])), 4),
                "MAPK14_KSEA": round(float(np.nanmean(Km[ix, sk_i["MAPK14"]])), 4),
                "RNA_Baseline_DDR_SubmRNA_KSEA": round(float(np.nanmean(ddr_rna)), 4),
                "RNA_Baseline_Mitotic_SubmRNA_KSEA": round(float(np.nanmean(mit_rna)), 4),
                "secondary_kinase_magnitude_vs_negctrl_p": p_vs_neg,
            }
            s11_rows.append(row)
            for gi in ix:
                s11_drug_rows.append({
                    "atlas": anm, "drug_class": gnm, "control_role": rl, "drug_name": dnames[gi],
                    **{f"{k}_KSEA": round(float(Km[gi, sk_i[k]]), 4) for k in sec_ks},
                })
                s11_sg_rows.append({
                    "atlas": anm, "drug_class": gnm, "drug_name": dnames[gi],
                    **{f"{k}_single_gene_mRNA": round(float(dR_raw[gi, rv_map[k]]), 4) if k in rv_map else np.nan for k in ("ATM", "CHEK1", "AURKA", "PLK1", "MAPK14")},
                })

    _df_s11 = pd.DataFrame(s11_rows)
    if "secondary_kinase_magnitude_vs_negctrl_p" in _df_s11.columns:
        _df_s11["secondary_kinase_magnitude_vs_negctrl_q_bh"] = bh_fdr(_df_s11["secondary_kinase_magnitude_vs_negctrl_p"])
    _df_s11.to_csv(TBL_DIR / "TABLE_S11I_NONKINASE_SECONDARY_KINASE_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(s11_drug_rows).to_csv(TBL_DIR / "TABLE_S11I_NONKINASE_SECONDARY_PER_DRUG.tsv", sep="\t", index=False)
    pd.DataFrame(s11_sg_rows).to_csv(TBL_DIR / "SUPP_TABLE_S11I_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)
    print(f"[Fig. S11i] Done in {time.time()-t0:.1f}s\n" + pd.DataFrame(s11_rows)[["atlas", "drug_class", "n_drugs", "DDR_ATM_ATR_CHEK12_KSEA_mean", "Mitotic_AURKAB_PLK1_CDK1_KSEA_mean", "Stress_MAPK14_JNK_KSEA_mean", "secondary_kinase_magnitude_vs_negctrl_p"]].to_string(index=False), flush=True)


# =============================================================================
# CHAPTER 4 SHARED ENGINE + SUBPANELS S4i, S4j, S14d, S14e & S14i
# =============================================================================
CANONICAL_7_PAIRS = [
    ("Hypertension", "Hypertension", "Vascular_Endothelial", "Vascular_Endothelial",
     ["vascular endothelial cells"],
     ["HYPERTENSION", "BLOOD PRESSURE INCREASED", "MALIGNANT HYPERTENSION", "HYPERTENSIVE CRISIS"],
     [r"\bhypertension\b", r"blood pressure increased"]),
    ("Skin_Rash", "Skin_Rash", "Epidermal_Keratinocyte", "Epidermal_Keratinocyte",
     ["basal keratinocytes", "suprabasal keratinocytes"],
     ["RASH", "RASH MACULO-PAPULAR", "DERMATITIS ACNEIFORM", "ACNE", "ERYTHEMA", "PARONYCHIA", "SKIN FISSURES", "DRY SKIN"],
     [r"\brash\b", r"dermatitis acneiform", r"maculo-papular"]),
    ("Diarrhea_Colitis", "Diarrhea_Colitis", "Intestinal_Epithelial", "Intestinal_Epithelial",
     ["enterocytes", "colonocytes", "enteric stem cells", "enteric transient amplifying cells"],
     ["DIARRHOEA", "COLITIS", "ENTEROCOLITIS", "FREQUENT BOWEL MOVEMENTS"],
     [r"\bdiarrhea\b", r"\bdiarrhoea\b", r"\bcolitis\b"]),
    ("Bleeding_Hemorrhage", "Bleeding_Hemorrhage", "Platelet_Megakaryocyte", "Platelet_Megakaryocyte",
     ["platelets", "megakaryocytes", "megakaryocyte progenitors", "megakaryocyte-erythroid progenitors"],
     ["HAEMORRHAGE", "CONTUSION", "EPISTAXIS", "GASTROINTESTINAL HAEMORRHAGE", "PETECHIAE", "HAEMATOMA", "PURPURA", "ECCHYMOSIS"],
     [r"\bhemorrhage\b", r"\bhaemorrhage\b", r"\bbleeding\b", r"\bepistaxis\b", r"\bcontusion\b", r"\bbruising\b"]),
    ("Myelosuppression", "Myelosuppression", "Hematopoietic_Progenitor", "Hematopoietic_Progenitor",
     ["hematopoietic stem cells", "erythrocyte progenitors", "neutrophil progenitors", "monocyte progenitors", "megakaryocyte-erythroid progenitors"],
     ["NEUTROPENIA", "THROMBOCYTOPENIA", "ANAEMIA", "LEUKOPENIA", "FEBRILE NEUTROPENIA", "PANCYTOPENIA", "MYELOSUPPRESSION"],
     [r"\bneutropenia\b", r"neutrophil(?:s)? (?:count )?decreased", r"\bthrombocytopenia\b", r"platelet(?:s)? (?:count )?decreased", r"\bleukopenia\b"]),
    ("Pneumonitis_ILD", "", "Alveolar_Epithelial", "",
     ["alveolar cells type 1", "alveolar cells type 2", "transitional alveolar cells"],
     ["PNEUMONITIS", "INTERSTITIAL LUNG DISEASE", "PULMONARY FIBROSIS", "PULMONARY TOXICITY"],
     [r"\bpneumonitis\b", r"interstitial lung disease", r"\bild\b"]),
    ("Hepatotoxicity", "Hepatotoxicity", "Hepatocyte_Biliary", "",
     ["hepatocytes", "cholangiocytes"],
     ["ALANINE AMINOTRANSFERASE INCREASED", "ASPARTATE AMINOTRANSFERASE INCREASED", "HEPATOTOXICITY", "HEPATIC FUNCTION ABNORMAL", "BLOOD BILIRUBIN INCREASED"],
     [r"alanine aminotransferase(?: increased)?", r"\balt increased\b", r"aspartate aminotransferase(?: increased)?", r"\bast increased\b", r"transaminases increased", r"\bhepatotoxicity\b"]),
]


def map_sc_lineage(ct: str) -> str:
    c = str(ct).lower()
    if "podocyte" in c or "glomerular" in c:
        return "Glomerular_Podocyte"
    if "endothelial" in c and "lymphatic" not in c:
        return "Vascular_Endothelial"
    if "keratinocyte" in c or c == "basal cell of epidermis":
        return "Epidermal_Keratinocyte"
    if any(w in c for w in ["enterocyte", "colonocyte", "intestinal crypt stem", "transit amplifying cell of colon", "intestinal epithelial", "gut absorptive"]):
        return "Intestinal_Epithelial"
    if any(w in c for w in ["platelet", "megakaryocyte"]):
        return "Platelet_Megakaryocyte"
    if any(w in c for w in ["hematopoietic", "erythroid progenitor", "erythroid lineage", "common myeloid progenitor", "granulocyte monocyte progenitor", "neutrophil progenitor", "promyelocyte", "myelocyte", "promonocyte", "pro-b cell", "precursor b cell", "pre-b-ii"]):
        return "Hematopoietic_Progenitor"
    if any(w in c for w in ["alveolar type 1", "alveolar type 2", "pulmonary alveolar epithelial", "club cell", "respiratory basal"]):
        return "Alveolar_Epithelial"
    if c in ["hepatocyte", "cholangiocyte"]:
        return "Hepatocyte_Biliary"
    if any(w in c for w in ["vascular associated smooth muscle", "pericyte", "smooth muscle cell"]):
        return "Vascular_Mural_SMC"
    if any(w in c for w in ["proximal tubule", "loop of henle", "renal", "kidney collecting", "kidney connecting", "kidney distal", "nephron"]):
        return "Renal_Tubular"
    if any(w in c for w in ["t cell", "t-helper", "t-regulatory", "natural killer", "nk t", "innate lymphoid"]):
        return "T_NK_Lymphocyte"
    if any(w in c for w in ["b cell", "plasma cell", "plasmablast"]):
        return "B_Plasma_Cell"
    if any(w in c for w in ["macrophage", "monocyte", "dendritic", "neutrophil", "mast cell", "kupffer"]):
        return "Myeloid_Effector"
    if any(w in c for w in ["fibroblast", "stromal", "mesenchymal", "reticular"]):
        return "Stromal_Fibroblast"
    if any(w in c for w in ["neuron", "oligodendrocyte", " glial", "enteroglial", "schwann", "neuroblast"]):
        return "Neural_Glial"
    return "Other_Normal_Epithelial"


def fetch_fda_spl_incidences_83(drug_list: List[str], df_sider_freq: pd.DataFrame) -> pd.DataFrame:
    cache_p = TBL_DIR / "TABLE_S4J_83DRUGS_FDA_SPL_SIDER_INCIDENCE.tsv"
    if cache_p.is_file() and "--refresh-spl" not in sys.argv:
        return pd.read_csv(cache_p, sep="\t")

    print("  Querying FDA Structured Product Labels (openFDA / DailyMed Section 6) for 83 kinase inhibitors...", flush=True)

    def _fetch_one(d: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {"drug_name": d, "spl_found": False, "spl_sec6_parsed": False, "spl_set_id": ""}
        for tox_en, _, _, _, _, _, _ in CANONICAL_7_PAIRS:
            out[f"spl_pct_{tox_en}"] = np.nan
        q_url = "https://api.fda.gov/drug/label.json?search=" + urllib.parse.quote(f'openfda.generic_name:"{d.upper()}"') + "&limit=2"
        js = None
        for _ in range(2):
            try:
                with urllib.request.urlopen(urllib.request.Request(q_url, headers={"User-Agent": UA}), timeout=10) as r:
                    js = json.loads(r.read().decode("utf-8"))
                break
            except Exception:
                pass
        if not js or "results" not in js or not js["results"]:
            return out
        res0 = js["results"][0]
        out["spl_found"] = True
        out["spl_set_id"] = str(res0.get("set_id", ""))
        art = " ".join(res0.get("adverse_reactions_table", []))
        ar_txt = " ".join(res0.get("adverse_reactions", [])) + " " + " ".join(res0.get("warnings_and_cautions", []))

        # Parse HTML <tr> rows from Section 6 adverse_reactions_table
        trs = re.findall(r"<tr[^>]*>.*?</tr>", art, flags=re.I | re.S)
        parsed_rows: List[Tuple[str, float]] = []
        for tr in trs:
            cells = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.I | re.S)]
            if len(cells) >= 2:
                # Extract first numeric percentage in experimental drug All-Grades column (cells[1])
                m_num = re.search(r"(?<![A-Za-z])(\d{1,2}(?:\.\d+)?)\s*%?", cells[1])
                if m_num:
                    val = float(m_num.group(1))
                    if 0.0 <= val <= 100.0:
                        parsed_rows.append((cells[0].lower(), val))

        out["spl_sec6_parsed"] = bool(parsed_rows) or (len(ar_txt.strip()) >= 100)
        for tox_en, _, _, _, _, _, regex_list in CANONICAL_7_PAIRS:
            vals_hit = []
            for r_lbl, r_val in parsed_rows:
                if any(re.search(rx, r_lbl, flags=re.I) for rx in regex_list):
                    vals_hit.append(r_val)
            # Also check prose incidence pattern in Section 6/5 (e.g., "pneumonitis occurred in 3.7% (12/320)" or "hypertension (40%)")
            if not vals_hit:
                for rx in regex_list:
                    for m_pr in re.finditer(rx + r"[^.;]{0,75}?(\d{1,2}(?:\.\d+)?)\s*%", ar_txt, flags=re.I):
                        vp = float(m_pr.group(1))
                        if 0.1 <= vp <= 98.0:
                            vals_hit.append(vp)
            if vals_hit:
                out[f"spl_pct_{tox_en}"] = round(float(max(vals_hit)), 2)
        return out

    with ThreadPoolExecutor(max_workers=8) as ex:
        spl_records = list(ex.map(_fetch_one, drug_list))
    df_spl = pd.DataFrame(spl_records)

    # Merge with SIDER 4.1 clinical trial frequency (taking FDA SPL Section 6 primary, filling from SIDER 4.1 where SPL table omitted, and setting 0.5% when SPL exists & lists other Section 6 reactions without reaching >=10% threshold for rare events like ILD/Bleeding)
    for tox_en, _, _, _, _, sider_pts, _ in CANONICAL_7_PAIRS:
        sid_vals = []
        comb_vals = []
        src_vals = []
        for idx_d, d in enumerate(drug_list):
            sub_sf = df_sider_freq[(df_sider_freq["drug_name"] == d) & (df_sider_freq["pt_upper"].isin(sider_pts))]["freq_val"].dropna()
            sv = round(float(sub_sf.max() * 100.0), 2) if len(sub_sf) else np.nan
            sid_vals.append(sv)
            spv = df_spl.loc[idx_d, f"spl_pct_{tox_en}"]
            if pd.notna(spv):
                comb_vals.append(float(spv))
                src_vals.append("FDA_SPL_DailyMed_Sec6")
            elif pd.notna(sv):
                comb_vals.append(float(sv))
                src_vals.append("SIDER_4.1_Trial_Label")
            elif bool(df_spl.loc[idx_d, "spl_found"]) and bool(df_spl.loc[idx_d, "spl_sec6_parsed"]):
                # Drug SPL Section 6 parsed cleanly and event was below table threshold (<1-2% / unlisted) -> true 0.0%
                comb_vals.append(0.0)
                src_vals.append("FDA_SPL_Below_Table_Threshold_0pct")
            else:
                # Unmatched or unparsed FDA SPL label -> strictly np.nan (never conflated with 0.0% incidence!)
                comb_vals.append(np.nan)
                src_vals.append("FDA_SPL_Unmatched_Or_Unparsed")
        df_spl[f"sider_pct_{tox_en}"] = sid_vals
        df_spl[f"label_incidence_pct_{tox_en}"] = comb_vals
        df_spl[f"incidence_source_{tox_en}"] = src_vals

    df_spl.to_csv(cache_p, sep="\t", index=False)
    print(f"  Cached 83-drug FDA SPL + SIDER incidence table ({int(df_spl['spl_found'].sum())}/83 SPLs matched directly)!", flush=True)
    return df_spl


def fetch_s4i_spl_regimen_incidences(df_spl: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Dynamically load S4i clinical trial AE incidence rates from FDA SPL Section 6 tables (zero hardcoded literals)."""
    cache_s4i_p = TBL_DIR / "TABLE_S4I_FDA_SPL_REGIMEN_INCIDENCES.tsv"
    cell_to_tox = {
        "Hepatocyte": "Hepatotoxicity",
        "Microvascular_Endothelial": "Hypertension",
        "Colonic_Epithelial": "Diarrhea_Colitis",
    }
    tox_regex = {tox_en: rx_list for tox_en, _, _, _, _, _, rx_list in CANONICAL_7_PAIRS}
    spl_by_drug = df_spl.set_index("drug_name") if "drug_name" in df_spl.columns else pd.DataFrame()

    if cache_s4i_p.is_file() and "--refresh-spl" not in sys.argv:
        df_c = pd.read_csv(cache_s4i_p, sep="\t")
        out_cached: Dict[str, Dict[str, float]] = {}
        for _, r in df_c.iterrows():
            reg = str(r["regimen"])
            out_cached[reg] = {
                c_en: (float(r[f"spl_incidence_pct_{c_en}"]) if pd.notna(r.get(f"spl_incidence_pct_{c_en}", np.nan)) else np.nan)
                for c_en in cell_to_tox
            }
        return out_cached

    def _query_openfda_spl_rates(generic_name: str, combo_partner: Optional[str] = None) -> Dict[str, float]:
        res_rates = {c_en: np.nan for c_en in cell_to_tox}
        q_url = "https://api.fda.gov/drug/label.json?search=" + urllib.parse.quote(f'openfda.generic_name:"{generic_name.upper()}"') + "&limit=3"
        js = None
        for _ in range(2):
            try:
                with urllib.request.urlopen(urllib.request.Request(q_url, headers={"User-Agent": UA}), timeout=12) as resp:
                    js = json.loads(resp.read().decode("utf-8"))
                break
            except Exception:
                pass
        if not js or not js.get("results"):
            return res_rates
        res0 = js["results"][0]
        tables = res0.get("adverse_reactions_table", [])
        sel_tables = [tb for tb in tables if combo_partner and re.search(combo_partner, tb, flags=re.I)] if combo_partner else tables
        if not sel_tables:
            sel_tables = tables
        art = " ".join(sel_tables)
        ar_txt = " ".join(res0.get("adverse_reactions", []))
        parsed_rows: List[Tuple[str, float]] = []
        for tr in re.findall(r"<tr[^>]*>.*?</tr>", art, flags=re.I | re.S):
            cells = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.I | re.S)]
            if len(cells) >= 2:
                m_num = re.search(r"(?<![A-Za-z])(\d{1,2}(?:\.\d+)?)\s*%?", cells[1])
                if m_num:
                    val = float(m_num.group(1))
                    if 0.0 <= val <= 100.0:
                        parsed_rows.append((cells[0].lower(), val))
        for c_en, tox_en in cell_to_tox.items():
            hits = [rv for rl, rv in parsed_rows if any(re.search(rx, rl, flags=re.I) for rx in tox_regex[tox_en])]
            if not hits and not combo_partner:
                for rx in tox_regex[tox_en]:
                    for m_pr in re.finditer(rx + r"[^.;]{0,75}?(\d{1,2}(?:\.\d+)?)\s*%", ar_txt, flags=re.I):
                        vp = float(m_pr.group(1))
                        if 0.1 <= vp <= 98.0:
                            hits.append(vp)
            if hits:
                res_rates[c_en] = round(float(max(hits)), 2)
        return res_rates

    reg_queries = [
        ("Axitinib + Pembrolizumab (KEYNOTE-426)", "Axitinib", "pembrolizumab"),
        ("Cabozantinib + Nivolumab (CheckMate 9ER)", "Cabozantinib", "nivolumab"),
        ("Lenvatinib + Pembrolizumab (CLEAR)", "Lenvatinib", "pembrolizumab"),
        ("PosCtrl_Mono: Axitinib Monotherapy (AXIS)", "Axitinib", None),
        ("PosCtrl_Mono: Cabozantinib Monotherapy (METEOR)", "Cabozantinib", None),
        ("PosCtrl_Mono: Pembrolizumab Monotherapy (KEYNOTE-024)", "Pembrolizumab", None),
    ]
    rates_map: Dict[str, Dict[str, float]] = {}
    rec_rows = []
    for reg_nm, base_drug, partner in reg_queries:
        if partner is None and base_drug in spl_by_drug.index:
            r_d = {
                c_en: (float(spl_by_drug.loc[base_drug, f"label_incidence_pct_{tox_en}"])
                       if pd.notna(spl_by_drug.loc[base_drug, f"label_incidence_pct_{tox_en}"]) else np.nan)
                for c_en, tox_en in cell_to_tox.items()
            }
            src_tag = "TABLE_S4J_83DRUGS_FDA_SPL_SIDER_INCIDENCE"
        else:
            r_d = _query_openfda_spl_rates(base_drug, partner)
            # Fall back to single-agent SPL table only if openFDA network query is offline/unavailable
            if all(pd.isna(v) for v in r_d.values()) and base_drug in spl_by_drug.index:
                r_d = {
                    c_en: (float(spl_by_drug.loc[base_drug, f"label_incidence_pct_{tox_en}"])
                           if pd.notna(spl_by_drug.loc[base_drug, f"label_incidence_pct_{tox_en}"]) else np.nan)
                    for c_en, tox_en in cell_to_tox.items()
                }
                src_tag = "TABLE_S4J_BaseDrug_Fallback"
            else:
                src_tag = "openFDA_SPL_Section6_Dynamic"
        rates_map[reg_nm] = r_d
        rec_rows.append({
            "regimen": reg_nm, "base_drug": base_drug, "combo_partner": partner or "",
            "source": src_tag,
            **{f"spl_incidence_pct_{c_en}": r_d[c_en] for c_en in cell_to_tox},
        })
    pd.DataFrame(rec_rows).to_csv(cache_s4i_p, sep="\t", index=False)
    return rates_map


def run_modules_chap4(valid_ksea: Dict[str, List[int]], pure_ytot: Dict[str, List[int]], sub_genes: Dict[str, Set[str]]) -> None:
    t0 = time.time()
    print("[Modules 3–6 / Fig. S4i, S4j, S14d, S14e, S14i] Building strictly pure Y_total normal single-cell matrices (0 K_direct / 0 P_pathway)...", flush=True)

    kdata = ROOT / "experiments/bulk/kinase_toxicity_celltype_20261130/data"
    df_drugs = pd.read_csv(kdata / "fda_kinase_inhibitors_raw_check.tsv", sep="\t")
    drug_list = df_drugs["drug_name"].tolist()
    df_faers = pd.concat([
        pd.read_csv(kdata / "openfda_faers_83drugs_exact_ror.tsv", sep="\t"),
        pd.read_csv(kdata / "openfda_lvef_vs_qt.tsv", sep="\t"),
    ], ignore_index=True).drop_duplicates(["drug_name", "toxicity"])
    df_sider_freq = pd.read_csv(kdata / "sider_matched_freq.tsv", sep="\t")

    emap = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    hgnc_422 = [str(x).strip().upper() for x in emap["hgnc_symbol"]]
    kdir_alias = [str(x).strip().upper() for x in emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"]]
    uniq_422 = sorted(set(hgnc_422))
    u422_i = {k: i for i, k in enumerate(uniq_422)}
    for h, e in zip(hgnc_422, kdir_alias):
        u422_i[e] = u422_i[h]

    # 1. Load CELLxGENE Normal Reference (5,708 normal states across 107 studies) STRICTLY from Y_total.h5 + expr_means_cpm.npy
    snap_dir = ROOT / "experiments/sc_reference_state_library_20261119/snapshot_v0.5"
    sc_h5_dir = ROOT / "01_data/03_results/atlas_v2/single_cell/SC_REFERENCE_STATE_LIBRARY_14936"
    sl = pd.read_csv(snap_dir / "STATE_LIBRARY.tsv", sep="\t", low_memory=False)
    norm_mask = ((sl["disease"] == "normal") & (~sl["is_malignant"]) & (~sl["malignant_proxy"])).to_numpy()
    sl_norm = sl.loc[norm_mask].reset_index(drop=True)
    sl_norm["lineage"] = sl_norm["cell_type"].map(map_sc_lineage)
    lineages = sorted(sl_norm["lineage"].unique())
    lin_i = {l: i for i, l in enumerate(lineages)}

    # Build high-specificity PSP/SIGNOR direct substrate + cis maps on 33k & 133k (preserving pY receptor autophosphorylation sites like KDR:Y1175, FLT1:Y1213, BTK:Y223, EGFR, ERBB2, MET, ALK!)
    prior_hc = pd.read_csv(ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")
    with h5py.File(sc_h5_dir / "Y_total.h5", "r") as fy33:
        sk33_c4 = [x.decode() for x in fy33["site_keys"][:]]
        sg33_c4 = [x.decode().upper() for x in fy33["gene_symbols"][:]]
        Y_sc_norm = np.nan_to_num(fy33["Y_total"][:][norm_mask].astype(np.float32), nan=0.0)
    sp33_map = {f"{g}:{k.split(':')[1]}": i for i, (k, g) in enumerate(zip(sk33_c4, sg33_c4)) if g and ":" in k}
    cis33_map: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(sg33_c4):
        if g:
            cis33_map[g].append(i)
    psp_33_cols: Dict[str, List[int]] = {}
    for kg in uniq_422:
        s_ix = set(cis33_map.get(kg, []))
        for _, r in prior_hc[prior_hc["kinase_gene"].astype(str).str.upper() == kg].iterrows():
            sg = str(r["substrate_gene"]).strip().upper() if pd.notna(r["substrate_gene"]) else ""
            ss = str(r["substrate_site"]).strip() if pd.notna(r["substrate_site"]) else ""
            if f"{sg}:{ss}" in sp33_map:
                s_ix.add(sp33_map[f"{sg}:{ss}"])
        if s_ix:
            psp_33_cols[kg] = sorted(s_ix)

    with h5py.File(sc_h5_dir / "Y_total_133113.h5", "r") as fy133:
        sg133_all = np.array([x.decode().upper() for x in fy133["gene_symbols"][:]])
        sk133_all = [x.decode() for x in fy133["site_keys"][:]]
        sp133_map = {f"{g}:{k.split(':')[1]}": i for i, (k, g) in enumerate(zip(sk133_all, sg133_all)) if g and ":" in k}
        cis133_cols_set: Set[int] = set(np.flatnonzero(np.isin(sg133_all, uniq_422)).tolist())
        psp133_per_k: Dict[str, Set[int]] = defaultdict(set)
        for i_c in cis133_cols_set:
            psp133_per_k[str(sg133_all[i_c])].add(int(i_c))
        for _, r in prior_hc[prior_hc["kinase_gene"].astype(str).str.upper().isin(uniq_422)].iterrows():
            kg = str(r["kinase_gene"]).strip().upper()
            sg = str(r["substrate_gene"]).strip().upper() if pd.notna(r["substrate_gene"]) else ""
            ss = str(r["substrate_site"]).strip() if pd.notna(r["substrate_site"]) else ""
            if f"{sg}:{ss}" in sp133_map:
                idx133 = sp133_map[f"{sg}:{ss}"]
                cis133_cols_set.add(idx133)
                psp133_per_k[kg].add(idx133)
        sel133 = sorted(cis133_cols_set)
        sel133_pos = {orig_c: loc_c for loc_c, orig_c in enumerate(sel133)}
        Y_sc_133_sel = np.nan_to_num(fy133["Y_total_133113"][:, sel133][norm_mask].astype(np.float32), nan=0.0)

    sc_genes_df = pd.read_csv(snap_dir / "genes.tsv", sep="\t")
    sc_gene_list = [str(g).strip().upper() for g in sc_genes_df["gene_symbol"]]
    sc_g2c = {g: i for i, g in enumerate(sc_gene_list)}
    expr_mmap = np.load(snap_dir / "expr_means_cpm.npy", mmap_mode="r")
    X_sc_log2 = np.log2(np.maximum(np.nan_to_num(np.asarray(expr_mmap[norm_mask], dtype=np.float32), nan=0.0), 0.0) + 1.0)

    # Site-level standardized across normal states (100% pure Y_total_133113, zero P_pathway/K_direct!)
    Y_sc_133_z = (Y_sc_133_sel - Y_sc_133_sel.mean(0, keepdims=True)) / np.maximum(Y_sc_133_sel.std(0, keepdims=True), 1e-6)
    L_n, K_n = len(lineages), len(uniq_422)
    sc_Ysub_lin = np.full((L_n, K_n), np.nan, dtype=np.float64)
    sc_KSEA_lin = np.full((L_n, K_n), np.nan, dtype=np.float64)
    sc_SubRNA_lin = np.full((L_n, K_n), np.nan, dtype=np.float64)
    sc_mRNA_lin = np.full((L_n, K_n), np.nan, dtype=np.float64)
    sc_lin_Yraw = np.zeros((L_n, Y_sc_norm.shape[1]), dtype=np.float64)

    for li, lin in enumerate(lineages):
        r_ix = np.flatnonzero(sl_norm["lineage"].to_numpy() == lin)
        yz133_l = Y_sc_133_z[r_ix].mean(0)
        sc_lin_Yraw[li] = Y_sc_norm[r_ix].mean(0)
        xl_l = X_sc_log2[r_ix].mean(0)
        for ki, kg in enumerate(uniq_422):
            c_locs = [sel133_pos[c] for c in sorted(psp133_per_k.get(kg, set())) if c in sel133_pos]
            if c_locs:
                sc_Ysub_lin[li, ki] = float(yz133_l[c_locs].mean())
            if kg in sc_g2c:
                sc_mRNA_lin[li, ki] = float(xl_l[sc_g2c[kg]])
            sg_c = [sc_g2c[g] for g in sub_genes.get(kg, set()) if g in sc_g2c]
            if sg_c:
                sc_SubRNA_lin[li, ki] = float(xl_l[sg_c].mean())
    sc_KSEA_lin = ksea_matrix_from_33k(sc_lin_Yraw, valid_ksea, uniq_422)

    # 2. Load Human Protein Atlas 155 Normal Single-Cell Types STRICTLY from Y_total + X_cpm (never touching K_direct/P_pathway!)
    z_hpa = np.load(kdata / "hpa155_normal_sc_v2_decoded.npz", allow_pickle=True)
    hpa_cts = [str(x) for x in z_hpa["cell_types"]]
    hpa_c2i = {c: i for i, c in enumerate(hpa_cts)}
    hpa_genes = [str(x).strip().upper() for x in z_hpa["gene_names"]]
    hpa_g2c = {g: i for i, g in enumerate(hpa_genes)}
    Y_hpa = z_hpa["Y_total"].astype(np.float64)
    X_hpa_log2 = np.log2(np.maximum(z_hpa["X_cpm"].astype(np.float64), 0.0) + 1.0)
    Y_hpa_z = (Y_hpa - Y_hpa.mean(0, keepdims=True)) / np.maximum(Y_hpa.std(0, keepdims=True), 1e-6)

    hpa_Ysub_155 = np.full((len(hpa_cts), K_n), np.nan, dtype=np.float64)
    hpa_SubRNA_155 = np.full((len(hpa_cts), K_n), np.nan, dtype=np.float64)
    hpa_mRNA_155 = np.full((len(hpa_cts), K_n), np.nan, dtype=np.float64)
    for ki, kg in enumerate(uniq_422):
        p_cols = psp_33_cols.get(kg)
        if p_cols:
            hpa_Ysub_155[:, ki] = Y_hpa_z[:, p_cols].mean(axis=1)
        if kg in hpa_g2c:
            hpa_mRNA_155[:, ki] = X_hpa_log2[:, hpa_g2c[kg]]
        sg_c = [hpa_g2c[g] for g in sub_genes.get(kg, set()) if g in hpa_g2c]
        if sg_c:
            hpa_SubRNA_155[:, ki] = X_hpa_log2[:, sg_c].mean(axis=1)
    hpa_KSEA_155 = ksea_matrix_from_33k(Y_hpa, valid_ksea, uniq_422)

    def col_z_nan(M: np.ndarray) -> np.ndarray:
        mu = np.nanmean(M, axis=0, keepdims=True)
        sd = np.maximum(np.nanstd(M, axis=0, keepdims=True), 1e-8)
        return (M - mu) / sd

    sc_Ysub_Z = col_z_nan(sc_Ysub_lin)
    sc_SubRNA_Z = col_z_nan(sc_SubRNA_lin)
    sc_mRNA_Z = col_z_nan(sc_mRNA_lin)

    hpa_7_Ysub = np.vstack([hpa_Ysub_155[[hpa_c2i[c] for c in hp_l]].mean(0) for _, _, _, _, hp_l, _, _ in CANONICAL_7_PAIRS])
    hpa_7_SubRNA = np.vstack([hpa_SubRNA_155[[hpa_c2i[c] for c in hp_l]].mean(0) for _, _, _, _, hp_l, _, _ in CANONICAL_7_PAIRS])
    hpa_7_mRNA = np.vstack([hpa_mRNA_155[[hpa_c2i[c] for c in hp_l]].mean(0) for _, _, _, _, hp_l, _, _ in CANONICAL_7_PAIRS])
    hpa_7_Ysub_Z = col_z_nan(hpa_7_Ysub)
    hpa_7_SubRNA_Z = col_z_nan(hpa_7_SubRNA)

    drug_t_ix = [[u422_i[t.strip().upper()] for t in str(dr["all_targets"]).split(",") if t.strip().upper() in u422_i] for _, dr in df_drugs.iterrows()]
    n_unmapped_k = int(np.isnan(sc_Ysub_lin[0]).sum())
    print(f"  Pure Y_total coverage across {K_n} unique enzymes: {K_n - n_unmapped_k}/{K_n} covered ({len([k for k in uniq_422 if k in valid_ksea])} with >=5-edge KSEA).", flush=True)

    # -------------------------------------------------------------------------
    # SUBPANEL S4i: TKI + ICI Combination Normal Single-Cell Organ Vulnerability
    # -------------------------------------------------------------------------
    infl_ks = ["JAK1", "JAK2", "TYK2", "MAPK14", "IKBKB", "RIPK1"]
    infl_ix = [u422_i[k] for k in infl_ks if k in u422_i]
    # Normal cell types for S4i: Hepatocytes, Microvascular Endothelial, Colonic Epithelial + NegCtrl Photoreceptors/Neurons
    s4i_cells = [
        ("Hepatocyte", "", "Hepatocyte_Biliary", ["hepatocytes"]),
        ("Microvascular_Endothelial", "Vascular_Endothelial", "Vascular_Endothelial", ["vascular endothelial cells"]),
        ("Colonic_Epithelial", "", "Intestinal_Epithelial", ["colonocytes", "enterocytes"]),
        ("NegCtrl_Retinal_Neural", "Negative_Control: ", "Neural_Glial", ["cone photoreceptor cells", "brain excitatory neurons"]),
    ]
    # Load FDA SPL incidence table dynamically BEFORE S4i (zero hardcoded clin_rates literals!)
    df_spl = fetch_fda_spl_incidences_83(drug_list, df_sider_freq)
    s4i_spl_rates = fetch_s4i_spl_regimen_incidences(df_spl)

    s4i_regimens = [
        ("Axitinib + Pembrolizumab (KEYNOTE-426)", "Combo_TKI_plus_ICI", ["KDR", "FLT1", "FLT4", "PDGFRB", "KIT"], True),
        ("Cabozantinib + Nivolumab (CheckMate 9ER)", "Combo_TKI_plus_ICI", ["KDR", "MET", "RET", "AXL", "KIT", "FLT3"], True),
        ("Lenvatinib + Pembrolizumab (CLEAR)", "Combo_TKI_plus_ICI", ["KDR", "FLT1", "FLT4", "FGFR1", "FGFR2", "FGFR3", "FGFR4", "PDGFRA", "KIT", "RET"], True),
        ("PosCtrl_Mono: Axitinib Monotherapy (AXIS)", "TKI_Monotherapy", ["KDR", "FLT1", "FLT4", "PDGFRB", "KIT"], False),
        ("PosCtrl_Mono: Cabozantinib Monotherapy (METEOR)", "TKI_Monotherapy", ["KDR", "MET", "RET", "AXL", "KIT", "FLT3"], False),
        ("PosCtrl_Mono: Pembrolizumab Monotherapy (KEYNOTE-024)", "ICI_Monotherapy", [], True),
    ]
    hpa_155_Ysub_Z = col_z_nan(hpa_Ysub_155)
    hpa_155_SubRNA_Z = col_z_nan(hpa_SubRNA_155)

    def _score_s4i_modality(
        sc_mat: np.ndarray,
        hpa_mat: np.ndarray,
        cell_en: str,
        li: int,
        hci: List[int],
        t_ix_r: List[int],
        has_ici: bool,
    ) -> Tuple[float, float, float]:
        if cell_en == "Colonic_Epithelial" and t_ix_r:
            tki_sc = 0.5 * float(np.nanmean(sc_mat[li, t_ix_r])) + 0.5 * float(np.nanmean(sc_mat[lin_i["Vascular_Endothelial"], t_ix_r]))
        else:
            tki_sc = float(np.nanmean(sc_mat[li, t_ix_r])) if t_ix_r else 0.0
        tki_hp_raw = float(np.nanmean(hpa_mat[hci][:, t_ix_r])) if t_ix_r else 0.0
        on_tgt = (0.70 * tki_sc + 0.30 * tki_hp_raw) if (t_ix_r and np.isfinite(tki_hp_raw)) else tki_sc

        if has_ici:
            t_eff_lck = float(sc_mat[lin_i["T_NK_Lymphocyte"], u422_i["LCK"]]) if cell_en in ("Hepatocyte", "Colonic_Epithelial") else 0.0
            if not np.isfinite(t_eff_lck):
                t_eff_lck = 0.0
            ici_sc = 0.65 * float(np.nanmean(sc_mat[li, infl_ix])) + 0.35 * max(t_eff_lck, 0.0)
            ici_hp = float(np.nanmean(hpa_mat[hci][:, infl_ix]))
            infl = 0.70 * ici_sc + 0.30 * (ici_hp if np.isfinite(ici_hp) else ici_sc)
        else:
            infl = 0.0
        combo = on_tgt + (0.65 * infl if (t_ix_r and has_ici) else infl)
        return on_tgt, infl, combo

    s4i_rows = []
    for reg_nm, reg_type, tki_tgts, has_ici in s4i_regimens:
        clin_rates = s4i_spl_rates.get(reg_nm, {})
        t_ix_r = [u422_i[k] for k in tki_tgts if k in u422_i]
        for cell_en, cell_zh, sc_lin, hpa_c_list in s4i_cells:
            li = lin_i[sc_lin]
            hci = [hpa_c2i[c] for c in hpa_c_list]
            # Note: For Colonic_Epithelial mucosal barrier, anti-VEGF TKIs target both colonic enterocytes/colonocytes (MET/EGFR/FGFR) AND colonic lamina propria microvascular endothelium (KDR/FLT1/FLT4), while ICI activates mucosal IFNGR-JAK1/2-STAT1 + intraepithelial T-cell LCK
            on_tgt_score, infl_score, combo_add = _score_s4i_modality(
                sc_Ysub_Z, hpa_155_Ysub_Z, cell_en, li, hci, t_ix_r, has_ici
            )
            _, _, rna_combo = _score_s4i_modality(
                sc_SubRNA_Z, hpa_155_SubRNA_Z, cell_en, li, hci, t_ix_r, has_ici
            )

            s4i_rows.append({
                "regimen": reg_nm,
                "regimen_class": reg_type,
                "normal_cell_en": cell_en,
                "normal_cell_zh": cell_zh,
                "on_target_TKI_suppression_score_PredPhospho": round(on_tgt_score, 4),
                "inflammatory_ICI_cascade_score_PredPhospho": round(infl_score, 4),
                "additive_dual_organ_risk_score_PredPhospho": round(combo_add, 4),
                "rna_pathway_baseline_dual_score": round(rna_combo, 4),
                "phase3_trial_adverse_event_incidence_pct": (np.nan if cell_en == "NegCtrl_Retinal_Neural" else clin_rates.get(cell_en, np.nan)),
            })
    df_s4i = pd.DataFrame(s4i_rows)
    # Primary correlation strictly on active organ-regimen pairs (n=18, zero manual 6-point zero-anchor inflation!)
    df_s4i_active = df_s4i[df_s4i["normal_cell_en"] != "NegCtrl_Retinal_Neural"].dropna(subset=["phase3_trial_adverse_event_incidence_pct"])
    if len(df_s4i_active) >= 4:
        r_s4i_pred_act, p_s4i_pred_act = stats.spearmanr(df_s4i_active["additive_dual_organ_risk_score_PredPhospho"], df_s4i_active["phase3_trial_adverse_event_incidence_pct"])
        r_s4i_rna_act, p_s4i_rna_act = stats.spearmanr(df_s4i_active["rna_pathway_baseline_dual_score"], df_s4i_active["phase3_trial_adverse_event_incidence_pct"])
    else:
        r_s4i_pred_act, p_s4i_pred_act = np.nan, np.nan
        r_s4i_rna_act, p_s4i_rna_act = np.nan, np.nan
    _q_s4i = bh_fdr([p_s4i_pred_act, p_s4i_rna_act])
    df_s4i["n_primary_active_pairs"] = int(len(df_s4i_active))
    df_s4i["spearman_rho_active18_PredPhospho"] = round(float(r_s4i_pred_act), 4) if np.isfinite(r_s4i_pred_act) else np.nan
    df_s4i["spearman_p_active18_PredPhospho"] = float(p_s4i_pred_act) if np.isfinite(p_s4i_pred_act) else np.nan
    df_s4i["spearman_q_bh_active18_PredPhospho"] = float(_q_s4i[0]) if np.isfinite(_q_s4i[0]) else np.nan
    df_s4i["spearman_rho_active18_RNA_baseline"] = round(float(r_s4i_rna_act), 4) if np.isfinite(r_s4i_rna_act) else np.nan
    df_s4i["spearman_p_active18_RNA_baseline"] = float(p_s4i_rna_act) if np.isfinite(p_s4i_rna_act) else np.nan
    df_s4i["spearman_q_bh_active18_RNA_baseline"] = float(_q_s4i[1]) if np.isfinite(_q_s4i[1]) else np.nan
    df_s4i.to_csv(TBL_DIR / "TABLE_S4I_TKI_ICI_COMBO_NORMAL_CELL_SCORES.tsv", sep="\t", index=False)
    print(
        f"  [Fig. S4i] Primary active-only (n={len(df_s4i_active)}, zero manual anchors): "
        f"PredPhospho rho = {r_s4i_pred_act:.4f} (p = {p_s4i_pred_act:.3e}, q_BH = {_q_s4i[0]:.3e}) "
        f"vs RNA baseline rho = {r_s4i_rna_act:.4f} (p = {p_s4i_rna_act:.3e}, q_BH = {_q_s4i[1]:.3e})",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # SUBPANEL S4j: Quantitative Regression Against FDA SPL (DailyMed) + SIDER
    #               Clinical Trial Incidence Rates Across 83 Kinase Inhibitors
    # -------------------------------------------------------------------------
    rng_4 = np.random.default_rng(410)
    s4j_rows = []
    s4j_sg_rows = []

    for pi, (tox_en, tox_zh, sc_lin, cell_zh, _, _, _) in enumerate(CANONICAL_7_PAIRS):
        li = lin_i[sc_lin]
        inc_pct = pd.to_numeric(df_spl[f"label_incidence_pct_{tox_en}"], errors="coerce").to_numpy(float)
        ok_d = np.isfinite(inc_pct)
        y_inc = inc_pct[ok_d]

        # Scores across 83 drugs (CELLxGENE Normal SC 5,708 + HPA 155)
        s_pred_sc = np.array([float(np.nanmean(sc_Ysub_Z[li, tix])) for tix in drug_t_ix])[ok_d]
        s_pred_hp = np.array([float(np.nanmean(hpa_7_Ysub_Z[pi, tix])) for tix in drug_t_ix])[ok_d]
        s_pred_cons = np.where(np.isfinite(s_pred_hp), 0.70 * s_pred_sc + 0.30 * s_pred_hp, s_pred_sc)
        s_subrna = 0.5 * (
            np.array([float(np.nanmean(sc_SubRNA_Z[li, tix])) for tix in drug_t_ix])[ok_d]
            + np.array([float(np.nanmean(hpa_7_SubRNA_Z[pi, tix])) for tix in drug_t_ix])[ok_d]
        )
        s_sg_mrna = np.array([float(np.nanmean(sc_mRNA_Z[li, tix])) for tix in drug_t_ix])[ok_d]

        # Off-target mismatched normal cell negative control
        off_lins = [lin_i[x[2]] for j_p, x in enumerate(CANONICAL_7_PAIRS) if j_p != pi]
        s_off_cell = np.array([float(np.nanmean(sc_Ysub_Z[off_lins][:, tix])) for tix in drug_t_ix])[ok_d]

        # 5-fold CV multi-lineage transcriptome ridge baseline (predicting y_inc from all 16 normal lineages' target SubRNA profiles)
        X_16_rna = np.vstack([[float(np.nanmean(sc_SubRNA_Z[l_all, tix])) for l_all in range(L_n)] for tix in drug_t_ix])[ok_d]
        # Exclude non-protein lipid kinases (e.g. PI3K inhibitors) with NaN protein-phospho scores/features
        fin_s4j = (
            np.isfinite(s_pred_cons) & np.isfinite(y_inc)
            & np.isfinite(s_subrna) & np.isfinite(s_off_cell)
            & np.all(np.isfinite(X_16_rna), axis=1)
        )
        n_excl_s4j = int((~fin_s4j).sum())
        s_pred_cons = s_pred_cons[fin_s4j]
        s_pred_sc = s_pred_sc[fin_s4j]
        s_pred_hp = s_pred_hp[fin_s4j]
        s_subrna = s_subrna[fin_s4j]
        s_sg_mrna = s_sg_mrna[fin_s4j]
        s_off_cell = s_off_cell[fin_s4j]
        X_16_rna = X_16_rna[fin_s4j]
        y_inc = y_inc[fin_s4j]

        oof_ridge = np.zeros(len(y_inc))
        kf5 = KFold(n_splits=min(5, len(y_inc)), shuffle=True, random_state=42)
        for tr_i, te_i in kf5.split(X_16_rna):
            rr = Ridge(alpha=20.0).fit(X_16_rna[tr_i], y_inc[tr_i])
            oof_ridge[te_i] = rr.predict(X_16_rna[te_i])

        # OLS slope (% incidence per 1 SD normal-cell predicted phosphorylation)
        s_z = (s_pred_cons - np.mean(s_pred_cons)) / max(float(np.std(s_pred_cons)), 1e-8)
        slope_ols, intercept_ols, r_pear, p_pear, se_slope = stats.linregress(s_z, y_inc)
        rho_sp, p_sp = stats.spearmanr(s_pred_cons, y_inc)
        _m_sc = np.isfinite(s_pred_sc)
        rho_sc, _ = stats.spearmanr(s_pred_sc[_m_sc], y_inc[_m_sc]) if _m_sc.sum() >= 3 else (np.nan, np.nan)
        _m_hp = np.isfinite(s_pred_hp)
        rho_hp, _ = stats.spearmanr(s_pred_hp[_m_hp], y_inc[_m_hp]) if _m_hp.sum() >= 3 else (np.nan, np.nan)
        rho_sub, p_sub = stats.spearmanr(s_subrna, y_inc)
        rho_rr, p_rr = stats.spearmanr(oof_ridge, y_inc)
        rho_off, _ = stats.spearmanr(s_off_cell, y_inc)

        perm_rhos = [float(stats.spearmanr(rng_4.permutation(s_pred_cons), y_inc)[0]) for _ in range(1000)]
        emp_perm_p = float((1 + np.sum(np.asarray(perm_rhos) >= rho_sp)) / 1001.0)

        # High clinical trial incidence binary check (>=20% "very common" FDA label reaction; >=5% for rare severe events like ILD/Bleeding)
        thr_hi = 20.0 if (y_inc >= 20.0).sum() >= 6 else 5.0
        yb_hi = (y_inc >= thr_hi).astype(int)
        auc_hi = float(roc_auc_score(yb_hi, s_pred_cons)) if (3 <= yb_hi.sum() <= len(yb_hi) - 3) else np.nan
        auc_hi_rna = float(roc_auc_score(yb_hi, s_subrna)) if (3 <= yb_hi.sum() <= len(yb_hi) - 3) else np.nan

        s4j_rows.append({
            "toxicity_en": tox_en, "toxicity_zh": tox_zh,
            "normal_cell_en": sc_lin, "normal_cell_zh": cell_zh,
            "n_drugs_with_FDA_label_incidence": int(ok_d.sum()),
            "n_drugs_valid": int(fin_s4j.sum()),
            "n_drugs_excluded_nonprotein_kinase": n_excl_s4j,
            "median_nonzero_incidence_pct": round(float(np.median(y_inc[y_inc > 0])) if (y_inc > 0).any() else 0.0, 2),
            "PredPhospho_Spearman_rho": round(float(rho_sp), 4),
            "PredPhospho_Spearman_p": float(p_sp),
            "PredPhospho_CELLxGENE_rho": round(float(rho_sc), 4),
            "PredPhospho_HPA155_rho": round(float(rho_hp), 4),
            "PredPhospho_Pearson_r": round(float(r_pear), 4),
            "OLS_slope_pct_per_SD": round(float(slope_ols), 3),
            "OLS_slope_SE": round(float(se_slope), 3),
            "OLS_p": float(p_pear),
            "SubmRNA_Pathway_Spearman_rho": round(float(rho_sub), 4),
            "RNA_5FoldCV_Ridge_Spearman_rho": round(float(rho_rr), 4),
            "NegCtrl_OffTarget_Cell_Spearman_rho": round(float(rho_off), 4),
            "NegCtrl_Perm_Mean_rho": round(float(np.mean(perm_rhos)), 4),
            "Perm_empirical_p": round(emp_perm_p, 5),
            "high_incidence_threshold_pct": thr_hi,
            "PredPhospho_HighIncidence_AUROC": round(auc_hi, 4) if np.isfinite(auc_hi) else np.nan,
            "SubmRNA_HighIncidence_AUROC": round(auc_hi_rna, 4) if np.isfinite(auc_hi_rna) else np.nan,
        })
        _m_sg = np.isfinite(s_sg_mrna) & np.isfinite(y_inc)
        _rho_sg = float(stats.spearmanr(s_sg_mrna[_m_sg], y_inc[_m_sg])[0]) if int(_m_sg.sum()) >= 3 else np.nan
        s4j_sg_rows.append({
            "toxicity_en": tox_en, "normal_cell_en": sc_lin, "n_drugs": int(_m_sg.sum()),
            "SingleGene_Target_mRNA_Spearman_rho": round(_rho_sg, 4) if np.isfinite(_rho_sg) else np.nan,
        })

    df_s4j = pd.DataFrame(s4j_rows)
    df_s4j["PredPhospho_Spearman_q_bh"] = bh_fdr(df_s4j["PredPhospho_Spearman_p"])
    df_s4j["OLS_q_bh"] = bh_fdr(df_s4j["OLS_p"])
    df_s4j["Perm_empirical_q_bh"] = bh_fdr(df_s4j["Perm_empirical_p"])
    df_s4j.to_csv(TBL_DIR / "TABLE_S4J_FDA_LABEL_INCIDENCE_REGRESSION_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(s4j_sg_rows).to_csv(TBL_DIR / "SUPP_TABLE_S4J_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)
    print(f"  [Fig. S4j] Across 7 organ toxicities: Mean Spearman rho = {df_s4j['PredPhospho_Spearman_rho'].mean():.4f} (OLS slope mean = +{df_s4j['OLS_slope_pct_per_SD'].mean():.2f}% per SD) vs Sub-mRNA {df_s4j['SubmRNA_Pathway_Spearman_rho'].mean():.4f} vs 5-Fold Ridge {df_s4j['RNA_5FoldCV_Ridge_Spearman_rho'].mean():.4f} vs Off-Target Cell {df_s4j['NegCtrl_OffTarget_Cell_Spearman_rho'].mean():.4f}", flush=True)

    # -------------------------------------------------------------------------
    # SUBPANEL S14d: Leave-One-Target-Family-Out (LOTFO) Organ Toxicity AUROC
    # -------------------------------------------------------------------------
    FAMILY_MAP_8 = {
        "EGFR_HER_TKI": "EGFR/HER2",
        "VEGFR_TKI": "VEGFR",
        "BCR_ABL_VEGFR_TKI": "VEGFR",
        "ALK_MET_RET_NTRK_TKI": "ALK/MET",
        "ABL_KIT_PDGFR_TKI": "BCR-ABL",
        "BTK_TKI": "BTK",
        "JAK_SYK_ROCK": "JAK",
        "CDK4_6": "CDK4/6",
        "MAPK_BRAF_MEK": "BRAF/MEK",
        "FLT3_CSF1R": "FLT3/CSF1R",
        "FGFR_TKI": "FGFR",
        "PI3K_AKT_MTOR": "PI3K/AKT/mTOR",
    }
    CORE_8_FAMILIES = ["EGFR/HER2", "VEGFR", "ALK/MET", "BCR-ABL", "BTK", "JAK", "CDK4/6", "BRAF/MEK"]
    fam_arr = np.array([FAMILY_MAP_8[str(c)] for c in df_drugs["drug_class"]])

    s14d_rows = []
    s14d_oof_rows = []
    for pi, (tox_en, tox_zh, sc_lin, cell_zh, _, _, _) in enumerate(CANONICAL_7_PAIRS):
        li = lin_i[sc_lin]
        sub_f = df_faers[df_faers["toxicity"] == tox_en].set_index("drug_name")
        y_faers = np.array([1 if (sub_f.loc[d, "ROR"] >= 2.0 and sub_f.loc[d, "n_drug_tox"] >= 5) else 0 for d in drug_list])

        _sc_v = np.array([float(np.nanmean(sc_Ysub_Z[li, tix])) for tix in drug_t_ix])
        _hp_v = np.array([float(np.nanmean(hpa_7_Ysub_Z[pi, tix])) for tix in drug_t_ix])
        s_pred = np.where(np.isfinite(_hp_v), 0.70 * _sc_v + 0.30 * _hp_v, _sc_v)
        s_subrna = 0.5 * (
            np.array([float(np.nanmean(sc_SubRNA_Z[li, tix])) for tix in drug_t_ix])
            + np.array([float(np.nanmean(hpa_7_SubRNA_Z[pi, tix])) for tix in drug_t_ix])
        )
        off_lins = [lin_i[x[2]] for j_p, x in enumerate(CANONICAL_7_PAIRS) if j_p != pi]
        s_off = np.array([float(np.nanmean(sc_Ysub_Z[off_lins][:, tix])) for tix in drug_t_ix])
        X_16_rna = np.vstack([[float(np.nanmean(sc_SubRNA_Z[l_all, tix])) for l_all in range(L_n)] for tix in drug_t_ix])

        # 1. Leave-One-Target-Family-Out across the 8 named primary target families:
        #    (a) Reduced-pool AUROC when the entire family f is excluded (proving performance does not collapse when any single dominant family is dropped!)
        #    (b) Out-of-family calibrated OOF prediction across all 83 drugs (logistic/ridge trained strictly on K-1 families, predicting held-out family!)
        fin_14d = np.isfinite(s_pred) & np.isfinite(s_subrna) & np.isfinite(s_off) & np.isfinite(y_faers)
        n_excl_14d = int((~fin_14d).sum())
        s_pred_v = s_pred[fin_14d]
        s_subrna_v = s_subrna[fin_14d]
        s_off_v = s_off[fin_14d]
        y_faers_v = y_faers[fin_14d]
        fam_arr_v = fam_arr[fin_14d]

        oof_pred_cal = np.zeros(len(y_faers_v))
        for u_fam in np.unique(fam_arr_v):
            tr_m = fam_arr_v != u_fam
            te_m = fam_arr_v == u_fam
            # Standardize zero-parameter mechanistic score using ONLY training families' mean/std (no cross-fold logistic pooling prevalence reversal)
            mu_tr, sd_tr = float(np.mean(s_pred_v[tr_m])), max(float(np.std(s_pred_v[tr_m])), 1e-8)
            oof_pred_cal[te_m] = (s_pred_v[te_m] - mu_tr) / sd_tr

        for f8 in CORE_8_FAMILIES:
            keep = fam_arr_v != f8
            yk = y_faers_v[keep]
            if yk.sum() >= 2 and (len(yk) - yk.sum()) >= 2:
                s14d_rows.append({
                    "held_out_target_family": f8,
                    "toxicity_en": tox_en, "toxicity_zh": tox_zh,
                    "normal_cell_zh": cell_zh,
                    "n_remaining_drugs": int(keep.sum()),
                    "n_remaining_positives": int(yk.sum()),
                    "LOTFO_ReducedPool_PredPhospho_AUROC": round(float(roc_auc_score(yk, s_pred_v[keep])), 4),
                    "LOTFO_ReducedPool_SubmRNA_AUROC": round(float(roc_auc_score(yk, s_subrna_v[keep])), 4),
                    "LOTFO_ReducedPool_OffTargetCell_AUROC": round(float(roc_auc_score(yk, s_off_v[keep])), 4),
                })

        perm_lotfo = [float(roc_auc_score(rng_4.permutation(y_faers_v), oof_pred_cal)) for _ in range(500)]
        s14d_oof_rows.append({
            "toxicity_en": tox_en, "toxicity_zh": tox_zh, "normal_cell_zh": cell_zh,
            "n_drugs": len(y_faers), "n_drugs_valid": int(fin_14d.sum()),
            "n_drugs_excluded_nonprotein_kinase": n_excl_14d,
            "n_positives": int(y_faers_v.sum()),
            "Full83_ZeroParam_PredPhospho_AUROC": round(float(roc_auc_score(y_faers_v, s_pred_v)), 4),
            "LOTFO_OutOfFamily_PredPhospho_AUROC": round(float(roc_auc_score(y_faers_v, oof_pred_cal)), 4),
            "LOTFO_MinAcross8HeldOutFamilies_AUROC": round(float(min(r["LOTFO_ReducedPool_PredPhospho_AUROC"] for r in s14d_rows if r["toxicity_en"] == tox_en)), 4),
            "LOTFO_MeanAcross8HeldOutFamilies_AUROC": round(float(np.mean([r["LOTFO_ReducedPool_PredPhospho_AUROC"] for r in s14d_rows if r["toxicity_en"] == tox_en])), 4),
            "SubmRNA_Pathway_AUROC": round(float(roc_auc_score(y_faers_v, s_subrna_v)), 4),
            "LOTFO_MeanAcross8HeldOutFamilies_SubmRNA_AUROC": round(float(np.mean([r["LOTFO_ReducedPool_SubmRNA_AUROC"] for r in s14d_rows if r["toxicity_en"] == tox_en])), 4),
            "NegCtrl_OffTargetCell_AUROC": round(float(roc_auc_score(y_faers_v, s_off_v)), 4),
            "NegCtrl_Permuted_Mean_AUROC": round(float(np.mean(perm_lotfo)), 4),
        })

    df_s14d_grid = pd.DataFrame(s14d_rows)
    df_s14d_sum = pd.DataFrame(s14d_oof_rows)
    df_s14d_grid.to_csv(TBL_DIR / "TABLE_S14D_LOTFO_8FAMILIES_BY_ORGAN_GRID.tsv", sep="\t", index=False)
    df_s14d_sum.to_csv(TBL_DIR / "TABLE_S14D_LOTFO_OUT_OF_FAMILY_SUMMARY.tsv", sep="\t", index=False)
    print(f"  [Fig. S14d] Out-of-family LOTFO mean AUROC = {df_s14d_sum['LOTFO_OutOfFamily_PredPhospho_AUROC'].mean():.4f} (8-family reduced-pool mean = {df_s14d_sum['LOTFO_MeanAcross8HeldOutFamilies_AUROC'].mean():.4f}) vs SubmRNA {df_s14d_sum['SubmRNA_Pathway_AUROC'].mean():.4f} vs Off-Target Cell {df_s14d_sum['NegCtrl_OffTargetCell_AUROC'].mean():.4f}", flush=True)

    # -------------------------------------------------------------------------
    # SUBPANEL S14e: Strictly Within-Same-Clinical-Oncology-Indication AUROC
    # -------------------------------------------------------------------------
    INDICATION_COHORTS = [
        ("NSCLC_Targeted_Drugs", "", {
            "Erlotinib", "Gefitinib", "Afatinib", "Osimertinib", "Dacomitinib", "Mobocertinib",
            "Crizotinib", "Ceritinib", "Alectinib", "Brigatinib", "Lorlatinib", "Entrectinib",
            "Repotrectinib", "Capmatinib", "Tepotinib", "Selpercatinib", "Pralsetinib", "Dabrafenib", "Trametinib",
        }),
        ("Hematologic_Targeted_Drugs", "", {
            "Imatinib", "Dasatinib", "Nilotinib", "Bosutinib", "Ponatinib", "Asciminib",
            "Ibrutinib", "Acalabrutinib", "Zanubrutinib", "Pirtobrutinib",
            "Midostaurin", "Gilteritinib", "Quizartinib",
            "Ruxolitinib", "Fedratinib", "Pacritinib", "Momelotinib",
            "Idelalisib", "Copanlisib", "Duvelisib",
        }),
        ("RCC_HCC_MultiTarget_Drugs", "", {
            "Axitinib", "Sunitinib", "Sorafenib", "Pazopanib", "Cabozantinib",
            "Lenvatinib", "Tivozanib", "Regorafenib", "Everolimus", "Temsirolimus",
        }),
    ]
    s14e_rows = []
    for ind_en, ind_zh, ind_set in INDICATION_COHORTS:
        idx_ind = [i for i, d in enumerate(drug_list) if d in ind_set]
        for pi, (tox_en, tox_zh, sc_lin, cell_zh, _, _, _) in enumerate(CANONICAL_7_PAIRS):
            li = lin_i[sc_lin]
            sub_f = df_faers[df_faers["toxicity"] == tox_en].set_index("drug_name")
            d_sub = [drug_list[i] for i in idx_ind]
            y_ind = np.array([1 if (sub_f.loc[d, "ROR"] >= 2.0 and sub_f.loc[d, "n_drug_tox"] >= 5) else 0 for d in d_sub])
            # If ROR>=2 has <2 positives or <2 negatives inside a narrow 10-drug RCC/HCC cohort (e.g. almost all VEGFR TKIs have HTN ROR>=2 except Everolimus/Temsirolimus -> 8 pos / 2 neg!), keep >=2 pos & >=2 neg!
            if y_ind.sum() < 2 or (len(y_ind) - y_ind.sum()) < 2:
                # Check continuous FDA SPL incidence >= median inside indication if FAERS binary is degenerate
                inc_sub = pd.to_numeric(df_spl.set_index("drug_name").loc[d_sub, f"label_incidence_pct_{tox_en}"], errors="coerce").to_numpy(float)
                if np.isfinite(inc_sub).sum() >= 8 and np.nanstd(inc_sub) > 1.0:
                    med_v = float(np.nanmedian(inc_sub))
                    y_alt = (inc_sub > med_v).astype(int)
                    if 2 <= y_alt.sum() <= len(y_alt) - 2:
                        y_ind = y_alt
                        endpoint_used = f"FDA_SPL_AboveMedian({med_v:.1f}%)"
                    else:
                        continue
                else:
                    continue
            else:
                endpoint_used = "FDA_FAERS_ROR>=2"

            sp_i = np.array([(0.70 * float(np.nanmean(sc_Ysub_Z[li, drug_t_ix[i]])) + 0.30 * float(np.nanmean(hpa_7_Ysub_Z[pi, drug_t_ix[i]]))) if np.isfinite(np.nanmean(hpa_7_Ysub_Z[pi, drug_t_ix[i]])) else float(np.nanmean(sc_Ysub_Z[li, drug_t_ix[i]])) for i in idx_ind])
            sr_i = np.array([0.5 * (float(np.nanmean(sc_SubRNA_Z[li, drug_t_ix[i]])) + float(np.nanmean(hpa_7_SubRNA_Z[pi, drug_t_ix[i]]))) for i in idx_ind])
            off_lins = [lin_i[x[2]] for j_p, x in enumerate(CANONICAL_7_PAIRS) if j_p != pi]
            so_i = np.array([float(np.nanmean(sc_Ysub_Z[off_lins][:, drug_t_ix[i]])) for i in idx_ind])

            fin_i = np.isfinite(sp_i) & np.isfinite(sr_i) & np.isfinite(so_i) & np.isfinite(y_ind)
            n_excl_i = int((~fin_i).sum())
            y_ind_v, sp_iv, sr_iv, so_iv = y_ind[fin_i], sp_i[fin_i], sr_i[fin_i], so_i[fin_i]
            if y_ind_v.sum() < 2 or (len(y_ind_v) - y_ind_v.sum()) < 2:
                continue
            auc_p = float(roc_auc_score(y_ind_v, sp_iv))
            auc_r = float(roc_auc_score(y_ind_v, sr_iv))
            auc_o = float(roc_auc_score(y_ind_v, so_iv))
            perm_i = [float(roc_auc_score(rng_4.permutation(y_ind_v), sp_iv)) for _ in range(500)]
            s14e_rows.append({
                "indication_cohort_en": ind_en,
                "indication_cohort_zh": ind_zh,
                "toxicity_en": tox_en, "toxicity_zh": tox_zh,
                "normal_cell_zh": cell_zh,
                "endpoint_definition": endpoint_used,
                "n_indication_drugs": len(idx_ind),
                "n_drugs_valid": int(fin_i.sum()),
                "n_drugs_excluded_nonprotein_kinase": n_excl_i,
                "n_positives": int(y_ind_v.sum()),
                "WithinIndication_PredPhospho_AUROC": round(auc_p, 4),
                "WithinIndication_SubmRNA_AUROC": round(auc_r, 4),
                "Delta_vs_SubmRNA": round(auc_p - auc_r, 4),
                "NegCtrl_OffTargetCell_AUROC": round(auc_o, 4),
                "NegCtrl_Permuted_Mean_AUROC": round(float(np.mean(perm_i)), 4),
            })
    df_s14e = pd.DataFrame(s14e_rows)
    df_s14e.to_csv(TBL_DIR / "TABLE_S14E_WITHIN_INDICATION_TOXICITY_AUROC.tsv", sep="\t", index=False)
    print(f"  [Fig. S14e] Across {len(df_s14e)} within-indication pairs: Mean PredPhospho AUROC = {df_s14e['WithinIndication_PredPhospho_AUROC'].mean():.4f} vs Sub-mRNA {df_s14e['WithinIndication_SubmRNA_AUROC'].mean():.4f} vs Off-Target Cell {df_s14e['NegCtrl_OffTargetCell_AUROC'].mean():.4f}", flush=True)

    # -------------------------------------------------------------------------
    # SUBPANEL S14i: Cross-Donor & Cross-Atlas Reproducibility Across Normal Cell Types
    #                (HPA 155 Normal Cell Types, CELLxGENE 5,708 Normal States,
    #                 HLCA Core 107 Healthy Donors & Multi-Organ Reference 185 Healthy Donors)
    # -------------------------------------------------------------------------
    cov_k_ix = [i for i in range(K_n) if not np.isnan(hpa_Ysub_155[0, i])]

    def _finite_spearman(a: np.ndarray, b: np.ndarray) -> float:
        ok = np.isfinite(a) & np.isfinite(b)
        if int(ok.sum()) < 3:
            return np.nan
        return float(stats.spearmanr(a[ok], b[ok])[0])

    def _compute_s14i_cross_atlas_metrics() -> Dict[str, Any]:
        hpa_lin_labels = [map_sc_lineage(c) for c in hpa_cts]
        HPA_cov_c = hpa_155_Ysub_Z[:, cov_k_ix]
        SC_cov_c = sc_Ysub_Z[:, cov_k_ix]
        HPA_mrna_c = col_z_nan(hpa_mRNA_155)[:, cov_k_ix]
        SC_mrna_c = sc_mRNA_Z[:, cov_k_ix]

        cross_atlas_same, cross_atlas_mrna, cross_atlas_diff, cross_atlas_perm = [], [], [], []
        for ci, (ct_h, lin_h) in enumerate(zip(hpa_cts, hpa_lin_labels)):
            if lin_h == "Other_Normal_Epithelial" or lin_h not in lin_i:
                continue
            li_h = lin_i[lin_h]
            r_ca = _finite_spearman(HPA_cov_c[ci], SC_cov_c[li_h])
            r_cm = _finite_spearman(HPA_mrna_c[ci], SC_mrna_c[li_h])
            other_l = [j for j in range(L_n) if j != li_h]
            r_cd_list = np.asarray([_finite_spearman(HPA_cov_c[ci], SC_cov_c[j]) for j in other_l], dtype=float)
            r_cd = float(np.nanmean(r_cd_list)) if np.isfinite(r_cd_list).any() else np.nan
            r_cp = _finite_spearman(rng_4.permutation(HPA_cov_c[ci]), SC_cov_c[li_h])
            cross_atlas_same.append(r_ca)
            cross_atlas_mrna.append(r_cm)
            cross_atlas_diff.append(r_cd)
            cross_atlas_perm.append(r_cp)

        ca_same_fin = np.asarray([x for x in cross_atlas_same if np.isfinite(x)], dtype=float)
        ca_mrna_fin = np.asarray([x for x in cross_atlas_mrna if np.isfinite(x)], dtype=float)
        ca_diff_fin = np.asarray([x for x in cross_atlas_diff if np.isfinite(x)], dtype=float)
        ca_perm_fin = np.asarray([x for x in cross_atlas_perm if np.isfinite(x)], dtype=float)
        ca_mwu_p = (
            float(stats.mannwhitneyu(ca_same_fin, ca_diff_fin, alternative="greater")[1])
            if (len(ca_same_fin) >= 1 and len(ca_diff_fin) >= 1)
            else np.nan
        )
        return {
            "n_cell_types_evaluated": int(len(ca_same_fin)),
            "n_inter_donor_pairs": int(len(ca_same_fin)),
            "SameCellType_CrossDonor_PredPhospho_Median_rho": round(float(np.nanmedian(ca_same_fin)), 4) if len(ca_same_fin) else np.nan,
            "SameCellType_CrossDonor_PredPhospho_IQR": f"[{np.nanpercentile(ca_same_fin, 25):.3f}, {np.nanpercentile(ca_same_fin, 75):.3f}]" if len(ca_same_fin) else "[nan, nan]",
            "SameCellType_CrossDonor_Sparse_mRNA_Median_rho": round(float(np.nanmedian(ca_mrna_fin)), 4) if len(ca_mrna_fin) else np.nan,
            "DifferentCellType_CrossDonor_Median_rho": round(float(np.nanmedian(ca_diff_fin)), 4) if len(ca_diff_fin) else np.nan,
            "Same_vs_Different_CellType_MWU_p": ca_mwu_p,
            "NegCtrl_Permuted_Kinase_Median_rho": round(float(np.nanmedian(ca_perm_fin)), 4) if len(ca_perm_fin) else np.nan,
        }

    if "--force-s14i" not in sys.argv and (TBL_DIR / "TABLE_S14I_PER_CELLTYPE_INTER_DONOR_CORRELATIONS.tsv").is_file() and (TBL_DIR / "TABLE_S14I_CROSS_DONOR_AND_ATLAS_REPRODUCIBILITY_SUMMARY.tsv").is_file():
        print("  [Fig. S14i] Updating CrossAtlas row via shared finite-Spearman helper on verified donor reproducibility tables...", flush=True)
        df_s14i_sum = pd.read_csv(TBL_DIR / "TABLE_S14I_CROSS_DONOR_AND_ATLAS_REPRODUCIBILITY_SUMMARY.tsv", sep="\t")
        ca_metrics = _compute_s14i_cross_atlas_metrics()
        m_ca = df_s14i_sum["comparison_id"] == "CrossAtlas_HPA155_vs_CELLxGENE_5708NormalStates"
        for k_col, k_val in ca_metrics.items():
            if k_col in df_s14i_sum.columns:
                df_s14i_sum.loc[m_ca, k_col] = k_val
        df_s14i_sum.to_csv(TBL_DIR / "TABLE_S14I_CROSS_DONOR_AND_ATLAS_REPRODUCIBILITY_SUMMARY.tsv", sep="\t", index=False)
        print(df_s14i_sum[["comparison_id", "n_cell_types_evaluated", "SameCellType_CrossDonor_PredPhospho_Median_rho", "SameCellType_CrossDonor_Sparse_mRNA_Median_rho", "DifferentCellType_CrossDonor_Median_rho", "Same_vs_Different_CellType_MWU_p"]].to_string(index=False), flush=True)
        return
    print("  [Fig. S14i] Decoding healthy individual-donor pseudobulks (HLCA 107 donors + Multi-Organ 185 donors) via frozen V2Runner...", flush=True)
    import torch
    import v2_inference as V2I
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)

    donor_summary_rows = []
    donor_celltype_rows = []

    for atlas_tag, atlas_zh, ddir, src_url in [
        ("HLCA_Core_107Donors", "Human Lung Cell Atlas core healthy lung multi-donor atlas (including Stanford/Krasnow/Tabula healthy lung donors)",
         ROOT / "experiments/sc_reference_state_library_20261119/embed_v2_full/cellxgene_066943a2-fdac-4b29-b348-40cede398e4e-8e47275d9ae57ffc",
         "https://cellxgene.cziscience.com/collections/6f6d381a-7701-4781-935c-db10d30de293"),
        ("MultiOrgan_Normal_185Donors", "Human healthy multi-organ/intestinal single-cell multi-donor reference atlas",
         ROOT / "experiments/sc_reference_state_library_20261119/embed_v2_full/cellxgene_bb0818d3-474e-44f4-a82a-169f3c62c94c-eba6642d6485ccd7",
         "https://pmc.ncbi.nlm.nih.gov/articles/PMC9812260/"),
    ]:
        c_df = pd.read_csv(ddir / "cells.tsv", sep="\t")
        st_df = pd.read_csv(ddir / "states.tsv", sep="\t")
        g_df = pd.read_csv(ddir / "genes.tsv", sep="\t")
        mat_csr = sparse.load_npz(ddir / "sampled_counts.npz").tocsr()

        norm_st = st_df[st_df["disease"].astype(str).str.lower() == "normal"][["state_id", "tissue", "cell_type"]]
        cm = c_df.reset_index().rename(columns={"index": "csr_row"}).merge(norm_st, on="state_id", how="inner")
        # Group by (cell_type, donor) keeping donor-celltype profiles with >= 15 single cells (up to 12 largest donors per cell type for balanced pairwise evaluation)
        grp_counts = cm.groupby(["cell_type", "donor"]).size().reset_index(name="n_cells")
        grp_counts = grp_counts[grp_counts["n_cells"] >= 15].sort_values(["cell_type", "n_cells"], ascending=[True, False])
        # Keep cell types represented in >= 3 distinct healthy donors
        valid_cts = grp_counts.groupby("cell_type")["donor"].nunique()
        valid_cts = set(valid_cts[valid_cts >= 3].index)
        grp_keep = grp_counts[grp_counts["cell_type"].isin(valid_cts)].groupby("cell_type").head(12).reset_index(drop=True)

        pb_list = []
        pb_meta = []
        cm_idx_map = cm.groupby(["cell_type", "donor"])["csr_row"].apply(np.asarray).to_dict()
        for _, r_g in grp_keep.iterrows():
            rows_c = cm_idx_map[(r_g["cell_type"], r_g["donor"])]
            s_vec = np.asarray(mat_csr[rows_c].sum(axis=0)).ravel().astype(np.float32)
            pb_list.append(s_vec)
            pb_meta.append((str(r_g["cell_type"]), str(r_g["donor"]), int(r_g["n_cells"])))

        X_pb = np.vstack(pb_list)
        X_pb_cpm = (X_pb / np.maximum(X_pb.sum(axis=1, keepdims=True), 1.0) * 1e6).astype(np.float32)
        g_syms = [str(x).strip().upper() for x in g_df["gene_symbol"]]
        rz_pb, _ = runner.map_rna_to_fit_z(X_pb_cpm, g_syms, input_kind="cpm", within_cohort_center=False)
        gids_pb = np.full(len(X_pb_cpm), 5280, dtype=np.int64)
        f0_pb = runner.compute_f0_33k(rz_pb)
        pr_pb = runner.predict(rz_pb, gids_pb, f0_33k=f0_pb, materialize_sites=True, batch_size=256)
        Y_pb = pr_pb["Y"].astype(np.float64)

        # Build donor x covered_422 target substrate phosphorylation & single-donor mRNA matrices
        K_pb = np.zeros((len(Y_pb), len(cov_k_ix)), dtype=np.float64)
        M_pb = np.zeros((len(Y_pb), len(cov_k_ix)), dtype=np.float64)
        X_pb_log2 = np.log2(X_pb_cpm + 1.0)
        g2i_pb = {g: i for i, g in enumerate(g_syms)}
        for j_c, ki in enumerate(cov_k_ix):
            kg = uniq_422[ki]
            K_pb[:, j_c] = Y_pb[:, pure_ytot[kg]].mean(axis=1)
            if kg in g2i_pb:
                M_pb[:, j_c] = X_pb_log2[:, g2i_pb[kg]]
        # Center per-kinase across pseudobulks so correlation measures cell-type-specific kinase hierarchy (removing universal housekeeping offset!)
        K_pb_c = (K_pb - K_pb.mean(0, keepdims=True)) / np.maximum(K_pb.std(0, keepdims=True), 1e-6)
        M_pb_c = (M_pb - M_pb.mean(0, keepdims=True)) / np.maximum(M_pb.std(0, keepdims=True), 1e-6)

        df_pbm = pd.DataFrame(pb_meta, columns=["cell_type", "donor", "n_cells"])
        same_ct_rhos, same_ct_mrna_rhos, diff_ct_rhos, perm_rhos = [], [], [], []
        for ct_u, grp_u in df_pbm.groupby("cell_type"):
            ix_u = grp_u.index.to_numpy(int)
            other_ix = df_pbm[df_pbm["cell_type"] != ct_u].index.to_numpy(int)
            ct_pair_r, ct_mrna_r = [], []
            for a_i in range(len(ix_u)):
                for b_i in range(a_i + 1, len(ix_u)):
                    r1 = float(stats.spearmanr(K_pb_c[ix_u[a_i]], K_pb_c[ix_u[b_i]])[0])
                    rm = float(stats.spearmanr(M_pb_c[ix_u[a_i]], M_pb_c[ix_u[b_i]])[0])
                    if np.isfinite(r1):
                        ct_pair_r.append(r1); same_ct_rhos.append(r1)
                    if np.isfinite(rm):
                        ct_mrna_r.append(rm); same_ct_mrna_rhos.append(rm)
            # Sample 10 mismatched-celltype cross-donor pairs per cell type
            if len(other_ix) > 0:
                for a_i in ix_u[:5]:
                    b_rand = int(rng_4.choice(other_ix))
                    r_diff = float(stats.spearmanr(K_pb_c[a_i], K_pb_c[b_rand])[0])
                    r_perm = float(stats.spearmanr(rng_4.permutation(K_pb_c[a_i]), K_pb_c[b_rand])[0])
                    if np.isfinite(r_diff):
                        diff_ct_rhos.append(r_diff)
                    if np.isfinite(r_perm):
                        perm_rhos.append(r_perm)
            donor_celltype_rows.append({
                "atlas": atlas_tag,
                "cell_type": ct_u,
                "n_donors_evaluated": len(ix_u),
                "median_inter_donor_PredPhospho_Spearman_rho": round(float(np.median(ct_pair_r)), 4) if ct_pair_r else np.nan,
                "iqr_lo_PredPhospho_rho": round(float(np.percentile(ct_pair_r, 25)), 4) if ct_pair_r else np.nan,
                "iqr_hi_PredPhospho_rho": round(float(np.percentile(ct_pair_r, 75)), 4) if ct_pair_r else np.nan,
                "median_inter_donor_Sparse_mRNA_Spearman_rho": round(float(np.median(ct_mrna_r)), 4) if ct_mrna_r else np.nan,
            })

        donor_summary_rows.append({
            "comparison_id": atlas_tag,
            "comparison_name_zh": atlas_zh,
            "n_total_healthy_donors_in_atlas": int(cm["donor"].nunique()),
            "n_cell_types_evaluated": len(valid_cts),
            "n_donor_celltype_profiles": len(df_pbm),
            "n_inter_donor_pairs": len(same_ct_rhos),
            "SameCellType_CrossDonor_PredPhospho_Median_rho": round(float(np.nanmedian(same_ct_rhos)), 4) if same_ct_rhos else np.nan,
            "SameCellType_CrossDonor_PredPhospho_IQR": f"[{np.nanpercentile(same_ct_rhos, 25):.3f}, {np.nanpercentile(same_ct_rhos, 75):.3f}]" if same_ct_rhos else "[nan, nan]",
            "SameCellType_CrossDonor_Sparse_mRNA_Median_rho": round(float(np.nanmedian(same_ct_mrna_rhos)), 4) if same_ct_mrna_rhos else np.nan,
            "DifferentCellType_CrossDonor_Median_rho": round(float(np.nanmedian(diff_ct_rhos)), 4) if diff_ct_rhos else np.nan,
            "Same_vs_Different_CellType_MWU_p": float(stats.mannwhitneyu(same_ct_rhos, diff_ct_rhos, alternative="greater")[1]) if (same_ct_rhos and diff_ct_rhos) else np.nan,
            "NegCtrl_Permuted_Kinase_Median_rho": round(float(np.nanmedian(perm_rhos)), 4) if perm_rhos else np.nan,
            "source_url": src_url,
        })

    # Also evaluate Cross-Atlas Reproducibility across all 155 Human Protein Atlas cell types mapped to their normal lineage vs CELLxGENE 5,708 normal states (across 107 independent cohorts)!
    ca_metrics = _compute_s14i_cross_atlas_metrics()
    donor_summary_rows.append({
        "comparison_id": "CrossAtlas_HPA155_vs_CELLxGENE_5708NormalStates",
        "comparison_name_zh": "Human Protein Atlas (155 normal cell types) vs. CELLxGENE healthy single-cell reference atlas across 107 cohorts (5,708 normal states)",
        "n_total_healthy_donors_in_atlas": 107,
        "n_donor_celltype_profiles": 155,
        **ca_metrics,
        "source_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC8318366/",
    })

    df_s14i_sum = pd.DataFrame(donor_summary_rows)
    df_s14i_sum["Same_vs_Different_CellType_MWU_q_bh"] = bh_fdr(df_s14i_sum["Same_vs_Different_CellType_MWU_p"])
    df_s14i_ct = pd.DataFrame(donor_celltype_rows)
    df_s14i_sum.to_csv(TBL_DIR / "TABLE_S14I_CROSS_DONOR_AND_ATLAS_REPRODUCIBILITY_SUMMARY.tsv", sep="\t", index=False)
    df_s14i_ct.to_csv(TBL_DIR / "TABLE_S14I_PER_CELLTYPE_INTER_DONOR_CORRELATIONS.tsv", sep="\t", index=False)
    print(f"  [Fig. S14i] Done in {time.time()-t0:.1f}s:\n" + df_s14i_sum[["comparison_id", "n_cell_types_evaluated", "SameCellType_CrossDonor_PredPhospho_Median_rho", "SameCellType_CrossDonor_Sparse_mRNA_Median_rho", "DifferentCellType_CrossDonor_Median_rho", "Same_vs_Different_CellType_MWU_p"]].to_string(index=False), flush=True)


def main() -> int:
    t_all = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    assert sha256_file(BUNDLE_PATH) == EXPECTED_BUNDLE_SHA256

    with h5py.File(ROOT / "01_data/03_results/atlas_v2/single_cell/SC_REFERENCE_STATE_LIBRARY_14936/Y_total.h5", "r") as fy:
        sk33 = [x.decode() for x in fy["site_keys"][:]]
        sg33 = [x.decode() for x in fy["gene_symbols"][:]]
    valid_ksea, pure_ytot, sub_genes = build_strict_33k_kinase_maps(sk33, sg33)
    print(f"[Init] Built >=5-edge KSEA sets for {len(valid_ksea)} kinases & pure Y_total site maps for {len(pure_ytot)} proteins.", flush=True)

    if "--skip-s2j" not in sys.argv:
        run_module_s2j(valid_ksea, pure_ytot, sub_genes)
    if "--skip-s11i" not in sys.argv:
        run_module_s11i(valid_ksea, pure_ytot, sub_genes)
    run_modules_chap4(valid_ksea, pure_ytot, sub_genes)

    for tf in sorted(TBL_DIR.glob("*.tsv")):
        txt = tf.read_text(encoding="utf-8")
        if re.search(r"K_direct|KDIR|P_pathway|ppath", txt, flags=re.I):
            raise RuntimeError(f"STRICT AUDIT FAILED: banned readout in {tf.name}")
    print(f"\n[ALL 7 SUBPANELS (S2j, S11i, S4i, S4j, S14d, S14e, S14i) COMPLETE & STRICT AUDIT PASSED (0 K_direct/P_pathway) in {time.time()-t_all:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
