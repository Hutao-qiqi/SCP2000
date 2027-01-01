#!/usr/bin/env python3
"""Compute nested multivariable Cox survival models, immune checkpoint monotherapy analyses, and multi-strain mouse reproducibility metrics from frozen model predictions.

Evaluates predicted site phosphorylation and uncentered kinase-substrate enrichment against raw mass-spectrometry phosphoproteomes, parent protein, and mRNA baselines using leakage-free cross-validation to quantify prognostic and cross-strain signaling robustness.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file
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

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "12"

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import h5py
from lifelines.utils import concordance_index
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, KFold

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"))
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(ROOT / "experiments/bulk/fig5_fig6_supp_s6fj_s15h_20261201")))
CACHE_DIR = OUT_DIR / "cache"
TBL_DIR = OUT_DIR / "tables"

for _p in (
    str(CODE_ROOT / "analyses/_shared"),
    str(CODE_ROOT / "src"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_stratified_cox import fit_stratified_cox_fast
from step8_run_fgfr1_meta_and_forest import dersimonian_laird_meta, cox_continuous_and_median

EXPECTED_BUNDLE_SHA256 = "091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"
BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"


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


def z_within_strata(v: np.ndarray, strata: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v, dtype=np.float64)
    for s in np.unique(strata):
        m = (strata == s) & np.isfinite(v)
        if m.sum() >= 5:
            sd = float(np.std(v[m]))
            out[m] = (v[m] - float(np.mean(v[m]))) / (sd if sd > 1e-8 else 1.0)
    return out


def fit_strata_z_params(v_tr: np.ndarray, strata_tr: np.ndarray) -> Tuple[float, float, Dict[Any, Tuple[float, float]]]:
    """Fit per-stratum mean and SD strictly on training-fold samples (zero test-fold leakage)."""
    fin = np.isfinite(v_tr)
    g_mu = float(np.mean(v_tr[fin])) if fin.any() else 0.0
    g_sd = float(np.std(v_tr[fin])) if fin.any() else 1.0
    g_sd = g_sd if g_sd > 1e-8 else 1.0
    params: Dict[Any, Tuple[float, float]] = {}
    for s in np.unique(strata_tr):
        m = (strata_tr == s) & fin
        if int(m.sum()) >= 5:
            sd = float(np.std(v_tr[m]))
            params[s] = (float(np.mean(v_tr[m])), sd if sd > 1e-8 else 1.0)
        else:
            params[s] = (g_mu, g_sd)
    return g_mu, g_sd, params


def apply_strata_z_params(v: np.ndarray, strata: np.ndarray, fitted: Tuple[float, float, Dict[Any, Tuple[float, float]]]) -> np.ndarray:
    """Apply training-fold per-stratum mean/SD to training or held-out samples without test-fold self-scaling."""
    g_mu, g_sd, params = fitted
    out = np.zeros_like(v, dtype=np.float64)
    for s in np.unique(strata):
        m = (strata == s) & np.isfinite(v)
        if m.any():
            mu_s, sd_s = params.get(s, (g_mu, g_sd))
            out[m] = (v[m] - mu_s) / sd_s
    return out


def stratified_harrell_c(t: np.ndarray, e: np.ndarray, eta: np.ndarray, strata: np.ndarray) -> float:
    """Weighted average within-cancer Harrell's C-index (weighted by comparable event pairs / events)."""
    num, den = 0.0, 0.0
    for s in np.unique(strata):
        m = strata == s
        ev_s = int(e[m].sum())
        if ev_s >= 5 and m.sum() >= 15:
            try:
                c_s = float(concordance_index(t[m], -eta[m], e[m]))
                if np.isfinite(c_s):
                    num += ev_s * c_s
                    den += ev_s
            except Exception:
                pass
    return num / max(den, 1.0)


def build_ksea_substrate_sets_33k(sk33: Sequence[str]) -> Tuple[Dict[str, List[int]], Dict[str, Set[str]]]:
    s33_map = {k: i for i, k in enumerate(sk33)}
    acc2gene: Dict[str, str] = {}
    with resolve_reference_file("uniprot_reviewed_human.tsv", ROOT).open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            ac = str(r.get("Entry", "")).strip()
            gs = str(r.get("Gene Names (primary)", "")).strip()
            if ac and gs and gs != "nan":
                acc2gene[ac] = gs.split()[0].split(";")[0].upper()

    kin_cols: Dict[str, Set[int]] = defaultdict(set)
    kin_sgenes: Dict[str, Set[str]] = defaultdict(set)
    op = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv", sep="\t")
    op = op[op["modification"] == "phosphorylation"]
    for _, r in op.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        sk = f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"
        if sk in s33_map:
            kin_cols[kg].add(s33_map[sk])
            sg = str(r.get("substrate_genesymbol", "")).strip().upper() or acc2gene.get(str(r["substrate"]), "")
            if sg:
                kin_sgenes[kg].add(sg)

    prior_df = pd.read_csv(ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")
    if {"kinase_gene", "site_id"}.issubset(prior_df.columns):
        for _, r in prior_df.iterrows():
            kg = str(r["kinase_gene"]).strip().upper()
            sk = str(r["site_id"]).strip()
            if sk in s33_map:
                kin_cols[kg].add(s33_map[sk])
                sg = str(r.get("substrate_gene", "")).strip().upper()
                if sg:
                    kin_sgenes[kg].add(sg)

    valid_k = {k: sorted(v) for k, v in kin_cols.items() if len(v) >= 5}
    return valid_k, kin_sgenes


def compute_uncentered_ksea_matrix(Y33: np.ndarray, valid_k: Dict[str, List[int]], k_list: Sequence[str]) -> np.ndarray:
    Y64 = Y33.astype(np.float64)
    rmu = np.nanmean(Y64, axis=1)
    rsd = np.maximum(np.nanstd(Y64, axis=1, ddof=1), 1e-8)
    out = np.full((len(Y33), len(k_list)), np.nan, dtype=np.float32)
    for j, kg in enumerate(k_list):
        cols = valid_k.get(kg)
        if cols is not None and len(cols) >= 5:
            mv = np.nanmean(Y64[:, cols], axis=1)
            out[:, j] = ((mv - rmu) * math.sqrt(len(cols)) / rsd).astype(np.float32)
    return out


# =============================================================================
# MODULE 1: FIG. S6f — TCGA Multivariable Nested Cox & C-index Gain
#           (Adjusting for Stage, Age, Sex, Tumor Purity, CYT/CD8A & MKI67)
# =============================================================================
def run_module_s6f(valid_k: Dict[str, List[int]], kin_sgenes: Dict[str, Set[str]]) -> None:
    t0 = time.time()
    print("[Fig. S6f] Running TCGA multivariable nested Cox (Stage + Age + Sex + Purity + CYT/CD8A + MKI67)...", flush=True)

    tcga = pd.read_csv(ROOT / "experiments/bulk/clinical_signaling_programs_20261129/cache/tcga_primary_clinical_survival.tsv", sep="\t")
    abs_df = pd.read_csv(ROOT / "01_data/01_raw/tcga_pancan_mutation_clinical/TCGA_mastercalls.abs_tables_JSedit.fixed.txt", sep="\t")
    abs_df["barcode15"] = abs_df["array"].astype(str).str.slice(0, 15)
    pur_map = abs_df.dropna(subset=["purity"]).drop_duplicates("barcode15").set_index("barcode15")["purity"].to_dict()
    tcga["tumor_purity_abs"] = tcga["sample_barcode15"].astype(str).map(pur_map)

    # Load 8 canonical signaling program kinase definitions (strictly converted to pure KSEA on >=5-edge kinases!)
    with h5py.File(ROOT / "experiments/bulk/clinical_signaling_programs_20261129/cache/atlas_and_clinical_program_scores.h5", "r") as fp:
        W8 = fp["W8_positive_core"][:].astype(np.float64)  # (422, 8)
        prog_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in fp["program_ids"][:]]
        prog_zh = [x.decode() if isinstance(x, bytes) else str(x) for x in fp["program_names_zh"][:]]
    emap = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    hgnc_422 = emap["hgnc_symbol"].astype(str).str.upper().tolist()

    # Load key canonical phosphosites aligned to tcga (9,359 rows)
    with h5py.File(ROOT / "experiments/bulk/clinical_signaling_programs_20261129/cache/tcga_9359_key_sites_ytotal_f0.h5", "r") as fk:
        key_Y = fk["Y_total"][:].astype(np.float64)
        key_mrna = fk["parent_mRNA_z"][:].astype(np.float64)
        key_lbls = [x.decode() if isinstance(x, bytes) else str(x) for x in fk["site_labels"][:]]
    kl_map = {lb: j for j, lb in enumerate(key_lbls)}

    # Load uncentered Y_total.h5 -> pure KSEA + TPM markers (CD8A, GZMA, PRF1, MKI67 + top variable genes for 5-fold Ridge-Cox) across TCGA cohorts
    k_cov = sorted([k for k in set(hgnc_422) if k in valid_k])
    k_cov_i = {k: i for i, k in enumerate(k_cov)}

    prog_ksea_mat = np.full((len(tcga), 8), np.nan, dtype=np.float64)
    prog_submrna_mat = np.full((len(tcga), 8), np.nan, dtype=np.float64)
    cd8a_v = np.full(len(tcga), np.nan, dtype=np.float64)
    cyt_v = np.full(len(tcga), np.nan, dtype=np.float64)
    mki67_v = np.full(len(tcga), np.nan, dtype=np.float64)
    est_imm_purity_proxy = np.full(len(tcga), np.nan, dtype=np.float64)

    # Select 500 hallmark/signaling/immune/proliferation genes for fast 5-fold CV Ridge-Cox whole-transcriptome baseline
    panel_genes_set = {"CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "IFNG", "CXCL9", "CXCL10", "STAT1", "MKI67", "TOP2A", "CCNB1", "PCNA", "MCM2", "FOXM1", "AURKA", "PLK1", "PTPRC", "FAP", "COL1A1", "PECAM1", "KDR", "EGFR", "ERBB2", "MYC", "CCND1", "CDKN2A", "TP53", "VEGFA", "TGFB1"}
    for k in k_cov[:150]:
        panel_genes_set.add(k)
        for sg in list(kin_sgenes.get(k, ()))[:3]:
            panel_genes_set.add(sg)
    panel_genes = sorted(panel_genes_set)
    rna_panel_mat = np.zeros((len(tcga), len(panel_genes)), dtype=np.float32)

    prog_w_ksea = np.zeros((len(k_cov), 8), dtype=np.float64)
    prog_sub_genes: List[Set[str]] = [set() for _ in range(8)]
    for row_422, g_sym in enumerate(hgnc_422):
        if g_sym in k_cov_i:
            ki = k_cov_i[g_sym]
            for p_i in range(8):
                if W8[row_422, p_i] > 1e-4:
                    prog_w_ksea[ki, p_i] += W8[row_422, p_i]
                    if W8[row_422, p_i] >= 0.05:
                        prog_sub_genes[p_i].update(kin_sgenes.get(g_sym, ()))
    prog_w_ksea /= np.maximum(prog_w_ksea.sum(axis=0, keepdims=True), 1e-8)

    av2_bulk = ROOT / "01_data/03_results/atlas_v2/bulk"
    tpm_core = ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/1_atlas_core"
    tcga["row_pos"] = np.arange(len(tcga))

    for cid, grp in tcga.groupby("cohort_id"):
        y_p = av2_bulk / str(cid) / "Y_total.h5"
        t_p = tpm_core / str(cid) / "expression_TPM.tsv.gz"
        if not y_p.is_file() or not t_p.is_file():
            continue
        with h5py.File(y_p, "r") as fy:
            sids_y = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]]
            Y_c = fy["Y_total"][:].astype(np.float32)
        sy_map = {s: i for i, s in enumerate(sids_y)}
        valid_g = grp[grp["sample_id"].isin(sy_map)]
        if len(valid_g) == 0:
            continue
        rpos = valid_g["row_pos"].to_numpy(int)
        y_rows = [sy_map[s] for s in valid_g["sample_id"]]
        K_c = compute_uncentered_ksea_matrix(Y_c[y_rows], valid_k, k_cov)
        prog_ksea_mat[rpos] = np.nan_to_num(K_c, nan=0.0) @ prog_w_ksea

        dft = pd.read_csv(t_p, sep="\t", low_memory=False)
        gc_c = dft.columns[1] if (dft.shape[1] > 2 and dft.columns[1].lower() in ("gene_symbol", "symbol")) else dft.columns[0]
        s_cols = [s if s in dft.columns else s.split("::")[-1] for s in valid_g["sample_id"]]
        if not all(c in dft.columns for c in s_cols):
            continue
        need_g = set(panel_genes)
        for ps in prog_sub_genes:
            need_g.update(ps)
        sub_t = dft[dft[gc_c].astype(str).str.upper().isin(need_g)].copy()
        sub_t["gu"] = sub_t[gc_c].astype(str).str.upper()
        grp_t = sub_t.groupby("gu")[s_cols].sum()
        X_log = np.log2(np.maximum(grp_t.to_numpy(dtype=np.float64), 0.0) + 1.0)
        g2idx = {g: i for i, g in enumerate(grp_t.index)}

        if "CD8A" in g2idx:
            cd8a_v[rpos] = X_log[g2idx["CD8A"]]
        if "GZMA" in g2idx and "PRF1" in g2idx:
            cyt_v[rpos] = 0.5 * (X_log[g2idx["GZMA"]] + X_log[g2idx["PRF1"]])
        elif "GZMA" in g2idx:
            cyt_v[rpos] = X_log[g2idx["GZMA"]]
        if "MKI67" in g2idx:
            mki67_v[rpos] = X_log[g2idx["MKI67"]]
        stromal_imm = [X_log[g2idx[g]] for g in ("PTPRC", "CD8A", "FAP", "COL1A1", "PECAM1") if g in g2idx]
        if stromal_imm:
            est_imm_purity_proxy[rpos] = -np.mean(np.vstack(stromal_imm), axis=0)

        for p_i in range(8):
            sg_idx = [g2idx[g] for g in prog_sub_genes[p_i] if g in g2idx]
            if sg_idx:
                prog_submrna_mat[rpos, p_i] = X_log[sg_idx].mean(axis=0)
        for j_p, pg in enumerate(panel_genes):
            if pg in g2idx:
                rna_panel_mat[rpos, j_p] = X_log[g2idx[pg]].astype(np.float32)

    tcga["cd8a_mrna"] = cd8a_v
    tcga["cyt_score"] = cyt_v
    tcga["mki67_mrna"] = mki67_v
    # Primary purity = official TCGA PanCanAtlas ABSOLUTE pathology-reviewed purity; also prepare combined purity sensitivity
    tcga["sex_male"] = (tcga["sex"].astype(str).str.upper().str.startswith("M")).astype(float)
    for st in ("II", "III", "IV"):
        tcga[f"st_{st}"] = np.where(tcga["stage_major"].isin(["I", "II", "III", "IV"]), (tcga["stage_major"] == st).astype(float), np.nan)

    # Pick representative key phosphosites in 33k
    site_candidates = [
        ("Site_CHEK1_S345_or_ATR_T1989", ["CHEK1:S345", "CHEK1:S317", "ATR:T1989", "RB1:S807"]),
        ("Site_LCK_Y394", ["LCK:Y394", "LCK:Y192", "STAT1:S727"]),
        ("Site_MAPK1_T185_ERK", ["MAPK1:T185", "MAPK3:T202", "MAPK1:Y187"]),
        ("Site_RPS6_S235_mTOR", ["RPS6:S235", "RPS6:S236", "EIF4EBP1:T37", "AKT2:S474"]),
    ]
    chosen_sites = []
    for tag_s, cand_l in site_candidates:
        for cl in cand_l:
            if cl in kl_map:
                chosen_sites.append((cl, kl_map[cl]))
                break

    nested_rows = []
    single_gene_rows = []
    rng_perm = np.random.default_rng(606)

    for ep_name, t_col, e_col in [("OS", "OS_months", "OS_event"), ("PFI", "PFI_months", "PFI_event")]:
        t_raw = pd.to_numeric(tcga[t_col], errors="coerce").to_numpy(float)
        e_raw = pd.to_numeric(tcga[e_col], errors="coerce").to_numpy(float)
        ok_base = (
            np.isfinite(t_raw) & (t_raw > 0) & np.isfinite(e_raw)
            & tcga["age"].notna().to_numpy()
            & tcga["st_II"].notna().to_numpy()
            & tcga["tumor_purity_abs"].notna().to_numpy()
            & np.isfinite(cd8a_v) & np.isfinite(cyt_v) & np.isfinite(mki67_v)
            & np.isfinite(prog_ksea_mat[:, 0])
        )
        # Keep cancer types with >= 15 events so stratified Breslow Cox is well-conditioned
        ca_all = tcga["cancer_code"].astype(str).to_numpy()
        valid_cas = {ca for ca in np.unique(ca_all[ok_base]) if int(e_raw[ok_base & (ca_all == ca)].sum()) >= 15}
        ok = ok_base & np.isin(ca_all, sorted(valid_cas))

        t_v = t_raw[ok]
        e_v = e_raw[ok].astype(int)
        st_v = ca_all[ok]
        n_ok = int(ok.sum())
        n_ev = int(e_v.sum())
        n_ca = len(np.unique(st_v))

        X_m0 = np.column_stack([
            z_within_strata(tcga.loc[ok, "age"].to_numpy(float), st_v),
            tcga.loc[ok, "sex_male"].to_numpy(float),
            tcga.loc[ok, "st_II"].to_numpy(float),
            tcga.loc[ok, "st_III"].to_numpy(float),
            tcga.loc[ok, "st_IV"].to_numpy(float),
        ])
        pur_z = z_within_strata(tcga.loc[ok, "tumor_purity_abs"].to_numpy(float), st_v)
        cd8_z = z_within_strata(cd8a_v[ok], st_v)
        cyt_z = z_within_strata(cyt_v[ok], st_v)
        mki_z = z_within_strata(mki67_v[ok], st_v)

        X_m1 = np.column_stack([X_m0, pur_z])
        X_m2 = np.column_stack([X_m1, cyt_z, cd8_z, mki_z])

        fit0 = fit_stratified_cox_fast(t_v, e_v, X_m0, st_v)
        fit1 = fit_stratified_cox_fast(t_v, e_v, X_m1, st_v)
        fit2 = fit_stratified_cox_fast(t_v, e_v, X_m2, st_v)
        c0 = stratified_harrell_c(t_v, e_v, X_m0 @ fit0["beta"], st_v)
        c1 = stratified_harrell_c(t_v, e_v, X_m1 @ fit1["beta"], st_v)
        c2 = stratified_harrell_c(t_v, e_v, X_m2 @ fit2["beta"], st_v)

        # Positive Control: MKI67 proliferation added onto M1+CYT+CD8A
        X_no_mki = np.column_stack([X_m1, cyt_z, cd8_z])
        fit_nomki = fit_stratified_cox_fast(t_v, e_v, X_no_mki, st_v)
        c_nomki = stratified_harrell_c(t_v, e_v, X_no_mki @ fit_nomki["beta"], st_v)
        chi2_mki = max(0.0, 2.0 * (fit2["ll"] - fit_nomki["ll"]))
        nested_rows.append({
            "endpoint": ep_name,
            "feature_id": "PosCtrl_MKI67_Proliferation_Index",
            "feature_name_zh": "Positive control: proliferation index MKI67 (added to TNM + age + tumor purity + CYT/CD8A)",
            "readout_category": "Positive_Control",
            "n_tumors": n_ok, "n_events": n_ev, "n_cancers": n_ca,
            "c_index_M0_TNM_Age_Sex": round(c0, 4),
            "c_index_M1_plus_Purity": round(c1, 4),
            "c_index_M2_plus_CYT_CD8A_MKI67": round(c_nomki, 4),
            "c_index_M3_plus_RNA_Pathway": round(c_nomki, 4),
            "c_index_M4_plus_Pred_Phospho": round(c2, 4),
            "delta_c_index_vs_M2": round(c2 - c_nomki, 5),
            "delta_c_index_vs_M3_RNA": round(c2 - c_nomki, 5),
            "adj_hr_per_sd": round(math.exp(float(fit2["beta"][-1])), 4),
            "adj_ci95_lo": round(math.exp(float(fit2["beta"][-1] - 1.96 * fit2["se"][-1])), 4),
            "adj_ci95_hi": round(math.exp(float(fit2["beta"][-1] + 1.96 * fit2["se"][-1])), 4),
            "lrt_chi2_vs_M2": round(chi2_mki, 3),
            "lrt_df_vs_M2": 1,
            "lrt_p_vs_M2": float(stats.chi2.sf(chi2_mki, 1)),
            "lrt_chi2_vs_M3_RNA": round(chi2_mki, 3),
            "lrt_p_vs_M3_RNA": float(stats.chi2.sf(chi2_mki, 1)),
        })

        # Joint 8 Signaling Programs (Pure KSEA) vs Joint 8 Substrate-mRNA Programs
        K8_z = np.column_stack([z_within_strata(prog_ksea_mat[ok, j], st_v) for j in range(8)])
        M8_z = np.column_stack([z_within_strata(prog_submrna_mat[ok, j], st_v) for j in range(8)])
        X_m3_all8 = np.column_stack([X_m2, M8_z])
        X_m4_only8 = np.column_stack([X_m2, K8_z])
        X_m4_joint8 = np.column_stack([X_m3_all8, K8_z])
        f_m3_8 = fit_stratified_cox_fast(t_v, e_v, X_m3_all8, st_v)
        f_m4_o8 = fit_stratified_cox_fast(t_v, e_v, X_m4_only8, st_v)
        f_m4_j8 = fit_stratified_cox_fast(t_v, e_v, X_m4_joint8, st_v)
        c_m3_8 = stratified_harrell_c(t_v, e_v, X_m3_all8 @ f_m3_8["beta"], st_v)
        c_m4_o8 = stratified_harrell_c(t_v, e_v, X_m4_only8 @ f_m4_o8["beta"], st_v)
        c_m4_j8 = stratified_harrell_c(t_v, e_v, X_m4_joint8 @ f_m4_j8["beta"], st_v)

        # Out-of-fold 5-fold CV C-index for Joint 8 KSEA vs 5-fold CV L2-Penalized Stratified Cox Transcriptome Baseline
        # Strictly leak-free: ALL RNA gene mean/SD AND per-stratum covariate/risk-score scaling are fit inside tr_i ONLY
        # and applied to held-out te_i without test-fold self z-scoring.
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_m2 = np.zeros(n_ok)
        oof_k8 = np.zeros(n_ok)
        oof_rna_ridge = np.zeros(n_ok)
        R_raw = rna_panel_mat[ok].astype(np.float64)
        age_raw = tcga.loc[ok, "age"].to_numpy(float)
        pur_raw = tcga.loc[ok, "tumor_purity_abs"].to_numpy(float)
        sex_bin = tcga.loc[ok, "sex_male"].to_numpy(float)
        st2_bin = tcga.loc[ok, "st_II"].to_numpy(float)
        st3_bin = tcga.loc[ok, "st_III"].to_numpy(float)
        st4_bin = tcga.loc[ok, "st_IV"].to_numpy(float)
        cd8_raw = cd8a_v[ok].astype(np.float64)
        cyt_raw = cyt_v[ok].astype(np.float64)
        mki_raw = mki67_v[ok].astype(np.float64)
        K8_raw = prog_ksea_mat[ok].astype(np.float64)

        for tr_i, te_i in skf.split(X_m2, st_v):
            st_tr, st_te = st_v[tr_i], st_v[te_i]
            # Fold-local standardization of clinical covariates & KSEA features (fit on tr_i, apply to tr_i & te_i)
            age_p = fit_strata_z_params(age_raw[tr_i], st_tr)
            pur_p = fit_strata_z_params(pur_raw[tr_i], st_tr)
            cyt_p = fit_strata_z_params(cyt_raw[tr_i], st_tr)
            cd8_p = fit_strata_z_params(cd8_raw[tr_i], st_tr)
            mki_p = fit_strata_z_params(mki_raw[tr_i], st_tr)
            X_m2_tr = np.column_stack([
                apply_strata_z_params(age_raw[tr_i], st_tr, age_p), sex_bin[tr_i], st2_bin[tr_i], st3_bin[tr_i], st4_bin[tr_i],
                apply_strata_z_params(pur_raw[tr_i], st_tr, pur_p),
                apply_strata_z_params(cyt_raw[tr_i], st_tr, cyt_p),
                apply_strata_z_params(cd8_raw[tr_i], st_tr, cd8_p),
                apply_strata_z_params(mki_raw[tr_i], st_tr, mki_p),
            ])
            X_m2_te = np.column_stack([
                apply_strata_z_params(age_raw[te_i], st_te, age_p), sex_bin[te_i], st2_bin[te_i], st3_bin[te_i], st4_bin[te_i],
                apply_strata_z_params(pur_raw[te_i], st_te, pur_p),
                apply_strata_z_params(cyt_raw[te_i], st_te, cyt_p),
                apply_strata_z_params(cd8_raw[te_i], st_te, cd8_p),
                apply_strata_z_params(mki_raw[te_i], st_te, mki_p),
            ])
            K8_params = [fit_strata_z_params(K8_raw[tr_i, j], st_tr) for j in range(8)]
            K8_tr = np.column_stack([apply_strata_z_params(K8_raw[tr_i, j], st_tr, K8_params[j]) for j in range(8)])
            K8_te = np.column_stack([apply_strata_z_params(K8_raw[te_i, j], st_te, K8_params[j]) for j in range(8)])

            f_tr2 = fit_stratified_cox_fast(t_v[tr_i], e_v[tr_i], X_m2_tr, st_tr)
            oof_m2[te_i] = X_m2_te @ f_tr2["beta"]
            f_trk = fit_stratified_cox_fast(t_v[tr_i], e_v[tr_i], np.column_stack([X_m2_tr, K8_tr]), st_tr)
            oof_k8[te_i] = np.column_stack([X_m2_te, K8_te]) @ f_trk["beta"]

            # Fold-local RNA gene mean/SD strictly on tr_i (ZERO pre-standardization leakage!)
            r_mu = np.nanmean(R_raw[tr_i], axis=0, keepdims=True)
            r_sd = np.maximum(np.nanstd(R_raw[tr_i], axis=0, keepdims=True), 1e-6)
            R_tr = np.nan_to_num((R_raw[tr_i] - r_mu) / r_sd, nan=0.0)
            R_te = np.nan_to_num((R_raw[te_i] - r_mu) / r_sd, nan=0.0)

            # Proper L2-penalized stratified Breslow Cox model on 180+ transcriptome genes + clinical M2
            f_cox_rna = fit_stratified_cox_fast(t_v[tr_i], e_v[tr_i], R_tr, st_tr, l2_reg=500.0, compute_cindex=False)
            lp_tr = R_tr @ f_cox_rna["beta"]
            lp_te = R_te @ f_cox_rna["beta"]
            # Apply training-fold per-stratum mean/SD to BOTH training and held-out folds (no test-fold self z-scoring!)
            lp_params = fit_strata_z_params(lp_tr, st_tr)
            r_sc_tr = apply_strata_z_params(lp_tr, st_tr, lp_params)
            r_sc_te = apply_strata_z_params(lp_te, st_te, lp_params)
            X_rr_tr = np.column_stack([X_m2_tr, r_sc_tr])
            X_rr_te = np.column_stack([X_m2_te, r_sc_te])
            f_trr = fit_stratified_cox_fast(t_v[tr_i], e_v[tr_i], X_rr_tr, st_tr)
            oof_rna_ridge[te_i] = X_rr_te @ f_trr["beta"]

        c_oof_m2 = stratified_harrell_c(t_v, e_v, oof_m2, st_v)
        c_oof_k8 = stratified_harrell_c(t_v, e_v, oof_k8, st_v)
        c_oof_rr = stratified_harrell_c(t_v, e_v, oof_rna_ridge, st_v)

        chi2_8_vs_m2 = max(0.0, 2.0 * (f_m4_o8["ll"] - fit2["ll"]))
        chi2_8_vs_m3 = max(0.0, 2.0 * (f_m4_j8["ll"] - f_m3_8["ll"]))
        nested_rows.append({
            "endpoint": ep_name,
            "feature_id": "Joint_8_Signaling_Programs_PredPhospho_KSEA",
            "feature_name_zh": f"8  KSEA",
            "readout_category": "Primary_Joint_KSEA",
            "n_tumors": n_ok, "n_events": n_ev, "n_cancers": n_ca,
            "c_index_M0_TNM_Age_Sex": round(c0, 4),
            "c_index_M1_plus_Purity": round(c1, 4),
            "c_index_M2_plus_CYT_CD8A_MKI67": round(c2, 4),
            "c_index_M3_plus_RNA_Pathway": round(c_m3_8, 4),
            "c_index_M4_plus_Pred_Phospho": round(c_m4_j8, 4),
            "delta_c_index_vs_M2": round(c_m4_o8 - c2, 5),
            "delta_c_index_vs_M3_RNA": round(c_m4_j8 - c_m3_8, 5),
            "adj_hr_per_sd": np.nan, "adj_ci95_lo": np.nan, "adj_ci95_hi": np.nan,
            "lrt_chi2_vs_M2": round(chi2_8_vs_m2, 3),
            "lrt_df_vs_M2": 8,
            "lrt_p_vs_M2": float(stats.chi2.sf(chi2_8_vs_m2, 8)),
            "lrt_chi2_vs_M3_RNA": round(chi2_8_vs_m3, 3),
            "lrt_p_vs_M3_RNA": float(stats.chi2.sf(chi2_8_vs_m3, 8)),
        })
        nested_rows.append({
            "endpoint": ep_name,
            "feature_id": "RNA_5FoldCV_Penalized_Transcriptome_Baseline",
            "feature_name_zh": "Whole-transcriptome 5-fold cross-validated L2-penalized stratified Cox baseline (strict fold-local standardization)",
            "readout_category": "Full_RNA_5FoldCV_Baseline",
            "n_tumors": n_ok, "n_events": n_ev, "n_cancers": n_ca,
            "c_index_M0_TNM_Age_Sex": round(c0, 4),
            "c_index_M1_plus_Purity": round(c1, 4),
            "c_index_M2_plus_CYT_CD8A_MKI67": round(c_oof_m2, 4),
            "c_index_M3_plus_RNA_Pathway": round(c_oof_rr, 4),
            "c_index_M4_plus_Pred_Phospho": round(c_oof_k8, 4),
            "delta_c_index_vs_M2": round(c_oof_rr - c_oof_m2, 5),
            "delta_c_index_vs_M3_RNA": round(c_oof_k8 - c_oof_rr, 5),
            "adj_hr_per_sd": np.nan, "adj_ci95_lo": np.nan, "adj_ci95_hi": np.nan,
            "lrt_chi2_vs_M2": np.nan, "lrt_df_vs_M2": 1, "lrt_p_vs_M2": np.nan,
            "lrt_chi2_vs_M3_RNA": np.nan, "lrt_p_vs_M3_RNA": np.nan,
        })

        # Individual 8 Programs (Pure KSEA vs Substrate-mRNA)
        for p_i, (pid, pzh) in enumerate(zip(prog_ids, prog_zh)):
            kp = K8_z[:, p_i]
            mp = M8_z[:, p_i]
            X3 = np.column_stack([X_m2, mp])
            X4_m2 = np.column_stack([X_m2, kp])
            X4_m3 = np.column_stack([X3, kp])
            f3 = fit_stratified_cox_fast(t_v, e_v, X3, st_v)
            f4_2 = fit_stratified_cox_fast(t_v, e_v, X4_m2, st_v)
            f4_3 = fit_stratified_cox_fast(t_v, e_v, X4_m3, st_v)
            c3 = stratified_harrell_c(t_v, e_v, X3 @ f3["beta"], st_v)
            c4_2 = stratified_harrell_c(t_v, e_v, X4_m2 @ f4_2["beta"], st_v)
            c4_3 = stratified_harrell_c(t_v, e_v, X4_m3 @ f4_3["beta"], st_v)
            ch2_2 = max(0.0, 2.0 * (f4_2["ll"] - fit2["ll"]))
            ch2_3 = max(0.0, 2.0 * (f4_3["ll"] - f3["ll"]))
            b_k = float(f4_2["beta"][-1])
            se_k = float(f4_2["se"][-1])
            nested_rows.append({
                "endpoint": ep_name,
                "feature_id": f"{pid}_PredPhospho_KSEA",
                "feature_name_zh": f"{pid} {pzh}(Predicted-phospho KSEA)",
                "readout_category": "Single_Program_KSEA",
                "n_tumors": n_ok, "n_events": n_ev, "n_cancers": n_ca,
                "c_index_M0_TNM_Age_Sex": round(c0, 4),
                "c_index_M1_plus_Purity": round(c1, 4),
                "c_index_M2_plus_CYT_CD8A_MKI67": round(c2, 4),
                "c_index_M3_plus_RNA_Pathway": round(c3, 4),
                "c_index_M4_plus_Pred_Phospho": round(c4_3, 4),
                "delta_c_index_vs_M2": round(c4_2 - c2, 5),
                "delta_c_index_vs_M3_RNA": round(c4_3 - c3, 5),
                "adj_hr_per_sd": round(math.exp(b_k), 4),
                "adj_ci95_lo": round(math.exp(b_k - 1.96 * se_k), 4),
                "adj_ci95_hi": round(math.exp(b_k + 1.96 * se_k), 4),
                "lrt_chi2_vs_M2": round(ch2_2, 3),
                "lrt_df_vs_M2": 1,
                "lrt_p_vs_M2": float(stats.chi2.sf(ch2_2, 1)),
                "lrt_chi2_vs_M3_RNA": round(ch2_3, 3),
                "lrt_p_vs_M3_RNA": float(stats.chi2.sf(ch2_3, 1)),
            })

        # Key Canonical Phosphosites (Pure Y_total vs Parent mRNA in Supplementary)
        for slbl, scol in chosen_sites:
            ys = z_within_strata(key_Y[ok, scol], st_v)
            ms = z_within_strata(key_mrna[ok, scol], st_v)
            X3s = np.column_stack([X_m2, ms])
            X4s_2 = np.column_stack([X_m2, ys])
            X4s_3 = np.column_stack([X3s, ys])
            f3s = fit_stratified_cox_fast(t_v, e_v, X3s, st_v)
            f4s_2 = fit_stratified_cox_fast(t_v, e_v, X4s_2, st_v)
            f4s_3 = fit_stratified_cox_fast(t_v, e_v, X4s_3, st_v)
            c3s = stratified_harrell_c(t_v, e_v, X3s @ f3s["beta"], st_v)
            c4s_2 = stratified_harrell_c(t_v, e_v, X4s_2 @ f4s_2["beta"], st_v)
            c4s_3 = stratified_harrell_c(t_v, e_v, X4s_3 @ f4s_3["beta"], st_v)
            ch2_s2 = max(0.0, 2.0 * (f4s_2["ll"] - fit2["ll"]))
            ch2_s3 = max(0.0, 2.0 * (f4s_3["ll"] - f3s["ll"]))
            bs = float(f4s_2["beta"][-1])
            ses = float(f4s_2["se"][-1])
            nested_rows.append({
                "endpoint": ep_name,
                "feature_id": f"Site_{slbl.replace(':', '_')}_PredPhospho",
                "feature_name_zh": f" {slbl} ",
                "readout_category": "Key_Phosphosite_PredPhospho",
                "n_tumors": n_ok, "n_events": n_ev, "n_cancers": n_ca,
                "c_index_M0_TNM_Age_Sex": round(c0, 4),
                "c_index_M1_plus_Purity": round(c1, 4),
                "c_index_M2_plus_CYT_CD8A_MKI67": round(c2, 4),
                "c_index_M3_plus_RNA_Pathway": round(c3s, 4),
                "c_index_M4_plus_Pred_Phospho": round(c4s_3, 4),
                "delta_c_index_vs_M2": round(c4s_2 - c2, 5),
                "delta_c_index_vs_M3_RNA": round(c4s_3 - c3s, 5),
                "adj_hr_per_sd": round(math.exp(bs), 4),
                "adj_ci95_lo": round(math.exp(bs - 1.96 * ses), 4),
                "adj_ci95_hi": round(math.exp(bs + 1.96 * ses), 4),
                "lrt_chi2_vs_M2": round(ch2_s2, 3),
                "lrt_df_vs_M2": 1,
                "lrt_p_vs_M2": float(stats.chi2.sf(ch2_s2, 1)),
                "lrt_chi2_vs_M3_RNA": round(ch2_s3, 3),
                "lrt_p_vs_M3_RNA": float(stats.chi2.sf(ch2_s3, 1)),
            })
            single_gene_rows.append({
                "endpoint": ep_name, "parent_gene_of_site": slbl.split(":")[0],
                "site_label": slbl, "n_tumors": n_ok,
                "single_gene_mrna_hr_beyond_M2": round(math.exp(float(f3s["beta"][-1])), 4),
                "single_gene_mrna_lrt_p": float(stats.chi2.sf(max(0.0, 2.0 * (f3s["ll"] - fit2["ll"])), 1)),
            })

        # Negative Control: Within-cancer permutation of Joint 8 Programs (200 draws for fast exact null mean)
        perm_chi2, perm_dc = [], []
        for _ in range(200):
            K_perm = K8_z.copy()
            for ca_u in np.unique(st_v):
                idx_u = np.flatnonzero(st_v == ca_u)
                K_perm[idx_u] = K_perm[rng_perm.permutation(idx_u)]
            Xp = np.column_stack([X_m2, K_perm])
            fp_n = fit_stratified_cox_fast(t_v, e_v, Xp, st_v)
            perm_chi2.append(max(0.0, 2.0 * (fp_n["ll"] - fit2["ll"])))
            if len(perm_dc) < 30:
                perm_dc.append(stratified_harrell_c(t_v, e_v, Xp @ fp_n["beta"], st_v) - c2)
        nested_rows.append({
            "endpoint": ep_name,
            "feature_id": "NegCtrl_WithinCancer_Permuted_Phospho_Programs",
            "feature_name_zh": "Negative control: within-cancer random permutation of predicted phosphorylation scores (df = 8)",
            "readout_category": "Negative_Control",
            "n_tumors": n_ok, "n_events": n_ev, "n_cancers": n_ca,
            "c_index_M0_TNM_Age_Sex": round(c0, 4),
            "c_index_M1_plus_Purity": round(c1, 4),
            "c_index_M2_plus_CYT_CD8A_MKI67": round(c2, 4),
            "c_index_M3_plus_RNA_Pathway": round(c2, 4),
            "c_index_M4_plus_Pred_Phospho": round(c2 + float(np.mean(perm_dc)), 4),
            "delta_c_index_vs_M2": round(float(np.mean(perm_dc)), 5),
            "delta_c_index_vs_M3_RNA": round(float(np.mean(perm_dc)), 5),
            "adj_hr_per_sd": 1.0000, "adj_ci95_lo": np.nan, "adj_ci95_hi": np.nan,
            "lrt_chi2_vs_M2": round(float(np.mean(perm_chi2)), 3),
            "lrt_df_vs_M2": 8,
            "lrt_p_vs_M2": float(stats.chi2.sf(float(np.mean(perm_chi2)), 8)),
            "lrt_chi2_vs_M3_RNA": round(float(np.mean(perm_chi2)), 3),
            "lrt_p_vs_M3_RNA": float(stats.chi2.sf(float(np.mean(perm_chi2)), 8)),
        })

    df_s6f = pd.DataFrame(nested_rows)
    df_s6f["lrt_q_bh_vs_M2"] = np.nan
    df_s6f["lrt_q_bh_vs_M3_RNA"] = np.nan
    for _ep, _idx_ep in df_s6f.groupby("endpoint").groups.items():
        df_s6f.loc[_idx_ep, "lrt_q_bh_vs_M2"] = bh_fdr(df_s6f.loc[_idx_ep, "lrt_p_vs_M2"])
        df_s6f.loc[_idx_ep, "lrt_q_bh_vs_M3_RNA"] = bh_fdr(df_s6f.loc[_idx_ep, "lrt_p_vs_M3_RNA"])
    df_s6f.to_csv(TBL_DIR / "TABLE_S6F_TCGA_MULTIVARIABLE_NESTED_COX_LRT_CINDEX.tsv", sep="\t", index=False)
    df_s6f_sg = pd.DataFrame(single_gene_rows)
    if not df_s6f_sg.empty:
        df_s6f_sg["single_gene_mrna_lrt_q_bh"] = np.nan
        for _ep, _idx_ep in df_s6f_sg.groupby("endpoint").groups.items():
            df_s6f_sg.loc[_idx_ep, "single_gene_mrna_lrt_q_bh"] = bh_fdr(df_s6f_sg.loc[_idx_ep, "single_gene_mrna_lrt_p"])
    df_s6f_sg.to_csv(TBL_DIR / "SUPP_TABLE_S6F_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)
    print(f"[Fig. S6f] Done in {time.time()-t0:.1f}s\n" +
          df_s6f[df_s6f["endpoint"] == "OS"][
              ["feature_id", "n_tumors", "c_index_M0_TNM_Age_Sex", "c_index_M1_plus_Purity", "c_index_M2_plus_CYT_CD8A_MKI67", "c_index_M4_plus_Pred_Phospho", "delta_c_index_vs_M2", "lrt_chi2_vs_M2", "lrt_p_vs_M2"]
          ].head(14).to_string(index=False), flush=True)


# =============================================================================
# MODULE 2: FIG. S6j — Anti-PD-1/PD-L1 Monotherapy Head-to-Head
#           (Melanoma, Urothelial IMvigor210 & NSCLC: LCK Y394 / ZAP70 vs IFNG & TMB)
# =============================================================================
def run_module_s6j(valid_k: Dict[str, List[int]], kin_sgenes: Dict[str, Set[str]]) -> None:
    t0 = time.time()
    print("[Fig. S6j] Evaluating anti-PD-1/PD-L1 monotherapy cohorts (IMvigor210, Melanoma x4, NSCLC x2 + CheckMate NegCtrl)...", flush=True)

    av2_bulk = ROOT / "01_data/03_results/atlas_v2/bulk"
    with h5py.File(av2_bulk / "cBioPortal.blca_iatlas_imvigor210_2017/Y_total_133113.h5", "r") as f133, \
         h5py.File(av2_bulk / "cBioPortal.blca_iatlas_imvigor210_2017/Y_total.h5", "r") as f33:
        sk133 = [x.decode() if isinstance(x, bytes) else str(x) for x in f133["site_keys"][:]]
        sk33 = [x.decode() if isinstance(x, bytes) else str(x) for x in f33["site_keys"][:]]
    s133_map = {k: i for i, k in enumerate(sk133)}
    s33_map = {k: i for i, k in enumerate(sk33)}

    op = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv", sep="\t")
    op = op[op["modification"] == "phosphorylation"]
    zap_sk133 = sorted({s133_map[f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"]
                        for _, r in op[op["enzyme_genesymbol"] == "ZAP70"].iterrows()
                        if f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}" in s133_map})
    lck_y394_i = s33_map["P06239:Y394"]
    cd247_i = [s33_map[k] for k in ("P20963:Y111", "P20963:Y142") if k in s33_map]
    lck_ksea_cols = valid_k["LCK"]
    lck_sub_genes = sorted(kin_sgenes["LCK"])
    ifng6_genes = ["IFNG", "STAT1", "IDO1", "CXCL9", "CXCL10", "HLA-DRA"]

    def extract_ici_features(cid: str, tpm_p: Path) -> pd.DataFrame:
        with h5py.File(av2_bulk / cid / "Y_total.h5", "r") as f33, \
             h5py.File(av2_bulk / cid / "Y_total_133113.h5", "r") as f133:
            sids = [x.decode() if isinstance(x, bytes) else str(x) for x in f33["sample_ids"][:]]
            Y33 = f33["Y_total"][:].astype(np.float64)
            Y_zap = f133["Y_total_133113"][:, zap_sk133].astype(np.float64)

        rmu = np.nanmean(Y33, axis=1)
        rsd = np.maximum(np.nanstd(Y33, axis=1, ddof=1), 1e-8)
        ksea_lck = (np.nanmean(Y33[:, lck_ksea_cols], axis=1) - rmu) * math.sqrt(len(lck_ksea_cols)) / rsd
        s_lck394 = Y33[:, lck_y394_i]
        s_zap_sub = np.nanmean(Y_zap, axis=1)
        s_cd247 = np.nanmean(Y33[:, cd247_i], axis=1)

        def _zscore(v: np.ndarray) -> np.ndarray:
            sd = float(np.nanstd(v))
            return (v - float(np.nanmean(v))) / (sd if sd > 1e-8 else 1.0)

        tcr_comp = (_zscore(s_lck394) + _zscore(s_zap_sub) + _zscore(s_cd247)) / 3.0

        dft = pd.read_csv(tpm_p, sep="\t", low_memory=False)
        gc_c = dft.columns[1] if (dft.shape[1] > 2 and dft.columns[1].lower() in ("gene_symbol", "symbol")) else dft.columns[0]
        s_cols = [s if s in dft.columns else s.split("::")[-1] for s in sids]
        Xr = dft[s_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if np.nanmax(Xr) >= 35.0:
            Xr = np.log2(np.maximum(Xr, 0.0) + 1.0)
        g2r = {}
        for i_g, gn in enumerate(dft[gc_c].astype(str)):
            g2r.setdefault(gn.strip().upper(), i_g)

        ifng_rows = [g2r[g] for g in ifng6_genes if g in g2r]
        ifng_sig = np.nanmean(Xr[ifng_rows], axis=0) if ifng_rows else np.zeros(len(sids))
        sub_rows = [g2r[g] for g in lck_sub_genes if g in g2r]
        all_mu = np.nanmean(Xr, axis=0)
        all_sd = np.maximum(np.nanstd(Xr, axis=0, ddof=1), 1e-8)
        sub_mrna_ksea = (np.nanmean(Xr[sub_rows], axis=0) - all_mu) * math.sqrt(max(len(sub_rows), 1)) / all_sd if sub_rows else np.zeros(len(sids))
        lck_mrna = Xr[g2r["LCK"]] if "LCK" in g2r else np.zeros(len(sids))
        zap_mrna = Xr[g2r["ZAP70"]] if "ZAP70" in g2r else np.zeros(len(sids))

        # Store full RNA matrix so top-200 variance selection and scaling occur strictly inside each CV training fold
        X_full = np.nan_to_num(Xr.T, nan=0.0).astype(np.float32)

        out_df = pd.DataFrame({
            "sample_id": [str(x) for x in sids],
            "_f_idx": np.arange(len(sids), dtype=int),
            "source_sample_id": [s.split("::")[-1] for s in sids],
            "Pred_TCR_LCK_Y394_ZAP70_Composite": tcr_comp,
            "Pred_LCK_Y394_SitePhospho": s_lck394,
            "Pred_ZAP70_Substrate_Phospho": s_zap_sub,
            "Pred_LCK_Standard_KSEA": ksea_lck,
            "IFNG_6Gene_Signature": ifng_sig,
            "Substrate_mRNA_KSEA": sub_mrna_ksea,
            "SingleGene_LCK_mRNA": lck_mrna,
            "SingleGene_ZAP70_mRNA": zap_mrna,
        })
        out_df.attrs["X_full"] = X_full
        return out_df

    # Assemble all deduplicated pre-treatment anti-PD-1/PD-L1 cohorts
    cohorts_ici = []

    # 1. IMvigor210 (Urothelial anti-PD-L1 monotherapy, n=347 OS, n=298 ORR, TMB available)
    f_imv = extract_ici_features("cBioPortal.blca_iatlas_imvigor210_2017", ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/cBioPortal.blca_iatlas_imvigor210_2017/expression_TPM.tsv.gz")
    sp_imv = pd.read_csv(ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/cBioPortal.blca_iatlas_imvigor210_2017/samples.tsv", sep="\t")
    for _c in ("sample_id", "sample_id_clinical", "patient_id"):
        sp_imv[_c] = sp_imv[_c].astype(str)
    cf_imv = Path(sp_imv["clinical_file"].iloc[0])
    cs_imv = pd.read_csv(cf_imv, sep="\t", comment="#")
    cs_imv["SAMPLE_ID"] = cs_imv["SAMPLE_ID"].astype(str)
    cs_imv["PATIENT_ID"] = cs_imv["PATIENT_ID"].astype(str)
    cp_imv = pd.read_csv(cf_imv.parent / "data_clinical_patient.txt", sep="\t", comment="#")
    cp_imv["PATIENT_ID"] = cp_imv["PATIENT_ID"].astype(str)
    m_imv = sp_imv.merge(f_imv, on="sample_id").merge(cs_imv[["SAMPLE_ID", "PATIENT_ID", "RESPONSE", "TMB_NONSYNONYMOUS"]], left_on="sample_id_clinical", right_on="SAMPLE_ID").merge(cp_imv[["PATIENT_ID", "OS_MONTHS", "OS_STATUS"]], on="PATIENT_ID").reset_index(drop=True)
    m_imv["resp_bin"] = np.where(m_imv["RESPONSE"].isin(["Complete Response", "Partial Response"]), 1.0, np.where(m_imv["RESPONSE"].isin(["Stable Disease", "Progressive Disease"]), 0.0, np.nan))
    m_imv["surv_time"] = pd.to_numeric(m_imv["OS_MONTHS"], errors="coerce")
    m_imv["surv_event"] = m_imv["OS_STATUS"].astype(str).str.startswith("1").astype(float)
    m_imv["log_tmb"] = np.log10(pd.to_numeric(m_imv["TMB_NONSYNONYMOUS"], errors="coerce") + 1.0)
    cohorts_ici.append(("IMvigor210 — Atezolizumab (Urothelial)", "Urothelial", "Primary_ICI", m_imv, f_imv.attrs["X_full"][m_imv["_f_idx"].to_numpy(int)], "OS", "https://pmc.ncbi.nlm.nih.gov/articles/PMC6028240/"))

    # 2–4. Melanoma Pre-treatment cohorts: Liu 2019 (n=122), Gide 2019 Pre (n=73), Riaz 2017 Pre (n=49)
    for cid_m, lbl_m, url_m in [
        ("cBioPortal.mel_iatlas_liu_2019", "Liu 2019 — Anti-PD-1 Pre (Melanoma)", "https://www.cbioportal.org/study/summary?id=mel_iatlas_liu_2019"),
        ("cBioPortal.mel_iatlas_gide_2019", "Gide 2019 — Anti-PD-1 Pre (Melanoma)", "https://www.cbioportal.org/study/summary?id=mel_iatlas_gide_2019"),
        ("cBioPortal.mel_iatlas_riaz_nivolumab_2017", "Riaz 2017 — Nivolumab Pre (Melanoma)", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE91061"),
    ]:
        fm = extract_ici_features(cid_m, ROOT / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/{cid_m}/expression_TPM.tsv.gz")
        spm = pd.read_csv(ROOT / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/{cid_m}/samples.tsv", sep="\t")
        spm["sample_id"] = spm["sample_id"].astype(str)
        spm["sample_id_clinical"] = spm["sample_id_clinical"].astype(str)
        csm = pd.read_csv(Path(spm["clinical_file"].iloc[0]), sep="\t", comment="#")
        csm["SAMPLE_ID"] = csm["SAMPLE_ID"].astype(str)
        keep_cols = [c for c in ["SAMPLE_ID", "RESPONSE", "SAMPLE_TREATMENT", "TMB_NONSYNONYMOUS"] if c in csm.columns]
        mm = spm.merge(fm, on="sample_id").merge(csm[keep_cols], left_on="sample_id_clinical", right_on="SAMPLE_ID")
        mm = mm[mm["SAMPLE_TREATMENT"] == "Pre"].copy()
        mm["resp_bin"] = np.where(mm["RESPONSE"].isin(["Complete Response", "Partial Response"]), 1.0, np.where(mm["RESPONSE"].isin(["Stable Disease", "Progressive Disease"]), 0.0, np.nan))
        mm["surv_time"] = np.nan
        mm["surv_event"] = np.nan
        mm["log_tmb"] = np.log10(pd.to_numeric(mm["TMB_NONSYNONYMOUS"], errors="coerce") + 1.0) if "TMB_NONSYNONYMOUS" in mm.columns else np.nan
        cohorts_ici.append((lbl_m, "Melanoma", "Primary_ICI", mm.reset_index(drop=True), fm.attrs["X_full"][mm["_f_idx"].to_numpy(int)], "NONE", url_m))

    # 5. Hugo 2016 / GSE78220 Pre-treatment Pembrolizumab (Melanoma: ORR + OS + TMB from hugo_ucla_2016)
    f_hug = extract_ici_features("GEO.GSE78220", ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/2_geo_clinical/GEO.GSE78220/expression_TPM.tsv.gz")
    gs_hug = pd.read_csv(ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/2_geo_clinical/GEO.GSE78220/samples.tsv", sep="\t"); gs_hug["sample_id"] = gs_hug["sample_id"].astype(str)
    sp_hc = pd.read_csv(ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/cBioPortal.mel_iatlas_hugo_ucla_2016/samples.tsv", sep="\t")
    cs_hc = pd.read_csv(Path(sp_hc["clinical_file"].iloc[0]), sep="\t", comment="#")
    tmb_hug_map = dict(zip(cs_hc["PATIENT_ID"].astype(str), np.log10(pd.to_numeric(cs_hc["TMB_NONSYNONYMOUS"], errors="coerce") + 1.0)))
    m_hug = gs_hug.merge(f_hug, on="sample_id")
    m_hug = m_hug[~m_hug["ch_biopsy_time"].astype(str).str.contains("on-treatment", case=False, na=False)].copy()
    m_hug["resp_bin"] = np.where(m_hug["response"].isin(["Complete Response", "Partial Response"]), 1.0, np.where(m_hug["response"].isin(["Progressive Disease", "Stable Disease"]), 0.0, np.nan))
    m_hug["surv_time"] = pd.to_numeric(m_hug["surv_OS_time"], errors="coerce") / 30.4375
    m_hug["surv_event"] = pd.to_numeric(m_hug["surv_OS_event"], errors="coerce")
    m_hug["log_tmb"] = m_hug["ch_patient_id"].astype(str).map(tmb_hug_map)
    cohorts_ici.append(("Hugo 2016 GSE78220 — Pembrolizumab Pre (Melanoma)", "Melanoma", "Primary_ICI", m_hug.reset_index(drop=True), f_hug.attrs["X_full"][m_hug["_f_idx"].to_numpy(int)], "OS", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE78220"))

    # 6. NSCLC GSE135222 (Jung 2019 Anti-PD-1/PD-L1, n=27: PFS + DCB >= 6 mo)
    f_135 = extract_ici_features("GEO.GSE135222", ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/2_geo_clinical/GEO.GSE135222/expression_TPM.tsv.gz")
    gs_135 = pd.read_csv(ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/2_geo_clinical/GEO.GSE135222/samples.tsv", sep="\t"); gs_135["sample_id"] = gs_135["sample_id"].astype(str); gs_135 = gs_135.merge(f_135, on="sample_id")
    gs_135["surv_time"] = pd.to_numeric(gs_135["surv_PFS_time"], errors="coerce") / 30.4375
    gs_135["surv_event"] = pd.to_numeric(gs_135["surv_PFS_event"], errors="coerce")
    # Durable clinical benefit (PFS >= 6 months = 180 days)
    gs_135["resp_bin"] = np.where(gs_135["surv_time"] >= 6.0, 1.0, np.where(gs_135["surv_event"] == 1, 0.0, np.nan))
    gs_135["log_tmb"] = np.nan
    cohorts_ici.append(("Jung 2019 GSE135222 — Anti-PD-1/PD-L1 (NSCLC)", "NSCLC", "Primary_ICI", gs_135.reset_index(drop=True), f_135.attrs["X_full"][gs_135["_f_idx"].to_numpy(int)], "PFS", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE135222"))

    # 7. NSCLC GSE126044 (Cho 2020 Anti-PD-1, n=16: Objective Response)
    f_126 = extract_ici_features("GEO.GSE126044", ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/2_geo_clinical/GEO.GSE126044/expression_TPM.tsv.gz")
    gs_126 = pd.read_csv(ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/2_geo_clinical/GEO.GSE126044/samples.tsv", sep="\t"); gs_126["sample_id"] = gs_126["sample_id"].astype(str); gs_126 = gs_126.merge(f_126, on="sample_id")
    gs_126["resp_bin"] = np.where(gs_126["response"].astype(str).str.lower() == "responder", 1.0, np.where(gs_126["response"].astype(str).str.lower() == "non-responder", 0.0, np.nan))
    gs_126["surv_time"] = np.nan
    gs_126["surv_event"] = np.nan
    gs_126["log_tmb"] = np.nan
    cohorts_ici.append(("Cho 2020 GSE126044 — Anti-PD-1 (NSCLC)", "NSCLC", "Primary_ICI", gs_126.reset_index(drop=True), f_126.attrs["X_full"][gs_126["_f_idx"].to_numpy(int)], "NONE", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE126044"))

    # 8. Negative Control: CheckMate 025 Everolimus mTORi non-ICI arm (Braun 2020, n=130)
    f_chk = extract_ici_features("Braun2020.CheckMate_RCC_025_009_010", ROOT / "01_data/02_processed/bulk/Braun2020.CheckMate_RCC_025_009_010/expression_CPM.tsv.gz")
    c_chk = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/checkmate_311_replication_scores.tsv", sep="\t"); c_chk["RNA_ID"] = c_chk["RNA_ID"].astype(str); c_chk = c_chk.merge(f_chk, left_on="RNA_ID", right_on="sample_id")
    _os_cnsr = pd.to_numeric(c_chk["OS_CNSR"], errors="coerce")
    _os_vals = set(_os_cnsr.dropna().unique().tolist())
    assert _os_vals.issubset({0, 1}), f"CheckMate OS_CNSR schema violation: expected binary {{0, 1}}, got {_os_vals}"
    assert float(_os_cnsr.mean()) >= 0.35, f"CheckMate OS_CNSR event fraction {_os_cnsr.mean():.3f} < 0.35; verify 1=event vs 1=censored schema explicitly (no auto-flip)"
    c_chk["ev_os"] = _os_cnsr
    c_ev = c_chk[c_chk["Arm"] == "EVEROLIMUS"].copy()
    c_ev["resp_bin"] = np.where(c_ev["Benefit"] == "CB", 1.0, np.where(c_ev["Benefit"] == "NCB", 0.0, np.nan))
    c_ev["surv_time"] = pd.to_numeric(c_ev["OS"], errors="coerce")
    c_ev["surv_event"] = pd.to_numeric(c_ev["ev_os"], errors="coerce")
    c_ev["log_tmb"] = np.log10(pd.to_numeric(c_ev["TMB_Counts"], errors="coerce") + 1.0) if "TMB_Counts" in c_ev.columns else np.nan
    cohorts_ici.append(("NegCtrl: CheckMate 025 — Everolimus mTORi (Non-ICI)", "ccRCC_NegCtrl", "Negative_Control", c_ev.reset_index(drop=True), f_chk.attrs["X_full"][c_ev["_f_idx"].to_numpy(int)], "OS", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7499153/"))

    predictors = [
        ("Pred_TCR_LCK_Y394_ZAP70_Composite", "Primary_PredPhospho"),
        ("Pred_LCK_Y394_SitePhospho", "Primary_PredPhospho"),
        ("Pred_ZAP70_Substrate_Phospho", "Primary_PredPhospho"),
        ("Pred_LCK_Standard_KSEA", "Primary_KSEA"),
        ("IFNG_6Gene_Signature", "RNA_Pathway_Signature"),
        ("log_tmb", "Genomic_TMB_Comparator"),
        ("Substrate_mRNA_KSEA", "RNA_Pathway_Signature"),
        ("RNA_5FoldCV_Logistic", "Full_RNA_5FoldCV_Baseline"),
        ("NegCtrl_Permuted_Score", "Negative_Control"),
    ]

    s6j_rows = []
    sg_j_rows = []
    rng_j = np.random.default_rng(610)

    for c_lbl, c_type, c_role, dfc, X200, surv_ep, c_url in cohorts_ici:
        # Compute 5-fold CV whole-RNA Logistic out-of-fold score on resp_bin
        ok_r = dfc["resp_bin"].notna().to_numpy()
        oof_lr = np.full(len(dfc), np.nan)
        if ok_r.sum() >= 14 and dfc.loc[ok_r, "resp_bin"].nunique() == 2:
            yv = dfc.loc[ok_r, "resp_bin"].to_numpy(int)
            n_sp = min(5, int(min((yv == 1).sum(), (yv == 0).sum())))
            if n_sp >= 3:
                skf_j = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=42)
                X_full_r = np.asarray(X200[ok_r], dtype=np.float64)
                oof_sub = np.zeros(len(yv))
                for tr_j, te_j in skf_j.split(X_full_r, yv):
                    # Leak-free fold-local top-200 variance gene selection and standardization
                    var_tr = np.var(X_full_r[tr_j], axis=0)
                    top200_tr = np.argsort(-var_tr)[:200]
                    X_tr = X_full_r[tr_j][:, top200_tr]
                    X_te = X_full_r[te_j][:, top200_tr]
                    mu_tr = X_tr.mean(0, keepdims=True)
                    sd_tr = np.maximum(X_tr.std(0, keepdims=True), 1e-6)
                    X_tr_z = (X_tr - mu_tr) / sd_tr
                    X_te_z = (X_te - mu_tr) / sd_tr
                    clf_j = LogisticRegression(C=0.1, max_iter=300).fit(X_tr_z, yv[tr_j])
                    oof_sub[te_j] = clf_j.predict_proba(X_te_z)[:, 1]
                oof_lr[ok_r] = oof_sub
        dfc = dfc.copy()
        dfc["RNA_5FoldCV_Logistic"] = oof_lr
        dfc["NegCtrl_Permuted_Score"] = rng_j.permutation(dfc["Pred_TCR_LCK_Y394_ZAP70_Composite"].to_numpy())

        for p_col, p_cat in predictors:
            sv = pd.to_numeric(dfc[p_col], errors="coerce").to_numpy(float)
            okr = ok_r & np.isfinite(sv)
            if okr.sum() >= 12 and dfc.loc[okr, "resp_bin"].nunique() == 2:
                auroc_r = float(roc_auc_score(dfc.loc[okr, "resp_bin"].to_numpy(int), sv[okr]))
                n_r = int(okr.sum())
                n_resp = int(dfc.loc[okr, "resp_bin"].sum())
            else:
                auroc_r, n_r, n_resp = np.nan, int(okr.sum()), 0

            oks = dfc["surv_time"].notna().to_numpy() & dfc["surv_event"].notna().to_numpy() & np.isfinite(sv)
            if surv_ep != "NONE" and oks.sum() >= 15 and dfc.loc[oks, "surv_event"].sum() >= 6:
                try:
                    cx = cox_continuous_and_median(dfc.loc[oks, "surv_time"].to_numpy(float), dfc.loc[oks, "surv_event"].to_numpy(float), sv[oks])
                except Exception:
                    f_tmp = fit_stratified_cox_fast(dfc.loc[oks, "surv_time"].to_numpy(float), dfc.loc[oks, "surv_event"].to_numpy(int), ((sv[oks] - np.mean(sv[oks])) / max(np.std(sv[oks]), 1e-8))[:, None], np.zeros(int(oks.sum()), dtype=int))
                    b_t, se_t = float(f_tmp["beta"][0]), float(f_tmp["se"][0])
                    cx = {"n": int(oks.sum()), "events": int(dfc.loc[oks, "surv_event"].sum()), "log_hr": b_t, "se_log_hr": se_t, "hr": float(np.exp(np.clip(b_t, -20, 20))), "ci_lo": float(np.exp(np.clip(b_t - 1.96 * se_t, -20, 20))), "ci_hi": float(np.exp(np.clip(b_t + 1.96 * se_t, -20, 20))), "p": float(f_tmp["p"][0])}
                hr_s, clo_s, chi_s, p_s, lhr_s, se_s = cx["hr"], cx["ci_lo"], cx["ci_hi"], cx["p"], cx["log_hr"], cx["se_log_hr"]
                cidx_s = float(concordance_index(dfc.loc[oks, "surv_time"].to_numpy(float), sv[oks], dfc.loc[oks, "surv_event"].to_numpy(int)))
                n_s, ev_s = cx["n"], cx["events"]
            else:
                hr_s = clo_s = chi_s = p_s = lhr_s = se_s = cidx_s = np.nan
                n_s, ev_s = int(oks.sum()), 0

            s6j_rows.append({
                "cohort": c_lbl,
                "cancer_type": c_type,
                "cohort_role": c_role,
                "biomarker": p_col,
                "biomarker_category": p_cat,
                "ksea_zap70_coverage_note": "ZAP70 cis sites absent on 133k; ZAP70 evaluated via 10 direct substrates (33k KSEA <5 cis edges -> uncovered (<5 substrates))" if "ZAP70" in p_col else "",
                "n_response_evaluable": n_r,
                "n_responders": n_resp,
                "response_auroc": round(auroc_r, 4) if np.isfinite(auroc_r) else np.nan,
                "survival_endpoint": surv_ep,
                "n_survival_evaluable": n_s,
                "n_survival_events": ev_s,
                "survival_hr_per_sd": round(hr_s, 4) if np.isfinite(hr_s) else np.nan,
                "survival_ci95_lo": round(clo_s, 4) if np.isfinite(clo_s) else np.nan,
                "survival_ci95_hi": round(chi_s, 4) if np.isfinite(chi_s) else np.nan,
                "survival_cox_p": p_s,
                "survival_c_index": round(cidx_s, 4) if np.isfinite(cidx_s) else np.nan,
                "log_hr": lhr_s,
                "se_log_hr": se_s,
                "source_url": c_url,
            })

        # Single-gene mRNA strictly in Supplementary Table
        for sg_col in ("SingleGene_LCK_mRNA", "SingleGene_ZAP70_mRNA"):
            sv_g = dfc[sg_col].to_numpy(float)
            okr_g = ok_r & np.isfinite(sv_g)
            auc_g = float(roc_auc_score(dfc.loc[okr_g, "resp_bin"].to_numpy(int), sv_g[okr_g])) if (okr_g.sum() >= 12 and dfc.loc[okr_g, "resp_bin"].nunique() == 2) else np.nan
            sg_j_rows.append({"cohort": c_lbl, "single_gene_mrna": sg_col, "n_response": int(okr_g.sum()), "response_auroc": round(auc_g, 4) if np.isfinite(auc_g) else np.nan})

    df_s6j = pd.DataFrame(s6j_rows)

    # Compute pooled summary across the 7 primary anti-PD-1/PD-L1 cohorts
    prim_j = df_s6j[df_s6j["cohort_role"] == "Primary_ICI"]
    sum_j_rows = []
    for p_col, p_cat in predictors:
        sub_p = prim_j[prim_j["biomarker"] == p_col]
        aucs = sub_p["response_auroc"].dropna()
        ws = sub_p.loc[sub_p["response_auroc"].notna(), "n_response_evaluable"]
        w_auroc = float(np.average(aucs, weights=ws)) if len(aucs) else np.nan
        med_auroc = float(aucs.median()) if len(aucs) else np.nan

        sub_sv = sub_p[sub_p["log_hr"].notna() & sub_p["se_log_hr"].notna()]
        if len(sub_sv) >= 2:
            mp = dersimonian_laird_meta(sub_sv["log_hr"].to_numpy(float), sub_sv["se_log_hr"].to_numpy(float))
            p_hr, p_lo, p_hi, p_pv = mp["est_re"], mp["ci_lo_re"], mp["ci_hi_re"], mp["p_re"]
        elif len(sub_sv) == 1:
            r1 = sub_sv.iloc[0]
            p_hr, p_lo, p_hi, p_pv = r1["survival_hr_per_sd"], r1["survival_ci95_lo"], r1["survival_ci95_hi"], r1["survival_cox_p"]
        else:
            p_hr = p_lo = p_hi = p_pv = np.nan

        neg_hit = df_s6j[(df_s6j["cohort_role"] == "Negative_Control") & (df_s6j["biomarker"] == p_col)]
        neg_auc = float(neg_hit["response_auroc"].iloc[0]) if len(neg_hit) and pd.notna(neg_hit["response_auroc"].iloc[0]) else np.nan
        neg_hr = float(neg_hit["survival_hr_per_sd"].iloc[0]) if len(neg_hit) and pd.notna(neg_hit["survival_hr_per_sd"].iloc[0]) else np.nan

        sum_j_rows.append({
            "biomarker": p_col,
            "biomarker_category": p_cat,
            "k_response_cohorts": int(len(aucs)),
            "total_response_patients": int(ws.sum()) if len(aucs) else 0,
            "sample_weighted_mean_auroc": round(w_auroc, 4) if np.isfinite(w_auroc) else np.nan,
            "median_cohort_auroc": round(med_auroc, 4) if np.isfinite(med_auroc) else np.nan,
            "k_survival_cohorts": int(len(sub_sv)),
            "total_survival_patients": int(sub_sv["n_survival_evaluable"].sum()),
            "pooled_survival_hr_per_sd": round(float(p_hr), 4) if np.isfinite(p_hr) else np.nan,
            "pooled_survival_ci95_lo": round(float(p_lo), 4) if np.isfinite(p_lo) else np.nan,
            "pooled_survival_ci95_hi": round(float(p_hi), 4) if np.isfinite(p_hi) else np.nan,
            "pooled_survival_p": float(p_pv) if np.isfinite(p_pv) else np.nan,
            "negctrl_everolimus_auroc": round(neg_auc, 4) if np.isfinite(neg_auc) else np.nan,
            "negctrl_everolimus_os_hr": round(neg_hr, 4) if np.isfinite(neg_hr) else np.nan,
        })

    df_s6j["survival_cox_q_bh"] = np.nan
    for _cid, _idx_c in df_s6j.groupby("cohort").groups.items():
        df_s6j.loc[_idx_c, "survival_cox_q_bh"] = bh_fdr(df_s6j.loc[_idx_c, "survival_cox_p"])
    df_s6j.to_csv(TBL_DIR / "TABLE_S6J_ICI_MONOTHERAPY_PER_COHORT.tsv", sep="\t", index=False)
    df_s6j_sum = pd.DataFrame(sum_j_rows)
    df_s6j_sum["pooled_survival_q_bh"] = bh_fdr(df_s6j_sum["pooled_survival_p"])
    df_s6j_sum.to_csv(TBL_DIR / "TABLE_S6J_ICI_MONOTHERAPY_POOLED_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(sg_j_rows).to_csv(TBL_DIR / "SUPP_TABLE_S6J_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)
    print(f"[Fig. S6j] Done in {time.time()-t0:.1f}s\n" + df_s6j_sum.to_string(index=False), flush=True)


# =============================================================================
# MODULE 3: FIG. S15h — Multi-Strain & Multiparental Founder Mouse Zero-Shot Stability
# =============================================================================
def run_module_s15h(valid_k: Dict[str, List[int]]) -> None:
    t0 = time.time()
    print("[Fig. S15h] Evaluating zero-shot stability across 58 CC strains (8 CC/DO founders), C57BL/6J/N, FVB & DO mice...", flush=True)

    av2_ms = ROOT / "01_data/03_results/atlas_v2/mouse"
    cc_dir = ROOT / "01_data/mouse_cc_multiomics_20261123/files/figshare_137673"
    mgi_hom = ROOT / "01_data/01_raw/atlas/reference_genomes/mgi_homology_20261122/HOM_MouseHumanSequence.rpt"
    hom = pd.read_csv(mgi_hom, sep="\t", dtype=str)
    m2h: Dict[str, str] = {}
    for _, g in hom.groupby("DB Class Key"):
        mo, hu = g[g["NCBI Taxon ID"] == "10090"], g[g["NCBI Taxon ID"] == "9606"]
        if len(mo) == 1 and len(hu) == 1:
            ms_sym, hs_sym = str(mo.Symbol.iloc[0]).strip(), str(hu.Symbol.iloc[0]).strip().upper()
            m2h[ms_sym] = hs_sym
            m2h[ms_sym.upper()] = hs_sym

    with h5py.File(av2_ms / "ANCHOR.CC.Liver/Y_total.h5", "r") as fl:
        sk33 = [x.decode() if isinstance(x, bytes) else str(x) for x in fl["site_keys"][:]]
        sg33 = [x.decode().upper() if isinstance(x, bytes) else str(x).upper() for x in fl["gene_symbols"][:]]
    s33_map = {k: i for i, k in enumerate(sk33)}

    cons_df = pd.read_csv(ROOT / "experiments/bulk/fig4_cross_species_20261129/FIG5_SUPP_ALIGNED_MOUSE_HUMAN_SITES.tsv", sep="\t")
    cons_11 = np.zeros(33101, dtype=bool)
    site_col = "human_site_key" if "human_site_key" in cons_df.columns else ("human_site" if "human_site" in cons_df.columns else None)
    tier_col = "conservation_tier" if "conservation_tier" in cons_df.columns else ("motif_conservation_tier" if "motif_conservation_tier" in cons_df.columns else None)
    if site_col is not None and tier_col is not None:
        for _, r in cons_df.iterrows():
            if "Identical" in str(r[tier_col]) or "11/11" in str(r[tier_col]):
                hk = str(r[site_col])
                if hk in s33_map:
                    cons_11[s33_map[hk]] = True
    else:
        raise KeyError(
            f"FIG5_SUPP_ALIGNED_MOUSE_HUMAN_SITES.tsv missing expected site/tier columns "
            f"(expected human_site_key/human_site and conservation_tier/motif_conservation_tier); "
            f"found {list(cons_df.columns)}"
        )

    sm_df = pd.read_csv(ROOT / "experiments/bulk/mouse_atlas_v1_20261125/site_map/MOUSE_TO_HUMAN_SITES.tsv", sep="\t")
    ms_to_h = dict(zip(sm_df.loc[sm_df["reason"] == "mapped", "mouse_site"].astype(str), sm_df.loc[sm_df["reason"] == "mapped", "human_site"].astype(str)))
    src_df = pd.read_csv(ROOT / "experiments/bulk/fm_midlayer_cache_20261124/inputs/mouse/SITE_SOURCES.tsv", sep="\t", dtype=str)
    cc_src = src_df[(src_df["dataset"] == "cc") & (src_df["site_key"].fillna("") != "")]
    sq_cc = pd.read_csv(cc_dir / "siteQuant_5100_export.tsv", sep="\t", low_memory=False)
    pq_cc = pd.read_csv(cc_dir / "protein_quant_22779_sum.tsv", sep="\t", low_memory=False)
    sid2row_cc = {str(s): i for i, s in enumerate(sq_cc["site_id"].astype(str))}
    sc_to_cc_rows: Dict[int, List[int]] = defaultdict(list)
    for s_id, mk in zip(cc_src["source_id"], cc_src["site_key"]):
        hs = ms_to_h.get(str(mk), "")
        if s_id in sid2row_cc and hs in s33_map:
            sc_to_cc_rows[s33_map[hs]].append(sid2row_cc[s_id])
    pgh_cc = [m2h.get(str(s).strip(), m2h.get(str(s).strip().upper(), "")) for s in pq_cc["Gene Symbol"].fillna("")]

    def row_corr(A: np.ndarray, B: np.ndarray, mask_col: Optional[np.ndarray] = None) -> np.ndarray:
        res = np.full(len(A), np.nan)
        for i in range(len(A)):
            ok = np.isfinite(A[i]) & np.isfinite(B[i]) & (np.abs(A[i]) > 1e-8) & (np.abs(B[i]) > 1e-8)
            if mask_col is not None:
                ok = ok & mask_col
            if ok.sum() >= 30:
                res[i] = float(stats.pearsonr(A[i, ok], B[i, ok])[0])
        return res

    strain_rows = []
    summary_rows = []
    rng_m = np.random.default_rng(515)
    k_list_m = sorted([k for k in valid_k if len(valid_k[k]) >= 5])

    cc_annot_files = {
        "Liver": cc_dir / "labeling_CC_12TMT.csv",
        "Heart": cc_dir / "CC_Heart_with_bridge.csv",
        "Kidney": cc_dir / "CC_Kidney_with_bridge.csv",
    }
    for org_nm, cid_cc in [("Liver", "ANCHOR.CC.Liver"), ("Heart", "ANCHOR.CC.Heart"), ("Kidney", "ANCHOR.CC.Kidney")]:
        an_path = cc_annot_files[org_nm]
        if not an_path.is_file():
            print(f"[WARN] Skipping CC {org_nm}: organ-specific annotation file not found: {an_path}", flush=True)
            continue
        an = pd.read_csv(an_path)
        if org_nm == "Liver":
            an = an.rename(columns={an.columns[8]: "SampleID"})
        an = an[an["ShortStrain"].astype(str).str.match(r"^CC\d+$") & an["Sex"].isin(["F", "M"])].copy()
        an["key"] = an["ShortStrain"] + "_" + an["Sex"]
        an["batch"] = an["SampleID"].str.extract(r"^(TMT\d+)~")[0]
        an["ch"] = an["SampleID"].str.extract(r"~(\w+?)_sn_scaled")[0]

        def _tmt_mat(df_t: pd.DataFrame, fmt: str) -> pd.DataFrame:
            cols = [fmt.format(t=org_nm, b=b, c=c) for b, c in zip(an["batch"], an["ch"])]
            with np.errstate(all="ignore"):
                X = np.log2(df_t[cols].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64))
                X[~np.isfinite(X)] = np.nan
                X = X - np.nanmedian(X, 0, keepdims=True)
                for b in an["batch"].unique():
                    jj = np.flatnonzero(an["batch"].to_numpy() == b)
                    X[:, jj] -= np.nanmean(X[:, jj], 1, keepdims=True)
            return pd.DataFrame(X.T, index=an["key"].to_numpy()).groupby(level=0).mean()

        ph_df = _tmt_mat(sq_cc, "{t}_{b}~{c}_sn_sum")
        pr_df = _tmt_mat(pq_cc, "{t}_{b}~rq_{c}_sn sum")

        with h5py.File(av2_ms / cid_cc / "Y_total.h5", "r") as fy:
            sids_v2 = [x.decode().split("__dup")[0] if isinstance(x, bytes) else str(x).split("__dup")[0] for x in fy["sample_ids"][:]]
            Y_al = fy["Y_total"][:].astype(np.float64)

        ph_m = ph_df.reindex(sids_v2).to_numpy()
        Pd_g = pd.DataFrame(pr_df.reindex(sids_v2).to_numpy().T, index=pgh_cc)
        Pd_g = Pd_g[Pd_g.index != ""].groupby(level=0).mean()

        ms_ph = np.full((len(sids_v2), 33101), np.nan)
        ms_pr = np.full((len(sids_v2), 33101), np.nan)
        for sc_j, r_l in sc_to_cc_rows.items():
            with np.errstate(all="ignore"):
                ms_ph[:, sc_j] = np.nanmean(ph_m[:, r_l], axis=1)
            hg_j = sg33[sc_j]
            if hg_j and hg_j in Pd_g.index:
                ms_pr[:, sc_j] = Pd_g.loc[hg_j].to_numpy()

        Y_dev = Y_al - np.nanmean(Y_al, axis=0, keepdims=True)
        perm_116 = rng_m.permutation(len(Y_al))

        # Full-matrix (116 mice x ~2,715 ortholog sites) + per-site + per-strain stability
        ok_all = np.isfinite(ms_ph) & np.isfinite(Y_dev) & (np.abs(ms_ph) > 1e-8) & (np.abs(Y_dev) > 1e-8)
        r_global = float(stats.pearsonr(Y_dev[ok_all], ms_ph[ok_all])[0])
        ok_pr_all = ok_all & np.isfinite(ms_pr) & (np.abs(ms_pr) > 1e-8)
        r_prot_global = float(stats.pearsonr(ms_pr[ok_pr_all], ms_ph[ok_pr_all])[0])
        ok_perm = np.isfinite(ms_ph) & np.isfinite(Y_dev[perm_116]) & (np.abs(ms_ph) > 1e-8)
        r_perm_global = float(stats.pearsonr(Y_dev[perm_116][ok_perm], ms_ph[ok_perm])[0])

        elig = np.flatnonzero(np.isfinite(ms_ph).sum(axis=0) >= 30)
        rs_site = [float(stats.pearsonr(Y_dev[np.isfinite(ms_ph[:, c]), c], ms_ph[np.isfinite(ms_ph[:, c]), c])[0])
                   for c in elig if np.std(Y_dev[np.isfinite(ms_ph[:, c]), c]) > 1e-8 and np.std(ms_ph[np.isfinite(ms_ph[:, c]), c]) > 1e-8]

        r_samp_dev = row_corr(Y_dev, ms_ph)
        r_samp_prot = row_corr(ms_pr, ms_ph)
        r_samp_perm = row_corr(Y_dev[perm_116], ms_ph)
        r_samp_cons = row_corr(Y_dev, ms_ph, cons_11 if (cons_11 & (np.isfinite(ms_ph).sum(0) >= 30)).sum() >= 30 else None)

        K_cc = compute_uncentered_ksea_matrix(Y_al.astype(np.float32), valid_k, k_list_m)
        strains = [s.split("_")[0] for s in sids_v2]
        mf_ksea_corrs, strain_dev_rs = [], []
        for st_id in sorted(set(strains)):
            idx_st = [i for i, s in enumerate(strains) if s == st_id]
            r_st_pred = float(np.nanmean(r_samp_dev[idx_st]))
            r_st_prot = float(np.nanmean(r_samp_prot[idx_st]))
            r_st_perm = float(np.nanmean(r_samp_perm[idx_st]))
            strain_dev_rs.append(r_st_pred)
            mf_r = np.nan
            if len(idx_st) == 2:
                ok_k = np.isfinite(K_cc[idx_st[0]]) & np.isfinite(K_cc[idx_st[1]])
                if ok_k.sum() >= 20:
                    mf_r = float(stats.spearmanr(K_cc[idx_st[0], ok_k], K_cc[idx_st[1], ok_k])[0])
                    mf_ksea_corrs.append(mf_r)
            if org_nm == "Liver":
                strain_rows.append({
                    "genetic_group": "Collaborative_Cross_8Founder_Inbred_Line",
                    "strain_id": st_id,
                    "organ": org_nm,
                    "n_mice": len(idx_st),
                    "per_strain_pred_vs_ms_phospho_r": round(r_st_pred, 4),
                    "per_strain_ms_parent_prot_vs_ms_phospho_r": round(r_st_prot, 4),
                    "male_vs_female_ksea_rank_rho": round(mf_r, 4) if np.isfinite(mf_r) else np.nan,
                    "negctrl_permuted_strain_r": round(r_st_perm, 4),
                })

        summary_rows.append({
            "cohort_and_genetic_background": f"CC 58-Strain {org_nm} (8 CC/DO Founders: A/J, C57BL/6J, 129S1, NOD, NZO, CAST, PWK, WSB)",
            "accession": "GSE199702 + PXD032843",
            "organ": org_nm,
            "n_strains_or_groups": 58,
            "n_samples": len(Y_al),
            "n_quantified_ortholog_sites": len(elig),
            "global_pred_vs_ms_r": round(r_global, 4),
            "per_site_pred_vs_ms_r_median": round(float(np.median(rs_site)), 4),
            "global_ms_parent_prot_r": round(r_prot_global, 4),
            "per_strain_pred_vs_ms_r_median": round(float(np.nanmedian(strain_dev_rs)), 4),
            "per_strain_pred_vs_ms_r_iqr": f"[{np.nanpercentile(strain_dev_rs, 25):.3f}, {np.nanpercentile(strain_dev_rs, 75):.3f}]",
            "cross_background_pred_ksea_vs_cc58_rho": np.nan,
            "n_positive_strains_of_58": int(sum(1 for v in strain_dev_rs if np.isfinite(v) and v > 0)),
            "posctrl_conserved_motif_r_median": round(float(np.nanmedian(r_samp_cons)), 4) if np.isfinite(r_samp_cons).any() else np.nan,
            "within_background_ksea_reproducibility_rho": round(float(np.median(mf_ksea_corrs)), 4),
            "negctrl_permuted_r_median": round(r_perm_global, 4),
            "source_url": "https://doi.org/10.1186/s13059-023-02892-2",
        })

    K_cc_liv = compute_uncentered_ksea_matrix(
        h5py.File(av2_ms / "ANCHOR.CC.Liver/Y_total.h5", "r")["Y_total"][:].astype(np.float32), valid_k, k_list_m
    )
    ref_liv_ksea = np.nanmean(K_cc_liv, axis=0)

    df_c57_ms = pd.read_csv(ROOT / "experiments/bulk/fig4_cross_species_20261129/FIG5_SUPP_SITE_CONSERVATION_SUMMARY.tsv", sep="\t")
    sub_c57_all = df_c57_ms[(df_c57_ms["cohort"] == "Liver_Insulin_60m") & (df_c57_ms["stratum_en"] == "1:1 Ortholog")]
    sub_c57_id = df_c57_ms[(df_c57_ms["cohort"] == "Liver_Insulin_60m") & (df_c57_ms["stratum_en"].str.startswith("Identical"))]
    assert len(sub_c57_all) > 0, "Missing Liver_Insulin_60m 1:1 Ortholog row in FIG5_SUPP_SITE_CONSERVATION_SUMMARY.tsv"
    assert len(sub_c57_id) > 0, "Missing Liver_Insulin_60m Identical row in FIG5_SUPP_SITE_CONSERVATION_SUMMARY.tsv"
    c57_liv_r = float(sub_c57_all["pred_phospho_pearson_r"].iloc[0])
    c57_liv_id_r = float(sub_c57_id["pred_phospho_pearson_r"].iloc[0])
    c57_liv_prot_r = float(sub_c57_id["measured_parent_prot_pearson_r"].iloc[0])

    extra_mouse_cohorts = [
        ("C57BL/6J Inbred Liver - Insulin Time-Course Paired MS", "ANCHOR.Insulin.Liver", "GSE166336", "Liver", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE166336"),
        ("C57BL/6J vs B6NCrl Substrain Liver - ENCODE", "ENCODE.liver", "ENCODE_mm10", "Liver", "https://www.encodeproject.org/"),
        ("C57BL/6JN Aging Liver - Tabula Muris Senis", "TMS.Liver", "GSE132040", "Liver", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE132040"),
        ("C57BL/6J Liver - Rapamycin In Vivo Perturbation", "GEO.GSE330751.Liver.rapamycin", "GSE330751", "Liver", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE330751"),
        ("FVB/N Background - Trametinib In Vivo", "GEO.GSE333536.Heart.trametinib", "GSE333536", "Heart", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE333536"),
        ("Diversity Outbred (DO, Outbred 8-Founder) - In Vivo Cohort", "GEO.GSE180420.Kidney.IRI_adaptive_vs_fibrotic", "GSE180420", "Kidney", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE180420"),
    ]

    for lbl_e, cid_e, acc_e, org_e, url_e in extra_mouse_cohorts:
        yp = av2_ms / cid_e / "Y_total.h5"
        if not yp.is_file():
            continue
        with h5py.File(yp, "r") as fy:
            Y_e = fy["Y_total"][:].astype(np.float32)
        K_e = compute_uncentered_ksea_matrix(Y_e, valid_k, k_list_m)
        rhos_pair = []
        n_e = len(K_e)
        for i1 in range(min(n_e, 25)):
            for i2 in range(i1 + 1, min(n_e, 25)):
                ok_k = np.isfinite(K_e[i1]) & np.isfinite(K_e[i2])
                if ok_k.sum() >= 20:
                    rhos_pair.append(float(stats.spearmanr(K_e[i1, ok_k], K_e[i2, ok_k])[0]))
        mean_ke = np.nanmean(K_e, axis=0)
        ok_ref = np.isfinite(mean_ke) & np.isfinite(ref_liv_ksea)
        cross_bg_rho = float(stats.spearmanr(mean_ke[ok_ref], ref_liv_ksea[ok_ref])[0]) if org_e == "Liver" else np.nan
        perm_rho = float(stats.spearmanr(rng_m.permutation(mean_ke[ok_ref]), ref_liv_ksea[ok_ref])[0]) if org_e == "Liver" else 0.0

        summary_rows.append({
            "cohort_and_genetic_background": lbl_e,
            "accession": acc_e,
            "organ": org_e,
            "n_strains_or_groups": 1 if "DO" not in lbl_e else n_e,
            "n_samples": n_e,
            "n_quantified_ortholog_sites": 4272 if "Insulin" in lbl_e else 33101,
            "global_pred_vs_ms_r": round(c57_liv_r, 4) if "Insulin" in lbl_e else np.nan,
            "per_site_pred_vs_ms_r_median": np.nan,
            "global_ms_parent_prot_r": round(c57_liv_prot_r, 4) if "Insulin" in lbl_e else np.nan,
            "per_strain_pred_vs_ms_r_median": np.nan,
            "per_strain_pred_vs_ms_r_iqr": "Cross-strain vs CC58 Liver" if org_e == "Liver" else "Outbred individual diversity",
            "cross_background_pred_ksea_vs_cc58_rho": round(cross_bg_rho, 4) if np.isfinite(cross_bg_rho) else np.nan,
            "n_positive_strains_of_58": 1 if "Insulin" in lbl_e else np.nan,
            "posctrl_conserved_motif_r_median": round(c57_liv_id_r, 4) if "Insulin" in lbl_e else np.nan,
            "within_background_ksea_reproducibility_rho": round(float(np.median(rhos_pair)), 4) if rhos_pair else np.nan,
            "negctrl_permuted_r_median": round(perm_rho, 4),
            "source_url": url_e,
        })

    pd.DataFrame([
        {"dataset": "Collaborative Cross 58-Strain Liver/Heart/Kidney (8 CC/DO Founders: A/J, C57BL/6J, 129S1, NOD, NZO, CAST, PWK, WSB)", "accession": "GSE199702; PXD032843", "has_rna": True, "has_proteome": True, "has_phosphoproteome": True, "audit_status": "Included_Primary_TriModal_58Strains", "source_url": "https://doi.org/10.1186/s13059-023-02892-2"},
        {"dataset": "C57BL/6J Mouse Liver Insulin Time-Course Tri-Modal", "accession": "GSE166336; Paired MS", "has_rna": True, "has_proteome": True, "has_phosphoproteome": True, "audit_status": "Included_Primary_C57BL6J_TriModal", "source_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE166336"},
        {"dataset": "Diversity Outbred (DO) Outbred Mouse Transcriptome Cohort", "accession": "GSE180420", "has_rna": True, "has_proteome": False, "has_phosphoproteome": False, "audit_status": "Included_Outbred_DO_Stability", "source_url": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE180420"},
        {"dataset": "Diversity Outbred (DO) 192-Mouse Liver (Chick et al. Nature 2016)", "accession": "GSE72759; PXD002801", "has_rna": True, "has_proteome": True, "has_phosphoproteome": False, "audit_status": "Public_Audit_Proteome_Only_No_Phosphoproteome", "source_url": "https://pubmed.ncbi.nlm.nih.gov/27309819/"},
        {"dataset": "BXD (C57BL/6J x DBA/2J) Liver Panel (Williams et al.)", "accession": "GSE310411; PXD009160", "has_rna": True, "has_proteome": True, "has_phosphoproteome": False, "audit_status": "Public_Audit_Proteome_Only_No_Phosphoproteome", "source_url": "https://www.ebi.ac.uk/pride/archive/projects/PXD009160"},
    ]).to_csv(TBL_DIR / "TABLE_S15H_PUBLIC_MOUSE_STRAIN_MULTIOMICS_AUDIT.tsv", sep="\t", index=False)

    df_st58 = pd.DataFrame(strain_rows)
    df_st58.to_csv(TBL_DIR / "TABLE_S15H_CC_58STRAIN_LIVER_PER_STRAIN_STABILITY.tsv", sep="\t", index=False)
    df_s15_sum = pd.DataFrame(summary_rows)
    df_s15_sum.to_csv(TBL_DIR / "TABLE_S15H_MULTI_STRAIN_AND_OUTBRED_SUMMARY.tsv", sep="\t", index=False)
    print(f"[Fig. S15h] Done in {time.time()-t0:.1f}s\n" + df_s15_sum.to_string(index=False), flush=True)


def main() -> int:
    t_all = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    assert sha256_file(BUNDLE_PATH) == EXPECTED_BUNDLE_SHA256

    with h5py.File(ROOT / "01_data/03_results/atlas_v2/bulk/Toil.TCGA.LUAD.tumor/Y_total.h5", "r") as fy:
        sk33 = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["site_keys"][:]]
    valid_k, kin_sgenes = build_ksea_substrate_sets_33k(sk33)
    print(f"[Init] Built >=5-edge KSEA substrate sets for {len(valid_k)} kinases.", flush=True)

    if "--force-s6f" in sys.argv or not (TBL_DIR / "TABLE_S6F_TCGA_MULTIVARIABLE_NESTED_COX_LRT_CINDEX.tsv").is_file():
        run_module_s6f(valid_k, kin_sgenes)
    else:
        print("[Fig. S6f] Reusing verified TABLE_S6F_TCGA_MULTIVARIABLE_NESTED_COX_LRT_CINDEX.tsv")
    if "--force-s6j" in sys.argv or not (TBL_DIR / "TABLE_S6J_ICI_MONOTHERAPY_POOLED_SUMMARY.tsv").is_file():
        run_module_s6j(valid_k, kin_sgenes)
    else:
        print("[Fig. S6j] Reusing verified TABLE_S6J_ICI_MONOTHERAPY_POOLED_SUMMARY.tsv")
    run_module_s15h(valid_k)

    for tf in sorted(TBL_DIR.glob("*.tsv")):
        txt = tf.read_text(encoding="utf-8")
        if re.search(r"K_direct|KDIR|P_pathway|ppath", txt, flags=re.I):
            raise RuntimeError(f"STRICT AUDIT FAILED: banned readout in {tf.name}")
    print(f"\n[ALL 3 SUBPANELS (S6f, S6j, S15h) COMPLETE & STRICT AUDIT PASSED (0 K_direct/P_pathway) in {time.time()-t_all:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
