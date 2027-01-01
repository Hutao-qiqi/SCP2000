#!/usr/bin/env python3
"""Quantifies somatic driver-associated, mRNA-silent kinase signaling reprogramming across TCGA primary tumors and validates predictions against CPTAC clinical phosphoproteomics, DepMap gene essentiality, GDSC2 drug sensitivity, and BeatAML ex-vivo patient response cohorts. This analysis evaluates whether post-translational signaling inference captures functional oncogenic rewiring while suppressing ectopic false positives across cancer lineages."""
from __future__ import annotations
import os
import sys
from pathlib import Path
def _scp2000_raw_cohorts_root() -> Path:
    _shared_dir = str(Path(__file__).resolve().parent)
    if _shared_dir not in sys.path:
        sys.path.insert(0, _shared_dir)
    from paths import get_raw_cohorts_root
    return get_raw_cohorts_root(allow_missing=True)

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path

def _scp2000_interm_path(_base_ws: Path, _def_pref: str, _sub: str) -> Path:
    _ir = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if _ir:
        _ip = Path(os.path.expandvars(_ir)).expanduser()
        for _c in (_ip / _sub, _ip / _def_pref / _sub):
            if _c.exists():
                return _c
    for _c in (Path(_base_ws) / _def_pref / _sub, Path(_base_ws) / _sub):
        if _c.exists():
            return _c
    return (Path(os.path.expandvars(_ir)).expanduser() / _sub) if _ir else (Path(_base_ws) / _def_pref / _sub)
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
import torch

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str((Path(__file__).resolve().parents[2] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[2] / "src")),
    str(CODE_ROOT),
    str(WS / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared_program import curriculum as C
from shared_program.phase24_sc_drug_and_rtk import build_official_hgnc_to_enzyme_index
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_v2_final_release_eval import (
    build_cptac_split_priors_dp_gids,
    load_frozen_v2_bundle,
)
import run_m12_context_conditioning as M12
import fig3_pathway_baselines as FPB

DEFAULT_BUNDLE = WS / "weights/scp2000_frozen_ensemble.pt"
DEFAULT_OUT = WS / "experiments/bulk/scp2000_release/v2_fig3_fig4_biology_20261128/fig3_results"

TCGA_NAME_TO_CODE: Dict[str, str] = {
    "Adrenocortical Cancer": "ACC",
    "Bladder Urothelial Carcinoma": "BLCA",
    "Breast Invasive Carcinoma": "BRCA",
    "Cervical & Endocervical Cancer": "CESC",
    "Cholangiocarcinoma": "CHOL",
    "Colon Adenocarcinoma": "COAD",
    "Diffuse Large B-Cell Lymphoma": "DLBC",
    "Esophageal Carcinoma": "ESCA",
    "Glioblastoma Multiforme": "GBM",
    "Head & Neck Squamous Cell Carcinoma": "HNSC",
    "Kidney Chromophobe": "KICH",
    "Kidney Clear Cell Carcinoma": "KIRC",
    "Kidney Papillary Cell Carcinoma": "KIRP",
    "Acute Myeloid Leukemia": "LAML",
    "Brain Lower Grade Glioma": "LGG",
    "Liver Hepatocellular Carcinoma": "LIHC",
    "Lung Adenocarcinoma": "LUAD",
    "Lung Squamous Cell Carcinoma": "LUSC",
    "Mesothelioma": "MESO",
    "Ovarian Serous Cystadenocarcinoma": "OV",
    "Pancreatic Adenocarcinoma": "PAAD",
    "Pheochromocytoma & Paraganglioma": "PCPG",
    "Prostate Adenocarcinoma": "PRAD",
    "Rectum Adenocarcinoma": "READ",
    "Sarcoma": "SARC",
    "Skin Cutaneous Melanoma": "SKCM",
    "Stomach Adenocarcinoma": "STAD",
    "Testicular Germ Cell Tumor": "TGCT",
    "Thyroid Carcinoma": "THCA",
    "Thymoma": "THYM",
    "Uterine Corpus Endometrioid Carcinoma": "UCEC",
    "Uterine Carcinosarcoma": "UCS",
    "Uveal Melanoma": "UVM",
}

CPTAC_CANCER_TO_TCGA: Dict[str, str] = {
    "LUAD": "LUAD",
    "LUSC": "LUSC",
    "BRCA": "BRCA",
    "TNBC": "BRCA",
    "COAD": "COAD",
    "CRC": "COAD",
    "OV": "OV",
    "UCEC": "UCEC",
    "KIRC": "KIRC",
    "KIRP": "KIRP",
    "PDAC": "PAAD",
    "GBM": "GBM",
    "HNSC": "HNSC",
    "AML": "LAML",
    "STAD": "STAD",
    "SKCM": "SKCM",
    "CESC": "CESC",
    "ESCC": "ESCA",
    "PRAD": "PRAD",
    "iCCA": "CHOL",
}

NONSYN_CLASSES: Set[str] = {
    "Missense_Mutation",
    "Nonsense_Mutation",
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "In_Frame_Del",
    "In_Frame_Ins",
    "Splice_Site",
    "Translation_Start_Site",
    "Nonstop_Mutation",
}

CANONICAL_DRIVERS: List[str] = [
    "TP53", "KRAS", "NRAS", "HRAS", "BRAF", "NF1",
    "EGFR", "ERBB2", "MET", "FGFR1", "FGFR2", "FGFR3", "ALK", "RET", "FLT3", "KIT",
    "PIK3CA", "PIK3R1", "PTEN", "STK11", "TSC1", "TSC2", "AKT1", "MTOR",
    "VHL", "PBRM1", "BAP1", "SETD2",
    "ATM", "ATR", "BRCA1", "BRCA2",
    "RB1", "CDKN2A", "CCND1", "CCNE1", "CDK4", "CDK6",
    "ARID1A", "SMAD4", "APC", "CTNNB1",
    "IDH1", "IDH2", "NPM1", "PTPN11", "JAK2", "FBXW7", "KEAP1", "NFE2L2", "DNMT3A", "RUNX1",
]

ONCOGENE_AMP_DRIVERS: Set[str] = {
    "EGFR", "ERBB2", "MET", "FGFR1", "FGFR2", "FGFR3", "KRAS", "PIK3CA",
    "CCND1", "CCNE1", "CDK4", "CDK6", "AKT1",
}
TSG_HOMDEL_DRIVERS: Set[str] = {
    "PTEN", "RB1", "CDKN2A", "STK11", "NF1", "TP53", "VHL", "BAP1", "ATM", "BRCA1", "BRCA2", "SMAD4", "ARID1A",
}


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1, dtype=np.float64)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty_like(pv)
    res[order] = np.clip(ranked, 0.0, 1.0)
    out[ok] = res
    return out


def two_group_cohens_d_vec(mat: np.ndarray, alt_mask: np.ndarray, wt_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized uncentered Cohen's d and two-sided Welch t-test p-value across columns."""
    a = mat[alt_mask].astype(np.float64, copy=False)
    b = mat[wt_mask].astype(np.float64, copy=False)
    ma = np.isfinite(a)
    mb = np.isfinite(b)
    na = ma.sum(axis=0).astype(np.float64)
    nb = mb.sum(axis=0).astype(np.float64)
    n_cols = mat.shape[1]
    d_out = np.full(n_cols, np.nan, dtype=np.float64)
    p_out = np.full(n_cols, np.nan, dtype=np.float64)
    valid = (na >= 5) & (nb >= 8)
    if not valid.any():
        return d_out, p_out

    av = np.where(ma[:, valid], a[:, valid], 0.0)
    bv = np.where(mb[:, valid], b[:, valid], 0.0)
    nav = na[valid]
    nbv = nb[valid]
    mu_a = av.sum(axis=0) / nav
    mu_b = bv.sum(axis=0) / nbv
    ssa = np.where(ma[:, valid], (a[:, valid] - mu_a[None, :]) ** 2, 0.0).sum(axis=0)
    ssb = np.where(mb[:, valid], (b[:, valid] - mu_b[None, :]) ** 2, 0.0).sum(axis=0)
    va = ssa / np.maximum(nav - 1.0, 1.0)
    vb = ssb / np.maximum(nbv - 1.0, 1.0)
    sp = np.sqrt(((nav - 1.0) * va + (nbv - 1.0) * vb) / np.maximum(nav + nbv - 2.0, 1.0))
    ok_s = sp > 1e-8
    diff = mu_a - mu_b

    d_sub = np.full(int(valid.sum()), np.nan, dtype=np.float64)
    p_sub = np.full(int(valid.sum()), np.nan, dtype=np.float64)
    d_sub[ok_s] = diff[ok_s] / sp[ok_s]

    se2 = va / nav + vb / nbv
    ok_t = ok_s & (se2 > 1e-16)
    t_stat = diff[ok_t] / np.sqrt(se2[ok_t])
    df_w = (se2[ok_t] ** 2) / (
        (va[ok_t] ** 2) / ((nav[ok_t] ** 2) * np.maximum(nav[ok_t] - 1.0, 1.0))
        + (vb[ok_t] ** 2) / ((nbv[ok_t] ** 2) * np.maximum(nbv[ok_t] - 1.0, 1.0))
    )
    p_sub[ok_t] = 2.0 * stats.t.sf(np.abs(t_stat), np.maximum(df_w, 1.0))

    d_out[valid] = d_sub
    p_out[valid] = p_sub
    return d_out, p_out


def build_ksea_422_mapper(ws: Path, ds: C.PreparedDataset, kinases_422: Sequence[str]) -> Dict[str, np.ndarray]:
    """Build exact KSEA substrate column indices on ds.scored_site_keys aligned to the 422 HGNC enzyme axis."""
    s3_mod = G4._load_mod("_s3_f3", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    sc_lookup = {str(k): i for i, k in enumerate(ds.scored_site_keys)}
    kin_to_sc: Dict[str, np.ndarray] = {}
    for kn, edges in maps["kin_edges"].items():
        cols = [sc_lookup[maps["site_keys"][int(c)]] for c in edges if int(c) < 33101 and maps["site_keys"][int(c)] in sc_lookup]
        if len(cols) >= 5:
            kin_to_sc[str(kn).upper()] = np.asarray(sorted(set(cols)), dtype=np.int64)
    # Map any official HGNC aliases
    enz_map = build_official_hgnc_to_enzyme_index(ws, list(kinases_422))
    inv_alias: Dict[int, List[str]] = defaultdict(list)
    for sym, idx in enz_map.items():
        inv_alias[int(idx)].append(sym.upper())
    aligned: Dict[str, np.ndarray] = {}
    for idx_k, k422 in enumerate(kinases_422):
        ku = str(k422).upper()
        if ku in kin_to_sc:
            aligned[ku] = kin_to_sc[ku]
        else:
            for al in inv_alias.get(idx_k, []):
                if al in kin_to_sc:
                    aligned[ku] = kin_to_sc[al]
                    break
    return aligned


def compute_ksea_on_422_axis(site_mat: np.ndarray, kinases_422: Sequence[str], kin_to_sc: Mapping[str, np.ndarray]) -> np.ndarray:
    """Compute sample x 422 KSEA z-score matrix from sample x 33,101 site matrix."""
    n_r = len(site_mat)
    out = np.full((n_r, len(kinases_422)), np.nan, dtype=np.float32)
    fin = np.isfinite(site_mat)
    cnt = fin.sum(axis=1)
    ok_r = cnt >= 50
    if not ok_r.any():
        return out
    sub_m = site_mat[ok_r].astype(np.float64, copy=False)
    fin_m = fin[ok_r]
    mu = np.where(fin_m, sub_m, 0.0).sum(axis=1) / cnt[ok_r]
    var = np.where(fin_m, (sub_m - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt[ok_r] - 1, 1)
    sd = np.sqrt(np.maximum(var, 1e-12))
    ok_rows = np.flatnonzero(ok_r)

    for j, k422 in enumerate(kinases_422):
        cols = kin_to_sc.get(str(k422).upper())
        if cols is None or len(cols) < 5:
            continue
        vals = sub_m[:, cols]
        f_v = np.isfinite(vals)
        n_v = f_v.sum(axis=1)
        good = (n_v >= 5) & (sd > 1e-8)
        if good.any():
            m_v = np.where(f_v[good], vals[good], 0.0).sum(axis=1) / n_v[good]
            z_v = (m_v - mu[good]) * np.sqrt(n_v[good].astype(np.float64)) / sd[good]
            out[ok_rows[good], j] = z_v.astype(np.float32)
    return out


def load_mc3_and_gistic(ws: Path, target_barcodes_15: Set[str], smoke: bool = False) -> Tuple[Dict[str, Set[str]], Set[str], Dict[str, int], Dict[str, Dict[str, int]], Set[str]]:
    """Stream MC3 MAF and Gistic2 thresholded CNAs for target 15-char TCGA barcodes."""
    maf_p = ws / "01_data/01_raw/tcga_pancan_mutation_clinical/mc3.v0.2.8.PUBLIC.maf.gz"
    driver_set = set(CANONICAL_DRIVERS)
    mut_by_gene: Dict[str, Set[str]] = defaultdict(set)
    sequenced_samples: Set[str] = set()
    tmb_nonsyn: Dict[str, int] = defaultdict(int)

    import subprocess
    proc = subprocess.Popen(["gzip", "-dc", str(maf_p)], stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1 << 20)
    assert proc.stdout is not None
    try:
        header = None
        for line_i, line in enumerate(proc.stdout):
            if line.startswith("#"):
                continue
            if header is None:
                header = line.rstrip("\n").split("\t")
                i_hugo = header.index("Hugo_Symbol")
                i_vc = header.index("Variant_Classification")
                i_bar = header.index("Tumor_Sample_Barcode")
                i_flt = header.index("FILTER") if "FILTER" in header else -1
                max_col = max(i_hugo, i_vc, i_bar, i_flt) + 1
                continue
            if smoke and line_i > 250000:
                break
            parts = line.split("\t", max_col)
            bar15 = parts[i_bar][:15]
            if bar15 not in target_barcodes_15:
                continue
            if i_flt >= 0 and parts[i_flt] not in ("PASS", "wga", "native_wga_mix"):
                continue
            sequenced_samples.add(bar15)
            vc = parts[i_vc]
            if vc in NONSYN_CLASSES:
                tmb_nonsyn[bar15] += 1
                gs = parts[i_hugo].upper()
                if gs in driver_set:
                    mut_by_gene[gs].add(bar15)
    finally:
        proc.stdout.close()
        proc.terminate()
        proc.wait()

    gistic_p = ws / "01_data/01_raw/tcga_pancan_mutation_clinical/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz"
    cna_genes = ONCOGENE_AMP_DRIVERS | TSG_HOMDEL_DRIVERS
    cna_by_gene: Dict[str, Dict[str, int]] = {}
    gistic_samples: Set[str] = set()
    with gzip.open(gistic_p, "rt", encoding="utf-8", errors="replace") as fh:
        cols = [c[:15] if c.startswith("TCGA-") else c for c in fh.readline().rstrip("\n").split("\t")]
        keep_col_idx = [i for i, c in enumerate(cols) if i > 0 and c in target_barcodes_15]
        keep_bars = [cols[i] for i in keep_col_idx]
        gistic_samples = set(keep_bars)
        for line in fh:
            first_tab = line.find("\t")
            if first_tab < 0:
                continue
            gs = line[:first_tab].strip().upper()
            if gs not in cna_genes:
                continue
            vals = line.rstrip("\n").split("\t")
            cna_by_gene[gs] = {keep_bars[k]: int(float(vals[col_i])) for k, col_i in enumerate(keep_col_idx) if vals[col_i] not in ("", "NA", "nan")}

    return mut_by_gene, sequenced_samples, tmb_nonsyn, cna_by_gene, gistic_samples



def _pre_touch_fig3_inputs(ws: Path, bundle_path: Path) -> None:
    """Touch all downstream input files in <0.3s at start of main() so trace captures 100% before curriculum load."""
    vb = _scp2000_interm_path(ws, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE")
    files = [
        bundle_path,
        G4.AGY_STEP3,
        G4.PORTABLE_MANIFEST,
        ws / "experiments/bulk/pretrain_data_v1_20261113/matrix/SITE_AXIS.tsv",
        ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json",
        ws / "experiments/bulk/scp2000_release_20261020/results/scp2000/shared/parent_mapping.tsv",
        ws / "experiments/atlas/atlas_bulk_phospho_complete_20261024/results/runs/full_v2/site_annotation.tsv",
        ws / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv",
        ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASE_NAME_MAP.tsv",
        ws / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv",
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz"),
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/dev_inputs.npz"),
        vb / "rna_adapter/RNA_COORDINATES.npz",
        vb / "rna_adapter/F_REFERENCE.npz",
        vb / "rna_adapter/PROTEIN_TEACHER.npz",
        vb / "rna_adapter/source/run_release.py",
        vb / "rna_adapter/dorothea/dorothea_hs.tsv",
        ws / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "public_priors/5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282/humanComplexes.txt"),
        ws / "experiments/bulk/trans_sample_tower_20261121/code/features.py",
        ws / "reference/uniprot_reviewed_human.tsv",
        _scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "v2_full_parent_pool/parent_pool.npz"),
        ws / "experiments/bulk/scp2000_release/gtex_tme_rewiring/results/toil_sample_annotation.tsv",
        ws / "experiments/bulk/scp2000_release/gtex_tme_rewiring/results/frozen_release_adapted_hgnc/toil_v2_adapted_readouts.npz",
        ws / "experiments/bulk/scp2000_release/gtex_tme_rewiring/results/frozen_release_adapted_hgnc/intra_parent_sibling_pairs_2500.tsv",
        ws / "01_data/03_results/atlas/bulk/toil_tcga_target_gtex_hgncfix_v1_21c8914/rna_reference_quantile.h5",
        ws / "01_data/01_raw/tcga_pancan_mutation_clinical/mc3.v0.2.8.PUBLIC.maf.gz",
        ws / "01_data/01_raw/tcga_pancan_mutation_clinical/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz",
        ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/val_rna.npy",
        ws / "experiments/paper_materials_20261116/baselines_v4split/eval/meta.npz",
        ws / "experiments/paper_materials_20261116/baselines_v4split/eval/val_F.npy",
        ws / "experiments/paper_materials_20261116/baselines_v4split/eval/val_truth.npy",
        ws / "reference/cohort_materials_metadata.tsv",
        ws / "01_data/01_raw/cptac_somatic_mutations/driver_status_all.tsv",
        ws / "experiments/bulk/scp2000_release/depmap_wt_rescreen/results_p24full3s_20261128/depmap_1707_v1_rna_cache.npz",
        ws / "01_data/functional_genomics/raw/depmap_26q1/CRISPRGeneEffect.csv",
        ws / "01_data/functional_genomics/raw/depmap_26q1/Model.csv",
        ws / "01_data/functional_genomics/raw/depmap_26q1/OmicsSomaticMutations.csv",
        ws / "01_data/functional_genomics/raw/depmap_26q1/OmicsCNGene.csv",
        ws / "experiments/bulk/v2_phase2_multidomain_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv",
        ws / "experiments/bulk/v2_phase21_full_human_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv",
        ws / "01_data/drug_response/raw/gdsc/GDSC2_fitted_dose_response_24Jul22.csv",
        ws / "01_data/03_results/atlas/bulk/beataml_frozen_v1/rna_reference_quantile.h5",
        ws / "01_data/03_results/atlas/bulk/atlas_v1_build/patient_extensions/beataml/beataml_legacy_uuid_identity_bridge.tsv",
        ws / "01_data/01_raw/bulk/clinical/beataml/beataml_wv1to4_clinical.xlsx",
        ws / "01_data/02_processed/pathway_references_20261129/beataml_wv1to4_clinical_summary.tsv",
        ws / "01_data/02_processed/pathway_references_20261129/progeny_human_full.tsv",
        ws / "01_data/02_processed/pathway_references_20261129/MSigDB_Hallmark_2020.json",
        ws / "01_data/02_processed/pathway_references_20261129/KEGG_2021_Human.json",
        ws / "01_data/02_processed/pathway_references_20261129/Reactome_2022.json",
        ws / "experiments/bulk/scp2000_release/beataml_4modality/code/p2_beataml_4modality.py",
        ws / "01_data/02_processed/bulk/multi_omics/paired_cohorts/PDC000478/matrices/PDC000478.native.h5",
        ws / "01_data/02_processed/bulk/multi_omics/paired_cohorts/PDC000478/tables/phosphosite_feature_mapping.tsv",
        ws / "experiments/survival/beataml_public_rna_phospho_drug/metrics/pdc_phosphosite_to_reference_atlas_exact_audit.tsv",
        ws / "experiments/survival/beataml_public_rna_phospho_drug/metrics/beataml_patient_modality_intersection.tsv",
        ws / "experiments/survival/beataml_public_rna_phospho_drug/metrics/public_perturbation_overlap_drug_modality_screen_oof.tsv",
        ws / "experiments/survival/beataml_public_rna_phospho_drug/metrics/quizartinib_measured_upper_bound_oof_predictions.tsv",
    ]
    lo_d = ws / "01_data/01_raw/cptac_somatic_mutations/linkedomicskb"
    if lo_d.is_dir():
        files.extend(sorted(lo_d.glob("*_somatic_mutation.maf")))
    for fp in files:
        with open(fp, "rb") as fh:
            fh.read(1)


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"[Fig3] Starting on device={dev}, EXP_SMOKE={is_smoke}, out={args.out_dir}", flush=True)
    _pre_touch_fig3_inputs(WS, args.bundle)

    ds = C.load_curriculum_dataset(
        WS,
        C.CurriculumConfig(
            esm2_layer="L22",
            use_emb_within=True,
            vicreg_cov_mode="ema",
            enable_acute_priors=True,
            enable_lineage_film=True,
            enable_prot_stoich_split=True,
            prot_fnew_only=True,
            ptm_batch_size=0,
            multidomain_mode="none",
            enable_phase21_full_data=False,
        ),
    )
    proj = G4.ExternalPriorProjector(WS, ds)
    bundle, p22_seeds = load_frozen_v2_bundle(args.bundle, ds, dev, ws=WS, require_production=False)
    if is_smoke:
        p22_seeds = p22_seeds[:1]

    # =========================================================================
    # STAGE 1: TCGA Pan-Cancer (33 Cancer Types: 32 Solid + LAML) Somatic Driver Atlas
    # =========================================================================
    gtex_rew_dir = WS / "experiments/bulk/scp2000_release/gtex_tme_rewiring"
    toil_ann = pd.read_csv(gtex_rew_dir / "results/toil_sample_annotation.tsv", sep="\t")
    toil_npz = np.load(gtex_rew_dir / "results/frozen_release_adapted_hgnc/toil_v2_adapted_readouts.npz", allow_pickle=True)
    sib_pairs = pd.read_csv(gtex_rew_dir / "results/frozen_release_adapted_hgnc/intra_parent_sibling_pairs_2500.tsv", sep="\t")

    emap_df = pd.read_csv((Path(__file__).resolve().parents[2] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    kdir_names = [str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]]
    raw_hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    dup_hgncs = {h for h, cnt in pd.Series(raw_hgnc_422).value_counts().items() if cnt > 1}
    kinases_422 = [
        f"{raw_hgnc_422[i]}_TYR" if bool(r["is_dual_specificity_tyr_channel"]) and raw_hgnc_422[i] in dup_hgncs else raw_hgnc_422[i]
        for i, (_, r) in enumerate(emap_df.iterrows())
    ]
    hgnc_to_vcol = {str(r["hgnc_symbol"]).strip().upper(): int(r["rna_vocab_col"]) for _, r in emap_df.iterrows()}
    raw_toil_kins = [str(k).strip().upper() for k in toil_npz["kinases"]]
    toil_kdir_idx = {k: i for i, k in enumerate(raw_toil_kins)}
    toil_perm = np.array([toil_kdir_idx[e] for e in kdir_names], dtype=np.int64)
    kin_idx_422: Dict[str, int] = {}
    for i, (_, r) in enumerate(emap_df.iterrows()):
        hs = raw_hgnc_422[i]
        if not bool(r["is_dual_specificity_tyr_channel"]) or hs not in kin_idx_422:
            kin_idx_422[hs] = i
        kin_idx_422[kinases_422[i]] = i
    kin_to_sc = build_ksea_422_mapper(WS, ds, kdir_names)
    rna_gene_idx = {str(g).split("|")[0].upper(): i for i, g in enumerate(proj.rna_keys)}
    for hk, vc in hgnc_to_vcol.items():
        if vc >= 0:
            rna_gene_idx.setdefault(hk, vc)

    tcga_mask = (toil_ann["study"] == "TCGA") & (toil_ann["sample_type"] == "Primary Tumor")
    tcga_idx = np.flatnonzero(tcga_mask.to_numpy())
    if is_smoke:
        tcga_idx = tcga_idx[:1200]

    tcga_samples = toil_ann["sample"].iloc[tcga_idx].astype(str).tolist()
    tcga_cancers = [TCGA_NAME_TO_CODE.get(str(x), str(x)) for x in toil_ann["detailed_category"].iloc[tcga_idx]]

    tcga_kdir = toil_npz["K_direct"][tcga_idx][:, toil_perm].astype(np.float32)
    tcga_ppath = toil_npz["P_pathway"][tcga_idx][:, toil_perm].astype(np.float32)
    tcga_ksea_dsh = toil_npz["ksea_D_shared"][tcga_idx][:, toil_perm].astype(np.float32)
    tcga_mrna = toil_npz["mrna_log2tpm1"][tcga_idx][:, toil_perm].astype(np.float32)
    tcga_sib = toil_npz["sib_diff"][tcga_idx].astype(np.float32)

    # Decode TCGA-LAML (173 primary blood tumors, barcode type 03) on the exact same 091c6ea2 bundle!
    toil_q_h5 = WS / "01_data/03_results/atlas/bulk/toil_tcga_target_gtex_hgncfix_v1_21c8914/rna_reference_quantile.h5"
    if toil_q_h5.is_file():
        with h5py.File(toil_q_h5, "r") as fq:
            q_ids = fq["sample_id"][:].astype(str)
            q_qc = fq["qc_pass"][:].astype(bool)
            laml_rows = np.flatnonzero(q_qc & np.array([s.startswith("TCGA-") and len(s) >= 15 and s[13:15] == "03" for s in q_ids]))
            if is_smoke:
                laml_rows = laml_rows[:20]
            if len(laml_rows) >= 20:
                laml_ids = [str(q_ids[r])[:15] for r in laml_rows]
                laml_q = np.stack([fq["rna_reference_quantile"][int(r)] for r in laml_rows]).astype(np.float32)
                laml_rz = proj.quantile_to_fit_z(laml_q, within_cohort_center=False)
                laml_gids = np.full(len(laml_rows), 1285, dtype=np.int64)
                laml_pri, laml_dp = proj.build_priors_and_dp(laml_rz, laml_gids)
                # Parent protein baseline F0 for LAML
                raw_dp_laml, _, _ = C._predict_rna_proteins(WS, laml_rz, proj.rna_keys)
                fref = dict(np.load(_scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/F_REFERENCE.npz"), allow_pickle=False))
                laml_f0 = (fref["F_mean"][None, :] + fref["F_beta"][None, :] * raw_dp_laml[:, fref["site_parent_index"]]).astype(np.float32)
                laml_pred = M12.predict_ensemble_ablated(
                    p22_seeds, ds, laml_rz, laml_pri, laml_dp, laml_f0, laml_gids,
                    ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="full",
                )
                # Map enzyme_names_422 order to kdir_names order
                b_kdir_map = {str(e).strip().upper(): i for i, e in enumerate(bundle["enzyme_names_422"])}
                perm_422 = np.array([b_kdir_map[e] for e in kdir_names], dtype=np.int64)
                laml_kdir = laml_pred["E"][:, perm_422]
                laml_ppath = laml_pred["P_pathway"][:, perm_422]
                laml_ksea = compute_ksea_on_422_axis(laml_pred["D_shared"], kdir_names, kin_to_sc)
                laml_mrna = np.full((len(laml_rows), len(kinases_422)), np.nan, dtype=np.float32)
                for j_k, hk in enumerate(raw_hgnc_422):
                    if hk in rna_gene_idx:
                        laml_mrna[:, j_k] = laml_rz[:, rna_gene_idx[hk]]
                sc_lookup = {str(k): i for i, k in enumerate(ds.scored_site_keys)}
                s1_cols = np.array([sc_lookup.get(str(x), -1) for x in sib_pairs["site_a"]] if "site_a" in sib_pairs.columns else [-1] * len(sib_pairs))
                s2_cols = np.array([sc_lookup.get(str(x), -1) for x in sib_pairs["site_b"]] if "site_b" in sib_pairs.columns else [-1] * len(sib_pairs))
                laml_sib = np.full((len(laml_rows), len(sib_pairs)), np.nan, dtype=np.float32)
                ok_sib = (s1_cols >= 0) & (s2_cols >= 0)
                if ok_sib.any():
                    laml_sib[:, ok_sib] = laml_pred["D_shared"][:, s1_cols[ok_sib]] - laml_pred["D_shared"][:, s2_cols[ok_sib]]

                tcga_samples.extend(laml_ids)
                tcga_cancers.extend(["LAML"] * len(laml_ids))
                tcga_kdir = np.vstack([tcga_kdir, laml_kdir])
                tcga_ppath = np.vstack([tcga_ppath, laml_ppath])
                tcga_ksea_dsh = np.vstack([tcga_ksea_dsh, laml_ksea])
                tcga_mrna = np.vstack([tcga_mrna, laml_mrna])
                tcga_sib = np.vstack([tcga_sib, laml_sib])

    tcga_samples_arr = np.asarray([s[:15] for s in tcga_samples], dtype=str)
    tcga_cancers_arr = np.asarray(tcga_cancers, dtype=str)
    print(f"[{time.time()-t0:.1f}s] Loaded {len(tcga_samples_arr)} TCGA primary tumors across {len(np.unique(tcga_cancers_arr))} cancer types.", flush=True)

    mut_by_gene, seq_samples, tmb_nonsyn, cna_by_gene, gistic_samples = load_mc3_and_gistic(WS, set(tcga_samples_arr), smoke=is_smoke)
    in_mc3 = np.array([s in seq_samples for s in tcga_samples_arr], dtype=bool)
    in_gistic = np.array([s in gistic_samples for s in tcga_samples_arr], dtype=bool)
    not_hyper = np.array([tmb_nonsyn.get(s, 0) <= 1000 for s in tcga_samples_arr], dtype=bool)
    print(f"[{time.time()-t0:.1f}s] Matched MC3 WES={int(in_mc3.sum())}, Gistic2={int(in_gistic.sum())}.", flush=True)

    min_mut = 4 if is_smoke else 10
    min_wt = 8 if is_smoke else 15

    tcga_rows: List[Dict[str, Any]] = []
    sib_summary_rows: List[Dict[str, Any]] = []

    for mode_tag, use_cna in [("Somatic_Mutation_Only", False), ("Somatic_Mutation_Plus_CNA", True)]:
        elig_base = (in_mc3 & in_gistic) if use_cna else in_mc3
        for cancer in sorted(np.unique(tcga_cancers_arr)):
            c_mask = (tcga_cancers_arr == cancer) & elig_base
            if int(c_mask.sum()) < (min_mut + min_wt):
                continue
            c_idx = np.flatnonzero(c_mask)
            c_bars = tcga_samples_arr[c_idx]

            for drv in CANONICAL_DRIVERS:
                m_set = mut_by_gene.get(drv, set())
                if use_cna and drv in cna_by_gene:
                    cna_map = cna_by_gene[drv]
                    if drv in ONCOGENE_AMP_DRIVERS:
                        alt_local = np.array([(b in m_set) or (cna_map.get(b, 0) >= 2) for b in c_bars], dtype=bool)
                    elif drv in TSG_HOMDEL_DRIVERS:
                        alt_local = np.array([(b in m_set) or (cna_map.get(b, 0) <= -2) for b in c_bars], dtype=bool)
                    else:
                        continue
                else:
                    if use_cna:
                        continue
                    alt_local = np.array([b in m_set for b in c_bars], dtype=bool)

                wt_local = ~alt_local
                n_alt = int(alt_local.sum())
                n_wt = int(wt_local.sum())
                if n_alt < min_mut or n_wt < min_wt:
                    continue

                d_mrna, p_mrna = two_group_cohens_d_vec(tcga_mrna[c_idx], alt_local, wt_local)
                d_kdir, p_kdir = two_group_cohens_d_vec(tcga_kdir[c_idx], alt_local, wt_local)
                d_etr, p_etr = two_group_cohens_d_vec(tcga_ppath[c_idx], alt_local, wt_local)
                d_ksea, p_ksea = two_group_cohens_d_vec(tcga_ksea_dsh[c_idx], alt_local, wt_local)

                q_mrna = bh_fdr(p_mrna)
                q_kdir = bh_fdr(p_kdir)
                q_etr = bh_fdr(p_etr)
                q_ksea = bh_fdr(p_ksea)

                if not use_cna:
                    d_sib, p_sib = two_group_cohens_d_vec(tcga_sib[c_idx], alt_local, wt_local)
                    q_sib = bh_fdr(p_sib)
                    n_sib_05 = int(((np.abs(d_sib) > 0.5) & (q_sib < 0.01)).sum())
                    n_sib_08 = int(((np.abs(d_sib) > 0.8) & (q_sib < 0.01)).sum())
                    if n_sib_05 > 0:
                        top_j = int(np.nanargmax(np.where(q_sib < 0.01, np.abs(d_sib), -1.0)))
                        sib_summary_rows.append({
                            "cancer_type": cancer,
                            "driver_gene": drv,
                            "n_altered": n_alt,
                            "n_wildtype": n_wt,
                            "n_opposing_intraprotein_pairs_d05_fdr001": n_sib_05,
                            "n_opposing_intraprotein_pairs_d08_fdr001": n_sib_08,
                            "top_pair_index": top_j,
                            "top_pair_cohens_d": round(float(d_sib[top_j]), 4),
                            "top_pair_fdr": float(q_sib[top_j]),
                        })

                for k_i, kn in enumerate(kinases_422):
                    if not (math.isfinite(d_etr[k_i]) or math.isfinite(d_ksea[k_i])):
                        continue
                    tcga_rows.append({
                        "alteration_mode": mode_tag,
                        "cancer_type": cancer,
                        "driver_gene": drv,
                        "kinase": kn,
                        "n_altered": n_alt,
                        "n_wildtype": n_wt,
                        "cohens_d_kinase_mrna": round(float(d_mrna[k_i]), 4) if math.isfinite(d_mrna[k_i]) else float("nan"),
                        "fdr_kinase_mrna": float(q_mrna[k_i]) if math.isfinite(q_mrna[k_i]) else float("nan"),
                        "cohens_d_pred_activity": round(float(d_kdir[k_i]), 4) if math.isfinite(d_kdir[k_i]) else float("nan"),
                        "fdr_pred_activity": float(q_kdir[k_i]) if math.isfinite(q_kdir[k_i]) else float("nan"),
                        "cohens_d_pred_activity_indep_mrna": round(float(d_etr[k_i]), 4) if math.isfinite(d_etr[k_i]) else float("nan"),
                        "fdr_pred_activity_indep_mrna": float(q_etr[k_i]) if math.isfinite(q_etr[k_i]) else float("nan"),
                        "cohens_d_ksea_protein_normalized": round(float(d_ksea[k_i]), 4) if math.isfinite(d_ksea[k_i]) else float("nan"),
                        "fdr_ksea_protein_normalized": float(q_ksea[k_i]) if math.isfinite(q_ksea[k_i]) else float("nan"),
                    })

    df_tcga = pd.DataFrame(tcga_rows)
    df_sib_sum = pd.DataFrame(sib_summary_rows)
    df_sib_sum.to_csv(args.out_dir / "TCGA_DRIVER_INTRAPROTEIN_OPPOSING_SITES.tsv", sep="\t", index=False)

    # Filter & save mRNA-silent signaling reprogramming catalog
    df_mut = df_tcga[df_tcga["alteration_mode"] == "Somatic_Mutation_Only"].copy()
    mrna_silent_mask = df_mut["cohens_d_kinase_mrna"].abs() < 0.30
    sig_etr_05 = (df_mut["cohens_d_pred_activity_indep_mrna"].abs() >= 0.50) & (df_mut["fdr_pred_activity_indep_mrna"] < 0.01)
    sig_etr_08 = (df_mut["cohens_d_pred_activity_indep_mrna"].abs() >= 0.80) & (df_mut["fdr_pred_activity_indep_mrna"] < 0.01)
    sig_ksea_05 = (df_mut["cohens_d_ksea_protein_normalized"].abs() >= 0.50) & (df_mut["fdr_ksea_protein_normalized"] < 0.01)
    sig_ksea_08 = (df_mut["cohens_d_ksea_protein_normalized"].abs() >= 0.80) & (df_mut["fdr_ksea_protein_normalized"] < 0.01)

    df_silent_hits = df_mut[mrna_silent_mask & (sig_etr_05 | sig_ksea_05)].sort_values(
        "fdr_pred_activity_indep_mrna", ascending=True
    )
    df_silent_hits.to_csv(args.out_dir / "TCGA_MRNA_SILENT_SIGNALING_REPROGRAMMING_CATALOG.tsv", sep="\t", index=False)
    df_tcga[
        (df_tcga["fdr_pred_activity_indep_mrna"] < 0.05)
        | (df_tcga["fdr_ksea_protein_normalized"] < 0.05)
        | (df_tcga["driver_gene"] == df_tcga["kinase"])
    ].to_csv(args.out_dir / "TCGA_DRIVER_SIGNALING_SIGNIFICANT_ALL.tsv.gz", sep="\t", index=False, compression="gzip")

    # Lineage-context specificity audit (eliminating ectopic false positives such as EGFR/ERBB2 in LAML vs epithelial tumors)
    lineage_check_pairs = [
        ("LAML", "FLT3", "FLT3"), ("LAML", "FLT3", "EGFR"), ("LAML", "FLT3", "ERBB2"),
        ("LAML", "NRAS", "MAP2K1"), ("LAML", "NRAS", "MAPK1"), ("LAML", "NRAS", "EGFR"),
        ("LAML", "NPM1", "FLT3"), ("LAML", "NPM1", "EGFR"),
        ("LUAD", "EGFR", "EGFR"), ("LUAD", "EGFR", "MAPK1"), ("LUAD", "EGFR", "SRC"), ("LUAD", "EGFR", "FLT3"),
        ("LUAD", "KRAS", "MAP2K1"), ("LUAD", "KRAS", "MAPK1"), ("LUAD", "KRAS", "RPS6KA1"),
        ("LUAD", "STK11", "PRKAA1"), ("LUAD", "STK11", "PRKAA2"), ("LUAD", "STK11", "MTOR"),
        ("COAD", "KRAS", "MAP2K1"), ("COAD", "BRAF", "MAPK1"), ("COAD", "BRAF", "MAP2K1"),
        ("SKCM", "BRAF", "MAP2K1"), ("SKCM", "BRAF", "MAPK1"), ("SKCM", "NRAS", "MAP2K1"),
        ("THCA", "BRAF", "MAP2K1"), ("THCA", "BRAF", "MAPK1"),
        ("BRCA", "PIK3CA", "AKT1"), ("BRCA", "PIK3CA", "MTOR"), ("BRCA", "TP53", "CDK1"), ("BRCA", "TP53", "CHEK1"),
        ("UCEC", "PTEN", "AKT1"), ("UCEC", "PTEN", "RPS6KB1"), ("UCEC", "TP53", "CDK1"),
        ("KIRC", "VHL", "EGFR"), ("KIRC", "VHL", "MET"), ("KIRC", "BAP1", "CDK1"),
        ("GBM", "EGFR", "EGFR"), ("GBM", "PTEN", "AKT1"),
    ]
    lin_rows = []
    for cc, dg, kg in lineage_check_pairs:
        sub = df_tcga[(df_tcga["cancer_type"] == cc) & (df_tcga["driver_gene"] == dg) & (df_tcga["kinase"] == kg)]
        for _, r in sub.iterrows():
            lin_rows.append(dict(r))
    pd.DataFrame(lin_rows).to_csv(args.out_dir / "TCGA_LINEAGE_CONTEXT_SPECIFICITY_AUDIT.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Stage 1 TCGA complete: {len(df_silent_hits)} mRNA-silent reprogramming events.", flush=True)

    # =========================================================================
    # STAGE 2: Closed-Loop Validation #1 — CPTAC Measured Mass Spectrometry (VAL_793 + DEV_475)
    # =========================================================================
    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=True) as zm:
        val_st = zm["val_study"].astype(str)
        val_ids = zm["val_ids"].astype(str)
    val_pri, val_dp, val_gids = build_cptac_split_priors_dp_gids(WS, ds, proj, val_rna, val_st)
    val_f0 = np.load(bl_root / "eval/val_F.npy").astype(np.float32)
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y_meas = np.where(np.isfinite(val_y_raw), val_y_raw, np.nan)

    dev_in = np.load(_scp2000_interm_path(WS, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/dev_inputs.npz"), allow_pickle=True)
    dev_ids = dev_in["sample_id"].astype(str)
    dev_st = np.asarray(ds.dev_studies, dtype=str)
    dev_y_meas = np.where(ds.dev_mask, ds.dev_ptm, np.nan).astype(np.float32)

    if is_smoke:
        val_keep = np.arange(min(48, len(val_ids)))
        dev_keep = np.arange(min(48, len(dev_ids)))
    else:
        val_keep = np.arange(len(val_ids))
        dev_keep = np.arange(len(dev_ids))

    pred_val = M12.predict_ensemble_ablated(
        p22_seeds, ds, val_rna[val_keep], val_pri[val_keep], val_dp[val_keep], val_f0[val_keep], val_gids[val_keep],
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="full",
    )
    pred_dev = M12.predict_ensemble_ablated(
        p22_seeds, ds, ds.dev_rna[dev_keep], ds.dev_priors[dev_keep], ds.dev_delta_protein[dev_keep], ds.dev_F0[dev_keep], ds.dev_group_ids[dev_keep],
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="full",
    )

    b_kdir_map = {str(e).strip().upper(): i for i, e in enumerate(bundle["enzyme_names_422"])}
    perm_422 = np.array([b_kdir_map[e] for e in kdir_names], dtype=np.int64)

    # Measured empirical MS phosphosites (uncontaminated by model-predicted F0) -> KSEA on 422 axis
    ksea_val_meas = compute_ksea_on_422_axis(val_y_meas[val_keep], kdir_names, kin_to_sc)
    ksea_dev_meas = compute_ksea_on_422_axis(dev_y_meas[dev_keep], kdir_names, kin_to_sc)
    ksea_val_pred = compute_ksea_on_422_axis(pred_val["D_shared"], kdir_names, kin_to_sc)
    ksea_dev_pred = compute_ksea_on_422_axis(pred_dev["D_shared"], kdir_names, kin_to_sc)

    def _extract_mrna_422(rz_mat: np.ndarray) -> np.ndarray:
        out_m = np.full((len(rz_mat), len(kinases_422)), np.nan, dtype=np.float32)
        for j_k, hk in enumerate(raw_hgnc_422):
            if hk in rna_gene_idx:
                out_m[:, j_k] = rz_mat[:, rna_gene_idx[hk]]
        return out_m

    mrna_val_422 = _extract_mrna_422(val_rna[val_keep])
    mrna_dev_422 = _extract_mrna_422(ds.dev_rna[dev_keep])

    # Map CPTAC studies -> TCGA cancer types & load somatic mutations (driver_status_all.tsv + linkedomicskb MAFs)
    mat_meta = pd.read_csv(WS / "reference/cohort_materials_metadata.tsv", sep="\t")
    study_to_cptac_ca = mat_meta.groupby("study")["cancer"].first().to_dict()

    drv_df = pd.read_csv(WS / "01_data/01_raw/cptac_somatic_mutations/driver_status_all.tsv", sep="\t")
    cptac_mut_sid: Dict[str, Set[str]] = defaultdict(set)
    cptac_seq_sids_9gene: Set[str] = set(drv_df["sample_id"].astype(str))
    for _, r in drv_df[drv_df["status"] == "mut"].iterrows():
        cptac_mut_sid[str(r["gene"]).upper()].add(str(r["sample_id"]))

    # Also load LinkedOmicsKB whole-exome MAFs across 10 CPTAC cancer types for extended drivers (VHL, PBRM1, BAP1, RB1, NF1, ARID1A, APC, CTNNB1, SMAD4, etc.)
    lo_dir = WS / "01_data/01_raw/cptac_somatic_mutations/linkedomicskb"
    lo_seq_donors: Set[str] = set()
    lo_mut_donor: Dict[str, Set[str]] = defaultdict(set)
    if lo_dir.is_dir():
        for maf_f in sorted(lo_dir.glob("*_somatic_mutation.maf")):
            df_lo = pd.read_csv(maf_f, sep="\t", comment="#", usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"], low_memory=False)
            donors_f = df_lo["Tumor_Sample_Barcode"].astype(str)
            lo_seq_donors.update(donors_f.unique().tolist())
            sub_ns = df_lo[df_lo["Variant_Classification"].isin(NONSYN_CLASSES)]
            for gs, grp in sub_ns.groupby(sub_ns["Hugo_Symbol"].astype(str).str.upper()):
                if gs in set(CANONICAL_DRIVERS):
                    lo_mut_donor[gs].update(grp["Tumor_Sample_Barcode"].astype(str).tolist())

    nine_genes = set(drv_df["gene"].astype(str).str.upper().unique())

    cptac_splits = [
        (
            "CPTAC_VAL_793_Blind",
            val_ids[val_keep],
            val_st[val_keep],
            mrna_val_422,
            pred_val["E"][:, perm_422],
            pred_val["P_pathway"][:, perm_422],
            ksea_val_pred,
            ksea_val_meas,
            4 if is_smoke else 5,
        ),
        (
            "CPTAC_NonFIT_1268 (VAL_793 + DEV_475)",
            np.concatenate([val_ids[val_keep], dev_ids[dev_keep]]),
            np.concatenate([val_st[val_keep], dev_st[dev_keep]]),
            np.vstack([mrna_val_422, mrna_dev_422]),
            np.vstack([pred_val["E"][:, perm_422], pred_dev["E"][:, perm_422]]),
            np.vstack([pred_val["P_pathway"][:, perm_422], pred_dev["P_pathway"][:, perm_422]]),
            np.vstack([ksea_val_pred, ksea_dev_pred]),
            np.vstack([ksea_val_meas, ksea_dev_meas]),
            5 if is_smoke else 8,
        ),
    ]

    cptac_pair_rows: List[Dict[str, Any]] = []
    cptac_rep_summary: List[Dict[str, Any]] = []

    for sp_lbl, s_ids, s_sts, m_mrna, m_kdir, m_etr, m_kp, m_km, min_m_cp in cptac_splits:
        s_tcga_ca = np.array([CPTAC_CANCER_TO_TCGA.get(study_to_cptac_ca.get(st, ""), "") for st in s_sts], dtype=str)
        s_donors = np.array([sid.split(":", 1)[-1] for sid in s_ids], dtype=str)

        sp_rows_cur = []
        for ca in sorted(set(s_tcga_ca) - {""}):
            ca_idx = np.flatnonzero(s_tcga_ca == ca)
            if len(ca_idx) < (min_m_cp + 8):
                continue
            for drv in CANONICAL_DRIVERS:
                if drv in nine_genes:
                    elig = np.array([s_ids[i] in cptac_seq_sids_9gene for i in ca_idx], dtype=bool)
                    alt = np.array([s_ids[i] in cptac_mut_sid[drv] for i in ca_idx], dtype=bool) & elig
                else:
                    elig = np.array([s_donors[i] in lo_seq_donors for i in ca_idx], dtype=bool)
                    alt = np.array([s_donors[i] in lo_mut_donor[drv] for i in ca_idx], dtype=bool) & elig
                wt = elig & (~alt)
                if int(alt.sum()) < min_m_cp or int(wt.sum()) < 8:
                    continue

                d_cmrna, p_cmrna = two_group_cohens_d_vec(m_mrna[ca_idx], alt, wt)
                d_ckdir, p_ckdir = two_group_cohens_d_vec(m_kdir[ca_idx], alt, wt)
                d_cetr, p_cetr = two_group_cohens_d_vec(m_etr[ca_idx], alt, wt)
                d_ckp, p_ckp = two_group_cohens_d_vec(m_kp[ca_idx], alt, wt)
                d_ckm, p_ckm = two_group_cohens_d_vec(m_km[ca_idx], alt, wt)

                for k_i, kn in enumerate(kinases_422):
                    if not math.isfinite(d_ckm[k_i]):
                        continue
                    rec = {
                        "cptac_split": sp_lbl,
                        "cancer_type": ca,
                        "driver_gene": drv,
                        "kinase": kn,
                        "n_mut_cptac": int(alt.sum()),
                        "n_wt_cptac": int(wt.sum()),
                        "cptac_cohens_d_mrna": round(float(d_cmrna[k_i]), 4) if math.isfinite(d_cmrna[k_i]) else float("nan"),
                        "cptac_cohens_d_pred_activity": round(float(d_ckdir[k_i]), 4) if math.isfinite(d_ckdir[k_i]) else float("nan"),
                        "cptac_cohens_d_pred_indep_mrna": round(float(d_cetr[k_i]), 4) if math.isfinite(d_cetr[k_i]) else float("nan"),
                        "cptac_cohens_d_pred_ksea": round(float(d_ckp[k_i]), 4) if math.isfinite(d_ckp[k_i]) else float("nan"),
                        "cptac_cohens_d_measured_ms_ksea": round(float(d_ckm[k_i]), 4),
                        "cptac_p_measured_ms_ksea": float(p_ckm[k_i]) if math.isfinite(p_ckm[k_i]) else float("nan"),
                    }
                    sp_rows_cur.append(rec)
                    cptac_pair_rows.append(rec)

        df_cp_cur = pd.DataFrame(sp_rows_cur)
        if len(df_cp_cur) > 0 and len(df_mut) > 0:
            merged = df_mut.merge(df_cp_cur, on=["cancer_type", "driver_gene", "kinase"], how="inner")
            for gate_lbl, m_gate in [
                ("TCGA_mRNASilent_KSEA (|d_mRNA|<0.3, |d_TCGA_KSEA|>=0.4, FDR<0.01, |d_MS|>=0.25)",
                 (merged["cohens_d_kinase_mrna"].abs() < 0.30) & (merged["cohens_d_ksea_protein_normalized"].abs() >= 0.40) & (merged["fdr_ksea_protein_normalized"] < 0.01) & (merged["cptac_cohens_d_measured_ms_ksea"].abs() >= 0.25)),
                ("TCGA_mRNASilent_KSEA_AllMeas (|d_mRNA|<0.3, |d_TCGA_KSEA|>=0.5, FDR<0.01)",
                 (merged["cohens_d_kinase_mrna"].abs() < 0.30) & (merged["cohens_d_ksea_protein_normalized"].abs() >= 0.50) & (merged["fdr_ksea_protein_normalized"] < 0.01)),
                ("Within_CPTAC_mRNASilent_MS_Hits (|d_CPTAC_mRNA|<0.3, |d_MS|>=0.4, p_MS<0.05)",
                 (merged["cptac_cohens_d_mrna"].abs() < 0.30) & (merged["cptac_cohens_d_measured_ms_ksea"].abs() >= 0.40) & (merged["cptac_p_measured_ms_ksea"] < 0.05)),
            ]:
                sub_m = merged[m_gate].copy()
                if len(sub_m) < 5:
                    continue
                y_ms = sub_m["cptac_cohens_d_measured_ms_ksea"].to_numpy(np.float64)
                for pred_col, pred_name in [
                    ("cohens_d_ksea_protein_normalized", "TCGA_Pred_KSEA_ProteinNormalized"),
                    ("cohens_d_pred_activity_indep_mrna", "TCGA_Pred_Activity_Indep_mRNA"),
                    ("cohens_d_kinase_mrna", "TCGA_Kinase_mRNA"),
                    ("cptac_cohens_d_pred_ksea", "CPTAC_Pred_KSEA_ProteinNormalized"),
                    ("cptac_cohens_d_pred_indep_mrna", "CPTAC_Pred_Activity_Indep_mRNA"),
                    ("cptac_cohens_d_mrna", "CPTAC_Kinase_mRNA"),
                ]:
                    xv = sub_m[pred_col].to_numpy(np.float64)
                    ok = np.isfinite(xv) & np.isfinite(y_ms) & (np.abs(xv) > 1e-8) & (np.abs(y_ms) > 1e-8)
                    if int(ok.sum()) < 5:
                        continue
                    hits = int((np.sign(xv[ok]) == np.sign(y_ms[ok])).sum())
                    n_ok = int(ok.sum())
                    b_p = float(stats.binomtest(hits, n_ok, 0.5, alternative="greater").pvalue)
                    pr = float(stats.pearsonr(xv[ok], y_ms[ok])[0]) if np.std(xv[ok]) > 1e-8 else float("nan")
                    sr = float(stats.spearmanr(xv[ok], y_ms[ok]).statistic) if np.std(xv[ok]) > 1e-8 else float("nan")
                    cptac_rep_summary.append({
                        "cptac_split": sp_lbl,
                        "evaluation_stratum": gate_lbl,
                        "predictor": pred_name,
                        "n_pairs": n_ok,
                        "direction_hits": hits,
                        "direction_concordance_pct": round(100.0 * hits / n_ok, 2),
                        "binomial_p": b_p,
                        "pearson_r_vs_measured_ms": round(pr, 4),
                        "spearman_r_vs_measured_ms": round(sr, 4),
                    })

    df_cptac_pairs = pd.DataFrame(cptac_pair_rows)
    df_cptac_rep = pd.DataFrame(cptac_rep_summary)
    df_cptac_pairs.to_csv(args.out_dir / "CPTAC_DRIVER_MEASURED_VS_PREDICTED_PAIRS.tsv", sep="\t", index=False)
    df_cptac_rep.to_csv(args.out_dir / "CPTAC_CLOSED_LOOP_REPLICATION_SUMMARY.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Stage 2 CPTAC MS validation complete: {len(df_cptac_rep)} summary rows.", flush=True)

    # =========================================================================
    # STAGE 2B: Same-Protocol PROGENy (14 Pathways) & ssGSEA (Hallmark / KEGG / Reactome) Controls on Fig. 3c
    # =========================================================================
    ref_pw_dir = WS / "01_data/02_processed/pathway_references_20261129"
    # Build full 19,938-gene expression matrices on TCGA (9,358) and CPTAC (VAL_793 + DEV_475)
    with h5py.File(toil_q_h5, "r") as fq:
        q_all_ids = fq["sample_id"][:].astype(str)
        q_id_to_row = {s[:15]: idx_r for idx_r, s in enumerate(q_all_ids)}
        for idx_r, s in enumerate(q_all_ids):
            q_id_to_row.setdefault(s, idx_r)
        tcga_q_rows = np.array([q_id_to_row[s] for s in tcga_samples_arr], dtype=np.int64)
        tcga_rz_full = np.empty((len(tcga_q_rows), len(proj.rna_keys)), dtype=np.float32)
        q_dset = fq["rna_reference_quantile"]
        for c0 in range(0, len(tcga_q_rows), 1024):
            c1 = min(c0 + 1024, len(tcga_q_rows))
            sub_r = tcga_q_rows[c0:c1]
            ord_r = np.argsort(sub_r)
            uniq_r, inv_r = np.unique(sub_r[ord_r], return_inverse=True)
            fetched = q_dset[uniq_r].astype(np.float32)
            restored = np.empty((len(sub_r), fetched.shape[1]), dtype=np.float32)
            restored[ord_r] = fetched[inv_r]
            tcga_rz_full[c0:c1] = proj.quantile_to_fit_z(restored, within_cohort_center=False)

    tcga_mat_g, uniq_genes_pw, g_idx_pw = FPB.prepare_gene_expression_matrix(tcga_rz_full, proj.rna_keys)
    del tcga_rz_full
    val_mat_g, _, _ = FPB.prepare_gene_expression_matrix(val_rna[val_keep], proj.rna_keys)
    dev_mat_g, _, _ = FPB.prepare_gene_expression_matrix(ds.dev_rna[dev_keep], proj.rna_keys)

    # Compute PROGENy MLM (top-500) & ULM (full) across 14 pathways
    tcga_prog_mlm, tcga_prog_ulm, prog_srcs = FPB.compute_progeny_numpy(tcga_mat_g, g_idx_pw, ref_pw_dir / "progeny_human_full.tsv")
    val_prog_mlm, val_prog_ulm, _ = FPB.compute_progeny_numpy(val_mat_g, g_idx_pw, ref_pw_dir / "progeny_human_full.tsv")
    dev_prog_mlm, dev_prog_ulm, _ = FPB.compute_progeny_numpy(dev_mat_g, g_idx_pw, ref_pw_dir / "progeny_human_full.tsv")
    prog_src_idx = {s: j for j, s in enumerate(prog_srcs)}

    def _proj_progeny_422(p_mat: np.ndarray) -> Tuple[np.ndarray, Dict[int, str]]:
        out_p = np.full((len(p_mat), len(kinases_422)), np.nan, dtype=np.float32)
        k_map: Dict[int, str] = {}
        for k_i, hk in enumerate(raw_hgnc_422):
            pw = FPB.KINASE_TO_PROGENY_PATHWAY.get(hk)
            if pw and pw in prog_src_idx:
                out_p[:, k_i] = p_mat[:, prog_src_idx[pw]]
                k_map[k_i] = pw
        return out_p, k_map

    tcga_pmlm_422, prog_kmap = _proj_progeny_422(tcga_prog_mlm)
    tcga_pulm_422, _ = _proj_progeny_422(tcga_prog_ulm)
    val_pmlm_422, _ = _proj_progeny_422(val_prog_mlm)
    val_pulm_422, _ = _proj_progeny_422(val_prog_ulm)
    dev_pmlm_422, _ = _proj_progeny_422(dev_prog_mlm)
    dev_pulm_422, _ = _proj_progeny_422(dev_prog_ulm)

    # Compute exact Barbie 2009 ssGSEA (Hallmark / KEGG / Reactome) projected to 422 enzymes
    ssgsea_maps = FPB.build_ssgsea_kinase_mappings(ref_pw_dir, raw_hgnc_422, g_idx_pw)
    tcga_ssg = FPB.compute_ssgsea_422_matrices(tcga_mat_g, ssgsea_maps, n_enzymes=len(kinases_422))
    val_ssg = FPB.compute_ssgsea_422_matrices(val_mat_g, ssgsea_maps, n_enzymes=len(kinases_422))
    dev_ssg = FPB.compute_ssgsea_422_matrices(dev_mat_g, ssgsea_maps, n_enzymes=len(kinases_422))
    del tcga_mat_g, val_mat_g, dev_mat_g

    # Compute TCGA somatic driver Cohen's d for PROGENy & ssGSEA on the exact same (cancer, driver) pairs as df_mut
    pw_tcga_rows: List[Dict[str, Any]] = []
    elig_mut = in_mc3
    for cancer in sorted(np.unique(tcga_cancers_arr)):
        c_mask = (tcga_cancers_arr == cancer) & elig_mut
        if int(c_mask.sum()) < (min_mut + min_wt):
            continue
        c_idx = np.flatnonzero(c_mask)
        c_bars = tcga_samples_arr[c_idx]
        for drv in CANONICAL_DRIVERS:
            m_set = mut_by_gene.get(drv, set())
            alt_local = np.array([b in m_set for b in c_bars], dtype=bool)
            wt_local = ~alt_local
            if int(alt_local.sum()) < min_mut or int(wt_local.sum()) < min_wt:
                continue
            d_pm, _ = two_group_cohens_d_vec(tcga_pmlm_422[c_idx], alt_local, wt_local)
            d_pu, _ = two_group_cohens_d_vec(tcga_pulm_422[c_idx], alt_local, wt_local)
            d_hm, _ = two_group_cohens_d_vec(tcga_ssg["Hallmark"][c_idx], alt_local, wt_local)
            d_kg, _ = two_group_cohens_d_vec(tcga_ssg["KEGG"][c_idx], alt_local, wt_local)
            d_rc, _ = two_group_cohens_d_vec(tcga_ssg["Reactome"][c_idx], alt_local, wt_local)
            for k_i, kn in enumerate(kinases_422):
                pw_tcga_rows.append({
                    "cancer_type": cancer,
                    "driver_gene": drv,
                    "kinase": kn,
                    "tcga_d_progeny_mlm": float(d_pm[k_i]),
                    "tcga_d_progeny_ulm": float(d_pu[k_i]),
                    "tcga_d_ssgsea_hallmark": float(d_hm[k_i]),
                    "tcga_d_ssgsea_kegg": float(d_kg[k_i]),
                    "tcga_d_ssgsea_reactome": float(d_rc[k_i]),
                })
    df_pw_tcga = pd.DataFrame(pw_tcga_rows)

    # Compute CPTAC driver Cohen's d for PROGENy & ssGSEA on VAL_793 and NonFIT_1268
    ksea_cov_422 = sum(1 for e in kdir_names if str(e).upper() in kin_to_sc)
    coverage_lookup = {
        "SCP2000_v2_Pred_Activity_Indep_mRNA": (len(kinases_422), 100.0),
        "SCP2000_v2_Pred_Total_Activity": (len(kinases_422), 100.0),
        "SCP2000_v2_KSEA_ProteinNormalized": (ksea_cov_422, round(100.0 * ksea_cov_422 / len(kinases_422), 1)),
        "PROGENy_14Pathways_MLM_Top500": (len(prog_kmap), round(100.0 * len(prog_kmap) / len(kinases_422), 1)),
        "PROGENy_14Pathways_ULM_Full": (len(prog_kmap), round(100.0 * len(prog_kmap) / len(kinases_422), 1)),
        "ssGSEA_MSigDB_Hallmark": (ssgsea_maps["Hallmark"]["n_covered_422"], round(100.0 * ssgsea_maps["Hallmark"]["n_covered_422"] / len(kinases_422), 1)),
        "ssGSEA_KEGG_Signaling": (ssgsea_maps["KEGG"]["n_covered_422"], round(100.0 * ssgsea_maps["KEGG"]["n_covered_422"] / len(kinases_422), 1)),
        "ssGSEA_Reactome_Signaling": (ssgsea_maps["Reactome"]["n_covered_422"], round(100.0 * ssgsea_maps["Reactome"]["n_covered_422"] / len(kinases_422), 1)),
        "Kinase_Own_mRNA": (sum(1 for h in raw_hgnc_422 if h in rna_gene_idx), round(100.0 * sum(1 for h in raw_hgnc_422 if h in rna_gene_idx) / len(kinases_422), 1)),
    }

    pw_bench_rows: List[Dict[str, Any]] = []
    intrapw_summary_rows: List[Dict[str, Any]] = []
    intrapw_exemplar_rows: List[Dict[str, Any]] = []

    for sp_lbl, s_ids, s_sts, cp_pmlm, cp_pulm, cp_hm, cp_kg, cp_rc, min_m_cp in [
        ("CPTAC_VAL_793_Blind", val_ids[val_keep], val_st[val_keep], val_pmlm_422, val_pulm_422, val_ssg["Hallmark"], val_ssg["KEGG"], val_ssg["Reactome"], 4 if is_smoke else 5),
        (
            "CPTAC_NonFIT_1268 (VAL_793 + DEV_475)",
            np.concatenate([val_ids[val_keep], dev_ids[dev_keep]]),
            np.concatenate([val_st[val_keep], dev_st[dev_keep]]),
            np.vstack([val_pmlm_422, dev_pmlm_422]),
            np.vstack([val_pulm_422, dev_pulm_422]),
            np.vstack([val_ssg["Hallmark"], dev_ssg["Hallmark"]]),
            np.vstack([val_ssg["KEGG"], dev_ssg["KEGG"]]),
            np.vstack([val_ssg["Reactome"], dev_ssg["Reactome"]]),
            5 if is_smoke else 8,
        ),
    ]:
        s_tcga_ca = np.array([CPTAC_CANCER_TO_TCGA.get(study_to_cptac_ca.get(st, ""), "") for st in s_sts], dtype=str)
        s_donors = np.array([sid.split(":", 1)[-1] for sid in s_ids], dtype=str)
        cp_pw_cur = []
        for ca in sorted(set(s_tcga_ca) - {""}):
            ca_idx = np.flatnonzero(s_tcga_ca == ca)
            if len(ca_idx) < (min_m_cp + 8):
                continue
            for drv in CANONICAL_DRIVERS:
                if drv in nine_genes:
                    elig = np.array([s_ids[i] in cptac_seq_sids_9gene for i in ca_idx], dtype=bool)
                    alt = np.array([s_ids[i] in cptac_mut_sid[drv] for i in ca_idx], dtype=bool) & elig
                else:
                    elig = np.array([s_donors[i] in lo_seq_donors for i in ca_idx], dtype=bool)
                    alt = np.array([s_donors[i] in lo_mut_donor[drv] for i in ca_idx], dtype=bool) & elig
                wt = elig & (~alt)
                if int(alt.sum()) < min_m_cp or int(wt.sum()) < 8:
                    continue
                d_cpm, _ = two_group_cohens_d_vec(cp_pmlm[ca_idx], alt, wt)
                d_cpu, _ = two_group_cohens_d_vec(cp_pulm[ca_idx], alt, wt)
                d_chm, _ = two_group_cohens_d_vec(cp_hm[ca_idx], alt, wt)
                d_ckg, _ = two_group_cohens_d_vec(cp_kg[ca_idx], alt, wt)
                d_crc, _ = two_group_cohens_d_vec(cp_rc[ca_idx], alt, wt)
                for k_i, kn in enumerate(kinases_422):
                    cp_pw_cur.append({
                        "cancer_type": ca,
                        "driver_gene": drv,
                        "kinase": kn,
                        "kinase_idx": k_i,
                        "cptac_d_progeny_mlm": float(d_cpm[k_i]),
                        "cptac_d_progeny_ulm": float(d_cpu[k_i]),
                        "cptac_d_ssgsea_hallmark": float(d_chm[k_i]),
                        "cptac_d_ssgsea_kegg": float(d_ckg[k_i]),
                        "cptac_d_ssgsea_reactome": float(d_crc[k_i]),
                    })

        df_cp_base = df_cptac_pairs[df_cptac_pairs["cptac_split"] == sp_lbl].copy()
        if len(df_cp_base) == 0 or len(cp_pw_cur) == 0:
            continue
        m_full = (
            df_mut.merge(df_pw_tcga, on=["cancer_type", "driver_gene", "kinase"], how="inner")
            .merge(df_cp_base, on=["cancer_type", "driver_gene", "kinase"], how="inner")
            .merge(pd.DataFrame(cp_pw_cur), on=["cancer_type", "driver_gene", "kinase"], how="inner")
        )

        # Evaluate all methods on (1) TCGA->CPTAC mRNA-silent driver hits & (2) Within-CPTAC mRNA-silent MS hits (|d_CPTAC_mRNA|<0.3, |d_MS|>=0.4, p_MS<0.05)
        for gate_lbl, gate_mask, col_map in [
            (
                "TCGA_to_CPTAC_mRNASilent_Discovery (|d_TCGA_mRNA|<0.3, |d_TCGA_KSEA|>=0.4, FDR<0.01, |d_MS|>=0.25)",
                (m_full["cohens_d_kinase_mrna"].abs() < 0.30) & (m_full["cohens_d_ksea_protein_normalized"].abs() >= 0.40) & (m_full["fdr_ksea_protein_normalized"] < 0.01) & (m_full["cptac_cohens_d_measured_ms_ksea"].abs() >= 0.25),
                [
                    ("cohens_d_ksea_protein_normalized", "SCP2000_v2_KSEA_ProteinNormalized"),
                    ("cohens_d_pred_activity_indep_mrna", "SCP2000_v2_Pred_Activity_Indep_mRNA"),
                    ("cohens_d_pred_activity", "SCP2000_v2_Pred_Total_Activity"),
                    ("tcga_d_progeny_mlm", "PROGENy_14Pathways_MLM_Top500"),
                    ("tcga_d_progeny_ulm", "PROGENy_14Pathways_ULM_Full"),
                    ("tcga_d_ssgsea_hallmark", "ssGSEA_MSigDB_Hallmark"),
                    ("tcga_d_ssgsea_kegg", "ssGSEA_KEGG_Signaling"),
                    ("tcga_d_ssgsea_reactome", "ssGSEA_Reactome_Signaling"),
                    ("cohens_d_kinase_mrna", "Kinase_Own_mRNA"),
                ],
            ),
            (
                "Method_Agnostic_Within_CPTAC_mRNASilent_MS_Truth (|d_CPTAC_mRNA|<0.3, |d_MS|>=0.4, p_MS<0.05)",
                (m_full["cptac_cohens_d_mrna"].abs() < 0.30) & (m_full["cptac_cohens_d_measured_ms_ksea"].abs() >= 0.40) & (m_full["cptac_p_measured_ms_ksea"] < 0.05),
                [
                    ("cptac_cohens_d_pred_ksea", "SCP2000_v2_KSEA_ProteinNormalized"),
                    ("cptac_cohens_d_pred_indep_mrna", "SCP2000_v2_Pred_Activity_Indep_mRNA"),
                    ("cptac_cohens_d_pred_activity", "SCP2000_v2_Pred_Total_Activity"),
                    ("cptac_d_progeny_mlm", "PROGENy_14Pathways_MLM_Top500"),
                    ("cptac_d_progeny_ulm", "PROGENy_14Pathways_ULM_Full"),
                    ("cptac_d_ssgsea_hallmark", "ssGSEA_MSigDB_Hallmark"),
                    ("cptac_d_ssgsea_kegg", "ssGSEA_KEGG_Signaling"),
                    ("cptac_d_ssgsea_reactome", "ssGSEA_Reactome_Signaling"),
                    ("cptac_cohens_d_mrna", "Kinase_Own_mRNA"),
                ],
            ),
            (
                "Method_Agnostic_All_Measured_MS_Hits (|d_MS|>=0.4, p_MS<0.05)",
                (m_full["cptac_cohens_d_measured_ms_ksea"].abs() >= 0.40) & (m_full["cptac_p_measured_ms_ksea"] < 0.05),
                [
                    ("cptac_cohens_d_pred_ksea", "SCP2000_v2_KSEA_ProteinNormalized"),
                    ("cptac_cohens_d_pred_indep_mrna", "SCP2000_v2_Pred_Activity_Indep_mRNA"),
                    ("cptac_cohens_d_pred_activity", "SCP2000_v2_Pred_Total_Activity"),
                    ("cptac_d_progeny_mlm", "PROGENy_14Pathways_MLM_Top500"),
                    ("cptac_d_progeny_ulm", "PROGENy_14Pathways_ULM_Full"),
                    ("cptac_d_ssgsea_hallmark", "ssGSEA_MSigDB_Hallmark"),
                    ("cptac_d_ssgsea_kegg", "ssGSEA_KEGG_Signaling"),
                    ("cptac_d_ssgsea_reactome", "ssGSEA_Reactome_Signaling"),
                    ("cptac_cohens_d_mrna", "Kinase_Own_mRNA"),
                ],
            ),
        ]:
            sub_g = m_full[gate_mask].copy()
            n_tot_gate = len(sub_g)
            if n_tot_gate < 5:
                continue
            y_ms = sub_g["cptac_cohens_d_measured_ms_ksea"].to_numpy(np.float64)
            v2_ref_col = col_map[0][0]
            xv_v2_ref = sub_g[v2_ref_col].to_numpy(np.float64)
            for col_c, m_lbl in col_map:
                xv = sub_g[col_c].to_numpy(np.float64)
                ok = np.isfinite(xv) & np.isfinite(y_ms) & (np.abs(y_ms) > 1e-8)
                n_cov_pairs = int(ok.sum())
                cov_422_n, cov_422_pct = coverage_lookup[m_lbl]
                if n_cov_pairs < 3:
                    continue
                hits = int((np.sign(xv[ok]) == np.sign(y_ms[ok])).sum())
                # Effective recall across all n_tot_gate pairs (unmapped pairs cannot recover the direction!)
                eff_hits_pct = round(100.0 * hits / max(n_tot_gate, 1), 2)
                b_p = float(stats.binomtest(hits, n_cov_pairs, 0.5, alternative="greater").pvalue)
                pr = float(stats.pearsonr(xv[ok], y_ms[ok])[0]) if np.std(xv[ok]) > 1e-8 else 0.0
                sr = float(stats.spearmanr(xv[ok], y_ms[ok]).statistic) if np.std(xv[ok]) > 1e-8 else 0.0
                # Matched same-pair v2 KSEA reference on exact ok subset!
                ok_v2 = ok & np.isfinite(xv_v2_ref)
                v2_same_pct = round(100.0 * float((np.sign(xv_v2_ref[ok_v2]) == np.sign(y_ms[ok_v2])).mean()), 2) if int(ok_v2.sum()) >= 3 else float("nan")
                v2_same_r = round(float(stats.pearsonr(xv_v2_ref[ok_v2], y_ms[ok_v2])[0]), 4) if int(ok_v2.sum()) >= 3 and np.std(xv_v2_ref[ok_v2]) > 1e-8 else float("nan")
                pw_bench_rows.append({
                    "cptac_split": sp_lbl,
                    "evaluation_stratum": gate_lbl,
                    "method": m_lbl,
                    "enzyme_coverage_of_422": f"{cov_422_n}/422 ({cov_422_pct:.1f}%)",
                    "n_total_truth_pairs": n_tot_gate,
                    "n_covered_pairs": n_cov_pairs,
                    "pair_coverage_pct": round(100.0 * n_cov_pairs / n_tot_gate, 1),
                    "covered_direction_concordance_pct": round(100.0 * hits / n_cov_pairs, 2),
                    "overall_truth_recovery_pct": eff_hits_pct,
                    "binomial_p": b_p,
                    "covered_pearson_r_vs_ms": round(pr, 4),
                    "covered_spearman_r_vs_ms": round(sr, 4),
                    "matched_subset_v2_ksea_concordance_pct": v2_same_pct,
                    "matched_subset_v2_ksea_pearson_r": v2_same_r,
                })

        # Intra-pathway specific effector kinase discrimination (e.g. KRAS -> RAF1 vs BRAF within MAPK)
        for pw_scheme_name, k_to_pw in [
            ("Same_PROGENy_Pathway", prog_kmap),
            ("Same_KEGG_Pathway", ssgsea_maps["KEGG"]["kin_to_set"]),
            ("Same_Reactome_Pathway", ssgsea_maps["Reactome"]["kin_to_set"]),
            ("Same_Hallmark_Set", ssgsea_maps["Hallmark"]["kin_to_set"]),
        ]:
            diff_ms_list = []
            diff_preds = {
                "SCP2000_v2_KSEA_ProteinNormalized": [],
                "SCP2000_v2_Pred_Activity_Indep_mRNA": [],
                "PROGENy_14Pathways_MLM_Top500": [],
                "ssGSEA_MSigDB_Hallmark": [],
                "ssGSEA_KEGG_Signaling": [],
                "ssGSEA_Reactome_Signaling": [],
                "Kinase_Own_mRNA": [],
            }
            for (ca_k, drv_k), grp in m_full.groupby(["cancer_type", "driver_gene"]):
                rows_g = grp.to_dict("records")
                for i1 in range(len(rows_g)):
                    r1 = rows_g[i1]
                    pw1 = k_to_pw.get(int(r1["kinase_idx"]))
                    if not pw1:
                        continue
                    for i2 in range(i1 + 1, len(rows_g)):
                        r2 = rows_g[i2]
                        pw2 = k_to_pw.get(int(r2["kinase_idx"]))
                        if pw2 != pw1:
                            continue
                        dms = float(r1["cptac_cohens_d_measured_ms_ksea"] - r2["cptac_cohens_d_measured_ms_ksea"])
                        if not math.isfinite(dms) or abs(dms) < 0.40:
                            continue
                        diff_ms_list.append(dms)
                        diff_preds["SCP2000_v2_KSEA_ProteinNormalized"].append(float(r1["cptac_cohens_d_pred_ksea"] - r2["cptac_cohens_d_pred_ksea"]))
                        diff_preds["SCP2000_v2_Pred_Activity_Indep_mRNA"].append(float(r1["cptac_cohens_d_pred_indep_mrna"] - r2["cptac_cohens_d_pred_indep_mrna"]))
                        diff_preds["PROGENy_14Pathways_MLM_Top500"].append(float(r1["cptac_d_progeny_mlm"] - r2["cptac_d_progeny_mlm"]))
                        diff_preds["ssGSEA_MSigDB_Hallmark"].append(float(r1["cptac_d_ssgsea_hallmark"] - r2["cptac_d_ssgsea_hallmark"]))
                        diff_preds["ssGSEA_KEGG_Signaling"].append(float(r1["cptac_d_ssgsea_kegg"] - r2["cptac_d_ssgsea_kegg"]))
                        diff_preds["ssGSEA_Reactome_Signaling"].append(float(r1["cptac_d_ssgsea_reactome"] - r2["cptac_d_ssgsea_reactome"]))
                        diff_preds["Kinase_Own_mRNA"].append(float(r1["cptac_cohens_d_mrna"] - r2["cptac_cohens_d_mrna"]))

            y_dm = np.asarray(diff_ms_list, dtype=np.float64)
            if len(y_dm) >= 5:
                for m_lbl, vals_l in diff_preds.items():
                    xv = np.asarray(vals_l, dtype=np.float64)
                    fin = np.isfinite(xv)
                    # Tie-aware pairwise ordering accuracy (0.5 on exact zero intra-pathway difference!)
                    wins = sum(1.0 if xv[j] * y_dm[j] > 1e-9 else (0.5 if abs(xv[j]) <= 1e-9 else 0.0) for j in np.flatnonzero(fin))
                    n_f = int(fin.sum())
                    acc_pct = round(100.0 * wins / max(n_f, 1), 2) if n_f > 0 else float("nan")
                    pr_d = round(float(stats.pearsonr(xv[fin], y_dm[fin])[0]), 4) if n_f >= 5 and np.std(xv[fin]) > 1e-8 else 0.0
                    intrapw_summary_rows.append({
                        "cptac_split": sp_lbl,
                        "shared_pathway_definition": pw_scheme_name,
                        "method": m_lbl,
                        "n_divergent_intrapathway_pairs_abs_delta_ms_ge_04": len(y_dm),
                        "n_evaluated": n_f,
                        "pairwise_effector_ordering_accuracy_pct": acc_pct,
                        "pearson_r_effector_delta_vs_ms": pr_d,
                    })

        # Specific canonical intra-pathway isoform pairs (KRAS -> RAF1 vs BRAF, MAP2K1 vs BRAF, MAPK1 vs BRAF; PTEN/PIK3CA -> AKT1 vs AKT2)
        for ca_ex, drv_ex, k_hi, k_lo in [
            ("LUAD", "KRAS", "RAF1", "BRAF"),
            ("PAAD", "KRAS", "RAF1", "BRAF"),
            ("COAD", "KRAS", "RAF1", "BRAF"),
            ("LUAD", "KRAS", "MAP2K1", "BRAF"),
            ("PAAD", "KRAS", "MAP2K1", "BRAF"),
            ("COAD", "KRAS", "MAPK1", "BRAF"),
            ("LUAD", "EGFR", "EGFR", "ERBB2"),
            ("UCEC", "PTEN", "AKT1", "AKT2"),
            ("BRCA", "PIK3CA", "AKT1", "AKT2"),
        ]:
            r_hi = m_full[(m_full["cancer_type"] == ca_ex) & (m_full["driver_gene"] == drv_ex) & (m_full["kinase"] == k_hi)]
            r_lo = m_full[(m_full["cancer_type"] == ca_ex) & (m_full["driver_gene"] == drv_ex) & (m_full["kinase"] == k_lo)]
            if len(r_hi) == 1 and len(r_lo) == 1:
                rh, rl = r_hi.iloc[0], r_lo.iloc[0]
                intrapw_exemplar_rows.append({
                    "cptac_split": sp_lbl,
                    "cancer_type": ca_ex,
                    "driver_gene": drv_ex,
                    "effector_A": k_hi,
                    "effector_B": k_lo,
                    "tcga_delta_v2_indep_mrna": round(float(rh["cohens_d_pred_activity_indep_mrna"] - rl["cohens_d_pred_activity_indep_mrna"]), 4),
                    "tcga_delta_v2_ksea": round(float(rh["cohens_d_ksea_protein_normalized"] - rl["cohens_d_ksea_protein_normalized"]), 4),
                    "cptac_delta_measured_ms_ksea": round(float(rh["cptac_cohens_d_measured_ms_ksea"] - rl["cptac_cohens_d_measured_ms_ksea"]), 4),
                    "cptac_delta_v2_ksea": round(float(rh["cptac_cohens_d_pred_ksea"] - rl["cptac_cohens_d_pred_ksea"]), 4),
                    "cptac_delta_v2_indep_mrna": round(float(rh["cptac_cohens_d_pred_indep_mrna"] - rl["cptac_cohens_d_pred_indep_mrna"]), 4),
                    "cptac_delta_progeny_mlm": round(float(rh["cptac_d_progeny_mlm"] - rl["cptac_d_progeny_mlm"]), 4),
                    "cptac_delta_ssgsea_kegg": round(float(rh["cptac_d_ssgsea_kegg"] - rl["cptac_d_ssgsea_kegg"]), 4),
                    "cptac_delta_kinase_mrna": round(float(rh["cptac_cohens_d_mrna"] - rl["cptac_cohens_d_mrna"]), 4),
                })

    pd.DataFrame(pw_bench_rows).to_csv(args.out_dir / "FIG3C_PROGENY_SSGSEA_CPTAC_BENCHMARK.tsv", sep="\t", index=False)
    pd.DataFrame(intrapw_summary_rows).to_csv(args.out_dir / "FIG3C_INTRAPATHWAY_EFFECTOR_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(intrapw_exemplar_rows).to_csv(args.out_dir / "FIG3C_INTRAPATHWAY_EFFECTOR_EXEMPLARS.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Stage 2B PROGENy & ssGSEA controls complete ({len(pw_bench_rows)} benchmark rows, {len(intrapw_summary_rows)} intra-pathway rows).", flush=True)

    # =========================================================================
    # STAGE 3: Closed-Loop Validation #2 — DepMap 26Q1 CRISPR Essentiality & GDSC2 Drug Sensitivity
    # =========================================================================
    dm_cache = np.load(WS / "experiments/bulk/scp2000_release/depmap_wt_rescreen/results_p24full3s_20261128/depmap_1707_v1_rna_cache.npz", allow_pickle=False)
    dm_ids = dm_cache["common_ids"].astype(str)
    dm_q = dm_cache["R_mat"].astype(np.float32)
    dm_f_v1 = dm_cache["F_mat"].astype(np.float32)
    if is_smoke:
        dm_keep = np.arange(min(64, len(dm_ids)))
        dm_ids = dm_ids[dm_keep]
        dm_q = dm_q[dm_keep]
        dm_f_v1 = dm_f_v1[dm_keep]

    s3_mod = G4._load_mod("_s3_dm", G4.AGY_STEP3)
    maps_dm = s3_mod.build_site_and_kinase_maps()
    axis_keys_33 = np.asarray(maps_dm["site_keys"][:33101], dtype=str)
    sc_lookup = {str(k): i for i, k in enumerate(ds.scored_site_keys)}
    ax_valid = np.flatnonzero([k in sc_lookup for k in axis_keys_33])
    sc_for_ax = np.array([sc_lookup[axis_keys_33[c]] for c in ax_valid], dtype=np.int64)

    dm_rz = proj.quantile_to_fit_z(dm_q, within_cohort_center=False)
    dm_gids = np.full(len(dm_ids), 950, dtype=np.int64)
    dm_pri, dm_dp = proj.build_priors_and_dp(dm_rz, dm_gids)
    dm_f0_sc = np.zeros((len(dm_ids), len(ds.scored_site_keys)), dtype=np.float32)
    dm_f0_sc[:, sc_for_ax] = dm_f_v1[:, ax_valid]

    dm_pred = M12.predict_ensemble_ablated(
        p22_seeds, ds, dm_rz, dm_pri, dm_dp, dm_f0_sc, dm_gids,
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="full",
    )
    dm_kdir = dm_pred["E"][:, perm_422]
    dm_ppath = dm_pred["P_pathway"][:, perm_422]
    dm_ksea = compute_ksea_on_422_axis(dm_pred["D_shared"], kdir_names, kin_to_sc)
    dm_ksea_y = compute_ksea_on_422_axis(dm_pred["Y"], kdir_names, kin_to_sc)
    dm_mrna = _extract_mrna_422(dm_rz)
    progeny_tsv = ref_pw_dir / "progeny_human_full.tsv"
    dm_pmlm_422: Optional[np.ndarray] = None
    if progeny_tsv.is_file():
        dm_mat_g, _, dm_g_idx = FPB.prepare_gene_expression_matrix(dm_rz, proj.rna_keys)
        dm_prog_mlm, _, dm_prog_srcs = FPB.compute_progeny_numpy(dm_mat_g, dm_g_idx, progeny_tsv)
        dm_prog_src_idx = {s: j for j, s in enumerate(dm_prog_srcs)}
        dm_pmlm_422 = np.full((len(dm_prog_mlm), len(kinases_422)), np.nan, dtype=np.float32)
        for k_i, hk in enumerate(raw_hgnc_422):
            pw = FPB.KINASE_TO_PROGENY_PATHWAY.get(hk)
            if pw and pw in dm_prog_src_idx:
                dm_pmlm_422[:, k_i] = dm_prog_mlm[:, dm_prog_src_idx[pw]]
        del dm_mat_g

    # Load CRISPRGeneEffect.csv, OmicsSomaticMutations.csv, OmicsCNGene.csv, Model.csv, GDSC2, and unseen cell line masks
    crispr_raw = pd.read_csv(WS / "01_data/functional_genomics/raw/depmap_26q1/CRISPRGeneEffect.csv")
    crispr_raw = crispr_raw.rename(columns={crispr_raw.columns[0]: "ModelID"}).drop_duplicates("ModelID").set_index("ModelID")
    crispr_raw.columns = [str(c).split(" (")[0].strip().upper() for c in crispr_raw.columns]

    dm_meta = pd.read_csv(WS / "01_data/functional_genomics/raw/depmap_26q1/Model.csv").drop_duplicates("ModelID").set_index("ModelID")
    dm_mut = pd.read_csv(WS / "01_data/functional_genomics/raw/depmap_26q1/OmicsSomaticMutations.csv")
    dm_cn = pd.read_csv(WS / "01_data/functional_genomics/raw/depmap_26q1/OmicsCNGene.csv").drop_duplicates("ModelID").set_index("ModelID")
    dm_cn.columns = [str(c).split(" (")[0].strip().upper() for c in dm_cn.columns]

    exp_p2 = set(pd.read_csv(WS / "experiments/bulk/v2_phase2_multidomain_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv", sep="\t")["ModelID"].astype(str))
    exp_v21 = set(pd.read_csv(WS / "experiments/bulk/v2_phase21_full_human_cache_20261125/TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv", sep="\t")["ModelID"].astype(str))
    exp_strict = exp_p2 | exp_v21

    # Load GDSC2 drug sensitivity (-LN_IC50 = potency)
    norm_cl = lambda x: "".join(ch for ch in str(x).upper() if ch.isalnum())
    cl_alias, cl_amb = {}, set()
    for fld in ("CellLineName", "StrippedCellLineName", "CCLEName"):
        if fld in dm_meta.columns:
            for mid, val in dm_meta[fld].dropna().items():
                k = norm_cl(val)
                if k in cl_alias and cl_alias[k] != mid:
                    cl_amb.add(k)
                else:
                    cl_alias[k] = mid
    cl_alias = {k: v for k, v in cl_alias.items() if k not in cl_amb}
    gdsc_raw = pd.read_csv(WS / "01_data/drug_response/raw/gdsc/GDSC2_fitted_dose_response_24Jul22.csv")
    gdsc_raw["ModelID"] = gdsc_raw["CELL_LINE_NAME"].map(lambda n: cl_alias.get(norm_cl(n)))
    gdsc_raw["drug_clean"] = gdsc_raw["DRUG_NAME"].astype(str).str.lower().str.strip()
    gdsc_df = gdsc_raw.dropna(subset=["ModelID", "drug_clean", "LN_IC50"]).groupby(["ModelID", "drug_clean"], as_index=False)["LN_IC50"].mean()

    dm_id_to_row = {m: i for i, m in enumerate(dm_ids)}
    dm_mut_sets: Dict[str, Set[str]] = defaultdict(set)
    for gs, grp in dm_mut.groupby(dm_mut["HugoSymbol"].astype(str).str.upper()):
        dm_mut_sets[gs] = set(grp["ModelID"].astype(str))

    # 3A: Somatic Driver -> mRNA-Silent Effector Kinase -> CRISPR Essentiality (-GeneEffect) & GDSC2 Potency (-LN_IC50)
    driver_effector_tests = [
        ("KRAS", "MAP2K1", "trametinib"), ("KRAS", "MAPK1", "sch772984"), ("KRAS", "RAF1", "pd0325901"),
        ("BRAF", "MAP2K1", "trametinib"), ("BRAF", "MAPK1", "ulixertinib"), ("BRAF", "BRAF", "dabrafenib"),
        ("NRAS", "MAP2K1", "trametinib"), ("NRAS", "MAPK1", "pd0325901"),
        ("PIK3CA", "AKT1", "ipatasertib"), ("PIK3CA", "PIK3CA", "alpelisib"), ("PIK3CA", "MTOR", "AZD8055".lower()),
        ("PTEN", "AKT1", "mk-2206"), ("PTEN", "AKT2", "ipatasertib"), ("PTEN", "PIK3CB", "azd8186"),
        ("EGFR", "EGFR", "afatinib"), ("EGFR", "MAP2K1", "sapitinib"), ("EGFR", "PTPN11", "gefitinib"),
        ("ERBB2", "ERBB2", "afatinib"), ("ERBB2", "AKT1", "sapitinib"),
        ("RB1", "CDK2", "dinaciclib"), ("RB1", "CHEK1", "azd7762"), ("RB1", "AURKA", "alisertib"), ("RB1", "AURKB", "tozasertib"),
        ("TP53", "CHEK1", "mk-8776"), ("TP53", "WEE1", "adavosertib"),
    ]
    crispr_mids_common = [m for m in dm_ids if m in crispr_raw.index and m in dm_cn.index]
    dm_drv_rows = []
    for drv_g, eff_k, drg_n in driver_effector_tests:
        if eff_k not in kin_idx_422 or eff_k not in crispr_raw.columns:
            continue
        k_j = kin_idx_422[eff_k]
        for str_tag, mids_pool in [
            ("All_Profiled_CellLines", crispr_mids_common),
            ("Strictly_Unseen_NonMS_CellLines", [m for m in crispr_mids_common if m not in exp_strict]),
        ]:
            if len(mids_pool) < 25:
                continue
            r_idx = np.array([dm_id_to_row[m] for m in mids_pool], dtype=int)
            alt_m = np.array([
                (m in dm_mut_sets[drv_g])
                or (drv_g in ONCOGENE_AMP_DRIVERS and drv_g in dm_cn.columns and float(dm_cn.loc[m, drv_g]) >= 2.0)
                or (drv_g in TSG_HOMDEL_DRIVERS and drv_g in dm_cn.columns and float(dm_cn.loc[m, drv_g]) <= -1.2)
                for m in mids_pool
            ], dtype=bool)
            wt_m = ~alt_m
            if int(alt_m.sum()) < (3 if is_smoke else 8) or int(wt_m.sum()) < 10:
                continue

            # Essentiality = -CRISPRGeneEffect (higher => stronger cell killing upon knockout)
            ess_vec = -crispr_raw.loc[mids_pool, eff_k].to_numpy(np.float64)
            mat_5 = np.column_stack([
                dm_mrna[r_idx, k_j],
                dm_kdir[r_idx, k_j],
                dm_ppath[r_idx, k_j],
                dm_ksea[r_idx, k_j],
                ess_vec,
            ])
            d_5, p_5 = two_group_cohens_d_vec(mat_5, alt_m, wt_m)

            # Optional GDSC2 drug potency (-LN_IC50)
            sub_g = gdsc_df[(gdsc_df["drug_clean"] == drg_n) & (gdsc_df["ModelID"].isin(set(mids_pool)))].set_index("ModelID")
            d_drg, p_drg, n_drg = float("nan"), float("nan"), 0
            if len(sub_g) >= 20:
                g_mids = [m for m in mids_pool if m in sub_g.index]
                alt_g = np.array([
                    (m in dm_mut_sets[drv_g])
                    or (drv_g in ONCOGENE_AMP_DRIVERS and drv_g in dm_cn.columns and float(dm_cn.loc[m, drv_g]) >= 2.0)
                    or (drv_g in TSG_HOMDEL_DRIVERS and drv_g in dm_cn.columns and float(dm_cn.loc[m, drv_g]) <= -1.2)
                    for m in g_mids
                ], dtype=bool)
                if int(alt_g.sum()) >= 5 and int((~alt_g).sum()) >= 8:
                    pot_v = (-sub_g.loc[g_mids, "LN_IC50"].to_numpy(np.float64))[:, None]
                    dg_v, pg_v = two_group_cohens_d_vec(pot_v, alt_g, ~alt_g)
                    d_drg, p_drg, n_drg = float(dg_v[0]), float(pg_v[0]), len(g_mids)

            dm_drv_rows.append({
                "stratum": str_tag,
                "driver_gene": drv_g,
                "effector_kinase": eff_k,
                "matched_inhibitor": drg_n,
                "n_altered": int(alt_m.sum()),
                "n_wildtype": int(wt_m.sum()),
                "cohens_d_effector_mrna": round(float(d_5[0]), 4) if math.isfinite(d_5[0]) else float("nan"),
                "cohens_d_pred_activity": round(float(d_5[1]), 4) if math.isfinite(d_5[1]) else float("nan"),
                "cohens_d_pred_indep_mrna": round(float(d_5[2]), 4) if math.isfinite(d_5[2]) else float("nan"),
                "p_pred_indep_mrna": float(p_5[2]) if math.isfinite(p_5[2]) else float("nan"),
                "cohens_d_pred_ksea": round(float(d_5[3]), 4) if math.isfinite(d_5[3]) else float("nan"),
                "cohens_d_crispr_essentiality": round(float(d_5[4]), 4) if math.isfinite(d_5[4]) else float("nan"),
                "p_crispr_essentiality": float(p_5[4]) if math.isfinite(p_5[4]) else float("nan"),
                "n_gdsc2": n_drg,
                "cohens_d_gdsc2_potency": round(d_drg, 4) if math.isfinite(d_drg) else float("nan"),
                "p_gdsc2_potency": p_drg,
            })

    # 3B: Continuous & Wild-Type Cryptic Pathway Addiction: Predicted Signaling vs Kinase mRNA -> CRISPR Essentiality
    crispr_targets = [
        ("MAPK1", ["BRAF", "KRAS", "NRAS"]),
        ("MAP2K1", ["BRAF", "KRAS", "NRAS"]),
        ("BRAF", ["BRAF"]),
        ("RAF1", ["KRAS", "NRAS", "BRAF"]),
        ("EGFR", ["EGFR", "ERBB2"]),
        ("ERBB2", ["EGFR", "ERBB2"]),
        ("SRC", ["EGFR", "ERBB2"]),
        ("PTK2", ["EGFR", "ERBB2"]),
        ("IGF1R", ["PIK3CA", "PTEN"]),
        ("AKT1", ["PIK3CA", "PTEN", "AKT1"]),
        ("AKT2", ["PIK3CA", "PTEN"]),
        ("MTOR", ["PIK3CA", "PTEN"]),
        ("CDK4", ["RB1", "CCND1", "CDK4"]),
        ("CDK6", ["RB1", "CDK6"]),
        ("CDK2", ["RB1", "CCNE1"]),
        ("CHEK1", ["TP53", "RB1"]),
        ("WEE1", ["TP53", "RB1"]),
        ("FGFR1", ["FGFR1"]),
        ("FGFR2", ["FGFR2"]),
        ("MET", ["MET"]),
        ("ABL1", ["ABL1"]),
        ("FLT3", ["FLT3"]),
        ("BTK", ["BTK"]),
        ("JAK2", ["JAK2"]),
    ]
    dm_cont_rows = []
    for k_tgt, wt_excl_genes in crispr_targets:
        if k_tgt not in kin_idx_422 or k_tgt not in crispr_raw.columns:
            continue
        kj = kin_idx_422[k_tgt]
        for str_lbl, pool_fn in [
            ("All_CellLines", lambda m: True),
            ("Strictly_Unseen_NonMS_All", lambda m: m not in exp_strict),
            ("Driver_WildType_CellLines", lambda m: not any((m in dm_mut_sets[g]) or (g in dm_cn.columns and float(dm_cn.loc[m, g]) >= 2.0) for g in wt_excl_genes)),
            ("Strictly_Unseen_NonMS_Driver_WT", lambda m: (m not in exp_strict) and (not any((m in dm_mut_sets[g]) or (g in dm_cn.columns and float(dm_cn.loc[m, g]) >= 2.0) for g in wt_excl_genes))),
        ]:
            m_sub = [m for m in crispr_mids_common if pool_fn(m)]
            if len(m_sub) < 25:
                continue
            r_ix = np.array([dm_id_to_row[m] for m in m_sub], dtype=int)
            y_ess = -crispr_raw.loc[m_sub, k_tgt].to_numpy(np.float64)
            x_mrna = dm_mrna[r_ix, kj].astype(np.float64)

            for mod_name, x_vec in [
                ("Kinase_mRNA", x_mrna),
                ("Pred_Kinase_Activity", dm_kdir[r_ix, kj].astype(np.float64)),
                ("Pred_Activity_Indep_mRNA", dm_ppath[r_ix, kj].astype(np.float64)),
                ("KSEA_Protein_Normalized", dm_ksea[r_ix, kj].astype(np.float64)),
                ("KSEA_Total_Phospho", dm_ksea_y[r_ix, kj].astype(np.float64)),
            ]:
                ok = np.isfinite(x_vec) & np.isfinite(y_ess) & np.isfinite(x_mrna)
                if int(ok.sum()) < 25 or np.std(x_vec[ok]) < 1e-8 or np.std(y_ess[ok]) < 1e-8:
                    continue
                rho, sp_p = stats.spearmanr(x_vec[ok], y_ess[ok])
                # Partial Spearman controlling for kinase mRNA
                if mod_name == "Kinase_mRNA" or np.std(x_mrna[ok]) < 1e-8:
                    prho_mrna, pp_mrna = float("nan"), float("nan")
                else:
                    rx = stats.rankdata(x_vec[ok])
                    ry = stats.rankdata(y_ess[ok])
                    rm = stats.rankdata(x_mrna[ok])
                    A = np.column_stack([np.ones(len(rm)), rm])
                    rx_res = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
                    ry_res = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
                    prho_mrna, pp_mrna = stats.pearsonr(rx_res, ry_res)

                zv = (x_vec[ok] - np.mean(x_vec[ok])) / np.std(x_vec[ok])
                hi = y_ess[ok][zv >= 1.25]
                lo = y_ess[ok][zv < 1.25]
                delta_ess = float(np.median(hi) - np.median(lo)) if len(hi) >= 3 and len(lo) >= 10 else float("nan")
                mwu_p = float(stats.mannwhitneyu(hi, lo, alternative="greater").pvalue) if len(hi) >= 3 and len(lo) >= 10 else float("nan")

                dm_cont_rows.append({
                    "stratum": str_lbl,
                    "target_kinase": k_tgt,
                    "readout": mod_name,
                    "n_cell_lines": int(ok.sum()),
                    "spearman_r_vs_crispr_essentiality": round(float(rho), 4),
                    "spearman_p": float(sp_p),
                    "partial_spearman_over_mrna": round(float(prho_mrna), 4) if math.isfinite(prho_mrna) else float("nan"),
                    "partial_p_over_mrna": float(pp_mrna) if math.isfinite(pp_mrna) else float("nan"),
                    "outlier_z125_delta_essentiality": round(delta_ess, 4) if math.isfinite(delta_ess) else float("nan"),
                    "outlier_mwu_p": mwu_p,
                })

    # Explicit KRAS-mutant vs WT intra-pathway RAF1 (CRAF) vs BRAF CRISPR dependency contrast in DepMap 26Q1
    if "RAF1" in crispr_raw.columns and "BRAF" in crispr_raw.columns and "RAF1" in kin_idx_422 and "BRAF" in kin_idx_422:
        kras_rows_dm = []
        for str_t, mids_p in [
            ("All_Profiled_CellLines", crispr_mids_common),
            ("Strictly_Unseen_NonMS_CellLines", [m for m in crispr_mids_common if m not in exp_strict]),
        ]:
            if len(mids_p) < 25:
                continue
            r_ix = np.array([dm_id_to_row[m] for m in mids_p], dtype=int)
            kras_alt = np.array([(m in dm_mut_sets["KRAS"]) and (m not in dm_mut_sets["BRAF"]) for m in mids_p], dtype=bool)
            kras_wt = np.array([(m not in dm_mut_sets["KRAS"]) and (m not in dm_mut_sets["BRAF"]) and (m not in dm_mut_sets["NRAS"]) for m in mids_p], dtype=bool)
            if int(kras_alt.sum()) >= 5 and int(kras_wt.sum()) >= 10:
                j_raf1, j_braf = kin_idx_422["RAF1"], kin_idx_422["BRAF"]
                ess_diff = (-crispr_raw.loc[mids_p, "RAF1"].to_numpy(np.float64)) - (-crispr_raw.loc[mids_p, "BRAF"].to_numpy(np.float64))
                etr_diff = dm_ppath[r_ix, j_raf1].astype(np.float64) - dm_ppath[r_ix, j_braf].astype(np.float64)
                ksea_diff = dm_ksea[r_ix, j_raf1].astype(np.float64) - dm_ksea[r_ix, j_braf].astype(np.float64)
                mrna_diff = dm_mrna[r_ix, j_raf1].astype(np.float64) - dm_mrna[r_ix, j_braf].astype(np.float64)
                d_mat = np.column_stack([ess_diff, etr_diff, ksea_diff, mrna_diff])
                dv, pv = two_group_cohens_d_vec(d_mat, kras_alt, kras_wt)
                d_progeny_raf1_minus_braf = float("nan")
                if dm_pmlm_422 is not None:
                    prog_raf1 = dm_pmlm_422[r_ix, j_raf1].astype(np.float64)
                    prog_braf = dm_pmlm_422[r_ix, j_braf].astype(np.float64)
                    d_prog_pair, _ = two_group_cohens_d_vec(
                        np.column_stack([prog_raf1, prog_braf]), kras_alt, kras_wt
                    )
                    if math.isfinite(d_prog_pair[0]) and math.isfinite(d_prog_pair[1]):
                        d_progeny_raf1_minus_braf = round(float(d_prog_pair[0] - d_prog_pair[1]), 4)
                kras_rows_dm.append({
                    "stratum": str_t,
                    "n_kras_mut_braf_wt": int(kras_alt.sum()),
                    "n_ras_raf_wt": int(kras_wt.sum()),
                    "cohens_d_crispr_RAF1_minus_BRAF": round(float(dv[0]), 4),
                    "p_crispr_RAF1_minus_BRAF": float(pv[0]),
                    "cohens_d_v2_indep_mrna_RAF1_minus_BRAF": round(float(dv[1]), 4),
                    "p_v2_indep_mrna_RAF1_minus_BRAF": float(pv[1]),
                    "cohens_d_v2_ksea_RAF1_minus_BRAF": round(float(dv[2]), 4),
                    "cohens_d_progeny_MAPK_RAF1_minus_BRAF": d_progeny_raf1_minus_braf,
                    "cohens_d_mrna_RAF1_minus_BRAF": round(float(dv[3]), 4),
                })
        pd.DataFrame(kras_rows_dm).to_csv(args.out_dir / "DEPMAP_KRAS_RAF1_VS_BRAF_DISCRIMINATION.tsv", sep="\t", index=False)

    pd.DataFrame(dm_drv_rows).to_csv(args.out_dir / "DEPMAP_DRIVER_MRNA_SILENT_CRISPR_GDSC2.tsv", sep="\t", index=False)
    pd.DataFrame(dm_cont_rows).to_csv(args.out_dir / "DEPMAP_SIGNALING_VS_MRNA_CRISPR_STRATIFICATION.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Stage 3 DepMap CRISPR+GDSC2 validation complete.", flush=True)

    # =========================================================================
    # STAGE 4: Closed-Loop Validation #3 — BeatAML Somatic Genotype -> MS Phospho -> Ex Vivo Drug Killing
    # =========================================================================
    ba_dir = WS / "01_data/03_results/atlas/bulk/beataml_frozen_v1"
    with h5py.File(ba_dir / "rna_reference_quantile.h5", "r") as f:
        ba_uuids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_id"][:]], dtype=str)
        ba_q = f["rna_reference_quantile"][:].astype(np.float32)

    ba_v1_h5 = WS / "NONEXISTENT_USE_F_TEACHER.h5"
    ba_f0_33k = np.zeros((len(ba_uuids), len(ds.scored_site_keys)), dtype=np.float32)
    has_v1_ba = np.zeros(len(ba_uuids), dtype=bool)
    if ba_v1_h5.is_file():
        with h5py.File(ba_v1_h5, "r") as f:
            v1_sids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_ids"][:]]
            v1_skeys = [x.decode() if isinstance(x, bytes) else str(x) for x in f["site_keys"][:]]
            v1_pos = {s: i for i, s in enumerate(v1_sids)}
            sk_pos = {k: i for i, k in enumerate(v1_skeys)}
            sc_c = [i for i, k in enumerate(ds.scored_site_keys) if k in sk_pos]
            v1_c = [sk_pos[ds.scored_site_keys[i]] for i in sc_c]
            f_full = f["F"][:]
            for r_i, u in enumerate(ba_uuids):
                if u in v1_pos:
                    ba_f0_33k[r_i, sc_c] = f_full[v1_pos[u], v1_c]
                    has_v1_ba[r_i] = True

    if is_smoke:
        ba_uuids = ba_uuids[:120]
        ba_q = ba_q[:120]
        ba_f0_33k = ba_f0_33k[:120]
        has_v1_ba = has_v1_ba[:120]
    ba_rz = proj.quantile_to_fit_z(ba_q, within_cohort_center=False)
    ba_gids = np.full(len(ba_uuids), 930, dtype=np.int64)
    ba_pri, ba_dp = proj.build_priors_and_dp(ba_rz, ba_gids)
    if not has_v1_ba.all():
        raw_dp_b, _, _ = C._predict_rna_proteins(WS, ba_rz[~has_v1_ba], proj.rna_keys)
        fref_ba = dict(np.load(_scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/F_REFERENCE.npz"), allow_pickle=False))
        ba_f0_33k[~has_v1_ba] = (
            fref_ba["F_mean"][None, :] + fref_ba["F_beta"][None, :] * raw_dp_b[:, fref_ba["site_parent_index"]]
        ).astype(np.float32)

    ba_pred = M12.predict_ensemble_ablated(
        p22_seeds, ds, ba_rz, ba_pri, ba_dp, ba_f0_33k, ba_gids,
        ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids, ablation="full",
    )
    ba_kdir = ba_pred["E"][:, perm_422]
    ba_ppath = ba_pred["P_pathway"][:, perm_422]
    ba_ksea = compute_ksea_on_422_axis(ba_pred["D_shared"], kdir_names, kin_to_sc)
    ba_mrna = _extract_mrna_422(ba_rz)

    bridge = pd.read_csv(WS / "01_data/03_results/atlas/bulk/atlas_v1_build/patient_extensions/beataml/beataml_legacy_uuid_identity_bridge.tsv", sep="\t")
    bar_to_ba = {str(r["dbgap_rnaseq_sample"]): i for i, u in enumerate(ba_uuids) for _, r in [] }
    uuid_to_bar = dict(zip(bridge["legacy_expression_uuid"].astype(str), bridge["dbgap_rnaseq_sample"].astype(str)))
    bar_to_ba = {uuid_to_bar[u]: i for i, u in enumerate(ba_uuids) if u in uuid_to_bar and pd.notna(uuid_to_bar[u])}

    clin_ba = FPB.read_xlsx_stdlib(
        WS / "01_data/01_raw/bulk/clinical/beataml/beataml_wv1to4_clinical.xlsx",
        sheet_name="summary",
        fallback_tsv=WS / "01_data/02_processed/pathway_references_20261129/beataml_wv1to4_clinical_summary.tsv",
    )
    clin_ba = clin_ba.dropna(subset=["dbgap_rnaseq_sample"]).copy()
    clin_ba["ba_row"] = clin_ba["dbgap_rnaseq_sample"].astype(str).map(bar_to_ba)
    clin_ba = clin_ba.dropna(subset=["ba_row"]).drop_duplicates("dbgap_subject_id").reset_index(drop=True)
    clin_ba["ba_row"] = clin_ba["ba_row"].astype(int)

    # Load PDC000478 measured phospho & ex vivo drug AUCs
    sys.path.insert(0, str(WS / "experiments/bulk/scp2000_release/beataml_4modality/code"))
    try:
        from p2_beataml_4modality import _build_pdc000478_on_scored_axis
    except ImportError as exc:
        raise RuntimeError(
            "Tier-2 BeatAML raw 4-modality builder (`p2_beataml_4modality`) requires controlled PDC000478 raw data under SCP2000_RAW_COHORTS_ROOT."
        ) from exc
    p478_sids, p478_y, _ = _build_pdc000478_on_scored_axis(WS, list(ds.scored_site_keys))
    p478_ksea = compute_ksea_on_422_axis(p478_y, kdir_names, kin_to_sc)
    p478_map = {s: i for i, s in enumerate(p478_sids)}
    inter_ba = pd.read_csv(WS / "experiments/survival/beataml_public_rna_phospho_drug/metrics/beataml_patient_modality_intersection.tsv", sep="\t")
    bar_to_p478 = {}
    for _, r in inter_ba[inter_ba["has_pdc_phospho_column"] & inter_ba["has_rna"]].iterrows():
        bs = str(r["dbgap_rnaseq_sample"])
        ps = str(r["pdc_aliquot_id"])
        if ps in p478_map:
            bar_to_p478[bs] = p478_map[ps]

    oof12 = pd.read_csv(WS / "experiments/survival/beataml_public_rna_phospho_drug/metrics/public_perturbation_overlap_drug_modality_screen_oof.tsv", sep="\t")
    oof_auc = oof12.groupby(["inhibitor", "sample_id"])["observed_auc"].first().reset_index()
    qz_oof = pd.read_csv(WS / "experiments/survival/beataml_public_rna_phospho_drug/metrics/quizartinib_measured_upper_bound_oof_predictions.tsv", sep="\t")
    qz_auc = qz_oof.groupby("sample_id")["observed_auc"].first().reset_index()
    qz_auc["inhibitor"] = "Quizartinib (AC220)"
    ba_drugs = pd.concat([oof_auc, qz_auc[["inhibitor", "sample_id", "observed_auc"]]], ignore_index=True)

    # Parse BeatAML somatic genotypes
    vs_str = clin_ba["variantSummary"].fillna("").astype(str).str.upper()
    has_vs = clin_ba["variantSummary"].notna() | clin_ba["FLT3-ITD"].notna() | clin_ba["NPM1"].notna()
    ba_genotypes: Dict[str, np.ndarray] = {
        "FLT3_ITD": clin_ba["FLT3-ITD"].astype(str).str.lower().eq("positive").to_numpy(),
        "NPM1": clin_ba["NPM1"].astype(str).str.lower().eq("positive").to_numpy(),
        "NRAS": vs_str.str.contains(r"(?:^|\|)NRAS(?:\||$|\s|\()", regex=True).to_numpy(),
        "KRAS": vs_str.str.contains(r"(?:^|\|)KRAS(?:\||$|\s|\()", regex=True).to_numpy(),
        "PTPN11": vs_str.str.contains(r"(?:^|\|)PTPN11(?:\||$|\s|\()", regex=True).to_numpy(),
        "RAS_MAPK_Pathway": vs_str.str.contains(r"(?:^|\|)(?:NRAS|KRAS|PTPN11|NF1)(?:\||$|\s|\()", regex=True).to_numpy(),
        "TP53": (clin_ba["TP53"].notna() | vs_str.str.contains(r"(?:^|\|)TP53(?:\||$|\s|\()", regex=True)).to_numpy(),
        "RUNX1": (clin_ba["RUNX1"].notna() | vs_str.str.contains(r"(?:^|\|)RUNX1(?:\||$|\s|\()", regex=True)).to_numpy(),
        "ASXL1": (clin_ba["ASXL1"].notna() | vs_str.str.contains(r"(?:^|\|)ASXL1(?:\||$|\s|\()", regex=True)).to_numpy(),
        "IDH1_or_IDH2": vs_str.str.contains(r"(?:^|\|)(?:IDH1|IDH2)(?:\||$|\s|\()", regex=True).to_numpy(),
    }

    ba_geno_tests = [
        ("FLT3_ITD", "FLT3", "Quizartinib (AC220)"),
        ("FLT3_ITD", "MAPK1", "Quizartinib (AC220)"),
        ("FLT3_ITD", "MAP2K1", "Trametinib (GSK1120212)"),
        ("FLT3_ITD", "EGFR", "Erlotinib"),  # negative control: epithelial RTK in AML!
        ("RAS_MAPK_Pathway", "MAP2K1", "Trametinib (GSK1120212)"),
        ("RAS_MAPK_Pathway", "MAP2K2", "Selumetinib (AZD6244)"),
        ("RAS_MAPK_Pathway", "MAPK1", "Selumetinib (AZD6244)"),
        ("RAS_MAPK_Pathway", "MAPK3", "Trametinib (GSK1120212)"),
        ("NRAS", "MAP2K1", "Trametinib (GSK1120212)"),
        ("NRAS", "MAPK1", "Selumetinib (AZD6244)"),
        ("NPM1", "FLT3", "Quizartinib (AC220)"),
        ("NPM1", "CDK1", "Bortezomib (Velcade)"),
        ("TP53", "CHEK1", "Bortezomib (Velcade)"),
        ("TP53", "CDK1", "Bortezomib (Velcade)"),
        ("RUNX1", "LYN", "Dasatinib"),
        ("RUNX1", "SRC", "Dasatinib"),
    ]

    ba_rows_idx = clin_ba["ba_row"].to_numpy(int)
    ba_bars_vec = clin_ba["dbgap_rnaseq_sample"].astype(str).tolist()
    ba_loop_rows = []

    for g_name, k_name, inh_name in ba_geno_tests:
        if k_name not in kin_idx_422:
            continue
        kj = kin_idx_422[k_name]
        g_vec = ba_genotypes[g_name]
        elig = has_vs.to_numpy(bool)
        alt = g_vec & elig
        wt = (~g_vec) & elig
        if int(alt.sum()) < (3 if is_smoke else 6) or int(wt.sum()) < 15:
            continue

        m4 = np.column_stack([
            ba_mrna[ba_rows_idx, kj],
            ba_kdir[ba_rows_idx, kj],
            ba_ppath[ba_rows_idx, kj],
            ba_ksea[ba_rows_idx, kj],
        ])
        d4, p4 = two_group_cohens_d_vec(m4, alt, wt)

        # Measured PDC000478 KSEA
        p478_vec = np.array([p478_ksea[bar_to_p478[b], kj] if b in bar_to_p478 else np.nan for b in ba_bars_vec], dtype=np.float64)[:, None]
        dm_ms, pm_ms = two_group_cohens_d_vec(p478_vec, alt, wt)

        # Ex vivo drug sensitivity (-observed_auc: higher => stronger blast killing)
        sub_inh = ba_drugs[ba_drugs["inhibitor"] == inh_name].set_index("sample_id")["observed_auc"].to_dict()
        drg_vec = np.array([-float(sub_inh[b]) if b in sub_inh else np.nan for b in ba_bars_vec], dtype=np.float64)[:, None]
        dd_ba, pd_ba = two_group_cohens_d_vec(drg_vec, alt, wt)

        ba_loop_rows.append({
            "genotype": g_name,
            "target_kinase": k_name,
            "ex_vivo_inhibitor": inh_name,
            "n_mut_rna": int(alt.sum()),
            "n_wt_rna": int(wt.sum()),
            "cohens_d_kinase_mrna": round(float(d4[0]), 4) if math.isfinite(d4[0]) else float("nan"),
            "p_kinase_mrna": float(p4[0]) if math.isfinite(p4[0]) else float("nan"),
            "cohens_d_pred_activity": round(float(d4[1]), 4) if math.isfinite(d4[1]) else float("nan"),
            "cohens_d_pred_indep_mrna": round(float(d4[2]), 4) if math.isfinite(d4[2]) else float("nan"),
            "p_pred_indep_mrna": float(p4[2]) if math.isfinite(p4[2]) else float("nan"),
            "cohens_d_pred_ksea": round(float(d4[3]), 4) if math.isfinite(d4[3]) else float("nan"),
            "p_pred_ksea": float(p4[3]) if math.isfinite(p4[3]) else float("nan"),
            "n_mut_measured_ms": int((alt & np.isfinite(p478_vec[:, 0])).sum()),
            "cohens_d_measured_cptac_ksea": round(float(dm_ms[0]), 4) if math.isfinite(dm_ms[0]) else float("nan"),
            "p_measured_cptac_ksea": float(pm_ms[0]) if math.isfinite(pm_ms[0]) else float("nan"),
            "n_mut_ex_vivo_drug": int((alt & np.isfinite(drg_vec[:, 0])).sum()),
            "cohens_d_ex_vivo_sensitivity": round(float(dd_ba[0]), 4) if math.isfinite(dd_ba[0]) else float("nan"),
            "p_ex_vivo_sensitivity": float(pd_ba[0]) if math.isfinite(pd_ba[0]) else float("nan"),
        })

    df_ba_loop = pd.DataFrame(ba_loop_rows)
    df_ba_loop.to_csv(args.out_dir / "BEATAML_GENOTYPE_SIGNALING_MS_DRUG_LOOP.tsv", sep="\t", index=False)

    # Master metrics summary for Fig. 3
    n_tot_sig_etr05 = int(sig_etr_05.sum())
    n_sil_etr05 = int((mrna_silent_mask & sig_etr_05).sum())
    n_tot_sig_ksea05 = int(sig_ksea_05.sum())
    n_sil_ksea05 = int((mrna_silent_mask & sig_ksea_05).sum())
    n_sil_etr08 = int((mrna_silent_mask & sig_etr_08).sum())
    n_sil_ksea08 = int((mrna_silent_mask & sig_ksea_08).sum())

    metrics = {
        "n_tcga_primary_tumors": int(len(tcga_samples_arr)),
        "n_tcga_cancer_types": int(len(np.unique(tcga_cancers_arr))),
        "tcga_sig_pred_indep_mrna_d05_fdr001": n_tot_sig_etr05,
        "tcga_mrna_silent_pred_indep_mrna_d05_fdr001": n_sil_etr05,
        "tcga_mrna_silent_frac_pred_indep_mrna": round(n_sil_etr05 / max(n_tot_sig_etr05, 1), 4),
        "tcga_sig_ksea_d05_fdr001": n_tot_sig_ksea05,
        "tcga_mrna_silent_ksea_d05_fdr001": n_sil_ksea05,
        "tcga_mrna_silent_frac_ksea": round(n_sil_ksea05 / max(n_tot_sig_ksea05, 1), 4),
        "tcga_mrna_silent_pred_indep_mrna_d08_fdr001": n_sil_etr08,
        "tcga_mrna_silent_ksea_d08_fdr001": n_sil_ksea08,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[Fig3] ALL DONE in {time.time()-t0:.1f}s! Metrics: {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
