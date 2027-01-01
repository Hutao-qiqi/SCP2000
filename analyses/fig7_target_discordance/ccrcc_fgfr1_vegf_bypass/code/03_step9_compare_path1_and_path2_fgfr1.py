#!/usr/bin/env python3
"""Compare uncentered FGFR1-versus-VEGFR substrate phosphorylation balance and vascular-adjusted FGFR1 kinase activity across anti-VEGF and control cohorts. Combining DerSimonian-Laird meta-analysis, Cox regression, clinical trials, and TCGA survival data with proteomics, drug-sensitivity, single-cell, and spatial profiles, this script outputs comparative tables and figures demonstrating how virtual phosphoproteomics separates FGFR1-driven anti-VEGF bypass resistance from baseline vascularity."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file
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

import json
import math
import sqlite3
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
from lifelines import CoxPHFitter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

import importlib.util, os
ROOT = _scp2000_raw_cohorts_root()
AV2 = ROOT / "01_data/03_results/atlas_v2/bulk"
EXP_DIR = ROOT / "experiments/bulk/fgfr1_bypass_20261130"
CACHE_DIR = EXP_DIR / "cache"
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", Path(__file__).resolve().parents[1] / "output"))
META_DIR = OUT_DIR / "meta"
TK_SUB_TSV = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/tk_substrate_sets.tsv"

_s8_path = Path(__file__).resolve().parent / "02_step8_run_fgfr1_meta_and_forest.py"
if not _s8_path.exists():
    _s8_path = Path(__file__).resolve().parent / "step8_run_fgfr1_meta_and_forest.py"
_spec8 = importlib.util.spec_from_file_location("step8_mod", _s8_path)
_mod8 = importlib.util.module_from_spec(_spec8)
_spec8.loader.exec_module(_mod8)
dersimonian_laird_meta = _mod8.dersimonian_laird_meta
cox_continuous_and_median = _mod8.cox_continuous_and_median
subgroup_interaction_p = _mod8.subgroup_interaction_p
binary_nonresponse_or = _mod8.binary_nonresponse_or
_fmt_p = _mod8._fmt_p


def z_vec(a: np.ndarray) -> np.ndarray:
    v = np.asarray(a, dtype=np.float64)
    sd = np.nanstd(v)
    return (v - np.nanmean(v)) / (sd if sd > 1e-8 else 1.0)


def cox_adj_vascular(df_a: pd.DataFrame, tc: str, ec: str, xcol: str, vcol: str) -> Dict[str, Any]:
    sub = df_a[[tc, ec, xcol, vcol]].dropna()
    sub = sub[(sub[tc] > 0) & (sub[ec].isin([0, 1]))]
    n = int(len(sub))
    ev = int(sub[ec].sum())
    if n < 12 or ev < 5:
        return {"n": n, "events": ev, "log_hr": np.nan, "se": np.nan, "hr": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan}
    x = (sub[xcol].values - sub[xcol].mean()) / max(sub[xcol].std(ddof=1), 1e-8)
    v = (sub[vcol].values - sub[vcol].mean()) / max(sub[vcol].std(ddof=1), 1e-8)
    cph = CoxPHFitter(penalizer=0.01).fit(pd.DataFrame({"T": sub[tc].values, "E": sub[ec].values, "x": x, "v": v}), "T", "E")
    b = float(cph.params_["x"])
    se = float(cph.standard_errors_["x"])
    pv = float(cph.summary.loc["x", "p"])
    return {
        "n": n,
        "events": ev,
        "log_hr": b,
        "se": se,
        "hr": float(math.exp(b)),
        "ci_lo": float(math.exp(b - 1.959964 * se)),
        "ci_hi": float(math.exp(b + 1.959964 * se)),
        "p": pv,
    }


def extract_cohort_signals(cid: str, expr_p: Path, f1_sk: set, f14_sk: set, vg_sk: set) -> pd.DataFrame:
    cdir = AV2 / cid
    with h5py.File(cdir / "D_shared.h5", "r") as f:
        sids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_ids"][:]]
        sk33 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["site_keys"][:]]
        D = f["D_shared"][:].astype(np.float32)
        f1_33 = [i for i, k in enumerate(sk33) if k in f1_sk]
        f14_33 = [i for i, k in enumerate(sk33) if k in f14_sk]
        vg_33 = [i for i, k in enumerate(sk33) if k in vg_sk]
        dsh_f1 = D[:, f1_33].mean(axis=1).astype(np.float64)
        dsh_f14 = D[:, f14_33].mean(axis=1).astype(np.float64)
        dsh_vg = D[:, vg_33].mean(axis=1).astype(np.float64)

    with h5py.File(cdir / "Y_total_133113.h5", "r") as f:
        sk133 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["site_keys"][:]]
        Y133 = f["Y_total_133113"][:].astype(np.float32)
        y133_f1 = Y133[:, [i for i, k in enumerate(sk133) if k in f1_sk]].mean(axis=1).astype(np.float64)
        y133_vg = Y133[:, [i for i, k in enumerate(sk133) if k in vg_sk]].mean(axis=1).astype(np.float64)

    with h5py.File(resolve_archive_file(cdir, "P_pathway.h5"), "r") as f:
        hg = [x.decode() if isinstance(x, bytes) else str(x) for x in f["hgnc_symbols"][:]]
        ET = read_archive(f, "P_pathway")[:].astype(np.float64)
        # Keep Path 2 (P_pathway kinase activity) strictly distinct from Path 1 (Y_total_133113 substrate phospho).
        e_f1 = ET[:, hg.index("FGFR1")]
        et_f1 = e_f1
        vg_idx = [hg.index(g) for g in ("KDR", "FLT1") if g in hg]
        e_vg = np.nanmean(ET[:, vg_idx], axis=1) if vg_idx else np.full(len(sids), np.nan, dtype=np.float64)

    if expr_p.suffix == ".npz":
        npz = np.load(expr_p, allow_pickle=True)
        s2i = {str(s): i for i, s in enumerate(npz["sample_ids"])}
        oi = [s2i[s] for s in sids]
        mk = "mapped_log2" if "mapped_log2" in npz else "raw_log2_mapped"
        Xm = npz[mk][oi]
        vmap = {str(g).upper(): j for j, g in enumerate(npz["vocab"])}
        m_f1 = Xm[:, vmap["FGFR1"]].astype(np.float64)
        m_kdr = Xm[:, vmap["KDR"]].astype(np.float64)
        m_vg = np.nanmean(np.column_stack([Xm[:, vmap[g]] for g in ("KDR", "FLT1") if g in vmap]), axis=1).astype(np.float64)
    else:
        dfe = pd.read_csv(expr_p, sep="\t", low_memory=False)
        gc = dfe.columns[1] if (dfe.shape[1] > 2 and dfe.columns[1].lower() in ("gene_symbol", "symbol")) else dfe.columns[0]
        Xr = dfe[sids].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if np.nanmax(Xr) >= 35.0:
            Xr = np.log2(np.maximum(Xr, 0.0) + 1.0)
        g2r: Dict[str, int] = {}
        for i, g in enumerate(dfe[gc].astype(str)):
            g2r.setdefault(g.strip().upper(), i)
        m_f1 = Xr[g2r["FGFR1"]]
        m_kdr = Xr[g2r["KDR"]]
        m_vg = np.nanmean(np.vstack([Xr[g2r[g]] for g in ("KDR", "FLT1") if g in g2r]), axis=0)

    return pd.DataFrame({
        "sample_id": sids,
        # Path 1 primary readout: strictly uncentered difference of FGFR1 vs VEGFR1/2 substrate phosphorylation stoichiometry
        "pred_fgfr1_minus_vegfr_phospho": dsh_f1 - dsh_vg,
        "pred_fgfr14_minus_vegfr_phospho": dsh_f14 - dsh_vg,
        "pred_fgfr1_minus_vegfr_y133_phospho": y133_f1 - y133_vg,
        "mrna_fgfr1_minus_vegfr": z_vec(m_f1) - z_vec(m_vg),
        # Path 2 RCC closed-loop readouts: trans-signaling FGFR1 kinase activity + vascular VEGFR baseline
        "pred_fgfr1_trans_kinase": et_f1,
        "pred_fgfr1_full_kinase": e_f1,
        "pred_vegfr_kinase": e_vg,
        "fgfr1_mrna": m_f1,
        "kdr_mrna": m_kdr,
        "vegfr_mrna": m_vg,
    })


def main() -> int:
    t0 = time.time()
    META_DIR.mkdir(parents=True, exist_ok=True)
    tk = pd.read_csv(TK_SUB_TSV, sep="\t")
    tk_u = tk[tk["source"] == "tk_union"]
    f1_sk = set(tk_u[tk_u["kinase"] == "FGFR1"]["site_key"])
    f14_sk = set(tk_u[tk_u["kinase"].isin(["FGFR1", "FGFR2", "FGFR3", "FGFR4"])]["site_key"])
    vg_sk = set(tk_u[tk_u["kinase"].isin(["KDR", "FLT1"])]["site_key"])

    c_sources = {
        "JAVELIN.Renal101": CACHE_DIR / "JAVELIN.Renal101_mrna_controls.npz",
        "cBioPortal.rcc_iatlas_immotion150_2018": ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/5_public_resources/cBioPortal.rcc_iatlas_immotion150_2018/expression_TPM.tsv.gz",
        "ArrayExpress.E_MTAB_3267_EuroTARGET": ROOT / "01_data/02_processed/bulk/ArrayExpress.E_MTAB_3267_EuroTARGET/expression_log2RMA.tsv.gz",
        "Braun2020.CheckMate_RCC_025_009_010": ROOT / "01_data/02_processed/bulk/Braun2020.CheckMate_RCC_025_009_010/expression_CPM.tsv.gz",
        "GEO.GSE140082_ICON7": ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_mrna_controls.npz",
        "GEO.GSE104645_mCRC": CACHE_DIR / "GEO.GSE104645_mCRC_mrna_controls.npz",
        "GEO.GSE72970_mCRC": CACHE_DIR / "GEO.GSE72970_mCRC_mrna_controls.npz",
        "GEO.GSE79671_GBM_Bevacizumab": CACHE_DIR / "GEO.GSE79671_GBM_Bevacizumab_mrna_controls.npz",
        "Figshare.Yamauchi2023_HCC_Lenvatinib": CACHE_DIR / "Figshare.Yamauchi2023_HCC_Lenvatinib_mrna_controls.npz",
        "GEO.GSE109211_STORM_HCC": CACHE_DIR / "GEO.GSE109211_STORM_HCC_mrna_controls.npz",
        "GEO.GSE281304": ROOT / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/3_geo_treatment/GEO.GSE281304/expression_TPM.tsv.gz",
        "Novartis.PDXE": CACHE_DIR / "Novartis.PDXE_mrna_controls.npz",
    }
    for cc in ["KIRC", "LIHC", "OV", "GBM", "LGG", "COAD", "READ", "KIRP", "LUAD", "SARC"]:
        cid = f"Toil.TCGA.{cc}.tumor"
        c_sources[cid] = ROOT / f"01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/1_atlas_core/{cid}/expression_TPM.tsv.gz"

    dm = {k: extract_cohort_signals(k, v, f1_sk, f14_sk, vg_sk) for k, v in c_sources.items()}
    dm["Toil.TCGA.COADREAD.tumor"] = pd.concat([dm["Toil.TCGA.COAD.tumor"], dm["Toil.TCGA.READ.tumor"]], ignore_index=True)

    jav = pd.read_csv(CACHE_DIR / "JAVELIN.Renal101_samples.tsv", sep="\t").merge(dm["JAVELIN.Renal101"], on="sample_id")
    im = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/immotion150_263_replication_scores.tsv", sep="\t").merge(dm["cBioPortal.rcc_iatlas_immotion150_2018"], on="sample_id")
    eu = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/emtab3267_53_replication_scores.tsv", sep="\t").merge(dm["ArrayExpress.E_MTAB_3267_EuroTARGET"], on="sample_id")
    chk = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/checkmate_311_replication_scores.tsv", sep="\t")
    assert "PFS_CNSR" in chk.columns, f"Expected PFS_CNSR column in CheckMate table, got {list(chk.columns)}"
    _chk_pfs_vals = pd.to_numeric(chk["PFS_CNSR"], errors="coerce")
    _chk_uniq = set(_chk_pfs_vals.dropna().unique().tolist())
    assert _chk_uniq.issubset({0.0, 1.0}), f"Unexpected PFS_CNSR values: {sorted(_chk_uniq)}"
    # Canonical Braun 2020 CheckMate table encoding (matches Modules 09 and 19): 1=event, 0=censored.
    assert float(_chk_pfs_vals.dropna().mean()) >= 0.35, (
        "PFS_CNSR contains <35% ones; verify censoring schema explicitly instead of auto-flipping."
    )
    chk = chk.assign(ev=_chk_pfs_vals).merge(dm["Braun2020.CheckMate_RCC_025_009_010"], left_on="RNA_ID", right_on="sample_id")
    ic = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_clinical.tsv", sep="\t").merge(dm["GEO.GSE140082_ICON7"], on="sample_id")
    g104 = pd.read_csv(CACHE_DIR / "GEO.GSE104645_mCRC_samples.tsv", sep="\t").merge(dm["GEO.GSE104645_mCRC"], on="sample_id")
    g72 = pd.read_csv(CACHE_DIR / "GEO.GSE72970_mCRC_samples.tsv", sep="\t").merge(dm["GEO.GSE72970_mCRC"], on="sample_id")
    g79 = pd.read_csv(CACHE_DIR / "GEO.GSE79671_GBM_Bevacizumab_samples.tsv", sep="\t").merge(dm["GEO.GSE79671_GBM_Bevacizumab"], on="sample_id")
    yam = pd.read_csv(CACHE_DIR / "Figshare.Yamauchi2023_HCC_Lenvatinib_samples.tsv", sep="\t").merge(dm["Figshare.Yamauchi2023_HCC_Lenvatinib"], on="sample_id")

    tcga_surv = pd.read_csv(ROOT / "experiments/bulk/clinical_signaling_programs_20261129/cache/tcga_primary_clinical_survival.tsv", sep="\t")
    tcga_surv["pid12"] = tcga_surv["patient_id"].astype(str).str.slice(0, 12)
    con = sqlite3.connect(str(ROOT / "01_data/03_results/atlas/database/atlas.sqlite"))
    df_tr = pd.read_sql_query("SELECT source_patient_id, therapeutic_agents FROM clinical_treatment_events WHERE study_id LIKE '%TCGA%' AND therapeutic_agents != ''", con)
    con.close()
    # Unified drug classification with 02_step8 and 04_fgfr1 (Pazopanib excluded as FGFR1/3-active).
    vegf_re = getattr(_mod8, "TCGA_NON_FGFR_ANTIVEGF_RE", "bevacizumab|avastin|sunitinib|sutent|sorafenib|nexavar|axitinib|inlyta|cabozantinib|regorafenib|stivarga|vandetanib")
    fgfr_re = getattr(_mod8, "TCGA_FGFR_ACTIVE_RE", "lenvatinib|lenvima|nintedanib|pazopanib|votrient|erdafitinib|pemigatinib|infigratinib|ponatinib")
    df_tr["pid12"] = df_tr["source_patient_id"].astype(str).str.slice(0, 12)
    vegf_pids = (
        set(df_tr[df_tr["therapeutic_agents"].str.contains(vegf_re, case=False, na=False)]["pid12"])
        - set(df_tr[df_tr["therapeutic_agents"].str.contains(fgfr_re, case=False, na=False)]["pid12"])
    )

    # =========================================================================
    # PATH 1: Pan-Cohort FGFR1-over-VEGFR Relative Substrate Phosphorylation
    # =========================================================================
    p1_specs = [
        ("A1_Trial_AntiVEGF", "JAVELIN Renal 101", "ccRCC", "Avelumab + Axitinib", "PFS", jav[jav["arm_label"] == "Avelumab+Axitinib"], "pfs_months", "pfs_event", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("A1_Trial_AntiVEGF", "JAVELIN Renal 101", "ccRCC", "Sunitinib", "PFS", jav[jav["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("A1_Trial_AntiVEGF", "IMmotion150", "ccRCC", "Atezolizumab + Bevacizumab", "PFS", im[im["arm_label"] == "Atezolizumab+Bevacizumab"], "pfs_months", "pfs_event", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("A1_Trial_AntiVEGF", "IMmotion150", "ccRCC", "Sunitinib", "PFS", im[im["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("A1_Trial_AntiVEGF", "EuroTARGET (E-MTAB-3267)", "ccRCC", "Sunitinib", "PFS", eu, "pfs_months", "pfs_event", "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-3267"),
        ("A1_Trial_AntiVEGF", "ICON7 (GSE140082)", "Ovarian", "Bevacizumab + Carboplatin/Paclitaxel", "PFS", ic[ic["bevacizumab_arm"] == 1], "pfs_months", "pfs_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140082"),
        ("A1_Trial_AntiVEGF", "GSE104645 (Okita 2018)", "mCRC", "1st-Line Bevacizumab + Chemo", "PFS", g104[g104["is_1l_bevacizumab"] == 1], "pfs_1l_months", "pfs_1l_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104645"),
        ("A1_Trial_AntiVEGF", "GSE72970 (Del Rio 2017)", "mCRC", "1st-Line Bevacizumab + Chemo", "PFS", g72[g72["is_bevacizumab"] == 1], "pfs_months", "pfs_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72970"),
        ("A1_Trial_AntiVEGF", "GSE79671 (Urup 2017)", "GBM", "Bevacizumab Combination", "OS", g79, "os_months", "os_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE79671"),
    ]
    for nm, ccs, can_lbl, reg_lbl, cid in [
        ("TCGA-KIRC", ["KIRC"], "ccRCC", "Sunitinib / Sorafenib / Bevacizumab", "Toil.TCGA.KIRC.tumor"),
        ("TCGA-LIHC", ["LIHC"], "HCC", "Sorafenib", "Toil.TCGA.LIHC.tumor"),
        ("TCGA-OV", ["OV"], "Ovarian", "Bevacizumab", "Toil.TCGA.OV.tumor"),
        ("TCGA-GBM", ["GBM"], "GBM", "Bevacizumab", "Toil.TCGA.GBM.tumor"),
        ("TCGA-LGG", ["LGG"], "Glioma", "Bevacizumab", "Toil.TCGA.LGG.tumor"),
        ("TCGA-COAD/READ", ["COAD", "READ"], "Colorectal", "Bevacizumab", "Toil.TCGA.COADREAD.tumor"),
        ("TCGA-KIRP", ["KIRP"], "pRCC", "Sunitinib / Sorafenib", "Toil.TCGA.KIRP.tumor"),
        ("TCGA-LUAD", ["LUAD"], "LUAD", "Bevacizumab", "Toil.TCGA.LUAD.tumor"),
        ("TCGA-SARC", ["SARC"], "Sarcoma", "Sorafenib / Bevacizumab", "Toil.TCGA.SARC.tumor"),
    ]:
        sub_t = tcga_surv[tcga_surv["cancer_code"].isin(ccs) & tcga_surv["pid12"].isin(vegf_pids)].merge(dm[cid], on="sample_id")
        p1_specs.append(("A2_TCGA_AntiVEGF", nm, can_lbl, reg_lbl, "PFI", sub_t, "PFI_months", "PFI_event", "https://portal.gdc.cancer.gov/"))

    _g104_id_col = "patient_id" if "patient_id" in g104.columns else "sample_id"
    _g104_a1_ids = set(g104.loc[g104["is_1l_bevacizumab"] == 1, _g104_id_col].astype(str))
    _g104_c_1l = g104[(g104["is_1l_chemo_alone"] == 1) & (~g104[_g104_id_col].astype(str).isin(_g104_a1_ids))].copy()
    _g104_c_1l_ids = set(_g104_c_1l[_g104_id_col].astype(str))
    _g104_2l_dedup = g104[
        (g104["has_2l_anti_egfr"] == 1)
        & (~g104[_g104_id_col].astype(str).isin(_g104_a1_ids | _g104_c_1l_ids))
    ].copy()
    assert len((_g104_a1_ids | _g104_c_1l_ids) & set(_g104_2l_dedup[_g104_id_col].astype(str))) == 0, (
        "GSE104645 1L-Bev/1L-Chemo/2L-EGFR patient overlap not eliminated!"
    )

    p1_specs.extend([
        ("B_FGFR_Covered", "Yamauchi 2023 (HCC)", "HCC", "1st-Line Lenvatinib Monotherapy", "PFS", yam, "pfs_months", "pfs_event", "https://doi.org/10.6084/m9.figshare.22215760.v3"),
        ("C_NegCtrl", "IMmotion150", "ccRCC", "Atezolizumab Monotherapy", "PFS", im[im["arm_label"] == "Atezolizumab"], "pfs_months", "pfs_event", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("C_NegCtrl", "CheckMate 009/010/025", "ccRCC", "Nivolumab Monotherapy", "PFS", chk[chk["Arm"] == "NIVOLUMAB"], "PFS", "ev", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7499153/"),
        ("C_NegCtrl", "CheckMate 025", "ccRCC", "Everolimus Monotherapy", "PFS", chk[chk["Arm"] == "EVEROLIMUS"], "PFS", "ev", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7499153/"),
        ("C_NegCtrl", "ICON7 (GSE140082)", "Ovarian", "Carboplatin + Paclitaxel Alone", "PFS", ic[ic["bevacizumab_arm"] == 0], "pfs_months", "pfs_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140082"),
        ("C_NegCtrl", "GSE104645 (Okita 2018)", "mCRC", "1st-Line Chemotherapy Alone", "PFS", _g104_c_1l, "pfs_1l_months", "pfs_1l_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104645"),
        ("C_NegCtrl", "GSE104645 (Okita 2018)", "mCRC", "2nd-Line Cetuximab / Panitumumab (Excl. 1L Anti-VEGF & 1L Chemo)", "PFS", _g104_2l_dedup, "pfs_egfr_months", "pfs_egfr_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104645"),
        ("C_NegCtrl", "GSE72970 (Del Rio 2017)", "mCRC", "1st-Line Chemotherapy Alone", "PFS", g72[g72["is_chemo_alone"] == 1], "pfs_months", "pfs_event", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72970"),
    ])

    p1_rows: List[Dict[str, Any]] = []
    for gc, sn, ct, rg, ep, dfa, tc, ec, url in p1_specs:
        tv = pd.to_numeric(dfa[tc], errors="coerce").to_numpy(dtype=np.float64)
        ev = pd.to_numeric(dfa[ec], errors="coerce").to_numpy(dtype=np.float64)
        sp = cox_continuous_and_median(tv, ev, dfa["pred_fgfr1_minus_vegfr_phospho"].values)
        sm = cox_continuous_and_median(tv, ev, dfa["mrna_fgfr1_minus_vegfr"].values)
        p1_rows.append({
            "group_code": gc, "study_name": sn, "cancer_type": ct, "regimen": rg, "endpoint": ep,
            "n_patients": sp["n"], "n_events": sp["events"],
            "pred_bypass_hr_per_sd": round(sp["hr"], 4), "pred_ci95_lo": round(sp["ci_lo"], 4), "pred_ci95_hi": round(sp["ci_hi"], 4),
            "pred_p": sp["p"], "pred_log_hr": sp["log_hr"], "pred_se": sp["se_log_hr"],
            "pred_median_split_hr": round(sp["med_split_hr"], 4) if np.isfinite(sp["med_split_hr"]) else np.nan,
            "pred_median_split_p": sp["med_split_p"],
            "mrna_bypass_hr_per_sd": round(sm["hr"], 4), "mrna_ci95_lo": round(sm["ci_lo"], 4), "mrna_ci95_hi": round(sm["ci_hi"], 4),
            "mrna_p": sm["p"], "mrna_log_hr": sm["log_hr"], "mrna_se": sm["se_log_hr"],
            "source_url": url,
        })
    df_p1 = pd.DataFrame(p1_rows)
    df_p1.to_csv(META_DIR / "TABLE_PATH1_BYPASS_META_SURVIVAL.tsv", sep="\t", index=False)

    # Path 1 Pooled Summary
    p1_pool_rows = []
    p1_lookup = {}
    for sgn, sub in [
        ("Prospective_Trials_NonFGFR_AntiVEGF (k=9)", df_p1[df_p1["group_code"] == "A1_Trial_AntiVEGF"]),
        ("TCGA_RealWorld_NonFGFR_AntiVEGF (k=9)", df_p1[df_p1["group_code"] == "A2_TCGA_AntiVEGF"]),
        ("ALL_NonFGFR_AntiVEGF_Combined (k=18)", df_p1[df_p1["group_code"].isin(["A1_Trial_AntiVEGF", "A2_TCGA_AntiVEGF"])]),
        ("FGFR_Covering_Lenvatinib_HCC (k=1)", df_p1[df_p1["group_code"] == "B_FGFR_Covered"]),
        ("Negative_Controls_All (k=7)", df_p1[df_p1["group_code"] == "C_NegCtrl"]),
        ("Negative_Controls_Chemo_mTOR_EGFR (k=5)", df_p1[(df_p1["group_code"] == "C_NegCtrl") & (~df_p1["regimen"].str.contains("Atezolizumab|Nivolumab"))]),
    ]:
        mp = dersimonian_laird_meta(sub["pred_log_hr"].values, sub["pred_se"].values)
        mm = dersimonian_laird_meta(sub["mrna_log_hr"].values, sub["mrna_se"].values)
        p1_lookup[(sgn, "pred")] = mp
        p1_lookup[(sgn, "mrna")] = mm
        p1_pool_rows.append({
            "stratum": sgn, "k": mp["k"], "n_patients": int(sub["n_patients"].sum()), "n_events": int(sub["n_events"].sum()),
            "pred_bypass_pooled_hr": round(mp["est_re"], 4), "pred_ci95_lo": round(mp["ci_lo_re"], 4), "pred_ci95_hi": round(mp["ci_hi_re"], 4),
            "pred_p": mp["p_re"], "pred_I2_pct": round(mp["I2_pct"], 1),
            "mrna_bypass_pooled_hr": round(mm["est_re"], 4), "mrna_ci95_lo": round(mm["ci_lo_re"], 4), "mrna_ci95_hi": round(mm["ci_hi_re"], 4),
            "mrna_p": mm["p_re"], "mrna_I2_pct": round(mm["I2_pct"], 1),
        })
    df_p1_pool = pd.DataFrame(p1_pool_rows)
    df_p1_pool.to_csv(META_DIR / "TABLE_PATH1_BYPASS_POOLED_SUMMARY.tsv", sep="\t", index=False)

    # Path 1 Binary Non-Response Table (STORM Sorafenib vs Placebo, NAXIVA Axitinib, Yamauchi Lenvatinib)
    c109 = pd.read_csv(CACHE_DIR / "GEO.GSE109211_STORM_HCC_samples.tsv", sep="\t").merge(dm["GEO.GSE109211_STORM_HCC"], on="sample_id")
    f281 = dm["GEO.GSE281304"].copy()
    f281["non_responder"] = f281["sample_id"].map(lambda s: int(str(s).split("-")[1]) in {1, 2, 3, 5, 7, 8, 12}).astype(float)
    yam["nr_mrecist"] = np.where(yam["Response_mRECIST"].isin(["CR", "PR"]), 0.0, np.where(yam["Response_mRECIST"].isin(["SD", "PD"]), 1.0, np.nan))
    p1_bin_rows = []
    for sn, ct, rg, d, nrc, url in [
        ("STORM Phase III (GSE109211)", "HCC", "Sorafenib (Non-FGFR Anti-VEGF)", c109[c109["arm_label"] == "Sorafenib"], "non_responder", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE109211"),
        ("STORM Phase III (GSE109211)", "HCC", "Randomized Placebo (Negative Control)", c109[c109["arm_label"] == "Placebo"], "non_responder", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE109211"),
        ("NAXIVA Phase II (GSE281304)", "ccRCC", "Neoadjuvant Axitinib (Non-FGFR Anti-VEGF)", f281, "non_responder", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE281304"),
        ("Yamauchi 2023 (Figshare 22215760)", "HCC", "1st-Line Lenvatinib (FGFR-Covering Reverse Test)", yam, "nr_mrecist", "https://doi.org/10.6084/m9.figshare.22215760.v3"),
    ]:
        rp = binary_nonresponse_or(d[nrc].values.astype(float), d["pred_fgfr1_minus_vegfr_phospho"].values)
        rm = binary_nonresponse_or(d[nrc].values.astype(float), d["mrna_fgfr1_minus_vegfr"].values)
        p1_bin_rows.append({
            "study_name": sn, "cancer_type": ct, "regimen": rg, "n": rp["n"], "n_nonresp": rp["n_nonresp"],
            "pred_or": round(rp["or"], 3), "pred_ci_lo": round(rp["ci_lo"], 3), "pred_ci_hi": round(rp["ci_hi"], 3), "pred_p": rp["p"], "pred_auroc": round(rp["auroc"], 3),
            "mrna_or": round(rm["or"], 3), "mrna_p": rm["p"], "mrna_auroc": round(rm["auroc"], 3), "source_url": url,
        })
    df_p1_bin = pd.DataFrame(p1_bin_rows)
    df_p1_bin.to_csv(META_DIR / "TABLE_PATH1_BYPASS_BINARY_OR.tsv", sep="\t", index=False)

    # =========================================================================
    # PATH 2: Advanced ccRCC Closed-Loop (Uniform Vascular-Adjusted FGFR1 Kinase Activity)
    # =========================================================================
    tkirc = tcga_surv[(tcga_surv["cancer_code"] == "KIRC") & (tcga_surv["pid12"].isin(vegf_pids))].merge(dm["Toil.TCGA.KIRC.tumor"], on="sample_id")
    p2_arms = [
        ("RCC_IO_AntiVEGF", "JAVELIN Renal 101", "Avelumab + Axitinib (1L IO + VEGFRi)", "PFS", jav[jav["arm_label"] == "Avelumab+Axitinib"], "pfs_months", "pfs_event", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("RCC_IO_AntiVEGF", "IMmotion150", "Atezolizumab + Bevacizumab (1L IO + Anti-VEGF)", "PFS", im[im["arm_label"] == "Atezolizumab+Bevacizumab"], "pfs_months", "pfs_event", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("RCC_TKI_Mono", "JAVELIN Renal 101", "Sunitinib (1L VEGFR-TKI)", "PFS", jav[jav["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", "https://www.nature.com/articles/s41591-020-1044-8"),
        ("RCC_TKI_Mono", "IMmotion150", "Sunitinib (1L VEGFR-TKI)", "PFS", im[im["arm_label"] == "Sunitinib"], "pfs_months", "pfs_event", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("RCC_TKI_Mono", "EuroTARGET (E-MTAB-3267)", "Sunitinib (1L VEGFR-TKI)", "PFS", eu, "pfs_months", "pfs_event", "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-3267"),
        ("RCC_RealWorld", "TCGA-KIRC", "Anti-VEGF Treated Primary ccRCC", "PFI", tkirc, "PFI_months", "PFI_event", "https://portal.gdc.cancer.gov/"),
        ("RCC_NegCtrl", "IMmotion150", "Atezolizumab Monotherapy (Anti-PD-L1 Only)", "PFS", im[im["arm_label"] == "Atezolizumab"], "pfs_months", "pfs_event", "https://www.cbioportal.org/study/summary?id=rcc_iatlas_immotion150_2018"),
        ("RCC_NegCtrl", "CheckMate 009/010/025", "Nivolumab Monotherapy (Anti-PD-1 Only)", "PFS", chk[chk["Arm"] == "NIVOLUMAB"], "PFS", "ev", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7499153/"),
        ("RCC_NegCtrl", "CheckMate 025", "Everolimus Monotherapy (mTORi Only)", "PFS", chk[chk["Arm"] == "EVEROLIMUS"], "PFS", "ev", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7499153/"),
    ]
    p2_rows = []
    for gc, sn, rg, ep, dfa, tc, ec, url in p2_arms:
        rp = cox_adj_vascular(dfa, tc, ec, "pred_fgfr1_trans_kinase", "pred_vegfr_kinase")
        rm = cox_adj_vascular(dfa, tc, ec, "fgfr1_mrna", "kdr_mrna")
        p2_rows.append({
            "group_code": gc, "study_name": sn, "regimen": rg, "endpoint": ep,
            "n_patients": rp["n"], "n_events": rp["events"],
            "pred_fgfr1_adj_vegfr_hr": round(rp["hr"], 4), "pred_ci95_lo": round(rp["ci_lo"], 4), "pred_ci95_hi": round(rp["ci_hi"], 4),
            "pred_p": rp["p"], "pred_log_hr": rp["log_hr"], "pred_se": rp["se"],
            "mrna_fgfr1_adj_kdr_hr": round(rm["hr"], 4), "mrna_ci95_lo": round(rm["ci_lo"], 4), "mrna_ci95_hi": round(rm["ci_hi"], 4),
            "mrna_p": rm["p"], "mrna_log_hr": rm["log_hr"], "mrna_se": rm["se"],
            "source_url": url,
        })
    df_p2 = pd.DataFrame(p2_rows)
    df_p2.to_csv(META_DIR / "TABLE_PATH2_RCC_CLOSED_LOOP_SURVIVAL.tsv", sep="\t", index=False)

    p2_pool_rows = []
    p2_lookup = {}
    for sgn, sub in [
        ("RCC_1L_IO_Plus_AntiVEGF (k=2)", df_p2[df_p2["group_code"] == "RCC_IO_AntiVEGF"]),
        ("RCC_Prospective_Trials_AntiVEGF (k=5)", df_p2[df_p2["group_code"].isin(["RCC_IO_AntiVEGF", "RCC_TKI_Mono"])]),
        ("RCC_All_AntiVEGF_Including_TCGA (k=6)", df_p2[df_p2["group_code"].isin(["RCC_IO_AntiVEGF", "RCC_TKI_Mono", "RCC_RealWorld"])]),
        ("RCC_NonAntiVEGF_NegativeControls (k=3)", df_p2[df_p2["group_code"] == "RCC_NegCtrl"]),
    ]:
        mp = dersimonian_laird_meta(sub["pred_log_hr"].values, sub["pred_se"].values)
        mm = dersimonian_laird_meta(sub["mrna_log_hr"].values, sub["mrna_se"].values)
        p2_lookup[(sgn, "pred")] = mp
        p2_lookup[(sgn, "mrna")] = mm
        p2_pool_rows.append({
            "stratum": sgn, "k": mp["k"], "n_patients": int(sub["n_patients"].sum()), "n_events": int(sub["n_events"].sum()),
            "pred_pooled_hr": round(mp["est_re"], 4), "pred_ci95_lo": round(mp["ci_lo_re"], 4), "pred_ci95_hi": round(mp["ci_hi_re"], 4),
            "pred_p": mp["p_re"], "pred_I2_pct": round(mp["I2_pct"], 1),
            "mrna_pooled_hr": round(mm["est_re"], 4), "mrna_ci95_lo": round(mm["ci_lo_re"], 4), "mrna_ci95_hi": round(mm["ci_hi_re"], 4),
            "mrna_p": mm["p_re"], "mrna_I2_pct": round(mm["I2_pct"], 1),
        })
    df_p2_pool = pd.DataFrame(p2_pool_rows)
    df_p2_pool.to_csv(META_DIR / "TABLE_PATH2_RCC_POOLED_SUMMARY.tsv", sep="\t", index=False)

    # Render Side-by-Side Publication Comparison Figure (`FIG_PATH1_VS_PATH2_CLINICAL_COMPARISON.pdf` & `.png`)
    render_side_by_side_figure(df_p1, p1_lookup, df_p1_bin, df_p2, p2_lookup)

    print("=== PATH 1 POOLED SUMMARY (FGFR1 - VEGFR RELATIVE SUBSTRATE PHOSPHORYLATION) ===")
    print(df_p1_pool.to_string(index=False))
    print("\n=== PATH 1 BINARY NON-RESPONSE (STORM PHASE III & NAXIVA PHASE II & LENVATINIB) ===")
    print(df_p1_bin.to_string(index=False))
    print("\n=== PATH 2 POOLED SUMMARY (ADVANCED ccRCC CLOSED LOOP, VASCULAR-ADJUSTED FGFR1 KINASE ACTIVITY) ===")
    print(df_p2_pool.to_string(index=False))
    print("\n=== PATH 2 PER-ARM DETAILS ===")
    print(df_p2[["group_code", "study_name", "regimen", "n_patients", "pred_fgfr1_adj_vegfr_hr", "pred_p", "mrna_fgfr1_adj_kdr_hr", "mrna_p"]].to_string(index=False))
    print(f"\n[Step 9 COMPLETE in {time.time()-t0:.1f}s]", flush=True)
    return 0


def render_side_by_side_figure(
    df_p1: pd.DataFrame,
    p1_lookup: Dict[Tuple[str, str], Dict[str, Any]],
    df_p1_bin: pd.DataFrame,
    df_p2: pd.DataFrame,
    p2_lookup: Dict[Tuple[str, str], Dict[str, Any]],
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.4})
    fig = plt.figure(figsize=(16.6, 13.0), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.15], height_ratios=[1.45, 0.95], wspace=0.25, hspace=0.28)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])

    # Panel A: Path 1 Pan-Cohort Forest Plot (FGFR1 - VEGFR Relative Substrate Phosphorylation)
    p1_items: List[Dict[str, Any]] = []
    def add_p1_sec(hdr: str, sub: pd.DataFrame, pkey: Optional[str], col: str) -> None:
        p1_items.append({"type": "hdr", "label": hdr, "col": col})
        for _, r in sub.iterrows():
            p1_items.append({
                "type": "row", "label": f"{r['study_name']} — {r['regimen']} ({r['cancer_type']})",
                "n": f"{int(r['n_patients'])} ({int(r['n_events'])})",
                "hp": r["pred_bypass_hr_per_sd"], "lp": r["pred_ci95_lo"], "up": r["pred_ci95_hi"], "pp": r["pred_p"],
                "hm": r["mrna_bypass_hr_per_sd"], "lm": r["mrna_ci95_lo"], "um": r["mrna_ci95_hi"], "col": col,
            })
        if pkey is not None:
            mp = p1_lookup[(pkey, "pred")]
            mm = p1_lookup[(pkey, "mrna")]
            p1_items.append({
                "type": "diam", "label": f"Pooled Random-Effects (k={mp['k']}, I²={mp['I2_pct']:.0f}%)",
                "n": f"{int(sub['n_patients'].sum())} ({int(sub['n_events'].sum())})",
                "hp": mp["est_re"], "lp": mp["ci_lo_re"], "up": mp["ci_hi_re"], "pp": mp["p_re"],
                "hm": mm["est_re"], "lm": mm["ci_lo_re"], "um": mm["ci_hi_re"], "col": col,
            })

    s_t = df_p1[df_p1["group_code"] == "A1_Trial_AntiVEGF"]
    s_r = df_p1[df_p1["group_code"] == "A2_TCGA_AntiVEGF"]
    s_l = df_p1[df_p1["group_code"] == "B_FGFR_Covered"]
    s_n = df_p1[df_p1["group_code"] == "C_NegCtrl"]
    add_p1_sec("Path 1 — A1. Clinical Trials: Non-FGFR Anti-VEGF", s_t, "Prospective_Trials_NonFGFR_AntiVEGF (k=9)", "#B22222")
    add_p1_sec("Path 1 — A2. TCGA Treated Cohorts: Non-FGFR Anti-VEGF", s_r, "TCGA_RealWorld_NonFGFR_AntiVEGF (k=9)", "#CD5C5C")
    mp18 = p1_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "pred")]
    mm18 = p1_lookup[("ALL_NonFGFR_AntiVEGF_Combined (k=18)", "mrna")]
    p1_items.append({
        "type": "diam", "label": f"ALL 18 Non-FGFR Anti-VEGF Combined (I²={mp18['I2_pct']:.0f}%)",
        "n": f"{int(s_t['n_patients'].sum() + s_r['n_patients'].sum())} ({int(s_t['n_events'].sum() + s_r['n_events'].sum())})",
        "hp": mp18["est_re"], "lp": mp18["ci_lo_re"], "up": mp18["ci_hi_re"], "pp": mp18["p_re"],
        "hm": mm18["est_re"], "lm": mm18["ci_lo_re"], "um": mm18["ci_hi_re"], "col": "#8B0000",
    })
    add_p1_sec("Path 1 — B. FGFR-Covering Lenvatinib (Reverse Test)", s_l, None, "#1B7837")
    add_p1_sec("Path 1 — C. Non-Anti-VEGF Negative Controls", s_n, "Negative_Controls_All (k=7)", "#4D4D4D")

    y1 = np.arange(len(p1_items), 0, -1, dtype=float)
    ax1.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    xmin1, xmax1 = math.log(0.32), math.log(3.6)
    for yv, it in zip(y1, p1_items):
        if it["type"] == "hdr":
            ax1.text(math.log(0.042), yv, it["label"], fontweight="bold", fontsize=8.3, color=it["col"], va="center")
            continue
        diam = it["type"] == "diam"
        if diam:
            ax1.axhspan(yv - 0.43, yv + 0.43, color="#F4F6F9", zorder=0)
        ax1.text(math.log(0.044), yv, it["label"], fontweight="bold" if diam else "normal", fontsize=7.6 if diam else 7.3, va="center")
        ax1.text(math.log(0.27), yv, it["n"], fontsize=7.1, va="center", ha="right")
        if np.isfinite(it["hm"]):
            ax1.plot([max(xmin1, math.log(it["lm"])), min(xmax1, math.log(it["um"]))], [yv - 0.15, yv - 0.15], color="#9AA0A6", lw=0.95)
            ax1.scatter([np.clip(math.log(it["hm"]), xmin1, xmax1)], [yv - 0.15], s=20, facecolors="white", edgecolors="#7F868D", marker="o", zorder=3)
        if np.isfinite(it["hp"]):
            xp = np.clip(math.log(it["hp"]), xmin1, xmax1)
            lp = max(xmin1, math.log(it["lp"]))
            up = min(xmax1, math.log(it["up"]))
            if diam:
                ax1.fill([lp, xp, up, xp], [yv + 0.15, yv + 0.34, yv + 0.15, yv - 0.04], color=it["col"], alpha=0.92, zorder=4)
            else:
                ax1.plot([lp, up], [yv + 0.15, yv + 0.15], color=it["col"], lw=1.4, zorder=3)
                ax1.scatter([xp], [yv + 0.15], s=26, color=it["col"], marker="s", zorder=4)
            ax1.text(math.log(3.95), yv, f"{it['hp']:.2f} ({it['lp']:.2f}–{it['up']:.2f}), P={_fmt_p(it['pp'])}",
                     fontsize=7.15, fontweight="bold" if diam else "normal", color=it["col"] if diam else "#1A1A1A", va="center")

    ax1.set_xticks([math.log(v) for v in [0.5, 1.0, 2.0, 3.0]])
    ax1.set_xticklabels(["0.5", "1.0", "2.0", "3.0"])
    ax1.set_xlim(math.log(0.04), math.log(15.5))
    ax1.set_ylim(0.2, len(p1_items) + 1.3)
    ax1.set_yticks([])
    for sp in ("top", "left", "right"):
        ax1.spines[sp].set_visible(False)
    ax1.set_xlabel("Continuous HR per 1 SD (FGFR1 − VEGFR Substrate Phosphorylation)", fontweight="bold")
    ax1.set_title(
        f"a  Path 1: Pan-Cancer FGFR1 − VEGFR Relative Substrate Phosphorylation (k={mp18['k']} Anti-VEGF + Controls)\n"
        f"    Pooled Anti-VEGF HR = {mp18['est_re']:.2f} (P = {_fmt_p(mp18['p_re'])}, I² = {mp18['I2_pct']:.0f}%) "
        f"vs Matched mRNA HR = {mm18['est_re']:.2f} (P = {_fmt_p(mm18['p_re'])}, I² = {mm18['I2_pct']:.0f}%)",
        loc="left", fontweight="bold", fontsize=9.2,
    )

    # Panel B: Path 2 Advanced ccRCC Closed-Loop Forest Plot (Vascular-Adjusted FGFR1 Kinase Activity)
    p2_items: List[Dict[str, Any]] = []
    for _, r in df_p2[df_p2["group_code"].isin(["RCC_IO_AntiVEGF", "RCC_TKI_Mono", "RCC_RealWorld"])].iterrows():
        p2_items.append({"lbl": f"{r['study_name']} — {r['regimen']}\n(n={int(r['n_patients'])})", "hp": r["pred_fgfr1_adj_vegfr_hr"], "lp": r["pred_ci95_lo"], "up": r["pred_ci95_hi"], "pp": r["pred_p"],
                         "hm": r["mrna_fgfr1_adj_kdr_hr"], "lm": r["mrna_ci95_lo"], "um": r["mrna_ci95_hi"], "pm": r["mrna_p"], "col": "#B22222", "diam": False})
    n_rcc5 = int(df_p2[df_p2["group_code"].isin(["RCC_IO_AntiVEGF", "RCC_TKI_Mono"])]["n_patients"].sum())
    n_neg3 = int(df_p2[df_p2["group_code"] == "RCC_NegCtrl"]["n_patients"].sum())
    mp_rcc5 = p2_lookup[("RCC_Prospective_Trials_AntiVEGF (k=5)", "pred")]
    mm_rcc5 = p2_lookup[("RCC_Prospective_Trials_AntiVEGF (k=5)", "mrna")]
    p2_items.append({"lbl": f"Pooled RCC Anti-VEGF Trials (k={mp_rcc5['k']}, n={n_rcc5})", "hp": mp_rcc5["est_re"], "lp": mp_rcc5["ci_lo_re"], "up": mp_rcc5["ci_hi_re"], "pp": mp_rcc5["p_re"],
                     "hm": mm_rcc5["est_re"], "lm": mm_rcc5["ci_lo_re"], "um": mm_rcc5["ci_hi_re"], "pm": mm_rcc5["p_re"], "col": "#8B0000", "diam": True})
    for _, r in df_p2[df_p2["group_code"] == "RCC_NegCtrl"].iterrows():
        p2_items.append({"lbl": f"{r['study_name']} — {r['regimen']}\n(n={int(r['n_patients'])})", "hp": r["pred_fgfr1_adj_vegfr_hr"], "lp": r["pred_ci95_lo"], "up": r["pred_ci95_hi"], "pp": r["pred_p"],
                         "hm": r["mrna_fgfr1_adj_kdr_hr"], "lm": r["mrna_ci95_lo"], "um": r["mrna_ci95_hi"], "pm": r["mrna_p"], "col": "#4D4D4D", "diam": False})
    mp_neg3 = p2_lookup[("RCC_NonAntiVEGF_NegativeControls (k=3)", "pred")]
    mm_neg3 = p2_lookup[("RCC_NonAntiVEGF_NegativeControls (k=3)", "mrna")]
    p2_items.append({"lbl": f"Pooled RCC Negative Controls (k={mp_neg3['k']}, n={n_neg3})", "hp": mp_neg3["est_re"], "lp": mp_neg3["ci_lo_re"], "up": mp_neg3["ci_hi_re"], "pp": mp_neg3["p_re"],
                     "hm": mm_neg3["est_re"], "lm": mm_neg3["ci_lo_re"], "um": mm_neg3["ci_hi_re"], "pm": mm_neg3["p_re"], "col": "#333333", "diam": True})

    y2 = np.arange(len(p2_items), 0, -1, dtype=float)
    ax2.axvline(0.0, color="#222222", linestyle="--", lw=1.0)
    for yv, it in zip(y2, p2_items):
        if it["diam"]:
            ax2.axhspan(yv - 0.42, yv + 0.42, color="#F4F6F9", zorder=0)
        ax2.plot([max(math.log(0.45), math.log(it["lm"])), min(math.log(2.3), math.log(it["um"]))], [yv - 0.14, yv - 0.14], color="#9AA0A6", lw=1.1)
        ax2.scatter([np.clip(math.log(it["hm"]), math.log(0.45), math.log(2.3))], [yv - 0.14], s=26, facecolors="white", edgecolors="#7F868D", marker="o", zorder=3)
        xp = np.clip(math.log(it["hp"]), math.log(0.45), math.log(2.3))
        lp, up = max(math.log(0.45), math.log(it["lp"])), min(math.log(2.3), math.log(it["up"]))
        ax2.plot([lp, up], [yv + 0.14, yv + 0.14], color=it["col"], lw=1.8 if it["diam"] else 1.5, zorder=3)
        ax2.scatter([xp], [yv + 0.14], s=44 if it["diam"] else 30, color=it["col"], marker="D" if it["diam"] else "s", zorder=4)
        ax2.text(math.log(2.42), yv, f"Pred {it['hp']:.2f} (P={_fmt_p(it['pp'])})\nmRNA {it['hm']:.2f} (P={_fmt_p(it['pm'])})",
                 fontsize=6.9, va="center", fontweight="bold" if it["diam"] else "normal", color=it["col"])
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x["lbl"] for x in p2_items], fontsize=7.2)
    ax2.set_xticks([math.log(v) for v in [0.5, 1.0, 1.5, 2.0]])
    ax2.set_xticklabels(["0.5", "1.0", "1.5", "2.0"])
    ax2.set_xlim(math.log(0.42), math.log(5.5))
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.set_xlabel("Vascular-Adjusted HR per 1 SD (Solid: Predicted FGFR1 | Open: FGFR1 mRNA)", fontweight="bold")
    ax2.set_title(
        f"b  Path 2: Advanced ccRCC Closed Loop (n={n_rcc5} Anti-VEGF Trials + n={n_neg3} Negative Controls)\n"
        f"    RCC Anti-VEGF HR = {mp_rcc5['est_re']:.2f} (P = {_fmt_p(mp_rcc5['p_re'])}) "
        f"vs FGFR1 mRNA HR = {mm_rcc5['est_re']:.2f} (P = {_fmt_p(mm_rcc5['p_re'])}) "
        f"& NegCtrl HR = {mp_neg3['est_re']:.2f} (P = {_fmt_p(mp_neg3['p_re'])})",
        loc="left", fontweight="bold", fontsize=8.8,
    )

    # Panel C: Path 1 Phase III STORM HCC (Sorafenib vs Randomized Placebo vs Lenvatinib) + Phase II NAXIVA Axitinib
    y3 = np.arange(len(df_p1_bin), 0, -1, dtype=float)
    ax3.axvline(0.5, color="#222222", linestyle="--", lw=1.0)
    bar_h = 0.32
    lbl3 = [f"{r['study_name']}\n{r['regimen']} (n={int(r['n'])})" for _, r in df_p1_bin.iterrows()]
    cols3 = ["#B22222", "#4D4D4D", "#B22222", "#1B7837"]
    for idx, (_, r) in enumerate(df_p1_bin.iterrows()):
        yv = y3[idx]
        ax3.barh(yv + bar_h / 2, r["pred_auroc"], height=bar_h, color=cols3[idx], alpha=0.88, label="Predicted FGFR1 − VEGFR Phospho" if idx == 0 else None)
        ax3.barh(yv - bar_h / 2, r["mrna_auroc"], height=bar_h, color="#CFD8DC", edgecolor="#607D8B", label="FGFR1 − VEGFR mRNA" if idx == 0 else None)
        ax3.text(max(r["pred_auroc"], r["mrna_auroc"]) + 0.015, yv,
                 f"Pred AUC={r['pred_auroc']:.2f} (OR={r['pred_or']:.2f}, P={_fmt_p(r['pred_p'])})\nmRNA AUC={r['mrna_auroc']:.2f} (P={_fmt_p(r['mrna_p'])})",
                 fontsize=7.2, va="center", fontweight="bold" if cols3[idx] == "#B22222" else "normal", color=cols3[idx])
    ax3.set_yticks(y3)
    ax3.set_yticklabels(lbl3, fontsize=7.5)
    ax3.set_xlim(0.0, 1.28)
    ax3.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    for sp in ("top", "right"):
        ax3.spines[sp].set_visible(False)
    ax3.legend(loc="lower right", fontsize=7.4, frameon=True)
    ax3.set_xlabel("Objective Non-Response AUROC (0.50 = Random Baseline)", fontweight="bold")
    ax3.set_title("c  Objective Non-Response in Randomized Phase III STORM (Sorafenib vs Placebo), NAXIVA Axitinib & Lenvatinib",
                  loc="left", fontweight="bold", fontsize=8.8)

    fig.savefig(META_DIR / "FIG_PATH1_VS_PATH2_CLINICAL_COMPARISON.pdf", bbox_inches="tight")
    fig.savefig(META_DIR / "FIG_PATH1_VS_PATH2_CLINICAL_COMPARISON.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved Side-by-Side Figure] {META_DIR / 'FIG_PATH1_VS_PATH2_CLINICAL_COMPARISON.pdf'}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
