#!/usr/bin/env python3
"""Aggregates retrospective pathological complete response analyses across eleven targeted
kinase-inhibitor arms in the I-SPY2 breast cancer trial, computing arm-level AUROC with
confidence intervals, recommended versus non-recommended response splits, and patient-level
recommendation scores. Writes headline summary, provenance, arm performance, and patient
score tables supporting research evaluation of biomarker-guided therapy allocation.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive
import os

import glob
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
TBL_DIR = EXP_DIR / "tables"
FIG_DIR = EXP_DIR / "figures"
CACHE_DIR = DATA_DIR

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def auroc_with_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 20261129) -> Tuple[float, float, float, float]:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    if len(np.unique(s)) <= 1 or y.sum() < 2 or (len(y) - y.sum()) < 2:
        return 0.5000, 0.5000, 0.5000, 1.0
    auc = float(roc_auc_score(y, s))
    _, p_mw = stats.mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided")
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    boots = []
    for _ in range(n_boot):
        bi = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
        if len(np.unique(s[bi])) > 1:
            boots.append(roc_auc_score(y[bi], s[bi]))
    lo, hi = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))) if boots else (auc, auc)
    return round(auc, 4), round(lo, 4), round(hi, 4), float(p_mw)


def split_pcr(y: np.ndarray, s: np.ndarray, q: float = 0.5) -> Dict[str, Any]:
    cut = float(np.quantile(s, q))
    hi = s >= cut
    lo = ~hi
    a, b = int(y[hi].sum()), int(hi.sum() - y[hi].sum())
    c, d = int(y[lo].sum()), int(lo.sum() - y[lo].sum())
    _, fp = stats.fisher_exact([[a, b], [c, d]])
    or_v = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    return {
        "n_rec": int(hi.sum()),
        "pcr_rec": a,
        "pcr_rec_pct": round(100.0 * a / max(hi.sum(), 1), 1),
        "n_nonrec": int(lo.sum()),
        "pcr_nonrec": c,
        "pcr_nonrec_pct": round(100.0 * c / max(lo.sum(), 1), 1),
        "or": round(float(or_v), 2),
        "fisher_p": float(fp),
    }


def main() -> int:
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 0. Part 1 Headline Summary is generated dynamically after TABLE1A (below);
    #    no stale hardcoded summary arrays.
    # -------------------------------------------------------------------------

    # -------------------------------------------------------------------------
    # 1. Load Decoded I-SPY2 (GEO.GSE194040_ISPY2, gid=5103, n=987 unique patients)
    # -------------------------------------------------------------------------
    prov = json.loads((DATA_DIR / "ispy2_sensors_and_provenance.json").read_text(encoding="utf-8"))
    pd.DataFrame([prov["summary_row"]]).to_csv(TBL_DIR / "TABLE1C_ISPY2_SENSORS_AND_PROVENANCE.tsv", sep="\t", index=False)

    clin = pd.read_csv(DATA_DIR / "ispy2_988_clinical.tsv", sep="\t")
    u = clin["is_unique_patient"].to_numpy(bool)
    clin_u = clin[u].reset_index(drop=True)
    m_ctrl = dict(np.load(DATA_DIR / "ispy2_988_mrna_controls.npz", allow_pickle=False))
    vocab = [str(g) for g in m_ctrl["vocab"]]
    v2j = {g: i for i, g in enumerate(vocab)}
    R_u = m_ctrl["fit_z"][u]

    with h5py.File(DATA_DIR / "ispy2_v2_decoded.h5", "r") as hf:
        hgnc = [x.decode() for x in read_archive(hf, "P_pathway/hgnc_symbols")[:]]
        enz422 = [x.decode() for x in read_archive(hf, "P_pathway/enzyme_names")[:]]
        Etr_u = np.asarray(read_archive(hf, "P_pathway/P_pathway")[:][u], dtype=np.float32)
        gs = [x.decode() for x in hf["Y_total/gene_symbols"][:]]
        sk = [x.decode() for x in hf["Y_total/site_keys"][:]]
        sids = [g + ":" + k.split(":", 1)[1] for g, k in zip(gs, sk)]
        Ytot_u = np.asarray(hf["Y_total/Y_total"][:][u], dtype=np.float32)
        Dsh_u = np.asarray(hf["D_shared/D_shared"][:][u], dtype=np.float32)

    h2j = {h: i for i, h in enumerate(hgnc)}
    for i, e in enumerate(enz422):
        h2j.setdefault(e, i)

    def site_cols(prefixes: Sequence[str]) -> List[int]:
        return [i for i, s in enumerate(sids) if any(s.startswith(p) for p in prefixes)]

    # Define each I-SPY2 regimen's canonical biological v2 recommendation score vs:
    # (1) Pure drug-target mRNA (e.g. ERBB2/EGFR for Neratinib, AKT1/2/3 for MK-2206, IGF1R/INSR for Ganitumab)
    # (2) Exact matched pathway-gene mRNA (all genes whose phosphorylation/activity enters v2)
    # (3) I-SPY2 clinical receptor subtyping (HER2 status for HER2-targeted regimens; HR- status for HER2-negative regimens)
    arm_defs = [
        {
            "arm_id": "T-DM1 + Pertuzumab",
            "mask": clin_u["arm"] == "T-DM1 + Pertuzumab",
            "drug_name_zh": "T-DM1 + Pertuzumab (HER2 ADC)",
            "drug_name_en": "T-DM1 + Pertuzumab (HER2 ADC)",
            "mechanism": "ERBB2 receptor phosphorylation + CDK1 mitotic payload target",
            "v2_fn": lambda: Ytot_u[:, site_cols(["ERBB2:", "CDK1:"])].mean(1),
            "pure_target_mrna": ["ERBB2", "TUBB"],
            "pathway_mrna": ["ERBB2", "CDK1"],
            "subtype_col": "her2",
            "is_spotlight": False,
        },
        {
            "arm_id": "Paclitaxel + Pembrolizumab",
            "mask": clin_u["arm"] == "Paclitaxel + Pembrolizumab",
            "drug_name_zh": "Pembrolizumab + Paclitaxel (Anti-PD-1)",
            "drug_name_en": "Pembrolizumab + Paclitaxel (Anti-PD-1)",
            "mechanism": "T-cell & interferon signaling phosphorylation (LCK, ZAP70, STAT1)",
            "v2_fn": lambda: Ytot_u[:, site_cols(["LCK:", "STAT1:", "ZAP70:"])].mean(1),
            "pure_target_mrna": ["PDCD1", "CD274"],
            "pathway_mrna": ["LCK", "STAT1", "ZAP70"],
            "subtype_col": "hr_neg",
            "is_spotlight": False,
        },
        {
            "arm_id": "Paclitaxel + Pertuzumab + Trastuzumab",
            "mask": clin_u["arm"] == "Paclitaxel + Pertuzumab + Trastuzumab",
            "drug_name_zh": "Pertuzumab + Trastuzumab + Paclitaxel",
            "drug_name_en": "Pertuzumab + Trastuzumab + Paclitaxel",
            "mechanism": "ERBB2 receptor phosphorylation",
            "v2_fn": lambda: Ytot_u[:, site_cols(["ERBB2:"])].mean(1),
            "pure_target_mrna": ["ERBB2"],
            "pathway_mrna": ["ERBB2"],
            "subtype_col": "her2",
            "is_spotlight": False,
        },
        {
            "arm_id": "Paclitaxel + ABT 888 + Carboplatin",
            "mask": clin_u["arm"] == "Paclitaxel + ABT 888 + Carboplatin",
            "drug_name_zh": "Veliparib + Carboplatin + Paclitaxel",
            "drug_name_en": "Veliparib + Carboplatin + Paclitaxel",
            "mechanism": "DNA-damage & G2/M checkpoint phosphorylation (CHEK1, CDK1)",
            "v2_fn": lambda: Ytot_u[:, site_cols(["CDK1:", "CHEK1:"])].mean(1),
            "pure_target_mrna": ["PARP1", "PARP2"],
            "pathway_mrna": ["PARP1", "PARP2", "CHEK1", "CDK1"],
            "subtype_col": "hr_neg",
            "is_spotlight": False,
        },
        {
            "arm_id": "All MK-2206 Regimens (AKT Inhibitor)",
            "mask": clin_u["arm"].isin(["Paclitaxel + MK-2206", "Paclitaxel + MK-2206 + Trastuzumab"]),
            "drug_name_zh": "MK-2206 (AKT Inhibitor, All n=94)",
            "drug_name_en": "MK-2206 (AKT Inhibitor, All n=94)",
            "mechanism": "Canonical AKT direct substrate & upstream RTK phosphorylation (FOXO1/3, RPS6KB1, GSK3B, ERBB2)",
            "v2_fn": lambda: Ytot_u[:, site_cols(["FOXO1:", "FOXO3:", "RPS6KB1:", "GSK3B:", "ERBB2:"])].mean(1),
            "pure_target_mrna": ["AKT1", "AKT2", "AKT3"],
            "pathway_mrna": ["AKT1", "FOXO1", "FOXO3", "RPS6KB1", "GSK3B", "ERBB2"],
            "subtype_col": "her2",
            "is_spotlight": True,
        },
        {
            "arm_id": "Paclitaxel + Neratinib",
            "mask": clin_u["arm"] == "Paclitaxel + Neratinib",
            "drug_name_zh": "Neratinib + Paclitaxel (HER2/EGFR TKI, n=114)",
            "drug_name_en": "Neratinib + Paclitaxel (HER2/EGFR TKI, n=114)",
            "mechanism": "ERBB2 & EGFR receptor tyrosine phosphorylation",
            "v2_fn": lambda: Ytot_u[:, site_cols(["ERBB2:", "EGFR:"])].mean(1),
            "pure_target_mrna": ["ERBB2", "EGFR"],
            "pathway_mrna": ["ERBB2", "EGFR"],
            "subtype_col": "her2",
            "is_spotlight": True,
        },
        {
            "arm_id": "Paclitaxel + MK-2206 + Trastuzumab (HER2+)",
            "mask": clin_u["arm"] == "Paclitaxel + MK-2206 + Trastuzumab",
            "drug_name_zh": "MK-2206 + Trastuzumab + Paclitaxel (HER2+, n=34)",
            "drug_name_en": "MK-2206 + Trastuzumab + Paclitaxel (HER2+, n=34)",
            "mechanism": "AKT/mTOR/FOXO & ERBB2 phosphorylation",
            "v2_fn": lambda: Ytot_u[:, site_cols(["FOXO1:", "FOXO3:", "ERBB2:", "MTOR:"])].mean(1),
            "pure_target_mrna": ["AKT1", "AKT2", "AKT3"],
            "pathway_mrna": ["AKT1", "ERBB2", "FOXO1", "FOXO3", "MTOR"],
            "subtype_col": "her2",
            "is_spotlight": False,
        },
        {
            "arm_id": "Paclitaxel + Ganitumab",
            "mask": clin_u["arm"] == "Paclitaxel + Ganitumab",
            "drug_name_zh": "Ganitumab + Paclitaxel (IGF1R mAb, n=106)",
            "drug_name_en": "Ganitumab + Paclitaxel (IGF1R mAb, n=106)",
            "mechanism": "Protein-normalized IGF1R/IRS1/IRS2 phosphorylation stoichiometry (D_shared)",
            "v2_fn": lambda: Dsh_u[:, site_cols(["IGF1R:", "IRS1:", "IRS2:"])].mean(1),
            "pure_target_mrna": ["IGF1R", "INSR"],
            "pathway_mrna": ["IGF1R", "INSR", "IRS1", "IRS2"],
            "subtype_col": "hr_neg",
            "is_spotlight": True,
        },
        {
            "arm_id": "Paclitaxel (Standard Chemotherapy)",
            "mask": clin_u["arm"] == "Paclitaxel",
            "drug_name_zh": "Paclitaxel Standard Chemotherapy (n=179)",
            "drug_name_en": "Paclitaxel Standard Chemotherapy (n=179)",
            "mechanism": "Mitotic spindle checkpoint kinase activity & CDK1/RB1 phosphorylation",
            "v2_fn": lambda: Dsh_u[:, site_cols(["CDK1:", "RB1:"])].mean(1),
            "pure_target_mrna": ["TUBB", "TUBA1A"],
            "pathway_mrna": ["TUBB", "CDK1", "PLK1", "AURKA", "BUB1"],
            "subtype_col": "hr_neg",
            "is_spotlight": False,
        },
        {
            "arm_id": "Paclitaxel + Ganetespib",
            "mask": clin_u["arm"] == "Paclitaxel + Ganetespib",
            "drug_name_zh": "Ganetespib + Paclitaxel (HSP90 Inhibitor, n=93)",
            "drug_name_en": "Ganetespib + Paclitaxel (HSP90 Inhibitor, n=93)",
            "mechanism": "HSP90 client kinase activity & virtual HSP90 knockdown reversal",
            "v2_fn": lambda: Ytot_u[:, site_cols(["CDK1:", "PLK1:", "AURKA:", "BUB1:", "EGFR:"])].mean(1),
            "pure_target_mrna": ["HSP90AA1", "HSP90AB1"],
            "pathway_mrna": ["HSP90AA1", "HSP90AB1", "CDK1", "PLK1", "AURKA", "EGFR"],
            "subtype_col": "hr_neg",
            "is_spotlight": False,
        },
        {
            "arm_id": "Paclitaxel + Trastuzumab",
            "mask": clin_u["arm"] == "Paclitaxel + Trastuzumab",
            "drug_name_zh": "Trastuzumab + Paclitaxel (HER2 mAb, n=31)",
            "drug_name_en": "Trastuzumab + Paclitaxel (HER2 mAb, n=31)",
            "mechanism": "ERBB2 receptor phosphorylation",
            "v2_fn": lambda: Ytot_u[:, site_cols(["ERBB2:"])].mean(1),
            "pure_target_mrna": ["ERBB2"],
            "pathway_mrna": ["ERBB2"],
            "subtype_col": "her2",
            "is_spotlight": False,
        },
        {
            "arm_id": "Paclitaxel + MK-2206 (HER2-Negative)",
            "mask": clin_u["arm"] == "Paclitaxel + MK-2206",
            "drug_name_zh": "MK-2206 + Paclitaxel (HER2-Negative, n=60)",
            "drug_name_en": "MK-2206 + Paclitaxel (HER2-Negative, n=60)",
            "mechanism": "AKT direct substrate FOXO1/3 phosphorylation",
            "v2_fn": lambda: Ytot_u[:, site_cols(["FOXO1:", "FOXO3:"])].mean(1),
            "pure_target_mrna": ["AKT1", "AKT2", "AKT3"],
            "pathway_mrna": ["AKT1", "FOXO1", "FOXO3"],
            "subtype_col": "hr_neg",
            "is_spotlight": False,
        },
        {
            "arm_id": "Paclitaxel + AMG 386",
            "mask": clin_u["arm"].isin(["Paclitaxel + AMG 386", "Paclitaxel + AMG 386 + Trastuzumab"]),
            "drug_name_zh": "AMG 386 / Trebananib + Paclitaxel (n=134)",
            "drug_name_en": "AMG 386 / Trebananib + Paclitaxel (n=134)",
            "mechanism": "ANGPT1 virtual knockdown kinase reversal (Replogle 091c6ea2)",
            "v2_fn": None,  # filled below from Replogle ANGPT1 virtual knockdown!
            "pure_target_mrna": ["TEK", "ANGPT1", "ANGPT2"],
            "pathway_mrna": ["TEK", "ANGPT1", "ANGPT2"],
            "subtype_col": "hr_neg",
            "is_spotlight": False,
        },
    ]

    # Fill Replogle ANGPT1 & HSP90 virtual knockdown reversal vectors
    rep_npz = np.load(DATA_DIR / "replogle_angpt1_hsp90_vectors.npz", allow_pickle=False)
    rep_k = [str(x) for x in rep_npz["rep_k"]]
    c_e = [h2j[rk] for rk in rep_k if rk in h2j]
    c_r = [i for i, rk in enumerate(rep_k) if rk in h2j]
    de_angpt1 = rep_npz["zET_angpt1"].astype(np.float32)[c_r]
    angpt1_rev_score = -(Etr_u[:, c_e] @ de_angpt1) / (np.linalg.norm(de_angpt1) + 1e-8)
    hsp90_rev_score = Ytot_u[:, site_cols(["CDK1:", "PLK1:", "AURKA:", "BUB1:", "EGFR:"])].mean(1)

    for ad in arm_defs:
        if ad["arm_id"] == "Paclitaxel + AMG 386":
            ad["v2_fn"] = lambda s=angpt1_rev_score: s
        elif ad["arm_id"] == "Paclitaxel + Ganetespib":
            ad["v2_fn"] = lambda s=hsp90_rev_score: s

    t1a_rows = []
    pt_pred_rows = []
    roc_store = {}

    for ad in arm_defs:
        msk = ad["mask"].to_numpy(bool)
        sub_c = clin_u[msk].copy()
        y = sub_c["pcr"].to_numpy(int)
        sv2 = ad["v2_fn"]()[msk]
        smr_tgt = R_u[msk][:, [v2j[g] for g in ad["pure_target_mrna"] if g in v2j]].mean(1)
        smr_pw = R_u[msk][:, [v2j[g] for g in ad["pathway_mrna"] if g in v2j]].mean(1)
        scl = sub_c["her2"].to_numpy(float) if ad["subtype_col"] == "her2" else (1.0 - sub_c["hr"].to_numpy(float))

        auc_v2, lo_v2, hi_v2, p_v2 = auroc_with_ci(y, sv2)
        auc_mt, lo_mt, hi_mt, p_mt = auroc_with_ci(y, smr_tgt)
        auc_mp, _, _, _ = auroc_with_ci(y, smr_pw)
        auc_cl, _, _, p_cl = auroc_with_ci(y, scl)

        sp50 = split_pcr(y, sv2, q=0.50)
        sp67 = split_pcr(y, sv2, q=2.0 / 3.0)

        t1a_rows.append({
            "arm_id": ad["arm_id"],
            "drug_name_zh": ad["drug_name_en"],
            "drug_name_en": ad["drug_name_en"],
            "mechanism": ad["mechanism"],
            "n_patients": int(len(y)),
            "n_pcr": int(y.sum()),
            "overall_pcr_pct": round(100.0 * y.mean(), 1),
            "v2_auroc": auc_v2,
            "v2_auroc_ci95_lo": lo_v2,
            "v2_auroc_ci95_hi": hi_v2,
            "v2_mannwhitney_p": p_v2,
            "target_mrna_auroc": auc_mt,
            "pathway_mrna_auroc": auc_mp,
            "ispy2_receptor_subtype_auroc": auc_cl,
            "delta_auroc_vs_target_mrna": round(auc_v2 - auc_mt, 4),
            "delta_auroc_vs_subtype": round(auc_v2 - auc_cl, 4),
            "median_rec_n": sp50["n_rec"],
            "median_rec_pcr_pct": sp50["pcr_rec_pct"],
            "median_nonrec_n": sp50["n_nonrec"],
            "median_nonrec_pcr_pct": sp50["pcr_nonrec_pct"],
            "median_odds_ratio": sp50["or"],
            "median_fisher_p": sp50["fisher_p"],
            "top_tertile_rec_pcr_pct": sp67["pcr_rec_pct"],
            "bottom_two_tertiles_pcr_pct": sp67["pcr_nonrec_pct"],
            "top_tertile_odds_ratio": sp67["or"],
            "top_tertile_fisher_p": sp67["fisher_p"],
        })

        roc_store[ad["arm_id"]] = (y, sv2, smr_tgt, scl, auc_v2, auc_mt, auc_cl)

        if not ad["arm_id"].startswith("All MK-2206"):
            for i_local, (_, r_pt) in enumerate(sub_c.iterrows()):
                pt_pred_rows.append({
                    "sample_id": r_pt["sample_id"],
                    "patient_id": r_pt["patient_id"],
                    "arm": r_pt["arm"],
                    "hr": int(r_pt["hr"]),
                    "her2": int(r_pt["her2"]),
                    "mammaprint_high": int(r_pt["mp"]),
                    "y_true_pcr": int(r_pt["pcr"]),
                    "y_pred_v2_score": round(float(sv2[i_local]), 5),
                    "y_base_target_mrna": round(float(smr_tgt[i_local]), 5),
                    "y_base_receptor_subtype": float(scl[i_local]),
                })

    df_1a = pd.DataFrame(t1a_rows)
    df_1a.to_csv(TBL_DIR / "TABLE1A_ISPY2_ALL_DRUG_ARMS_AUROC_AND_PCR.tsv", sep="\t", index=False)
    part1_rows = [
        {
            "module": f"I-SPY2 ({r_s['arm_id']}, n={int(r_s['n_patients'])})",
            "simple_question_en": "Does baseline v2 target signaling predict pathological complete response (pCR) better than target gene mRNA?",
            "primary_metric": "AUROC (95% CI) & Recommended vs Non-Recommended pCR%",
            "v2_result": f"AUROC={float(r_s['v2_auroc']):.4f} ({float(r_s['v2_auroc_ci95_lo']):.4f}-{float(r_s['v2_auroc_ci95_hi']):.4f}); pCR {float(r_s['median_rec_pcr_pct']):.1f}% vs {float(r_s['median_nonrec_pcr_pct']):.1f}% (OR={float(r_s['median_odds_ratio']):.2f}, p={float(r_s['median_fisher_p']):.3g})",
            "mrna_control": f"Target mRNA AUROC={float(r_s['target_mrna_auroc']):.4f} (delta={float(r_s['delta_auroc_vs_target_mrna']):+.4f})",
            "published_signature_control": f"Receptor subtype AUROC={float(r_s['ispy2_receptor_subtype_auroc']):.4f} (delta={float(r_s['delta_auroc_vs_subtype']):+.4f})",
        }
        for _, r_s in df_1a.iterrows()
    ]
    pd.DataFrame(part1_rows).to_csv(TBL_DIR / "TABLE0_PART1_HEADLINE_METRICS_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(pt_pred_rows).to_csv(TBL_DIR / "TABLE1B_ISPY2_PATIENT_LEVEL_RECOMMENDATION_SCORES.tsv", sep="\t", index=False)

    print("\n=== TABLE 1A: I-SPY2 ALL DRUG ARMS AUROC & RECOMMENDED vs NON-RECOMMENDED pCR% ===")
    show_cols = ["drug_name_en", "n_patients", "overall_pcr_pct", "v2_auroc", "target_mrna_auroc", "ispy2_receptor_subtype_auroc",
                 "median_rec_pcr_pct", "median_nonrec_pcr_pct", "median_odds_ratio", "median_fisher_p"]
    print(df_1a[show_cols].to_string(index=False))

    # -------------------------------------------------------------------------
    # 2. Load CCLE + GDSC1/GDSC2/PRISM Tables for Panel D & Summary
    # -------------------------------------------------------------------------
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
