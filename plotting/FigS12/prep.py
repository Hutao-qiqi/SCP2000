#!/usr/bin/env python3
"""Prepare Supplementary Figure 12 data tables for kinase inhibitor organ toxicity and donor reproducibility.

Integrates cross-donor normal atlas correlations, 83-drug seven-organ signaling cascades, leave-one-target-family-out jackknife matrices, within-indication toxicity comparisons, and FAERS or SIDER pharmacovigilance readouts with an hERG negative control. These tables assess whether predicted normal-cell kinase inhibition anticipates on-target clinical adverse events across drug families.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
DATA_DIR = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS12")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs  # noqa: E402

COL_SCP = "#D6453E"
COL_COBALT = "#2B6CB0"
COL_AMBER = "#E08A2E"
COL_TEAL = "#1F9D8B"
COL_SLATE = "#64748B"
COL_MUTED = "#94A3B8"
COL_LIGHT = "#CBD5E1"

# Load FigS12 tables via fs.table()
t_herg = fs.table("FigS15ab_Readout_hERG")
t_clean = fs.table("FigS5ab_Toxicity_Clean")
t_fam8 = fs.table("FigS15c_LOTFO_8Families")
t_lsum = fs.table("FigS15c_LOTFO_Summary")
t_wind = fs.table("FigS15de_Within_Indication")
t_trial = fs.table("FigS15f_TrialDrugs_ROR")
t_prof = fs.table("FigS15gh_83Drugs_Profiles")
t_idon = fs.table("FigS15ij_InterDonor_185_107")

t_own83 = fs.table("FigS12bc_83Drugs_OwnSite_LOTFO")
t_lotfo_own = fs.table("Fig5b_LOTFO_OwnSite")
t_lotfo_sum = fs.table("Fig5b_LOTFO_Summary")

meta: dict[str, dict] = {}

LINEAGE_7 = [
    ("Vascular_Endothelial", "Endothelial", "Vasc.", "Hypertension", COL_SCP, True),
    ("Platelet_Megakaryocyte", "Megakaryocyte", "Plt.", "Bleeding_Hemorrhage", COL_COBALT, True),
    ("Hematopoietic_Progenitor", "Marrow HSPC", "HSPC", "Myelosuppression", COL_TEAL, True),
    ("Intestinal_Epithelial", "Enterocyte", "Gut", "Diarrhea_Colitis", COL_AMBER, True),
    ("Alveolar_Epithelial", "Alveolar AT2", "AT2", "Pneumonitis_ILD", "#4A7C9B", True),
    ("Epidermal_Keratinocyte", "Keratinocyte", "Skin", "Skin_Rash", "#5B8C6B", True),
    ("Hepatocyte_Biliary", "Hepatocyte", "Hep.", "Hepatotoxicity", COL_MUTED, False),
]

# ==============================================================================
# Panel B: 292-donor & cross-atlas reproducibility (paired with Panel A schematic)
# ==============================================================================
COMP_STYLE_MAP = {
    "MultiOrgan_Normal_185Donors": "185 donors",
    "HLCA_Core_107Donors": "107 lung",
    "CrossAtlas_HPA155_vs_CELLxGENE_5708NormalStates": "Cross-atlas (155 vs 5.7k)",
}
b_rows = []
for cid_k in ["MultiOrgan_Normal_185Donors", "HLCA_Core_107Donors", "CrossAtlas_HPA155_vs_CELLxGENE_5708NormalStates"]:
    rw = t_idon[t_idon["comparison_id"] == cid_k].iloc[0]
    fac = COMP_STYLE_MAP[cid_k]
    iqr_s = str(rw["SameCellType_CrossDonor_PredPhospho_IQR"]).strip("[] ")
    q25, q75 = [float(x.strip()) for x in iqr_s.split(",")]
    b_rows.append({"facet": fac, "method": "Diff. cell", "label": "Diff. cell", "value": float(rw["DifferentCellType_CrossDonor_Median_rho"]), "q25": np.nan, "q75": np.nan, "color": COL_COBALT})
    b_rows.append({"facet": fac, "method": "Permuted", "label": "Permuted", "value": float(rw["NegCtrl_Permuted_Kinase_Median_rho"]), "q25": np.nan, "q75": np.nan, "color": COL_MUTED})
    b_rows.append({"facet": fac, "method": "mRNA", "label": "mRNA", "value": float(rw["SameCellType_CrossDonor_Sparse_mRNA_Median_rho"]), "q25": np.nan, "q75": np.nan, "color": COL_AMBER})
    b_rows.append({"facet": fac, "method": "SCP2000", "label": "SCP2000", "value": float(rw["SameCellType_CrossDonor_PredPhospho_Median_rho"]), "q25": q25, "q75": q75, "color": COL_SCP})
pd.DataFrame(b_rows).to_csv(DATA_DIR / "B_inter_donor_summary.tsv", sep="\t", index=False)

# ==============================================================================
# Panel C1 & C2: Complete 83-Drug x 7-Organ Normal-Cell OwnSite Cascade
# + Synchronized 5-Atlas/DB x 7-Organ Bubble Matrix with Top Colorbar
# ==============================================================================
core_sub = t_clean[t_clean["readout"] == "Core_33101_StateZ_OwnSite"].set_index("toxicity_en")
prof7 = t_prof[["drug_name", "drug_class"]].merge(
    t_own83.drop(columns=["drug_class"]), on="drug_name", how="left"
)
raw_mat7 = np.column_stack([prof7[f"own_{lin_k}"].to_numpy(float) for lin_k, *_ in LINEAGE_7])
mu7 = raw_mat7.mean(axis=0, keepdims=True)
sd7 = np.where(raw_mat7.std(axis=0, keepdims=True) > 1e-8, raw_mat7.std(axis=0, keepdims=True), 1.0)
z_mat7 = (raw_mat7 - mu7) / sd7

pk_lin7 = np.argmax(z_mat7, axis=1)
pk_z7 = np.max(z_mat7, axis=1)
sec_z7 = np.partition(z_mat7, -2, axis=1)[:, -2]
ord7 = np.lexsort((-pk_z7, -(pk_z7 - sec_z7), pk_lin7))
prof7_sorted = prof7.iloc[ord7].reset_index(drop=True)
z7_sorted = z_mat7[ord7, :]
pk_lin7_sorted = pk_lin7[ord7]
pk_z7_sorted = pk_z7[ord7]
lin7_colors = [c for *_, c, _ in LINEAGE_7]


def _class_color(dc: str) -> str:
    s = str(dc).upper()
    if "VEGFR" in s or "FGFR" in s:
        return COL_SCP
    if "EGFR" in s or "HER" in s or "ALK" in s or "MET" in s:
        return COL_COBALT
    if "ABL" in s or "JAK" in s or "BTK" in s or "FLT3" in s:
        return COL_TEAL
    return COL_AMBER


c1_rows = []
for ri, (_, r_lbl, mod_sh, tox_k, mod_c, is_ont) in enumerate(LINEAGE_7):
    au_v = float(core_sub.loc[tox_k, "v2_MaxTarget_AUROC"]) if tox_k in core_sub.index else np.nan
    rb_c = COL_SCP if is_ont else COL_MUTED
    for di, rw_d in prof7_sorted.iterrows():
        sc_v = float(pk_z7_sorted[di] - np.mean(z7_sorted[di, :]))
        c1_rows.append({
            "row": r_lbl,
            "col": str(rw_d["drug_name"]),
            "value": float(z7_sorted[di, ri]),
            "module": mod_sh,
            "module_color": mod_c,
            "score_val": sc_v,
            "track_1": _class_color(str(rw_d["drug_class"])),
            "track_2": lin7_colors[int(pk_lin7_sorted[di])],
            "row_bar": au_v,
            "row_bar_color": rb_c,
        })
pd.DataFrame(c1_rows).to_csv(DATA_DIR / "C1_83drugs_7organs.tsv", sep="\t", index=False)
meta["data/C1_83drugs_7organs.tsv"] = {
    "track_labels": ["Family", "Peak"],
    "track_legend": [
        ["VEGFR", COL_SCP], ["EGFR/ALK", COL_COBALT],
        ["ABL/JAK", COL_TEAL], ["MAPK/CDK", COL_AMBER],
    ],
}

TOX_ORDER_7 = [
    ("Hypertension", "Hypertension", True),
    ("Bleeding_Hemorrhage", "Hemorrhage", True),
    ("Myelosuppression", "Myelosupp.", True),
    ("Diarrhea_Colitis", "Diarrhea", True),
    ("Pneumonitis_ILD", "Pneumonitis", True),
    ("Skin_Rash", "Skin rash", True),
    ("Hepatotoxicity", "Hepatotoxicity", False),
]
READOUT_COLS = [
    ("FDA_FAERS_83Drugs", "Atlas_v2_Normal_SC_5686_Core33k_OwnSite", "Core33k", "FAERS"),
    ("FDA_FAERS_83Drugs", "Atlas_v2_Normal_SC_5686_INKA133k", "Atlas INKA", "FAERS"),
    ("FDA_FAERS_83Drugs", "HPA_Normal_SC_155_INKA133k", "HPA INKA", "FAERS"),
    ("SIDER_4.1_Label_Freq", "Atlas_v2_Normal_SC_5686_INKA133k", "Atlas SIDER", "SIDER"),
    ("SIDER_4.1_Label_Freq", "HPA_Normal_SC_155_INKA133k", "HPA SIDER", "SIDER"),
]
c2_rows = []
for tox_k, tox_lbl, is_ont in TOX_ORDER_7:
    c_max = float(core_sub.loc[tox_k, "v2_MaxTarget_AUROC"]) if tox_k in core_sub.index else np.nan
    for db_k, atl_k, col_lbl, grp_lbl in READOUT_COLS:
        sub = t_herg[(t_herg["database"] == db_k) & (t_herg["atlas"] == atl_k) & (t_herg["toxicity_en"] == tox_k)]
        if sub.empty:
            continue
        rw = sub.iloc[0]
        au = float(rw["v2_AUROC"])
        pv = float(rw["v2_MWU_p"]) if pd.notna(rw["v2_MWU_p"]) else np.nan
        nlogp = (-math.log10(pv) if pv > 1e-5 else 5.0) if np.isfinite(pv) else np.nan
        c2_rows.append({
            "row": tox_lbl,
            "col": col_lbl,
            "color_val": au,
            "size_val": nlogp,
            "sig": 1 if pv < 0.05 else 0,
            "row_bar": c_max,
            "row_bar_color": COL_SCP if is_ont else COL_MUTED,
        })
pd.DataFrame(c2_rows).to_csv(DATA_DIR / "C2_dual_atlas_db_bubble.tsv", sep="\t", index=False)

# ==============================================================================
# Panel D1 & D2: 8-Family x 7-Organ Reduced-Pool Matrix and 7-Organ Paired Fold Distribution
# ==============================================================================
FAM_COLS = ["EGFR/HER2", "VEGFR", "ALK/MET", "BCR-ABL", "BTK", "JAK", "CDK4/6", "BRAF/MEK"]
FAM_DISP_SHORT = {
    "EGFR/HER2": "EGFR", "VEGFR": "VEGF", "ALK/MET": "ALK", "BCR-ABL": "ABL",
    "BTK": "BTK", "JAK": "JAK", "CDK4/6": "CDK", "BRAF/MEK": "MAPK",
}
TOX_MAT_7 = [
    ("Hypertension", "HTN", True),
    ("Bleeding_Hemorrhage", "Bleed.", True),
    ("Myelosuppression", "Myelo.", True),
    ("Diarrhea_Colitis", "Diarr.", True),
    ("Pneumonitis_ILD", "Pneum.", True),
    ("Skin_Rash", "Rash", True),
    ("Hepatotoxicity", "Hep.", False),
]
d1_rows = []
for tox_k, tox_sh, is_ont in TOX_MAT_7:
    sub_t = t_fam8[t_fam8["toxicity_en"] == tox_k]
    m_au = float(sub_t["LOTFO_ReducedPool_PredPhospho_AUROC"].mean())
    for fam_k in FAM_COLS:
        rw = sub_t[sub_t["held_out_target_family"] == fam_k].iloc[0]
        v_p = float(rw["LOTFO_ReducedPool_PredPhospho_AUROC"])
        v_m = float(rw["LOTFO_ReducedPool_SubmRNA_AUROC"])
        d1_rows.append({
            "row": tox_sh,
            "col": FAM_DISP_SHORT[fam_k],
            "value": v_p,
            "sig": 1 if (v_p > v_m and v_p >= 0.60) else 0,
            "row_bar": m_au,
            "row_bar_color": COL_SCP if is_ont else COL_MUTED,
        })
pd.DataFrame(d1_rows).to_csv(DATA_DIR / "D1_jackknife_8families.tsv", sep="\t", index=False)
on6_f8_mean = float(t_fam8[t_fam8["toxicity_en"].isin([k for k, _, io in TOX_MAT_7 if io])]["LOTFO_ReducedPool_PredPhospho_AUROC"].mean())
meta["data/D1_jackknife_8families.tsv"] = {
    "subtitle": "7-family pool AUROC",
}

# Panel D2 & D3: 8-Family LOTFO Non-Negative [0, 100] Ridgelines + Pooled On-Target Macro ROC
D2_ORG7_RAW = [
    ("Hypertension", "HTN", "Vascular_Endothelial", COL_SCP, True),
    ("Bleeding_Hemorrhage", "Bleed", "Platelet_Megakaryocyte", COL_COBALT, True),
    ("Diarrhea_Colitis", "GI", "Intestinal_Epithelial", COL_AMBER, True),
    ("Myelosuppression", "Marrow", "Hematopoietic_Progenitor", COL_TEAL, True),
    ("Skin_Rash", "Rash", "Epidermal_Keratinocyte", "#5B8C6B", True),
    ("Pneumonitis_ILD", "Lung", "Alveolar_Epithelial", "#4A7C9B", True),
    ("Hepatotoxicity", "Liver", "Hepatocyte_Biliary", COL_SLATE, False),
]
ON6_KEYS = [k for k, *_, is_ont in D2_ORG7_RAW if is_ont]
own_all = t_lotfo_own.set_index("toxicity_en")
own6 = own_all.loc[ON6_KEYS]
sum6 = t_lotfo_sum[t_lotfo_sum["toxicity_en"].isin(ON6_KEYS)].set_index("toxicity_en")
hep_lotfo_au = float(t_lsum.loc[t_lsum["toxicity_en"] == "Hepatotoxicity", "LOTFO_OutOfFamily_PredPhospho_AUROC"].iloc[0])
min_f8_au = float(t_fam8.loc[t_fam8["toxicity_en"].isin(ON6_KEYS), "LOTFO_ReducedPool_PredPhospho_AUROC"].min())
D2_ORG7_SPECS = [
    (
        tk_k,
        f"{sh_nm} ({(float(own_all.loc[tk_k, 'LOTFO_OutOfFamily_OwnSite_AUROC']) if is_ont else hep_lotfo_au):.2f})",
        lin_k,
        org_col,
        is_ont,
    )
    for tk_k, sh_nm, lin_k, org_col, is_ont in D2_ORG7_RAW
]
dlt5_df = t_wind[t_wind["indication_toxicity_tier"] == "Characteristic_DoseLimiting_Toxicity_5"]

oof_mean6 = float(own6["LOTFO_OutOfFamily_OwnSite_AUROC"].mean())
tgt_mean6 = float(own6["Target_mRNA_AUROC"].mean())
sub_mean6 = float(own6["SubmRNA_Pathway_AUROC"].mean())
off_mean6 = float(sum6["NegCtrl_OffTargetCell_AUROC"].mean())
dlt_mean5 = float(dlt5_df["WithinIndication_PredPhospho_AUROC"].mean())

fpr_grid = np.linspace(0.0, 1.0, 81)
tpr_scp_list, tpr_tgt_list, tpr_sub_list, tpr_off_list = [], [], [], []


def _interp_roc(y_true: np.ndarray, score: np.ndarray, grid: np.ndarray) -> np.ndarray:
    order = np.argsort(-score, kind="mergesort")
    yt = y_true[order]
    n_p = max(int(np.sum(yt == 1)), 1)
    n_n = max(int(np.sum(yt == 0)), 1)
    tps = np.concatenate([[0.0], np.cumsum(yt == 1, dtype=float) / n_p, [1.0]])
    fps = np.concatenate([[0.0], np.cumsum(yt == 0, dtype=float) / n_n, [1.0]])
    ufp, idx = np.unique(fps, return_index=True)
    utp = np.maximum.accumulate(tps[idx])
    for u_i, fv in enumerate(ufp):
        utp[u_i] = float(np.max(tps[fps == fv]))
    return np.interp(grid, ufp, utp)


d2_rows = []
for tk_k, row_lbl, lin_k, org_col, is_ont in D2_ORG7_SPECS:
    raw_oof = t_own83[f"oof_own_{lin_k}"].to_numpy(float)
    pct_oof = (stats.rankdata(raw_oof, method="average") - 0.5) / len(raw_oof) * 100.0
    tgt_z = t_own83[f"tgt_mrna_{lin_k}"].to_numpy(float)
    sub_z = t_own83[f"sub_mrna_{lin_k}"].to_numpy(float)
    off_z = t_own83[f"off_cell_{lin_k}"].to_numpy(float)
    is_pos = t_own83[f"faers_pos_{tk_k}"].to_numpy(int) == 1

    if is_ont:
        tpr_scp_list.append(_interp_roc(is_pos.astype(int), raw_oof, fpr_grid))
        tpr_tgt_list.append(_interp_roc(is_pos.astype(int), tgt_z, fpr_grid))
        tpr_sub_list.append(_interp_roc(is_pos.astype(int), sub_z, fpr_grid))
        tpr_off_list.append(_interp_roc(is_pos.astype(int), off_z, fpr_grid))

    for sg_lbl, mask, sg_col in [("FAERS−", ~is_pos, "#B6C6D8"), ("FAERS+", is_pos, org_col)]:
        for pv in pct_oof[mask]:
            d2_rows.append({
                "row": row_lbl,
                "group": sg_lbl,
                "value": round(float(pv), 2),
                "color": sg_col,
            })

pd.DataFrame(d2_rows).to_csv(DATA_DIR / "D2_lotfo_ridgeline.tsv", sep="	", index=False)
meta["data/D2_lotfo_ridgeline.tsv"] = {
    "palette": {"FAERS−": "#B6C6D8", "FAERS+": COL_SCP},
    "p_badge": f"8-fam ≥{min_f8_au:.2f}",
    "p_loc": ["right", "above"],
}

tpr_scp_m = np.mean(np.vstack(tpr_scp_list), axis=0)
tpr_tgt_m = np.mean(np.vstack(tpr_tgt_list), axis=0)
tpr_sub_m = np.mean(np.vstack(tpr_sub_list), axis=0)
tpr_off_m = np.mean(np.vstack(tpr_off_list), axis=0)

d3_rows = []
for lbl_m, tpr_arr, col_m, ls_m in [
    (f"SCP2000 ({oof_mean6:.2f})", tpr_scp_m, COL_SCP, "-"),
    (f"Tgt. RNA ({tgt_mean6:.2f})", tpr_tgt_m, COL_COBALT, "-."),
    (f"Sub. RNA ({sub_mean6:.2f})", tpr_sub_m, COL_AMBER, "-"),
    (f"Off-cell ({off_mean6:.2f})", tpr_off_m, COL_SLATE, "--"),
]:
    for fx, ty in zip(fpr_grid, tpr_arr):
        d3_rows.append({"method": lbl_m, "fpr": float(fx), "tpr": float(ty), "color": col_m, "ls": ls_m})
pd.DataFrame(d3_rows).to_csv(DATA_DIR / "D3_ontarget_roc.tsv", sep="	", index=False)
meta["data/D3_ontarget_roc.tsv"] = {
    "p_badge": f"DLT {dlt_mean5:.2f}",
}

# ==============================================================================
# Panel E, F & G: Unscreened 21 Within-Indication Pairs + Trial Drug SCP2000 Z vs FAERS ROR
# + Multi-Readout & Cardiac hERG Negative Control Paired Lollipop
# ==============================================================================
n_dlt = int(t_wind["indication_toxicity_tier"].astype(str).str.contains("Characteristic").sum())
n_oth = int(len(t_wind) - n_dlt)
dlt_lbl = "DLT"
oth_lbl = "Other"

CALLOUT_E_XY = {
    ("RCC_HCC_MultiTarget_Drugs", "Myelosuppression"): ("RCC Myelo.", 0.56, 0.94, "right"),
    ("Hematologic_Targeted_Drugs", "Bleeding_Hemorrhage"): ("Heme. Bleed.", 0.53, 0.85, "right"),
    ("NSCLC_Targeted_Drugs", "Diarrhea_Colitis"): ("NSCLC GI", 0.50, 0.76, "right"),
}
e_rows = []
for _, rw in t_wind.iterrows():
    coh_k = str(rw["indication_cohort_en"])
    tox_k = str(rw["toxicity_en"])
    is_dlt = "Characteristic" in str(rw["indication_toxicity_tier"])
    cat = dlt_lbl if is_dlt else oth_lbl
    col = COL_SCP if is_dlt else COL_MUTED
    lbl, tx, ty, ha = CALLOUT_E_XY.get((coh_k, tox_k), ("", np.nan, np.nan, "left"))
    e_rows.append({
        "x": float(rw["WithinIndication_SubmRNA_AUROC"]),
        "y": float(rw["WithinIndication_PredPhospho_AUROC"]),
        "category": cat,
        "color": col,
        "label": lbl,
        "tx": tx,
        "ty": ty,
        "ha": ha,
    })
e_df = pd.DataFrame(e_rows)
e_df = pd.concat([e_df[e_df["category"] == dlt_lbl], e_df[e_df["category"] == oth_lbl]], ignore_index=True)
e_df.to_csv(DATA_DIR / "E_within_indication_21pairs.tsv", sep="\t", index=False)
dlt_mean = float(t_wind[t_wind["indication_toxicity_tier"].astype(str).str.contains("Characteristic")]["WithinIndication_PredPhospho_AUROC"].mean())
meta["data/E_within_indication_21pairs.tsv"] = {
    "p_badge": f"DLT mean = {dlt_mean:.3f}",
}

# Panel F: 8 clinical-trial drug-lineage pairs comparing SCP2000 OwnSite Z vs Target mRNA Z alongside FAERS log2(ROR) & FDA %
prof_z_df = t_prof.copy()
for _zc in [c for c in prof_z_df.columns if c.startswith("v2_") or c.startswith("mRNA_")]:
    _arr = pd.to_numeric(prof_z_df[_zc], errors="coerce").to_numpy(float)
    _mu = float(np.nanmean(_arr))
    _sd = float(np.nanstd(_arr, ddof=1))
    prof_z_df[_zc] = (_arr - _mu) / (_sd if _sd > 1e-8 else 1.0)
own83_idx = prof_z_df.set_index("drug_name")
TRIAL_PAIR_SPECS = [
    ("Neratinib", "Diarrhea", "Neratinib", "Intestinal_Epithelial", "Neratinib Gut"),
    ("Capivasertib", "Diarrhea", "Capivasertib", "Intestinal_Epithelial", "Capivasertib Gut"),
    ("Axitinib", "Hypertension", "Axitinib", "Vascular_Endothelial", "Axitinib Endo."),
    ("Capivasertib", "Skin_Rash", "Capivasertib", "Epidermal_Keratinocyte", "Capivasertib Skin"),
    ("Sunitinib", "Hypertension", "Sunitinib", "Vascular_Endothelial", "Sunitinib Endo."),
    ("Sunitinib", "Myelosuppression", "Sunitinib", "Hematopoietic_Progenitor", "Sunitinib HSPC"),
    ("Neratinib", "Skin_Rash", "Neratinib", "Epidermal_Keratinocyte", "Neratinib Skin"),
    ("Axitinib", "Myelosuppression", "Axitinib", "Hematopoietic_Progenitor", "Axitinib HSPC"),
]
f_rows = []
for d_sub, ae_sub, d_lookup, lin_lookup, short_lbl in TRIAL_PAIR_SPECS:
    rw = t_trial[
        t_trial["drug"].astype(str).str.contains(d_sub, regex=False)
        & (t_trial["adverse_event"].astype(str) == ae_sub)
    ].iloc[0]
    r_mid = 0.5 * (float(rw["faers_ror_min"]) + float(rw["faers_ror_max"]))
    l2_ror = math.log2(r_mid)
    inc = rw["fda_label_incidence_pct"]
    row_lbl = f"{short_lbl} ({float(inc):.0f}%)" if pd.notna(inc) else short_lbl
    scp_z = float(own83_idx.loc[d_lookup, f"v2_{lin_lookup}"])
    rna_z = float(own83_idx.loc[d_lookup, f"mRNA_{lin_lookup}"])
    bar_val = l2_ror if l2_ror > 0.0 else 0.0
    bar_col = COL_SCP if r_mid >= 2.0 else COL_MUTED
    f_rows.append({
        "row": row_lbl,
        "col": "SCP Z",
        "value": scp_z,
        "sig": 1 if (r_mid >= 2.0 and scp_z > 0.8) else 0,
        "row_bar": bar_val,
        "row_bar_color": bar_col,
    })
    f_rows.append({
        "row": row_lbl,
        "col": "mRNA Z",
        "value": rna_z,
        "sig": 0,
        "row_bar": bar_val,
        "row_bar_color": bar_col,
    })
pd.DataFrame(f_rows).to_csv(DATA_DIR / "F_trial_drugs_scp_vs_ror.tsv", sep="\t", index=False)

g_rows = []
r39 = t_herg[t_herg["atlas"] == "Atlas_v2_Normal_SC_5686_Core33k_OwnSite_Summary"].iloc[0]
g_rows.append({"item": "Core33k max", "value": float(r39["v2_MaxTarget_AUROC"]), "base_value": float(r39["mRNA_MaxTarget_AUROC"]) if pd.notna(r39["mRNA_MaxTarget_AUROC"]) else float(r39["Target_mRNA_AUROC"]), "color": COL_SCP, "base_color": COL_AMBER})
g_rows.append({"item": "Core33k mean", "value": float(r39["v2_AUROC"]), "base_value": float(r39["Target_mRNA_AUROC"]), "color": COL_SCP, "base_color": COL_AMBER})
r35 = t_herg[(t_herg["database"] == "Summary_Across_7_FAERS_Organ_Toxicities") & (t_herg["atlas"] == "HPA_Normal_SC_155_INKA133k_Summary")].iloc[0]
g_rows.append({"item": "HPA FAERS", "value": float(r35["v2_AUROC"]), "base_value": float(r35["Target_mRNA_AUROC"]), "color": COL_SCP, "base_color": COL_AMBER})
r38 = t_herg[(t_herg["database"] == "Summary_Across_7_SIDER_Organ_Toxicities") & (t_herg["atlas"] == "Atlas_v2_Normal_SC_5686_INKA133k_Summary")].iloc[0]
g_rows.append({"item": "Atlas SIDER", "value": float(r38["v2_AUROC"]), "base_value": float(r38["Target_mRNA_AUROC"]), "color": COL_SCP, "base_color": COL_AMBER})
r36 = t_herg[(t_herg["database"] == "Summary_Across_7_FAERS_Organ_Toxicities") & (t_herg["atlas"] == "Atlas_v2_Normal_SC_5686_INKA133k_Summary")].iloc[0]
g_rows.append({"item": "Atlas FAERS", "value": float(r36["v2_AUROC"]), "base_value": float(r36["Target_mRNA_AUROC"]), "color": COL_SCP, "base_color": COL_AMBER})
r40 = t_herg[t_herg["atlas"] == "Core_33101_SubstrateOnly_KSEA_Summary"].iloc[0]
g_rows.append({"item": "Substr. KSEA", "value": float(r40["v2_AUROC"]), "base_value": float(r40["Target_mRNA_AUROC"]), "color": COL_COBALT, "base_color": COL_AMBER})
r37 = t_herg[(t_herg["database"] == "Summary_Across_7_SIDER_Organ_Toxicities") & (t_herg["atlas"] == "HPA_Normal_SC_155_INKA133k_Summary")].iloc[0]
g_rows.append({"item": "HPA SIDER", "value": float(r37["v2_AUROC"]), "base_value": float(r37["Target_mRNA_AUROC"]), "color": COL_SCP, "base_color": COL_AMBER})
r41 = t_herg[t_herg["toxicity_en"] == "QT_Prolongation_hERG"].iloc[0]
g_rows.append({"item": "hERG QT ctrl", "value": float(r41["v2_AUROC"]), "base_value": float(r41["Target_mRNA_AUROC"]), "color": COL_MUTED, "base_color": COL_AMBER})
pd.DataFrame(g_rows).to_csv(DATA_DIR / "G_readouts_and_herg.tsv", sep="\t", index=False)

(DATA_DIR / "PANEL_META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("FigS12 prep.py complete: 9 panel TSVs + PANEL_META.json written.")
