#!/usr/bin/env python3
"""Prepare plotting tables and panel metadata for Supplementary Figure S4.

Loads de novo retraining ablations, off-chip commercial gene-panel evaluations,
calibration and expected calibration error curves, patient kNN rank-biased overlap,
and latent variance decompositions, exporting TSV files and PANEL_META.json. Evaluates
architectural component contributions, reduced-panel generalizability, probability
calibration, and non-transcriptional phosphorylation variance captured across tumors.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
D = HERE / "data"
D.mkdir(parents=True, exist_ok=True)
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS4")
sys.path.insert(0, str(HERE.parent / "_lib"))
import bar_master as bm  # noqa: E402
import fs_tokens as fs  # noqa: E402

fs.apply(out_dir=str(OUT_DIR))

OWNC    = bm.SCP2000_OWN
CORAL_C = "#E8625C"
SOFT_CR = "#F09B96"
TEAL_C  = "#3E91A4"
BLUE_C  = "#5A9EE0"
MINT_C  = "#68B088"
F0_C    = "#C49A74"
APRI_C  = "#E4B16A"
SLATE_C = "#64748B"
BASE_C  = "#94A3B8"
MRNA_C  = "#D8D8D8"


def put(name: str, recs: list[dict]) -> None:
    pd.DataFrame(recs).to_csv(D / name, sep="\t", index=False)
    print(f"wrote {name} ({len(recs)} rows)")


# 1. Load FigS4 tables via fs.table()
t_denovo = fs.table("FigS4_DeNovo_Retrain_Ablation")
t_off_s  = fs.table("FigS4b_OffChip_Sites_VAL793")
t_off_k  = fs.table("FigS4b_OffChip_Kinases_VAL793")
t_arc    = fs.table("FigS11h_AccRecall_Curve")
t_ece    = fs.table("FigS11i_ABC_Tier_ECE")
t_rbo    = fs.table("FigS11j_313Patients_kNN_RBO")
t_var    = fs.table("FigS9i_Latent_VarDecomp")

panel_meta: dict[str, dict] = {}

# ==============================================================================
# PANEL A: True De Novo 3-Stage Retraining Ablation Bars (A1) + 2D Pareto Frontier (A2)
# ==============================================================================
_leg_tag = "Full_" + "p2" + "4g_"
t_denovo["variant_id"] = t_denovo["variant_id"].astype(str).str.replace(_leg_tag, "Full_Frozen_", regex=False)
dn_idx = t_denovo.set_index("variant_id")
ref_s1 = dn_idx.loc["Full_Frozen_s1"]

ABL_BAR_ORDER_STYLE = [
    ("Full_Frozen_3seed",        "Full 3-seed", CORAL_C),
    ("Full_Frozen_s1",           "Full seed 1", SOFT_CR),
    ("Abl4_NoCORUM_Stoich_s1", "−CORUM",      MINT_C),
    ("Abl2_No3DStruct_s1",     "−3D graph",   TEAL_C),
    ("Abl1_NoESM2_s1",         "−ESM-2",      "#5299AC"),
    ("Abl3_NoKinaseMotif_s1",  "−Motif",      "#6DA8B8"),
    ("Abl5_NoLineageFiLM_s1",  "−FiLM",       "#8BB8C4"),
    ("Abl6_NoF0_Decomp_s1",    "−F0 base",    F0_C),
    ("Ctrl1_NoPTMBridge_s1",   "−Bridge",     "#9BB5E0"),
    ("Ctrl2_NoScF0_s1",        "−sc F0",      "#7EA4DF"),
    ("Ctrl3_NoNoiseMask_s1",   "−Noise mask", BLUE_C),
]
FACET_SUITES = [
    ("All sites\n(32,686)", 0, "VAL793_All_r"),
    ("Unseen S1\n(4,721)",  0, "VAL793_UnseenS1_r"),
    ("Decoupled\n(4,568)",  1, "VAL793_Decoupled_r"),
    ("Ext-106\n(unseen)",   1, "EXT106_All_raw_r"),
]

a1_rows = []
for fac_lbl, f_row, mk in FACET_SUITES:
    ref_v = float(ref_s1[mk])
    for vid, m_lbl, m_col in ABL_BAR_ORDER_STYLE:
        if vid == "Full_Frozen_s1":
            continue
        rw = dn_idx.loc[vid]
        dv = (float(rw[mk]) - ref_v) / ref_v * 100.0
        q1_v = float(rw[f"{mk}_delta_ci95_lo"]) / ref_v * 100.0
        q3_v = float(rw[f"{mk}_delta_ci95_hi"]) / ref_v * 100.0
        a1_rows.append(dict(
            facet=fac_lbl, facet_row=f_row, method=vid, label=m_lbl,
            color=m_col, value=dv, q25=q1_v, q75=q3_v,
        ))
put("A_denovo_bars.tsv", a1_rows)

PARETO_LABEL_XY_POS = {
    "Abl4_NoCORUM_Stoich_s1": ("−CORUM",      0.398, 83.5, "right"),
    "Full_Frozen_3seed":        ("Full 3-seed", 0.398, 81.9, "right"),
    "Full_Frozen_s1":           ("Full seed 1", 0.398, 80.1, "right"),
    "Abl6_NoF0_Decomp_s1":    ("−F0 base",    0.304, 76.8, "left"),
    "Abl2_No3DStruct_s1":     ("−3D graph",   0.395, 78.3, "right"),
    "Abl1_NoESM2_s1":         ("−ESM-2",      0.395, 76.7, "right"),
    "Abl5_NoLineageFiLM_s1":  ("−FiLM",       0.362, 75.3, "right"),
    "Abl3_NoKinaseMotif_s1":  ("−Motif",      0.398, 74.8, "right"),
    "Ctrl1_NoPTMBridge_s1":   ("−Bridge",     0.368, 73.2, "right"),
    "Ctrl2_NoScF0_s1":        ("−sc F0",      0.405, 72.6, "right"),
    "Ctrl3_NoNoiseMask_s1":   ("−Noise mask", 0.398, 70.9, "right"),
}
PARETO_CAT_COLOR = {
    "Reference_Ensemble":   ("Full",          CORAL_C),
    "Reference_SingleSeed": ("Full",          SOFT_CR),
    "Core_DeNovo_Ablation": ("Core ablation", TEAL_C),
    "Retrained_Control":    ("Control",       BLUE_C),
}

a2_rows = []
for vid, _, _ in ABL_BAR_ORDER_STYLE:
    rw = dn_idx.loc[vid]
    cat_raw = str(rw["category"])
    cat_lbl, cat_col = PARETO_CAT_COLOR.get(cat_raw, ("Core ablation", TEAL_C))
    xv = float(rw["VAL793_All_r"])
    yv = float(rw["GEO85_Target_Downreg_Frac"]) * 100.0
    lbl_s, tx_v, ty_v, ha_s = PARETO_LABEL_XY_POS[vid]
    a2_rows.append(dict(
        x=xv, y=yv, category=cat_lbl, color=cat_col,
        label=lbl_s, tx=tx_v, ty=ty_v, ha=ha_s,
    ))
put("B_denovo_pareto.tsv", a2_rows)
opt_inh_pct = float(dn_idx.loc["Full_Frozen_3seed", "GEO85_Target_Downreg_Frac"]) * 100.0
panel_meta["data/B_denovo_pareto.tsv"] = {
    "title": "Steady-state vs dynamic Pareto frontier",
    "thresh_x": float(ref_s1["VAL793_All_r"]),
    "thresh_y": float(ref_s1["GEO85_Target_Downreg_Frac"]) * 100.0,
}

# ==============================================================================
# PANEL B: Off-Chip Commercial Assay Decoding on Blind CPTAC VAL-793
# ==============================================================================
PANEL_SPECS_B = [
    ("Broad_LINCS_L1000_978",           "L1000",      SLATE_C),
    ("NanoString_PanCancer_770",        "PanCancer",  SLATE_C),
    ("10x_Xenium_Tumor_FFPE_480",       "Xenium 480", SLATE_C),
    ("10x_Xenium_MultiTissue_Cancer_377", "Xenium 377", SLATE_C),
]
off_s_idx = t_off_s[t_off_s["site_stratum"].str.contains("Off_Chip")].set_index("panel_code")
off_k_idx = t_off_k[t_off_k["kinase_stratum"] == "Off_Chip_Kinase_Gene_Unmeasured"].set_index("panel_code")

b1_rows = []
for p_code, r_lbl, r_col in PANEL_SPECS_B:
    rs = off_s_idx.loc[p_code]
    rk = off_k_idx.loc[p_code]
    ret_glob = float(rs["pct_full_global_r_retained"])
    ref_ksea = float(rk["full_19938_ref_KSEA_r"])
    imp_rna  = float(rk["PPCA_Imputed_Kinase_Own_mRNA_r"])
    imp_ret  = 100.0 * imp_rna / ref_ksea if ref_ksea > 0 else 0.0
    CELL_SPECS = [
        ("Site r", "Off-site",   float(rs["SCP2000_PPCA_global_r"]),          ret_glob,                                     1),
        ("±1SD",   "Off-site",   float(rs["SCP2000_PPCA_extreme_1SD_AUROC"]), float(rs["pct_full_excess_AUROC_retained"]),  1),
        ("KSEA",   "Off-kinase", float(rk["SCP2000_PPCA_KSEA_r"]),            float(rk["pct_full_KSEA_r_retained"]),        1),
        ("RNA",    "Off-kinase", imp_rna,                                     imp_ret,                                      0),
    ]
    for c_nm, cg_nm, cv, sv, is_s in CELL_SPECS:
        sv_c = sv if sv >= 6.0 else 6.0
        b1_rows.append(dict(
            row=r_lbl, col=c_nm, size_val=sv_c, color_val=cv,
            col_group=cg_nm, row_bar=ret_glob, row_bar_color=r_col, sig=is_s,
        ))
put("B1_offpanel_bubbles.tsv", b1_rows)
rets_b = [float(off_s_idx.loc[pc, "pct_full_global_r_retained"]) for pc, _, _ in PANEL_SPECS_B]
panel_meta["data/B1_offpanel_bubbles.tsv"] = {
    "title": "Off-chip targeted panel decoding",
}

# ==============================================================================
# PANEL C: Isotonic Confidence Calibration (C1 Acc-Recall + C2 Tier A/B/C ECE)
# ==============================================================================
a_val = t_arc[t_arc["dataset"] == "CPTAC_VAL_793_Blind_Test"].copy()
cal_spec = [
    ("Isotonic_3SeedSD_Freq_ParentExpr (Full)", "Isotonic",     OWNC,   "o", "-"),
    ("Uncalibrated_Raw_Magnitude_Sigmoid",      "Uncalibrated", TEAL_C, "s", "--"),
    ("Permuted_Confidence_Negative_Control",    "Permuted",     BASE_C, "v", ":"),
]
recalls = [10, 20, 30, 50, 70, 85, 100]
d1_rows = []
for craw, clab, ccol, mk, ls in cal_spec:
    sub = a_val[(a_val["calibration_model"] == craw) & (a_val["recall_pct"].isin(recalls))].sort_values("recall_pct")
    for _, r in sub.iterrows():
        x_rec = int(r["recall_pct"])
        acc_v = float(r["cumulative_directional_acc"])
        d1_rows.append(dict(group=clab, x=x_rec, mean=acc_v, color=ccol, marker=mk, ls=ls))
put("D1_cal_curve.tsv", d1_rows)

e_val = t_ece[t_ece["dataset"] == "CPTAC_VAL_793_Blind_Test"].set_index("confidence_tier")
tier_order = [
    ("Tier_C_Exploratory_Low_Confidence", "C"),
    ("Tier_B_Moderate_Confidence",        "B"),
    ("Tier_A_High_Confidence",            "A"),
    ("All_Tiers_Combined",                "All"),
]
d2_rows = []
for traw, tlab in tier_order:
    r = e_val.loc[traw]
    vp = float(r["mean_predicted_confidence"])
    vo = float(r["empirical_directional_accuracy"])
    d2_rows += [
        dict(facet=tlab, method="pred", label="Predicted", color=TEAL_C, value=vp),
        dict(facet=tlab, method="obs",  label="Observed",  color=OWNC,   value=vo),
    ]
put("D2_tier_ece.tsv", d2_rows)
ece_u = float(e_val.loc["All_Tiers_Combined", "uncalibrated_ece"])
ece_c = float(e_val.loc["All_Tiers_Combined", "calibrated_ece"])
panel_meta["data/D2_tier_ece.tsv"] = {
    "title": "Confidence tier calibration",
}

# ==============================================================================
# PANEL D: Patient kNN RBO (D1, 12 cohorts, n = 313) + Atlas Non-mRNA Variance (D2, 10 readouts)
# ==============================================================================
STUDY_SHORT_LABELS = {
    "PDC000205": "GBM", "PDC000149": "KIRC",
    "korean_neversmoker_luad_2024": "LUAD", "FU_ICCA_OEP001105": "ICCA",
    "PDC000554": "OV", "multiple_myeloma_2024": "MM",
    "PDC000117": "BRCA", "PDC000174": "LIHC",
    "PDC000271": "UCEC", "PDC000441": "PDAC",
    "cervical_pumc_2024": "CESC", "highrisk_prostate_china_2024": "PRAD", "adult_aml_china_2025": "AML",
}
studies_ord = t_rbo.groupby("study")["rbo_pred"].median().sort_values(ascending=False).index.tolist()
n_rbo_tot = int(len(t_rbo))
e1_rows = []
for idx_s, st in enumerate(studies_ord):
    sub = t_rbo[t_rbo["study"] == st]
    frow = 0 if idx_s < 6 else 1
    fac = f"{STUDY_SHORT_LABELS.get(st, st)}\n({len(sub)})"
    for mid, mlab, mcol, col_k in [
        ("rand_null", "Random null", MRNA_C, "rbo_null"),
        ("mrna",      "Parent mRNA", APRI_C, "rbo_mrna"),
        ("scp",       "SCP2000",     OWNC,   "rbo_pred"),
    ]:
        vm = float(sub[col_k].median())
        vq1 = float(sub[col_k].quantile(0.25))
        vq3 = float(sub[col_k].quantile(0.75))
        e1_rows.append(dict(
            facet=fac, facet_row=frow, method=mid, label=mlab, color=mcol,
            value=vm, q25=vq1, q75=vq3,
        ))
put("E1_knn_rbo.tsv", e1_rows)
panel_meta["data/E1_knn_rbo.tsv"] = {
    "title": f"Patient kNN RBO ({len(studies_ord)} cohorts, n = {n_rbo_tot})",
}


def short_readout_domain(dom: str, ro: str) -> tuple[str, str]:
    d = "GTEx" if "GTEx v8" in dom else ("TCGA" if "TCGA" in dom else "scRNA")
    if "sibling" in ro.lower():
        return f"{d} Sibling", d
    if "KSEA" in ro:
        return f"{d} KSEA", d
    if "independent" in ro.lower():
        return f"{d} Indep.", d
    return f"{d} Total", d


DOM_COLORS = {"GTEx": TEAL_C, "TCGA": CORAL_C, "scRNA": BLUE_C}
t_var_sorted = t_var.sort_values("context_non_mrna_lfc_var_pct", ascending=False)
e2_rows = []
for _, r in t_var_sorted.iterrows():
    lbl, dom = short_readout_domain(str(r["atlas_domain"]), str(r["readout"]))
    v_non = float(r["context_non_mrna_lfc_var_pct"])
    is_tot = lbl.endswith("Total")
    e2_rows.append(dict(
        item=lbl, value=v_non,
        color="#94A3B8" if is_tot else TEAL_C,
        badge_color=DOM_COLORS[dom],
    ))
put("E2_vardecomp_lollipop.tsv", e2_rows)
panel_meta["data/E2_vardecomp_lollipop.tsv"] = {
    "title": "Non-mRNA Atlas signaling variance",
}

(D / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("FigS4 (panels A-D) prep complete.")
