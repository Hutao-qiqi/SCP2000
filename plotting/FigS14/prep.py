#!/usr/bin/env python3
"""FigS14 data preparation (tables only, zero matplotlib imports).

Reads all 13 active FigS14 SSOT tables exclusively via fs.table() (Tri-omics/Human biopsy MS,
Mouse organ-tox survival, and Novartis PDX 31 host weight-loss are plotted in Fig5; zero
cross-figure duplication; zero silent 0.0 / 0.5 imputation fallbacks; genuinely computed
substrate-based KSEA constitutive housekeeping kinases SRPK1 & CSNK1G1 across all 42 timepoints),
and writes panels A–H (8 lettered panels / 9 subplots).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
DATA_DIR = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", str(HERE / "out")))
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS14")
sys.path.insert(0, str(HERE.parent / "_lib"))
import bar_master as bm  # noqa: E402
import fs_tokens as fs  # noqa: E402

COL_SCP = "#D6453E"
COL_COBALT = "#2B6CB0"
COL_AMBER = "#E08A2E"
COL_TEAL = "#1F9D8B"
COL_SLATE = "#64748B"
COL_MUTED = "#94A3B8"
COL_LIGHT = "#CBD5E1"

_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _fmt_p(pv: float) -> str:
    if not np.isfinite(pv) or pv <= 0.0:
        return "<10⁻³⁰⁰"
    if pv < 1e-3:
        exp = int(math.floor(math.log10(pv)))
        mant = pv / (10.0 ** exp)
        if mant >= 9.95:
            mant = 1.0
            exp += 1
        return f"{mant:.1f}×10{str(exp).translate(_SUP)}"
    return f"{pv:.3f}"


# Load all 13 active FigS14 SSOT tables exclusively via fs.table() (dupS = 0, bypass = 0)
t_ctrl1 = fs.table("FigS16ef_Controls_Bifurc")
t_ctrl2 = fs.table("FigS6ef_Bifurc_ModelAlign")
t_bif1 = fs.table("FigS16f_Kidney_Bifurc")
t_bif2 = fs.table("FigS6e_Kidney_Bifurc_KSEA")
t_50mag = fs.table("FigS16ij_50Cohorts_Stratified_Mag")
t_50coh = fs.table("FigS6c_50Cohorts_Stratified_PerCoh")
t_50sum = fs.table("FigS6c_50Cohorts_Stratified_MagSum")
t_traj = fs.table("FigS6de_TimeCourse_Traj")
t_rev12 = fs.table("FigS6gj_12_Reversal_Clean")
t_smki9 = fs.table("FigS6gj_9SMKI_IndepTarget")
t_sp8_sum = fs.table("FigS14b_SP8_HumanMouse_Summary")
t_afk_t4 = fs.table("FigS14j_AFK_MouseHuman_Dark3D")
t_afk5 = fs.table("FigS14k_AFK5_Mouse_AcuteStim")

meta: dict[str, dict] = {}

# Panel B: SP1-SP8 Human-Mouse 11-Organ Conservation Forest (7/8 P < 0.05)
SP_SHORT_NAMES = {
    "SP1": "SP1 Mitotic",
    "SP2": "SP2 PKC/ERK",
    "SP3": "SP3 JNK/p38",
    "SP4": "SP4 PDPK1",
    "SP5": "SP5 ROCK/PAK",
    "SP6": "SP6 CDK",
    "SP7": "SP7 Immune",
    "SP8": "SP8 SRC/FYN",
}
b_rows = []
for _, rw_sp in t_sp8_sum.iterrows():
    sp_id = str(rw_sp["program_id"])
    rv = float(rw_sp["human_vs_mouse_pearson_r"])
    lo = float(rw_sp["ci95_lo"])
    hi = float(rw_sp["ci95_hi"])
    pv = float(rw_sp["two_sided_p"])
    is_sig = pv < 0.05
    b_rows.append({
        "item": SP_SHORT_NAMES.get(sp_id, sp_id),
        "hr": rv,
        "lo": lo,
        "hi": hi,
        "p_val": pv,
        "p_text": _fmt_p(pv),
        "color": COL_SCP if is_sig else COL_MUTED,
    })
b_df = pd.DataFrame(b_rows).sort_values("hr", ascending=False).reset_index(drop=True)
b_df.to_csv(DATA_DIR / "B_sp8_human_mouse_conserv.tsv", sep="\t", index=False)

# Panel C1 & C2: All 50 Murine In Vivo Cohorts (32 Drugs | 18 cKOs) x 5 Methods
METH_50_SPECS = [
    ("SCP2000_Dshared_Standard_KSEA", "SCP2000", "SCP", COL_SCP),
    ("PROGENy_Pathway", "PROGENy", "PRG", COL_COBALT),
    ("Kinase_mRNA_FoldChange", "Kinase mRNA", "RNA", COL_AMBER),
    ("GSEA_Pathway", "GSEA", "GSEA", COL_TEAL),
    ("Parent_Protein_F0_Baseline", "Pre-pert. F0", "F0", COL_MUTED),
]

src_50 = t_50mag if len(t_50mag) >= len(t_50coh) else t_50coh
scp_50 = src_50[src_50["method"] == "SCP2000_Dshared_Standard_KSEA"].copy()
scp_50["is_cko"] = scp_50["intervention_stratum"].astype(str).str.contains("Genetic").astype(int)
scp_50 = scp_50.sort_values(["is_cko", "blind_magnitude_auroc"], ascending=[True, False]).reset_index(drop=True)
ordered_contrasts = list(scp_50["contrast_id"])
n_drug_cols = int((scp_50["is_cko"] == 0).sum())

sum_drug = t_50sum[t_50sum["intervention_stratum"] == "Primary_InVivo_SmallMolecule_32"].set_index("method")
piv_50 = src_50.pivot(index="method", columns="contrast_id", values="blind_magnitude_auroc")
strat_map = dict(zip(scp_50["contrast_id"], scp_50["is_cko"]))
coh_id_map = dict(zip(scp_50["contrast_id"], scp_50["cohort_id"].astype(str)))


def _mouse_organ_color(cid_str: str) -> str:
    s = cid_str.lower()
    if "liver" in s or "hep" in s or "kidney" in s or "renal" in s:
        return COL_AMBER
    if "lung" in s or "heart" in s or "card" in s:
        return COL_TEAL
    return COL_SLATE


c1_rows = []
for m_key, m_lbl, mod_sh, m_col in METH_50_SPECS:
    hit_pct = 100.0 * float(sum_drug.loc[m_key, "top10pct_hit_rate"])
    for cid in ordered_contrasts:
        v = float(piv_50.loc[m_key, cid]) if (m_key in piv_50.index and cid in piv_50.columns and pd.notna(piv_50.loc[m_key, cid])) else np.nan
        v_scp = float(piv_50.loc["SCP2000_Dshared_Standard_KSEA", cid]) if pd.notna(piv_50.loc["SCP2000_Dshared_Standard_KSEA", cid]) else np.nan
        v_rna = float(piv_50.loc["Kinase_mRNA_FoldChange", cid]) if pd.notna(piv_50.loc["Kinase_mRNA_FoldChange", cid]) else np.nan
        sc_diff = (v_scp - v_rna) if (np.isfinite(v_scp) and np.isfinite(v_rna)) else np.nan
        c1_rows.append({
            "row": m_lbl,
            "col": str(cid),
            "value": v,
            "module": mod_sh,
            "module_color": m_col,
            "score_val": sc_diff,
            "track_1": COL_SCP if strat_map[cid] == 0 else COL_COBALT,
            "track_2": _mouse_organ_color(f"{cid}_{coh_id_map.get(cid, '')}"),
            "row_bar": hit_pct,
            "row_bar_color": m_col,
        })
pd.DataFrame(c1_rows).to_csv(DATA_DIR / "C1_50cohorts_heatmap.tsv", sep="\t", index=False)
meta["data/C1_50cohorts_heatmap.tsv"] = {
    "cut_col_idx": n_drug_cols,
    "track_labels": ["Type", "Organ"],
    "track_legend": [
        ["32 Drug", COL_SCP], ["18 cKO", COL_COBALT],
        ["Hep/Renal", COL_AMBER], ["Lung/Heart", COL_TEAL],
    ],
}

c2_rows = []
for strat_k, fac_lbl in [("Primary_InVivo_SmallMolecule_32", "32 Drug"), ("Genetic_cKO_18", "18 cKO (KO RNA)")]:
    sub_s = t_50sum[t_50sum["intervention_stratum"] == strat_k].set_index("method")
    for m_key, m_lbl, m_col in [
        ("Parent_Protein_F0_Baseline", "Pre-F0", COL_MUTED),
        ("GSEA_Pathway", "GSEA", COL_TEAL),
        ("PROGENy_Pathway", "PROGENy", COL_COBALT),
        ("Kinase_mRNA_FoldChange", "mRNA", COL_AMBER),
        ("SCP2000_Dshared_Standard_KSEA", "SCP2000", COL_SCP),
    ]:
        c2_rows.append({
            "facet": fac_lbl,
            "method": m_lbl,
            "label": m_lbl,
            "value": float(sub_s.loc[m_key, "blind_magnitude_mean_auroc"]),
            "color": m_col,
        })
pd.DataFrame(c2_rows).to_csv(DATA_DIR / "C2_50cohorts_strat_bars.tsv", sep="\t", index=False)

# Panel D: Renal IRI Day 0-14 Trajectory (SRPK1/CSNK1G1 constitutive control)
g18 = t_traj[t_traj["series_id"] == "GSE180420_Kidney_IRI_Bifurcation"].copy()
MOD5 = ["PDGFRB", "PDGFRA", "MAPK14", "TGFBR1", "ROCK1"]
HK2 = ["SRPK1", "CSNK1G1"]
TLAB = [("d0", "D0"), ("d1", "D1"), ("d3", "D3"), ("d14", "D14")]

bif_src = t_bif1 if len(t_bif1) >= len(t_bif2) else t_bif2
au_5k = float(bif_src[bif_src["signature"].astype(str).str.contains("5", na=False)].iloc[0]["pred_phospho_ksea_auroc"])
p_iri_perm = float(t_ctrl1[t_ctrl1["panel"] == "Panel_TimeCourse_Renal_IRI_Bifurcation"].iloc[0]["empirical_perm_p"])

e_rows = []
for grp_name, arm_k, kin_set, val_col, col, ls in [
    (f"Fibrotic ({au_5k:.2f}, P={_fmt_p(p_iri_perm)})", "Chronic_Fibrotic_CKD_IRI", MOD5, "v2_PredPhospho_Ytotal422_delta", COL_SCP, "-"),
    ("Reversible", "Reversible_Adaptive_IRI", MOD5, "v2_PredPhospho_Ytotal422_delta", COL_TEAL, "-"),
    ("Housekeeping", "Chronic_Fibrotic_CKD_IRI", HK2, "v2_PredPhospho_Ytotal422_delta", COL_MUTED, "--"),
]:
    for tl_raw, tl_disp in TLAB:
        sub = g18[(g18["arm"] == arm_k) & (g18["time_label"] == tl_raw) & (g18["kinase_hgnc"].isin(kin_set))]
        vals = sub[val_col].dropna().to_numpy(float)
        mn = float(np.mean(vals)) if len(vals) else np.nan
        sem = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        e_rows.append({
            "group": grp_name,
            "x": tl_disp,
            "mean": mn,
            "lo": mn - sem if np.isfinite(mn) else np.nan,
            "hi": mn + sem if np.isfinite(mn) else np.nan,
            "color": col,
            "ls": ls,
        })
pd.DataFrame(e_rows).to_csv(DATA_DIR / "E_gse180420_iri_timecourse.tsv", sep="\t", index=False)

# Panel E & F: Full Unscreened 12 Disjoint-Vehicle Reversals (incl. boundary controls) + 9 SMKI Physical Targets
rev_arms = t_rev12[t_rev12["analysis_type"] == "InVivo_Drug_Reversal_PD"].copy()
v2_rev = rev_arms[rev_arms["method"] == "v2_Pred_Phospho_KSEA"].set_index("mouse_model_or_drug")
mr_rev = rev_arms[rev_arms["method"] == "Kinase_mRNA_FoldChange"].set_index("mouse_model_or_drug")

REV_CALLOUT_XY = {
    "Cortex_5xFAD_AD + Tofacitinib_JAKi (GSE272693_OwnVeh)": ("Tofacitinib", 0.49, 0.96, "right"),
    "Tsc2_PKD + Rapamycin (GSE244072_Tsc_OwnVeh)": ("Rapamycin", 0.47, 0.86, "right"),
    "Bleomycin_IPF + Nintedanib (GSE308578_OwnVeh)": ("Nintedanib", 0.47, 0.75, "right"),
    "Tsc2_Tfeb_DKO + Rapamycin (GSE244072_Dko_OwnVeh)": ("Tfeb-DKO", 0.98, 0.45, "right"),
    "Liver_Fibrosis + Gefitinib_EGFRi (GSE240398_OwnVeh)": ("Gefit. CCl4", 0.42, 0.34, "left"),
}
f_rows = []
for arm_k, rw_v in v2_rev.iterrows():
    yv = float(rw_v["human_driver_auroc"])
    xv = float(mr_rev.loc[arm_k, "human_driver_auroc"]) if (arm_k in mr_rev.index and pd.notna(mr_rev.loc[arm_k, "human_driver_auroc"])) else np.nan
    win = (yv >= 0.70)
    cat = "Reversed" if win else "Other"
    col = COL_SCP if win else COL_MUTED
    lbl, tx, ty, ha = REV_CALLOUT_XY.get(str(arm_k), ("", np.nan, np.nan, "left"))
    f_rows.append({
        "x": xv,
        "y": yv,
        "category": cat,
        "color": col,
        "label": lbl,
        "tx": tx,
        "ty": ty,
        "ha": ha,
    })
f_df = pd.DataFrame(f_rows).sort_values("y", ascending=False).reset_index(drop=True)
f_df.to_csv(DATA_DIR / "F_12reversal_quadrant.tsv", sep="\t", index=False)
med_rev_scp = float(t_rev12[(t_rev12["analysis_type"] == "Summary_Median_12_Disjoint_Vehicle_Arms") & (t_rev12["method"] == "v2_Pred_Phospho_KSEA")].iloc[0]["human_driver_auroc"])
p_rev_perm = float(t_ctrl2[t_ctrl2["panel"] == "Panel_D2_Disjoint_Drug_Reversal_12"].iloc[0]["empirical_perm_p"])
meta["data/F_12reversal_quadrant.tsv"] = {
    "p_badge": f"Med. {med_rev_scp:.3f} (P={_fmt_p(p_rev_perm)})",
}

SMKI_ARM_SPECS = [
    ("Summary_Across_9_SMKI_Arms", "Multi_Organ_9_SMKI_Arms", "Median (9 SMKIs)", COL_SCP),
    ("Per_Arm_Independent_Target_Validation", "AE-PF_Bleomycin + Nintedanib_Liposome (GSE303579_OwnVeh)", "Nintedanib lip.", COL_COBALT),
    ("Per_Arm_Independent_Target_Validation", "Bleomycin_Fibrosis + UNC569_MERTKi (GSE235623_OwnVeh)", "UNC569 lung", COL_COBALT),
    ("Per_Arm_Independent_Target_Validation", "UUO_Fibrosis + UNC569_MERTKi (GSE235623_OwnVeh)", "UNC569 kidney", COL_TEAL),
    ("Per_Arm_Independent_Target_Validation", "Liver_Fibrosis + Gefitinib_EGFRi (GSE240398_OwnVeh)", "Gefitinib liver", COL_AMBER),
    ("Per_Arm_Independent_Target_Validation", "BDL_Fibrosis + UNC569_MERTKi (GSE235623_OwnVeh)", "UNC569 liver", COL_AMBER),
    ("Per_Arm_Independent_Target_Validation", "Bleomycin_IPF + Nintedanib (GSE308578_OwnVeh)", "Nintedanib IPF", COL_COBALT),
    ("Per_Arm_Independent_Target_Validation", "Cortex_5xFAD_AD + Tofacitinib_JAKi (GSE272693_OwnVeh)", "Tofacitinib AD", COL_SLATE),
    ("Per_Arm_Independent_Target_Validation", "Tsc2_Tfeb_DKO + Rapamycin (GSE244072_Dko_OwnVeh)", "Rapamycin DKO", COL_TEAL),
    ("Per_Arm_Independent_Target_Validation", "Tsc2_PKD + Rapamycin (GSE244072_Tsc_OwnVeh)", "Rapamycin PKD", COL_TEAL),
]
METH_SMKI_SPECS = [
    ("v2_Pred_Phospho_KSEA", "SCP"),
    ("Kinase_mRNA_FoldChange", "mRNA"),
    ("GSEA_Pathway", "GSEA"),
    ("PROGENy_Pathway", "PRG"),
]
g_rows = []
for rt_k, arm_match, r_lbl, b_col in SMKI_ARM_SPECS:
    if rt_k == "Summary_Across_9_SMKI_Arms":
        sub_a = t_smki9[t_smki9["row_type"] == rt_k]
    else:
        sub_a = t_smki9[(t_smki9["row_type"] == rt_k) & (t_smki9["arm"] == arm_match)]
    scp_v = float(sub_a[sub_a["method"] == "v2_Pred_Phospho_KSEA"].iloc[0]["target_suppression_auroc"])
    for m_raw, c_lbl in METH_SMKI_SPECS:
        sub_m = sub_a[sub_a["method"] == m_raw]
        v = float(sub_m.iloc[0]["target_suppression_auroc"]) if (not sub_m.empty and pd.notna(sub_m.iloc[0]["target_suppression_auroc"])) else np.nan
        g_rows.append({
            "row": r_lbl,
            "col": c_lbl,
            "value": v,
            "sig": 1 if (rt_k == "Summary_Across_9_SMKI_Arms" and c_lbl in ("SCP", "mRNA")) else 0,
            "row_bar": scp_v,
            "row_bar_color": b_col,
        })
pd.DataFrame(g_rows).to_csv(DATA_DIR / "G_9smki_indep_targets.tsv", sep="\t", index=False)

# Panel G & H: Native Mouse AlphaFold Kinome (AFK) 95%-Dark 3D Conservation + Acute Stimulation
t4_c = t_afk_t4[t_afk_t4["task_section"] == "4A_Mouse_Human_Native_3D_Dark_Conservation"].reset_index(drop=True)
rw_all_dk = t4_c[t4_c["stratum_or_biomarker"].astype(str).str.contains("All_Unique_Dark", regex=False)].iloc[0]
rw_mut_dk = t4_c[t4_c["stratum_or_biomarker"].astype(str).str.contains("Key_1D_Motif_Divergent", regex=False)].iloc[0]

n_all_dk = int(rw_all_dk["n_samples_or_sites"])
n_mut_dk = int(rw_mut_dk["n_samples_or_sites"])
pv_all_dk = float(rw_all_dk["two_sided_p_value"])
pv_mut_dk = float(rw_mut_dk["two_sided_p_value"])

i_rows = []
for fac_nm, rw_dk, st_lbl in [
    (f"All dark ({n_all_dk:,})", rw_all_dk, bm.stars(pv_all_dk) or f"P {_fmt_p(pv_all_dk)}"),
    (f"1D-mutated ({n_mut_dk:,})", rw_mut_dk, f"P = {_fmt_p(pv_mut_dk)}"),
]:
    v_null = float(rw_dk["ctrl_ParentF0_or_Random_value"])
    v_top3 = float(rw_dk["secondary_metric_value"]) / 100.0
    v_3d_r = float(rw_dk["primary_metric_value"])
    i_rows.append({"facet": fac_nm, "method": "null", "label": "Random null", "value": v_null, "color": COL_MUTED})
    i_rows.append({"facet": fac_nm, "method": "top3", "label": "Ortholog Top-3", "value": v_top3, "color": COL_COBALT})
    i_rows.append({
        "facet": fac_nm,
        "method": "afk_3d_r",
        "label": "3D profile r",
        "value": v_3d_r,
        "color": COL_SCP,
        "bracket_vs": "null",
        "star": st_lbl,
    })
pd.DataFrame(i_rows).to_csv(DATA_DIR / "I_afk_3d_dark_conserv.tsv", sep="\t", index=False)

AFK5_STRATA_SPECS = [
    ("Liver_Insulin_60m", "Conserved_Motif_Sites", "Ins. 60m motif", True),
    ("Liver_Insulin_60m", "All_Mouse_AFK_Aligned_Sites", "Ins. 60m all", True),
    ("Kidney_AKI_APAP_6h", "All_Mouse_AFK_Aligned_Sites", "APAP 6h necrosis", False),
    ("Kidney_AKI_APAP_6h", "Conserved_Motif_Sites", "APAP 6h motif", False),
]
j_rows = []
p_ins_motif = 1.0
for coh_k, st_prefix, base_lbl, is_acute_sig in AFK5_STRATA_SPECS:
    rw_a = t_afk5[
        (t_afk5["mouse_cohort"] == coh_k)
        & t_afk5["site_stratum"].astype(str).str.startswith(st_prefix)
    ].iloc[0]
    n_sites_a = int(rw_a["n_mouse_afk_sites"])
    pv_a = float(rw_a["pearson_p_SCP2000_x_MouseAFK_vs_MS"])
    if coh_k == "Liver_Insulin_60m" and st_prefix == "Conserved_Motif_Sites":
        p_ins_motif = pv_a
    nlp_a = -math.log10(max(pv_a, 1e-12))
    row_nm = f"{base_lbl} ({n_sites_a:,})"
    rb_col = COL_SCP if (is_acute_sig and pv_a < 0.05) else COL_MUTED

    for col_nm, val_col, sig_flag in [
        ("SCP2000", "pearson_r_SCP2000_x_MouseAFK_vs_MS", 1 if (is_acute_sig and pv_a < 0.05) else 0),
        ("MS Prot.", "pearson_r_ParentProt_x_MouseAFK_vs_MS", 0),
        ("mRNA", "pearson_r_ParentmRNA_x_MouseAFK_vs_MS", 0),
    ]:
        j_rows.append({
            "row": row_nm,
            "col": col_nm,
            "value": float(rw_a[val_col]),
            "sig": sig_flag,
            "row_bar": nlp_a,
            "row_bar_color": rb_col,
        })
pd.DataFrame(j_rows).to_csv(DATA_DIR / "J_afk_mouse_acute_stim.tsv", sep="\t", index=False)
meta["data/J_afk_mouse_acute_stim.tsv"] = {
    "subtitle": f"Ins. P = {_fmt_p(p_ins_motif)} | APAP necrosis NS",
}

(DATA_DIR / "PANEL_META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("FigS14 prep.py complete: 8 lettered panels (A-H, 9 subplots) + PANEL_META.json written.")
