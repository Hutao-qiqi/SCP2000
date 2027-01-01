#!/usr/bin/env python3
"""Prepare Supplementary Figure 15 data tables for renal trial stratification and dark-kinome druggability.

Formats randomized trial interaction forests, a 60-site by 726-patient JAVELIN matrix, cross-validated cutpoint scans, compartment survival bubbles, I-SPY2 causal reallocation heatmaps, microdissected RPPA correlations, and dark-kinase clinical summaries. These analyses evaluate whether predicted signaling stratifies treatment benefit and uncovers actionable understudied kinases.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
DATA_DIR = HERE / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS15")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs  # noqa: E402

t_rct = fs.table("FigS17ab_RCT_Summary")
t_cv = fs.table("FigS17a_JAVELIN_CV")
t_hero = fs.table("FigS6c_JAVELIN_726x60_Hero")
t_cut = fs.table("FigS6b_Cutpoint_Scan")
t_comp = fs.table("FigS6f_RCC_Compartment_Survival")
t_ispy = fs.table("FigS6c_ISPY2_Realloc_Nulls")
t_lcm = fs.table("FigS18d_LCM_RPPA_736")
t_dark_sum = fs.table("FigS15i_AFK_Clinical_Dark_Summary")
t_dark_det = fs.table("FigS15i_AFK_Clinical_Dark_Detail")

C_CRIMSON = "#D6453E"
C_CORAL   = "#E57A73"
C_TEAL    = "#1F9D8B"
C_VIOLET  = "#6C5CE7"
C_COBALT  = "#2B6CB0"
C_AMBER   = "#E08A2E"
C_SLATE   = "#64748B"
C_GRAY    = "#94A3B8"
C_HDR     = "#EEF2F6"


def fmt_p_short(p: float) -> str:
    if not np.isfinite(p):
        return ""
    p = float(p)
    if p >= 0.10:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}".rstrip("0").rstrip(".")
    p = max(p, 1e-16)
    e = int(math.floor(math.log10(p)))
    m = p / (10 ** e)
    sup = str(e).replace("-", "\u207b").translate(str.maketrans("0123456789", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"))
    return f"{round(m):.0f}\u00d710{sup}"


_s6_builder = FS_ROOT / "special/figs6_clinical/build_figs6_assets.py"
if _s6_builder.is_file():
    subprocess.run([sys.executable, str(_s6_builder)], check=True)


def rct_match(prefix: str, n_pat: int, ep: str, bkey: str):
    m = (
        t_rct["trial"].astype(str).str.startswith(prefix)
        & (t_rct["n_patients"] == n_pat)
        & (t_rct["endpoint"] == ep)
        & (t_rct["cutpoint_rule"] == "Cohort_50pct_Median")
        & (t_rct["biomarker_key"] == bkey)
    )
    return t_rct[m].iloc[0]


b_rows = []
for item_lbl, pref, n_p, ep in [
    ("JAVELIN PFS",       "JAVELIN",       726, "PFS"),
    ("IMmotion Combo PFS","IMmotion150",   177, "PFS"),
    ("IMmotion Mono PFS", "IMmotion150",   175, "PFS"),
    ("CM 025 PFS",        "CheckMate 025", 250, "PFS"),
    ("CM 025 OS",         "CheckMate 025", 250, "OS"),
]:
    for ep_lbl, bkey, c_sig in [
        ("Immune - VEGFR", "ImmInf_minus_VEGFR_PredActivity", C_CRIMSON),
        ("Vascular VEGFR", "VEGFR_PredActivity_Bulk",         C_TEAL),
    ]:
        rw = rct_match(pref, n_p, ep, bkey)
        hr_v = float(rw["regimen_selection_hr"])
        lo_v = float(rw["regimen_selection_ci95_lo"])
        hi_v = float(rw["regimen_selection_ci95_hi"])
        pv = float(rw["regimen_selection_lrt_p"])
        b_rows.append(dict(
            item=item_lbl, endpoint=ep_lbl,
            hr=hr_v, lo=lo_v, hi=hi_v,
            p_val=pv, p_text=fmt_p_short(pv),
            color=c_sig,
        ))
pd.DataFrame(b_rows).to_csv(DATA_DIR / "B_rct_swap_forest.tsv", sep="\t", index=False)

# Panel C: 60-phosphosite x 726-patient multi-module heatmap
hero_sorted = t_hero.sort_values("patient_rank").reset_index(drop=True)
site_cols = [c for c in hero_sorted.columns if ":" in c]
mod_pal_c = {
    "RIPK2":    C_CRIMSON,
    "IRAK1":    C_VIOLET,
    "LCK":      C_COBALT,
    "KDR/FLT1": C_TEAL,
}
kin_counts = {}
for sc in site_cols:
    kn_raw = sc.split("_")[0]
    kn = "KDR/FLT1" if kn_raw in ("KDR", "FLT1") else kn_raw
    kin_counts[kn] = kin_counts.get(kn, 0) + 1

p_cols_c = [f"P{i + 1}" for i in range(len(hero_sorted))]
sc_z_c = hero_sorted["imm_minus_vegfr_z"].to_numpy(float)
arm_c = [C_CRIMSON if int(a) == 1 else C_COBALT for a in hero_sorted["arm_indicator"].to_numpy(int)]
rec_c = [C_TEAL if int(r) == 1 else C_GRAY for r in hero_sorted["recommended_combo"].to_numpy(int)]
n_rec_cut = int((hero_sorted["recommended_combo"].to_numpy(int) == 1).sum())

c_hero_rows = []
seen_kin_bar = set()
for sc in site_cols:
    kn_raw = sc.split("_")[0]
    kn = "KDR/FLT1" if kn_raw in ("KDR", "FLT1") else kn_raw
    mcol = mod_pal_c.get(kn, C_TEAL)
    vals_s = pd.Series(hero_sorted[sc].to_numpy(float)).rolling(5, center=True, min_periods=1).mean().to_numpy(float)
    r_lbl = kn if kn not in seen_kin_bar else sc.replace("_", " ")
    rb_val = float(kin_counts[kn]) if kn not in seen_kin_bar else np.nan
    seen_kin_bar.add(kn)
    for pi in range(len(hero_sorted)):
        c_hero_rows.append(dict(
            row=r_lbl,
            col=p_cols_c[pi],
            value=round(float(vals_s[pi]), 3),
            module=kn,
            module_color=mcol,
            score_val=round(float(sc_z_c[pi]), 3),
            track_1=arm_c[pi],
            track_2=rec_c[pi],
            row_bar=rb_val,
            row_bar_color=mcol,
        ))
pd.DataFrame(c_hero_rows).to_csv(DATA_DIR / "C_javelin_60x726_onco.tsv", sep="\t", index=False)

# Panel D: JAVELIN deconvolved tumor compartment vs bulk CV forest
d_rows = []
for slbl, scheme_s, desc_sub in [
    ("Tumor 5-fold CV",   "5-Fold Stratified Out-of-Fold CV",  "Deconvolved Tumor Compartment, Out-of-Fold Median"),
    ("Tumor 10-fold CV",  "10-Fold Stratified Out-of-Fold CV", "Deconvolved Tumor Compartment, Out-of-Fold Median"),
    ("Immune - VEGFR",    "5-Fold Stratified Out-of-Fold CV",  "(Bulk, Out-of-Fold Cutpoint)"),
    ("Vascular VEGFR",    "5-Fold Stratified Out-of-Fold CV",  "(Bulk, Out-of-Fold Median Cut)"),
]:
    sub_s = t_cv[(t_cv["cv_scheme"] == scheme_s) & t_cv["selector_description"].astype(str).str.contains(desc_sub, regex=False)]
    r_rec = sub_s[sub_s["patient_group"].astype(str).str.startswith("Combo_Preferred")].iloc[0]
    r_non = sub_s[sub_s["patient_group"].astype(str).str.startswith("Sunitinib_Sufficient")].iloc[0]
    pv_d = float(r_rec["oof_stratum_regimen_diff_p"])
    for ep_lbl, rr, col_r in [("Recommended", r_rec, C_CRIMSON), ("Non-rec.", r_non, C_GRAY)]:
        d_rows.append(dict(
            item=slbl, endpoint=ep_lbl,
            hr=float(rr["hr_avelumab_axitinib_vs_sunitinib"]),
            lo=float(rr["ci95_lo"]),
            hi=float(rr["ci95_hi"]),
            p_val=pv_d, p_text=fmt_p_short(pv_d),
            color=col_r,
        ))
pd.DataFrame(d_rows).to_csv(DATA_DIR / "D_javelin_cv_forest.tsv", sep="\t", index=False)

# Panel E: 3-facet continuous P20-P80 cutpoint scan (neutral headers, tight ylim)
e_rows = []
sw = t_cut.copy()
sw["pct_lbl"] = sw["stratum_or_test"].astype(str).str.extract(r"Score_ge_(P\d+)")
for coh_pref, fac_lbl, tr_col in [
    ("JAVELIN",     "JAVELIN",     C_CRIMSON),
    ("IMmotion150", "IMmotion150", C_COBALT),
    ("ICON7",       "ICON7",       C_TEAL),
]:
    sub_c = sw[sw["cohort"].astype(str).str.startswith(coh_pref)].copy()
    sub_c["pct_num"] = sub_c["pct_lbl"].str.replace("P", "", regex=False).astype(int)
    sub_c = sub_c.sort_values("pct_num")
    for _, rw in sub_c.iterrows():
        e_rows.append(dict(
            facet=fac_lbl, group="Recommended HR",
            x=int(rw["pct_num"]), y=float(rw["estimate"]),
            lo=float(rw["ci95_lo"]), hi=float(rw["ci95_hi"]),
            color=tr_col, ls="-", facet_color=C_HDR,
        ))
pd.DataFrame(e_rows).to_csv(DATA_DIR / "E_cutpoint_scan.tsv", sep="\t", index=False)

# Panel F: RCC clinical trials compartment x readout survival bubble_matrix
f_rows = []
for _, rw in t_comp.iterrows():
    reg = str(rw["regimen_unstratified"]).split(" (")[0]
    if "All Regimens Pooled" in reg:
        continue
    tr = str(rw["trial"]).replace(" Renal 101", "").replace(" E-MTAB-3267", "")
    kin = str(rw["target_kinases"]).replace("KDR+FLT1", "VEGFR")
    short_reg = "Combo" if ("Avelumab" in reg or "Atezo" in reg) else "Sun."
    tr_s = tr.replace("IMmotion150", "IMm.").replace("JAVELIN", "JAV.").replace("EuroTARGET", "EuroT.")
    rlbl = f"{tr_s} {short_reg} {kin}"
    for col_nm, hr_k, pv_k in [
        ("Endo.", "endothelial_hr_per_sd",     "endothelial_p"),
        ("Tumor", "tumor_intrinsic_hr_per_sd", "tumor_intrinsic_p"),
        ("Bulk",  "unseparated_bulk_hr_per_sd","unseparated_bulk_p"),
        ("mRNA",  "bulk_target_mrna_hr_per_sd","bulk_target_mrna_p"),
    ]:
        hv = float(rw[hr_k]) if pd.notna(rw[hr_k]) else 1.0
        pv = float(rw[pv_k]) if pd.notna(rw[pv_k]) else 1.0
        f_rows.append(dict(
            row=rlbl, col=col_nm,
            size_val=-math.log10(max(pv, 1e-8)) * 10.0,
            color_val=math.log2(max(hv, 0.25)),
            sig=1 if pv < 0.05 else 0,
        ))
pd.DataFrame(f_rows).to_csv(DATA_DIR / "F_rcc_compartment_bubbles.tsv", sep="\t", index=False)

# Panel G: I-SPY2 annotated matrix heatmap across 8 methods x 3 causal estimators
method_specs = [
    ("SCP2000",        "Y_total Unified",     C_CRIMSON),
    ("SCP2000 site",   "Pure Y_total",        C_CORAL),
    ("LCM-RPPA",       "Paired LCM-RPPA",     C_AMBER),
    ("PROGENy",        "Pathway PROGENy",     C_GRAY),
    ("Random null",    "Random Eligible-Arm", C_GRAY),
    ("5-fold Ridge",   "Ridge Regression",    C_GRAY),
    ("Substrate mRNA", "Substrate-mRNA KSEA", C_GRAY),
    ("ssGSEA",         "Pathway ssGSEA",      C_GRAY),
]
obs_pcr_base = float(t_ispy["observed_trial_pcr_pct"].dropna().iloc[0]) if "observed_trial_pcr_pct" in t_ispy.columns else 35.64
g_rows = []
for mlbl, msub, rcol in method_specs:
    dr_sub = t_ispy[(t_ispy["estimator"] == "DR-AIPW") & t_ispy["method"].astype(str).str.contains(msub, regex=False)]
    if dr_sub.empty:
        ov_pcr = obs_pcr_base
    elif "reallocated_pcr_pct" in dr_sub.columns and pd.notna(dr_sub["reallocated_pcr_pct"].iloc[0]):
        ov_pcr = float(dr_sub["reallocated_pcr_pct"].iloc[0])
    else:
        ov_pcr = obs_pcr_base + float(dr_sub["pcr_gain_pct"].iloc[0])
    for est_key, col_lbl in [
        ("DR-AIPW",       "DR-AIPW"),
        ("IPW",           "Hajek IPW"),
        ("G-computation", "G-comp."),
    ]:
        hit = t_ispy[(t_ispy["estimator"] == est_key) & t_ispy["method"].astype(str).str.contains(msub, regex=False)]
        if hit.empty:
            val_diff, ctxt = np.nan, ""
        else:
            vp = float(hit["reallocated_pcr_pct"].iloc[0]) if ("reallocated_pcr_pct" in hit.columns and pd.notna(hit["reallocated_pcr_pct"].iloc[0])) else (obs_pcr_base + float(hit["pcr_gain_pct"].iloc[0]))
            val_diff, ctxt = vp - obs_pcr_base, f"{vp:.1f}%"
        g_rows.append(dict(
            row=mlbl, col=col_lbl,
            value=val_diff,
            cell_text=ctxt,
            row_bar=ov_pcr,
            row_bar_color=rcol,
        ))
pd.DataFrame(g_rows).to_csv(DATA_DIR / "G_causal_heatmap.tsv", sep="\t", index=False)

# Panel H: Purified microdissected LCM-RPPA across 9 kinases
lcm_top = t_lcm.sort_values("auroc_tumor_intrinsic_activity", ascending=False).reset_index(drop=True)
h1_rows = []
for _, rw in lcm_top.iterrows():
    kn = str(rw["target_kinase"])
    for col_lbl, c_key in [
        ("Tumor",   "spearman_rho_tumor_intrinsic_activity"),
        ("Bulk",    "spearman_rho_bulk_activity"),
        ("mRNA",    "spearman_rho_target_mrna"),
        ("Substr.", "spearman_rho_substrate_mrna"),
    ]:
        vv = float(rw[c_key])
        h1_rows.append(dict(row=kn, col=col_lbl, value=vv, cell_text=f"{vv:.2f}"))
pd.DataFrame(h1_rows).to_csv(DATA_DIR / "H1_lcm_rho_heatmap.tsv", sep="\t", index=False)

h2_rows = []
for _, rw in lcm_top.iterrows():
    h2_rows.append(dict(
        item=str(rw["target_kinase"]),
        value=float(rw["auroc_tumor_intrinsic_activity"]),
        base_value=float(rw["auroc_target_mrna"]),
        color=C_CRIMSON,
        base_color=C_GRAY,
    ))
pd.DataFrame(h2_rows).to_csv(DATA_DIR / "H2_lcm_auroc_lollipop.tsv", sep="\t", index=False)

# ==============================================================================
# Panel I (I1 + I2 + I3): Zero-Literature Dark-Kinome Clinical Druggability,
# Exact-CI PureDark 3D Kinases / Multivariable TCGA Dark Sites & Polarity-Aligned I-SPY2 pCR
# ==============================================================================
i1_rows = []
for coh_pref, item_lbl in [
    ("RCT5_ISPY2_Breast",            "I-SPY2 (12,246)"),
    ("TCGA_PanCancer",               "TCGA (20)"),
    ("RCT1_JAVELIN_Renal101_Phase3", "JAVELIN (7,341)"),
    ("RCT2_IMmotion150_Phase2",      "IMm. 150 (650)"),
]:
    rw_s = t_dark_sum[t_dark_sum["cohort_or_trial"].astype(str).str.startswith(coh_pref)].iloc[0]
    pct_act = float(rw_s["primary_metric_value"])
    pct_fda = float(rw_s["secondary_metric_value"])
    i1_rows.append(dict(
        item=item_lbl,
        value=pct_act,
        base_value=pct_fda,
        color=C_CRIMSON,
        base_color=C_COBALT,
    ))
pd.DataFrame(i1_rows).to_csv(DATA_DIR / "I1_dark_druggable_lollipop.tsv", sep="\t", index=False)

# I2: Lead FDA-druggable PureDark 3D kinases (CDK6, IRAK1, PRKCB) and multivariable dark orphan sites
i2_rows = []
for coh_pref, item_nm, c_dot in [
    ("RCT1_JAVELIN_Renal101_Phase3", "JAV. CDK6 (3D)",  C_CRIMSON),
    ("RCT2_IMmotion150_Phase2",      "IMm. IRAK1 (3D)", C_CRIMSON),
    ("RCT3_CheckMate025",            "CM025 PRKCB",     C_CORAL),
]:
    rw_k = t_dark_sum[t_dark_sum["cohort_or_trial"].astype(str).str.startswith(coh_pref)].iloc[0]
    hr_k = float(rw_k["ctrl_mRNA_value"])
    lo_k = float(rw_k["ci95_lo"])
    hi_k = float(rw_k["ci95_hi"])
    pv_k = float(rw_k["two_sided_p_value"])
    pt_k = fmt_p_short(pv_k)
    i2_rows.append(dict(item=item_nm, hr=hr_k, lo=lo_k, hi=hi_k, p_val=pv_k, p_text=pt_k, color=c_dot))

# Clinical dark-site summary: select minimum-p site per trial and reconstruct 95% CI from HR and Wald Z
if "ci95_lo" not in t_dark_det.columns:
    _se = (np.log(t_dark_det["HR_SCP2000_Dshared_adjF0"].astype(float)) / t_dark_det["Wald_Z_Dshared_adjF0"].astype(float)).abs()
    t_dark_det["ci95_lo"] = np.exp(np.log(t_dark_det["HR_SCP2000_Dshared_adjF0"].astype(float)) - 1.96 * _se)
    t_dark_det["ci95_hi"] = np.exp(np.log(t_dark_det["HR_SCP2000_Dshared_adjF0"].astype(float)) + 1.96 * _se)
def _top_site(pref):
    g = t_dark_det[t_dark_det["clinical_cohort"].astype(str).str.startswith(pref)]
    return g.loc[g["two_sided_P_Dshared_adjF0"].astype(float).idxmin()]
_sj, _si = _top_site("RCT1_JAVELIN"), _top_site("RCT2_IMmotion150")
for coh_pref, s_key, item_nm, c_dot in [
    ("RCT1_JAVELIN",    _sj["dark_site_key"], f"JAV. {_sj['substrate_gene']} {_sj['dark_site_key'].split(':')[1]}", C_COBALT),
    ("RCT2_IMmotion150", _si["dark_site_key"], f"IMm. {_si['substrate_gene']} {_si['dark_site_key'].split(':')[1]}", C_COBALT),
    ("TCGA_PanCancer",  "P21860:S982",  "TCGA ERBB3 S982",  C_COBALT),
    ("TCGA_PanCancer",  "P37173:S548",  "TCGA TGFBR2 S548", C_COBALT),
    ("TCGA_PanCancer",  "P08069:S1339", "TCGA IGF1R S1339", C_COBALT),
]:
    rw_d = t_dark_det[
        t_dark_det["clinical_cohort"].astype(str).str.startswith(coh_pref)
        & (t_dark_det["dark_site_key"] == s_key)
    ].iloc[0]
    hr_d = float(rw_d["HR_SCP2000_Dshared_adjF0"])
    lo_d = float(rw_d["ci95_lo"])
    hi_d = float(rw_d["ci95_hi"])
    pv_d = float(rw_d["two_sided_P_Dshared_adjF0"])
    pt_d = fmt_p_short(pv_d)
    i2_rows.append(dict(item=item_nm, hr=hr_d, lo=lo_d, hi=hi_d, p_val=pv_d, p_text=pt_d, color=c_dot))
pd.DataFrame(i2_rows).to_csv(DATA_DIR / "I2_dark_clinical_forest.tsv", sep="\t", index=False)

# I3: Polarity-aligned I-SPY2 (n=988) discrimination AUROC (+pCR sensitivity vs -pCR resistance [1 - AUROC])
rw_ispy_k = t_dark_sum[t_dark_sum["cohort_or_trial"].astype(str).str.startswith("RCT5_ISPY2_Breast")].iloc[0]
auc_irak1 = float(rw_ispy_k["ctrl_mRNA_value"])
auc_irak1_f0 = float(rw_ispy_k["ctrl_ParentF0_or_Random_value"])

i3_rows = [
    dict(item="IRAK1 3D (+pCR)", value=auc_irak1, base_value=auc_irak1_f0, color=C_CRIMSON, base_color=C_GRAY),
]
ispy_det = t_dark_det[t_dark_det["clinical_cohort"].astype(str).str.startswith("RCT5_ISPY2_Breast")].copy()
_top_is = ispy_det.sort_values("two_sided_P_Dshared_adjF0").head(5)
for s_key, base_lbl in [(r["dark_site_key"], f"{r['substrate_gene']} {r['dark_site_key'].split(':')[1]}") for _, r in _top_is.iterrows()]:
    if "disc_auroc_dark" not in ispy_det.columns or not (ispy_det["dark_site_key"] == s_key).any():
        continue  # Skip rows without polarity-aligned discrimination AUROC
    rw_is = ispy_det[ispy_det["dark_site_key"] == s_key].iloc[0]
    pol_tag = "+pCR" if str(rw_is["pcr_polarity"]).startswith("+") else "−pCR"
    c_pt = C_CRIMSON if pol_tag == "+pCR" else C_AMBER
    v_dk = float(rw_is["disc_auroc_dark"])
    v_f0 = float(rw_is["disc_auroc_parent_f0"])
    i3_rows.append(dict(
        item=f"{base_lbl} ({pol_tag})",
        value=v_dk,
        base_value=v_f0,
        color=c_pt,
        base_color=C_GRAY,
    ))
pd.DataFrame(i3_rows).to_csv(DATA_DIR / "I3_dark_ispy2_lollipop.tsv", sep="\t", index=False)

panel_meta = {
    "data/C_javelin_60x726_onco.tsv": {"cut_col_idx": n_rec_cut},
}
(DATA_DIR / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False), encoding="utf-8")

fs.write_used_tables(str(OUT_DIR))
print("FigS15 prep complete: 9 tables processed.")
