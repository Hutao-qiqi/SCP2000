#!/usr/bin/env python3
"""Fig5 data preparation (tables only, zero matplotlib imports).
Retrospective organ-toxicity evaluation of 83 FDA-approved kinase inhibitors (sunitinib, axitinib, erlotinib, and combinations; research use only).

Three-Layer / Three-Visual-Center (B + E + K) Clinical & Experimental Pharmacology Roadmap for Fig. 5 (A-L, 174 x 225 mm):
- Layer 1 (Row 1): Whole-Body Organ-Selective Drug Vulnerability (A + B [Visual Center #1])
  A:   Airy whole-body 7-organ anatomical safety pharmacology roadmap (assets/unit5_assets/out/Fig5_A_anatomy_7organs.png)
  B1:  83 FDA kinase inhibitors x 7 normal cell-organ axes (6 positive on-target diagonal blocks + dashed-separated
       7th row Hepatocyte Liver ctrl) + explicit Family / FDA SPL % / FAERS+ strip metadata & 13 clinical drugs
  B2a: Clinical FDA label exposure-incidence curve across 468 (78 SPL drugs x 6 organs) pairs (Q1->Q5 mean +- SEM)
  B2b: Stepped FDA clinical incidence-tier boxplots (<10%, 10-25%, 26-45%, >45% -> normal-cell Spec. Z)
- Layer 2 (Row 2): Normal-Cell Kinase Activity Explains Therapeutic Windows & Divergent Toxicities (C, D, E [Visual Center #2], F)
  C:   4,705 PDX mice (1,847 tumor-host models, 31 regimens) 2D therapeutic window (lightened background cloud)
  D1:  Compact paired boxplots + 83 FDA drug dots comparing Enterocyte SCP2000 vs Target mRNA
  D2:  Compact paired boxplots + 31 in vivo PDX small-molecule regimen dots (Safe vs Toxic: SCP2000 vs Host mRNA)
  E1:  Symmetric dual-scale Sunitinib vs Axitinib 4-kinase stack (Endothelium [0, 12.2] & Marrow HSPC [0, 2.2] highlighting RET)
  E1b: Paired clinical FDA SPL incidence (%) contrast (Hypertension vs Myelosuppression for Sunitinib vs Axitinib)
  E2:  Vertical pharmacology bar-dot assay of murine in vivo TKI cardiomyocyte survival-kinase collapse vs Erlotinib
  F:   Clean Phase III TKI + ICI vs monotherapy 3-organ clinical exposure-incidence regression curves (Colon, Endo., Liver)
- Layer 3 (Rows 3-4): Cross-Species MS Calibration, Feedback Rebound, Tissue Fate Bifurcation & Reversal (G-I + J, K [Visual Center #3], L)
  G:   Murine acute dosing + 7,891 blind-measured MS phosphosites calibration (Insulin 60m r=0.569, APAP 6h r=0.548)
  H:   True uniform 32-drug negative-feedback rebound quadrant (Fig5h_Mouse_32Drugs_TrueTargetZ, 0 norm.ppf estimates)
  I:   Tightened mouse-to-human non-tumor clinical biopsy MS translational bridge (SCP2000 phospho vs Parent protein)
  J:   17-kinase x 36-timepoint strictly chronological longitudinal trajectory matrix (softened [-0.58, 0.58] saturation)
  K:   Half-page hero Renal IRI Day 0-14 dual bifurcation curves (true across-mouse mean +- SEM + individual per-mouse replicates)
  L1:  Compact paired boxplots + 8 connecting trajectories across 8 active in vivo drug-reversal arms (0 shared ctrl)
  L2:  Compact paired boxplots + 8 connecting trajectories across 8 multi-organ fibrosis cohorts (n=341 mice)
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
DATA_DIR = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", str(HERE / "out")))
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "Fig5")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs  # noqa: E402

COL_TERRA  = "#C85A53"
COL_CORAL  = "#E07A5F"
COL_SAND   = "#D99B52"
COL_SAGE   = "#3D9970"
COL_TEAL   = "#1F9D8B"
COL_COBALT = "#2B6CB0"
COL_BLUE   = "#4E79A7"
COL_MAUVE  = "#7E63B8"
COL_SLATE  = "#64748B"
COL_MUTED  = "#94A3B8"
COL_BG_DOT = "#CBD5E1"
COL_OTHER_CLOUD = "#B8C4D2"

# Load ALL active Fig5 SSOT tables + genuine sample-level H & K tables
t_manif   = fs.table("Fig5a_Normal_SC_Manifold")
t_clean   = fs.table("Fig5a_Organ_Toxicity")
t_prof    = fs.table("Fig5abc_83Drugs_Profiles")
t_own83   = fs.table("Fig5ab_83Drugs_OwnSite_LOTFO")
t_spl83   = fs.table("Fig5d_83Drugs_FDA_SPL_SIDER")
t_spl78   = fs.table("Fig5d_78_FDA_SPL_OwnSite")
t_fda_inc = fs.table("Fig5d_FDA_Label_Incidence")

t_pdx_tw  = fs.table("Fig5c_PDX_4705_Therap_Window")
t_m_org   = fs.table("Fig5c_Mouse_Normal_Organs_SideE")
t_tline   = fs.table("Fig5c_TumorLine_vs_NormalSC")
t_pdx31   = fs.table("Fig5g_PDX_31Regimens_BodyWeight")

t_sun_axi = fs.table("Fig5e_Sunitinib_vs_Axitinib")
t_combo   = fs.table("FigS13_TKI_ICI_FDALabel")

t_sites7k = fs.table("Fig5e_Mouse_7891_Sites_Scatter")
t_pk_dz   = fs.table("Fig1e_Mouse_PerKinase_dZ")
t_fb5     = fs.table("Fig5e_Mouse_Feedback_Drugs")
t_btr     = fs.table("Fig5e_Mouse_Blind_Target_Rank")
t_fb32    = fs.table("Fig5h_Mouse_32Drugs_TrueTargetZ")

t_traj    = fs.table("Fig5e_Kidney_Trajectories")
t_iri_rep = fs.table("Fig5k_GSE180420_PerMouse_Rep")

t_mtox    = fs.table("Fig5_Mouse_Organ_Tox")
t_biop    = fs.table("Fig5_HumanBiopsy_MS")
t_fib341  = fs.table("Fig5L_MultiOrgan_Fibrosis_341Mi")
t_rev12   = fs.table("FigS14_12_Reversal")

meta: dict[str, dict] = {}

if not (len(t_manif) == 5841):
    raise ValueError(f"Expected 5,841 normal human SC states, got {len(t_manif)}")

# ==============================================================================
# Layer 1 — Panel B: 83 Drugs x 7 Axes (B1) + Clinical FDA Label Curve & Stepped Boxplots (B2a, B2b)
# ==============================================================================
POS6_LINEAGES = [
    ("Hypertension",        "Vascular_Endothelial",     "Endothelium (HTN)",      "Vasc.", COL_TERRA),
    ("Skin_Rash",           "Epidermal_Keratinocyte",   "Keratinocyte (Rash)",    "Skin",  COL_CORAL),
    ("Diarrhea_Colitis",    "Intestinal_Epithelial",    "Enterocyte (Diarrhea)",  "Gut",   COL_SAND),
    ("Myelosuppression",    "Hematopoietic_Progenitor", "Marrow HSPC (Myelo.)",   "HSPC",  COL_SAGE),
    ("Bleeding_Hemorrhage", "Platelet_Megakaryocyte",   "Megakaryocyte (Bleed.)", "Plt.",  COL_COBALT),
    ("Pneumonitis_ILD",     "Alveolar_Epithelial",      "Alveolar AT2 (Pneum.)",  "AT2",   COL_MAUVE),
]
CTRL7_LINEAGE = ("Hepatotoxicity", "Hepatocyte_Biliary", "Hepatocyte (Liver ctrl)", "Ctrl", COL_MUTED)
ALL7_LINEAGES = POS6_LINEAGES + [CTRL7_LINEAGE]

DRUG_CLUSTER_LEGEND = [
    ["VEGFRi", COL_TERRA],
    ["EGFRi", COL_BLUE],
    ["BTK/ABL", COL_MAUVE],
    ["JAK/FLT", COL_SAGE],
    ["Multi", COL_SAND],
]


def _drug_cluster_color(cls_str: str, n_tgt: int) -> str:
    s = str(cls_str).upper()
    if n_tgt >= 5 and ("MULTI" in s or "KIT" in s or "RET" in s):
        return COL_SAND
    if "VEGFR" in s or "FGFR" in s:
        return COL_TERRA
    if "EGFR" in s or "HER" in s or "ERBB" in s:
        return COL_BLUE
    if "BTK" in s or "ABL" in s:
        return COL_MAUVE
    if "JAK" in s or "FLT3" in s:
        return COL_SAGE
    return COL_SAND


prof_df = t_prof[["drug_name", "drug_class", "primary_kinase_targets", "faers_total_reports"]].merge(
    t_own83.drop(columns=["drug_class"]), on="drug_name", how="inner"
)
if not (len(prof_df) == 83):
    raise ValueError('len(prof_df) == 83')

raw_mat6 = np.column_stack([prof_df[f"own_{lin}"].to_numpy(float) for _, lin, *_ in POS6_LINEAGES])
z_col6 = (raw_mat6 - raw_mat6.mean(axis=0, keepdims=True)) / np.maximum(raw_mat6.std(axis=0, keepdims=True), 1e-8)
z_mat6 = (z_col6 - z_col6.mean(axis=1, keepdims=True)) / np.maximum(z_col6.std(axis=1, keepdims=True), 1e-6)

raw_hep = prof_df["own_Hepatocyte_Biliary"].to_numpy(float)
z_hep = (raw_hep - float(raw_hep.mean())) / max(float(raw_hep.std()), 1e-8)
z_mat7 = np.column_stack([z_mat6, z_hep])

peak_lin_idx = np.argmax(z_mat6, axis=1)
peak_z = np.max(z_mat6, axis=1)
second_z = np.partition(z_mat6, -2, axis=1)[:, -2]
sort_order = np.lexsort((-peak_z, -(peak_z - second_z), peak_lin_idx))

prof_sorted = prof_df.iloc[sort_order].reset_index(drop=True)
z7_sorted = z_mat7[sort_order, :]

spl78_idx = t_spl78.set_index("toxicity_en")
inc78_idx = t_fda_inc.set_index("toxicity_en")
sig_spl_tox = [
    tk for tk, *_ in POS6_LINEAGES
    if (float(spl78_idx.loc[tk, "v2_OwnSite_MaxTarget_p"]) < 0.05)
    or (float(spl78_idx.loc[tk, "v2_OwnSite_SumActiveZ_p"]) < 0.05)
]
_hi_thr_med = float(inc78_idx.loc[sig_spl_tox, "high_incidence_threshold_pct"].median())

spl_max_map = {}
spl_cols_pos6 = [f"spl_pct_{tk}" for tk, *_ in POS6_LINEAGES]
for _, srw in t_spl83.iterrows():
    vals_s = [float(srw[c]) for c in spl_cols_pos6 if c in srw and pd.notna(srw[c])]
    spl_max_map[str(srw["drug_name"]).lower()] = max(vals_s) if vals_s else 0.0

b1_rows = []
for li, (_tk_en, _lin, row_lbl, mod_lbl, mod_col) in enumerate(ALL7_LINEAGES):
    for di, drw in prof_sorted.iterrows():
        dname = str(drw["drug_name"])
        n_tgt = len([t.strip() for t in str(drw["primary_kinase_targets"]).split(",") if t.strip()])
        max_spl = spl_max_map.get(dname.lower(), 0.0)
        t2_col = COL_TERRA if max_spl >= (2.0 * _hi_thr_med) else (COL_SAND if max_spl >= _hi_thr_med else COL_BG_DOT)
        faers_n_pos = sum(int(drw[f"faers_pos_{tk_k}"]) for tk_k, *_ in POS6_LINEAGES if f"faers_pos_{tk_k}" in drw)
        t3_col = COL_TERRA if faers_n_pos >= 2 else (COL_COBALT if faers_n_pos == 1 else COL_BG_DOT)
        b1_rows.append({
            "row": row_lbl,
            "col": dname,
            "value": round(float(z7_sorted[di, li]), 4),
            "module": mod_lbl,
            "module_color": mod_col,
            "track_1": _drug_cluster_color(str(drw["drug_class"]), n_tgt),
            "track_2": t2_col,
            "track_3": t3_col,
        })
pd.DataFrame(b1_rows).to_csv(DATA_DIR / "B1_83drugs_7axes.tsv", sep="\t", index=False)
meta["data/B1_83drugs_7axes.tsv"] = {
    "track_labels": ["Family", "SPL %", "FAERS+"],
    "track_legend": DRUG_CLUSTER_LEGEND,
}

# B2a (Exposure-Incidence Curve: SCP2000 vs Target mRNA) & B2b (Stepped FDA Clinical Incidence-Tier Boxplots)
spl_found_drugs = set(t_spl83[t_spl83["spl_found"] == True]["drug_name"].astype(str))
m_spl78 = (
    t_own83[t_own83["drug_name"].astype(str).isin(spl_found_drugs)]
    .merge(t_prof[["drug_name"] + [f"mRNA_{lin_k}" for _, lin_k, *_ in POS6_LINEAGES]], on="drug_name")
    .merge(t_spl83, on="drug_name")
)
if not (len(m_spl78) == 78):
    raise ValueError('len(m_spl78) == 78')

pairs_468 = []
for tk_en, lin_en, *_ in POS6_LINEAGES:
    s_on = m_spl78[f"own_{lin_en}"].to_numpy(float)
    z_on = (s_on - float(np.mean(s_on))) / max(float(np.std(s_on, ddof=1)), 1e-8)
    s_rna = m_spl78[f"mRNA_{lin_en}"].to_numpy(float)
    z_rna = (s_rna - float(np.mean(s_rna))) / max(float(np.std(s_rna, ddof=1)), 1e-8)
    inc_col = m_spl78[f"label_incidence_pct_{tk_en}"]
    for d_nm, zo, zr, iv in zip(m_spl78["drug_name"], z_on, z_rna, inc_col):
        if pd.notna(iv):
            pairs_468.append({
                "drug": str(d_nm),
                "tox": tk_en,
                "z_on": float(zo),
                "z_rna": float(zr),
                "inc_pct": float(iv),
            })
df_468 = pd.DataFrame(pairs_468)
if not (len(df_468) == 468):
    raise ValueError('len(df_468) == 468')

q_labels = ["Q1", "Q2", "Q3", "Q4", "Q5"]
df_468["q_on"] = pd.qcut(df_468["z_on"].rank(method="first"), 5, labels=q_labels)
df_468["q_rna"] = pd.qcut(df_468["z_rna"].rank(method="first"), 5, labels=q_labels)

b2a_rows = []
for grp_nm, q_col, col_c, ls_c, mk_c, fil_c in [
    ("SCP2000",     "q_on",  COL_TERRA, "-",  "o", 1),
    ("Target mRNA", "q_rna", COL_SLATE, "--", "s", 0),
]:
    for ql in q_labels:
        vals_q = df_468.loc[df_468[q_col] == ql, "inc_pct"].to_numpy(float)
        mu_q = float(np.mean(vals_q))
        sem_q = float(np.std(vals_q, ddof=1) / math.sqrt(max(len(vals_q), 1)))
        b2a_rows.append({
            "group": grp_nm,
            "x": ql,
            "mean": round(mu_q, 3),
            "sd": round(sem_q, 3),
            "lo": round(mu_q - sem_q, 3),
            "hi": round(mu_q + sem_q, 3),
            "color": col_c,
            "marker": mk_c,
            "ls": ls_c,
            "filled": fil_c,
        })
pd.DataFrame(b2a_rows).to_csv(DATA_DIR / "B2a_spl_exposure_curve.tsv", sep="\t", index=False)

TIER_SPECS = [
    ("<10%",   -1.0,   9.999, "#94A3B8"),
    ("10–25%", 10.0,  25.000, "#6BAED6"),
    ("26–45%", 25.001, 45.0,  "#2B6CB0"),
    (">45%",   45.001, 101.,  "#1D4E89"),
]
b2b_rows = []
for t_lbl, lo_t, hi_t, t_col in TIER_SPECS:
    sub_t = df_468[(df_468["inc_pct"] >= lo_t) & (df_468["inc_pct"] <= hi_t)]
    for _, rw_t in sub_t.iterrows():
        b2b_rows.append({
            "drug_name": str(rw_t["drug"]),
            "organ_axis": str(rw_t["tox"]),
            "group": t_lbl,
            "subgroup": "FDA SPL",
            "value": round(float(rw_t["z_on"]), 4),
            "color": t_col,
        })
pd.DataFrame(b2b_rows).to_csv(DATA_DIR / "B2b_spl_tier_boxes.tsv", sep="\t", index=False)

# ==============================================================================
# Layer 2 — Panel C (4,705 PDX Window) & Panel D (Compact D1 83-Drug + D2 31-Regimen Boxplots)
# ==============================================================================

tw = t_pdx_tw.dropna(subset=["best_avg_resp", "bw_min_pct21"]).copy()
if not (len(tw) >= 1800):
    raise ValueError('len(tw) >= 1800')
c_rows = []
for cat_mode in ("safe", "tox", "other"):
    for _, rw in tw.iterrows():
        x_resp = float(rw["best_avg_resp"])
        y_loss = max(0.0, -float(rw["bw_min_pct21"]))
        is_tox10 = y_loss >= 10.0
        is_safe  = (int(rw["is_effective_and_safe"]) == 1) and (not is_tox10)
        cur_mode = "tox" if is_tox10 else ("safe" if is_safe else "other")
        if cur_mode != cat_mode:
            continue
        if cur_mode == "safe":
            c_lbl, c_hex = "Effective & safe", COL_TEAL
        elif cur_mode == "tox":
            c_lbl, c_hex = "Host loss ≥10%", COL_TERRA
        else:
            c_lbl, c_hex = "Other", COL_OTHER_CLOUD
        c_rows.append({
            "x": round(x_resp, 3),
            "y": round(y_loss, 3),
            "category": c_lbl,
            "color": c_hex,
        })
pd.DataFrame(c_rows).to_csv(DATA_DIR / "C_pdx4705_therapeutic_window.tsv", sep="\t", index=False)
meta["data/C_pdx4705_therapeutic_window.tsv"] = {}

hpa_faers = t_clean[(t_clean["database"] == "FDA_FAERS_83Drugs") & (t_clean["atlas"] == "HPA_Normal_SC_155_INKA133k")].set_index("toxicity_en")
tl_idx = t_tline.set_index("toxicity_en")
mo_idx = t_m_org.set_index("toxicity_en")

z_gut_scp = (t_own83["own_Intestinal_Epithelial"] - t_own83["own_Intestinal_Epithelial"].mean()) / t_own83["own_Intestinal_Epithelial"].std(ddof=1)
z_gut_rna = (t_own83["tgt_mrna_Intestinal_Epithelial"] - t_own83["tgt_mrna_Intestinal_Epithelial"].mean()) / t_own83["tgt_mrna_Intestinal_Epithelial"].std(ddof=1)
is_gut_pos = t_own83["faers_pos_Diarrhea_Colitis"] == 1

d1_rows = []
for grp_nm, z_vec in [("SCP2000", z_gut_scp), ("mRNA", z_gut_rna)]:
    for sg_lbl, mask_b, sg_col in [
        ("FAERS−", ~is_gut_pos, COL_SLATE),
        ("FAERS+",  is_gut_pos, COL_TERRA),
    ]:
        for d_nm, zv in zip(t_own83.loc[mask_b, "drug_name"], z_vec[mask_b].to_numpy(float)):
            d1_rows.append({
                "drug_name": str(d_nm),
                "group": grp_nm,
                "subgroup": sg_lbl,
                "value": round(float(zv), 4),
                "color": sg_col,
            })
pd.DataFrame(d1_rows).to_csv(DATA_DIR / "D1_preclinical_83drugs_boxes.tsv", sep="\t", index=False)

sm31 = t_pdx31[t_pdx31["modality"] == "small_molecule"].copy().reset_index(drop=True)
if not (len(sm31) == 31):
    raise ValueError('len(sm31) == 31')

z_pdx_scp = (sm31["mouse_host_v2_mean"] - sm31["mouse_host_v2_mean"].mean()) / sm31["mouse_host_v2_mean"].std(ddof=1)
z_pdx_rna = (sm31["mouse_host_mRNA_mean"] - sm31["mouse_host_mRNA_mean"].mean()) / sm31["mouse_host_mRNA_mean"].std(ddof=1)
is_tox25 = sm31["median_net_bw_loss_pct"] >= 2.5

d2_rows = []
for grp_nm, z_vec in [("SCP2000", z_pdx_scp), ("mRNA", z_pdx_rna)]:
    for sg_lbl, mask_b, sg_col in [
        ("Safe",  ~is_tox25, COL_SLATE),
        ("Toxic",  is_tox25, COL_TERRA),
    ]:
        for zv in z_vec[mask_b].to_numpy(float):
            d2_rows.append({
                "group": grp_nm,
                "subgroup": sg_lbl,
                "value": round(float(zv), 4),
                "color": sg_col,
            })
pd.DataFrame(d2_rows).to_csv(DATA_DIR / "D2_pdx31_host_boxes.tsv", sep="\t", index=False)

# ==============================================================================
# Layer 2 — Panel E (Visual Center #2):
#   E1:  Dual-scale symmetric Sunitinib vs Axitinib 4-kinase stack (Endoth. [0,12.2] & HSPC [0,2.2])
#   E1b: Paired clinical FDA SPL incidence (%) contrast (HTN vs Myelo. dynamically from t_sun_axi)
#   E2:  Murine in vivo cardiomyocyte survival-kinase collapse strip/bar-dot assay
# ==============================================================================
rw_sun = t_sun_axi[t_sun_axi["drug"].astype(str).str.contains("Sunitinib", case=False)].iloc[0]
rw_ax5 = t_sun_axi[t_sun_axi["drug"].astype(str).str.contains("5-Target", case=False)].iloc[0]
rw_ax3 = t_sun_axi[t_sun_axi["drug"].astype(str).str.contains("VEGFR1-3", case=False)].iloc[0]

endo_vegfr = float(rw_ax3["endothelial_OwnSite_SumActiveZ"])
endo_sh_pk = float(rw_ax5["endothelial_OwnSite_SumActiveZ"]) - endo_vegfr
endo_extra = float(rw_sun["endothelial_OwnSite_SumActiveZ"]) - float(rw_ax5["endothelial_OwnSite_SumActiveZ"])

hspc_vegfr = float(rw_ax3["hspc_OwnSite_SumActiveZ"])
hspc_sh_pk = float(rw_ax5["hspc_OwnSite_SumActiveZ"]) - hspc_vegfr
hspc_extra = float(rw_sun["hspc_OwnSite_SumActiveZ"]) - float(rw_ax5["hspc_OwnSite_SumActiveZ"])
zero_comp  = 0.0

e1_rows = []
for fac_nm, pairs in [
    ("Endoth.", [
        ("Sun", [("VEGFR", endo_vegfr, COL_BLUE), ("PDGFRB/KIT", endo_sh_pk, COL_SAND), ("+PDGFRA/FLT3/RET", endo_extra, COL_TERRA)]),
        ("Axi", [("VEGFR", endo_vegfr, COL_BLUE), ("PDGFRB/KIT", endo_sh_pk, COL_SAND), ("+PDGFRA/FLT3/RET", zero_comp,  COL_TERRA)]),
    ]),
    ("HSPC", [
        ("Sun", [("VEGFR", hspc_vegfr, COL_BLUE), ("PDGFRB/KIT", hspc_sh_pk, COL_SAND), ("+PDGFRA/FLT3/RET", hspc_extra, COL_TERRA)]),
        ("Axi", [("VEGFR", hspc_vegfr, COL_BLUE), ("PDGFRB/KIT", hspc_sh_pk, COL_SAND), ("+PDGFRA/FLT3/RET", zero_comp,  COL_TERRA)]),
    ]),
]:
    for smp_nm, parts in pairs:
        for st_nm, st_v, st_c in parts:
            e1_rows.append({"facet": fac_nm, "sample": smp_nm, "state": st_nm, "value": round(st_v, 4), "color": st_c})
pd.DataFrame(e1_rows).to_csv(DATA_DIR / "E1_sunitinib_vs_axitinib.tsv", sep="\t", index=False)

sun_htn_pct = float(rw_sun["clinical_hypertension_pct"])
axi_htn_pct = float(rw_ax5["clinical_hypertension_pct"])
sun_mye_pct = float(rw_sun["clinical_myelosuppression_pct"])
axi_mye_pct = float(rw_ax5["clinical_myelosuppression_pct"])

e1b_rows = []
for fac_spl, v_sun, v_axi in [
    ("HTN",    sun_htn_pct, axi_htn_pct),
    ("Myelo.", sun_mye_pct, axi_mye_pct),
]:
    for smp_nm, parts in [
        ("Sun", [("Sunitinib", v_sun, COL_TERRA), ("Axitinib", zero_comp, COL_SLATE)]),
        ("Axi", [("Sunitinib", zero_comp, COL_TERRA), ("Axitinib", v_axi, COL_SLATE)]),
    ]:
        for st_nm, st_v, st_c in parts:
            e1b_rows.append({"facet": fac_spl, "sample": smp_nm, "state": st_nm, "value": round(st_v, 2), "color": st_c})
pd.DataFrame(e1b_rows).to_csv(DATA_DIR / "E1b_sun_axi_spl.tsv", sep="\t", index=False)


def _e2_short_key(rw_m: pd.Series) -> str:
    txt = " ".join(str(v) for v in rw_m.values)
    if "Erlotinib" in txt:
        return "Erlot."
    if "Trametinib" in txt:
        return "Tram."
    if "Sunitinib" in txt:
        return "Sunit."
    if "Osimertinib" in txt:
        return "Osim."
    if "Egfr" in txt or "skin" in txt.lower():
        return "EgfrKO"
    return "Soraf."


_mtox_tmp = t_mtox.copy()
_mtox_tmp["_tkey"] = _mtox_tmp.apply(_e2_short_key, axis=1)
E2_ORDER = ["Erlot.", "Tram.", "Sunit.", "EgfrKO", "Soraf.", "Osim."]
e2_strip_rows = []
for tkey in E2_ORDER:
    grp_m = _mtox_tmp[_mtox_tmp["_tkey"] == tkey]
    for _, rw_g in grp_m.iterrows():
        v_s = float(rw_g["delta_v2_survival_kinases"])
        e2_strip_rows.append({"group": tkey, "value": round(v_s, 4)})
        if v_s < 0:
            for _kn, kv_s in re.findall(r"([A-Za-z0-9]+)\(([+-]?[0-9.]+)\)", str(rw_g["top3_suppressed_kinases_in_organ"])):
                e2_strip_rows.append({"group": tkey, "value": round(float(kv_s), 4)})
pd.DataFrame(e2_strip_rows).to_csv(DATA_DIR / "E2_mouse_cardiotox_strip.tsv", sep="\t", index=False)

# ==============================================================================
# Layer 2 — Panel F: Phase III TKI + ICI vs Monotherapy 3-Organ Exposure-Incidence Regression Curves
# ==============================================================================
combo_all6 = t_combo[t_combo["panel"] == "FigS4i_ComboNormalSC"].copy().reset_index(drop=True)
if not (len(combo_all6) == 18):
    raise ValueError('len(combo_all6) == 18')

F_ORG_SPECS = [
    ("Colonic_Epithelial",        "Colon", COL_SAND),
    ("Microvascular_Endothelial", "Endo.", COL_COBALT),
    ("Hepatocyte",                "Liver", COL_TERRA),
]
F_CALLOUTS = {
    ("Lenvatinib + Pembrolizumab (CLEAR)",       "Colonic_Epithelial"):         ("CLEAR",  -0.88, 73.2, "right"),
    ("Axitinib + Pembrolizumab (KEYNOTE-426)",   "Microvascular_Endothelial"):  ("KN-426",  1.90, 37.8, "right"),
    ("Cabozantinib + Nivolumab (CheckMate 9ER)", "Hepatocyte"):                 ("CM-9ER",  1.90, 14.8, "right"),
    ("PosCtrl_Mono: Pembrolizumab Monotherapy (KEYNOTE-024)", "Microvascular_Endothelial"): ("Pem", -0.22, 4.8, "right"),
}

f_curve_rows = []
for org_raw, org_short, org_col in F_ORG_SPECS:
    sub_o = combo_all6[combo_all6["item"].astype(str).str.endswith(f"|{org_raw}")].copy()
    z_o = (sub_o["metric_1"] - sub_o["metric_1"].mean()) / sub_o["metric_1"].std(ddof=1)
    grp_lbl = org_short
    for (_, rw_o), zv in zip(sub_o.iterrows(), z_o):
        reg_raw = str(rw_o["item"]).split("|")[0]
        lbl_f, tx_f, ty_f, ha_f = F_CALLOUTS.get((reg_raw, org_raw), ("", np.nan, np.nan, ""))
        f_curve_rows.append({
            "x": round(float(zv), 4),
            "y": round(float(rw_o["metric_2"]), 2),
            "group": grp_lbl,
            "color": org_col,
            "is_combo": 0 if "PosCtrl_Mono" in reg_raw else 1,
            "label": lbl_f,
            "tx": tx_f,
            "ty": ty_f,
            "ha": ha_f,
        })
pd.DataFrame(f_curve_rows).to_csv(DATA_DIR / "F_tki_ici_phase3_curve.tsv", sep="\t", index=False)
meta["data/F_tki_ici_phase3_curve.tsv"] = {}

# ==============================================================================
# Layer 3 (Row 3) — Panel G (7,891 MS Sites), Panel H (True 32-Drug Feedback), Panel I (Human Biopsy Bridge)
# ==============================================================================
s_ins = t_sites7k[t_sites7k["experiment_id"] == "Liver_Insulin_60m_0mAdjusted"]
s_apa = t_sites7k[t_sites7k["experiment_id"] == "Kidney_APAP_6h_vs_0h"]
if not (len(s_ins) == 3307 and len(s_apa) == 4584):
    raise ValueError('len(s_ins) == 3307 and len(s_apa) == 4584')

pk_ins = t_pk_dz[t_pk_dz["experiment"] == "Mouse_Liver_Insulin_60m_PXD022728"].copy()
pk_apa = t_pk_dz[t_pk_dz["experiment"] == "Mouse_Kidney_APAP_6h_PXD063122"].copy()

G_KIN_CALLOUTS = {
    ("Mouse_Liver_Insulin_60m_PXD022728", "RPS6KB1"): ("RPS6KB1",  1.75,  2.72, "left"),
    ("Mouse_Liver_Insulin_60m_PXD022728", "AKT1"):    ("AKT1",     1.95, -0.62, "left"),
    ("Mouse_Kidney_APAP_6h_PXD063122",    "GSK3B"):   ("GSK3B",   -4.10, -2.92, "left"),
    ("Mouse_Kidney_APAP_6h_PXD063122",    "MAPK14"):  ("MAPK14",  -4.18,  0.48, "left"),
    ("Mouse_Kidney_APAP_6h_PXD063122",    "MAPK8"):   ("MAPK8",   -0.10, -3.18, "left"),
}

g_rows = []
for exp_key, grp_lbl, grp_col, sub_pk in [
    ("Mouse_Liver_Insulin_60m_PXD022728", f"Insulin 60m ({len(s_ins):,})", COL_TERRA,  pk_ins),
    ("Mouse_Kidney_APAP_6h_PXD063122",    f"APAP 6h ({len(s_apa):,})",     COL_COBALT, pk_apa),
]:
    for _, rw in sub_pk.iterrows():
        kn = str(rw["kinase_hgnc"])
        lbl_s, tx_v, ty_v, ha_s = G_KIN_CALLOUTS.get((exp_key, kn), ("", np.nan, np.nan, ""))
        g_rows.append({
            "x": round(float(rw["pred_dZ"]), 4),
            "y": round(float(rw["ms_dZ"]), 4),
            "group": grp_lbl,
            "color": grp_col,
            "label": lbl_s,
            "tx": tx_v,
            "ty": ty_v,
            "ha": ha_s,
        })
pd.DataFrame(g_rows).to_csv(DATA_DIR / "G_mouse_7891sites_scatter.tsv", sep="\t", index=False)
meta["data/G_mouse_7891sites_scatter.tsv"] = {}

# Panel H: 100% genuine uniform v2_activity_zscore across all 32 in vivo drug cohorts (0 norm.ppf estimates)
if not (len(t_fb32) == 32 and len(t_fb5) >= 5 and len(t_btr) > 30):
    raise ValueError('len(t_fb32) == 32 and len(t_fb5) >= 5 and len(t_btr) > 30')
if not (int(t_fb32["in_feedback_quadrant"].sum()) == 11):
    raise ValueError('int(t_fb32["in_feedback_quadrant"].sum()) == 11')
if not (int(t_fb32["is_direct_feedback_15"].sum()) == 15):
    raise ValueError('int(t_fb32["is_direct_feedback_15"].sum()) == 15')

H_CALLOUTS = {
    "Drug_21_GSE346601_LungFibro_MK2206_AKTi":      ("MK-2206",   1.12, -2.32, "right"),
    "Drug_39_GSE346601_LungFibro_SB431542_TGFBR1i": ("SB-431542", 0.52, -1.24, "left"),
    "Drug_17_GSE227358_Kidney_AS703026_MEKi":       ("AS-703026", 0.32, -2.84, "left"),
    "Drug_03_GSE207865_Liver_eRapamycin":           ("Rapamycin", -0.20, -1.76, "right"),
}

h_rows = []
for pass_fb in (True, False):
    for _, rw in t_fb32.iterrows():
        cid = str(rw["contrast_id"])
        x_fc = float(rw["primary_target_mrna_log2fc"])
        y_dz = float(rw["v2_activity_zscore"])
        in_fb_inh = (x_fc >= -0.10) and (y_dz < 0.0)
        if in_fb_inh != pass_fb:
            continue
        lbl_s, tx_v, ty_v, ha_s = H_CALLOUTS.get(cid, ("", np.nan, np.nan, ""))
        h_rows.append({
            "x": round(x_fc, 4),
            "y": round(y_dz, 4),
            "category": "Feedback" if in_fb_inh else "Other drugs",
            "color": COL_TERRA if in_fb_inh else COL_SLATE,
            "label": lbl_s,
            "tx": tx_v,
            "ty": ty_v,
            "ha": ha_s,
        })
h_df = pd.DataFrame(h_rows)
h_df.to_csv(DATA_DIR / "H_feedback_32drugs_quadrant.tsv", sep="\t", index=False)
meta["data/H_feedback_32drugs_quadrant.tsv"] = {}


# Panel I: Mouse-to-human non-tumor clinical biopsy MS translational bridge
def _fisher_r_ci(r_val: float, n_sites: int) -> tuple[float, float]:
    zr = math.atanh(max(-0.999, min(0.999, r_val)))
    se_z = 1.0 / math.sqrt(max(n_sites - 3, 4))
    return math.tanh(zr - 1.95996 * se_z), math.tanh(zr + 1.95996 * se_z)


BIOP_BRIDGE_LABELS = {
    "Mouse_CCl4_Liver_Fibrosis": "Liver fib.",
    "Mouse_DSS_Colitis":         "IBD lesion",
    "Mouse_UUO_Kidney_Fibrosis": "CKD biopsy",
}
i_bridge_rows = []
for _, rw in t_biop.sort_values("pred_phospho_r", ascending=False).iterrows():
    n_st = int(rw["n_orthologous_sites"])
    lbl_b = f"{BIOP_BRIDGE_LABELS[str(rw['mouse_model'])]} ({n_st:,})"
    r_scp = float(rw["pred_phospho_r"])
    r_prt = float(rw["ortholog_parent_protein_r"])
    lo_s, hi_s = _fisher_r_ci(r_scp, n_st)
    lo_p, hi_p = _fisher_r_ci(r_prt, n_st)
    i_bridge_rows.append({
        "item": lbl_b,
        "endpoint": "SCP2000 phospho",
        "hr": round(r_scp, 4),
        "lo": round(lo_s, 4),
        "hi": round(hi_s, 4),
        "p_val": float(rw["p_value"]),
        "color": COL_TERRA,
    })
    i_bridge_rows.append({
        "item": lbl_b,
        "endpoint": "Parent protein",
        "hr": round(r_prt, 4),
        "lo": round(lo_p, 4),
        "hi": round(hi_p, 4),
        "p_val": float(2.0 * stats.norm.sf(abs(math.atanh(max(-0.999, min(0.999, r_prt)))) * math.sqrt(max(n_st - 3, 4)))),
        "color": COL_SLATE,
    })
pd.DataFrame(i_bridge_rows).to_csv(DATA_DIR / "I_human_biopsy_bridge_forest.tsv", sep="\t", index=False)

# ==============================================================================
# Layer 3 (Row 4) — Panel J (17-Kinase x 36-Timepoint Matrix),
#                   Panel K (Visual Center #3: True Per-Mouse Replicate IRI Bifurcation),
#                   Panel L (Compact Dual Paired Box-Trajectory Plots L1 & L2)
# ==============================================================================
PROFIB5     = ["PDGFRB", "PDGFRA", "TGFBR1", "ROCK1", "MAPK14"]
STRESS_FAK  = ["PTK2", "MAPK8", "JAK1"]
REPAIR_SURV = ["AKT1", "MTOR", "MAPK1", "MAPK3"]
ANGIO_RTK   = ["KDR", "FLT1", "FGFR1"]
HK_CTRL     = ["SRPK1", "CSNK1G1"]

tr = t_traj.copy()
is_sham = tr["time_label"].astype(str).isin(["d0", "0min_Sham", "0h_Sham"])
tr_act = tr[~is_sham].copy()
tr_act["col_key"] = tr_act["series_id"].astype(str) + "_" + tr_act["arm"].astype(str) + "_" + tr_act["time_label"].astype(str)


def _stage_block_key(rw_t: pd.Series) -> tuple[int, float]:
    sid = str(rw_t["series_id"])
    arm = str(rw_t["arm"])
    td  = float(rw_t["time_days"])
    if "180420" in sid and "Reversible" in arm:
        return (0, td)
    if "180420" in sid and "Chronic" in arm:
        return (1, td)
    if "98622" in sid:
        return (2, td)
    if "192883" in sid:
        return (3, td)
    return (4 if "Young" in arm else 5, td)


col_meta_tr = tr_act.drop_duplicates("col_key").copy()
col_meta_tr["_sort"] = col_meta_tr.apply(_stage_block_key, axis=1)
col_meta_tr = col_meta_tr.sort_values("_sort").set_index("col_key")
cols_act = list(col_meta_tr.index)
if not (len(cols_act) == 36):
    raise ValueError('len(cols_act) == 36')

all_kin = set(tr_act["kinase_hgnc"].dropna().astype(str).unique())
kin_modules = (
    [(k, "Profibrotic",  COL_TERRA)  for k in PROFIB5     if k in all_kin]
    + [(k, "Inflammatory", COL_SAND)   for k in STRESS_FAK  if k in all_kin]
    + [(k, "Survival",     COL_COBALT) for k in REPAIR_SURV if k in all_kin]
    + [(k, "Vascular",     COL_SAGE)   for k in ANGIO_RTK   if k in all_kin]
    + [(k, "Housekeeping", COL_MUTED)  for k in HK_CTRL     if k in all_kin]
)
kin_order = [k for k, _, _ in kin_modules]


def _organ_model_color(sid: str) -> str:
    return COL_MAUVE if ("lung" in sid.lower() or "218997" in sid.lower()) else COL_COBALT


def _outcome_color(arm_s: str, tl_s: str) -> str:
    s = f"{arm_s}_{tl_s}"
    if any(w in s for w in ("Chronic", "Fibrotic", "CKD", "Aged", "Bilateral", "26min", "28min", "30min")):
        return COL_TERRA
    return COL_SAGE


piv_tr = tr_act.pivot_table(
    index="kinase_hgnc", columns="col_key", values="v2_PredPhospho_Ytotal422_delta", aggfunc="first"
).reindex(index=kin_order, columns=cols_act)

j_rows = []
for kn, mod_nm, mod_c in kin_modules:
    for ck in cols_act:
        sid = str(col_meta_tr.loc[ck, "series_id"])
        arm_s = str(col_meta_tr.loc[ck, "arm"])
        tl_s = str(col_meta_tr.loc[ck, "time_label"])
        v_raw = piv_tr.loc[kn, ck]
        v_signed = float(v_raw) if pd.notna(v_raw) else 0.0
        j_rows.append({
            "row": kn,
            "col": ck,
            "value": round(v_signed, 4),
            "module": mod_nm,
            "module_color": mod_c,
            "track_1": _organ_model_color(sid),
            "track_2": _outcome_color(arm_s, tl_s),
        })
pd.DataFrame(j_rows).to_csv(DATA_DIR / "J_17kinases_36timepoints.tsv", sep="\t", index=False)
meta["data/J_17kinases_36timepoints.tsv"] = {
    "track_labels": ["Organ", "Outcome"],
    "track_legend": [["Kidney", COL_COBALT], ["Lung", COL_MAUVE], ["Fibrotic", COL_TERRA], ["Repair", COL_SAGE]],
}

# Panel K-left & K-right: True across-mouse biological-replicate mean +- SEM + individual mouse replicates

g18_sum = t_iri_rep[t_iri_rep["record_type"] == "group_summary"].copy()
g18_mice = t_iri_rep[t_iri_rep["record_type"] == "per_mouse"].copy()
if not (len(g18_sum) == 8 and len(g18_mice) >= 18):
    raise ValueError('len(g18_sum) == 8 and len(g18_mice) >= 18')
g18_mice.to_csv(DATA_DIR / "K_per_mouse_replicates.tsv", sep="\t", index=False)

k1_rows = []
for grp_nm, arm_k, is_ecm, col_c, ls_c, mk_c, fil_c in [
    ("ECM (CKD)",       "Chronic_Fibrotic_CKD_IRI", True,  COL_TERRA, "-",  "o", 1),
    ("ECM (Repair)",    "Reversible_Adaptive_IRI",  True,  COL_SAGE,  "-",  "s", 1),
    ("Havcr1 (CKD)",    "Chronic_Fibrotic_CKD_IRI", False, COL_TERRA, "--", "o", 0),
    ("Havcr1 (Repair)", "Reversible_Adaptive_IRI",  False, COL_SAGE,  "--", "s", 0),
]:
    for tl_raw, tl_lbl in [("d0", "0"), ("d1", "1"), ("d3", "3"), ("d14", "14")]:
        sub_t = g18_sum[(g18_sum["arm"] == arm_k) & (g18_sum["time_label"] == tl_raw)]
        if is_ecm:
            yv = float(sub_t["ecm_5gene_log2fc"].iloc[0])
            sem_v = float(sub_t["ecm_5gene_sem"].iloc[0]) if tl_raw != "d0" else zero_comp
            k1_rows.append({
                "group": grp_nm, "x": tl_lbl, "mean": round(yv, 4),
                "sd": round(sem_v, 4), "lo": round(yv - sem_v, 4), "hi": round(yv + sem_v, 4),
                "color": col_c, "marker": mk_c, "ls": ls_c, "filled": fil_c,
            })
        else:
            yv = float(sub_t["havcr1_log2fc"].iloc[0])
            k1_rows.append({
                "group": grp_nm, "x": tl_lbl, "mean": round(yv, 4),
                "sd": np.nan, "lo": np.nan, "hi": np.nan,
                "color": col_c, "marker": mk_c, "ls": ls_c, "filled": fil_c,
            })
pd.DataFrame(k1_rows).to_csv(DATA_DIR / "K1_iri_havcr1_ecm.tsv", sep="\t", index=False)

k2_rows = []
for grp_lbl, arm_k, is_profib, col_k, ls_k, mk_k, fil_k in [
    ("CKD",          "Chronic_Fibrotic_CKD_IRI", True,  COL_TERRA, "-",  "o", 1),
    ("Repair",       "Reversible_Adaptive_IRI",  True,  COL_SAGE,  "-",  "s", 1),
    ("Housekeeping", "Chronic_Fibrotic_CKD_IRI", False, COL_SLATE, "--", "^", 0),
]:
    for tl_raw, tl_lbl in [("d0", "0"), ("d1", "1"), ("d3", "3"), ("d14", "14")]:
        sub_k = g18_sum[(g18_sum["arm"] == arm_k) & (g18_sum["time_label"] == tl_raw)]
        if is_profib:
            mu_k = float(sub_k["profibrotic_5kinase_delta"].iloc[0])
            sem_k = float(sub_k["profibrotic_5kinase_sem"].iloc[0]) if tl_raw != "d0" else zero_comp
            k2_rows.append({
                "group": grp_lbl, "x": tl_lbl, "mean": round(mu_k, 4),
                "sd": round(sem_k, 4), "lo": round(mu_k - sem_k, 4), "hi": round(mu_k + sem_k, 4),
                "color": col_k, "marker": mk_k, "ls": ls_k, "filled": fil_k,
            })
        else:
            mu_k = float(sub_k["housekeeping_2kinase_delta"].iloc[0])
            k2_rows.append({
                "group": grp_lbl, "x": tl_lbl, "mean": round(mu_k, 4),
                "sd": np.nan, "lo": np.nan, "hi": np.nan,
                "color": col_k, "marker": mk_k, "ls": ls_k, "filled": fil_k,
            })
pd.DataFrame(k2_rows).to_csv(DATA_DIR / "K2_iri_5kinase_bifurc.tsv", sep="\t", index=False)
meta["data/K2_iri_5kinase_bifurc.tsv"] = {
    "title": "Profibrotic 5-kinase",
}

# Panel L1 & L2: Compact dual Nature Medicine-style paired boxplots + 16 connecting cohort trajectories
if len(t_fib341) != 8:
    raise ValueError(f"Expected 8 fibrosis cohorts, got {len(t_fib341)}")
if not (int(t_fib341["n_total"].sum()) == 341):
    raise ValueError('int(t_fib341["n_total"].sum()) == 341')

rev_arms = t_rev12[t_rev12["model_match_stratum"] == "Disjoint_Vehicle_Drug_Reversal"]
rev_scp = rev_arms[rev_arms["method"] == "v2_Pred_Phospho_KSEA"]
rev_rna = rev_arms[rev_arms["method"] == "Kinase_mRNA_FoldChange"].set_index("mouse_model_or_drug")

l1_rows = []
for _idx_r, m_rw in rev_scp.iterrows():
    d_key = str(m_rw["mouse_model_or_drug"])
    v_scp = float(m_rw["human_driver_auroc"])
    v_rna = float(rev_rna.loc[d_key, "human_driver_auroc"])
    l1_rows.append({"group": "mRNA", "subgroup": "Drug rev.", "value": round(v_rna, 4), "color": COL_SLATE, "pair_id": d_key})
    l1_rows.append({"group": "SCP",  "subgroup": "Drug rev.", "value": round(v_scp, 4), "color": COL_TEAL,  "pair_id": d_key})
if len(l1_rows) != 24:
    raise ValueError(f"Expected 24 rows (12 paired arms), got {len(l1_rows)}")
pd.DataFrame(l1_rows).to_csv(DATA_DIR / "L1_drug_reversal_boxes.tsv", sep="\t", index=False)

l2_rows = []
for idx_f, rw_f in t_fib341.iterrows():
    cid_f = f"{rw_f['organ']}_{idx_f}"
    v_scp_f = float(rw_f["scp2000_auroc"])
    v_rna_f = float(rw_f["mrna_auroc"])
    l2_rows.append({"group": "mRNA", "subgroup": "Fibrosis", "value": round(v_rna_f, 4), "color": COL_SLATE, "pair_id": cid_f})
    l2_rows.append({"group": "SCP",  "subgroup": "Fibrosis", "value": round(v_scp_f, 4), "color": COL_TERRA, "pair_id": cid_f})
pd.DataFrame(l2_rows).to_csv(DATA_DIR / "L2_fibrosis341_boxes.tsv", sep="\t", index=False)

_active_tsvs = [
    "B1_83drugs_7axes.tsv",
    "B2a_spl_exposure_curve.tsv",
    "B2b_spl_tier_boxes.tsv",
    "C_pdx4705_therapeutic_window.tsv",
    "D1_preclinical_83drugs_boxes.tsv",
    "D2_pdx31_host_boxes.tsv",
    "E1_sunitinib_vs_axitinib.tsv",
    "E1b_sun_axi_spl.tsv",
    "E2_mouse_cardiotox_strip.tsv",
    "F_tki_ici_phase3_curve.tsv",
    "G_mouse_7891sites_scatter.tsv",
    "H_feedback_32drugs_quadrant.tsv",
    "I_human_biopsy_bridge_forest.tsv",
    "J_17kinases_36timepoints.tsv",
    "K1_iri_havcr1_ecm.tsv",
    "K2_iri_5kinase_bifurc.tsv",
    "L1_drug_reversal_boxes.tsv",
    "L2_fibrosis341_boxes.tsv",
]

for _fn in _active_tsvs:
    p_fn = DATA_DIR / _fn
    if not p_fn.is_file():
        raise FileNotFoundError(f"Missing required Fig5 panel TSV: {_fn}")
    hdr_cols = p_fn.open(encoding="utf-8").readline().strip().split("\t")
    if not ("row_bar" not in hdr_cols and "row_bar_color" not in hdr_cols):
        raise ValueError(f"Banned row_bar found in {_fn}")

(DATA_DIR / "PANEL_META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print(f"Fig5 3-visual-center prep.py complete: {len(_active_tsvs)} panel TSVs + PANEL_META.json written.")
