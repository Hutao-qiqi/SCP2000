#!/usr/bin/env python3
"""Prepare Supplementary Figure 2 data tables for proteome-wide phosphosite prediction and generalization benchmarks.

Builds method comparison tables across CPTAC and DREAM cohorts, normal-tissue and healthy-donor stability metrics, sequence homology and human-mouse flanking conservation ladders, exogenous viral substrate tests, Collaborative Cross correlations, cohort-level masking curves, and sentinel recovery panels. These outputs quantify out-of-distribution accuracy and robustness.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
DATA_DIR = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS2")
sys.path.insert(0, str(HERE.parent / "_lib"))
import bar_master as bm  # noqa: E402
import fs_tokens as fs  # noqa: E402

fs.apply(out_dir=str(OUT_DIR))

# Cohesive publication palette (all luminance >= 50, zero black)
R = ['#D8D8D8', '#BCDBCE', '#9AC9C9', '#77B8C4', '#4C9499', '#3E91A4', '#D7C790', '#E4B16A', '#E3A15E', '#E29A57']
OWNC = '#E48959'
MS_C = '#2F6F7E'
MRNA_C = "#D8D8D8"
TEAL_C = "#3E91A4"
MINT_C = "#BCDBCE"
SAND_C = "#D7C790"
APRI_C = "#E4B16A"
COL_SCP = "#D6453E"
COL_COBALT = "#2B6CB0"
COL_AMBER = "#E08A2E"
COL_TEAL = "#1F9D8B"
COL_SLATE = "#64748B"
COL_MUTED = "#94A3B8"

_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _fmt_p(pv: float) -> str:
    if not np.isfinite(pv) or pv <= 0.0:
        return "< 10⁻³⁰⁰"
    if pv < 1e-3:
        exp = int(math.floor(math.log10(pv)))
        mant = pv / (10.0 ** exp)
        if mant >= 9.95:
            mant = 1.0
            exp += 1
        return f"P = {mant:.1f}×10{str(exp).translate(_SUP)}"
    return f"P = {pv:.3f}"


def put(name: str, recs: list[dict]) -> None:
    pd.DataFrame(recs).to_csv(DATA_DIR / name, sep="\t", index=False)
    print("wrote", name, len(recs))


# ==============================================================================
# Panel A (Locked): 10-method CPTAC & DREAM benchmark (3-seed mean +/- SD)
# ==============================================================================
METHODS = [
    ("mRNA", "Parent_Gene_mRNA", R[0], None),
    ("T2Pdecoder", "T2Pdecoder", R[1], None),
    ("kNN-20", "Train_kNN_k20", R[2], None),
    ("scLinear", "scLinear", R[3], None),
    ("Guan-DREAM", "Guan_DREAM", R[4], None),
    ("DeepGxP", "DeepGxP", R[5], None),
    ("scTranslator", "scTranslator", R[6], None),
    ("scButterfly", "scButterfly_B", R[7], None),
    ("scPair", "scPair", R[8], None),
    ("sciPENN", "sciPENN", R[9], None),
    ("MS protein", "MS_Protein_Measured", MS_C, None),
    ("SCP2000, parent masked", "SCP_MASK", OWNC, "////"),
    ("SCP2000", "SCP2000_v2", OWNC, None),
]
LAB = {m[1]: m[0] for m in METHODS}
OWN = "SCP2000_v2"
RNA_ONLY_MIDS = {
    "Parent_Gene_mRNA", "T2Pdecoder", "Train_kNN_k20", "scLinear", "Guan_DREAM",
    "DeepGxP", "scTranslator", "scButterfly_B", "scPair", "sciPENN", "SCP2000_v2",
}

main = fs.table("FigS8a_CPTAC_DREAM_Main")
s0s1 = fs.table("FigS8a_VAL793_S0_S1")
knn = fs.table("FigS10d_kNN_Baseline_598")
dr1 = fs.table("FigS8a_DREAM_Table1_BRCA_OV")
unit = fs.table("FigS8a_DREAM_Violin_PerUnit")
s3_val = fs.table("FigS2a_VAL793_12Methods_3Seed_MeanSD").set_index("model")

S3_MAP = {
    "Parent_Gene_mRNA": "Parent_mRNA",
    "MS_Protein_Measured": "MS_Protein",
    "SCP2000_v2": "SCP2000_v2",
    "scPair": "scPair", "sciPENN": "sciPENN", "DeepGxP": "DeepGxP",
    "scButterfly_B": "scButterfly_B", "scTranslator": "scTranslator",
    "scLinear": "scLinear", "Guan_DREAM": "Guan_DREAM", "T2Pdecoder": "T2Pdecoder",
}
S3_COL = {
    ("CPTAC_VAL_793_Samples (n=793)", "All_Sites_100pct"): "Site_r_All_Evaluable",
    ("CPTAC_VAL_793_Samples (n=793)", "Top_20pct_Variable_Sites"): "Site_r_Top20",
    ("CPTAC_VAL_793_Samples_S0_Seen_Sites (n=793)", "All_Sites_100pct"): "Site_r_SeenS0",
    ("CPTAC_VAL_793_Samples_S1_ColdStart_Sites (n=793)", "All_Sites_100pct"): "Site_r_UnseenS1",
}


def rows_from(tbl, ds, stratum, knn_scope=None, include_na_unseen=False):
    t = tbl[(tbl.dataset == ds) & (tbl.site_stratum == stratum) & (tbl.evaluation_axis == "Per_Site")].set_index("method_id")
    s3_pref = S3_COL.get((ds, stratum))
    out = {}
    for _, mid, *_r in METHODS:
        if mid == "Train_kNN_k20":
            if knn_scope is None:
                continue
            r = knn[(knn.method == "Train_kNN_k20") & (knn.site_scope == knn_scope)].iloc[0]
            v_k = float(r.site_r_median) if pd.notna(r.site_r_median) else np.nan
            if np.isfinite(v_k) or include_na_unseen:
                out[mid] = (v_k, np.nan, np.nan)
        elif mid in RNA_ONLY_MIDS and mid in t.index:
            raw_pm = t.loc[mid, "pearson_median"]
            if pd.isna(raw_pm):
                if include_na_unseen:
                    out[mid] = (np.nan, np.nan, np.nan)
                continue
            s3_k = S3_MAP.get(mid)
            if s3_pref and s3_k in s3_val.index and pd.notna(s3_val.loc[s3_k, f"{s3_pref}_mean"]):
                mu = float(s3_val.loc[s3_k, f"{s3_pref}_mean"])
                sd = float(s3_val.loc[s3_k, f"{s3_pref}_sd"]) if int(s3_val.loc[s3_k, "n_seeds"]) >= 2 else np.nan
                lo = mu - sd if np.isfinite(sd) else np.nan
                hi = mu + sd if np.isfinite(sd) else np.nan
                out[mid] = (mu, lo, hi)
            else:
                out[mid] = (float(raw_pm), np.nan, np.nan)
    n = int(t.loc[OWN, "n_stratum_sites"])
    return out, n


def paired_p(ds, stratum, best):
    u = unit[(unit.dataset == ds) & (unit.site_stratum == stratum) & (unit.evaluation_axis == "Per_Site")]
    a = u[u.method_id == OWN].set_index("unit_id").pearson_r
    b = u[u.method_id == best].set_index("unit_id").pearson_r
    j = a.index.intersection(b.index)
    if len(j) < 20:
        return np.nan
    return wilcoxon(a[j], b[j]).pvalue


DS793 = "CPTAC_VAL_793_Samples (n=793)"
DS46 = next(str(d) for d in main["dataset"].unique() if "TranscriptomicStates" in str(d))
facets = []
for title, tbl, ds, st, ks, inc_na in [
    ("Standard: Seen sites", s0s1, "CPTAC_VAL_793_Samples_S0_Seen_Sites (n=793)", "All_Sites_100pct", "FIT_Seen_Sites", False),
    ("Top-20% variable sites", main, DS793, "Top_20pct_Variable_Sites", None, False),
    ("46 cancer states", main, DS46, "All_Sites_100pct", None, False),
    ("Transfer: Unseen sites", s0s1, "CPTAC_VAL_793_Samples_S1_ColdStart_Sites (n=793)", "All_Sites_100pct", "FIT_Unseen_ZeroShot_Sites", True),
    ("All evaluable sites", main, DS793, "All_Sites_100pct", "All_Evaluable_Sites (n>=10)", False),
]:
    vals, n = rows_from(tbl, ds, st, ks, include_na_unseen=inc_na)
    have = set(unit[(unit.dataset == ds) & (unit.site_stratum == st)].method_id)
    cand = [k for k in vals if k != OWN and k in have and np.isfinite(vals[k][0])]
    p = paired_p(ds, st, max(cand, key=lambda k: vals[k][0])) if cand else np.nan
    s_ = bm.stars(p)
    facets.append(dict(title=f"{title}\n(n = {n:,})", vals=vals, p=p, bracket=dict(m1=None, m2=OWN, label=s_) if s_ else None))

for title, key in [("DREAM BRCA", "PDC000121, DREAM_SC3_Cohort"), ("DREAM OV", "PDC000119, DREAM_SC3_Cohort")]:
    r = dr1[dr1.cohort_scope.str.contains(key, regex=False) & (dr1.centering_protocol == "M1_Uncentered")].iloc[0]
    vals = {
        "Parent_Gene_mRNA": (r.Parent_Gene_mRNA_median_r, np.nan, np.nan),
        "Guan_DREAM": (r.Guan_DREAM_RNAonly_median_r, np.nan, np.nan),
        "MS_Protein_Measured": (r.Measured_MS_Parent_Protein_median_r, np.nan, np.nan),
        "SCP_MASK": (r.SCP2000_100pct_ParentMasked_r, np.nan, np.nan),
        OWN: (r.SCP2000_RNAonly_median_r, np.nan, np.nan),
    }
    pv = float(r.p_SCP2000_vs_GuanDREAM) or 1e-300
    facets.append(dict(title=f"{title}\n(n = {int(r.n_heldout_tumors)} tumours)", vals=vals, p=pv,
                       bracket=dict(m1="Guan_DREAM", m2=OWN, label=bm.stars(pv))))

rows_a = []
for ri, part in enumerate((facets[:3], facets[3:])):
    for f in part:
        br = f.get("bracket")
        for _, mid, col, hat in METHODS:
            if mid not in f["vals"]:
                continue
            v, q1, q3 = f["vals"][mid]
            rows_a.append(dict(
                facet=f["title"], facet_row=ri, method=mid, label=LAB[mid], value=v, q25=q1, q75=q3,
                color=col, hatch=hat,
                bracket_vs=("all" if br and br["m1"] is None else br["m1"]) if (br and mid == OWN) else None,
                star=br["label"] if (br and mid == OWN) else None,
            ))

k133 = fs.table("FigS10_Full133k_Corr_1SD")
k133 = k133[k133.scope == "Full133k_All_Evaluable_n10_PearsonR"].set_index("method_id")
cat = [
    dict(facet="Full catalogue\n(133,113 sites)", facet_row=1, method=mid, label=lab, value=float(k133.loc[mid, "median_value"]))
    for mid, lab in [
        ("Parent_Gene_mRNA", "mRNA"),
        ("RNA_Predicted_Parent_Protein", "Pred. protein"),
        ("MS_Protein_Measured", "MS protein"),
        ("SCP2000_v2", "SCP2000"),
    ]
]
for c in cat:
    c["color"] = {
        "Parent_Gene_mRNA": MRNA_C,
        "RNA_Predicted_Parent_Protein": "#C49A74",
        "MS_Protein_Measured": MS_C,
        "SCP2000_v2": OWNC,
    }[c["method"]]
a_df = pd.concat([pd.DataFrame(rows_a), pd.DataFrame(cat)], ignore_index=True)
a_df.to_csv(DATA_DIR / "A_bench.tsv", sep="\t", index=False)
print("wrote A_bench.tsv", len(a_df))

ac_order = [
    ("SCP2000_v2",     "SCP2000"),
    ("MS_Protein",     "MS protein"),
    ("F0_PredProtein", "Pred. protein"),
    ("Parent_mRNA",    "mRNA"),
    ("scPair",         "scPair"),
    ("sciPENN",        "sciPENN"),
    ("scButterfly_B",  "scButterfly"),
    ("DeepGxP",        "DeepGxP"),
    ("scTranslator",   "scTranslator"),
    ("Train_kNN_k20",  "kNN-20"),
    ("Guan_DREAM",     "DREAM"),
    ("scLinear",       "scLinear"),
    ("T2Pdecoder",     "T2Pdecoder"),
]
ac_rows = []
for s3_k, disp_lbl in ac_order:
    rw = s3_val.loc[s3_k]
    ac_rows.append({
        "model": s3_k,
        "label": disp_lbl,
        "auroc_seen": rw["WC_1SD_AUROC_SeenS0_ens"],
        "auroc_var": rw["WC_1SD_AUROC_Top20_ens"],
        "auroc_dec": rw["WC_1SD_AUROC_Decoupled_ens"],
        "auroc_all": rw["WC_1SD_AUROC_All_ens"],
        "auroc_unseen": rw["WC_1SD_AUROC_UnseenS1_ens"],
        "cov_seen_pct": rw["SeenS0_coverage_pct"],
        "cov_unseen_pct": rw["UnseenS1_coverage_pct"],
    })
pd.DataFrame(ac_rows).to_csv(DATA_DIR / "A_auroc_cov.tsv", sep="\t", index=False)
print("wrote A_auroc_cov.tsv", len(ac_rows))


# ==============================================================================
# Row 2:
#   B1: 204 held-out 3-organ normal adjacent tissues (NAT)
#   B2: 127 normal cell types cross-donor stability across 185 + 107 healthy donors (rho=0.719 vs 0.517, P=1.4e-22)
#   C1: Human unseen-site & unseen-protein BLAST sequence homology
#   C2: Human-mouse 2,566 orthologous sites +-5 aa flanking conservation ladder (Liver & Kidney)
#   D1: Exogenous viral substrates across 5 viral families (280 sites)
#   D2a: Mouse in vivo tri-omics 246 kinases measured MS scatter (Liver insulin + Kidney APAP)
#   D2b: 58/58 Collaborative Cross inbred mouse strains all-positive correlation waterfall (rho=0.983)
# ==============================================================================
meta: dict[str, dict] = {}

# ---- B1: 204 held-out 3-organ NATs ----
nat = fs.table("FigS10b_3Organs_NAT_Audit")
b1_recs = []
for i, ttl in enumerate(["All", "Disj.", "Test"]):
    r = nat.iloc[i]
    for mid, lab, col, key in [
        ("mrna_all", "mRNA", MRNA_C, "per_site_all_median_r_mrna"),
        ("scp_donor", "Pat.", TEAL_C, "per_donor_all_median_r_scp2000"),
        ("scp2000", "Site", OWNC, "per_site_all_median_r_scp2000"),
    ]:
        if pd.notna(r[key]):
            b1_recs.append(dict(facet=ttl, method=mid, label=lab, color=col, value=float(r[key])))
put("B1_nat.tsv", b1_recs)

# ---- B2: Healthy-donor 127 normal cell types cross-donor stability (185 + 107 donors) ----
t_donor_sum = fs.table("FigS15ij_InterDonor_185_107")
t_donor_ct = fs.table("FigS5d_Donor_PerCellType")
_rho_185_scp = float(t_donor_sum.loc[t_donor_sum["n_total_healthy_donors_in_atlas"] == 185, "SameCellType_CrossDonor_PredPhospho_Median_rho"].iloc[0])
_rho_185_rna = float(t_donor_sum.loc[t_donor_sum["n_total_healthy_donors_in_atlas"] == 185, "SameCellType_CrossDonor_Sparse_mRNA_Median_rho"].iloc[0])
_, pv_127 = wilcoxon(
    t_donor_ct["median_inter_donor_PredPhospho_Spearman_rho"].to_numpy(float),
    t_donor_ct["median_inter_donor_Sparse_mRNA_Spearman_rho"].to_numpy(float),
)
b2_recs = []
for atl_key, grp_lbl in [("MultiOrgan_Normal_185Donors", "185d"), ("HLCA_Core_107Donors", "107d")]:
    sub_ct = t_donor_ct[t_donor_ct["atlas"] == atl_key]
    for _, rw in sub_ct.iterrows():
        b2_recs.append(dict(group=grp_lbl, subgroup="mRNA", value=float(rw["median_inter_donor_Sparse_mRNA_Spearman_rho"]), color=COL_AMBER))
        b2_recs.append(dict(group=grp_lbl, subgroup="SCP", value=float(rw["median_inter_donor_PredPhospho_Spearman_rho"]), color=COL_SCP))
put("B2_donor_127ct.tsv", b2_recs)
meta["data/B2_donor_127ct.tsv"] = {
    "p_badge": _fmt_p(float(pv_127)),
}

# ---- C1: Human unseen-site BLAST homology bins ----
hom = fs.table("FigS10c_Unseen_Homology").set_index("stratum")
c1_recs = []
for key, ttl in [
    ("Unseen_Sites & Homology > 50%", ">50%"),
    ("Unseen_Sites & Homology 30-50%", "30–50"),
    ("Unseen_Sites & Homology < 30%", "<30%"),
    ("Unseen_Parent Homology > 50%", "P>50%"),
    ("Unseen_Parent Homology < 30% (Strict Cold-Start)", "P<30%"),
]:
    r = hom.loc[key]
    c1_recs.append(dict(
        item=ttl,
        value=float(r.v2_Ytotal_pearson_median),
        base_value=float(r.parent_mrna_pearson_median),
        color=COL_SCP,
        base_color=COL_AMBER,
    ))
put("C1_homology.tsv", c1_recs)

# ---- C2: Human-mouse 2,566 orthologous sites +-5 aa flanking conservation ladder ----
t_conserv = fs.table("FigS2c_Flanking_Conserv_CC58")
csub_liv = t_conserv[t_conserv["cohort"].astype(str).str.contains("Mouse_Liver_Insulin_60m", regex=False)].set_index("stratum")
csub_kid = t_conserv[t_conserv["cohort"].astype(str).str.contains("Mouse_Kidney_APAP_6h", regex=False)].set_index("stratum")
c2_recs = []
for grp_lbl, csub, col_k, c_hex, mk, ls, fl in [
    ("Liver", csub_liv, "pred_stoich_r", COL_SCP, "o", "-", 1),
    ("Kidney", csub_kid, "pred_stoich_r", COL_COBALT, "s", "-", 1),
    ("Prot.", csub_liv, "measured_parent_prot_r", COL_SLATE, "^", "--", 0),
    ("mRNA", csub_liv, "parent_mrna_r", COL_AMBER, "v", "--", 0),
]:
    for st_key, x_lbl in [
        ("Flanking_+-5aa_Exact_Identical", "Id."),
        ("Flanking_+-5aa_Conservative_Sub", "Con."),
        ("Flanking_+-5aa_NonConservative_Sub", "Div."),
    ]:
        c2_recs.append(dict(
            group=grp_lbl,
            x=x_lbl,
            mean=float(csub.loc[st_key, col_k]),
            color=c_hex,
            marker=mk,
            ls=ls,
            filled=fl,
        ))
put("C2_flanking_ladder.tsv", c2_recs)

# ---- D1: Exogenous viral substrates across 5 viral families (280 sites) ----
exs = fs.table("FigS8_Exogenous7_5Fam_Summary").set_index("method_id")
exf = fs.table("FigS8_Exogenous7_5Fam_ByFamily")
exf = exf[exf.level == "Virus_Family_HostKinase"].set_index("group_name")
S_v = exs.loc["SCP2000_091c6ea2_StericGate040_Zprot_FixedHost"]
P_v = exs.loc["SCP2000_091c6ea2_PureCatalytic_Zprot"]
R_v = exs.loc["Bare_PDB_AF3_Hybrid_RSA"]
rows_v = [
    ("All", float(S_v.auroc_all), float(R_v.auroc_all)),
    ("IsoRSA", float(P_v.auroc_iso_rsa_ge_040), float(R_v.auroc_iso_rsa_ge_040)),
]
for fam, short in [
    ("Herpesviridae (dsDNA)", "EBV"),
    ("Adenoviridae (dsDNA)", "HAdV5"),
    ("Coronaviridae (+ssRNA)", "SARS2"),
    ("Papillomaviridae (dsDNA)", "HPV16"),
    ("Filoviridae (-ssRNA non-segmented)", "EBOV"),
]:
    r = exf.loc[fam]
    rows_v.append((short, float(r.auroc_steric_gate040), float(r.auroc_bare_RSA)))
d1_recs = [
    dict(item=it, value=v_scp, base_value=v_rsa, color=COL_SCP, base_color=COL_SLATE)
    for it, v_scp, v_rsa in rows_v
]
put("D1_viral.tsv", d1_recs)

# ---- D2a: Mouse in vivo tri-omics 246 kinases measured MS scatter ----
t_ms_dz = fs.table("FigS2d_Mouse_PerKinase_dZ")
t_ms_tri = fs.table("Fig1e_Mouse_TriOmics_MS")
liv_ms = t_ms_tri[(t_ms_tri["experiment_id"] == "Liver_Insulin_60m_0mAdjusted") & (t_ms_tri["evaluation_level"] == "Kinase_Level_422") & (t_ms_tri["method"] == "v2_Pred_Phospho_KSEA")].iloc[0]
kid_ms = t_ms_tri[(t_ms_tri["experiment_id"] == "Kidney_APAP_6h_vs_0h") & (t_ms_tri["evaluation_level"] == "Kinase_Level_422") & (t_ms_tri["method"] == "v2_Pred_Phospho_KSEA")].iloc[0]
liv_up_au = float(liv_ms["total_up_regulated_auroc"])
kid_dn_au = float(kid_ms["net_down_regulated_auroc"])

d2a_recs = []
for _, rw in t_ms_dz.iterrows():
    org = "Liver" if "Liver" in str(rw["organ"]) else "Kidney"
    d2a_recs.append(dict(
        x=float(rw["pred_dZ"]),
        y=float(rw["ms_dZ"]),
        group=org,
        color=COL_SCP if org == "Liver" else COL_COBALT,
    ))
put("D2a_mouse_246kin_ms.tsv", d2a_recs)
_, pv_246 = spearmanr(t_ms_dz["pred_dZ"].to_numpy(float), t_ms_dz["ms_dZ"].to_numpy(float))
meta["data/D2a_mouse_246kin_ms.tsv"] = {
    "r_text": f"{liv_up_au:.2f} / {kid_dn_au:.2f}",
}

# ---- D2b: 58/58 Collaborative Cross inbred mouse strains waterfall (rho = 0.983) ----
t_cc58 = fs.table("FigS2d_CC_58_PerStrain")
cc_row = t_conserv[t_conserv["cohort"].astype(str).str.contains("Collaborative_Cross", regex=False)].iloc[0]
rep_rho_cc = float(cc_row["pred_stoich_r"])
cc_sorted = t_cc58.sort_values("per_strain_pred_vs_ms_phospho_r", ascending=False).reset_index(drop=True)
n_pos_cc = int((cc_sorted["per_strain_pred_vs_ms_phospho_r"].to_numpy(float) > 0.0).sum())
n_tot_cc = int(len(cc_sorted))
d2b_recs = [
    dict(item=str(rw["strain_id"]), value=float(rw["per_strain_pred_vs_ms_phospho_r"]), group="SCP2000", color=COL_SCP)
    for _, rw in cc_sorted.iterrows()
]
put("D2b_cc58_strains.tsv", d2b_recs)
med_null_cc = float(t_cc58["negctrl_permuted_strain_r"].median())
meta["data/D2b_cc58_strains.tsv"] = {
    "subtitle": f"ρ = {rep_rho_cc:.3f}",
    "r_text": f"{n_pos_cc}/{n_tot_cc} > 0",
    "ref_lines": [{"y": med_null_cc, "label": "", "color": COL_SLATE}],
}


# ==============================================================================
# Rows E-I (100% Locked Untouched)
# ==============================================================================
COH = {
    "FU_GBC": "GBC", "FU_ICCA_OEP001105": "ICCA", "adult_aml_china_2025": "AML-CN", "adult_aml_tcga44": "AML-44",
    "cervical_pumc_2024": "CESC", "chinese_crc_2026": "CRC-CN", "escc_57": "ESCC", "gastric_eogc_80": "EOGC",
    "highrisk_prostate_china_2024": "PRAD", "korean_neversmoker_luad_2024": "LUAD-KR", "multiple_myeloma_2024": "MM",
    "tnbc_neoadjuvant_2026": "TNBC", "xuanwei_luad_2024": "LUAD-XW",
    "APOLLO_LUAD": "APOLLO-LU", "CHCC_HBV_Gao2019": "CHCC-HBV", "TU_SCLC": "TU-SCLC",
    "APOLLO_BRCA_2025": "APOLLO-BR", "Pediatric_Brain_Pilot": "Ped.Brain",
}
c36 = fs.table("FigS2d_PerCohort_36Studies_Unified").set_index("cohort_id")
pdc = sorted(c36[c36.cohort_group == "CPTAC_PDC_18"].index.tolist(), key=lambda c: -float(c36.loc[c, "SCP2000_3seed_mean"]))
ext = sorted(c36[c36.cohort_group == "External_DonorDisjoint_13"].index.tolist(), key=lambda c: -float(c36.loc[c, "SCP2000_3seed_mean"]))
ws5 = sorted(c36[c36.cohort_group == "WholeStudy_ZeroOverlap_5"].index.tolist(), key=lambda c: -float(c36.loc[c, "SCP2000_r_all_genes"]))
nm = lambda c: ("PDC" + str(int(str(c)[3:]))) if str(c).startswith("PDC") else COH.get(str(c).strip(), str(c))

recs_coh = []
for ids, grp, col in [(pdc, "CPTAC PDC", TEAL_C), (ext, "External donor-disjoint", "#77B8C4")]:
    for c in ids:
        r = c36.loc[c]
        mu = float(r["SCP2000_3seed_mean"])
        sd = float(r["SCP2000_3seed_sd"]) if pd.notna(r.get("SCP2000_3seed_sd")) else np.nan
        lo, hi = (mu - sd, mu + sd) if np.isfinite(sd) else (np.nan, np.nan)
        recs_coh.append(dict(facet=f"{grp} ({len(ids)}), all genes", facet_row=0, method=f"{c}", label=nm(c), color=col, value=mu, q25=lo, q75=hi))
for ids, grp, col in [(pdc, "CPTAC PDC", TEAL_C), (ext, "External donor-disjoint", "#77B8C4")]:
    for c in ids:
        r = c36.loc[c]
        mu = float(r["SCP2000_90pct_3seed_mean"]) if ("SCP2000_90pct_3seed_mean" in r.index and pd.notna(r["SCP2000_90pct_3seed_mean"])) else float(r["SCP2000_r_90pct_masked"])
        sd = float(r["SCP2000_90pct_3seed_sd"]) if ("SCP2000_90pct_3seed_sd" in r.index and pd.notna(r["SCP2000_90pct_3seed_sd"])) else np.nan
        lo, hi = (mu - sd, mu + sd) if np.isfinite(sd) else (np.nan, np.nan)
        recs_coh.append(dict(facet=f"{grp} ({len(ids)}), 90% masked", facet_row=1, method=f"{c}", label=nm(c), color=col, value=mu, q25=lo, q75=hi))
put("D_cohorts.tsv", recs_coh)

ws_recs = []
for c in ws5:
    r = c36.loc[c]
    mu = float(r["SCP2000_3seed_mean"]) if ("SCP2000_3seed_mean" in r.index and pd.notna(r["SCP2000_3seed_mean"])) else float(r["SCP2000_r_all_genes"])
    sd = float(r["SCP2000_3seed_sd"]) if ("SCP2000_3seed_sd" in r.index and pd.notna(r["SCP2000_3seed_sd"])) else np.nan
    lo, hi = (mu - sd, mu + sd) if np.isfinite(sd) else (np.nan, np.nan)
    ws_recs.append(dict(facet="Whole-study (5)", facet_row=0, method=f"{c}", label=nm(c), color=APRI_C, hatch="", value=mu, q25=lo, q75=hi))

ext533 = fs.table("FigS2e_PostFreeze_Ext533_Zeroshot")
ext_prim = ext533[~ext533["is_organoid"].astype(str).str.lower().isin(["true", "1"])].sort_values("SCP2000_3seed_mean", ascending=False)
for _, r in ext_prim.iterrows():
    mu = float(r["SCP2000_3seed_mean"])
    sd = float(r["SCP2000_3seed_sd"]) if pd.notna(r.get("SCP2000_3seed_sd")) else np.nan
    lo, hi = (mu - sd, mu + sd) if np.isfinite(sd) else (np.nan, np.nan)
    ws_recs.append(dict(facet="Post-freeze (4, n=468)", facet_row=0, method=str(r["cohort_id"]), label=str(r["short_label"]), color=OWNC, hatch="", value=mu, q25=lo, q75=hi))

ext_pdo = ext533[ext533["is_organoid"].astype(str).str.lower().isin(["true", "1"])]
for _, r in ext_pdo.iterrows():
    mu = float(r["SCP2000_3seed_mean"])
    sd = float(r["SCP2000_3seed_sd"]) if pd.notna(r.get("SCP2000_3seed_sd")) else np.nan
    lo, hi = (mu - sd, mu + sd) if np.isfinite(sd) else (np.nan, np.nan)
    ws_recs.append(dict(facet="PDO (65)", facet_row=0, method=str(r["cohort_id"]), label=str(r["short_label"]), color="#B0BEC5", hatch="///", value=mu, q25=lo, q75=hi))
put("D_wholestudy.tsv", ws_recs)

ppca = fs.table("FigS22a_ExpA_RandomGene_PPCA")
zero = fs.table("FigS22a_ExpA_NaiveZeroFill")
rates = [0, 20, 50, 70, 80, 90, 95]
recs_m = []
for lab, src_t, meth, col, mk, ls in [
    ("SCP2000 (PPCA)", ppca, "SCP2000_v2", OWNC, "o", "-"),
    ("Zero fill", zero, "SCP2000_v2", "#F088A8", "s", "--"),
    ("Predicted protein", ppca, "F0_Protein_Teacher", "#3E91A4", "^", "-"),
    ("kNN-20", ppca, "Masked_FIT_kNN20", "#8C9CE3", "D", "-"),
    ("Parent mRNA", ppca, "PPCA_Completed_Parent_mRNA", "#9E9E9E", "v", "-"),
]:
    sub = src_t[(src_t.method == meth) & src_t.mask_rate_pct.isin(rates)].set_index("mask_rate_pct")
    for r in rates:
        recs_m.append(dict(group=lab, x=r, mean=float(sub.loc[r, "global_793_official_cal_site_r"]), color=col, marker=mk, ls=ls))
put("E_masking.tsv", recs_m)

pw = fs.table("FigS22c_ExpC_7Pathways").sort_values("pathway_100pct_masked_v2_within_study_site_r", ascending=False)
PWS = {
    "MAPK_ERK_Cascade": "MAPK", "PI3K_AKT_mTOR_Pathway": "PI3K", "CellCycle_CDK_Mitotic_Checkpoints": "CDK",
    "DNA_Damage_Response_ATM_ATR_CHK": "DDR", "JAK_STAT_Cytokine_Immune": "JAK", "RTK_Growth_Factor_Receptors": "RTK",
    "JAK_STAT_Cytokine_Signaling": "JAK", "Rho_ROCK_PAK_Cytoskeleton_Adhesion": "Rho", "RTK_GrowthFactor_Hub": "RTK",
    "Hippo_Wnt_TGFb_Developmental": "Hippo",
}
pcol = [c for c in pw.columns if "pathway" in c.lower() and pw[c].dtype == object][0]
recs_pw = []
for _, r in pw.iterrows():
    fac = PWS.get(r[pcol], str(r[pcol]))
    recs_pw += [
        dict(facet=fac, method="gene", label="Best gene outside pathway", color=MRNA_C, value=float(r.best_out_of_pathway_single_gene_FIT_ws_r)),
        dict(facet=fac, method="masked", label="SCP2000, pathway masked", color=APRI_C, value=float(r.pathway_100pct_masked_v2_within_study_site_r)),
        dict(facet=fac, method="scp", label="SCP2000", color=OWNC, value=float(r.unmasked_0pct_v2_within_study_site_r)),
    ]
put("E_pathways.tsv", recs_pw)

sen = fs.table("FigS22h_ExpD3_SentinelCurve")
sen = sen[sen.eval_scope == "Strict_Parent_Disjoint"]
recs_s = []
for lab, panel, mrate, col, mk, ls, filled in [
    ("RPPA (full RNA)", "Clinical_RPPA62_Sentinels", 0, OWNC, "o", "-", 1),
    ("RPPA (10% RNA)", "Clinical_RPPA62_Sentinels", 90, OWNC, "o", "--", 0),
    ("MS (full RNA)", "Global_MS_S0_Sentinels", 0, "#5A9EE0", "s", "-", 1),
    ("MS (10% RNA)", "Global_MS_S0_Sentinels", 90, "#5A9EE0", "s", "--", 0),
]:
    s = sen[(sen.sentinel_panel == panel) & (sen.rna_mask_rate_pct == mrate)].set_index("k_sentinels")
    for k in [0, 3, 6, 12, 20]:
        recs_s.append(dict(group=lab, x=k, mean=float(s.loc[k, "global_793_site_r_median"]), color=col, marker=mk, ls=ls, filled=filled))
put("F_sentinel.tsv", recs_s)

d5 = fs.table("FigS8f_DREAM_Table5_Ceiling")
recs_pr = []
for mod, fac in [("Global_Proteome (DREAM_SC2_Prospective_BRCA)", "BRCA"), ("Global_Proteome (DREAM_SC2_Prospective_OV)", "OV")]:
    r = d5[d5.modality == mod].iloc[0]
    recs_pr += [
        dict(facet=fac, method="rna", label="mRNA", color=MRNA_C, value=float(r.single_gene_mRNA_r)),
        dict(facet=fac, method="scp2000", label="SCP2000", color=OWNC, value=float(r.SCP2000_r)),
    ]
put("F_proteome.tsv", recs_pr)

ms_ceil = float(d5[d5.benchmark_stratum.astype(str).str.startswith("VAL_793_All_Evaluable_Sites")].iloc[0].inter_lab_MS_replicate_ceiling_r)
meta["data/F_sentinel.tsv"] = {
    "ref_lines": [{"y": round(ms_ceil, 4), "label": f"MS ceiling {ms_ceil:.2f}", "color": "#3E91A4"}],
}

_twinbars_png = OUT_DIR / "FigS2_A_twinbars.png"
if not _twinbars_png.is_file():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        _a_plot = a_df.dropna(subset=["value"]).copy()
        _fig_a = plt.figure(figsize=(171.0 / 25.4, 70.0 / 25.4), dpi=300, facecolor="white")
        _ax_a = _fig_a.add_axes([0.0, 0.0, 1.0, 1.0])
        bm.plot(
            _a_plot,
            ax=_ax_a,
            own=OWN,
            ylabel="Per-site median r",
            ylim=[0.0, 0.62],
            yticks=[0.0, 0.2, 0.4, 0.6],
            show_values=False,
            gap_row_mm=6.0,
        )
        _fig_a.savefig(_twinbars_png, dpi=300)
        plt.close(_fig_a)
        print(f"rendered fallback {_twinbars_png}")
    except Exception as _exc:
        print(f"[WARN] Optional schematic {_twinbars_png} absent ({_exc}); pass --skip-missing-images to compose.py.")

(DATA_DIR / "PANEL_META.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("FigS2 prep.py complete.")
