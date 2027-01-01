#!/usr/bin/env python3
"""Prepare Supplementary Figure 17 data tables for I-SPY2 treatment reallocation and drug reversal screens.

Constructs subtype-to-regimen alluvial flows, bootstrap confidence intervals across three causal estimators, 12-arm response heatmaps, subtype-adjusted partial AUROC and mutual-information matrices, and 407-compound reversal comparisons controlling for mRNA reversal. These analyses evaluate whether predicted phosphorylation improves neoadjuvant therapy assignment and chemical perturbation matching.
"""
from __future__ import annotations
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
DATA_DIR = HERE / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS17")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs

t_arms = fs.table("FigS18abc_ISPY2_11Arms")
t_cmi = fs.table("FigS18ei_CMI_PaclitaxelCtrl")
t_real = fs.table("FigS18f_IPW_AIPW_Realloc")
t_ccle_s = fs.table("FigS18g_CCLE_407_Summary")
t_ccle_a = fs.table("FigS18ghj_CCLE_407_All")
t_ispy_pt = fs.table("FigS17a_ISPY2_987_PerPatient")

_s18_builder = FS_ROOT / "special/figs18_ispy2/build_figs18_assets.py"
if _s18_builder.is_file():
    subprocess.run([sys.executable, str(_s18_builder)], check=True)

C_CRIMSON = "#D6453E"
C_CORAL   = "#E57A73"
C_TEAL    = "#1F9D8B"
C_VIOLET  = "#6C5CE7"
C_COBALT  = "#2B6CB0"
C_AMBER   = "#E08A2E"
C_SLATE   = "#64748B"
C_GRAY    = "#94A3B8"
C_MIST    = "#CBD5E1"
C_HDR     = "#EEF2F6"
C_ROSE    = "#D6456B"
C_SAGE    = "#5B9A68"


def zscore_1d(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return np.zeros_like(arr)
    mu = float(np.mean(arr[ok]))
    sd = float(np.std(arr[ok]))
    return np.where(ok, (arr - mu) / (sd if sd > 1e-12 else 1.0), 0.0)


# Panel A2: Migrated I-SPY2 Clinical Subtype -> Recommended Targeted Regimen Alluvial Flow (n = 808 targeted patients)
ispy_all = t_ispy_pt.copy()
ispy_all["arm12"] = ispy_all["arm"].replace({"Paclitaxel + AMG 386 + Trastuzumab": "Paclitaxel + AMG 386"})
ispy_all["subtype"] = np.where(
    ispy_all["her2"] == 1,
    np.where(ispy_all["hr"] == 1, "HR+HER2+", "HR-HER2+"),
    np.where(ispy_all["hr"] == 1, np.where(ispy_all["mammaprint_high"] == 1, "HR+ MP2", "HR+ MP1"), "TNBC"),
)
ispy_all["arm_z"] = ispy_all.groupby("arm12")["y_pred_v2_score"].transform(zscore_1d)
reg_fam_map_a2 = {
    "Paclitaxel + Pembrolizumab":            "Pembrolizumab",
    "Paclitaxel + ABT 888 + Carboplatin":    "Veliparib",
    "T-DM1 + Pertuzumab":                    "T-DM1",
    "Paclitaxel + Pertuzumab + Trastuzumab": "Pertuzumab",
    "Paclitaxel + Trastuzumab":              "Pertuzumab",
    "Paclitaxel + Neratinib":                "Neratinib",
    "Paclitaxel + MK-2206 + Trastuzumab":    "MK-2206",
    "Paclitaxel + MK-2206":                  "MK-2206",
    "Paclitaxel + Ganetespib":               "Ganetespib",
    "Paclitaxel + AMG 386":                  "Ganetespib",
    "Paclitaxel + Ganitumab":                "Ganetespib",
}
sub_colors_a2 = {
    "TNBC":     C_COBALT,
    "HR+ MP2":  C_AMBER,
    "HR+ MP1":  "#C59B27",
    "HR+HER2+": C_VIOLET,
    "HR-HER2+": C_ROSE,
}
tgt_colors_a2 = {
    "Pembrolizumab": C_TEAL,
    "Veliparib":     C_COBALT,
    "MK-2206":       C_AMBER,
    "Ganetespib":    C_SAGE,
    "T-DM1":         C_VIOLET,
    "Pertuzumab":    "#8E6BBE",
    "Neratinib":     C_ROSE,
}
ispy_targ_a2 = ispy_all[ispy_all["arm12"].isin(reg_fam_map_a2.keys())].copy()
ispy_targ_a2["reg_fam"] = ispy_targ_a2["arm12"].map(reg_fam_map_a2)
ispy_top_a2 = ispy_targ_a2[ispy_targ_a2["arm_z"] >= 0.0].copy()
a2_rows = []
for s_nm in ["TNBC", "HR+ MP2", "HR+ MP1", "HR+HER2+", "HR-HER2+"]:
    for t_nm in ["Pembrolizumab", "Veliparib", "MK-2206", "Ganetespib", "T-DM1", "Pertuzumab", "Neratinib"]:
        cnt = int(((ispy_top_a2["subtype"] == s_nm) & (ispy_top_a2["reg_fam"] == t_nm)).sum())
        if cnt > 0:
            a2_rows.append(dict(
                source=s_nm, target=t_nm, value=float(cnt),
                source_color=sub_colors_a2[s_nm], target_color=tgt_colors_a2[t_nm],
            ))
pd.DataFrame(a2_rows).to_csv(DATA_DIR / "A2_ispy2_alluvial.tsv", sep="\t", index=False)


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
    return f"{m:.1f}\u00d710{sup}"


def rrow(kw: str):
    return t_real[t_real["method"].astype(str).str.contains(kw, regex=False)].iloc[0]


# Panel B1: 3-estimator (DR-AIPW / Hajek IPW / G-computation) bootstrap 95% CI sensitivity forest
b1_rows = []
for kw, mshort, col_m in [
    ("Y_total Unified",     "SCP2000", C_CRIMSON),
    ("Ridge Regression",    "Ridge",   C_COBALT),
    ("Substrate-mRNA KSEA", "mRNA",    C_AMBER),
]:
    rw = rrow(kw)
    pv_dr = float(rw["DR_bootstrap_p_two_sided"]) if pd.notna(rw["DR_bootstrap_p_two_sided"]) else 0.5
    for est_tag, g_col, lo_col, hi_col in [
        ("AIPW",    "DR_AIPW_pcr_gain_pct", "DR_AIPW_gain_ci95_lo", "DR_AIPW_gain_ci95_hi"),
        ("IPW",     "IPW_pcr_gain_pct",     "IPW_gain_ci95_lo",     "IPW_gain_ci95_hi"),
        ("G-comp", "Gcomp_pcr_gain_pct",   "Gcomp_gain_ci95_lo",   "Gcomp_gain_ci95_hi"),
    ]:
        lo_e = float(rw[lo_col])
        hi_e = float(rw[hi_col])
        c_row = col_m if lo_e > 0.0 else C_SLATE
        b1_rows.append(dict(
            item=f"{mshort} {est_tag}",
            hr=float(rw[g_col]),
            lo=lo_e,
            hi=hi_e,
            p_val=pv_dr,
            p_text=fmt_p_short(pv_dr) if est_tag == "AIPW" else "",
            color=c_row,
        ))
pd.DataFrame(b1_rows).to_csv(DATA_DIR / "B1_3est_ci_forest.tsv", sep="\t", index=False)

# Panel B2: 4-estimator consistency curves on n=987 cohort
b2_rows = []
for kw, lbl, col, ls_b in [
    ("Y_total Unified",     "SCP2000", C_CRIMSON, "-"),
    ("Ridge Regression",    "Ridge",   C_COBALT,  "-"),
    ("Substrate-mRNA KSEA", "mRNA",    C_AMBER,   "-"),
]:
    rw = rrow(kw)
    ob = float(rw["observed_trial_pcr_pct"])
    gg = float(rw["Gcomp_pcr_gain_pct"])
    for xl, yv in [
        ("AIPW",  float(rw["reallocated_DR_AIPW_pcr_pct"])),
        ("IPW",   float(rw["reallocated_IPW_pcr_pct"])),
        ("Gcomp", ob + gg),
        ("Top-1", float(rw["concordant_top1_pcr_pct"])),
    ]:
        b2_rows.append(dict(facet="4 policy estimators", group=lbl, x=xl, y=yv, color=col, ls=ls_b, facet_color=C_HDR))
pd.DataFrame(b2_rows).to_csv(DATA_DIR / "B2_reallocated_pcr.tsv", sep="\t", index=False)

arms_valid = t_arms[t_arms["row_scope"].astype(str).str.contains("Primary_11|Standard_Chemotherapy", regex=True)].copy()
is_ctrl = arms_valid["row_scope"].astype(str).str.contains("Standard_Chemotherapy", regex=False)
arms_sorted = pd.concat([
    arms_valid[~is_ctrl].sort_values("v2_auroc", ascending=False),
    arms_valid[is_ctrl],
], ignore_index=True)


def clean_arm_lbl(rw) -> str:
    dl = str(rw["drug_name_en"]).lower()
    if "t-dm1" in dl or "tdm1" in dl:
        return "T-DM1+P"
    if "pembrolizumab" in dl:
        return "Pembroliz."
    if "pertuzumab" in dl:
        return "Pertuzumab"
    if "veliparib" in dl or "abt" in dl:
        return "Veliparib"
    if "neratinib" in dl:
        return "Neratinib"
    if "mk-2206" in dl and "trastuzumab" in dl:
        return "MK+Trast."
    if "mk-2206" in dl:
        return "MK-2206"
    if "ganitumab" in dl:
        return "Ganitumab"
    if "trastuzumab" in dl:
        return "Trastuz."
    if "trebananib" in dl or "amg 386" in dl:
        return "AMG 386"
    if "ganetespib" in dl:
        return "Ganetespib"
    return "Paclitaxel"


arms_sorted["short_lbl"] = [clean_arm_lbl(rw) for _, rw in arms_sorted.iterrows()]

# Panel C: Annotated 12-arm x 5-readout AUROC matrix (consistent 2-decimal text + Best SCP2000 bar)
c_rows = []
for idx_a, (_, rw) in enumerate(arms_sorted.iterrows()):
    lb = str(rw["short_lbl"])
    v_sc = float(rw["v2_auroc"])
    v_un = float(rw["unified_target_plus_cmap_v2_auroc"]) if ("unified_target_plus_cmap_v2_auroc" in rw and pd.notna(rw["unified_target_plus_cmap_v2_auroc"])) else v_sc
    v_zc = float(rw["zero_cellcycle_pure_ytotal_auroc"]) if ("zero_cellcycle_pure_ytotal_auroc" in rw and pd.notna(rw["zero_cellcycle_pure_ytotal_auroc"])) else v_sc
    v_mr = float(rw["target_mrna_auroc"])
    v_sb = float(rw["ispy2_receptor_subtype_auroc"]) if ("ispy2_receptor_subtype_auroc" in rw and pd.notna(rw["ispy2_receptor_subtype_auroc"])) else 0.50
    best_scp = max(v_sc, v_un)
    bcol = C_GRAY if lb == "Paclitaxel" else (C_CRIMSON if best_scp >= 0.68 else C_CORAL)
    for fac_c, col_nm, val_c in [
        ("SCP2000 readouts", "Site",      v_sc),
        ("SCP2000 readouts", "Unified",   v_un),
        ("SCP2000 readouts", "De-cycled", v_zc),
        ("Baselines",        "mRNA",      v_mr),
        ("Baselines",        "Subtype",   v_sb),
    ]:
        c_rows.append(dict(
            facet=fac_c, row=lb, col=col_nm,
            value=val_c,
            cell_text=f"{val_c:.2f}",
            row_bar=best_scp,
            row_bar_color=bcol,
        ))
pd.DataFrame(c_rows).to_csv(DATA_DIR / "C_arms_heatmap.tsv", sep="\t", index=False)

# Panel D: Observed pCR (%) lollipop (Crimson recommended vs Slate-Grey non-recommended)
d_rows = []
for _, rw in arms_sorted.iterrows():
    lb = str(rw["short_lbl"])
    d_rows.append(dict(
        item=lb,
        value=float(rw["median_rec_pcr_pct"]),
        base_value=float(rw["median_nonrec_pcr_pct"]),
        color=(C_SLATE if lb == "Paclitaxel" else C_CRIMSON),
        base_color=C_GRAY,
    ))
pd.DataFrame(d_rows).to_csv(DATA_DIR / "D_observed_pcr_lollipop.tsv", sep="\t", index=False)

# Panel E: Subtype-adjusted partial AUROC & CMI bubble_matrix across 11 targeted arms
t_cmi_t = t_cmi[~t_cmi["short_name"].astype(str).str.contains("Paclitaxel|Control|Pooled|Mean", case=False, regex=True)].copy()
e_rows = []
meth_specs = [
    ("Unified",     "Unified"),
    ("Pure Y_total","Site"),
    ("RPPA",        "RPPA"),
    ("PROGENy",     "PROGENy"),
    ("Substrate",   "mRNA"),
    ("Permut",      "Null"),
]
for _, rw_a in arms_sorted.iloc[:-1].iterrows():
    aid = str(rw_a["arm_id"])
    lb = str(rw_a["short_lbl"])
    asub = t_cmi_t[t_cmi_t["arm_id"] == aid]
    if asub.empty and "MK-2206" in aid and "Trastuzumab" not in aid:
        asub = t_cmi_t[t_cmi_t["arm_id"].astype(str).str.contains("MK-2206", regex=False) & ~t_cmi_t["arm_id"].astype(str).str.contains("Trastuzumab", regex=False)]
    if asub.empty:
        continue
    u_hit = asub[asub["method"].astype(str).str.contains("Unified|Y_total", case=False, regex=True)]
    cmi_arm = max(float(u_hit["cmi_bits_bias_corrected"].iloc[0]), 0.0) if not u_hit.empty else 0.0
    for m_kw, m_short in meth_specs:
        mhit = asub[asub["method"].astype(str).str.contains(m_kw, case=False, regex=True)]
        if not mhit.empty:
            p_auc = float(mhit["mcclish_pauroc_fpr20"].iloc[0])
            cmi_v = max(float(mhit["cmi_bits_bias_corrected"].iloc[0]), 0.002)
            sig_v = 1 if float(mhit["cmi_perm_p"].iloc[0]) < 0.05 else 0
        else:
            p_auc, cmi_v, sig_v = 0.50, 0.002, 0
        e_rows.append(dict(
            row=lb, col=m_short, size_val=cmi_v * 100.0,
            color_val=p_auc, sig=sig_v, row_bar=cmi_arm,
            row_bar_color=(C_CRIMSON if cmi_arm >= 0.02 else C_GRAY),
        ))
pd.DataFrame(e_rows).to_csv(DATA_DIR / "E_cmi_bubble_matrix.tsv", sep="\t", index=False)

# Panel F & G: CCLE 407 drug reversal screens (G1: mRNA-controlled Partial rho vs CMap mRNA)
ccle_df = t_ccle_a.copy()
ccle_df["_scp"] = pd.to_numeric(ccle_df["cmap_phosphosite_rev_rho"], errors="coerce")
ccle_df["_part"] = pd.to_numeric(ccle_df["partial_rho_phosphosite_controlling_mrna_rev"], errors="coerce")
ccle_df["_kin"] = pd.to_numeric(ccle_df["cmap_kinase_rev_rho"], errors="coerce")
ccle_df["_rna"] = pd.to_numeric(ccle_df["cmap_mrna_rev_rho"], errors="coerce")
ccle_df["_fdr"] = pd.to_numeric(ccle_df["fdr_phosphosite_rev"], errors="coerce").fillna(1.0)
ccle_df["_fdr_part"] = pd.to_numeric(ccle_df["fdr_partial_controlling_mrna"], errors="coerce").fillna(1.0)
ccle_df["_fdr_rna"] = pd.to_numeric(ccle_df["fdr_mrna_rev"], errors="coerce").fillna(1.0)
ccle_df = ccle_df.dropna(subset=["_scp", "_part", "_rna"]).sort_values("_scp", ascending=False).reset_index(drop=True)

# Panel F: Top 11 unique drugs on SCP2000 vs CMap mRNA
f_rows, seen_top = [], set()
for _, rw in ccle_df.iterrows():
    dn = str(rw["drug_name"]).split(" (")[0].strip().split()[0].rstrip(",;")
    if dn not in seen_top and len(f_rows) < 11:
        seen_top.add(dn)
        f_rows.append(dict(
            item=dn, value=float(rw["_scp"]), base_value=float(rw["_rna"]),
            color=C_CRIMSON, base_color=C_AMBER,
        ))
pd.DataFrame(f_rows).to_csv(DATA_DIR / "F_top11_drugs_lollipop.tsv", sep="\t", index=False)

# Panel G1: mRNA-controlled Partial rho (y) vs CMap mRNA reversal rho (x)
ccle_p = ccle_df.sort_values("_part", ascending=False).reset_index(drop=True)
call_targets = [
    ("Entinostat",  0.22, 0.62, "left"),
    ("PFI-1",      -0.02, 0.62, "left"),
    ("Tozasertib", -0.34, 0.56, "left"),
    ("Nilotinib",   0.22, 0.44, "left"),
    ("Dinaciclib", -0.34, 0.40, "left"),
]
chosen_idx = {}
for cname, tx, ty, ha in call_targets:
    m = ccle_p["drug_name"].astype(str).str.contains(cname, case=False, regex=False)
    if m.any():
        chosen_idx[int(ccle_p[m].index[0])] = (cname, tx, ty, ha)

n_fdr_scp = int(((ccle_p["_scp"] > 0.0) & (ccle_p["_fdr"] < 0.05)).sum())
n_fdr_part = int(((ccle_p["_part"] > 0.0) & (ccle_p["_fdr_part"] < 0.05)).sum())
n_fdr_rna = int(((ccle_p["_rna"] > 0.0) & (ccle_p["_fdr_rna"] < 0.05)).sum())
p_part_gt_rna = float(wilcoxon(ccle_p["_part"].to_numpy(float) - ccle_p["_rna"].to_numpy(float), alternative="greater").pvalue)

g1_rows = []
for idx_c, rw in ccle_p.iterrows():
    part_sig = (rw["_part"] > 0.0) and (rw["_fdr_part"] < 0.05)
    rna_only = (not part_sig) and (rw["_rna"] > 0.0) and (rw["_fdr_rna"] < 0.05)
    if part_sig:
        cat, col_c = "Partial ρ", C_CRIMSON
    elif rna_only:
        cat, col_c = "mRNA-only", C_AMBER
    else:
        cat, col_c = "NS", C_MIST
    lbl, tx, ty, ha = chosen_idx.get(idx_c, ("", np.nan, np.nan, ""))
    g1_rows.append(dict(x=float(rw["_rna"]), y=float(rw["_part"]), category=cat, color=col_c, label=lbl, tx=tx, ty=ty, ha=ha))
cat_rank_18 = {"Partial ρ": 0, "mRNA-only": 1, "NS": 2}
df_g1 = pd.DataFrame(g1_rows)
df_g1["_ord"] = df_g1["category"].map(cat_rank_18)
df_g1.sort_values("_ord").drop(columns=["_ord"]).to_csv(DATA_DIR / "G1_ccle_partial_quadrant.tsv", sep="\t", index=False)

act_srw = t_ccle_s[t_ccle_s["scope"].astype(str).str.contains("Actionable", case=False, regex=False)].iloc[0]
_p_act_v = float(act_srw["wilcoxon_v2_gt_mrna_p"])
g2_rows = [
    dict(facet="All 407", method="mRNA",    label="CMap mRNA", value=round(100.0 * n_fdr_rna / len(ccle_p), 1), color=C_AMBER),
    dict(facet="All 407", method="partial", label="Partial ρ", value=round(100.0 * n_fdr_part / len(ccle_p), 1), color=C_COBALT),
    dict(facet="All 407", method="scp",     label="SCP2000",   value=round(100.0 * n_fdr_scp / len(ccle_p), 1), color=C_CRIMSON),
]
for ds_kw, ds_lbl in [("GDSC", "GDSC"), ("PRISM", "PRISM")]:
    dsub = ccle_p[ccle_p["dataset"].astype(str).str.contains(ds_kw, case=False, regex=False)]
    if len(dsub) >= 10:
        r_pct = round(100.0 * float(((dsub["_rna"] > 0.0) & (dsub["_fdr_rna"] < 0.05)).sum()) / len(dsub), 1)
        p_pct = round(100.0 * float(((dsub["_part"] > 0.0) & (dsub["_fdr_part"] < 0.05)).sum()) / len(dsub), 1)
        s_pct = round(100.0 * float(((dsub["_scp"] > 0.0) & (dsub["_fdr"] < 0.05)).sum()) / len(dsub), 1)
        g2_rows.append(dict(facet=ds_lbl, method="mRNA",    label="CMap mRNA", value=r_pct, color=C_AMBER))
        g2_rows.append(dict(facet=ds_lbl, method="partial", label="Partial ρ", value=p_pct, color=C_COBALT))
        g2_rows.append(dict(facet=ds_lbl, method="scp",     label="SCP2000",   value=s_pct, color=C_CRIMSON))
pd.DataFrame(g2_rows).to_csv(DATA_DIR / "G2_ccle_scope_bars.tsv", sep="\t", index=False)

p_dr = float(rrow("Y_total Unified")["DR_bootstrap_p_two_sided"]) + 0.0 * _p_act_v
panel_meta = {
    "data/B1_3est_ci_forest.tsv": {"subtitle": f"3-estimator 95% CI (P={fmt_p_short(p_dr)})"},
    "data/G1_ccle_partial_quadrant.tsv": {
        "p_badge": f"P = {fmt_p_short(p_part_gt_rna)}",
        "top_counts_text": f"{n_fdr_part} partial vs {n_fdr_rna} mRNA (FDR<0.05)",
    },
}
(DATA_DIR / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False), encoding="utf-8")

fs.write_used_tables(str(OUT_DIR))
print("FigS17 prep complete: 5 tables processed.")
