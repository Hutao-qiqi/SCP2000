#!/usr/bin/env python3
"""Prepare Supplementary Figure 19 data tables for severe cutaneous drug reactions and kinase inhibitor screens.

Processes five-cohort metadata, JAK mRNA versus predicted activity bars, a 24-site by 10-contrast matrix, six-cohort severity gradients, proteomics and spatial proteomics comparisons, and Tahoe or sciPlex3 drug-reversal rankings. These analyses test whether predicted phosphorylation resolves JAK-STAT and necroptotic signaling across severe skin reactions.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("FS_FIG", "FigS19")
HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
D = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
D.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs
import cima

fs.apply(out_dir=str(OUT_DIR))

C_CRIMSON = "#D6453E"
C_CORAL   = "#E8625C"
C_VIOLET  = "#6C5CE7"
C_TEAL    = "#1F9D8B"
C_COBALT  = "#2B6CB0"
C_AMBER   = "#E08A2E"
C_EMERALD = "#2EAD6D"
C_SLATE   = "#8FA0B3"
C_ICE     = "#CBD5E1"

# Explicitly read ALL 11 active FigS20 tables via fs.table
t_meta5 = fs.table("FigS20a_5Cohorts_Meta")
t_jak40 = fs.table("FigS20be_JAK_SideBySide")
t_sites = fs.table("FigS20c_Canonical_Sites")
t_grad = fs.table("FigS20c_Severity_Grad")
t_nord = fs.table("FigS20d_Nordmann_MS")
t_dvp = fs.table("FigS20d_PXD044477_DVP")
t_bnd = fs.table("FigS20dgh_Boundary_Controls")
t_ici = fs.table("FigS20fi_ICI_vs_Classic")
t_tahoe = fs.table("FigS20g_Tahoe379_Ranking")
t_colz = fs.table("FigS20g_Tahoe_ColZ_Clean")
t_scip = fs.table("FigS20hj_sciPlex3_Myeloid")

meta: dict[str, dict] = {}


def _empirical_roc(y_true: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    yb = np.asarray(y_true, dtype=int)
    sc = np.asarray(score, dtype=float)
    ok = np.isfinite(sc)
    yb, sc = yb[ok], sc[ok]
    # Nominal two-sided Mann-Whitney P per clinical validation cohort; BH-FDR across kinome discovery is in upstream fdr_q
    u_st, pv = stats.mannwhitneyu(sc[yb == 1], sc[yb == 0], alternative="two-sided")
    auc = float(u_st / max(int((yb == 1).sum()) * int((yb == 0).sum()), 1))
    order = np.argsort(-sc, kind="mergesort")
    ys = yb[order]
    tp = np.concatenate([[0.0], np.cumsum(ys == 1, dtype=float)]) / max(float((ys == 1).sum()), 1.0)
    fp = np.concatenate([[0.0], np.cumsum(ys == 0, dtype=float)]) / max(float((ys == 0).sum()), 1.0)
    return fp, tp, auc, float(pv)


# ==============================================================================
# Panel A (full-width BioRender schematic) + 5-cohort metadata verification (tot_sjs_n = 417)
# ==============================================================================
tot_sjs_n = int(t_meta5["n_samples"].sum())

# ==============================================================================
# Panel B: TEN Lesional JAK mRNA Repression vs Pred. JAK Activity Bars (B_jak_bars.tsv) + ICI vs Classic Bars (B_ici_bars.tsv)
# ==============================================================================
sub_bulk_jak = t_jak40[
    (t_jak40["contrast_id"] == "GSE297863_Bulk_Skin_TEN_vs_Healthy")
    & (t_jak40["kinase"].isin(["JAK1", "JAK2", "TYK2"]))
].set_index("kinase")
b1_rows = []
for kin_b in ["JAK1", "JAK2", "TYK2"]:
    rw_j = sub_bulk_jak.loc[kin_b]
    b1_rows.append({"facet": kin_b, "method": "JAK mRNA",          "value": float(rw_j["kinase_own_mrna_log2fc"]),    "color": C_SLATE,   "n_5cohorts": tot_sjs_n})
    b1_rows.append({"facet": kin_b, "method": "Pred. JAK activity", "value": float(rw_j["pred_kinase_activity_diff"]), "color": C_CRIMSON, "n_5cohorts": tot_sjs_n})
b1_rows.append({"facet": "Mean", "method": "JAK mRNA",          "value": float(sub_bulk_jak["kinase_own_mrna_log2fc"].mean()),    "color": C_SLATE,   "n_5cohorts": tot_sjs_n})
b1_rows.append({"facet": "Mean", "method": "Pred. JAK activity", "value": float(sub_bulk_jak["pred_kinase_activity_diff"].mean()), "color": C_CRIMSON, "n_5cohorts": tot_sjs_n})
pd.DataFrame(b1_rows).to_csv(D / "B_jak_bars.tsv", sep="	", index=False)

ICI_LBLS = {
    "GSE297863_Skin_ICI_ircAE_vs_Conventional_TEN": "Skin",
    "GSE273720_PBMC_Myeloid_ICI_Pre_vs_PostTNF":    "TNF-b",
    "GSE273720_Blister_Macrophages_ICI_vs_Drug":    "Mac.",
    "GSE273720_Blister_Myeloid_ICI_vs_Drug":        "Myel.",
    "GSE273720_Blister_TNK_ICI_vs_Drug":            "T/NK",
    "GSE273720_PBMC_Myeloid_ICI_vs_TolerantHD":     "Ctrl",
}
ici_ord = t_ici.sort_values("tnf_minus_jak_skew_diff", ascending=False)
b2_rows = []
for _, rw in ici_ord.iterrows():
    fl = ICI_LBLS.get(str(rw["contrast_id"]), str(rw["contrast_id"]))
    b2_rows.append({"facet": fl, "method": "ssGSEA",  "value": float(rw["tnf_nfkb_ssgsea_diff"]),    "color": C_AMBER})
    b2_rows.append({"facet": fl, "method": "Pred. phospho", "value": float(rw["tnf_minus_jak_skew_diff"]), "color": C_CRIMSON})
pd.DataFrame(b2_rows).to_csv(D / "B_ici_bars.tsv", sep="\t", index=False)

meta["data/B_jak_bars.tsv"] = {"title": ""}
meta["data/B_ici_bars.tsv"] = {}

# ==============================================================================
# Panel C: Full-row matrix of 24 canonical sites x 10 clinical contrasts (4-pathway header ribbon)
# ==============================================================================
SITES_24 = [
    "JAK1:Y568", "JAK2:Y570", "TYK2:Y292",
    "STAT1:S727", "STAT1:S708", "STAT1:S532", "STAT1:S740",
    "STAT2:T800", "STAT3:Y705", "STAT3:S727",
    "STAT5A:Y694", "STAT5A:S780", "STAT5B:Y699", "STAT6:Y641",
    "RIPK1:S320", "RIPK1:S416", "RIPK3:S227",
    "MLKL:S358", "MLKL:S106", "TBK1:S172",
    "MAP3K7:S192", "MAP3K7:T187", "IKBKB:S672", "IKBKB:S697",
]
CONT_10 = [
    ("Bulk TEN",      "GSE297863_Bulk_Skin_TEN_vs_Healthy", "pred_phospho_auroc"),
    ("Blister Myel.", "GSE275871_Blister_Myeloid",          "pred_phospho_auroc"),
    ("Blister T/NK",  "GSE275871_Blister_TNK",              "pred_phospho_auroc"),
    ("Blister GPL",   "GSE13726_Blister_vs_PBMC_GPL570",    "pred_phospho_auroc"),
    ("KC 1",          "GSE275871_Skin_Keratinocytes",       "pred_phospho_auroc"),
    ("KC 2",          "GSE235512_Skin_Keratinocytes",       "pred_phospho_auroc"),
    ("Skin T/NK 1",   "GSE275871_Skin_TNK",                 "pred_phospho_auroc"),
    ("Skin T/NK 2",   "GSE235512_Skin_TNK",                 "pred_phospho_auroc"),
    ("Skin Myeloid",  "GSE275871_Skin_Myeloid",             "pred_phospho_auroc"),
    ("Parent mRNA",   "GSE297863_Bulk_Skin_TEN_vs_Healthy", "parent_gene_mrna_auroc"),
]
c_rows = []
for r_lbl, cid_c, vcol_c in CONT_10:
    sub_c = t_sites[t_sites["contrast_id"] == cid_c].set_index("phosphosite")
    m_auc = float(sub_c.loc[SITES_24, vcol_c].mean())
    for sk in SITES_24:
        g0 = sk.split(":")[0]
        pcol = C_AMBER if g0 in ("JAK1", "JAK2", "TYK2") else (
            C_COBALT if g0 in ("STAT1", "STAT2", "STAT3") else (
                C_VIOLET if g0.startswith(("STAT5", "STAT6")) else C_CRIMSON
            )
        )
        auc_c = float(sub_c.loc[sk, vcol_c])
        c_rows.append({
            "row": r_lbl,
            "col": sk.replace(":", " "),
            "value": auc_c,
            "sig": int(vcol_c == "pred_phospho_auroc" and auc_c >= 0.78),
            "col_color": pcol,
            "row_bar": m_auc,
        })
pd.DataFrame(c_rows).to_csv(D / "C_24sites.tsv", sep="\t", index=False)
meta["data/C_24sites.tsv"] = {
    "title": "",
}

# ==============================================================================
# Panel D: 6-Cohort Clinical Severity Gradient Bubble Matrix (D_severity.tsv)
# ==============================================================================
SEV_COHS = [
    ("Bulk skin",    "GSE297863_Bulk_Skin_Healthy_MPE_TEN"),
    ("Keratinocyte", "GSE235512_Keratinocytes_Healthy_MPE_SJS_TEN"),
    ("Skin T/NK",    "GSE235512_TNK_Healthy_MPE_SJS_TEN"),
    ("Skin myeloid", "GSE235512_Myeloid_Healthy_MPE_SJS_TEN"),
    ("Blister T/NK", "GSE275871_Blister_TNK_Control_SJS_Overlap_TEN"),
    ("Blister myel.","GSE275871_Blister_Myeloid_Control_SJS_Overlap_TEN"),
]
SEV_READS = [
    ("JAK act.",   "Predicted kinase activity: JAK1/JAK2/TYK2 composite", "Phospho"),
    ("STAT1 S727", "Predicted phosphorylation level: STAT1 S727",         "Phospho"),
    ("STAT5B Y699","Predicted phosphorylation level: STAT5B Y699",        "Phospho"),
    ("RIPK1 S320", "Predicted phosphorylation level: RIPK1 S320",         "Necrop."),
    ("MLKL S358",  "Predicted phosphorylation level: MLKL S358",          "Necrop."),
    ("TBK1 S172",  "Predicted phosphorylation level: TBK1 S172",          "Necrop."),
    ("JAK RNA",    "Kinase own mRNA: JAK1/JAK2/TYK2 mean",                "mRNA"),
]
d_rows = []
for r_lbl, scoh in SEV_COHS:
    sub_g = t_grad[t_grad["severity_cohort"] == scoh].set_index("readout_en")
    for c_lbl, rkey, cgrp in SEV_READS:
        rv = float(sub_g.loc[rkey, "spearman_rho"]) if rkey in sub_g.index else 0.0
        pv = float(sub_g.loc[rkey, "p_value"]) if rkey in sub_g.index else 1.0
        d_rows.append({
            "row": r_lbl, "col": c_lbl,
            "size_val": abs(rv) * 100.0, "color_val": rv,
            "col_group": cgrp, "sig": int(pv < 0.05),
        })
pd.DataFrame(d_rows).to_csv(D / "D_severity.tsv", sep="\t", index=False)
meta["data/D_severity.tsv"] = {"title": ""}

# ==============================================================================
# Panel F: 361-Molecule Multi-MoA Tahoe-100M Cloud (F_tahoe_cloud.tsv) + 4-Curve KC vs Lesion ROC (F_tahoe_roc.tsv)
# ==============================================================================
trk = t_tahoe.copy()
trk["base_drug"] = trk["drug_name"].astype(str).str.replace(r"\s*\([^)]*\)\s*$", "", regex=True).str.strip()
df_361 = trk.groupby("base_drug", as_index=False).agg({
    "pred_phosphosite_colz_reversal_score": "mean",
    "rna_colz_reversal_score": "mean",
    "bulk_skin_phosphosite_colz_score": "mean",
    "bulk_skin_rna_colz_score": "mean",
    "is_jak_inhibitor": "max",
    "moa_or_class": "first",
}).sort_values("bulk_skin_phosphosite_colz_score", ascending=False).reset_index(drop=True)
df_361["lesion_rank"] = np.arange(1, len(df_361) + 1)

sub_ded = t_bnd[t_bnd["boundary_domain"] == "Tahoe_Unique_Molecule_Deduplicated"]
auc_kc_s = float(sub_ded[(sub_ded["query_or_cohort"] == "Keratinocytes_Consensus") & sub_ded["method"].str.contains("Virtual Phospho")]["primary_metric_value"].iloc[0])
auc_kc_m = float(sub_ded[(sub_ded["query_or_cohort"] == "Keratinocytes_Consensus") & sub_ded["method"].str.contains("Transcriptomic")]["primary_metric_value"].iloc[0])
auc_sk_s = float(sub_ded[(sub_ded["query_or_cohort"] == "GSE297863_Bulk_Skin") & sub_ded["method"].str.contains("Virtual Phospho")]["primary_metric_value"].iloc[0])
auc_sk_m = float(sub_ded[(sub_ded["query_or_cohort"] == "GSE297863_Bulk_Skin") & sub_ded["method"].str.contains("Transcriptomic")]["primary_metric_value"].iloc[0])

yj = df_361["is_jak_inhibitor"].astype(int).to_numpy()
fp_ks, tp_ks, _, p_kc = _empirical_roc(yj, df_361["pred_phosphosite_colz_reversal_score"].to_numpy(float))
fp_km, tp_km, _, _ = _empirical_roc(yj, df_361["rna_colz_reversal_score"].to_numpy(float))
fp_ls, tp_ls, _, p_sk = _empirical_roc(yj, df_361["bulk_skin_phosphosite_colz_score"].to_numpy(float))
fp_lm, tp_lm, _, _ = _empirical_roc(yj, df_361["bulk_skin_rna_colz_score"].to_numpy(float))


df_361["kc_rank"] = df_361["pred_phosphosite_colz_reversal_score"].rank(ascending=False, method="min").astype(int)
df_361["kc_scp_pct"] = df_361["pred_phosphosite_colz_reversal_score"].rank(pct=True, method="average")
df_361["kc_rna_pct"] = df_361["rna_colz_reversal_score"].rank(pct=True, method="average")

def _moa_b(rw_m) -> tuple[str, str]:
    if int(rw_m["is_jak_inhibitor"]) == 1:
        return ("JAKi", C_CRIMSON)
    ms = str(rw_m["moa_or_class"]).lower()
    if any(k in ms for k in ("tk", "egfr", "mapk", "mtor", "pi3k", "akt", "kinase", "raf", "mek", "alk", "fgfr", "dna", "microtubule", "proteasome", "protein synthesis", "topoisomerase", "hdac")):
        return ("TKI", "#8FA8C8")
    return ("Other", "#CBD5E1")


CALL_F = {
    "Tofacitinib": (0.02, 0.87, "left"),
    "Fedratinib":  (0.02, 0.73, "left"),
    "Filgotinib":  (0.02, 0.59, "left"),
}
fq_rows = []
for _, rw_f in df_361.iterrows():
    cn, cc = _moa_b(rw_f)
    bd = str(rw_f["base_drug"])
    rk = int(rw_f["kc_rank"])
    lb, tx, ty, ha = "", np.nan, np.nan, "left"
    if bd in CALL_F:
        tx, ty, ha = CALL_F[bd]
        lb = f"{bd} (#{rk})"
    fq_rows.append({
        "x": float(rw_f["kc_rna_pct"]),
        "y": float(rw_f["kc_scp_pct"]),
        "category": cn,
        "color": cc,
        "label": lb, "tx": tx, "ty": ty, "ha": ha,
    })
cord_f = {"JAKi": 0, "TKI": 1, "Other": 2}
df_fq = pd.DataFrame(fq_rows).sort_values("category", key=lambda s: s.map(cord_f)).reset_index(drop=True)
cat_cnts = df_fq["category"].value_counts().to_dict()
df_fq["category"] = df_fq["category"].map(lambda c: f"{c} ({cat_cnts[c]})")
df_fq.to_csv(D / "F_tahoe_cloud.tsv", sep="\t", index=False)

fr_rows = []
for ml, fpv, tpv, av, cv, lsv in [
    (f"Lesion ({auc_sk_s:.3f})", fp_ls, tp_ls, auc_sk_s, C_CRIMSON, "-"),
    (f"KC ({auc_kc_s:.3f})",     fp_ks, tp_ks, auc_kc_s, C_TEAL,    "-"),
    (f"Les. RNA ({auc_sk_m:.3f})",fp_lm, tp_lm, auc_sk_m, C_AMBER,  "--"),
    (f"KC RNA ({auc_kc_m:.3f})", fp_km, tp_km, auc_kc_m, C_SLATE,   ":"),
]:
    for fx, ty in zip(fpv, tpv):
        fr_rows.append({"method": ml, "fpr": float(fx), "tpr": float(ty), "auroc": av, "color": cv, "ls": lsv})
pd.DataFrame(fr_rows).to_csv(D / "F_tahoe_roc.tsv", sep="\t", index=False)

meta["data/F_tahoe_cloud.tsv"] = {
    "title": "",
    "p_badge": cima.fmt_p(float(p_kc)),
}
meta["data/F_tahoe_roc.tsv"] = {}

# ==============================================================================
# Panel G: G1 TEN MS & Spatial DVP Faceted Bars (G1_ms_bars.tsv) + G2 Multi-Library Funkyheatmap (G2_scorecard.tsv)
# ==============================================================================
r_n_kc = t_nord.iloc[1]
r_n_im = t_nord.iloc[4]
r_n_bl = t_nord.iloc[5]
r_n_sk = t_nord.iloc[8]
r_n_hk_kc = t_nord.iloc[12]
r_n_hk_im = t_nord.iloc[13]
r_n_perm = t_nord.iloc[14]

r_d_ck = t_dvp[t_dvp["spatial_compartment"].str.startswith("CK+") & (t_dvp["control_role"] == "Primary_Blind_Compartment_Consensus")].iloc[0]
r_d_ck_neg = t_dvp[t_dvp["spatial_compartment"].str.startswith("CK+") & (t_dvp["control_role"] == "Negative_Control_Pathway")].iloc[0]
r_d_cd = t_dvp[t_dvp["spatial_compartment"].str.startswith("CD45+") & (t_dvp["control_role"] == "Primary_Blind_Compartment_Consensus")].iloc[0]
r_d_cd_neg = t_dvp[t_dvp["spatial_compartment"].str.startswith("CD45+") & (t_dvp["control_role"] == "Negative_Control_Pathway")].iloc[0]

g1_specs = [
    ("Skin",  float(r_n_sk["enrichment_auroc"]), float(r_n_perm["enrichment_auroc"]),  float(r_n_sk["direction_concordance_pct"])),
    ("Fluid", float(r_n_bl["enrichment_auroc"]), float(r_n_hk_im["enrichment_auroc"]), float(r_n_bl["direction_concordance_pct"])),
    ("Imm.",   float(r_n_im["enrichment_auroc"]), float(r_n_hk_im["enrichment_auroc"]), float(r_n_im["direction_concordance_pct"])),
    ("KC",    float(r_n_kc["enrichment_auroc"]), float(r_n_hk_kc["enrichment_auroc"]), float(r_n_kc["direction_concordance_pct"])),
    ("CK+",   float(r_d_ck["enrichment_auroc"]), float(r_d_ck_neg["enrichment_auroc"]),float(r_d_ck["direction_concordance_pct"])),
    ("CD45+",  float(r_d_cd["enrichment_auroc"]), float(r_d_cd_neg["enrichment_auroc"]),float(r_d_cd["direction_concordance_pct"])),
]
g1_rows = []
for fac_g, v_scp_g, v_ctrl_g, c_pct in g1_specs:
    g1_rows.append({"facet": fac_g, "method": "Ctrl",    "value": v_ctrl_g, "color": C_SLATE,   "concord_pct": c_pct})
    g1_rows.append({"facet": fac_g, "method": "Pred. phospho", "value": v_scp_g,  "color": C_CRIMSON, "concord_pct": c_pct})
pd.DataFrame(g1_rows).to_csv(D / "G1_ms_bars.tsv", sep="\t", index=False)

r_cz_kc1 = t_colz[(t_colz["drug_library"] == "Tahoe_379_Unique_Drugs") & (t_colz["query_signature"] == "GSE275871_Keratinocytes")]
r_cz_1137 = t_colz[(t_colz["drug_library"] == "Tahoe_1137_Drug_Doses") & (t_colz["query_signature"] == "GSE297863_Bulk_Skin")]
r_sp_sel7 = t_scip[t_scip["drug_library"] == "sciPlex3_188_Clinical_Selective_JAKi"]
r_sp_all18 = t_scip[t_scip["drug_library"] == "sciPlex3_188_Drugs"]

COLS_G2 = [
    ("361 Les.", C_CRIMSON, auc_sk_s,                              float(r_cz_1137.iloc[0]["jaki_auroc"]), auc_sk_m),
    ("361 KC",   C_CRIMSON, auc_kc_s,                              float(r_cz_kc1.iloc[1]["jaki_auroc"]),  auc_kc_m),
    ("KC-Q1",   C_VIOLET,  float(r_cz_kc1.iloc[0]["jaki_auroc"]), float(r_cz_kc1.iloc[1]["jaki_auroc"]),  float(r_cz_kc1.iloc[2]["jaki_auroc"])),
    ("Doses",  C_VIOLET,  float(r_cz_1137.iloc[0]["jaki_auroc"]),float(r_cz_1137.iloc[1]["jaki_auroc"]), float(r_cz_1137.iloc[2]["jaki_auroc"])),
    ("Myel-7",    C_TEAL,    float(r_sp_sel7.iloc[1]["jaki_auroc"]),float(r_sp_sel7.iloc[0]["jaki_auroc"]), float(r_sp_sel7.iloc[2]["jaki_auroc"])),
    ("K562-18",   C_AMBER,   float(r_sp_all18.iloc[1]["jaki_auroc"]),float(r_sp_all18.iloc[0]["jaki_auroc"]),float(r_sp_all18.iloc[2]["jaki_auroc"])),
]
g2_rows = []
for r_idx, r_nm in enumerate(["Pred. p", "Kinase z", "mRNA"]):
    r_mean = float(np.mean([c[2 + r_idx] for c in COLS_G2]))
    for c_nm, c_col, v0, v1, v2 in COLS_G2:
        val_g = float((v0, v1, v2)[r_idx])
        g2_rows.append({
            "row": r_nm,
            "col": c_nm,
            "value": val_g,
            "cell_text": f"{val_g:.2f}",
            "col_color": c_col,
            "row_bar": r_mean,
        })
pd.DataFrame(g2_rows).to_csv(D / "G2_bounds_hm.tsv", sep="\t", index=False)

meta["data/G1_ms_bars.tsv"] = {
    "title": "",
}
meta["data/G2_bounds_hm.tsv"] = {}

(D / "PANEL_META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("Prepared FigS19 data/*.tsv and PANEL_META.json successfully.")
