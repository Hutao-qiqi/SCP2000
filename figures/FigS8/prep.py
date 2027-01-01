#!/usr/bin/env python3
"""Prepare plotting tables and panel metadata for Supplementary Figure S8.

Loads driver mRNA-zeroing controls, CTNNB1 variant and AlphaFold complex summaries,
MAPK-PI3K branch-diversion benchmarks, clinical kinase-fusion cohorts, proline-loss
mutation events, and dark-site kinase handoff tables, exporting TSV files, JSON
metadata, and schematic assets. Evaluates structural and mutation-driven rewiring of
oncogenic phosphorylation states across patient tumors.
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

os.environ.setdefault("FS_FIG", "FigS8")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs  # noqa: E402

C_CRIM = "#D64550"
C_TEAL = "#1F9D8B"
C_VIOL = "#6C5CE7"
C_AMB = "#E08A2E"
C_BLUE = "#2B6CB0"
C_SLATE = "#64748B"
C_GRAY = "#94A3B8"

t_zero = fs.table("FigS13d_Driver_mRNA_Zeroing")
t_ct_study = fs.table("FigS3_CTNNB1_ByStudy")
t_af3_inv = fs.table("FigS8c_AF3_Complex_Inventory")
t_ct_s675_af3 = fs.table("FigS8c_CTNNB1_S675_AF3_Summary")
t_bd_sum = fs.table("FigS3a_BranchDiversion_Summary")
t_bd_scat = fs.table("FigS3a_CPTAC222_BranchDiversion_Scatter")
t_fusions = fs.table("FigS3b_Clinical_7Fusions")
t_pro_ev = fs.table("FigS3c_CPTAC24_Plus1Pro_Events")
t_pro_cls = fs.table("FigS3c_Plus1Pro_ClassSummary")
t_handoff = fs.table("FigS8g_DarkSite_Kinase_Handoffs")


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return ""
    pv = float(p)
    if pv >= 0.10:
        return f"{pv:.2f}"
    if pv >= 0.001:
        return f"{pv:.3f}".rstrip("0").rstrip(".")
    if pv < 1e-30:
        return "<10⁻³⁰"
    e = int(math.floor(math.log10(pv)))
    m = pv / (10 ** e)
    sup = str(e).replace("-", "⁻").translate(
        str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    )
    return f"{m:.1f}×10{sup}"


# Panel A schematic: empirical stoichiometry directional concordance across measured fusion probes
rw_pro = t_pro_cls[t_pro_cls["mutation_class"] == "+1 Pro loss"].iloc[0]
strong_f = t_fusions[
    (t_fusions["is_strong_measured_probe"] == True)
    & t_fusions["measured_ms_or_rppa_delta"].notna()
].copy()
conc_strong = round(
    100.0 * float(((strong_f["pred_stoich_delta_D"] * strong_f["measured_ms_or_rppa_delta"]) > 0).mean()),
    1,
)
r_zero_v = float(t_zero["across_pairs_pearson_r"].iloc[0])

a_meta_path = DATA_DIR / "A_schematic_meta.json"
a_meta_path.write_text(json.dumps({
    "n_pro": int(rw_pro["n_events"]),
    "med_pro": f"{float(rw_pro['median_dSto_log2']):.3f}".replace("-", "−"),
    "n_fusions": int(t_fusions["clinical_cohort"].nunique()),
    "fusion_conc": f"{conc_strong:.1f}",
    "n_zero": int(len(t_zero)),
    "r_zero": f"{r_zero_v:.3f}",
}, indent=2, ensure_ascii=False), encoding="utf-8")
_s8_builder = FS_ROOT / "special/fig3_unit/build_fig3_special.py"
if _s8_builder.is_file():
    subprocess.run([sys.executable, str(_s8_builder), "--mode", "figs3a", "--meta", str(a_meta_path)], check=True)

# Panel B1 & B2: 222-tumor MAPK-PI3K branch divergence scatter & benchmark bars
b1_df = t_bd_scat.dropna(subset=["ms_branch_diversion_MAPK_minus_PI3K", "pred_branch_diversion_MAPK_minus_PI3K"]).copy()
is_kras = b1_df["hotspot_genotype"].astype(str).str.contains("KRAS", case=False, na=False)
b1_out = pd.DataFrame({
    "x": b1_df["ms_branch_diversion_MAPK_minus_PI3K"].astype(float),
    "y": b1_df["pred_branch_diversion_MAPK_minus_PI3K"].astype(float),
    "group": np.where(is_kras, "KRAS (177)", "PIK3CA (45)"),
    "color": np.where(is_kras, C_CRIM, C_BLUE),
})
b1_out.to_csv(DATA_DIR / "B1_cptac222_diversion_scatter.tsv", sep="	", index=False)


def _bd_r(scope_s: str, meth_s: str, col_s: str) -> float:
    m = t_bd_sum["cptac_scope"].astype(str).str.contains(scope_s, regex=False) & (t_bd_sum["method"] == meth_s)
    return float(t_bd_sum.loc[m, col_s].iloc[0])


r_bd_222 = _bd_r("All_Sequenced", "v2_Pred_KSEA_091c6ea2", "within_mutant_pearson_r_BranchDiversion_vs_MS")
p_bd_222 = _bd_r("All_Sequenced", "v2_Pred_KSEA_091c6ea2", "within_mutant_pearson_p_BranchDiversion_vs_MS")

b2_rows = []
for fac_lbl, sc_s, col_s in [
    ("MAPK 222", "All_Sequenced", "within_mutant_pearson_r_MAPK_vs_MS"),
    ("PI3K 222", "All_Sequenced", "within_mutant_pearson_r_PI3K_vs_MS"),
    ("MAPK 86", "Untrained", "within_mutant_pearson_r_MAPK_vs_MS"),
    ("PI3K 86", "Untrained", "within_mutant_pearson_r_PI3K_vs_MS"),
]:
    for mid, mlbl, mcol, mkey in [
        ("progeny", "PROGENy", C_VIOL, "Pathway_PROGENy_MLM"),
        ("kegg", "KEGG", C_AMB, "Pathway_ssGSEA_KEGG"),
        ("scp", "SCP2000", C_CRIM, "v2_Pred_KSEA_091c6ea2"),
    ]:
        b2_rows.append(dict(facet=fac_lbl, method=mid, label=mlbl, color=mcol, value=_bd_r(sc_s, mkey, col_s)))
pd.DataFrame(b2_rows).to_csv(DATA_DIR / "B2_diversion_benchmark_bars.tsv", sep="	", index=False)

# Panel C1: Relocated CTNNB1 C-tail pS552 & pS675 14-3-3zeta (YWHAZ) AF3 PyMOL structures + 5-seed ipTM gating
rw_552 = t_af3_inv[t_af3_inv["case_id"] == "b3_02_ctnnb1_s552_ywhaz__pS552"].iloc[0]
rw_675 = t_ct_s675_af3[t_ct_s675_af3["case_id"] == "b3_05_ctnnb1_s675_ywhaz"].iloc[0]
c1_1433_meta = DATA_DIR / "C1_1433_af3_meta.json"
c1_1433_meta.write_text(json.dumps({
    "s552_unp": str(rw_552["iptm_unphos_mean5_sd"]).split("±")[0],
    "s552_phos": str(rw_552["iptm_phospho_mean5_sd"]).split("±")[0],
    "s675_unp": f"{float(rw_675['iptm_wt_mean5']):.2f}",
    "s675_phos": f"{float(rw_675['iptm_ptm_mean5']):.2f}",
}, indent=2, ensure_ascii=False), encoding="utf-8")
if _s8_builder.is_file():
    subprocess.run([sys.executable, str(_s8_builder), "--mode", "figs8c", "--meta", str(c1_1433_meta)], check=True)

# Panel C2: Multi-patient CPTAC cohorts (n_mut >= 2: UCEC-1, UCEC-2, LIHC-1, LIHC-2) with spacious cell layout
pdc_label_map = {
    "PDC000126": "UCEC-1 (13)",
    "PDC000441": "UCEC-2 (13)",
    "PDC000490": "LIHC-1 (4)",
    "PDC000615": "LIHC-2 (2)",
    "PDC000149": "COAD (1)",
}
c2_rows = []
study_cols = [
    ("mRNA", "mut_median_CTNNB1_mRNA_delta"),
    ("MS F", "mut_median_MS_Protein_delta"),
    ("SCP F", "mut_median_Pred_Fnew_delta"),
    ("MS 552", "mut_median_MS_S552_total_delta"),
    ("SCP 552", "mut_median_Pred_Y_S552_delta"),
    ("MS 675", "mut_median_MS_S675_total_delta"),
    ("SCP 675", "mut_median_Pred_Y_S675_delta"),
]
t_ct_multi = t_ct_study[t_ct_study["n_mut"] >= 2].sort_values("n_mut", ascending=False)
for _, srw in t_ct_multi.iterrows():
    st_raw = str(srw["study"])
    st_lbl = pdc_label_map.get(st_raw, st_raw)
    for clbl, ckey in study_cols:
        val_s = float(srw[ckey]) if pd.notna(srw[ckey]) else np.nan
        c2_rows.append(dict(row=st_lbl, col=clbl, value=val_s))
pd.DataFrame(c2_rows).to_csv(DATA_DIR / "C2_ctnnb1_studies_heatmap.tsv", sep="	", index=False)

# Panel D: 7 clinical kinase-fusion cohorts heatmap_tile
fus_sel = (
    t_fusions.assign(abs_y=t_fusions["pred_total_phospho_delta_Y"].abs())
    .sort_values(["clinical_cohort", "is_strong_measured_probe", "abs_y"], ascending=[True, False, False])
    .groupby("clinical_cohort", as_index=False)
    .head(2)
    .sort_values("pred_total_phospho_delta_Y", ascending=False)
    .head(12)
)
d_rows = []
for _, frw in fus_sel.iterrows():
    ps = (
        str(frw["probe_site"])
        .replace("_act_loop", "").replace("_GRB2_dock", "").replace("_SHC1_dock", "")
        .replace("_PI3K_dock", "").replace("_neofusion", "").replace("_SH2_linker_1bY245", "")
        .replace("_1bY412", "").replace("PTPN11", "SHP2").replace(":", " ").replace("_", " ")
    )
    coh_tag = "CPTAC" if "CPTAC" in str(frw["clinical_cohort"]) else "TCGA"
    rlbl = f"{coh_tag} {ps}"[:16]
    v_y = float(frw["pred_total_phospho_delta_Y"])
    v_d = float(frw["pred_stoich_delta_D"])
    v_r = float(frw["partner_mrna_z_shift"])
    v_m = float(frw["measured_ms_or_rppa_delta"]) if pd.notna(frw["measured_ms_or_rppa_delta"]) else np.nan
    for c_nm, cv in [
        ("Total Y", v_y),
        ("Stoich.", v_d),
        ("Partner", v_r),
        ("MS/RPPA", v_m),
    ]:
        d_rows.append(dict(row=rlbl, col=c_nm, value=cv))
pd.DataFrame(d_rows).to_csv(DATA_DIR / "D_clinical_7fusions_heatmap.tsv", sep="	", index=False)

# Panel E1 & E2: 24 +1 Pro tumors waterfall & flanking control classes forest
ev_sorted = t_pro_ev.sort_values("dSto_log2", ascending=True).reset_index(drop=True)
e1_rows = []
for idx_e, erw in ev_sorted.iterrows():
    v_lbl = str(erw["variant"]).replace("_", " ")
    dv = float(erw["dSto_log2"])
    e1_rows.append(dict(
        item=v_lbl,
        value=dv,
        color=C_CRIM if dv < 0 else C_GRAY,
        callout=v_lbl if idx_e in (0, 1) else "",
    ))
pd.DataFrame(e1_rows).to_csv(DATA_DIR / "E1_plus1pro_24tumors_waterfall.tsv", sep="	", index=False)

cls_label_map = {
    "+1 Pro loss": ("+1 Pro (24)", C_CRIM),
    "Other +1 missense (non-Pro)": ("Other +1 (36)", C_AMB),
    "Phospho-acceptor loss (offset 0)": ("Acceptor 0 (58)", C_VIOL),
    "Distal flanking missense (non-same-peptide)": ("Distal (373)", C_BLUE),
}
e2_rows = []
for _, crw in t_pro_cls.iterrows():
    cn = str(crw["mutation_class"])
    pv = float(crw["wilcoxon_two_sided_p"])
    lbl_c, col_c = cls_label_map.get(cn, (cn, C_BLUE))
    e2_rows.append(dict(
        item=lbl_c,
        hr=float(crw["median_dSto_log2"]),
        lo=float(crw["iqr25_dSto_log2"]),
        hi=float(crw["iqr75_dSto_log2"]),
        p_val=pv,
        p_text=fmt_p(pv),
        color=col_c,
    ))
pd.DataFrame(e2_rows).to_csv(DATA_DIR / "E2_plus1pro_classes_forest.tsv", sep="	", index=False)

# Panel F1 & F2: Masking mutated driver own transcript in blind CPTAC 793 holdout
drv_pal = {"EGFR": C_CRIM, "KRAS": C_AMB, "PIK3CA": C_VIOL, "PTEN": C_TEAL, "TP53": C_BLUE, "BRAF": C_SLATE}
z_df = t_zero.copy()
z_df["grp"] = z_df["mutated_driver_gene_zeroed"].astype(str)
z_df["col"] = z_df["grp"].map(lambda g: drv_pal.get(g, C_SLATE))
f1_out = pd.DataFrame({
    "x": z_df["cohens_d_full_transcriptome"].astype(float),
    "y": z_df["cohens_d_driver_own_mrna_zeroed"].astype(float),
    "group": z_df["grp"],
    "color": z_df["col"],
})
f1_out.to_csv(DATA_DIR / "F1_driver_zeroing_scatter.tsv", sep="	", index=False)

z_top = z_df.sort_values("cohens_d_full_transcriptome", key=lambda s: s.abs(), ascending=False).head(12)
f2_rows = []
for _, zrw in z_top.iterrows():
    dg = str(zrw["mutated_driver_gene_zeroed"])
    ek = str(zrw["downstream_effector_kinase"])
    f2_rows.append(dict(
        item=f"{dg}→{ek}",
        value=float(zrw["cohens_d_driver_own_mrna_zeroed"]),
        base_value=float(zrw["cohens_d_full_transcriptome"]),
        color="#E8625C",
        base_color="#F5A05A",
    ))
pd.DataFrame(f2_rows).to_csv(DATA_DIR / "F2_driver_zeroing_pairs_lollipop.tsv", sep="	", index=False)

# Panel G: Somatic driver dark-site kinase handoffs co-verified by CPTAC Wet-Lab MS and pure-RNA SCP2000
g_rows = []
for _, hrw in t_handoff.iterrows():
    gene_g = str(hrw["substrate_gene"])
    res_g = str(hrw["dark_site_key"]).split(":")[-1]
    kin_a = str(hrw["kinase_A_dominant_in_ContextA"]).split(" (")[0]
    rlbl_g = f"{gene_g}:{res_g}·{kin_a}"
    ms_ma = float(hrw["WetLab_MS_r_KinA_in_CtxA"])
    ms_mb = float(hrw["WetLab_MS_r_KinB_in_CtxA"])
    ms_wa = float(hrw["WetLab_MS_r_KinA_in_CtxB"])
    ms_wb = float(hrw["WetLab_MS_r_KinB_in_CtxB"])
    sc_ma = float(hrw["SCP2000_RNA_r_KinA_in_CtxA"])
    sc_mb = float(hrw["SCP2000_RNA_r_KinB_in_CtxA"])
    sc_wa = float(hrw["SCP2000_RNA_r_KinA_in_CtxB"])
    sc_wb = float(hrw["SCP2000_RNA_r_KinB_in_CtxB"])
    for fac_g, ma_v, mb_v, wa_v, wb_v in [
        ("Measured MS", ms_ma, ms_mb, ms_wa, ms_wb),
        ("SCP2000 (RNA)", sc_ma, sc_mb, sc_wa, sc_wb),
    ]:
        g_rows.extend([
            dict(facet=fac_g, row=rlbl_g, col="Mut A", value=ma_v, sig=1 if ma_v > mb_v else 0),
            dict(facet=fac_g, row=rlbl_g, col="Mut B", value=mb_v, sig=1 if mb_v > ma_v else 0),
            dict(facet=fac_g, row=rlbl_g, col="WT A", value=wa_v, sig=1 if wa_v > wb_v else 0),
            dict(facet=fac_g, row=rlbl_g, col="WT B", value=wb_v, sig=1 if wb_v > wa_v else 0),
        ])
pd.DataFrame(g_rows).to_csv(DATA_DIR / "G_dark_site_handoffs_heatmap.tsv", sep="	", index=False)

panel_meta = {
    "data/B1_cptac222_diversion_scatter.tsv": {
        "r_text": f"r = {r_bd_222:.3f}",
        "p_badge": f"P = {fmt_p(p_bd_222)}",
    },
    "data/E1_plus1pro_24tumors_waterfall.tsv": {
        "p_badge": f"Med. {float(rw_pro['median_dSto_log2']):.3f}, P = {fmt_p(float(rw_pro['wilcoxon_two_sided_p']))}",
    },
    "data/F1_driver_zeroing_scatter.tsv": {
        "r_text": f"r = {r_zero_v:.3f}",
    },
}
(DATA_DIR / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False), encoding="utf-8")

fs.write_used_tables(str(OUT_DIR))
print("FigS8 prep complete: 10 tables processed.")
