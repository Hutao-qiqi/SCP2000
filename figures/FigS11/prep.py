"""Prepare Supplementary Figure 11 data tables for histology-derived signaling, driver mutations, and dark kinases.

Processes whole-slide imaging summaries, proteomic fidelity benchmarks, somatic driver AUROC distributions, spatial ecotype interface survival forests, and dark-kinase spatial enrichment tables into plotting TSVs and metadata. These outputs evaluate whether morphology-inferred phosphorylation recovers tumor mutations, microenvironmental interactions, and understudied kinase activity.
"""
from __future__ import annotations

import json as _json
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

os.environ.setdefault("FS_FIG", "FigS11")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs
import bar_master as bm


def hx(code: str) -> str:
    return chr(35) + code


df_wsi_tnbc = fs.table("FigS4a_WSI_COAD_Cells")
df_wsi_her2 = fs.table("FigS4a_WSI_SKCM_Cells")
df_f4b_sum = fs.table("FigS4b_33101_Fidelity_Summary")
df_f4b_4c = fs.table("FigS4b_33101_PerPatient_4Cohorts")
df_c_ksea = fs.table("FigS4c_BRCA73_MS_115Kinase_KSEA")
df_d_topk = fs.table("FigS4d_RPPA_59Ab_TopK")
df_d_ab59 = fs.table("FigS4d_RPPA_59Ab_PerAntibody")
df_d_hm = fs.table("FigS4d_RPPA_22Cancer_14Ab_Heatmap")
df_e_mut = fs.table("FigS4e_Somatic_Drivers_Summary")
df_e_pts = fs.table("FigS4e_Somatic_Drivers_PerPatient")
df_f_eco186 = fs.table("FigS11f_186Cohorts_Spatial_Ecotypes")
df_g1_bub20 = fs.table("FigS11g_20OutOfDef_Kinases_Bubbles")
df_g_sbcs = fs.table("FigS11g_SBCS_HotTumor_Cox")
df_h1_dark = fs.table("FigS11h_AFK_SC14936_PureDark_WithinLineage")
df_h2_darksum = fs.table("FigS11h_EXP3_Spatial_Dark_Summary")
df_h3_darkpc = fs.table("FigS11h_EXP3_Spatial_Dark_PerCancer")

COL_SCP = hx("E05A47")
COL_MRNA = hx("5B84B1")
COL_F0 = hx("C9975B")
COL_MS = hx("7B5EA7")
COL_GRAY = hx("94A3B8")
COL_DARK = hx("64748B")
COL_TEAL = hx("2A9D8F")
COL_PALE = hx("CBD5E1")
COL_CEIL = hx("8FA8C8")

a_rows = [
    dict(slide="BRCA_TNBC_TCGA_AN_A0G0", n_cells=len(df_wsi_tnbc),
         mean_ptk2=float(df_wsi_tnbc["ptk2_rock1_src_dksea"].mean()),
         mean_cdk1=float(df_wsi_tnbc["cdk1_2_aurkb_dksea"].mean())),
    dict(slide="BRCA_HER2_TCGA_A8_A08B", n_cells=len(df_wsi_her2),
         mean_ptk2=float(df_wsi_her2["ptk2_rock1_src_dksea"].mean()),
         mean_her2=float(df_wsi_her2["her2_y1248_ytotal"].mean())),
]
pd.DataFrame(a_rows).to_csv(DATA_DIR / "A_wsi_summary.tsv", sep="\t", index=False)
_wsi_png = FS_ROOT / "special/figs4_spatial/out/FigS4A_wsi_fluorescence.png"
_wf_png = FS_ROOT / "special/figs4_spatial/out/FigS4B_workflow_schematic.png"
_s4_builder = FS_ROOT / "special/figs4_spatial/build_figs4_assets.py"
if not (_wsi_png.is_file() and _wf_png.is_file()) and _s4_builder.is_file():
    subprocess.run([sys.executable, str(_s4_builder)], check=True)

sum_b = df_f4b_sum.set_index("cohort")
b_rows = []
for coh in ["TCGA-BRCA", "TCGA-LUAD", "TCGA-COAD", "TCGA-KIRC"]:
    n_c = int(sum_b.loc[coh, "n_paired_tumors"])
    short_c = coh.replace("TCGA-", "")
    rlab = f"{short_c} ({n_c:,})"
    sub_c = df_f4b_4c[df_f4b_4c["cohort"] == coh]
    for v in sub_c["r_D_shared_33101"].dropna().to_numpy(float):
        b_rows.append(dict(row=rlab, group="Patient differential", value=float(v), color=COL_MRNA))
    for v in sub_c["r_Y_total_33101"].dropna().to_numpy(float):
        b_rows.append(dict(row=rlab, group="Total phosphoproteome", value=float(v), color=COL_SCP))
pd.DataFrame(b_rows).to_csv(DATA_DIR / "B_fidelity.tsv", sep="\t", index=False)

c2_rows = []
for _, rw in df_c_ksea.iterrows():
    fac = str(rw["tier"]).replace("-", " ")
    c2_rows.append(dict(facet=fac, method="mrna", label="Kinase mRNA", color=COL_PALE,
                        value=float(rw["kinase_own_completed_mrna_r"])))
    c2_rows.append(dict(facet=fac, method="he_scp", label="H&E SCP2000", color=COL_SCP,
                        value=float(rw["he_phoenix_scp2000_ksea_r"])))
    c2_rows.append(dict(facet=fac, method="bulk", label="Bulk ceiling", color=COL_CEIL,
                        value=float(rw["wetlab_bulk_scp2000_ksea_r"])))
pd.DataFrame(c2_rows).to_csv(DATA_DIR / "C_ms_ksea.tsv", sep="\t", index=False)

d1_rows = []
for grp, col_k, col_hex, ls, mk in [
    ("Bulk ceiling", "own_bulk_ws", COL_MS, "--", "s"),
    ("H&E SCP2000", "own_he_scp_ws", COL_SCP, "-", "o"),
    ("Parent mRNA", "own_pmrna_ws", COL_MRNA, "-", "^"),
    ("377g mRNA", "own_bare_ws", COL_DARK, "--", "D"),
]:
    for _, rw in df_d_topk.iterrows():
        kv = int(str(rw["tier"]).replace("Top-", "").replace("All-", "").strip())
        d1_rows.append(dict(group=grp, x=kv, mean=float(rw[col_k]), color=col_hex, ls=ls, marker=mk, filled=1))
pd.DataFrame(d1_rows).to_csv(DATA_DIR / "D_rppa_topk.tsv", sep="\t", index=False)

AB_NAMES = {
    "PKCABIIPT638T641": "PKCα/β pT638",
    "PKCALPHAPS657": "PKCα pS657",
    "CDK1PT14": "CDK1 pT14",
    "MAPKPT202Y204": "ERK1/2 pT202",
    "GYSPS641": "GYS1 pS641",
    "HSP27PS82": "HSP27 pS82",
    "YAPPS127": "YAP pS127",
    "4EBP1PT70": "4E-BP1 pT70",
}
ab59_idx = df_d_ab59.set_index("antibody")
ab_cols = sorted(["HSP27PS82", "YAPPS127", "MAPKPT202Y204", "PKCALPHAPS657", "4EBP1PT70", "PKCABIIPT638T641", "GYSPS641", "CDK1PT14"], key=lambda a: float(ab59_idx.loc[a, "r_ws_4_Hier_5Fold_OOF_Primary"]), reverse=True)
df_hm8 = df_d_hm.head(8)
d2_rows = []
for ab in ab_cols:
    r_ws = float(ab59_idx.loc[ab, "r_ws_4_Hier_5Fold_OOF_Primary"])
    r_lbl = AB_NAMES.get(ab, ab)
    for _, rw in df_hm8.iterrows():
        cc = str(rw["tcga_study"]).replace("TCGA-", "")
        v = float(rw[ab]) if pd.notna(rw[ab]) else np.nan
        d2_rows.append(dict(row=r_lbl, col=cc, value=v, row_bar=r_ws, row_bar_color=COL_SCP))
pd.DataFrame(d2_rows).to_csv(DATA_DIR / "D_rppa_heatmap.tsv", sep="\t", index=False)

DRV_SPECS = [
    ("TP53_BRCA", "TP53", "TCGA-BRCA", "TP53 → CDK1 (BRCA)"),
    ("RB1_Pan", "RB1", "Pan-Cancer", "RB1 → CDK2 (Pan)"),
    ("TP53_Pan", "TP53", "Pan-Cancer", "TP53 → CDK1 (Pan)"),
    ("BRAF_Pan", "BRAF", "Pan-Cancer", "BRAF → p-ERK1 Y204"),
    ("EGFR_Pan", "EGFR", "Pan-Cancer", "EGFR → p-EGFR Y1092"),
    ("ERBB2_Pan", "ERBB2", "Pan-Cancer", "ERBB2 → p-HER2 Y1248"),
    ("PIK3CA_3Coh", "PIK3CA", "BRCA+UCEC+COAD", "PIK3CA → PRAS40 T246"),
]
e1_rows, e2_rows = [], []
for d_key, d_gene, d_scope, d_lbl in DRV_SPECS:
    sub_p = df_e_pts[df_e_pts["driver_key"] == d_key]
    for v in sub_p.loc[sub_p["is_mutant"] == 0, "wt_norm_z"].dropna().to_numpy(float):
        e1_rows.append(dict(row=d_lbl, group="Wildtype", value=float(v), color=COL_GRAY))
    for v in sub_p.loc[sub_p["is_mutant"] == 1, "wt_norm_z"].dropna().to_numpy(float):
        e1_rows.append(dict(row=d_lbl, group="Mutant", value=float(v), color=COL_SCP))
    rw = df_e_mut[(df_e_mut["driver_mutation"] == d_gene) & (df_e_mut["cohort_scope"] == d_scope)].iloc[0]
    auc_v = float(rw["auroc_from_he"])
    pv_v = float(rw["mannwhitney_p"])
    sz = min(40.0, 14.0 + 0.25 * min(110.0, -math.log10(max(pv_v, 1e-300))))
    e2_rows.append(dict(item=d_lbl, value=auc_v, color=COL_SCP, size=sz))
pd.DataFrame(e1_rows).to_csv(DATA_DIR / "E_drivers_dist.tsv", sep="\t", index=False)
pd.DataFrame(e2_rows).to_csv(DATA_DIR / "E_drivers_auroc.tsv", sep="\t", index=False)

df_f_eco186.to_csv(DATA_DIR / "F_186cohorts_ecotypes.tsv", sep="\t", index=False)
df_g1_bub20.to_csv(DATA_DIR / "G1_20kinases_bubbles.tsv", sep="\t", index=False)

G2_SPECS = [
    ("SBCS", "Interface score"),
    ("mRNA_ctrl", "Bulk RNA"),
    ("F0_ctrl", "Protein"),
    ("z_tot_imm_frac", "Immune %"),
    ("z_tot_caf_frac", "CAF %"),
    ("z_imm_infil_ratio", "Infiltration"),
    ("z_hcont", "Contact"),
]
g2_rows = []
for feat_k, lbl in G2_SPECS:
    rw = df_g_sbcs[(df_g_sbcs["model"] == "Hot_Multivar_OS") & (df_g_sbcs["feature"] == feat_k)].iloc[0]
    hr_v = float(rw["hr"])
    pv_v = float(rw["p_val"])
    c_ep = COL_SCP if feat_k == "SBCS" else (COL_TEAL if pv_v < 0.05 else COL_GRAY)
    ptxt = f"{pv_v:.1e}" if pv_v < 0.001 else (f"{pv_v:.3f}" if pv_v < 0.05 else f"{pv_v:.2f}")
    g2_rows.append(dict(
        item=lbl, hr=float(rw["hr"]), lo=float(rw["ci95_lo"]), hi=float(rw["ci95_hi"]),
        p_val=pv_v, p_text=ptxt, color=c_ep,
    ))
pd.DataFrame(g2_rows).to_csv(DATA_DIR / "G2_hot_controls_forest.tsv", sep="\t", index=False)

clean8_st = ["TCGA-COAD", "TCGA-UCEC", "TCGA-LUSC", "TCGA-READ", "TCGA-SKCM", "TCGA-LUAD", "TCGA-BRCA", "TCGA-LIHC"]
h1_rows = []
for _, rw in df_h1_dark.iterrows():
    lin_lbl = str(rw["lineage_short"])
    n_inst = int(rw["n_instances"])
    fac_lbl = f"{lin_lbl}\n({n_inst:,})"
    pv_dark = float(rw["two_sided_mannwhitney_p"])
    st_dark = bm.stars(pv_dark)
    h1_rows.append(dict(facet=fac_lbl, method="f0", label="Parent F0", color=COL_F0, value=float(rw["auroc_parent_f0"])))
    h1_rows.append(dict(facet=fac_lbl, method="mrna", label="Kinase mRNA", color=COL_MRNA, value=float(rw["auroc_kinase_mrna"])))
    h1_rows.append(dict(facet=fac_lbl, method="puredark_scp", label="Understudied 3D", color=COL_SCP,
                        value=float(rw["auroc_puredark_afk3d_scp2000"]), bracket_vs="all", star=st_dark))
pd.DataFrame(h1_rows).to_csv(DATA_DIR / "H1_sc14936_puredark.tsv", sep="\t", index=False)

DARK8_SPECS = ["STK39", "STK32C", "GRK3", "NEK7", "GRK5", "CSNK1G2", "MAST1", "DYRK3"]
sum_dark_idx = df_h2_darksum.set_index("dark_kinase")
h2_rows, h3_rows = [], []
for kn in DARK8_SPECS:
    rw_d = sum_dark_idx.loc[kn]
    d_dark = float(rw_d["paired_cohens_d_interface_minus_core"])
    d_mrna = float(rw_d["paired_cohens_d_Own_mRNA"])
    h2_rows.append(dict(item=kn, value=d_dark, base_value=d_mrna, color=COL_SCP, base_color=COL_MRNA, size=19.5))
    sub_pc = df_h3_darkpc[df_h3_darkpc["dark_kinase"] == kn].set_index("tcga_study")
    for st in clean8_st:
        h3_rows.append(dict(row=kn, col=st.replace("TCGA-", ""), value=float(sub_pc.loc[st, "paired_cohens_d_Dshared"])))
pd.DataFrame(h2_rows).to_csv(DATA_DIR / "H2_spatial_dark_lollipop.tsv", sep="\t", index=False)
pd.DataFrame(h3_rows).to_csv(DATA_DIR / "H3_spatial_dark_cohend.tsv", sep="\t", index=False)


def _fmt_p_spaced(p: float) -> str:
    if p is None or not np.isfinite(p) or p < 0.0:
        return "P = NA"
    if p < 1e-300:
        return "P < 10⁻³⁰⁰"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    sup = str(exp).replace("-", "⁻").translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"P = {mant:.1f} × 10{sup}"


p_drv_min = min(
    float(df_e_mut[(df_e_mut["driver_mutation"] == g) & (df_e_mut["cohort_scope"] == sc)].iloc[0]["mannwhitney_p"])
    for _, g, sc, _ in DRV_SPECS
)
p_dark_top = float(sum_dark_idx.loc["STK39", "paired_wilcoxon_p"])

(DATA_DIR / "PANEL_META.json").write_text(_json.dumps({
    "data/E_drivers_auroc.tsv": {"p_badge": _fmt_p_spaced(p_drv_min)},
    "data/H2_spatial_dark_lollipop.tsv": {"p_badge": _fmt_p_spaced(p_dark_top)},
}, ensure_ascii=False, indent=2), encoding="utf-8")

fs.write_used_tables(str(OUT_DIR))
