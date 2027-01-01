"""Prepare plotting tables and panel metadata for Supplementary Figure S7.

Loads intra-protein phosphosite coupling, stepwise transcription-factor masking,
lineage-modulation chromatin enrichment, heme-versus-solid mass spectrometry inversions,
cross-seed rewiring, orphan-kinase switches, drug-synergy baselines, and DrugComb
rebound pairs, exporting TSV files and PANEL_META.json. Evaluates context-dependent
lineage conditioning and demonstrates that phosphosite inference extends beyond
transcription-factor gene-expression signatures.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
D = HERE / "data"
D.mkdir(parents=True, exist_ok=True)
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS7")
sys.path.insert(0, str(HERE.parent / "_lib"))
import bar_master as bm
import fs_tokens as fs

fs.apply(out_dir=str(OUT_DIR))

OWNC = bm.SCP2000_OWN
COL_SCP = "#E8625C"
COL_CRIMSON = "#D6453E"
COL_COBALT = "#2B6CB0"
COL_VIOLET = "#6C5CE7"
COL_AMBER = "#E08A2E"
COL_SLATE = "#64748B"
COL_BASE = "#94A3B8"
COL_LITE = "#CBD5E1"

_SUP_P = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

def is_true(val) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes")

def fmt_p(pv: float) -> str:
    """Format nominal two-sided P value (float64 underflow < 1e-300 reported as P < 10⁻³⁰⁰; multi-hypothesis FDR uses fdr_q)."""
    if pv is None or not np.isfinite(pv) or pv < 0.0:
        return "P = NA"
    if pv < 1e-300:
        return "P < 10⁻³⁰⁰"
    if pv < 1e-3:
        exp = int(math.floor(math.log10(pv)))
        mant = pv / (10.0 ** exp)
        if round(mant, 1) >= 10.0:
            exp += 1
            mant = pv / (10.0 ** exp)
        return f"P = {mant:.1f} × 10{str(exp).translate(_SUP_P)}"
    return f"P = {pv:.3f}"

def fmt_p_col(pv: float) -> str:
    if pv is None or not np.isfinite(pv) or pv < 0.0:
        return "NA"
    if pv < 1e-300:
        return "<1e-300"
    if pv < 1e-3:
        exp = int(math.floor(math.log10(pv)))
        mant = pv / (10.0 ** exp)
        return f"{mant:.1f}e{exp}"
    return f"{pv:.3f}"

t_intra60k = fs.table("FigS2ij_IntraProt_60933")
df_mask    = fs.table("FigS12c_Stepwise_TF_Mask")
df_enr     = fs.table("FigS2b_FiLM_Chromatin_Enrichment")
df_inv     = fs.table("FigS2b_HemeSolid_MS_Inversion")
df_syn     = fs.table("FigS2d_Synergy_FullBaselines")
df_film    = fs.table("FigS2gh_Lineage_FiLM_Rewiring")
df_exp1    = fs.table("FigS7d_AFK_OrphanSwitches")
df_gd_p80  = fs.table("FigS7f_GDSC2_HybridDark_MatchedP80")
dc_pairs   = fs.table("Fig2g_Rebound_DrugComb_1795")

step_df = df_mask[df_mask["mask_arm"].str.match(r"^[0135]_")].sort_values("pct_vocab_masked").reset_index(drop=True)
dec_rna_base = float(step_df["decryptm_matched10_target_mrna_auroc"].iloc[0])

a1_rows = []
for _, rw in step_df.iterrows():
    xp = float(rw["pct_vocab_masked"])
    yg = float(rw["geo85_siteKSEA_AUROC_median"])
    yd = float(rw["decryptm_perDrug_predPhospho_KSEA_p005_AUROC_median"])
    a1_rows.append(dict(
        facet="GEO 85", group="SCP2000", x=xp, y=yg,
        lo=dec_rna_base, hi=yg, color=COL_CRIMSON, ls="-", facet_color="#F5ECEB",
    ))
    a1_rows.append(dict(
        facet="GEO 85", group="Kinase mRNA", x=xp, y=dec_rna_base,
        lo=dec_rna_base, hi=dec_rna_base, color=COL_AMBER, ls="--", facet_color="#F5ECEB",
    ))
    a1_rows.append(dict(
        facet="decryptM", group="SCP2000", x=xp, y=yd,
        lo=min(yd, dec_rna_base), hi=max(yd, dec_rna_base), color=COL_CRIMSON, ls="-", facet_color="#E8EEF5",
    ))
    a1_rows.append(dict(
        facet="decryptM", group="Kinase mRNA", x=xp, y=dec_rna_base,
        lo=dec_rna_base, hi=dec_rna_base, color=COL_AMBER, ls="--", facet_color="#E8EEF5",
    ))
pd.DataFrame(a1_rows).to_csv(D / "A1_stepwise_tf_masking.tsv", sep="\t", index=False)

base_tf_pct = float(df_enr.loc[df_enr["top_quantile_pct"] == 100.0, "tf_chromatin_pct"].iloc[0])
q_sub = df_enr[df_enr["top_quantile_pct"] < 100.0].sort_values("top_quantile_pct", ascending=False).reset_index(drop=True)
b_rows = []
for _, rw in q_sub.iterrows():
    ql = f"{float(rw['top_quantile_pct']):g}%"
    b_rows.append(dict(
        group="Nuclear TF / chromatin",
        x=ql,
        mean=float(rw["tf_chromatin_pct"]),
        lo=float(rw["wilson_ci95_lo_pct"]),
        hi=float(rw["wilson_ci95_hi_pct"]),
        color=COL_VIOLET,
        marker="o",
        ls="-",
    ))
pd.DataFrame(b_rows).to_csv(D / "B_chromatin_enrichment.tsv", sep="\t", index=False)

film_valid = df_film.dropna(subset=["rel_film_s1", "rel_film_s2"]).sort_values("rel_film_mean").reset_index(drop=True)
r_seed12 = float(sp_stats.pearsonr(film_valid["rel_film_s1"], film_valid["rel_film_s2"]).statistic)
med_s1 = float(film_valid["rel_film_s1"].median())
med_s2 = float(film_valid["rel_film_s2"].median())

step_idx = np.linspace(0, len(film_valid) - 1, 520, dtype=int)
top_chr_genes = ["KLF10", "KMT2A", "HOXA9"]
extra_idx = []
for gn in top_chr_genes:
    gsub = film_valid[film_valid["gene"] == gn]
    if len(gsub):
        extra_idx.append(int(gsub["rel_film_mean"].idxmax()))
sel_idx = sorted(set(step_idx.tolist() + extra_idx))
film_sub = film_valid.iloc[sel_idx].copy()

CALLOUT_XY_POS_C = {
    "KLF10": (0.045, 0.215, "left"),
    "KMT2A": (0.045, 0.185, "left"),
    "HOXA9": (0.045, 0.155, "left"),
}
c_rows = []
labeled_c = set()
for _, rw in film_sub.iterrows():
    xv = float(rw["rel_film_s1"])
    yv = float(rw["rel_film_s2"])
    is_tc = is_true(rw["is_tf_or_chromatin"])
    rot_v = float(rw["val793_cross_lineage_rotation"]) if pd.notna(rw["val793_cross_lineage_rotation"]) else 0.0
    if is_tc:
        cat_c, col_c, ord_c = "Chromatin", COL_VIOLET, 0
    elif rot_v >= 0.95:
        cat_c, col_c, ord_c = "MS-rotated", COL_CRIMSON, 1
    else:
        cat_c, col_c, ord_c = "Other", COL_LITE, 2
    gnm = str(rw["gene"])
    lbl_s, tx_v, ty_v, ha_s = "", np.nan, np.nan, "left"
    if gnm in CALLOUT_XY_POS_C and gnm not in labeled_c and is_tc:
        labeled_c.add(gnm)
        lbl_s = gnm
        tx_v, ty_v, ha_s = CALLOUT_XY_POS_C[gnm]
    c_rows.append(dict(_ord=ord_c, x=xv, y=yv, category=cat_c, color=col_c, label=lbl_s, tx=tx_v, ty=ty_v, ha=ha_s))
c_df_out = pd.DataFrame(c_rows).sort_values("_ord", kind="mergesort").drop(columns=["_ord"])
c_df_out.to_csv(D / "C_cross_seed_quadrant.tsv", sep="\t", index=False)
cx_min, cx_max = float(c_df_out["x"].min()), float(c_df_out["x"].max())
cy_min, cy_max = float(c_df_out["y"].min()), float(c_df_out["y"].max())

is_tf_inv = df_inv["is_tf_or_chromatin"].apply(is_true)
antag_ms = t_intra60k.loc[t_intra60k["weight_intra_cos"] < -0.50, "val793_ms_stoich_r"].dropna().to_numpy(float)
coreg_ms = t_intra60k.loc[t_intra60k["weight_intra_cos"] > 0.50, "val793_ms_stoich_r"].dropna().to_numpy(float)
dist_antag = t_intra60k.loc[(t_intra60k["seq_dist_aa"] > 200) & (t_intra60k["weight_intra_cos"] < -0.30), "val793_ms_stoich_r"].dropna().to_numpy(float)
dist_coreg = t_intra60k.loc[(t_intra60k["seq_dist_aa"] > 200) & (t_intra60k["weight_intra_cos"] > 0.30), "val793_ms_stoich_r"].dropna().to_numpy(float)
p_heme_solid = float(sp_stats.mannwhitneyu(antag_ms, coreg_ms, alternative="two-sided").pvalue)

d1_rows = []
for vv in coreg_ms:
    d1_rows.append(dict(row="Strong (|cos|>0.5)", group="Control", value=float(vv), color=COL_COBALT))
for vv in antag_ms:
    d1_rows.append(dict(row="Strong (|cos|>0.5)", group="Switch", value=float(vv), color=COL_CRIMSON))
for vv in dist_coreg:
    d1_rows.append(dict(row="Distal (>200 aa)", group="Control", value=float(vv), color=COL_COBALT))
for vv in dist_antag:
    d1_rows.append(dict(row="Distal (>200 aa)", group="Switch", value=float(vv), color=COL_CRIMSON))
pd.DataFrame(d1_rows).to_csv(D / "D1_inversion_ridgeline.tsv", sep="\t", index=False)

top_inv_sites = df_inv[is_tf_inv & df_inv["heme_vs_solid_ms_cosine"].notna()].sort_values("heme_vs_solid_ms_cosine").head(6).reset_index(drop=True)
d2_rows = []
for _, rw in top_inv_sites.iterrows():
    slb = str(rw["site_label"]).replace(":", " ")
    d2_rows.append(dict(item=slb, value=float(rw["heme_vs_solid_ms_cosine"]), color=COL_CRIMSON))
pd.DataFrame(d2_rows).to_csv(D / "D2_top_inverted_sites.tsv", sep="\t", index=False)

exp1_idx = df_exp1.set_index("stratum_id")
d3_rows = []
for sid_k, fac_lbl in [
    ("All_Orphan_Strong_w05", "All orphan"),
    ("Same_1D_Motif_w05",     "Same motif"),
    ("Both_Proline_1P_w03",   "Both +1 Pro"),
]:
    rw_e = exp1_idx.loc[sid_k]
    pv_e = float(rw_e["mw_p_s3d_resid_1d_motif"])
    d3_rows.append(dict(
        facet=fac_lbl,
        method="coreg",
        label="Co-reg.",
        color=COL_COBALT,
        value=float(rw_e["cor_s3d_median"]),
        q25=float(rw_e["cor_s3d_q25"]),
        q75=float(rw_e["cor_s3d_q75"]),
    ))
    d3_rows.append(dict(
        facet=fac_lbl,
        method="switch",
        label="Opposite switch",
        color=OWNC,
        value=float(rw_e["opp_s3d_median"]),
        q25=float(rw_e["opp_s3d_q25"]),
        q75=float(rw_e["opp_s3d_q75"]),
        bracket_vs="coreg",
        star=bm.stars(pv_e),
    ))
pd.DataFrame(d3_rows).to_csv(D / "D3_orphan_switch_afk_bars.tsv", sep="\t", index=False)

def _method_clean(mid: str) -> str:
    if mid.startswith("Ours_"):
        return "scp2000"
    if "Kinase" in mid:
        return "kmrna"
    return "progeny"

df_syn_c = df_syn.copy()
df_syn_c["mkey"] = df_syn_c["method_id"].map(_method_clean)

hit_p_dc = dc_pairs["direct_rebound_kinase_blockade"].apply(is_true).to_numpy()
hit_m_dc = dc_pairs["base1_kmrna_direct_hit"].apply(is_true).to_numpy()
hit_g_dc = dc_pairs["base2_progeny_direct_hit"].apply(is_true).to_numpy()
p80_cut = float(np.quantile(dc_pairs["phospho_ksea_rebound_score"].to_numpy(float), 0.80))
hit_t20_dc = (dc_pairs["phospho_ksea_rebound_score"].to_numpy(float) >= p80_cut)
rest_neither_dc = (~hit_p_dc) & (~hit_m_dc)

F1_STRATA = [
    ("SCP2000, mRNA− (130)", hit_p_dc & (~hit_m_dc), COL_CRIMSON, True),
    ("SCP2000 + mRNA (296)", hit_p_dc & hit_m_dc,    COL_AMBER,   True),
    ("SCP2000 all (426)",    hit_p_dc,               COL_SCP,     True),
    ("SCP2000 top 20%",      hit_t20_dc,             COL_CRIMSON, True),
    ("mRNA, phospho− (247)", (~hit_p_dc) & hit_m_dc, COL_BASE,    False),
    ("mRNA all (543)",       hit_m_dc,               COL_SLATE,   False),
    ("PROGENy (240)",        hit_g_dc,               COL_BASE,    False),
    ("Neither (1,122)",      rest_neither_dc,        "#475569",   False),
]

arr_b5 = (dc_pairs["synergy_bliss"].to_numpy(float) >= 5.0).astype(float) * 100.0
arr_b10 = (dc_pairs["synergy_bliss"].to_numpy(float) >= 10.0).astype(float) * 100.0
arr_z5 = (dc_pairs["synergy_zip"].to_numpy(float) >= 5.0).astype(float) * 100.0
arr_h5 = (dc_pairs["synergy_hsa"].to_numpy(float) >= 5.0).astype(float) * 100.0
arr_s10 = (dc_pairs["synergy_S"].to_numpy(float) >= 10.0).astype(float) * 100.0

F1_METRICS = [
    ("Bliss ≥ 5",   "Additivity", COL_CRIMSON, arr_b5),
    ("Strict ≥ 10", "Additivity", COL_CRIMSON, arr_b10),
    ("ZIP ≥ 5",     "Additivity", COL_CRIMSON, arr_z5),
    ("HSA ≥ 5",     "Reference",  COL_COBALT,  arr_h5),
    ("Score ≥ 10",  "Reference",  COL_COBALT,  arr_s10),
]
f1_rows = []
for r_lbl, msk_s, r_col, is_scp_r in F1_STRATA:
    hit10_pct = float(np.mean(arr_b10[msk_s]))
    for c_nm, cg_nm, cg_col, m_arr in F1_METRICS:
        pct_v = float(np.mean(m_arr[msk_s]))
        f1_rows.append(dict(
            row=r_lbl, col=c_nm,
            size_val=max(pct_v * 1.4, 10.0), color_val=pct_v,
            col_group=cg_nm, col_group_color=cg_col,
            row_bar=hit10_pct, row_bar_color=r_col,
            sig=int(is_scp_r and pct_v >= 22.0),
        ))
pd.DataFrame(f1_rows).to_csv(D / "F1_synergy_sensitivity_bubbles.tsv", sep="\t", index=False)

def mean_ci95(vals: np.ndarray) -> tuple[float, float, float]:
    mu = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
    z95 = float(sp_stats.norm.ppf(0.975))
    return mu, mu - z95 * se, mu + z95 * se

def diff_ci95(vals: np.ndarray, msk: np.ndarray) -> tuple[float, float]:
    a, b = vals[msk], vals[~msk]
    diff = float(np.mean(a) - np.mean(b))
    var_a = float(np.var(a, ddof=1)) / len(a) if len(a) > 1 else 0.0
    var_b = float(np.var(b, ddof=1)) / len(b) if len(b) > 1 else 0.0
    se = math.sqrt(var_a + var_b)
    z95 = float(sp_stats.norm.ppf(0.975))
    return diff - z95 * se, diff + z95 * se

sub_dir = df_syn_c[df_syn_c["selection_regime"] == "Direct_Rebound_Target_Blockade (z > +0.25)"].set_index("mkey")
sub_t20 = df_syn_c[df_syn_c["selection_regime"] == "Top20pct_Quantile_TargetAmplitude_Trio (P80)"].set_index("mkey")
bliss_all = dc_pairs["synergy_bliss"].to_numpy(float)

f2_rows = []
for g_lbl, msk_g, msk_ref, g_col, is_ref in [
    ("SCP2000, mRNA− (130)", hit_p_dc & (~hit_m_dc), rest_neither_dc, COL_CRIMSON, False),
    ("SCP2000 + mRNA (296)", hit_p_dc & hit_m_dc,    rest_neither_dc, COL_AMBER,   False),
    ("mRNA, phospho− (247)", (~hit_p_dc) & hit_m_dc, rest_neither_dc, COL_BASE,    False),
    ("Neither (1,122)",      rest_neither_dc,        rest_neither_dc, "#475569",   True),
]:
    mu_g, lo_g, hi_g = mean_ci95(bliss_all[msk_g])
    pv_g = float(sp_stats.mannwhitneyu(bliss_all[msk_g], bliss_all[msk_ref], alternative="two-sided").pvalue)
    f2_rows.append(dict(item=g_lbl, hr=mu_g, lo=lo_g, hi=hi_g, color=g_col, p_val=pv_g, p_text="ref." if is_ref else fmt_p_col(pv_g)))

for f_lbl, rw, kind_f, msk_d, f_col in [
    ("SCP2000 ΔBliss",   sub_dir.loc["scp2000"], "bliss", hit_p_dc,   COL_CRIMSON),
    ("Top 20% ΔBliss",   sub_t20.loc["scp2000"], "bliss", hit_t20_dc, COL_SCP),
    ("SCP2000 ΔZIP",     sub_dir.loc["scp2000"], "zip",   hit_p_dc,   COL_SCP),
    ("Top 20% ΔZIP",     sub_t20.loc["scp2000"], "zip",   hit_t20_dc, COL_SCP),
]:
    if kind_f == "bliss":
        est = float(rw["dc_bliss_delta"])
        lo, hi = float(rw["dc_bliss_boot95_lo"]), float(rw["dc_bliss_boot95_hi"])
        pv = float(rw["dc_bliss_mw_p_vs_rest"])
    else:
        est = float(rw["dc_zip_delta"])
        lo, hi = diff_ci95(dc_pairs["synergy_zip"].to_numpy(float), msk_d)
        pv = float(rw["dc_zip_mw_p_vs_rest"])
    f2_rows.append(dict(item=f_lbl, hr=est, lo=lo, hi=hi, color=f_col, p_val=pv, p_text=fmt_p_col(pv)))
pd.DataFrame(f2_rows).to_csv(D / "F2_synergy_sensitivity_forest.tsv", sep="\t", index=False)

gd_idx = df_gd_p80.set_index("method_id")
F3_SPECS = [
    ("Hybrid_Dark3D_Ytotal_plus_pY", "Hybrid + pY",  COL_CRIMSON),
    ("Pure_Dark_AFK_Ytotal",         "Understudied", COL_SCP),
    ("Pure_Dark_AFK_Dshared",        "Dark Stoich",  COL_AMBER),
    ("PROGENy_14Pathway",            "PROGENy",      COL_BASE),
    ("Standard_PSP_KSEA",            "Known PSP",    COL_BASE),
    ("Parent_Protein_F0_Dark",       "Protein",      COL_BASE),
    ("Kinase_24h_Delta_mRNA",        "Kinase mRNA",  COL_BASE),
]
f3_rows = []
for mid_k, r_lbl, r_col in F3_SPECS:
    rw_g = gd_idx.loc[mid_k]
    pv_g3 = float(rw_g["gdsc2_synergy_rate_mw_p_twosided"])
    p_tag = fmt_p_col(pv_g3) if pv_g3 < 0.10 else f"{pv_g3:.2f}"
    f3_rows.append(dict(
        item=f"{r_lbl} ({p_tag})",
        value=float(rw_g["gdsc2_synergy_rate_selected_pct"]),
        base_value=float(rw_g["gdsc2_synergy_rate_rest_pct"]),
        color=r_col,
        base_color=COL_LITE,
    ))
pd.DataFrame(f3_rows).to_csv(D / "F3_gdsc2_boundary_lollipop.tsv", sep="\t", index=False)

c_p_str = f"r = {r_seed12:.3f}"
d1_p_str = fmt_p(p_heme_solid)

panel_meta = {
    "data/B_chromatin_enrichment.tsv": {
        "ref_lines": [{"y": round(base_tf_pct, 2), "label": "All sites", "color": "#9E9E9E"}],
    },
    "data/C_cross_seed_quadrant.tsv": {
        "xlim": [round(cx_min - 0.012, 3), round(cx_max + 0.015, 3)],
        "ylim": [round(cy_min - 0.012, 3), round(cy_max + 0.022, 3)],
        "thresh_x": round(med_s1, 4),
        "thresh_y": round(med_s2, 4),
        "p_badge": c_p_str,
    },
    "data/D1_inversion_ridgeline.tsv": {
        "p_badge": d1_p_str,
    },
}
(D / "PANEL_META.json").write_text(json.dumps(panel_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("FigS7 prep.py complete.")
