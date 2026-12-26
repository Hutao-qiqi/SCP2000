#!/usr/bin/env python3
"""Prepare Supplementary Figure 13 data tables for promiscuity-adjusted toxicity and healthy cell-type stability.

Separates promiscuity-independent on-target organ toxicities from hepatotoxicity and breadth-driven myelosuppression or hemorrhage using partial Spearman correlations, rank-residualized ROC curves, seven-by-seven specificity matrices, combination trial regressions, and healthy-donor waterfalls. These analyses verify that predicted toxicity specificity is not confounded by inhibitor promiscuity.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
DATA_DIR = HERE / "data"
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS13")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs  # noqa: E402

COL_SCP = "#D6453E"
COL_COBALT = "#2B6CB0"
COL_AMBER = "#E08A2E"
COL_TEAL = "#1F9D8B"
COL_HEP_BOUND = "#5B7C99"
COL_SLATE = "#64748B"
COL_MUTED = "#94A3B8"
COL_LIGHT = "#CBD5E1"

ORG7_META = [
    ("Skin_Rash", "Skin rash", "Keratinocyte", "Skin", COL_SCP),
    ("Diarrhea_Colitis", "Diarrhea", "Enterocyte", "Gut", COL_AMBER),
    ("Pneumonitis_ILD", "Pneumonitis", "Alveolar AT2", "AT2", COL_TEAL),
    ("Hypertension", "Hypertension", "Endothelial", "Vasc.", COL_COBALT),
    ("Hepatotoxicity", "Hepatotoxicity", "Hepatocyte", "Hep.", COL_HEP_BOUND),
    ("Myelosuppression", "Myelosupp.", "Marrow HSPC", "HSPC", COL_SLATE),
    ("Bleeding_Hemorrhage", "Hemorrhage", "Megakaryocyte", "Plt.", COL_MUTED),
]
SHORT_TOX = {k: full for k, full, *_ in ORG7_META}

# Load FigS13 tables via fs.table()
t_pcorr = fs.table("FigS5a_FAERS83_MaxTarget_PartialCorr")
t_prom = fs.table("FigS5a_FAERS83_PerDrug_Promiscuity")
t_hpa7 = fs.table("FigS5c_HPA_7x7_Matrix")
t_donor = fs.table("FigS5d_Donor_PerCellType")
t_safe = fs.table("FigS5def_Safety_Ladder")
t_combo = fs.table("FigS5ij_TKI_ICI_FDALabel")

meta: dict[str, dict] = {}


def _fisher_ci(rho: float, n: int) -> tuple[float, float]:
    r_c = max(min(float(rho), 0.999), -0.999)
    z = 0.5 * math.log((1.0 + r_c) / (1.0 - r_c))
    se = 1.0 / math.sqrt(max(int(n) - 4, 1))
    z_crit = float(stats.norm.ppf(0.975))
    return math.tanh(z - z_crit * se), math.tanh(z + z_crit * se)


_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _fmt_p(pv: float) -> str:
    if pv < 1e-3:
        exp = int(math.floor(math.log10(max(pv, 1e-99))))
        mant = pv / (10 ** exp)
        if mant >= 9.95:
            mant = 1.0
            exp += 1
        return f"{mant:.1f}×10{str(exp).translate(_SUP)}"
    return f"{pv:.3f}"


# ==============================================================================
# Panel B1 & B2: 3-Tier Preclinical Safety Model Hierarchy (explicit 6-ep vs 7-organ scope)
# + Promiscuity-Residualized ROC (4 on-target vs Hep. boundary vs Myelo/Bleed)
# ==============================================================================
b1_rows = []
for _, rw in t_safe.iterrows():
    raw_m = str(rw["model_system_en"])
    if "DepMap" in raw_m:
        fac_s = "DepMap (6)"
    elif "Human Protein Atlas" in raw_m or "155" in raw_m:
        fac_s = "HPA (7)"
    else:
        fac_s = "Atlas (7)"
    v_mrna = float(rw["mRNA_INKA_control_AUROC"])
    v_mean = float(rw["v2_INKA133k_mean_AUROC"])
    v_max = float(rw["v2_INKA133k_max_target_AUROC"])
    b1_rows.append({"facet": fac_s, "method": "mRNA", "label": "mRNA", "value": v_mrna, "color": COL_AMBER})
    b1_rows.append({"facet": fac_s, "method": "SCP2000 (mean)", "label": "SCP2000 (mean)", "value": v_mean, "color": COL_COBALT})
    b1_rows.append({"facet": fac_s, "method": "SCP2000 (max)", "label": "SCP2000 (max)", "value": v_max, "color": COL_SCP})
pd.DataFrame(b1_rows).to_csv(DATA_DIR / "B1_safety_hierarchy.tsv", sep="\t", index=False)


def _roc_pts(y_true: np.ndarray, score: np.ndarray, name: str, col: str, ls: str = "-") -> list[dict]:
    order = np.argsort(-score, kind="mergesort")
    yt = y_true[order]
    n_p = max(int(np.sum(yt == 1)), 1)
    n_n = max(int(np.sum(yt == 0)), 1)
    tps = np.concatenate([[0.0], np.cumsum(yt == 1, dtype=float) / n_p])
    fps = np.concatenate([[0.0], np.cumsum(yt == 0, dtype=float) / n_n])
    auc_v = float(np.trapezoid(tps, fps) if hasattr(np, "trapezoid") else np.trapz(tps, fps))
    idx = np.unique(np.linspace(0, len(fps) - 1, min(len(fps), 80)).astype(int))
    lbl = f"{name} ({auc_v:.2f})"
    return [{"method": lbl, "fpr": float(fps[i]), "tpr": float(tps[i]), "color": col, "ls": ls} for i in idx]


ont4_keys = ["Skin_Rash", "Diarrhea_Colitis", "Pneumonitis_ILD", "Hypertension"]
hep1_keys = ["Hepatotoxicity"]
att2_keys = ["Myelosuppression", "Bleeding_Hemorrhage"]
y_ont4 = np.concatenate([(t_prom[f"{k}_ror_rank_resid"].to_numpy(float) > 0.0).astype(int) for k in ont4_keys])
s_ont4 = np.concatenate([t_prom[f"{k}_signal_rank_resid"].to_numpy(float) for k in ont4_keys])
y_hep1 = (t_prom["Hepatotoxicity_ror_rank_resid"].to_numpy(float) > 0.0).astype(int)
s_hep1 = t_prom["Hepatotoxicity_signal_rank_resid"].to_numpy(float)
y_att2 = np.concatenate([(t_prom[f"{k}_ror_rank_resid"].to_numpy(float) > 0.0).astype(int) for k in att2_keys])
s_att2 = np.concatenate([t_prom[f"{k}_signal_rank_resid"].to_numpy(float) for k in att2_keys])

b2_rows = (
    _roc_pts(y_ont4, s_ont4, "4 on-target", COL_SCP, "-")
    + _roc_pts(y_hep1, s_hep1, "Hep. boundary", COL_HEP_BOUND, "-.")
    + _roc_pts(y_att2, s_att2, "Myelo/Bleed", COL_MUTED, "--")
)
pd.DataFrame(b2_rows).to_csv(DATA_DIR / "B2_promiscuity_roc.tsv", sep="\t", index=False)

# ==============================================================================
# Panel C1 & C2: 83-Drug x 7-Organ Promiscuity-Residualized Signal Heatmap
# + Complete 7x7 HPA Normal-Cell Specificity Matrix (Unified Hep. boundary color)
# ==============================================================================
pc_idx = t_pcorr.set_index("toxicity_key")
sig_cols7 = [f"{k}_signal_rank_resid" for k, *_ in ORG7_META]
raw_rmat = np.column_stack([t_prom[sc].to_numpy(float) for sc in sig_cols7])
rmu = np.nanmean(raw_rmat, axis=0, keepdims=True)
rsd = np.where(np.nanstd(raw_rmat, axis=0, keepdims=True) > 1e-8, np.nanstd(raw_rmat, axis=0, keepdims=True), 1.0)
z_rmat = (raw_rmat - rmu) / rsd

pk_org = np.argmax(z_rmat, axis=1)
pk_val = np.max(z_rmat, axis=1)
ord_83 = np.lexsort((-pk_val, pk_org))
prom_sorted = t_prom.iloc[ord_83].reset_index(drop=True)
z_rsorted = z_rmat[ord_83, :]
pk_org_sorted = pk_org[ord_83]
org_colors_7 = [c for *_, c in ORG7_META]


def _tier_color(tk_key: str, p_part: float) -> str:
    if tk_key == "Hepatotoxicity":
        return COL_HEP_BOUND
    return COL_SCP if p_part < 0.05 else COL_MUTED


c1_rows = []
for oi, (tk_key, _, cell_lbl, sh_lbl, mod_c) in enumerate(ORG7_META):
    max_au = float(pc_idx.loc[tk_key, "scp2000_maxtarget_auroc"])
    p_part = float(pc_idx.loc[tk_key, "scp2000_partial_two_sided_p"])
    rb_c = _tier_color(tk_key, p_part)
    for di, drw in prom_sorted.iterrows():
        n_tgt = int(drw["n_primary_targets"])
        t2_c = COL_SCP if n_tgt >= 5 else (COL_AMBER if n_tgt >= 2 else COL_LIGHT)
        c1_rows.append({
            "row": cell_lbl,
            "col": str(drw["drug_name"]),
            "value": float(z_rsorted[di, oi]),
            "module": sh_lbl,
            "module_color": mod_c,
            "score_val": float(drw["log2_n_targets"]),
            "track_1": org_colors_7[int(pk_org_sorted[di])],
            "track_2": t2_c,
            "row_bar": max_au,
            "row_bar_color": rb_c,
        })
pd.DataFrame(c1_rows).to_csv(DATA_DIR / "C1_83drugs_7organs_promiscuity.tsv", sep="\t", index=False)
meta["data/C1_83drugs_7organs_promiscuity.tsv"] = {
    "track_labels": ["Peak", "#Tgt"],
    "track_legend": [
        ["Skin", COL_SCP], ["Gut", COL_AMBER],
        ["AT2", COL_TEAL], ["Vasc.", COL_COBALT],
    ],
}

HPA7_ORDER = [
    ("Vascular_Endothelial", "Hypertension", "Endo.", "HTN", True),
    ("Platelet_Megakaryocyte", "Bleeding_Hemorrhage", "Plt.", "Bleed.", True),
    ("Hematopoietic_Progenitor", "Myelosuppression", "HSPC", "Myelo.", True),
    ("Intestinal_Epithelial", "Diarrhea_Colitis", "Gut", "Diarr.", True),
    ("Alveolar_Epithelial", "Pneumonitis_ILD", "AT2", "Pneum.", True),
    ("Epidermal_Keratinocyte", "Skin_Rash", "Skin", "Rash", True),
    ("Hepatocyte_Biliary", "Hepatotoxicity", "Hep.", "Liver", False),
]
hpa_idx = t_hpa7.set_index("normal_cell_lineage")
c2_rows = []
diag_vals7 = []
for r_lin, r_tox, r_cell, _, r_ont in HPA7_ORDER:
    diag_v = float(hpa_idx.loc[r_lin, r_tox])
    diag_vals7.append(diag_v)
    rb_c2 = COL_SCP if r_ont else COL_HEP_BOUND
    for c_lin, c_tox, _, c_sh, _ in HPA7_ORDER:
        c2_rows.append({
            "row": r_cell,
            "col": c_sh,
            "value": float(hpa_idx.loc[r_lin, c_tox]),
            "sig": 1 if (r_lin == c_lin and r_ont) else 0,
            "row_bar": diag_v,
            "row_bar_color": rb_c2,
        })
pd.DataFrame(c2_rows).to_csv(DATA_DIR / "C2_hpa_7x7_full.tsv", sep="\t", index=False)
meta["data/C2_hpa_7x7_full.tsv"] = {
    "subtitle": "HPA 7×7",
}

# ==============================================================================
# Panel D1, D2 & E: Partial Spearman rho across 7 toxicities (unified Hep. boundary tier)
# + 4-Organ 83-Drug Promiscuity-Residualized Rank Cloud
# ==============================================================================
pc_sorted = t_pcorr.sort_values("scp2000_partial_spearman_rho", ascending=False).reset_index(drop=True)
d1_rows = []
d2_rows = []
for _, rw in pc_sorted.iterrows():
    tk = str(rw["toxicity_key"])
    lbl = "Hep. boundary" if tk == "Hepatotoxicity" else SHORT_TOX.get(tk, str(rw["toxicity_label"]))
    n_d = int(rw["n_drugs"])
    r_s = float(rw["scp2000_partial_spearman_rho"])
    p_s = float(rw["scp2000_partial_two_sided_p"])
    lo_s, hi_s = _fisher_ci(r_s, n_d)
    r_m = float(rw["mrna_partial_spearman_rho"])
    col_s = _tier_color(tk, p_s)
    d1_rows.append({
        "item": lbl, "hr": r_s, "lo": lo_s, "hi": hi_s,
        "p_val": p_s, "p_text": _fmt_p(p_s), "color": col_s,
    })
    d2_rows.append({
        "item": lbl, "value": r_s, "base_value": r_m,
        "color": col_s, "base_color": COL_AMBER,
    })
pd.DataFrame(d1_rows).to_csv(DATA_DIR / "D1_partial_corr_forest.tsv", sep="\t", index=False)
pd.DataFrame(d2_rows).to_csv(DATA_DIR / "D2_partial_vs_mrna.tsv", sep="\t", index=False)

CALLOUT_DRUG_XY = {
    ("Diarrhea", "afatinib"): (-14.0, 31.0, "right"),
    ("Diarrhea", "neratinib"): (-18.0, 17.0, "right"),
    ("HTN", "axitinib"): (16.0, 46.0, "left"),
}
e_rows = []
for sig_k, ror_k, grp_nm, grp_c in [
    ("Diarrhea_Colitis_signal_rank_resid", "Diarrhea_Colitis_ror_rank_resid", "Diarrhea", COL_SCP),
    ("Skin_Rash_signal_rank_resid", "Skin_Rash_ror_rank_resid", "Rash", COL_AMBER),
    ("Pneumonitis_ILD_signal_rank_resid", "Pneumonitis_ILD_ror_rank_resid", "Lung", COL_TEAL),
    ("Hypertension_signal_rank_resid", "Hypertension_ror_rank_resid", "HTN", COL_COBALT),
]:
    for _, rw in t_prom.iterrows():
        dn = str(rw["drug_name"])
        key = (grp_nm, dn.lower())
        lbl = dn if key in CALLOUT_DRUG_XY else ""
        tx, ty, ha = CALLOUT_DRUG_XY.get(key, (np.nan, np.nan, "left"))
        e_rows.append({
            "x": float(rw[sig_k]),
            "y": float(rw[ror_k]),
            "group": grp_nm,
            "color": grp_c,
            "label": lbl,
            "tx": tx,
            "ty": ty,
            "ha": ha,
        })
e_df = pd.DataFrame(e_rows)
e_df.to_csv(DATA_DIR / "E_promiscuity_4organ_cloud.tsv", sep="\t", index=False)
rho_e, pv_e = stats.spearmanr(e_df["x"].to_numpy(float), e_df["y"].to_numpy(float))
meta["data/E_promiscuity_4organ_cloud.tsv"] = {
    "r_text": f"ρ = {rho_e:.3f}",
    "p_badge": f"P = {_fmt_p(float(pv_e))}",
}

# ==============================================================================
# Panel F & G: TKI + ICI Combination Dual-Axis Risk Percentile vs FDA Label Incidence (%)
# + Unadjusted FDA Label Incidence OLS Slopes (Unified Hep. boundary color)
# ==============================================================================
combo_sub = t_combo[t_combo["panel"] == "FigS4i_ComboNormalSC"].copy().reset_index(drop=True)
combo_sub["reg"] = combo_sub["item"].astype(str).str.split("|").str[0]
combo_sub["cell"] = combo_sub["item"].astype(str).str.split("|").str[1]
raw_m1 = combo_sub["metric_1"].to_numpy(float)
inc_m2 = combo_sub["metric_2"].to_numpy(float)
rho_combo, p_combo = stats.spearmanr(raw_m1, inc_m2)
pct_m1 = (stats.rankdata(raw_m1, method="average") - 0.5) / len(raw_m1) * 100.0

CELL_STYLE = {
    "Microvascular_Endothelial": ("Endo.", COL_SCP),
    "Colonic_Epithelial": ("Colon", COL_AMBER),
    "Hepatocyte": ("Liver", COL_HEP_BOUND),
}
CALLOUT_MAP = {
    "Axitinib + Pembrolizumab (KEYNOTE-426)|Microvascular_Endothelial": ("KN-426", 102.0, 70.0, "right"),
    "Cabozantinib + Nivolumab (CheckMate 9ER)|Colonic_Epithelial": ("CM-9ER", 24.0, 66.0, "left"),
    "Lenvatinib + Pembrolizumab (CLEAR)|Microvascular_Endothelial": ("CLEAR", 81.0, 74.0, "right"),
    "PosCtrl_Mono: Pembrolizumab Monotherapy (KEYNOTE-024)|Microvascular_Endothelial": ("Pem mono", 42.0, 9.0, "left"),
}

f_rows = []
for idx_c, rw in combo_sub.iterrows():
    it_full = str(rw["item"])
    grp_nm, grp_col = CELL_STYLE[str(rw["cell"])]
    lbl_c, tx_c, ty_c, ha_c = CALLOUT_MAP.get(it_full, ("", 0, 0, "center"))
    f_rows.append({
        "x": round(float(pct_m1[idx_c]), 2),
        "y": round(float(inc_m2[idx_c]), 1),
        "group": grp_nm,
        "color": grp_col,
        "label": lbl_c,
        "tx": tx_c,
        "ty": ty_c,
        "ha": ha_c,
    })
pd.DataFrame(f_rows).to_csv(DATA_DIR / "F_tki_ici_scatter.tsv", sep="\t", index=False)
meta["data/F_tki_ici_scatter.tsv"] = {
    "r_text": f"ρ = {rho_combo:.3f}",
    "p_badge": f"P = {p_combo:.3f}",
}

reg_sub = t_combo[t_combo["panel"] == "FigS4j_FDALabelRegression"].copy()
reg_sub = reg_sub.sort_values("metric_2", ascending=False).reset_index(drop=True)
g_rows = []
for _, rw in reg_sub.iterrows():
    tk = str(rw["item"])
    slp = float(rw["metric_2"])
    lbl_g = "Hep. boundary" if tk == "Hepatotoxicity" else SHORT_TOX.get(tk, tk)
    col_g = COL_HEP_BOUND if tk == "Hepatotoxicity" else (COL_SCP if slp > 1.5 else COL_MUTED)
    g_rows.append({
        "item": lbl_g,
        "value": slp,
        "color": col_g,
    })
pd.DataFrame(g_rows).to_csv(DATA_DIR / "G_fda_label_ols_slope.tsv", sep="\t", index=False)

# ==============================================================================
# Panel H & I: 4-Compartment 127 Healthy Cell Types Waterfall (explicit 2-atlas scope) + Ridgeline
# ==============================================================================
def _comp_style(ct_name: str) -> tuple[str, str]:
    s = str(ct_name).lower()
    if any(w in s for w in ("endothelial", "capillary", "pericyte", "vein", "artery", "vascular")):
        return "Vasc.", COL_SCP
    if any(w in s for w in ("epithelial", "acinar", "goblet", "club", "ionocyte", "ciliated", "basal", "alveolar type", "pneumocyte", "enterocyte", "duct", "secretory")):
        return "Epith.", COL_COBALT
    if any(w in s for w in ("fibroblast", "mesothelial", "smooth muscle", "stromal", "myofibroblast", "adventitial")):
        return "Stroma", COL_AMBER
    return "Immune", COL_TEAL


d_sorted = t_donor.sort_values("median_inter_donor_PredPhospho_Spearman_rho", ascending=False).reset_index(drop=True)
h_rows = []
i_rows = []
for _, rw in d_sorted.iterrows():
    atl = str(rw["atlas"])
    is_185 = ("185" in atl or "Multi" in atl or "Tabula" in atl)
    atl_grp = "185 multi-organ" if is_185 else "107 lung"
    comp_nm, comp_c = _comp_style(str(rw["cell_type"]))
    v_p = float(rw["median_inter_donor_PredPhospho_Spearman_rho"])
    v_m = float(rw["median_inter_donor_Sparse_mRNA_Spearman_rho"])
    h_rows.append({
        "item": str(rw["cell_type"]),
        "value": v_p,
        "q25": float(rw["iqr_lo_PredPhospho_rho"]),
        "q75": float(rw["iqr_hi_PredPhospho_rho"]),
        "group": comp_nm,
        "color": comp_c,
    })
    i_rows.append({"row": atl_grp, "group": "SCP2000", "value": v_p, "color": COL_SCP})
    i_rows.append({"row": atl_grp, "group": "mRNA", "value": v_m, "color": COL_AMBER})

pd.DataFrame(h_rows).to_csv(DATA_DIR / "H_127celltypes_waterfall.tsv", sep="\t", index=False)
pd.DataFrame(i_rows).to_csv(DATA_DIR / "I_donor_atlas_ridgeline.tsv", sep="\t", index=False)

med_127_m = float(t_donor["median_inter_donor_Sparse_mRNA_Spearman_rho"].median())
_, pv_127 = stats.wilcoxon(
    t_donor["median_inter_donor_PredPhospho_Spearman_rho"].to_numpy(float),
    t_donor["median_inter_donor_Sparse_mRNA_Spearman_rho"].to_numpy(float),
)
meta["data/H_127celltypes_waterfall.tsv"] = {
    "r_text": f"2-atlas mRNA med. = {med_127_m:.2f}",
    "ref_lines": [{"y": med_127_m, "label": "", "color": COL_SLATE}],
}
meta["data/I_donor_atlas_ridgeline.tsv"] = {
    "p_badge": f"P = {_fmt_p(float(pv_127))}",
}

(DATA_DIR / "PANEL_META.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
print("FigS13 prep.py complete: 11 panel TSVs + PANEL_META.json written.")
