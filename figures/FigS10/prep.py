"""Prepare Supplementary Figure 10 data tables for spatial paracrine signaling and cancer survival analyses.

Aggregates Visium paracrine distance-decay profiles, GeoMx spatial protein concordance, single-cell tumor-stroma coupling, CPTAC stress correlations, and pan-cancer Cox survival estimates with Kaplan-Meier curves into plotting TSVs and metadata. These analyses test whether predicted phosphorylation captures spatially organized intercellular signaling and independent prognostic risk.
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
from scipy import stats as _sp_stats

HERE = Path(__file__).resolve().parent
FS_ROOT = HERE.parent.parent
OUT_DIR = Path(os.environ.get("FS_OUT_DIR", "").strip() or str(HERE / "out"))
DATA_DIR = HERE / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("FS_FIG", "FigS10")
sys.path.insert(0, str(HERE.parent / "_lib"))
import fs_tokens as fs


def hx(code: str) -> str:
    return chr(35) + code


df_vis3 = fs.table("FigS14a_Visium3Slides_GAS6_AXL")
df_decay = fs.table("FigS14a_Paracrine_Distance_Decay")
df_bench = fs.table("Fig4c_Spatial_CoProf_Bench")
df_g23_all = fs.table("FigS14b_GeoMx_23Chan_Concordance")
df_c_sc = fs.table("FigS14d_62Targets_scRNA")
df_c_gmx = fs.table("FigS14e_62Targets_GeoMx4")
df_d_sc = fs.table("FigS10d_SC4259_TransCompartment")
df_d_pc2 = fs.table("FigS10d_CPTAC_PC2_StressTruth")
df_cox = fs.table("FigS14e_TCGA_PerCancer_Program_Cox")
df_hnsc = fs.table("Fig4f_TCGA_32Cancer_Cox")
df_rep = fs.table("FigS14_Solid3Cohorts_OS_Replication")
df_zprof = fs.table("FigS14f_PerKinase_CoxZ_Profiles")

COL_SCP = hx("E05A47")
COL_MRNA = hx("5B84B1")
COL_OCHRE = hx("D98A3C")
COL_GRAY = hx("94A3B8")
COL_DARK = hx("64748B")
COL_PALE = hx("CBD5E1")

SP8_IDS = [f"SP{i}" for i in range(1, 9)]

vis_sum = (
    df_vis3.groupby("cohort_id", as_index=False)
    .agg(n_spots=("axl_umi", "size"), mean_axl_z=("axl_site_ksea_z", "mean"))
)
vis_sum.to_csv(DATA_DIR / "A_visium_summary.tsv", sep="\t", index=False)
_p1 = FS_ROOT / "special/figs14_spatial/out/FigS14A_visium_paracrine.png"
_p2 = FS_ROOT / "special/figs14_spatial/out/FigS14A_paracrine_mech.png"
_s14_builder = FS_ROOT / "special/figs14_spatial/build_figs14_assets.py"
if not (_p1.is_file() and _p2.is_file()) and _s14_builder.is_file():
    subprocess.run([sys.executable, str(_s14_builder)], check=True)

a_decay_rows = []
for ax_id, grp_lbl, col_h, ls, mk in [
    ("GAS6_to_AXL", "GAS6 → AXL", COL_SCP, "-", "o"),
    ("TGFB1_to_TGFBR1", "TGFB1 → TGFBR1", COL_OCHRE, "-", "s"),
    ("FGF2_to_FGFR1", "FGF2 → FGFR1", COL_DARK, "--", "^"),
]:
    sub_d = df_decay[df_decay["axis_id"] == ax_id].sort_values("ring_index")
    for _, rw in sub_d.iterrows():
        rlbl = str(rw["ring_label"]).split(" µm")[0].strip()
        a_decay_rows.append(dict(
            group=grp_lbl, x=rlbl, mean=float(rw["mean_v2_receptor_activity_z"]),
            color=col_h, ls=ls, marker=mk, filled=1,
        ))
pd.DataFrame(a_decay_rows).to_csv(DATA_DIR / "A_paracrine_decay.tsv", sep="\t", index=False)

b1_specs = [
    ("GeoMx_GSE305267_BrainMet_pRPS6_S235_S236", "BrM\nRPS6"),
    ("HNSCC_GSE288406_Paired_Tumor_vs_TME", "HNSC\n19-Ab"),
    ("GeoMx_GSE305267_Glioma_pRPS6_S235_S236", "GBM\nRPS6"),
]
b1_rows = []
for scope_key, fac_lbl in b1_specs:
    brw = df_bench[df_bench["cohort_and_scope"] == scope_key].iloc[0]
    b1_rows.append(dict(facet=fac_lbl, method="mrna", label="Own mRNA", color=COL_MRNA, value=float(brw["own_mrna_value"])))
    b1_rows.append(dict(facet=fac_lbl, method="scp", label="SCP2000", color=COL_SCP, value=float(brw["scp2000_value"])))
pd.DataFrame(b1_rows).to_csv(DATA_DIR / "B1_geomx_auroc.tsv", sep="\t", index=False)

COH_TAG = {
    "GEO.GSE305267_BrM_Paired": "BrM",
    "GEO.GSE305267_Glioma_Paired": "GBM",
    "GEO.GSE302749_GSE302839_Endometrial_MSI": "UCEC",
}


def fmt_channel(lbl: str, cid: str) -> str:
    tag = COH_TAG[cid]
    s = (lbl.replace("p-HER2/ErbB2", "HER2").replace("ERBB2 / HER2", "HER2").replace("ERBB2/HER2", "HER2")
            .replace("p-p38 MAPK", "p38")
            .replace("p-ERK1/2 (T202/T185)", "ERK (T185)")
            .replace("p-ERK1/2 (T202/Y204)", "ERK (T202)")
            .replace("p-p90RSK", "RSK1")
            .replace("p-PRAS40", "PRAS40"))
    if s.startswith("p-"):
        s = s[2:]
    if "(" in s:
        base, rest = s.split("(", 1)
        site_short = rest.rstrip(")").split("/")[0]
        s = f"{base.strip()} {site_short}"
    return f"{tag} {s}"


df_g23 = df_g23_all[
    ~df_g23_all["model_readout_type"].astype(str).isin(["RNA", "Parent_mRNA"])
].copy()
df_g23 = df_g23.sort_values("bivariate_morans_i_model", ascending=False).reset_index(drop=True)
b2_rows = []
for _, rw in df_g23.iterrows():
    cid = str(rw["cohort_id"])
    b2_rows.append(dict(
        item=fmt_channel(str(rw["channel_label"]), cid),
        value=round(float(rw["bivariate_morans_i_model"]), 4),
        base_value=round(float(rw["bivariate_morans_i_own_mrna"]), 4),
        color=COL_SCP,
        base_color=COL_MRNA,
        size=19.0,
    ))
pd.DataFrame(b2_rows).to_csv(DATA_DIR / "B2_geomx_morans.tsv", sep="\t", index=False)

df_c62 = df_c_gmx.merge(df_c_sc, on="target_kinase")
CALL_C = {"ERBB2": (0.68, 0.90, "right"), "KDR": (0.10, 0.58, "left")}
c1_rows = []
for _, rw in df_c62.iterrows():
    cat = str(rw["attribution_category"])
    if "Discordant" in cat:
        grp, col_k = "Mixed", COL_MRNA
    elif "Malignant" in cat:
        grp, col_k = "Tumor", COL_SCP
    else:
        grp, col_k = "Stroma", COL_DARK
    kn = str(rw["target_kinase"])
    lbl, tx, ty, ha = ("", np.nan, np.nan, "left")
    if kn in CALL_C:
        lbl = kn
        tx, ty, ha = CALL_C[kn]
    c1_rows.append(dict(
        x=float(rw["mean_cohort_auroc_predicted_activity_tumor_vs_stroma"]),
        y=float(rw["geomx_mean_auroc_predicted_activity_tumor_vs_stroma"]),
        group=grp, color=col_k, label=lbl, tx=tx, ty=ty, ha=ha,
    ))
pd.DataFrame(c1_rows).to_csv(DATA_DIR / "C_comp_scatter.tsv", sep="\t", index=False)

top_gain = df_c62.sort_values("geomx_delta_auroc_activity_minus_mrna", ascending=False).head(9)
c2_rows = []
for _, rw in top_gain.iterrows():
    c2_rows.append(dict(
        item=str(rw["target_kinase"]),
        value=float(rw["geomx_mean_auroc_predicted_activity_tumor_vs_stroma"]),
        base_value=float(rw["geomx_mean_auroc_mrna_tumor_vs_stroma"]),
        color=COL_SCP, base_color=COL_MRNA, size=19.0,
    ))
pd.DataFrame(c2_rows).to_csv(DATA_DIR / "C_comp_gains.tsv", sep="\t", index=False)

SC_PAIR_SPECS = [
    ("Malignant:Stress <-> TNK:TCR_IFN", "Mal. Stress ↔ T/NK"),
    ("Malignant:Stress <-> Myeloid:TCR_IFN", "Mal. Stress ↔ Myel."),
    ("Malignant:CMS <-> TNK:TCR_IFN", "Mal. CMS ↔ T/NK"),
    ("Malignant:CMS <-> Myeloid:TCR_IFN", "Mal. CMS ↔ Myel."),
    ("CAF_Stroma:Mechano <-> TNK:TCR_IFN", "CAF Mech. ↔ T/NK"),
    ("Malignant:Mechano <-> CAF_Stroma:Mechano", "Mal. Mech. ↔ CAF"),
    ("CAF_Stroma:Mechano <-> Endothelial:Mechano", "CAF Mech. ↔ Endo."),
]
sc_idx = df_d_sc.set_index("pair")
d1_rows = []
for pair_k, pair_lbl in SC_PAIR_SPECS:
    rw = sc_idx.loc[pair_k]
    d1_rows.append(dict(
        item=pair_lbl,
        value=round(float(rw["scp_stoich_r"]), 4),
        base_value=round(float(rw["mrna_r"]), 4),
        color=COL_SCP,
        base_color=COL_MRNA,
        size=19.0,
    ))
pd.DataFrame(d1_rows).to_csv(DATA_DIR / "D1_sc4259_coupling.tsv", sep="\t", index=False)
_p_d1_stress = float(sc_idx.loc["Malignant:Stress <-> TNK:TCR_IFN", "scp_stoich_p"])

d2_rows = []
_pc2_cols = {"SCP D_sh": ("scp", COL_SCP), "Sub. mRNA": ("mrna", COL_MRNA), "MS Prot.": ("prot", COL_DARK)}
for _, rw in df_d_pc2.iterrows():
    lbl_m = str(rw["label"])
    m_key, m_col = _pc2_cols[lbl_m]
    d2_rows.append(dict(
        facet="CPTAC PC2\n(n = 1,187)",
        method=m_key,
        label=lbl_m,
        value=round(float(rw["cptac_ms_r"]), 3),
        color=m_col,
    ))
pd.DataFrame(d2_rows).to_csv(DATA_DIR / "D2_cptac_pc2_truth.tsv", sep="\t", index=False)

cox_os = df_cox[df_cox["endpoint"] == "OS"].copy()
top11_canc = (
    cox_os.groupby("cancer_code")["lrt_p_beyond_clin_mrna_f0"]
    .min().sort_values().head(11).index.tolist()
)
e1_rows = []
for sp in SP8_IDS:
    sub_c = cox_os[cox_os["program_id"] == sp].set_index("cancer_code")
    for cc in top11_canc:
        rw_c = sub_c.loc[cc]
        if isinstance(rw_c, pd.DataFrame):
            rw_c = rw_c.iloc[0]
        l2hr = float(np.clip(math.log2(max(float(rw_c["joint_hr_per_cond_sd"]), 0.125)), -0.95, 0.95))
        is_sig = 1 if float(rw_c["lrt_p_beyond_clin_mrna_f0"]) < 0.05 else 0
        e1_rows.append(dict(row=sp, col=cc, value=l2hr, sig=is_sig))
pd.DataFrame(e1_rows).to_csv(DATA_DIR / "E_tcga_sp8_cox.tsv", sep="\t", index=False)

def _km_ci(times: np.ndarray, events: np.ndarray) -> pd.DataFrame:
    order = np.argsort(times)
    t_s, e_s = times[order], events[order]
    ut = np.unique(t_s)
    t_init, s_init = 0.0, 1.0
    pts = [dict(time=t_init, surv=s_init, lo=s_init, hi=s_init, censor=False, n_risk=int(len(t_s)))]
    surv, gw_sum = s_init, t_init
    for ti in ut:
        at_risk = int(np.sum(t_s >= ti))
        d_i = int(np.sum((t_s == ti) & (e_s == 1)))
        c_i = int(np.sum((t_s == ti) & (e_s == 0)))
        if at_risk > 0 and d_i > 0:
            surv *= (1.0 - d_i / float(at_risk))
            if at_risk > d_i:
                gw_sum += d_i / float(at_risk * (at_risk - d_i))
        se = surv * math.sqrt(max(gw_sum, 0.0))
        pts.append(dict(time=float(ti), surv=float(surv),
                        lo=max(0.0, min(1.0, surv - 1.96 * se)),
                        hi=max(0.0, min(1.0, surv + 1.96 * se)),
                        censor=bool(c_i > 0 and d_i == 0), n_risk=at_risk))
    return pd.DataFrame(pts)


def _lr_pval(t1: np.ndarray, e1: np.ndarray, t2: np.ndarray, e2: np.ndarray) -> float:
    t = np.concatenate([t1, t2])
    e = np.concatenate([e1, e2])
    g = np.concatenate([np.ones(len(t1)), np.zeros(len(t2))])
    ut = np.unique(t[e == 1])
    o1 = e1_exp = var_s = 0.0
    for ti in ut:
        r = t >= ti
        nr = int(r.sum())
        if nr <= 1:
            continue
        n1 = int((r & (g == 1)).sum())
        d = int(((t == ti) & (e == 1)).sum())
        d1 = int(((t == ti) & (e == 1) & (g == 1)).sum())
        o1 += d1
        e1_exp += d * (n1 / float(nr))
        var_s += (n1 * (nr - n1) * d * (nr - d)) / float(nr * nr * (nr - 1))
    return float(_sp_stats.chi2.sf(((o1 - e1_exp) ** 2) / max(var_s, 1e-12), df=1))


_m_hi = df_hnsc["same_stage_high_activity_group"].astype(int) == 1
_t_hi, _e_hi = df_hnsc.loc[_m_hi, "time_months"].to_numpy(float), df_hnsc.loc[_m_hi, "event"].to_numpy(int)
_t_lo, _e_lo = df_hnsc.loc[~_m_hi, "time_months"].to_numpy(float), df_hnsc.loc[~_m_hi, "event"].to_numpy(int)
_p_hnsc = _lr_pval(_t_hi, _e_hi, _t_lo, _e_lo)
_km_lo = _km_ci(_t_lo, _e_lo)
_km_lo["group"] = "Low"
_km_lo["color"] = COL_MRNA
_km_hi = _km_ci(_t_hi, _e_hi)
_km_hi["group"] = "High"
_km_hi["color"] = COL_SCP
pd.concat([_km_lo, _km_hi], ignore_index=True).to_csv(DATA_DIR / "E2_hnsc_km.tsv", sep="\t", index=False)

REP_META = [
    ("Glioma_GBM_LGG", "F1_cgga_glioma.tsv", {"MAPK6": (1.6, 13.4, "left"), "PDPK1": (-10.0, -3.8, "left")}),
    ("Bladder_BLCA", "F2_imvigor_bladder.tsv", {"SGK1": (0.45, 2.95, "left"), "CAMK2G": (0.55, -2.95, "left")}),
    ("Breast_BRCA", "F3_scanb_breast.tsv", {"CDK6": (-2.35, 4.40, "left"), "PDK2": (0.55, -8.10, "left")}),
]
rep_idx = df_rep.set_index("cancer")
for c_key, fname, calls in REP_META:
    sub_z = df_zprof[df_zprof["cancer"] == c_key].dropna(subset=["z_disc_Y", "z_rep_Y"])
    f_rows = []
    for _, rw in sub_z.iterrows():
        kn = str(rw["kinase"])
        lbl, tx, ty, ha = ("", np.nan, np.nan, "left")
        if kn in calls:
            lbl = kn
            tx, ty, ha = calls[kn]
        f_rows.append(dict(
            x=float(rw["z_disc_Y"]), y=float(rw["z_rep_Y"]),
            group="Kinases", color=COL_SCP,
            r_cohort=float(rep_idx.loc[c_key, "r_091c6ea2_Y"]),
            p_cohort=float(rep_idx.loc[c_key, "perm_p_091c6ea2_Y"]),
            label=lbl, tx=tx, ty=ty, ha=ha,
        ))
    pd.DataFrame(f_rows).to_csv(DATA_DIR / fname, sep="\t", index=False)


def _fmt_p_spaced(p: float) -> str:
    if p <= 0 or not np.isfinite(p):
        return "P < 10⁻³⁰⁰"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    sup = str(exp).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"P = {mant:.1f} × 10{sup}"


_pc_p = float(_sp_stats.pearsonr(
    df_c62["mean_cohort_auroc_predicted_activity_tumor_vs_stroma"].to_numpy(float),
    df_c62["geomx_mean_auroc_predicted_activity_tumor_vs_stroma"].to_numpy(float),
).pvalue)

_f_meta_specs = [
    ("Glioma_GBM_LGG", "data/F1_cgga_glioma.tsv", "CGGA Glioma", True),
    ("Bladder_BLCA", "data/F2_imvigor_bladder.tsv", "IMvigor210 Bladder", False),
    ("Breast_BRCA", "data/F3_scanb_breast.tsv", "SCAN-B Breast", False),
]
_rho_c = float(_sp_stats.spearmanr(
    df_c62["mean_cohort_auroc_predicted_activity_tumor_vs_stroma"].to_numpy(float),
    df_c62["geomx_mean_auroc_predicted_activity_tumor_vs_stroma"].to_numpy(float),
).statistic)
_pm14 = {
    "data/C_comp_scatter.tsv": {"r_text": f"ρ = {_rho_c:.3f}", "p_badge": _fmt_p_spaced(_pc_p)},
    "data/D1_sc4259_coupling.tsv": {"p_badge": _fmt_p_spaced(_p_d1_stress)},
    "data/E2_hnsc_km.tsv": {"subtitle": "HNSC Eco2", "p_badge": f"P = {_p_hnsc:.1e}"},
}
for _ck, _fn, _title_lbl, _show_p in _f_meta_specs:
    _r_row = rep_idx.loc[_ck]
    _r_y = float(_r_row["r_091c6ea2_Y"])
    _r_d = float(_r_row["r_091c6ea2_D"])
    _rt_str = f"r = {_r_y:.3f} (D = {_r_d:.3f})" if _ck == "Breast_BRCA" else f"r = {_r_y:.3f}"
    _entry = {
        "subtitle": f"{_title_lbl} (n = {int(_r_row['n_rep']):,})",
        "r_text": _rt_str,
    }
    if _show_p:
        _entry["p_badge"] = _fmt_p_spaced(float(_r_row["perm_p_091c6ea2_Y"]))
    _pm14[_fn] = _entry

(DATA_DIR / "PANEL_META.json").write_text(_json.dumps(_pm14, ensure_ascii=False, indent=2), encoding="utf-8")
fs.write_used_tables(str(OUT_DIR))
