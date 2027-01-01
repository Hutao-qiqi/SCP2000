#!/usr/bin/env python3
"""Updates ICON7 summary tables by adding VEGFR receptor phosphorylation alongside kinase activity readouts, and renders publication figures for ovarian bevacizumab replication and unified VEGFR-guided clinical trial treatment selection. Generates vector PDF and raster PNG plots with standardized biological terminology for reproducible cross-trial visualization of anti-angiogenic treatment benefit."""
from __future__ import annotations
import os

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
EXP_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
FIG_DIR = EXP_DIR / "figures"
TBL_DIR = EXP_DIR / "tables"
CACHE_DIR = EXP_DIR / "_work_cache"

_SHARED_DIR = str(Path(__file__).resolve().parents[3] / "_shared")
if _SHARED_DIR not in sys.path:
    sys.path.insert(0, _SHARED_DIR)
from fast_stratified_cox import fit_stratified_cox_fast

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_km_pair(ax, df: pd.DataFrame, time_col: str, event_col: str, arm_col: str,
                 exp_arm, ctrl_arm, exp_label: str, ctrl_label: str,
                 title: str, subtitle_stats: str, xmax: float = 36.0):
    c_exp = "#1d4ed8"
    c_ctrl = "#dc2626"
    kmf = KaplanMeierFitter()
    for arm_val, lbl, col, ls in [(exp_arm, exp_label, c_exp, "-"), (ctrl_arm, ctrl_label, c_ctrl, "--")]:
        sub = df[df[arm_col] == arm_val].dropna(subset=[time_col, event_col])
        kmf.fit(sub[time_col], sub[event_col])
        t = kmf.survival_function_.index.to_numpy()
        s = kmf.survival_function_.iloc[:, 0].to_numpy() * 100.0
        ci_lo = kmf.confidence_interval_.iloc[:, 0].to_numpy() * 100.0
        ci_hi = kmf.confidence_interval_.iloc[:, 1].to_numpy() * 100.0
        med_str = f"{kmf.median_survival_time_:.1f} mo" if math.isfinite(kmf.median_survival_time_) else "NR"
        ax.step(t, s, where="post", color=col, lw=2.0, ls=ls, label=f"{lbl} (n={len(sub)}, {med_str})")
        ax.fill_between(t, ci_lo, ci_hi, step="post", color=col, alpha=0.11, lw=0)
    ax.axhline(50.0, color="#94a3b8", lw=0.8, ls=":")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 103)
    ax.set_xlabel("Months from Randomization")
    ax.set_ylabel("Progression-Free Survival (%)")
    ax.set_title(title, pad=5)
    ax.text(0.98, 0.96, subtitle_stats, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.3, bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1", lw=0.8))
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#e2e8f0")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    icon = pd.read_csv(CACHE_DIR / "icon7_380_replication_scores.tsv", sep="\t")
    jav = pd.read_csv(CACHE_DIR / "javelin_726_replication_scores.tsv", sep="\t")
    imm = pd.read_csv(CACHE_DIR / "immotion150_263_replication_scores.tsv", sep="\t")

    # Add Y_total_133113 KDR/FLT1 receptor phosphorylation rows cleanly into TABLE5A
    df_t5a = pd.read_csv(TBL_DIR / "TABLE5A_ICON7_OVARIAN_BEVACIZUMAB_REPLICATION.tsv", sep="\t")
    _bm = df_t5a["biomarker"].astype(str)
    df_t5a = df_t5a[
        ~_bm.str.contains("Y_total, 50% Median Cut", regex=False)
        & ~_bm.str.contains("KDR/FLT1 Receptor Phosphorylation (133k Catalogue", regex=False)
    ].copy()
    extra_rows = []
    for cohort_label, m_sub in [
        ("ICON7 All Randomized Tumors (n=380)", np.ones(len(icon), dtype=bool)),
        ("ICON7 Primary Manuscript Subtype Cohort (n=359, Kommoss 2017)", (icon["manuscript_analysis359"] == 1).to_numpy()),
    ]:
        for ep_label, t_col, e_col in [("PFS", "pfs_months", "pfs_event"), ("OS", "os_months", "os_event")]:
            t_v = icon.loc[m_sub, t_col].to_numpy(float)
            e_v = icon.loc[m_sub, e_col].to_numpy(int)
            a_v = icon.loc[m_sub, "bevacizumab_arm"].to_numpy(float)
            sc = icon.loc[m_sub, "VEGFR_PredPhospho_133k"].to_numpy(float)
            cut = float(np.median(sc))
            g1 = sc < cut
            g2 = ~g1
            s_dir = (-sc) / np.std(sc, ddof=1)
            mi = fit_stratified_cox_fast(t_v, e_v, np.column_stack([a_v, s_dir, s_dir * a_v]), compute_cindex=True)
            mb = fit_stratified_cox_fast(t_v, e_v, np.column_stack([a_v, g1.astype(float), g1.astype(float) * a_v]), compute_cindex=False)

            cov_age = icon.loc[m_sub, "age"].fillna(icon["age"].median()).to_numpy(float)
            cov_stage = icon.loc[m_sub, "figo_stage"].isin(["III", "IV"]).to_numpy(float)
            cov_sub = (icon.loc[m_sub, "debulking_status"] == "SUB-OPTIMAL").to_numpy(float)
            cov_m = np.column_stack([(cov_age - cov_age.mean()) / cov_age.std(), cov_stage, cov_sub])
            mia = fit_stratified_cox_fast(t_v, e_v, np.column_stack([a_v, s_dir, s_dir * a_v, cov_m]), compute_cindex=False)
            mba = fit_stratified_cox_fast(t_v, e_v, np.column_stack([a_v, g1.astype(float), g1.astype(float) * a_v, cov_m]), compute_cindex=False)

            def grp_stats(gm):
                tg, eg, ag = t_v[gm], e_v[gm], a_v[gm]
                m1 = float(KaplanMeierFitter().fit(tg[ag == 1], eg[ag == 1]).median_survival_time_)
                m0 = float(KaplanMeierFitter().fit(tg[ag == 0], eg[ag == 0]).median_survival_time_)
                lp = float(logrank_test(tg[ag == 1], tg[ag == 0], event_observed_A=eg[ag == 1], event_observed_B=eg[ag == 0]).p_value)
                cs = fit_stratified_cox_fast(tg, eg, ag[:, None], compute_cindex=False)
                b, se = float(cs["beta"][0]), float(cs["se"][0])
                return len(tg), round(m1, 2), round(m0, 2), round(m1 - m0, 2) if (math.isfinite(m1) and math.isfinite(m0)) else np.nan, round(math.exp(b), 4), round(math.exp(b - 1.96 * se), 4), round(math.exp(b + 1.96 * se), 4), lp

            n1, m1_1, m0_1, gn1, hr1, lo1, hi1, lp1 = grp_stats(g1)
            n2, m1_2, m0_2, gn2, hr2, lo2, hi2, lp2 = grp_stats(g2)
            extra_rows.append({
                "cohort_scope": cohort_label,
                "endpoint": ep_label,
                "biomarker": "v2 Predicted KDR/FLT1 Receptor Phosphorylation (133k Catalogue, 50% Median Cut)",
                "cutpoint_rule": "50pct_Median_Locked",
                "cutpoint_value": round(cut, 5),
                "bev_benefit_group_label": "Low Predicted KDR/FLT1 Phosphorylation (<Median)",
                "bev_benefit_n": n1,
                "bev_benefit_med_bev_mo": m1_1,
                "bev_benefit_med_chemo_mo": m0_1,
                "bev_benefit_gain_mo": gn1,
                "bev_benefit_hr": hr1,
                "bev_benefit_ci95_lo": lo1,
                "bev_benefit_ci95_hi": hi1,
                "bev_benefit_logrank_p": lp1,
                "other_group_label": "High Predicted KDR/FLT1 Phosphorylation (>=Median)",
                "other_n": n2,
                "other_med_bev_mo": m1_2,
                "other_med_chemo_mo": m0_2,
                "other_gain_mo": gn2,
                "other_hr": hr2,
                "other_ci95_lo": lo2,
                "other_ci95_hi": hi2,
                "other_logrank_p": lp2,
                "continuous_regimen_diff_hr": round(math.exp(float(mi["beta"][2])), 4),
                "continuous_regimen_diff_p": float(mi["p"][2]),
                "group_regimen_diff_p": float(mb["p"][2]),
                "clin_adj_cont_regimen_diff_p": float(mia["p"][2]),
                "clin_adj_group_regimen_diff_p": float(mba["p"][2]),
                "model_c_index": round(float(mi["c_index"]), 4),
            })

    df_t5a_final = pd.concat([df_t5a, pd.DataFrame(extra_rows)], ignore_index=True)
    df_t5a_final.to_csv(TBL_DIR / "TABLE5A_ICON7_OVARIAN_BEVACIZUMAB_REPLICATION.tsv", sep="\t", index=False)

    # -------------------------------------------------------------------------
    # Dedicated ICON7 4-Panel Figure: FIG_ICON7_Ovarian_Bevacizumab_Replication.{pdf,png}
    # -------------------------------------------------------------------------
    fig_ic = plt.figure(figsize=(14.4, 9.6), dpi=300)
    gs_ic = gridspec.GridSpec(2, 2, figure=fig_ic, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.28)

    cut_y133 = float(icon["VEGFR_PredPhospho_133k"].median())
    ic_low = icon[icon["VEGFR_PredPhospho_133k"] < cut_y133]
    ic_high = icon[icon["VEGFR_PredPhospho_133k"] >= cut_y133]

    def _km_stat_str(df_s: pd.DataFrame, t_col: str, e_col: str, a_col: str, e_val, c_val) -> str:
        s1 = df_s[df_s[a_col] == e_val].dropna(subset=[t_col, e_col])
        s0 = df_s[df_s[a_col] == c_val].dropna(subset=[t_col, e_col])
        m1 = float(KaplanMeierFitter().fit(s1[t_col], s1[e_col]).median_survival_time_)
        m0 = float(KaplanMeierFitter().fit(s0[t_col], s0[e_col]).median_survival_time_)
        lp = float(logrank_test(s1[t_col], s0[t_col], event_observed_A=s1[e_col], event_observed_B=s0[e_col]).p_value)
        cs = fit_stratified_cox_fast(
            np.concatenate([s1[t_col].to_numpy(float), s0[t_col].to_numpy(float)]),
            np.concatenate([s1[e_col].to_numpy(int), s0[e_col].to_numpy(int)]),
            np.concatenate([np.ones(len(s1)), np.zeros(len(s0))])[:, None],
            compute_cindex=False,
        )
        b, se = float(cs["beta"][0]), float(cs["se"][0])
        hr, lo, hi = math.exp(b), math.exp(b - 1.96 * se), math.exp(b + 1.96 * se)
        gain = f" ({m1 - m0:+.1f} mo)" if (math.isfinite(m1) and math.isfinite(m0)) else ""
        return f"{m1:.1f} vs {m0:.1f} mo{gain}\nHR = {hr:.2f} ({lo:.2f}-{hi:.2f})\nLog-rank p = {lp:.3g}"

    ax_i1 = fig_ic.add_subplot(gs_ic[0, 0])
    plot_km_pair(
        ax_i1, ic_low, "pfs_months", "pfs_event", "treatment",
        "bevacizumab", "standard", "Bevacizumab + Chemo", "Chemo Alone",
        f"A. ICON7 Ovarian Cancer: Low Predicted KDR/FLT1 Phosphorylation\n(Hypoxic / Avascular Group Needs Bevacizumab, n={len(ic_low)})",
        _km_stat_str(ic_low, "pfs_months", "pfs_event", "treatment", "bevacizumab", "standard"), xmax=38
    )

    ax_i2 = fig_ic.add_subplot(gs_ic[0, 1])
    plot_km_pair(
        ax_i2, ic_high, "pfs_months", "pfs_event", "treatment",
        "bevacizumab", "standard", "Bevacizumab + Chemo", "Chemo Alone",
        f"B. ICON7 Ovarian Cancer: High Predicted KDR/FLT1 Phosphorylation\n(No Significant Incremental Benefit Over Chemo Alone, n={len(ic_high)})",
        _km_stat_str(ic_high, "pfs_months", "pfs_event", "treatment", "bevacizumab", "standard"), xmax=38
    )

    ax_i3 = fig_ic.add_subplot(gs_ic[1, 0])
    ic_forest = []
    _t5a_pfs = df_t5a_final[df_t5a_final["endpoint"] == "PFS"]
    _t5a_pfs_all = _t5a_pfs[_t5a_pfs["cohort_scope"].astype(str).str.contains("All", regex=False)]
    _icon7_panel_c_patterns = [
        "KDR/FLT1 Receptor Phosphorylation (133k Catalogue",
        "KDR/FLT1/TEK Kinase Activity (JAVELIN Locked Formula",
        "Matched KDR/FLT1/TEK mRNA Expression",
        "Motzer 26-Gene Angiogenesis mRNA Signature",
        "ICON7 Published Subtype: Proliferative vs Other 3 Subtypes",
        "ICON7 Published Subtypes: Proliferative + Mesenchymal",
    ]
    for _pat in _icon7_panel_c_patterns:
        _hit = _t5a_pfs_all[_t5a_pfs_all["biomarker"].astype(str).str.contains(_pat, regex=False)].head(1)
        for _, rr in _hit.iterrows():
            cs_lbl = "All" if "All" in str(rr["cohort_scope"]) else "Primary"
            bm_s = str(rr["biomarker"])
            if pd.notna(rr["bev_benefit_hr"]) and pd.notna(rr["bev_benefit_ci95_lo"]) and pd.notna(rr["bev_benefit_ci95_hi"]):
                ic_forest.append((
                    f"{rr['bev_benefit_group_label']} ({cs_lbl}, n={int(rr['bev_benefit_n'])})",
                    float(rr["bev_benefit_hr"]), float(rr["bev_benefit_ci95_lo"]), float(rr["bev_benefit_ci95_hi"]),
                    f"{float(rr['bev_benefit_med_bev_mo']):.1f} vs {float(rr['bev_benefit_med_chemo_mo']):.1f} mo, p={float(rr['bev_benefit_logrank_p']):.3g}",
                    "#1d4ed8" if "v2" in bm_s else "#0f766e",
                ))
            if pd.notna(rr["other_hr"]) and pd.notna(rr["other_ci95_lo"]) and pd.notna(rr["other_ci95_hi"]):
                ic_forest.append((
                    f"{rr['other_group_label']} ({cs_lbl}, n={int(rr['other_n'])})",
                    float(rr["other_hr"]), float(rr["other_ci95_lo"]), float(rr["other_ci95_hi"]),
                    f"{float(rr['other_med_bev_mo']):.1f} vs {float(rr['other_med_chemo_mo']):.1f} mo, p={float(rr['other_logrank_p']):.3g}",
                    "#94a3b8",
                ))
    ic_forest = ic_forest[::-1]
    yi3 = np.arange(len(ic_forest))
    ax_i3.axvline(1.0, color="#334155", lw=1.0, ls="--")
    for yi, (lbl, hr, lo, hi, txt, col) in zip(yi3, ic_forest):
        ax_i3.errorbar(hr, yi, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3, markersize=5.5)
        ax_i3.text(1.52, yi, f"HR {hr:.2f} ({txt})", va="center", ha="left", fontsize=7.1, color="#0f172a")
    ax_i3.set_yticks(yi3)
    ax_i3.set_yticklabels([x[0] for x in ic_forest], fontsize=7.4)
    ax_i3.set_xscale("log")
    ax_i3.set_xlim(0.28, 4.8)
    ax_i3.set_xticks([0.3, 0.5, 0.7, 1.0, 1.5])
    ax_i3.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_i3.set_xlabel("PFS Hazard Ratio: Bevacizumab + Chemo vs Chemo Alone (95% CI)")
    ax_i3.set_title("C. ICON7 Subgroup Comparison: SCP2000 Signaling vs mRNA & Published Subtypes", pad=6)

    ax_i4 = fig_ic.add_subplot(gs_ic[1, 1])
    sub_pfs = pd.read_csv(TBL_DIR / "TABLE5B_ICON7_PUBLISHED_4SUBTYPES_BREAKDOWN.tsv", sep="\t")
    sub_380 = sub_pfs[(sub_pfs["cohort_scope"] == "ICON7 All Randomized Tumors (n=380)") & (sub_pfs["endpoint"] == "PFS")].reset_index(drop=True)
    x4 = np.arange(len(sub_380))
    w4 = 0.35
    ax_i4.bar(x4 - w4/2, sub_380["median_bevacizumab_months"], width=w4, color="#1d4ed8", label="Bevacizumab + Chemo")
    ax_i4.bar(x4 + w4/2, sub_380["median_chemo_alone_months"], width=w4, color="#cbd5e1", edgecolor="#64748b", lw=0.7, label="Standard Chemo Alone")
    for xi, (_, r4) in enumerate(sub_380.iterrows()):
        ax_i4.text(xi - w4/2, r4["median_bevacizumab_months"] + 0.6, f"{r4['median_bevacizumab_months']:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1e3a8a")
        ax_i4.text(xi + w4/2, r4["median_chemo_alone_months"] + 0.6, f"{r4['median_chemo_alone_months']:.1f}", ha="center", va="bottom", fontsize=7.4, color="#475569")
        ax_i4.text(xi, max(r4["median_bevacizumab_months"], r4["median_chemo_alone_months"]) + 3.0,
                   f"HR={r4['hr_bevacizumab_vs_chemo']:.2f}\np={r4['logrank_p']:.3g}", ha="center", va="bottom", fontsize=6.9)
    ax_i4.set_xticks(x4)
    ax_i4.set_xticklabels([f"{s.capitalize()}\n(n={n})" for s, n in zip(sub_380["icon7_molecular_subtype"], sub_380["n_total"])], fontsize=7.6)
    ax_i4.set_ylim(0, 30)
    ax_i4.set_ylabel("Median Progression-Free Survival (Months)")
    ax_i4.set_title("D. ICON7 Published 4 Molecular Subtypes (Kommoss et al. 2017)", pad=6)
    ax_i4.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    fig_ic.suptitle("Cross-Cancer Replication in Ovarian Cancer: ICON7 Phase III Trial (GEO GSE140082, n=380)", fontsize=11.5, fontweight="bold", y=0.985)
    fig_ic.savefig(FIG_DIR / "FIG_ICON7_Ovarian_Bevacizumab_Replication.pdf", bbox_inches="tight")
    fig_ic.savefig(FIG_DIR / "FIG_ICON7_Ovarian_Bevacizumab_Replication.png", dpi=300, bbox_inches="tight")
    plt.close(fig_ic)

    # -------------------------------------------------------------------------
    # Update Unified Multi-Trial Main Figure (JAVELIN + IMmotion150 + ICON7 + CheckMate 025 + TCGA)
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(16.0, 11.2), dpi=300)
    gs = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[1.0, 1.15], hspace=0.40, wspace=0.33)

    cut_jav = float(jav["VEGFR_PredActivity_Tumor"].median())
    jav_lo = jav[jav["VEGFR_PredActivity_Tumor"] < cut_jav]
    jav_hi = jav[jav["VEGFR_PredActivity_Tumor"] >= cut_jav]
    plot_km_pair(fig.add_subplot(gs[0, 0]), jav_lo, "pfs_months", "pfs_event", "arm_label",
                 "Avelumab+Axitinib", "Sunitinib", "Avelumab + Axitinib", "Sunitinib Alone",
                 f"A1. JAVELIN Renal 101 (RCC): Low VEGFR\n(Needs Combination, n={len(jav_lo)})",
                 _km_stat_str(jav_lo, "pfs_months", "pfs_event", "arm_label", "Avelumab+Axitinib", "Sunitinib"), xmax=25)
    plot_km_pair(fig.add_subplot(gs[0, 1]), jav_hi, "pfs_months", "pfs_event", "arm_label",
                 "Avelumab+Axitinib", "Sunitinib", "Avelumab + Axitinib", "Sunitinib Alone",
                 f"A2. JAVELIN Renal 101 (RCC): High VEGFR\n(Sunitinib Sufficient, n={len(jav_hi)})",
                 _km_stat_str(jav_hi, "pfs_months", "pfs_event", "arm_label", "Avelumab+Axitinib", "Sunitinib"), xmax=25)

    plot_km_pair(fig.add_subplot(gs[0, 2]), ic_low, "pfs_months", "pfs_event", "treatment",
                 "bevacizumab", "standard", "Bevacizumab + Chemo", "Chemo Alone",
                 f"B1. ICON7 (Ovarian): Low KDR/FLT1 Phospho\n(Needs Bevacizumab, n={len(ic_low)})",
                 _km_stat_str(ic_low, "pfs_months", "pfs_event", "treatment", "bevacizumab", "standard"), xmax=36)
    plot_km_pair(fig.add_subplot(gs[0, 3]), ic_high, "pfs_months", "pfs_event", "treatment",
                 "bevacizumab", "standard", "Bevacizumab + Chemo", "Chemo Alone",
                 f"B2. ICON7 (Ovarian): High KDR/FLT1 Phospho\n(Chemo Alone Sufficient, n={len(ic_high)})",
                 _km_stat_str(ic_high, "pfs_months", "pfs_event", "treatment", "bevacizumab", "standard"), xmax=36)

    ax_f = fig.add_subplot(gs[1, 0:2])
    df_t1a = pd.read_csv(TBL_DIR / "TABLE1A_CLINICAL_TRIALS_REGIMEN_SELECTION_REPLICATION.tsv", sep="\t")
    df_t3 = pd.read_csv(TBL_DIR / "TABLE3_POOLED_CLINICAL_COHORTS_META_ANALYSIS.tsv", sep="\t")
    forest_items = []
    t1a_primary = df_t1a if "stratification" not in df_t1a.columns else df_t1a[df_t1a["stratification"] != "trial_stratified"]
    def _fmt_med_pair(m1_val, m0_val):
        if pd.isna(m1_val) or pd.isna(m0_val):
            return "stratified"
        s1 = f"{float(m1_val):.1f}" if math.isfinite(float(m1_val)) else "NR"
        s0 = f"{float(m0_val):.1f}" if math.isfinite(float(m0_val)) else "NR"
        return f"{s1} vs {s0} mo"
    _HIGHER_FAVORS_EXP_BIOMARKERS = {
        "TCR_Kinase_PredActivity",
        "IMmotion_Teff5",
        "ImmInf_minus_VEGFR_PredActivity",
    }
    for _, rr in t1a_primary[(t1a_primary["cutpoint_rule"] == "Cohort_50pct_Median") & (t1a_primary["biomarker_key"].isin(["VEGFR_PredActivity_Bulk", "VEGFR_PredActivity_Tumor", "TCR_Kinase_PredActivity"]))].iterrows():
        if "combo_preferred_stratum_direction" in rr.index and pd.notna(rr["combo_preferred_stratum_direction"]):
            combo_dir = str(rr["combo_preferred_stratum_direction"])
            mono_dir = str(rr["monotherapy_sufficient_stratum_direction"])
        elif "higher_favors_control_monotherapy" in rr.index and pd.notna(rr["higher_favors_control_monotherapy"]):
            _hi_ctrl = bool(rr["higher_favors_control_monotherapy"])
            combo_dir = "Low" if _hi_ctrl else "High"
            mono_dir = "High" if _hi_ctrl else "Low"
        else:
            _hi_ctrl = str(rr["biomarker_key"]) not in _HIGHER_FAVORS_EXP_BIOMARKERS
            combo_dir = "Low" if _hi_ctrl else "High"
            mono_dir = "High" if _hi_ctrl else "Low"
        if pd.notna(rr["low_vegfr_hr_experimental_vs_control"]):
            forest_items.append((
                f"{rr['trial']}: {combo_dir} {rr['biomarker_key']} ({rr['regimen_comparison']})",
                float(rr["low_vegfr_hr_experimental_vs_control"]), float(rr["low_vegfr_ci95_lo"]), float(rr["low_vegfr_ci95_hi"]),
                f"{_fmt_med_pair(rr['low_vegfr_experimental_median_months'], rr['low_vegfr_control_median_months'])}, p={float(rr['low_vegfr_logrank_p']):.3g}",
                "#1d4ed8",
            ))
        if pd.notna(rr["high_vegfr_hr_experimental_vs_control"]):
            forest_items.append((
                f"{rr['trial']}: {mono_dir} {rr['biomarker_key']} ({rr['regimen_comparison']})",
                float(rr["high_vegfr_hr_experimental_vs_control"]), float(rr["high_vegfr_ci95_lo"]), float(rr["high_vegfr_ci95_hi"]),
                f"{_fmt_med_pair(rr['high_vegfr_experimental_median_months'], rr['high_vegfr_control_median_months'])}, p={float(rr['high_vegfr_logrank_p']):.3g}",
                "#94a3b8",
            ))
    for _, rr in df_t3[df_t3["biomarker_key"] == "VEGFR_PredActivity_Bulk"].iterrows():
        use_re = ("pooled_hr_dl_re" in rr.index) and pd.notna(rr.get("I2_percent")) and float(rr["I2_percent"]) > 0.0
        hr_k, lo_k, hi_k, p_k, m_lbl = (
            ("pooled_hr_dl_re", "ci95_lo_dl_re", "ci95_hi_dl_re", "p_value_dl_re", "DL-RE")
            if use_re else ("pooled_hr", "ci95_lo", "ci95_hi", "p_value", "IV-FE")
        )
        forest_items.append((
            f"{str(rr['pooled_analysis'])[:52]} ({m_lbl})",
            float(rr[hr_k]), float(rr[lo_k]), float(rr[hi_k]),
            f"{m_lbl}, I2={float(rr['I2_percent']):.1f}%, p={float(rr[p_k]):.3g}",
            "#0f766e",
        ))
    for _, rr in _t5a_pfs[_t5a_pfs["biomarker"].astype(str).str.contains("KDR/FLT1 Receptor Phosphorylation")].head(1).iterrows():
        forest_items.append((
            f"ICON7 (Ovarian): Low KDR/FLT1 Phosphorylation (n={int(rr['bev_benefit_n'])})",
            float(rr["bev_benefit_hr"]), float(rr["bev_benefit_ci95_lo"]), float(rr["bev_benefit_ci95_hi"]),
            f"{float(rr['bev_benefit_med_bev_mo']):.1f} vs {float(rr['bev_benefit_med_chemo_mo']):.1f} mo, p={float(rr['bev_benefit_logrank_p']):.3g}",
            "#2563eb",
        ))
        forest_items.append((
            f"ICON7 (Ovarian): High KDR/FLT1 Phosphorylation (n={int(rr['other_n'])})",
            float(rr["other_hr"]), float(rr["other_ci95_lo"]), float(rr["other_ci95_hi"]),
            f"{float(rr['other_med_bev_mo']):.1f} vs {float(rr['other_med_chemo_mo']):.1f} mo, p={float(rr['other_logrank_p']):.3g}",
            "#94a3b8",
        ))
    y_pos = np.arange(len(forest_items))[::-1]
    ax_f.axvline(1.0, color="#334155", lw=1.0, ls="--")
    src_rows = []
    for yi, (lbl, hr, lo, hi, txt, col) in zip(y_pos, forest_items):
        ax_f.errorbar(hr, yi, xerr=[[hr - lo], [hi - hr]], fmt="o", color=col, ecolor=col, elinewidth=1.7, capsize=2.8, markersize=5.2)
        ax_f.text(2.95, yi, f"HR {hr:.2f} ({txt})", va="center", ha="left", fontsize=7.0, color="#0f172a")
        src_rows.append({"panel": "C_Forest", "label": lbl, "hr": hr, "ci95_lo": lo, "ci95_hi": hi, "annotation": txt})
    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels([x[0] for x in forest_items], fontsize=7.2)
    ax_f.set_xscale("log")
    ax_f.set_xlim(0.25, 10.2)
    ax_f.set_xticks([0.3, 0.5, 1.0, 2.0, 3.0])
    ax_f.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_f.set_xlabel("Hazard Ratio (95% CI; <1 Favors Experimental Regimen / High Activity)")
    ax_f.set_title("C. Cross-Cancer Clinical Trial Replication (JAVELIN, IMmotion150, ICON7, CheckMate 025)", pad=6)

    ax_t = fig.add_subplot(gs[1, 2:4])
    df_4a = pd.read_csv(TBL_DIR / "TABLE4A_TCGA_PANCANCER_CLINICAL_ADJUSTED_HEAD_TO_HEAD_PRED_VS_MRNA.tsv", sep="\t")
    df_4c = pd.read_csv(TBL_DIR / "TABLE4C_TCGA_KEY_KINASES_SITES_CLINICAL_ADJUSTED_HEAD_TO_HEAD.tsv", sep="\t")
    tcga_cmp = []
    for _, rr in df_4c.head(6).iterrows():
        vp = -math.log10(max(float(rr["pred_lrt_p"]), 1e-300))
        vm = -math.log10(max(float(rr["mrna_lrt_p"]), 1e-300))
        dc_note = (f"ΔC {float(rr['pred_delta_c_over_clinical']):+.4f} vs {float(rr['mrna_delta_c_over_clinical']):+.4f}"
                   if pd.notna(rr["pred_delta_c_over_clinical"]) and pd.notna(rr["mrna_delta_c_over_clinical"])
                   else f"HR {float(rr['pred_hr_per_sd']):.2f} vs {float(rr['mrna_hr_per_sd']):.2f}")
        tcga_cmp.append((f"{rr['feature']} ({rr['endpoint']}, n={int(rr['n'])})", vp, vm, dc_note))
    for _, rr in df_4a.sort_values("pred_lrt_p").head(3).iterrows():
        vp = -math.log10(max(float(rr["pred_lrt_p"]), 1e-300))
        vm = -math.log10(max(float(rr["mrna_lrt_p"]), 1e-300))
        dc_note = (f"ΔC {float(rr['pred_delta_c_over_clinical']):+.4f} vs {float(rr['mrna_delta_c_over_clinical']):+.4f}"
                   if pd.notna(rr["pred_delta_c_over_clinical"]) and pd.notna(rr["mrna_delta_c_over_clinical"])
                   else f"HR {float(rr['pred_hr_per_sd']):.2f} vs {float(rr['mrna_hr_per_sd']):.2f}")
        tcga_cmp.append((f"{rr['program_id']} {rr['program_name_en'][:18]} ({rr['endpoint']}, n={int(rr['n'])})", vp, vm, dc_note))
    yt = np.arange(len(tcga_cmp))[::-1]
    h = 0.36
    ax_t.barh(yt + h/2, [x[1] for x in tcga_cmp], height=h, color="#2563eb", label="Predicted Kinase / Phosphosite Activity (+ Clinical)")
    ax_t.barh(yt - h/2, [x[2] for x in tcga_cmp], height=h, color="#94a3b8", label="Matched Gene / Program mRNA (+ Clinical)")
    ax_t.axvline(-math.log10(0.05), color="#dc2626", lw=0.9, ls=":", label="p = 0.05")
    for yi, (lbl, vp, vm, note) in zip(yt, tcga_cmp):
        ax_t.text(max(vp, vm) + 0.25, yi, note, va="center", ha="left", fontsize=7.2, color="#1e293b")
        src_rows.append({"panel": "D_TCGA_ClinicalOnly", "label": lbl, "hr": vp, "ci95_lo": vm, "ci95_hi": np.nan, "annotation": note})
    ax_t.set_yticks(yt)
    ax_t.set_yticklabels([x[0] for x in tcga_cmp], fontsize=7.5)
    ax_t.set_xlim(0, 12.8)
    ax_t.set_xlabel("-log10(Likelihood-Ratio p) Controlling Only for Clinical Stage, Grade, Age, Sex & Cancer Type")
    ax_t.set_title("D. TCGA Clinical-Covariates-Only Survival: Predicted Signaling vs Matched mRNA", pad=6)
    ax_t.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    fig.suptitle("Cross-Cancer Clinical Trial Replication of VEGFR Signaling Regimen Selection & TCGA Clinical Survival", fontsize=11.5, fontweight="bold", y=0.985)
    fig.savefig(FIG_DIR / "FIG_Clinical_Trials_VEGFR_Treatment_Selection.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "FIG_Clinical_Trials_VEGFR_Treatment_Selection.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(src_rows).to_csv(TBL_DIR / "FIG_SOURCE_DATA_CLINICAL_TRIALS_REPLICATION.tsv", sep="\t", index=False)

    # -------------------------------------------------------------------------
    # Updated Bilingual Results-Only RESULTS.md (Plain Clinical Language)
    # -------------------------------------------------------------------------
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
