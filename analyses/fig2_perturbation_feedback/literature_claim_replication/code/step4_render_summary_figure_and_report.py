#!/usr/bin/env python3
"""Render the publication summary figure and data-driven report for literature phosphoproteomics replication.

Plots overall replication rates, readout and cohort-split stratifications, biological versus clinical endpoints, and permutation and no-change negative controls into PDF and PNG outputs from evaluation tables. This summarizes how accurately predicted phosphorylation recovers published signaling biology relative to RNA baselines.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")

import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = _scp2000_raw_cohorts_root()
EXP_DIR = ROOT / "experiments/bulk/phospho_rediscovery_20261130"
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(EXP_DIR)))
TBL_DIR = OUT_DIR / "tables" if (OUT_DIR / "tables/TABLE5_STRATIFIED_REPLICATION_SUMMARY.tsv").is_file() else (Path(os.environ.get("REPRO_DATA_DIR", str(EXP_DIR / "tables"))) if (Path(os.environ.get("REPRO_DATA_DIR", "")) / "TABLE5_STRATIFIED_REPLICATION_SUMMARY.tsv").is_file() else EXP_DIR / "tables")
FIG_DIR = OUT_DIR / "figures"
RES_DIR = OUT_DIR / "results"
LOCK_JSON = EXP_DIR / "PREREGISTRATION_LOCK_RECEIPT.json"


def _find_stratum(df_strat: pd.DataFrame, prefix: str) -> str:
    alt_p = prefix.replace("Strictly_External_HeldOut_", "Strictly_Unseen_External_")
    hits = [s for s in df_strat["stratum"].unique() if str(s).startswith(prefix) or str(s).startswith(alt_p)]
    if not hits:
        raise KeyError(f"Stratum prefix not found: {prefix} in {list(df_strat['stratum'].unique())}")
    return hits[0]


def render_figure(df_strat: pd.DataFrame, df_perm: pd.DataFrame, df_neg: pd.DataFrame, df_claims: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=300)
    plt.subplots_adjust(wspace=0.34, hspace=0.38)

    st_all = _find_stratum(df_strat, "All_Evaluable_")
    sub_all = df_strat[df_strat["stratum"] == st_all].set_index("method_key")
    n_ms_cov = int(sub_all.loc["ms_pos_ctrl", "n_evaluable"])
    n_ev_tot = int(sub_all.loc["scp2000", "n_evaluable"])
    n_scp_rep = int(sub_all.loc["scp2000", "n_replicated"])
    n_found = len(df_claims)

    method_order = [
        ("ms_pos_ctrl", f"Measured Phospho\n(Positive Ctrl, n={n_ms_cov})", "#1f4e79"),
        ("scp2000", "SCP2000 Predicted\nPhospho / Kinase", "#c43c39"),
        ("ssgsea", "ssGSEA\nPathway Scoring", "#4e8d7c"),
        ("loso_ridge", "Whole-RNA Ridge\n(Cross-Cohort CV)", "#d9822b"),
        ("loso_logistic", "Whole-RNA Logistic\n(Cross-Cohort CV)", "#e5a93c"),
        ("sub_mrna_ksea", "Substrate-mRNA\nKSEA (Kinases)", "#8c7aa9"),
        ("progeny", "PROGENy\n(14 Pathways)", "#7a9e9f"),
    ]

    # Panel A: Overall Replication Rate Across Evaluable Pre-Registered Claims
    ax = axes[0, 0]
    labels_a = [m[1] for m in method_order]
    rates_a = [100.0 * float(sub_all.loc[m[0], "replication_rate"]) for m in method_order]
    ns_a = [f"{int(sub_all.loc[m[0], 'n_replicated'])}/{int(sub_all.loc[m[0], 'n_evaluable'])}" for m in method_order]
    cols_a = [m[2] for m in method_order]

    y_pos = np.arange(len(method_order))[::-1]
    bars = ax.barh(y_pos, rates_a, color=cols_a, height=0.64, edgecolor="#222222", linewidth=0.6)
    null_mean = 100.0 * float(df_perm["null_rep_rate_all"].mean())
    ax.axvline(null_mean, color="#444444", linestyle="--", linewidth=1.1, label=f"1,000x Shuffled Null ({null_mean:.1f}%)")
    for idx_b, (bar, r_v, n_str) in enumerate(zip(bars, rates_a, ns_a)):
        is_bold = method_order[idx_b][0] in ("ms_pos_ctrl", "scp2000")
        ax.text(min(r_v + 1.3, 103.0), bar.get_y() + bar.get_height() / 2.0, f"{r_v:.1f}% ({n_str})", va="center", ha="left", fontsize=8.4, fontweight="bold" if is_bold else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=8.5)
    ax.set_xlim(0, 122)
    ax.set_xlabel("Replication Rate (% Concordant Direction & Two-Sided p < 0.05)")
    ax.set_title(f"A. Pre-Registered Funnel ({n_found} Found -> {n_ev_tot} Evaluable -> {n_scp_rep} Replicated)")
    ax.legend(loc="lower right", frameon=False, fontsize=8.2)

    # Panel B: Stratification by Readout Type & Cohort Independence
    ax = axes[0, 1]
    st_ext = _find_stratum(df_strat, "Split_Strictly_External_HeldOut_")
    st_brg = _find_stratum(df_strat, "Split_Phase2_Bridge_POOL197_")
    st_cpt = _find_stratum(df_strat, "Split_CPTAC_FIT_InSample_")
    st_phos = _find_stratum(df_strat, "Readout_Predicted_Phosphorylation_Level_")
    st_kin = _find_stratum(df_strat, "Readout_Predicted_Kinase_Activity_")
    strata_b = [
        (st_ext, f"Strictly External\nHeld-Out (n={st_ext.split('_')[-1]})"),
        (st_brg, f"Phase 2 Bridge\nPOOL197 (n={st_brg.split('_')[-1]})"),
        (st_cpt, f"CPTAC FIT In-Sample\nSanity Check (n={st_cpt.split('_')[-1]})"),
        (st_phos, f"Predicted Site\nPhospho (n={st_phos.split('_')[-1]})"),
        (st_kin, f"Predicted Kinase\nActivity (n={st_kin.split('_')[-1]})"),
    ]
    comp_methods = [
        ("ms_pos_ctrl", "Measured Phospho (Pos Ctrl)", "#1f4e79"),
        ("scp2000", "SCP2000 Predicted", "#c43c39"),
        ("ssgsea", "ssGSEA Pathway", "#4e8d7c"),
        ("loso_ridge", "Whole-RNA Ridge (CV)", "#d9822b"),
        ("sub_mrna_ksea", "Substrate-mRNA KSEA", "#8c7aa9"),
    ]
    x_b = np.arange(len(strata_b))
    w_b = 0.155
    for mi, (mk, mlbl, mcol) in enumerate(comp_methods):
        vals_b = []
        for st_k, _ in strata_b:
            row_s = df_strat[(df_strat["stratum"] == st_k) & (df_strat["method_key"] == mk)]
            vals_b.append(100.0 * float(row_s["replication_rate"].iloc[0]))
        offs = (mi - (len(comp_methods) - 1) / 2.0) * w_b
        rects = ax.bar(x_b + offs, vals_b, width=w_b, color=mcol, label=mlbl, edgecolor="#222222", linewidth=0.45)
        for rect, vv in zip(rects, vals_b):
            ax.text(rect.get_x() + rect.get_width() / 2.0, vv + 1.0, f"{vv:.0f}", ha="center", va="bottom", fontsize=6.9)
    ax.set_xticks(x_b)
    ax.set_xticklabels([s[1] for s in strata_b], fontsize=8.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Replication Rate (%)")
    ax.set_title("B. Stratification by Readout Granularity & Cohort Split")
    ax.legend(loc="upper right", frameon=False, fontsize=7.4, ncol=2)

    # Panel C: Biological Effects vs Clinical Features
    ax = axes[1, 0]
    st_bio = _find_stratum(df_strat, "Category_Biological_Effects_")
    st_clin = _find_stratum(df_strat, "Category_Clinical_Features_")
    strata_c = [
        (st_bio, f"Biological Effects\n(Disease / Mutation / Subtype / Drug, n={st_bio.split('_')[-1]})"),
        (st_clin, f"Clinical Features\n(Survival / Trial pCR / Drug AUC, n={st_clin.split('_')[-1]})"),
    ]
    x_c = np.arange(len(strata_c))
    w_c = 0.115
    for mi, (mk, mlbl, mcol) in enumerate(method_order):
        vals_c = []
        for st_k, _ in strata_c:
            row_s = df_strat[(df_strat["stratum"] == st_k) & (df_strat["method_key"] == mk)]
            vals_c.append(100.0 * float(row_s["replication_rate"].iloc[0]))
        offs = (mi - (len(method_order) - 1) / 2.0) * w_c
        rects = ax.bar(x_c + offs, vals_c, width=w_c, color=mcol, label=mlbl.replace("\n", " "), edgecolor="#222222", linewidth=0.45)
        for rect, vv in zip(rects, vals_c):
            ax.text(rect.get_x() + rect.get_width() / 2.0, vv + 1.0, f"{vv:.0f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x_c)
    ax.set_xticklabels([s[1] for s in strata_c], fontsize=8.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Replication Rate (%)")
    ax.set_title("C. Biological Effects vs Clinical Endpoints")
    ax.legend(loc="upper right", frameon=False, fontsize=7.1)

    # Panel D: Two Mandatory Negative Controls (1,000x Permutation Null + 15 Published No-Change Targets)
    ax = axes[1, 1]
    neg_items = [("1,000x Label-Shuffled\nNull (SCP2000)", null_mean, f"{null_mean:.1f}%", "#7f7f7f")]
    for mk, mlbl, mcol in [
        ("ms_pos_ctrl", "Measured Phospho\n(No-Change Targets)", "#1f4e79"),
        ("scp2000", "SCP2000 Predicted\n(No-Change Targets)", "#c43c39"),
        ("loso_logistic", "Whole-RNA Logistic CV\n(No-Change Targets)", "#e5a93c"),
        ("ssgsea", "ssGSEA Pathway\n(No-Change Targets)", "#4e8d7c"),
        ("sub_mrna_ksea", "Substrate-mRNA KSEA\n(No-Change Targets)", "#8c7aa9"),
        ("loso_ridge", "Whole-RNA Ridge CV\n(No-Change Targets)", "#d9822b"),
        ("progeny", "PROGENy Pathway\n(No-Change Targets)", "#7a9e9f"),
    ]:
        vv = df_neg[f"{mk}_false_positive_p05"].dropna().astype(bool)
        rate_fp = 100.0 * float(vv.mean())
        neg_items.append((mlbl, rate_fp, f"{rate_fp:.1f}% ({int(vv.sum())}/{len(vv)})", mcol))

    y_d = np.arange(len(neg_items))[::-1]
    vals_d = [x[1] for x in neg_items]
    cols_d = [x[3] for x in neg_items]
    bars_d = ax.barh(y_d, vals_d, color=cols_d, height=0.62, edgecolor="#222222", linewidth=0.6)
    ax.axvline(5.0, color="#444444", linestyle=":", linewidth=1.0, label="Nominal alpha = 5%")
    for bar, vv, txt_d in zip(bars_d, vals_d, [x[2] for x in neg_items]):
        ax.text(vv + 0.8, bar.get_y() + bar.get_height() / 2.0, txt_d, va="center", ha="left", fontsize=8.1)
    ax.set_yticks(y_d)
    ax.set_yticklabels([x[0] for x in neg_items], fontsize=8.0)
    ax.set_xlim(0, max(35.0, max(vals_d) + 12.0))
    ax.set_xlabel("False-Positive / Null Rate (% with Two-Sided p < 0.05)")
    ax.set_title("D. Negative Controls: Shuffled Null & No-Change Targets")
    ax.legend(loc="lower right", frameon=False, fontsize=8.2)

    for p_out in [
        FIG_DIR / "FIG_PHOSPHO_REDISCOVERY_SUMMARY.pdf",
        FIG_DIR / "FIG_PHOSPHO_REDISCOVERY_SUMMARY.png",
        EXP_DIR / "FIG_PHOSPHO_REDISCOVERY_SUMMARY.pdf",
        EXP_DIR / "FIG_PHOSPHO_REDISCOVERY_SUMMARY.png",
    ]:
        fig.savefig(p_out, bbox_inches="tight")
    plt.close(fig)


def _fmt_cell(df_strat: pd.DataFrame, st: str, mk: str, show_auc: bool = False) -> str:
    r = df_strat[(df_strat["stratum"] == st) & (df_strat["method_key"] == mk)].iloc[0]
    n_rep, n_ev, n_cov = int(r["n_revaluable"] if "n_revaluable" in r else r["n_replicated"]), int(r["n_evaluable"]), int(r["n_covered"])
    pct = 100.0 * float(r["replication_rate"])
    s = f"`{n_rep}/{n_ev} ({pct:.1f}%)`"
    if mk != "ms_pos_ctrl" and n_cov < n_ev:
        s += f" [ `{n_cov}`]"
    if "n_replicated_fdr05" in r and pd.notna(r["n_replicated_fdr05"]):
        s += f" [FDR<0.05: `{int(r['n_replicated_fdr05'])}/{n_ev}`]"
    if show_auc and pd.notna(r["median_concordant_auroc"]):
        s += f" (AUROC `{float(r['median_concordant_auroc']):.3f}`)"
    return s


def write_reports(df_strat: pd.DataFrame, df_perm: pd.DataFrame, df_neg: pd.DataFrame, df_cv: pd.DataFrame, df_supp: pd.DataFrame, df_claims: pd.DataFrame) -> None:
    lock = json.loads(LOCK_JSON.read_text(encoding="utf-8"))
    st_all = _find_stratum(df_strat, "All_Evaluable_")
    st_ms = _find_stratum(df_strat, "Paired_MS_Available_")
    st_phos = _find_stratum(df_strat, "Readout_Predicted_Phosphorylation_Level_")
    st_kin = _find_stratum(df_strat, "Readout_Predicted_Kinase_Activity_")
    st_ext = _find_stratum(df_strat, "Split_Strictly_External_HeldOut_")
    st_brg = _find_stratum(df_strat, "Split_Phase2_Bridge_POOL197_")
    st_cpt = _find_stratum(df_strat, "Split_CPTAC_FIT_InSample_")
    st_bio = _find_stratum(df_strat, "Category_Biological_Effects_")
    st_clin = _find_stratum(df_strat, "Category_Clinical_Features_")

    r_scp_all = df_strat[(df_strat["stratum"] == st_all) & (df_strat["method_key"] == "scp2000")].iloc[0]
    n_scp_rep = int(r_scp_all["n_replicated"])
    n_ev = int(r_scp_all["n_evaluable"])
    pct_scp = 100.0 * float(r_scp_all["replication_rate"])

    null_all = df_perm["null_rep_rate_all"].to_numpy()
    obs_rate = float(r_scp_all["replication_rate"])
    emp_p = float((np.sum(null_all >= obs_rate) + 1.0) / (len(null_all) + 1.0))

    sg_rep = int(df_supp["single_gene_mrna_replicated"].sum())
    sg_pct = 100.0 * float(df_supp["single_gene_mrna_replicated"].mean())

    m_keys = ["ms_pos_ctrl", "scp2000", "ssgsea", "progeny", "sub_mrna_ksea", "loso_ridge", "loso_logistic"]
    rows_md = []
    for lbl, st_k, sa in [
        (f"** (`n={n_ev}`)**", st_all, True),
        (f"**/RPPA (`n={st_ms.split('_')[-1]}`)**", st_ms, False),
        (f"**: Predicted site phosphorylation (`n={st_phos.split('_')[-1]}`)**", st_phos, True),
        (f"**: Predicted kinase activity (`n={st_kin.split('_')[-1]}`)**", st_kin, True),
        (f"**Primary Held-Out: Strictly_External_HeldOut (`n={st_ext.split('_')[-1]}`)**", st_ext, True),
        (f"**Phase 2 Bridge: Phase2_Bridge_POOL197 (`n={st_brg.split('_')[-1]}`)**", st_brg, True),
        (f"**In-Sample Sanity Check: CPTAC_FIT_InSample (`n={st_cpt.split('_')[-1]}`)**", st_cpt, False),
        (f"**: Biological_Effect (`n={st_bio.split('_')[-1]}`)**", st_bio, False),
        (f"**:  (`n={st_clin.split('_')[-1]}`)**", st_clin, False),
    ]:
        cells = [_fmt_cell(df_strat, st_k, mk, show_auc=sa and mk in ("ms_pos_ctrl", "scp2000", "ssgsea", "loso_ridge")) for mk in m_keys]
        rows_md.append(f"| {lbl} | " + " | ".join(cells) + " |")

    neg_lines = []
    for mk, nm in [
        ("ms_pos_ctrl", " (Positive_Control)"),
        ("scp2000", "SCP2000"),
        ("loso_logistic", ""),
        ("ssgsea", "ssGSEA "),
        ("sub_mrna_ksea", " mRNA  KSEA"),
        ("loso_ridge", ""),
        ("progeny", "PROGENy "),
    ]:
        vv = df_neg[f"{mk}_false_positive_p05"].dropna().astype(bool)
        neg_lines.append(f"`{nm}` `{int(vv.sum())}/{len(vv)} ({100*vv.mean():.1f}%)`")

    cv_lines = []
    for _, cr in df_cv.iterrows():
        cv_lines.append(
            f"| `{cr['clinical_task']}` | `{cr['cv_model']}` | `{cr['metric_type']}` | "
            f"`{cr['scp2000_cv5_metric']:.4f}` (`p={cr['scp2000_cv5_p']:.3g}`, sig=`{cr['scp2000_cv5_sig']}`) | "
            f"`{cr['whole_rna_cv5_metric']:.4f}` (`p={cr['whole_rna_cv5_p']:.3g}`, sig=`{cr['whole_rna_cv5_sig']}`) |"
        )

    md = f"""# : v2 
# RNA-Only Rediscovery of Published Phosphoproteomics Findings: Pre-Registered v2 Benchmark Report

## 1.  (Pre-Registration Funnel & v2 Fixes)
- ** (`commit 27e8fc3`)**:  v2  `MASTER_PHOSPHO_CLAIMS_PREREGISTERED.tsv`(SHA-256: `{lock['master_manifest_sha256']}`) `PUBLISHED_NO_CHANGE_NEGATIVE_CONTROLS_PREREGISTERED.tsv`(SHA-256: `{lock['negative_controls_sha256']}`).
- ** v1 **: 
  1. **Positive_Control 100%  (`58.9% → 100.0%`)**:  TMT , .
  2. ** `gid`  KSEA **: , ****per-sample KSEA **Predicted kinase activity**.
  3. ** RNA **:  12 ; `PROGENy`  14 ; `ssGSEA` ; ` mRNA  KSEA` .
  4. ** CV  5  CV **:  SCP2000  `1,890`  `FIT` ;  5  SCP2000 .** mRNA (`{sg_rep}/{n_ev} = {sg_pct:.1f}%`)**  `tables/TABLE_S1_SINGLE_GENE_MRNA_SUPPLEMENT.tsv`.
- ****: 
  - ** `{len(df_claims)}` **( `{lock['n_papers_total']}` )→ ** RNA  `{n_ev}` **( `{len(df_claims)-n_ev}` )→ **SCP2000  (`{os.environ.get('SCP2000_BUNDLE_SHA256', '')[:8] or ''}`, `within_cohort_center=False`, `float32`)  `{n_scp_rep}/{n_ev}`  (`{pct_scp:.1f}%`)**.

## 2. : 

|  (Stratum) |  (Positive_Control) | SCP2000 | ssGSEA  | PROGENy  |  mRNA  KSEA |  |  |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows_md)}

## 3. :  5  (`TABLE2_CLINICAL_CV_MODELS_COMPARISON.tsv`)

| / |  |  | SCP2000  (5-Fold CV) |  mRNA (5-Fold CV) |
|---|---|---|---|---|
{chr(10).join(cv_lines)}

## 4. Negative_Control (`TABLE3` & `TABLE4`)
- ****: SCP2000  **`{100*null_all.mean():.2f}% ± {100*null_all.std():.2f}%`**(95%  `[{100*np.quantile(null_all,0.025):.2f}%, {100*np.quantile(null_all,0.975):.2f}%]`),  `{pct_scp:.1f}%`  **`P = {emp_p:.4f}`**.
- **“” `15` Negative_Control (`p < 0.05`)**: {", ".join(neg_lines)}.
- ****: (`Predicted site phosphorylation`), (`Strictly_External_HeldOut`, strictly separated from `Phase2_Bridge_POOL197` and `CPTAC_FIT_InSample`), SCP2000  RNA ; ,  5  CV ,  RNA .
"""
    (EXP_DIR / "RESULTS.md").write_text(md, encoding="utf-8")
    (RES_DIR / "DIGEST.md").write_text(md, encoding="utf-8")


def main() -> int:
    df_strat = pd.read_csv(TBL_DIR / "TABLE5_STRATIFIED_REPLICATION_SUMMARY.tsv", sep="\t")
    df_perm = pd.read_csv(TBL_DIR / "TABLE4_PERMUTATION_NULL_1000X.tsv", sep="\t")
    df_neg = pd.read_csv(TBL_DIR / "TABLE3_PUBLISHED_NO_CHANGE_NEGATIVE_CONTROLS.tsv", sep="\t")
    df_claims = pd.read_csv(TBL_DIR / "TABLE1_ALL_CLAIMS_FULL_RESULTS.tsv", sep="\t")
    df_cv = pd.read_csv(TBL_DIR / "TABLE2_CLINICAL_CV_MODELS_COMPARISON.tsv", sep="\t")
    df_supp = pd.read_csv(TBL_DIR / "TABLE_S1_SINGLE_GENE_MRNA_SUPPLEMENT.tsv", sep="\t")

    render_figure(df_strat, df_perm, df_neg, df_claims)
    write_reports(df_strat, df_perm, df_neg, df_cv, df_supp, df_claims)
    print("[Step 4 v2 Figure & Bilingual RESULTS.md Generated Successfully]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
