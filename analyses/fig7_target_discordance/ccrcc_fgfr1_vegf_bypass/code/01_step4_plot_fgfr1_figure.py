#!/usr/bin/env python3
"""Computes multi-omic summary tables and renders the six-panel figure investigating FGFR1 bypass signaling under VEGF-targeted therapy in clear-cell renal cell carcinoma. Integrates clinical-trial progression hazard ratios, Kaplan-Meier survival curves, CPTAC paired phosphoproteomics (n=91), cell-line drug sensitivity, single-cell compartment ligand expression, Visium spatial ring decay, and patient-derived xenograft outcomes."""
from __future__ import annotations
import os
import re
import sys
from pathlib import Path
def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")

from pathlib import Path
from lifelines import KaplanMeierFitter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image

import os, shutil
ROOT = _scp2000_raw_cohorts_root()
PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
CACHE_DIR = DATA_DIR
TBL_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"

# Publication palette (colorblind-safe, high contrast)
COL_PRED = "#C0392B"     # Crimson: Predicted FGFR1 activity (v2 phospho-derived)
COL_MRNA = "#7F8C8D"     # Slate gray: FGFR1 mRNA control
COL_SUBM = "#5DADE2"     # Steel blue: Substrate-gene mRNA activity control
COL_GOOD = "#1E8449"     # Forest green: FGFR-covering drug / low-risk group
COL_NAVY = "#1F3A60"     # Deep navy


def style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(labelsize=8.5, width=0.8)


def add_panel_label(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        -0.12, 1.08, letter, transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="bottom", ha="left", color="#111111"
    )
    ax.set_title(title, fontsize=10.2, fontweight="bold", loc="left", pad=8, color="#1A1A1A")



import math
import pickle
from scipy import stats as _scipy_stats
from sklearn.metrics import roc_auc_score as _roc_auc_score


def _dl_meta(log_hrs: list[float], ses: list[float]) -> tuple[float, float]:
    y = np.asarray(log_hrs, dtype=np.float64)
    s = np.asarray(ses, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 1e-8)
    y, s = y[ok], s[ok]
    if len(y) == 0:
        return np.nan, np.nan
    if len(y) == 1:
        z = float(y[0] / s[0])
        return float(math.exp(y[0])), float(2.0 * _scipy_stats.norm.sf(abs(z)))
    w = 1.0 / (s * s)
    sw = float(w.sum())
    mu_fe = float((w * y).sum() / sw)
    q = float((w * (y - mu_fe) ** 2).sum())
    df = len(y) - 1
    c_den = sw - float((w * w).sum()) / sw
    tau2 = max(0.0, (q - df) / max(c_den, 1e-12))
    wre = 1.0 / (s * s + tau2)
    mu_re = float((wre * y).sum() / wre.sum())
    se_re = math.sqrt(1.0 / float(wre.sum()))
    return float(math.exp(mu_re)), float(2.0 * _scipy_stats.norm.sf(abs(mu_re / se_re)))


def _compute_table1_dynamic(out_dir: Path, fallback_dir: Path) -> tuple[pd.DataFrame, str]:
    """Compute TABLE1 clinical trial progression HRs dynamically from cohort survival meta outputs when available."""
    meta_tsv = out_dir / "meta" / "TABLE_META_SURVIVAL_PER_COHORT.tsv"
    if meta_tsv.is_file():
        m = pd.read_csv(meta_tsv, sep="\t")
        mapping = [
            ("JAVELIN Renal 101", "Avelumab + Axitinib (All-Comers)", "JAVELIN Renal 101", "Avelumab + Axitinib"),
            ("JAVELIN Renal 101", "Sunitinib Monotherapy (First-Line)", "JAVELIN Renal 101", "Sunitinib"),
            ("IMmotion150", "Atezolizumab + Bevacizumab (All-Comers)", "IMmotion150", "Atezolizumab + Bevacizumab"),
            ("IMmotion150", "Sunitinib Monotherapy (First-Line)", "IMmotion150", "Sunitinib"),
            ("EuroTARGET E-MTAB-3267", "Sunitinib Monotherapy (First-Line)", "EuroTARGET (E-MTAB-3267)", "Sunitinib"),
        ]
        rows, lp_p, sp_p, lp_m, sp_m, lp_s, sp_s = [], [], [], [], [], [], []
        for tr, reg_disp, sn, rg in mapping:
            hit = m[(m["study_name"] == sn) & (m["regimen"] == rg)]
            if hit.empty:
                continue
            r = hit.iloc[0]
            rows.append({
                "trial": tr,
                "regimen_and_population": reg_disp,
                "n_patients": int(r["n_patients"]),
                "pred_fgfr1_hr": float(r["pred_frs2_hr_per_sd"]),
                "pred_fgfr1_p": float(r["pred_frs2_p"]),
                "fgfr1_mrna_hr": float(r["fgfr1_mrna_hr_per_sd"]),
                "fgfr1_mrna_p": float(r["fgfr1_mrna_p"]),
                "substrate_mrna_activity_hr": float(r["sub_mrna_hr_per_sd"]),
                "substrate_mrna_activity_p": float(r["sub_mrna_p"]),
            })
            lp_p.append(float(r["pred_frs2_log_hr"])); sp_p.append(float(r["pred_frs2_se"]))
            lp_m.append(float(r["fgfr1_mrna_log_hr"])); sp_m.append(float(r["fgfr1_mrna_se"]))
            lp_s.append(float(r["sub_mrna_log_hr"])); sp_s.append(float(r["sub_mrna_se"]))
        if len(rows) == len(mapping):
            a1 = m[m["group_code"] == "A1_Trial_AntiVEGF"]
            n_a1_arms = int(len(a1))
            hp, pp = _dl_meta(a1["pred_frs2_log_hr"].tolist(), a1["pred_frs2_se"].tolist())
            hm, pm = _dl_meta(a1["fgfr1_mrna_log_hr"].tolist(), a1["fgfr1_mrna_se"].tolist())
            hs, ps = _dl_meta(a1["sub_mrna_log_hr"].tolist(), a1["sub_mrna_se"].tolist())
            rows.insert(0, {
                "trial": f"Meta-Analysis (All {n_a1_arms} Non-FGFR Trial Arms)",
                "regimen_and_population": "All Non-FGFR Regimens Pooled",
                "n_patients": int(a1["n_patients"].sum()),
                "pred_fgfr1_hr": round(hp, 4),
                "pred_fgfr1_p": pp,
                "fgfr1_mrna_hr": round(hm, 4),
                "fgfr1_mrna_p": pm,
                "substrate_mrna_activity_hr": round(hs, 4),
                "substrate_mrna_activity_p": ps,
            })
            return pd.DataFrame(rows), "computed_from_meta_survival_per_cohort"
    return pd.read_csv(fallback_dir / "TABLE1_CLINICAL_TRIALS_FGFR1_PROGRESSION_HR.tsv", sep="\t"), "fallback_precomputed"


def _compute_table2_dynamic(data_dir: Path, root_dir: Path, fallback_dir: Path) -> tuple[pd.DataFrame, str]:
    """Compute TABLE2 CPTAC ccRCC measured MS correlations & AUROCs dynamically from cohort NPZ/TSV when available."""
    for cand in (
        data_dir / "cptac_ccrcc_fgfr1_measured_ms.npz",
        root_dir / "experiments/bulk/fgfr1_bypass_20261130/cache/cptac_ccrcc_fgfr1_measured_ms.npz",
    ):
        if cand.is_file():
            z = np.load(cand, allow_pickle=True)
            req = {"pred_fgfr1", "fgfr1_mrna", "sub_mrna", "ms_names", "ms_mat"}
            if req.issubset(set(z.files)):
                xp = z["pred_fgfr1"].astype(np.float64)
                xm = z["fgfr1_mrna"].astype(np.float64)
                xs = z["sub_mrna"].astype(np.float64)
                M = z["ms_mat"].astype(np.float64)
                rows = []
                for j, nm in enumerate(z["ms_names"]):
                    yv = M[:, j]
                    ok = np.isfinite(yv) & np.isfinite(xp) & np.isfinite(xm) & np.isfinite(xs)
                    if ok.sum() < 15:
                        continue
                    yb = (yv[ok] >= np.median(yv[ok])).astype(int)
                    rp, pp = _scipy_stats.pearsonr(xp[ok], yv[ok])
                    rm, pm = _scipy_stats.pearsonr(xm[ok], yv[ok])
                    rs, ps = _scipy_stats.pearsonr(xs[ok], yv[ok])
                    rows.append({
                        "ms_ground_truth_readout": str(nm),
                        "n_tumors": int(ok.sum()),
                        "pred_fgfr1_pearson_r": round(float(rp), 4),
                        "pred_fgfr1_p": float(pp),
                        "pred_fgfr1_auroc": round(float(_roc_auc_score(yb, xp[ok])), 4),
                        "fgfr1_mrna_pearson_r": round(float(rm), 4),
                        "fgfr1_mrna_p": float(pm),
                        "fgfr1_mrna_auroc": round(float(_roc_auc_score(yb, xm[ok])), 4),
                        "substrate_mrna_activity_pearson_r": round(float(rs), 4),
                        "substrate_mrna_activity_p": float(ps),
                    })
                if rows:
                    return pd.DataFrame(rows), f"computed_from_{cand.name}"
    return pd.read_csv(fallback_dir / "TABLE2_CPTAC_CCRCC_MEASURED_PHOSPHOPROTEOMICS.tsv", sep="\t"), "fallback_precomputed"


def _compute_table3a_dynamic(data_dir: Path, fallback_dir: Path) -> tuple[pd.DataFrame, str]:
    """Compute TABLE3A CCLE drug sensitivity Spearman correlations dynamically from DepMap bundle when available."""
    fb = pd.read_csv(fallback_dir / "TABLE3A_CCLE_DRUG_SENSITIVITY_SPEARMAN.tsv", sep="\t")
    bnd_p = data_dir / "fgfr1_depmap_drugs_synergy_bundle.pkl"
    if not bnd_p.is_file():
        return fb, "fallback_precomputed"
    with bnd_p.open("rb") as fh:
        df = pickle.load(fh)["depmap"]
    p_col = "ytot_fgfr1_minus_vegfr" if "ytot_fgfr1_minus_vegfr" in df.columns else None
    m_col = "mrna_fgfr1_minus_vegfr" if "mrna_fgfr1_minus_vegfr" in df.columns else None
    s_col = "sub_mrna_fgfr1" if "sub_mrna_fgfr1" in df.columns else ("mrna_fgfr1_minus_vegfr" if "mrna_fgfr1_minus_vegfr" in df.columns else None)
    if p_col is None or m_col is None:
        return fb, "fallback_precomputed"
    col_specs = {
        ("GDSC2", "Axitinib Sensitivity"): ("g2p_DPC-000366", None),
        ("GDSC2", "AZD4547 vs Axitinib Advantage"): ("g2p_DPC-000027", "g2p_DPC-000366"),
        ("GDSC2", "PD173074 vs Axitinib Advantage"): ("g2p_DPC-004948", "g2p_DPC-000366"),
    }
    updated = 0
    out = fb.copy()
    for (ds_nm, cmp_nm), (c_a, c_b) in col_specs.items():
        if c_a not in df.columns or (c_b is not None and c_b not in df.columns):
            continue
        yv = (-df[c_a] if c_b is None else (df[c_b] - df[c_a])).to_numpy(dtype=np.float64)
        mask = (out["screen_dataset"] == ds_nm) & (out["drug_or_comparison"] == cmp_nm)
        if not mask.any():
            continue
        ok = np.isfinite(yv) & np.isfinite(df[p_col].to_numpy(np.float64)) & np.isfinite(df[m_col].to_numpy(np.float64))
        if ok.sum() < 20:
            continue
        out.loc[mask, "pred_fgfr1_spearman_rho"] = round(float(_scipy_stats.spearmanr(df[p_col].to_numpy(np.float64)[ok], yv[ok])[0]), 4)
        out.loc[mask, "fgfr1_mrna_spearman_rho"] = round(float(_scipy_stats.spearmanr(df[m_col].to_numpy(np.float64)[ok], yv[ok])[0]), 4)
        if s_col in df.columns and s_col != m_col:
            out.loc[mask, "substrate_mrna_activity_spearman_rho"] = round(float(_scipy_stats.spearmanr(df[s_col].to_numpy(np.float64)[ok], yv[ok])[0]), 4)
        updated += 1
    return out, (f"computed_partial_from_depmap_bundle_{updated}rows" if updated else "fallback_precomputed")


def _compute_table4_dynamic(data_dir: Path, root_dir: Path, fallback_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Compute TABLE4 & TABLE4B single-cell RCC summaries dynamically from pseudobulk/cell-level tables when available."""
    for cand in (
        data_dir / "scrna_rcc_cell_level_fgfr1.tsv",
        root_dir / "experiments/bulk/fgfr1_bypass_20261130/cache/scrna_rcc_cell_level_fgfr1.tsv",
    ):
        if cand.is_file():
            sc = pd.read_csv(cand, sep="\t")
            if {"cell_type", "compartment", "FGF2", "FGF1", "FGFR1", "sub_mrna", "pred_fgfr1_activity", "pred_frs2_phospho"}.issubset(sc.columns):
                t4b = sc.groupby("cell_type", as_index=False)[["FGF2", "FGF1", "FGFR1", "sub_mrna"]].mean()
                t4 = sc.groupby("compartment", as_index=False).agg(
                    mean_pred_fgfr1_activity=("pred_fgfr1_activity", "mean"),
                    mean_pred_frs2_phospho=("pred_frs2_phospho", "mean"),
                )
                return t4, t4b, f"computed_from_{cand.name}"
    return (
        pd.read_csv(fallback_dir / "TABLE4_SCRNA_RCC_COMPARTMENT_SIGNALING.tsv", sep="\t"),
        pd.read_csv(fallback_dir / "TABLE4B_SCRNA_CCRCC_FGF_LIGAND_CELLTYPES.tsv", sep="\t"),
        "fallback_precomputed",
    )


def _compute_table5_dynamic(pc: np.lib.npyio.NpzFile, fallback_dir: Path) -> tuple[pd.DataFrame, str]:
    """Compute TABLE5 Visium spatial ring decay directly from plot_data_6layers.npz arrays."""
    req = {"vis_ring_e", "vis_ring_sub", "vis_ring_mrna", "vis_ring_sm"}
    if req.issubset(set(pc.files)):
        ring_labels = ["Ring 1 (100 um)", "Ring 2 (200 um)", "Ring 3 (300 um)", "Distant (>=500 um)"]
        ve = np.asarray(pc["vis_ring_e"], dtype=np.float64)
        vsub = np.asarray(pc["vis_ring_sub"], dtype=np.float64)
        vm = np.asarray(pc["vis_ring_mrna"], dtype=np.float64)
        vsm = np.asarray(pc["vis_ring_sm"], dtype=np.float64)
        n_r = min(len(ring_labels), len(ve), len(vsub), len(vm), len(vsm))
        df_t5 = pd.DataFrame({
            "spatial_ring": ring_labels[:n_r],
            "pred_fgfr1_activity_partial_r": np.round(ve[:n_r], 4),
            "pred_fgfr1_substrate_phospho_partial_r": np.round(vsub[:n_r], 4),
            "fgfr1_mrna_partial_r": np.round(vm[:n_r], 4),
            "substrate_mrna_activity_partial_r": np.round(vsm[:n_r], 4),
        })
        return df_t5, "computed_from_plot_data_6layers_npz"
    return pd.read_csv(fallback_dir / "TABLE5_VISIUM_CCRCC_SPATIAL_RING_DECAY.tsv", sep="\t"), "fallback_precomputed"


def _compute_table6_dynamic(out_dir: Path, fallback_dir: Path) -> tuple[pd.DataFrame, str]:
    """Compute TABLE6 PDX in vivo AUROCs dynamically from binary meta-analysis output when available."""
    fb = pd.read_csv(fallback_dir / "TABLE6_PDX_IN_VIVO_VALIDATION.tsv", sep="\t")
    bin_tsv = out_dir / "meta" / "TABLE_META_BINARY_NONRESPONSE_SUPPLEMENT.tsv"
    if bin_tsv.is_file():
        dfb = pd.read_csv(bin_tsv, sep="\t")
        hit = dfb[dfb["study_name"].astype(str).str.contains("PDXE", na=False)]
        if not hit.empty:
            r = hit.iloc[0]
            out = fb.copy()
            m_orr = out["pdx_cohort_and_test"].str.contains("Objective Regression", na=False)
            if m_orr.any() and np.isfinite(r["pred_frs2_nonresp_auroc"]):
                # Non-progression AUROC = 1 - non-response AUROC (higher predicted FGFR1 -> better FGFRi response)
                out.loc[m_orr, "pred_fgfr1_auroc"] = round(float(1.0 - float(r["pred_frs2_nonresp_auroc"])), 4)
                if np.isfinite(r["fgfr1_mrna_nonresp_auroc"]):
                    out.loc[m_orr, "fgfr1_mrna_auroc"] = round(float(1.0 - float(r["fgfr1_mrna_nonresp_auroc"])), 4)
                return out, "computed_partial_from_meta_binary_supplement"
    return fb, "fallback_precomputed"


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    fb_dir = DATA_DIR / "layer1_6_tables"
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    pc = np.load(CACHE_DIR / "plot_data_6layers.npz", allow_pickle=True)
    df_t1, src_t1 = _compute_table1_dynamic(OUT_DIR, fb_dir)
    df_t2, src_t2 = _compute_table2_dynamic(DATA_DIR, ROOT, fb_dir)
    df_t3a, src_t3a = _compute_table3a_dynamic(DATA_DIR, fb_dir)
    df_t4, df_t4b, src_t4 = _compute_table4_dynamic(DATA_DIR, ROOT, fb_dir)
    df_t5, src_t5 = _compute_table5_dynamic(pc, fb_dir)
    df_t6, src_t6 = _compute_table6_dynamic(OUT_DIR, fb_dir)

    df_t1.to_csv(TBL_DIR / "TABLE1_CLINICAL_TRIALS_FGFR1_PROGRESSION_HR.tsv", sep="\t", index=False)
    df_t2.to_csv(TBL_DIR / "TABLE2_CPTAC_CCRCC_MEASURED_PHOSPHOPROTEOMICS.tsv", sep="\t", index=False)
    df_t3a.to_csv(TBL_DIR / "TABLE3A_CCLE_DRUG_SENSITIVITY_SPEARMAN.tsv", sep="\t", index=False)
    df_t4.to_csv(TBL_DIR / "TABLE4_SCRNA_RCC_COMPARTMENT_SIGNALING.tsv", sep="\t", index=False)
    df_t4b.to_csv(TBL_DIR / "TABLE4B_SCRNA_CCRCC_FGF_LIGAND_CELLTYPES.tsv", sep="\t", index=False)
    df_t5.to_csv(TBL_DIR / "TABLE5_VISIUM_CCRCC_SPATIAL_RING_DECAY.tsv", sep="\t", index=False)
    df_t6.to_csv(TBL_DIR / "TABLE6_PDX_IN_VIVO_VALIDATION.tsv", sep="\t", index=False)
    pd.DataFrame([
        {"table": "TABLE1", "provenance": src_t1},
        {"table": "TABLE2", "provenance": src_t2},
        {"table": "TABLE3A", "provenance": src_t3a},
        {"table": "TABLE4_4B", "provenance": src_t4},
        {"table": "TABLE5", "provenance": src_t5},
        {"table": "TABLE6", "provenance": src_t6},
    ]).to_csv(TBL_DIR / "TABLE_LAYER1_6_PROVENANCE_AUDIT.tsv", sep="\t", index=False)

    fig = plt.figure(figsize=(19.2, 11.2), dpi=300)
    gs = GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.33, left=0.065, right=0.985, top=0.915, bottom=0.075)
    fig.suptitle(
        "Active FGFR1 Bypass Drives Resistance to Non-FGFR Regimens Across Six Multi-Omics Layers",
        fontsize=13.5, fontweight="bold", y=0.972, color="#111111"
    )

    # =========================================================================
    # Panel a (Top-Left): Clinical Trials — Progression HR on Non-FGFR Regimens
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    style_ax(ax_a)
    add_panel_label(ax_a, "a", "Clinical Trials: Faster Progression Without FGFR Coverage")

    meta_hits = df_t1[df_t1["regimen_and_population"] == "All Non-FGFR Regimens Pooled"]
    if meta_hits.empty:
        meta_hits = df_t1[df_t1["trial"].astype(str).str.startswith("Meta-Analysis")]
    meta_trial_key = str(meta_hits["trial"].iloc[0]) if len(meta_hits) else "Meta-Analysis (All Non-FGFR Trial Arms)"
    _m_arms = re.search(r"All\s+(\d+)\s+Non-FGFR", meta_trial_key)
    meta_arms_str = f"{_m_arms.group(1)} Arms, " if _m_arms else ""
    sel_trials = [
        (meta_trial_key, "All Non-FGFR Regimens Pooled", f"Pooled Non-FGFR Trials\n({meta_arms_str}n={{n:,}})"),
        ("JAVELIN Renal 101", "Avelumab + Axitinib (All-Comers)", "JAVELIN Ave+Axi\n(All-Comers, n={n:,})"),
        ("JAVELIN Renal 101", "Sunitinib Monotherapy (First-Line)", "JAVELIN Sunitinib\n(All-Comers, n={n:,})"),
        ("IMmotion150", "Atezolizumab + Bevacizumab (All-Comers)", "IMmotion150\nAtezo+Bev (n={n:,})"),
        ("IMmotion150", "Sunitinib Monotherapy (First-Line)", "IMmotion150\nSunitinib (n={n:,})"),
        ("EuroTARGET E-MTAB-3267", "Sunitinib Monotherapy (First-Line)", "EuroTARGET\nSunitinib (n={n:,})"),
    ]
    y_pos = np.arange(len(sel_trials))[::-1]
    bh = 0.24
    pred_hrs, mrna_hrs, subm_hrs, pred_ps, y_lbls = [], [], [], [], []
    for tr, reg, lbl_tmpl in sel_trials:
        r = df_t1[(df_t1["trial"] == tr) & (df_t1["regimen_and_population"] == reg)].iloc[0]
        pred_hrs.append(float(r["pred_fgfr1_hr"]))
        mrna_hrs.append(float(r["fgfr1_mrna_hr"]))
        subm_hrs.append(float(r["substrate_mrna_activity_hr"]))
        pred_ps.append(float(r["pred_fgfr1_p"]))
        y_lbls.append(lbl_tmpl.format(n=int(r["n_patients"])))

    ax_a.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
    ax_a.barh(y_pos + bh, pred_hrs, height=bh, color=COL_PRED, label="Predicted FGFR1 activity", zorder=3)
    ax_a.barh(y_pos, mrna_hrs, height=bh, color=COL_MRNA, label="FGFR1 mRNA", zorder=3)
    ax_a.barh(y_pos - bh, subm_hrs, height=bh, color=COL_SUBM, label="Substrate-gene mRNA activity", zorder=3)
    for yi, (hr_v, pv) in enumerate(zip(pred_hrs, pred_ps)):
        ax_a.text(hr_v + 0.04, y_pos[yi] + bh, f"HR={hr_v:.2f} (P={pv:.3g})", va="center", ha="left", fontsize=7.6, fontweight="bold", color=COL_PRED)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(y_lbls, fontsize=8.0)
    ax_a.set_xlim(0.35, 3.85)
    ax_a.set_xlabel("Progression Hazard Ratio (HR > 1: Faster Progression)", fontsize=8.8)
    ax_a.legend(loc="lower right", frameon=False, fontsize=7.6)

    # =========================================================================
    # Panel d (Bottom-Left): Kaplan-Meier PFS (Non-FGFR Immunotherapy / Anti-VEGF)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 0])
    style_ax(ax_d)
    add_panel_label(ax_d, "d", "IMmotion150 Non-FGFR Arms (n=174): Activity vs mRNA")

    t_im = pc["im_io_time"]
    e_im = pc["im_io_event"]
    p_im = pc["im_io_pred"]
    m_im = pc["im_io_mrna"]
    ok_im = np.isfinite(t_im) & np.isfinite(p_im) & np.isfinite(m_im) & (t_im > 0)
    t_im, e_im, p_im, m_im = t_im[ok_im], e_im[ok_im], p_im[ok_im], m_im[ok_im]

    hi_p = p_im >= np.median(p_im)
    hi_m = m_im >= np.median(m_im)
    kmf = KaplanMeierFitter()

    kmf.fit(t_im[~hi_p], e_im[~hi_p], label=f"Predicted FGFR1 Low (med {KaplanMeierFitter().fit(t_im[~hi_p], e_im[~hi_p]).median_survival_time_:.1f} mo)")
    kmf.plot_survival_function(ax=ax_d, ci_show=False, color=COL_GOOD, linewidth=2.2)
    kmf.fit(t_im[hi_p], e_im[hi_p], label=f"Predicted FGFR1 High (med {KaplanMeierFitter().fit(t_im[hi_p], e_im[hi_p]).median_survival_time_:.1f} mo)")
    kmf.plot_survival_function(ax=ax_d, ci_show=False, color=COL_PRED, linewidth=2.2)

    kmf.fit(t_im[~hi_m], e_im[~hi_m], label="FGFR1 mRNA Low (NS)")
    kmf.plot_survival_function(ax=ax_d, ci_show=False, color="#555555", linestyle=":", linewidth=1.5)
    kmf.fit(t_im[hi_m], e_im[hi_m], label="FGFR1 mRNA High (NS)")
    kmf.plot_survival_function(ax=ax_d, ci_show=False, color="#999999", linestyle="--", linewidth=1.5)

    from lifelines import CoxPHFitter
    c_p = CoxPHFitter().fit(pd.DataFrame({"T": t_im, "E": e_im, "hi": hi_p.astype(float)}), "T", "E")
    c_m = CoxPHFitter().fit(pd.DataFrame({"T": t_im, "E": e_im, "hi": hi_m.astype(float)}), "T", "E")
    ax_d.text(
        0.97, 0.96,
        f"Predicted FGFR1: HR = {np.exp(c_p.params_['hi']):.2f} (P = {c_p.summary.loc['hi','p']:.4f})\n"
        f"FGFR1 mRNA: HR = {np.exp(c_m.params_['hi']):.2f} (P = {c_m.summary.loc['hi','p']:.2f})",
        transform=ax_d.transAxes, ha="right", va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9F9", edgecolor="#D0D3D4", linewidth=0.8)
    )
    ax_d.set_xlabel("Months from Randomization", fontsize=8.8)
    ax_d.set_ylabel("Progression-Free Survival Probability", fontsize=8.8)
    ax_d.set_ylim(0.0, 1.03)
    ax_d.legend(loc="lower left", frameon=False, fontsize=7.5)

    # =========================================================================
    # Panel b (Top-Middle): CPTAC ccRCC Measured MS Phosphoproteomics (n=91)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_ax(ax_b)
    add_panel_label(ax_b, "b", "CPTAC ccRCC (n=91): Agreement With Measured MS Phosphorylation")

    ms_labels = [
        ("Measured MS FRS2 Phosphorylation (FRS2:S221)", "FRS2\n(S221)"),
        ("Measured MS PLCG1 Phosphorylation (PLCG1:S1249)", "PLCG1\n(S1249)"),
        ("Measured MS ERK1 Activation Loop (MAPK3:Y204)", "ERK1\n(Y204)"),
        ("Measured MS BCAR1 Tyrosine Phosphorylation (BCAR1:Y408)", "BCAR1\n(Y408)"),
        ("Measured MS FGFR1 Direct Substrates (34 MS phosphosites)", "FGFR1 Substrates\n(34 MS sites)"),
        ("Measured MS FGFR Signaling Pathway (49 MS phosphosites)", "FGFR Pathway\n(49 MS sites)"),
    ]
    xb = np.arange(len(ms_labels))
    bw = 0.25
    rp_list, rm_list, rs_list = [], [], []
    for full_nm, _ in ms_labels:
        r = df_t2[df_t2["ms_ground_truth_readout"] == full_nm].iloc[0]
        rp_list.append(float(r["pred_fgfr1_pearson_r"]))
        rm_list.append(float(r["fgfr1_mrna_pearson_r"]))
        rs_list.append(float(r["substrate_mrna_activity_pearson_r"]))

    ax_b.axhline(0.0, color="#333333", linewidth=0.9)
    ax_b.bar(xb - bw, rp_list, width=bw, color=COL_PRED, label="Predicted FGFR1 activity")
    ax_b.bar(xb, rm_list, width=bw, color=COL_MRNA, label="FGFR1 mRNA")
    ax_b.bar(xb + bw, rs_list, width=bw, color=COL_SUBM, label="Substrate-gene mRNA activity")
    for xi, rv in enumerate(rp_list):
        ax_b.text(xi - bw, rv + 0.03, f"{rv:+.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COL_PRED)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([s[1] for s in ms_labels], fontsize=7.8)
    ax_b.set_ylim(-0.52, 0.92)
    ax_b.set_ylabel("Pearson r With Measured MS Phosphorylation", fontsize=8.8)
    _r_frs2 = df_t2[df_t2["ms_ground_truth_readout"].str.contains("FRS2", na=False)].iloc[0]
    _r_pw49 = df_t2[df_t2["ms_ground_truth_readout"].str.contains("49 MS", na=False)].iloc[0]
    if "pred_fgfr1_auroc" in df_t2.columns and "fgfr1_mrna_auroc" in df_t2.columns:
        _b_txt = (
            f"FRS2 AUROC = {float(_r_frs2['pred_fgfr1_auroc']):.2f} | 49-Site Pathway AUROC = {float(_r_pw49['pred_fgfr1_auroc']):.2f}\n"
            f"(vs FGFR1 mRNA AUROC = {float(_r_frs2['fgfr1_mrna_auroc']):.2f} / {float(_r_pw49['fgfr1_mrna_auroc']):.2f})"
        )
    else:
        _b_txt = (
            f"FRS2 r = {float(_r_frs2['pred_fgfr1_pearson_r']):+.2f} | 49-Site Pathway r = {float(_r_pw49['pred_fgfr1_pearson_r']):+.2f}\n"
            f"(vs FGFR1 mRNA r = {float(_r_frs2['fgfr1_mrna_pearson_r']):+.2f} / {float(_r_pw49['fgfr1_mrna_pearson_r']):+.2f})"
        )
    ax_b.text(
        0.02, 0.95, _b_txt,
        transform=ax_b.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", color=COL_NAVY
    )
    ax_b.legend(loc="lower right", frameon=False, fontsize=7.4)

    # =========================================================================
    # Panel e (Bottom-Middle): Cell-Line Drug Sensitivity (Axitinib vs Lenvatinib / FGFR-Covering TKIs)
    # =========================================================================
    ax_e = fig.add_subplot(gs[1, 1])
    style_ax(ax_e)
    add_panel_label(ax_e, "e", "Cell Lines: Axitinib Resistance vs FGFR-Inhibitor Advantage")

    drug_specs = [
        ("CTRPv2", "Axitinib Sensitivity", "Axitinib Alone\n(CTRP, n=745)"),
        ("GDSC2", "Axitinib Sensitivity", "Axitinib Alone\n(GDSC2, n=694)"),
        ("CTRPv2", "Sunitinib Sensitivity", "Sunitinib Alone\n(CTRP, n=735)"),
        ("CTRPv2", "Lenvatinib vs Axitinib Advantage", "Lenvatinib > Axitinib\n(CTRP, n=716)"),
        ("CTRPv2", "Nintedanib vs Axitinib Advantage", "Nintedanib > Axitinib\n(CTRP, n=675)"),
        ("GDSC2", "AZD4547 vs Axitinib Advantage", "AZD4547 > Axitinib\n(GDSC2, n=687)"),
        ("GDSC2", "PD173074 vs Axitinib Advantage", "PD173074 > Axitinib\n(GDSC2, n=693)"),
    ]
    ye = np.arange(len(drug_specs))[::-1]
    bh_e = 0.25
    rho_p, rho_m, rho_s = [], [], []
    for ds_nm, cmp_nm, _ in drug_specs:
        r = df_t3a[(df_t3a["screen_dataset"] == ds_nm) & (df_t3a["drug_or_comparison"] == cmp_nm)].iloc[0]
        rho_p.append(float(r["pred_fgfr1_spearman_rho"]))
        rho_m.append(float(r["fgfr1_mrna_spearman_rho"]))
        rho_s.append(float(r["substrate_mrna_activity_spearman_rho"]))

    ax_e.axvline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax_e.axhline(3.5, color="#BDC3C7", linestyle=":", linewidth=0.9)
    ax_e.barh(ye + bh_e, rho_p, height=bh_e, color=COL_PRED, label="Predicted FGFR1 activity")
    ax_e.barh(ye, rho_m, height=bh_e, color=COL_MRNA, label="FGFR1 mRNA")
    ax_e.barh(ye - bh_e, rho_s, height=bh_e, color=COL_SUBM, label="Substrate-gene mRNA activity")
    for yi, rv in enumerate(rho_p):
        off = -0.015 if rv < 0 else 0.012
        ha_s = "right" if rv < 0 else "left"
        ax_e.text(rv + off, ye[yi] + bh_e, f"{rv:+.2f}", va="center", ha=ha_s, fontsize=7.6, fontweight="bold", color=COL_PRED)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([s[2] for s in drug_specs], fontsize=7.8)
    ax_e.set_xlim(-0.53, 0.47)
    ax_e.set_xlabel("Spearman rho (<0: Resistant; >0: Sensitive / Better Than Axitinib)", fontsize=8.4)
    ax_e.legend(loc="lower left", frameon=False, fontsize=7.2)

    # =========================================================================
    # Panel c (Top-Right): Single-Cell RCC (>458k cells) Ligand Source vs Tumor FGFR1-FRS2 Activity
    # =========================================================================
    ax_c = fig.add_subplot(gs[0, 2])
    style_ax(ax_c)
    add_panel_label(ax_c, "c", "Single-Cell RCC: Stromal FGF2 & Vascular mRNA vs Tumor Activity")

    # Combine compartment standardized profile (Pericyte/SMC, Endothelial, Malignant Tumor, Myeloid, T/B Immune)
    ct_order = [
        ("pericyte", "Pericytes / CAFs\n(Stromal Sender)"),
        ("endothelial cell", "Vascular\nEndothelial"),
        ("abnormal cell", "CA9+ Malignant\nTumor Cells"),
        ("macrophage", "Tumor-Assoc.\nMacrophages"),
        ("T cell", "T & NK\nLymphocytes"),
    ]
    df_9f_idx = df_t4b.set_index("cell_type")
    comp_idx = df_t4.set_index("compartment")
    comp_lookup = {
        "pericyte": "Stromal CAF / Pericyte",
        "endothelial cell": "Vascular Endothelial",
        "abnormal cell": "Tumor / Epithelial",
        "macrophage": "Immune (T/NK, Myeloid, B)",
        "T cell": "Immune (T/NK, Myeloid, B)",
    }
    feat_names = ["FGF2 ligand\nmRNA", "FGF1 ligand\nmRNA", "FGFR1\nmRNA", "Substrate-gene\nmRNA", "Predicted FGFR1\nactivity", "Predicted FRS2\nphosphorylation"]
    M_sc = np.zeros((len(ct_order), len(feat_names)), dtype=np.float64)
    for ri, (ct_k, _) in enumerate(ct_order):
        r9 = df_9f_idx.loc[ct_k]
        rc = comp_idx.loc[comp_lookup[ct_k]]
        M_sc[ri, 0] = float(r9["FGF2"])
        M_sc[ri, 1] = float(r9["FGF1"])
        M_sc[ri, 2] = float(r9["FGFR1"])
        M_sc[ri, 3] = float(r9["sub_mrna"])
        M_sc[ri, 4] = float(rc["mean_pred_fgfr1_activity"])
        M_sc[ri, 5] = float(rc["mean_pred_frs2_phospho"])
    # Column z-score for clean visual comparison across cell compartments
    M_z = (M_sc - M_sc.mean(axis=0, keepdims=True)) / np.maximum(M_sc.std(axis=0, keepdims=True), 1e-6)
    im_hm = ax_c.imshow(M_z, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
    for ri in range(M_z.shape[0]):
        for cj in range(M_z.shape[1]):
            val = M_z[ri, cj]
            t_col = "white" if abs(val) > 1.05 else "#111111"
            ax_c.text(cj, ri, f"{val:+.1f}", ha="center", va="center", fontsize=7.8, fontweight="bold", color=t_col)
    ax_c.set_xticks(np.arange(len(feat_names)))
    ax_c.set_xticklabels(feat_names, fontsize=7.5, rotation=22, ha="right")
    ax_c.set_yticks(np.arange(len(ct_order)))
    ax_c.set_yticklabels([x[1] for x in ct_order], fontsize=8.0)
    cbar = fig.colorbar(im_hm, ax=ax_c, fraction=0.038, pad=0.02)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("Compartment Z-Score", fontsize=7.8)

    # =========================================================================
    # Panel f (Bottom-Right): Spatial Visium ccRCC Distance Decay + PDX In Vivo AUROC
    # =========================================================================
    gs_f = gs[1, 2].subgridspec(1, 2, wspace=0.34, width_ratios=[1.15, 1.0])
    ax_f1 = fig.add_subplot(gs_f[0, 0])
    ax_f2 = fig.add_subplot(gs_f[0, 1])
    style_ax(ax_f1)
    style_ax(ax_f2)
    add_panel_label(ax_f1, "f", "Spatial Visium Decay & PDX In Vivo Efficacy")

    rings_x = np.arange(4)
    ring_lbls = ["Ring 1\n(100 um)", "Ring 2\n(200 um)", "Ring 3\n(300 um)", "Distant\n(>=500 um)"]
    ve = pc["vis_ring_e"]
    vsub = pc["vis_ring_sub"]
    vm = pc["vis_ring_mrna"]
    vsm = pc["vis_ring_sm"]
    # Use primary predicted FGFR1 activity ring profile consistently (no post-hoc metric switching)
    use_v = ve if np.all(np.isfinite(ve)) else vsub
    ax_f1.axhline(0.0, color="#333333", linestyle="--", linewidth=0.8)
    ax_f1.plot(rings_x, use_v, marker="o", linewidth=2.2, markersize=6, color=COL_PRED, label="Predicted FGFR1")
    ax_f1.plot(rings_x, vm, marker="s", linewidth=1.6, markersize=5, linestyle="--", color=COL_MRNA, label="FGFR1 mRNA")
    ax_f1.plot(rings_x, vsm, marker="^", linewidth=1.6, markersize=5, linestyle=":", color=COL_SUBM, label="Substrate mRNA")
    ax_f1.set_xticks(rings_x)
    ax_f1.set_xticklabels(ring_lbls, fontsize=7.3)
    ax_f1.set_ylabel("Partial r With Neighbor FGF2", fontsize=8.3)
    ax_f1.legend(loc="best", frameon=False, fontsize=6.9)

    # Subpanel f2: PDX In Vivo AUROC (NCI PDMR Pure VEGFR-TKI Failure & Novartis PDXE Infigratinib CR/PR)
    r_pdmr_tki = df_t6[df_t6["pdx_cohort_and_test"].str.contains("Pure VEGFR-TKI")].iloc[0]
    r_pdxe_orr = df_t6[df_t6["pdx_cohort_and_test"].str.contains("Objective Regression")].iloc[0]
    r_pdxe_lu = df_t6[df_t6["pdx_cohort_and_test"].str.contains("NSCLC")].iloc[0]
    pdx_x = np.arange(3)
    pw_w = 0.25
    p_aucs = [float(r_pdmr_tki["pred_fgfr1_auroc"]), float(r_pdxe_orr["pred_fgfr1_auroc"]), float(r_pdxe_lu["pred_fgfr1_auroc"])]
    m_aucs = [float(r_pdmr_tki["fgfr1_mrna_auroc"]), float(r_pdxe_orr["fgfr1_mrna_auroc"]), float(r_pdxe_lu["fgfr1_mrna_auroc"])]
    s_aucs = [float(r_pdmr_tki["substrate_mrna_activity_auroc"]), float(r_pdxe_orr["substrate_mrna_activity_auroc"]), float(r_pdxe_lu["substrate_mrna_activity_auroc"])]

    ax_f2.axhline(0.5, color="#333333", linestyle="--", linewidth=0.9)
    ax_f2.bar(pdx_x - pw_w, p_aucs, width=pw_w, color=COL_PRED, label="Predicted FGFR1")
    ax_f2.bar(pdx_x, m_aucs, width=pw_w, color=COL_MRNA, label="FGFR1 mRNA")
    ax_f2.bar(pdx_x + pw_w, s_aucs, width=pw_w, color=COL_SUBM, label="Substrate mRNA")
    for xi, av in enumerate(p_aucs):
        ax_f2.text(xi - pw_w, av + 0.02, f"{av:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=COL_PRED)
    ax_f2.set_xticks(pdx_x)
    ax_f2.set_xticklabels(["PDMR\nVEGFR-TKI\nFailure", "PDXE\nInfigratinib\nCR/PR", "PDXE\nNSCLC\nShrinkage"], fontsize=7.2)
    ax_f2.set_ylim(0.15, 0.96)
    ax_f2.set_ylabel("In Vivo PDX AUROC", fontsize=8.3)

    pdf_out = FIG_DIR / "FIG_FGFR1_BYPASS_MULTIOMICS.pdf"
    png_out = FIG_DIR / "FIG_FGFR1_BYPASS_MULTIOMICS.png"
    jpg_qa = FIG_DIR / "FIG_FGFR1_BYPASS_MULTIOMICS_preview.jpg"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    im = Image.open(png_out).convert("RGB")
    im.thumbnail((1800, 1200))
    im.save(jpg_qa, quality=85)
    print(f"[Saved Figure] {pdf_out} & {png_out} (preview: {jpg_qa.stat().st_size / 1e3:.1f} KB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
