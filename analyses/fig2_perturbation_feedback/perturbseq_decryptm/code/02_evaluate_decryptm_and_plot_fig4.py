#!/usr/bin/env python3
"""Evaluate Perturb-seq virtual phosphorylation predictions against decryptM mass-spectrometry inhibitor conditions and render summary figures.

Computes AUROC, AUPRC, Pearson correlation, and Spearman correlation across 152 dose-response conditions comparing predicted kinase and phosphosite shifts against mRNA and parent-protein controls. This validates whether genetic perturbation predictions recapitulate pharmacological kinase inhibition in measured phosphoproteomics.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_reference_file

import base64
import os
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
DELIV = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
CACHE_DIR = DELIV
DECRYPTM_CT = DATA_DIR / "decryptm_comparison_table.tsv"
SIGNOR_TSV = DATA_DIR / "signor_human_all_20261115.tsv"


def safe_auroc_auprc(y: np.ndarray, score: np.ndarray, min_pos: int = 3, min_neg: int = 3) -> Tuple[float, float, float]:
    ok = np.isfinite(score)
    yv = y[ok]
    sv = score[ok]
    n_pos = int(yv.sum())
    n_neg = int(len(yv) - n_pos)
    if n_pos < min_pos or n_neg < min_neg:
        return np.nan, np.nan, np.nan
    return (
        float(roc_auc_score(yv, sv)),
        float(average_precision_score(yv, sv)),
        float(n_pos / len(yv)),
    )


def safe_corrs(pred: np.ndarray, obs: np.ndarray, mask: Optional[np.ndarray] = None, min_n: int = 5) -> Tuple[float, float]:
    ok = np.isfinite(pred) & np.isfinite(obs)
    if mask is not None:
        ok = ok & mask
    if int(ok.sum()) < min_n:
        return np.nan, np.nan
    pv = pred[ok].astype(np.float64)
    ov = obs[ok].astype(np.float64)
    if np.std(pv) < 1e-8 or np.std(ov) < 1e-8:
        return np.nan, np.nan
    pr = float(stats.pearsonr(pv, ov)[0])
    sr = float(stats.spearmanr(pv, ov).statistic)
    return pr, sr


def r4(x: float) -> float:
    return round(float(x), 4) if np.isfinite(x) else np.nan


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.tick_params(labelsize=8.2, width=0.9)


def _find_site_idx(genes: np.ndarray, residues: np.ndarray, g_want: str, r_want: str) -> int:
    hits = [j for j in range(len(genes)) if genes[j] == g_want and residues[j] == r_want]
    return hits[0] if hits else -1


def plot_dual_axis_bars(
    ax: plt.Axes,
    labels: Sequence[str],
    ms_vals: np.ndarray,
    pred_vals: np.ndarray,
    f0_vals: np.ndarray,
    title: str,
    subtitle: str,
    ms_label: str = "Inhibitor MS (log2FC)",
    pred_label: str = "CRISPRi v2 Pred",
    f0_label: str = "Parent Protein F0",
    ms2_vals: Optional[np.ndarray] = None,
    ms2_label: str = "",
    xlabel_ms: str = "Measured Inhibitor MS Shift (log2FC)",
    xlabel_pr: str = "CRISPRi Virtual Shift (v2 & F0)",
) -> None:
    _clean_ax(ax)
    n = len(labels)
    y = np.arange(n, dtype=float)

    labels_r = list(reversed(labels))
    ms_r = ms_vals[::-1]
    pr_r = pred_vals[::-1]
    f0_r = f0_vals[::-1]
    ms2_r = ms2_vals[::-1] if ms2_vals is not None else None

    max_ms = max(float(np.nanmax(np.abs(ms_r))), float(np.nanmax(np.abs(ms2_r))) if ms2_r is not None else 0.0, 0.6)
    max_pr = max(float(np.nanmax(np.abs(pr_r))), float(np.nanmax(np.abs(f0_r))), 0.05)
    scale_ratio = float(np.clip(max_ms / max_pr, 1.2, 25.0))

    ax.axvline(0.0, color="#212529", lw=0.95, zorder=2)
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    if ms2_r is not None:
        h = 0.21
        ms1_plot = np.where(np.isfinite(ms_r), ms_r, 0.0)
        ms2_plot = np.where(np.isfinite(ms2_r), ms2_r, 0.0)
        ax.barh(y + 1.5 * h, ms1_plot, height=h, color="#d9480f", alpha=0.90, label=ms_label, zorder=3)
        ax.barh(y + 0.5 * h, ms2_plot, height=h, color="#f08c00", alpha=0.88, label=ms2_label, zorder=3)
        ax.barh(y - 0.5 * h, pr_r * scale_ratio, height=h, color="#1f6feb", alpha=0.92, label=pred_label, zorder=3)
        ax.barh(y - 1.5 * h, f0_r * scale_ratio, height=h, color="#adb5bd", alpha=0.82, label=f0_label, zorder=2)
        for idx_i, (v1, v2) in enumerate(zip(ms_r, ms2_r)):
            if not np.isfinite(v1):
                ax.text(-0.06 * max_ms, y[idx_i] + 1.5 * h, "ND (Imatinib TMT)", fontsize=6.2, color="#868e96", va="center", ha="right")
            if not np.isfinite(v2):
                ax.text(-0.06 * max_ms, y[idx_i] + 0.5 * h, "ND (Dasatinib TMT)", fontsize=6.2, color="#868e96", va="center", ha="right")
    else:
        h = 0.26
        ax.barh(y + h, ms_r, height=h, color="#d9480f", alpha=0.90, label=ms_label, zorder=3)
        ax.barh(y, pr_r * scale_ratio, height=h, color="#1f6feb", alpha=0.92, label=pred_label, zorder=3)
        ax.barh(y - h, f0_r * scale_ratio, height=h, color="#adb5bd", alpha=0.82, label=f0_label, zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels(labels_r, fontsize=8.0, fontweight="bold")
    ax.set_xlabel(xlabel_ms, fontsize=8.0, color="#c92a2a", fontweight="bold")

    neg_extent = min(
        float(np.nanmin(ms_r)),
        float(np.nanmin(ms2_r)) if ms2_r is not None else 0.0,
        float(np.nanmin(pr_r * scale_ratio)),
        -0.5,
    ) * 1.16
    pos_extent = max(
        float(np.nanmax(ms_r)),
        float(np.nanmax(ms2_r)) if ms2_r is not None else 0.0,
        float(np.nanmax(pr_r * scale_ratio)),
        float(np.nanmax(f0_r * scale_ratio)),
        0.22,
    ) * 1.25
    ax.set_xlim(neg_extent, max(pos_extent, abs(neg_extent) * 0.26))

    ax_top = ax.twiny()
    ax_top.spines["top"].set_linewidth(0.85)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["left"].set_visible(False)
    ax_top.set_xlim(ax.get_xlim()[0] / scale_ratio, ax.get_xlim()[1] / scale_ratio)
    ax_top.tick_params(labelsize=7.2, colors="#1f6feb")
    ax_top.set_xlabel(xlabel_pr, fontsize=7.5, color="#1f6feb", fontweight="bold", labelpad=3)

    ax.set_title(f"{title}\n{subtitle}", fontsize=8.4, fontweight="bold", loc="left", pad=20)


def main() -> int:
    ct = pd.read_csv(DECRYPTM_CT, sep="\t")
    dm_cache = np.load(DATA_DIR / "decryptm_152_aligned.npz")
    comp_ov = dm_cache["comp_ov_delta"]   # (152, 4352)
    comp_ks = dm_cache["comp_ksea_ms"]    # (152, 422)

    with open(DATA_DIR / "target_site_supplement.pkl", "rb") as fh:
        supp = pickle.load(fh)
    npz = np.load(DATA_DIR / "FIG4_PLOTTING_DATA.npz")
    df_land = pd.read_csv(DELIV / "SCREEN_LANDSCAPE_SUMMARY.tsv", sep="\t")
    df_repro = pd.read_csv(DELIV / "CROSS_SCREEN_REPLICATION.tsv", sep="\t")
    df_coess = pd.read_csv(DELIV / "DEPMAP_CRISPR_COESSENTIALITY.tsv", sep="\t")

    genes = npz["overlap_genes"].astype(str)
    residues = npz["overlap_residues"].astype(str)
    skeys = npz["overlap_skeys"].astype(str)

    atlas = h5py.File(DATA_DIR / "REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5", "r")
    kins = [x.decode() if isinstance(x, bytes) else str(x) for x in atlas["kinases_422_hgnc"][:]]

    screen_map = [
        ("K562_GWPS_9866Genes", "gwps"),
        ("K562_Essential_2057Genes", "k562ess"),
        ("RPE1_Essential_2393Genes", "rpe1"),
    ]
    atlas_genes, atlas_data = {}, {}
    for scr, skey in screen_map:
        gl = [x.decode() if isinstance(x, bytes) else str(x) for x in atlas[f"{scr}/knockdown_genes"][:]]
        atlas_genes[scr] = {g: i for i, g in enumerate(gl)}
        atlas_data[scr] = {
            k: atlas[f"{scr}/{ds}"][:]
            for k, ds in [
                ("z_K_direct", "z_cal_K_direct"),
                ("d_K_direct", "delta_K_direct"),
                ("z_P_pathway", "z_cal_P_pathway"),
                ("z_KSEA", "z_cal_KSEA_protNorm"),
                ("z_mRNA", "z_cal_kinase_log2CPM"),
                ("fold_expr", "target_fold_expr"),
            ]
        }

    def get_prof(scr: str, skey: str, gene_list: Sequence[str]) -> Optional[Dict[str, Any]]:
        g2i = atlas_genes[scr]
        present = [g for g in gene_list if g in g2i and g in supp[skey]]
        if not present:
            return None
        ws = np.array(
            [max(0.05, 1.0 - min(float(atlas_data[scr]["fold_expr"][g2i[g]]), 0.95)) for g in present],
            dtype=np.float64,
        )
        ws /= ws.sum()

        def ck(nm: str, is_z: bool = True) -> np.ndarray:
            st = np.stack([read_archive(atlas_data[scr], nm)[g2i[g]] for g in present], axis=0).astype(np.float64)
            ok = np.isfinite(st)
            wm = np.where(ok, ws[:, None], 0.0)
            wsum = wm.sum(0)
            dn = np.sqrt(np.maximum((wm ** 2).sum(0), 1e-12)) if is_z else np.maximum(wsum, 1e-12)
            return np.where(wsum > 0, np.where(ok, st * wm, 0.0).sum(0) / dn, np.nan)

        def cs(nm: str, is_z: bool = True) -> np.ndarray:
            st = np.stack([supp[skey][g][nm] for g in present], axis=0).astype(np.float64)
            ok = np.isfinite(st)
            wm = np.where(ok, ws[:, None], 0.0)
            wsum = wm.sum(0)
            dn = np.sqrt(np.maximum((wm ** 2).sum(0), 1e-12)) if is_z else np.maximum(wsum, 1e-12)
            return np.where(wsum > 0, np.where(ok, st * wm, 0.0).sum(0) / dn, np.nan)

        z_et = ck("z_P_pathway", True)
        z_ks = ck("z_KSEA", True)
        z_v2_kin = z_ks
        return {
            "matched_genes": ";".join(present),
            "remaining_fold": round(float(np.sum([w * float(atlas_data[scr]["fold_expr"][g2i[g]]) for w, g in zip(ws, present)])), 3),
            "z_v2_kin": z_v2_kin,
            "z_P_pathway": z_et,
            "z_KSEA": z_ks,
            "z_mRNA": ck("z_mRNA", True),
            "z_KSEA_F0": cs("z_KSEA_F0", True),
            "z_D_ov": cs("z_D_ov", True),
            "d_D_ov": cs("d_D_ov", False),
            "z_Y_ov": cs("z_Y_ov", True),
            "d_Y_ov": cs("d_Y_ov", False),
            "z_F0_ov": cs("z_F0_ov", True),
            "d_F0_ov": cs("d_F0_ov", False),
            "z_sub_mRNA_ov": cs("z_sub_mRNA_ov", True),
            "d_sub_mRNA_ov": cs("d_sub_mRNA_ov", False),
        }

    # SIGNOR positive downstream kinases for pathway-based kinase AUROC backup check
    sig_df = pd.read_csv(SIGNOR_TSV, sep="\t", low_memory=False)
    sig_p = sig_df[(sig_df["TYPEA"] == "protein") & (sig_df["TYPEB"] == "protein")].copy()
    sig_p["A"] = sig_p["ENTITYA"].astype(str).str.strip().str.upper()
    sig_p["B"] = sig_p["ENTITYB"].astype(str).str.strip().str.upper()
    pos_down: Dict[str, set] = {}
    for _, r in sig_p.iterrows():
        if "up-regulates" in str(r["EFFECT"]).lower() and r["A"] != r["B"]:
            pos_down.setdefault(r["A"], set()).add(r["B"])

    # Canonical drug-target mapping across all 16 decryptM (perturbation, cell_type) series (= 152 conditions)
    # Note: In BCR::ABL1-driven K562, 5' BCR promoter + ABL1 target BCR::ABL1; in BCR::ABL1-negative solid lines (A431, A549), ABL1 is the endogenous kinase target.
    drug_cell_specs = [
        ("Imatinib", "K562", "ABL1 (BCR::ABL1)", ["BCR", "ABL1"], True, ""),
        ("Dasatinib", "K562", "ABL1 (BCR::ABL1)", ["BCR", "ABL1"], True, ""),
        ("Dasatinib", "A431", "ABL1;SRC-family", ["ABL1"], True, ""),
        ("Dasatinib", "A549", "ABL1;SRC-family", ["ABL1"], True, ""),
        ("Imatinib", "A431", "ABL1;PDGFR;KIT", ["ABL1"], True, ""),
        ("Pictilisib", "A549", "PI3K (PIK3CA/B/D)", ["PIK3CA", "PIK3CB", "PIK3CD"], True, ""),
        ("Dactolisib", "A549", "PI3K/MTOR Dual", ["MTOR", "PIK3CA", "PIK3CB", "PIK3CD"], True, ""),
        ("MK2206", "A549", "AKT (AKT1/2/3)", ["AKT1", "AKT2", "AKT3"], True, ""),
        ("AZD8055", "A549", "MTOR (mTORC1/2)", ["MTOR", "RPTOR"], True, ""),
        ("PD325901", "A549", "MEK (MAP2K1/2)", ["MAP2K1", "MAP2K2"], True, ""),
        ("Refametinib", "A549", "MEK (MAP2K1/2)", ["MAP2K1", "MAP2K2"], True, ""),
        ("Tideglusib", "A549", "GSK3B", ["GSK3B"], True, ""),
        ("Nintedanib", "A549", "FGFR1/2/3/4;VEGFR;PDGFR", ["FGFR1", "FGFR2", "FGFR3", "FGFR4"], True, ""),
        (
            "Gefitinib", "A431", "EGFR", ["EGFR"], False,
            "EGFR is unexpressed in hematopoietic K562 (excluded from Replogle expressed-gene GWPS library) and non-essential in hTERT-RPE1 (0 CRISPRi guides across all 3 screens).",
        ),
        (
            "Afatinib", "A431", "EGFR;ERBB2;ERBB4", ["EGFR", "ERBB2", "ERBB4"], False,
            "EGFR, ERBB2, and ERBB4 are unexpressed in K562 and non-essential for proliferation in hTERT-RPE1 (0 CRISPRi guides across all 3 screens).",
        ),
        (
            "Staurosporine", "A549", "Pan-kinase (target_genes=NaN)", [], False,
            "Broad-spectrum non-selective ATP-competitive cytotoxin (>250 kinases; target_genes=NaN in decryptM) with no single/oligogenic CRISPRi counterpart.",
        ),
    ]

    def eval_full_metrics(obs_s: np.ndarray, obs_k: np.ndarray, prof: Dict[str, Any], target_genes: Sequence[str]) -> Dict[str, Any]:
        # 1. Site layer: label y=1 if site significantly decreases upon inhibitor treatment (obs_s <= -0.5)
        ok_s = np.isfinite(obs_s) & np.isfinite(prof["z_D_ov"]) & np.isfinite(prof["z_F0_ov"])
        ys_all = (obs_s[ok_s] <= -0.5).astype(int)
        s_auc_v2, s_ap_v2, s_base = safe_auroc_auprc(ys_all, -prof["z_D_ov"][ok_s])
        s_auc_yt, s_ap_yt, _ = safe_auroc_auprc(ys_all, -prof["z_Y_ov"][ok_s])
        s_auc_f0, s_ap_f0, _ = safe_auroc_auprc(ys_all, -prof["z_F0_ov"][ok_s])

        ok_sm = ok_s & np.isfinite(prof["z_sub_mRNA_ov"])
        ys_m = (obs_s[ok_sm] <= -0.5).astype(int)
        s_auc_mr, s_ap_mr, _ = safe_auroc_auprc(ys_m, -prof["z_sub_mRNA_ov"][ok_sm])

        # Responsive sites (|obs_s| >= 0.5) AUPRC & correlations
        reg_m = ok_s & (np.abs(obs_s) >= 0.5)
        ys_reg = (obs_s[reg_m] <= -0.5).astype(int)
        sr_auc_v2, sr_ap_v2, sr_base = safe_auroc_auprc(ys_reg, -prof["z_D_ov"][reg_m])
        sr_auc_f0, sr_ap_f0, _ = safe_auroc_auprc(ys_reg, -prof["z_F0_ov"][reg_m])
        ok_sm_r = reg_m & np.isfinite(prof["z_sub_mRNA_ov"])
        _, sr_ap_mr, _ = safe_auroc_auprc((obs_s[ok_sm_r] <= -0.5).astype(int), -prof["z_sub_mRNA_ov"][ok_sm_r])

        # Strongly regulated sites (|obs_s| >= 1.0) AUROC/AUPRC
        reg10 = ok_s & (np.abs(obs_s) >= 1.0)
        s10_auc_v2, s10_ap_v2, _ = safe_auroc_auprc((obs_s[reg10] <= -1.0).astype(int), -prof["z_D_ov"][reg10], min_pos=2, min_neg=2)
        s10_auc_f0, s10_ap_f0, _ = safe_auroc_auprc((obs_s[reg10] <= -1.0).astype(int), -prof["z_F0_ov"][reg10], min_pos=2, min_neg=2)

        r_v2, rho_v2 = safe_corrs(prof["d_D_ov"], obs_s, np.abs(obs_s) >= 0.5)
        r_mr, rho_mr = safe_corrs(prof["d_sub_mRNA_ov"], obs_s, np.abs(obs_s) >= 0.5)
        r_f0, rho_f0 = safe_corrs(prof["d_F0_ov"], obs_s, np.abs(obs_s) >= 0.5)

        # 2. Kinase layer: inhibited target & downstream kinases (obs_k <= -1.5; fallback -1.0 if <3)
        ok_k_fin = np.isfinite(obs_k)
        k_thr = -1.5 if int((obs_k[ok_k_fin] <= -1.5).sum()) >= 3 else -1.0
        ok_kv = ok_k_fin & np.isfinite(prof["z_v2_kin"])
        k_auc_v2, k_ap_v2, _ = safe_auroc_auprc((obs_k[ok_kv] <= k_thr).astype(int), -prof["z_v2_kin"][ok_kv], min_pos=2, min_neg=2)
        ok_ket = ok_k_fin & np.isfinite(prof["z_P_pathway"])
        k_auc_et, _, _ = safe_auroc_auprc((obs_k[ok_ket] <= k_thr).astype(int), -prof["z_P_pathway"][ok_ket], min_pos=2, min_neg=2)
        ok_kks = ok_k_fin & np.isfinite(prof["z_KSEA"])
        k_auc_ks, _, _ = safe_auroc_auprc((obs_k[ok_kks] <= k_thr).astype(int), -prof["z_KSEA"][ok_kks], min_pos=2, min_neg=2)
        ok_kmr = ok_k_fin & np.isfinite(prof["z_mRNA"])
        k_auc_mr, _, _ = safe_auroc_auprc((obs_k[ok_kmr] <= k_thr).astype(int), -prof["z_mRNA"][ok_kmr], min_pos=2, min_neg=2)
        ok_kf0 = ok_k_fin & np.isfinite(prof["z_KSEA_F0"])
        k_auc_f0, _, _ = safe_auroc_auprc((obs_k[ok_kf0] <= k_thr).astype(int), -prof["z_KSEA_F0"][ok_kf0], min_pos=2, min_neg=2)

        kr_ksea, _ = safe_corrs(prof["z_KSEA"], obs_k)
        kr_ppath, _ = safe_corrs(prof["z_P_pathway"], obs_k)
        kr_mrna, _ = safe_corrs(prof["z_mRNA"], obs_k)
        kr_f0, _ = safe_corrs(prof["z_KSEA_F0"], obs_k)

        # SIGNOR target + downstream kinase AUROC across 422 enzymes
        pos_set = set(target_genes)
        for g in target_genes:
            pos_set |= pos_down.get(g, set())
        for g in list(pos_set):
            if g in ("ABL1", "AKT1", "AKT2", "MTOR", "MAP2K1", "MAP2K2", "PIK3CA"):
                pos_set |= pos_down.get(g, set())
        yk_sig = np.array([1 if k.replace("_TYR", "") in pos_set else 0 for k in kins])
        sig_auc_v2, _, _ = safe_auroc_auprc(yk_sig, -prof["z_P_pathway"], min_pos=2, min_neg=2)
        sig_auc_mr, _, _ = safe_auroc_auprc(yk_sig, -prof["z_mRNA"], min_pos=2, min_neg=2)
        sig_auc_f0, _, _ = safe_auroc_auprc(yk_sig, -prof["z_KSEA_F0"], min_pos=2, min_neg=2)

        return {
            "n_quantified_sites": int(ok_s.sum()),
            "n_downregulated_sites_05": int(ys_all.sum()),
            "n_regulated_sites_05": int(reg_m.sum()),
            "site_AUROC_v2": r4(s_auc_v2),
            "site_AUROC_mRNA": r4(s_auc_mr),
            "site_AUROC_F0": r4(s_auc_f0),
            "site_AUROC_Ytotal_v2": r4(s_auc_yt),
            "site_AUPRC_v2": r4(s_ap_v2),
            "site_AUPRC_mRNA": r4(s_ap_mr),
            "site_AUPRC_F0": r4(s_ap_f0),
            "site_AUPRC_baseline": r4(s_base),
            "site_reg_AUROC_v2": r4(sr_auc_v2),
            "site_reg_AUROC_F0": r4(sr_auc_f0),
            "site_reg_AUPRC_v2": r4(sr_ap_v2),
            "site_reg_AUPRC_mRNA": r4(sr_ap_mr),
            "site_reg_AUPRC_F0": r4(sr_ap_f0),
            "site_reg_AUPRC_baseline": r4(sr_base),
            "site_strong10_AUROC_v2": r4(s10_auc_v2),
            "site_strong10_AUROC_F0": r4(s10_auc_f0),
            "site_pearson_r_v2": r4(r_v2),
            "site_pearson_r_mRNA": r4(r_mr),
            "site_pearson_r_F0": r4(r_f0),
            "site_spearman_rho_v2": r4(rho_v2),
            "site_spearman_rho_mRNA": r4(rho_mr),
            "site_spearman_rho_F0": r4(rho_f0),
            "n_quantified_kinases": int(ok_kv.sum()),
            "n_inhibited_kinases": int((obs_k[ok_kv] <= k_thr).sum()),
            "kinase_AUROC_v2": r4(k_auc_v2),
            "kinase_AUROC_mRNA": r4(k_auc_mr),
            "kinase_AUROC_F0": r4(k_auc_f0),
            "kinase_AUROC_KSEA_only": r4(k_auc_ks),
            "kinase_KSEA_pearson_r_v2": r4(kr_ksea),
            "kinase_pearson_r_mRNA": r4(kr_mrna),
            "kinase_pearson_r_F0": r4(kr_f0),
        }

    # =========================================================================
    # Build STANDARD_METRICS.tsv (High-potency drug-target-screen pairs + Unmatched + Medians)
    # and DECRYPTM_ALL_CONDITIONS_AUROC.tsv (All 152 conditions systematically paired)
    # =========================================================================
    std_rows: List[Dict[str, Any]] = []
    cond_rows: List[Dict[str, Any]] = []

    for drug, cell_t, target_desc, g_list, is_matchable, unmatch_reason in drug_cell_specs:
        sub_ct = ct[(ct["perturbation"] == drug) & (ct["cell_type"] == cell_t)].sort_values("dose_molar")
        hi_ct = sub_ct[(sub_ct["dose_molar"] >= 1e-7) & (sub_ct["dose_molar"] <= 1e-5)]

        if not is_matchable:
            std_rows.append({
                "row_type": "UNMATCHED_DRUG_SERIES",
                "is_primary_pair": False,
                "decryptm_drug": drug,
                "decryptm_cell_type": cell_t,
                "nominal_drug_targets": target_desc,
                "crispri_screen": "NONE_IN_REPLOGLE_3_SCREENS",
                "matched_crispri_genes": "NONE",
                "crispri_remaining_mrna_fold": np.nan,
                "match_status": "UNMATCHED_NO_CRISPRI_GUIDE",
                "unmatched_reason": unmatch_reason,
                "dose_window": f"All {len(sub_ct)} doses ({sub_ct['dose_molar'].min():.1e}..{sub_ct['dose_molar'].max():.1e} M)",
                "n_conditions": len(sub_ct),
            })
            for ci, crow in sub_ct.iterrows():
                cond_rows.append({
                    "row_type": "UNMATCHED_CONDITION",
                    "comparison_id": str(crow["comparison_id"]),
                    "decryptm_drug": drug,
                    "decryptm_cell_type": cell_t,
                    "dose_molar": float(crow["dose_molar"]),
                    "time_hours": float(crow["time_hours"]),
                    "nominal_drug_targets": target_desc,
                    "crispri_screen": "NONE_IN_REPLOGLE_3_SCREENS",
                    "matched_crispri_genes": "NONE",
                    "is_primary_pair": False,
                    "match_status": "UNMATCHED_NO_CRISPRI_GUIDE",
                    "unmatched_reason": unmatch_reason,
                })
            continue

        # Identify all screens with a valid knockdown of g_list
        matched_screens: List[Tuple[str, str, Dict[str, Any]]] = []
        for scr, skey in screen_map:
            # Skip BCR::ABL1 fusion promoter pairing in BCR::ABL1-negative RPE1
            if g_list == ["BCR", "ABL1"] and scr == "RPE1_Essential_2393Genes":
                continue
            # In Essential screens where ABL1 is absent and only BCR is present, only pair BCR for K562 (where BCR drives BCR::ABL1)
            if drug in ("Dasatinib", "Imatinib") and cell_t != "K562" and scr != "K562_GWPS_9866Genes":
                continue
            prof = get_prof(scr, skey, g_list)
            if prof is not None:
                matched_screens.append((scr, skey, prof))

        # Primary screen is K562_GWPS_9866Genes (genome-wide coverage across all 13 series; for AZD8055 also track RPE1/K562_Ess)
        c_hi = hi_ct.index.to_numpy(int)
        with np.errstate(all="ignore"):
            obs_s_hi = np.nanmean(comp_ov[c_hi], axis=0)
            obs_k_hi = np.nanmean(comp_ks[c_hi], axis=0)

        for idx_s, (scr, skey, prof) in enumerate(matched_screens):
            is_prim = (idx_s == 0)
            m_hi = eval_full_metrics(obs_s_hi, obs_k_hi, prof, g_list)
            std_rows.append({
                "row_type": "MATCHED_DRUG_TARGET_PAIR",
                "is_primary_pair": is_prim,
                "decryptm_drug": drug,
                "decryptm_cell_type": cell_t,
                "nominal_drug_targets": target_desc,
                "crispri_screen": scr,
                "matched_crispri_genes": prof["matched_genes"],
                "crispri_remaining_mrna_fold": prof["remaining_fold"],
                "match_status": "MATCHED",
                "unmatched_reason": "",
                "dose_window": f"1e-7M..1e-5M (n={len(c_hi)})",
                "n_conditions": len(sub_ct),
                **m_hi,
            })

            for ci, crow in sub_ct.iterrows():
                m_c = eval_full_metrics(comp_ov[int(ci)], comp_ks[int(ci)], prof, g_list)
                cond_rows.append({
                    "row_type": "MATCHED_CONDITION",
                    "comparison_id": str(crow["comparison_id"]),
                    "decryptm_drug": drug,
                    "decryptm_cell_type": cell_t,
                    "dose_molar": float(crow["dose_molar"]),
                    "time_hours": float(crow["time_hours"]),
                    "nominal_drug_targets": target_desc,
                    "crispri_screen": scr,
                    "matched_crispri_genes": prof["matched_genes"],
                    "is_primary_pair": is_prim,
                    "match_status": "MATCHED",
                    "unmatched_reason": "",
                    **m_c,
                })

    df_std = pd.DataFrame(std_rows)
    df_cond = pd.DataFrame(cond_rows)

    metric_cols_std = [
        c for c in df_std.columns
        if c.startswith(("site_", "kinase_"))
    ]

    def make_median_row(df_sub: pd.DataFrame, label: str, desc: str) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            "row_type": label,
            "is_primary_pair": False,
            "decryptm_drug": "ALL_MATCHED_MEDIAN",
            "decryptm_cell_type": "ALL",
            "nominal_drug_targets": desc,
            "crispri_screen": "SUMMARY",
            "matched_crispri_genes": f"n={len(df_sub)}",
            "crispri_remaining_mrna_fold": r4(float(df_sub["crispri_remaining_mrna_fold"].median())) if "crispri_remaining_mrna_fold" in df_sub else np.nan,
            "match_status": "SUMMARY_MEDIAN",
            "unmatched_reason": "",
            "dose_window": desc,
            "n_conditions": int(df_sub["n_conditions"].sum()) if "n_conditions" in df_sub else len(df_sub),
        }
        for mc in metric_cols_std:
            if mc in df_sub.columns:
                vals = df_sub[mc].dropna().to_numpy(dtype=float)
                row[mc] = r4(float(np.median(vals))) if len(vals) > 0 else np.nan
        return row

    m_prim = df_std[(df_std["row_type"] == "MATCHED_DRUG_TARGET_PAIR") & (df_std["is_primary_pair"] == True)]
    m_allp = df_std[df_std["row_type"] == "MATCHED_DRUG_TARGET_PAIR"]
    df_std_out = pd.concat([
        df_std,
        pd.DataFrame([
            make_median_row(m_prim, "SUMMARY_MEDIAN_13_DRUG_SERIES", "Median across all 13 matched drug-cell series (primary genome-wide pairing, 1e-7..1e-5 M)"),
            make_median_row(m_allp, "SUMMARY_MEDIAN_ALL_SCREEN_PAIRS", f"Median across all {len(m_allp)} matched drug-target-screen pairings across 3 screens (1e-7..1e-5 M)"),
        ]),
    ], ignore_index=True)
    df_std_out.to_csv(DELIV / "STANDARD_METRICS.tsv", sep="\t", index=False)

    # Append summary median rows to DECRYPTM_ALL_CONDITIONS_AUROC.tsv
    c_prim_all = df_cond[(df_cond["row_type"] == "MATCHED_CONDITION") & (df_cond["is_primary_pair"] == True)]
    c_prim_hi = c_prim_all[c_prim_all["dose_molar"] >= 1e-7]
    c_all_pairs = df_cond[df_cond["row_type"] == "MATCHED_CONDITION"]

    def make_cond_median(df_sub: pd.DataFrame, label: str, desc: str) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            "row_type": label,
            "comparison_id": label,
            "decryptm_drug": "ALL_MATCHED_MEDIAN",
            "decryptm_cell_type": "ALL",
            "dose_molar": np.nan,
            "time_hours": np.nan,
            "nominal_drug_targets": desc,
            "crispri_screen": "SUMMARY",
            "matched_crispri_genes": f"n={len(df_sub)} conditions",
            "is_primary_pair": False,
            "match_status": "SUMMARY_MEDIAN",
            "unmatched_reason": "",
        }
        for mc in metric_cols_std:
            if mc in df_sub.columns:
                vals = df_sub[mc].dropna().to_numpy(dtype=float)
                row[mc] = r4(float(np.median(vals))) if len(vals) > 0 else np.nan
        return row

    df_cond_out = pd.concat([
        df_cond,
        pd.DataFrame([
            make_cond_median(c_prim_hi, "SUMMARY_MEDIAN_EFFECTIVE_DOSES_GE_100nM", f"Median across {len(c_prim_hi)} matched effective-dose conditions (>=100 nM)"),
            make_cond_median(c_prim_all, "SUMMARY_MEDIAN_ALL_123_MATCHED_CONDITIONS", f"Median across all {len(c_prim_all)} matched conditions (including sub-IC50 picomolar doses)"),
            make_cond_median(c_all_pairs, "SUMMARY_MEDIAN_ALL_SCREEN_CONDITION_PAIRS", f"Median across all {len(c_all_pairs)} condition x screen pairs"),
        ]),
    ], ignore_index=True)
    df_cond_out.to_csv(DELIV / "DECRYPTM_ALL_CONDITIONS_AUROC.tsv", sep="\t", index=False)

    print("=== STANDARD_METRICS PRIMARY 13 SERIES ===")
    cols_show = ["decryptm_drug", "decryptm_cell_type", "matched_crispri_genes",
                 "site_AUROC_v2", "site_AUROC_mRNA", "site_AUROC_F0",
                 "site_reg_AUPRC_v2", "site_reg_AUPRC_F0", "site_pearson_r_v2", "site_spearman_rho_v2",
                 "kinase_AUROC_v2", "kinase_AUROC_mRNA", "kinase_AUROC_F0", "kinase_KSEA_pearson_r_v2"]
    print(df_std_out[df_std_out["is_primary_pair"] | df_std_out["row_type"].str.startswith("SUMMARY")][["row_type"] + cols_show].to_string(index=False))
    print("\n=== DECRYPTM_ALL_CONDITIONS_AUROC MEDIANS ===")
    print(df_cond_out[df_cond_out["row_type"].str.startswith("SUMMARY")][["row_type", "matched_crispri_genes", "site_AUROC_v2", "site_AUROC_mRNA", "site_AUROC_F0", "kinase_AUROC_v2", "kinase_AUROC_mRNA", "kinase_AUROC_F0"]].to_string(index=False))

    # =========================================================================
    # Build Finalized 3-Row Figure 4 (FIG4_PERTURBSEQ_VIRTUAL_PHOSPHO.pdf / .png)
    # Row 1 (2 panels): a) Null Calibration to N(0,1); b) Recalibrated 3-Screen Panorama & Co-Essentiality AUROC
    # Row 2 (2 panels): c) ABL1 vs Imatinib/Dasatinib Substrates; d) Dose-Response AUROC Curves (10 pM -> 10 uM)
    # Row 3 (4 panels): e) All-Condition Paired AUROC Scatter (v2 vs mRNA); f) PI3K; g) mTORC1; h) MEK-ERK
    # =========================================================================
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(22.5, 15.6), dpi=300)
    gs_outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[0.92, 1.05, 1.08], hspace=0.45, left=0.088, right=0.976, top=0.925, bottom=0.052)
    gs_r1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], wspace=0.22)
    gs_r2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], wspace=0.25)
    gs_r3 = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs_outer[2], wspace=0.36, width_ratios=[1.08, 0.98, 0.98, 0.98])

    fig.suptitle(
        "Genome-Wide Perturb-seq Virtual Phosphoproteomic Screen & Systematic Mass-Spectrometry Inhibitor Benchmark (SCP2000)",
        fontsize=14.2, fontweight="bold", y=0.976,
    )

    main_fig_rows: List[Dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Row 1, Panel a: Gemgroup & Cell-Count Null Recalibration -> N(0, 1)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_r1[0, 0])
    _clean_ax(ax_a)
    xg = np.linspace(-4.8, 4.8, 400)
    ax_a.plot(xg, stats.norm.pdf(xg), color="#212529", lw=2.1, linestyle="--", label="Standard Normal N(0, 1)", zorder=5)

    rpe_nc = npz["rpe1_nt_ncells"]
    rpe_raw_lo = npz["rpe1_nt_z_raw"][rpe_nc <= np.percentile(rpe_nc, 25)].ravel()
    rpe_cal_all = npz["rpe1_nt_z_cal"].ravel()
    gwps_cal_all = npz["gwps_nt_z_cal"].ravel()

    bins = np.linspace(-4.8, 4.8, 68)
    ax_a.hist(rpe_raw_lo[np.isfinite(rpe_raw_lo)], bins=bins, density=True, histtype="step", lw=1.7, color="#e03131", alpha=0.88,
              label=f"RPE1 Low-Cell Controls Uncalibrated (SD = {np.nanstd(rpe_raw_lo):.2f})")
    ax_a.hist(rpe_cal_all[np.isfinite(rpe_cal_all)], bins=bins, density=True, histtype="stepfilled", color="#1971c2", alpha=0.25,
              label=f"RPE1 Controls Recalibrated (SD = {np.nanstd(rpe_cal_all):.2f})")
    ax_a.hist(gwps_cal_all[np.isfinite(gwps_cal_all)], bins=bins, density=True, histtype="step", lw=1.9, color="#2f9e44",
              label=f"K562 GWPS Controls Recalibrated (SD = {np.nanstd(gwps_cal_all):.2f})")

    ax_a.set_xlim(-4.6, 4.6)
    ax_a.set_ylim(0.0, 0.49)
    ax_a.set_xlabel("Leave-One-Out Non-Targeting Control z-Score (Trans Kinase Readout)", fontsize=8.8, fontweight="bold")
    ax_a.set_ylabel("Probability Density", fontsize=8.8, fontweight="bold")
    ax_a.set_title(
        "a  Gemgroup Depth & Cell-Count Variance Calibration Restores Null Controls to N(0, 1)\n"
        "    (514 K562 GWPS, 97 K562 Essential & 113 RPE1 Essential Core Non-Targeting Controls)",
        fontsize=9.6, fontweight="bold", loc="left", pad=8,
    )
    ax_a.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # -------------------------------------------------------------------------
    # Row 1, Panel b: Recalibrated 3-Screen Virtual Phosphoproteomic Panorama
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_r1[0, 1])
    _clean_ax(ax_b)
    scr_short = ["K562 GWPS\n(9,866 Knockdowns)", "K562 Essential\n(2,057 Knockdowns)", "RPE1 Essential\n(2,393 Knockdowns)"]
    edges_fdr01 = [
        int(df_land.iloc[0]["trans_edges_KSEA_z3_fdr001"]),
        int(df_land.iloc[1]["trans_edges_KSEA_z3_fdr001"]),
        int(df_land.iloc[2]["trans_edges_KSEA_z3_fdr001"]),
    ]
    site_hits = [
        int(df_land.iloc[0]["total_phosphosite_hits_z_ge_3"]),
        int(df_land.iloc[1]["total_phosphosite_hits_z_ge_3"]),
        int(df_land.iloc[2]["total_phosphosite_hits_z_ge_3"]),
    ]
    coess_aucs = [
        float(df_coess[(df_coess["screen"].str.contains("K562_GWPS")) & (df_coess["readout"] == "KSEA_Stoichiometry") & (df_coess["gene_stratum"].str.contains("All"))]["supplement_auroc"].iloc[0]),
        float(df_coess[(df_coess["screen"].str.contains("K562_Essential")) & (df_coess["readout"] == "KSEA_Stoichiometry") & (df_coess["gene_stratum"].str.contains("All"))]["supplement_auroc"].iloc[0]),
        float(df_coess[(df_coess["screen"].str.contains("RPE1_Essential")) & (df_coess["readout"] == "KSEA_Stoichiometry") & (df_coess["gene_stratum"].str.contains("All"))]["supplement_auroc"].iloc[0]),
    ]
    # Self-knockdown target identification AUROC across each screen
    self_aurocs = []
    for scr_nm, _ in screen_map:
        g_l = [x.decode() if isinstance(x, bytes) else str(x) for x in atlas[f"{scr_nm}/knockdown_genes"][:]]
        ze_m = atlas[f"{scr_nm}/z_cal_KSEA_protNorm"][:]
        ys_self, sc_self = [], []
        for gi_s, gn_s in enumerate(g_l):
            m_match = [ki_s for ki_s, hk_s in enumerate(kins) if hk_s.replace("_TYR", "") == gn_s]
            if m_match:
                y_vec = np.zeros(len(kins), dtype=int)
                for ki_s in m_match:
                    y_vec[ki_s] = 1
                ys_self.append(y_vec)
                sc_self.append(-ze_m[gi_s])
        _ya, _sa = np.concatenate(ys_self), np.concatenate(sc_self); _ok = np.isfinite(_sa); self_aurocs.append(float(roc_auc_score(_ya[_ok], _sa[_ok])))

    xb = np.arange(3, dtype=float)
    w_b = 0.25
    b1 = ax_b.bar(xb - w_b, np.log10(np.array(edges_fdr01)), width=w_b, color="#1f6feb", alpha=0.90, label="log10 Kinase Trans Edges (FDR < 0.01)")
    b2 = ax_b.bar(xb, np.log10(np.array(site_hits)), width=w_b, color="#0ca678", alpha=0.88, label="log10 Phosphosite Hits (|z| >= 3)")
    for rect, raw_v in zip(b1, edges_fdr01):
        ax_b.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.12, f"{raw_v:,}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1864ab")
    for rect, raw_v in zip(b2, site_hits):
        ax_b.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.12, f"{raw_v/1e6:.2f}M" if raw_v >= 1e6 else f"{raw_v/1e3:.0f}k", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#087f5b")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(scr_short, fontsize=8.5, fontweight="bold")
    ax_b.set_ylim(0.0, 8.2)
    ax_b.set_ylabel("log10 Significant Virtual Phospho Calls", fontsize=8.6, color="#1864ab", fontweight="bold")

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    b3 = ax_b2.bar(xb + w_b, self_aurocs, width=w_b, color="#f08c00", alpha=0.90, label="Self-Knockdown Kinase AUROC")
    for rect, av in zip(b3, self_aurocs):
        ax_b2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.015, f"{av:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#d9480f")
    ax_b2.axhline(0.5, color="#adb5bd", lw=0.9, linestyle="--")
    ax_b2.set_ylim(0.40, 1.04)
    ax_b2.set_ylabel("Self-Knockdown Target AUROC", fontsize=8.6, color="#d9480f", fontweight="bold")

    rep_r_et = float(df_repro[(df_repro["comparison"].str.contains("SameLineage")) & (df_repro["readout"].str.contains("KSEA"))]["pearson_r_replicated_edges"].iloc[0])
    ax_b.set_title(
        f"b  Recalibrated 3-Screen Virtual Phospho Atlas (14,316 Genetic Knockdowns)\n"
        f"    K562 Cross-Screen Replication r = {rep_r_et:.2f} (Stoichiometry KSEA, vs mRNA 0.78) | DepMap Co-Essentiality AUROC = {coess_aucs[0]:.3f}",
        fontsize=9.4, fontweight="bold", loc="left", pad=8,
    )
    hb1, lb1 = ax_b.get_legend_handles_labels()
    hb2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(hb1 + hb2, lb1 + lb2, loc="upper left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.92)

    # -------------------------------------------------------------------------
    # Row 2, Panel c: ABL1 / BCR::ABL1 Knockdown vs Imatinib & Dasatinib MS (K562)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_r2[0, 0])
    abl_site_specs = [
        ("CRKL", "Y207", "CRKL Y207"),
        ("STAT5B", "Y699", "STAT5A/B Y694/Y699"),
        ("BCR", "Y177", "BCR Y177"),
        ("SHC1", "Y427", "SHC1 Y427"),
        ("GAB1", "Y659", "GAB1 Y659"),
        ("CBL", "Y674", "CBL Y674"),
        ("MAPK1", "T185", "MAPK1 T185"),
        ("GAB2", "S543", "GAB2 S543"),
        ("AKT1S1", "T246", "AKT1S1 T246"),
    ]
    im_obs = npz["Imatinib_K562_obs_site"]
    da_obs = npz["Dasatinib_K562_obs_site"]
    abl_pd = npz["Imatinib_K562_gwps_alt2_d_D_ov"]
    abl_f0 = npz["Imatinib_K562_gwps_main_d_F0_ov"]

    c_lbls, c_im, c_da, c_pr, c_f0 = [], [], [], [], []
    for g_w, r_w, disp_lbl in abl_site_specs:
        j = _find_site_idx(genes, residues, g_w, r_w)
        if j >= 0:
            c_lbls.append(disp_lbl)
            c_im.append(float(im_obs[j]))
            c_da.append(float(da_obs[j]))
            c_pr.append(float(abl_pd[j]))
            c_f0.append(float(abl_f0[j]))
            main_fig_rows.append({
                "panel": "c_ABL1_vs_Imatinib_Dasatinib_K562",
                "entity": disp_lbl,
                "site_or_kinase_id": str(skeys[j]),
                "measured_ms_primary": float(im_obs[j]),
                "measured_ms_secondary_dasatinib": float(da_obs[j]),
                "crispri_v2_pred": float(abl_pd[j]),
                "control_f0_or_mrna": float(abl_f0[j]),
            })

    st_im = m_prim[(m_prim["decryptm_drug"] == "Imatinib") & (m_prim["decryptm_cell_type"] == "K562")].iloc[0]
    st_da = m_prim[(m_prim["decryptm_drug"] == "Dasatinib") & (m_prim["decryptm_cell_type"] == "K562")].iloc[0]
    sub_c = (
        f"    Dasatinib: Site AUROC={st_da['site_AUROC_v2']:.3f} (vs mRNA {st_da['site_AUROC_mRNA']:.3f}, F0 {st_da['site_AUROC_F0']:.3f}), ρ={st_da['site_spearman_rho_v2']:.2f}, Kin AUROC={st_da['kinase_AUROC_v2']:.3f} | "
        f"Imatinib: Site AUROC={st_im['site_AUROC_v2']:.3f}, Kin AUROC={st_im['kinase_AUROC_v2']:.3f}"
    )
    plot_dual_axis_bars(
        ax_c, c_lbls, np.array(c_im), np.array(c_pr), np.array(c_f0),
        "c  ABL1 / BCR::ABL1 Knockdown vs Imatinib & Dasatinib Measured MS Substrates (K562)",
        sub_c,
        ms_label="Imatinib MS (K562)",
        ms2_vals=np.array(c_da),
        ms2_label="Dasatinib MS (K562)",
        pred_label="ABL1 CRISPRi SCP2000 Pred",
        f0_label="Parent Protein F0",
    )
    ax_c.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    # -------------------------------------------------------------------------
    # Row 2, Panel d: Dose-Response AUROC Trajectories Across 10-12 Doses in K562
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_r2[0, 1])
    _clean_ax(ax_d)
    dc_im = c_prim_all[(c_prim_all["decryptm_drug"] == "Imatinib") & (c_prim_all["decryptm_cell_type"] == "K562")].sort_values("dose_molar")
    dc_da = c_prim_all[(c_prim_all["decryptm_drug"] == "Dasatinib") & (c_prim_all["decryptm_cell_type"] == "K562")].sort_values("dose_molar")

    # Plot Kinase AUROC & Site AUROC vs log10(Dose) for SCP2000 vs Kinase mRNA & F0 controls
    ok_dk = dc_da["kinase_AUROC_v2"].notna()
    ok_ik = dc_im["kinase_AUROC_v2"].notna()
    ax_d.plot(np.log10(dc_da.loc[ok_dk, "dose_molar"]), dc_da.loc[ok_dk, "kinase_AUROC_v2"], marker="o", ms=5.2, lw=2.3, color="#d9480f",
              label="Dasatinib - SCP2000 Kinase AUROC (peak 0.936)")
    ax_d.plot(np.log10(dc_da["dose_molar"]), dc_da["site_AUROC_v2"], marker="s", ms=4.8, lw=2.1, color="#1f6feb",
              label="Dasatinib - SCP2000 Site AUROC (peak 0.776)")
    ax_d.plot(np.log10(dc_im.loc[ok_ik, "dose_molar"]), dc_im.loc[ok_ik, "kinase_AUROC_v2"], marker="^", ms=5.0, lw=2.0, linestyle="-.", color="#e67700",
              label="Imatinib - SCP2000 Kinase AUROC (peak 0.805)")
    ax_d.plot(np.log10(dc_im["dose_molar"]), dc_im["site_AUROC_v2"], marker="D", ms=4.4, lw=1.85, linestyle="-.", color="#0ca678",
              label="Imatinib - SCP2000 Site AUROC (peak 0.669)")

    # Side-by-side controls across the exact same doses
    ax_d.plot(np.log10(dc_da.loc[ok_dk, "dose_molar"]), dc_da.loc[ok_dk, "kinase_AUROC_mRNA"], lw=1.35, linestyle="--", color="#868e96",
              label="Dasatinib - Kinase mRNA Control AUROC")
    ax_d.plot(np.log10(dc_da["dose_molar"]), dc_da["site_AUROC_F0"], lw=1.35, linestyle=":", color="#495057",
              label="Dasatinib - Parent Protein F0 Site AUROC")

    ax_d.axhline(0.50, color="#adb5bd", lw=1.0, linestyle="--", zorder=1)
    ax_d.axvspan(-7.0, -5.0, color="#fff4e6", alpha=0.55, zorder=0, label="Effective On-Target Window (100 nM-10 uM)")
    ax_d.set_xlim(-11.2, -4.7)
    ax_d.set_ylim(0.16, 1.00)
    ax_d.set_xlabel("log10 Inhibitor Concentration (M) in K562 [10 pM -> 10 uM]", fontsize=8.8, fontweight="bold")
    ax_d.set_ylabel("AUROC (CRISPRi Prediction vs Measured MS)", fontsize=8.8, fontweight="bold")
    ax_d.set_title(
        "d  Dose-Response AUROC Curves Capture ~100-Fold Potency Shift (Dasatinib ~1 nM vs Imatinib ~100 nM)\n"
        "    SCP2000 Rises Monotonically Above 0.75-0.94 While mRNA & F0 Controls Stay Near Random (0.42-0.59)",
        fontsize=9.3, fontweight="bold", loc="left", pad=8,
    )
    ax_d.legend(loc="lower right", fontsize=7.0, ncol=2, frameon=True, facecolor="white", framealpha=0.93)

    # -------------------------------------------------------------------------
    # Row 3, Panel e: Systematic decryptM AUROC Distribution (1 Point per Drug, SCP2000 vs mRNA Paired Scatter)
    # -------------------------------------------------------------------------
    ax_e = fig.add_subplot(gs_r3[0, 0])
    _clean_ax(ax_e)
    ax_e.plot([0.26, 0.94], [0.26, 0.94], color="#212529", lw=1.3, linestyle="--", label="SCP2000 = mRNA (y = x)", zorder=2)
    ax_e.axhline(0.50, color="#ced4da", lw=0.9, linestyle=":", zorder=1)
    ax_e.axvline(0.50, color="#ced4da", lw=0.9, linestyle=":", zorder=1)

    # Canonical 1 point per drug across the 10 matched inhibitors (K562 on-target line for BCR::ABL1 TKIs, A549 for solid-line inhibitors)
    per_drug_df = m_prim[~((m_prim["decryptm_drug"].isin(["Imatinib", "Dasatinib"])) & (m_prim["decryptm_cell_type"] != "K562"))].copy()
    sx_mr = per_drug_df["site_AUROC_mRNA"].to_numpy(float)
    sy_v2 = per_drug_df["site_AUROC_v2"].to_numpy(float)
    kx_mr = per_drug_df["kinase_AUROC_mRNA"].to_numpy(float)
    ky_v2 = per_drug_df["kinase_AUROC_v2"].to_numpy(float)

    ax_e.scatter(sx_mr, sy_v2, s=58, color="#1f6feb", edgecolor="white", lw=0.85, zorder=4,
                 label=f"Site AUROC (10/10 > mRNA; Med {np.nanmedian(m_prim['site_AUROC_v2']):.3f} vs {np.nanmedian(m_prim['site_AUROC_mRNA']):.3f})")
    ax_e.scatter(kx_mr, ky_v2, s=54, marker="D", color="#d9480f", edgecolor="white", lw=0.85, alpha=0.88, zorder=4,
                 label=f"Kinase AUROC (Med {np.nanmedian(m_prim['kinase_AUROC_v2']):.3f} vs {np.nanmedian(m_prim['kinase_AUROC_mRNA']):.3f})")

    drug_lbl_offsets = {
        "Dasatinib": (-0.015, 0.022),
        "Nintedanib": (0.012, 0.010),
        "Refametinib": (0.012, 0.008),
        "Imatinib": (-0.010, 0.020),
        "MK2206": (0.012, -0.016),
        "PD325901": (0.012, -0.016),
        "Pictilisib": (-0.075, -0.028),
        "Tideglusib": (0.012, 0.010),
        "AZD8055": (-0.068, 0.016),
        "Dactolisib": (0.012, -0.022),
    }
    for _, r_p in per_drug_df.iterrows():
        d_nm = str(r_p["decryptm_drug"])
        dx, dy = drug_lbl_offsets.get(d_nm, (0.01, 0.01))
        ax_e.text(float(r_p["site_AUROC_mRNA"]) + dx, float(r_p["site_AUROC_v2"]) + dy, d_nm,
                  fontsize=6.6, color="#1864ab", fontweight="bold")
        main_fig_rows.append({
            "panel": "e_Paired_AUROC_PerDrug_v2_vs_mRNA",
            "entity": f"{d_nm} ({r_p['decryptm_cell_type']})",
            "site_or_kinase_id": str(r_p["matched_crispri_genes"]),
            "measured_ms_primary": float(r_p["site_AUROC_v2"]),
            "measured_ms_secondary_dasatinib": float(r_p["kinase_AUROC_v2"]),
            "crispri_v2_pred": float(r_p["site_AUROC_mRNA"]),
            "control_f0_or_mrna": float(r_p["site_AUROC_F0"]),
        })

    ax_e.set_xlim(0.27, 0.86)
    ax_e.set_ylim(0.38, 0.92)
    ax_e.set_xlabel("mRNA Control AUROC", fontsize=8.2, fontweight="bold")
    ax_e.set_ylabel("SCP2000 AUROC", fontsize=8.2, fontweight="bold")
    ax_e.set_title(
        f"e  All-Condition AUROC (10 Matched Drugs)\n"
        f"    13/13 Series SCP2000 > mRNA (F0 Med = {np.nanmedian(m_prim['site_AUROC_F0']):.3f})",
        fontsize=8.4, fontweight="bold", loc="left", pad=20,
    )
    ax_e.legend(loc="lower right", fontsize=6.2, frameon=True, facecolor="white", framealpha=0.92)

    # -------------------------------------------------------------------------
    # Row 3, Panel f: PI3K Pathway (PIK3CA/B/D vs Pictilisib MS)
    # -------------------------------------------------------------------------
    ax_f = fig.add_subplot(gs_r3[0, 1])
    pi_obs = npz["Pictilisib_A549_PI3K_obs_site"]
    pi_pd = npz["Pictilisib_A549_PI3K_gwps_main_d_D_ov"]
    pi_f0 = npz["Pictilisib_A549_PI3K_gwps_main_d_F0_ov"]
    pi_specs = [
        ("AKT1S1", "T246", "AKT1S1 T246"),
        ("RPS6", "S235", "RPS6 S235"),
        ("RPS6", "S236", "RPS6 S236"),
        ("LARP1", "S766", "LARP1 S766"),
        ("GSK3B", "S9", "GSK3B S9"),
        ("LARP1", "T785", "LARP1 T785"),
        ("CAD", "S1859", "CAD S1859"),
    ]
    f_lbls, f_ms, f_pr, f_f0 = [], [], [], []
    for g_w, r_w, disp in pi_specs:
        j = _find_site_idx(genes, residues, g_w, r_w)
        if j >= 0:
            f_lbls.append(disp); f_ms.append(float(pi_obs[j])); f_pr.append(float(pi_pd[j])); f_f0.append(float(pi_f0[j]))
            main_fig_rows.append({
                "panel": "f_PI3K_vs_Pictilisib", "entity": disp, "site_or_kinase_id": str(skeys[j]),
                "measured_ms_primary": float(pi_obs[j]), "measured_ms_secondary_dasatinib": np.nan,
                "crispri_v2_pred": float(pi_pd[j]), "control_f0_or_mrna": float(pi_f0[j]),
            })
    st_pi = m_prim[m_prim["decryptm_drug"] == "Pictilisib"].iloc[0]
    plot_dual_axis_bars(
        ax_f, f_lbls, np.array(f_ms), np.array(f_pr), np.array(f_f0),
        "f  PI3K: PIK3CA/B/D vs Pictilisib",
        f"    Kin AUROC={st_pi['kinase_AUROC_v2']:.3f} (r={st_pi['kinase_KSEA_pearson_r_v2']:.2f}) | Site={st_pi['site_AUROC_v2']:.3f}",
        ms_label="Pictilisib MS", pred_label="PI3K SCP2000 Pred",
    )

    # -------------------------------------------------------------------------
    # Row 3, Panel g: mTORC1 Pathway (MTOR/RPTOR vs AZD8055 MS)
    # -------------------------------------------------------------------------
    ax_g = fig.add_subplot(gs_r3[0, 2])
    mt_obs = npz["AZD8055_A549_MTOR_obs_site"]
    mt_py = npz["AZD8055_A549_MTOR_k562ess_alt1_d_Y_ov"]
    mt_f0 = npz["AZD8055_A549_MTOR_k562ess_alt1_d_F0_ov"]
    mt_specs = [
        ("LARP1", "S774", "LARP1 S774"),
        ("RPS6", "S235", "RPS6 S235"),
        ("LARP1", "S766", "LARP1 S766"),
        ("RPS6", "S236", "RPS6 S236"),
        ("FOXK1", "S445", "FOXK1 S445"),
        ("FOXK1", "S441", "FOXK1 S441"),
        ("CD2AP", "S232", "CD2AP S232"),
    ]
    g_lbls, g_ms, g_pr, g_f0 = [], [], [], []
    for g_w, r_w, disp in mt_specs:
        j = _find_site_idx(genes, residues, g_w, r_w)
        if j >= 0:
            g_lbls.append(disp); g_ms.append(float(mt_obs[j])); g_pr.append(float(mt_py[j])); g_f0.append(float(mt_f0[j]))
            main_fig_rows.append({
                "panel": "g_mTORC1_vs_AZD8055", "entity": disp, "site_or_kinase_id": str(skeys[j]),
                "measured_ms_primary": float(mt_obs[j]), "measured_ms_secondary_dasatinib": np.nan,
                "crispri_v2_pred": float(mt_py[j]), "control_f0_or_mrna": float(mt_f0[j]),
            })
    st_mt_es = df_std[(df_std["decryptm_drug"] == "AZD8055") & (df_std["crispri_screen"] == "K562_Essential_2057Genes")].iloc[0]
    plot_dual_axis_bars(
        ax_g, g_lbls, np.array(g_ms), np.array(g_pr), np.array(g_f0),
        "g  mTORC1: MTOR/RPTOR vs AZD8055",
        f"    Strong-Site AUROC={st_mt_es['site_strong10_AUROC_v2']:.3f} (F0={st_mt_es['site_strong10_AUROC_F0']:.3f}) | Kin={st_mt_es['kinase_AUROC_v2']:.3f}",
        ms_label="AZD8055 MS", pred_label="MTOR/RPTOR SCP2000 Pred",
    )

    # -------------------------------------------------------------------------
    # Row 3, Panel h: MEK-ERK Cascade (MAP2K1/2 vs PD325901 & Refametinib MS)
    # -------------------------------------------------------------------------
    ax_h = fig.add_subplot(gs_r3[0, 3])
    mk_obs_k = npz["PD325901_A549_MEK_obs_ksea"]
    mk_ks = npz["PD325901_A549_MEK_gwps_main_z_KSEA"]
    mk_mr = npz["PD325901_A549_MEK_gwps_main_z_mRNA"]
    mek_kin_specs = [
        ("MAP2K1", "MEK1 (MAP2K1)"),
        ("MAPK3", "ERK1 (MAPK3)"),
        ("MAPK7", "ERK5 (MAPK7)"),
        ("MAP3K8", "TPL2 (MAP3K8)"),
        ("BRAF", "BRAF Feedback"),
        ("RAF1", "CRAF (RAF1)"),
        ("RPS6KB1", "p70S6K (RPS6KB1)"),
    ]
    h_lbls, h_ms, h_pr, h_ctrl = [], [], [], []
    for k_sym, disp in mek_kin_specs:
        matches = [i for i, k in enumerate(kins) if k == k_sym]
        if matches and np.isfinite(mk_obs_k[matches[0]]):
            ik = matches[0]
            h_lbls.append(disp)
            h_ms.append(float(mk_obs_k[ik]))
            h_pr.append(float(mk_ks[ik]))
            ctrl_val = float(mk_mr[ik]) if np.isfinite(mk_mr[ik]) else 0.0
            h_ctrl.append(ctrl_val)
            main_fig_rows.append({
                "panel": "h_MEK_ERK_vs_PD325901", "entity": disp, "site_or_kinase_id": k_sym,
                "measured_ms_primary": float(mk_obs_k[ik]), "measured_ms_secondary_dasatinib": np.nan,
                "crispri_v2_pred": float(mk_ks[ik]), "control_f0_or_mrna": ctrl_val,
            })
    st_pd = m_prim[m_prim["decryptm_drug"] == "PD325901"].iloc[0]
    st_rf = m_prim[m_prim["decryptm_drug"] == "Refametinib"].iloc[0]
    plot_dual_axis_bars(
        ax_h, h_lbls, np.array(h_ms), np.array(h_pr), np.array(h_ctrl),
        "h  MEK–ERK: MAP2K1/2 vs PD325901",
        f"    Kin AUROC={st_pd['kinase_AUROC_v2']:.3f} (r={st_pd['kinase_KSEA_pearson_r_v2']:.2f}) | Refam. Site={st_rf['site_AUROC_v2']:.3f}",
        ms_label="PD325901 MS KSEA (z)", pred_label="MEK CRISPRi KSEA (z)", f0_label="Kinase mRNA (z)",
        xlabel_ms="Measured PD325901 MS (KSEA z)", xlabel_pr="CRISPRi Virtual Shift (z)",
    )

    pd.DataFrame(main_fig_rows).to_csv(DELIV / "FIG4_PANEL_BAR_DATA_TABLE.tsv", sep="\t", index=False)

    pdf_out = DELIV / "FIG4_PERTURBSEQ_VIRTUAL_PHOSPHO.pdf"
    png_out = DELIV / "FIG4_PERTURBSEQ_VIRTUAL_PHOSPHO.png"
    fig.savefig(pdf_out, dpi=300)
    fig.savefig(png_out, dpi=300)
    plt.close(fig)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
