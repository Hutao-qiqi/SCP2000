#!/usr/bin/env python3
"""Complete GPU evaluation of commercial targeted gene panels for JAVELIN Renal 101 clinical regimen stratification and Path2Space breast cancer histology spatial signaling prediction. Using the frozen ensemble checkpoint and PPCA transcriptome conditioning on held-out spatial spots and patient tumors, this script quantifies preservation of therapeutic-selection performance and single-gene error cancellation across restricted gene assays."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")

import argparse
import gc
import importlib.util as _ilu
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import scipy.sparse as sp
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False

WS = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]

PKG_DIR = WS / "experiments/bulk/29_foundation_model_and_panel_benchmarks"
ASSET_DIR = PKG_DIR / "assets"
MASK_CODE_DIR = WS / "experiments/bulk/scp2000_masking_completion_20261204/code"
REPO_ROOT = Path(__file__).resolve().parents[4]
CLIN_REPRO_DIR = WS / "analyses/fig6_clinical_trials/rct_trial_replication"
CLIN_CODE_DIR = REPO_ROOT / "analyses/fig6_clinical_trials/rct_trial_replication/code"
P2S_REPRO_DIR = WS / "analyses/fig4_spatial_histology/he_phoenix_spatial_signaling"
P2S_CODE_DIR = REPO_ROOT / "analyses/fig4_spatial_histology/he_phoenix_spatial_signaling/code"

for _p in (
    str(MASK_CODE_DIR),
    str(CLIN_CODE_DIR),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_virtues_ppca_expA_and_fastB2 import FitTranscriptomeManifoldConditioner
from v2_inference import V2Runner
import gpu_decode_etr_zero_closure as ETR0

_clin_spec = _ilu.spec_from_file_location("_clin_eval", CLIN_CODE_DIR / "01_evaluate_rcc_trials_and_meta.py")
_clin_mod = _ilu.module_from_spec(_clin_spec)
_clin_spec.loader.exec_module(_clin_mod)
eval_regimen_selection = _clin_mod.eval_regimen_selection
build_gene_sig_matrix = _clin_mod.build_gene_sig_matrix
MOTZER_ANGIO_26 = _clin_mod.MOTZER_ANGIO_26

BL_ROOT = WS / "experiments/paper_materials_20261116/baselines_v4split"
JAV_LOG2CPM1 = WS / "01_data/02_processed/bulk/JAVELIN.Renal101/expression_log2CPM1.tsv.gz"
JAV_CLIN_TSV = CLIN_REPRO_DIR / "data/javelin_726_clinical_and_signatures.tsv"

PANEL_SPECS = [
    ("Full_Transcriptome_19938", "Full RNA-seq Transcriptome (19,938 Genes, Unmasked Reference)", None),
    ("Broad_LINCS_L1000_978", "Broad LINCS L1000 Landmark Assay (978 Genes)", ASSET_DIR / "panel_L1000_978.txt"),
    ("NanoString_PanCancer_770", "NanoString nCounter PanCancer Pathways (770 Probes / 767 Genes)", ASSET_DIR / "panel_NanoString_PanCancer770.txt"),
    ("10x_Xenium_Tumor_FFPE_480", "10x Xenium Solid-Tumor FFPE Panel (480 Genes)", ASSET_DIR / "panel_Xenium_Tumor480.txt"),
    ("10x_Xenium_MultiTissue_Cancer_377", "10x Xenium Human Multi-Tissue & Cancer Panel (377 Genes)", ASSET_DIR / "panel_Xenium_MultiTissueCancer377.txt"),
]


def touch_all_inputs() -> None:
    ETR0.touch_all_inputs()
    for fp in (
        BL_ROOT / "inputs/fit_rna.npy",
        JAV_LOG2CPM1,
        JAV_CLIN_TSV,
        P2S_REPRO_DIR / "data/spot_lopo/spot_heldout_pred.npz",
        ASSET_DIR / "panel_L1000_978.txt",
        ASSET_DIR / "panel_NanoString_PanCancer770.txt",
        ASSET_DIR / "panel_Xenium_Tumor480.txt",
        ASSET_DIR / "panel_Xenium_MultiTissueCancer377.txt",
    ):
        with Path(fp).open("rb") as fh:
            fh.read(64)


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    o = np.argsort(pv)
    r = pv[o] * m / np.arange(1, m + 1, dtype=np.float64)
    r = np.minimum.accumulate(r[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[o] = np.minimum(r, 1.0)
    out[ok] = tmp
    return out


def load_panel_mask(panel_file: Optional[Path], vocab_genes_upper: List[str], aliases: Dict[str, str]) -> Tuple[np.ndarray, int]:
    if panel_file is None:
        return np.ones(len(vocab_genes_upper), dtype=bool), len(vocab_genes_upper)
    raw_syms = [ln.strip().upper() for ln in panel_file.read_text().splitlines() if ln.strip()]
    canon_set: Set[str] = set()
    for s in raw_syms:
        canon_set.add(s)
        if s in aliases:
            canon_set.add(str(aliases[s]).strip().upper())
    return np.array([g in canon_set for g in vocab_genes_upper], dtype=bool), len(raw_syms)


def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out_dir = args.out
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    touch_all_inputs()
    dev = torch.device("cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    runner = V2Runner(ETR0.BUNDLE_PATH, None, ws=WS, code_root=CODE_ROOT, device=str(dev))

    if is_smoke:
        fit_sm = np.load(BL_ROOT / "inputs/fit_rna.npy", mmap_mode="r")[:32].astype(np.float32)
        cond_sm = FitTranscriptomeManifoldConditioner(fit_sm, torch.device("cpu"), rank=16)
        msk = np.zeros((4, fit_sm.shape[1]), dtype=bool)
        msk[:, :100] = True
        _ = cond_sm.complete(fit_sm[:4], msk)
        (out_dir / "metrics.json").write_text(json.dumps({"smoke_ok": 1}, indent=2) + "\n")
        return 0

    fit_rna = np.load(BL_ROOT / "inputs/fit_rna.npy").astype(np.float32)
    manifold = FitTranscriptomeManifoldConditioner(fit_rna, dev, rank=256)
    del fit_rna
    gc.collect()

    emap = pd.read_csv(ETR0.EMAP_PATH, sep="\t")
    maps = ETR0.build_site_and_inka_maps(runner, emap)
    cand_keys = maps["cand_site_keys"]
    kdr_p = maps["cis_only_pos"].get("KDR", [])
    flt1_p = maps["cis_only_pos"].get("FLT1", [])

    runner_vocab_up = [str(g).strip().upper() for g in runner.proj.vocab]
    g2i = {g: i for i, g in enumerate(runner_vocab_up)}

    jav_pt = pd.read_csv(JAV_CLIN_TSV, sep="\t")
    sids_jav = jav_pt["sample_id"].astype(str).tolist()
    df_jav_expr = pd.read_csv(JAV_LOG2CPM1, sep="\t", index_col=0)[sids_jav]
    jav_genes_raw = df_jav_expr.index.astype(str).tolist()
    X_jav_log2cpm1 = df_jav_expr.to_numpy(dtype=np.float32).T
    rz_jav_full, _ = runner.map_rna_to_fit_z(X_jav_log2cpm1, jav_genes_raw, input_kind="log2_cpm1", within_cohort_center=False)

    jav_present_vcols = np.zeros(len(runner_vocab_up), dtype=bool)
    for g in jav_genes_raw:
        gu = runner.proj.aliases.get(g.strip().upper(), g.strip().upper())
        if gu in runner.proj.gene_lookup:
            jav_present_vcols[runner.proj.gene_lookup[gu]] = True

    gids_jav = np.full(len(sids_jav), 5310, dtype=np.int64)
    t_pfs = jav_pt["pfs_months"].to_numpy(dtype=np.float64)
    e_pfs = jav_pt["pfs_event"].to_numpy(dtype=np.int32)
    arm_exp = jav_pt["arm_indicator"].to_numpy(dtype=np.float64)

    Yc_jav_full, _ = ETR0.decode_catalogue_batched(runner, rz_jav_full, gids_jav, cand_keys, chunk_rows=1024)
    y133_vegfr_ref = (0.5 * (np.nanmean(Yc_jav_full[:, kdr_p], axis=1) + np.nanmean(Yc_jav_full[:, flt1_p], axis=1))).astype(np.float64)
    del Yc_jav_full

    jav_rows = []
    jav_panel_configs = list(PANEL_SPECS) + [
        ("10x_Xenium_377_Blind_OffChip_VEGFR", "10x Xenium 377 with KDR/FLT1/TEK Explicitly Masked Off-Chip", ASSET_DIR / "panel_Xenium_MultiTissueCancer377.txt"),
    ]
    for p_code, p_disp, p_file in jav_panel_configs:
        m1d, _ = load_panel_mask(p_file, runner_vocab_up, runner.proj.aliases)
        if p_code == "10x_Xenium_377_Blind_OffChip_VEGFR":
            for vg in ("KDR", "FLT1", "FLT4", "TEK"):
                if vg in g2i:
                    m1d[g2i[vg]] = False
        eff_m1d = m1d & jav_present_vcols
        kdr_on = bool(eff_m1d[g2i["KDR"]])
        flt1_on = bool(eff_m1d[g2i["FLT1"]])

        if p_file is None:
            y133_vg = y133_vegfr_ref
        else:
            m2d = np.broadcast_to(eff_m1d[None, :], rz_jav_full.shape).copy()
            rz_p = manifold.complete(rz_jav_full, m2d, batch_size=64)
            Yc_p, _ = ETR0.decode_catalogue_batched(runner, rz_p, gids_jav, cand_keys, chunk_rows=1024)
            y133_vg = (0.5 * (np.nanmean(Yc_p[:, kdr_p], axis=1) + np.nanmean(Yc_p[:, flt1_p], axis=1))).astype(np.float64)
            del Yc_p

        r_vs_full = float(np.corrcoef(y133_vg, y133_vegfr_ref)[0, 1])
        surv = eval_regimen_selection(t_pfs, e_pfs, arm_exp, y133_vg, cutpoint=None, higher_favors_control_monotherapy=True)
        s_lo = surv["strata"]["Low_VEGFR_or_Combo_Preferred"]
        s_hi = surv["strata"]["High_VEGFR_or_Monotherapy_Sufficient"]
        jav_rows.append({
            "assay_or_signature": p_code,
            "description": p_disp,
            "n_measured_genes": int(eff_m1d.sum()),
            "KDR_on_panel": kdr_on,
            "FLT1_on_panel": flt1_on,
            "pearson_r_vs_full_Y133_VEGFR": round(r_vs_full, 4),
            "n_patients": surv["n_total"],
            "low_VEGFR_ave_axi_median_PFS_mo": s_lo["median_exp_months"],
            "low_VEGFR_sunitinib_median_PFS_mo": s_lo["median_ctrl_months"],
            "low_VEGFR_HR_ave_axi_vs_sunitinib": s_lo["hr_exp_vs_ctrl"],
            "low_VEGFR_CI95": f"[{s_lo['ci95_lo']:.4f}, {s_lo['ci95_hi']:.4f}]",
            "low_VEGFR_logrank_p": s_lo["logrank_p"],
            "high_VEGFR_HR_ave_axi_vs_sunitinib": s_hi["hr_exp_vs_ctrl"],
            "high_VEGFR_logrank_p": s_hi["logrank_p"],
            "regimen_interaction_HR": surv["regimen_diff_hr"],
            "regimen_interaction_continuous_p": surv["regimen_diff_p"],
            "regimen_interaction_stratum_p": surv["stratum_regimen_diff_p"],
        })

    for m_code, m_disp, g_list in [
        ("Baseline_VEGFR_mRNA_FullRNAseq", "Measured KDR/FLT1/TEK mRNA Mean (Full RNA-seq Control)", ["KDR", "FLT1", "TEK"]),
        ("Baseline_Motzer_Angio26_mRNA", "Published Motzer 26-Gene Angiogenesis mRNA Signature (Full RNA-seq)", MOTZER_ANGIO_26),
    ]:
        sc_m = build_gene_sig_matrix(X_jav_log2cpm1.astype(np.float64), jav_genes_raw, g_list)
        surv_m = eval_regimen_selection(t_pfs, e_pfs, arm_exp, sc_m, cutpoint=None, higher_favors_control_monotherapy=True)
        s_lo = surv_m["strata"]["Low_VEGFR_or_Combo_Preferred"]
        s_hi = surv_m["strata"]["High_VEGFR_or_Monotherapy_Sufficient"]
        jav_rows.append({
            "assay_or_signature": m_code,
            "description": m_disp,
            "n_measured_genes": len(g_list),
            "KDR_on_panel": True,
            "FLT1_on_panel": True,
            "pearson_r_vs_full_Y133_VEGFR": round(float(np.corrcoef(sc_m, y133_vegfr_ref)[0, 1]), 4),
            "n_patients": surv_m["n_total"],
            "low_VEGFR_ave_axi_median_PFS_mo": s_lo["median_exp_months"],
            "low_VEGFR_sunitinib_median_PFS_mo": s_lo["median_ctrl_months"],
            "low_VEGFR_HR_ave_axi_vs_sunitinib": s_lo["hr_exp_vs_ctrl"],
            "low_VEGFR_CI95": f"[{s_lo['ci95_lo']:.4f}, {s_lo['ci95_hi']:.4f}]",
            "low_VEGFR_logrank_p": s_lo["logrank_p"],
            "high_VEGFR_HR_ave_axi_vs_sunitinib": s_hi["hr_exp_vs_ctrl"],
            "high_VEGFR_logrank_p": s_hi["logrank_p"],
            "regimen_interaction_HR": surv_m["regimen_diff_hr"],
            "regimen_interaction_continuous_p": surv_m["regimen_diff_p"],
            "regimen_interaction_stratum_p": surv_m["stratum_regimen_diff_p"],
        })

    df_jav_2b = pd.DataFrame(jav_rows)
    if len(df_jav_2b) > 0:
        df_jav_2b["low_VEGFR_logrank_fdr"] = bh_fdr(df_jav_2b["low_VEGFR_logrank_p"].to_numpy())
        df_jav_2b["high_VEGFR_logrank_fdr"] = bh_fdr(df_jav_2b["high_VEGFR_logrank_p"].to_numpy())
        df_jav_2b["regimen_interaction_continuous_fdr"] = bh_fdr(df_jav_2b["regimen_interaction_continuous_p"].to_numpy())
    df_jav_2b.to_csv(out_dir / "tables/EXP2B_COMMERCIAL_PANELS_JAVELIN_RENAL101_SURVIVAL.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Part 2B JAVELIN Renal 101 small-panel survival complete!", flush=True)
    del X_jav_log2cpm1, df_jav_expr, rz_jav_full
    gc.collect()

    zp = np.load(P2S_REPRO_DIR / "data/spot_lopo/spot_heldout_pred.npz", allow_pickle=True)
    p2s_genes = [str(g) for g in zp["genes"]]
    p2s_genes_up = {g.strip().upper() for g in p2s_genes}
    slide = zp["slide"].astype(str)
    grid = zp["grid"]
    us = sorted(set(slide))
    gid_p2s = np.array([1001 + us.index(s) for s in slide], dtype=np.int64)

    Cm = np.rint(10 ** zp["measured"].astype(np.float64) - 1.0).clip(0).astype(np.float32)
    Cp = np.maximum(10 ** zp["pred"].astype(np.float64) - 1.0, 0.0).astype(np.float32)

    rows_nb, cols_nb = [], []
    for s in us:
        m = np.flatnonzero(slide == s)
        tr = cKDTree(grid[m])
        for i, nb in zip(m, tr.query_ball_point(grid[m], r=2.0)):
            rows_nb += [i] * len(nb)
            cols_nb += list(m[nb])
    NB = sp.csr_matrix((np.ones(len(rows_nb), np.float32), (rows_nb, cols_nb)), shape=(len(slide), len(slide)))

    in_pan_site = np.array([g in p2s_genes_up for g in maps["sg33"]], dtype=bool)
    valid_k33 = maps["ksea33_valid"]
    in_pan_kin33 = np.array([maps["hgnc_422"][j] in p2s_genes_up for j in range(len(maps["hgnc_422"]))], dtype=bool)

    p2s_rows = []
    for lvl_code, lvl_disp in [("spot", "Single Visium Spot (4,604 Held-Out Spots)"), ("nb2", "Radius-2 Local Microenvironment Neighborhood")]:
        Xm = Cm if lvl_code == "spot" else np.asarray(NB @ Cm, dtype=np.float32)
        Xp = Cp if lvl_code == "spot" else np.asarray(NB @ Cp, dtype=np.float32)

        logcpm_m = np.log2(Xm / np.maximum(Xm.sum(1, keepdims=True), 1.0) * 1e6 + 1.0)
        logcpm_p = np.log2(Xp / np.maximum(Xp.sum(1, keepdims=True), 1.0) * 1e6 + 1.0)
        r_mrna_all = ETR0.r_within_slide(logcpm_p, logcpm_m, slide)
        med_mrna_r = float(np.nanmedian(r_mrna_all))
        del logcpm_m, logcpm_p

        rz_m, _ = runner.map_rna_to_fit_z(Xm, p2s_genes, input_kind="raw_counts")
        rz_p, _ = runner.map_rna_to_fit_z(Xp, p2s_genes, input_kind="raw_counts")

        o_m = runner.predict(rz_m, gid_p2s, batch_size=256, h_anc_ref="fit", materialize_sites=True)
        o_p = runner.predict(rz_p, gid_p2s, batch_size=256, h_anc_ref="fit", materialize_sites=True)
        ry33 = ETR0.r_within_slide(o_p["Y"].astype(np.float32), o_m["Y"].astype(np.float32), slide)
        rd33 = ETR0.r_within_slide(o_p["D_shared"].astype(np.float32), o_m["D_shared"].astype(np.float32), slide)
        Yk_m = ETR0.compute_ksea33(o_m["Y"].astype(np.float32), maps["W_ksea33"], valid_k33)
        Yk_p = ETR0.compute_ksea33(o_p["Y"].astype(np.float32), maps["W_ksea33"], valid_k33)
        ryk = ETR0.r_within_slide(Yk_p, Yk_m, slide)
        del o_m, o_p, Yk_m, Yk_p
        gc.collect()

        Yc_m, _ = ETR0.decode_catalogue_batched(runner, rz_m, gid_p2s, cand_keys, chunk_rows=1024)
        Inka_m = ETR0.compute_inka_422(Yc_m, maps["kin_arm_pos"], maps["sub_arm_pos"])
        del Yc_m
        gc.collect()
        Yc_p, _ = ETR0.decode_catalogue_batched(runner, rz_p, gid_p2s, cand_keys, chunk_rows=1024)
        Inka_p = ETR0.compute_inka_422(Yc_p, maps["kin_arm_pos"], maps["sub_arm_pos"])
        del Yc_p
        gc.collect()
        rinka = ETR0.r_within_slide(Inka_p, Inka_m, slide)

        for r_nm, r_vec, msk, grp_lbl in [
            ("Path2Space_SingleGene_mRNA_log2CPM", r_mrna_all, np.isfinite(r_mrna_all), "All 14,068 Measured Panel Genes (Single-Gene Baseline)"),
            ("SCP2000_Y_total_33101_Sites", ry33, ~in_pan_site, "Off-Panel Parent Protein (Parent Gene NOT Predicted by Path2Space)"),
            ("SCP2000_Y_total_33101_Sites", ry33, in_pan_site, "On-Panel Parent Protein"),
            ("SCP2000_Y_total_33101_Sites", ry33, np.ones_like(in_pan_site, dtype=bool), "All 33,101 Phosphosites"),
            ("SCP2000_D_shared_33101_Stoichiometry", rd33, ~in_pan_site, "Off-Panel Parent Protein (Pure Stoichiometry)"),
            ("SCP2000_D_shared_33101_Stoichiometry", rd33, np.ones_like(in_pan_site, dtype=bool), "All 33,101 Phosphosites (Pure Stoichiometry)"),
            ("SCP2000_Substrate_Y_KSEA", ryk, valid_k33 & (~in_pan_kin33), "Off-Panel Kinases (Kinase Own Gene NOT in Path2Space)"),
            ("SCP2000_Substrate_Y_KSEA", ryk, valid_k33 & in_pan_kin33, "On-Panel Kinases"),
            ("SCP2000_133k_INKA_Activity", rinka, np.isfinite(rinka) & (~in_pan_kin33), "Off-Panel Kinases (133k Site-Level INKA)"),
            ("SCP2000_133k_INKA_Activity", rinka, np.isfinite(rinka) & in_pan_kin33, "On-Panel Kinases (133k Site-Level INKA)"),
        ]:
            sub_r = r_vec[msk]
            sub_r = sub_r[np.isfinite(sub_r)]
            med_v = float(np.median(sub_r)) if len(sub_r) else float("nan")
            p2s_rows.append({
                "spatial_resolution": lvl_code,
                "resolution_description": lvl_disp,
                "readout": r_nm,
                "feature_stratum": grp_lbl,
                "n_features": int(len(sub_r)),
                "median_within_slide_pearson_r": round(med_v, 4),
                "IQR_within_slide_r": f"[{np.percentile(sub_r, 25):.4f}, {np.percentile(sub_r, 75):.4f}]" if len(sub_r) else "",
                "error_cancellation_fold_vs_single_gene_mRNA": round(med_v / max(med_mrna_r, 1e-6), 2),
            })

    df_p2s_2c = pd.DataFrame(p2s_rows)
    df_p2s_2c.to_csv(out_dir / "tables/EXP2C_PATH2SPACE_HE_ERROR_CANCELLATION.tsv", sep="\t", index=False)

    pkg_tbl = PKG_DIR / "tables"
    if pkg_tbl.is_dir():
        shutil.copy2(out_dir / "tables/EXP2B_COMMERCIAL_PANELS_JAVELIN_RENAL101_SURVIVAL.tsv", pkg_tbl / "EXP2B_COMMERCIAL_PANELS_JAVELIN_RENAL101_SURVIVAL.tsv")
        shutil.copy2(out_dir / "tables/EXP2C_PATH2SPACE_HE_ERROR_CANCELLATION.tsv", pkg_tbl / "EXP2C_PATH2SPACE_HE_ERROR_CANCELLATION.tsv")

    metrics = {
        "javelin_xenium377_low_vegfr_hr": float(df_jav_2b[df_jav_2b["assay_or_signature"] == "10x_Xenium_MultiTissue_Cancer_377"]["low_VEGFR_HR_ave_axi_vs_sunitinib"].iloc[0]),
        "javelin_xenium377_blind_vegfr_hr": float(df_jav_2b[df_jav_2b["assay_or_signature"] == "10x_Xenium_377_Blind_OffChip_VEGFR"]["low_VEGFR_HR_ave_axi_vs_sunitinib"].iloc[0]),
        "p2s_spot_offpanel_Y33_r": float(df_p2s_2c[(df_p2s_2c["spatial_resolution"] == "spot") & (df_p2s_2c["readout"] == "SCP2000_Y_total_33101_Sites") & (df_p2s_2c["feature_stratum"].str.startswith("Off-Panel"))]["median_within_slide_pearson_r"].iloc[0]),
        "p2s_spot_single_gene_mrna_r": float(df_p2s_2c[(df_p2s_2c["spatial_resolution"] == "spot") & (df_p2s_2c["readout"] == "Path2Space_SingleGene_mRNA_log2CPM")]["median_within_slide_pearson_r"].iloc[0]),
        "wall_sec": round(time.time() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("[EXP2BC DONE]", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
