#!/usr/bin/env python3
"""Recompute blind kinase target identification benchmarks and auxiliary tables from precomputed perturbation intermediates.

Uses 2,000-draw paired bootstrap confidence intervals against a parent-protein abundance baseline across 85 GEO inhibitor contrasts, 126 and 230 PXD015943 perturbation experiments, and shared-substrate handoff triads. This quantifies whether protein-normalized phosphorylation recovers perturbed drug targets beyond transcript abundance.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", str(PKG_ROOT / "data")))
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(PKG_ROOT / "output")))

N_BOOT = 2000
BOOT_SEED = 20261127


def paired_vec_boot(v_f0: np.ndarray, v_v1: np.ndarray, v_v2: np.ndarray, stat: str) -> dict:
    ok = np.isfinite(v_f0) & np.isfinite(v_v1) & np.isfinite(v_v2)
    f0 = v_f0[ok].astype(np.float64)
    v2 = v_v2[ok].astype(np.float64)
    n = len(v2)
    fn = np.median if stat == "median" else np.mean
    pt_f0, pt_v2 = float(fn(f0)), float(fn(v2))
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    b_f0 = fn(f0[idx], axis=1)
    b_v2 = fn(v2[idx], axis=1)
    diff = b_v2 - b_f0
    lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
    return {
        "n": n,
        "f0": round(pt_f0, 4),
        "v2": round(pt_v2, 4),
        "diff": round(pt_v2 - pt_f0, 4),
        "lo": round(lo, 4),
        "hi": round(hi, 4),
        "ci_str": f"[{lo:+.4f}, {hi:+.4f}]",
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_tb = pd.read_csv(DATA_DIR / "SUITE3_PERTURBATION_TABLE_B_FULL.tsv", sep="\t")
    df_bk = pd.read_csv(DATA_DIR / "SUITE3_PXD015943_BENCHMARKIN_FULL.tsv", sep="\t")

    rows = []
    for pcol, dcol, item_rk, item_dn in [
        (
            "pct_v2_site_rna", "down_v2_site_rna",
            "Predicted Phosphosite KSEA - Target Rank Percentile",
            "Predicted Phosphosite KSEA - Target Downregulation Fraction",
        ),
        (
            "pct_sub_mrna_ksea", "down_sub_mrna_ksea",
            "Control: Substrate mRNA KSEA - Target Rank Percentile",
            "Control: Substrate mRNA KSEA - Target Downregulation Fraction",
        ),
        (
            "pct_kinase_mrna", "down_kinase_mrna",
            "Control: Kinase Own mRNA - Target Rank Percentile",
            "Control: Kinase Own mRNA - Target Downregulation Fraction",
        ),
    ]:
        bt_rk = paired_vec_boot(df_tb["pct_f0"].to_numpy(), df_tb["pct_v1"].to_numpy(), df_tb[pcol].to_numpy(), "median")
        bt_dn = paired_vec_boot(df_tb["down_f0"].to_numpy(), df_tb["down_v1"].to_numpy(), df_tb[dcol].to_numpy(), "mean")
        rows.append({
            "section": "3_Kinase_Perturbation_Benchmarks",
            "dataset_or_holdout": "GEO_Kinase_Inhibitor_Perturbations (85 contrasts)",
            "benchmark_item": item_rk,
            "metric_type": "kinase_target_rank",
            "n_units": len(df_tb),
            "n_features": 88,
            "parent_protein_abundance": bt_rk["f0"],
            "model_prediction": bt_rk["v2"],
            "diff_vs_parent_protein": bt_rk["diff"],
            "ci95_vs_parent_protein": bt_rk["ci_str"],
            "ci95_vs_parent_protein_lo": bt_rk["lo"],
            "ci95_vs_parent_protein_hi": bt_rk["hi"],
            "notes": "Lower pct_rank = better target enrichment (random=0.5000); lower percentile rank indicates stronger target enrichment",
        })
        rows.append({
            "section": "3_Kinase_Perturbation_Benchmarks",
            "dataset_or_holdout": "GEO_Kinase_Inhibitor_Perturbations (85 contrasts)",
            "benchmark_item": item_dn,
            "metric_type": "kinase_downreg_frac",
            "n_units": len(df_tb),
            "n_features": 88,
            "parent_protein_abundance": bt_dn["f0"],
            "model_prediction": bt_dn["v2"],
            "diff_vs_parent_protein": bt_dn["diff"],
            "ci95_vs_parent_protein": bt_dn["ci_str"],
            "ci95_vs_parent_protein_lo": bt_dn["lo"],
            "ci95_vs_parent_protein_hi": bt_dn["hi"],
            "notes": "Fraction of inhibitor contrasts where true target activity shifts < 0",
        })

    for rcol, hcol, item_rk, item_ht in [
        (
            "rk_v2_site", "hit_v2_site",
            "Protein-Normalized Phosphosite Program Basis - Target Rank Percentile",
            "Protein-Normalized Phosphosite Program Basis - Target Direction Hit Fraction",
        ),

    ]:
        bt_r = paired_vec_boot(df_bk["rk_f0"].to_numpy(), df_bk["rk_v1"].to_numpy(), df_bk[rcol].to_numpy(), "median")
        bt_h = paired_vec_boot(df_bk["hit_f0"].to_numpy(), df_bk["hit_v1"].to_numpy(), df_bk[hcol].to_numpy(), "mean")
        rows.append({
            "section": "3_Kinase_Perturbation_Benchmarks",
            "dataset_or_holdout": "PXD015943_Kinase_Perturbation_Benchmark (126 experiments)",
            "benchmark_item": item_rk,
            "metric_type": "kinase_target_rank",
            "n_units": bt_r["n"],
            "n_features": 414,
            "parent_protein_abundance": bt_r["f0"],
            "model_prediction": bt_r["v2"],
            "diff_vs_parent_protein": bt_r["diff"],
            "ci95_vs_parent_protein": bt_r["ci_str"],
            "ci95_vs_parent_protein_lo": bt_r["lo"],
            "ci95_vs_parent_protein_hi": bt_r["hi"],
            "notes": "5-fold protein-grouped ridge regression (alpha=0.05) on protein-normalized phosphosite profiles",
        })
        rows.append({
            "section": "3_Kinase_Perturbation_Benchmarks",
            "dataset_or_holdout": "PXD015943_Kinase_Perturbation_Benchmark (126 experiments)",
            "benchmark_item": item_ht,
            "metric_type": "kinase_downreg_frac",
            "n_units": bt_h["n"],
            "n_features": 414,
            "parent_protein_abundance": bt_h["f0"],
            "model_prediction": bt_h["v2"],
            "diff_vs_parent_protein": bt_h["diff"],
            "ci95_vs_parent_protein": bt_h["ci_str"],
            "ci95_vs_parent_protein_lo": bt_h["lo"],
            "ci95_vs_parent_protein_hi": bt_h["hi"],
            "notes": "Sign-aligned perturbed target kinase hit fraction",
        })

    pd.DataFrame(rows).to_csv(OUT_DIR / "MAIN_TABLE_SEC3_BLIND_TARGET_ID.tsv", sep="\t", index=False)

    # Filter & standardize blind-only shared-substrate handoff and PXD015943 230-exp tables
    df_ho = pd.read_csv(DATA_DIR / "HANDOFF_RAW_PAIR_TRIAD_COUNTS_091c6ea2.tsv", sep="\t")
    arm_std_map = {
        "static_sequence_prior": "Static Sequence Prior",
        "f0_r24": "Parent Protein Abundance Baseline (F0 RNA Basis, r=24)",
        "v2_r64": "SCP2000 Protein-Normalized Phosphorylation Basis (r=64)",
        "v2_kdir": "SCP2000 Direct Enzyme Readout",
        "static_seq": "Static Sequence Prior",
        "kinase_mrna": "Kinase Own mRNA",
        "ksea_f0": "Parent Protein Baseline KSEA (F0)",
        "ksea_v2": "SCP2000 Protein-Normalized Phosphorylation KSEA",
        "ppath": "mRNA-Adjusted Kinase Activity",
        "kdir": "Direct Enzyme Readout",
    }
    df_ho_blind = df_ho[~df_ho["arm"].isin(["v2_drug_head", "v2_kdir", "kdir"])].copy()
    df_ho_blind["method"] = df_ho_blind["arm"].map(arm_std_map)
    df_ho_blind = df_ho_blind[["benchmark", "substrate_scope", "method", "n_within_site_competitor_pairs", "within_site_driver_auroc", "n_symmetric_handoff_triads", "triad_pairwise_accuracy", "triad_bidirectional_switch_rate"]]
    df_ho_blind.to_csv(OUT_DIR / "BLIND_KINASE_HANDOFF_SHARED_SUBSTRATES.tsv", sep="\t", index=False)

    split_clean_map = {
        "ALL_SCORED": "All_Scored_Experiments (n=230)",
        "TrainOverlap_TargetInP21P23": "Training_Exposed_Targets (n=117)",
        "StrictlyUnseen_NotInP21P23": "Strictly_Unseen_Targets (n=113)",
        "Target_In_KDIR_Vocab": "Target_In_422_Enzyme_Catalog (n=218)",
        "Target_Outside_KDIR_Vocab": "Target_Outside_422_Enzyme_Catalog (n=12)",
    }
    bk_arm_map = {
        "f0_r24": "Parent Protein Abundance Baseline (F0 RNA Basis, r=24)",
        "v2_r24": "SCP2000 Protein-Normalized Phosphorylation Basis (r=24)",
        "v2_r64": "SCP2000 Protein-Normalized Phosphorylation Basis (r=64)",
        "v2_L64": "SCP2000 Static Site-Program Loading Basis (L=64)",
        "v2_kdir": "SCP2000 Direct Enzyme Readout",
    }
    df_bk230 = pd.read_csv(DATA_DIR / "BENCHMARKIN_RAW_SPLIT_METRICS_091c6ea2.tsv", sep="\t")
    df_bk_blind = df_bk230[~df_bk230["arm"].isin(["v2_drug_head", "v1_guard_val_r24", "v2_kdir"])].copy()
    df_bk_blind["split"] = df_bk_blind["split"].replace(split_clean_map)
    df_bk_blind["method"] = df_bk_blind["arm"].map(bk_arm_map)
    df_bk_blind = df_bk_blind[["split", "method", "n_experiments", "n_target_pairs", "auroc", "ci95_lo", "ci95_hi", "mc_auroc", "median_scaled_rank", "direction_hit_frac"]]
    df_bk_blind.to_csv(OUT_DIR / "BLIND_BENCHMARKIN_kinase_catalog_AUROC.tsv", sep="\t", index=False)
    print("[Step 01] Blind target identification tables written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
