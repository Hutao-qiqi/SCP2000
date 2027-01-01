#!/usr/bin/env python3
"""Recompute supplementary known-target virtual-dosing tables and render the perturbation benchmark summary figure.

Aggregates paired bootstrap comparisons versus a parent-protein baseline across 85 GEO inhibitor contrasts, 126 and 230 PXD015943 experiments, shared-substrate handoff triads, and decryptM held-out evaluations. This measures downstream phosphorylation shift accuracy when the perturbed kinase target is specified.
"""
from __future__ import annotations

import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    diff = fn(v2[idx], axis=1) - fn(f0[idx], axis=1)
    lo, hi = float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))
    return {"n": n, "f0": round(pt_f0, 4), "v2": round(pt_v2, 4), "diff": round(pt_v2 - pt_f0, 4), "ci_str": f"[{lo:+.4f}, {hi:+.4f}]"}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_tb = pd.read_csv(DATA_DIR / "SUITE3_PERTURBATION_TABLE_B_FULL.tsv", sep="\t")
    df_bk = pd.read_csv(DATA_DIR / "SUITE3_PXD015943_BENCHMARKIN_FULL.tsv", sep="\t")
    df_meta = pd.read_csv(DATA_DIR / "BENCHMARKIN_PER_EXPERIMENT_META.tsv", sep="\t")
    df_bk230 = pd.read_csv(DATA_DIR / "BENCHMARKIN_RAW_SPLIT_METRICS_091c6ea2.tsv", sep="\t")
    df_ho = pd.read_csv(DATA_DIR / "HANDOFF_RAW_PAIR_TRIAD_COUNTS_091c6ea2.tsv", sep="\t")
    df_dec = pd.read_csv(DATA_DIR / "DECRYPTM_PER_DRUG_HELDOUT_PARENT_PEC50.tsv", sep="\t")

    split_clean_map = {
        "ALL_SCORED": "All_Scored_Experiments (n=230)",
        "TrainOverlap_TargetInP21P23": "Training_Exposed_Targets (n=117)",
        "StrictlyUnseen_NotInP21P23": "Strictly_Unseen_Targets (n=113)",
        "Target_In_KDIR_Vocab": "Target_In_422_Enzyme_Catalog (n=218)",
        "Target_Outside_KDIR_Vocab": "Target_Outside_422_Enzyme_Catalog (n=12)",
    }

    df_ho_supp = df_ho[df_ho["arm"] == "v2_drug_head"].copy()
    df_ho_supp.insert(0, "task_category", "Known-target virtual dosing: downstream phosphorylation shift")
    df_ho_supp["method"] = "Known-target virtual dosing (v2_drug_head): downstream phosphorylation shift"
    df_ho_supp = df_ho_supp[["task_category", "benchmark", "substrate_scope", "method", "n_within_site_competitor_pairs", "within_site_driver_auroc", "n_symmetric_handoff_triads", "triad_pairwise_accuracy", "triad_bidirectional_switch_rate"]]
    df_ho_supp.to_csv(OUT_DIR / "SUPP_VIRTUAL_DOSING_SHARED_SUBSTRATES.tsv", sep="\t", index=False)

    df_bk_supp = df_bk230[df_bk230["arm"] == "v2_drug_head"].copy()
    df_bk_supp["split"] = df_bk_supp["split"].replace(split_clean_map)
    df_bk_supp.insert(0, "task_category", "Known-target virtual dosing: downstream phosphorylation shift")
    df_bk_supp["method"] = "Known-target virtual dosing (v2_drug_head): downstream phosphorylation shift"
    df_bk_supp = df_bk_supp[["task_category", "split", "method", "n_experiments", "n_target_pairs", "auroc", "ci95_lo", "ci95_hi", "mc_auroc", "median_scaled_rank", "direction_hit_frac"]]
    df_bk_supp.to_csv(OUT_DIR / "SUPP_VIRTUAL_DOSING_BENCHMARKIN.tsv", sep="\t", index=False)

    df_s3_m = df_bk.merge(df_meta[["experiment_id", "sign"]], on="experiment_id", how="left")
    n_inh = int((df_s3_m["sign"] == -1).sum())
    n_stim = int((df_s3_m["sign"] == 1).sum())
    med_rk_inh = float(df_s3_m.loc[df_s3_m["sign"] == -1, "rk_v2_drug"].median())
    hit_inh = float(df_s3_m.loc[df_s3_m["sign"] == -1, "hit_v2_drug"].mean())
    med_rk_stim = float(df_s3_m.loc[df_s3_m["sign"] == 1, "rk_v2_drug"].median())

    unified_rows = []
    for pcol, dcol, item_rk, item_dn in [
        ("pct_v2_site_drug_only", "down_v2_site_drug_only",
         "Known-target virtual dosing (drug only) - median target percentile rank",
         "Known-target virtual dosing (drug only) - target downregulation fraction"),
        ("pct_v2_site_rna_plus_drug", "down_v2_site_rna_plus_drug",
         "Known-target virtual dosing (RNA + drug) - median target percentile rank",
         "Known-target virtual dosing (RNA + drug) - target downregulation fraction"),
    ]:
        bt_rk = paired_vec_boot(df_tb["pct_f0"].to_numpy(), df_tb["pct_v1"].to_numpy(), df_tb[pcol].to_numpy(), "median")
        bt_dn = paired_vec_boot(df_tb["down_f0"].to_numpy(), df_tb["down_v1"].to_numpy(), df_tb[dcol].to_numpy(), "mean")
        for mtype, item_s, bt in [("kinase_target_rank", item_rk, bt_rk), ("kinase_downreg_frac", item_dn, bt_dn)]:
            unified_rows.append({
                "task_category": "Known-target virtual dosing: downstream phosphorylation shift",
                "benchmark": "GEO_Kinase_Inhibitor_Perturbations (85 contrasts)",
                "evaluation_item": item_s,
                "n_units": len(df_tb), "n_features": 88, "metric": mtype,
                "virtual_dosing_value": f"{bt['v2']:.4f}",
                "parent_protein_baseline": f"{bt['f0']:.4f}",
                "diff_or_ci95": f"{bt['diff']:+.4f} {bt['ci_str']}",
                "notes": "2000-draw paired bootstrap vs parent protein baseline (F0)",
            })

    bt_bkr = paired_vec_boot(df_bk["rk_f0"].to_numpy(), df_bk["rk_v1"].to_numpy(), df_bk["rk_v2_drug"].to_numpy(), "median")
    bt_bkh = paired_vec_boot(df_bk["hit_f0"].to_numpy(), df_bk["hit_v1"].to_numpy(), df_bk["hit_v2_drug"].to_numpy(), "mean")
    for mtype, item_s, bt in [
        ("kinase_target_rank", "Known-target virtual dosing (PXD015943) - median target percentile rank", bt_bkr),
        ("kinase_downreg_frac", "Known-target virtual dosing (PXD015943) - sign-aligned target hit fraction", bt_bkh),
    ]:
        unified_rows.append({
            "task_category": "Known-target virtual dosing: downstream phosphorylation shift",
            "benchmark": "PXD015943_Kinase_Perturbation_Benchmark (126 experiments)",
            "evaluation_item": item_s,
            "n_units": bt["n"], "n_features": 414, "metric": mtype,
            "virtual_dosing_value": f"{bt['v2']:.4f}",
            "parent_protein_baseline": f"{bt['f0']:.4f}",
            "diff_or_ci95": f"{bt['diff']:+.4f} {bt['ci_str']}",
            "notes": "2000-draw paired bootstrap vs parent protein baseline (F0)",
        })

    f0_ho_map = {
        (str(rr["benchmark"]), str(rr["substrate_scope"])): float(rr["within_site_driver_auroc"])
        for _, rr in df_ho[df_ho["arm"].isin(["f0_r24", "ksea_f0"])].iterrows()
    }
    for _, r in df_ho_supp.iterrows():
        f0_ho_val = f0_ho_map.get((str(r["benchmark"]), str(r["substrate_scope"])), float("nan"))
        unified_rows.append({
            "task_category": "Known-target virtual dosing: downstream phosphorylation shift",
            "benchmark": str(r["benchmark"]),
            "evaluation_item": f"{r['substrate_scope']} - within-site driver AUROC",
            "n_units": int(r["n_within_site_competitor_pairs"]),
            "n_features": int(r["n_symmetric_handoff_triads"]),
            "metric": "within_site_auroc / bidirectional_switch_rate",
            "virtual_dosing_value": f"{float(r['within_site_driver_auroc']):.4f} (switch {float(r['triad_bidirectional_switch_rate']):.4f})",
            "parent_protein_baseline": f"{f0_ho_val:.4f}" if np.isfinite(f0_ho_val) else "NA",
            "diff_or_ci95": f"triad_acc={float(r['triad_pairwise_accuracy']):.4f}",
            "notes": "Dynamic F0 (f0_r24) baseline lookup",
        })

    df_bk_f0 = df_bk230[df_bk230["arm"] == "f0_r24"].copy()
    df_bk_f0["split_clean"] = df_bk_f0["split"].replace(split_clean_map)
    f0_bk_map = {str(rr["split_clean"]): float(rr["auroc"]) for _, rr in df_bk_f0.iterrows()}

    keep_splits = [
        "All_Scored_Experiments (n=230)",
        "Training_Exposed_Targets (n=117)",
        "Strictly_Unseen_Targets (n=113)",
        "Target_In_422_Enzyme_Catalog (n=218)",
    ]
    for _, r in df_bk_supp[df_bk_supp["split"].isin(keep_splits)].iterrows():
        old_inv = 1.0 - float(r["auroc"])
        sp_s = str(r["split"])
        f0_ref = f0_bk_map.get(sp_s, float("nan"))
        unified_rows.append({
            "task_category": "Known-target virtual dosing: downstream phosphorylation shift",
            "benchmark": f"PRIDE.PXD015943_benchmarKIN ({sp_s})",
            "evaluation_item": "benchmarKIN drug-head target AUROC",
            "n_units": int(r["n_experiments"]),
            "n_features": int(r["n_target_pairs"]),
            "metric": "auroc (median_rank / hit_frac)",
            "virtual_dosing_value": f"{float(r['auroc']):.4f} (rank {float(r['median_scaled_rank']):.4f}, hit {float(r['direction_hit_frac']):.4f})",
            "parent_protein_baseline": f"{f0_ref:.4f}" if np.isfinite(f0_ref) else "NA",
            "diff_or_ci95": f"[{float(r['ci95_lo']):.4f}, {float(r['ci95_hi']):.4f}]",
            "notes": f"sign-aligned vs inverted {old_inv:.4f}; inh n={n_inh} med_rk={med_rk_inh:.4f} (hit={hit_inh:.4f}), stim n={n_stim} med_rk={med_rk_stim:.4f}",
        })

    df_dec_c = df_dec[(df_dec["cell_line_split"] == "ALL_EXPS") & (df_dec["parent_scope"].isin(["All_HeldOut_Parent_CV", "Unseen_NonFIT_Parents"]))].copy()
    for _, r in df_dec_c[df_dec_c["auroc_v2_fwd_drug"] != 0.5].iterrows():
        pscope = str(r["parent_scope"]).replace("Unseen_NonFIT_Parents", "Unseen_Out_Of_Training_Parents")
        unified_rows.append({
            "task_category": "Known-target virtual dosing: downstream phosphorylation shift",
            "benchmark": f"decryptM_PXD037285 ({r['drug']}, {pscope})",
            "evaluation_item": "decryptM downregulated-site AUROC",
            "n_units": int(r["n_exps"]),
            "n_features": int(r["n_site_obs"]),
            "metric": "downregulated_site_auroc (auprc)",
            "virtual_dosing_value": f"{float(r['auroc_v2_fwd_drug']):.4f} (AUPRC {float(r['auprc_v2_fwd_drug']):.4f})",
            "parent_protein_baseline": f"{float(r['auroc_f0_basis_r24']):.4f}",
            "diff_or_ci95": f"n_down={int(r['n_down_sites'])}",
            "notes": "decryptM held-out parent CV evaluation",
        })

    pd.DataFrame(unified_rows).to_csv(OUT_DIR / "SUPP_KNOWN_TARGET_VIRTUAL_DOSING_DOWNSTREAM_PHOSPHO.tsv", sep="\t", index=False)

    # Validate GEO 85 rows exist explicitly using upstream 00c arm names (never fall back silently to PXD015943)
    bk_blind_arm_order = ("v2_r64", "v2_r24", "v2_L64")
    geo_f0_arm_order = ("ksea_f0", "f0_r24")
    geo_blind_arm_order = ("ksea_v2", "v2_r64", "v2_r24", "v2_L64")
    panel_b_arm_order = ("v2_r64", "v2_r24", "v2_L64", "ksea_v2")
    blind_arm_colors = {"v2_r64": "#0f766e", "v2_r24": "#0284c7", "v2_L64": "#7c3aed", "ksea_v2": "#1d4ed8"}

    avail_bk_blind = [a for a in bk_blind_arm_order if (df_bk230["arm"] == a).any()]
    if not avail_bk_blind:
        raise ValueError(
            f"No true blind arms {bk_blind_arm_order} found in BENCHMARKIN_RAW_SPLIT_METRICS_091c6ea2.tsv; "
            f"available arms: {sorted(df_bk230['arm'].astype(str).unique().tolist())}"
        )

    ho_geo_all = df_ho[df_ho["benchmark"].astype(str).str.contains("GEO", case=False)]
    if ho_geo_all.empty:
        raise ValueError(
            "Missing GEO 85 rows in HANDOFF_RAW_PAIR_TRIAD_COUNTS_091c6ea2.tsv; "
            f"available benchmarks: {sorted(df_ho['benchmark'].astype(str).unique().tolist())}"
        )

    ho_geo_f0, ho_geo_f0_arm = pd.DataFrame(), ""
    for _arm_f0 in geo_f0_arm_order:
        _sub_f0 = ho_geo_all[ho_geo_all["arm"] == _arm_f0]
        if not _sub_f0.empty:
            ho_geo_f0, ho_geo_f0_arm = _sub_f0, _arm_f0
            break
    if ho_geo_f0.empty:
        raise ValueError(
            f"Missing GEO 85 rows for F0 baseline arms {geo_f0_arm_order} in HANDOFF_RAW_PAIR_TRIAD_COUNTS_091c6ea2.tsv; "
            f"available GEO arms: {sorted(ho_geo_all['arm'].astype(str).unique().tolist())}"
        )
    ho_f0_val = float(ho_geo_f0["within_site_driver_auroc"].iloc[0])

    ho_geo_blind_map: dict[str, float] = {}
    for arm in geo_blind_arm_order:
        sub_b = ho_geo_all[ho_geo_all["arm"] == arm]
        if not sub_b.empty:
            ho_geo_blind_map[arm] = float(sub_b["within_site_driver_auroc"].iloc[0])
    if not ho_geo_blind_map:
        raise ValueError(
            f"Missing GEO 85 rows for all true blind arms {geo_blind_arm_order} in HANDOFF_RAW_PAIR_TRIAD_COUNTS_091c6ea2.tsv; "
            f"available GEO arms: {sorted(ho_geo_all['arm'].astype(str).unique().tolist())}"
        )

    # GEO 85 shared-substrate handoff is blind-only in upstream 00c (no v2_drug_head arm);
    # never raise ValueError and never fall back to PXD015943.
    ho_geo_vd = df_ho_supp[df_ho_supp["benchmark"].astype(str).str.contains("GEO", case=False)]
    has_geo_vd = not ho_geo_vd.empty
    ho_vd_val = float(ho_geo_vd["within_site_driver_auroc"].iloc[0]) if has_geo_vd else float("nan")

    # Render 3-panel summary figure separating Blind Target-ID (Panels A-B) from Known-Target Virtual Dosing (Panel C)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4), constrained_layout=True)
    ax0, ax1, ax2 = axes

    # Panel A: Blind Target Kinase Ranking
    cats0 = ["GEO 85 Contrasts\n(Stoich. KSEA)", "PXD015943 126 Exps\n(5-Fold Stoich.)"]
    bt_geo_rk = paired_vec_boot(df_tb["pct_f0"].to_numpy(), df_tb["pct_v1"].to_numpy(), df_tb["pct_v2_site_rna"].to_numpy(), "median")
    bt_pxd_rk = paired_vec_boot(df_bk["rk_f0"].to_numpy(), df_bk["rk_v1"].to_numpy(), df_bk["rk_v2_site"].to_numpy(), "median")
    v2_rk = [bt_geo_rk["v2"], bt_pxd_rk["v2"]]
    f0_rk = [bt_geo_rk["f0"], bt_pxd_rk["f0"]]
    x = np.arange(len(cats0))
    ax0.bar(x - 0.18, f0_rk, width=0.34, color="#94a3b8", label="Parent Protein Baseline")
    ax0.bar(x + 0.18, v2_rk, width=0.34, color="#1d4ed8", label="SCP2000 v2 (Blind)")
    ax0.axhline(0.50, color="#64748b", ls="--", lw=0.9)
    ax0.set_xticks(x)
    ax0.set_xticklabels(cats0, fontsize=8.5)
    ax0.set_ylabel("Median Target Percentile Rank (Lower = Better)")
    ax0.set_ylim(0, 0.60)
    ax0.set_title("A. Blind Target Kinase Ranking", fontweight="bold")
    ax0.legend(frameon=False, fontsize=7.8)

    # Panel B: True Blind Arms ONLY (v2_r64 / v2_r24 / v2_L64 / ksea_v2) vs Parent Protein Baseline (f0_r24 / ksea_f0)
    cats1 = ["PXD015943\nAll (n=230)", "PXD015943\nUnseen (n=113)", "GEO 85 Shared\nSubstrate Handoff"]
    bk_blind_maps: dict[str, dict[str, float]] = {}
    for arm in avail_bk_blind:
        sub_arm = df_bk230[df_bk230["arm"] == arm].copy()
        sub_arm["split_clean"] = sub_arm["split"].replace(split_clean_map)
        bk_blind_maps[arm] = {str(rr["split_clean"]): float(rr["auroc"]) for _, rr in sub_arm.iterrows()}

    f0_lbl = f"Parent Protein Baseline (f0_r24 / {ho_geo_f0_arm})" if ho_geo_f0_arm != "f0_r24" else "Parent Protein Baseline (f0_r24)"
    panel_b_series = [
        ("f0_baseline", f0_lbl, "#94a3b8", [
            f0_bk_map.get("All_Scored_Experiments (n=230)", float("nan")),
            f0_bk_map.get("Strictly_Unseen_Targets (n=113)", float("nan")),
            ho_f0_val,
        ])
    ]
    for arm in panel_b_arm_order:
        if arm in bk_blind_maps or arm in ho_geo_blind_map:
            m_arm = bk_blind_maps.get(arm, {})
            panel_b_series.append((arm, f"SCP2000 {arm} (Blind)", blind_arm_colors[arm], [
                m_arm.get("All_Scored_Experiments (n=230)", float("nan")),
                m_arm.get("Strictly_Unseen_Targets (n=113)", float("nan")),
                ho_geo_blind_map.get(arm, float("nan")),
            ]))

    x1 = np.arange(len(cats1))
    labeled_series: set[str] = set()
    for ci in range(len(cats1)):
        active_idx = [idx_s for idx_s, s in enumerate(panel_b_series) if np.isfinite(s[3][ci])]
        if not active_idx:
            continue
        bw_c = min(0.24, 0.78 / len(active_idx))
        offs_c = (np.arange(len(active_idx)) - (len(active_idx) - 1) / 2.0) * bw_c
        for pos_k, idx_s in enumerate(active_idx):
            skey, lbl_s, col_s, vals_s = panel_b_series[idx_s]
            bar_lbl = lbl_s if skey not in labeled_series else None
            labeled_series.add(skey)
            ax1.bar(x1[ci] + offs_c[pos_k], float(vals_s[ci]), width=bw_c * 0.92, color=col_s, label=bar_lbl)
    ax1.axhline(0.50, color="#64748b", ls="--", lw=0.9)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats1, fontsize=8.5)
    ax1.set_ylabel("AUROC")
    ax1.set_ylim(0.40, 0.82)
    ax1.set_title("B. Blind Target & Shared-Substrate AUROC", fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.2)

    # Panel C: Known-Target Virtual Dosing (v2_drug_head) — strictly separated from Blind Target-ID
    vd_bk_map = {str(rr["split"]): float(rr["auroc"]) for _, rr in df_bk_supp.iterrows()}
    vd_auc = np.array([
        vd_bk_map.get("All_Scored_Experiments (n=230)", float("nan")),
        vd_bk_map.get("Strictly_Unseen_Targets (n=113)", float("nan")),
        ho_vd_val,
    ], dtype=float)
    f0_auc = np.array([
        f0_bk_map.get("All_Scored_Experiments (n=230)", float("nan")),
        f0_bk_map.get("Strictly_Unseen_Targets (n=113)", float("nan")),
        ho_f0_val if has_geo_vd else float("nan"),
    ], dtype=float)
    ok_f0 = np.isfinite(f0_auc)
    ok_vd = np.isfinite(vd_auc)
    ax2.bar(x1[ok_f0] - 0.18, f0_auc[ok_f0], width=0.34, color="#94a3b8", label="Parent Protein Baseline (f0_r24)")
    ax2.bar(x1[ok_vd] + 0.18, vd_auc[ok_vd], width=0.34, color="#b45309", hatch="//", edgecolor="#78350f", label="v2_drug_head (Known-Target Virtual Dosing)")
    if not has_geo_vd:
        ax2.text(
            x1[2], 0.58, "GEO 85: N/A (blind-only)",
            ha="center", va="center", fontsize=7.6, color="#475569", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#94a3b8", linestyle="--"),
        )
    ax2.axhline(0.50, color="#64748b", ls="--", lw=0.9)
    ax2.set_xticks(x1)
    ax2.set_xticklabels(cats1, fontsize=8.5)
    ax2.set_ylabel("AUROC")
    ax2.set_ylim(0.40, 0.82)
    ax2.set_title("C. Known-Target Virtual Dosing (v2_drug_head)", fontweight="bold")
    ax2.legend(frameon=False, fontsize=7.5)

    fig.savefig(OUT_DIR / "FIG_SEC3_BLIND_TARGET_ID_BENCHMARK.png", dpi=220)
    fig.savefig(OUT_DIR / "FIG_SEC3_BLIND_TARGET_ID_BENCHMARK.pdf")
    plt.close(fig)
    print("[Step 02] Supplementary virtual dosing tables & 3-panel summary figure (blind vs v2_drug_head separated) written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
