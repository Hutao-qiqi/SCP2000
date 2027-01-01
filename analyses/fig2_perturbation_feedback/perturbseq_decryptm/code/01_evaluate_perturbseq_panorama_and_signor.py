#!/usr/bin/env python3
"""Evaluate Perturb-seq virtual phosphoproteome landscapes, cross-screen replication, and direct kinase knockdown substrate shifts.

Analyzes K562 genome-wide, K562 essential, and RPE1 essential screens using Benjamini-Hochberg false discovery control and ZCA whitening to compare stoichiometry KSEA against kinase mRNA controls. This tests whether predicted signaling captures trans-regulatory cascades reproducible across lineages.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file

import os
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))


def bh_fdr_vec(pvals: np.ndarray) -> np.ndarray:
    orig_shape = pvals.shape
    flat = pvals.ravel()
    out = np.full_like(flat, np.nan, dtype=np.float64)
    ok = np.isfinite(flat)
    if not ok.any():
        return out.reshape(orig_shape)
    pv = np.clip(flat[ok], 0.0, 1.0)
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1, dtype=np.float64)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[order] = np.minimum(ranked, 1.0)
    out[ok] = tmp
    return out.reshape(orig_shape)


def zca_whiten_rows(X: np.ndarray, reg: float = 0.25) -> np.ndarray:
    Xc = X.astype(np.float32) - X.mean(axis=0, keepdims=True, dtype=np.float32)
    col_sd = np.maximum(Xc.std(axis=0, keepdims=True), 1e-4)
    Xc = Xc / col_sd
    N, D = Xc.shape
    if N < D:
        G = (Xc @ Xc.T) / float(D)
        tr_mean = float(np.trace(G)) / max(N, 1)
        evals, evecs = np.linalg.eigh(G)
        evals = np.maximum(evals, 0.0)
        inv_sqrt = 1.0 / np.sqrt((1.0 - reg) * evals + reg * max(tr_mean, 1e-8))
        Xw = (evecs * inv_sqrt[None, :]) @ (evecs.T @ Xc)
    else:
        C = (Xc.T @ Xc) / float(N)
        tr_mean = float(np.trace(C)) / max(D, 1)
        evals, evecs = np.linalg.eigh(C)
        evals = np.maximum(evals, 0.0)
        W = (evecs * (1.0 / np.sqrt((1.0 - reg) * evals + reg * max(tr_mean, 1e-8)))[None, :]) @ evecs.T
        Xw = Xc @ W
    Xw = Xw - Xw.mean(axis=1, keepdims=True)
    return (Xw / np.maximum(np.linalg.norm(Xw, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def raw_unit_rows(X: np.ndarray) -> np.ndarray:
    Xc = X.astype(np.float32) - X.mean(axis=1, keepdims=True, dtype=np.float32)
    return (Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    emap = pd.read_csv(resolve_reference_file("kinase_hgnc_reference.tsv", DATA_DIR), sep="\t")
    raw_hgnc_422 = [str(x).strip().upper() for x in emap["hgnc_symbol"]]
    sens_df = pd.read_csv(DATA_DIR / "PREDICTION_DISTRIBUTION_SENSORS.tsv", sep="\t").set_index("screen")

    screens = []
    with h5py.File(DATA_DIR / "REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5", "r") as hf:
        k422 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["kinases_422_hgnc"][:]]
        for s_nm in ("K562_GWPS_9866Genes", "K562_Essential_2057Genes", "RPE1_Essential_2393Genes"):
            g = hf[s_nm]
            kds = [x.decode() if isinstance(x, bytes) else str(x) for x in g["knockdown_genes"][:]]
            screens.append({
                "screen": s_nm,
                "kd_genes": kds,
                "kd_gene_to_idx": {gn: idx for idx, gn in enumerate(kds)},
                "d_ksea": g["delta_KSEA_protNorm"][:].astype(np.float32),
                "z_ksea": g["z_cal_KSEA_protNorm"][:].astype(np.float32),
                "d_mrna": g["delta_kinase_log2CPM"][:].astype(np.float32),
                "z_mrna": g["z_cal_kinase_log2CPM"][:].astype(np.float32),
                "fold_expr": g["target_fold_expr"][:].astype(np.float32),
                "ncells": g["ncells_total"][:],
                "n_sites_z3": g["n_phosphosites_abs_z_ge_3"][:],
                "n_core_controls": int(sens_df.loc[s_nm, "n_core_controls"]),
            })
    sc_gwps, sc_k562_ess, sc_rpe1_ess = screens

    landscape_rows = []
    for sc in screens:
        not_self = np.ones_like(sc["z_ksea"], dtype=bool)
        self_hits_ks, self_tot_ks = 0, 0
        for gi, gn in enumerate(sc["kd_genes"]):
            for ki, hk in enumerate(raw_hgnc_422):
                if gn == hk:
                    not_self[gi, ki] = False
        for ki, hk in enumerate(raw_hgnc_422):
            if hk in sc["kd_gene_to_idx"]:
                v = sc["d_ksea"][sc["kd_gene_to_idx"][hk], ki]
                if np.isfinite(v):
                    self_tot_ks += 1
                    if v < 0:
                        self_hits_ks += 1
        mrna_silent = np.isnan(sc["d_mrna"]) | (np.abs(sc["d_mrna"]) < 0.15)
        p_ksea = np.where(not_self & np.isfinite(sc["z_ksea"]), 2.0 * stats.norm.sf(np.abs(sc["z_ksea"])), np.nan)
        q_ksea = bh_fdr_vec(p_ksea)
        sig_ks_01 = not_self & np.isfinite(sc["z_ksea"]) & (np.abs(sc["z_ksea"]) >= 3.0) & (q_ksea < 0.01)
        sig_ks_05 = not_self & np.isfinite(sc["z_ksea"]) & (np.abs(sc["z_ksea"]) >= 3.0) & (q_ksea < 0.05)
        landscape_rows.append({
            "screen": sc["screen"],
            "n_knockdown_genes": len(sc["kd_genes"]),
            "n_core_controls": sc["n_core_controls"],
            "median_target_mrna_remaining_fold": round(float(np.nanmedian(sc["fold_expr"])), 4),
            "self_knockdown_KSEA_decrease_count": f"{self_hits_ks}/{self_tot_ks}",
            "self_knockdown_KSEA_decrease_pct": round(100.0 * self_hits_ks / max(self_tot_ks, 1), 2),
            "trans_edges_KSEA_z3_fdr001": int(sig_ks_01.sum()),
            "trans_edges_KSEA_z3_fdr005": int(sig_ks_05.sum()),
            "mrna_silent_pct_KSEA_fdr001": round(100.0 * float((sig_ks_01 & mrna_silent).sum()) / max(int(sig_ks_01.sum()), 1), 2),
            "knockdowns_with_hit_KSEA_fdr001": int(sig_ks_01.any(axis=1).sum()),
            "total_phosphosite_hits_z_ge_3": int(sc["n_sites_z3"].sum()),
        })
    pd.DataFrame(landscape_rows).to_csv(OUT_DIR / "SCREEN_LANDSCAPE_SUMMARY.tsv", sep="\t", index=False)

    zpack = np.load(DATA_DIR / "perturbseq_2a_2b_zca_pack.npz", allow_pickle=False)
    repro_rows = []
    for lbl_pair, sc_a, sc_b in [
        ("K562_GWPS_vs_K562_Essential_SameLineage", sc_gwps, sc_k562_ess),
        ("K562_Essential_vs_RPE1_Essential_CrossLineage", sc_k562_ess, sc_rpe1_ess),
        ("K562_GWPS_vs_RPE1_Essential_CrossLineage", sc_gwps, sc_rpe1_ess),
    ]:
        common_g = sorted(set(sc_a["kd_genes"]) & set(sc_b["kd_genes"]))
        ia = np.array([sc_a["kd_gene_to_idx"][g] for g in common_g], dtype=int)
        ib = np.array([sc_b["kd_gene_to_idx"][g] for g in common_g], dtype=int)
        for rd_lbl, za, zb in [
            ("KSEA (Stoichiometry Phosphosites)", sc_a["z_ksea"][ia], sc_b["z_ksea"][ib]),
            ("Kinase_mRNA (Control)", sc_a["z_mrna"][ia], sc_b["z_mrna"][ib]),
        ]:
            strong = np.isfinite(za) & np.isfinite(zb) & (np.abs(za) >= 3.0) & (np.abs(zb) >= 2.0)
            n_st = int(strong.sum())
            dir_acc = round(100.0 * float((np.sign(za[strong]) == np.sign(zb[strong])).mean()), 2) if n_st >= 5 else np.nan
            pr_st = round(float(stats.pearsonr(za[strong], zb[strong])[0]), 4) if n_st >= 10 else np.nan
            ok_all = np.isfinite(za) & np.isfinite(zb) & (np.maximum(np.abs(za), np.abs(zb)) >= 3.0)
            pr_all = round(float(stats.pearsonr(za[ok_all], zb[ok_all])[0]), 4) if int(ok_all.sum()) >= 10 else np.nan
            repro_rows.append({
                "comparison": lbl_pair,
                "n_shared_knockdowns": len(common_g),
                "readout": rd_lbl,
                "n_replicated_edges_z3_z2": n_st,
                "direction_concordance_pct": dir_acc,
                "pearson_r_replicated_edges": pr_st,
                "pearson_r_active_edges": pr_all,
            })
    sig_A33, sig_B33 = zpack["cross33_sig_A"], zpack["cross33_sig_B"]
    repro_rows.append({
        "comparison": "K562_GWPS_vs_K562_Essential_SameLineage",
        "n_shared_knockdowns": int(zpack["cross33_n_shared"][0]),
        "readout": "Phospho_Stoichiometry_33101_Sites (D_shared)",
        "n_replicated_edges_z3_z2": int(len(sig_A33)),
        "direction_concordance_pct": round(100.0 * float((np.sign(sig_A33) == np.sign(sig_B33)).mean()), 2),
        "pearson_r_replicated_edges": round(float(stats.pearsonr(sig_A33, sig_B33)[0]), 4),
        "pearson_r_active_edges": np.nan,
    })
    pd.DataFrame(repro_rows).to_csv(OUT_DIR / "CROSS_SCREEN_REPLICATION.tsv", sep="\t", index=False)

    # --- Fig. 2a: Day-6 K562_Essential Direct Kinase Knockdown Substrate Downregulation ---
    ek_names = [str(x) for x in zpack["ess_kin_names"]]
    ek_off = zpack["ess_kin_offsets"]
    ek_zd, ek_zy, ek_zf = zpack["ess_kin_zd"], zpack["ess_kin_zy"], zpack["ess_kin_zf"]
    ek_rows = []
    for idx_k, knm in enumerate(ek_names):
        a0, a1 = int(ek_off[idx_k]), int(ek_off[idx_k + 1])
        zd, zy, zf = ek_zd[a0:a1], ek_zy[a0:a1], ek_zf[a0:a1]
        gi = sc_k562_ess["kd_gene_to_idx"][knm]
        ek_rows.append({
            "row_type": "Single_Essential_Kinase",
            "stratum_or_kinase": knm,
            "n_kinases": 1,
            "crispri_remaining_mrna_fold": round(float(sc_k562_ess["fold_expr"][gi]), 4),
            "n_phosphosites_abs_z_ge_3": int(sc_k562_ess["n_sites_z3"][gi]),
            "n_direct_substrate_pairs": int(len(zd)),
            "kinase_mean_down_pct_Dshared": 100.0 if float(np.mean(zd)) < 0 else 0.0,
            "site_downregulated_pct_Dshared": round(100.0 * float((zd < 0).mean()), 2),
            "site_downregulated_pct_Ytotal": round(100.0 * float((zy < 0).mean()), 2),
            "ctrl_F0_downregulated_pct": round(100.0 * float((zf < 0).mean()), 2),
            "mean_substrate_z_Dshared": round(float(np.mean(zd)), 4),
            "binomial_p_Dshared_down": float(stats.binomtest(int((zd < 0).sum()), len(zd), 0.5, alternative="greater").pvalue),
        })
    df_ek_ind = pd.DataFrame(ek_rows)
    summary_ek = []
    for slbl, mask in [
        ("All_20_K562_Essential_Kinases_Day6", np.ones(len(ek_names), dtype=bool)),
        ("Phenotypic_K562_Essential_Kinases_Day6 (n_sites_|z|>=3 >= 50)", df_ek_ind["n_phosphosites_abs_z_ge_3"].to_numpy() >= 50),
    ]:
        zds = np.concatenate([ek_zd[int(ek_off[i]):int(ek_off[i + 1])] for i in np.flatnonzero(mask)])
        zys = np.concatenate([ek_zy[int(ek_off[i]):int(ek_off[i + 1])] for i in np.flatnonzero(mask)])
        zfs = np.concatenate([ek_zf[int(ek_off[i]):int(ek_off[i + 1])] for i in np.flatnonzero(mask)])
        k_down = int((df_ek_ind.loc[mask, "mean_substrate_z_Dshared"] < 0).sum())
        k_tot = int(mask.sum())
        summary_ek.append({
            "row_type": "Stratum_Summary",
            "stratum_or_kinase": slbl,
            "n_kinases": k_tot,
            "crispri_remaining_mrna_fold": round(float(df_ek_ind.loc[mask, "crispri_remaining_mrna_fold"].median()), 4),
            "n_phosphosites_abs_z_ge_3": int(df_ek_ind.loc[mask, "n_phosphosites_abs_z_ge_3"].median()),
            "n_direct_substrate_pairs": int(len(zds)),
            "kinase_mean_down_pct_Dshared": round(100.0 * k_down / max(k_tot, 1), 2),
            "site_downregulated_pct_Dshared": round(100.0 * float((zds < 0).mean()), 2),
            "site_downregulated_pct_Ytotal": round(100.0 * float((zys < 0).mean()), 2),
            "ctrl_F0_downregulated_pct": round(100.0 * float((zfs < 0).mean()), 2),
            "mean_substrate_z_Dshared": round(float(np.mean(zds)), 4),
            "binomial_p_Dshared_down": float(stats.binomtest(int((zds < 0).sum()), len(zds), 0.5, alternative="greater").pvalue),
        })
    pd.concat([pd.DataFrame(summary_ek), df_ek_ind], ignore_index=True).to_csv(
        OUT_DIR / "ESSENTIAL_KINASE_DIRECT_SUBSTRATE_DOWNREGULATION.tsv", sep="\t", index=False
    )

    # --- Backward-compatible DEPMAP_CRISPR_COESSENTIALITY.tsv for 02_evaluate_decryptm_and_plot_fig4.py ---
    sig_df = pd.read_csv(DATA_DIR / "signor_human_all_20261115.tsv", sep="\t", low_memory=False)
    sig_p = sig_df[(sig_df["TYPEA"] == "protein") & (sig_df["TYPEB"] == "protein")].copy()
    signor_genes = set(sig_p["ENTITYA"].astype(str).str.strip().str.upper()) | set(sig_p["ENTITYB"].astype(str).str.strip().str.upper())

    cz = np.load(DATA_DIR / "depmap_crispr_kd_subset.npz", allow_pickle=False)
    crispr_df = pd.DataFrame(cz["mat"], columns=[str(x) for x in cz["genes"]])
    coess_rows = []
    # Strictly matched same-gene-set evaluation across readouts (NO per-readout z-threshold filtering)
    for sc in screens:
        for subset_lbl, gf in [("SIGNOR_Signaling_Network_Genes", lambda g: g in signor_genes), ("All_Signaling_Responsive_Knockdowns", lambda g: True)]:
            shared_idx = [
                i for i, g in enumerate(sc["kd_genes"])
                if g in crispr_df.columns and gf(g)
                and np.any(np.isfinite(sc["z_ksea"][i])) and np.any(np.isfinite(sc["z_mrna"][i]))
            ]
            if len(shared_idx) < 30:
                continue
            for rd_tag, z_mat in [("KSEA_Stoichiometry", sc["z_ksea"]), ("Kinase_mRNA_Control", sc["z_mrna"])]:
                cand_idx = shared_idx
                c_genes = [sc["kd_genes"][i] for i in cand_idx]
                cr_m = crispr_df[c_genes].to_numpy(dtype=np.float64)
                cr_m = np.where(np.isfinite(cr_m), cr_m - np.nanmean(cr_m, axis=0, keepdims=True), 0.0)
                cr_n = np.sqrt(np.maximum(np.sum(cr_m ** 2, axis=0, keepdims=True), 1e-12))
                coess_r = (cr_m.T @ cr_m) / (cr_n.T @ cr_n)
                ze = np.where(np.isfinite(z_mat[cand_idx].astype(np.float64)), z_mat[cand_idx].astype(np.float64), 0.0)
                ze_c = ze - np.mean(ze, axis=1, keepdims=True)
                ze_n = np.sqrt(np.maximum(np.sum(ze_c ** 2, axis=1, keepdims=True), 1e-12))
                sig_sim = (ze_c @ ze_c.T) / (ze_n @ ze_n.T)
                iu, ju = np.triu_indices(len(c_genes), k=1)
                v_sim, v_co = sig_sim[iu, ju], coess_r[iu, ju]
                y_co = (v_co >= 0.25).astype(int)
                n_pos = int(y_co.sum())
                if n_pos < 5:
                    continue
                ord_s = np.argsort(-v_sim)
                yo = y_co[ord_s]
                base = n_pos / float(len(v_sim))
                k05, k10, k50 = max(1, int(round(0.005 * len(v_sim)))), max(1, int(round(0.01 * len(v_sim)))), max(1, int(round(0.05 * len(v_sim))))
                pr_c, pp_c = stats.pearsonr(v_sim, v_co)
                coess_rows.append({
                    "screen": sc["screen"],
                    "readout": rd_tag,
                    "gene_stratum": subset_lbl,
                    "n_genes": len(c_genes),
                    "n_pairs": len(v_sim),
                    "n_coessential_r_ge_025": n_pos,
                    "top_05pct_fold_enrichment": round(float(np.mean(yo[:k05])) / base, 3),
                    "top_1pct_fold_enrichment": round(float(np.mean(yo[:k10])) / base, 3),
                    "top_5pct_fold_enrichment": round(float(np.mean(yo[:k50])) / base, 3),
                    "pearson_r": round(float(pr_c), 4),
                    "pearson_p": float(pp_c),
                    "supplement_auroc": round(float(roc_auc_score(y_co, v_sim)), 4),
                })
    pd.DataFrame(coess_rows).to_csv(OUT_DIR / "DEPMAP_CRISPR_COESSENTIALITY.tsv", sep="\t", index=False)

    # --- Fig. 2b & S3: Strictly Matched-Gene-Set Spherical ZCA Benchmark (CORUM + Wainberg GLS Co-Essentiality) ---
    common_1964 = [str(x) for x in zpack["common_1964"]]
    idx_e1964 = np.array([sc_k562_ess["kd_gene_to_idx"][g] for g in common_1964], dtype=np.int64)
    es_zk = np.nan_to_num(sc_k562_ess["z_ksea"][idx_e1964], nan=0.0)
    es_zm = np.nan_to_num(sc_k562_ess["z_mrna"][idx_e1964], nan=0.0).copy()
    k422_i = {k: i for i, k in enumerate(k422)}
    for ii, g in enumerate(common_1964):
        if g in k422_i:
            es_zm[ii, k422_i[g]] = 0.0

    cr_m = crispr_df[common_1964].to_numpy(dtype=np.float32)
    cr_m = np.where(np.isfinite(cr_m), cr_m - np.nanmean(cr_m, axis=0, keepdims=True), 0.0)
    cr_zca = zca_whiten_rows(cr_m.T, reg=0.20)
    coess_gls_mat = cr_zca @ cr_zca.T

    corum_adj = np.zeros((len(common_1964), len(common_1964)), dtype=np.int8)
    for a, b in zpack["corum_ij"]:
        corum_adj[a, b] = corum_adj[b, a] = 1
    sig_corum_adj = np.zeros((len(common_1964), len(common_1964)), dtype=np.int8)
    for a, b in zpack["sig_corum_ij"]:
        sig_corum_adj[a, b] = sig_corum_adj[b, a] = 1

    # Strictly same-screen factor definitions with explicit screen provenance (NO cross-screen comparison!)
    factors = [
        ("K562_Essential_2057Genes", "D_shared_33101_ZCA025", zpack["F_ess_D33_zca"]),
        ("K562_Essential_2057Genes", "D_shared_33101_Unwhitened", zpack["F_ess_D33_raw"]),
        ("K562_Essential_2057Genes", "Y_total_33101_ZCA025", zpack["F_ess_Y33_zca"]),
        ("K562_Essential_2057Genes", "KSEA_Stoichiometry_ZCA025", zca_whiten_rows(es_zk, 0.25)),
        ("K562_Essential_2057Genes", "KSEA_Stoichiometry_Unwhitened", raw_unit_rows(es_zk)),
        ("K562_Essential_2057Genes", "Kinase_mRNA_422_ZCA025", zca_whiten_rows(es_zm, 0.25)),
        ("K562_Essential_2057Genes", "Kinase_mRNA_422_Unwhitened", raw_unit_rows(es_zm)),
        ("K562_Essential_2057Genes", "Parent_Protein_F0_33101_ZCA025", zpack["F_ess_F033_zca"]),
        ("K562_GWPS_9866Genes", "GWPS_D_shared_33101_ZCA025", zpack["F_gw_D33_zca"]),
        ("K562_GWPS_9866Genes", "GWPS_Full_Transcriptome_7816_ZCA025", zpack["F_gw_R78_zca"]),
        ("K562_GWPS_9866Genes", "GWPS_Full_Transcriptome_7816_Unwhitened", zpack["F_gw_R78_raw"]),
    ]

    # Strictly objective, non-model-selected gene strata (ZERO circular model KSEA filtering!)
    s_all = np.arange(len(common_1964))
    s_signor = np.array([i for i, g in enumerate(common_1964) if g in signor_genes], dtype=np.int64)

    zca_rows = []
    for bench_lbl, s_idx, y_mat, thr_v in [
        ("CORUM_All_Complexes__All_Essential_Genes", s_all, corum_adj, 0.5),
        ("CORUM_All_Complexes__SIGNOR_Signaling_Genes", s_signor, corum_adj, 0.5),
        ("CORUM_NonHousekeeping_Signaling_Complexes__All_Essential_Genes", s_all, sig_corum_adj, 0.5),
        ("CORUM_NonHousekeeping_Signaling_Complexes__SIGNOR_Signaling_Genes", s_signor, sig_corum_adj, 0.5),
        ("DepMap_GLS_Whitened_CoEssentiality__All_Essential_Genes", s_all, coess_gls_mat, 0.15),
        ("DepMap_GLS_Whitened_CoEssentiality__SIGNOR_Signaling_Genes", s_signor, coess_gls_mat, 0.15),
    ]:
        iu, ju = np.triu_indices(len(s_idx), k=1)
        y_bin = (y_mat[np.ix_(s_idx, s_idx)][iu, ju] >= thr_v).astype(int)
        n_pos = int(y_bin.sum())
        k1 = max(1, int(round(0.01 * len(iu))))
        base_r = n_pos / float(len(iu))
        for scr_nm, m_nm, F in factors:
            Fs = F[s_idx]
            sim = (Fs @ Fs.T)[iu, ju]
            auc = float(roc_auc_score(y_bin, sim))
            fe1 = float(y_bin[np.argsort(-sim)[:k1]].mean() / base_r)
            _, mw_p = stats.mannwhitneyu(sim[y_bin == 1], sim[y_bin == 0], alternative="two-sided")
            zca_rows.append({
                "screen": scr_nm,
                "benchmark_and_stratum": bench_lbl,
                "method": m_nm,
                "whitening": "Spherical_ZCA_reg0.25" if "ZCA025" in m_nm else "Unwhitened_Raw_Cosine",
                "n_genes_matched": int(len(s_idx)),
                "n_gene_pairs": int(len(iu)),
                "n_positive_pairs": n_pos,
                "auroc": round(auc, 4),
                "top_1pct_fold_enrichment": round(fe1, 2),
                "mannwhitney_p": float(mw_p),
            })
    pd.DataFrame(zca_rows).to_csv(OUT_DIR / "CORUM_AND_GLS_COESSENTIALITY_ZCA_BENCHMARK.tsv", sep="\t", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
