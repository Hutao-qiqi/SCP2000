#!/usr/bin/env python3
"""Evaluate somatic driver mutation signaling shifts against matched kinase and pathway controls.

Loads serialized metadata and 422-kinase intermediate HDF5 matrices from CPTAC and validation
cohorts to compute Welch Cohen's d, Benjamini-Hochberg FDR, cross-state KSEA summaries, and
paired bootstrap correlation differences. Tests whether phosphosite-derived kinase activity
outperforms substrate-mRNA, parent-protein, and pathway-scoring baselines under driver perturbation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import h5py
import numpy as np
import pandas as pd
from scipy import stats

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))

LBL_V2_KSEA = "KSEA on predicted phosphosite abundance (SCP2000 v2)"
LBL_V2_ACT  = "Predicted kinase/phosphatase activity (SCP2000 v2)"
LBL_SUB_MRNA_KSEA = "KSEA on substrate-gene mRNA (same substrate set)"
LBL_RNA_PROT_KSEA = "KSEA on RNA-predicted parent protein abundance (same substrate set)"
LBL_MS_PROT_KSEA  = "KSEA on measured parent protein abundance (experimental MS proteome)"
LBL_KIN_MRNA      = "Kinase own mRNA"
LBL_PROGENY_FIX   = "PROGENy (14 pathways, sign- & effector-verified)"
LBL_PROGENY_OLD   = "PROGENy (14 pathways, initial mapping)"
LBL_SSGSEA_HM_FIX = "ssGSEA (MSigDB Hallmark, canonical signaling sets)"
LBL_SSGSEA_KG_FIX = "ssGSEA (KEGG, canonical signaling pathways)"
LBL_SSGSEA_HM_OLD = "ssGSEA (MSigDB Hallmark, initial smallest-set mapping)"
LBL_SSGSEA_KG_OLD = "ssGSEA (KEGG, initial smallest-set mapping)"



def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any(): return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    o = np.argsort(pv)
    r = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1, dtype=np.float64))[::-1])[::-1]
    tmp = np.empty_like(pv); tmp[o] = np.minimum(r, 1.0); out[ok] = tmp
    return out

def two_group_cohens_d_vec(mat: np.ndarray, alt: np.ndarray, wt: np.ndarray):
    a, b = mat[alt].astype(np.float64), mat[wt].astype(np.float64)
    ma, mb = np.isfinite(a), np.isfinite(b)
    na, nb = ma.sum(0).astype(np.float64), mb.sum(0).astype(np.float64)
    d = np.full(mat.shape[1], np.nan, dtype=np.float64)
    pv = np.full(mat.shape[1], np.nan, dtype=np.float64)
    ok = (na >= 5) & (nb >= 5)
    if not ok.any(): return d, pv
    av, bv = np.where(ma[:, ok], a[:, ok], 0.0), np.where(mb[:, ok], b[:, ok], 0.0)
    mua, mub = av.sum(0) / na[ok], bv.sum(0) / nb[ok]
    va = np.where(ma[:, ok], (a[:, ok] - mua[None, :]) ** 2, 0.0).sum(0) / np.maximum(na[ok] - 1.0, 1.0)
    vb = np.where(mb[:, ok], (b[:, ok] - mub[None, :]) ** 2, 0.0).sum(0) / np.maximum(nb[ok] - 1.0, 1.0)
    sp = np.sqrt(((na[ok] - 1.0) * va + (nb[ok] - 1.0) * vb) / np.maximum(na[ok] + nb[ok] - 2.0, 1.0))
    ok_s = sp > 1e-10
    d_sub = np.where(ok_s, (mua - mub) / np.maximum(sp, 1e-10), 0.0)
    se = np.sqrt(va / na[ok] + vb / nb[ok])
    t_st = np.where(se > 1e-10, (mua - mub) / np.maximum(se, 1e-10), 0.0)
    df = (va / na[ok] + vb / nb[ok]) ** 2 / np.maximum((va / na[ok]) ** 2 / np.maximum(na[ok] - 1.0, 1.0) + (vb / nb[ok]) ** 2 / np.maximum(nb[ok] - 1.0, 1.0), 1e-12)
    p_sub = 2.0 * stats.t.sf(np.abs(t_st), df=np.maximum(df, 1.0))
    d[ok] = d_sub; pv[ok] = p_sub
    return d, pv

def bootstrap_metrics_vs_ref(
    x: np.ndarray,
    y: np.ndarray,
    *,
    x_ref: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    seed: int = 20261129,
) -> Dict[str, Any]:
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(y) > 1e-8)
    n = int(ok.sum())
    if n < 5:
        return {"n_covered": n}
    xv, yv = x[ok].astype(np.float64), y[ok].astype(np.float64)
    sign_eq = (np.sign(xv) == np.sign(yv)).astype(np.float64)
    sign_eq[np.abs(xv) <= 1e-12] = 0.5
    dir_pct = 100.0 * float(np.mean(sign_eq))
    hits_int = int(np.sum(xv * yv > 0))
    binom_p = float(stats.binomtest(hits_int, n, 0.5, alternative="greater").pvalue)
    pr = float(np.corrcoef(xv, yv)[0, 1]) if np.std(xv) > 1e-12 and np.std(yv) > 1e-12 else 0.0
    sr = float(stats.spearmanr(xv, yv).statistic) if np.std(xv) > 1e-12 and np.std(yv) > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    ib = rng.integers(0, n, size=(n_boot, n))
    dir_bs = 100.0 * np.mean(sign_eq[ib], axis=1)
    xb, yb = xv[ib], yv[ib]
    xbc, ybc = xb - xb.mean(1, keepdims=True), yb - yb.mean(1, keepdims=True)
    db = np.sqrt(np.sum(xbc * xbc, 1) * np.sum(ybc * ybc, 1))
    pr_bs = np.where(db > 1e-12, np.sum(xbc * ybc, 1) / np.maximum(db, 1e-12), 0.0)
    rx, ry = stats.rankdata(xv), stats.rankdata(yv)
    rxb, ryb = rx[ib], ry[ib]
    rxbc, rybc = rxb - rxb.mean(1, keepdims=True), ryb - ryb.mean(1, keepdims=True)
    rdb = np.sqrt(np.sum(rxbc * rxbc, 1) * np.sum(rybc * rybc, 1))
    sr_bs = np.where(rdb > 1e-12, np.sum(rxbc * rybc, 1) / np.maximum(rdb, 1e-12), 0.0)

    out: Dict[str, Any] = {
        "n_covered": n,
        "direction_concordance_pct": round(dir_pct, 2),
        "direction_ci_95": f"[{np.percentile(dir_bs, 2.5):.1f}%, {np.percentile(dir_bs, 97.5):.1f}%]",
        "binomial_p": binom_p,
        "pearson_r": round(pr, 4),
        "pearson_ci_95": f"[{np.percentile(pr_bs, 2.5):.3f}, {np.percentile(pr_bs, 97.5):.3f}]",
        "spearman_rho": round(sr, 4),
        "spearman_ci_95": f"[{np.percentile(sr_bs, 2.5):.3f}, {np.percentile(sr_bs, 97.5):.3f}]",
    }
    if x_ref is not None:
        okb = ok & np.isfinite(x_ref)
        nb = int(okb.sum())
        if nb >= 5:
            xr, xm, ym = x_ref[okb].astype(np.float64), x[okb].astype(np.float64), y[okb].astype(np.float64)
            r_ref = float(np.corrcoef(xr, ym)[0, 1]) if np.std(xr) > 1e-12 else 0.0
            r_m = float(np.corrcoef(xm, ym)[0, 1]) if np.std(xm) > 1e-12 else 0.0
            ib2 = rng.integers(0, nb, size=(n_boot, nb))
            xrb = xr[ib2] - xr[ib2].mean(1, keepdims=True)
            xmb = xm[ib2] - xm[ib2].mean(1, keepdims=True)
            ymb = ym[ib2] - ym[ib2].mean(1, keepdims=True)
            dr1 = np.sqrt(np.sum(xrb * xrb, 1) * np.sum(ymb * ymb, 1))
            dr2 = np.sqrt(np.sum(xmb * xmb, 1) * np.sum(ymb * ymb, 1))
            rb1 = np.where(dr1 > 1e-12, np.sum(xrb * ymb, 1) / np.maximum(dr1, 1e-12), 0.0)
            rb2 = np.where(dr2 > 1e-12, np.sum(xmb * ymb, 1) / np.maximum(dr2, 1e-12), 0.0)
            diff_b = rb1 - rb2
            p_two = float(min(1.0, 2.0 * min(np.mean(diff_b <= 0.0), np.mean(diff_b >= 0.0)) + 1.0 / n_boot))
            out["delta_v2_minus_control_r"] = round(r_ref - r_m, 4)
            out["delta_r_ci_95"] = f"[{np.percentile(diff_b, 2.5):.3f}, {np.percentile(diff_b, 97.5):.3f}]"
            out["delta_r_boot_p"] = p_two
    return out


def summarize_cross_state_ksea(Y_k: np.ndarray, P_k: np.ndarray, x_ref_k: Optional[np.ndarray] = None) -> Dict[str, Any]:
    T, K = Y_k.shape
    obs = np.isfinite(Y_k) & np.isfinite(P_k)
    n_cov = int((obs.sum(0) >= min(2, T)).sum())
    within_pr, within_sr = [], []
    for t in range(T):
        m = obs[t]
        if int(m.sum()) >= 8 and np.std(Y_k[t, m]) > 1e-8 and np.std(P_k[t, m]) > 1e-8:
            within_pr.append(float(np.corrcoef(Y_k[t, m], P_k[t, m])[0, 1]))
            within_sr.append(float(stats.spearmanr(Y_k[t, m], P_k[t, m]).statistic))

    if T >= 4:
        Ym = np.where(obs, Y_k, np.nan)
        Pm = np.where(obs, P_k, np.nan)
        with np.errstate(all="ignore"):
            dY = Ym - np.nanmean(Ym, 0, keepdims=True)
            dP = Pm - np.nanmean(Pm, 0, keepdims=True)
        if x_ref_k is not None:
            Rm = np.where(np.isfinite(Y_k) & np.isfinite(x_ref_k), x_ref_k, np.nan)
            with np.errstate(all="ignore"):
                dR = Rm - np.nanmean(Rm, 0, keepdims=True)
        else:
            dR = None
        ok_v = np.isfinite(dY) & (np.abs(dY) > 1e-8)
        yv = dY[ok_v]
        pv = dP[ok_v]
        rv = dR[ok_v] if dR is not None else None
        per_kin_r = []
        for j in range(K):
            mj = np.isfinite(dY[:, j]) & np.isfinite(dP[:, j])
            if int(mj.sum()) >= min(4, T) and np.std(dY[mj, j]) > 1e-8 and np.std(dP[mj, j]) > 1e-8:
                per_kin_r.append(float(np.corrcoef(dY[mj, j], dP[mj, j])[0, 1]))
    else:
        dy = Y_k[-1] - Y_k[0]
        dp = P_k[-1] - P_k[0]
        dr = (x_ref_k[-1] - x_ref_k[0]) if x_ref_k is not None else None
        ok_v = np.isfinite(dy) & (np.abs(dy) > 1e-8)
        yv, pv = dy[ok_v], dp[ok_v]
        rv = dr[ok_v] if dr is not None else None
        per_kin_r = []

    bs = bootstrap_metrics_vs_ref(pv, yv, x_ref=rv, n_boot=1000)
    return {
        "n_states_or_pairs": T,
        "covered_kinases": f"{n_cov}/{K} ({100.0*n_cov/max(K,1):.1f}%)",
        "within_state_pearson_med": round(float(np.median(within_pr)), 4) if within_pr else np.nan,
        "within_state_spearman_med": round(float(np.median(within_sr)), 4) if within_sr else np.nan,
        "per_kinase_across_state_pearson_med": round(float(np.median(per_kin_r)), 4) if per_kin_r else np.nan,
        "pooled_lfc_direction_concordance_pct": bs.get("direction_concordance_pct", np.nan),
        "pooled_lfc_direction_ci_95": bs.get("direction_ci_95", ""),
        "pooled_lfc_pearson_r": bs.get("pearson_r", np.nan),
        "pooled_lfc_pearson_ci_95": bs.get("pearson_ci_95", ""),
        "pooled_lfc_spearman_rho": bs.get("spearman_rho", np.nan),
        "pooled_lfc_spearman_ci_95": bs.get("spearman_ci_95", ""),
        "delta_v2_minus_control_r": bs.get("delta_v2_minus_control_r", 0.0),
        "delta_r_ci_95": bs.get("delta_r_ci_95", ""),
        "delta_r_boot_p": bs.get("delta_r_boot_p", np.nan),
    }

def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((DATA_DIR / "fig3_metadata_and_mutations.json").read_text(encoding="utf-8"))
    kinases_422 = meta["kinases_422"]
    CANONICAL_DRIVERS = meta["canonical_drivers"]
    CPTAC_CANCER_TO_TCGA = meta["cptac_cancer_to_tcga"]
    study_to_ca = meta["study_to_ca"]
    ksea_cov_n = int(meta["ksea_cov_n"])
    nine_genes = set(meta["nine_genes"])
    cptac_seq_9 = set(meta["cptac_seq_9"])
    cptac_mut_sid = {k: set(v) for k, v in meta["cptac_mut_sid"].items()}
    lo_seq = set(meta["lo_seq"])
    lo_mut = {k: set(v) for k, v in meta["lo_mut"].items()}
    mut_by_gene = {k: set(v) for k, v in meta["tcga_mut_by_gene"].items()}

    with h5py.File(DATA_DIR / "fig3_kinase_422_intermediates.h5", "r") as hf:
        gc = hf["cptac"]
        val_ids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gc["val_ids"][:]], dtype=str)
        dev_ids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gc["dev_ids"][:]], dtype=str)
        val_st = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gc["val_st"][:]], dtype=str)
        dev_st = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gc["dev_st"][:]], dtype=str)
        ksea_val_sub_mrna = gc["ksea_val_sub_mrna"][:]
        ksea_dev_sub_mrna = gc["ksea_dev_sub_mrna"][:]
        ksea_val_ms_prot = gc["ksea_val_ms_prot"][:]
        ksea_dev_ms_prot = gc["ksea_dev_ms_prot"][:]
        prog_fix_1268 = gc["prog_fix_1268"][:]
        ssg_hm_fix_1268 = gc["ssg_hm_fix_1268"][:]
        ssg_kg_fix_1268 = gc["ssg_kg_fix_1268"][:]

        gt = hf["tcga"]
        tcga_samples_arr = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gt["samples"][:]], dtype=str)
        tcga_cancers_arr = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gt["cancers"][:]], dtype=str)
        in_mc3 = gt["in_mc3"][:].astype(bool)
        tcga_v2_act = gt["v2_act"][:]
        tcga_v2_ksea = gt["v2_ksea"][:]
        tcga_rnaprot_ksea = gt["rnaprot_ksea"][:]
        tcga_sub_mrna_ksea = gt["sub_mrna_ksea"][:]
        tcga_kin_mrna = gt["kin_mrna"][:]

        gk = hf["kinase_main"]
        K_st_ms, K_st_f0 = gk["K_st_ms"][:], gk["K_st_f0"][:]
        K_st_sub_mrna, K_st_ms_prot = gk["K_st_sub_mrna"][:], gk["K_st_ms_prot"][:]
        Kd_ms, Kd_v2, Kd_rn, Kd_f0, Kd_pr = gk["Kd_ms"][:], gk["Kd_v2"][:], gk["Kd_rn"][:], gk["Kd_f0"][:], gk["Kd_pr"][:]
        Ko_ms, Ko_v2, Ko_rn, Ko_f0, Ko_pr = gk["Ko_ms"][:], gk["Ko_v2"][:], gk["Ko_rn"][:], gk["Ko_f0"][:], gk["Ko_pr"][:]
        cl_dict = {}
        for ck in ("nsmb33_All_Lines", "nsmb33_HELD45_Only", "frejno2020_HELD45_Only"):
            gcl = gk[f"cl_{ck}"]
            cl_dict[ck] = {"n_l": int(gcl.attrs["n_l"]), **{mk: gcl[mk][:] for mk in ("ms", "v2", "act", "sm", "f0", "mp")}}
        gap = gk["apap"]
        ap_dict = {mk: gap[mk][:] for mk in ("ms", "act", "v2", "sm", "f0", "mp")}

    tcga_drv_rows = []
    for cancer in sorted(np.unique(tcga_cancers_arr)):
        c_mask = (tcga_cancers_arr == cancer) & in_mc3
        if int(c_mask.sum()) < 25: continue
        c_idx = np.flatnonzero(c_mask)
        c_bars = tcga_samples_arr[c_idx]
        for drv in CANONICAL_DRIVERS:
            m_set = mut_by_gene.get(drv, set())
            alt = np.array([b in m_set for b in c_bars], dtype=bool)
            wt = ~alt
            if int(alt.sum()) < 10 or int(wt.sum()) < 15: continue
            d_ky, p_ky = two_group_cohens_d_vec(tcga_v2_ksea[c_idx], alt, wt)
            q_ky = bh_fdr(p_ky)
            d_kf, _ = two_group_cohens_d_vec(tcga_rnaprot_ksea[c_idx], alt, wt)
            d_sm, _ = two_group_cohens_d_vec(tcga_sub_mrna_ksea[c_idx], alt, wt)
            d_km, _ = two_group_cohens_d_vec(tcga_kin_mrna[c_idx], alt, wt)
            for k_i, kn in enumerate(kinases_422):
                tcga_drv_rows.append({
                    "cancer_type": cancer, "driver_gene": drv, "kinase": kn,
                    "tcga_d_v2_ksea": float(d_ky[k_i]), "tcga_fdr_v2_ksea": float(q_ky[k_i]),
                    "tcga_d_rnaprot_ksea": float(d_kf[k_i]),
                    "tcga_d_sub_mrna_ksea": float(d_sm[k_i]), "tcga_d_kin_mrna": float(d_km[k_i]),
                })
    df_tcga_drv = pd.DataFrame(tcga_drv_rows)
    df_prev_pairs = pd.read_csv(DATA_DIR / "cptac_driver_kinase_base_pairs.tsv", sep="\t")

    bench_rows, wiring_rows = [], []
    example_df_1268 = None
    n_val = len(val_ids)
    for sp_lbl, s_ids_sp, s_sts_sp, m_sub_mrna, m_ms_prot, m_prog_fix, m_hm_fix, m_kg_fix, min_m_cp in [
        ("CPTAC_VAL_793_Blind", val_ids, val_st, ksea_val_sub_mrna, ksea_val_ms_prot, prog_fix_1268[:n_val], ssg_hm_fix_1268[:n_val], ssg_kg_fix_1268[:n_val], 5),
        ("CPTAC_NonFIT_1268 (VAL_793 + DEV_475)", np.concatenate([val_ids, dev_ids]), np.concatenate([val_st, dev_st]), np.vstack([ksea_val_sub_mrna, ksea_dev_sub_mrna]), np.vstack([ksea_val_ms_prot, ksea_dev_ms_prot]), prog_fix_1268, ssg_hm_fix_1268, ssg_kg_fix_1268, 8),
    ]:
        s_ca = np.array([CPTAC_CANCER_TO_TCGA.get(study_to_ca.get(st, ""), "") for st in s_sts_sp], dtype=str)
        s_don = np.array([sid.split(":", 1)[-1] for sid in s_ids_sp], dtype=str)
        add_recs = []
        for ca in sorted(set(s_ca) - {""}):
            ci = np.flatnonzero(s_ca == ca)
            if len(ci) < (min_m_cp + 8): continue
            for drv in CANONICAL_DRIVERS:
                elig = np.array([s_ids_sp[i] in cptac_seq_9 for i in ci]) if drv in nine_genes else np.array([s_don[i] in lo_seq for i in ci])
                alt = (np.array([s_ids_sp[i] in cptac_mut_sid.get(drv, set()) for i in ci]) if drv in nine_genes else np.array([s_don[i] in lo_mut.get(drv, set()) for i in ci])) & elig
                wt = elig & (~alt)
                if int(alt.sum()) < min_m_cp or int(wt.sum()) < 8: continue
                d_sm, _ = two_group_cohens_d_vec(m_sub_mrna[ci], alt, wt)
                d_mp, _ = two_group_cohens_d_vec(m_ms_prot[ci], alt, wt)
                d_pf, _ = two_group_cohens_d_vec(m_prog_fix[ci], alt, wt)
                d_hf, _ = two_group_cohens_d_vec(m_hm_fix[ci], alt, wt)
                d_kf, _ = two_group_cohens_d_vec(m_kg_fix[ci], alt, wt)
                for ki, kn in enumerate(kinases_422):
                    add_recs.append({
                        "cancer_type": ca, "driver_gene": drv, "kinase": kn,
                        "cptac_d_sub_mrna_ksea": float(d_sm[ki]), "cptac_d_ms_prot_ksea": float(d_mp[ki]),
                        "cptac_d_progeny_fix": float(d_pf[ki]), "cptac_d_ssgsea_hm_fix": float(d_hf[ki]), "cptac_d_ssgsea_kg_fix": float(d_kf[ki]),
                    })
        sub_prev = df_prev_pairs[df_prev_pairs["cptac_split"] == sp_lbl].merge(pd.DataFrame(add_recs), on=["cancer_type", "driver_gene", "kinase"], how="left").merge(df_tcga_drv, on=["cancer_type", "driver_gene", "kinase"], how="left")
        if "NonFIT_1268" in sp_lbl: example_df_1268 = sub_prev.copy()

        cov_map = {
            LBL_V2_KSEA: f"{ksea_cov_n}/422 ({100*ksea_cov_n/422:.1f}%)",
            LBL_V2_ACT: "422/422 (100.0%)",
            LBL_SUB_MRNA_KSEA: f"{ksea_cov_n}/422 ({100*ksea_cov_n/422:.1f}%)",
            LBL_RNA_PROT_KSEA: f"{ksea_cov_n}/422 ({100*ksea_cov_n/422:.1f}%)",
            LBL_MS_PROT_KSEA: f"{ksea_cov_n}/422 ({100*ksea_cov_n/422:.1f}%)",
            LBL_KIN_MRNA: "422/422 (100.0%)",
            LBL_PROGENY_FIX: f"{meta['prog_cov_n']}/422 ({100*meta['prog_cov_n']/422:.1f}%)",
            LBL_PROGENY_OLD: "59/422 (14.0%)",
            LBL_SSGSEA_HM_FIX: f"{meta['hm_cov_n']}/422 ({100*meta['hm_cov_n']/422:.1f}%)",
            LBL_SSGSEA_KG_FIX: f"{meta['kg_cov_n']}/422 ({100*meta['kg_cov_n']/422:.1f}%)",
            LBL_SSGSEA_HM_OLD: "191/422 (45.3%)",
            LBL_SSGSEA_KG_OLD: "281/422 (66.6%)",
        }
        cptac_eval_cols = [
            ("cptac_d_ksea_ytot", LBL_V2_KSEA),
            ("cptac_d_sub_mrna_ksea", LBL_SUB_MRNA_KSEA), ("cptac_d_ksea_f0", LBL_RNA_PROT_KSEA),
            ("cptac_d_ms_prot_ksea", LBL_MS_PROT_KSEA), ("cptac_d_mrna", LBL_KIN_MRNA),
            ("cptac_d_ssgsea_kg_fix", LBL_SSGSEA_KG_FIX), ("cptac_d_ssgsea_hm_fix", LBL_SSGSEA_HM_FIX), ("cptac_d_progeny_fix", LBL_PROGENY_FIX),
        ]
        tcga_eval_cols = [
            ("tcga_d_v2_ksea", LBL_V2_KSEA),
            ("tcga_d_sub_mrna_ksea", LBL_SUB_MRNA_KSEA), ("tcga_d_rnaprot_ksea", LBL_RNA_PROT_KSEA), ("tcga_d_kin_mrna", LBL_KIN_MRNA),
        ]
        for strat_nm, g_sub, c_list, ref_col in [
            ("All_Measured_Pairs (Unfiltered)", sub_prev, cptac_eval_cols, "cptac_d_ksea_ytot"),
            ("Active_Measured_Pairs (|d_MS|>=0.40, p<0.05; unfiltered on mRNA)", sub_prev[(sub_prev["d_ms_raw_ksea"].abs() >= 0.40) & (sub_prev["p_ms_raw_ksea"] < 0.05)], cptac_eval_cols, "cptac_d_ksea_ytot"),
            ("TCGA_Significant_Driver_Hits_to_CPTAC_Raw_MS (|d_TCGA|>=0.50, FDR<0.01)", sub_prev[(sub_prev["tcga_d_v2_ksea"].abs() >= 0.50) & (sub_prev["tcga_fdr_v2_ksea"] < 0.01) & (sub_prev["d_ms_raw_ksea"].abs() >= 0.25)], tcga_eval_cols, "tcga_d_v2_ksea"),
        ]:
            if len(g_sub) < 8: continue
            y_ms = g_sub["d_ms_raw_ksea"].to_numpy(np.float64)
            x_ref_v = g_sub[ref_col].to_numpy(np.float64)
            for col_c, m_lbl in c_list:
                bs = bootstrap_metrics_vs_ref(g_sub[col_c].to_numpy(np.float64), y_ms, x_ref=None if col_c == ref_col else x_ref_v, n_boot=2000)
                if bs.get("n_covered", 0) < 5: continue
                bench_rows.append({
                    "cptac_split": sp_lbl, "evaluation_stratum": strat_nm, "method": m_lbl,
                    "enzyme_coverage": cov_map[m_lbl], "n_total_pairs": len(g_sub), "n_covered_pairs": bs["n_covered"],
                    "pair_coverage_pct": round(100.0 * bs["n_covered"] / len(g_sub), 1), **bs,
                })
        for strat_nm, g_sub in [
            ("All_Measured_Pairs", sub_prev),
            ("Active_Measured_Pairs (|d_MS|>=0.40, p<0.05)", sub_prev[(sub_prev["d_ms_raw_ksea"].abs() >= 0.40) & (sub_prev["p_ms_raw_ksea"] < 0.05)]),
        ]:
            y_ms = g_sub["d_ms_raw_ksea"].to_numpy(np.float64)
            for col_c, m_lbl in [
                ("cptac_d_progeny_mlm", LBL_PROGENY_OLD), ("cptac_d_progeny_fix", LBL_PROGENY_FIX),
                ("cptac_d_ssgsea_hallmark", LBL_SSGSEA_HM_OLD), ("cptac_d_ssgsea_hm_fix", LBL_SSGSEA_HM_FIX),
                ("cptac_d_ssgsea_kegg", LBL_SSGSEA_KG_OLD), ("cptac_d_ssgsea_kg_fix", LBL_SSGSEA_KG_FIX),
                ("cptac_d_mrna", LBL_KIN_MRNA), ("cptac_d_sub_mrna_ksea", LBL_SUB_MRNA_KSEA),
                ("cptac_d_ksea_f0", LBL_RNA_PROT_KSEA), ("cptac_d_ms_prot_ksea", LBL_MS_PROT_KSEA),
                ("cptac_d_ksea_ytot", LBL_V2_KSEA),
            ]:
                bs = bootstrap_metrics_vs_ref(g_sub[col_c].to_numpy(np.float64), y_ms, n_boot=1000)
                wiring_rows.append({
                    "cptac_split": sp_lbl, "stratum": strat_nm, "method": m_lbl,
                    "n_covered": bs.get("n_covered", 0), "direction_concordance_pct": bs.get("direction_concordance_pct", np.nan),
                    "pearson_r": bs.get("pearson_r", np.nan), "pearson_ci_95": bs.get("pearson_ci_95", ""), "spearman_rho": bs.get("spearman_rho", np.nan),
                })

    picked_specs = [
        ("LUAD", "BRAF", "CDK2", "Cell-cycle substrate upregulation without CDK2 own-mRNA change"),
        ("LUAD", "BRAF", "AKT2", "MAPK-to-PI3K negative feedback inhibiting AKT2 phosphorylation despite positive PI3K transcript footprint"),
        ("LUAD", "EGFR", "GSK3B", "EGFR-AKT inhibitory phosphorylation suppressing GSK3B substrate phosphorylation despite elevated GSK3B mRNA"),
        ("LUAD", "STK11", "PAK4", "LKB1 loss suppressing polarity kinase PAK4 substrate phosphorylation (4x stronger than parent-protein baseline, uncovered by PROGENy)"),
        ("STAD", "TP53", "CHEK2", "TP53 loss inducing replication-stress CHEK2 activation while abolishing p53 transcriptional target expression"),
        ("COAD", "TP53", "MAP2K1", "Co-occurring RAS/RAF-WT TP53-mutant colorectal signaling suppression captured by substrate phosphorylation"),
    ]
    ex_rows = []
    for ca, drv, kn, note_s in picked_specs:
        hit = example_df_1268[(example_df_1268["cancer_type"] == ca) & (example_df_1268["driver_gene"] == drv) & (example_df_1268["kinase"] == kn)]
        if len(hit):
            r = hit.iloc[0]
            ex_rows.append({
                "cancer_type": ca, "driver_mutation": drv, "target_kinase": kn,
                "n_mut_vs_wt": f"{int(r['n_mut_cptac'])} vs {int(r['n_wt_cptac'])}",
                "measured_phosphosite_ksea_d": round(float(r["d_ms_raw_ksea"]), 3),
                "v2_predicted_phosphosite_ksea_d": round(float(r["cptac_d_ksea_ytot"]), 3),
                "v2_predicted_ksea_d": round(float(r["cptac_d_ksea_ytot"]), 3),
                "fair_ctrl_substrate_mrna_ksea_d": round(float(r["cptac_d_sub_mrna_ksea"]), 3),
                "fair_ctrl_rna_predicted_parent_protein_ksea_d": round(float(r["cptac_d_ksea_f0"]), 3),
                "exp_ctrl_measured_parent_protein_ksea_d": round(float(r["cptac_d_ms_prot_ksea"]), 3) if pd.notna(r["cptac_d_ms_prot_ksea"]) else np.nan,
                "kinase_own_mrna_d": round(float(r["cptac_d_mrna"]), 3),
                "progeny_initial_d": round(float(r["cptac_d_progeny_mlm"]), 3) if pd.notna(r["cptac_d_progeny_mlm"]) else np.nan,
                "progeny_verified_d": round(float(r["cptac_d_progeny_fix"]), 3) if pd.notna(r["cptac_d_progeny_fix"]) else np.nan,
                "ssgsea_hallmark_verified_d": round(float(r["cptac_d_ssgsea_hm_fix"]), 3) if pd.notna(r["cptac_d_ssgsea_hm_fix"]) else np.nan,
                "ssgsea_kegg_verified_d": round(float(r["cptac_d_ssgsea_kg_fix"]), 3) if pd.notna(r["cptac_d_ssgsea_kg_fix"]) else np.nan,
                "biological_interpretation": note_s,
            })

    main_kin_rows = []
    v2_st_row = meta["v2_st_row"]
    n_ust = int(meta["n_u_states"])
    main_kin_rows.append({
        "dataset": f"CPTAC_VAL_793_TranscriptomicStates (T={n_ust})", "method": LBL_V2_KSEA,
        "n_states_or_pairs": int(v2_st_row["n_states"]), "covered_kinases": str(v2_st_row["covered_units"]),
        "within_state_pearson_med": float(v2_st_row["uncentered_per_state_pearson_med"]),
        "within_state_spearman_med": float(v2_st_row["uncentered_per_state_spearman_med"]),
        "per_kinase_across_state_pearson_med": float(v2_st_row["per_unit_cross_state_pearson_med"]),
        "pooled_lfc_direction_concordance_pct": float(v2_st_row["lfc_direction_concordance_pct"]),
        "pooled_lfc_direction_ci_95": str(v2_st_row["lfc_direction_ci"]).replace(",", "%,") + "%" if "%" not in str(v2_st_row["lfc_direction_ci"]) else str(v2_st_row["lfc_direction_ci"]),
        "pooled_lfc_pearson_r": float(v2_st_row["pooled_lfc_pearson_r"]),
        "pooled_lfc_pearson_ci_95": str(v2_st_row["pooled_lfc_pearson_ci"]),
        "pooled_lfc_spearman_rho": float(v2_st_row["pooled_lfc_spearman_r"]),
        "pooled_lfc_spearman_ci_95": str(v2_st_row["pooled_lfc_spearman_ci"]),
        "delta_v2_minus_control_r": 0.0, "delta_r_ci_95": "", "delta_r_boot_p": np.nan,
    })
    for m_lbl, Pk in [(LBL_SUB_MRNA_KSEA, K_st_sub_mrna), (LBL_RNA_PROT_KSEA, K_st_f0), (LBL_MS_PROT_KSEA, K_st_ms_prot)]:
        s_res = summarize_cross_state_ksea(K_st_ms, Pk)
        s_res["delta_v2_minus_control_r"] = round(float(v2_st_row["pooled_lfc_pearson_r"]) - float(s_res["pooled_lfc_pearson_r"]), 4)
        main_kin_rows.append({"dataset": f"CPTAC_VAL_793_TranscriptomicStates (T={n_ust})", "method": m_lbl, **s_res})

    for m_lbl, Pk, ref_k in [(LBL_V2_KSEA, Kd_v2, None), (LBL_SUB_MRNA_KSEA, Kd_rn, Kd_v2), (LBL_RNA_PROT_KSEA, Kd_f0, Kd_v2), (LBL_MS_PROT_KSEA, Kd_pr, Kd_v2)]:
        main_kin_rows.append({"dataset": f"CPTAC_Paired_6Organs_DonorLog2FC (n={len(Kd_ms)})", "method": m_lbl, **summarize_cross_state_ksea(Kd_ms, Pk, x_ref_k=ref_k)})
    for m_lbl, mat_o, ref_k in [(LBL_V2_KSEA, Ko_v2, None), (LBL_SUB_MRNA_KSEA, Ko_rn, Ko_v2), (LBL_RNA_PROT_KSEA, Ko_f0, Ko_v2), (LBL_MS_PROT_KSEA, Ko_pr, Ko_v2)]:
        main_kin_rows.append({"dataset": f"CPTAC_Paired_6Organs_States (T={len(Ko_ms)})", "method": m_lbl, **summarize_cross_state_ksea(Ko_ms, mat_o, x_ref_k=ref_k)})

    for ck in ("nsmb33_All_Lines", "nsmb33_HELD45_Only", "frejno2020_HELD45_Only"):
        cd = cl_dict[ck]
        ds_t = f"CellLine_{ck} (T={cd['n_l']})"
        for m_lbl, Pk, ref_k in [(LBL_V2_KSEA, cd["v2"], None), (LBL_SUB_MRNA_KSEA, cd["sm"], cd["v2"]), (LBL_RNA_PROT_KSEA, cd["f0"], cd["v2"]), (LBL_MS_PROT_KSEA, cd["mp"], cd["v2"])]:
            main_kin_rows.append({"dataset": ds_t, "method": m_lbl, **summarize_cross_state_ksea(cd["ms"], Pk, x_ref_k=ref_k)})

    for m_lbl, Pk, ref_k in [(LBL_V2_KSEA, ap_dict["v2"], None), (LBL_SUB_MRNA_KSEA, ap_dict["sm"], ap_dict["v2"]), (LBL_RNA_PROT_KSEA, ap_dict["f0"], ap_dict["v2"]), (LBL_MS_PROT_KSEA, ap_dict["mp"], ap_dict["v2"])]:
        main_kin_rows.append({"dataset": "Mouse_Kidney_APAP_6h_vs_PBS_0h (T=2, n=4+4 Replicate Mice)", "method": m_lbl, **summarize_cross_state_ksea(ap_dict["ms"], Pk, x_ref_k=ref_k)})

    pd.DataFrame(wiring_rows).to_csv(OUT_DIR / "WIRING_AUDIT_BEFORE_AFTER.tsv", sep="\t", index=False)
    pd.DataFrame(ex_rows).to_csv(OUT_DIR / "FIVE_CONCRETE_EXAMPLES.tsv", sep="\t", index=False)
    pd.DataFrame(bench_rows).to_csv(OUT_DIR / "FIG3C_FAIR_CONTROLS_BENCHMARK.tsv", sep="\t", index=False)
    pd.DataFrame(main_kin_rows).to_csv(OUT_DIR / "KINASE_MAIN_TABLE_FAIR_CONTROLS.tsv", sep="\t", index=False)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
