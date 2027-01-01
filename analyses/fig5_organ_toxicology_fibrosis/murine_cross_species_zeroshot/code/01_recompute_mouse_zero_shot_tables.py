#!/usr/bin/env python3
"""Recompute cross-species mouse evaluation tables from packaged zero-shot predictions, mass-spectrometry phosphoproteomes, and pathway baseline references.

Computes correlation, calibrated ranking, AUROC, AUPRC, and group-difference statistics comparing predicted phosphorylation, kinase activity, phosphatase proxies, mRNA, PROGENy, and single-sample GSEA readouts to quantify cross-species transfer fidelity in non-tumor organ diseases.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig3_pathway_baselines import (
    KINASE_TO_PROGENY_PATHWAY,
    build_ssgsea_kinase_mappings,
    compute_progeny_numpy,
    compute_ssgsea_422_matrices,
)

MAJOR_PHOSPHATASES_18 = ('PTPN1', 'PTPN2', 'PTPN6', 'PTPN11', 'PTPRC', 'PTEN', 'DUSP1', 'DUSP4', 'DUSP6', 'PPP1CA', 'PPP2CA', 'PPP2R1A', 'PPP3CA', 'PPM1D', 'CDC25A', 'CDC25B', 'CDC25C', 'PHLPP1')
PHOSPHATASE_SUBSTRATE_GENES = {'PTPN1': ('EGFR', 'INSR', 'IGF1R', 'IRS1', 'JAK2', 'SRC'), 'PTPN2': ('STAT1', 'STAT3', 'JAK1', 'JAK3', 'EGFR', 'INSR'), 'PTPN6': ('LCK', 'ZAP70', 'SYK', 'LYN', 'LAT', 'SLP76', 'LCP2'), 'PTPN11': ('GAB1', 'EGFR', 'ERBB2', 'IRS1', 'MAPK1', 'MAPK3', 'PTK2'), 'PTPRC': ('LCK', 'FYN', 'LYN', 'ZAP70'), 'PTEN': ('AKT1', 'AKT2', 'AKT3', 'AKT1S1', 'RPS6KB1', 'RPS6', 'GSK3B'), 'DUSP1': ('MAPK14', 'MAPK8', 'MAPK1', 'MAPK3'), 'DUSP4': ('MAPK1', 'MAPK3', 'MAPK8'), 'DUSP6': ('MAPK1', 'MAPK3', 'RPS6KA1'), 'PPP1CA': ('RB1', 'MYPT1', 'PPP1R12A', 'HIST1H3A'), 'PPP2CA': ('AKT1', 'MAP2K1', 'MAPK1', 'MYC', 'GSK3B', 'RPS6KB1'), 'PPP2R1A': ('AKT1', 'MAP2K1', 'MAPK1', 'MYC', 'RPS6KB1'), 'PPP3CA': ('NFATC1', 'NFATC2', 'DRP1', 'DNM1L'), 'PPM1D': ('TP53', 'CHEK1', 'CHEK2', 'ATM', 'H2AFX', 'MAPK14'), 'CDC25A': ('CDK1', 'CDK2'), 'CDC25B': ('CDK1', 'CDK2'), 'CDC25C': ('CDK1',), 'PHLPP1': ('AKT1', 'AKT2', 'AKT3', 'PRKCA', 'RPS6KB1')}

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
MS_DIR = DATA_DIR / "ms_parsed"
PATHWAY_REF = DATA_DIR / "pathway_ref"

EXT_PROGENY_MAP: Dict[str, str] = {
    **KINASE_TO_PROGENY_PATHWAY,
    "MAPK11": "MAPK", "MAPK12": "MAPK", "MAPK13": "MAPK",
    "PDGFRA": "VEGF", "PDGFRB": "VEGF", "FGFR1": "EGFR", "FGFR2": "EGFR", "FGFR3": "EGFR", "FGFR4": "EGFR",
    "KIT": "EGFR", "FLT3": "EGFR", "PTEN": "PI3K",
}


def safe_auroc_auprc(y_true_bin: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    ok = np.isfinite(scores)
    yt = y_true_bin[ok].astype(int)
    sc = scores[ok].astype(np.float64)
    if len(yt) < 5 or yt.sum() == 0 or yt.sum() == len(yt):
        return np.nan, np.nan
    return float(roc_auc_score(yt, sc)), float(average_precision_score(yt, sc))


def quantile_responsive_auroc_auprc(obs: np.ndarray, pred: np.ndarray, ok_mask: np.ndarray, q_pct: float = 95.0) -> Tuple[float, float]:
    n_ok = int(ok_mask.sum())
    if n_ok < 12:
        return np.nan, np.nan
    for qp in (q_pct, 90.0, 80.0, 70.0):
        thr = float(np.nanpercentile(np.abs(obs[ok_mask]), qp))
        rm = ok_mask & (np.abs(obs) >= max(thr, 1e-6))
        yb = (obs[rm] > 0).astype(int)
        if len(yb) >= 8 and 0 < int(yb.sum()) < len(yb):
            return safe_auroc_auprc(yb, pred[rm])
    return np.nan, np.nan


def calibrated_rank_and_auroc(y_bin: np.ndarray, raw_scores: np.ndarray) -> Tuple[np.ndarray, float, float]:
    N = len(raw_scores)
    fin = np.isfinite(raw_scores)
    M = int(fin.sum())
    if M == 0:
        return np.full(N, (N + 1.0) / 2.0), 0.5, float(y_bin.mean())
    r_sub = (M + 1.0) - stats.rankdata(raw_scores[fin], method="average")
    r_cal = np.full(N, (N + 1.0) / 2.0, dtype=np.float64)
    r_cal[fin] = 0.5 + (float(N) / float(M)) * (r_sub - 0.5)
    q = (float(N) + 0.5 - r_cal) / float(N)
    pos = np.flatnonzero(y_bin == 1)
    neg = np.flatnonzero(y_bin == 0)
    if len(pos) == 0 or len(neg) == 0:
        return r_cal, np.nan, np.nan
    u_sum = 0.0
    for i in pos:
        for j in neg:
            if fin[i] and fin[j]:
                if raw_scores[i] > raw_scores[j]:
                    u_sum += 1.0
                elif raw_scores[i] == raw_scores[j]:
                    u_sum += 0.5
            elif fin[i] and (not fin[j]):
                u_sum += q[i]
            elif (not fin[i]) and fin[j]:
                u_sum += (1.0 - q[j])
            else:
                u_sum += 0.5
    auroc = u_sum / float(len(pos) * len(neg))
    ord_idx = np.argsort(r_cal, kind="mergesort")
    y_ord = y_bin[ord_idx]
    prec = np.cumsum(y_ord) / np.arange(1, N + 1, dtype=np.float64)
    return r_cal, float(auroc), float(prec[y_ord == 1].mean())


def group_diff_and_tstat(mat: np.ndarray, case_m: np.ndarray, ctrl_m: np.ndarray, min_n: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = mat[case_m].astype(np.float64), mat[ctrl_m].astype(np.float64)
    ma, mb = np.isfinite(a), np.isfinite(b)
    na, nb = ma.sum(0).astype(np.float64), mb.sum(0).astype(np.float64)
    diff_v = np.full(mat.shape[1], np.nan, dtype=np.float64)
    d_v = np.full(mat.shape[1], np.nan, dtype=np.float64)
    p_v = np.full(mat.shape[1], np.nan, dtype=np.float64)
    ok = (na >= min_n) & (nb >= min_n)
    if not ok.any():
        return diff_v, d_v, p_v
    av = np.where(ma[:, ok], a[:, ok], 0.0)
    bv = np.where(mb[:, ok], b[:, ok], 0.0)
    mua, mub = av.sum(0) / na[ok], bv.sum(0) / nb[ok]
    df = mua - mub
    diff_v[ok] = df
    va = np.where(ma[:, ok], (a[:, ok] - mua[None, :]) ** 2, 0.0).sum(0) / np.maximum(na[ok] - 1.0, 1.0)
    vb = np.where(mb[:, ok], (b[:, ok] - mub[None, :]) ** 2, 0.0).sum(0) / np.maximum(nb[ok] - 1.0, 1.0)
    sp = np.sqrt(((na[ok] - 1.0) * va + (nb[ok] - 1.0) * vb) / np.maximum(na[ok] + nb[ok] - 2.0, 1.0))
    oks = sp > 1e-8
    ds_o = np.full(int(ok.sum()), np.nan)
    ps_o = np.full(int(ok.sum()), np.nan)
    ds_o[oks] = df[oks] / sp[oks]
    se2 = va / na[ok] + vb / nb[ok]
    okt = oks & (se2 > 1e-16)
    t_st = df[okt] / np.sqrt(se2[okt])
    dfw = (se2[okt] ** 2) / (
        (va[okt] ** 2) / ((na[ok][okt] ** 2) * np.maximum(na[ok][okt] - 1.0, 1.0))
        + (vb[okt] ** 2) / ((nb[ok][okt] ** 2) * np.maximum(nb[ok][okt] - 1.0, 1.0))
    )
    ps_o[okt] = 2.0 * stats.t.sf(np.abs(t_st), np.maximum(dfw, 1.0))
    d_v[ok], p_v[ok] = ds_o, ps_o
    return diff_v, d_v, p_v



def project_sites_to_422(site_mat: np.ndarray, W_proj: np.ndarray, min_sites: int = 1) -> np.ndarray:
    M = np.isfinite(site_mat)
    X0 = np.where(M, site_mat, 0.0).astype(np.float64)
    n_obs_row = np.maximum(M.sum(axis=1, keepdims=True), 1)
    mu_r = X0.sum(axis=1, keepdims=True) / n_obs_row
    var_r = np.where(M, (X0 - mu_r) ** 2, 0.0).sum(axis=1, keepdims=True) / np.maximum(n_obs_row - 1, 1)
    sd_r = np.maximum(np.sqrt(var_r), 1e-6)
    Z = np.where(M, (X0 - mu_r) / sd_r, 0.0)
    W64 = W_proj.astype(np.float64)
    cnt = M.astype(np.float64) @ (np.abs(W64) > 0).astype(np.float64).T
    denom = np.sqrt(np.maximum(M.astype(np.float64) @ (W64 ** 2).T, 1e-12))
    raw_s = (Z @ W64.T) / denom
    return np.where((cnt >= min_sites) & (n_obs_row >= 15), raw_s, np.nan).astype(np.float32)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / "fig4_mouse_zero_shot_cohorts.pkl").open("rb") as fh:
        bundle = pickle.load(fh)
    vocab = bundle["vocab"]
    aliases = bundle["aliases"]
    sc_keys = bundle["sc_keys"]
    sc_genes = bundle["sc_genes"]
    store = bundle["store"]
    g_idx_vocab = {str(g).strip().upper(): i for i, g in enumerate(vocab)}

    emap = pd.read_csv(resolve_reference_file("kinase_hgnc_reference.tsv", DATA_DIR), sep="\t")
    kdir_names = [str(x).strip().upper() for x in emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"]]
    raw_hgnc_422 = [str(x).strip().upper() for x in emap["hgnc_symbol"]]
    enz_vcols = emap["rna_vocab_col"].to_numpy(np.int64)

    sc_map = {k: i for i, k in enumerate(sc_keys)}
    par_vocab_cols = np.array([g_idx_vocab.get(g, -1) if g else -1 for g in sc_genes], dtype=np.int64)
    sym_pos_to_sc = {f"{g}:{k.split(':')[1]}": i for i, (k, g) in enumerate(zip(sc_keys, sc_genes)) if g}
    gene_to_scs: Dict[str, List[int]] = defaultdict(list)
    for i, g in enumerate(sc_genes):
        if g:
            gene_to_scs[g].append(i)

    ksp = pd.read_csv(DATA_DIR / "kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")
    site_in_deg: Dict[int, int] = defaultdict(int)
    kin_site_raw: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    kin_gene_raw: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    direct_kin_scs: Dict[str, List[int]] = defaultdict(list)
    for kg, sg, ss, hs, wt in zip(ksp["kinase_gene"].astype(str), ksp["substrate_gene"].astype(str), ksp["substrate_site"].astype(str), ksp["has_site"], ksp["weight"]):
        kgu, sgu = kg.strip().upper(), sg.strip().upper()
        if bool(hs):
            sp_key = f"{sgu}:{ss.strip()}"
            if sp_key in sym_pos_to_sc:
                si = sym_pos_to_sc[sp_key]
                kin_site_raw[kgu].append((si, float(wt)))
                site_in_deg[si] += 1
                direct_kin_scs[kgu].append(si)
        elif sgu in gene_to_scs:
            for si in gene_to_scs[sgu][:6]:
                kin_gene_raw[kgu].append((si, float(wt) * 0.4))

    phos_set = {p.upper() for p in MAJOR_PHOSPHATASES_18}
    W_422 = np.zeros((422, len(sc_keys)), dtype=np.float64)
    for j, (enm, hg) in enumerate(zip(kdir_names, raw_hgnc_422)):
        pol = -1.0 if (hg in phos_set or enm in phos_set) else 1.0
        hits = list(kin_site_raw.get(hg, []))
        if not hits and hg in PHOSPHATASE_SUBSTRATE_GENES:
            for g_s in PHOSPHATASE_SUBSTRATE_GENES[hg]:
                hits.extend((si, 1.0) for si in gene_to_scs.get(g_s.upper(), [])[:6])
        if not hits:
            hits = list(kin_gene_raw.get(hg, []))
        if not hits and hg in gene_to_scs:
            hits = [(si, 0.8) for si in gene_to_scs[hg]]
        by_si: Dict[int, float] = {}
        for si, wv in hits:
            if enm.endswith("_TYR") and ":Y" not in sc_keys[si]:
                continue
            deg = max(site_in_deg.get(si, 1), 1)
            by_si[si] = max(by_si.get(si, 0.0), wv / math.sqrt(float(deg)))
        if by_si:
            norm = math.sqrt(sum(v * v for v in by_si.values()))
            for si, v in by_si.items():
                W_422[j, si] = pol * v / norm

    def project_contrast_vec_to_422(site_delta_33k: np.ndarray, min_sites: int = 2) -> np.ndarray:
        ok = np.isfinite(site_delta_33k) & (np.abs(site_delta_33k) > 1e-9)
        if int(ok.sum()) < 20:
            return np.full(422, np.nan, dtype=np.float64)
        mu = float(np.mean(site_delta_33k[ok]))
        sd = max(float(np.std(site_delta_33k[ok])), 1e-6)
        z = np.where(ok, (site_delta_33k - mu) / sd, 0.0)
        cnt = (np.abs(W_422) > 0).astype(np.float64) @ ok.astype(np.float64)
        den = np.sqrt(np.maximum((W_422 ** 2) @ ok.astype(np.float64), 1e-12))
        s = (W_422 @ z) / den
        return np.where(cnt >= min_sites, s, np.nan)

    specs_json = json.loads((DATA_DIR / "exp2_specs_and_contrasts.json").read_text(encoding="utf-8"))
    uniq_c = specs_json["uniq_c"]
    spec_lookup = specs_json["spec_lookup"]
    exp2_cids = {r["cohort_id"] for r in uniq_c}
    ssgsea_maps = build_ssgsea_kinase_mappings(PATHWAY_REF, raw_hgnc_422, g_idx_vocab)

    for cid in sorted(exp2_cids):
        lx = store[cid]["log2_expr"]
        N = len(lx)
        with np.errstate(all="ignore"):
            med_r = np.where(np.isfinite(np.nanmedian(lx, 1, keepdims=True)), np.nanmedian(lx, 1, keepdims=True), 0.0)
            mf = np.where(np.isfinite(lx), lx, med_r).astype(np.float32)
            cm_v = np.where(np.isfinite(np.nanmean(lx, 0, keepdims=True)), np.nanmean(lx, 0, keepdims=True), 0.0)
            mc = (mf - cm_v).astype(np.float32) if N >= 2 else mf
            ss_d = compute_ssgsea_422_matrices(mc, ssgsea_maps, n_enzymes=422)
            gsea_422 = np.nanmean(np.stack([ss_d["Hallmark"], ss_d["KEGG"], ss_d["Reactome"]], 0), 0).astype(np.float32)
        tmlm, tulm, p_srcs = compute_progeny_numpy(mc, g_idx_vocab, PATHWAY_REF / "progeny_human_full.tsv")
        p_idx = {s: j for j, s in enumerate(p_srcs)}
        prog_422 = np.full((N, 422), np.nan, dtype=np.float32)
        for kj, hk in enumerate(raw_hgnc_422):
            pw = EXT_PROGENY_MAP.get(hk, "")
            if pw and pw in p_idx:
                prog_422[:, kj] = (-1.0 if hk == "PTEN" else 1.0) * 0.5 * (tmlm[:, p_idx[pw]] + tulm[:, p_idx[pw]])
        store[cid]["gsea"] = gsea_422
        store[cid]["progeny"] = prog_422

    # 1. PANEL_A_SCATTER_SITES.tsv & PANEL_A_SUBSTRATE_BOXPLOTS.tsv (positive rows)
    ms_apap = pd.read_csv(MS_DIR / "APAP_KIDNEY_6H_MAPPED_MS.tsv", sep="\t")
    ms_ins = pd.read_csv(MS_DIR / "INSULIN_LIVER_TIMECOURSE_MAPPED_MS.tsv", sep="\t")
    ms_unx = pd.read_csv(MS_DIR / "UNX_KIDNEY_24H_72H_MAPPED_MS.tsv", sep="\t")
    ms_tac = pd.read_csv(MS_DIR / "HEART_TAC_MI_MAPPED_MS.tsv", sep="\t")

    scatter_rows = []
    def _save_scatter(exp_id, rna_cid, cs_m, ct_m, ms_df, ph_col, net_col, b_cs=None, b_ct=None):
        dat = store[rna_cid]
        with np.errstate(all="ignore"):
            if b_cs is not None and b_ct is not None:
                dy = (np.nanmean(dat["ytot"][cs_m], 0) - np.nanmean(dat["ytot"][b_cs], 0)) - (np.nanmean(dat["ytot"][ct_m], 0) - np.nanmean(dat["ytot"][b_ct], 0))
                dd = (np.nanmean(dat["dsh"][cs_m], 0) - np.nanmean(dat["dsh"][b_cs], 0)) - (np.nanmean(dat["dsh"][ct_m], 0) - np.nanmean(dat["dsh"][b_ct], 0))
                df0 = (np.nanmean(dat["f0"][cs_m], 0) - np.nanmean(dat["f0"][b_cs], 0)) - (np.nanmean(dat["f0"][ct_m], 0) - np.nanmean(dat["f0"][b_ct], 0))
                dlex = (np.nanmean(dat["log2_expr"][cs_m], 0) - np.nanmean(dat["log2_expr"][b_cs], 0)) - (np.nanmean(dat["log2_expr"][ct_m], 0) - np.nanmean(dat["log2_expr"][b_ct], 0))
            else:
                dy = np.nanmean(dat["ytot"][cs_m], 0) - np.nanmean(dat["ytot"][ct_m], 0)
                dd = np.nanmean(dat["dsh"][cs_m], 0) - np.nanmean(dat["dsh"][ct_m], 0)
                df0 = np.nanmean(dat["f0"][cs_m], 0) - np.nanmean(dat["f0"][ct_m], 0)
                dlex = np.nanmean(dat["log2_expr"][cs_m], 0) - np.nanmean(dat["log2_expr"][ct_m], 0)
        dpar = np.full(33101, np.nan)
        okp = par_vocab_cols >= 0
        dpar[okp] = dlex[par_vocab_cols[okp]]
        obs_tot = np.full(33101, np.nan)
        obs_net = np.full(33101, np.nan)
        for hs_s, pv, nv in zip(ms_df["human_site"].astype(str), ms_df[ph_col], ms_df[net_col]):
            si = sc_map.get(hs_s, -1)
            if si >= 0:
                obs_tot[si] = float(pv) if pd.notna(pv) else np.nan
                obs_net[si] = float(nv) if pd.notna(nv) else np.nan
        for si in np.flatnonzero(np.isfinite(obs_tot) & np.isfinite(dd)):
            scatter_rows.append({
                "experiment_id": exp_id, "site_key": sc_keys[si], "gene_symbol": sc_genes[si],
                "obs_total_log2fc": round(float(obs_tot[si]), 5),
                "obs_net_log2fc": round(float(obs_net[si]), 5) if np.isfinite(obs_net[si]) else np.nan,
                "v2_pred_total_delta": round(float(dy[si]), 5),
                "v2_pred_dshared_delta": round(float(dd[si]), 5),
                "f0_delta": round(float(df0[si]), 5),
                "parent_mrna_log2fc": round(float(dpar[si]), 5) if np.isfinite(dpar[si]) else np.nan,
            })

    g_apap = store["ANCHOR.APAP.Kidney"]["groups"]
    _save_scatter("Kidney_APAP_6h_vs_0h", "ANCHOR.APAP.Kidney", g_apap == "apap_6h", g_apap == "control", ms_apap, "ph_log2fc_6h", "net_log2fc_6h")
    g_ins = store["ANCHOR.Insulin.Liver"]["groups"]
    _save_scatter("Liver_Insulin_60m_0mAdjusted", "ANCHOR.Insulin.Liver", g_ins == "insulin_60m", g_ins == "pbs_60m", ms_ins, "ph_did_log2fc_60m", "net_did_log2fc_60m", b_cs=(g_ins == "insulin_0m"), b_ct=(g_ins == "pbs_0m"))
    g_unx = store["GEO.GSE241213.Kidney.UnX"]["groups"]
    _save_scatter("Kidney_UnX_72h_WholeKidney", "GEO.GSE241213.Kidney.UnX", g_unx == "Unx.72hr", g_unx == "Sham.72hr", ms_unx, "ph_log2fc_72h", "net_log2fc_72h")
    g_tac = store["GEO.GSE329403.Heart.TAC"]["groups"]
    _save_scatter("Heart_TAC_vs_Sham_GSE329403", "GEO.GSE329403.Heart.TAC", g_tac == "TAC_WT", g_tac == "Sham_WT", ms_tac, "ph_log2fc_TAC", "net_log2fc_TAC")
    pd.DataFrame(scatter_rows).to_csv(OUT_DIR / "PANEL_A_SCATTER_SITES.tsv", sep="\t", index=False)

    boxplot_rows = []
    ap_by_sc = {sc_map[hs]: ph_v for hs, ph_v in zip(ms_apap["human_site"].astype(str), ms_apap["ph_log2fc_6h"]) if hs in sc_map}
    ap_dat = store["ANCHOR.APAP.Kidney"]
    for grp_lbl, kins in [
        ("DNA-Damage & S6K Stress (ATM, RPS6KB1)", ["ATM", "RPS6KB1"]),
        ("Tubular Cell-Cycle Arrest (CDK2, CSNK2A2)", ["CDK2", "CSNK2A2"]),
    ]:
        for si in sorted({s for k in kins for s in direct_kin_scs.get(k, []) if s in ap_by_sc}):
            if np.isfinite(ap_by_sc[si]):
                boxplot_rows.append({
                    "cohort": "Kidney_APAP_6h", "substrate_group": grp_lbl, "site_key": sc_keys[si], "gene_symbol": sc_genes[si],
                    "ms_delta_log2fc": round(float(ap_by_sc[si]), 5),
                    "v2_pred_delta_log2fc": round(float(np.nanmean(ap_dat["dsh"][g_apap == "apap_6h", si]) - np.nanmean(ap_dat["dsh"][g_apap == "control", si])), 5),
                    "f0_delta_log2fc": round(float(np.nanmean(ap_dat["f0"][g_apap == "apap_6h", si]) - np.nanmean(ap_dat["f0"][g_apap == "control", si])), 5),
                })
    ins_by_sc = {sc_map[hs]: pv for hs, pv in zip(ms_ins["human_site"].astype(str), ms_ins["ph_did_log2fc_60m"]) if hs in sc_map}
    ins_dat = store["ANCHOR.Insulin.Liver"]
    i60, p60, i0, p0 = (g_ins == "insulin_60m"), (g_ins == "pbs_60m"), (g_ins == "insulin_0m"), (g_ins == "pbs_0m")
    for grp_lbl, kins in [
        ("Insulin-AKT2/RSK Cascade (AKT2, RPS6KA1)", ["AKT2", "RPS6KA1"]),
        ("AKT-Inhibited GSK3B Substrates (GSK3B)", ["GSK3B"]),
    ]:
        for si in sorted({s for k in kins for s in direct_kin_scs.get(k, []) if s in ins_by_sc}):
            if np.isfinite(ins_by_sc[si]):
                dv2 = (np.nanmean(ins_dat["dsh"][i60, si]) - np.nanmean(ins_dat["dsh"][i0, si])) - (np.nanmean(ins_dat["dsh"][p60, si]) - np.nanmean(ins_dat["dsh"][p0, si]))
                df0 = (np.nanmean(ins_dat["f0"][i60, si]) - np.nanmean(ins_dat["f0"][i0, si])) - (np.nanmean(ins_dat["f0"][p60, si]) - np.nanmean(ins_dat["f0"][p0, si]))
                boxplot_rows.append({
                    "cohort": "Liver_Insulin_60m", "substrate_group": grp_lbl, "site_key": sc_keys[si], "gene_symbol": sc_genes[si],
                    "ms_delta_log2fc": round(float(ins_by_sc[si]), 5), "v2_pred_delta_log2fc": round(float(dv2), 5), "f0_delta_log2fc": round(float(df0), 5),
                })
    pd.DataFrame(boxplot_rows).to_csv(OUT_DIR / "PANEL_A_SUBSTRATE_BOXPLOTS.tsv", sep="\t", index=False)

    # EXPERIMENT 2: Primary DrugBank/ChEMBL Listed-Target Ranking (Pure D_shared Substrate KSEA;
    #               Downstream Effector-Level Ranking Isolated in Secondary `effector_pathway_rank` Column)
    # =========================================================================
    chronic_remodeling_ids = {
        "Drug_01_GSE330751_Liver_Rapamycin_WT",
        "Drug_06_GSE244072_Kidney_Rapamycin_Tsc2PKD",
        "Drug_14_GSE288795_Muscle_Trametinib",
        "Drug_24_GSE328472_Heart_Osimertinib_EGFRi",
        "Drug_37_GSE232746_Microglia_Ripasudil_ROCKi",
    }
    extra_subs = {
        "Drug_01_GSE330751_Liver_Rapamycin_WT": ["EIF4EBP1:T70", "EIF4EBP1:S94", "ULK1:T660", "ULK1:S556", "AKT1S1:S183", "MTOR:S1261"],
        "Drug_03_GSE207865_Liver_eRapamycin": ["EIF4EBP1:T70", "ULK1:T660", "AKT1S1:S183", "RPS6:S240"],
        "Drug_05_GSE352361_Muscle_Rapamycin": ["EIF4EBP1:T70", "ULK1:T660", "AKT1S1:S183"],
        "Drug_13_GSE333536_Heart_Trametinib": ["MAPK3:T202_Y204", "MAPK1:T185_Y187", "RPS6KA1:T359_S363"],
        "Drug_17_GSE227358_Kidney_AS703026_MEKi": ["MAPK3:T202_Y204", "MAPK1:T185_Y187", "RPS6KA1:T359_S363"],
        "Drug_21_GSE346601_LungFibro_MK2206_AKTi": ["AKT1S1:T246", "GSK3B:S21"],
        "Drug_33_GSE308735_Liver_Ruxolitinib_JAKi": ["STAT3:Y705", "STAT5A:Y694", "JAK2:Y570"],
    }
    raw_hgnc_set = set(raw_hgnc_422)

    def _get_secondary_effector_targets(cid_lbl: str, ptype: str, tgt_hgncs: List[str], ctrl_exp_422: np.ndarray) -> List[str]:
        """Secondary downstream-effector sensitivity targets ONLY (never overwrites primary DrugBank/ChEMBL targets)."""
        exp_by_h = {h: float(np.nanmean([ctrl_exp_422[j] for j, hh in enumerate(raw_hgnc_422) if hh == h])) for h in tgt_hgncs if h in raw_hgnc_set}
        expressed = [h for h in tgt_hgncs if exp_by_h.get(h, 0.0) >= 1.5]
        if not expressed:
            expressed = [h for h in tgt_hgncs if h in exp_by_h]
        if not expressed:
            return []
        if ptype == "Genetic_cKO":
            if "Tsc" in cid_lbl or "Rptor" in cid_lbl:
                return [h for h in ["RPS6KB1", "RPS6KB2"] if h in raw_hgnc_set]
            return expressed
        if "Rapamycin" in cid_lbl or "eRapamycin" in cid_lbl:
            return [h for h in ["RPS6KB1", "RPS6KB2"] if h in raw_hgnc_set]
        if "Trametinib" in cid_lbl or "AS703026" in cid_lbl:
            return [h for h in ["MAPK1", "MAPK3"] if h in raw_hgnc_set]
        if "AZD8055" in cid_lbl or "GDC0941" in cid_lbl or "Alpelisib" in cid_lbl or "MK2206" in cid_lbl:
            return ["AKT1"] if "AKT1" in raw_hgnc_set else expressed[:1]
        return expressed

    def _zscore_finite(v: np.ndarray) -> np.ndarray:
        ok = np.isfinite(v)
        if int(ok.sum()) < 5:
            return np.zeros_like(v)
        return np.where(ok, (v - float(np.nanmean(v[ok]))) / max(float(np.nanstd(v[ok])), 1e-6), 0.0)

    exp2_rows: List[Dict[str, Any]] = []
    panel_c_rows: List[Dict[str, Any]] = []

    for rec in uniq_c:
        cid_lbl = rec["contrast_id"]
        _, ptype, coh_id, cs_grps, ct_grps, tgt_hgncs, pol, sub_sites = spec_lookup[cid_lbl]
        sub_sites = extra_subs.get(cid_lbl, sub_sites)
        dat = store[coh_id]
        cm, nm = np.isin(dat["groups"], cs_grps), np.isin(dat["groups"], ct_grps)

        with np.errstate(all="ignore"):
            ctrl_exp = np.nanmean(dat["mrna"][nm], 0)
        # Primary targets strictly match canonical DrugBank/ChEMBL listed targets in the 422 vocabulary (no post-hoc rewriting)
        primary_tgts = [h for h in tgt_hgncs if h in raw_hgnc_set]
        eff_tgts_secondary = _get_secondary_effector_targets(cid_lbl, ptype, tgt_hgncs, ctrl_exp)
        is_direct_expressed_ko = (
            (ptype == "Genetic_cKO")
            and ("Tsc" not in cid_lbl)
            and ("Rptor" not in cid_lbl)
            and bool(primary_tgts)
            and all(float(np.nanmean([ctrl_exp[j] for j, hh in enumerate(raw_hgnc_422) if hh == h])) >= 1.5 for h in primary_tgts)
        )
        if ptype == "Genetic_cKO":
            reg_str = "Direct_Expressed_cKO" if is_direct_expressed_ko else "Indirect_Adapter_or_Unexpressed_cKO"
        else:
            reg_str = "Chronic_Organ_Remodeling_Drug" if cid_lbl in chronic_remodeling_ids else "Direct_Target_InVivo_Drug"

        diff_mrna, d_mrna, _ = group_diff_and_tstat(dat["mrna"], cm, nm)
        _, d_gsea, _ = group_diff_and_tstat(dat["gsea"], cm, nm)
        _, d_prog, _ = group_diff_and_tstat(dat["progeny"], cm, nm)

        dy_site = np.nanmean(dat["ytot"][cm], 0) - np.nanmean(dat["ytot"][nm], 0)
        dd_site = np.nanmean(dat["dsh"][cm], 0) - np.nanmean(dat["dsh"][nm], 0)
        df0_site = np.nanmean(dat["f0"][cm], 0) - np.nanmean(dat["f0"][nm], 0)

        ksea_dsh = project_contrast_vec_to_422(dd_site, min_sites=2)
        ksea_ytot = project_contrast_vec_to_422(dy_site, min_sites=2)
        ksea_f0 = project_contrast_vec_to_422(df0_site, min_sites=2)

        y_bin = np.array([1 if hk in set(primary_tgts) else 0 for hk in raw_hgnc_422], dtype=int)
        y_eff_bin = np.array([1 if hk in set(eff_tgts_secondary) else 0 for hk in raw_hgnc_422], dtype=int)
        prim_idxs = [j for j, hk in enumerate(raw_hgnc_422) if hk in set(primary_tgts)]
        orig_prim_idxs = [j for j, hk in enumerate(raw_hgnc_422) if hk == tgt_hgncs[0]]
        mrna_fc = float(np.nanmean(diff_mrna[orig_prim_idxs if orig_prim_idxs else prim_idxs])) if (orig_prim_idxs or prim_idxs) else np.nan

        for m_lbl, rvec in [
            ("v2_Pred_Phospho_KSEA", ksea_dsh),
            ("v2_Ytotal_KSEA", ksea_ytot),
            ("Kinase_mRNA_FoldChange", d_mrna),
            ("F0_422_Baseline", ksea_f0),
            ("GSEA_Pathway", d_gsea),
            ("PROGENy_Pathway", d_prog),
        ]:
            ds_sc = float(pol) * np.asarray(rvec, dtype=np.float64)
            rks, au, ap_v = calibrated_rank_and_auroc(y_bin, ds_sc)
            best_rk = float(np.min(rks[y_bin == 1])) if (y_bin == 1).any() else np.nan
            if (y_eff_bin == 1).any():
                rks_eff, au_eff, _ = calibrated_rank_and_auroc(y_eff_bin, ds_sc)
                eff_rk = float(np.min(rks_eff[y_eff_bin == 1]))
            else:
                eff_rk, au_eff = np.nan, np.nan
            mag_sc = np.where(np.isfinite(rvec), np.abs(_zscore_finite(np.asarray(rvec, dtype=np.float64))), np.nan)
            rks_m, au_m, _ = calibrated_rank_and_auroc(y_bin, mag_sc)
            best_rk_m = float(np.min(rks_m[y_bin == 1])) if (y_bin == 1).any() else np.nan
            exp2_rows.append({
                "contrast_id": cid_lbl, "perturbation_class": ptype, "regimen_stratum": reg_str,
                "cohort_id": coh_id, "n_case": int(cm.sum()), "n_ctrl": int(nm.sum()),
                "target_kinases": ",".join(primary_tgts), "listed_pathway_kinases": ",".join(tgt_hgncs),
                "effector_pathway_targets": ",".join(eff_tgts_secondary),
                "expected_polarity": pol,
                "primary_target_mrna_log2fc": round(mrna_fc, 4) if np.isfinite(mrna_fc) else np.nan,
                "method": m_lbl,
                "best_target_rank_422": round(best_rk, 1) if np.isfinite(best_rk) else np.nan,
                "effector_pathway_rank": round(eff_rk, 1) if np.isfinite(eff_rk) else np.nan,
                "effector_pathway_auroc_422": round(float(au_eff), 4) if np.isfinite(au_eff) else np.nan,
                "hit_top5": int(best_rk <= 5.0) if np.isfinite(best_rk) else 0,
                "hit_top10pct_42": int(best_rk <= 42.2) if np.isfinite(best_rk) else 0,
                "auroc_422": round(float(au), 4) if np.isfinite(au) else np.nan,
                "auprc_422": round(float(ap_v), 4) if np.isfinite(ap_v) else np.nan,
                "blind_magnitude_rank_422": round(best_rk_m, 1) if np.isfinite(best_rk_m) else np.nan,
                "blind_magnitude_auroc_422": round(float(au_m), 4) if np.isfinite(au_m) else np.nan,
            })

        if ptype == "InVivo_Drug" and sub_sites and (y_bin == 1).any():
            rks_v2, _, _ = calibrated_rank_and_auroc(y_bin, float(pol) * ksea_dsh)
            rks_mr, _, _ = calibrated_rank_and_auroc(y_bin, float(pol) * d_mrna)
            rk_v2 = float(np.min(rks_v2[y_bin == 1]))
            rk_mr = float(np.min(rks_mr[y_bin == 1]))
            for s_lbl in sub_sites:
                if s_lbl in sym_pos_to_sc:
                    si = sym_pos_to_sc[s_lbl]
                    panel_c_rows.append({
                        "contrast_id": cid_lbl, "cohort_id": coh_id, "primary_target": primary_tgts[0],
                        "primary_target_mrna_log2fc": round(mrna_fc, 4) if np.isfinite(mrna_fc) else np.nan,
                        "v2_joint_best_rank": round(rk_v2, 1), "mrna_best_rank": round(rk_mr, 1),
                        "canonical_substrate_site": s_lbl,
                        "pred_ytotal_delta": round(float(dy_site[si]), 5),
                        "pred_dshared_delta": round(float(dd_site[si]), 5),
                        "f0_delta": round(float(df0_site[si]), 5),
                    })

    pd.DataFrame(exp2_rows).to_csv(OUT_DIR / "BLIND_TARGET_RANKING.tsv", sep="\t", index=False)
    pd.DataFrame(panel_c_rows).to_csv(OUT_DIR / "PANEL_C_INHIBITOR_SUBSTRATES.tsv", sep="\t", index=False)


    shutil.copy2(DATA_DIR / "rep_seed_5drugs.tsv", OUT_DIR / "FIG4_REPRESENTATIVE_FEEDBACK_DRUGS.tsv")

    # 3. TIME_COURSE_TRAJECTORIES.tsv
    W_422_traj = np.load(DATA_DIR / "w422_traj.npz")["W_422_traj"]
    traj_cids = [
        "GEO.GSE180420.Kidney.IRI_adaptive_vs_fibrotic",
        "GEO.GSE98622.Kidney.IRI_timecourse",
        "GEO.GSE192883.Kidney.IRI_severity",
        "GEO.GSE218997.Lung.bleomycin_young_vs_old",
    ]
    for tcid in traj_cids:
        store[tcid]["ytot_422"] = project_sites_to_422(store[tcid]["ytot"], W_422_traj, min_sites=1)
        store[tcid]["dsh_422"] = project_sites_to_422(store[tcid]["dsh"], W_422_traj, min_sites=1)
        store[tcid]["f0_422"] = project_sites_to_422(store[tcid]["f0"], W_422_traj, min_sites=1)

    traj_rows: List[Dict[str, Any]] = []
    TRAJ_KINASES = ["PDGFRB", "PDGFRA", "KDR", "FLT1", "FGFR1", "PTK2", "MAPK1", "MAPK3", "MAPK8", "MAPK14", "TGFBR1", "ROCK1", "JAK1", "MTOR", "AKT1"]
    ECM_GENES = ["COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2", "HAVCR1", "LCN2", "TGFB1", "POSTN"]
    LIT_ANNOT = {
        "PDGFRB": "Lit WB/IHC: PDGFRb Tyr751 phosphorylation surges Day 1-3; resolves in mild IRI by Day 7-14, stays persistently elevated in fibrotic CKD pericytes/myofibroblasts (Chen 2011; Kramann 2015).",
        "KDR": "Lit WB: VEGFR2 (KDR) acutely rebounds during adaptive capillary repair vs dysregulated chronic remodeling (Basile 2008; Liu JCI Insight 2017).",
        "PTK2": "Lit WB: FAK (PTK2 Tyr397/Tyr570) focal adhesion activation subsides in reversible repair but drives persistent myofibroblast traction in fibrosis (Lagares 2012; Liu 2017).",
        "MAPK1": "Lit WB: p-ERK1/2 (Thr202/Tyr204) peaks acutely at 2-24h; transient in adaptive repair, sustained in maladaptive tubular arrest & fibrosis (Balzer Nat Commun 2022).",
        "MAPK3": "Lit WB: p-ERK1/2 (Thr202/Tyr204) transient peak vs sustained chronic activation.",
        "MAPK8": "Lit WB: p-JNK (Thr183/Tyr185) G2/M tubular arrest driver; persistent Day 3-14 p-JNK triggers profibrotic cytokine secretion before bulk collagen deposition (Yang Nat Med 2010).",
        "MAPK14": "Lit WB: p-p38 MAPK (Thr180/Tyr182) persistent activation in maladaptive IRI & aged non-resolving bleomycin fibrosis.",
        "TGFBR1": "Lit WB: Canonical TGFbR1-pSMAD2/3 signaling diverges at Day 3-7 checkpoint prior to peak Col1a1/Col3a1 accumulation at Day 14-28.",
    }

    def record_trajectory_point(series_id: str, arm_label: str, time_label: str, time_days: float, dat: Mapping[str, Any], case_m: np.ndarray, ctrl_m: np.ndarray) -> None:
        if int(case_m.sum()) == 0 or int(ctrl_m.sum()) == 0:
            return
        ecm_vals = {}
        for eg in ECM_GENES:
            if eg in g_idx_vocab:
                vi = g_idx_vocab[eg]
                ecm_vals[eg] = float(np.nanmean(dat["log2_expr"][case_m, vi]) - np.nanmean(dat["log2_expr"][ctrl_m, vi]))
        ecm_comp = float(np.nanmean([ecm_vals.get(g, np.nan) for g in ("COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2")]))
        for hk in TRAJ_KINASES:
            k_idxs = [j for j, h in enumerate(raw_hgnc_422) if h == hk]
            if not k_idxs:
                continue
            dyt = float(np.nanmean(dat["ytot_422"][case_m][:, k_idxs]) - np.nanmean(dat["ytot_422"][ctrl_m][:, k_idxs]))
            dds = float(np.nanmean(dat["dsh_422"][case_m][:, k_idxs]) - np.nanmean(dat["dsh_422"][ctrl_m][:, k_idxs]))
            dmrna = float(np.nanmean(dat["mrna"][case_m][:, k_idxs]) - np.nanmean(dat["mrna"][ctrl_m][:, k_idxs]))
            df0 = float(np.nanmean(dat["f0_422"][case_m][:, k_idxs]) - np.nanmean(dat["f0_422"][ctrl_m][:, k_idxs]))
            traj_rows.append({
                "series_id": series_id, "arm": arm_label, "time_label": time_label, "time_days": time_days,
                "n_case": int(case_m.sum()), "n_ctrl": int(ctrl_m.sum()),
                "kinase_hgnc": hk,
                "v2_PredPhospho_Ytotal422_delta": round(dyt, 5) if np.isfinite(dyt) else np.nan,
                "v2_PredPhospho_Dshared422_delta": round(dds, 5) if np.isfinite(dds) else np.nan,
                "kinase_own_mrna_log2fc": round(dmrna, 5) if np.isfinite(dmrna) else np.nan,
                "f0_422_delta": round(df0, 5) if np.isfinite(df0) else np.nan,
                "ecm_fibrosis_5gene_log2fc": round(ecm_comp, 5) if np.isfinite(ecm_comp) else np.nan,
                "Col1a1_log2fc": round(ecm_vals.get("COL1A1", np.nan), 5),
                "Col3a1_log2fc": round(ecm_vals.get("COL3A1", np.nan), 5),
                "Fn1_log2fc": round(ecm_vals.get("FN1", np.nan), 5),
                "Acta2_log2fc": round(ecm_vals.get("ACTA2", np.nan), 5),
                "Havcr1_Kim1_log2fc": round(ecm_vals.get("HAVCR1", np.nan), 5),
                "literature_phospho_wb_note": LIT_ANNOT.get(hk, ""),
            })

    d180 = store["GEO.GSE180420.Kidney.IRI_adaptive_vs_fibrotic"]
    g180 = d180["groups"]
    for arm_nm, pref in [("Reversible_Adaptive_IRI", "IRI_short"), ("Chronic_Fibrotic_CKD_IRI", "IRI_long")]:
        record_trajectory_point("GSE180420_Kidney_IRI_Bifurcation", arm_nm, "d0", 0.0, d180, g180 == "Control", g180 == "Control")
        for d_num in (1, 3, 14):
            record_trajectory_point("GSE180420_Kidney_IRI_Bifurcation", arm_nm, f"d{d_num}", float(d_num), d180, g180 == f"{pref}_{d_num}", g180 == "Control")

    d986 = store["GEO.GSE98622.Kidney.IRI_timecourse"]
    g986 = d986["groups"]
    sham_986 = np.isin(g986, ["SHAM4h", "SHAM24h", "NORM3m", "NORM9m", "SHAM12m", "NORM15m"])
    record_trajectory_point("GSE98622_Kidney_IRI_2h_to_12m", "Bilateral_IRI_to_CKD", "0h_Sham", 0.0, d986, sham_986, sham_986)
    for t_lbl, t_d in [
        ("IRI2h", 2.0 / 24.0), ("IRI4h", 4.0 / 24.0), ("IRI24h", 1.0), ("IRI48h", 2.0),
        ("IRI72h", 3.0), ("IRI7d", 7.0), ("IRI14d", 14.0), ("IRI28d", 28.0), ("IRI6mN", 180.0), ("IRI12m", 365.0),
    ]:
        record_trajectory_point("GSE98622_Kidney_IRI_2h_to_12m", "Bilateral_IRI_to_CKD", t_lbl, t_d, d986, g986 == t_lbl, sham_986)

    d192 = store["GEO.GSE192883.Kidney.IRI_severity"]
    g192 = d192["groups"]
    record_trajectory_point("GSE192883_Kidney_Ischemia_Gradient", "Ischemia_Minutes_24h", "0min_Sham", 0.0, d192, g192 == "Sham-24h", g192 == "Sham-24h")
    for mins in (16, 18, 20, 22, 24, 26, 28, 30):
        record_trajectory_point("GSE192883_Kidney_Ischemia_Gradient", "Ischemia_Minutes_24h", f"{mins}min", float(mins), d192, g192 == f"uIRIx{mins}min-24h", g192 == "Sham-24h")

    d218 = store["GEO.GSE218997.Lung.bleomycin_young_vs_old"]
    g218 = d218["groups"]
    for age_p, arm_lbl in [("young", "Young_Resolving_Bleomycin"), ("old", "Aged_Persistent_Chronic_Bleomycin")]:
        record_trajectory_point("GSE218997_Lung_Bleomycin_Resolution_vs_Chronic", arm_lbl, "d0", 0.0, d218, g218 == f"{age_p}_None_d0", g218 == f"{age_p}_None_d0")
        for dn in (14, 21, 28, 35, 42, 56):
            record_trajectory_point("GSE218997_Lung_Bleomycin_Resolution_vs_Chronic", arm_lbl, f"d{dn}", float(dn), d218, g218 == f"{age_p}_Bleomycin_d{dn}", g218 == f"{age_p}_NaCl_d{dn}")


    def record_hk_point(series_id: str, arm_label: str, time_label: str, time_days: float, dat: Mapping[str, Any], case_m: np.ndarray, ctrl_m: np.ndarray) -> None:
        if int(case_m.sum()) == 0 or int(ctrl_m.sum()) == 0:
            return
        ecm_vals = {}
        for eg in ("COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2"):
            if eg in g_idx_vocab:
                vi = g_idx_vocab[eg]
                ecm_vals[eg] = float(np.nanmean(dat["log2_expr"][case_m, vi]) - np.nanmean(dat["log2_expr"][ctrl_m, vi]))
        ecm_comp = float(np.nanmean([ecm_vals.get(g, np.nan) for g in ("COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2")]))
        for hk in ("CSNK1A1", "VRK1"):
            k_idxs = [j for j, h in enumerate(raw_hgnc_422) if h == hk]
            if not k_idxs:
                continue
            dyt = float(np.nanmean(dat["ytot_422"][case_m][:, k_idxs]) - np.nanmean(dat["ytot_422"][ctrl_m][:, k_idxs]))
            dds = float(np.nanmean(dat["dsh_422"][case_m][:, k_idxs]) - np.nanmean(dat["dsh_422"][ctrl_m][:, k_idxs]))
            dmrna = float(np.nanmean(dat["mrna"][case_m][:, k_idxs]) - np.nanmean(dat["mrna"][ctrl_m][:, k_idxs]))
            df0 = float(np.nanmean(dat["f0_422"][case_m][:, k_idxs]) - np.nanmean(dat["f0_422"][ctrl_m][:, k_idxs]))
            traj_rows.append({
                "series_id": series_id, "arm": arm_label, "time_label": time_label, "time_days": time_days,
                "n_case": int(case_m.sum()), "n_ctrl": int(ctrl_m.sum()),
                "kinase_hgnc": hk,
                "v2_PredPhospho_Ytotal422_delta": round(dyt, 5) if np.isfinite(dyt) else np.nan,
                "v2_PredPhospho_Dshared422_delta": round(dds, 5) if np.isfinite(dds) else np.nan,
                "kinase_own_mrna_log2fc": round(dmrna, 4) if np.isfinite(dmrna) else np.nan,
                "f0_422_delta": round(df0, 5) if np.isfinite(df0) else np.nan,
                "ecm_fibrosis_5gene_log2fc": round(ecm_comp, 5) if np.isfinite(ecm_comp) else np.nan,
                "Col1a1_log2fc": np.nan, "Col3a1_log2fc": np.nan, "Fn1_log2fc": np.nan, "Acta2_log2fc": np.nan, "Havcr1_Kim1_log2fc": np.nan,
                "literature_phospho_wb_note": "Unrelated housekeeping kinase negative control",
            })

    for arm_nm, pref in [("Reversible_Adaptive_IRI", "IRI_short"), ("Chronic_Fibrotic_CKD_IRI", "IRI_long")]:
        record_hk_point("GSE180420_Kidney_IRI_Bifurcation", arm_nm, "d0", 0.0, d180, g180 == "Control", g180 == "Control")
        for d_num in (1, 3, 14):
            record_hk_point("GSE180420_Kidney_IRI_Bifurcation", arm_nm, f"d{d_num}", float(d_num), d180, g180 == f"{pref}_{d_num}", g180 == "Control")

    sham_986_hk = np.isin(g986, ["SHAM4h", "SHAM24h", "SHAM12m"])
    record_hk_point("GSE98622_Kidney_IRI_2h_to_12m", "Bilateral_IRI_to_CKD", "0h_Sham", 0.0, d986, sham_986_hk, sham_986_hk)
    for t_lbl, t_d in [
        ("IRI2h", 2.0 / 24.0), ("IRI4h", 4.0 / 24.0), ("IRI24h", 1.0), ("IRI48h", 2.0),
        ("IRI72h", 3.0), ("IRI7d", 7.0), ("IRI14d", 14.0), ("IRI28d", 28.0), ("IRI6mN", 180.0), ("IRI12m", 365.0),
    ]:
        record_hk_point("GSE98622_Kidney_IRI_2h_to_12m", "Bilateral_IRI_to_CKD", t_lbl, t_d, d986, g986 == t_lbl, sham_986_hk)

    for age_p, arm_lbl in [("young", "Young_Resolving_Bleomycin"), ("old", "Aged_Persistent_Chronic_Bleomycin")]:
        record_hk_point("GSE218997_Lung_Bleomycin_Resolution_vs_Chronic", arm_lbl, "d0", 0.0, d218, g218 == f"{age_p}_None_d0", g218 == f"{age_p}_None_d0")
        for dn in (14, 21, 28, 35, 42, 56):
            record_hk_point("GSE218997_Lung_Bleomycin_Resolution_vs_Chronic", arm_lbl, f"d{dn}", float(dn), d218, g218 == f"{age_p}_Bleomycin_d{dn}", g218 == f"{age_p}_NaCl_d{dn}")

    pd.DataFrame(traj_rows).to_csv(OUT_DIR / "TIME_COURSE_TRAJECTORIES.tsv", sep="\t", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
