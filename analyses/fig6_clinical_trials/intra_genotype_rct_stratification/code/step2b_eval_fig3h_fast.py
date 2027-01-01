#!/usr/bin/env python3
"""Runs an accelerated evaluation of intra-HRD-positive ovarian and breast cancer
stratification for platinum and PARP inhibitor sensitivity and progression-free survival
using Gram-matrix singular value decomposition and penalized Cox regression. Includes paired
laser-capture microdissection RPPA measurements of ATM, ATR, CHEK1, and CHEK2
phosphorylation as positive controls to confirm DNA-damage signaling concordance.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_archive_file, resolve_reference_file, resolve_server_intermediate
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

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"

import json
import math
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = ROOT / "experiments/bulk/task_block3_intra_genotype_rct_20261130"
CACHE_DIR = OUT_DIR / "cache"
TBL_DIR = OUT_DIR / "tables_fast_check"

sys.path.insert(0, str(CODE_ROOT / "analyses/_shared"))
sys.path.insert(0, str(CODE_ROOT / "src"))
import fig3_pathway_baselines as FPB
from fast_stratified_cox import fit_stratified_cox_fast
from shared_program.scripts import eval_v2_4d_gate as G4


def _resolve_frozen_preprocessing_cache(root: Path) -> Path:
    env_p = os.environ.get("SCP2000_PREPROCESSING_CACHE_JSON", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    interm_raw = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    cands: List[Path] = []
    if interm_raw:
        ip = Path(interm_raw).expanduser()
        if not ip.is_absolute():
            ip = root / ip
        cands.extend([
            ip / "frozen_preprocessing_cache.json",
            ip / "atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        ])
    cands.extend([
        root / "weights/frozen_preprocessing_cache.json",
        root / "01_data/frozen_preprocessing_cache.json",
        root / "01_data/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
        root / "workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json",
    ])
    for c in cands:
        if c.is_file():
            return c
    return cands[0]

DDR_KINASES = ["ATM", "ATR", "CHEK1", "CHEK2", "CDK2"]
NEG_RTK_KINASES = ["KDR", "FLT1", "TEK"]



from scipy.optimize import minimize as _sp_minimize

def fit_l2_cox_lbfgs(t: np.ndarray, e: np.ndarray, X: np.ndarray, l2_reg: float = 5.0) -> np.ndarray:
    """Exact Breslow L2-penalized Cox PH via L-BFGS-B in O(n*p) without [n,p,p] Hessian tensor."""
    t64 = np.asarray(t, dtype=np.float64)
    e32 = np.asarray(e, dtype=np.int32)
    X64 = np.asarray(X, dtype=np.float64)
    p = X64.shape[1]
    if e32.sum() < 2 or len(t64) < 4 or p == 0:
        return np.zeros(p, dtype=np.float64)
    order = np.argsort(t64, kind="mergesort")
    ts, es, Xs = t64[order], e32[order], X64[order]
    uniq_t, first_idx, counts = np.unique(ts, return_index=True, return_counts=True)
    grp_id = np.repeat(np.arange(len(uniq_t)), counts)
    d_k = np.bincount(grp_id, weights=es.astype(np.float64), minlength=len(uniq_t))
    ev_grps = np.flatnonzero(d_k > 0)
    d_ev = d_k[ev_grps]
    r_idx = first_idx[ev_grps]
    x_ev_sum = Xs[es == 1].sum(axis=0)

    def obj(beta: np.ndarray):
        eta = np.clip(Xs @ beta, -40.0, 40.0)
        w = np.exp(eta)
        rcum_w = np.cumsum(w[::-1])[::-1]
        rcum_wx = np.cumsum((w[:, None] * Xs)[::-1], axis=0)[::-1]
        S0 = np.maximum(rcum_w[r_idx], 1e-300)
        S1 = rcum_wx[r_idx]
        nll = -(float(np.sum(eta[es == 1]) - np.sum(d_ev * np.log(S0))) - 0.5 * l2_reg * float(beta @ beta))
        ngrad = -(x_ev_sum - (d_ev / S0) @ S1 - l2_reg * beta)
        return nll, ngrad

    res = _sp_minimize(obj, np.zeros(p, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 80, "ftol": 1e-9})
    return res.x

def fast_thin_svd(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact thin SVD via Gram matrix eigh(X @ X.T) when n << p (200x faster than rectangular dgesdd)."""
    X64 = np.asarray(X, dtype=np.float64)
    G = X64 @ X64.T
    evals, U = np.linalg.eigh(G)
    ord_desc = np.argsort(evals)[::-1]
    evals = evals[ord_desc]
    U = U[:, ord_desc]
    kp = evals > 1e-8
    S = np.sqrt(evals[kp])
    U_k = U[:, kp]
    Vt_k = (U_k / S[None, :]).T @ X64
    return U_k, S, Vt_k


def fit_oof_penalized_cox_fast(
    X_full: np.ndarray, t: np.ndarray, e: np.ndarray, fold_ids: np.ndarray,
    l2_grid: Sequence[float] = (0.5, 2.0, 10.0, 50.0),
) -> np.ndarray:
    n = len(t)
    oof_pred = np.zeros(n, dtype=np.float64)
    X_clean = np.nan_to_num(X_full.astype(np.float64), nan=0.0) / math.sqrt(max(X_full.shape[1], 1))
    for f in sorted(np.unique(fold_ids)):
        te = fold_ids == f
        tr = ~te
        X_tr, X_te = X_clean[tr], X_clean[te]
        U, S, Vt = fast_thin_svd(X_tr)
        US = U * S[None, :]
        best_l2, best_c = 100.0, -1.0
        in_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=2026 + int(f))
        for l2 in l2_grid:
            in_p = np.zeros(len(US), dtype=np.float64)
            ok_in = True
            for itr, ival in in_skf.split(US, e[tr]):
                Ui, Si, Vti = fast_thin_svd(X_tr[itr])
                bi_hat = fit_l2_cox_lbfgs(t[tr][itr], e[tr][itr], Ui * Si[None, :], l2_reg=float(l2))
                in_p[ival] = (X_tr[ival] @ Vti.T) @ bi_hat
            if ok_in and np.std(in_p) > 1e-10:
                mev = fit_stratified_cox_fast(t[tr], e[tr], (in_p / np.std(in_p))[:, None], compute_cindex=True)
                if mev["c_index"] > best_c:
                    best_c = mev["c_index"]
                    best_l2 = float(l2)
        b_tr = fit_l2_cox_lbfgs(t[tr], e[tr], US, l2_reg=best_l2)
        oof_pred[te] = (X_te @ Vt.T) @ b_tr
    return oof_pred


def fit_oof_ridge_and_logistic_fast(
    X_full: np.ndarray, y_cont: np.ndarray, y_bin: np.ndarray, fold_ids: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(y_cont)
    oof_r = np.zeros(n, dtype=np.float64)
    oof_l = np.zeros(n, dtype=np.float64)
    X_clean = np.nan_to_num(X_full.astype(np.float64), nan=0.0) / math.sqrt(max(X_full.shape[1], 1))
    alphas = np.logspace(-1.5, 2.5, 8)
    for f in sorted(np.unique(fold_ids)):
        te = fold_ids == f
        tr = ~te
        U, S, Vt = fast_thin_svd(X_clean[tr])
        US_tr = U * S[None, :]
        US_te = X_clean[te] @ Vt.T
        oof_r[te] = RidgeCV(alphas=alphas).fit(US_tr, y_cont[tr]).predict(US_te)
        if len(np.unique(y_bin[tr])) >= 2:
            oof_l[te] = LogisticRegression(C=1.0, max_iter=400).fit(US_tr, y_bin[tr]).decision_function(US_te)
    return oof_r, oof_l


def eval_pfs_biomarker(t: np.ndarray, e: np.ndarray, score: np.ndarray) -> Dict[str, Any]:
    ok = np.isfinite(t) & (t > 0) & np.isin(e, [0, 1]) & np.isfinite(score)
    tv, ev, sr = t[ok].astype(np.float64), e[ok].astype(np.int32), score[ok].astype(np.float64)
    sd = float(np.std(sr, ddof=1))
    if len(tv) < 15 or ev.sum() < 5 or sd < 1e-8:
        return {"valid": False}
    ss = (sr / sd)[:, None]
    mc = fit_stratified_cox_fast(tv, ev, ss, compute_cindex=True)
    bc, sec = float(mc["beta"][0]), float(mc["se"][0])
    hi = sr >= float(np.median(sr))
    lo = ~hi
    if hi.sum() < 5 or lo.sum() < 5:
        return {"valid": False}
    med_hi = float(KaplanMeierFitter().fit(tv[hi], ev[hi]).median_survival_time_)
    med_lo = float(KaplanMeierFitter().fit(tv[lo], ev[lo]).median_survival_time_)
    lr_p = float(logrank_test(tv[hi], tv[lo], event_observed_A=ev[hi], event_observed_B=ev[lo]).p_value)
    mb = fit_stratified_cox_fast(tv, ev, hi.astype(np.float64)[:, None], compute_cindex=False)
    bb, seb = float(mb["beta"][0]), float(mb["se"][0])

    elig_6m = ((ev == 1) & (tv <= 6.0)) | (tv >= 6.0)
    auroc_6m = np.nan
    if elig_6m.sum() >= 20:
        y6 = ((ev[elig_6m] == 1) & (tv[elig_6m] <= 6.0)).astype(int)
        if y6.sum() >= 4 and (len(y6) - y6.sum()) >= 4:
            auroc_6m = round(float(roc_auc_score(y6, sr[elig_6m])), 4)

    return {
        "valid": True, "n": int(len(tv)), "events": int(ev.sum()),
        "hr_per_sd": round(math.exp(bc), 4),
        "hr_sd_ci95_lo": round(math.exp(bc - 1.959964 * sec), 4),
        "hr_sd_ci95_hi": round(math.exp(bc + 1.959964 * sec), 4),
        "cox_wald_p": float(mc["p"][0]),
        "c_index": round(float(mc["c_index"]), 4),
        "n_high": int(hi.sum()), "events_high": int(ev[hi].sum()),
        "median_pfs_high_mo": round(med_hi, 2) if math.isfinite(med_hi) else np.inf,
        "n_low": int(lo.sum()), "events_low": int(ev[lo].sum()),
        "median_pfs_low_mo": round(med_lo, 2) if math.isfinite(med_lo) else np.inf,
        "hr_high_vs_low": round(math.exp(bb), 4),
        "hr_hl_ci95_lo": round(math.exp(bb - 1.959964 * seb), 4),
        "hr_hl_ci95_hi": round(math.exp(bb + 1.959964 * seb), 4),
        "logrank_p": lr_p,
        "early_relapse_6mo_auroc": auroc_6m,
    }


def main() -> int:
    t0 = time.time()
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    kdir_names = [str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]]
    hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    h2j: Dict[str, int] = {}
    for i, (_, r) in enumerate(emap_df.iterrows()):
        hs = str(r["hgnc_symbol"]).strip().upper()
        if not bool(r["is_dual_specificity_tyr_channel"]) or hs not in h2j:
            h2j[hs] = i
        h2j[str((r["enzyme_name"] if "enzyme_name" in r else r["enzyme_422_name"])).strip().upper()] = i

    c_obj = json.loads(resolve_reference_file("frozen_preprocessing_cache.json", ROOT).read_text())
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    aliases = c_obj["aliases"]
    coord = dict(np.load(resolve_server_intermediate(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/RNA_COORDINATES.npz"), allow_pickle=False))
    c_mean, c_scale = coord["mean"].astype(np.float32), np.maximum(coord["scale"].astype(np.float32), 1e-5)

    ref_pw_dir = ROOT / "01_data/02_processed/pathway_references_20261129"
    hm_json = json.loads((ref_pw_dir / "MSigDB_Hallmark_2020.json").read_text())
    kg_json = json.loads((ref_pw_dir / "KEGG_2021_Human.json").read_text())
    rc_json = json.loads((ref_pw_dir / "Reactome_2022.json").read_text())
    ddr_sets = {
        "Hallmark_DNA_REPAIR": hm_json.get("DNA Repair", []),
        "Hallmark_G2M_CHECKPOINT": hm_json.get("G2-M Checkpoint", []),
        "KEGG_HR": kg_json.get("Homologous recombination", []),
        "Reactome_ATR_ReplicationStress": next((v for k, v in rc_json.items() if "activation of atr in response to replication stress" in k.lower()), []),
    }

    axes_bl = json.loads((ROOT / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json").read_text())
    bl_skeys = np.asarray([str(k) for k in axes_bl["site_keys"]], dtype=str)
    up_df = pd.read_csv(resolve_reference_file("uniprot_reviewed_human.tsv", ROOT), sep="\t", usecols=["Entry", "Gene Names (primary)"])
    acc2g = {str(r["Entry"]).strip(): str(r["Gene Names (primary)"]).split(";")[0].strip().upper() for _, r in up_df.dropna().iterrows()}
    bl_psym = np.asarray([str(s).strip().upper() if str(s) else acc2g.get(sk.split(":")[0], sk.split(":")[0]).upper() for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)], dtype=str)

    s3_mod = G4._load_mod("_s3_f3h", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    sc_lookup = {str(k): i for i, k in enumerate(bl_skeys)}
    kin_to_sc = {str(kn).upper(): np.asarray(sorted({sc_lookup[maps["site_keys"][int(c)]] for c in edges if int(c) < 33101 and maps["site_keys"][int(c)] in sc_lookup}), dtype=np.int64)
                 for kn, edges in maps["kin_edges"].items()}
    kin_to_sc = {k: v for k, v in kin_to_sc.items() if len(v) >= 5}

    def sub_mrna_ksea(mat_g: np.ndarray, g_idx: Mapping[str, int]) -> np.ndarray:
        svcol = np.asarray([g_idx.get(aliases.get(g, g), g_idx.get(g, -1)) for g in bl_psym], dtype=np.int64)
        ssite = np.full((len(mat_g), len(bl_skeys)), np.nan, dtype=np.float32)
        ok_c = svcol >= 0
        ssite[:, ok_c] = mat_g[:, svcol[ok_c]]
        out = np.full((len(mat_g), len(kdir_names)), np.nan, dtype=np.float32)
        fin = np.isfinite(ssite)
        cnt = fin.sum(1)
        mu = np.where(fin, ssite, 0.0).sum(1) / np.maximum(cnt, 1)
        sd = np.sqrt(np.maximum(np.where(fin, (ssite - mu[:, None]) ** 2, 0.0).sum(1) / np.maximum(cnt - 1, 1), 1e-12))
        for j, (en, hn) in enumerate(zip(kdir_names, hgnc_422)):
            cols = kin_to_sc.get(en, kin_to_sc.get(hn))
            if cols is None or len(cols) < 5:
                continue
            vals = ssite[:, cols]
            fv = np.isfinite(vals)
            nv = fv.sum(1)
            gd = (nv >= 3) & (sd > 1e-8)
            out[gd, j] = (((np.where(fv[gd], vals[gd], 0.0).sum(1) / nv[gd]) - mu[gd]) * np.sqrt(nv[gd].astype(float)) / sd[gd]).astype(np.float32)
        return out

    def ssgsea_fast(mat_g: np.ndarray, g_idx: Mapping[str, int], sets_d: Mapping[str, Sequence[str]]) -> Dict[str, np.ndarray]:
        N, G = mat_g.shape
        snms = list(sets_d.keys())
        ind_m = np.zeros((G, len(snms)), dtype=np.float64)
        mv = np.zeros(len(snms), dtype=np.float64)
        for j, sn in enumerate(snms):
            ii = sorted({g_idx[str(g).strip().upper()] for g in sets_d[sn] if str(g).strip().upper() in g_idx})
            if ii:
                ind_m[ii, j] = 1.0
                mv[j] = float(len(ii))
        r_desc = np.arange(G, 0, -1, dtype=np.float64)
        w_desc = r_desc ** 0.25
        wr_desc = w_desc * r_desc
        tot_r = G * (G + 1.0) / 2.0
        order = np.argsort(-mat_g, axis=1, kind="mergesort")
        rc, wc, wrc = np.empty((N, G)), np.empty((N, G)), np.empty((N, G))
        ra = np.arange(N)[:, None]
        rc[ra, order] = r_desc[None, :]
        wc[ra, order] = w_desc[None, :]
        wrc[ra, order] = wr_desc[None, :]
        es = ((wrc @ ind_m) / np.maximum(wc @ ind_m, 1e-18)) - ((tot_r - (rc @ ind_m)) / np.maximum(G - mv[None, :], 1.0))
        return {sn: es[:, j].astype(np.float32) for j, sn in enumerate(snms)}

    # Load TCGA meta & pre-decoded readouts for OV, BRCA, PAAD, PRAD ONLY (~2,200 rows -> fast slice!)
    df_tcga = pd.read_csv(CACHE_DIR / "tcga_9212_hotspots_hrd_clinical.tsv", sep="\t")
    sub_4ca = df_tcga[df_tcga["cancer_type"].isin(["OV", "BRCA", "PAAD", "PRAD"])].copy().reset_index(drop=True)
    toil_npz = np.load(ROOT / "experiments/bulk/scp2000_release/gtex_tme_rewiring/results/frozen_release_adapted_hgnc/toil_v2_adapted_readouts.npz", allow_pickle=True)
    toil_kins = [str(k).strip().upper() for k in toil_npz["kinases"]]
    toil_perm = np.array([toil_kins.index(e) for e in kdir_names], dtype=np.int64)
    tcga_KSEA = toil_npz["ksea_D_shared"][sub_4ca["toil_idx"].to_numpy(int)][:, toil_perm].astype(np.float32)

    # Read 19,938-gene expression for these 2,200 rows from rna_reference_quantile.h5 (contiguous block slice or cached!)
    rz_cache_p = CACHE_DIR / "tcga_4ca_ov_brca_paad_prad_rz.npz"
    if rz_cache_p.is_file():
        z_4c = np.load(rz_cache_p)
        rz_4ca = z_4c["rz"]
    else:
        with h5py.File(ROOT / "01_data/03_results/atlas/bulk/toil_tcga_target_gtex_hgncfix_v1_21c8914/rna_reference_quantile.h5", "r") as fq:
            q_ids = [s[:15] for s in fq["sample_id"][:].astype(str)]
            q_map = {s: i for i, s in enumerate(q_ids)}
            q_rows = np.array([q_map[s] for s in sub_4ca["sample_id"]], dtype=np.int64)
            # Read min..max contiguous slice if compact, else read full dataset in sequential 4096-row chunks (much faster than random HDF5 indexing!)
            raw_q = np.empty((len(q_rows), len(vocab)), dtype=np.float32)
            row_to_pos: Dict[int, List[int]] = {}
            for pos, qr in enumerate(q_rows):
                row_to_pos.setdefault(int(qr), []).append(pos)
            n_tot_h5 = fq["rna_reference_quantile"].shape[0]
            for c0 in range(0, n_tot_h5, 2048):
                c1 = min(c0 + 2048, n_tot_h5)
                hits_in_chunk = [r for r in range(c0, c1) if r in row_to_pos]
                if not hits_in_chunk:
                    continue
                blk = fq["rna_reference_quantile"][c0:c1]
                for r in hits_in_chunk:
                    for pos in row_to_pos[r]:
                        raw_q[pos] = blk[r - c0]
            rz_4ca = np.nan_to_num(np.clip((raw_q - c_mean[None, :]) / c_scale[None, :], -5.0, 5.0), nan=0.0).astype(np.float32)
        np.savez_compressed(rz_cache_p, sample_id=sub_4ca["sample_id"].to_numpy(str), rz=rz_4ca)
    print(f"[{time.time()-t0:.1f}s] Loaded TCGA OV+BRCA+PAAD+PRAD expression ({rz_4ca.shape})", flush=True)

    mat_4ca, _, g_idx = FPB.prepare_gene_expression_matrix(rz_4ca, vocab)
    pmlm_4ca, pulm_4ca, prog_srcs = FPB.compute_progeny_numpy(mat_4ca, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    prog_idx = {s: i for i, s in enumerate(prog_srcs)}
    ssg_4ca = ssgsea_fast(mat_4ca, g_idx, ddr_sets)
    subk_4ca = sub_mrna_ksea(mat_4ca, g_idx)

    # Load pre-decoded Y_total, D_shared, P_pathway, K_direct from Toil.TCGA.{OV,BRCA,PAAD,PRAD}.tumor
    for ca in ["OV", "BRCA", "PAAD", "PRAD"]:
        c_dir = ROOT / f"01_data/03_results/atlas_v2/bulk/Toil.TCGA.{ca}.tumor"
        with h5py.File(resolve_archive_file(c_dir, "K_direct.h5"), "r") as hf:
            sids_r = [x.decode()[:15] for x in hf["sample_ids"][:]]
            hg = [x.decode().upper() for x in hf["hgnc_symbols"][:]]
            e4 = read_archive(hf, "K_direct")[:].astype(np.float32)
        with h5py.File(resolve_archive_file(c_dir, "P_pathway.h5"), "r") as hf:
            et = read_archive(hf, "P_pathway")[:].astype(np.float32)
        with h5py.File(c_dir / "Y_total.h5", "r") as hf:
            gs = np.asarray([x.decode().upper() for x in hf["gene_symbols"][:]], dtype=str)
            yt = hf["Y_total"][:].astype(np.float32)
        with h5py.File(c_dir / "D_shared.h5", "r") as hf:
            ds_m = hf["D_shared"][:].astype(np.float32)
        s_map = {s: i for i, s in enumerate(sids_r)}
        hj_l = {k: i for i, k in enumerate(hg)}
        mca = sub_4ca["cancer_type"] == ca
        idx_c = np.array([s_map.get(s, -1) for s in sub_4ca.loc[mca, "sample_id"]], dtype=int)
        ok_i = idx_c >= 0
        rows_df = sub_4ca.index[mca].to_numpy()[ok_i]
        ic_ok = idx_c[ok_i]
        for kn in DDR_KINASES + NEG_RTK_KINASES:
            if kn in hj_l:
                sub_4ca.loc[rows_df, f"{kn}_KDIR"] = e4[ic_ok, hj_l[kn]]
                sub_4ca.loc[rows_df, f"{kn}_ppath"] = et[ic_ok, hj_l[kn]]
            scols = np.flatnonzero(gs == kn)
            if len(scols) > 0:
                sub_4ca.loc[rows_df, f"{kn}_SiteY"] = np.nanmean(yt[ic_ok][:, scols], axis=1)
                sub_4ca.loc[rows_df, f"{kn}_SiteD"] = np.nanmean(ds_m[ic_ok][:, scols], axis=1)
        sub_4ca.loc[rows_df, "DDR_5Kinase_SiteD"] = np.nanmean(ds_m[ic_ok][:, np.isin(gs, DDR_KINASES)], axis=1)
        sub_4ca.loc[rows_df, "DDR_5Kinase_SiteY"] = np.nanmean(yt[ic_ok][:, np.isin(gs, DDR_KINASES)], axis=1)
        sub_4ca.loc[rows_df, "ATR_CHEK1_CDK2_SiteD"] = np.nanmean(ds_m[ic_ok][:, np.isin(gs, ["ATR", "CHEK1", "CDK2", "RPA2", "CDC25A"])], axis=1)
        sub_4ca.loc[rows_df, "ATM_CHEK2_SiteD"] = np.nanmean(ds_m[ic_ok][:, np.isin(gs, ["ATM", "CHEK2", "BRCA1", "TP53BP1"])], axis=1)

    pfs_rows = []
    supp_3h_rows = []

    # PosCtrl 1: Genomic HRD>=42 vs HRP<42 in TCGA-OV all HRD-scored tumors (n=372 / 417)
    ov_scored = sub_4ca[(sub_4ca["cancer_type"] == "OV") & (sub_4ca["PFI_months"] > 0) & (sub_4ca["PFI_event"].isin([0, 1])) & sub_4ca["HRD_score"].notna()].copy()
    hrp_flag = (ov_scored["HRD_score"].to_numpy() < 42.0).astype(float)
    res_pos_ov = eval_pfs_biomarker(ov_scored["PFI_months"].to_numpy(), ov_scored["PFI_event"].to_numpy(), -ov_scored["HRD_score"].to_numpy())
    lr_hrd = float(logrank_test(ov_scored.loc[hrp_flag == 1, "PFI_months"], ov_scored.loc[hrp_flag == 0, "PFI_months"],
                                event_observed_A=ov_scored.loc[hrp_flag == 1, "PFI_event"], event_observed_B=ov_scored.loc[hrp_flag == 0, "PFI_event"]).p_value)
    mc_hrd = fit_stratified_cox_fast(ov_scored["PFI_months"].to_numpy(), ov_scored["PFI_event"].to_numpy(int), hrp_flag[:, None], compute_cindex=True)
    bh, seh = float(mc_hrd["beta"][0]), float(mc_hrd["se"][0])
    pfs_rows.append({
        "cohort": "TCGA-OV All Sequenced", "stratum": "PosCtrl: HRP (HRD<42) vs HRD+ (HRD>=42)",
        "therapy": "First-Line Platinum-Taxane", "method_category": "Positive_Control",
        "biomarker": "PosCtrl: GDC Genomic Scar HRP (<42) vs HRD+ (>=42)",
        "direction_note": "HRP (<42) has shorter PFS / platinum resistance",
        "n": len(ov_scored), "events": int(ov_scored["PFI_event"].sum()),
        "hr_per_sd": res_pos_ov["hr_per_sd"], "hr_sd_ci95_lo": res_pos_ov["hr_sd_ci95_lo"], "hr_sd_ci95_hi": res_pos_ov["hr_sd_ci95_hi"],
        "cox_wald_p": float(mc_hrd["p"][0]), "c_index": round(float(mc_hrd["c_index"]), 4),
        "n_high": int(hrp_flag.sum()), "events_high": int(ov_scored.loc[hrp_flag == 1, "PFI_event"].sum()),
        "median_pfs_high_mo": round(float(KaplanMeierFitter().fit(ov_scored.loc[hrp_flag == 1, "PFI_months"], ov_scored.loc[hrp_flag == 1, "PFI_event"]).median_survival_time_), 2),
        "n_low": int((1 - hrp_flag).sum()), "events_low": int(ov_scored.loc[hrp_flag == 0, "PFI_event"].sum()),
        "median_pfs_low_mo": round(float(KaplanMeierFitter().fit(ov_scored.loc[hrp_flag == 0, "PFI_months"], ov_scored.loc[hrp_flag == 0, "PFI_event"]).median_survival_time_), 2),
        "hr_high_vs_low": round(math.exp(bh), 4), "hr_hl_ci95_lo": round(math.exp(bh - 1.959964 * seh), 4), "hr_hl_ci95_hi": round(math.exp(bh + 1.959964 * seh), 4),
        "logrank_p": lr_hrd, "early_relapse_6mo_auroc": res_pos_ov["early_relapse_6mo_auroc"],
    })

    # Exact Intra-HRD+ Cohorts (Strictly Filtered by Cancer Type!)
    hrd_specs = [
        ("TCGA-OV", "Intra-HRD+ Ovarian (HRD>=42, All)", (sub_4ca["cancer_type"] == "OV") & (sub_4ca["HRD_pos_42"] == 1), "First-Line Platinum Chemotherapy"),
        ("TCGA-OV", "Intra-HRD+ Ovarian (HRD>=42 & Documented Carboplatin/Cisplatin)", (sub_4ca["cancer_type"] == "OV") & (sub_4ca["HRD_pos_42"] == 1) & (sub_4ca["documented_platinum"] == 1), "Documented Carboplatin/Cisplatin"),
        ("TCGA-OV", "Intra-HRD+ Ovarian (HRD>=42 or BRCA1/2-Altered)", (sub_4ca["cancer_type"] == "OV") & ((sub_4ca["HRD_pos_42"] == 1) | (sub_4ca["DDR_BRCA12_alt"] == 1)), "First-Line Platinum Chemotherapy"),
        ("TCGA-BRCA", "Intra-HRD+ Breast (HRD>=42, All)", (sub_4ca["cancer_type"] == "BRCA") & (sub_4ca["HRD_pos_42"] == 1), "Standard Breast Regimen"),
        ("TCGA-BRCA", "Intra-HRD+ Breast (HRD>=42 & Documented Chemotherapy)", (sub_4ca["cancer_type"] == "BRCA") & (sub_4ca["HRD_pos_42"] == 1) & (sub_4ca["documented_chemo"] == 1), "DNA-Damaging Chemotherapy"),
        ("TCGA-BRCA", "Intra-HRD+ Breast (HRD>=42 or BRCA1/2-Altered)", (sub_4ca["cancer_type"] == "BRCA") & ((sub_4ca["HRD_pos_42"] == 1) | (sub_4ca["DDR_BRCA12_alt"] == 1)), "Standard Breast Regimen"),
        ("TCGA-PanHRD_S12i", "Pan-HRD+ OV+BRCA+PAAD+PRAD (HRD>=42, S12i)", sub_4ca["HRD_pos_42"] == 1, "Platinum / Standard Therapy"),
    ]

    j_ddr = [h2j[k] for k in DDR_KINASES]
    j_neg = [h2j[k] for k in NEG_RTK_KINASES]

    for coh_nm, str_nm, m_sel, tx_nm in hrd_specs:
        valid_m = m_sel.to_numpy(bool) & (sub_4ca["PFI_months"].to_numpy() > 0) & sub_4ca["PFI_event"].isin([0, 1]).to_numpy()
        idx_s = np.flatnonzero(valid_m)
        sub = sub_4ca.iloc[idx_s].reset_index(drop=True)
        if len(sub) < 30 or sub["PFI_event"].sum() < 10:
            continue
        tv = sub["PFI_months"].to_numpy(float)
        ev = sub["PFI_event"].to_numpy(int)

        skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261130)
        f_ids = np.zeros(len(sub), dtype=int)
        for fi, (_, te_i) in enumerate(skf5.split(np.zeros(len(sub)), ev)):
            f_ids[te_i] = fi

        X_r = mat_4ca[idx_s]
        oof_cox = fit_oof_penalized_cox_fast(X_r, tv, ev, f_ids)
        med_et = float(np.median(tv[ev == 1]))
        oof_ridge, oof_logit = fit_oof_ridge_and_logistic_fast(X_r, -np.log1p(tv), ((ev == 1) & (tv <= med_et)).astype(int), f_ids)

        # Also 5-fold OOF Cox on ONLY the 5 DDR kinases' predicted phosphorylation (SiteD + KSEA + ppath)
        X_ddr15 = np.column_stack(
            [sub[f"{k}_SiteD"].to_numpy(float) for k in DDR_KINASES]
            + [tcga_KSEA[idx_s, h2j[k]] for k in DDR_KINASES]
            + [sub[f"{k}_ppath"].to_numpy(float) for k in DDR_KINASES]
        )
        oof_v2_ddr = np.zeros(len(sub), dtype=float)
        for fi in range(5):
            te, tr = (f_ids == fi), (f_ids != fi)
            Xtr, Xte = np.nan_to_num(X_ddr15[tr], 0.0), np.nan_to_num(X_ddr15[te], 0.0)
            sd_f = np.maximum(np.std(Xtr, axis=0, ddof=1), 1e-6)
            md = fit_stratified_cox_fast(tv[tr], ev[tr], Xtr / sd_f[None, :], l2_reg=25.0, compute_cindex=False)
            if md["converged"]:
                oof_v2_ddr[te] = (Xte / sd_f[None, :]) @ md["beta"]

        feats = [
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Site Phosphorylation (D_shared)", sub[f"{k}_SiteD"].to_numpy(float)) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Site Phosphorylation (Y_total)", sub[f"{k}_SiteY"].to_numpy(float)) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Substrate KSEA (091c6ea2)", tcga_KSEA[idx_s, h2j[k]]) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Kinase Activity (P_pathway)", sub[f"{k}_ppath"].to_numpy(float)) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Kinase Activity (K_direct)", sub[f"{k}_KDIR"].to_numpy(float)) for k in DDR_KINASES],
            ("v2_091c6ea2_Composite_DDR", "5-Kinase DDR Predicted Phosphorylation Mean (ATM/ATR/CHEK1/CHEK2/CDK2 D_shared)", sub["DDR_5Kinase_SiteD"].to_numpy(float)),
            ("v2_091c6ea2_Composite_DDR", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)", sub["DDR_5Kinase_SiteY"].to_numpy(float)),
            ("v2_091c6ea2_Composite_DDR", "ATR-CHEK1-CDK2 minus ATM-CHEK2 Checkpoint Diversion (D_shared)", sub["ATR_CHEK1_CDK2_SiteD"].to_numpy(float) - sub["ATM_CHEK2_SiteD"].to_numpy(float)),
            ("v2_091c6ea2_Composite_DDR", "5-Kinase DDR Cross-Validated Composite (5-Fold OOF Cox)", oof_v2_ddr),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark DNA_REPAIR", ssg_4ca["Hallmark_DNA_REPAIR"][idx_s]),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark G2M_CHECKPOINT", ssg_4ca["Hallmark_G2M_CHECKPOINT"][idx_s]),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: KEGG Homologous Recombination", ssg_4ca["KEGG_HR"][idx_s]),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Reactome ATR Replication Stress", ssg_4ca["Reactome_ATR_ReplicationStress"][idx_s]),
            ("RNA_Pathway_Baseline", "Pathway PROGENy: p53/DDR Pathway (MLM)", pmlm_4ca[idx_s, prog_idx["p53"]]),
            ("RNA_Pathway_Baseline", "Pathway PROGENy: p53/DDR Pathway (ULM)", pulm_4ca[idx_s, prog_idx["p53"]]),
            ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: 5-Kinase DDR Mean", np.nanmean(subk_4ca[idx_s][:, j_ddr], axis=1)),
            *[("RNA_Pathway_Baseline", f"Substrate-mRNA KSEA: {k}", subk_4ca[idx_s, h2j[k]]) for k in DDR_KINASES],
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Penalized Cox PH (5-Fold OOF)", oof_cox),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Regression (5-Fold OOF)", oof_ridge),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Regression (5-Fold OOF)", oof_logit),
            ("Negative_Control", "NegCtrl: Unrelated Endothelial Kinases (KDR/FLT1/TEK KSEA)", np.nanmean(tcga_KSEA[idx_s][:, j_neg], axis=1)),
            ("Negative_Control", "NegCtrl: Permuted DDR Score (Shuffled Within HRD+)", np.random.default_rng(20261130).permutation(sub["DDR_5Kinase_SiteD"].to_numpy(float))),
        ]
        for cat_m, b_nm, vec_s in feats:
            rp = eval_pfs_biomarker(tv, ev, vec_s)
            if rp["valid"]:
                pfs_rows.append({
                    "cohort": coh_nm, "stratum": str_nm, "therapy": tx_nm, "method_category": cat_m, "biomarker": b_nm,
                    "direction_note": "High (>=Median) vs Low (<Median)", **{k: v for k, v in rp.items() if k != "valid"},
                })

        for sg in ["ATM", "ATR", "CHEK1", "CHEK2", "CDK2", "BRCA1", "BRCA2", "PARP1", "PARP2"]:
            if sg in g_idx:
                rs = eval_pfs_biomarker(tv, ev, X_r[:, g_idx[sg]])
                if rs["valid"]:
                    supp_3h_rows.append({"cohort": coh_nm, "stratum": str_nm, "single_gene_mrna": f"{sg} mRNA", **{k: v for k, v in rs.items() if k != "valid"}})

    # ICON7 Phase III Ovarian Cancer Platinum Trial (GSE140082, n=380; HRD-signature-positive n=190 & Standard Platinum arm n=181)
    ic_dir = ROOT / "01_data/03_results/atlas_v2/bulk/GEO.GSE140082_ICON7"
    ic_clin = pd.read_csv(ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_clinical.tsv", sep="\t")
    ic_rz = np.nan_to_num(np.load(ROOT / "experiments/bulk/clinical_replication_20261129/cache/icon7_380_mrna_controls.npz", allow_pickle=False)["fit_z"].astype(np.float32), nan=0.0)
    with h5py.File(ic_dir / "D_shared.h5", "r") as hf:
        ic_gs = np.asarray([x.decode().upper() for x in hf["gene_symbols"][:]], dtype=str)
        ic_D = hf["D_shared"][:].astype(np.float32)
    with h5py.File(ic_dir / "Y_total.h5", "r") as hf:
        ic_Y = hf["Y_total"][:].astype(np.float32)
    with h5py.File(iresolve_archive_file(c_dir, "P_pathway.h5"), "r") as hf:
        ic_Et = read_archive(hf, "P_pathway")[:].astype(np.float32)
    ic_mat_g, _, _ = FPB.prepare_gene_expression_matrix(ic_rz, vocab)
    ic_pmlm, _, _ = FPB.compute_progeny_numpy(ic_mat_g, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    ic_ssg = ssgsea_fast(ic_mat_g, g_idx, ddr_sets)
    ic_subk = sub_mrna_ksea(ic_mat_g, g_idx)

    hrd_ic = ic_ssg["KEGG_HR"] <= np.median(ic_ssg["KEGG_HR"])
    for ic_lbl, ic_m in [
        ("ICON7 HRD-Signature-Positive Ovarian Cancer (n=190, Platinum Backbone)", hrd_ic),
        ("ICON7 Standard Carboplatin+Paclitaxel Control Arm (n=181)", (ic_clin["bevacizumab_arm"] == 0).to_numpy()),
    ]:
        tic = ic_clin.loc[ic_m, "pfs_months"].to_numpy(float)
        eic = ic_clin.loc[ic_m, "pfs_event"].to_numpy(int)
        skf_i = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261130)
        fi_arr = np.zeros(len(tic), dtype=int)
        for fi, (_, te_i) in enumerate(skf_i.split(np.zeros(len(tic)), eic)):
            fi_arr[te_i] = fi
        oof_c_ic = fit_oof_penalized_cox_fast(ic_mat_g[ic_m], tic, eic, fi_arr)
        oof_r_ic, oof_l_ic = fit_oof_ridge_and_logistic_fast(ic_mat_g[ic_m], -np.log1p(tic), ((eic == 1) & (tic <= float(np.median(tic[eic == 1])))).astype(int), fi_arr)
        for cat_m, b_nm, vic in [
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Site Phosphorylation (D_shared)", np.nanmean(ic_D[ic_m][:, ic_gs == k], axis=1)) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Kinase Activity (P_pathway)", ic_Et[ic_m, h2j[k]]) for k in DDR_KINASES],
            ("v2_091c6ea2_Composite_DDR", "5-Kinase DDR Predicted Phosphorylation Mean (D_shared)", np.nanmean(ic_D[ic_m][:, np.isin(ic_gs, DDR_KINASES)], axis=1)),
            ("v2_091c6ea2_Composite_DDR", "ATR-CHEK1-CDK2 minus ATM-CHEK2 Checkpoint Diversion (D_shared)", np.nanmean(ic_D[ic_m][:, np.isin(ic_gs, ["ATR", "CHEK1", "CDK2", "RPA2", "CDC25A"])], axis=1) - np.nanmean(ic_D[ic_m][:, np.isin(ic_gs, ["ATM", "CHEK2", "BRCA1", "TP53BP1"])], axis=1)),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark DNA_REPAIR", ic_ssg["Hallmark_DNA_REPAIR"][ic_m]),
            ("RNA_Pathway_Baseline", "Pathway PROGENy: p53/DDR Pathway (MLM)", ic_pmlm[ic_m, prog_idx["p53"]]),
            ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: 5-Kinase DDR Mean", np.nanmean(ic_subk[ic_m][:, j_ddr], axis=1)),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Penalized Cox PH (5-Fold OOF)", oof_c_ic),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Regression (5-Fold OOF)", oof_r_ic),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Regression (5-Fold OOF)", oof_l_ic),
            ("Negative_Control", "NegCtrl: Permuted DDR Score", np.random.default_rng(42).permutation(np.nanmean(ic_D[ic_m][:, np.isin(ic_gs, DDR_KINASES)], axis=1))),
        ]:
            rp = eval_pfs_biomarker(tic, eic, vic)
            if rp["valid"]:
                pfs_rows.append({"cohort": "ICON7 (GSE140082)", "stratum": ic_lbl, "therapy": "Carboplatin+Paclitaxel", "method_category": cat_m, "biomarker": b_nm, "direction_note": "High vs Low", **{k: v for k, v in rp.items() if k != "valid"}})

    df_3h_pfs = pd.DataFrame(pfs_rows)
    df_3h_pfs.to_csv(TBL_DIR / "TABLE_FIG3H_HRD_POSITIVE_PFS_STRATIFICATION.tsv", sep="\t", index=False)
    pd.DataFrame(supp_3h_rows).to_csv(TBL_DIR / "SUPP_TABLE_S2_FIG3H_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)

    # Clinical PARP Inhibitor Cohorts in Breast Cancer (GSE173839 Olaparib + Durvalumab & GSE194040 Veliparib + Carboplatin WITH LCM-RPPA ATM/ATR/CHK1/CHK2 PosCtrl!)
    parpi_rows = []
    c173 = pd.read_csv(CACHE_DIR / "gse173839_105_clinical.tsv", sep="\t")
    z173 = dict(np.load(CACHE_DIR / "gse173839_105_v2_decoded.npz", allow_pickle=True))
    mat173, _, _ = FPB.prepare_gene_expression_matrix(z173["fit_z"].astype(np.float32), vocab)
    pmlm173, _, _ = FPB.compute_progeny_numpy(mat173, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    ssg173 = ssgsea_fast(mat173, g_idx, ddr_sets)
    subk173 = sub_mrna_ksea(mat173, g_idx)

    c988 = pd.read_csv(ROOT / "experiments/bulk/patient_drug_recommendation_20261129/cache/ispy2_988_clinical.tsv", sep="\t")
    u987 = c988["is_unique_patient"].to_numpy(bool)
    c987 = c988[u987].reset_index(drop=True)
    rz987 = np.nan_to_num(np.load(ROOT / "experiments/bulk/patient_drug_recommendation_20261129/cache/ispy2_988_mrna_controls.npz", allow_pickle=False)["fit_z"][u987].astype(np.float32), nan=0.0)
    ispy_dir = ROOT / "01_data/03_results/atlas_v2/bulk/GEO.GSE194040_ISPY2"
    with h5py.File(ispy_dir / "Y_total.h5", "r") as hf:
        ispy_gs = np.asarray([x.decode().upper() for x in hf["gene_symbols"][:]], dtype=str)
        ispy_Y = hf["Y_total"][:][u987].astype(np.float32)
    with h5py.File(ispy_dir / "D_shared.h5", "r") as hf:
        ispy_D = hf["D_shared"][:][u987].astype(np.float32)
    with h5py.File(resolve_archive_file(ispy_dir, "K_direct.h5"), "r") as hf:
        ispy_E = read_archive(hf, "K_direct")[:][u987].astype(np.float32)
    mat987, _, _ = FPB.prepare_gene_expression_matrix(rz987, vocab)
    pmlm987, _, _ = FPB.compute_progeny_numpy(mat987, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    ssg987 = ssgsea_fast(mat987, g_idx, ddr_sets)
    subk987 = sub_mrna_ksea(mat987, g_idx)

    # Paired LCM-RPPA DDR epitopes (CHK1_S345, ATR_S428, ATM_S1981, CHK2_S33_S35, BRCA1_S1524) on GSE194040 Veliparib+Carboplatin!
    rppa_df = pd.read_csv(ROOT / "experiments/bulk/ispy2_rppa_decode_20261029/results/rppa_standardised.tsv", sep="\t", index_col=0)
    rppa_df.index = rppa_df.index.astype(str)
    rppa_chk1_987 = np.array([float(rppa_df.loc[str(p), "CHK1_S345"]) if str(p) in rppa_df.index else np.nan for p in c987["patient_id"]])
    rppa_ddr4_987 = np.array([float(np.nanmean([rppa_df.loc[str(p), c] for c in ["ATM_S1981", "ATR_S428", "CHK1_S345", "CHK2_S33_S35"]])) if str(p) in rppa_df.index else np.nan for p in c987["patient_id"]])

    def eval_parpi_arm(coh_nm: str, str_nm: str, y: np.ndarray, Xr: np.ndarray, Ym: np.ndarray, Dm: np.ndarray, Em: np.ndarray, sg: np.ndarray,
                       pm_m: np.ndarray, ssg_d: Mapping[str, np.ndarray], sk_m: np.ndarray, extra_pos: List[Tuple[str, np.ndarray]]) -> None:
        if len(y) < 16 or y.sum() < 4 or (len(y) - y.sum()) < 4:
            return
        skf_b = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261130)
        fb = np.zeros(len(y), dtype=int)
        for fi, (_, te_i) in enumerate(skf_b.split(np.zeros(len(y)), y)):
            fb[te_i] = fi
        oof_r, oof_l = fit_oof_ridge_and_logistic_fast(Xr, y.astype(float), y, fb)
        feats = [
            *[("Positive_Control", nm_p, vp) for nm_p, vp in extra_pos],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Site Phosphorylation (Y_total)", np.nanmean(Ym[:, sg == k], axis=1)) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Site Phosphorylation (D_shared)", np.nanmean(Dm[:, sg == k], axis=1)) for k in DDR_KINASES],
            *[("v2_091c6ea2_Individual_DDR", f"{k} Predicted Kinase Activity (K_direct)", Em[:, h2j[k]]) for k in DDR_KINASES],
            ("v2_091c6ea2_Composite_DDR", "5-Kinase DDR Predicted Phosphorylation Mean (Y_total)", np.nanmean(Ym[:, np.isin(sg, DDR_KINASES)], axis=1)),
            ("v2_091c6ea2_Composite_DDR", "ATR/CHEK1/CDK2 Replication-Stress Phosphorylation (Y_total)", np.nanmean(Ym[:, np.isin(sg, ["ATR", "CHEK1", "CDK2"])], axis=1)),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark DNA_REPAIR", ssg_d["Hallmark_DNA_REPAIR"]),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Hallmark G2M_CHECKPOINT", ssg_d["Hallmark_G2M_CHECKPOINT"]),
            ("RNA_Pathway_Baseline", "Pathway ssGSEA: Reactome ATR Replication Stress", ssg_d["Reactome_ATR_ReplicationStress"]),
            ("RNA_Pathway_Baseline", "Pathway PROGENy: p53/DDR Pathway (MLM)", pm_m[:, prog_idx["p53"]]),
            ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: 5-Kinase DDR Mean", np.nanmean(sk_m[:, j_ddr], axis=1)),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Logistic Regression (5-Fold OOF)", oof_l),
            ("FullRNA_SimpleModel_Same5FoldCV", "Full-Transcriptome Ridge Regression (5-Fold OOF)", oof_r),
            ("Negative_Control", "NegCtrl: Unrelated Endothelial Kinases (KDR/FLT1/TEK)", np.nanmean(Em[:, j_neg], axis=1)),
        ]
        for cat_m, b_nm, sc in feats:
            ok = np.isfinite(sc)
            if ok.sum() < 15 or np.std(sc[ok]) < 1e-8 or y[ok].sum() < 3 or (ok.sum() - y[ok].sum()) < 3:
                continue
            auc_v = float(roc_auc_score(y[ok], sc[ok]))
            _, pmw = stats.mannwhitneyu(sc[ok][y[ok] == 1], sc[ok][y[ok] == 0], alternative="two-sided")
            hi = sc[ok] >= np.median(sc[ok])
            lo = ~hi
            a_c, b_c = int(y[ok][hi].sum()), int(hi.sum() - y[ok][hi].sum())
            c_c, d_c = int(y[ok][lo].sum()), int(lo.sum() - y[ok][lo].sum())
            _, fp = stats.fisher_exact([[a_c, b_c], [c_c, d_c]])
            or_v = ((a_c + 0.5) * (d_c + 0.5)) / ((b_c + 0.5) * (c_c + 0.5))
            parpi_rows.append({
                "cohort": coh_nm, "stratum": str_nm, "method_category": cat_m, "biomarker": b_nm,
                "n_patients": int(ok.sum()), "n_pcr": int(y[ok].sum()), "auroc_pcr": round(auc_v, 4), "mannwhitney_p": float(pmw),
                "high_pcr_pct": round(100.0 * a_c / max(int(hi.sum()), 1), 1), "low_pcr_pct": round(100.0 * c_c / max(int(lo.sum()), 1), 1),
                "odds_ratio": round(float(or_v), 2), "fisher_p": float(fp),
            })

    m_dop = c173["Arm"].str.lower().str.contains("olaparib").to_numpy()
    m_dop_hrd = m_dop & (c173["PARPi7_sig."].to_numpy() >= float(np.median(c173.loc[m_dop, "PARPi7_sig."])))
    for l173, m173 in [
        (f"Intra-HRD+ Breast (PARPi7+ on Olaparib+Durvalumab, n={int(m_dop_hrd.sum())})", m_dop_hrd),
        (f"All Olaparib+Durvalumab Arm (GSE173839, n={int(m_dop.sum())})", m_dop),
        (f"NegCtrl Arm: Paclitaxel Control Without Olaparib (GSE173839, n={int((~m_dop).sum())})", ~m_dop),
    ]:
        eval_parpi_arm("I-SPY2 GSE173839 (Olaparib + Durvalumab)", l173, c173.loc[m173, "pCR.status"].to_numpy(int),
                       mat173[m173], z173["Y_total"][m173], z173["D_shared"][m173], read_archive(z173, "K_direct")[m173], bl_psym,
                       pmlm173[m173], {k: v[m173] for k, v in ssg173.items()}, subk173[m173],
                       [("PosCtrl: Official I-SPY2 PARPi7 DRD Signature", c173.loc[m173, "PARPi7_sig."].to_numpy(float))])

    m_vel = (c987["arm"] == "Paclitaxel + ABT 888 + Carboplatin").to_numpy()
    m_vel_hrd = m_vel & ((c987["hr"] == 0).to_numpy() | (ssg987["KEGG_HR"] <= np.median(ssg987["KEGG_HR"][m_vel])))
    m_pac = (c987["arm"] == "Paclitaxel").to_numpy()
    for l987, m987 in [
        (f"Intra-HRD+ Breast (TNBC/HRD+ on Veliparib+Carboplatin, n={int(m_vel_hrd.sum())})", m_vel_hrd),
        (f"All Veliparib+Carboplatin Arm (GSE194040, n={int(m_vel.sum())})", m_vel),
        (f"NegCtrl Arm: Paclitaxel Control Without PARPi/Platinum (GSE194040, n={int(m_pac.sum())})", m_pac),
    ]:
        eval_parpi_arm("I-SPY2 GSE194040 (Veliparib + Carboplatin)", l987, c987.loc[m987, "pcr"].to_numpy(int),
                       mat987[m987], ispy_Y[m987], ispy_D[m987], ispy_E[m987], ispy_gs,
                       pmlm987[m987], {k: v[m987] for k, v in ssg987.items()}, subk987[m987],
                       [("PosCtrl: Paired LCM-RPPA Measured CHK1_S345 (GSE196093)", rppa_chk1_987[m987]),
                        ("PosCtrl: Paired LCM-RPPA Measured ATM/ATR/CHK1/CHK2 Mean", rppa_ddr4_987[m987])])

    pd.DataFrame(parpi_rows).to_csv(TBL_DIR / "TABLE_FIG3H_PARPI_CLINICAL_SENSITIVITY.tsv", sep="\t", index=False)

    # Single-agent PARPi & Platinum in HRD+ Ovarian & Breast Models (DepMap26Q1 + GDSC1/GDSC2) + CPTAC OV/BRCA Measured MS DDR Validation
    ach_list, e_dp, d_dp = [], [], []
    for coh_d in ["DepMap26Q1.Ovary_Fallopian_Tube", "DepMap26Q1.Breast"]:
        with h5py.File(resolve_archive_file(ROOT / f"01_data/03_results/atlas_v2/bulk/{coh_d}", "K_direct.h5"), "r") as hf:
            ach_list.extend([x.decode().split("|")[0].strip() for x in hf["sample_ids"][:]])
            e_dp.append(read_archive(hf, "K_direct")[:].astype(np.float32))
        with h5py.File(ROOT / f"01_data/03_results/atlas_v2/bulk/{coh_d}/D_shared.h5", "r") as hf:
            dp_gs = np.asarray([x.decode().upper() for x in hf["gene_symbols"][:]], dtype=str)
            d_dp.append(hf["D_shared"][:].astype(np.float32))
    D_ob = np.vstack(d_dp)
    ach2i = {a: i for i, a in enumerate(ach_list)}
    dm_mut = pd.read_csv(ROOT / "01_data/functional_genomics/raw/depmap_26q1/OmicsSomaticMutations.csv", usecols=["ModelID", "HugoSymbol"], low_memory=False)
    hrr_dm = set(dm_mut.loc[dm_mut["HugoSymbol"].astype(str).str.upper().isin({"BRCA1", "BRCA2", "PALB2", "RAD51C", "RAD51D", "BARD1", "BRIP1", "ATM", "ATR", "CDK12"}), "ModelID"].astype(str))
    dm_cn = pd.read_csv(ROOT / "01_data/functional_genomics/raw/depmap_26q1/OmicsCNGene.csv").drop_duplicates("ModelID").set_index("ModelID")
    ob_cn = [m for m in ach_list if m in dm_cn.index]
    scar = (np.abs(np.log2(np.maximum(dm_cn.loc[ob_cn].to_numpy(float), 0.05))) > 0.4).mean(1)
    hrd_ob = (hrr_dm | {m for m, sv in zip(ob_cn, scar) if sv >= np.median(scar)}) & set(ach_list)
    dm_meta = pd.read_csv(ROOT / "01_data/functional_genomics/raw/depmap_26q1/Model.csv").drop_duplicates("ModelID").set_index("ModelID")
    norm_cl = lambda x: "".join(ch for ch in str(x).upper() if ch.isalnum())
    cl_map = {norm_cl(v): mid for fld in ("CellLineName", "StrippedCellLineName", "CCLEName") for mid, v in dm_meta[fld].dropna().items()}

    dp_rows = []
    for ds_nm, fn_g in [("GDSC2", "GDSC2_fitted_dose_response_24Jul22.csv"), ("GDSC1", "GDSC1_fitted_dose_response_24Jul22.csv")]:
        gdf = pd.read_csv(ROOT / f"01_data/drug_response/raw/gdsc/{fn_g}")
        gdf["mid"] = gdf["CELL_LINE_NAME"].map(lambda n: cl_map.get(norm_cl(n)))
        gdf["dc"] = gdf["DRUG_NAME"].astype(str).str.lower().str.strip()
        sub_g = gdf[gdf["dc"].isin(["olaparib", "niraparib", "rucaparib", "talazoparib", "veliparib", "cisplatin", "carboplatin"]) & gdf["mid"].isin(hrd_ob)].dropna(subset=["LN_IC50"])
        for dc, grp in sub_g.groupby("dc"):
            sens = -grp.groupby("mid")["LN_IC50"].mean()
            if len(sens) < 15:
                continue
            r_ob = [ach2i[m] for m in sens.index]
            yv = sens.to_numpy(float)
            ys = (yv >= np.median(yv)).astype(int)
            for k_nm in DDR_KINASES + ["DDR_5Kinase_Mean"]:
                sv = np.nanmean(D_ob[r_ob][:, np.isin(dp_gs, DDR_KINASES)], axis=1) if k_nm == "DDR_5Kinase_Mean" else np.nanmean(D_ob[r_ob][:, dp_gs == k_nm], axis=1)
                rho, pr = stats.spearmanr(sv, yv)
                dp_rows.append({"dataset": ds_nm, "drug": dc, "n_hrd_ov_brca_models": len(yv), "feature": k_nm, "spearman_rho_potency": round(float(rho), 4), "spearman_p": float(pr), "auroc_median_potency": round(float(roc_auc_score(ys, sv)), 4)})
    pd.DataFrame(dp_rows).to_csv(TBL_DIR / "TABLE_FIG3H_HRD_OV_BRCA_SINGLE_AGENT_PARPI_PLATINUM.tsv", sep="\t", index=False)

    # CPTAC OV + BRCA Measured MS Validation on ATM, ATR, CHEK1, CHEK2, CDK2
    df_cp = pd.read_csv(CACHE_DIR / "cptac_all_meta_hotspots.tsv", sep="\t")
    cp_z = dict(np.load(CACHE_DIR / "cptac_all_v2_and_ms.npz", allow_pickle=True))
    # Strictly exclude FIT_Train tumors from CPTAC validation evaluations
    cp_heldout_mask = np.isin(df_cp["split"].astype(str), ["VAL_793", "DEV_475"])
    m_ob_cp = cp_heldout_mask & df_cp["cancer_type"].isin(["OV", "BRCA"]).to_numpy()
    cp_ms_rows = []
    for k_nm in DDR_KINASES:
        jk = h2j[k_nm]
        vp, vm, vs = cp_z["ksea_pred"][m_ob_cp, jk], cp_z["ksea_ms"][m_ob_cp, jk], cp_z["ksea_sub_mrna"][m_ob_cp, jk]
        ok = np.isfinite(vp) & np.isfinite(vm) & np.isfinite(vs)
        if ok.sum() >= 15:
            rp, pp = stats.pearsonr(vp[ok], vm[ok])
            rs, ps = stats.pearsonr(vs[ok], vm[ok])
            cp_ms_rows.append({"cohort": "CPTAC Held-Out (NonFIT) OV+BRCA Primary Tumors", "kinase": k_nm, "n_tumors": int(ok.sum()), "v2_pearson_r_vs_MS": round(float(rp), 4), "v2_p": float(pp), "substrate_mrna_ksea_r_vs_MS": round(float(rs), 4), "substrate_mrna_p": float(ps)})
    pd.DataFrame(cp_ms_rows).to_csv(TBL_DIR / "TABLE_FIG3H_CPTAC_OV_BRCA_DDR_MS_VALIDATION.tsv", sep="\t", index=False)

    print(f"[{time.time()-t0:.1f}s] === Fig. 3h Complete! ===", flush=True)
    print("\n--- TCGA-OV & TCGA-BRCA Intra-HRD+ PFS ---")
    print(df_3h_pfs[df_3h_pfs["stratum"].isin([
        "PosCtrl: HRP (HRD<42) vs HRD+ (HRD>=42)",
        "Intra-HRD+ Ovarian (HRD>=42, All n=217)",
        "Intra-HRD+ Breast (HRD>=42, All n=198)",
        "ICON7 HRD-Signature-Positive Ovarian Cancer (n=190, Platinum Backbone)",
    ])][["cohort", "stratum", "biomarker", "n", "events", "hr_per_sd", "hr_high_vs_low", "hr_hl_ci95_lo", "hr_hl_ci95_hi", "logrank_p"]].to_string(index=False), flush=True)

    print("\n--- I-SPY2 PARPi Clinical Sensitivity (GSE173839 Olaparib & GSE194040 Veliparib) ---")
    df_pp = pd.DataFrame(parpi_rows)
    print(df_pp[df_pp["stratum"].str.contains("Intra-HRD|All ")][["cohort", "stratum", "biomarker", "n_patients", "auroc_pcr", "high_pcr_pct", "low_pcr_pct", "odds_ratio", "mannwhitney_p"]].to_string(index=False), flush=True)

    print("\n--- CPTAC OV+BRCA Measured MS DDR Validation ---")
    print(pd.DataFrame(cp_ms_rows).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
