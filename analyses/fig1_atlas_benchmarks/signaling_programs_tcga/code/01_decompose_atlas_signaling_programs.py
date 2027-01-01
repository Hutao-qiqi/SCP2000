#!/usr/bin/env python3
"""Decompose uncentered kinase activity across 210,662 pan-tissue atlas units into eight orthogonal signaling programs via varimax rotation.

Evaluates rank stability across candidate ranks, checks cross-species and cross-modality conservation, orders programs by canonical anchor kinases, and projects atlas, TCGA, and JAVELIN cohorts onto matched activity, mRNA, and protein-baseline program scores for downstream clinical modeling."""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import read_archive, resolve_reference_file

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "8"

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy import stats

PKG_ROOT = Path(os.environ.get("REPRO_PKG_ROOT", Path(__file__).resolve().parents[1]))
DATA_DIR = Path(os.environ.get("REPRO_DATA_DIR", PKG_ROOT / "data"))
OUT_ROOT = Path(os.environ.get("REPRO_OUT_DIR", PKG_ROOT / "output"))
WORK_CACHE = OUT_ROOT / "_work_cache"
WORK_CACHE.mkdir(parents=True, exist_ok=True)
(OUT_ROOT / "tables").mkdir(parents=True, exist_ok=True)
ENZ_MAP_TSV = resolve_reference_file("kinase_hgnc_reference.tsv", DATA_DIR)
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))


def varimax_uncentered(Phi: np.ndarray) -> np.ndarray:
    p, k = Phi.shape
    R = np.eye(k, dtype=np.float64)
    Phi64 = Phi.astype(np.float64)
    d = 0.0
    for _ in range(100):
        d_old = d
        Lam = Phi64 @ R
        u, s, vh = np.linalg.svd(Phi64.T @ (Lam ** 3 - (1.0 / p) * Lam @ np.diag(np.diag(Lam.T @ Lam))))
        R = u @ vh
        d = float(np.sum(s))
        if d_old != 0.0 and abs(d - d_old) / d_old < 1e-8:
            break
    L = (Phi64 @ R).astype(np.float32)
    for j in range(k):
        if np.sum(L[:, j] ** 3) < 0:
            L[:, j] = -L[:, j]
    return L


def cos_match(Ha: np.ndarray, Hb: np.ndarray) -> Tuple[float, float]:
    na = np.linalg.norm(Ha, axis=1, keepdims=True) + 1e-12
    nb = np.linalg.norm(Hb, axis=1, keepdims=True) + 1e-12
    sim = np.abs((Ha / na) @ (Hb / nb).T)
    r, c = linear_sum_assignment(-sim)
    return float(sim[r, c].mean()), float(sim[r, c].min())


def nan_weighted_proj(X: np.ndarray, W_pos: np.ndarray) -> np.ndarray:
    """Uncentered float32 projection X [N, 422] @ W_pos [422, K] where columns of W_pos >= 0 sum to 1.0.
    Preserves uncentered scale and renormalizes cleanly when some mRNA genes are unmeasured (NaN)."""
    fin = np.isfinite(X)
    if fin.all():
        return (X @ W_pos).astype(np.float32)
    Xz = np.where(fin, X, 0.0).astype(np.float32)
    num = Xz @ W_pos
    den = fin.astype(np.float32) @ W_pos
    return np.where(den > 0.15, num / np.maximum(den, 1e-6), np.nan).astype(np.float32)


def cohens_d(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    va = a[np.isfinite(a)].astype(np.float64)
    vb = b[np.isfinite(b)].astype(np.float64)
    if len(va) < 5 or len(vb) < 5:
        return np.nan, np.nan
    ma, mb = va.mean(), vb.mean()
    sp = math.sqrt(((len(va) - 1) * va.var(ddof=1) + (len(vb) - 1) * vb.var(ddof=1)) / max(len(va) + len(vb) - 2, 1))
    d = (ma - mb) / max(sp, 1e-8)
    _, p = stats.mannwhitneyu(va, vb, alternative="two-sided")
    return float(d), float(p)


def identify_program_order_and_names(L8: np.ndarray, hgnc: List[str]) -> Tuple[List[int], List[Dict[str, str]]]:
    """Deterministically order the 8 orthogonal programs by canonical marker kinases and assign
    clinician-readable bilingual biological names strictly determined by actual top loaded kinases."""
    h_idx = {h: i for i, h in enumerate(hgnc)}
    specs = [
        ("SP1", "BUB1",
         "",
         "Mitotic Cell-Cycle & Checkpoint Proliferation Program",
         ", DNA  G2/M "),
        ("SP2", "ZAP70",
         "T/NK ",
         "Lymphocyte Antigen-Receptor & T/NK Cytotoxic Activation Program",
         " T/NK  B "),
        ("SP3", "CSF1R",
         ", TGF-β ",
         "Angiogenic, TGF-beta & Myeloid-Stromal Receptor Kinase Program",
         " VEGFR/TIE2 , PDGFR/TGF-β "),
        ("SP4", "EPHA1",
         "(ERBB2/EPHA1/FGFR3)",
         "Epithelial Growth Factor & Ephrin Receptor Signaling Program",
         " ERBB2/EPHA1/PTK6/FGFR3 "),
        ("SP5", "MAPK8",
         "MAPK–PI3K–AKT ",
         "Core MAPK & PI3K-AKT Growth and Survival Cascade Program",
         "ERK1/2, JNK, AKT1  GSK3B , "),
        ("SP6", "ROCK1",
         "(ROCK/PAK), Hippo ",
         "Cytoskeletal Tension, Hippo & Innate Stress Signaling Program",
         "Rho/ROCK1/PAK2 , LATS1  RIPK1/PKR "),
        ("SP7", "STK25",
         "(STK11/PINK1)",
         "Cellular Bioenergetics, STK11/PINK1 Homeostasis & PP2A Program",
         "STK11/STK25/PINK1 , MNK2 "),
        ("SP8", "BRSK2",
         "",
         "Neuronal Synaptic & Calcium/Calmodulin Kinase Lineage Program",
         " CAMK2A/B, BRSK1/2, PRKCG "),
    ]
    used = set()
    perm = []
    meta_list = []
    for code, anchor_gene, zh_name, en_name, clin_meaning in specs:
        g_row = h_idx[anchor_gene]
        scores = [L8[g_row, c] if c not in used else -1e9 for c in range(8)]
        best_c = int(np.argmax(scores))
        used.add(best_c)
        perm.append(best_c)
        meta_list.append({
            "program_id": code,
            "name_zh": zh_name,
            "name_en": en_name,
            "clinical_interpretation_zh": clin_meaning,
            "anchor_hgnc": anchor_gene,
        })
    assert len(used) == 8
    return perm, meta_list


def main() -> int:
    t0 = time.time()
    emap = pd.read_csv(ENZ_MAP_TSV, sep="\t")
    hgnc = emap["hgnc_symbol"].astype(str).tolist()
    kdir_nm = emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"].astype(str).tolist()
    dup_h = {h for h, cnt in pd.Series(hgnc).value_counts().items() if cnt > 1}
    disp_hgnc = [
        f"{hgnc[i]} (Tyr)" if bool(r.is_dual_specificity_tyr_channel) and hgnc[i] in dup_h else hgnc[i]
        for i, r in enumerate(emap.itertuples(index=False))
    ]

    meta = pd.read_parquet(DATA_DIR / "atlas_210662_units_meta.parquet")
    with h5py.File(DATA_DIR / "atlas_210662_matrices.h5", "r") as hf:
        K_direct = np.asarray(hf["Y_KSEA_422"][:], dtype=np.float32)
        mRNA_z = np.asarray(hf["mRNA_z_422"][:], dtype=np.float32)
        mRNA_q = np.asarray(hf["mRNA_q_422"][:], dtype=np.float32)
        F0_sub = np.asarray(hf["F0_sub_422"][:], dtype=np.float32)
        F0_self = np.asarray(hf["F0_self_422"][:], dtype=np.float32)

    N, M = K_direct.shape
    coh_counts = meta.groupby("cohort_id")["global_row"].transform("count").to_numpy(dtype=np.float32)
    row_sqrt_w = (1.0 / np.power(np.maximum(coh_counts, 1.0), 0.25)).astype(np.float32)
    Xw = (K_direct * row_sqrt_w[:, None]).astype(np.float32)

    # Grouped Gram matrices across 2,501 cohorts for fast exact rank stability audit
    coh_codes, coh_uniques = pd.factorize(meta["cohort_id"], sort=False)
    order = np.argsort(coh_codes, kind="mergesort")
    Xw_s = Xw[order]
    splits = np.flatnonzero(np.diff(coh_codes[order])) + 1
    chunks = np.split(Xw_s, splits)
    n_c = len(coh_uniques)
    G_flat = np.empty((n_c, 422 * 422), dtype=np.float32)
    for ci, ch in enumerate(chunks):
        G_flat[ci] = (ch.T @ ch).ravel()

    coh_to_mod = meta.drop_duplicates("cohort_id").set_index("cohort_id")["modality"].to_dict()
    G_total = G_flat.sum(axis=0, dtype=np.float64).reshape(422, 422)
    evals_tot, evecs_tot = np.linalg.eigh(G_total)
    ord_t = np.argsort(-evals_tot)
    evals_tot, evecs_tot = evals_tot[ord_t], evecs_tot[:, ord_t]

    G_unw = (K_direct.T @ K_direct).astype(np.float64)
    _, ev_u = np.linalg.eigh(G_unw)
    ev_u = ev_u[:, ::-1]

    # Modality-specific Gram matrices (Human Bulk vs Single-Cell)
    w_bulk = np.array([1.0 if coh_to_mod[cu] == "bulk" else 0.0 for cu in coh_uniques], dtype=np.float32)
    w_sc = np.array([1.0 if coh_to_mod[cu] == "single_cell" else 0.0 for cu in coh_uniques], dtype=np.float32)
    ev_bulk = np.linalg.eigh((w_bulk @ G_flat).reshape(422, 422).astype(np.float64))[1][:, ::-1]
    ev_sc = np.linalg.eigh((w_sc @ G_flat).reshape(422, 422).astype(np.float64))[1][:, ::-1]

    W_splits = np.zeros((20, n_c), dtype=np.float32)
    for rep in range(20):
        rng = np.random.default_rng(2026 + rep * 31)
        for mod_nm in ("bulk", "single_cell", "spatial", "mouse"):
            c_idx = np.array([i for i, cu in enumerate(coh_uniques) if coh_to_mod[cu] == mod_nm])
            p = rng.permutation(c_idx)
            W_splits[rep, p[: len(p) // 2]] = 1.0
    Ga_all = (W_splits @ G_flat).reshape(20, 422, 422)
    Gb_all = ((1.0 - W_splits) @ G_flat).reshape(20, 422, 422)
    eva_list = [np.linalg.eigh(Ga_all[r].astype(np.float64))[1][:, ::-1] for r in range(20)]
    evb_list = [np.linalg.eigh(Gb_all[r].astype(np.float64))[1][:, ::-1] for r in range(20)]

    rank_rows = []
    for k in (5, 6, 7, 8, 9, 10, 11, 12):
        Lf = varimax_uncentered(evecs_tot[:, :k]).T
        Lu = varimax_uncentered(ev_u[:, :k]).T
        Lb_mod = varimax_uncentered(ev_bulk[:, :k]).T
        Ls_mod = varimax_uncentered(ev_sc[:, :k]).T
        bu_m, bu_min = cos_match(Lf, Lu)
        xm_m, xm_min = cos_match(Lb_mod, Ls_mod)
        shm, shmin = [], []
        for rep in range(20):
            m, mn = cos_match(varimax_uncentered(eva_list[rep][:, :k]).T, varimax_uncentered(evb_list[rep][:, :k]).T)
            shm.append(m)
            shmin.append(mn)
        rank_rows.append({
            "rank_k": k,
            "uncentered_energy_explained": round(float(evals_tot[:k].sum() / evals_tot.sum()), 4),
            "split_half_20rep_cosine_mean": round(float(np.mean(shm)), 4),
            "split_half_20rep_cosine_sd": round(float(np.std(shm)), 4),
            "split_half_20rep_cosine_min": round(float(np.mean(shmin)), 4),
            "cohort_balanced_vs_unweighted_cosine_mean": round(bu_m, 4),
            "cohort_balanced_vs_unweighted_cosine_min": round(bu_min, 4),
            "cross_modality_bulk_vs_sc_cosine_mean": round(xm_m, 4),
        })
    pd.DataFrame(rank_rows).to_csv(OUT_ROOT / "tables/TABLE1A_ATLAS_PROGRAM_RANK_STABILITY.tsv", sep="\t", index=False)

    # Lock K = 8 programs
    L8_raw = varimax_uncentered(evecs_tot[:, :8])  # [422, 8]
    perm, prog_meta = identify_program_order_and_names(L8_raw, hgnc)
    L8 = L8_raw[:, perm].astype(np.float32)  # [422, 8] ordered SP1..SP8

    # Non-negative normalized core-kinase weight matrix W8_pos [422, 8] (loadings >= 0.08, sum=1 per column)
    W8_pos = np.where(L8 >= 0.08, L8, 0.0).astype(np.float32)
    W8_pos = (W8_pos / np.maximum(W8_pos.sum(axis=0, keepdims=True), 1e-8)).astype(np.float32)

    # Compute uncentered float32 scores on ALL 210,662 units for K_direct, mRNA_z, mRNA_q, F0_sub, F0_self
    S_KDIR = nan_weighted_proj(K_direct, W8_pos)
    S_KDIR_orth = (K_direct @ L8).astype(np.float32)
    S_mRNA_z = nan_weighted_proj(mRNA_z, W8_pos)
    S_mRNA_q = nan_weighted_proj(mRNA_q, W8_pos)
    S_F0_sub = nan_weighted_proj(F0_sub, W8_pos)
    S_F0_self = nan_weighted_proj(F0_self, W8_pos)

    # Batch-artifact & biological conservation profiling for each of SP1..SP8
    sc_ref_mask = (meta["cohort_id"] == "SC_REFERENCE_STATE_LIBRARY_14936").to_numpy()
    sc_cts = meta.loc[sc_ref_mask, "cell_type_or_state"].to_numpy(dtype=str)
    gtex_mask = ((meta["modality"] == "bulk") & meta["cohort_id"].str.startswith("GTEx.") & (~meta["cohort_id"].str.contains("ALL_ORGANS"))).to_numpy()
    gtex_orgs = meta.loc[gtex_mask, "cohort_id"].str.slice(5).to_numpy(dtype=str)
    mouse_mask = (meta["modality"] == "mouse").to_numpy()
    mouse_cohs = meta.loc[mouse_mask, "cohort_id"].to_numpy(dtype=str)
    spatial_mask = (meta["modality"] == "spatial").to_numpy()

    # Cohort share / entropy across all 2,501 cohorts (using positive activation energy S_pos^2)
    df_sq = pd.DataFrame(S_KDIR ** 2, columns=[f"SP{j+1}" for j in range(8)])
    coh_energy = df_sq.groupby(meta["cohort_id"]).sum()
    coh_prob = (coh_energy / coh_energy.sum(axis=0)).to_numpy(dtype=np.float64)
    eff_cohorts = np.exp(-np.sum(np.where(coh_prob > 1e-15, coh_prob * np.log(coh_prob), 0.0), axis=0))
    max_coh_share = coh_prob.max(axis=0)

    # Cross-species mouse-human organ correlation on matched organs (Brain, Spleen, Lung, Liver, Heart, Skeletal Muscle, Kidney, Skin, Colon/Intestine, Adipose)
    organ_pairs = [
        ("Brain", "Brain_", "TMS.Brain"),
        ("Spleen", "Spleen", "TMS.Spleen"),
        ("Lung", "Lung", "TMS.Lung"),
        ("Liver", "Liver", "TMS.Liver"),
        ("Heart", "Heart_Left_Ventricle", "TMS.Heart"),
        ("Skeletal_Muscle", "Muscle_Skeletal", "TMS.Limb_Muscle"),
        ("Kidney", "Kidney_Cortex", "TMS.Kidney"),
        ("Skin", "Skin_Sun_Exposed_Lower_leg", "TMS.Skin"),
        ("Small_Intestine", "Small_Intestine_Terminal_Ileum", "TMS.Small_Intestine"),
        ("Adipose", "Adipose_Subcutaneous", "TMS.SCAT"),
        ("Pancreas", "Pancreas", "TMS.Pancreas"),
    ]
    hu_org_mat, mo_org_mat, valid_org_names = [], [], []
    for onm, g_pat, m_cid in organ_pairs:
        hm = np.char.startswith(gtex_orgs, g_pat) if g_pat.endswith("_") else (gtex_orgs == g_pat)
        mm = mouse_cohs == m_cid
        if hm.sum() >= 5 and mm.sum() >= 3:
            hu_org_mat.append(S_KDIR[gtex_mask][hm].mean(axis=0))
            mo_org_mat.append(S_KDIR[mouse_mask][mm].mean(axis=0))
            valid_org_names.append(onm)
    hu_org_arr = np.vstack(hu_org_mat)  # [n_org, 8]
    mo_org_arr = np.vstack(mo_org_mat)  # [n_org, 8]

    summary_rows = []
    loading_rows = []
    for j in range(8):
        pm = prog_meta[j]
        pid = pm["program_id"]
        top_idx = np.argsort(-L8[:, j])
        core_idx = [int(i) for i in top_idx if L8[i, j] >= 0.08]
        top12_hgnc = [disp_hgnc[i] for i in core_idx[:12]]

        for rank_i, enz_i in enumerate(top_idx):
            loading_rows.append({
                "program_id": pid,
                "program_name_zh": pm["name_zh"],
                "program_name_en": pm["name_en"],
                "rank_in_program": rank_i + 1,
                "hgnc_symbol": hgnc[enz_i],
                "display_kinase": disp_hgnc[enz_i],
                "orthogonal_loading": round(float(L8[enz_i, j]), 5),
                "positive_core_weight": round(float(W8_pos[enz_i, j]), 5),
                "in_positive_core": bool(W8_pos[enz_i, j] > 0),
            })

        # Top GTEx organ
        gt_ser = pd.Series(S_KDIR[gtex_mask, j]).groupby(gtex_orgs).mean().sort_values(ascending=False)
        top_gt_org = str(gt_ser.index[0])
        d_gt, p_gt = cohens_d(S_KDIR[gtex_mask, j][gtex_orgs == top_gt_org], S_KDIR[gtex_mask, j][gtex_orgs != top_gt_org])

        # Top SC cell type (among cell types with >= 30 states)
        sc_ser_cnt = pd.Series(sc_cts).value_counts()
        keep_ct = set(sc_ser_cnt[sc_ser_cnt >= 30].index)
        sc_valid = np.array([c in keep_ct for c in sc_cts], dtype=bool)
        sc_ser = pd.Series(S_KDIR[sc_ref_mask, j][sc_valid]).groupby(sc_cts[sc_valid]).mean().sort_values(ascending=False)
        top_sc_ct = str(sc_ser.index[0])
        d_sc, p_sc = cohens_d(S_KDIR[sc_ref_mask, j][sc_cts == top_sc_ct], S_KDIR[sc_ref_mask, j][sc_cts != top_sc_ct])

        # Top Mouse cohort (among mouse cohorts with >= 5 units matching cohens_d sample floor)
        mo_cnt = pd.Series(mouse_cohs).value_counts()
        keep_mo = set(mo_cnt[mo_cnt >= 5].index)
        mo_valid = np.array([c in keep_mo for c in mouse_cohs], dtype=bool)
        mo_ser = pd.Series(S_KDIR[mouse_mask, j][mo_valid]).groupby(mouse_cohs[mo_valid]).mean().sort_values(ascending=False)
        top_mo_coh = str(mo_ser.index[0])
        d_mo, p_mo = cohens_d(S_KDIR[mouse_mask, j][mouse_cohs == top_mo_coh], S_KDIR[mouse_mask, j][mouse_cohs != top_mo_coh])

        # Cross-species Pearson r across matched human GTEx and mouse TMS organs
        r_hu_mo, p_hu_mo = stats.pearsonr(hu_org_arr[:, j], mo_org_arr[:, j])

        r_orth_pos = float(np.corrcoef(S_KDIR_orth[:, j], S_KDIR[:, j])[0, 1])
        ok_m = np.isfinite(S_mRNA_z[:, j])
        r_e_mrna = float(np.corrcoef(S_KDIR[ok_m, j], S_mRNA_z[ok_m, j])[0, 1])
        r_e_f0 = float(np.corrcoef(S_KDIR[:, j], S_F0_sub[:, j])[0, 1])

        summary_rows.append({
            "program_id": pid,
            "program_name_zh": pm["name_zh"],
            "program_name_en": pm["name_en"],
            "clinical_interpretation_zh": pm["clinical_interpretation_zh"],
            "n_core_kinases": len(core_idx),
            "top_12_kinases_hgnc": ", ".join(top12_hgnc),
            "score_mean_210662": round(float(np.mean(S_KDIR[:, j])), 4),
            "score_sd_210662": round(float(np.std(S_KDIR[:, j])), 4),
            "r_orth_vs_pos_core": round(r_orth_pos, 4),
            "r_with_matched_mRNA": round(r_e_mrna, 4),
            "r_with_matched_F0": round(r_e_f0, 4),
            "effective_cohorts_shannon": round(float(eff_cohorts[j]), 1),
            "max_single_cohort_energy_share": round(float(max_coh_share[j]), 4),
            "top_human_gtex_organ": f"{top_gt_org} (d={d_gt:.2f}, p={p_gt:.2e})",
            "top_single_cell_state": f"{top_sc_ct} (d={d_sc:.2f}, p={p_sc:.2e})",
            "top_mouse_cohort": f"{top_mo_coh} (d={d_mo:.2f}, p={p_mo:.2e})",
            "human_mouse_matched_organ_r": round(float(r_hu_mo), 4),
            "human_mouse_matched_organ_p": float(p_hu_mo),
        })

    df_prog_sum = pd.DataFrame(summary_rows)
    df_prog_sum.to_csv(OUT_ROOT / "tables/TABLE1B_ATLAS_8_SIGNALING_PROGRAMS_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(loading_rows).to_csv(OUT_ROOT / "tables/TABLE1C_ATLAS_PROGRAM_KINASE_LOADINGS_422X8.tsv", sep="\t", index=False)

    # Save Human-Mouse matched organ matrix for Fig 1 plotting
    hm_rows = []
    for oi, onm in enumerate(valid_org_names):
        for j in range(8):
            hm_rows.append({
                "organ": onm,
                "program_id": f"SP{j+1}",
                "program_name_en": prog_meta[j]["name_en"],
                "human_gtex_mean": round(float(hu_org_arr[oi, j]), 5),
                "mouse_tms_mean": round(float(mo_org_arr[oi, j]), 5),
            })
    pd.DataFrame(hm_rows).to_csv(OUT_ROOT / "tables/TABLE1D_HUMAN_MOUSE_ORGAN_CONSERVATION.tsv", sep="\t", index=False)

    # Also project JAVELIN 726 patients (bulk, malignant, tnk) onto the exact locked W8_pos & L8!
    with h5py.File(DATA_DIR / "javelin_v2_decoded.h5", "r") as hj:
        jav_E_bulk = np.asarray(read_archive(hj, "P_pathway")[:], dtype=np.float32)
        jav_mrna_bulk = np.asarray(hj["mrna_z_422"][:], dtype=np.float32)
        jav_F0_33k = np.asarray(hj["F0"][:], dtype=np.float32)
        jav_E_mal = np.asarray(read_archive(hj, "compartment_malignant/P_pathway")[:], dtype=np.float32)
        jav_E_tnk = np.asarray(read_archive(hj, "compartment_tnk/P_pathway")[:], dtype=np.float32)
        jav_mrna_mal = np.asarray(hj["compartment_malignant/mrna_z_422"][:], dtype=np.float32)
        jav_mrna_tnk = np.asarray(hj["compartment_tnk/mrna_z_422"][:], dtype=np.float32)
    f0_meta = np.load(DATA_DIR / "f0_site_metadata_33101.npz", allow_pickle=False)
    s_keys = f0_meta["site_keys"].astype(str)
    s_genes = f0_meta["gene_symbols"].astype(str)
    from f0_projection_helper import build_f0_projection_matrices_local
    P_sub_33k, P_self_33k, _ = build_f0_projection_matrices_local(emap, s_keys, s_genes, DATA_DIR)
    jav_F0_sub_422 = (jav_F0_33k @ P_sub_33k).astype(np.float32)

    jav_S_E_bulk = nan_weighted_proj(jav_E_bulk, W8_pos)
    jav_S_mRNA_bulk = nan_weighted_proj(jav_mrna_bulk, W8_pos)
    jav_S_F0_bulk = nan_weighted_proj(jav_F0_sub_422, W8_pos)
    jav_S_E_mal = nan_weighted_proj(jav_E_mal, W8_pos)
    jav_S_E_tnk = nan_weighted_proj(jav_E_tnk, W8_pos)
    jav_S_mRNA_mal = nan_weighted_proj(jav_mrna_mal, W8_pos)
    jav_S_mRNA_tnk = nan_weighted_proj(jav_mrna_tnk, W8_pos)

    dt_str = h5py.string_dtype("utf-8")
    with h5py.File(WORK_CACHE / "atlas_and_clinical_program_scores.h5", "w") as ho:
        ho.create_dataset("program_ids", data=np.asarray([m["program_id"] for m in prog_meta], dtype=object), dtype=dt_str)
        ho.create_dataset("program_names_zh", data=np.asarray([m["name_zh"] for m in prog_meta], dtype=object), dtype=dt_str)
        ho.create_dataset("program_names_en", data=np.asarray([m["name_en"] for m in prog_meta], dtype=object), dtype=dt_str)
        ho.create_dataset("L8_orthogonal", data=L8, dtype=np.float32)
        ho.create_dataset("W8_positive_core", data=W8_pos, dtype=np.float32)
        ho.create_dataset("atlas_S_KDIR", data=S_KDIR, dtype=np.float32)
        ho.create_dataset("atlas_S_KDIR_orth", data=S_KDIR_orth, dtype=np.float32)
        ho.create_dataset("atlas_S_mRNA_z", data=S_mRNA_z, dtype=np.float32)
        ho.create_dataset("atlas_S_mRNA_q", data=S_mRNA_q, dtype=np.float32)
        ho.create_dataset("atlas_S_F0_sub", data=S_F0_sub, dtype=np.float32)
        ho.create_dataset("atlas_S_F0_self", data=S_F0_self, dtype=np.float32)
        ho.create_dataset("javelin_F0_sub_422", data=jav_F0_sub_422, dtype=np.float32)
        ho.create_dataset("javelin_S_KDIR_bulk", data=jav_S_E_bulk, dtype=np.float32)
        ho.create_dataset("javelin_S_mRNA_bulk", data=jav_S_mRNA_bulk, dtype=np.float32)
        ho.create_dataset("javelin_S_F0_bulk", data=jav_S_F0_bulk, dtype=np.float32)
        ho.create_dataset("javelin_S_KDIR_malignant", data=jav_S_E_mal, dtype=np.float32)
        ho.create_dataset("javelin_S_KDIR_tnk", data=jav_S_E_tnk, dtype=np.float32)
        ho.create_dataset("javelin_S_mRNA_malignant", data=jav_S_mRNA_mal, dtype=np.float32)
        ho.create_dataset("javelin_S_mRNA_tnk", data=jav_S_mRNA_tnk, dtype=np.float32)

    print(df_prog_sum.to_string(index=False), flush=True)
    print(f"\n[Step3 Final] Completed in {time.time()-t0:.2f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
