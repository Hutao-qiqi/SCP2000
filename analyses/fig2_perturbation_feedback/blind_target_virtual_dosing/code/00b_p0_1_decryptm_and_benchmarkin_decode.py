#!/usr/bin/env python3
"""Evaluate the frozen SCP2000 ensemble on decryptM dose-response phosphoproteomics and benchmarKIN kinase-perturbation benchmarks.

Maps cell-line transcriptomes without within-cohort centering, encodes drug-target profiles, and computes parent-weighted regression, dose-response potency, and ranking metrics against locked baselines to quantify perturbation response prediction and out-of-distribution generalization across kinase inhibitors."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
from pathlib import Path
import re
import sys
import time
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import v2_bundle_helper as H
from shared_program.phase21_upgrades import _parse_decryptm_modified_peptide_sites
from shared_program.phase22_post_backbone import encode_drug_target_vector
from shared_program.phase24_sc_drug_and_rtk import (
    build_official_hgnc_to_enzyme_index,
    encode_universal_signor_drug_vector,
    resolve_primary_binding_targets,
)
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_phase22_23_unified_pipeline import predict_unified_seed


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    return float(roc_auc_score(y, s))


def _fit_ridge_parent_weighted(L: np.ndarray, y: np.ndarray, par: np.ndarray, ridge: float = 0.05) -> np.ndarray:
    _, inv, cnt = np.unique(par, return_inverse=True, return_counts=True)
    w = 1.0 / np.maximum(cnt[inv], 1)
    w /= w.sum()
    sc = np.sqrt(w @ (L ** 2)).clip(1e-8)
    x = L / sc
    return np.linalg.solve(x.T @ (w[:, None] * x) + ridge * np.eye(L.shape[1]), x.T @ (w * y)) / sc


def _parent_r2_pcc(pred: np.ndarray, tgt: np.ndarray, par: np.ndarray) -> Tuple[float, float]:
    ok = np.isfinite(pred) & np.isfinite(tgt)
    if ok.sum() < 10:
        return float("nan"), float("nan")
    p, y, pr = pred[ok], tgt[ok], par[ok]
    _, inv, cnt = np.unique(pr, return_inverse=True, return_counts=True)
    w = 1.0 / np.maximum(cnt[inv], 1)
    den = float(np.sum(w * (y ** 2)))
    r2 = float(1.0 - np.sum(w * ((p - y) ** 2)) / max(den, 1e-12))
    pcc = float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 1e-8 and np.std(y) > 1e-8 else float("nan")
    return r2, pcc


def _load_cell_line_rna_projector(ws: Path, ds: Any, proj: Any) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Map cell line names (including held lines A431, A549, BT-474, plus pool lines) to (rz, priors, dp)."""
    s4d_mod = G4._load_mod("_s4d_dec", G4.AGY_STEP4D)
    with h5py.File(s4d_mod.RNA_H5, "r") as rf:
        dm_mids = [str(x) for x in rf["sample_id"].asstr()[:]]
        dm_q = rf["rna_reference_quantile"][:].astype(np.float32)
    mid_to_row = {m: i for i, m in enumerate(dm_mids)}

    dedup_df = pd.read_csv(ws / "experiments/atlas/v2_m1_input_bindings_20261123/CCLE_DEDUP.tsv", sep="\t")
    name_to_mid: Dict[str, str] = {}
    for _, r in dedup_df.iterrows():
        mid = str(r["ModelID"]).strip()
        sn = re.sub(r"[^A-Z0-9]", "", str(r["StrippedCellLineName"]).upper())
        if mid.startswith("ACH-") and sn and mid in mid_to_row:
            name_to_mid.setdefault(sn, mid)
    for fn in ("POOL197_MODELID_MAP.tsv", "HELD45_MODELID_MAP.tsv"):
        fp = ws / "experiments/atlas/v2_m1_input_bindings_20261123" / fn
        if fp.is_file():
            dfm = pd.read_csv(fp, sep="\t")
            col_n = "canonical_name" if "canonical_name" in dfm.columns else dfm.columns[1]
            for _, r in dfm.iterrows():
                mid = str(r["ModelID"]).strip()
                cn = re.sub(r"[^A-Z0-9]", "", str(r[col_n]).upper())
                if mid.startswith("ACH-") and cn and mid in mid_to_row:
                    name_to_mid.setdefault(cn, mid)

    if Path(s4d_mod.MODEL_CSV).is_file():
        mdf = pd.read_csv(s4d_mod.MODEL_CSV, low_memory=False)
        for _, r in mdf.iterrows():
            mid = str(r.get("ModelID", "")).strip()
            if mid not in mid_to_row:
                continue
            for col in ("CellLineName", "StrippedCellLineName"):
                val = str(r.get(col, "")).strip()
                if val and val != "nan":
                    name_to_mid.setdefault(re.sub(r"[^A-Z0-9]", "", val.upper()), mid)

    aliases = {"HELA013": "HELA", "BT474": "BT474", "MDAMB175VII": "MDAMB175VII"}
    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    needed = ["A431", "A549", "BT474", "HELA", "K562", "KYSE520", "MDAMB175VII", "PC9", "SKBR3", "RPMI8226", "ARH77", "RAMOS", "SUDHL4"]
    rows_q, lines_ok = [], []
    for cl in needed:
        cl_k = aliases.get(cl, cl)
        mid = name_to_mid.get(cl_k)
        if mid and mid in mid_to_row:
            rows_q.append(dm_q[mid_to_row[mid]])
            lines_ok.append(cl)
    if rows_q:
        q_mat = np.stack(rows_q, axis=0)
        rz_mat = proj.quantile_to_fit_z(q_mat, within_cohort_center=False)
        gids = np.array([1950 + i for i in range(len(lines_ok))], dtype=np.int64)
        pri_mat, dp_mat = proj.build_priors_and_dp(rz_mat, gids)
        for i, cl in enumerate(lines_ok):
            out[cl] = (rz_mat[i:i+1], pri_mat[i:i+1], dp_mat[i:i+1])
    return out


def eval_decryptm_pinned_e2(ws: Path, bundle: Mapping[str, Any], ds: Any, out_dir: Path) -> pd.DataFrame:
    """Part 1A: Exact pinned_e2 held-out parent protocol using FIT-locked v2 bases (zero VAL leakage)."""
    e2_dir = ws / "experiments/bulk/pr315_full_formal_dev_20261119/results/decryptm_verified/pinned_e2"
    if str(e2_dir) not in sys.path:
        sys.path.insert(0, str(e2_dir))
    try:
        import perturbation_teacher_axes as PTA
        import teacher_site_handoff as TSH
    except ImportError as exc:
        raise RuntimeError(
            "Tier-2 teacher perturbation baseline helpers (`perturbation_teacher_axes`, `teacher_site_handoff`) "
            "require SCP2000_INTERMEDIATES_ROOT; see data/SOURCE_DATA_MANIFEST.tsv."
        ) from exc

    with np.load(PTA.FIT_PATH, allow_pickle=False) as z:
        dkeys = z["train_site_keys"].astype(str)
    held, dpar = PTA.roles(dkeys)
    sc_idx = pd.Index(ds.scored_site_keys).get_indexer(dkeys)
    dcommon = sc_idx >= 0

    bm = bundle["benchmarkin_fit_bases"]
    bases = {
        "F0_fit_r24": bm["F0_basis_r24"],
        "v2_fit_r24": bm["v2_D_basis_r24"],
        "v2_fit_r48": bm["v2_D_basis_r48"],
        "v2_fit_r64": bm["v2_D_basis_r64"],
    }
    v1_g_p = ws / "experiments/bulk/unified_kinase_benchmark_20261120/v1_guard/server_only/v1_guard_ensemble_VAL.npy"
    val_f_p = ws / "experiments/paper_materials_20261116/baselines_v4split/eval/val_F.npy"
    axes_p = ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json"
    v1_basis_dkeys = None
    if v1_g_p.is_file() and val_f_p.is_file() and axes_p.is_file():
        akeys = np.asarray(json.loads(axes_p.read_text())["site_keys"], str)
        d_v1 = np.load(v1_g_p).astype(np.float64) - np.load(val_f_p).astype(np.float64)
        d_v1 -= d_v1.mean(0)
        _, _, vt_v1 = np.linalg.svd(d_v1, full_matrices=False)
        ax_pos = pd.Index(akeys).get_indexer(dkeys)
        v1_common = ax_pos >= 0
        v1_basis_dkeys = np.full((len(dkeys), 24), np.nan)
        v1_basis_dkeys[v1_common] = vt_v1[:24].T[ax_pos[v1_common]]

    contrasts, _ = TSH.select_contrasts()
    rows = []
    for axis, c in zip(TSH.AXES, contrasts):
        for mname, B_sc in bases.items():
            L = np.full((len(dkeys), B_sc.shape[1]), np.nan)
            L[dcommon] = B_sc[sc_idx[dcommon]]
            w, idx, tgt, nfit = TSH.project_contrast(c, dkeys, held, dpar, L, dcommon)
            pred = L[idx] @ w
            tpar = dpar[idx]
            groups, cl = np.unique(tpar, return_inverse=True)
            pw = PTA.parent_weights(tpar)
            energy = np.bincount(cl, weights=pw * tgt ** 2)
            sq = np.bincount(cl, weights=pw * (pred - tgt) ** 2)
            dr = np.random.default_rng(42).integers(len(groups), size=(1000, len(groups)))
            boot_r2 = 1.0 - sq[dr].sum(1) / energy[dr].sum(1)
            ev = PTA.evaluate_pair(pred, tgt, tpar)
            rows.append({
                "axis": axis, "contrast": c.name, "model": mname,
                "held_sites": int(len(idx)), "held_parents": int(len(groups)), "fit_parents": int(nfit),
                "response_r2": float(ev["response_r2"]),
                "ci95_lo": float(np.percentile(boot_r2, 2.5)),
                "ci95_hi": float(np.percentile(boot_r2, 97.5)),
                "pcc": float(ev["pcc"]), "sign_accuracy": float(ev["sign_accuracy"]),
            })
        if v1_basis_dkeys is not None:
            v1_c = np.isfinite(v1_basis_dkeys).all(axis=1)
            w, idx, tgt, nfit = TSH.project_contrast(c, dkeys, held, dpar, v1_basis_dkeys, v1_c)
            pred = v1_basis_dkeys[idx] @ w
            tpar = dpar[idx]
            groups, cl = np.unique(tpar, return_inverse=True)
            pw = PTA.parent_weights(tpar)
            energy = np.bincount(cl, weights=pw * tgt ** 2)
            sq = np.bincount(cl, weights=pw * (pred - tgt) ** 2)
            dr = np.random.default_rng(42).integers(len(groups), size=(1000, len(groups)))
            boot_r2 = 1.0 - sq[dr].sum(1) / energy[dr].sum(1)
            ev = PTA.evaluate_pair(pred, tgt, tpar)
            rows.append({
                "axis": axis, "contrast": c.name, "model": "v1_guard_val_r24",
                "held_sites": int(len(idx)), "held_parents": int(len(groups)), "fit_parents": int(nfit),
                "response_r2": float(ev["response_r2"]),
                "ci95_lo": float(np.percentile(boot_r2, 2.5)),
                "ci95_hi": float(np.percentile(boot_r2, 97.5)),
                "pcc": float(ev["pcc"]), "sign_accuracy": float(ev["sign_accuracy"]),
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "DECRYPTM_PINNED_E2_HELD_PARENTS.tsv", sep="\t", index=False)
    return df


@torch.no_grad()
def eval_decryptm_per_drug_pec50(
    ws: Path,
    bundle: Mapping[str, Any],
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: Any,
    proj: Any,
    out_dir: Path,
) -> pd.DataFrame:
    """Part 1B: Full PXD037285 per-drug dose-response (pEC50 & down-regulated vs non-inhibited AUROC/AUPRC/R2) on held-out parents."""
    pool_df = pd.read_csv(ws / "experiments/bulk/stage2c_data_pack_20261120/pool/DECRYPTM_POOL.tsv", sep="\t")
    uniprot_path = ws / "reference/uniprot_reviewed_human.tsv"
    acc_to_seq: Dict[str, str] = {}
    for r in csv.DictReader(uniprot_path.open("r", encoding="utf-8"), delimiter="\t"):
        acc = str(r.get("Entry", "")).strip()
        seq = str(r.get("Sequence", "")).strip()
        if acc and seq:
            acc_to_seq[acc] = seq

    scored_keys = list(ds.scored_site_keys)
    scored_lookup = {k: i for i, k in enumerate(scored_keys)}
    scored_pids = ds.catalogue_parent_ids[ds.scored_site_indices]
    fit_obs_parents = set(int(scored_pids[c]) for c in np.flatnonzero(ds.fit_mask.sum(axis=0) >= 20))
    cl_rna = _load_cell_line_rna_projector(ws, ds, proj)

    enzyme_names = list(bundle["enzyme_names_422"])
    signor_graph = bundle.get("signor_graph")
    bm = bundle["benchmarkin_fit_bases"]
    b_v2_64 = bm["v2_D_basis_r64"].astype(np.float64)
    b_v2_24 = bm["v2_D_basis_r24"].astype(np.float64)
    b_f0_24 = bm["F0_basis_r24"].astype(np.float64)

    cl_steady: Dict[str, List[Dict[str, Any]]] = {}
    for cl_idx, (cl, (rz, pri, dp)) in enumerate(cl_rna.items()):
        f0_z = np.zeros((1, len(scored_keys)), dtype=np.float32)
        gid = np.array([1950 + cl_idx], dtype=np.int64)
        cl_steady[cl] = [
            predict_unified_seed(
                ps, ds, rz, pri, dp, f0_z, gid,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )
            for ps in p22_seeds
        ]

    def _predict_drug_delta(cl_key: str, drug_name: str, doses_nM: Sequence[float], time_min: float) -> np.ndarray:
        kv_np, _ = (
            encode_universal_signor_drug_vector(drug_name, enzyme_names, signor_graph)
            if signor_graph is not None
            else (encode_drug_target_vector(drug_name, enzyme_names), "direct")
        )
        kv_t = torch.from_numpy(kv_np[None, :]).float()
        t_hr = max(time_min / 60.0, 0.125)
        log2_t = torch.tensor([[math.log2(t_hr)]], dtype=torch.float32)
        outs_dose = []
        for d_nm in doses_nM:
            d_val = (math.log10(max(float(d_nm), 1e-3)) - 2.0) / 1.5
            ld_t = torch.tensor([[d_val]], dtype=torch.float32)
            seed_deltas = []
            for si, ps in enumerate(p22_seeds):
                dh = ps["drug_head"]
                dev = next(dh.parameters()).device
                if cl_key in cl_steady:
                    st_out = cl_steady[cl_key][si]
                    u_st = torch.from_numpy(st_out["Usteady"]).to(dev)
                    c_lin = torch.from_numpy(st_out["c_lineage"]).to(dev)
                else:
                    u_st = torch.zeros((1, 64), device=dev)
                    c_lin = torch.zeros((1, 256), device=dev)
                d_pred, _ = dh(
                    u_st, c_lin, kv_t.to(dev), ld_t.to(dev), ps["base_sb"]["static_sc"],
                    log_time=log2_t.to(dev), has_post_rna=torch.zeros((1, 1), device=dev),
                )
                seed_deltas.append(d_pred.detach().cpu().numpy()[0])
            outs_dose.append(np.mean(seed_deltas, axis=0))
        return np.stack(outs_dose, axis=0)

    exp_records: List[Dict[str, Any]] = []
    for curves_rel, grp_c in pool_df.groupby("curves_file"):
        c_path = ws / "01_data/phospho_perturbation/raw/PXD037285" / str(curves_rel)
        if not c_path.is_file():
            continue
        exp_to_meta = {str(r["experiment"]).strip(): r for _, r in grp_c.iterrows()}
        want_cols = {"Experiment", "Sequence", "Modified sequence", "Leading proteins", "Regulation", "pEC50", "Curve effect size", "R2"}
        for k in range(1, 12):
            want_cols.add(f"TMT Channel Ratio {k}")
        cdf = pd.read_csv(c_path, sep="\t", usecols=lambda c: c in want_cols, low_memory=False)
        cdf = cdf[cdf["Experiment"].astype(str).isin(exp_to_meta.keys())]
        if len(cdf) == 0:
            continue
        rat_cols = [f"TMT Channel Ratio {k}" for k in range(1, 12) if f"TMT Channel Ratio {k}" in cdf.columns]

        for exp_id, edf in cdf.groupby("Experiment"):
            meta_r = exp_to_meta[str(exp_id)]
            drug = str(meta_r["drug"]).strip()
            cl_raw = str(meta_r["cell_line"]).strip()
            cl_norm = re.sub(r"[^A-Z0-9]", "", cl_raw.upper())
            pool_status = str(meta_r["pool_status"]).strip()

            drug_tag_map = {"BORTEZOMIB": "BTZ", "CARFILZOMIB": "CFZ"}
            want_tag = drug_tag_map.get(drug.upper(), "")
            parsed_doses = []
            for tok in str(meta_r["doses_nM"]).split(";"):
                m_d = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\(([^)]+)\))?", tok.strip())
                if not m_d:
                    continue
                dv = float(m_d.group(1))
                tg = (m_d.group(2) or "").strip().upper()
                if dv > 0 and (not want_tag or not tg or tg == want_tag):
                    parsed_doses.append(dv)
            doses_nz = sorted(parsed_doses)
            if not doses_nz:
                continue
            rat_mat = edf[rat_cols].to_numpy(dtype=np.float64)
            with np.errstate(all="ignore"):
                med_rat = np.nanmedian(rat_mat, axis=0)
            valid_ch = np.flatnonzero(np.isfinite(med_rat) & (med_rat > 0))
            dmso_ch = np.flatnonzero(np.isfinite(med_rat) & (np.abs(med_rat - 1.0) < 1e-4))
            dose_ch = [int(c) for c in valid_ch.tolist() if c not in set(dmso_ch.tolist())]
            if not dose_ch:
                continue
            is_asc = len(dmso_ch) > 0 and int(dmso_ch[0]) == int(valid_ch[0])
            ord_doses = doses_nz if is_asc else list(reversed(doses_nz))
            if len(ord_doses) < len(dose_ch):
                ord_doses = ord_doses + [ord_doses[-1]] * (len(dose_ch) - len(ord_doses))
            hi_pos = int(np.argmax(ord_doses[:len(dose_ch)]))
            hi_ch = dose_ch[hi_pos]

            site_agg: Dict[int, Dict[str, Any]] = {}
            regs = edf["Regulation"].astype(str).str.lower().tolist()
            pecs = pd.to_numeric(edf["pEC50"], errors="coerce").to_numpy(dtype=np.float64)
            effs = pd.to_numeric(edf["Curve effect size"], errors="coerce").to_numpy(dtype=np.float64)
            hi_rats = rat_mat[:, hi_ch]

            for r_i, (mseq, pseq, lprot) in enumerate(zip(edf["Modified sequence"], edf["Sequence"], edf["Leading proteins"])):
                skeys = _parse_decryptm_modified_peptide_sites(str(mseq), str(pseq), str(lprot), acc_to_seq)
                hits = [scored_lookup[k] for k in skeys if k in scored_lookup]
                if not hits:
                    continue
                rv = hi_rats[r_i]
                lfc = float(np.clip(math.log2(rv), -5.0, 5.0)) if (np.isfinite(rv) and rv > 0.03) else float("nan")
                is_down = regs[r_i] == "down"
                pec = float(pecs[r_i]) if np.isfinite(pecs[r_i]) else float("nan")
                eff = float(effs[r_i]) if np.isfinite(effs[r_i]) else float("nan")
                for si in hits:
                    d_ent = site_agg.setdefault(si, {"lfc": [], "down": 0, "n": 0, "pec": [], "eff": []})
                    d_ent["n"] += 1
                    if is_down:
                        d_ent["down"] += 1
                    if np.isfinite(lfc):
                        d_ent["lfc"].append(lfc)
                    if np.isfinite(pec):
                        d_ent["pec"].append(pec)
                    if np.isfinite(eff):
                        d_ent["eff"].append(eff)

            sc_arr = np.array(sorted(site_agg.keys()), dtype=np.int64)
            if len(sc_arr) < 100:
                continue
            y_lfc = np.array([np.nanmean(site_agg[s]["lfc"]) if site_agg[s]["lfc"] else np.nan for s in sc_arr], dtype=np.float64)
            y_down = np.array([site_agg[s]["down"] > 0 for s in sc_arr], dtype=bool)
            y_pec = np.array([np.nanmean(site_agg[s]["pec"]) if site_agg[s]["pec"] else np.nan for s in sc_arr], dtype=np.float64)
            pars = scored_pids[sc_arr]
            is_unseen_parent = np.array([int(p) not in fit_obs_parents for p in pars], dtype=bool)

            t_min = 60.0
            t_str = str(meta_r.get("time", "60min"))
            m_tm = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*min", t_str, re.I)
            m_th = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*h", t_str, re.I)
            if m_tm:
                t_min = float(m_tm.group(1))
            elif m_th:
                t_min = float(m_th.group(1)) * 60.0
            d_grid = sorted(set([1.0, 10.0, 100.0, 1000.0, 10000.0, float(max(ord_doses))]))
            pred_doses = _predict_drug_delta(cl_norm, drug, d_grid, t_min)[:, sc_arr]
            pred_hi = pred_doses[-1]
            abs_d = np.abs(pred_doses)
            half_d = 0.5 * abs_d[-1]
            pred_pec50 = np.full(len(sc_arr), np.nan, dtype=np.float64)
            log_molar_grid = np.log10(np.array(d_grid, dtype=np.float64) * 1e-9)
            for j in range(len(sc_arr)):
                if abs_d[-1, j] > 1e-4:
                    idx_cross = min(max(int(np.searchsorted(abs_d[:, j], half_d[j])), 0), len(d_grid) - 1)
                    pred_pec50[j] = -log_molar_grid[idx_cross]

            ok_y = np.isfinite(y_lfc)
            folds = np.array([zlib.crc32(str(int(p)).encode()) % 5 for p in pars])
            pred_r64 = np.full(len(sc_arr), np.nan)
            pred_r24 = np.full(len(sc_arr), np.nan)
            pred_f0 = np.full(len(sc_arr), np.nan)
            for f in range(5):
                tr = ok_y & (folds != f)
                te = ok_y & (folds == f)
                if tr.sum() >= 50 and te.any():
                    L64 = b_v2_64[sc_arr]
                    L24 = b_v2_24[sc_arr]
                    Lf0 = b_f0_24[sc_arr]
                    pred_r64[te] = L64[te] @ _fit_ridge_parent_weighted(L64[tr], y_lfc[tr], pars[tr])
                    pred_r24[te] = L24[te] @ _fit_ridge_parent_weighted(L24[tr], y_lfc[tr], pars[tr])
                    pred_f0[te] = Lf0[te] @ _fit_ridge_parent_weighted(Lf0[tr], y_lfc[tr], pars[tr])

            exp_records.append({
                "experiment": str(exp_id), "drug": drug, "cell_line": cl_norm, "pool_status": pool_status,
                "sc_arr": sc_arr, "pars": pars, "is_unseen_parent": is_unseen_parent,
                "y_lfc": y_lfc, "y_down": y_down, "y_pec": y_pec,
                "pred_fwd": pred_hi, "pred_pec50": pred_pec50,
                "pred_r64": pred_r64, "pred_r24": pred_r24, "pred_f0": pred_f0,
            })

    rows_drug: List[Dict[str, Any]] = []
    groups_to_eval: List[Tuple[str, str, List[Dict[str, Any]]]] = []
    by_drug: Dict[str, List[Dict[str, Any]]] = {}
    for rec in exp_records:
        by_drug.setdefault(rec["drug"], []).append(rec)
    for drug, recs in sorted(by_drug.items()):
        groups_to_eval.append((drug, "ALL_EXPS", recs))
        held_recs = [r for r in recs if r["pool_status"] != "pool"]
        pool_recs = [r for r in recs if r["pool_status"] == "pool"]
        if held_recs and pool_recs:
            groups_to_eval.append((drug, "HELD_CELL_LINE_OR_R4", held_recs))
            groups_to_eval.append((drug, "POOL_CELL_LINE", pool_recs))

    for drug, split_tag, recs in groups_to_eval:
        y_down = np.concatenate([r["y_down"] for r in recs])
        y_lfc = np.concatenate([r["y_lfc"] for r in recs])
        y_pec = np.concatenate([r["y_pec"] for r in recs])
        pars = np.concatenate([r["pars"] for r in recs])
        unseen_p = np.concatenate([r["is_unseen_parent"] for r in recs])
        p_fwd = np.concatenate([r["pred_fwd"] for r in recs])
        p_pec = np.concatenate([r["pred_pec50"] for r in recs])
        p_r64 = np.concatenate([r["pred_r64"] for r in recs])
        p_r24 = np.concatenate([r["pred_r24"] for r in recs])
        p_f0 = np.concatenate([r["pred_f0"] for r in recs])

        for par_scope, pmask in [("All_HeldOut_Parent_CV", np.ones_like(y_down)), ("Unseen_NonFIT_Parents", unseen_p)]:
            ok = pmask & np.isfinite(y_lfc) & np.isfinite(p_r64) & np.isfinite(p_fwd)
            n_down = int((y_down & ok).sum())
            if ok.sum() < 50 or n_down < 5:
                continue
            yd = y_down[ok].astype(int)
            auroc_fwd = float(roc_auc_score(yd, -p_fwd[ok]))
            auprc_fwd = float(average_precision_score(yd, -p_fwd[ok]))
            auroc_r64 = float(roc_auc_score(yd, -p_r64[ok]))
            auprc_r64 = float(average_precision_score(yd, -p_r64[ok]))
            auroc_r24 = float(roc_auc_score(yd, -p_r24[ok]))
            auroc_f0 = float(roc_auc_score(yd, -p_f0[ok]))
            auprc_f0 = float(average_precision_score(yd, -p_f0[ok]))

            r2_r64, pcc_r64 = _parent_r2_pcc(p_r64[ok], y_lfc[ok], pars[ok])
            r2_r24, pcc_r24 = _parent_r2_pcc(p_r24[ok], y_lfc[ok], pars[ok])
            r2_f0, pcc_f0 = _parent_r2_pcc(p_f0[ok], y_lfc[ok], pars[ok])
            r2_fwd, pcc_fwd = _parent_r2_pcc(p_fwd[ok], y_lfc[ok], pars[ok])

            ok_pec = ok & y_down & np.isfinite(y_pec) & np.isfinite(p_pec)
            pec_rho = float(stats.spearmanr(y_pec[ok_pec], p_pec[ok_pec]).statistic) if ok_pec.sum() >= 8 and np.std(p_pec[ok_pec]) > 1e-6 else float("nan")
            ok_mag = ok & y_down & np.isfinite(y_pec)
            pec_mag_rho = float(stats.spearmanr(y_pec[ok_mag], -p_fwd[ok_mag]).statistic) if ok_mag.sum() >= 8 and np.std(p_fwd[ok_mag]) > 1e-6 else float("nan")

            rows_drug.append({
                "drug": drug, "cell_line_split": split_tag, "parent_scope": par_scope,
                "n_exps": len(recs), "n_site_obs": int(ok.sum()), "n_down_sites": n_down,
                "down_rate": round(float(n_down / ok.sum()), 4),
                "auroc_v2_fwd_drug": round(auroc_fwd, 4), "auprc_v2_fwd_drug": round(auprc_fwd, 4),
                "auroc_v2_basis_r64": round(auroc_r64, 4), "auprc_v2_basis_r64": round(auprc_r64, 4),
                "auroc_v2_basis_r24": round(auroc_r24, 4),
                "auroc_f0_basis_r24": round(auroc_f0, 4), "auprc_f0_basis_r24": round(auprc_f0, 4),
                "r2_v2_basis_r64": round(r2_r64, 4), "pcc_v2_basis_r64": round(pcc_r64, 4),
                "r2_v2_basis_r24": round(r2_r24, 4), "pcc_v2_basis_r24": round(pcc_r24, 4),
                "r2_f0_basis_r24": round(r2_f0, 4), "pcc_f0_basis_r24": round(pcc_f0, 4),
                "pcc_v2_fwd_drug": round(pcc_fwd, 4), "r2_v2_fwd_drug": round(r2_fwd, 4),
                "pec50_spearman_curve": round(pec_rho, 4) if math.isfinite(pec_rho) else float("nan"),
                "pec50_spearman_amp": round(pec_mag_rho, 4) if math.isfinite(pec_mag_rho) else float("nan"),
            })

    df_drug = pd.DataFrame(rows_drug)
    df_drug.to_csv(out_dir / "DECRYPTM_PER_DRUG_HELDOUT_PARENT_PEC50.tsv", sep="\t", index=False)
    return df_drug


@torch.no_grad()
def eval_benchmarkin_422(
    ws: Path,
    bundle: Mapping[str, Any],
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: Any,
    out_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Part 2: PRIDE.PXD015943 benchmarKIN 422 enzyme perturbation benchmark (with train-overlap vs unseen splits)."""
    bk_dir = ws / "01_data/01_raw/benchmarkin_20261119/exported"
    axes = json.loads((ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json").read_text())
    akeys, asym = np.asarray(axes["site_keys"], str), np.asarray(axes["parent_symbol"], str)
    gs = np.array([f"{s}_{k.split(':')[1]}" for s, k in zip(asym, akeys)])
    first_g: Dict[str, int] = {}
    for i, g in enumerate(gs):
        first_g.setdefault(g, i)

    mat = pd.read_csv(bk_dir / "perturbation_matrix.tsv", sep="\t", index_col=0)
    meta = list(csv.DictReader(open(bk_dir / "perturbation_metadata.tsv"), delimiter="\t"))
    prior = list(csv.DictReader(open(bk_dir / "curated_prior_edges.tsv"), delimiter="\t"))
    kh = list(csv.DictReader(open(ws / "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv"), delimiter="\t"))
    kgroup_map = {r["HGNC"]: r["Group"] for r in kh}

    bid = np.array([i.split("|")[0] for i in mat.index])
    Y_bk = mat.to_numpy(dtype=np.float64)
    exps: Dict[str, Dict[str, Any]] = {}
    for r in meta:
        e = exps.setdefault(r["experiment_id"], {
            "targets": [], "sign": set(), "dataset": r.get("dataset", ""),
            "pert": r.get("perturbation", r.get("compound", r.get("drug", ""))),
        })
        e["targets"].append(r["target_kinase"])
        e["sign"].add(int(r["direction"]))
    for e, v in exps.items():
        v["sign"] = next(iter(v["sign"]))
        v["targets"] = sorted(set(v["targets"]))

    enzyme_names = list(bundle["enzyme_names_422"])
    enz_idx_map = {**build_official_hgnc_to_enzyme_index(H.WS, enzyme_names), **{str(e).upper(): i for i, e in enumerate(enzyme_names)}}
    p23_z = np.load(ws / "experiments/bulk/v2_phase23_decryptm_drug_cache_20261125/phase23_decryptm_drug_cache.npz", allow_pickle=True)
    train_drugs = {str(x).strip().lower() for x in list(p23_z["dec_drugs"]) + list(p23_z["pair_drugs"])}
    train_ko_genes = {str(x).strip().upper() for x in p23_z["sc_tcell_cond_vocab"]}
    train_drug_targets: set = set()
    for dn in train_drugs:
        p_syms, _ = resolve_primary_binding_targets(dn, enzyme_names)
        train_drug_targets.update(s.upper() for s in p_syms)
    train_exposed_enzymes = train_ko_genes | train_drug_targets

    ecols = [e for e in mat.columns if e in exps]
    bk_kins = sorted({r["kinase"] for r in prior})
    bk_kix = {k: i for i, k in enumerate(bk_kins)}
    sub_of: Dict[str, set] = {}
    for r in prior:
        sub_of.setdefault(r["site_id"], set()).add(bk_kix[r["kinase"]])
    amem_all = [np.array([j for j, g in enumerate(gs) if k_i in sub_of.get(g, ())], dtype=int) for k_i in range(len(bk_kins))]
    axis_of_b = np.array([first_g.get(g, -1) for g in bid])
    bk_kgroup = np.array([kgroup_map.get(k, "unmapped") for k in bk_kins])

    sc_to_ax = pd.Index(ds.scored_site_keys).get_indexer(akeys)
    bm = bundle["benchmarkin_fit_bases"]
    b_f0_24 = bm["F0_basis_r24"][sc_to_ax].astype(np.float64)
    b_v2_24 = bm["v2_D_basis_r24"][sc_to_ax].astype(np.float64)
    b_v2_64 = bm["v2_D_basis_r64"][sc_to_ax].astype(np.float64)
    l_stat_ens = np.mean([ps["base_sb"]["static_sc"].detach().cpu().numpy()[sc_to_ax] for ps in p22_seeds], axis=0).astype(np.float64)
    w_enz_u64 = np.mean(
        [ps["enzyme_bypass"]["w_enz_hidden"][:, :64] / np.maximum(ps["proj_state"]["h_sd"][:64], 1e-5)[None, :] for ps in p22_seeds],
        axis=0,
    ).astype(np.float64)
    signor_graph = bundle.get("signor_graph")

    b_v1_24 = None
    v1_g_p = ws / "experiments/bulk/unified_kinase_benchmark_20261120/v1_guard/server_only/v1_guard_ensemble_VAL.npy"
    val_f_p = ws / "experiments/paper_materials_20261116/baselines_v4split/eval/val_F.npy"
    if v1_g_p.is_file() and val_f_p.is_file():
        d_v1 = np.load(v1_g_p).astype(np.float64) - np.load(val_f_p).astype(np.float64)
        d_v1 -= d_v1.mean(0)
        _, _, vt_v1 = np.linalg.svd(d_v1, full_matrices=False)
        b_v1_24 = vt_v1[:24].T.astype(np.float64)

    def _zscore_bk(x: np.ndarray) -> np.ndarray:
        ok = np.isfinite(x)
        out = np.full(len(bk_kins), np.nan)
        if ok.sum() < 10:
            return out
        mu, sd = x[ok].mean(), x[ok].std(ddof=1)
        if not sd > 0:
            return out
        for ki, idx_k in enumerate(amem_all):
            if len(idx_k) == 0:
                continue
            vv = x[idx_k]
            vv = vv[np.isfinite(vv)]
            if len(vv) >= 5:
                out[ki] = (vv.mean() - mu) * math.sqrt(len(vv)) / sd
        return out

    arms = ["f0_r24", "v2_r24", "v2_r64", "v2_L64", "v2_kdir", "v2_drug_head"]
    if b_v1_24 is not None:
        arms.append("v1_guard_val_r24")

    exp_rows: List[Dict[str, Any]] = []
    act_mats: Dict[str, List[np.ndarray]] = {a: [] for a in arms}
    pos_masks: List[np.ndarray] = []

    for e in ecols:
        y = Y_bk[:, mat.columns.get_loc(e)]
        on = np.isfinite(y) & (axis_of_b >= 0)
        pos, ix = np.unique(axis_of_b[on], return_index=True)
        yv = y[on][ix]
        par = asym[pos]
        if len(np.unique(par)) < 20:
            continue
        folds = np.array([zlib.crc32(p.encode()) % 5 for p in par])
        sgn = int(exps[e]["sign"])
        targs = exps[e]["targets"]

        basis_map = {"f0_r24": b_f0_24, "v2_r24": b_v2_24, "v2_r64": b_v2_64, "v2_L64": l_stat_ens}
        if b_v1_24 is not None:
            basis_map["v1_guard_val_r24"] = b_v1_24

        arm_z: Dict[str, np.ndarray] = {}
        u64_by_fold: Dict[int, np.ndarray] = {}
        for aname, B in basis_map.items():
            L = B[pos]
            yhat = np.full(len(pos), np.nan)
            for f in range(5):
                te, tr = folds == f, folds != f
                if te.any() and len(np.unique(par[tr])) >= 20:
                    w_f = _fit_ridge_parent_weighted(L[tr], yv[tr], par[tr])
                    yhat[te] = L[te] @ w_f
                    if aname == "v2_L64":
                        u64_by_fold[f] = w_f
            xp = np.full(len(akeys), np.nan)
            xp[pos] = yhat
            arm_z[aname] = _zscore_bk(xp) * sgn

        # Leak-free out-of-fold kinase scoring: evaluate each kinase k using the
        # training-fold ridge weights w_f where k's own parent gene is held out.
        kdir_on_bk = np.full(len(bk_kins), np.nan)
        for ki, kname in enumerate(bk_kins):
            ku = kname.upper()
            if ku in enz_idx_map:
                fk = zlib.crc32(ku.encode()) % 5
                w_fk = u64_by_fold.get(fk)
                if w_fk is not None:
                    kdir_on_bk[ki] = float((w_enz_u64[enz_idx_map[ku]] @ w_fk) * sgn)
        arm_z["v2_kdir"] = kdir_on_bk

        pert_str = str(exps[e].get("pert") or (targs[0] if targs else ""))
        kv_bk = (
            encode_universal_signor_drug_vector(pert_str, enzyme_names, signor_graph)[0][None, :]
            if signor_graph is not None
            else encode_drug_target_vector(pert_str, enzyme_names)[None, :]
        )
        if kv_bk.sum() == 0:
            for tk in targs:
                if tk.upper() in enz_idx_map:
                    kv_bk[0, enz_idx_map[tk.upper()]] = 1.0
        d_drug_l = []
        for ps in p22_seeds:
            dh = ps["drug_head"]
            dv_i = next(dh.parameters()).device
            d_fw, _ = dh(
                torch.zeros((1, 64), device=dv_i), torch.zeros((1, 256), device=dv_i),
                torch.from_numpy(kv_bk).to(dv_i), torch.zeros((1, 1), device=dv_i),
                ps["base_sb"]["static_sc"], has_post_rna=torch.zeros((1, 1), device=dv_i),
            )
            d_drug_l.append(d_fw.cpu().numpy()[0][sc_to_ax])
        arm_z["v2_drug_head"] = _zscore_bk(np.mean(d_drug_l, axis=0)) * sgn

        p_mask = np.zeros(len(bk_kins), dtype=bool)
        for tk in targs:
            if tk in bk_kix:
                p_mask[bk_kix[tk]] = True
        if not p_mask.any():
            continue

        t_upper = {t.upper() for t in targs}
        target_in_kdir = bool(t_upper & set(enz_idx_map.keys()))
        target_in_p23_train = bool(t_upper & train_exposed_enzymes) or (pert_str.strip().lower() in train_drugs)

        for a in arms:
            act_mats[a].append(arm_z[a])
        pos_masks.append(p_mask)
        exp_rows.append({
            "experiment_id": e, "dataset": exps[e]["dataset"], "pert": pert_str,
            "targets": ";".join(targs), "sign": sgn,
            "target_in_kdir": target_in_kdir, "train_overlap_p21_p23": target_in_p23_train,
            "sites_on_axis": int(len(pos)), "parents_on_axis": int(len(np.unique(par))),
        })

    df_exp = pd.DataFrame(exp_rows)
    P_all = np.stack(pos_masks, axis=0)

    def _prepare_A(A_list: List[np.ndarray]) -> np.ndarray:
        A = np.stack(A_list, axis=0).astype(np.float64)
        rms = np.sqrt(np.nansum(A ** 2, axis=1) / np.maximum(np.isfinite(A).sum(axis=1) - 1, 1))
        A = A / np.where(rms > 0, rms, np.nan)[:, None]
        A[A == 0] = np.nan
        return A

    prep_A = {a: _prepare_A(act_mats[a]) for a in arms}
    brng = np.random.default_rng(1)
    mc_rng = np.random.default_rng(42)

    split_defs: List[Tuple[str, np.ndarray]] = [
        ("ALL_SCORED", np.ones(len(df_exp), dtype=bool)),
        ("TrainOverlap_TargetInP21P23", df_exp["train_overlap_p21_p23"].to_numpy(bool)),
        ("StrictlyUnseen_NotInP21P23", ~df_exp["train_overlap_p21_p23"].to_numpy(bool)),
        ("Target_In_KDIR_Vocab", df_exp["target_in_kdir"].to_numpy(bool)),
        ("Target_Outside_KDIR_Vocab", ~df_exp["target_in_kdir"].to_numpy(bool)),
    ]
    for gname in sorted(set(bk_kgroup[P_all.any(0)])):
        g_rows = (P_all & (bk_kgroup == gname)[None, :]).any(1)
        if g_rows.sum() >= 5:
            split_defs.append((f"KinHub_{gname}", g_rows))

    summary_rows: List[Dict[str, Any]] = []
    for sname, rsel in split_defs:
        idx_r = np.flatnonzero(rsel)
        if len(idx_r) < 3:
            continue
        Pm = P_all[idx_r]
        if sname.startswith("KinHub_"):
            gname = sname.split("KinHub_", 1)[1]
            Pm = Pm & (bk_kgroup == gname)[None, :]
        draws = [brng.integers(0, len(idx_r), len(idx_r)) for _ in range(1000)]
        for a in arms:
            A_sub = prep_A[a][idx_r]
            pe = []
            for i_r in range(len(idx_r)):
                ok = np.isfinite(A_sub[i_r])
                pos_v = A_sub[i_r][ok & Pm[i_r]]
                neg_v = A_sub[i_r][ok & ~Pm[i_r]]
                if ok.sum() > 0 and (ok & Pm[i_r]).any():
                    rk = np.full(len(bk_kins), np.nan, dtype=np.float64)
                    rk[ok] = stats.rankdata(-A_sub[i_r, ok], method="average")
                    sr = rk[ok & Pm[i_r]] / float(ok.sum())
                else:
                    sr = np.array([])
                pe.append((pos_v, neg_v, sr))
            pos_all = np.concatenate([x[0] for x in pe])
            neg_all = np.concatenate([x[1] for x in pe])
            sr_all = np.concatenate([x[2] for x in pe])
            if len(pos_all) == 0 or len(neg_all) == 0:
                continue
            auc_pt = _auroc(pos_all, neg_all)
            rk_med = float(np.median(sr_all)) if len(sr_all) else float("nan")
            hit_f = float(np.mean(pos_all > 0))
            boot_auc = []
            for dr in draws:
                pa = np.concatenate([pe[j][0] for j in dr])
                na = np.concatenate([pe[j][1] for j in dr])
                if len(pa) and len(na):
                    boot_auc.append(_auroc(pa, na))
            mc_val = float(np.mean([_auroc(pos_all, mc_rng.choice(neg_all, min(len(pos_all), len(neg_all)), replace=False)) for _ in range(200)]))
            summary_rows.append({
                "split": sname, "arm": a, "n_experiments": int(len(idx_r)), "n_target_pairs": int(len(pos_all)),
                "auroc": round(auc_pt, 4),
                "ci95_lo": round(float(np.percentile(boot_auc, 2.5)), 4) if boot_auc else float("nan"),
                "ci95_hi": round(float(np.percentile(boot_auc, 97.5)), 4) if boot_auc else float("nan"),
                "mc_auroc": round(mc_val, 4),
                "median_scaled_rank": round(rk_med, 4),
                "direction_hit_frac": round(hit_f, 4),
            })

    df_sum = pd.DataFrame(summary_rows)
    df_exp.to_csv(out_dir / "BENCHMARKIN_PER_EXPERIMENT_META.tsv", sep="\t", index=False)
    df_blind = df_sum[df_sum["arm"] != "v2_drug_head"].copy()
    df_supp_vd = df_sum[df_sum["arm"] == "v2_drug_head"].copy()
    df_supp_vd.insert(0, "task_category", "Known-target virtual dosing: downstream phosphorylation shift")
    df_blind.to_csv(out_dir / "BENCHMARKIN_kinase_catalog_AUROC.tsv", sep="\t", index=False)
    df_supp_vd.to_csv(out_dir / "SUPP_VIRTUAL_DOSING_BENCHMARKIN.tsv", sep="\t", index=False)
    return df_blind, df_exp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=H.DEFAULT_BUNDLE)
    ap.add_argument("--ckpts", type=Path, nargs="*", default=None)
    ap.add_argument("--out-dir", type=Path, default=(Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT")) / "experiments/bulk/scp2000_release/decryptm_sentinel_s1/results"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(8)

    ds, proj = H.load_ds_and_proj(H.WS)
    bundle, p22_seeds = H.load_v2_bundle_and_seeds(
        args.bundle, args.ckpts, ds, dev, ws=H.WS, cache_dir=args.out_dir / "cache", k_max_sentinel=20
    )

    df_e2 = eval_decryptm_pinned_e2(H.WS, bundle, ds, args.out_dir)
    df_dec = eval_decryptm_per_drug_pec50(H.WS, bundle, p22_seeds, ds, proj, args.out_dir)
    df_bk, _ = eval_benchmarkin_422(H.WS, bundle, p22_seeds, ds, args.out_dir)

    print("=== DECRYPTM PINNED E2 ===")
    print(df_e2.to_string(index=False))
    print("\n=== DECRYPTM PER-DRUG (ALL_EXPS, All_HeldOut_Parent_CV) ===")
    print(df_dec[(df_dec["cell_line_split"] == "ALL_EXPS") & (df_dec["parent_scope"] == "All_HeldOut_Parent_CV")][
        ["drug", "n_exps", "n_down_sites", "auroc_v2_fwd_drug", "auroc_v2_basis_r64", "auroc_f0_basis_r24", "r2_v2_basis_r24", "pcc_v2_basis_r64", "pec50_spearman_amp"]
    ].to_string(index=False))
    print("\n=== BENCHMARKIN 422 SUMMARY ===")
    print(df_bk[df_bk["split"].isin(["ALL_SCORED", "TrainOverlap_TargetInP21P23", "StrictlyUnseen_NotInP21P23", "Target_In_KDIR_Vocab", "Target_Outside_KDIR_Vocab"])].to_string(index=False))
    print(f"[decryptM/benchmarKIN] Completed in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
