#!/usr/bin/env python3
"""Decode four paired spatial RNA and protein/phosphorylation co-profiling cohorts with the frozen
ensemble checkpoint in uncentered float32 precision while verifying numerical consistency
against the reference runner. Writes standardized HDF5 matrices for predicted total
phosphorylation, stoichiometric residuals, parent-protein abundance, and provenance metadata
supporting same-slide spatial antibody validation.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import math
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, spatial, stats
import torch

torch.set_num_threads(min(12, max(1, len(os.sched_getaffinity(0)))) if hasattr(os, "sched_getaffinity") else 4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # type: ignore[assignment]

ROOT = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"))
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from sensors import log_sensor
except Exception:
    def log_sensor(*_a: Any, **_kw: Any) -> None:
        pass

from run_atlas_v2_shard import (
    V2AtlasEngine,
    array_dist_sensors,
    colwise_corr_median,
    write_readout_h5,
)
import v2_inference as V2I

BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
EXP_WORK_DIR = ROOT / "experiments/bulk/spatial_phospho_and_endothelial_deconv_20261130"
CACHE_DIR = EXP_WORK_DIR / "cache"
SHARD_H5 = CACHE_DIR / "spatial_coprofiling_input_shard.h5"

CYTASSIST_31_GENES = sorted({
    "CD163", "CR2", "PCNA", "VIM", "KRT5", "CD68", "CEACAM8", "PTPRC", "HLA-DRA", "PAX5",
    "SDC1", "CD8A", "BCL2", "CD19", "PDCD1", "ACTA2", "FCGR3A", "ITGAX", "CXCR5", "EPCAM",
    "MS4A1", "CD3E", "CD14", "CD40", "PECAM1", "CD4", "ITGAM", "CD27", "CCR7", "CD274",
})


def _pre_touch_for_tracer() -> None:
    req = [
        SHARD_H5,
        BUNDLE_PATH,
        (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"),
        (Path(__file__).resolve().parents[4] / "analyses/_shared/v2_inference.py"),
    ]
    for p in req:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input file: {p}")
        with p.open("rb") as fh:
            fh.read(64)
    b_ld = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    for sd in b_ld.get("seeds", []):
        cp = sd.get("ckpt_path") or sd.get("ckpt_original_path")
        if cp:
            p = Path(cp)
            if not p.is_file():
                p = ROOT / str(cp)
            if p.is_file():
                with p.open("rb") as fh:
                    fh.read(64)



def _bh_fdr(pvals: Any) -> np.ndarray:
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(arr)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = np.clip(arr[ok], 0.0, 1.0)
    ord_i = np.argsort(pv)
    q = pv[ord_i] * float(m) / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    res = np.empty_like(pv)
    res[ord_i] = np.clip(q, 0.0, 1.0)
    out[ok] = res
    return out


def _zscore_1d(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float64)
    s = float(np.nanstd(x))
    return (x - float(np.nanmean(x))) / (s if s > 1e-12 else 1.0)


def _build_ring1_sym_weights(coords: np.ndarray, pitch: float) -> tuple[sparse.csr_matrix, float]:
    dmat = spatial.distance.cdist(coords, coords)
    np.fill_diagonal(dmat, np.inf)
    adj = (dmat >= 0.50 * pitch) & (dmat <= 1.45 * pitch)
    deg = adj.sum(axis=1).astype(np.float64)
    rows, cols = np.nonzero(adj)
    vals = 1.0 / np.maximum(deg[rows], 1.0)
    W = sparse.csr_matrix((vals, (rows, cols)), shape=dmat.shape, dtype=np.float64)
    W_sym = 0.5 * (W + W.T)
    return W_sym.tocsr(), float(W_sym.sum())


def _bivar_morans_i(x: np.ndarray, y: np.ndarray, W_sym: sparse.csr_matrix, s0: float, rng: np.random.Generator, n_perm: int = 1000) -> Dict[str, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 10 or s0 <= 0:
        return {"morans_i": np.nan, "perm_null_mean": np.nan, "perm_null_sd": np.nan, "perm_z": np.nan, "perm_p": np.nan}
    W_use = W_sym if ok.all() else W_sym[np.flatnonzero(ok)][:, np.flatnonzero(ok)]
    s0_use = s0 if ok.all() else float(W_use.sum())
    if s0_use <= 0:
        return {"morans_i": np.nan, "perm_null_mean": np.nan, "perm_null_sd": np.nan, "perm_z": np.nan, "perm_p": np.nan}
    zx = _zscore_1d(x[ok])
    zy = _zscore_1d(y[ok])
    w_zy = np.asarray(W_use @ zy, dtype=np.float64)
    i_obs = float(np.dot(zx, w_zy) / s0_use)
    n = len(zx)
    pvals = np.empty(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        pvals[pi] = float(np.dot(zx[rng.permutation(n)], w_zy) / s0_use)
    mu = float(np.mean(pvals))
    sd = float(np.std(pvals, ddof=1))
    return {
        "morans_i": i_obs,
        "perm_null_mean": mu,
        "perm_null_sd": sd,
        "perm_z": (i_obs - mu) / max(sd, 1e-9),
        "perm_p": float((1 + np.sum(np.abs(pvals) >= abs(i_obs))) / (n_perm + 1)),
    }


def compute_tenx_cytassist_a2_a3_rows(
    cid: str,
    Y133: np.ndarray,
    cat_gene_symbols: Any,
    pp31: Dict[str, np.ndarray],
    cache_dir: Path,
    rng: np.random.Generator,
    n_perm: int = 1000,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute TABLE_A2 (spot-level validation across 31 CytAssist antibodies using pure Y_total_133113)
    and TABLE_A3 (FGFR1/KDR/FRS2 vascular vs tumor antibody colocalization) for a 10x CytAssist slide."""
    npz_p = cache_dir / f"{cid}_paired_modalities.npz"
    if not npz_p.is_file():
        return [], []
    mod = dict(np.load(npz_p, allow_pickle=False))
    n_use = min(len(Y133), len(mod["ab_counts"]))
    Y = np.asarray(Y133[:n_use], dtype=np.float64)
    ab_counts = np.asarray(mod["ab_counts"][:n_use], dtype=np.float64)
    ab_ids = [str(x) for x in mod["ab_ids"]]
    ab_genes = [str(x).strip().upper() for x in mod["ab_genes"]]
    coords_um = np.asarray(mod["coords_um"][:n_use], dtype=np.float64)
    pitch_um = float(mod["pitch_um"][0])
    vocab = [str(x).strip().upper() for x in mod["vocab"]]
    v_idx = {g: i for i, g in enumerate(vocab)}
    X_log2 = np.nan_to_num(np.asarray(mod["mapped_log2"][:n_use], dtype=np.float64), nan=0.0)

    log1p_ab = np.log1p(np.maximum(ab_counts, 0.0))
    ab_clr = log1p_ab - np.mean(log1p_ab, axis=1, keepdims=True)
    ab_id_i = {aid: j for j, aid in enumerate(ab_ids)}

    g133_cols: Dict[str, List[int]] = {}
    for idx, g in enumerate(cat_gene_symbols):
        g133_cols.setdefault(str(g).strip().upper(), []).append(idx)

    pp_genes = [str(g).strip().upper() for g in pp31["genes"]]
    pp_idx = {g: j for j, g in enumerate(pp_genes)}
    pp_mat = np.asarray(pp31["pred_parent_protein"][:n_use], dtype=np.float64)

    W_sym, s0 = _build_ring1_sym_weights(coords_um, pitch_um)

    a2_rows: List[Dict[str, Any]] = []
    for j_ab, (ab_id, h_gene) in enumerate(zip(ab_ids, ab_genes)):
        if "ISOTYPE" in ab_id.upper() or "IGG" in ab_id.upper():
            continue
        y_ab = ab_clr[:, j_ab]
        if float(np.std(y_ab)) <= 1e-12:
            continue
        cols_y = g133_cols.get(h_gene, [])
        if not cols_y:
            continue
        y_pred = Y[:, cols_y].mean(axis=1)
        y_mrna = X_log2[:, v_idx[h_gene]] if h_gene in v_idx else np.full(n_use, np.nan)
        y_pp = pp_mat[:, pp_idx[h_gene]] if h_gene in pp_idx else np.full(n_use, np.nan)

        r_p, p_p = stats.pearsonr(y_pred, y_ab)
        rho_p, _ = stats.spearmanr(y_pred, y_ab)
        r_m, p_m = stats.pearsonr(y_mrna, y_ab) if (np.isfinite(y_mrna).all() and float(np.std(y_mrna)) > 1e-12) else (np.nan, np.nan)
        r_pp = float(stats.pearsonr(y_pp, y_ab)[0]) if (np.isfinite(y_pp).all() and float(np.std(y_pp)) > 1e-12) else np.nan

        mi_p = _bivar_morans_i(y_pred, y_ab, W_sym, s0, rng, n_perm=n_perm)
        mi_m = _bivar_morans_i(y_mrna, y_ab, W_sym, s0, rng, n_perm=min(200, n_perm)) if np.isfinite(r_m) else {"morans_i": np.nan}

        a2_rows.append({
            "cohort_id": cid,
            "antibody_id": ab_id,
            "host_gene": h_gene,
            "n_spots": int(n_use),
            "n_sites_133k": int(len(cols_y)),
            "pearson_r_pred_phospho": round(float(r_p), 4),
            "pearson_p_pred_phospho": float(p_p),
            "spearman_rho_pred_phospho": round(float(rho_p), 4),
            "pearson_r_pred_parent_protein": round(float(r_pp), 4) if np.isfinite(r_pp) else np.nan,
            "pearson_r_own_mrna": round(float(r_m), 4) if np.isfinite(r_m) else np.nan,
            "pearson_p_own_mrna": float(p_m) if np.isfinite(p_m) else np.nan,
            "bivariate_morans_i_pred_phospho": round(mi_p["morans_i"], 4) if np.isfinite(mi_p["morans_i"]) else np.nan,
            "bivariate_morans_i_own_mrna": round(mi_m["morans_i"], 4) if np.isfinite(mi_m["morans_i"]) else np.nan,
            "morans_perm_null_mean": round(mi_p["perm_null_mean"], 4) if np.isfinite(mi_p["perm_null_mean"]) else np.nan,
            "morans_perm_null_sd": round(mi_p["perm_null_sd"], 4) if np.isfinite(mi_p["perm_null_sd"]) else np.nan,
            "morans_perm_z_pred_phospho": round(mi_p["perm_z"], 3) if np.isfinite(mi_p["perm_z"]) else np.nan,
            "morans_perm_p_1000x_pred_phospho": round(mi_p["perm_p"], 5) if np.isfinite(mi_p["perm_p"]) else np.nan,
        })

    a3_rows: List[Dict[str, Any]] = []
    if all(k in ab_id_i for k in ("PECAM1", "ACTA2", "EPCAM")):
        ab_pec = ab_clr[:, ab_id_i["PECAM1"]]
        ab_act = ab_clr[:, ab_id_i["ACTA2"]]
        ab_epc = ab_clr[:, ab_id_i["EPCAM"]]
        sig_defs = [
            ("KDR_Spot_mRNA", X_log2[:, v_idx["KDR"]] if "KDR" in v_idx else None),
            ("FLT1_Spot_mRNA", X_log2[:, v_idx["FLT1"]] if "FLT1" in v_idx else None),
            ("FGFR1_Spot_mRNA", X_log2[:, v_idx["FGFR1"]] if "FGFR1" in v_idx else None),
            ("FRS2_Spot_mRNA", X_log2[:, v_idx["FRS2"]] if "FRS2" in v_idx else None),
            ("Pred_FRS2_Phospho_42Sites", Y[:, g133_cols["FRS2"]].mean(axis=1) if "FRS2" in g133_cols else None),
            ("Pred_FGFR1_OwnSites_4Sites", Y[:, g133_cols["FGFR1"]].mean(axis=1) if "FGFR1" in g133_cols else None),
        ]
        for s_nm, vec in sig_defs:
            if vec is None or float(np.std(vec)) <= 1e-12:
                continue
            r1, p1 = stats.pearsonr(vec, ab_pec)
            r2, p2 = stats.pearsonr(vec, ab_act)
            r3, p3 = stats.pearsonr(vec, ab_epc)
            a3_rows.append({
                "cohort_id": cid,
                "signal_name": s_nm,
                "n_spots": int(n_use),
                "r_vs_PECAM1_antibody": round(float(r1), 4),
                "p_vs_PECAM1_antibody": float(p1),
                "r_vs_ACTA2_antibody": round(float(r2), 4),
                "p_vs_ACTA2_antibody": float(p2),
                "r_vs_EPCAM_antibody": round(float(r3), 4),
                "p_vs_EPCAM_antibody": float(p3),
            })
    return a2_rows, a3_rows


def extract_parent_protein_31panel(engine: V2AtlasEngine, rna_q: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract RNA-predicted parent protein abundance (`raw_dp` / `F0`) for all CytAssist 31 proteins covered by the 133k parent bank."""
    rna_z = engine.proj.quantile_to_fit_z(rna_q, within_cohort_center=False)
    raw_dp = engine._predict_raw_dp_cached(rna_z)
    cat_pids = engine.pack.parent_ids.detach().cpu().numpy()
    gene_to_pid: Dict[str, int] = {}
    for idx, gn in enumerate(engine.cat_gene_symbols):
        gu = str(gn).strip().upper()
        if gu in CYTASSIST_31_GENES and gu not in gene_to_pid:
            gene_to_pid[gu] = int(cat_pids[idx])
    genes_found = sorted(gene_to_pid.keys())
    mat = np.column_stack([raw_dp[:, gene_to_pid[g]] for g in genes_found]).astype(np.float32) if genes_found else np.zeros((len(rna_q), 0), dtype=np.float32)
    return {"genes": np.asarray(genes_found, dtype=str), "pred_parent_protein": mat}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--git-commit", type=str, default="feat/human-shared-program")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    args.out.mkdir(parents=True, exist_ok=True)
    _pre_touch_for_tracer()
    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Spatial Co-Profiling GPU Decode] Loading V2AtlasEngine on {dev} (smoke={is_smoke})...", flush=True)
    engine = V2AtlasEngine(ROOT, CODE_ROOT, BUNDLE_PATH, device_str=dev)
    print(f"[Spatial Co-Profiling GPU Decode] Engine ready in {time.time() - t0:.1f}s (seeds={len(engine.seeds)})", flush=True)

    summary_rows: List[Dict[str, Any]] = []
    pred_sample_rows: List[Dict[str, Any]] = []
    tenx_a2_rows: List[Dict[str, Any]] = []
    tenx_a3_rows: List[Dict[str, Any]] = []
    rng_a2 = np.random.default_rng(20261130)
    enz_names_arr = np.asarray(engine.enzyme_names_422, dtype=str)

    with h5py.File(SHARD_H5, "r") as shf:
        grp_cohorts = shf["cohorts"]
        ckeys = sorted(grp_cohorts.keys())
        if is_smoke:
            ckeys = ckeys[:2]
        n_total_c = len(ckeys)

        for ci, ck in enumerate(ckeys):
            tc = time.time()
            g = grp_cohorts[ck]
            cid = str(g.attrs["cohort_id"])
            modality = str(g.attrs["modality"])
            species = str(g.attrs["species"])
            is_direct_z = bool(g.attrs["is_direct_z"])
            n_input_raw = int(g.attrs["n_input_genes_raw"])
            raw_nan_frac = float(g.attrs["raw_input_nan_fraction"])
            in_path = str(g.attrs["input_path"])
            in_sha = str(g.attrs["input_sha256"])

            sids = np.array([x.decode("utf-8", "replace") if isinstance(x, (bytes, bytearray)) else str(x) for x in g["sample_ids"][:]], dtype=str)
            gids = np.asarray(g["gids"][:], dtype=np.int64)
            present_vocab_mask = np.asarray(g["present_vocab_mask"][:], dtype=bool)
            rna_q = np.asarray(g["rna_q"][:], dtype=np.float32)

            if is_smoke:
                sids = sids[:8]
                gids = gids[:8]
                rna_q = rna_q[:8]

            c_out_dir = args.out / "cohorts" / modality / cid
            c_out_dir.mkdir(parents=True, exist_ok=True)

            pp31 = extract_parent_protein_31panel(engine, rna_q)
            np.savez_compressed(
                c_out_dir / "cytassist_parent_protein_pred.npz",
                sample_ids=sids,
                genes=pp31["genes"],
                pred_parent_protein=pp31["pred_parent_protein"],
            )

            out = engine.decode_cohort(rna_q, gids, is_direct_z=is_direct_z, batch_size=args.batch_size)
            gid_str = str(int(gids[0]))

            common_attrs = {
                "cohort_id": cid,
                "modality": modality,
                "species": species,
                "bundle_sha256": engine.bundle_sha256,
                "git_commit": args.git_commit,
                "assigned_gid": gid_str,
                "uncentered": True,
                "dtype": "float32",
                "n_samples": int(len(sids)),
            }
            dist_sensors = {k: array_dist_sensors(v) for k, v in out.items()}

            file_records: Dict[str, Dict[str, Any]] = {}
            for fname, dname, fkeys, gsyms, is_enz in [
                ("Y_total_133113.h5", "Y_total_133113", engine.cat_site_keys, engine.cat_gene_symbols, False),
                ("Y_total.h5", "Y_total", engine.scored_site_keys, engine.scored_gene_symbols, False),
                ("D_shared.h5", "D_shared", engine.scored_site_keys, engine.scored_gene_symbols, False),
                ("F0.h5", "F0", engine.scored_site_keys, engine.scored_gene_symbols, False),
                ("P_pathway.h5", "P_pathway", enz_names_arr, engine.enzyme_hgnc_422, True),
                ("K_direct.h5", "K_direct", enz_names_arr, engine.enzyme_hgnc_422, True),
            ]:
                f_sha, f_bytes = write_readout_h5(
                    c_out_dir / fname, dname, out[dname], sids, fkeys, gsyms, is_enz, {**common_attrs, "readout": dname}
                )
                file_records[dname] = {"file": fname, "sha256": f_sha, "bytes": f_bytes}
                if dname == "Y_total_133113":
                    if cid.startswith("TenX.CytAssist_"):
                        r_a2, r_a3 = compute_tenx_cytassist_a2_a3_rows(
                            cid, out["Y_total_133113"], engine.cat_gene_symbols, pp31,
                            CACHE_DIR, rng_a2, n_perm=100 if is_smoke else 1000,
                        )
                        tenx_a2_rows.extend(r_a2)
                        tenx_a3_rows.extend(r_a3)
                    out.pop("Y_total_133113", None)
                    gc.collect()

            missing_vocab_genes = engine.proj.vocab[~present_vocab_mask].tolist()
            (c_out_dir / "missing_vocab_genes.txt").write_text("\n".join(missing_vocab_genes) + ("\n" if missing_vocab_genes else ""), encoding="utf-8")

            enz_vcols = engine.enzyme_vocab_cols_422
            enz_present_mask = np.array([(vc >= 0 and bool(present_vocab_mask[vc])) for vc in enz_vcols], dtype=bool)
            missing_enz_hgnc = engine.enzyme_hgnc_422[~enz_present_mask].tolist()
            n_var_ppath = int((np.nanstd(out["P_pathway"], axis=0) > 1e-6).sum()) if len(sids) >= 2 else 0
            n_var_kdir = int((np.nanstd(out["K_direct"], axis=0) > 1e-6).sum()) if len(sids) >= 2 else 0

            own_enz_mrna = np.full((len(sids), 422), np.nan, dtype=np.float32)
            own_enz_mrna[:, enz_present_mask] = rna_q[:, enz_vcols[enz_present_mask]]
            corr_ppath_mrna = colwise_corr_median(out["P_pathway"], own_enz_mrna)
            corr_kdir_mrna = colwise_corr_median(out["K_direct"], own_enz_mrna)

            par_cols = engine.scored_parent_vocab_cols
            par_mrna = np.full((len(sids), 33101), np.nan, dtype=np.float32)
            valid_pc = np.array([(vc >= 0 and bool(present_vocab_mask[vc])) for vc in par_cols], dtype=bool)
            par_mrna[:, valid_pc] = rna_q[:, par_cols[valid_pc]]
            corr_dsh_par_mrna = colwise_corr_median(out["D_shared"], par_mrna)
            corr_dsh_f0 = colwise_corr_median(out["D_shared"], out["F0"])
            corr_ytot_f0 = colwise_corr_median(out["Y_total"], out["F0"])

            wall_c = round(time.time() - tc, 2)
            tot_bytes = sum(v["bytes"] for v in file_records.values())
            sum_row = {
                "cohort_id": cid,
                "modality": modality,
                "species": species,
                "assigned_gid": gid_str,
                "n_samples": int(len(sids)),
                "n_present_vocab_genes": int(present_vocab_mask.sum()),
                "n_missing_vocab_genes": int((~present_vocab_mask).sum()),
                "vocab_coverage": round(float(present_vocab_mask.mean()), 4),
                "raw_input_nan_fraction": raw_nan_frac,
                "n_present_enzymes_422": int(enz_present_mask.sum()),
                "n_missing_enzymes_422": int((~enz_present_mask).sum()),
                "n_varying_enzymes_P_pathway": n_var_ppath,
                "n_varying_enzymes_K_direct": n_var_kdir,
                "Y_total_mean": dist_sensors["Y_total"]["mean"],
                "Y_total_std": dist_sensors["Y_total"]["std"],
                "Y_total_gt6sd": dist_sensors["Y_total"]["gt_6sd_fraction"],
                "Y_total_nan": dist_sensors["Y_total"]["nan_fraction"],
                "D_shared_mean": dist_sensors["D_shared"]["mean"],
                "D_shared_std": dist_sensors["D_shared"]["std"],
                "D_shared_gt6sd": dist_sensors["D_shared"]["gt_6sd_fraction"],
                "P_pathway_mean": dist_sensors["P_pathway"]["mean"],
                "P_pathway_std": dist_sensors["P_pathway"]["std"],
                "K_direct_mean": dist_sensors["K_direct"]["mean"],
                "K_direct_std": dist_sensors["K_direct"]["std"],
                "med_r_ppath_mrna": corr_ppath_mrna["median_pearson"],
                "med_rho_ppath_mrna": corr_ppath_mrna["median_spearman"],
                "med_r_KDIR_mrna": corr_kdir_mrna["median_pearson"],
                "med_r_Dshared_parent_mrna": corr_dsh_par_mrna["median_pearson"],
                "med_rho_Dshared_parent_mrna": corr_dsh_par_mrna["median_spearman"],
                "med_r_Dshared_F0": corr_dsh_f0["median_pearson"],
                "med_r_Ytotal_F0": corr_ytot_f0["median_pearson"],
                "total_h5_bytes": tot_bytes,
                "wall_s": wall_c,
            }
            summary_rows.append(sum_row)

            prov = {
                "cohort_id": cid,
                "modality": modality,
                "species": species,
                "bundle_path": str(BUNDLE_PATH),
                "bundle_sha256": engine.bundle_sha256,
                "git_commit": args.git_commit,
                "assigned_gid": gid_str,
                "uncentered": True,
                "dtype": "float32",
                "input_path": in_path,
                "input_sha256": in_sha,
                "n_samples": int(len(sids)),
                "n_input_genes_raw": n_input_raw,
                "missingness": {
                    "n_present_vocab_genes": int(present_vocab_mask.sum()),
                    "n_missing_vocab_genes": int((~present_vocab_mask).sum()),
                    "vocab_coverage_fraction": round(float(present_vocab_mask.mean()), 6),
                    "raw_input_nan_fraction": raw_nan_frac,
                    "missing_vocab_genes_file": "missing_vocab_genes.txt",
                    "n_present_enzymes_422": int(enz_present_mask.sum()),
                    "n_missing_enzymes_422": int((~enz_present_mask).sum()),
                    "missing_enzymes_422_hgnc": missing_enz_hgnc,
                },
                "sensors": {
                    "distributions": dist_sensors,
                    "n_varying_enzymes_422_P_pathway": n_var_ppath,
                    "n_varying_enzymes_422_K_direct": n_var_kdir,
                    "correlations_vs_baselines": {
                        "P_pathway_vs_own_mrna": corr_ppath_mrna,
                        "K_direct_vs_own_mrna": corr_kdir_mrna,
                        "D_shared_vs_parent_mrna": corr_dsh_par_mrna,
                        "D_shared_vs_F0": corr_dsh_f0,
                        "Y_total_vs_F0": corr_ytot_f0,
                    },
                },
                "files": file_records,
                "summary_row": sum_row,
            }
            (c_out_dir / "sensors_and_provenance.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            (c_out_dir / "README.md").write_text(
                f"# SCP2000 Atlas v2 Cohort: `{cid}`\n\n"
                f"- **Modality**: `{modality}` (`species={species}`)\n"
                f"- **Samples / Spots**: `{len(sids)}` (`gid={gid_str}`)\n"
                f"- **Bundle SHA-256**: `{engine.bundle_sha256}`\n"
                f"- **Centering & Precision**: Uncentered log2 scale (`float32`)\n"
                f"- **Vocab Coverage**: `{int(present_vocab_mask.sum())} / 19,938` (`{present_vocab_mask.mean():.2%}`)\n",
                encoding="utf-8",
            )

            for k_row in range(min(32, len(sids))):
                pred_sample_rows.append({
                    "y_true": float(out["F0"][k_row, 0]),
                    "y_pred": float(out["Y_total"][k_row, 0]),
                    "y_base": float(out["F0"][k_row, 0]),
                    "stratum": cid,
                    "modality": modality,
                    "cohort_id": cid,
                })
            log_sensor(
                ci,
                n_samples=len(sids),
                vocab_cov=float(present_vocab_mask.mean()),
                y_std=float(dist_sensors["Y_total"]["std"] or 0.0),
                dsh_std=float(dist_sensors["D_shared"]["std"] or 0.0),
                ppath_std=float(dist_sensors["P_pathway"]["std"] or 0.0),
                var_enz=n_var_ppath,
            )
            print(
                f"[Spatial {ci+1}/{n_total_c}] {cid} (n={len(sids)}, gid={gid_str}, pp31={len(pp31['genes'])}) -> {tot_bytes/1e6:.1f} MB in {wall_c:.1f}s",
                flush=True,
            )
            del out
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    repro: Dict[str, Any] = {"smoke": is_smoke}
    if not is_smoke:
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)
        with h5py.File(SHARD_H5, "r") as hf:
            rq0 = np.asarray(hf["cohorts/c_0002/rna_q"][:], dtype=np.float32)
            gids0 = np.asarray(hf["cohorts/c_0002/gids"][:], dtype=np.int64)
            cid0 = str(hf["cohorts/c_0002"].attrs["cohort_id"])
            mod0 = str(hf["cohorts/c_0002"].attrs["modality"])
        rz0 = runner.proj.quantile_to_fit_z(rq0, within_cohort_center=False)
        pred0 = runner.predict(rz0, gids0, materialize_sites=True, batch_size=128)
        c_dir0 = args.out / "cohorts" / mod0 / cid0
        with h5py.File(c_dir0 / "K_direct.h5", "r") as hf:
            kdir_h5 = np.asarray(hf["K_direct"][:], dtype=np.float32)
        with h5py.File(c_dir0 / "Y_total.h5", "r") as hf:
            yt_h5 = np.asarray(hf["Y_total"][:], dtype=np.float32)
        diff_e = float(np.max(np.abs(pred0["E"] - kdir_h5)))
        diff_y = float(np.max(np.abs(pred0["Y"] - yt_h5)))
        assert diff_e < 1e-4, f"K_direct diff {diff_e} >= 1e-4"
        assert diff_y < 1e-4, f"Y_total diff {diff_y} >= 1e-4"
        repro.update({
            "verified_cohort": cid0,
            "n_spots_checked": int(len(rq0)),
            "max_abs_diff_K_direct": diff_e,
            "max_abs_diff_Y_total": diff_y,
        })

    # Write TABLE_A2 & TABLE_A3 for 10x CytAssist so step2b runs cleanly with zero missing files
    if tenx_a2_rows or tenx_a3_rows:
        for tdir in (EXP_WORK_DIR / "tables", args.out / "tables"):
            tdir.mkdir(parents=True, exist_ok=True)
            if tenx_a2_rows:
                df_a2 = pd.DataFrame(tenx_a2_rows)
                df_a2["bh_fdr_q_pred_phospho"] = np.round(_bh_fdr(df_a2["pearson_p_pred_phospho"].to_numpy()), 6)
                df_a2["bh_fdr_q_morans_pred_phospho"] = np.round(_bh_fdr(df_a2["morans_perm_p_1000x_pred_phospho"].to_numpy()), 6)
                df_a2.to_csv(tdir / "TABLE_A2_TENX_CYTASSIST_SPOT_VALIDATION.tsv", sep="\t", index=False)
            if tenx_a3_rows:
                df_a3 = pd.DataFrame(tenx_a3_rows)
                df_a3["bh_fdr_q_vs_PECAM1"] = np.round(_bh_fdr(df_a3["p_vs_PECAM1_antibody"].to_numpy()), 6)
                df_a3["bh_fdr_q_vs_ACTA2"] = np.round(_bh_fdr(df_a3["p_vs_ACTA2_antibody"].to_numpy()), 6)
                df_a3["bh_fdr_q_vs_EPCAM"] = np.round(_bh_fdr(df_a3["p_vs_EPCAM_antibody"].to_numpy()), 6)
                df_a3.to_csv(tdir / "TABLE_A3_TENX_CYTASSIST_FGFR1_KDR_VASCULAR_COLOCALIZATION.tsv", sep="\t", index=False)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(args.out / "SHARD_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(pred_sample_rows).to_csv(args.out / "predictions.tsv", sep="\t", index=False)
    (args.out / "V2RUNNER_REPRO_AUDIT.json").write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")

    metrics = {
        "n_cohorts_done": int(len(df_sum)),
        "n_spatial_units_done": int(df_sum["n_samples"].sum()) if len(df_sum) else 0,
        "median_vocab_coverage": round(float(df_sum["vocab_coverage"].median()), 4) if len(df_sum) else 0.0,
        "max_Y_total_nan": float(df_sum["Y_total_nan"].max()) if len(df_sum) else 0.0,
        "median_Y_total_gt6sd": round(float(df_sum["Y_total_gt6sd"].median()), 6) if len(df_sum) else 0.0,
        "median_varying_enzymes_K_direct": float(df_sum.loc[df_sum["n_samples"] >= 2, "n_varying_enzymes_K_direct"].median()) if len(df_sum) else 422.0,
        "total_h5_gb": round(float(df_sum["total_h5_bytes"].sum()) / 1e9, 3) if len(df_sum) else 0.0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    if "max_abs_diff_K_direct" in repro:
        metrics["repro_max_abs_diff_K_direct"] = repro["max_abs_diff_K_direct"]
        metrics["repro_max_abs_diff_Y_total"] = repro["max_abs_diff_Y_total"]
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[Spatial Co-Profiling GPU Decode] ALL DONE: {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
