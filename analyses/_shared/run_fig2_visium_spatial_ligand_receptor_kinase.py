#!/usr/bin/env python3
"""Decodes individual Visium spatial transcriptomics spots across human carcinomas and melanoma with the frozen ensemble checkpoint, without spatial smoothing, to test paracrine ligand-to-receptor kinase activation across hexagonal neighborhood rings. By controlling for autocrine ligand, receptor mRNA, and sequencing depth, it assesses spatial distance decay, receptor dropout rescue, and downstream transcriptional responses."""
from __future__ import annotations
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
    os.environ.setdefault(_k, "6")
import torch
torch.set_num_threads(max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 6)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # type: ignore[assignment]

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, spatial, stats

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    str((Path(__file__).resolve().parents[2] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[2] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[2] / "src")),
    str(CODE_ROOT),
    str((Path(__file__).resolve().parents[2] / "analyses/_shared")),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v2_inference as V2I

DEFAULT_BUNDLE = WS / "weights/scp2000_frozen_ensemble.pt"
DEFAULT_OUT = WS / "experiments/bulk/fig2_spatial_ligand_receptor_20261129"

PARACRINE_AXES: List[Dict[str, Any]] = [
    {"axis_id": "TGFB1_to_TGFBR1", "ligand": "TGFB1", "receptor": "TGFBR1", "sender_compartment": "stromal_fibroblast", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["SERPINE1", "TAGLN", "CTGF", "CCN2", "PMEPA1", "SMAD7", "FN1", "TGFBI", "ITGB6", "LAMC2"]},
    {"axis_id": "TGFB1_to_TGFBR2", "ligand": "TGFB1", "receptor": "TGFBR2", "sender_compartment": "stromal_fibroblast", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["SERPINE1", "TAGLN", "CCN2", "PMEPA1", "SMAD7", "FN1", "TGFBI", "ITGB6", "LAMC2"]},
    {"axis_id": "VEGFA_to_KDR", "ligand": "VEGFA", "receptor": "KDR", "sender_compartment": "malignant_epithelial", "receiver_compartment": "endothelial",
     "downstream_targets": ["ESM1", "ANGPT2", "DLL4", "NID2", "COL4A1", "COL4A2", "INSR", "KCNE3", "PLVAP", "HSPG2"]},
    {"axis_id": "VEGFA_to_FLT1", "ligand": "VEGFA", "receptor": "FLT1", "sender_compartment": "malignant_epithelial", "receiver_compartment": "endothelial",
     "downstream_targets": ["ESM1", "ANGPT2", "DLL4", "NID2", "COL4A1", "COL4A2", "PLVAP", "HSPG2"]},
    {"axis_id": "AREG_to_EGFR", "ligand": "AREG", "receptor": "EGFR", "sender_compartment": "stromal_or_tumor", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["DUSP6", "DUSP4", "SPRY2", "SPRY4", "ETV4", "ETV5", "PHLDA1", "PHLDA2", "FOSL1", "IER3"]},
    {"axis_id": "TGFA_to_EGFR", "ligand": "TGFA", "receptor": "EGFR", "sender_compartment": "stromal_or_tumor", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["DUSP6", "DUSP4", "SPRY2", "SPRY4", "ETV4", "ETV5", "PHLDA1", "PHLDA2", "FOSL1", "IER3"]},
    {"axis_id": "HBEGF_to_EGFR", "ligand": "HBEGF", "receptor": "EGFR", "sender_compartment": "myeloid_stromal", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["DUSP6", "DUSP4", "SPRY2", "SPRY4", "ETV4", "ETV5", "PHLDA1", "PHLDA2", "FOSL1"]},
    {"axis_id": "EGF_to_EGFR", "ligand": "EGF", "receptor": "EGFR", "sender_compartment": "stromal_or_tumor", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["DUSP6", "DUSP4", "SPRY2", "SPRY4", "ETV4", "ETV5", "PHLDA1", "FOSL1"]},
    {"axis_id": "AREG_to_ERBB2", "ligand": "AREG", "receptor": "ERBB2", "sender_compartment": "stromal_or_tumor", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["DUSP6", "SPRY2", "ETV4", "ETV5", "PHLDA2", "CCND1", "MYC"]},
    {"axis_id": "HGF_to_MET", "ligand": "HGF", "receptor": "MET", "sender_compartment": "stromal_fibroblast", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["ETV1", "ETV4", "ETV5", "DUSP6", "SPRY2", "LAMC2", "PLAUR", "MMP1", "SERPINE1"]},
    {"axis_id": "FGF2_to_FGFR1", "ligand": "FGF2", "receptor": "FGFR1", "sender_compartment": "stromal_fibroblast", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["SPRY2", "SPRY4", "DUSP6", "ETV4", "ETV5", "FGFR1OP"]},
    {"axis_id": "FGF7_to_FGFR2", "ligand": "FGF7", "receptor": "FGFR2", "sender_compartment": "stromal_fibroblast", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["SPRY2", "SPRY4", "DUSP6", "ETV4", "ETV5", "PHLDA1"]},
    {"axis_id": "PDGFB_to_PDGFRB", "ligand": "PDGFB", "receptor": "PDGFRB", "sender_compartment": "endothelial", "receiver_compartment": "stromal_fibroblast",
     "downstream_targets": ["ACTA2", "TAGLN", "RGS5", "NOTCH3", "MCAM", "COL1A1", "COL3A1", "SERPINE1"]},
    {"axis_id": "GAS6_to_AXL", "ligand": "GAS6", "receptor": "AXL", "sender_compartment": "myeloid_stromal", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["VIM", "SNAI2", "ZEB1", "FN1", "SERPINE1", "THBS1", "CYR61", "CCN1"]},
    {"axis_id": "IGF1_to_IGF1R", "ligand": "IGF1", "receptor": "IGF1R", "sender_compartment": "stromal_fibroblast", "receiver_compartment": "malignant_epithelial",
     "downstream_targets": ["IRS1", "IRS2", "CCND1", "MYC", "HK2", "LDHA", "SCD"]},
]

COMPARTMENT_MARKERS: Dict[str, List[str]] = {
    "malignant_epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4", "CLDN7", "MUC1", "CA9"],
    "stromal_fibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "POSTN", "THY1", "TAGLN"],
    "endothelial": ["PECAM1", "VWF", "CDH5", "CLDN5", "PLVAP", "ENG", "ACKR1", "RAMP2"],
    "myeloid_stromal": ["CD68", "CD14", "C1QA", "C1QB", "APOE", "LYZ", "TYROBP", "COL1A1", "DCN"],
}


def verify_bundle_sha256(bundle_path: Path, expected_prefix: str = "091c6ea2") -> str:
    h = hashlib.sha256()
    with bundle_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    dig = h.hexdigest()
    if not dig.startswith(expected_prefix):
        raise RuntimeError(f"Bundle sha256 mismatch: got {dig}, expected prefix {expected_prefix}")
    return dig


def residualize_ols(y: np.ndarray, X_cov: np.ndarray) -> np.ndarray:
    """Residualize y [N] against covariates X_cov [N, p] (automatically adding intercept)."""
    N = len(y)
    A = np.column_stack([np.ones(N, dtype=np.float64), X_cov.astype(np.float64)])
    beta, _, _, _ = np.linalg.lstsq(A, y.astype(np.float64), rcond=None)
    return y.astype(np.float64) - (A @ beta)


def partial_corr_stats(y: np.ndarray, x: np.ndarray, covs: np.ndarray) -> Tuple[float, float, float]:
    """Exact partial Pearson r, t-stat, and two-sided p-value of y on x controlling for covs [N, p]."""
    ok = np.isfinite(y) & np.isfinite(x) & np.all(np.isfinite(covs), axis=1)
    n = int(ok.sum())
    p_cov = covs.shape[1]
    if n < p_cov + 15:
        return np.nan, np.nan, np.nan
    yr = residualize_ols(y[ok], covs[ok])
    xr = residualize_ols(x[ok], covs[ok])
    sy, sx = float(np.std(yr)), float(np.std(xr))
    if sy <= 1e-10 or sx <= 1e-10:
        return 0.0, 0.0, 1.0
    r = float(np.corrcoef(yr, xr)[0, 1])
    df = max(1, n - p_cov - 2)
    t_val = r * math.sqrt(df / max(1.0 - r * r, 1e-12))
    p_val = float(2.0 * stats.t.sf(abs(t_val), df=df))
    return r, t_val, p_val


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(arr, np.nan)
    ok = np.isfinite(arr)
    if not ok.any():
        return out
    pv = np.clip(arr[ok], 0.0, 1.0)
    m = len(pv)
    ord_i = np.argsort(pv)
    q = pv[ord_i] * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    res = np.empty_like(pv)
    res[ord_i] = np.clip(q, 0.0, 1.0)
    out[ok] = res
    return out


def select_diverse_visium_cohorts(man_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Deterministically select 16 diverse primary human 10x Visium tumor slides:
       4 Breast Carcinoma + 4 Colorectal Carcinoma + 5 Clear-Cell/Nonpapillary Renal Cell Carcinoma + 3 Skin Tumor (BCC/Melanoma collection)."""
    sp = man_df[(man_df["modality"] == "spatial") & (man_df["species"] == "human") & (man_df["input_path"].str.endswith(".h5ad", na=False))].copy()
    selected: List[Dict[str, Any]] = []
    seen_paths = set()
    quotas = {"breast": 4, "colorectal": 4, "renal": 5, "skin": 3}
    counts = defaultdict(int)

    for _, r in sp.sort_values("cohort_id").iterrows():
        p = Path(str(r["input_path"]))
        if not p.is_file() or str(p) in seen_paths:
            continue
        ct_raw = str(r["cancer_or_tissue"]).lower()
        if any(k in ct_raw for k in ("breast", "brca", "ductal")):
            cat = "breast"
        elif any(k in ct_raw for k in ("colorectal", "crc", "colon")):
            cat = "colorectal"
        elif any(k in ct_raw for k in ("renal", "kirc", "rcc")):
            cat = "renal"
        elif any(k in ct_raw for k in ("bcc",)):
            cat = "skin"
        else:
            continue
        if counts[cat] >= quotas[cat]:
            continue
        n_raw = int(r["n_raw_cells_or_spots"]) if pd.notna(r["n_raw_cells_or_spots"]) else 0
        if cat != "skin" and not (1500 <= n_raw <= 12500):
            continue
        seen_paths.add(str(p))
        counts[cat] += 1
        selected.append({
            "cohort_id": str(r["cohort_id"]),
            "assigned_gid": max(1000, int(r["assigned_gid"])) if pd.notna(r["assigned_gid"]) else (5200 + len(selected)),
            "cancer_category": cat,
            "cancer_or_tissue": str(r["cancer_or_tissue"]),
            "input_path": p,
        })

    skin_dir = WS / "01_data/02_processed/atlas/single_cell_project/cellxgene/cancer_atlas/skin_melanoma/34f12de7-c5e5-4813-a136-832677f98ac8"
    extra_skin = [
        ("skin_visium_bcc_nose_A", 5301, "basal cell carcinoma (skin_melanoma collection)", skin_dir / "4b8b655f-5a5a-4393-b900-0f0700f71444.h5ad"),
        ("skin_visium_bcc_cheek_B", 5302, "basal cell carcinoma (skin_melanoma collection)", skin_dir / "67f3332e-fbfa-4b93-be06-ff909baf1ca3.h5ad"),
    ]
    for cid, gid, ct_lbl, p in extra_skin:
        if counts["skin"] < quotas["skin"] and p.is_file() and str(p) not in seen_paths:
            seen_paths.add(str(p))
            counts["skin"] += 1
            selected.append({
                "cohort_id": cid,
                "assigned_gid": gid,
                "cancer_category": "skin",
                "cancer_or_tissue": ct_lbl,
                "input_path": p,
            })
    return selected


def load_visium_slide_raw_cpm(h5ad_path: Path) -> Optional[Dict[str, Any]]:
    """Extract raw UMI counts (`adata.raw` if present, else `adata.X` verified non-negative counts), filter `in_tissue` & `UMI >= 500`,
    and return linear CPM + spatial coordinates."""
    adata = ad.read_h5ad(h5ad_path)
    if "spatial" not in adata.obsm:
        return None
    coords_all = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]

    if adata.raw is not None:
        X_mat = adata.raw.X
        var_df = adata.raw.var
        raw_source = "adata.raw.X"
    else:
        X_mat = adata.X
        var_df = adata.var
        raw_source = "adata.X"

    if "feature_name" in var_df.columns:
        g_syms = [str(x).strip().upper() for x in var_df["feature_name"]]
    elif "gene_symbols" in var_df.columns:
        g_syms = [str(x).strip().upper() for x in var_df["gene_symbols"]]
    elif "gene_name" in var_df.columns:
        g_syms = [str(x).strip().upper() for x in var_df["gene_name"]]
    else:
        g_syms = [str(x).strip().upper() for x in var_df.index]

    X_dense = X_mat.toarray().astype(np.float32) if sparse.issparse(X_mat) else np.asarray(X_mat, dtype=np.float32)
    X_dense = np.maximum(np.nan_to_num(X_dense, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    nz_sample = X_dense[:min(100, len(X_dense))]
    nz_vals = nz_sample[nz_sample > 0]
    if len(nz_vals) > 0:
        int_frac = float(np.mean(np.abs(nz_vals - np.round(nz_vals)) < 1e-3))
        if float(np.max(nz_vals)) < 25.0 and int_frac < 0.15:
            X_dense = np.expm1(X_dense).astype(np.float32)
            raw_source += "_expm1"

    spot_umi = X_dense.sum(axis=1, dtype=np.float64)
    in_tiss = np.ones(len(X_dense), dtype=bool)
    if "in_tissue" in adata.obs.columns:
        it_col = pd.to_numeric(adata.obs["in_tissue"], errors="coerce").fillna(1).to_numpy()
        if (it_col == 1).sum() >= 200:
            in_tiss = it_col == 1

    keep = in_tiss & np.isfinite(coords_all).all(axis=1) & (spot_umi >= 500.0)
    if int(keep.sum()) < 250:
        return None

    X_keep = X_dense[keep]
    umi_keep = spot_umi[keep]
    coords_keep = coords_all[keep]
    X_cpm = (X_keep / umi_keep[:, None].astype(np.float32) * 1e6).astype(np.float32)

    dmat = spatial.distance.cdist(coords_keep, coords_keep)
    np.fill_diagonal(dmat, np.inf)
    nn1 = np.min(dmat, axis=1)
    pitch = float(np.median(nn1[np.isfinite(nn1)]))
    if not np.isfinite(pitch) or pitch <= 0:
        return None

    def _row_norm_adj(lo_f: float, hi_f: float) -> Tuple[sparse.csr_matrix, np.ndarray]:
        m = (dmat >= lo_f * pitch) & (dmat <= hi_f * pitch)
        deg = m.sum(axis=1).astype(np.float32)
        rows, cols = np.nonzero(m)
        vals = 1.0 / np.maximum(deg[rows], 1.0)
        W = sparse.csr_matrix((vals, (rows, cols)), shape=dmat.shape, dtype=np.float32)
        return W, deg > 0

    W_r1, has_r1 = _row_norm_adj(0.50, 1.45)
    W_r2, has_r2 = _row_norm_adj(1.45, 2.45)
    W_r3, has_r3 = _row_norm_adj(2.45, 3.45)
    W_dist, has_dist = _row_norm_adj(5.00, 8.00)

    return {
        "n_spots": int(keep.sum()),
        "pitch": pitch,
        "raw_source": raw_source,
        "median_umi": float(np.median(umi_keep)),
        "gene_names": g_syms,
        "X_raw": X_keep,
        "X_cpm": X_cpm,
        "log10_umi": np.log10(np.maximum(umi_keep, 1.0)).astype(np.float32),
        "coords": coords_keep,
        "W_r1": W_r1, "has_r1": has_r1,
        "W_r2": W_r2, "has_r2": has_r2,
        "W_r3": W_r3, "has_r3": has_r3,
        "W_dist": W_dist, "has_dist": has_dist,
    }


def _arr_sensor(arr: np.ndarray) -> Dict[str, float]:
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"mean": np.nan, "std": np.nan, "gt6sd_rate": np.nan, "nan_rate": 1.0}
    mu = float(np.mean(fin))
    sd = float(np.std(fin))
    gt6 = float(np.mean(np.abs(fin - mu) > 6.0 * max(sd, 1e-8)))
    return {
        "mean": round(mu, 5),
        "std": round(sd, 5),
        "gt6sd_rate": round(gt6, 6),
        "nan_rate": round(float(1.0 - fin.size / max(arr.size, 1)), 6),
    }


def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bundle_sha = verify_bundle_sha256(args.bundle, "091c6ea2")
    man_tsv = WS / "01_data/03_results/atlas_v2/manifests/ATLAS_V2_COHORT_MANIFEST.tsv"
    man_df = pd.read_csv(man_tsv, sep="\t")
    slides_meta = select_diverse_visium_cohorts(man_df)

    for fp in [args.bundle, man_tsv, (Path(__file__).resolve().parents[2] / "src/shared_program/kinase_hgnc_reference.tsv")] + [s["input_path"] for s in slides_meta]:
        with open(fp, "rb") as fh:
            fh.read(16)

    if is_smoke:
        slides_meta = slides_meta[:2]

    runner = V2I.V2Runner(bundle_path=args.bundle, ws=WS, code_root=CODE_ROOT, device=args.device)
    emap_df = pd.read_csv((Path(__file__).resolve().parents[2] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    raw_hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    hgnc_to_eidx: Dict[str, int] = {}
    for i, hk in enumerate(raw_hgnc_422):
        hgnc_to_eidx.setdefault(hk, i)

    rec_to_site_cols: Dict[str, np.ndarray] = {}
    scored_genes = [runner.uniprot_acc_to_gene.get(str(k).split(":")[0], str(k).split(":")[0].upper()) for k in runner.scored_site_keys]
    for ax in PARACRINE_AXES:
        rc = ax["receptor"]
        if rc not in rec_to_site_cols:
            cols_rc = [idx for idx, gn in enumerate(scored_genes) if gn == rc]
            rec_to_site_cols[rc] = np.asarray(cols_rc, dtype=np.int64)

    sensor_rows: List[Dict[str, Any]] = []
    per_slide_rows: List[Dict[str, Any]] = []
    pooled_store: Dict[str, Dict[str, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    plot_cache: Dict[str, np.ndarray] = {}
    rng = np.random.default_rng(20261129)

    uniq_ligs = sorted({ax["ligand"] for ax in PARACRINE_AXES})
    uniq_recs = sorted({ax["receptor"] for ax in PARACRINE_AXES})
    plot_cache["ligands"] = np.asarray(uniq_ligs, dtype=str)
    plot_cache["receptors"] = np.asarray(uniq_recs, dtype=str)

    n_total_spots_decoded = 0
    for s_idx, sm in enumerate(slides_meta):
        sl = load_visium_slide_raw_cpm(sm["input_path"])
        if sl is None:
            continue
        if is_smoke and sl["n_spots"] > 400:
            sub_n = 400
            sl["X_raw"] = sl["X_raw"][:sub_n]
            sl["X_cpm"] = sl["X_cpm"][:sub_n]
            sl["log10_umi"] = sl["log10_umi"][:sub_n]
            sl["coords"] = sl["coords"][:sub_n]
            sl["n_spots"] = sub_n
            dmat_s = spatial.distance.cdist(sl["coords"], sl["coords"])
            np.fill_diagonal(dmat_s, np.inf)
            p_s = sl["pitch"]
            for rk, (lf, hf_v) in [("r1", (0.5, 1.45)), ("r2", (1.45, 2.45)), ("r3", (2.45, 3.45)), ("dist", (5.0, 8.0))]:
                mm = (dmat_s >= lf * p_s) & (dmat_s <= hf_v * p_s)
                dg = mm.sum(1).astype(np.float32)
                rr, cc = np.nonzero(mm)
                sl[f"W_{rk}"] = sparse.csr_matrix((1.0 / np.maximum(dg[rr], 1.0), (rr, cc)), shape=dmat_s.shape, dtype=np.float32)
                sl[f"has_{rk}"] = dg > 0

        rna_z, rna_audit = runner.map_rna_to_fit_z(sl["X_cpm"], sl["gene_names"], input_kind="cpm", within_cohort_center=False)
        gids = np.full(sl["n_spots"], sm["assigned_gid"], dtype=np.int64)
        f0_mat = runner.compute_f0_33k(rna_z)
        pri, dp = runner.proj.build_priors_and_dp(rna_z, gids)
        pred = runner.predict(rna_z, gids, f0_33k=f0_mat, priors_dp=(pri, dp), batch_size=512)
        e_tot = pred["E"].astype(np.float64)
        e_indep = pred["P_pathway"].astype(np.float64)
        y_mat = pred["Y"]
        dsh_mat = pred["D_shared"]

        s_kdir = _arr_sensor(e_tot)
        s_etr = _arr_sensor(e_indep)
        s_yt = _arr_sensor(y_mat)
        s_dsh = _arr_sensor(dsh_mat)
        s_f0 = _arr_sensor(f0_mat)
        n_var_kdir = int(np.sum(np.std(e_tot, axis=0) > 1e-6))
        n_var_etr = int(np.sum(np.std(e_indep, axis=0) > 1e-6))

        g_cols: Dict[str, List[int]] = defaultdict(list)
        for j, gn in enumerate(sl["gene_names"]):
            g_cols[gn].append(j)

        def _gene_expr(sym: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
            if sym not in g_cols:
                return None, None
            cs = g_cols[sym]
            cpm_v = sl["X_cpm"][:, cs[0]] if len(cs) == 1 else np.mean(sl["X_cpm"][:, cs], axis=1)
            umi_v = sl["X_raw"][:, cs[0]] if len(cs) == 1 else np.sum(sl["X_raw"][:, cs], axis=1)
            return np.log2(np.maximum(cpm_v, 0.0) + 1.0).astype(np.float64), umi_v.astype(np.float64)

        own_r_kdir, own_r_etr = [], []
        for kj, hk in enumerate(raw_hgnc_422):
            gl, _ = _gene_expr(hk)
            if gl is not None and np.std(gl) > 1e-6:
                if np.std(e_tot[:, kj]) > 1e-6:
                    own_r_kdir.append(float(np.corrcoef(e_tot[:, kj], gl)[0, 1]))
                if np.std(e_indep[:, kj]) > 1e-6:
                    own_r_etr.append(float(np.corrcoef(e_indep[:, kj], gl)[0, 1]))

        sensor_rows.append({
            "cohort_id": sm["cohort_id"],
            "assigned_gid": sm["assigned_gid"],
            "cancer_category": sm["cancer_category"],
            "cancer_or_tissue": sm["cancer_or_tissue"],
            "raw_count_source": sl["raw_source"],
            "n_spots": sl["n_spots"],
            "median_spot_umi": round(sl["median_umi"], 1),
            "pitch_px": round(sl["pitch"], 2),
            "vocab_genes_matched": rna_audit["genes_matched"],
            "vocab_hit_rate": rna_audit["gene_hit_rate"],
            "fit_z_mean": rna_audit["fit_z_mean"],
            "fit_z_std": rna_audit["fit_z_std"],
            "fit_z_gt6sd_rate": rna_audit["fit_z_gt6sd_rate"],
            "n_varying_enzymes_K_direct": n_var_kdir,
            "n_varying_enzymes_P_pathway": n_var_etr,
            "K_direct_mean": s_kdir["mean"], "K_direct_std": s_kdir["std"], "K_direct_gt6sd_rate": s_kdir["gt6sd_rate"], "K_direct_nan_rate": s_kdir["nan_rate"],
            "P_pathway_mean": s_etr["mean"], "P_pathway_std": s_etr["std"], "P_pathway_gt6sd_rate": s_etr["gt6sd_rate"], "P_pathway_nan_rate": s_etr["nan_rate"],
            "Y_total_mean": s_yt["mean"], "Y_total_std": s_yt["std"], "Y_total_gt6sd_rate": s_yt["gt6sd_rate"], "Y_total_nan_rate": s_yt["nan_rate"],
            "D_shared_mean": s_dsh["mean"], "D_shared_std": s_dsh["std"], "D_shared_gt6sd_rate": s_dsh["gt6sd_rate"],
            "F0_mean": s_f0["mean"], "F0_std": s_f0["std"], "F0_gt6sd_rate": s_f0["gt6sd_rate"],
            "median_r_direct_kin_own_mrna": round(float(np.median(own_r_kdir)), 4) if own_r_kdir else np.nan,
            "median_r_ppath_own_mrna": round(float(np.median(own_r_etr)), 4) if own_r_etr else np.nan,
        })

        rec_ytot_map: Dict[str, Optional[np.ndarray]] = {}
        rec_f0_map: Dict[str, Optional[np.ndarray]] = {}
        for rc in uniq_recs:
            sc_idx = rec_to_site_cols.get(rc, np.empty(0, dtype=np.int64))
            if len(sc_idx) > 0:
                rec_ytot_map[rc] = np.mean(y_mat[:, sc_idx], axis=1).astype(np.float64)
                rec_f0_map[rc] = np.mean(f0_mat[:, sc_idx], axis=1).astype(np.float64)
            else:
                rec_ytot_map[rc] = None
                rec_f0_map[rc] = None

        cid_k = sm["cohort_id"]
        plot_cache[f"{cid_k}__coords"] = sl["coords"].astype(np.float32)
        plot_cache[f"{cid_k}__pitch"] = np.asarray([sl["pitch"]], dtype=np.float32)
        plot_cache[f"{cid_k}__log10_umi"] = sl["log10_umi"].astype(np.float32)
        lig_mat_s = np.full((sl["n_spots"], len(uniq_ligs)), np.nan, dtype=np.float32)
        for li, lg in enumerate(uniq_ligs):
            gl, _ = _gene_expr(lg)
            if gl is not None:
                lig_mat_s[:, li] = gl.astype(np.float32)
        rec_log_s = np.full((sl["n_spots"], len(uniq_recs)), np.nan, dtype=np.float32)
        rec_umi_s = np.full((sl["n_spots"], len(uniq_recs)), np.nan, dtype=np.float32)
        rec_kdir_s = np.full((sl["n_spots"], len(uniq_recs)), np.nan, dtype=np.float32)
        rec_etr_s = np.full((sl["n_spots"], len(uniq_recs)), np.nan, dtype=np.float32)
        rec_f0_s = np.full((sl["n_spots"], len(uniq_recs)), np.nan, dtype=np.float32)
        rec_yt_s = np.full((sl["n_spots"], len(uniq_recs)), np.nan, dtype=np.float32)
        for ri, rc in enumerate(uniq_recs):
            rl, ru = _gene_expr(rc)
            if rl is not None:
                rec_log_s[:, ri] = rl.astype(np.float32)
                rec_umi_s[:, ri] = ru.astype(np.float32)
            if rc in hgnc_to_eidx:
                rec_kdir_s[:, ri] = e_tot[:, hgnc_to_eidx[rc]].astype(np.float32)
                rec_etr_s[:, ri] = e_indep[:, hgnc_to_eidx[rc]].astype(np.float32)
            if rec_f0_map[rc] is not None:
                rec_f0_s[:, ri] = rec_f0_map[rc].astype(np.float32)
                rec_yt_s[:, ri] = rec_ytot_map[rc].astype(np.float32)
        plot_cache[f"{cid_k}__lig_log2cpm"] = lig_mat_s
        plot_cache[f"{cid_k}__rec_log2cpm"] = rec_log_s
        plot_cache[f"{cid_k}__rec_umi"] = rec_umi_s
        plot_cache[f"{cid_k}__rec_kdir"] = rec_kdir_s
        plot_cache[f"{cid_k}__rec_ppath"] = rec_etr_s
        plot_cache[f"{cid_k}__rec_f0"] = rec_f0_s
        plot_cache[f"{cid_k}__rec_ytotal"] = rec_yt_s

        del pred, y_mat, dsh_mat, f0_mat, pri, dp
        n_total_spots_decoded += sl["n_spots"]

        comp_scores: Dict[str, np.ndarray] = {}
        for cname, mlist in COMPARTMENT_MARKERS.items():
            arrs = []
            for mg in mlist:
                gv, _ = _gene_expr(mg)
                if gv is not None:
                    arrs.append((gv - np.mean(gv)) / max(float(np.std(gv)), 1e-6))
            comp_scores[cname] = np.mean(arrs, axis=0) if arrs else np.zeros(sl["n_spots"], dtype=np.float64)
        comp_scores["stromal_or_tumor"] = np.maximum(comp_scores["stromal_fibroblast"], comp_scores["malignant_epithelial"])

        print(f"[Visium {s_idx+1}/{len(slides_meta)}] {sm['cohort_id']} ({sm['cancer_or_tissue']}): decoded {sl['n_spots']} spots (total={n_total_spots_decoded})", flush=True)

        for ax in PARACRINE_AXES:
            lig, rec = ax["ligand"], ax["receptor"]
            if rec not in hgnc_to_eidx:
                continue
            r_eidx = hgnc_to_eidx[rec]
            lig_log, lig_umi = _gene_expr(lig)
            rec_log, rec_umi = _gene_expr(rec)
            if lig_log is None or rec_log is None:
                continue
            if float((lig_umi > 0).mean()) < 0.03:
                continue

            nb_r1 = np.asarray(sl["W_r1"] @ lig_log, dtype=np.float64)
            nb_r2 = np.asarray(sl["W_r2"] @ lig_log, dtype=np.float64)
            nb_r3 = np.asarray(sl["W_r3"] @ lig_log, dtype=np.float64)
            nb_dist = np.asarray(sl["W_dist"] @ lig_log, dtype=np.float64)

            y_kdir = e_tot[:, r_eidx]
            y_indep = e_indep[:, r_eidx]
            y_f0 = rec_f0_map[rec]
            y_ytot = rec_ytot_map[rec]

            cov_mat = np.column_stack([rec_log, lig_log, sl["log10_umi"].astype(np.float64)])
            cov_no_rec = np.column_stack([lig_log, sl["log10_umi"].astype(np.float64)])
            valid_r1 = sl["has_r1"]
            m_r2 = valid_r1 & sl["has_r2"]
            m_r3 = valid_r1 & sl["has_r3"]
            m_dist = valid_r1 & sl["has_dist"]

            pr_kdir_r1, _, pp_kdir_r1 = partial_corr_stats(y_kdir[valid_r1], nb_r1[valid_r1], cov_mat[valid_r1])
            pr_kdir_r2, _, _ = partial_corr_stats(y_kdir[m_r2], nb_r2[m_r2], cov_mat[m_r2])
            pr_kdir_r3, _, _ = partial_corr_stats(y_kdir[m_r3], nb_r3[m_r3], cov_mat[m_r3])
            pr_kdir_dist, _, _ = partial_corr_stats(y_kdir[m_dist], nb_dist[m_dist], cov_mat[m_dist])

            pr_r1, _, pp_r1 = partial_corr_stats(y_indep[valid_r1], nb_r1[valid_r1], cov_mat[valid_r1])
            pr_r2, _, _ = partial_corr_stats(y_indep[m_r2], nb_r2[m_r2], cov_mat[m_r2])
            pr_r3, _, _ = partial_corr_stats(y_indep[m_r3], nb_r3[m_r3], cov_mat[m_r3])
            pr_dist, _, _ = partial_corr_stats(y_indep[m_dist], nb_dist[m_dist], cov_mat[m_dist])

            pr_rec_mrna_r1, _, pp_rec_mrna_r1 = partial_corr_stats(rec_log[valid_r1], nb_r1[valid_r1], cov_no_rec[valid_r1])
            pr_f0_r1, _, pp_f0_r1 = partial_corr_stats(y_f0[valid_r1], nb_r1[valid_r1], cov_mat[valid_r1]) if y_f0 is not None else (np.nan, np.nan, np.nan)
            pr_ytot_r1, _, pp_ytot_r1 = partial_corr_stats(y_ytot[valid_r1], nb_r1[valid_r1], cov_mat[valid_r1]) if y_ytot is not None else (np.nan, np.nan, np.nan)

            ccc_mrna = nb_r1 * rec_log
            drop_mask = valid_r1 & (rec_umi == 0)
            rec_dropout_frac = float(drop_mask.mean())
            if int(drop_mask.sum()) >= 50:
                cov_d0 = np.column_stack([lig_log[drop_mask], sl["log10_umi"][drop_mask].astype(np.float64)])
                pr_drop_kdir, _, pp_drop_kdir = partial_corr_stats(y_kdir[drop_mask], nb_r1[drop_mask], cov_d0)
                pr_dropout, _, pp_dropout = partial_corr_stats(y_indep[drop_mask], nb_r1[drop_mask], cov_d0)
                pr_drop_f0, _, _ = partial_corr_stats(y_f0[drop_mask], nb_r1[drop_mask], cov_d0) if y_f0 is not None else (np.nan, np.nan, np.nan)
            else:
                pr_drop_kdir, pp_drop_kdir = np.nan, np.nan
                pr_dropout, pp_dropout = np.nan, np.nan
                pr_drop_f0 = np.nan

            dt_arrs = []
            for tg in ax["downstream_targets"]:
                if tg not in (lig, rec):
                    tv, _ = _gene_expr(tg)
                    if tv is not None and np.std(tv) > 1e-6:
                        dt_arrs.append((tv - np.mean(tv)) / np.std(tv))
            ds_resp = np.mean(dt_arrs, axis=0) if len(dt_arrs) >= 3 else None

            pr_ds_kdir, pr_ds_v2, pr_ds_f0, pr_ds_ccc = np.nan, np.nan, np.nan, np.nan
            if ds_resp is not None:
                cov_ds = np.column_stack([rec_log, lig_log, sl["log10_umi"].astype(np.float64)])
                pr_ds_kdir, _, _ = partial_corr_stats(ds_resp[valid_r1], y_kdir[valid_r1], cov_ds[valid_r1])
                pr_ds_v2, _, _ = partial_corr_stats(ds_resp[valid_r1], y_indep[valid_r1], cov_ds[valid_r1])
                pr_ds_ccc, _, _ = partial_corr_stats(ds_resp[valid_r1], ccc_mrna[valid_r1], cov_ds[valid_r1])
                if y_f0 is not None:
                    pr_ds_f0, _, _ = partial_corr_stats(ds_resp[valid_r1], y_f0[valid_r1], cov_ds[valid_r1])

            n_perm = 20 if is_smoke else 200
            yr_kdir = residualize_ols(y_kdir[valid_r1], cov_mat[valid_r1])
            yr_kdir = yr_kdir / max(float(np.linalg.norm(yr_kdir)), 1e-12)
            perm_rs = np.empty(n_perm, dtype=np.float64)
            for p_i in range(n_perm):
                lp = lig_log[rng.permutation(len(lig_log))]
                nb_p = np.asarray(sl["W_r1"] @ lp, dtype=np.float64)[valid_r1]
                nb_p = nb_p - np.mean(nb_p)
                perm_rs[p_i] = float(np.dot(yr_kdir, nb_p) / max(float(np.linalg.norm(nb_p)), 1e-12))
            perm_z = (pr_kdir_r1 - float(np.mean(perm_rs))) / max(float(np.std(perm_rs, ddof=1)), 1e-6) if np.isfinite(pr_kdir_r1) else np.nan

            rec_comp = comp_scores[ax["receiver_compartment"]]
            snd_comp = comp_scores[ax["sender_compartment"]]
            snd_weight_lig = np.asarray(sl["W_r1"] @ (lig_log * stats.norm.cdf(snd_comp)), dtype=np.float64)
            iface_m = valid_r1 & (rec_comp >= np.percentile(rec_comp[valid_r1], 60.0))
            pr_iface_kdir, _, pp_iface_kdir = partial_corr_stats(y_kdir[iface_m], snd_weight_lig[iface_m], cov_mat[iface_m]) if int(iface_m.sum()) >= 50 else (np.nan, np.nan, np.nan)

            per_slide_rows.append({
                "cohort_id": sm["cohort_id"],
                "assigned_gid": sm["assigned_gid"],
                "cancer_category": sm["cancer_category"],
                "cancer_or_tissue": sm["cancer_or_tissue"],
                "n_spots": int(valid_r1.sum()),
                "axis_id": ax["axis_id"],
                "ligand": lig,
                "receptor_kinase": rec,
                "receiver_receptor_zero_umi_dropout_pct": round(100.0 * rec_dropout_frac, 2),
                "partial_r_ring1_direct_kin": round(pr_kdir_r1, 4) if np.isfinite(pr_kdir_r1) else np.nan,
                "partial_p_ring1_direct_kin": pp_kdir_r1,
                "spatial_perm_z_ring1_direct_kin": round(perm_z, 3) if np.isfinite(perm_z) else np.nan,
                "partial_r_ring2_direct_kin": round(pr_kdir_r2, 4) if np.isfinite(pr_kdir_r2) else np.nan,
                "partial_r_ring3_direct_kin": round(pr_kdir_r3, 4) if np.isfinite(pr_kdir_r3) else np.nan,
                "partial_r_distant_ge5d_direct_kin": round(pr_kdir_dist, 4) if np.isfinite(pr_kdir_dist) else np.nan,
                "partial_r_ring1_indep_mrna": round(pr_r1, 4) if np.isfinite(pr_r1) else np.nan,
                "partial_p_ring1_indep_mrna": pp_r1,
                "partial_r_ring2_indep_mrna": round(pr_r2, 4) if np.isfinite(pr_r2) else np.nan,
                "partial_r_ring3_indep_mrna": round(pr_r3, 4) if np.isfinite(pr_r3) else np.nan,
                "partial_r_distant_ge5d_indep_mrna": round(pr_dist, 4) if np.isfinite(pr_dist) else np.nan,
                "partial_r_ring1_Ytotal_receptor_sites": round(pr_ytot_r1, 4) if np.isfinite(pr_ytot_r1) else np.nan,
                "partial_r_ring1_F0_receptor_sites": round(pr_f0_r1, 4) if np.isfinite(pr_f0_r1) else np.nan,
                "partial_r_ring1_receptor_own_mrna": round(pr_rec_mrna_r1, 4) if np.isfinite(pr_rec_mrna_r1) else np.nan,
                "partial_r_compartment_interface_direct_kin": round(pr_iface_kdir, 4) if np.isfinite(pr_iface_kdir) else np.nan,
                "partial_p_compartment_interface_direct_kin": pp_iface_kdir,
                "partial_r_dropout_spots_direct_kin": round(pr_drop_kdir, 4) if np.isfinite(pr_drop_kdir) else np.nan,
                "partial_p_dropout_spots_direct_kin": pp_drop_kdir,
                "partial_r_dropout_spots_indep_mrna": round(pr_dropout, 4) if np.isfinite(pr_dropout) else np.nan,
                "partial_r_dropout_spots_F0": round(pr_drop_f0, 4) if np.isfinite(pr_drop_f0) else np.nan,
                "downstream_target_partial_r_direct_kin": round(pr_ds_kdir, 4) if np.isfinite(pr_ds_kdir) else np.nan,
                "downstream_target_partial_r_indep_mrna": round(pr_ds_v2, 4) if np.isfinite(pr_ds_v2) else np.nan,
                "downstream_target_partial_r_F0": round(pr_ds_f0, 4) if np.isfinite(pr_ds_f0) else np.nan,
                "downstream_target_partial_r_conventional_LR_mrna": round(pr_ds_ccc, 4) if np.isfinite(pr_ds_ccc) else np.nan,
            })

            def _zscore(v: np.ndarray) -> np.ndarray:
                s = float(np.std(v))
                return (v - float(np.mean(v))) / (s if s > 1e-8 else 1.0)

            aid = ax["axis_id"]
            pooled_store[aid]["yr_kdir_r1"].append(_zscore(residualize_ols(y_kdir[valid_r1], cov_mat[valid_r1])))
            pooled_store[aid]["yr_etr_r1"].append(_zscore(residualize_ols(y_indep[valid_r1], cov_mat[valid_r1])))
            pooled_store[aid]["xr_r1"].append(_zscore(residualize_ols(nb_r1[valid_r1], cov_mat[valid_r1])))
            pooled_store[aid]["yr_mrna_r1"].append(_zscore(residualize_ols(rec_log[valid_r1], cov_no_rec[valid_r1])))
            pooled_store[aid]["xr_mrna_r1"].append(_zscore(residualize_ols(nb_r1[valid_r1], cov_no_rec[valid_r1])))
            if y_f0 is not None:
                pooled_store[aid]["yr_f0_r1"].append(_zscore(residualize_ols(y_f0[valid_r1], cov_mat[valid_r1])))
                pooled_store[aid]["xr_f0_r1"].append(_zscore(residualize_ols(nb_r1[valid_r1], cov_mat[valid_r1])))
                pooled_store[aid]["yr_yt_r1"].append(_zscore(residualize_ols(y_ytot[valid_r1], cov_mat[valid_r1])))

            if int(drop_mask.sum()) >= 50:
                cov_d0 = np.column_stack([lig_log[drop_mask], sl["log10_umi"][drop_mask].astype(np.float64)])
                pooled_store[aid]["yr_drop_kdir"].append(_zscore(residualize_ols(y_kdir[drop_mask], cov_d0)))
                pooled_store[aid]["yr_drop_etr"].append(_zscore(residualize_ols(y_indep[drop_mask], cov_d0)))
                pooled_store[aid]["xr_drop"].append(_zscore(residualize_ols(nb_r1[drop_mask], cov_d0)))
                if y_f0 is not None:
                    pooled_store[aid]["yr_drop_f0"].append(_zscore(residualize_ols(y_f0[drop_mask], cov_d0)))
                    pooled_store[aid]["xr_drop_f0"].append(_zscore(residualize_ols(nb_r1[drop_mask], cov_d0)))
            if ds_resp is not None:
                cov_ds_v = cov_mat[valid_r1]
                pooled_store[aid]["ds_r"].append(_zscore(residualize_ols(ds_resp[valid_r1], cov_ds_v)))
                pooled_store[aid]["kdir_ds_r"].append(_zscore(residualize_ols(y_kdir[valid_r1], cov_ds_v)))
                pooled_store[aid]["v2_ds_r"].append(_zscore(residualize_ols(y_indep[valid_r1], cov_ds_v)))
                pooled_store[aid]["cc_ds_r"].append(_zscore(residualize_ols(ccc_mrna[valid_r1], cov_ds_v)))
                if y_f0 is not None:
                    pooled_store[aid]["f0_ds_r"].append(_zscore(residualize_ols(y_f0[valid_r1], cov_ds_v)))
                    pooled_store[aid]["ds_r_f0"].append(_zscore(residualize_ols(ds_resp[valid_r1], cov_ds_v)))

    df_sensors = pd.DataFrame(sensor_rows)
    df_slides = pd.DataFrame(per_slide_rows)
    axis_summary_rows: List[Dict[str, Any]] = []
    if not df_slides.empty:
        for ax in PARACRINE_AXES:
            aid = ax["axis_id"]
            sub = df_slides[df_slides["axis_id"] == aid]
            if sub.empty:
                continue
            xr_all = np.concatenate(pooled_store[aid]["xr_r1"])
            pool_kdir_r, pool_kdir_p = stats.pearsonr(np.concatenate(pooled_store[aid]["yr_kdir_r1"]), xr_all)
            pool_etr_r, pool_etr_p = stats.pearsonr(np.concatenate(pooled_store[aid]["yr_etr_r1"]), xr_all)
            pool_mrna_r, pool_mrna_p = stats.pearsonr(
                np.concatenate(pooled_store[aid]["yr_mrna_r1"]), np.concatenate(pooled_store[aid]["xr_mrna_r1"])
            )
            if pooled_store[aid]["yr_f0_r1"]:
                xf0 = np.concatenate(pooled_store[aid]["xr_f0_r1"])
                pool_f0_r, pool_f0_p = stats.pearsonr(np.concatenate(pooled_store[aid]["yr_f0_r1"]), xf0)
                pool_yt_r, pool_yt_p = stats.pearsonr(np.concatenate(pooled_store[aid]["yr_yt_r1"]), xf0)
            else:
                pool_f0_r, pool_f0_p, pool_yt_r, pool_yt_p = np.nan, np.nan, np.nan, np.nan

            if pooled_store[aid]["yr_drop_kdir"]:
                x_dp = np.concatenate(pooled_store[aid]["xr_drop"])
                drop_kdir_r, drop_kdir_p = stats.pearsonr(np.concatenate(pooled_store[aid]["yr_drop_kdir"]), x_dp)
                drop_etr_r, drop_etr_p = stats.pearsonr(np.concatenate(pooled_store[aid]["yr_drop_etr"]), x_dp)
                n_drop_spots = len(x_dp)
                if pooled_store[aid]["yr_drop_f0"]:
                    drop_f0_r, _ = stats.pearsonr(np.concatenate(pooled_store[aid]["yr_drop_f0"]), np.concatenate(pooled_store[aid]["xr_drop_f0"]))
                else:
                    drop_f0_r = np.nan
            else:
                drop_kdir_r, drop_kdir_p, drop_etr_r, drop_etr_p, drop_f0_r, n_drop_spots = np.nan, np.nan, np.nan, np.nan, np.nan, 0

            if pooled_store[aid]["ds_r"]:
                d_all = np.concatenate(pooled_store[aid]["ds_r"])
                e_all = np.concatenate(pooled_store[aid]["kdir_ds_r"])
                v_all = np.concatenate(pooled_store[aid]["v2_ds_r"])
                c_all = np.concatenate(pooled_store[aid]["cc_ds_r"])
                ds_kdir_r, ds_kdir_p = stats.pearsonr(d_all, e_all)
                ds_v2_r, ds_v2_p = stats.pearsonr(d_all, v_all)
                ds_cc_r, ds_cc_p = stats.pearsonr(d_all, c_all) if np.std(c_all) > 1e-8 else (0.0, 1.0)
                if pooled_store[aid]["f0_ds_r"]:
                    ds_f0_r, ds_f0_p = stats.pearsonr(np.concatenate(pooled_store[aid]["ds_r_f0"]), np.concatenate(pooled_store[aid]["f0_ds_r"]))
                else:
                    ds_f0_r, ds_f0_p = np.nan, np.nan
            else:
                ds_kdir_r, ds_kdir_p, ds_v2_r, ds_v2_p, ds_f0_r, ds_f0_p, ds_cc_r, ds_cc_p = (np.nan,) * 8

            axis_summary_rows.append({
                "axis_id": aid,
                "ligand": ax["ligand"],
                "receptor_kinase": ax["receptor"],
                "sender_to_receiver": f"{ax['sender_compartment']} -> {ax['receiver_compartment']}",
                "n_slides": int(len(sub)),
                "n_total_spots": int(sub["n_spots"].sum()),
                "mean_receptor_zero_umi_dropout_pct": round(float(sub["receiver_receptor_zero_umi_dropout_pct"].mean()), 2),
                "pooled_partial_r_ring1_direct_kin": round(float(pool_kdir_r), 4),
                "pooled_partial_p_ring1_direct_kin": float(pool_kdir_p),
                "median_slide_partial_r_ring1_direct_kin": round(float(sub["partial_r_ring1_direct_kin"].median()), 4),
                "median_slide_partial_r_ring2_direct_kin": round(float(sub["partial_r_ring2_direct_kin"].median()), 4),
                "median_slide_partial_r_ring3_direct_kin": round(float(sub["partial_r_ring3_direct_kin"].median()), 4),
                "median_slide_partial_r_distant_ge5d_direct_kin": round(float(sub["partial_r_distant_ge5d_direct_kin"].median()), 4),
                "mean_spatial_permutation_z_direct_kin": round(float(sub["spatial_perm_z_ring1_direct_kin"].mean()), 3),
                "positive_slides_pct_direct_kin": round(100.0 * float((sub["partial_r_ring1_direct_kin"] > 0).mean()), 1),
                "pooled_partial_r_ring1_indep_mrna": round(float(pool_etr_r), 4),
                "pooled_partial_p_ring1_indep_mrna": float(pool_etr_p),
                "pooled_partial_r_ring1_Ytotal_receptor_sites": round(float(pool_yt_r), 4) if np.isfinite(pool_yt_r) else np.nan,
                "pooled_partial_r_ring1_F0_receptor_sites": round(float(pool_f0_r), 4) if np.isfinite(pool_f0_r) else np.nan,
                "pooled_partial_r_ring1_receptor_own_mrna": round(float(pool_mrna_r), 4),
                "pooled_partial_p_ring1_receptor_own_mrna": float(pool_mrna_p),
                "median_compartment_interface_partial_r_direct_kin": round(float(sub["partial_r_compartment_interface_direct_kin"].median()), 4),
                "n_zero_receptor_umi_dropout_spots": int(n_drop_spots),
                "dropout_spots_direct_kin_partial_r": round(float(drop_kdir_r), 4) if np.isfinite(drop_kdir_r) else np.nan,
                "dropout_spots_direct_kin_partial_p": float(drop_kdir_p) if np.isfinite(drop_kdir_p) else np.nan,
                "dropout_spots_indep_mrna_partial_r": round(float(drop_etr_r), 4) if np.isfinite(drop_etr_r) else np.nan,
                "dropout_spots_F0_partial_r": round(float(drop_f0_r), 4) if np.isfinite(drop_f0_r) else np.nan,
                "dropout_spots_conventional_LR_mrna_r": 0.0000,
                "downstream_response_partial_r_direct_kin": round(float(ds_kdir_r), 4) if np.isfinite(ds_kdir_r) else np.nan,
                "downstream_response_partial_p_direct_kin": float(ds_kdir_p) if np.isfinite(ds_kdir_p) else np.nan,
                "downstream_response_partial_r_indep_mrna": round(float(ds_v2_r), 4) if np.isfinite(ds_v2_r) else np.nan,
                "downstream_response_partial_r_F0": round(float(ds_f0_r), 4) if np.isfinite(ds_f0_r) else np.nan,
                "downstream_response_partial_r_conventional_LR_mrna": round(float(ds_cc_r), 4) if np.isfinite(ds_cc_r) else np.nan,
            })

    df_summary = pd.DataFrame(axis_summary_rows)
    if not df_summary.empty:
        df_summary["pooled_partial_fdr_ring1_direct_kin"] = bh_fdr(df_summary["pooled_partial_p_ring1_direct_kin"].to_numpy())
        df_summary["pooled_partial_fdr_ring1_indep_mrna"] = bh_fdr(df_summary["pooled_partial_p_ring1_indep_mrna"].to_numpy())

    df_sensors.to_csv(args.out_dir / "VISIUM_SLIDE_SENSORS.tsv", sep="\t", index=False)
    df_slides.to_csv(args.out_dir / "VISIUM_SLIDE_LEVEL_PARACRINE_RESULTS.tsv", sep="\t", index=False)
    df_summary.to_csv(args.out_dir / "VISIUM_PARACRINE_AXIS_SUMMARY_AND_CCC_BENCHMARK.tsv", sep="\t", index=False)
    np.savez_compressed(args.out_dir / "VISIUM_SPOT_PLOT_CACHE.npz", **plot_cache)

    metrics = {
        "bundle_sha256_prefix": bundle_sha[:8],
        "n_slides_decoded": int(df_slides["cohort_id"].nunique()) if not df_slides.empty else 0,
        "n_total_spots_decoded": int(n_total_spots_decoded),
        "n_axes_evaluated": int(len(df_summary)),
        "n_fdr005_axes_direct_kin": int((df_summary["pooled_partial_fdr_ring1_direct_kin"] < 0.05).sum()) if not df_summary.empty else 0,
        "median_axis_partial_r_ring1_direct_kin": round(float(df_summary["pooled_partial_r_ring1_direct_kin"].median()), 4) if not df_summary.empty else 0.0,
        "median_axis_dropout_partial_r_direct_kin": round(float(df_summary["dropout_spots_direct_kin_partial_r"].median()), 4) if not df_summary.empty else 0.0,
        "wall_seconds": round(time.time() - t0, 2),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[Task6 Visium Paracrine] ALL COMPLETE in {time.time()-t0:.1f}s: {metrics}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
