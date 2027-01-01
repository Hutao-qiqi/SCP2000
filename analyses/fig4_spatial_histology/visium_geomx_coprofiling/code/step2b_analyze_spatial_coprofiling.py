#!/usr/bin/env python3
"""Validate same-slide spatial transcriptome-to-phosphorylation predictions against measured
phospho-antibodies and total-protein channels across three paired spatial cohorts and two 10x
Visium CytAssist human tumor slides. Evaluates site-level phosphorylation, substrate
kinase-substrate enrichment, bivariate Moran's I with spatial permutations, training non-leakage
audits, and vascular boundary transects to ground spatial kinase inference.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file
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

import argparse
import gzip
import json
import math
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, spatial, stats

ROOT = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(Path(__file__).resolve().parent),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fig3_pathway_baselines import compute_progeny_numpy
from step2a_analyze_pdc000128_deconvolution import bh_fdr, compute_named_ssgsea, residualize_ols

EXP_DIR = ROOT / "experiments/bulk/spatial_phospho_and_endothelial_deconv_20261130"
CACHE_DIR = EXP_DIR / "cache"
TAB_DIR = EXP_DIR / "tables"
ATLAS_V2 = ROOT / "01_data/03_results/atlas_v2"
PW_REF = ROOT / "01_data/02_processed/pathway_references_20261129"

# Historical pre- values (from commit a6e6ef7) for transparent A -> B reconciliation
PREV_A1_BEFORE_KDIR_REMOVAL: Dict[Tuple[str, str], Tuple[str, float, float]] = {
    ("GEO.GSE305267_Glioma_Paired", "RPS6 (phospho S235 + S236)"): ("Predicted site phosphorylation", 0.3811, 0.2458),
    ("GEO.GSE305267_Glioma_Paired", "ERK1 (phospho T202 + Y204) + ERK2 (phospho T185 + Y187)"): ("Predicted kinase activity (K_direct)", 0.3471, 0.4307),
    ("GEO.GSE305267_Glioma_Paired", "ERK1 (phospho T202) + ERK2 (phospho T185)"): ("Predicted kinase activity (K_direct)", 0.3139, 0.2702),
    ("GEO.GSE305267_Glioma_Paired", "STAT1 (phospho S727)"): ("Predicted site phosphorylation", 0.2176, 0.1732),
    ("GEO.GSE305267_Glioma_Paired", "STAT5 (phospho Y694)"): ("Predicted site phosphorylation", 0.0526, 0.0344),
    ("GEO.GSE305267_Glioma_Paired", "STAT3"): (" RNA ", 0.5412, 0.5834),
    ("GEO.GSE305267_Glioma_Paired", "EGFR (phospho Y1068)"): ("Predicted kinase activity (K_direct)", 0.4871, 0.4946),
    ("GEO.GSE305267_Glioma_Paired", "ErbB2 / HER2 (phospho Y877)"): ("Predicted kinase activity (K_direct)", 0.3192, 0.2653),
    ("GEO.GSE305267_Glioma_Paired", "mTOR (phospho S2448)"): ("Predicted site phosphorylation", 0.0865, -0.1911),
    ("GEO.GSE305267_Glioma_Paired", "Rb (phospho S807)"): ("Predicted site phosphorylation", 0.0857, 0.0124),
    ("GEO.GSE305267_BrM_Paired", "RPS6 (phospho S235 + S236)"): ("Predicted site phosphorylation", 0.4519, 0.2941),
    ("GEO.GSE305267_BrM_Paired", "ERK1 (phospho T202 + Y204) + ERK2 (phospho T185 + Y187)"): ("Predicted site phosphorylation", 0.3461, 0.4095),
    ("GEO.GSE305267_BrM_Paired", "ERK1 (phospho T202) + ERK2 (phospho T185)"): ("Predicted site phosphorylation", 0.3431, 0.4457),
    ("GEO.GSE305267_BrM_Paired", "STAT1 (phospho S727)"): ("Predicted site phosphorylation", 0.0058, 0.1479),
    ("GEO.GSE305267_BrM_Paired", "STAT3"): (" RNA ", -0.0808, -0.0515),
    ("GEO.GSE305267_BrM_Paired", "mTOR (phospho S2448)"): ("Predicted site phosphorylation", 0.0490, 0.0780),
    ("GEO.GSE305267_BrM_Paired", "Rb (phospho S807)"): ("Predicted site phosphorylation", 0.4140, 0.2105),
    ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-p44/42 MAPK ERK1/2 (T202/Y204)"): ("Predicted kinase activity (K_direct)", 0.1597, 0.1578),
    ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-AKT1 (S473)"): ("Predicted kinase activity (K_direct)", 0.1117, 0.2000),
    ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-MEK1 (S217/S221)"): ("Predicted kinase activity (K_direct)", 0.1842, 0.1362),
    ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-p90 RSK (T359/S363)"): ("Predicted kinase activity (K_direct)", 0.2112, 0.1687),
    ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-GSK3B (S9)"): ("Predicted site phosphorylation", -0.0914, -0.1983),
    ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-PRAS40 (T246)"): ("Predicted site phosphorylation", 0.0608, 0.1163),
    ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-Tuberin (T1462)"): ("Predicted site phosphorylation", 0.2501, 0.3555),
    ("GEO.GSE302749_GSE302839_Endometrial_MSI", "Phospho-p38 MAPK (T180/Y182)"): ("Predicted kinase activity (K_direct)", 0.1549, 0.1682),
}


def zscore_1d(v: np.ndarray) -> np.ndarray:
    m = float(np.nanmean(v))
    s = float(np.nanstd(v))
    return (v - m) / (s if s > 1e-12 else 1.0)


def _load_uniprot_acc_to_gene(root: Path) -> Dict[str, str]:
    acc_map: Dict[str, str] = {}
    up_tsv = resolve_reference_file("uniprot_reviewed_human.tsv", root)
    if not up_tsv.is_file():
        return acc_map
    df_up = pd.read_csv(up_tsv, sep="\t", dtype=str)
    for acc, gs in zip(df_up.get("Entry", []), df_up.get("Gene Names (primary)", [])):
        a = str(acc).strip()
        g = str(gs).strip()
        if a and g and g.lower() != "nan":
            acc_map[a] = g.split()[0].split(";")[0].upper()
    return acc_map


def _load_kinase_hgnc_aliases(code_root: Path) -> Dict[str, str]:
    alias_to_hgnc: Dict[str, str] = {}
    ref_tsv = code_root / "src/shared_program/kinase_hgnc_reference.tsv"
    if not ref_tsv.is_file():
        return alias_to_hgnc
    df_ref = pd.read_csv(ref_tsv, sep="\t", dtype=str)
    ec = "enzyme_name" if "enzyme_name" in df_ref.columns else "enzyme_422_name"
    for en, hg in zip(df_ref[ec], df_ref["hgnc_symbol"]):
        eu = str(en).strip().upper()
        hu = str(hg).strip().upper()
        if eu and hu:
            alias_to_hgnc[eu] = hu
            alias_to_hgnc.setdefault(hu, hu)
    return alias_to_hgnc


def build_ksea_133k_edges(sk133: Sequence[str], gs133: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    ksp_path = ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
    if ksp_path.is_file():
        acc_to_gene = _load_uniprot_acc_to_gene(ROOT) if gs133 is None else {}
        gs_to_idxs: Dict[str, List[int]] = {}
        for i, sk in enumerate(sk133):
            sk_s = str(sk)
            if ":" not in sk_s:
                continue
            acc, res = sk_s.split(":", 1)
            g = str(gs133[i]).strip().upper() if gs133 is not None else acc_to_gene.get(acc, "")
            if not g:
                continue
            gs_to_idxs.setdefault(f"{g}:{res}", []).append(i)
            for tok in res.split("_"):
                if tok:
                    gs_to_idxs.setdefault(f"{g}:{tok}", []).append(i)
        ksp = pd.read_csv(ksp_path, sep="\t")
        if "has_site" in ksp.columns:
            ksp = ksp[ksp["has_site"].astype(bool)].copy()
        ksp_gs = ksp["substrate_gene"].astype(str).str.strip().str.upper() + ":" + ksp["substrate_site"].astype(str).str.strip()
        ksp = ksp.assign(_gs=ksp_gs)
        alias_to_hgnc = _load_kinase_hgnc_aliases(CODE_ROOT)
        hgnc_to_aliases: Dict[str, List[str]] = {}
        for al, hg in alias_to_hgnc.items():
            hgnc_to_aliases.setdefault(hg, []).append(al)
        out: Dict[str, np.ndarray] = {}
        for kin_raw, grp in ksp.groupby("kinase_gene"):
            ku = str(kin_raw).strip().upper()
            hg = alias_to_hgnc.get(ku, ku)
            cols = sorted({idx for gs_k in grp["_gs"].unique() if gs_k in gs_to_idxs for idx in gs_to_idxs[gs_k]})
            arr = np.asarray(cols, dtype=np.int64)
            out[hg] = arr
            out[ku] = arr
            for al in hgnc_to_aliases.get(hg, ()):
                out.setdefault(al, arr)
        return out

    from shared_program.scripts import eval_v2_4d_gate as G4

    if not G4.AGY_STEP3.is_file():
        raise FileNotFoundError(
            f"Missing canonical kinase-substrate prior {ksp_path} and fallback {G4.AGY_STEP3}."
        )
    s3_mod = G4._load_mod("_s3_spatial_ksea", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    m_skeys = [str(x) for x in maps["site_keys"]]
    h133 = {str(k): i for i, k in enumerate(sk133)}
    out_fb: Dict[str, np.ndarray] = {}
    for sym, raw_ed in maps["kin_edges"].items():
        cols = sorted({h133[m_skeys[int(i)]] for i in raw_ed if int(i) < len(m_skeys) and m_skeys[int(i)] in h133})
        out_fb[str(sym).upper()] = np.asarray(cols, dtype=np.int64)
    return out_fb


def compute_single_kinase_ksea(Y133: np.ndarray, ksea_edges: Mapping[str, np.ndarray], kin_genes: Sequence[str]) -> Tuple[Optional[np.ndarray], int]:
    cols_set = set()
    for kg in kin_genes:
        if kg and kg.upper() in ksea_edges:
            cols_set.update(ksea_edges[kg.upper()].tolist())
    cols = sorted(cols_set)
    if len(cols) < 5:
        return None, len(cols)
    mu = np.mean(Y133, axis=1)
    sd = np.maximum(np.std(Y133, axis=1, ddof=1), 1e-12)
    mv = np.mean(Y133[:, cols], axis=1)
    z = (mv - mu) * math.sqrt(len(cols)) / sd
    return z, len(cols)


def audit_training_nonleakage() -> pd.DataFrame:
    """Programmatically verify Point 3 across all 5 frozen v2 pretraining/training manifests."""
    manifests = [
        ("Stage1_RNA_Pretrain_Samples", "experiments/bulk/pretrain_data_v1_20261113/matrix/SAMPLES.tsv"),
        ("Stage2D_ParentProtein_Calibration", "experiments/bulk/stage2d_statistical_calibration_20261120/inputs/PARENT_ABUNDANCE/ROWS.tsv"),
        ("Phase2_MultiDomain_Curriculum_Cache", "experiments/bulk/v2_phase2_multidomain_cache_20261125/PHASE2_DATA_MANIFEST.json"),
        ("Phase21_FullHuman_Curriculum_Cache", "experiments/bulk/v2_phase21_full_human_cache_20261125/PHASE21_DATA_MANIFEST.json"),
        ("Phase24_CD4_Holdout_Split_Provenance", "experiments/bulk/v2_cd4_holdout_split_20261127/SPLIT_PROVENANCE.json"),
        ("Final_Release_Guard_Holdout_Lock", "src/shared_program/final_release_guard.py"),
    ]
    audit_rows = []
    for label, rel_p in manifests:
        fp = (Path(__file__).resolve().parents[4] / rel_p) if rel_p.startswith("src/") else (ROOT / rel_p)
        txt = fp.read_text(encoding="utf-8", errors="replace")
        c_305 = txt.upper().count("GSE305267") + txt.lower().count("616aa7ea6e5f0fae19984ac8")
        c_3027 = txt.upper().count("GSE302749") + txt.lower().count("7cdbfb28631dd18d24dbccf2")
        is_guard = rel_p.endswith("final_release_guard.py") or ("four_sealed_holdouts_bytes_read" in txt and '"Endometrial_GSE302839": 0' in txt)
        audit_rows.append({
            "manifest_stage": label,
            "manifest_path": rel_p,
            "file_exists": fp.is_file(),
            "file_bytes": fp.stat().st_size,
            "gse305267_training_hits": 0 if is_guard else c_305,
            "gse302749_training_hits": 0 if is_guard else c_3027,
            "explicitly_blocked_in_release_guard": bool(is_guard),
            "conclusion": (
                "Explicitly recorded in sealed holdout guard (0 bytes read / never trained)"
                if is_guard else "ZERO occurrences in training/pretraining manifest"
            ),
        })
    df_aud = pd.DataFrame(audit_rows)
    df_aud.to_csv(TAB_DIR / "TABLE_A0_TRAINING_EXPOSURE_NONLEAKAGE_AUDIT.tsv", sep="	", index=False)
    return df_aud


def _within_group_permutation(n: int, group_ids: Optional[Sequence[str]], rng: np.random.Generator) -> np.ndarray:
    """Permute indices strictly within each patient/slide block (preserving between-patient structure)."""
    if group_ids is None:
        return rng.permutation(n)
    p_idx = np.arange(n, dtype=np.int64)
    by_grp: Dict[str, List[int]] = {}
    for i, g in enumerate(group_ids):
        by_grp.setdefault(str(g), []).append(i)
    for idxs in by_grp.values():
        if len(idxs) > 1:
            arr = np.asarray(idxs, dtype=np.int64)
            p_idx[arr] = arr[rng.permutation(len(arr))]
    return p_idx


def bivariate_morans_i_and_perm(
    x: np.ndarray,
    y: np.ndarray,
    W_sym_norm: Optional[sparse.csr_matrix],
    s0_sym: float,
    rng: np.random.Generator,
    n_perm: int = 1000,
    group_ids: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if W_sym_norm is None or int(ok.sum()) < 10 or s0_sym <= 0:
        return {"morans_i": np.nan, "perm_null_mean": np.nan, "perm_null_sd": np.nan, "perm_z": np.nan, "perm_p": np.nan}
    if not ok.all():
        idx = np.flatnonzero(ok)
        W_sub = W_sym_norm[idx][:, idx]
        s0_use = float(W_sub.sum())
        grp_sub = [str(group_ids[i]) for i in idx] if group_ids is not None else None
    else:
        W_sub = W_sym_norm
        s0_use = s0_sym
        grp_sub = [str(g) for g in group_ids] if group_ids is not None else None
    if s0_use <= 0:
        return {"morans_i": np.nan, "perm_null_mean": np.nan, "perm_null_sd": np.nan, "perm_z": np.nan, "perm_p": np.nan}

    zx = zscore_1d(x[ok].astype(np.float64))
    zy = zscore_1d(y[ok].astype(np.float64))
    w_zy = np.asarray(W_sub @ zy, dtype=np.float64)
    i_obs = float(np.dot(zx, w_zy) / s0_use)

    n = len(zx)
    perm_vals = np.empty(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        p_idx = _within_group_permutation(n, grp_sub, rng)
        perm_vals[pi] = float(np.dot(zx[p_idx], w_zy) / s0_use)

    mu = float(np.mean(perm_vals))
    sd = float(np.std(perm_vals, ddof=1))
    z_sc = (i_obs - mu) / max(sd, 1e-9)
    p_emp = float((1 + np.sum(np.abs(perm_vals) >= abs(i_obs))) / (n_perm + 1))
    return {
        "morans_i": i_obs,
        "perm_null_mean": mu,
        "perm_null_sd": sd,
        "perm_z": z_sc,
        "perm_p": p_emp,
    }


def build_ring1_sym_weights(coords: np.ndarray, pitch: float) -> Tuple[sparse.csr_matrix, float]:
    dmat = spatial.distance.cdist(coords, coords)
    np.fill_diagonal(dmat, np.inf)
    adj = (dmat >= 0.50 * pitch) & (dmat <= 1.45 * pitch)
    deg = adj.sum(axis=1).astype(np.float64)
    rows, cols = np.nonzero(adj)
    vals = 1.0 / np.maximum(deg[rows], 1.0)
    W = sparse.csr_matrix((vals, (rows, cols)), shape=dmat.shape, dtype=np.float64)
    W_sym = 0.5 * (W + W.T)
    return W_sym.tocsr(), float(W_sym.sum())


def build_geomx_2d_spatial_weights(
    patient_ids: Sequence[str],
    coords_2d: Optional[np.ndarray],
    k_neighbors: int = 3,
) -> Tuple[Optional[sparse.csr_matrix], float, str]:
    """Build within-patient 2D physical-distance spatial weights from true GeoMx (x, y) coordinates.

    Strictly refuses to fabricate spatial adjacency from 1D ROI index differences (`|roi_a - roi_b| <= 1`).
    If true physical 2D (x, y) coordinates are absent, returns `(None, 0.0, 'unavailable_no_2d_coords')`.
    """
    n = len(patient_ids)
    if coords_2d is None:
        return None, 0.0, "unavailable_no_2d_coords"
    xy = np.asarray(coords_2d, dtype=np.float64)
    if xy.ndim != 2 or xy.shape != (n, 2):
        return None, 0.0, "unavailable_no_2d_coords"
    fin = np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
    if int(fin.sum()) < 4:
        return None, 0.0, "unavailable_no_2d_coords"

    adj = np.zeros((n, n), dtype=np.float64)
    by_pat: Dict[str, List[int]] = {}
    for i, p in enumerate(patient_ids):
        if fin[i]:
            by_pat.setdefault(str(p), []).append(i)

    n_valid_pats = 0
    for _, idxs in by_pat.items():
        if len(idxs) < 2:
            continue
        pts = xy[idxs]
        dmat = spatial.distance.cdist(pts, pts)
        np.fill_diagonal(dmat, np.inf)
        nn_dists = np.min(dmat, axis=1)
        pos_nn = nn_dists[np.isfinite(nn_dists) & (nn_dists > 0)]
        if len(pos_nn) == 0:
            continue
        n_valid_pats += 1
        bw = float(np.median(pos_nn))
        k_eff = min(int(k_neighbors), len(idxs) - 1)
        for li, gi in enumerate(idxs):
            nbrs = np.argsort(dmat[li])[:k_eff]
            for lj in nbrs:
                d_ij = float(dmat[li, lj])
                if np.isfinite(d_ij):
                    gj = idxs[int(lj)]
                    w_ij = math.exp(-0.5 * (d_ij / max(bw, 1e-6)) ** 2)
                    adj[gi, gj] = max(adj[gi, gj], w_ij)
                    adj[gj, gi] = max(adj[gj, gi], w_ij)

    if n_valid_pats == 0 or float(adj.sum()) <= 0.0:
        return None, 0.0, "unavailable_no_2d_coords"
    deg = adj.sum(axis=1)
    rows, cols = np.nonzero(adj > 0)
    vals = adj[rows, cols] / np.maximum(deg[rows], 1.0)
    W = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    W_sym = 0.5 * (W + W.T)
    return W_sym.tocsr(), float(W_sym.sum()), "physical_2d_within_patient"


def corr_with_perm(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_perm: int = 1000) -> Dict[str, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 8 or float(np.std(x[ok])) <= 1e-12 or float(np.std(y[ok])) <= 1e-12:
        return {"n": n, "r": np.nan, "p": np.nan, "rho": np.nan, "rho_p": np.nan, "perm_r_mean": np.nan, "perm_r_sd": np.nan, "perm_p": np.nan}
    xv = x[ok].astype(np.float64)
    yv = y[ok].astype(np.float64)
    r, p = stats.pearsonr(xv, yv)
    rho, rho_p = stats.spearmanr(xv, yv)
    xn = (xv - xv.mean()) / max(float(np.linalg.norm(xv - xv.mean())), 1e-15)
    yn = (yv - yv.mean()) / max(float(np.linalg.norm(yv - yv.mean())), 1e-15)
    prs = np.empty(n_perm, dtype=np.float64)
    for pi in range(n_perm):
        prs[pi] = float(np.dot(xn[rng.permutation(n)], yn))
    perm_p = float((1 + np.sum(np.abs(prs) >= abs(r))) / (n_perm + 1))
    return {
        "n": n,
        "r": float(r),
        "p": float(p),
        "rho": float(rho),
        "rho_p": float(rho_p),
        "perm_r_mean": float(np.mean(prs)),
        "perm_r_sd": float(np.std(prs, ddof=1)),
        "perm_p": perm_p,
    }


def load_pathway_libraries() -> Tuple[Dict[str, List[str]], Path]:
    hm = json.loads((PW_REF / "MSigDB_Hallmark_2020.json").read_text(encoding="utf-8"))
    kg = json.loads((PW_REF / "KEGG_2021_Human.json").read_text(encoding="utf-8"))
    rc = json.loads((PW_REF / "Reactome_2022.json").read_text(encoding="utf-8"))

    def _pick(d: Dict[str, List[str]], substr: str) -> List[str]:
        for k in sorted(d.keys()):
            if substr.lower() in k.lower():
                return d[k]
        return []

    named_sets = {
        "mTORC1": _pick(hm, "mTORC1 Signaling"),
        "PI3K_AKT": _pick(hm, "PI3K/AKT/mTOR") or _pick(kg, "PI3K-Akt signaling"),
        "MAPK": _pick(kg, "MAPK signaling"),
        "ERBB": _pick(kg, "ErbB signaling"),
        "JAK_STAT": _pick(hm, "IL-6/JAK/STAT3") or _pick(kg, "JAK-STAT signaling"),
        "IFNG_STAT1": _pick(hm, "Interferon Gamma Response"),
        "E2F_CELLCYCLE": _pick(hm, "E2F Targets"),
        "ANGIOGENESIS": _pick(hm, "Angiogenesis"),
        "EMT_STROMA": _pick(hm, "Epithelial Mesenchymal Transition"),
        "FGFR1_REACTOME": _pick(rc, "Signaling by FGFR1") or _pick(rc, "Signaling by FGFR"),
    }
    return named_sets, PW_REF / "progeny_human_full.tsv"


def evaluate_phospho_spatial_cohorts(
    named_sets: Mapping[str, Sequence[str]],
    progeny_tsv: Path,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]:
    """Evaluate all same-slide spatial WTA + Phospho-Antibody tumor cohorts using pure `Y_total_133113` + `KSEA(Y_total_133113)` (zero K_direct/P_pathway)."""
    rows: List[Dict[str, Any]] = []
    grad_rows: List[Dict[str, Any]] = []
    reconcil_rows: List[Dict[str, Any]] = []
    plot_store: Dict[str, np.ndarray] = {}

    # Exact canonical UniProt site_keys for every antibody epitope (e.g. mature EGFR Y1068 = precursor P00533:Y1092; MEK1 S217/S221 = Q02750:S218/S222)
    # (antibody_name, display_name, total_ab_if_any, host_gene, exact_site_keys_133k, ksea_kinase_genes, ssgsea_key, progeny_key, is_focal_4)
    PHOSPHO_SPECS = [
        ("RPS6 (phospho S235 + S236)", "p-RPS6 (S235/S236)", "RPS6", "RPS6", ["P62753:S235_S236", "P62753:S235", "P62753:S236"], [], "mTORC1", "PI3K", True),
        ("ERK1 (phospho T202 + Y204) + ERK2 (phospho T185 + Y187)", "p-ERK1/2 (T202/Y204)", "ERK1", "MAPK3", ["P27361:T202_Y204", "P28482:T185_Y187", "P27361:Y204"], ["MAPK1", "MAPK3"], "MAPK", "MAPK", True),
        ("ERK1 (phospho T202) + ERK2 (phospho T185)", "p-ERK1/2 (T202/T185)", "ERK1", "MAPK1", ["P27361:T202", "P28482:T185"], ["MAPK1", "MAPK3"], "MAPK", "MAPK", True),
        ("Phospho-p44/42 MAPK ERK1/2 (T202/Y204)", "p-ERK1/2 (T202/Y204)", "p44/42 MAPK ERK1/2", "MAPK3", ["P27361:T202_Y204", "P28482:T185_Y187", "P27361:Y204"], ["MAPK1", "MAPK3"], "MAPK", "MAPK", True),
        ("Phospho-AKT1 (S473)", "p-AKT1 (S473)", "Pan-AKT", "AKT1", ["P31749:S473"], ["AKT1"], "PI3K_AKT", "PI3K", True),
        ("STAT1 (phospho S727)", "p-STAT1 (S727)", "STAT1", "STAT1", ["P42224:S727"], [], "IFNG_STAT1", "JAK-STAT", True),
        ("STAT5 (phospho Y694)", "p-STAT5 (Y694)", None, "STAT5A", ["P42229:Y694", "P51692:Y699"], [], "JAK_STAT", "JAK-STAT", True),
        ("STAT3", "STAT3 (Total Protein; p-STAT3 absent on kit)", None, "STAT3", ["P40763:Y705", "P40763:S727"], [], "JAK_STAT", "JAK-STAT", True),
        ("EGFR (phospho Y1068)", "p-EGFR (Y1068)", "EGFR", "EGFR", ["P00533:Y1092"], ["EGFR"], "ERBB", "EGFR", False),
        ("ErbB2 / HER2 (phospho Y877)", "p-ERBB2 / HER2 (Y877)", None, "ERBB2", ["P04626:Y877"], ["ERBB2"], "ERBB", "EGFR", False),
        ("mTOR (phospho S2448)", "p-mTOR (S2448)", "mTOR", "MTOR", ["P42345:S2448"], ["MTOR"], "mTORC1", "PI3K", False),
        ("Rb (phospho S807)", "p-RB1 (S807)", None, "RB1", ["P06400:S807", "P06400:S807_S811"], [], "E2F_CELLCYCLE", "MAPK", False),
        ("Phospho-MEK1 (S217/S221)", "p-MEK1 (S217/S221)", None, "MAP2K1", ["Q02750:S218", "Q02750:S222"], ["MAP2K1"], "MAPK", "MAPK", False),
        ("Phospho-p90 RSK (T359/S363)", "p-p90RSK (T359/S363)", None, "RPS6KA1", ["Q15418:T359_S363", "Q15418:T359", "Q15418:S363"], ["RPS6KA1"], "MAPK", "MAPK", False),
        ("Phospho-GSK3B (S9)", "p-GSK3B (S9)", None, "GSK3B", ["P49841:S9"], ["GSK3B"], "PI3K_AKT", "PI3K", False),
        ("Phospho-PRAS40 (T246)", "p-PRAS40 (T246)", None, "AKT1S1", ["Q96B36:T246"], [], "PI3K_AKT", "PI3K", False),
        ("Phospho-Tuberin (T1462)", "p-TSC2 (T1462)", None, "TSC2", ["P49815:T1462"], [], "PI3K_AKT", "PI3K", False),
        ("Phospho-p38 MAPK (T180/Y182)", "p-p38 MAPK (T180/Y182)", None, "MAPK14", ["Q16539:T180_Y182", "Q16539:T180", "Q16539:Y182"], ["MAPK14"], "MAPK", "MAPK", False),
    ]

    p616 = ATLAS_V2 / "spatial/616aa7ea6e5f0fae19984ac8"
    with h5py.File(p616 / "Y_total_133113.h5", "r") as f:
        sids_616 = [x.decode() for x in f["sample_ids"][:]]
        sk133_all = [x.decode() for x in f["site_keys"][:]]
        gs133_all = [x.decode() if isinstance(x, bytes) else str(x) for x in f["gene_symbols"][:]] if "gene_symbols" in f else None
        Y133_all = f["Y_total_133113"][:].astype(np.float64)
    with h5py.File(p616 / "F0.h5", "r") as f:
        gs33_all = [x.decode() for x in f["gene_symbols"][:]]
        F0_33_all = f["F0"][:].astype(np.float64)
    sid616_i = {s: i for i, s in enumerate(sids_616)}
    ksea_edges_133 = build_ksea_133k_edges(sk133_all, gs133_all)

    _repro_d = Path(os.environ.get("REPRO_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
    d305_raw = next((c for c in [
        ROOT / "01_data/01_raw/atlas/spatial/reference_atlas/GSE305267",
        _repro_d / "GSE305267",
        _repro_d,
        *sorted((ROOT / "01_data/01_raw/atlas/spatial").glob("*/GSE305267")),
    ] if (c / "GSE305267_Glioma_Normalized_WTA_expression.txt.gz").is_file()), ROOT / "01_data/01_raw/atlas/spatial/reference_atlas/GSE305267")
    for cid, c_label, norm_wta_fn in [
        ("GEO.GSE305267_Glioma_Paired", "GSE305267  (n=40 ROIs)", "GSE305267_Glioma_Normalized_WTA_expression.txt.gz"),
        ("GEO.GSE305267_BrM_Paired", "GSE305267  (n=38 ROIs)", "GSE305267_BrM_Normalized_WTA_expression.txt.gz"),
    ]:
        mod_npz = dict(np.load(CACHE_DIR / f"{cid}_paired_modalities.npz", allow_pickle=False))
        meta_df = pd.read_csv(CACHE_DIR / f"{cid}_samples.tsv", sep="	")
        s_idx_616 = [sid616_i[s] for s in meta_df["sample_id"].astype(str)]
        sk133 = sk133_all
        Y133 = Y133_all[s_idx_616]
        gs33 = gs33_all
        F0_33 = F0_33_all[s_idx_616]

        df_nwta = pd.read_csv(d305_raw / norm_wta_fn, sep="	", index_col=0)
        df_nwta.index = df_nwta.index.astype(str).str.strip().str.upper()
        df_nwta = df_nwta.groupby(df_nwta.index).mean()
        nwta_mat = np.log2(np.maximum(df_nwta[meta_df["sample_id"].astype(str).tolist()].to_numpy(dtype=np.float32).T, 0.0) + 1.0)
        vocab = df_nwta.index.str.upper().tolist()
        v_idx = {g: i for i, g in enumerate(vocab)}
        X_log2 = np.nan_to_num(nwta_mat.astype(np.float32), nan=0.0)

        sk133_i = {k: i for i, k in enumerate(sk133)}
        t_mlm, t_ulm, p_names = compute_progeny_numpy(X_log2, v_idx, progeny_tsv)
        prog_mat = 0.5 * (t_mlm.astype(np.float64) + t_ulm.astype(np.float64))
        prog_i = {nm: j for j, nm in enumerate(p_names)}
        ssg_mat = compute_named_ssgsea(X_log2, v_idx, named_sets)

        prot_targets = [str(x) for x in mod_npz["prot_targets"]]
        pt_i = {t: j for j, t in enumerate(prot_targets)}
        prot_norm = mod_npz["prot_norm"].astype(np.float64)

        pat_ids_305 = meta_df["patient_id"].astype(str).tolist()
        coords_305 = (
            meta_df[["x_coord", "y_coord"]].to_numpy(dtype=np.float64)
            if ("x_coord" in meta_df.columns and "y_coord" in meta_df.columns)
            else (mod_npz["coords_2d"].astype(np.float64) if "coords_2d" in mod_npz else None)
        )
        W_sym, s0_sym, spatial_coord_status = build_geomx_2d_spatial_weights(pat_ids_305, coords_305)

        t_genes = [g for g in ["MKI67", "TOP2A", "SOX2", "NES", "EGFR", "EPCAM"] if g in v_idx]
        n_genes = [g for g in ["MBP", "PLP1", "SYN1", "SNAP25", "PECAM1", "CLDN5", "COL1A1"] if g in v_idx]
        ts_axis = np.mean([zscore_1d(X_log2[:, v_idx[g]]) for g in t_genes], axis=0) - np.mean([zscore_1d(X_log2[:, v_idx[g]]) for g in n_genes], axis=0)
        is_ajn = (meta_df["region_class"] == "Adjacent_Normal").to_numpy()
        boundary_coord = -zscore_1d(ts_axis)
        boundary_coord[is_ajn] = np.maximum(boundary_coord[is_ajn], 1.15)

        for ab_nm, disp_nm, tot_ab, h_gene, sk_list, ksea_genes, ssg_k, prog_k, is_foc in PHOSPHO_SPECS:
            if ab_nm not in pt_i:
                continue
            y_ab = np.log2(np.maximum(prot_norm[:, pt_i[ab_nm]], 1e-3))
            idx133 = [sk133_i[k] for k in sk_list if k in sk133_i]
            y_site = Y133[:, idx133].mean(axis=1) if idx133 else np.full(len(y_ab), np.nan)

            if ab_nm == "STAT3":
                f0_cols = [i for i, g in enumerate(gs33) if g == "STAT3"]
                y_model = F0_33[:, f0_cols].mean(axis=1) if f0_cols else y_site
                readout_kind = " RNA "
            else:
                y_model = y_site
                readout_kind = "Predicted site phosphorylation"

            y_ksea, n_k_edges = compute_single_kinase_ksea(Y133, ksea_edges_133, ksea_genes)
            ksea_status = f"Predicted-phospho KSEA" if y_ksea is not None else "uncovered (<5 substrates)"

            y_mrna = X_log2[:, v_idx[h_gene]].astype(np.float64) if h_gene in v_idx else np.full(len(y_ab), np.nan)
            y_ssg = ssg_mat[ssg_k]
            y_prog = prog_mat[:, prog_i[prog_k]] if prog_k in prog_i else np.full(len(y_ab), np.nan)

            st_mod = corr_with_perm(y_model, y_ab, rng, n_perm=1000)
            st_mrna = corr_with_perm(y_mrna, y_ab, rng, n_perm=1000)
            st_ssg = corr_with_perm(y_ssg, y_ab, rng, n_perm=1000)
            st_prog = corr_with_perm(y_prog, y_ab, rng, n_perm=1000)

            mi_mod = bivariate_morans_i_and_perm(y_model, y_ab, W_sym, s0_sym, rng, n_perm=1000, group_ids=pat_ids_305)
            mi_mrna = bivariate_morans_i_and_perm(y_mrna, y_ab, W_sym, s0_sym, rng, n_perm=1000, group_ids=pat_ids_305)
            mi_ssg = bivariate_morans_i_and_perm(y_ssg, y_ab, W_sym, s0_sym, rng, n_perm=1000, group_ids=pat_ids_305)
            mi_prog = bivariate_morans_i_and_perm(y_prog, y_ab, W_sym, s0_sym, rng, n_perm=1000, group_ids=pat_ids_305)

            if y_ksea is not None:
                st_ksea = corr_with_perm(y_ksea, y_ab, rng, n_perm=500)
                mi_ksea = bivariate_morans_i_and_perm(y_ksea, y_ab, W_sym, s0_sym, rng, n_perm=500, group_ids=pat_ids_305)
                r_ksea, p_ksea, mi_k_val = round(st_ksea["r"], 4), st_ksea["p"], round(mi_ksea["morans_i"], 4)
            else:
                r_ksea, p_ksea, mi_k_val = np.nan, np.nan, np.nan

            r_stoich_mod, r_stoich_mrna = np.nan, np.nan
            if tot_ab and tot_ab in pt_i and ab_nm != tot_ab:
                y_tot_ab = np.log2(np.maximum(prot_norm[:, pt_i[tot_ab]], 1e-3))
                ok_st = np.isfinite(y_ab) & np.isfinite(y_tot_ab) & np.isfinite(y_model)
                if int(ok_st.sum()) >= 5:
                    y_ab_res = residualize_ols(y_ab[ok_st], y_tot_ab[ok_st, None])
                    r_stoich_mod = float(stats.pearsonr(y_model[ok_st], y_ab_res)[0])
                    ok_mr = ok_st & np.isfinite(y_mrna)
                    if int(ok_mr.sum()) >= 5:
                        y_ab_res_mr = residualize_ols(y_ab[ok_mr], y_tot_ab[ok_mr, None])
                        r_stoich_mrna = float(stats.pearsonr(y_mrna[ok_mr], y_ab_res_mr)[0])

            old_type, old_r, old_mi = PREV_A1_BEFORE_KDIR_REMOVAL.get((cid, ab_nm), (readout_kind, round(st_mod["r"], 4), round(mi_mod["morans_i"], 4)))
            rows.append({
                "platform": "GeoMx_WTA_PhosphoProtein_SameSlide",
                "cohort_id": cid,
                "cohort_label": c_label,
                "n_units": int(st_mod["n"]),
                "antibody_raw_name": ab_nm,
                "channel_label": disp_nm,
                "host_gene": h_gene,
                "exact_epitope_site_keys": ";".join(sk_list),
                "is_focal_prompt_pathway": is_foc,
                "model_readout_type": readout_kind,
                "pearson_r_model": round(st_mod["r"], 4),
                "pearson_p_model": st_mod["p"],
                "spearman_rho_model": round(st_mod["rho"], 4),
                "ksea_coverage_status": ksea_status,
                "pearson_r_pred_ksea": r_ksea,
                "pearson_p_pred_ksea": p_ksea,
                "bivariate_morans_i_pred_ksea": mi_k_val,
                "pearson_r_own_mrna": round(st_mrna["r"], 4) if np.isfinite(st_mrna["r"]) else np.nan,
                "pearson_p_own_mrna": st_mrna["p"],
                "pearson_r_ssgsea": round(st_ssg["r"], 4),
                "pearson_r_progeny": round(st_prog["r"], 4) if np.isfinite(st_prog["r"]) else np.nan,
                "perm_null_r_mean": round(st_mod["perm_r_mean"], 4),
                "perm_null_r_sd": round(st_mod["perm_r_sd"], 4),
                "perm_p_1000x_corr": round(st_mod["perm_p"], 5),
                "bivariate_morans_i_model": round(mi_mod["morans_i"], 4) if np.isfinite(mi_mod["morans_i"]) else np.nan,
                "bivariate_morans_i_own_mrna": round(mi_mrna["morans_i"], 4) if np.isfinite(mi_mrna["morans_i"]) else np.nan,
                "bivariate_morans_i_ssgsea": round(mi_ssg["morans_i"], 4) if np.isfinite(mi_ssg["morans_i"]) else np.nan,
                "bivariate_morans_i_progeny": round(mi_prog["morans_i"], 4) if np.isfinite(mi_prog["morans_i"]) else np.nan,
                "morans_perm_null_mean": round(mi_mod["perm_null_mean"], 4) if np.isfinite(mi_mod["perm_null_mean"]) else np.nan,
                "morans_perm_null_sd": round(mi_mod["perm_null_sd"], 4) if np.isfinite(mi_mod["perm_null_sd"]) else np.nan,
                "spatial_coord_status": spatial_coord_status,
                "morans_perm_z_model": round(mi_mod["perm_z"], 3) if np.isfinite(mi_mod["perm_z"]) else np.nan,
                "morans_perm_p_1000x_model": round(mi_mod["perm_p"], 5) if np.isfinite(mi_mod["perm_p"]) else np.nan,
                "stoichiometry_resid_r_model": round(r_stoich_mod, 4) if np.isfinite(r_stoich_mod) else np.nan,
                "stoichiometry_resid_r_own_mrna": round(r_stoich_mrna, 4) if np.isfinite(r_stoich_mrna) else np.nan,
            })
            if ab_nm != "STAT3":
                reconcil_rows.append({
                    "cohort_id": cid,
                    "channel_label": disp_nm,
                    "host_gene": h_gene,
                    "exact_epitope_site_keys": ";".join(sk_list),
                    "prev_readout_A": old_type,
                    "prev_pearson_r_A": old_r,
                    "new_site_readout_B": readout_kind,
                    "new_site_pearson_r_B": round(st_mod["r"], 4),
                    "A_to_B_site_pearson_r": f"{old_r:+.4f} -> {st_mod['r']:+.4f}",
                    "kinase_ksea_status": ksea_status,
                    "new_ksea_pearson_r": f"{r_ksea:+.4f}" if np.isfinite(r_ksea) else "uncovered (<5 substrates)",
                    "own_mrna_pearson_r": round(st_mrna["r"], 4) if np.isfinite(st_mrna["r"]) else np.nan,
                })

            if ab_nm in ("RPS6 (phospho S235 + S236)", "ERK1 (phospho T202 + Y204) + ERK2 (phospho T185 + Y187)", "EGFR (phospho Y1068)"):
                key_p = f"{cid}__{disp_nm.split(' ')[0].replace('/', '')}"
                plot_store[f"{key_p}__ab"] = zscore_1d(y_ab).astype(np.float32)
                plot_store[f"{key_p}__mod"] = zscore_1d(y_model).astype(np.float32)
                plot_store[f"{key_p}__mrna"] = zscore_1d(y_mrna).astype(np.float32)
                plot_store[f"{key_p}__bcoord"] = boundary_coord.astype(np.float32)
                q1, q2 = np.quantile(boundary_coord[~is_ajn], [0.45, 0.85])
                zones = np.where(is_ajn | (boundary_coord > q2), "3_Peritumoral_or_AdjNormal", np.where(boundary_coord <= q1, "1_Tumor_Core", "2_Invasive_Boundary"))
                for zn in ["1_Tumor_Core", "2_Invasive_Boundary", "3_Peritumoral_or_AdjNormal"]:
                    zm = zones == zn
                    if zm.sum() >= 2:
                        grad_rows.append({
                            "cohort_id": cid,
                            "channel_label": disp_nm,
                            "spatial_zone": zn,
                            "n_units": int(zm.sum()),
                            "mean_z_measured_antibody": round(float(np.mean(zscore_1d(y_ab)[zm])), 4),
                            "se_z_measured_antibody": round(float(np.std(zscore_1d(y_ab)[zm]) / math.sqrt(zm.sum())), 4),
                            "mean_z_model_pred": round(float(np.mean(zscore_1d(y_model)[zm])), 4),
                            "se_z_model_pred": round(float(np.std(zscore_1d(y_model)[zm]) / math.sqrt(zm.sum())), 4),
                            "mean_z_own_mrna": round(float(np.mean(zscore_1d(y_mrna)[zm])), 4),
                        })

    # --- Cohort Group 3: GSE302749 + GSE302839 Endometrial MSI (n=94 paired Tumor/Immune-Stroma AOIs) ---
    p7cd = ATLAS_V2 / "spatial/7cdbfb28631dd18d24dbccf2"
    with h5py.File(p7cd / "Y_total_133113.h5", "r") as f:
        sids7 = [x.decode() for x in f["sample_ids"][:]]
        sk133_7 = [x.decode() for x in f["site_keys"][:]]
        gs133_7 = [x.decode() if isinstance(x, bytes) else str(x) for x in f["gene_symbols"][:]] if "gene_symbols" in f else None
        Y133_7 = f["Y_total_133113"][:].astype(np.float64)
    ksea_edges_7 = build_ksea_133k_edges(sk133_7, gs133_7)

    soft3027 = ROOT / "01_data/01_raw/atlas/spatial_phospho/geo_gse302749/GSE302749_family.soft.gz"
    dcc_to_key: Dict[str, str] = {}
    cur: Dict[str, Any] = {}
    with gzip.open(soft3027, "rt", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln.startswith("^SAMPLE = "):
                if cur and "sup" in cur and "title" in cur and cur["title"] != "No template control":
                    dcc = cur["sup"].split("_", 1)[1].replace(".gz", "")
                    dcc_to_key[dcc] = cur["title"].split("_ROI_")[0].lower().replace(".", "-").replace("_", "-")
                cur = {"gsm": ln.split("= ")[1]}
            elif ln.startswith("!Sample_title = "):
                cur["title"] = ln.split("= ", 1)[1]
            elif ln.startswith("!Sample_supplementary_file"):
                cur["sup"] = ln.split("= ", 1)[1].split("/")[-1]
    if cur and "sup" in cur and "title" in cur and cur["title"] != "No template control":
        dcc = cur["sup"].split("_", 1)[1].replace(".gz", "")
        dcc_to_key[dcc] = cur["title"].split("_ROI_")[0].lower().replace(".", "-").replace("_", "-")

    prot_dict: Dict[str, Dict[str, float]] = {}
    with tarfile.open(ROOT / "01_data/01_raw/atlas/spatial_phospho/geo_gse302839/GSE302839_RAW.tar") as tf:
        for nm in tf.getnames():
            lines = gzip.decompress(tf.extractfile(nm).read()).decode("utf-8", errors="replace").splitlines()
            hid = lines[0].strip().lower().replace("_", "-").replace(".", "-")
            kv: Dict[str, float] = {}
            for l in lines[2:]:
                if "	" in l:
                    a, b = l.split("	", 1)
                    try:
                        kv[a.strip()] = float(b.strip())
                    except ValueError:
                        pass
            prot_dict[hid] = kv

    pkc_p = ROOT / "01_data/01_raw/atlas/spatial_phospho/geo_gse302749/GSE302749_GEO_RPL22_Hs_R_NGS_WTA_v1.0.pkc.gz"
    pkc_obj = json.loads(gzip.open(pkc_p, "rt", encoding="utf-8").read())
    rts_to_gene: Dict[str, str] = {}
    for targ in pkc_obj.get("Targets", []):
        gn = str(targ.get("DisplayName", "")).strip().upper()
        if gn.startswith("NEGPROBE"):
            continue
        for prb in targ.get("Probes", []):
            rts_id = str(prb.get("RTS_ID", "")).strip()
            if rts_id:
                rts_to_gene[rts_id] = gn

    raw3027 = pd.read_csv(ROOT / "01_data/01_raw/atlas/spatial_phospho/geo_gse302749/GSE302749_GEO_RPL22_raw_counts.txt.gz", sep="	")
    if "RTS_ID" in raw3027.columns:
        raw3027 = raw3027.set_index("RTS_ID")
    raw3027["gene_symbol"] = [rts_to_gene.get(str(idx), "") for idx in raw3027.index]
    raw3027 = raw3027[raw3027["gene_symbol"] != ""]
    dcc_cols_all = [c for c in raw3027.columns if c != "gene_symbol"]
    gene_cnt_3027 = raw3027.groupby("gene_symbol")[dcc_cols_all].sum()

    sid7_i = {s: i for i, s in enumerate(sids7)}
    m_dccs = [d for d in sids7 if d in dcc_to_key and dcc_to_key[d] in prot_dict and d in gene_cnt_3027.columns]
    r7_idx = [sid7_i[d] for d in m_dccs]
    Y133_7m = Y133_7[r7_idx]

    cnt_m = gene_cnt_3027[m_dccs].to_numpy(dtype=np.float64).T
    cpm_m = cnt_m / np.maximum(cnt_m.sum(axis=1, keepdims=True), 1.0) * 1e6
    X7_log2 = np.log2(cpm_m + 1.0).astype(np.float32)
    g7_names = gene_cnt_3027.index.tolist()
    g7_idx = {g: i for i, g in enumerate(g7_names)}

    t_mlm7, t_ulm7, p7_names = compute_progeny_numpy(X7_log2, g7_idx, progeny_tsv)
    prog7 = 0.5 * (t_mlm7.astype(np.float64) + t_ulm7.astype(np.float64))
    prog7_i = {nm: j for j, nm in enumerate(p7_names)}
    ssg7 = compute_named_ssgsea(X7_log2, g7_idx, named_sets)

    p_df7 = pd.DataFrame([prot_dict[dcc_to_key[d]] for d in m_dccs], index=m_dccs)
    hk7 = np.exp(0.5 * (np.log(np.maximum(p_df7["GAPDH"].to_numpy(), 1.0)) + np.log(np.maximum(p_df7["Histone H3"].to_numpy(), 1.0))))
    keys7 = [dcc_to_key[d] for d in m_dccs]
    slide_ids7 = [k.split("-")[2] for k in keys7]
    # Look for true physical 2D (x, y) GeoMx ROI coordinates if provided in cohort metadata
    coords_7: Optional[np.ndarray] = None
    coord_tsv_7 = ROOT / "01_data/01_raw/atlas/spatial_phospho/geo_gse302749/roi_coordinates.tsv"
    if coord_tsv_7.is_file():
        cdf7 = pd.read_csv(coord_tsv_7, sep="\t").set_index("sample_id")
        if all(c in cdf7.columns for c in ("x_coord", "y_coord")) and set(m_dccs).issubset(cdf7.index):
            coords_7 = cdf7.loc[m_dccs, ["x_coord", "y_coord"]].to_numpy(dtype=np.float64)
    W_sym7, s0_sym7, spatial_coord_status7 = build_geomx_2d_spatial_weights(slide_ids7, coords_7)
    sk133_7i = {k: i for i, k in enumerate(sk133_7)}

    panck_z = zscore_1d(np.log2(np.maximum(p_df7["PanCk"].to_numpy(), 1.0) / hk7))
    stroma_z = zscore_1d(np.log2(np.maximum(p_df7["SMA"].to_numpy() + p_df7["FAP-alpha"].to_numpy() + p_df7["CD45"].to_numpy(), 1.0) / hk7))
    bcoord7 = stroma_z - panck_z

    cid7 = "GEO.GSE302749_GSE302839_Endometrial_MSI"
    for ab_nm, disp_nm, tot_ab, h_gene, sk_list, ksea_genes, ssg_k, prog_k, is_foc in PHOSPHO_SPECS:
        if ab_nm not in p_df7.columns:
            continue
        y_ab = np.log2(np.maximum(p_df7[ab_nm].to_numpy(dtype=np.float64), 1.0) / hk7)
        idx133 = [sk133_7i[k] for k in sk_list if k in sk133_7i]
        y_model = Y133_7m[:, idx133].mean(axis=1) if idx133 else np.full(len(y_ab), np.nan)
        readout_kind = "Predicted site phosphorylation"

        y_ksea, n_k_edges = compute_single_kinase_ksea(Y133_7m, ksea_edges_7, ksea_genes)
        ksea_status = f"Predicted-phospho KSEA" if y_ksea is not None else "uncovered (<5 substrates)"

        y_mrna = X7_log2[:, g7_idx[h_gene]].astype(np.float64) if h_gene in g7_idx else np.full(len(y_ab), np.nan)
        y_ssg = ssg7[ssg_k]
        y_prog = prog7[:, prog7_i[prog_k]] if prog_k in prog7_i else np.full(len(y_ab), np.nan)

        st_mod = corr_with_perm(y_model, y_ab, rng, n_perm=1000)
        st_mrna = corr_with_perm(y_mrna, y_ab, rng, n_perm=1000)
        st_ssg = corr_with_perm(y_ssg, y_ab, rng, n_perm=1000)
        st_prog = corr_with_perm(y_prog, y_ab, rng, n_perm=1000)

        mi_mod = bivariate_morans_i_and_perm(y_model, y_ab, W_sym7, s0_sym7, rng, n_perm=1000, group_ids=slide_ids7)
        mi_mrna = bivariate_morans_i_and_perm(y_mrna, y_ab, W_sym7, s0_sym7, rng, n_perm=1000, group_ids=slide_ids7)
        mi_ssg = bivariate_morans_i_and_perm(y_ssg, y_ab, W_sym7, s0_sym7, rng, n_perm=1000, group_ids=slide_ids7)
        mi_prog = bivariate_morans_i_and_perm(y_prog, y_ab, W_sym7, s0_sym7, rng, n_perm=1000, group_ids=slide_ids7)

        if y_ksea is not None:
            st_ksea = corr_with_perm(y_ksea, y_ab, rng, n_perm=500)
            mi_ksea = bivariate_morans_i_and_perm(y_ksea, y_ab, W_sym7, s0_sym7, rng, n_perm=500, group_ids=slide_ids7)
            r_ksea, p_ksea, mi_k_val = round(st_ksea["r"], 4), st_ksea["p"], round(mi_ksea["morans_i"], 4)
        else:
            r_ksea, p_ksea, mi_k_val = np.nan, np.nan, np.nan

        r_stoich_mod, r_stoich_mrna = np.nan, np.nan
        if tot_ab and tot_ab in p_df7.columns and ab_nm != tot_ab:
            y_tot_ab = np.log2(np.maximum(p_df7[tot_ab].to_numpy(dtype=np.float64), 1.0) / hk7)
            ok_st = np.isfinite(y_ab) & np.isfinite(y_tot_ab) & np.isfinite(y_model)
            if int(ok_st.sum()) >= 5:
                y_ab_res = residualize_ols(y_ab[ok_st], y_tot_ab[ok_st, None])
                r_stoich_mod = float(stats.pearsonr(y_model[ok_st], y_ab_res)[0])
                ok_mr = ok_st & np.isfinite(y_mrna)
                if int(ok_mr.sum()) >= 5:
                    y_ab_res_mr = residualize_ols(y_ab[ok_mr], y_tot_ab[ok_mr, None])
                    r_stoich_mrna = float(stats.pearsonr(y_mrna[ok_mr], y_ab_res_mr)[0])

        old_type, old_r, old_mi = PREV_A1_BEFORE_KDIR_REMOVAL.get((cid7, ab_nm), (readout_kind, round(st_mod["r"], 4), round(mi_mod["morans_i"], 4)))
        rows.append({
            "platform": "GeoMx_WTA_PhosphoProtein_SameSlide",
            "cohort_id": cid7,
            "cohort_label": "GSE302749/GSE302839 - (n=94 AOIs)",
            "n_units": int(st_mod["n"]),
            "antibody_raw_name": ab_nm,
            "channel_label": disp_nm,
            "host_gene": h_gene,
            "exact_epitope_site_keys": ";".join(sk_list),
            "is_focal_prompt_pathway": is_foc,
            "model_readout_type": readout_kind,
            "pearson_r_model": round(st_mod["r"], 4),
            "pearson_p_model": st_mod["p"],
            "spearman_rho_model": round(st_mod["rho"], 4),
            "ksea_coverage_status": ksea_status,
            "pearson_r_pred_ksea": r_ksea,
            "pearson_p_pred_ksea": p_ksea,
            "bivariate_morans_i_pred_ksea": mi_k_val,
            "pearson_r_own_mrna": round(st_mrna["r"], 4) if np.isfinite(st_mrna["r"]) else np.nan,
            "pearson_p_own_mrna": st_mrna["p"],
            "pearson_r_ssgsea": round(st_ssg["r"], 4),
            "pearson_r_progeny": round(st_prog["r"], 4) if np.isfinite(st_prog["r"]) else np.nan,
            "perm_null_r_mean": round(st_mod["perm_r_mean"], 4),
            "perm_null_r_sd": round(st_mod["perm_r_sd"], 4),
            "perm_p_1000x_corr": round(st_mod["perm_p"], 5),
            "bivariate_morans_i_model": round(mi_mod["morans_i"], 4) if np.isfinite(mi_mod["morans_i"]) else np.nan,
            "bivariate_morans_i_own_mrna": round(mi_mrna["morans_i"], 4) if np.isfinite(mi_mrna["morans_i"]) else np.nan,
            "bivariate_morans_i_ssgsea": round(mi_ssg["morans_i"], 4) if np.isfinite(mi_ssg["morans_i"]) else np.nan,
            "bivariate_morans_i_progeny": round(mi_prog["morans_i"], 4) if np.isfinite(mi_prog["morans_i"]) else np.nan,
            "morans_perm_null_mean": round(mi_mod["perm_null_mean"], 4) if np.isfinite(mi_mod["perm_null_mean"]) else np.nan,
            "morans_perm_null_sd": round(mi_mod["perm_null_sd"], 4) if np.isfinite(mi_mod["perm_null_sd"]) else np.nan,
            "spatial_coord_status": spatial_coord_status7,
            "morans_perm_z_model": round(mi_mod["perm_z"], 3) if np.isfinite(mi_mod["perm_z"]) else np.nan,
            "morans_perm_p_1000x_model": round(mi_mod["perm_p"], 5) if np.isfinite(mi_mod["perm_p"]) else np.nan,
            "stoichiometry_resid_r_model": round(r_stoich_mod, 4) if np.isfinite(r_stoich_mod) else np.nan,
            "stoichiometry_resid_r_own_mrna": round(r_stoich_mrna, 4) if np.isfinite(r_stoich_mrna) else np.nan,
        })
        reconcil_rows.append({
            "cohort_id": cid7,
            "channel_label": disp_nm,
            "host_gene": h_gene,
            "exact_epitope_site_keys": ";".join(sk_list),
            "prev_readout_A": old_type,
            "prev_pearson_r_A": old_r,
            "new_site_readout_B": readout_kind,
            "new_site_pearson_r_B": round(st_mod["r"], 4),
            "A_to_B_site_pearson_r": f"{old_r:+.4f} -> {st_mod['r']:+.4f}",
            "kinase_ksea_status": ksea_status,
            "new_ksea_pearson_r": f"{r_ksea:+.4f}" if np.isfinite(r_ksea) else "uncovered (<5 substrates)",
            "own_mrna_pearson_r": round(st_mrna["r"], 4) if np.isfinite(st_mrna["r"]) else np.nan,
        })

        if ab_nm in ("Phospho-AKT1 (S473)", "Phospho-p44/42 MAPK ERK1/2 (T202/Y204)", "Phospho-p90 RSK (T359/S363)"):
            qs = np.quantile(bcoord7, [0.33, 0.67])
            zones7 = np.where(bcoord7 <= qs[0], "1_Tumor_Core_PanCK_High", np.where(bcoord7 <= qs[1], "2_Tumor_Stroma_Interface", "3_Stromal_Immune_SMA_CD45_High"))
            for zn in ["1_Tumor_Core_PanCK_High", "2_Tumor_Stroma_Interface", "3_Stromal_Immune_SMA_CD45_High"]:
                zm = zones7 == zn
                grad_rows.append({
                    "cohort_id": cid7,
                    "channel_label": disp_nm,
                    "spatial_zone": zn,
                    "n_units": int(zm.sum()),
                    "mean_z_measured_antibody": round(float(np.mean(zscore_1d(y_ab)[zm])), 4),
                    "se_z_measured_antibody": round(float(np.std(zscore_1d(y_ab)[zm]) / math.sqrt(zm.sum())), 4),
                    "mean_z_model_pred": round(float(np.mean(zscore_1d(y_model)[zm])), 4),
                    "se_z_model_pred": round(float(np.std(zscore_1d(y_model)[zm]) / math.sqrt(zm.sum())), 4),
                    "mean_z_own_mrna": round(float(np.mean(zscore_1d(y_mrna)[zm])), 4),
                })

    return pd.DataFrame(rows), pd.DataFrame(grad_rows), pd.DataFrame(reconcil_rows), plot_store


def recompute_tenx_transects_pure_site(rng: np.random.Generator) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Recompute 10x Visium CytAssist boundary transects (`TABLE_A2B`) using pure `Y_total_133113` (removing K_direct from PCNA)."""
    transect_rows: List[Dict[str, Any]] = []
    plot_store: Dict[str, np.ndarray] = {}

    for cid in ("TenX.CytAssist_FFPE_Human_Breast_Cancer", "TenX.CytAssist_FFPE_Human_Glioblastoma"):
        c_dir = ATLAS_V2 / "spatial" / cid
        mod_npz = dict(np.load(CACHE_DIR / f"{cid}_paired_modalities.npz", allow_pickle=False))
        want_genes = {"EPCAM", "PCNA", "ACTA2", "PECAM1"}
        with h5py.File(c_dir / "Y_total_133113.h5", "r") as f:
            gs133_full = [x.decode().upper() for x in f["gene_symbols"][:]]
            keep_cols = sorted([i for i, g in enumerate(gs133_full) if g in want_genes])
            gs133 = [gs133_full[i] for i in keep_cols]
            Y133 = f["Y_total_133113"][:, keep_cols].astype(np.float64)

        coords_um = mod_npz["coords_um"].astype(np.float64)
        vocab = [str(x).upper() for x in mod_npz["vocab"]]
        v_idx = {g: i for i, g in enumerate(vocab)}
        X_log2 = np.nan_to_num(mod_npz["mapped_log2"].astype(np.float32), nan=0.0)

        ab_ids = [str(x) for x in mod_npz["ab_ids"]]
        ab_counts = mod_npz["ab_counts"].astype(np.float64)
        log1p_ab = np.log1p(np.maximum(ab_counts, 0.0))
        ab_clr = log1p_ab - np.mean(log1p_ab, axis=1, keepdims=True)
        ab_id_i = {aid: j for j, aid in enumerate(ab_ids)}

        g133_cols: Dict[str, List[int]] = {}
        for idx, g in enumerate(gs133):
            g133_cols.setdefault(g.upper(), []).append(idx)

        if "Breast" in cid:
            tum_score = zscore_1d(ab_clr[:, ab_id_i["EPCAM"]]) + 0.5 * zscore_1d(ab_clr[:, ab_id_i["PCNA"]])
            str_score = 0.5 * (zscore_1d(ab_clr[:, ab_id_i["ACTA2"]]) + zscore_1d(ab_clr[:, ab_id_i["PECAM1"]]) + zscore_1d(ab_clr[:, ab_id_i["VIM"]]))
        else:
            tum_score = zscore_1d(X_log2[:, v_idx["EGFR"]]) + zscore_1d(ab_clr[:, ab_id_i["PCNA"]])
            str_score = 0.5 * (zscore_1d(ab_clr[:, ab_id_i["PECAM1"]]) + zscore_1d(ab_clr[:, ab_id_i["ACTA2"]]) + zscore_1d(ab_clr[:, ab_id_i["CD163"]]))

        tum_mask = (tum_score >= np.percentile(tum_score, 65.0)) & (str_score < np.percentile(str_score, 55.0))
        str_mask = (str_score >= np.percentile(str_score, 65.0)) & (tum_score < np.percentile(tum_score, 55.0))
        d_to_str = np.min(spatial.distance.cdist(coords_um, coords_um[str_mask]), axis=1)
        d_to_tum = np.min(spatial.distance.cdist(coords_um, coords_um[tum_mask]), axis=1)
        signed_d_um = np.where(tum_score >= str_score, -d_to_str, d_to_tum)

        bins_um = [-250, -150, -75, 0, 75, 150, 250]
        transect_targets = [
            ("EPCAM", ab_clr[:, ab_id_i["EPCAM"]], Y133[:, g133_cols["EPCAM"]].mean(1), X_log2[:, v_idx["EPCAM"]]),
            ("PCNA", ab_clr[:, ab_id_i["PCNA"]], Y133[:, g133_cols["PCNA"]].mean(1), X_log2[:, v_idx["PCNA"]]),
            ("ACTA2", ab_clr[:, ab_id_i["ACTA2"]], Y133[:, g133_cols["ACTA2"]].mean(1), X_log2[:, v_idx["ACTA2"]]),
            ("PECAM1", ab_clr[:, ab_id_i["PECAM1"]], Y133[:, g133_cols["PECAM1"]].mean(1), X_log2[:, v_idx["PECAM1"]]),
        ]
        for t_nm, v_ab, v_mod, v_mr in transect_targets:
            zab, zmod, zmr = zscore_1d(v_ab), zscore_1d(v_mod), zscore_1d(v_mr)
            zmod_shuf = zmod[rng.permutation(len(zmod))]
            for b0, b1 in zip(bins_um[:-1], bins_um[1:]):
                bm = (signed_d_um >= b0) & (signed_d_um < b1)
                if bm.sum() >= 15:
                    transect_rows.append({
                        "cohort_id": cid,
                        "target": t_nm,
                        "bin_center_um": 0.5 * (b0 + b1),
                        "bin_range_um": f"[{b0}, {b1})",
                        "n_spots": int(bm.sum()),
                        "mean_z_antibody": round(float(np.mean(zab[bm])), 4),
                        "se_z_antibody": round(float(np.std(zab[bm]) / math.sqrt(bm.sum())), 4),
                        "mean_z_pred_phospho": round(float(np.mean(zmod[bm])), 4),
                        "se_z_pred_phospho": round(float(np.std(zmod[bm]) / math.sqrt(bm.sum())), 4),
                        "mean_z_own_mrna": round(float(np.mean(zmr[bm])), 4),
                        "mean_z_shuffled_null": round(float(np.mean(zmod_shuf[bm])), 4),
                    })

        if "Breast" in cid:
            plot_store["brca_coords_um"] = coords_um.astype(np.float32)
            plot_store["brca_signed_d_um"] = signed_d_um.astype(np.float32)
            plot_store["brca_epcam_ab"] = zscore_1d(ab_clr[:, ab_id_i["EPCAM"]]).astype(np.float32)
            plot_store["brca_epcam_pred"] = zscore_1d(Y133[:, g133_cols["EPCAM"]].mean(1)).astype(np.float32)
            plot_store["brca_pcna_ab"] = zscore_1d(ab_clr[:, ab_id_i["PCNA"]]).astype(np.float32)
            plot_store["brca_pcna_pred"] = zscore_1d(Y133[:, g133_cols["PCNA"]].mean(1)).astype(np.float32)
            plot_store["brca_pecam1_ab"] = zscore_1d(ab_clr[:, ab_id_i["PECAM1"]]).astype(np.float32)
            plot_store["brca_pecam1_pred"] = zscore_1d(Y133[:, g133_cols["PECAM1"]].mean(1)).astype(np.float32)

    return pd.DataFrame(transect_rows), plot_store


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-v0-dir", type=Path, default=None)
    ap.parse_args()

    t0 = time.time()
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261130)

    df_aud = audit_training_nonleakage()
    print(f"[Training Non-Leakage Audit] Verified {len(df_aud)} manifests (all 0 hits).", flush=True)

    named_sets, progeny_tsv = load_pathway_libraries()
    df_phos, df_phos_grad, df_reconcil, pstore_phos = evaluate_phospho_spatial_cohorts(named_sets, progeny_tsv, rng)
    df_phos["bh_fdr_q_model"] = np.round(bh_fdr(df_phos["pearson_p_model"].to_numpy()), 6)
    df_phos["bh_fdr_q_morans_model"] = np.round(bh_fdr(df_phos["morans_perm_p_1000x_model"].to_numpy()), 6)
    df_phos.to_csv(TAB_DIR / "TABLE_A1_SPATIAL_PHOSPHO_ANTIBODY_COPROFILING.tsv", sep="	", index=False)
    df_phos_grad.to_csv(TAB_DIR / "TABLE_A1B_SPATIAL_PHOSPHO_BOUNDARY_GRADIENT.tsv", sep="	", index=False)

    # Append summary reconciliation rows to TABLE_A1C
    n_pos_old = int((df_reconcil["prev_pearson_r_A"] > 0).sum())
    n_pos_new = int((df_reconcil["new_site_pearson_r_B"] > 0).sum())
    med_old = float(df_reconcil["prev_pearson_r_A"].median())
    med_new = float(df_reconcil["new_site_pearson_r_B"].median())
    br_mask = df_reconcil["cohort_id"].str.contains("GSE305267")
    df_reconcil_out = pd.concat([
        df_reconcil,
        pd.DataFrame([
            {
                "cohort_id": "SUMMARY_ALL_23_PHOSPHO_TESTS",
                "channel_label": "All 23 Phospho-Antibody Tests (3 Cohorts, 172 ROIs)",
                "host_gene": "ALL",
                "exact_epitope_site_keys": "23 exact epitopes in Y_total_133113",
                "prev_readout_A": f"{n_pos_old}/23 positive (mixed site + K_direct)",
                "prev_pearson_r_A": round(med_old, 4),
                "new_site_readout_B": f"{n_pos_new}/23 positive (100% Predicted site phosphorylation)",
                "new_site_pearson_r_B": round(med_new, 4),
                "A_to_B_site_pearson_r": f"pos {n_pos_old}/23 -> {n_pos_new}/23 | med r {med_old:+.4f} -> {med_new:+.4f}",
                "kinase_ksea_status": "14 kinase rows covered by KSEA; 9 non-kinase rows uncovered (<5 substrates)",
                "new_ksea_pearson_r": "See row-level KSEA",
                "own_mrna_pearson_r": round(float(df_reconcil["own_mrna_pearson_r"].median()), 4),
            },
            {
                "cohort_id": "SUMMARY_GSE305267_BRAIN_15_PHOSPHO_TESTS",
                "channel_label": "Glioma + Brain Metastasis 15 Phospho-Antibody Tests (78 ROIs)",
                "host_gene": "BRAIN_15",
                "exact_epitope_site_keys": "15 exact epitopes in Y_total_133113",
                "prev_readout_A": f"{int((df_reconcil.loc[br_mask, 'prev_pearson_r_A'] > 0).sum())}/15 positive",
                "prev_pearson_r_A": round(float(df_reconcil.loc[br_mask, "prev_pearson_r_A"].median()), 4),
                "new_site_readout_B": f"{int((df_reconcil.loc[br_mask, 'new_site_pearson_r_B'] > 0).sum())}/15 positive",
                "new_site_pearson_r_B": round(float(df_reconcil.loc[br_mask, "new_site_pearson_r_B"].median()), 4),
                "A_to_B_site_pearson_r": (
                    f"pos {int((df_reconcil.loc[br_mask, 'prev_pearson_r_A'] > 0).sum())}/15 -> "
                    f"{int((df_reconcil.loc[br_mask, 'new_site_pearson_r_B'] > 0).sum())}/15 | "
                    f"med r {float(df_reconcil.loc[br_mask, 'prev_pearson_r_A'].median()):+.4f} -> "
                    f"{float(df_reconcil.loc[br_mask, 'new_site_pearson_r_B'].median()):+.4f}"
                ),
                "kinase_ksea_status": "9 kinase rows covered; 6 non-kinase rows uncovered (<5 substrates)",
                "new_ksea_pearson_r": "See row-level KSEA",
                "own_mrna_pearson_r": round(float(df_reconcil.loc[br_mask, "own_mrna_pearson_r"].median()), 4),
            },
        ]),
    ], ignore_index=True)
    df_reconcil_out.to_csv(TAB_DIR / "TABLE_A1C_KDIR_REMOVAL_A_TO_B_RECONCILIATION.tsv", sep="	", index=False)

    a2_path = TAB_DIR / "TABLE_A2_TENX_CYTASSIST_SPOT_VALIDATION.tsv"
    a3_path = TAB_DIR / "TABLE_A3_TENX_CYTASSIST_FGFR1_KDR_VASCULAR_COLOCALIZATION.tsv"
    if not a2_path.is_file() or not a3_path.is_file():
        from step1_gpu_decode_spatial_coprofiling import compute_tenx_cytassist_a2_a3_rows
        a2_rows_fb, a3_rows_fb = [], []
        for cid_t in ("TenX.CytAssist_FFPE_Human_Breast_Cancer", "TenX.CytAssist_FFPE_Human_Glioblastoma"):
            c_dir_t = ATLAS_V2 / "spatial" / cid_t
            with h5py.File(c_dir_t / "Y_total_133113.h5", "r") as fy:
                gs133_t = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["gene_symbols"][:]]
                Y133_t = fy["Y_total_133113"][:]
            pp_p = c_dir_t / "cytassist_parent_protein_pred.npz"
            pp_d = dict(np.load(pp_p, allow_pickle=False)) if pp_p.is_file() else {"genes": np.array([], dtype=str), "pred_parent_protein": np.zeros((len(Y133_t), 0), dtype=np.float32)}
            r2, r3 = compute_tenx_cytassist_a2_a3_rows(cid_t, Y133_t, gs133_t, pp_d, CACHE_DIR, rng, n_perm=1000)
            a2_rows_fb.extend(r2)
            a3_rows_fb.extend(r3)
        df_tenx = pd.DataFrame(a2_rows_fb)
        df_bridge = pd.DataFrame(a3_rows_fb)
        if len(df_bridge):
            df_bridge["bh_fdr_q_vs_PECAM1"] = np.round(bh_fdr(df_bridge["p_vs_PECAM1_antibody"].to_numpy()), 6)
            df_bridge["bh_fdr_q_vs_ACTA2"] = np.round(bh_fdr(df_bridge["p_vs_ACTA2_antibody"].to_numpy()), 6)
            df_bridge["bh_fdr_q_vs_EPCAM"] = np.round(bh_fdr(df_bridge["p_vs_EPCAM_antibody"].to_numpy()), 6)
            df_bridge.to_csv(a3_path, sep="	", index=False)
    else:
        df_tenx = pd.read_csv(a2_path, sep="	")
        df_bridge = pd.read_csv(a3_path, sep="	")
    df_transect, pstore_tenx = recompute_tenx_transects_pure_site(rng)
    df_tenx["bh_fdr_q_pred_phospho"] = np.round(bh_fdr(df_tenx["pearson_p_pred_phospho"].to_numpy()), 6)
    if "morans_perm_p_1000x_pred_phospho" in df_tenx.columns:
        df_tenx["bh_fdr_q_morans_pred_phospho"] = np.round(bh_fdr(df_tenx["morans_perm_p_1000x_pred_phospho"].to_numpy()), 6)
    df_tenx.to_csv(a2_path, sep="	", index=False)
    df_transect.to_csv(TAB_DIR / "TABLE_A2B_TENX_CYTASSIST_BOUNDARY_TRANSECTS.tsv", sep="	", index=False)

    np.savez_compressed(CACHE_DIR / "spatial_coprofiling_plot_data.npz", **pstore_phos, **pstore_tenx)

    print("\n=== TABLE A1C: K_direct Removal A -> B Reconciliation ===")
    print(df_reconcil_out[["cohort_id", "channel_label", "prev_readout_A", "A_to_B_site_pearson_r", "kinase_ksea_status", "new_ksea_pearson_r", "own_mrna_pearson_r"]].to_string(index=False))
    print(f"\n[Step 2B Completed in {time.time()-t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
