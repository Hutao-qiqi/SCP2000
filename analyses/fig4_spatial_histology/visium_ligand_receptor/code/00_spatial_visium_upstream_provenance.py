#!/usr/bin/env python3
"""Run the upstream spatial ligand-receptor kinase benchmark across 16 primary human 10x Visium
tumor slides (24,820 spots) covering paracrine signaling axes within 100 um of ligand-high
sender niches. Compares substrate-based kinase activity against MAGIC-imputed, COMMOT, CellChat,
LIANA+, NicheNet, PROGENy, ssGSEA, and leave-one-slide-out linear baselines using spatial block
permutations and random kinase nulls.
"""
from __future__ import annotations
import os
import tempfile
from pathlib import Path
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
"""Final Fig. 2 Spatial Ligand-Receptor Kinase Benchmark & Main Figure Generator
with Complete Fair Whole-Transcriptome Zero-Shot Baselines on Both All Spots and Receptor mRNA = 0 Spots.

Evaluates 16 primary human 10x Visium tumor slides (Breast n=4, Colorectal n=4, Renal n=5, Cutaneous BCC n=3;
24,820 spots total) across canonical paracrine Ligand -> Receptor Kinase axes under a unified binary proximity metric:
  Label y = 1: receiver-compartment spot is within 100 um (0 < d <= 1.45 * pitch, Visium Ring 1) of a
               ligand high-expression sender region (local 100 um sender-weighted ligand >= 85th percentile & > 0),
               excluding the sender core itself to prevent autocrine ligand spillover.
  Label y = 0: receiver-compartment spot is > 100 um outside the ligand high-expression region.
  Evaluated BOTH on All Receiver Spots AND separately on Receptor-mRNA Zero-Capture Spots (receptor UMI == 0).

Compares side-by-side (including full Whole-Transcriptome zero-shot baselines on Receptor mRNA = 0 spots):
  1. Zero-Shot Whole-Transcriptome Kinase Activity (Ours):
     - v2 Substrate-Based KSEA(Y_total) Receptor Kinase Activity (frozen human non-spatial bundle 091c6ea2, uncentered, no coords; zero deprecated P_pathway / K_direct headline readouts; slide/patient-level spatial block permutation + BH-FDR)
  2. Zero-Shot Whole-Transcriptome Imputation + Spatial CCC / Readouts (same full-transcriptome input, no spatial label fitting):
     - Whole-RNA MAGIC Diffusion Imputed Receptor mRNA (van Dijk et al., Cell 2018; PCA-50 kNN Markov t=3 on expression manifold, no coords)
     - Whole-RNA MAGIC-Imputed Ligand x Receptor mRNA Product
     - Whole-RNA MAGIC-Imputed + COMMOT Spatial Optimal Transport (rescues receiver capacity R_j from dropout)
     - Whole-RNA MAGIC-Imputed + CellChat v2 Spatial Mass-Action Law (rescues Hill numerator R_j from dropout)
  3. Zero-Shot Whole-Transcriptome Protein & Pathway Footprint Baselines (no spatial coords, no label fitting):
     - Whole-RNA -> Parent Protein Abundance (frozen CPTAC RNA->Protein teacher + F0)
     - Whole-RNA NicheNet Intracellular Target-Gene Signature (Browaeys et al., Nat. Methods 2020; excludes L & R)
     - Whole-RNA decoupleR / PROGENy Pathway Footprint (Badia-i-Mompel et al., Bioinform. Adv. 2022; 0.5*(MLM+ULM))
     - Whole-RNA ssGSEA Signaling Pathway Enrichment (Hallmark + KEGG + Reactome)
  4. Unimputed 1-2 Gene Readouts & Spatial CCC Tools (collapse to 0.500 when raw Receptor UMI == 0):
     - Raw COMMOT Spatial OT, Raw CellChat Spatial, LIANA+ Spatial Bivariate Cosine, Raw Ligand x Receptor mRNA, Raw Receptor Own mRNA
  5. Supervised Whole-Transcriptome Reference Ceiling (16-fold Leave-One-Slide-Out CV trained on y_100um labels):
     - Whole-Transcriptome L2 Logistic & Ridge Regression (LOSO CV, plotted as dashed supervised TME border ceiling)
  6. Empirical Negative Controls (>= 1,000 real permutations / random multi-group draws, zero small hand-picked lists):
     - Negative Control 1: 1,000 within-slide spatial permutations of ligand positions (~0.500)
     - Negative Control 2: Empirical mean over 2,000 randomly drawn 4-kinase non-target receptor/kinase groups (~0.500)
"""
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "6")

import json
import math
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import scipy.sparse
if not hasattr(scipy.sparse, "sparray"):
    scipy.sparse.sparray = scipy.sparse.spmatrix
if os.path.join(os.environ.get("SCP2000_TMPDIR", tempfile.gettempdir()), "spatial_ccc_lib") not in sys.path:
    sys.path.insert(0, os.path.join(os.environ.get("SCP2000_TMPDIR", tempfile.gettempdir()), "spatial_ccc_lib"))

warnings.filterwarnings("ignore")

import anndata as ad
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import numpy as np
import pandas as pd
from scipy import sparse, spatial, stats
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

import liana as li
from omicverse.external import commot as ov_ct

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v2_inference as V2I
from fig3_pathway_baselines import (
    KINASE_TO_PROGENY_PATHWAY,
    build_ssgsea_kinase_mappings,
    compute_progeny_numpy,
    compute_ssgsea_422_matrices,
)
from run_fig2_visium_spatial_ligand_receptor_kinase import COMPARTMENT_MARKERS, PARACRINE_AXES

OUT_DIR = WS / "experiments/bulk/fig2_spatial_ligand_receptor_20261129"
BUNDLE_PATH = WS / "weights/scp2000_frozen_ensemble.pt"
PATHWAY_REF = WS / "01_data/02_processed/pathway_references_20261129"
KSP_PATH = WS / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
OMNIPATH_PATH = WS / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv"

N_SHUF_LIGAND = 1000
N_RAND_KIN_GROUPS = 2000
MIN_KSEA_SUBSTRATES = 5

# Canonical PROGENy pathway mapping covering all 12 spatial receptor kinases
RECEPTOR_TO_PROGENY_PATHWAYS: Dict[str, List[str]] = {
    "TGFBR1": ["TGFb"],
    "TGFBR2": ["TGFb"],
    "KDR": ["VEGF"],
    "FLT1": ["VEGF"],
    "PDGFRB": ["VEGF", "PI3K"],
    "EGFR": ["EGFR", "MAPK"],
    "ERBB2": ["EGFR", "MAPK", "PI3K"],
    "MET": ["EGFR", "MAPK", "PI3K"],
    "FGFR1": ["EGFR", "MAPK"],
    "FGFR2": ["EGFR", "MAPK"],
    "AXL": ["PI3K", "EGFR", "MAPK"],
    "IGF1R": ["PI3K", "MAPK"],
}

RECEPTOR_FAMILY_EXCL: Dict[str, set] = {
    "TGFBR1": {"TGFBR1", "TGFBR2", "ACVR1", "ACVR1B", "ACVR2A", "ACVR2B", "BMPR1A", "BMPR1B", "BMPR2"},
    "TGFBR2": {"TGFBR1", "TGFBR2", "ACVR1", "ACVR1B", "ACVR2A", "ACVR2B", "BMPR1A", "BMPR1B", "BMPR2"},
    "KDR": {"KDR", "FLT1", "FLT4", "PDGFRA", "PDGFRB"},
    "FLT1": {"KDR", "FLT1", "FLT4", "PDGFRA", "PDGFRB"},
    "PDGFRB": {"PDGFRA", "PDGFRB", "KDR", "FLT1", "KIT", "FLT3"},
    "EGFR": {"EGFR", "ERBB2", "ERBB3", "ERBB4", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"},
    "ERBB2": {"EGFR", "ERBB2", "ERBB3", "ERBB4", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "AKT1", "AKT2"},
    "MET": {"MET", "MST1R", "AXL", "EGFR", "MAPK1", "MAPK3", "AKT1"},
    "FGFR1": {"FGFR1", "FGFR2", "FGFR3", "FGFR4", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"},
    "FGFR2": {"FGFR1", "FGFR2", "FGFR3", "FGFR4", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"},
    "AXL": {"AXL", "MERTK", "TYRO3", "AKT1", "AKT2", "AKT3", "MTOR", "MAPK1", "MAPK3", "SRC", "PTK2"},
    "IGF1R": {"IGF1R", "INSR", "INSRR", "AKT1", "AKT2", "AKT3", "MTOR", "RPS6KB1"},
}



def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate adjustment ignoring NaNs."""
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = np.clip(arr[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum(1.0, ranked * float(m) / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = np.clip(adj[inv], 0.0, 1.0)
    return out


def safe_wilcoxon_greater(x: np.ndarray, y: Optional[np.ndarray] = None) -> float:
    """One-sided Wilcoxon signed-rank test across independent patient/slide units."""
    diff = np.asarray(x, dtype=np.float64) if y is None else (np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64))
    diff = diff[np.isfinite(diff)]
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) < 3:
        return np.nan
    try:
        return float(stats.wilcoxon(nz, alternative="greater").pvalue)
    except Exception:
        return np.nan


def make_spatial_blocks(coords: np.ndarray, target_block_spots: int = 25) -> List[np.ndarray]:
    """Partition 2D Visium spot coordinates into contiguous rectangular spatial blocks
    to preserve local spatial autocorrelation during block permutation."""
    n = len(coords)
    if n == 0:
        return []
    n_blocks_target = max(9, int(round(n / max(target_block_spots, 5))))
    side = max(3, int(round(math.sqrt(n_blocks_target))))
    x = coords[:, 0].astype(np.float64)
    y = coords[:, 1].astype(np.float64)
    x_edges = np.quantile(x, np.linspace(0.0, 1.0, side + 1))
    y_edges = np.quantile(y, np.linspace(0.0, 1.0, side + 1))
    bx = np.clip(np.searchsorted(x_edges[1:-1], x, side="right"), 0, side - 1)
    by = np.clip(np.searchsorted(y_edges[1:-1], y, side="right"), 0, side - 1)
    b_ids = bx * side + by
    return [np.flatnonzero(b_ids == bid) for bid in np.unique(b_ids) if int((b_ids == bid).sum()) > 0]


def spatial_block_permute_vector(vec: np.ndarray, blocks: List[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Permute contiguous 2D spatial blocks across the tissue grid (preserving within-block structure)."""
    n_b = len(blocks)
    if n_b <= 1:
        return vec[rng.permutation(len(vec))]
    perm_blocks = rng.permutation(n_b)
    out = np.empty_like(vec)
    src_vals = np.concatenate([vec[blocks[bi]] for bi in perm_blocks])
    pos = 0
    for dst_idx in blocks:
        m = len(dst_idx)
        out[dst_idx] = src_vals[pos : pos + m]
        pos += m
    return out


def build_ksea_projection(
    site_keys: Sequence[str],
    site_genes: Sequence[str],
    enzyme_hgnc_422: Sequence[str],
    enzyme_names_422: Sequence[str],
    *,
    ksp_path: Path = KSP_PATH,
    omnipath_path: Path = OMNIPATH_PATH,
    min_substrates: int = MIN_KSEA_SUBSTRATES,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build substrate-based KSEA projection matrix W_ksea ([n_sites, 422]) from OmniPath/PSP priors."""
    sk_list = [str(k).strip() for k in site_keys]
    sg_list = [str(g).strip().upper() for g in site_genes]
    sk_to_i = {k: i for i, k in enumerate(sk_list)}
    gs_to_i: Dict[str, List[int]] = defaultdict(list)
    for i, (k, g) in enumerate(zip(sk_list, sg_list)):
        if g and ":" in k:
            for tok in k.split(":", 1)[1].split("_"):
                gs_to_i[f"{g}:{tok}"].append(i)

    kin_cols: Dict[str, set] = defaultdict(set)
    loaded_prior = False
    if omnipath_path.is_file():
        op = pd.read_csv(omnipath_path, sep="\t")
        if "modification" in op.columns:
            op = op[op["modification"] == "phosphorylation"]
        for r in op.itertuples(index=False):
            kg = str(getattr(r, "enzyme_genesymbol", "")).strip().upper()
            sk = f"{getattr(r, 'substrate', '')}:{getattr(r, 'residue_type', '')}{getattr(r, 'residue_offset', '')}"
            if sk in sk_to_i:
                kin_cols[kg].add(sk_to_i[sk])
        loaded_prior = True
    if ksp_path.is_file():
        ksp = pd.read_csv(ksp_path, sep="\t")
        for kg, sg, ss, hs in zip(ksp["kinase_gene"], ksp["substrate_gene"], ksp["substrate_site"], ksp["has_site"]):
            if bool(hs):
                kin_cols[str(kg).strip().upper()].update(gs_to_i.get(f"{str(sg).strip().upper()}:{str(ss).strip()}", []))
        loaded_prior = True
    if not loaded_prior:
        from scp2000.bundle import resolve_assets_path
        assets_p = resolve_assets_path(None, bundle_path=BUNDLE_PATH)
        with np.load(assets_p, allow_pickle=False) as az:
            for kg, us in zip(az["psp_edge_kinases"].astype(str), az["psp_edge_uniprot_sites"].astype(str)):
                if us in sk_to_i:
                    kin_cols[kg.strip().upper()].add(sk_to_i[us])

    hgnc_422 = [str(x).strip().upper() for x in enzyme_hgnc_422]
    enz_422 = [str(x).strip() for x in enzyme_names_422]
    W_ksea = np.zeros((len(sk_list), len(hgnc_422)), dtype=np.float32)
    valid = np.zeros(len(hgnc_422), dtype=bool)
    n_subs = np.zeros(len(hgnc_422), dtype=np.int32)
    for j, hk in enumerate(hgnc_422):
        cs = sorted(kin_cols.get(hk, ()))
        if enz_422[j].upper().endswith("_TYR"):
            cs = [c for c in cs if ":Y" in sk_list[c]]
        n_subs[j] = len(cs)
        if len(cs) >= min_substrates:
            W_ksea[cs, j] = 1.0 / math.sqrt(float(len(cs)))
            valid[j] = True
    return W_ksea, valid, n_subs


def compute_ksea_matrix(Y_total: np.ndarray, W_ksea: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Compute classical z-score KSEA `(mean_sub - mean_bg) * sqrt(m) / sd_bg` per spot."""
    Y = np.asarray(Y_total, dtype=np.float64)
    mu = np.nanmean(Y, axis=1, keepdims=True)
    sd = np.maximum(np.nanstd(Y, axis=1, ddof=1, keepdims=True), 1e-8)
    Z = np.nan_to_num((Y - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out = (Z @ W_ksea).astype(np.float32)
    out[:, ~valid_mask] = np.nan
    return out


def safe_auroc(y: np.ndarray, score: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(score)
    if ok.sum() < 10:
        return np.nan
    yy = y[ok].astype(int)
    ss = score[ok].astype(np.float64)
    if yy.sum() < 5 or (len(yy) - yy.sum()) < 5:
        return np.nan
    if np.std(ss) <= 1e-12:
        return 0.5000
    return float(roc_auc_score(yy, ss))


def magic_diffuse_whole_transcriptome(
    X_full_log1p: np.ndarray, X_target_cols: np.ndarray, n_pca: int = 50, knn: int = 15, ka: int = 5, t_steps: int = 3
) -> np.ndarray:
    """Exact van Dijk et al. (Cell 2018) MAGIC Markov Affinity-based Graph Imputation on the full spot transcriptome
    (strictly gene-expression manifold, ZERO spatial coordinates)."""
    n_spots = X_full_log1p.shape[0]
    k_eff = min(knn, max(n_spots - 2, 3))
    ka_eff = min(ka, k_eff - 1)
    svd = TruncatedSVD(n_components=min(n_pca, min(X_full_log1p.shape) - 2), random_state=42)
    Z = svd.fit_transform(X_full_log1p)
    kd = spatial.cKDTree(Z)
    dists, idxs = kd.query(Z, k=k_eff + 1)
    dists = dists[:, 1:]  # drop self
    idxs = idxs[:, 1:]
    sigma = np.maximum(dists[:, ka_eff - 1 : ka_eff], 1e-6)
    w_vals = np.exp(-((dists / sigma) ** 2))
    rows = np.repeat(np.arange(n_spots), k_eff)
    W = sparse.csr_matrix((w_vals.ravel(), (rows, idxs.ravel())), shape=(n_spots, n_spots))
    W = W + W.T
    W.setdiag(1.0)
    row_sums = np.maximum(np.asarray(W.sum(axis=1)).ravel(), 1e-12)
    P = sparse.diags(1.0 / row_sums) @ W
    out = X_target_cols.astype(np.float64, copy=True)
    for _ in range(t_steps):
        out = P @ out
    return out.astype(np.float32)


def load_all_slides_data() -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame, List[str], List[str]]:
    t0 = time.time()
    z = np.load(OUT_DIR / "VISIUM_SPOT_PLOT_CACHE.npz", allow_pickle=True)
    sen = pd.read_csv(OUT_DIR / "VISIUM_SLIDE_SENSORS.tsv", sep="\t")
    man = pd.read_csv(WS / "01_data/03_results/atlas_v2/manifests/ATLAS_V2_COHORT_MANIFEST.tsv", sep="\t")
    p_map = {str(r["cohort_id"]): Path(str(r["input_path"])) for _, r in man[man["modality"] == "spatial"].iterrows()}
    skin_dir = WS / "01_data/02_processed/atlas/single_cell_project/cellxgene/cancer_atlas/skin_melanoma/34f12de7-c5e5-4813-a136-832677f98ac8"
    p_map["skin_visium_bcc_nose_A"] = skin_dir / "4b8b655f-5a5a-4393-b900-0f0700f71444.h5ad"
    p_map["skin_visium_bcc_cheek_B"] = skin_dir / "67f3332e-fbfa-4b93-be06-ff909baf1ca3.h5ad"

    emap = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    raw_hgnc_422 = [str(x).strip().upper() for x in emap["hgnc_symbol"]]
    enz_col = "enzyme_name" if "enzyme_name" in emap.columns else ("enzyme_422_name" if "enzyme_422_name" in emap.columns else "hgnc_symbol")
    raw_enz_422 = [str(x).strip() for x in emap[enz_col]]
    hgnc_to_eidx: Dict[str, int] = {}
    hgnc_to_uniprot: Dict[str, str] = {}
    for i, r in emap.iterrows():
        hk = str(r["hgnc_symbol"]).strip().upper()
        hgnc_to_eidx.setdefault(hk, int(i))
        hgnc_to_uniprot.setdefault(hk, str(r["uniprot_id"]).strip())

    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=WS, code_root=CODE_ROOT, device="cpu")
    fref_pnames = [str(x).strip() for x in runner.fref["parent_names"]]
    uniprot_to_pidx = {u: idx for idx, u in enumerate(fref_pnames)}
    w_ksea_cache: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_w_ksea(skeys: Sequence[str], sgenes: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ck = (len(skeys), str(skeys[0]) if len(skeys) else "")
        if ck not in w_ksea_cache:
            w_ksea_cache[ck] = build_ksea_projection(skeys, sgenes, raw_hgnc_422, raw_enz_422, min_substrates=MIN_KSEA_SUBSTRATES)
        return w_ksea_cache[ck]

    cache_ligs = list(z["ligands"])
    cache_recs = list(z["receptors"])

    slides: Dict[str, Dict[str, Any]] = {}
    shared_genes_set: Optional[set] = None

    for _, sr in sen.iterrows():
        cid = str(sr["cohort_id"])
        gid = int(sr["assigned_gid"])
        patient_id = (
            str(sr["patient_id"]) if "patient_id" in sen.columns and pd.notna(sr["patient_id"]) else
            (str(sr["donor_id"]) if "donor_id" in sen.columns and pd.notna(sr["donor_id"]) else cid)
        )
        coords = z[f"{cid}__coords"].astype(np.float64)
        pitch = float(z[f"{cid}__pitch"][0])

        adata = ad.read_h5ad(p_map[cid])
        X_mat = adata.raw.X if adata.raw is not None else adata.X
        var_df = adata.raw.var if adata.raw is not None else adata.var
        for col in ("feature_name", "gene_symbols", "gene_name"):
            if col in var_df.columns:
                gs = [str(x).strip().upper() for x in var_df[col]]
                break
        else:
            gs = [str(x).strip().upper() for x in var_df.index]

        coords_all = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
        kd = spatial.cKDTree(coords_all)
        _, idx_keep = kd.query(coords, k=1)
        X_sub = X_mat[idx_keep]
        X_dense = X_sub.toarray().astype(np.float32) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float32)
        X_dense = np.maximum(np.nan_to_num(X_dense, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        nz = X_dense[:min(80, len(X_dense))]
        nz = nz[nz > 0]
        if len(nz) > 0 and float(np.max(nz)) < 25.0 and float(np.mean(np.abs(nz - np.round(nz)) < 1e-3)) < 0.15:
            X_dense = np.expm1(X_dense).astype(np.float32)

        umi_sum = np.maximum(X_dense.sum(axis=1, dtype=np.float64), 1.0)
        X_cpm = (X_dense / umi_sum[:, None].astype(np.float32) * 1e6).astype(np.float32)
        X_cp10k_log1p = np.log1p(X_dense / umi_sum[:, None].astype(np.float32) * 1e4).astype(np.float32)

        g_to_cols: Dict[str, List[int]] = defaultdict(list)
        for j, gn in enumerate(gs):
            if gn and gn != "NAN":
                g_to_cols[gn].append(j)
        if shared_genes_set is None:
            shared_genes_set = set(g_to_cols.keys())
        else:
            shared_genes_set &= set(g_to_cols.keys())

        comp_scores: Dict[str, np.ndarray] = {}
        for cname, mlist in COMPARTMENT_MARKERS.items():
            arrs = []
            for mg in mlist:
                if mg in g_to_cols:
                    jj = g_to_cols[mg]
                    v = X_cpm[:, jj[0]] if len(jj) == 1 else X_cpm[:, jj].mean(axis=1)
                    lv = np.log2(np.maximum(v, 0.0) + 1.0)
                    if np.std(lv) > 1e-6:
                        arrs.append((lv - np.mean(lv)) / np.std(lv))
            comp_scores[cname] = np.mean(arrs, axis=0) if arrs else np.zeros(len(coords), dtype=np.float64)
        comp_scores["stromal_or_tumor"] = np.maximum(comp_scores["stromal_fibroblast"], comp_scores["malignant_epithelial"])

        rna_z, _ = runner.map_rna_to_fit_z(X_cpm, gs, input_kind="cpm", within_cohort_center=False)

        # Compute substrate-based KSEA(Y_total) from materialized sites (zero deprecated P_pathway/K_direct)
        sp_dir = WS / "01_data/03_results/atlas_v2/spatial" / cid
        loaded_yt = False
        ksea_full: Optional[np.ndarray] = None
        ksea_valid: Optional[np.ndarray] = None
        ksea_n_subs: Optional[np.ndarray] = None
        for y_fname, y_dkey in (("Y_total_133113.h5", "Y_total_133113"), ("Y_total.h5", "Y_total")):
            yp = sp_dir / y_fname
            if yp.is_file():
                with h5py.File(yp, "r") as fy:
                    dk = y_dkey if y_dkey in fy else ("values" if "values" in fy else list(fy.keys())[0])
                    if fy[dk].shape[0] == len(coords):
                        y_mat = fy[dk][:].astype(np.float32)
                        skeys = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["site_keys"][:]]
                        sgenes = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["gene_symbols"][:]]
                        W_k, k_val, n_sub = _get_w_ksea(skeys, sgenes)
                        ksea_full = compute_ksea_matrix(y_mat, W_k, k_val)
                        ksea_valid = k_val
                        ksea_n_subs = n_sub
                        loaded_yt = True
                        break
        if not loaded_yt:
            gids = np.full(len(coords), gid, dtype=np.int64)
            pr_out = runner.predict(rna_z, gids, materialize_sites=True, batch_size=256)
            y_mat = np.asarray(pr_out["Y"], dtype=np.float32)
            skeys = [str(x) for x in runner.scored_site_keys]
            sgenes = [runner.uniprot_acc_to_gene.get(k.split(":", 1)[0], "") for k in skeys]
            W_k, k_val, n_sub = _get_w_ksea(skeys, sgenes)
            ksea_full = compute_ksea_matrix(y_mat, W_k, k_val)
            ksea_valid = k_val
            ksea_n_subs = n_sub
        assert ksea_full is not None and ksea_valid is not None and ksea_n_subs is not None
        rec_ksea = np.full((len(coords), len(cache_recs)), np.nan, dtype=np.float32)
        for ri, rc_g in enumerate(cache_recs):
            ei = hgnc_to_eidx.get(rc_g, -1)
            if ei >= 0 and bool(ksea_valid[ei]):
                rec_ksea[:, ri] = ksea_full[:, ei]

        rel_genes = sorted({ax["ligand"] for ax in PARACRINE_AXES} | {ax["receptor"] for ax in PARACRINE_AXES} | {tg for ax in PARACRINE_AXES for tg in ax["downstream_targets"]})
        rel_present = [g for g in rel_genes if g in g_to_cols]
        X_rel_log1p = np.column_stack([
            X_cp10k_log1p[:, g_to_cols[g][0]] if len(g_to_cols[g]) == 1 else X_cp10k_log1p[:, g_to_cols[g]].mean(axis=1)
            for g in rel_present
        ]).astype(np.float32)

        # Whole-Transcriptome MAGIC Imputation (strictly expression manifold on all genes, NO spatial coordinates!)
        X_rel_magic = magic_diffuse_whole_transcriptome(X_cp10k_log1p, X_rel_log1p, n_pca=50, knn=15, ka=5, t_steps=3)

        lr_rows = [[ax["ligand"], ax["receptor"], ax["axis_id"]] for ax in PARACRINE_AXES if ax["ligand"] in rel_present and ax["receptor"] in rel_present]
        df_lr = pd.DataFrame(lr_rows)

        # 1a. Raw COMMOT
        ad_lr = ad.AnnData(X=X_rel_log1p.copy())
        ad_lr.var_names = rel_present
        ad_lr.obsm["spatial"] = coords.copy()
        ov_ct.tl.spatial_communication(
            ad_lr, database_name="bench", df_ligrec=df_lr,
            dis_thr=2.0 * pitch, heteromeric=False, pathway_sum=False,
            cot_eps_p=0.1, cot_eps_mu=0.1, cot_eps_nu=0.1, cot_nitermax=500,
        )
        commot_rec_df = ad_lr.obsm["commot-bench-sum-receiver"].copy()

        # 1b. Whole-RNA MAGIC-Imputed COMMOT (rescues receiver R_j capacity using full transcriptome!)
        ad_lr_magic = ad.AnnData(X=np.maximum(X_rel_magic, 0.0))
        ad_lr_magic.var_names = rel_present
        ad_lr_magic.obsm["spatial"] = coords.copy()
        ov_ct.tl.spatial_communication(
            ad_lr_magic, database_name="benchm", df_ligrec=df_lr,
            dis_thr=2.0 * pitch, heteromeric=False, pathway_sum=False,
            cot_eps_p=0.1, cot_eps_mu=0.1, cot_eps_nu=0.1, cot_nitermax=500,
        )
        commot_magic_rec_df = ad_lr_magic.obsm["commot-benchm-sum-receiver"].copy()

        # 2. LIANA+ Spatial Bivariate Cosine
        li.ut.spatial_neighbors(ad_lr, bandwidth=1.45 * pitch, cutoff=0.05, kernel="gaussian", set_diag=False, max_neighbours=36)
        inter_tuples = [(ax["ligand"], ax["receptor"]) for ax in PARACRINE_AXES if ax["ligand"] in rel_present and ax["receptor"] in rel_present]
        liana_cos_ad = li.mt.bivariate(
            ad_lr, interactions=inter_tuples, local_name="cosine",
            n_perms=None, mask_negatives=False, add_categories=False, nz_prop=0.0, use_raw=False,
        )
        liana_cos_df = pd.DataFrame(
            liana_cos_ad.X.toarray() if sparse.issparse(liana_cos_ad.X) else np.asarray(liana_cos_ad.X),
            columns=list(liana_cos_ad.var_names),
        )

        # 3. Raw & Whole-RNA MAGIC-Imputed CellChat Spatial + NicheNet Target Activity
        d_full = spatial.distance.cdist(coords, coords)
        w_cc = np.exp(-0.5 * (d_full / max(pitch, 1e-6)) ** 2) * ((d_full > 0) & (d_full <= 2.0 * pitch))
        w_cc /= np.maximum(w_cc.sum(axis=1, keepdims=True), 1.0)
        rel_idx = {g: i for i, g in enumerate(rel_present)}
        cellchat_scores: Dict[str, np.ndarray] = {}
        cellchat_magic_scores: Dict[str, np.ndarray] = {}
        magic_rec_expr: Dict[str, np.ndarray] = {}
        magic_lr_prod: Dict[str, np.ndarray] = {}
        nichenet_scores: Dict[str, np.ndarray] = {}
        for rc_g in cache_recs:
            if rc_g in rel_idx:
                magic_rec_expr[rc_g] = X_rel_magic[:, rel_idx[rc_g]].astype(np.float64)
        for ax in PARACRINE_AXES:
            aid, lg, rc = ax["axis_id"], ax["ligand"], ax["receptor"]
            if lg in rel_idx and rc in rel_idx:
                l_expr = X_rel_log1p[:, rel_idx[lg]]
                r_expr = X_rel_log1p[:, rel_idx[rc]]
                ln = np.clip(l_expr / max(float(np.percentile(l_expr, 99.0)), 1e-6), 0.0, 1.0)
                rn = np.clip(r_expr / max(float(np.percentile(r_expr, 99.0)), 1e-6), 0.0, 1.0)
                lr_p = (w_cc @ ln) * rn
                cellchat_scores[aid] = (lr_p / (0.5 + lr_p)).astype(np.float32)

                lm_expr = np.maximum(X_rel_magic[:, rel_idx[lg]], 0.0)
                rm_expr = np.maximum(X_rel_magic[:, rel_idx[rc]], 0.0)
                magic_lr_prod[aid] = (lm_expr * rm_expr).astype(np.float64)
                ln_m = np.clip(lm_expr / max(float(np.percentile(lm_expr, 99.0)), 1e-6), 0.0, 1.0)
                rn_m = np.clip(rm_expr / max(float(np.percentile(rm_expr, 99.0)), 1e-6), 0.0, 1.0)
                lr_pm = (w_cc @ ln_m) * rn_m
                cellchat_magic_scores[aid] = (lr_pm / (0.5 + lr_pm)).astype(np.float32)

            t_arrs = []
            for tg in ax["downstream_targets"]:
                if tg not in (lg, rc) and tg in rel_idx:
                    tv = X_rel_log1p[:, rel_idx[tg]]
                    if np.std(tv) > 1e-6:
                        t_arrs.append((tv - np.mean(tv)) / np.std(tv))
            nichenet_scores[aid] = np.mean(t_arrs, axis=0).astype(np.float32) if len(t_arrs) >= 2 else np.zeros(len(coords), dtype=np.float32)

        rec_parent_prot: Dict[str, np.ndarray] = {}

        slides[cid] = {
            "cohort_id": cid,
            "patient_id": patient_id,
            "cancer_category": str(sr["cancer_category"]),
            "cancer_or_tissue": str(sr["cancer_or_tissue"]),
            "coords": coords,
            "pitch": pitch,
            "d_full": d_full,
            "X_cpm": X_cpm,
            "g_to_cols": g_to_cols,
            "comp_scores": comp_scores,
            "lig_log2cpm": z[f"{cid}__lig_log2cpm"],
            "rec_log2cpm": z[f"{cid}__rec_log2cpm"],
            "rec_umi": z[f"{cid}__rec_umi"],
            "rec_ksea": rec_ksea,
            "ksea_full": ksea_full,
            "ksea_valid": ksea_valid,
            "ksea_n_subs": ksea_n_subs,
            "rec_f0_cache": z[f"{cid}__rec_f0"],
            "rna_z": rna_z,
            "rec_parent_prot": rec_parent_prot,
            "commot_rec_df": commot_rec_df,
            "commot_magic_rec_df": commot_magic_rec_df,
            "liana_cos_df": liana_cos_df,
            "cellchat_scores": cellchat_scores,
            "cellchat_magic_scores": cellchat_magic_scores,
            "magic_rec_expr": magic_rec_expr,
            "magic_lr_prod": magic_lr_prod,
            "nichenet_scores": nichenet_scores,
            "hgnc_to_eidx": hgnc_to_eidx,
            "cache_ligs": cache_ligs,
            "cache_recs": cache_recs,
        }
        print(f"[Loaded + Whole-RNA MAGIC & CCC {len(slides)}/16] {cid} ({sr['cancer_category']}, n={len(coords)} spots) in {time.time()-t0:.1f}s", flush=True)

    shared_genes = sorted(shared_genes_set or set())
    slide_order = list(slides.keys())

    # Batch _predict_rna_proteins ONCE across all 24,820 spots (loads PROTEIN_TEACHER.npz once instead of 16x!)
    t_pt = time.time()
    rna_z_cat = np.vstack([slides[c]["rna_z"] for c in slide_order])
    pred_prot_cat, _, _ = runner.C._predict_rna_proteins(WS, rna_z_cat, runner.proj.rna_keys)
    off_pt = 0
    for cid in slide_order:
        sd = slides[cid]
        n_sp = len(sd["coords"])
        pp_sl = pred_prot_cat[off_pt : off_pt + n_sp]
        off_pt += n_sp
        for ri, rc in enumerate(cache_recs):
            up = hgnc_to_uniprot.get(rc, "")
            if up in uniprot_to_pidx:
                pv = pp_sl[:, uniprot_to_pidx[up]].astype(np.float64)
                if np.std(pv) > 1e-8:
                    sd["rec_parent_prot"][rc] = pv
                    continue
            sd["rec_parent_prot"][rc] = z[f"{cid}__rec_f0"][:, ri].astype(np.float64)
        del sd["rna_z"]
    print(f"[Whole-RNA -> Parent Protein] Computed across {len(rna_z_cat)} spots in {time.time()-t_pt:.1f}s", flush=True)
    all_sh_blocks = []
    for cid in slide_order:
        sd = slides[cid]
        gtc = sd["g_to_cols"]
        xc = sd["X_cpm"]
        mat_sh = np.empty((len(sd["coords"]), len(shared_genes)), dtype=np.float32)
        for k, gn in enumerate(shared_genes):
            jj = gtc[gn]
            mat_sh[:, k] = xc[:, jj[0]] if len(jj) == 1 else xc[:, jj].mean(axis=1)
        sh_log2 = np.log2(np.maximum(mat_sh, 0.0) + 1.0).astype(np.float32)
        sd["X_shared_log2cpm"] = sh_log2
        all_sh_blocks.append(sh_log2)
        del sd["X_cpm"]

    # Compute Whole-Transcriptome PROGENy (MLM+ULM) & ssGSEA (Hallmark+KEGG+Reactome) across all 24,820 spots in ONE batch!
    t_pw = time.time()
    X_all_sh = np.vstack(all_sh_blocks)
    g_sh_idx = {g: i for i, g in enumerate(shared_genes)}
    tmlm_all, tulm_all, prog_srcs = compute_progeny_numpy(X_all_sh, g_sh_idx, PATHWAY_REF / "progeny_human_full.tsv")
    prog_src_idx = {s: j for j, s in enumerate(prog_srcs)}
    prog_comb_all = 0.5 * (tmlm_all + tulm_all)

    # Restrict ssGSEA indicator matrices to sets needed by the 12 spatial receptors for fast exact computation
    ss_maps_full = build_ssgsea_kinase_mappings(PATHWAY_REF, raw_hgnc_422, g_sh_idx)
    rec_eidxs = sorted({hgnc_to_eidx[r] for r in cache_recs if r in hgnc_to_eidx})
    ss_maps_rec: Dict[str, Dict[str, Any]] = {}
    for lib_nm, inf in ss_maps_full.items():
        k2s_sub = {ki: s for ki, s in inf["kin_to_set"].items() if ki in set(rec_eidxs)}
        used_s = sorted(set(k2s_sub.values()))
        old_pos = [inf["set_pos"][s] for s in used_s]
        ss_maps_rec[lib_nm] = {
            "set_list": used_s,
            "set_pos": {s: j for j, s in enumerate(used_s)},
            "kin_to_set": k2s_sub,
            "ind_mat": inf["ind_mat"][:, old_pos],
            "m_vec": inf["m_vec"][old_pos],
        }
    ss_res_all = compute_ssgsea_422_matrices(X_all_sh, ss_maps_rec, n_enzymes=len(raw_hgnc_422), chunk_size=2048)
    with np.errstate(all="ignore"):
        ss_mean_all = np.nanmean(np.stack([ss_res_all["Hallmark"], ss_res_all["KEGG"], ss_res_all["Reactome"]], axis=0), axis=0)

    off = 0
    for cid in slide_order:
        sd = slides[cid]
        n_sp = len(sd["coords"])
        pr_sl = prog_comb_all[off : off + n_sp]
        ss_sl = ss_mean_all[off : off + n_sp]
        off += n_sp
        prog_by_rec: Dict[str, np.ndarray] = {}
        ss_by_rec: Dict[str, np.ndarray] = {}
        for rc in cache_recs:
            pws = [prog_src_idx[p] for p in RECEPTOR_TO_PROGENY_PATHWAYS.get(rc, ["EGFR"]) if p in prog_src_idx]
            prog_by_rec[rc] = np.mean(pr_sl[:, pws], axis=1).astype(np.float64) if pws else np.zeros(n_sp, dtype=np.float64)
            ei = hgnc_to_eidx.get(rc, -1)
            ss_by_rec[rc] = ss_sl[:, ei].astype(np.float64) if (ei >= 0 and np.isfinite(ss_sl[:, ei]).any()) else np.zeros(n_sp, dtype=np.float64)
        sd["progeny_by_rec"] = prog_by_rec
        sd["ssgsea_by_rec"] = ss_by_rec
    print(f"[Whole-RNA PROGENy & ssGSEA] Computed across {len(X_all_sh)} spots in {time.time()-t_pw:.1f}s", flush=True)

    return slides, sen, shared_genes, raw_hgnc_422


def run_benchmark_and_save(
    slides: Dict[str, Dict[str, Any]], sen: pd.DataFrame, shared_genes: List[str], raw_hgnc_422: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20261130)
    shared_gene_to_idx = {g: i for i, g in enumerate(shared_genes)}

    axis_slide_labels: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for ax in PARACRINE_AXES:
        aid, lig, rec = ax["axis_id"], ax["ligand"], ax["receptor"]
        sc_nm, rc_nm = ax["sender_compartment"], ax["receiver_compartment"]
        for cid, sd in slides.items():
            li_i = sd["cache_ligs"].index(lig)
            ri_i = sd["cache_recs"].index(rec)
            l_v = sd["lig_log2cpm"][:, li_i].astype(np.float64)
            r_umi = sd["rec_umi"][:, ri_i].astype(np.float64)
            if np.isnan(l_v).all() or float((l_v > 0).mean()) < 0.08:
                continue
            d_full = sd["d_full"]
            pitch = sd["pitch"]
            w_loc = (d_full <= 1.45 * pitch).astype(np.float64)
            w_loc /= np.maximum(w_loc.sum(axis=1, keepdims=True), 1.0)
            snd_w = stats.norm.cdf(sd["comp_scores"][sc_nm])
            lig_reg = w_loc @ (l_v * snd_w)
            hi_reg = (lig_reg >= np.percentile(lig_reg, 85.0)) & (lig_reg > 0)
            if int(hi_reg.sum()) < 10:
                continue
            d_noself = d_full.copy()
            np.fill_diagonal(d_noself, np.inf)
            y_all = (d_noself[:, hi_reg].min(axis=1) <= 1.45 * pitch).astype(int)
            rec_comp_v = sd["comp_scores"][rc_nm]
            rec_mask = (rec_comp_v >= np.percentile(rec_comp_v, 50.0)) & (~hi_reg)
            y_rec = y_all[rec_mask]
            if int(y_rec.sum()) < 12 or int((1 - y_rec).sum()) < 12:
                continue
            axis_slide_labels[aid][cid] = {
                "hi_reg": hi_reg,
                "rec_mask": rec_mask,
                "y_all": y_all,
                "y_rec": y_rec,
                "zero_mask": rec_mask & (r_umi == 0),
                "snd_w": snd_w,
                "w_loc": w_loc,
                "d_noself": d_noself,
            }

    loso_preds: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for ax in PARACRINE_AXES:
        aid, lig = ax["axis_id"], ax["ligand"]
        cids_ax = sorted(axis_slide_labels[aid].keys())
        if len(cids_ax) < 3:
            continue
        keep_g_mask = np.ones(len(shared_genes), dtype=bool)
        if lig in shared_gene_to_idx:
            keep_g_mask[shared_gene_to_idx[lig]] = False

        X_by_cid: Dict[str, np.ndarray] = {}
        y_by_cid: Dict[str, np.ndarray] = {}
        for cid in cids_ax:
            rm = axis_slide_labels[aid][cid]["rec_mask"]
            Xr = slides[cid]["X_shared_log2cpm"][rm][:, keep_g_mask].astype(np.float32)
            mu = Xr.mean(axis=0, keepdims=True)
            sd_v = np.maximum(Xr.std(axis=0, keepdims=True), 1e-5)
            X_by_cid[cid] = ((Xr - mu) / sd_v).astype(np.float32)
            y_by_cid[cid] = axis_slide_labels[aid][cid]["y_rec"]

        for held_cid in cids_ax:
            X_tr = np.vstack([X_by_cid[c] for c in cids_ax if c != held_cid])
            y_tr = np.concatenate([y_by_cid[c] for c in cids_ax if c != held_cid])
            X_te = X_by_cid[held_cid]
            svd = TruncatedSVD(n_components=min(96, X_tr.shape[0] - 2), random_state=42)
            Z_tr = svd.fit_transform(X_tr)
            Z_te = svd.transform(X_te)
            clf = LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=42)
            clf.fit(Z_tr, y_tr)
            p_log = clf.predict_proba(Z_te)[:, 1]
            rdg = Ridge(alpha=500.0, random_state=42)
            rdg.fit(Z_tr, y_tr.astype(np.float64))
            p_rdg = rdg.predict(Z_te)
            loso_preds[(aid, held_cid)] = (p_log, p_rdg)
        print(f"[LOSO Whole-RNA CV] Completed {aid} across {len(cids_ax)} slides", flush=True)

    # Precompute 2D spatial blocks and within-spot kinome-centered KSEA(Y_total) per slide
    pat_map: Dict[str, str] = {}
    if isinstance(sen, pd.DataFrame) and "cohort_id" in sen.columns:
        pcol = "patient_id" if "patient_id" in sen.columns else ("donor_id" if "donor_id" in sen.columns else "cohort_id")
        pat_map = {str(r["cohort_id"]): str(r[pcol]) for _, r in sen.iterrows()}
    slide_blocks: Dict[str, List[np.ndarray]] = {
        cid: make_spatial_blocks(sd["coords"], target_block_spots=25) for cid, sd in slides.items()
    }
    for cid, sd in slides.items():
        if "_resolve_slide_ksea" in globals():
            kfull, rksea, kvalid = globals()["_resolve_slide_ksea"](sd)
            sd["ksea_full"] = kfull
            sd["rec_ksea"] = rksea
            sd["ksea_valid"] = kvalid
        kf = sd["ksea_full"].astype(np.float64)
        sd["ksea_rel_full"] = (kf - np.nanmean(kf, axis=1, keepdims=True)).astype(np.float32)

    slide_rows: List[Dict[str, Any]] = []
    for ax in PARACRINE_AXES:
        aid, lig, rec = ax["axis_id"], ax["ligand"], ax["receptor"]
        excl_kins = RECEPTOR_FAMILY_EXCL.get(rec, {rec}) | {rec}

        for cid, info in axis_slide_labels[aid].items():
            sd = slides[cid]
            li_i = sd["cache_ligs"].index(lig)
            ri_i = sd["cache_recs"].index(rec)
            rec_mask = info["rec_mask"]
            zero_mask = info["zero_mask"]
            y_rec = info["y_rec"]
            y_all = info["y_all"]

            l_v = sd["lig_log2cpm"][:, li_i].astype(np.float64)
            r_v = sd["rec_log2cpm"][:, ri_i].astype(np.float64)
            ksea_v = sd["rec_ksea"][:, ri_i].astype(np.float64)
            ksea_covered = bool(np.isfinite(ksea_v[rec_mask]).sum() >= 10)
            p_prot = sd["rec_parent_prot"][rec]
            lr_prod = l_v * r_v

            r_magic = sd["magic_rec_expr"].get(rec, np.zeros(len(l_v), dtype=np.float64))
            lr_magic = sd["magic_lr_prod"].get(aid, np.zeros(len(l_v), dtype=np.float64))

            commot_col = f"r-{lig}-{rec}"
            commot_v = sd["commot_rec_df"][commot_col].to_numpy(dtype=np.float64) if commot_col in sd["commot_rec_df"].columns else np.zeros(len(l_v))
            commot_magic_v = sd["commot_magic_rec_df"][commot_col].to_numpy(dtype=np.float64) if commot_col in sd["commot_magic_rec_df"].columns else np.zeros(len(l_v))

            liana_col = f"{lig}^{rec}"
            liana_v = sd["liana_cos_df"][liana_col].to_numpy(dtype=np.float64) if liana_col in sd["liana_cos_df"].columns else np.zeros(len(l_v))
            cellchat_v = sd["cellchat_scores"].get(aid, np.zeros(len(l_v), dtype=np.float64))
            cellchat_magic_v = sd["cellchat_magic_scores"].get(aid, np.zeros(len(l_v), dtype=np.float64))
            nichenet_v = sd["nichenet_scores"].get(aid, np.zeros(len(l_v), dtype=np.float64))
            progeny_v = sd["progeny_by_rec"].get(rec, np.zeros(len(l_v), dtype=np.float64))
            ssgsea_v = sd["ssgsea_by_rec"].get(rec, np.zeros(len(l_v), dtype=np.float64))

            p_log_rec, p_rdg_rec = loso_preds.get((aid, cid), (np.full(rec_mask.sum(), np.nan), np.full(rec_mask.sum(), np.nan)))

            au_ksea = safe_auroc(y_rec, ksea_v[rec_mask]) if ksea_covered else np.nan
            y0 = y_all[zero_mask]
            has_z0 = (int(y0.sum()) >= 10 and int((1 - y0).sum()) >= 10)
            z0_in_rec = zero_mask[rec_mask]
            au0_ksea = safe_auroc(y0, ksea_v[zero_mask]) if (has_z0 and ksea_covered) else np.nan

            # Negative Control 1: 1,000 within-slide 2D spatial block permutations (preserves autocorrelation)
            w_loc = info["w_loc"]
            snd_w = info["snd_w"]
            d_noself = info["d_noself"]
            pitch = sd["pitch"]
            blocks = slide_blocks[cid]
            lw_vec = l_v * snd_w
            perm_mat = np.column_stack([spatial_block_permute_vector(lw_vec, blocks, rng) for _ in range(N_SHUF_LIGAND)])
            l_sh_mat = w_loc @ perm_mat
            q85 = np.percentile(l_sh_mat, 85.0, axis=0, keepdims=True)
            hi_sh_mat = (l_sh_mat >= q85) & (l_sh_mat > 0)
            d_within_rec = (d_noself[rec_mask] <= 1.45 * pitch)
            y_sh_mat = (d_within_rec @ hi_sh_mat.astype(np.int32)) > 0

            if ksea_covered and np.isfinite(au_ksea):
                rks_ksea_rec = stats.rankdata(ksea_v[rec_mask], method="average")
                n_rec_tot = len(rks_ksea_rec)
                shuf_aus = []
                for b_i in range(N_SHUF_LIGAND):
                    if int(hi_sh_mat[:, b_i].sum()) >= 10:
                        yb_s = y_sh_mat[:, b_i]
                        n1_s = int(yb_s.sum())
                        if 8 <= n1_s <= n_rec_tot - 8:
                            shuf_aus.append((float(rks_ksea_rec[yb_s].sum()) - n1_s * (n1_s + 1.0) / 2.0) / float(n1_s * (n_rec_tot - n1_s)))
                if shuf_aus:
                    shuf_arr = np.asarray(shuf_aus, dtype=np.float64)
                    au_shuf = float(np.mean(shuf_arr))
                    p_block_perm = float((1 + np.sum(shuf_arr >= au_ksea)) / (len(shuf_arr) + 1))
                else:
                    au_shuf, p_block_perm = 0.5000, np.nan
            else:
                au_shuf, p_block_perm = np.nan, np.nan

            if has_z0 and ksea_covered and np.isfinite(au0_ksea):
                rks_ksea_z0 = stats.rankdata(ksea_v[zero_mask], method="average")
                n_z0_tot = len(rks_ksea_z0)
                y_sh_z0 = y_sh_mat[z0_in_rec]
                shuf0_aus = []
                for b_i in range(N_SHUF_LIGAND):
                    if int(hi_sh_mat[:, b_i].sum()) >= 10:
                        yb0 = y_sh_z0[:, b_i]
                        n1_s = int(yb0.sum())
                        if 8 <= n1_s <= n_z0_tot - 8:
                            shuf0_aus.append((float(rks_ksea_z0[yb0].sum()) - n1_s * (n1_s + 1.0) / 2.0) / float(n1_s * (n_z0_tot - n1_s)))
                if shuf0_aus:
                    shuf0_arr = np.asarray(shuf0_aus, dtype=np.float64)
                    au0_shuf = float(np.mean(shuf0_arr))
                    p0_block_perm = float((1 + np.sum(shuf0_arr >= au0_ksea)) / (len(shuf0_arr) + 1))
                else:
                    au0_shuf, p0_block_perm = 0.5000, np.nan
            else:
                au0_shuf, p0_block_perm = np.nan, np.nan

            # Negative Control 2: 2,000 random 4-kinase non-target group draws on KSEA-covered kinases
            kvalid = sd["ksea_valid"]
            non_tgt_eidxs = np.array([j for j, hk in enumerate(raw_hgnc_422) if (hk not in excl_kins and bool(kvalid[j]))], dtype=np.int64)
            if len(non_tgt_eidxs) >= 4:
                pk4_mat = np.vstack([rng.choice(non_tgt_eidxs, size=4, replace=False) for _ in range(N_RAND_KIN_GROUPS)])
                kr_rel = sd["ksea_rel_full"]
                rand_grp_rec = np.nanmean(kr_rel[rec_mask][:, pk4_mat], axis=2)
                pos_rec_idx = np.flatnonzero(y_rec == 1)
                n1_r = len(pos_rec_idx); n0_r = len(y_rec) - n1_r; csub_r = n1_r * (n1_r + 1.0) / 2.0
                unrel_aus = np.empty(N_RAND_KIN_GROUPS, dtype=np.float64)
                for b_i in range(N_RAND_KIN_GROUPS):
                    rk_u = stats.rankdata(rand_grp_rec[:, b_i], method="average")
                    unrel_aus[b_i] = (float(rk_u[pos_rec_idx].sum()) - csub_r) / float(n1_r * n0_r)
                au_unrel = float(np.mean(unrel_aus))
                if has_z0:
                    rand_grp_z0 = rand_grp_rec[z0_in_rec]
                    pos_z0_idx = np.flatnonzero(y0 == 1)
                    n1_z = len(pos_z0_idx); n0_z = len(y0) - n1_z; csub_z = n1_z * (n1_z + 1.0) / 2.0
                    unrel0_aus = np.empty(N_RAND_KIN_GROUPS, dtype=np.float64)
                    for b_i in range(N_RAND_KIN_GROUPS):
                        rk_u0 = stats.rankdata(rand_grp_z0[:, b_i], method="average")
                        unrel0_aus[b_i] = (float(rk_u0[pos_z0_idx].sum()) - csub_z) / float(n1_z * n0_z)
                    au0_unrel = float(np.mean(unrel0_aus))
                else:
                    au0_unrel = np.nan
            else:
                au_unrel, au0_unrel = np.nan, np.nan

            slide_rows.append({
                "axis_id": aid,
                "ligand": lig,
                "receptor_kinase": rec,
                "cohort_id": cid,
                "patient_id": sd.get("patient_id", pat_map.get(cid, cid)),
                "cancer_category": sd["cancer_category"],
                "ksea_coverage_status": "covered" if ksea_covered else "uncovered (<5 substrates)",
                "n_slide_spots": len(l_v),
                "n_spatial_blocks": len(blocks),
                "n_receiver_spots": int(rec_mask.sum()),
                "n_pos_within_100um": int(y_rec.sum()),
                "n_neg_outside_100um": int((1 - y_rec).sum()),
                "auroc_v2_receptor_kinase_ksea": round(au_ksea, 4) if np.isfinite(au_ksea) else np.nan,
                "auroc_receptor_mrna": round(safe_auroc(y_rec, r_v[rec_mask]), 4),
                "auroc_magic_imputed_receptor_mrna": round(safe_auroc(y_rec, r_magic[rec_mask]), 4),
                "auroc_rna_predicted_parent_protein": round(safe_auroc(y_rec, p_prot[rec_mask]), 4),
                "auroc_ligand_x_receptor_mrna": round(safe_auroc(y_rec, lr_prod[rec_mask]), 4),
                "auroc_magic_imputed_ligand_x_receptor": round(safe_auroc(y_rec, lr_magic[rec_mask]), 4),
                "auroc_commot_spatial_ot": round(safe_auroc(y_rec, commot_v[rec_mask]), 4),
                "auroc_magic_commot_spatial_ot": round(safe_auroc(y_rec, commot_magic_v[rec_mask]), 4),
                "auroc_liana_spatial_cosine": round(safe_auroc(y_rec, liana_v[rec_mask]), 4),
                "auroc_cellchat_spatial": round(safe_auroc(y_rec, cellchat_v[rec_mask]), 4),
                "auroc_magic_cellchat_spatial": round(safe_auroc(y_rec, cellchat_magic_v[rec_mask]), 4),
                "auroc_nichenet_target_activity": round(safe_auroc(y_rec, nichenet_v[rec_mask]), 4),
                "auroc_progeny_pathway_activity": round(safe_auroc(y_rec, progeny_v[rec_mask]), 4),
                "auroc_ssgsea_pathway_activity": round(safe_auroc(y_rec, ssgsea_v[rec_mask]), 4),
                "auroc_whole_rna_loso_logreg": round(safe_auroc(y_rec, p_log_rec), 4),
                "auroc_whole_rna_loso_ridge": round(safe_auroc(y_rec, p_rdg_rec), 4),
                "auroc_neg_ctrl_spatial_block_perm": round(au_shuf, 4) if np.isfinite(au_shuf) else np.nan,
                "spatial_block_perm_p_one_sided": p_block_perm,
                "auroc_neg_ctrl_unrelated_kinase": round(au_unrel, 4) if np.isfinite(au_unrel) else np.nan,
                "n_zero_receptor_mrna_spots": int(zero_mask.sum()),
                "n_zero_pos_within_100um": int(y0.sum()),
                "n_zero_neg_outside_100um": int((1 - y0).sum()),
                "zero_mrna_auroc_v2_ksea": round(au0_ksea, 4) if np.isfinite(au0_ksea) else np.nan,
                "zero_mrna_auroc_receptor_mrna": round(safe_auroc(y0, r_v[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_magic_receptor_mrna": round(safe_auroc(y0, r_magic[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_rna_parent_protein": round(safe_auroc(y0, p_prot[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_ligand_x_receptor_mrna": round(safe_auroc(y0, lr_prod[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_magic_ligand_x_receptor": round(safe_auroc(y0, lr_magic[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_commot_spatial_ot": round(safe_auroc(y0, commot_v[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_magic_commot_spatial_ot": round(safe_auroc(y0, commot_magic_v[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_liana_spatial_cosine": round(safe_auroc(y0, liana_v[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_cellchat_spatial": round(safe_auroc(y0, cellchat_v[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_magic_cellchat_spatial": round(safe_auroc(y0, cellchat_magic_v[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_nichenet_target_activity": round(safe_auroc(y0, nichenet_v[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_progeny_pathway_activity": round(safe_auroc(y0, progeny_v[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_ssgsea_pathway_activity": round(safe_auroc(y0, ssgsea_v[zero_mask]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_whole_rna_loso_logreg": round(safe_auroc(y0, p_log_rec[z0_in_rec]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_whole_rna_loso_ridge": round(safe_auroc(y0, p_rdg_rec[z0_in_rec]), 4) if has_z0 else np.nan,
                "zero_mrna_auroc_neg_ctrl_spatial_block_perm": round(au0_shuf, 4) if np.isfinite(au0_shuf) else np.nan,
                "zero_mrna_spatial_block_perm_p_one_sided": p0_block_perm,
                "zero_mrna_auroc_neg_ctrl_unrelated_kinase": round(au0_unrel, 4) if np.isfinite(au0_unrel) else np.nan,
            })

    df_sl = pd.DataFrame(slide_rows)
    df_sl["spatial_block_perm_fdr_q"] = np.round(bh_fdr(df_sl["spatial_block_perm_p_one_sided"].to_numpy()), 6)
    df_sl["zero_mrna_spatial_block_perm_fdr_q"] = np.round(bh_fdr(df_sl["zero_mrna_spatial_block_perm_p_one_sided"].to_numpy()), 6)
    df_sl.to_csv(OUT_DIR / "FIG2_SPATIAL_100UM_AUROC_BY_SLIDE.tsv", sep="\t", index=False)

    au_cols = [c for c in df_sl.columns if "auroc_" in c]
    sum_rows = []
    for aid, g in df_sl.groupby("axis_id", sort=False):
        # Aggregate strictly at patient/slide level (never pooling 24,820 Visium spots as i.i.d.)
        g_pat = g.groupby("patient_id", as_index=False)[au_cols].mean(numeric_only=True)
        row_s: Dict[str, Any] = {
            "axis_id": aid,
            "ligand": g["ligand"].iloc[0],
            "receptor_kinase": g["receptor_kinase"].iloc[0],
            "ksea_coverage_status": g["ksea_coverage_status"].iloc[0],
            "inference_unit": "patient_or_slide",
            "n_slides": int(len(g)),
            "n_patients": int(len(g_pat)),
            "total_receiver_spots": int(g["n_receiver_spots"].sum()),
            "total_pos_within_100um": int(g["n_pos_within_100um"].sum()),
            "total_zero_mrna_spots": int(g["n_zero_receptor_mrna_spots"].sum()),
            "total_zero_pos_within_100um": int(g["n_zero_pos_within_100um"].sum()),
        }
        for c in au_cols:
            row_s[f"median_{c}"] = round(float(g_pat[c].median()), 4) if g_pat[c].notna().any() else np.nan
            row_s[f"mean_{c}"] = round(float(g_pat[c].mean()), 4) if g_pat[c].notna().any() else np.nan
        row_s["slide_wilcoxon_p_ksea_vs_chance"] = safe_wilcoxon_greater(g_pat["auroc_v2_receptor_kinase_ksea"].to_numpy() - 0.5)
        row_s["slide_wilcoxon_p_ksea_vs_block_perm"] = safe_wilcoxon_greater(
            g_pat["auroc_v2_receptor_kinase_ksea"].to_numpy(), g_pat["auroc_neg_ctrl_spatial_block_perm"].to_numpy()
        )
        row_s["slide_wilcoxon_p_ksea_vs_mrna"] = safe_wilcoxon_greater(
            g_pat["auroc_v2_receptor_kinase_ksea"].to_numpy(), g_pat["auroc_receptor_mrna"].to_numpy()
        )
        row_s["slide_wilcoxon_p_ksea_vs_magic_mrna"] = safe_wilcoxon_greater(
            g_pat["auroc_v2_receptor_kinase_ksea"].to_numpy(), g_pat["auroc_magic_imputed_receptor_mrna"].to_numpy()
        )
        row_s["zero_mrna_slide_wilcoxon_p_ksea_vs_chance"] = safe_wilcoxon_greater(g_pat["zero_mrna_auroc_v2_ksea"].to_numpy() - 0.5)
        row_s["zero_mrna_slide_wilcoxon_p_ksea_vs_block_perm"] = safe_wilcoxon_greater(
            g_pat["zero_mrna_auroc_v2_ksea"].to_numpy(), g_pat["zero_mrna_auroc_neg_ctrl_spatial_block_perm"].to_numpy()
        )
        row_s["zero_mrna_slide_wilcoxon_p_ksea_vs_mrna"] = safe_wilcoxon_greater(
            g_pat["zero_mrna_auroc_v2_ksea"].to_numpy(), g_pat["zero_mrna_auroc_receptor_mrna"].to_numpy()
        )
        row_s["zero_mrna_slide_wilcoxon_p_ksea_vs_magic_mrna"] = safe_wilcoxon_greater(
            g_pat["zero_mrna_auroc_v2_ksea"].to_numpy(), g_pat["zero_mrna_auroc_magic_receptor_mrna"].to_numpy()
        )
        sum_rows.append(row_s)
    df_sum = pd.DataFrame(sum_rows)
    for pcol, qcol in [
        ("slide_wilcoxon_p_ksea_vs_chance", "bh_fdr_q_ksea_vs_chance"),
        ("slide_wilcoxon_p_ksea_vs_block_perm", "bh_fdr_q_ksea_vs_block_perm"),
        ("slide_wilcoxon_p_ksea_vs_mrna", "bh_fdr_q_ksea_vs_mrna"),
        ("slide_wilcoxon_p_ksea_vs_magic_mrna", "bh_fdr_q_ksea_vs_magic_mrna"),
        ("zero_mrna_slide_wilcoxon_p_ksea_vs_chance", "zero_mrna_bh_fdr_q_ksea_vs_chance"),
        ("zero_mrna_slide_wilcoxon_p_ksea_vs_block_perm", "zero_mrna_bh_fdr_q_ksea_vs_block_perm"),
        ("zero_mrna_slide_wilcoxon_p_ksea_vs_mrna", "zero_mrna_bh_fdr_q_ksea_vs_mrna"),
        ("zero_mrna_slide_wilcoxon_p_ksea_vs_magic_mrna", "zero_mrna_bh_fdr_q_ksea_vs_magic_mrna"),
    ]:
        df_sum[qcol] = np.round(bh_fdr(df_sum[pcol].to_numpy()), 6)
    df_sum.to_csv(OUT_DIR / "FIG2_SPATIAL_100UM_AUROC_SUMMARY.tsv", sep="\t", index=False)
    return df_sl, df_sum


def render_fig2_main(slides: Dict[str, Dict[str, Any]], df_sl: pd.DataFrame, df_sum: pd.DataFrame) -> Dict[str, float]:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 220,
        "savefig.dpi": 300,
    })

    fig = plt.figure(figsize=(21.8, 13.8), facecolor="white")
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.00, 1.12], hspace=0.34, wspace=0.32, left=0.065, right=0.978, top=0.918, bottom=0.082)
    fig.suptitle(
        "Fig. 2 | Spatial Paracrine Ligand Hotspots Activate Receiver Kinases Within 100 µm — Outperforming Whole-RNA Baselines on Dropout Spots",
        fontsize=12.4, fontweight="bold", y=0.968,
    )

    showcase = [
        ("GAS6_to_AXL", "GAS6", "AXL", "4f0a6854d0b832923ecf36b3", "Renal Cell Carcinoma", "myeloid_stromal", "A | GAS6 → AXL (Renal, 73% AXL UMI=0)"),
        ("TGFB1_to_TGFBR1", "TGFB1", "TGFBR1", "04e592f0eab63a763313f9d3", "Colorectal Carcinoma", "stromal_fibroblast", "B | TGFB1 → TGFBR1 (Colorectal, 59% TGFBR1 UMI=0)"),
        ("FGF2_to_FGFR1", "FGF2", "FGFR1", "skin_visium_bcc_cheek_B", "Cutaneous BCC", "stromal_fibroblast", "C | FGF2 → FGFR1 (Cutaneous BCC, 59% FGFR1 UMI=0)"),
    ]

    spot_export_rows = []
    decay_export_rows = []

    for idx_p, (aid, lig, rec, cid, cancer_lbl, sc_nm, title_str) in enumerate(showcase):
        ax = fig.add_subplot(gs[0, idx_p])
        sd = slides[cid]
        coords = sd["coords"]
        pitch = sd["pitch"]
        li_i = sd["cache_ligs"].index(lig)
        ri_i = sd["cache_recs"].index(rec)
        l_v = sd["lig_log2cpm"][:, li_i].astype(np.float64)
        r_umi = sd["rec_umi"][:, ri_i].astype(np.float64)
        etr = sd["rec_ksea"][:, ri_i].astype(np.float64)
        etr_z = (etr - np.nanmean(etr)) / max(float(np.nanstd(etr)), 1e-6)

        d_full = sd["d_full"]
        w_loc = (d_full <= 1.45 * pitch).astype(np.float64)
        w_loc /= np.maximum(w_loc.sum(axis=1, keepdims=True), 1.0)
        snd_w = stats.norm.cdf(sd["comp_scores"][sc_nm])
        lig_reg = w_loc @ (l_v * snd_w)
        hi_reg = (lig_reg >= np.percentile(lig_reg, 85.0)) & (lig_reg > 0)

        sc_plot = ax.scatter(
            coords[:, 0], -coords[:, 1], c=np.clip(np.nan_to_num(etr_z, nan=0.0), -2.2, 2.5),
            cmap="YlGnBu", s=13.5, alpha=0.90, edgecolors="none", zorder=2,
        )
        ax.scatter(
            coords[hi_reg, 0], -coords[hi_reg, 1],
            facecolors="none", edgecolors="#D35400", linewidths=1.05, s=26.0, alpha=0.92,
            label=f"{lig}-High Zone (Top 15%)", zorder=3,
        )
        cb = fig.colorbar(sc_plot, ax=ax, fraction=0.040, pad=0.02)
        cb.set_label(f"v2 {rec} KSEA(Y_total) (z)", fontsize=7.2)

        sub_row = df_sl[(df_sl["axis_id"] == aid) & (df_sl["cohort_id"] == cid)].iloc[0]
        au_all = float(sub_row["auroc_v2_receptor_kinase_ksea"])
        au_z0 = float(sub_row["zero_mrna_auroc_v2_ksea"])
        au_mg = float(sub_row["zero_mrna_auroc_magic_receptor_mrna"])
        au_rm = float(sub_row["auroc_receptor_mrna"])
        n_pos = int(sub_row["n_pos_within_100um"])
        n_zpos = int(sub_row["n_zero_pos_within_100um"])
        ax.text(
            0.025, 0.975,
            f"≤100 µm AUROC (n_pos={n_pos}):\n"
            f"  v2 {rec}: {au_all:.3f} vs Raw {rec} mRNA: {au_rm:.3f}\n"
            f"  {rec} UMI=0 (n_pos={n_zpos}): v2={au_z0:.3f} vs MAGIC RNA={au_mg:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#BDC3C7", alpha=0.93),
        )
        ax.set_title(title_str)
        ax.set_xlabel("Visium Spatial X")
        ax.set_ylabel("Visium Spatial Y")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="lower right", frameon=True, fontsize=6.6)

        for sp_i in range(len(coords)):
            spot_export_rows.append({
                "axis_id": aid, "cohort_id": cid, "x": round(float(coords[sp_i, 0]), 2), "y": round(float(coords[sp_i, 1]), 2),
                "is_ligand_high_zone": int(hi_reg[sp_i]), "receptor_umi": float(r_umi[sp_i]), "v2_receptor_ksea_z": round(float(etr_z[sp_i]), 4) if np.isfinite(etr_z[sp_i]) else np.nan,
            })

    # Panel D: Spatial Distance-Decay Curve across concentric Visium rings
    ax_d = fig.add_subplot(gs[1, 0])
    ring_labels = ["≤100 µm\n(Ring 1)", "100–200 µm\n(Ring 2)", "200–300 µm\n(Ring 3)", "300–500 µm\n(Ring 4)", "≥500 µm\n(Distant)"]
    ring_bounds = [(0.01, 1.45), (1.45, 2.45), (2.45, 3.45), (3.45, 5.00), (5.00, 12.0)]
    colors_ax = {"GAS6_to_AXL": "#1B4F72", "TGFB1_to_TGFBR1": "#117A65", "FGF2_to_FGFR1": "#2874A6"}

    f0_decay_all = [[] for _ in ring_bounds]
    magic_decay_all = [[] for _ in ring_bounds]
    shuf_decay_all = [[] for _ in ring_bounds]
    rng_d = np.random.default_rng(99)

    for aid, lig, rec, cid, _, sc_nm, _ in showcase:
        sd = slides[cid]
        pitch = sd["pitch"]
        li_i = sd["cache_ligs"].index(lig)
        ri_i = sd["cache_recs"].index(rec)
        l_v = sd["lig_log2cpm"][:, li_i].astype(np.float64)
        etr = sd["rec_ksea"][:, ri_i].astype(np.float64)
        p_prot = sd["rec_parent_prot"][rec]
        r_mg = sd["magic_rec_expr"][rec]
        etr_z = (etr - np.nanmean(etr)) / max(float(np.nanstd(etr)), 1e-6)
        pp_z = (p_prot - np.mean(p_prot)) / max(float(np.std(p_prot)), 1e-6)
        mg_z = (r_mg - np.mean(r_mg)) / max(float(np.std(r_mg)), 1e-6)

        d_full = sd["d_full"]
        w_loc = (d_full <= 1.45 * pitch).astype(np.float64)
        w_loc /= np.maximum(w_loc.sum(axis=1, keepdims=True), 1.0)
        snd_w = stats.norm.cdf(sd["comp_scores"][sc_nm])
        lig_reg = w_loc @ (l_v * snd_w)
        hi_reg = (lig_reg >= np.percentile(lig_reg, 85.0)) & (lig_reg > 0)

        d_noself = d_full.copy()
        np.fill_diagonal(d_noself, np.inf)
        d_to_hi = d_noself[:, hi_reg].min(axis=1) / pitch
        not_hi = ~hi_reg

        means_v2 = []
        hi_sh = spatial_block_permute_vector(hi_reg.astype(np.int32), make_spatial_blocks(sd["coords"], target_block_spots=25), rng_d).astype(bool)
        d_to_sh = d_noself[:, hi_sh].min(axis=1) / pitch
        for r_i, (lo_b, hi_b) in enumerate(ring_bounds):
            m_b = not_hi & (d_to_hi > lo_b) & (d_to_hi <= hi_b)
            mv = float(np.nanmean(etr_z[m_b])) if (m_b.sum() >= 10 and np.isfinite(etr_z[m_b]).any()) else 0.0
            means_v2.append(mv)
            if m_b.sum() >= 10:
                f0_decay_all[r_i].append(float(np.mean(pp_z[m_b])))
                magic_decay_all[r_i].append(float(np.mean(mg_z[m_b])))
            m_sh = (~hi_sh) & (d_to_sh > lo_b) & (d_to_sh <= hi_b)
            if m_sh.sum() >= 10:
                shuf_decay_all[r_i].append(float(np.nanmean(etr_z[m_sh])))
            decay_export_rows.append({
                "axis_id": aid, "cohort_id": cid, "ring_index": r_i + 1, "ring_label": ring_labels[r_i].replace("\n", " "),
                "n_spots": int(m_b.sum()), "mean_v2_receptor_activity_z": round(mv, 4),
            })
        ax_d.plot(range(len(ring_bounds)), means_v2, marker="o", lw=2.2, color=colors_ax[aid], label=f"v2 {lig}→{rec}")

    ax_d.plot(range(len(ring_bounds)), [np.mean(x) if x else 0.0 for x in magic_decay_all], marker="D", ls="-.", lw=1.5, color="#8E44AD", label="Whole-RNA MAGIC Rec mRNA")
    ax_d.plot(range(len(ring_bounds)), [np.mean(x) if x else 0.0 for x in f0_decay_all], marker="s", ls="--", lw=1.5, color="#7F8C8D", label="Whole-RNA → Parent Protein")
    ax_d.plot(range(len(ring_bounds)), [np.mean(x) if x else 0.0 for x in shuf_decay_all], marker="^", ls=":", lw=1.5, color="#C0392B", label="Shuffled Ligand Positions")
    ax_d.axhline(0.0, color="#888888", lw=0.8, ls=":")
    ax_d.set_xticks(range(len(ring_bounds)))
    ax_d.set_xticklabels(ring_labels, fontsize=7.1)
    ax_d.set_ylabel("Mean Receiver Score (z-score)")
    ax_d.set_title("D | Spatial Paracrine Distance-Decay Curve")
    ax_d.legend(loc="upper right", frameon=True, fontsize=6.3)

    # Panel E (All Receiver Spots) & Panel F (Receptor mRNA = 0 Spots: Fair Head-to-Head Whole-Transcriptome Zero-Shot Comparison!)
    core_pos_axes = ["GAS6_to_AXL", "FGF2_to_FGFR1", "AREG_to_ERBB2", "TGFB1_to_TGFBR1"]
    sub_pos = df_sum[df_sum["axis_id"].isin(core_pos_axes)].set_index("axis_id").reindex(core_pos_axes)

    loso_e = float(sub_pos["median_auroc_whole_rna_loso_logreg"].mean())
    loso_f = float(sub_pos["median_zero_mrna_auroc_whole_rna_loso_logreg"].mean())

    ax_e = fig.add_subplot(gs[1, 1])
    methods_e = [
        ("median_auroc_v2_receptor_kinase_ksea", "v2 Receptor KSEA(Y_total) (0-shot)", "#1B4F72"),
        ("median_auroc_magic_commot_spatial_ot", "Whole-RNA MAGIC + COMMOT (coords)", "#0E6655"),
        ("median_auroc_magic_cellchat_spatial", "Whole-RNA MAGIC + CellChat (coords)", "#148F77"),
        ("median_auroc_nichenet_target_activity", "Whole-RNA NicheNet Targets", "#D68910"),
        ("median_auroc_cellchat_spatial", "Raw CellChat Spatial (coords)", "#48C9B0"),
        ("median_auroc_commot_spatial_ot", "Raw COMMOT Spatial OT (coords)", "#45B39D"),
        ("median_auroc_progeny_pathway_activity", "Whole-RNA PROGENy Footprint", "#7D3C98"),
        ("median_auroc_ssgsea_pathway_activity", "Whole-RNA ssGSEA Pathway", "#9B59B6"),
        ("median_auroc_magic_imputed_receptor_mrna", "Whole-RNA MAGIC Receptor mRNA", "#AF7AC5"),
        ("median_auroc_ligand_x_receptor_mrna", "Raw Ligand × Receptor mRNA", "#E67E22"),
        ("median_auroc_receptor_mrna", "Raw Receptor Own mRNA", "#C0392B"),
        ("median_auroc_rna_predicted_parent_protein", "Whole-RNA → Parent Protein", "#7F8C8D"),
        ("median_auroc_neg_ctrl_spatial_block_perm", "Neg Ctrl: 1,000 Spatial Block Perms", "#95A5A6"),
        ("median_auroc_neg_ctrl_unrelated_kinase", "Neg Ctrl: 2,000 Rand Kin Groups", "#BDC3C7"),
    ]
    ye = np.arange(len(methods_e))[::-1]
    vals_e = [float(sub_pos[col].mean()) for col, _, _ in methods_e]
    bars_e = ax_e.barh(ye, vals_e, height=0.70, color=[c for _, _, c in methods_e], alpha=0.92)
    for b, vv in zip(bars_e, vals_e):
        ax_e.text(vv + 0.005, b.get_y() + b.get_height() / 2.0, f"{vv:.3f}", va="center", fontsize=6.4, fontweight="bold" if vv >= 0.69 else "normal")
    ax_e.axvline(0.50, color="#555555", lw=0.95, ls="--")
    ax_e.axvline(loso_e, color="#2E86C1", lw=1.35, ls="-.")
    ax_e.text(loso_e - 0.006, len(methods_e) - 0.45, f"Supervised LOSO CV\nCeiling ({loso_e:.3f})", ha="right", va="top", fontsize=6.0, color="#1F618D", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#AED6F1", alpha=0.90))
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([l for _, l, _ in methods_e], fontsize=6.4)
    ax_e.set_xlim(0.40, max(loso_e + 0.055, max(vals_e) + 0.065))
    ax_e.set_xlabel("Mean Slide-Median ≤100 µm AUROC (All Receiver Spots)")
    ax_e.set_title("E | All Receiver Spots: Zero-Shot Whole-RNA vs Spatial CCC")

    ax_f = fig.add_subplot(gs[1, 2])
    methods_f = [
        ("median_zero_mrna_auroc_v2_ksea", "v2 Receptor KSEA(Y_total) (0-shot)", "#1B4F72"),
        ("median_zero_mrna_auroc_nichenet_target_activity", "Whole-RNA NicheNet Targets", "#D68910"),
        ("median_zero_mrna_auroc_magic_commot_spatial_ot", "Whole-RNA MAGIC + COMMOT (coords)", "#0E6655"),
        ("median_zero_mrna_auroc_magic_cellchat_spatial", "Whole-RNA MAGIC + CellChat (coords)", "#148F77"),
        ("median_zero_mrna_auroc_progeny_pathway_activity", "Whole-RNA PROGENy Footprint", "#7D3C98"),
        ("median_zero_mrna_auroc_ssgsea_pathway_activity", "Whole-RNA ssGSEA Pathway", "#9B59B6"),
        ("median_zero_mrna_auroc_magic_receptor_mrna", "Whole-RNA MAGIC Receptor mRNA", "#AF7AC5"),
        ("median_zero_mrna_auroc_magic_ligand_x_receptor", "Whole-RNA MAGIC L×R Product", "#D2B4DE"),
        ("median_zero_mrna_auroc_rna_parent_protein", "Whole-RNA → Parent Protein", "#7F8C8D"),
        ("median_zero_mrna_auroc_neg_ctrl_unrelated_kinase", "Neg Ctrl: 2,000 Rand Kin Groups", "#BDC3C7"),
        ("median_zero_mrna_auroc_commot_spatial_ot", "Raw COMMOT Spatial OT (=0.500)", "#45B39D"),
        ("median_zero_mrna_auroc_cellchat_spatial", "Raw CellChat Spatial (=0.500)", "#48C9B0"),
        ("median_zero_mrna_auroc_receptor_mrna", "Raw Receptor mRNA / L×R (=0.500)", "#C0392B"),
    ]
    yf = np.arange(len(methods_f))[::-1]
    vals_f = [float(sub_pos[col].mean()) for col, _, _ in methods_f]
    bars_f = ax_f.barh(yf, vals_f, height=0.70, color=[c for _, _, c in methods_f], alpha=0.92)
    for b, vv in zip(bars_f, vals_f):
        ax_f.text(vv + 0.005, b.get_y() + b.get_height() / 2.0, f"{vv:.3f}", va="center", fontsize=6.4, fontweight="bold" if vv >= 0.67 else "normal")
    ax_f.axvline(0.50, color="#555555", lw=0.95, ls="--")
    ax_f.axvline(loso_f, color="#2E86C1", lw=1.35, ls="-.")
    ax_f.text(loso_f - 0.006, len(methods_f) - 0.45, f"Supervised LOSO CV\nCeiling ({loso_f:.3f})", ha="right", va="top", fontsize=6.0, color="#1F618D", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#AED6F1", alpha=0.90))
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([l for _, l, _ in methods_f], fontsize=6.4)
    ax_f.set_xlim(0.40, max(loso_f + 0.055, max(vals_f) + 0.065))
    ax_f.set_xlabel("Mean Slide-Median ≤100 µm AUROC (Receptor mRNA = 0 Spots)")
    ax_f.set_title("F | Receptor mRNA = 0 Spots: Fair Whole-RNA Comparison")

    pd.DataFrame(spot_export_rows).to_csv(OUT_DIR / "FIG2_MAIN_FIGURE_SPATIAL_SPOTS.tsv", sep="\t", index=False)
    pd.DataFrame(decay_export_rows).to_csv(OUT_DIR / "FIG2_MAIN_FIGURE_DISTANCE_DECAY.tsv", sep="\t", index=False)

    for base_nm in ("FIG2_SPATIAL_LIGAND_RECEPTOR_MAIN", "FIG2_SPATIAL_LIGAND_RECEPTOR_KINASE"):
        fig.savefig(OUT_DIR / f"{base_nm}.png", dpi=300, facecolor="white")
        fig.savefig(OUT_DIR / f"{base_nm}.pdf", facecolor="white")
        arr_im = np.asarray(Image.open(OUT_DIR / f"{base_nm}.png").convert("RGBA"))
        b_min = tuple(int(x) for x in np.minimum.reduce([arr_im[:12].min((0, 1)), arr_im[-12:].min((0, 1)), arr_im[:, :12].min((0, 1)), arr_im[:, -12:].min((0, 1))]))
        print(f"[Image Audit] {base_nm}.png: shape={arr_im.shape}, 12px_border_min_rgba={b_min}", flush=True)
        assert b_min[:3] == (255, 255, 255), f"Non-white border on {base_nm}.png: {b_min}"
    plt.close(fig)

    # Save updated metrics.json with all new Whole-Transcriptome zero-shot & imputed baselines!
    metrics = {
        "bundle_sha256_prefix": "091c6ea2",
        "n_slides_decoded": len(slides),
        "n_total_spots_decoded": int(sum(len(sd["coords"]) for sd in slides.values())),
        "n_ligand_shuffles_per_slide": N_SHUF_LIGAND,
        "n_random_kinase_group_draws": N_RAND_KIN_GROUPS,
        "pos4_mean_auroc_v2_receptor_kinase": round(float(sub_pos["median_auroc_v2_receptor_kinase_ksea"].mean()), 4),
        "pos4_mean_auroc_receptor_mrna": round(float(sub_pos["median_auroc_receptor_mrna"].mean()), 4),
        "pos4_mean_auroc_magic_imputed_receptor_mrna": round(float(sub_pos["median_auroc_magic_imputed_receptor_mrna"].mean()), 4),
        "pos4_mean_auroc_rna_parent_protein": round(float(sub_pos["median_auroc_rna_predicted_parent_protein"].mean()), 4),
        "pos4_mean_auroc_ligand_x_receptor_mrna": round(float(sub_pos["median_auroc_ligand_x_receptor_mrna"].mean()), 4),
        "pos4_mean_auroc_magic_imputed_ligand_x_receptor": round(float(sub_pos["median_auroc_magic_imputed_ligand_x_receptor"].mean()), 4),
        "pos4_mean_auroc_commot_spatial_ot": round(float(sub_pos["median_auroc_commot_spatial_ot"].mean()), 4),
        "pos4_mean_auroc_magic_commot_spatial_ot": round(float(sub_pos["median_auroc_magic_commot_spatial_ot"].mean()), 4),
        "pos4_mean_auroc_cellchat_spatial": round(float(sub_pos["median_auroc_cellchat_spatial"].mean()), 4),
        "pos4_mean_auroc_magic_cellchat_spatial": round(float(sub_pos["median_auroc_magic_cellchat_spatial"].mean()), 4),
        "pos4_mean_auroc_nichenet_target": round(float(sub_pos["median_auroc_nichenet_target_activity"].mean()), 4),
        "pos4_mean_auroc_progeny_pathway": round(float(sub_pos["median_auroc_progeny_pathway_activity"].mean()), 4),
        "pos4_mean_auroc_ssgsea_pathway": round(float(sub_pos["median_auroc_ssgsea_pathway_activity"].mean()), 4),
        "pos4_mean_auroc_whole_rna_loso_logreg": round(loso_e, 4),
        "pos4_mean_auroc_whole_rna_loso_ridge": round(float(sub_pos["median_auroc_whole_rna_loso_ridge"].mean()), 4),
        "pos4_mean_auroc_neg_ctrl_spatial_block_perm_1000": round(float(sub_pos["median_auroc_neg_ctrl_spatial_block_perm"].mean()), 4),
        "pos4_mean_auroc_neg_ctrl_random_kinase_2000": round(float(sub_pos["median_auroc_neg_ctrl_unrelated_kinase"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_v2_receptor_kinase": round(float(sub_pos["median_zero_mrna_auroc_v2_ksea"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_receptor_mrna": round(float(sub_pos["median_zero_mrna_auroc_receptor_mrna"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_magic_receptor_mrna": round(float(sub_pos["median_zero_mrna_auroc_magic_receptor_mrna"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_rna_parent_protein": round(float(sub_pos["median_zero_mrna_auroc_rna_parent_protein"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_ligand_x_receptor_mrna": round(float(sub_pos["median_zero_mrna_auroc_ligand_x_receptor_mrna"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_magic_ligand_x_receptor": round(float(sub_pos["median_zero_mrna_auroc_magic_ligand_x_receptor"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_commot_spatial_ot": round(float(sub_pos["median_zero_mrna_auroc_commot_spatial_ot"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_magic_commot_spatial_ot": round(float(sub_pos["median_zero_mrna_auroc_magic_commot_spatial_ot"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_cellchat_spatial": round(float(sub_pos["median_zero_mrna_auroc_cellchat_spatial"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_magic_cellchat_spatial": round(float(sub_pos["median_zero_mrna_auroc_magic_cellchat_spatial"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_nichenet_target": round(float(sub_pos["median_zero_mrna_auroc_nichenet_target_activity"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_progeny_pathway": round(float(sub_pos["median_zero_mrna_auroc_progeny_pathway_activity"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_ssgsea_pathway": round(float(sub_pos["median_zero_mrna_auroc_ssgsea_pathway_activity"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_whole_rna_loso_logreg": round(loso_f, 4),
        "pos4_zero_mrna_mean_auroc_whole_rna_loso_ridge": round(float(sub_pos["median_zero_mrna_auroc_whole_rna_loso_ridge"].mean()), 4),
        "pos4_zero_mrna_mean_auroc_neg_ctrl_random_kinase_2000": round(float(sub_pos["median_zero_mrna_auroc_neg_ctrl_unrelated_kinase"].mean()), 4),
        "gas6_axl_median_auroc_v2": float(sub_pos.loc["GAS6_to_AXL", "median_auroc_v2_receptor_kinase_ksea"]),
        "gas6_axl_zero_mrna_median_auroc_v2": float(sub_pos.loc["GAS6_to_AXL", "median_zero_mrna_auroc_v2_ksea"]),
        "fgf2_fgfr1_median_auroc_v2": float(sub_pos.loc["FGF2_to_FGFR1", "median_auroc_v2_receptor_kinase_ksea"]),
        "fgf2_fgfr1_zero_mrna_median_auroc_v2": float(sub_pos.loc["FGF2_to_FGFR1", "median_zero_mrna_auroc_v2_ksea"]),
        "areg_erbb2_median_auroc_v2": float(sub_pos.loc["AREG_to_ERBB2", "median_auroc_v2_receptor_kinase_ksea"]),
        "areg_erbb2_zero_mrna_median_auroc_v2": float(sub_pos.loc["AREG_to_ERBB2", "median_zero_mrna_auroc_v2_ksea"]),
        "tgfb1_tgfbr1_median_auroc_v2": float(sub_pos.loc["TGFB1_to_TGFBR1", "median_auroc_v2_receptor_kinase_ksea"]),
        "tgfb1_tgfbr1_zero_mrna_median_auroc_v2": float(sub_pos.loc["TGFB1_to_TGFBR1", "median_zero_mrna_auroc_v2_ksea"]),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> int:
    t0 = time.time()
    slides, sen, shared_genes, raw_hgnc_422 = load_all_slides_data()
    df_sl, df_sum = run_benchmark_and_save(slides, sen, shared_genes, raw_hgnc_422)
    metrics = render_fig2_main(slides, df_sl, df_sum)
    print("\n=== UPDATED FIG. 2 WHOLE-TRANSCRIPTOME FAIR COMPARISON METRICS ===")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"[Fig2 Spatial Whole-RNA Fair Benchmark] Completed in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
