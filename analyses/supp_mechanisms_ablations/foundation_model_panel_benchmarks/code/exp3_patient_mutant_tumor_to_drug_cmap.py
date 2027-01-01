#!/usr/bin/env python3
"""Evaluate zero-shot reversal drug matching between primary human mutant tumors (TCGA and CPTAC) and cell-line perturbation libraries (Tahoe and GEO kinase-inhibitor contrasts). Computing spherical ZCA-whitened cosine reversal across virtual phosphorylation, transcriptomic CMap, PROGENy pathways, predicted parent protein, and measured phosphoproteomics, this script tests whether phosphosite-level signatures improve oncogenic driver-to-therapy prioritization."""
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

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")

from collections import defaultdict
import glob
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import stats

WS = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]

PKG_DIR = WS / "experiments/bulk/29_foundation_model_and_panel_benchmarks"
OUT_TBL = PKG_DIR / "tables"

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src"))
from shared_program.scripts import eval_v2_4d_gate as G4

FIG3_DIR = next((c for c in [Path(__file__).resolve().parents[4] / "analyses/fig3_driver_rewiring/somatic_driver_mutations/data", WS / "analyses/fig3_driver_rewiring/somatic_driver_mutations/data", WS / "release/repro_20261130/03_fig3_driver_mutations/data"] if (c / "fig3_metadata_and_mutations.json").is_file()), WS / "analyses/fig3_driver_rewiring/somatic_driver_mutations/data")
CMAP_DIR = next((c for c in [Path(os.environ.get("REPRO_DATA_DIR", "")), WS / "analyses/fig2_perturbation_feedback/phospho_cmap_drug_signatures/data", WS / "release/repro_20261130/05_phospho_cmap_and_drug_signatures/data"] if (c / "cmap_sciplex_replogle_tahoe.h5").is_file()), WS / "analyses/fig2_perturbation_feedback/phospho_cmap_drug_signatures/data")
TEN_CMAP_H5 = next((c for c in [Path(os.environ.get("REPRO_DATA_DIR", "")) / "cmap_drug_signatures_ten.h5", WS / "analyses/fig7_target_discordance/sjs_ten_jak_stat/data/cmap_drug_signatures_ten.h5", WS / "release/repro_20261130/12_ten_jak_rediscovery/data/cmap_drug_signatures_ten.h5"] if c.is_file()), WS / "analyses/fig7_target_discordance/sjs_ten_jak_stat/data/cmap_drug_signatures_ten.h5")
ATLAS_V2_BULK = WS / "01_data/03_results/atlas_v2/bulk"
SHARD_DIR = WS / "experiments/atlas/atlas_v2_input_shards_20261128"
BL_ROOT = WS / "experiments/paper_materials_20261116/baselines_v4split"
PROGENY_TSV = WS / "01_data/02_processed/pathway_references_20261129/progeny_human_full.tsv"
CURATED_85_TSV = WS / "experiments/bulk/drug_perturbation_readout_20261024/results/curated_contrasts.tsv"
RNA_CACHE_85_DIR = WS / "experiments/atlas/atlas_bulk_phospho_complete_20261024/intermediates/tmp/full_v2/rna"
EMAP_PATH = (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv")
KSP_PATH = WS / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
OMNIPATH_PATH = WS / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv"
UNIPROT_TSV = resolve_reference_file("uniprot_reviewed_human.tsv", WS)

EXCLUDE_FALSE = {
    "Lidocaine (hydrochloride)",
    "Ferulic acid",
    "Procainamide (hydrochloride)",
    "Carbamazepine",
    "Artesunate",
    "Balsalazide (sodium hydrate)",
    "Simotinib",
}

# Canonical Oncogenic Driver -> (Target Gene + Direct Downstream Kinase Cascade Targets, Strict Direct/Effector Targets, GEO 85 Classes)
DRIVER_PATHWAY_MAP: Dict[str, Tuple[Set[str], Set[str], Set[str], str]] = {
    "KRAS": ({"KRAS", "HRAS", "NRAS", "SOS1", "PTPN11", "BRAF", "RAF1", "ARAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"KRAS", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"MEK", "ERK", "BRAF"}, "RAS-RAF-MEK-ERK"),
    "NRAS": ({"KRAS", "HRAS", "NRAS", "SOS1", "PTPN11", "BRAF", "RAF1", "ARAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"NRAS", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"MEK", "ERK", "BRAF"}, "RAS-RAF-MEK-ERK"),
    "HRAS": ({"KRAS", "HRAS", "NRAS", "SOS1", "PTPN11", "BRAF", "RAF1", "ARAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"HRAS", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"MEK", "ERK", "BRAF"}, "RAS-RAF-MEK-ERK"),
    "NF1": ({"KRAS", "HRAS", "NRAS", "SOS1", "PTPN11", "BRAF", "RAF1", "ARAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"MEK", "ERK"}, "RAS-RAF-MEK-ERK"),
    "PTPN11": ({"PTPN11", "KRAS", "BRAF", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"PTPN11", "MAP2K1", "MAP2K2"}, {"MEK", "ERK"}, "RAS-RAF-MEK-ERK"),
    "BRAF": ({"BRAF", "RAF1", "ARAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"BRAF", "RAF1", "MAP2K1", "MAP2K2"}, {"BRAF", "MEK", "ERK"}, "RAF-MEK-ERK"),
    "EGFR": ({"EGFR", "ERBB2", "BRAF", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"}, {"EGFR", "ERBB2"}, {"EGFR", "MEK", "ERK"}, "EGFR-MAPK"),
    "ERBB2": ({"ERBB2", "EGFR", "MAP2K1", "MAP2K2", "PIK3CA", "AKT1", "MTOR"}, {"ERBB2", "EGFR"}, {"EGFR", "PI3K", "MEK"}, "ERBB2-PI3K/MAPK"),
    "PIK3CA": ({"PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "AKT1", "AKT2", "AKT3", "MTOR"}, {"PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "AKT1", "MTOR"}, {"PI3K"}, "PI3K-AKT-mTOR"),
    "PIK3R1": ({"PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "AKT1", "AKT2", "AKT3", "MTOR"}, {"PIK3CA", "AKT1", "MTOR"}, {"PI3K"}, "PI3K-AKT-mTOR"),
    "PTEN": ({"PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "AKT1", "AKT2", "AKT3", "MTOR"}, {"PIK3CB", "PIK3CA", "AKT1", "AKT2", "MTOR"}, {"PI3K"}, "PTEN-PI3K-AKT-mTOR"),
    "AKT1": ({"AKT1", "AKT2", "AKT3", "MTOR", "PIK3CA"}, {"AKT1", "AKT2", "AKT3", "MTOR"}, {"PI3K"}, "AKT-mTOR"),
    "MTOR": ({"MTOR", "AKT1", "PIK3CA"}, {"MTOR"}, {"PI3K"}, "mTOR"),
    "TSC1": ({"MTOR"}, {"MTOR"}, set(), "TSC-mTOR"),
    "TSC2": ({"MTOR"}, {"MTOR"}, set(), "TSC-mTOR"),
    "FGFR1": ({"FGFR1", "FGFR2", "FGFR3", "FGFR4"}, {"FGFR1", "FGFR2", "FGFR3", "FGFR4"}, {"MULTI_RTK"}, "FGFR"),
    "FGFR2": ({"FGFR1", "FGFR2", "FGFR3", "FGFR4"}, {"FGFR1", "FGFR2", "FGFR3", "FGFR4"}, {"MULTI_RTK"}, "FGFR"),
    "FGFR3": ({"FGFR1", "FGFR2", "FGFR3", "FGFR4"}, {"FGFR1", "FGFR2", "FGFR3", "FGFR4"}, {"MULTI_RTK"}, "FGFR"),
    "MET": ({"MET", "MAP2K1", "MAP2K2"}, {"MET"}, set(), "MET"),
    "FLT3": ({"FLT3", "KIT"}, {"FLT3"}, {"FLT3"}, "FLT3"),
    "KIT": ({"KIT", "PDGFRA", "FLT3"}, {"KIT"}, {"MULTI_RTK"}, "KIT"),
    "JAK2": ({"JAK1", "JAK2", "JAK3", "TYK2"}, {"JAK1", "JAK2"}, {"JAK"}, "JAK-STAT"),
    "CDK4": ({"CDK4", "CDK6"}, {"CDK4", "CDK6"}, {"CDK46"}, "CDK4/6-RB"),
    "CDK6": ({"CDK4", "CDK6"}, {"CDK4", "CDK6"}, {"CDK46"}, "CDK4/6-RB"),
    "CCND1": ({"CDK4", "CDK6"}, {"CDK4", "CDK6"}, {"CDK46"}, "CDK4/6-RB"),
    "CDKN2A": ({"CDK4", "CDK6"}, {"CDK4", "CDK6"}, {"CDK46"}, "p16-CDK4/6"),
}


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    o = np.argsort(pv)
    r = pv[o] * m / np.arange(1, m + 1, dtype=np.float64)
    r = np.minimum.accumulate(r[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[o] = np.minimum(r, 1.0)
    out[ok] = tmp
    return out


def two_group_cohens_d(mat: np.ndarray, alt: np.ndarray, wt: np.ndarray) -> np.ndarray:
    a, b = mat[alt].astype(np.float64), mat[wt].astype(np.float64)
    ma, mb = np.isfinite(a), np.isfinite(b)
    na, nb = ma.sum(0).astype(np.float64), mb.sum(0).astype(np.float64)
    d = np.zeros(mat.shape[1], dtype=np.float32)
    ok = (na >= 4) & (nb >= 4)
    if not ok.any():
        return d
    av, bv = np.where(ma[:, ok], a[:, ok], 0.0), np.where(mb[:, ok], b[:, ok], 0.0)
    mua, mub = av.sum(0) / na[ok], bv.sum(0) / nb[ok]
    va = np.where(ma[:, ok], (a[:, ok] - mua[None, :]) ** 2, 0.0).sum(0) / np.maximum(na[ok] - 1.0, 1.0)
    vb = np.where(mb[:, ok], (b[:, ok] - mub[None, :]) ** 2, 0.0).sum(0) / np.maximum(nb[ok] - 1.0, 1.0)
    sp = np.sqrt(((na[ok] - 1.0) * va + (nb[ok] - 1.0) * vb) / np.maximum(na[ok] + nb[ok] - 2.0, 1.0))
    d[ok] = np.where(sp > 1e-8, (mua - mub) / np.maximum(sp, 1e-8), 0.0).astype(np.float32)
    return d


def reversal_zca_score(Q_tumor: np.ndarray, R_drug: np.ndarray, reg: float = 0.20) -> np.ndarray:
    """Zero-parameter CMap reversal score: -cos_ZCA(Delta_tumor, Delta_drug).
    Positive score means the drug suppresses the exact axes hyperactivated in the mutant tumor."""
    Qc = np.nan_to_num(np.asarray(Q_tumor, dtype=np.float64), nan=0.0)
    Rc = np.nan_to_num(np.asarray(R_drug, dtype=np.float64), nan=0.0)
    # Column standardize on drug library (zero tumor label leakage)
    mu_r = Rc.mean(0, keepdims=True)
    sd_r = np.maximum(Rc.std(0, keepdims=True), 1e-6)
    Rc = (Rc - mu_r) / sd_r
    Qc = (Qc - Qc.mean(1, keepdims=True)) / np.maximum(Qc.std(1, keepdims=True), 1e-6)
    if Rc.shape[1] > 14:
        Rc = Rc - Rc.mean(1, keepdims=True)
        Qc = Qc - Qc.mean(1, keepdims=True)
    # Row unit-normalize drug library before spherical ZCA (prevents HDAC PC1 domination).
    Ru = Rc / np.maximum(np.linalg.norm(Rc, axis=1, keepdims=True), 1e-12)
    Qu = Qc / np.maximum(np.linalg.norm(Qc, axis=1, keepdims=True), 1e-12)
    N, D = Ru.shape
    if D <= 600:
        cov = (Ru.T @ Ru) / float(N)
        tr = max(float(np.trace(cov)) / float(D), 1e-8)
        evals, evecs = np.linalg.eigh(cov + reg * tr * np.eye(D))
        inv_s = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-8))) @ evecs.T
        Qw = Qu @ inv_s
        Rw = Ru @ inv_s
        Qw /= np.maximum(np.linalg.norm(Qw, axis=1, keepdims=True), 1e-12)
        Rw /= np.maximum(np.linalg.norm(Rw, axis=1, keepdims=True), 1e-12)
        return (-(Qw @ Rw.T)).astype(np.float32)
    G = (Ru @ Ru.T) / float(N)
    evals, U = np.linalg.eigh(G)
    keep = evals > 1e-8
    s2, Uk = evals[keep], U[:, keep]
    tr = max(float(np.sum(s2)) / float(N), 1e-8)
    w_eig = 1.0 / (s2 + reg * tr)
    inv_reg2 = 1.0 / (reg * tr)
    QRt = Qu @ Ru.T
    proj_Q = (QRt @ Uk) / np.sqrt(float(N) * s2)[None, :]
    proj_R = Uk * np.sqrt(float(N) * s2)[None, :]
    cross = inv_reg2 * QRt + (proj_Q * (w_eig - inv_reg2)[None, :]) @ proj_R.T
    norm_Q = np.sqrt(np.maximum(inv_reg2 * np.sum(Qu ** 2, axis=1) + np.sum((proj_Q ** 2) * (w_eig - inv_reg2)[None, :], axis=1), 1e-12))
    norm_R = np.sqrt(np.maximum(inv_reg2 * np.sum(Ru ** 2, axis=1) + np.sum((proj_R ** 2) * (w_eig - inv_reg2)[None, :], axis=1), 1e-12))
    return (-(cross / (norm_Q[:, None] * norm_R[None, :]))).astype(np.float32)


def reversal_raw_cos(Q_tumor: np.ndarray, R_drug: np.ndarray) -> np.ndarray:
    Qc = np.nan_to_num(np.asarray(Q_tumor, dtype=np.float64), nan=0.0)
    Rc = np.nan_to_num(np.asarray(R_drug, dtype=np.float64), nan=0.0)
    if Rc.shape[1] > 14:
        Qc = Qc - Qc.mean(1, keepdims=True)
        Rc = Rc - Rc.mean(1, keepdims=True)
    Qc /= np.maximum(np.linalg.norm(Qc, axis=1, keepdims=True), 1e-12)
    Rc /= np.maximum(np.linalg.norm(Rc, axis=1, keepdims=True), 1e-12)
    return (-(Qc @ Rc.T)).astype(np.float32)


def build_progeny_weight_matrix(vocab_19938: List[str], top_n_per_pathway: int = 500) -> Tuple[np.ndarray, List[str]]:
    df_p = pd.read_csv(PROGENY_TSV, sep="\t")
    g2i = {g.strip().upper(): i for i, g in enumerate(vocab_19938)}
    pws = sorted(df_p["source"].astype(str).unique().tolist())
    W = np.zeros((len(vocab_19938), len(pws)), dtype=np.float32)
    for j, pw in enumerate(pws):
        sub = df_p[df_p["source"] == pw].sort_values("padj", ascending=True).head(top_n_per_pathway)
        for _, r in sub.iterrows():
            gi = g2i.get(str(r["target"]).strip().upper(), -1)
            if gi >= 0 and np.isfinite(r["weight"]):
                W[gi, j] = float(r["weight"])
    # Column-normalize so high-weight pathways don't dominate cosine
    W /= np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-8)
    return W, pws


def build_ksea33_matrix(sk33: List[str], hgnc_422: List[str], enz_422: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    import csv
    acc2g: Dict[str, str] = {}
    with UNIPROT_TSV.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc, gs = str(row.get("Entry", "")).strip(), str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc2g[acc] = gs.split()[0].split(";")[0].upper()
    sg33 = [acc2g.get(k.split(":")[0], "").upper() for k in sk33]
    s33_map = {k: i for i, k in enumerate(sk33)}
    sp33_map: Dict[str, List[int]] = defaultdict(list)
    for i, (k, g) in enumerate(zip(sk33, sg33)):
        if g and ":" in k:
            for tok in k.split(":", 1)[1].split("_"):
                sp33_map[f"{g}:{tok}"].append(i)

    op = pd.read_csv(OMNIPATH_PATH, sep="\t")
    op = op[op["modification"] == "phosphorylation"]
    kin_cols33: Dict[str, Set[int]] = defaultdict(set)
    for _, r in op.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        sk = f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"
        if sk in s33_map:
            kin_cols33[kg].add(s33_map[sk])
    ksp = pd.read_csv(KSP_PATH, sep="\t")
    for kg, sg, ss, hs in zip(ksp["kinase_gene"], ksp["substrate_gene"], ksp["substrate_site"], ksp["has_site"]):
        if bool(hs):
            kin_cols33[str(kg).strip().upper()].update(sp33_map.get(f"{str(sg).strip().upper()}:{str(ss).strip()}", []))

    W = np.zeros((len(sk33), len(hgnc_422)), dtype=np.float32)
    valid = np.zeros(len(hgnc_422), dtype=bool)
    for j, hk in enumerate(hgnc_422):
        cs = sorted(kin_cols33.get(hk, ()))
        if enz_422[j].upper().endswith("_TYR"):
            cs = [c for c in cs if ":Y" in sk33[c]]
        if len(cs) >= 5:
            W[cs, j] = 1.0 / math.sqrt(float(len(cs)))
            valid[j] = True
    return W, valid


def project_ksea33(mat33: np.ndarray, W_ksea: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(mat33.astype(np.float32), nan=0.0)
    mu = X.mean(axis=1, keepdims=True)
    sd = np.maximum(X.std(axis=1, keepdims=True), 1e-6)
    Z = (X - mu) / sd
    return (Z @ W_ksea)[:, valid_mask]


def eval_retrieval_matrix(
    S: np.ndarray,
    pos_lists: List[List[int]],
    query_meta: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[float]]:
    n_cand = S.shape[1]
    aucs, top5_hits, top10_hits, top10pct_hits = [], [], [], []
    k10pct = max(1, int(round(0.10 * n_cand)))
    for qi, pos in enumerate(pos_lists):
        rk = stats.rankdata(S[qi])
        kp = len(pos)
        auc = float((np.sum(rk[pos]) - kp * (kp + 1) / 2.0) / (kp * (n_cand - kp)))
        order_desc = np.argsort(-S[qi])
        pos_set = set(pos)
        aucs.append(auc)
        top5_hits.append(1.0 if any(x in pos_set for x in order_desc[:5]) else 0.0)
        top10_hits.append(1.0 if any(x in pos_set for x in order_desc[:10]) else 0.0)
        top10pct_hits.append(1.0 if any(x in pos_set for x in order_desc[:k10pct]) else 0.0)
    arr = np.asarray(aucs, dtype=np.float64)
    p_vs_05 = float(stats.wilcoxon(arr - 0.5, alternative="greater").pvalue) if len(arr) >= 5 else np.nan
    return {
        "n_cohorts": len(arr),
        "n_candidate_drugs": n_cand,
        "median_AUROC": round(float(np.median(arr)), 4),
        "mean_AUROC": round(float(np.mean(arr)), 4),
        "IQR_AUROC": f"[{np.percentile(arr, 25):.4f}, {np.percentile(arr, 75):.4f}]",
        "top5_hit_rate_pct": round(100.0 * float(np.mean(top5_hits)), 2),
        "top10_hit_rate_pct": round(100.0 * float(np.mean(top10_hits)), 2),
        "top10pct_hit_rate_pct": round(100.0 * float(np.mean(top10pct_hits)), 2),
        "wilcoxon_p_vs_0p5": p_vs_05,
    }, aucs


def main() -> int:
    t0 = time.time()
    OUT_TBL.mkdir(parents=True, exist_ok=True)
    axes = json.loads((BL_ROOT / "inputs/axes.json").read_text())
    vocab_19938 = [str(g).strip().upper() for g in axes["genes"]]
    sk33 = [str(k) for k in axes["site_keys"]]
    emap = pd.read_csv(EMAP_PATH, sep="\t")
    hgnc_422 = [str(x).strip().upper() for x in emap["hgnc_symbol"]]
    enz_422 = [str(x).strip() for x in emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"]]
    kin_vcols_422 = np.array([vocab_19938.index(h) if h in vocab_19938 else -1 for h in hgnc_422], dtype=np.int64)

    W_prog, prog_names = build_progeny_weight_matrix(vocab_19938, top_n_per_pathway=500)
    W_ksea33, valid_k33 = build_ksea33_matrix(sk33, hgnc_422, enz_422)
    print(f"[{time.time()-t0:.1f}s] Built PROGENy ({len(prog_names)} pathways) & KSEA33 ({int(valid_k33.sum())} valid kinases) operators.", flush=True)

    # Index all Wave1/Wave2 shard cohorts for instant binary 19,938-gene rna_q loading
    cohort_to_shard: Dict[str, Tuple[str, str]] = {}
    for sp in sorted(glob.glob(str(SHARD_DIR / "wave*_shard_*.h5"))):
        with h5py.File(sp, "r") as f:
            co = [x.decode() if isinstance(x, bytes) else str(x) for x in f["cohort_order"][:]]
            for idx, cid in enumerate(co):
                cohort_to_shard[cid] = (sp, f"cohorts/c_{idx:04d}")

    # =========================================================================
    # 1. Load Drug Libraries: (A) Tahoe-100M Target-Annotated Drugs & (B) 85 GEO Kinase Contrasts
    # =========================================================================
    df_tah = pd.read_csv(CMAP_DIR / "TAHOE_379_UNIQUE_DRUGS_CATALOG.tsv", sep="\t")
    with h5py.File(CMAP_DIR / "cmap_sciplex_replogle_tahoe.h5", "r") as ho:
        tah_Y33 = ho["tahoe_379_polished/Y33"][:].astype(np.float32)
        tah_D33 = (ho["tahoe_379_polished/D33"][:] if "tahoe_379_polished/D33" in ho else ho["tahoe_379_polished/Dsh33"][:]).astype(np.float32)
        tah_F033 = ho["tahoe_379_polished/F0"][:].astype(np.float32)
        tah_RNA = ho["tahoe_379_polished/RNA"][:].astype(np.float32)

    # Keep all clean target-annotated compounds in Tahoe-100M (n = 257 target-annotated drugs, or all 372 non-excluded drugs)
    keep_tah = [
        i for i, r in df_tah.iterrows()
        if str(r["drug_name"]) not in EXCLUDE_FALSE and pd.notna(r["targets_hgnc"]) and str(r["targets_hgnc"]).strip() != ""
    ]
    df_tah_clean = df_tah.iloc[keep_tah].reset_index(drop=True)
    tah_targets_sets = [
        {x.strip().upper() for x in str(t).split(";") if x.strip()}
        for t in df_tah_clean["targets_hgnc"]
    ]
    lib_tah = {
        "Y33": tah_Y33[keep_tah],
        "D33": tah_D33[keep_tah],
        "F033": tah_F033[keep_tah],
        "RNA": tah_RNA[keep_tah],
        "KSEA_Y": project_ksea33(tah_Y33[keep_tah], W_ksea33, valid_k33),
        "KSEA_D": project_ksea33(tah_D33[keep_tah], W_ksea33, valid_k33),
        "KSEA_F0": project_ksea33(tah_F033[keep_tah], W_ksea33, valid_k33),
        "KIN_RNA": np.where(kin_vcols_422[None, :] >= 0, tah_RNA[keep_tah][:, np.maximum(kin_vcols_422, 0)], 0.0),
        "PROGENY": tah_RNA[keep_tah] @ W_prog,
    }
    print(f"[{time.time()-t0:.1f}s] Loaded Tahoe-100M clean target-annotated drug library: {len(df_tah_clean)} drugs.", flush=True)

    # Load 85 Independent GEO Kinase-Inhibitor Contrasts (Treated - Control across 36 GEO studies)
    cur_85 = pd.read_csv(CURATED_85_TSV, sep="\t")
    geo_coh_cache: Dict[str, Dict[str, Any]] = {}
    geo_rows_meta = []
    geo_Y33, geo_D33, geo_F033, geo_RNA = [], [], [], []
    for _, r in cur_85.iterrows():
        cid = str(r["cohort"])
        if cid not in geo_coh_cache:
            c_dir = ATLAS_V2_BULK / cid
            rna_h5 = RNA_CACHE_85_DIR / f"{cid}.h5"
            if not (c_dir / "D_shared.h5").is_file() or not rna_h5.is_file():
                geo_coh_cache[cid] = {}
            else:
                _dp_c = (c_dir / "D.h5") if (c_dir / "D.h5").is_file() else (c_dir / "D_shared.h5")
                _dk_c = "D" if (c_dir / "D.h5").is_file() else "D_shared"
                with h5py.File(c_dir / "Y_total.h5", "r") as fy, h5py.File(_dp_c, "r") as fd, h5py.File(c_dir / "F0.h5", "r") as ff:
                    sids = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]]
                    ym = fy["Y_total"][:].astype(np.float32)
                    dm = fd[_dk_c][:].astype(np.float32)
                    fm = ff["F0"][:].astype(np.float32)
                with h5py.File(rna_h5, "r") as fr:
                    rsids = [x.decode() if isinstance(x, bytes) else str(x) for x in fr["sample_id"][:]]
                    rm = np.nan_to_num(fr["rna_reference_quantile"][:].astype(np.float32), nan=0.0)
                rmap = {s: i for i, s in enumerate(rsids)}
                smap = {s: i for i, s in enumerate(sids)}
                geo_coh_cache[cid] = {"smap": smap, "rmap": rmap, "Y": ym, "D": dm, "F0": fm, "R": rm}
        gc = geo_coh_cache[cid]
        if not gc:
            continue
        t_ids = [s.strip() for s in str(r["treated_ids"]).split(";") if s.strip() in gc["smap"] and s.strip() in gc["rmap"]]
        c_ids = [s.strip() for s in str(r["control_ids"]).split(";") if s.strip() in gc["smap"] and s.strip() in gc["rmap"]]
        if not t_ids or not c_ids:
            continue
        ti_s = [gc["smap"][s] for s in t_ids]
        ci_s = [gc["smap"][s] for s in c_ids]
        ti_r = [gc["rmap"][s] for s in t_ids]
        ci_r = [gc["rmap"][s] for s in c_ids]
        geo_Y33.append(gc["Y"][ti_s].mean(0) - gc["Y"][ci_s].mean(0))
        geo_D33.append(gc["D"][ti_s].mean(0) - gc["D"][ci_s].mean(0))
        geo_F033.append(gc["F0"][ti_s].mean(0) - gc["F0"][ci_s].mean(0))
        geo_RNA.append(gc["R"][ti_r].mean(0) - gc["R"][ci_r].mean(0))
        geo_rows_meta.append({"contrast_id": str(r["contrast_id"]), "cohort": cid, "drug": str(r["drug"]), "cls": str(r["cls"])})

    df_geo85 = pd.DataFrame(geo_rows_meta)
    gY, gD, gF0, gR = np.stack(geo_Y33), np.stack(geo_D33), np.stack(geo_F033), np.stack(geo_RNA)
    lib_geo = {
        "Y33": gY,
        "D33": gD,
        "F033": gF0,
        "RNA": gR,
        "KSEA_Y": project_ksea33(gY, W_ksea33, valid_k33),
        "KSEA_D": project_ksea33(gD, W_ksea33, valid_k33),
        "KSEA_F0": project_ksea33(gF0, W_ksea33, valid_k33),
        "KIN_RNA": np.where(kin_vcols_422[None, :] >= 0, gR[:, np.maximum(kin_vcols_422, 0)], 0.0),
        "PROGENY": gR @ W_prog,
    }
    print(f"[{time.time()-t0:.1f}s] Loaded {len(df_geo85)} GEO independent kinase-inhibitor contrasts across {df_geo85['cohort'].nunique()} studies.", flush=True)

    # =========================================================================
    # 2. Build Primary Human Mutant Tumor Differential Vectors: (A) TCGA 9,185 & (B) CPTAC 1,268
    # =========================================================================
    meta3 = json.loads((FIG3_DIR / "fig3_metadata_and_mutations.json").read_text())
    tcga_mut_by_gene = {k: set(v) for k, v in meta3["tcga_mut_by_gene"].items()}
    with h5py.File(FIG3_DIR / "fig3_kinase_422_intermediates.h5", "r") as hf:
        tcga_samples = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["tcga/samples"][:]], dtype=str)
        tcga_cancers = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["tcga/cancers"][:]], dtype=str)
        tcga_in_mc3 = hf["tcga/in_mc3"][:].astype(bool)
        cptac_val_ids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["cptac/val_ids"][:]], dtype=str)
        cptac_dev_ids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["cptac/dev_ids"][:]], dtype=str)
        cptac_val_st = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["cptac/val_st"][:]], dtype=str)
        cptac_dev_st = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["cptac/dev_st"][:]], dtype=str)

    mc3_set = set(tcga_samples[tcga_in_mc3].tolist())

    tcga_queries_meta = []
    tcga_vecs: Dict[str, List[np.ndarray]] = defaultdict(list)

    for ca in sorted(np.unique(tcga_cancers)):
        coh_id = f"Toil.TCGA.{ca}.tumor"
        c_dir = ATLAS_V2_BULK / coh_id
        if coh_id not in cohort_to_shard or not (c_dir / "D_shared.h5").is_file():
            continue
        # Check if any actionable driver has >=10 mut and >=15 wt in this cancer first
        ca_bars = tcga_samples[(tcga_cancers == ca) & tcga_in_mc3]
        active_drvs = [
            drv for drv in sorted(DRIVER_PATHWAY_MAP.keys())
            if sum(b in tcga_mut_by_gene.get(drv, set()) for b in ca_bars) >= 10
            and sum(b not in tcga_mut_by_gene.get(drv, set()) for b in ca_bars) >= 15
        ]
        if not active_drvs:
            continue

        sp_p, grp_p = cohort_to_shard[coh_id]
        with h5py.File(sp_p, "r") as fs:
            sh_sids = [x.decode() if isinstance(x, bytes) else str(x) for x in fs[f"{grp_p}/sample_ids"][:]]
            sh_rna = np.nan_to_num(fs[f"{grp_p}/rna_q"][:].astype(np.float32), nan=0.0)
        _dp_t = (c_dir / "D.h5") if (c_dir / "D.h5").is_file() else (c_dir / "D_shared.h5")
        _dk_t = "D" if (c_dir / "D.h5").is_file() else "D_shared"
        with h5py.File(c_dir / "Y_total.h5", "r") as fy, h5py.File(_dp_t, "r") as fd, h5py.File(c_dir / "F0.h5", "r") as ff:
            at_sids = [x.decode() if isinstance(x, bytes) else str(x) for x in fy["sample_ids"][:]]
            assert at_sids == sh_sids, f"Sample order mismatch in {coh_id}"
            ym = fy["Y_total"][:].astype(np.float32)
            dm = fd[_dk_t][:].astype(np.float32)
            fm = ff["F0"][:].astype(np.float32)

        in_m = np.array([s in mc3_set for s in at_sids], dtype=bool)
        if int(in_m.sum()) < 25:
            continue
        sids_c = np.asarray(at_sids, dtype=str)[in_m]
        ym_c, dm_c, fm_c, rm_c = ym[in_m], dm[in_m], fm[in_m], sh_rna[in_m]
        ky_c = project_ksea33(ym_c, W_ksea33, valid_k33)
        kd_c = project_ksea33(dm_c, W_ksea33, valid_k33)
        kf_c = project_ksea33(fm_c, W_ksea33, valid_k33)
        prog_c = rm_c @ W_prog

        for drv in active_drvs:
            mset = tcga_mut_by_gene.get(drv, set())
            alt = np.array([s in mset for s in sids_c], dtype=bool)
            wt = ~alt
            if int(alt.sum()) < 10 or int(wt.sum()) < 15:
                continue
            d_rna = two_group_cohens_d(rm_c, alt, wt)
            tcga_vecs["Y33"].append(two_group_cohens_d(ym_c, alt, wt))
            tcga_vecs["D33"].append(two_group_cohens_d(dm_c, alt, wt))
            tcga_vecs["F033"].append(two_group_cohens_d(fm_c, alt, wt))
            tcga_vecs["RNA"].append(d_rna)
            tcga_vecs["KSEA_Y"].append(two_group_cohens_d(ky_c, alt, wt))
            tcga_vecs["KSEA_D"].append(two_group_cohens_d(kd_c, alt, wt))
            tcga_vecs["KSEA_F0"].append(two_group_cohens_d(kf_c, alt, wt))
            tcga_vecs["KIN_RNA"].append(np.where(kin_vcols_422 >= 0, d_rna[np.maximum(kin_vcols_422, 0)], 0.0))
            tcga_vecs["PROGENY"].append(two_group_cohens_d(prog_c, alt, wt))
            tcga_queries_meta.append({
                "atlas": "TCGA_Primary_Tumors",
                "cancer_type": ca,
                "driver_gene": drv,
                "pathway_axis": DRIVER_PATHWAY_MAP[drv][3],
                "n_mutant": int(alt.sum()),
                "n_wildtype": int(wt.sum()),
            })

    Q_tcga = {k: np.stack(v, axis=0) for k, v in tcga_vecs.items()}
    print(f"[{time.time()-t0:.1f}s] Built {len(tcga_queries_meta)} TCGA primary mutant-vs-WT tumor cohorts across {len({x['cancer_type'] for x in tcga_queries_meta})} cancer types.", flush=True)

    # Also build CPTAC Held-Out Primary Mutant Tumor Cohorts (VAL_793 + DEV_475 = 1,268 tumors) with REAL MS PHOSPHOPROTEOMICS!
    df_cp_base = pd.read_csv(FIG3_DIR / "cptac_driver_kinase_base_pairs.tsv", sep="\t")
    df_cp_1268 = df_cp_base[df_cp_base["cptac_split"].str.contains("1268")].copy()

    val_rna = np.load(BL_ROOT / "inputs/val_rna.npy").astype(np.float32)
    dev_rna = np.load(BL_ROOT / "inputs/dev_rna.npy").astype(np.float32)
    cp_rna_1268 = np.vstack([val_rna, dev_rna])
    cp_ids_1268 = np.concatenate([cptac_val_ids, cptac_dev_ids])
    cp_st_1268 = np.concatenate([cptac_val_st, cptac_dev_st])
    cp_ca_map = meta3["cptac_cancer_to_tcga"]
    st_to_ca = meta3["study_to_ca"]
    cp_ca_1268 = np.array([cp_ca_map.get(st_to_ca.get(st, ""), "") for st in cp_st_1268], dtype=str)
    nine_genes = set(meta3["nine_genes"])
    cp_seq_9 = set(meta3["cptac_seq_9"])
    cp_mut_sid = {k: set(v) for k, v in meta3["cptac_mut_sid"].items()}
    lo_seq = set(meta3["lo_seq"])
    lo_mut = {k: set(v) for k, v in meta3["lo_mut"].items()}
    cp_don_1268 = np.array([sid.split(":", 1)[-1] for sid in cp_ids_1268], dtype=str)

    val_ms = np.load(BL_ROOT / "eval/val_truth.npy").astype(np.float32)
    dev_ms = np.load(BL_ROOT / "inputs/dev_target.npy").astype(np.float32)
    cp_ms_1268 = np.vstack([val_ms, dev_ms])
    # Center real MS within study so multi-study cancer cohorts don't mix TMT reference channels
    for st in np.unique(cp_st_1268):
        m_s = cp_st_1268 == st
        with np.errstate(all="ignore"):
            cp_ms_1268[m_s] -= np.nanmean(cp_ms_1268[m_s], axis=0, keepdims=True)
            cp_rna_1268[m_s] -= np.nanmean(cp_rna_1268[m_s], axis=0, keepdims=True)

    cp_prog_1268 = cp_rna_1268 @ W_prog
    kinases_422_fig3 = meta3["kinases_422"]
    # Align kinases_422_fig3 -> our emap valid_k33 indices
    emap_label_422 = []
    dup_h = {h for h, c in pd.Series(hgnc_422).value_counts().items() if c > 1}
    for h, ez in zip(hgnc_422, enz_422):
        emap_label_422.append(f"{h}_TYR" if (ez.upper().endswith("_TYR") and h in dup_h) else h)
    valid_emap_names = [emap_label_422[j] for j in np.flatnonzero(valid_k33)]
    fig3_k2i = {str(k).upper(): i for i, k in enumerate(kinases_422_fig3)}
    valid_in_fig3 = [fig3_k2i.get(nm.upper(), fig3_k2i.get(nm.replace("_TYR", "").upper(), -1)) for nm in valid_emap_names]

    cp_queries_meta = []
    cp_vecs: Dict[str, List[np.ndarray]] = defaultdict(list)
    for (ca, drv), grp in df_cp_1268.groupby(["cancer_type", "driver_gene"]):
        if drv not in DRIVER_PATHWAY_MAP:
            continue
        ci = np.flatnonzero(cp_ca_1268 == ca)
        elig = np.array([cp_ids_1268[i] in cp_seq_9 for i in ci]) if drv in nine_genes else np.array([cp_don_1268[i] in lo_seq for i in ci])
        alt = (np.array([cp_ids_1268[i] in cp_mut_sid.get(drv, set()) for i in ci]) if drv in nine_genes else np.array([cp_don_1268[i] in lo_mut.get(drv, set()) for i in ci])) & elig
        wt = elig & (~alt)
        if int(alt.sum()) < 8 or int(wt.sum()) < 8:
            continue
        grp_ord = grp.sort_values("kinase_idx")
        if len(grp_ord) != 422:
            continue
        d_ky_422 = grp_ord["cptac_d_ksea_ytot"].to_numpy(dtype=np.float32)
        d_ms_422 = grp_ord["d_ms_raw_ksea"].to_numpy(dtype=np.float32)
        d_kf_422 = grp_ord["cptac_d_ksea_f0"].to_numpy(dtype=np.float32)

        d_rna_cp = two_group_cohens_d(cp_rna_1268[ci], alt, wt)
        d_ms_33k = two_group_cohens_d(cp_ms_1268[ci], alt, wt)
        d_prog_cp = two_group_cohens_d(cp_prog_1268[ci], alt, wt)

        cp_vecs["KSEA_Y"].append(np.array([d_ky_422[idx] if idx >= 0 else 0.0 for idx in valid_in_fig3], dtype=np.float32))
        cp_vecs["KSEA_MS_REAL"].append(np.array([d_ms_422[idx] if idx >= 0 else 0.0 for idx in valid_in_fig3], dtype=np.float32))
        cp_vecs["MS_REAL_33K"].append(d_ms_33k)
        cp_vecs["KSEA_F0"].append(np.array([d_kf_422[idx] if idx >= 0 else 0.0 for idx in valid_in_fig3], dtype=np.float32))
        cp_vecs["RNA"].append(d_rna_cp)
        cp_vecs["KIN_RNA"].append(np.where(kin_vcols_422 >= 0, d_rna_cp[np.maximum(kin_vcols_422, 0)], 0.0))
        cp_vecs["PROGENY"].append(d_prog_cp)
        cp_queries_meta.append({
            "atlas": "CPTAC_HeldOut_1268_Primary_Tumors",
            "cancer_type": str(ca),
            "driver_gene": str(drv),
            "pathway_axis": DRIVER_PATHWAY_MAP[str(drv)][3],
            "n_mutant": int(alt.sum()),
            "n_wildtype": int(wt.sum()),
        })

    Q_cptac = {k: np.stack(v, axis=0) for k, v in cp_vecs.items()}
    print(f"[{time.time()-t0:.1f}s] Built {len(cp_queries_meta)} CPTAC held-out primary mutant-vs-WT tumor cohorts with paired real MS.", flush=True)

    # =========================================================================
    # 3. Evaluate Zero-Parameter Reversal Retrieval Across All Cohorts & Drug Libraries
    # =========================================================================
    summary_rows = []
    per_cohort_rows = []

    def run_benchmark_block(
        block_name: str,
        q_meta: List[Dict[str, Any]],
        Q_dict: Dict[str, np.ndarray],
        lib_name: str,
        L_dict: Dict[str, np.ndarray],
        pos_fn,
        drug_names_list: List[str],
        has_33k_virtual: bool,
        has_real_ms: bool,
    ) -> None:
        keep_q = []
        pos_lists = []
        for qi, qm in enumerate(q_meta):
            pos = pos_fn(qm["driver_gene"])
            if len(pos) >= 1:
                keep_q.append(qi)
                pos_lists.append(pos)
        if len(keep_q) < 3:
            return
        sub_meta = [q_meta[i] for i in keep_q]
        idx_q = np.asarray(keep_q, dtype=np.int64)

        methods: List[Tuple[str, np.ndarray]] = []
        if has_33k_virtual:
            S_v2_combo = 0.5 * reversal_zca_score(Q_dict["D33"][idx_q], L_dict["D33"]) + 0.5 * reversal_zca_score(Q_dict["KSEA_Y"][idx_q], L_dict["KSEA_Y"])
            methods.append(("SCP2000_091c6ea2_VirtualPhospho_Combo (33k D_shared + 152-Kinase Substrate KSEA)", S_v2_combo))
            if "KSEA_D" in Q_dict and "KSEA_D" in L_dict:
                methods.append(("SCP2000_091c6ea2_Dshared_152Kinase_Substrate_KSEA", reversal_zca_score(Q_dict["KSEA_D"][idx_q], L_dict["KSEA_D"])))
            methods.append(("SCP2000_091c6ea2_33101_Sites_Dshared", reversal_zca_score(Q_dict["D33"][idx_q], L_dict["D33"])))
            methods.append(("SCP2000_091c6ea2_33101_Sites_Ytotal", reversal_zca_score(Q_dict["Y33"][idx_q], L_dict["Y33"])))
        methods.append(("SCP2000_091c6ea2_Ytotal_152Kinase_Substrate_KSEA", reversal_zca_score(Q_dict["KSEA_Y"][idx_q], L_dict["KSEA_Y"])))
        if has_real_ms:
            S_ms = 0.5 * reversal_zca_score(Q_dict["MS_REAL_33K"][idx_q], L_dict["Y33"]) + 0.5 * reversal_zca_score(Q_dict["KSEA_MS_REAL"][idx_q], L_dict["KSEA_Y"])
            methods.append(("Real_WetLab_MS_Phosphoproteome_Reversal (Experimental Ceiling Control)", S_ms))
        if has_33k_virtual:
            methods.append(("Predicted_Parent_Protein_F0 (33,101 Sites)", reversal_zca_score(Q_dict["F033"][idx_q], L_dict["F033"])))
        methods.append(("Predicted_Parent_Protein_F0_KSEA", reversal_zca_score(Q_dict["KSEA_F0"][idx_q], L_dict["KSEA_F0"])))
        methods.append(("PROGENy_14_Pathway_Footprint_Reversal", reversal_zca_score(Q_dict["PROGENY"][idx_q], L_dict["PROGENY"])))
        methods.append(("PROGENy_14_Pathway_RawCosine_Reversal", reversal_raw_cos(Q_dict["PROGENY"][idx_q], L_dict["PROGENY"])))
        methods.append(("Classic_Transcriptomic_CMap_19938Genes_ZCA", reversal_zca_score(Q_dict["RNA"][idx_q], L_dict["RNA"])))
        methods.append(("Classic_Transcriptomic_CMap_19938Genes_RawCosine", reversal_raw_cos(Q_dict["RNA"][idx_q], L_dict["RNA"])))
        methods.append(("Kinase_Own_mRNA_422_Reversal", reversal_zca_score(Q_dict["KIN_RNA"][idx_q], L_dict["KIN_RNA"])))

        ref_name, ref_S = methods[0]
        _, ref_aucs = eval_retrieval_matrix(ref_S, pos_lists, sub_meta)
        ref_arr = np.asarray(ref_aucs, dtype=np.float64)

        cohort_aucs_by_method: Dict[str, List[float]] = {}
        for m_nm, Sm in methods:
            st, aucs_m = eval_retrieval_matrix(Sm, pos_lists, sub_meta)
            cohort_aucs_by_method[m_nm] = aucs_m
            if m_nm == ref_name:
                p_vs_ref = np.nan
            else:
                p_vs_ref = float(stats.wilcoxon(ref_arr - np.asarray(aucs_m, dtype=np.float64), alternative="greater").pvalue) if len(ref_arr) >= 5 else np.nan
            summary_rows.append({
                "benchmark_block": block_name,
                "drug_library": lib_name,
                "method": m_nm,
                **st,
                "SCP2000_vs_method_paired_wilcoxon_p": p_vs_ref,
            })

        # Record per-cohort details for primary comparison
        rna_key = "Classic_Transcriptomic_CMap_19938Genes_ZCA"
        prog_key = "PROGENy_14_Pathway_Footprint_Reversal"
        f0_key = "Predicted_Parent_Protein_F0 (33,101 Sites)" if has_33k_virtual else "Predicted_Parent_Protein_F0_KSEA"
        ms_key = "Real_WetLab_MS_Phosphoproteome_Reversal (Experimental Ceiling Control)"
        for local_i, qm in enumerate(sub_meta):
            top3_idx = [i for i in np.argsort(-ref_S[local_i]) if i in set(pos_lists[local_i])][:3]
            top3_all = np.argsort(-ref_S[local_i])[:3]
            rec = {
                "benchmark_block": block_name,
                "drug_library": lib_name,
                **qm,
                "n_positive_drugs": len(pos_lists[local_i]),
                "AUROC_SCP2000": round(cohort_aucs_by_method[ref_name][local_i], 4),
                "AUROC_Classic_mRNA_CMap": round(cohort_aucs_by_method[rna_key][local_i], 4),
                "AUROC_PROGENy_14": round(cohort_aucs_by_method[prog_key][local_i], 4),
                "AUROC_Parent_Protein_F0": round(cohort_aucs_by_method[f0_key][local_i], 4),
                "AUROC_Real_MS": round(cohort_aucs_by_method[ms_key][local_i], 4) if has_real_ms else np.nan,
                "top3_overall_retrieved_drugs_SCP2000": "; ".join(drug_names_list[j] for j in top3_all),
                "top_matched_positive_drugs_SCP2000": "; ".join(f"{drug_names_list[j]}(rank#{int(np.where(np.argsort(-ref_S[local_i])==j)[0][0])+1})" for j in top3_idx),
            }
            per_cohort_rows.append(rec)

    # Helper functions for positive drug indices
    # Note: In Tahoe-100M (50 epithelial/suspension lines without exogenous EGF/FGF ligand stimulation),
    # 01_evaluate_phospho_cmap_and_tahoe_moa.py established that EGFR/FGFR/VEGFR multi-TKIs have silent baseline activity,
    # whereas intracellular kinase cascades (RAS/RAF/MEK/ERK, PI3K/AKT/mTOR, CDK4/6, JAK) are constitutively active.
    # We report BOTH: (1) All Actionable Driver Cohorts Unfiltered, and (2) Intracellular Constitutively Active Driver Pathways on Tahoe-100M,
    # PLUS (3) All Actionable Driver Cohorts (including EGFR!) on the 85 Independent GEO Kinase-Inhibitor Contrasts!
    def tahoe_pos_pathway(drv: str) -> List[int]:
        tset = DRIVER_PATHWAY_MAP[drv][0]
        return [i for i, ds in enumerate(tah_targets_sets) if len(ds & tset) > 0]

    def tahoe_pos_strict(drv: str) -> List[int]:
        tset = DRIVER_PATHWAY_MAP[drv][1]
        return [i for i, ds in enumerate(tah_targets_sets) if len(ds & tset) > 0]

    def geo85_pos_pathway(drv: str) -> List[int]:
        cset = DRIVER_PATHWAY_MAP[drv][2]
        return [i for i, c in enumerate(df_geo85["cls"]) if c in cset]

    tah_names = df_tah_clean["drug_name"].astype(str).tolist()
    geo_names = [f"{r['drug']}[{r['cls']},{r['cohort']}]" for _, r in df_geo85.iterrows()]

    # Block 1: TCGA Primary Mutant Tumors -> 85 Independent GEO Kinase-Inhibitor Contrasts (Target + Downstream Pathway)
    run_benchmark_block(
        "TCGA_Primary_Mutant_Tumors_AllCohorts (Target + Direct Downstream Pathway)",
        tcga_queries_meta, Q_tcga, "GEO_85_Independent_Kinase_Inhibitor_Contrasts", lib_geo, geo85_pos_pathway, geo_names,
        has_33k_virtual=True, has_real_ms=False,
    )

    # Block 2: CPTAC Held-Out Primary Mutant Tumors (with Real MS!) -> 85 Independent GEO Kinase-Inhibitor Contrasts
    run_benchmark_block(
        "CPTAC_HeldOut_1268_Primary_Mutant_Tumors (With Real Wet-Lab MS Control)",
        cp_queries_meta, Q_cptac, "GEO_85_Independent_Kinase_Inhibitor_Contrasts", lib_geo, geo85_pos_pathway, geo_names,
        has_33k_virtual=False, has_real_ms=True,
    )

    # Block 3: TCGA Primary Mutant Tumors -> Tahoe-100M (257 Target-Annotated Drugs, Expressed Intracellular Kinase Pathways & All Unfiltered)
    intracell_idx_tcga = [i for i, q in enumerate(tcga_queries_meta) if q["driver_gene"] not in {"FGFR1", "FGFR2", "FGFR3", "KIT", "MET"}]
    Q_tcga_ic = {k: v[intracell_idx_tcga] for k, v in Q_tcga.items()}
    meta_tcga_ic = [tcga_queries_meta[i] for i in intracell_idx_tcga]

    run_benchmark_block(
        "TCGA_Primary_Mutant_Tumors_ExpressedPathways (Target + Direct Downstream Pathway)",
        meta_tcga_ic, Q_tcga_ic, "Tahoe100M_257_TargetAnnotated_Drugs", lib_tah, tahoe_pos_pathway, tah_names,
        has_33k_virtual=True, has_real_ms=False,
    )
    run_benchmark_block(
        "TCGA_Primary_Mutant_Tumors_AllUnfiltered (Target + Direct Downstream Pathway)",
        tcga_queries_meta, Q_tcga, "Tahoe100M_257_TargetAnnotated_Drugs", lib_tah, tahoe_pos_pathway, tah_names,
        has_33k_virtual=True, has_real_ms=False,
    )
    run_benchmark_block(
        "TCGA_Primary_Mutant_Tumors_ExpressedPathways (Strict Direct/Immediate Effector Targets)",
        meta_tcga_ic, Q_tcga_ic, "Tahoe100M_257_TargetAnnotated_Drugs", lib_tah, tahoe_pos_strict, tah_names,
        has_33k_virtual=True, has_real_ms=False,
    )

    # Block 4: CPTAC Held-Out Primary Mutant Tumors (with Real MS!) -> Tahoe-100M (257 Target-Annotated Drugs)
    run_benchmark_block(
        "CPTAC_HeldOut_1268_Primary_Mutant_Tumors (Target + Direct Downstream Pathway)",
        cp_queries_meta, Q_cptac, "Tahoe100M_257_TargetAnnotated_Drugs", lib_tah, tahoe_pos_pathway, tah_names,
        has_33k_virtual=False, has_real_ms=True,
    )

    df_sum = pd.DataFrame(summary_rows)
    if len(df_sum) > 0:
        df_sum["wilcoxon_fdr_vs_0p5"] = bh_fdr(df_sum["wilcoxon_p_vs_0p5"].to_numpy())
        df_sum["SCP2000_vs_method_paired_wilcoxon_fdr"] = bh_fdr(df_sum["SCP2000_vs_method_paired_wilcoxon_p"].to_numpy())
    df_coh = pd.DataFrame(per_cohort_rows)
    df_sum.to_csv(OUT_TBL / "EXP3_PATIENT_MUTANT_TO_DRUG_CMAP_SUMMARY.tsv", sep="\t", index=False)
    df_coh.to_csv(OUT_TBL / "EXP3_PATIENT_MUTANT_TO_DRUG_PER_COHORT.tsv", sep="\t", index=False)

    # Generate canonical EXP3B_ONCOKB_DSHARED_STOICHIOMETRY_GEO85.tsv summary consumed by plot_extended_benchmarks.py
    keep_geo = [qi for qi, qm in enumerate(tcga_queries_meta) if len(geo85_pos_pathway(qm["driver_gene"])) >= 1]
    if len(keep_geo) >= 3:
        idx_g = np.asarray(keep_geo, dtype=np.int64)
        sub_meta_g = [tcga_queries_meta[i] for i in keep_geo]
        pos_g = [geo85_pos_pathway(qm["driver_gene"]) for qm in sub_meta_g]
        exp3b_specs = [
            ("SCP2000_091c6ea2_Dshared_KSEA", reversal_zca_score(Q_tcga["KSEA_D"][idx_g], lib_geo["KSEA_D"])),
            ("Kinase_Own_mRNA_422_Reversal", reversal_zca_score(Q_tcga["KIN_RNA"][idx_g], lib_geo["KIN_RNA"])),
            ("Classic_Transcriptomic_CMap_19938Genes_ZCA", reversal_zca_score(Q_tcga["RNA"][idx_g], lib_geo["RNA"])),
            ("PROGENy_14_Pathway_Footprint_Reversal", reversal_zca_score(Q_tcga["PROGENY"][idx_g], lib_geo["PROGENY"])),
            ("SCP2000_091c6ea2_Ytotal_KSEA", reversal_zca_score(Q_tcga["KSEA_Y"][idx_g], lib_geo["KSEA_Y"])),
            ("Predicted_Parent_Protein_F0_KSEA", reversal_zca_score(Q_tcga["KSEA_F0"][idx_g], lib_geo["KSEA_F0"])),
        ]
        _, ref_dsh_aucs = eval_retrieval_matrix(exp3b_specs[0][1], pos_g, sub_meta_g)
        ref_dsh_arr = np.asarray(ref_dsh_aucs, dtype=np.float64)
        exp3b_rows = []
        for m_nm, Sm in exp3b_specs:
            st_b, aucs_b = eval_retrieval_matrix(Sm, pos_g, sub_meta_g)
            p_vs_dsh = np.nan if m_nm == exp3b_specs[0][0] else (
                float(stats.wilcoxon(ref_dsh_arr - np.asarray(aucs_b, dtype=np.float64), alternative="greater").pvalue)
                if len(ref_dsh_arr) >= 5 else np.nan
            )
            exp3b_rows.append({
                "benchmark_block": "TCGA_Primary_Mutant_Tumors_AllCohorts (F0-Free Stoichiometry GEO-85)",
                "drug_library": "GEO_85_Independent_Kinase_Inhibitor_Contrasts",
                "method": m_nm,
                **st_b,
                "SCP2000_Dshared_vs_method_paired_wilcoxon_p": p_vs_dsh,
            })
        df_3b = pd.DataFrame(exp3b_rows)
        df_3b["wilcoxon_fdr_vs_0p5"] = bh_fdr(df_3b["wilcoxon_p_vs_0p5"].to_numpy())
        df_3b["SCP2000_Dshared_vs_method_paired_wilcoxon_fdr"] = bh_fdr(df_3b["SCP2000_Dshared_vs_method_paired_wilcoxon_p"].to_numpy())
        df_3b.to_csv(OUT_TBL / "EXP3B_ONCOKB_DSHARED_STOICHIOMETRY_GEO85.tsv", sep="\t", index=False)

    print("\n=== EXP 3: PRIMARY MUTANT TUMOR -> DRUG LIBRARY REVERSAL SUMMARY ===", flush=True)
    print(df_sum[[
        "benchmark_block", "drug_library", "method", "n_cohorts", "median_AUROC", "mean_AUROC",
        "top5_hit_rate_pct", "top10pct_hit_rate_pct", "wilcoxon_p_vs_0p5", "SCP2000_vs_method_paired_wilcoxon_p"
    ]].to_string(index=False), flush=True)

    print("\n=== EXP 3: REPRESENTATIVE CLINICAL COHORTS ===", flush=True)
    print(df_coh.sort_values("AUROC_SCP2000", ascending=False).head(20)[[
        "drug_library", "cancer_type", "driver_gene", "n_mutant", "AUROC_SCP2000", "AUROC_Classic_mRNA_CMap",
        "AUROC_PROGENy_14", "AUROC_Parent_Protein_F0", "AUROC_Real_MS", "top_matched_positive_drugs_SCP2000"
    ]].to_string(index=False), flush=True)
    print(f"[EXP3 DONE in {time.time()-t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
