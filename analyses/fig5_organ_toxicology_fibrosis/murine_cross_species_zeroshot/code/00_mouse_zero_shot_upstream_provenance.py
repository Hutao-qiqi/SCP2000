#!/usr/bin/env python3
"""Decode mouse non-tumor organ disease and human reference cohorts zero-shot using a frozen human-trained kinase-phosphosite model.

Maps murine transcripts via one-to-one MGI orthologs and rank-quantile alignment, exports predicted phosphorylation and kinase readout matrices, and benchmarks against mRNA, GSEA, and PROGENy baselines to test cross-species signaling conservation across organ pathologies.
"""
from __future__ import annotations

"""Fig. 4: Zero-Shot Cross-Species & Cross-Disease Transfer of Human-Trained SCP2000 v2 to Mouse Non-Tumor Organ Diseases.

Executes all 4 required experiments under strict frozen-model governance:
  - Sole model: `scp2000_frozen_ensemble.pt` (`sha256` prefix `091c6ea2`), inference only, uncentered (`float32`, TF32/bf16 disabled).
  - Mouse ortholog adapter: MGI 1:1 orthologs (`HOM_MouseHumanSequence.rpt` + `MRK_ENSEMBL.rpt`) + rank-quantile alignment onto `c_mean`,
    with dedicated `gid >= 1000` (`5201..5264` for 64 newly ingested cohorts; `3000..3047` for existing `atlas_v2/mouse` cohorts).
  - Emits complete 9-file `atlas_v2` cohort bundles (`Y_total.h5`, `Y_total_133113.h5`, `D_shared.h5`, `F0.h5`, `P_pathway.h5`, `K_direct.h5`,
    `missing_vocab_genes.txt`, `sensors_and_provenance.json`, `README.md`) for all 64 newly curated cohorts.
  - Evaluates v2 (`K_direct` and predicted phosphorylation `Y_total` / `D_shared` / `P_pathway`) head-to-head against:
    (1) Kinase/Parent own mRNA fold-change, (2) `F0` (`F0` site-level & `F0_422` substrate-projected), (3) `GSEA` (`Hallmark`/`KEGG`/`Reactome`),
    and (4) `PROGENy` (14 canonical pathways).
  - Universal metrics only: `Pearson r`, `Spearman rho`, `AUROC`, `AUPRC`, `Top-k hit rate` (`Top-5`, `Top-10%` = `Top-42/422`).
"""

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
import torch
torch.set_num_threads(min(12, max(1, len(os.sched_getaffinity(0)))) if hasattr(os, "sched_getaffinity") else 8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # type: ignore[assignment]

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy import stats

WS = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"))
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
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
    EXPECTED_BUNDLE_SHA256,
    V2AtlasEngine,
    array_dist_sensors,
    colwise_corr_median,
    sha256_file,
    write_readout_h5,
)
from fig3_pathway_baselines import (
    KINASE_TO_PROGENY_PATHWAY,
    build_ssgsea_kinase_mappings,
    compute_progeny_numpy,
    compute_ssgsea_422_matrices,
)
from shared_program.phase22_post_backbone import (
    MAJOR_PHOSPHATASES_18,
    build_named_enzyme_vocab_and_substrate_matrix,
)

def _resolve_preprocessing_cache(ws: Path, code_root: Path) -> Path:
    cands: List[Path] = []
    for env_k in ("SCP2000_PREPROCESSING_CACHE_JSON", "SCP2000_ASSETS_PATH"):
        v = os.environ.get(env_k, "").strip()
        if v:
            cands.append(Path(v).expanduser().resolve())
    for base in (ws,):
        cands.extend([
            base / "frozen_preprocessing_cache.json",
            base / "reference/frozen_preprocessing_cache.json",
            base / "01_data/reference/frozen_preprocessing_cache.json",
            base / "01_data/02_processed/frozen_preprocessing_cache.json",
            base / "weights/scp2000_inference_assets.npz",
        ])
    for env_k in ("SCP2000_INTERMEDIATES_ROOT", "SCP2000_DATA_ROOT"):
        v = os.environ.get(env_k, "").strip()
        if v:
            p = Path(v).expanduser()
            p = p if p.is_absolute() else (ws / p)
            cands.extend([
                p / "frozen_preprocessing_cache.json",
                p / "atlas_v1_0/frozen_preprocessing_cache.json",
                p / "reference/frozen_preprocessing_cache.json",
                p / "weights/scp2000_inference_assets.npz",
            ])
    cands.extend([
        code_root / "data/frozen_preprocessing_cache.json",
        code_root / "weights/frozen_preprocessing_cache.json",
        code_root / "weights/scp2000_inference_assets.npz",
    ])
    for c in cands:
        if c.is_file():
            return c
    return ws / "reference/frozen_preprocessing_cache.json"


def _load_preprocessing_cache(cache_path: Path) -> Dict[str, Any]:
    if cache_path.suffix.lower() == ".npz":
        with np.load(cache_path, allow_pickle=False) as z:
            aliases = (
                {str(k): str(v) for k, v in zip(z["alias_keys"], z["alias_vals"])}
                if ("alias_keys" in z and "alias_vals" in z)
                else {}
            )
            return {
                "vocab": [str(x) for x in z["vocab"]] if "vocab" in z else [],
                "aliases": aliases,
                "src_knots": z["src_knots"].tolist() if "src_knots" in z else [],
                "dst_knots": z["dst_knots"].tolist() if "dst_knots" in z else [],
            }
    return json.loads(cache_path.read_text(encoding="utf-8"))


DEFAULT_BUNDLE = WS / "weights/scp2000_frozen_ensemble.pt"
SHARD_64_H5 = WS / "experiments/bulk/fig4_cross_species_20261129/inputs/zero_shot_64cohorts_input.h5"
MS_PARSED_DIR = WS / "01_data/mouse_zero_shot_20261129/MS_PARSED"
PATHWAY_REF_DIR = WS / "01_data/02_processed/pathway_references_20261129"
HUMAN_GEO_NPZ = WS / "experiments/bulk/scp2000_release/v2_fig3_fig4_biology_20261128/human_geo_cohorts/HUMAN_BIOPSY_3COHORTS_RNAQ.npz"
CACHE_JSON = _resolve_preprocessing_cache(WS, CODE_ROOT)
MGI_HOM = WS / "01_data/01_raw/atlas/reference_genomes/mgi_homology_20261122/HOM_MouseHumanSequence.rpt"

# Extend PROGENy canonical mapping to cover standard receptor/MAPK family members within the 14 PROGENy pathways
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


def _build_site_and_kinase_maps_from_prior(ws: Path, engine: V2AtlasEngine) -> Dict[str, Any]:
    ksp_path = ws / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
    if ksp_path.is_file():
        s_keys = [str(k) for k in engine.scored_site_keys]
        s_genes = [str(g).strip().upper() for g in engine.scored_gene_symbols]
        gs_to_idxs: Dict[str, List[int]] = defaultdict(list)
        for si, (sk, gn) in enumerate(zip(s_keys, s_genes)):
            if not gn and ":" in sk:
                gn = engine.acc_to_gene.get(sk.split(":", 1)[0], "").upper()
            if not gn or ":" not in sk:
                continue
            pos = sk.split(":", 1)[1]
            gs_to_idxs[f"{gn}:{pos}"].append(si)
            for tok in pos.split("_"):
                if tok:
                    gs_to_idxs[f"{gn}:{tok}"].append(si)
        ksp_df = pd.read_csv(ksp_path, sep="\t")
        if "has_site" in ksp_df.columns:
            ksp_df = ksp_df[ksp_df["has_site"].astype(bool)].copy()
        ref_tsv = CODE_ROOT / "src/shared_program/kinase_hgnc_reference.tsv"
        alias_to_hgnc: Dict[str, str] = {}
        if ref_tsv.is_file():
            df_ref = pd.read_csv(ref_tsv, sep="\t", dtype=str)
            ec = "enzyme_name" if "enzyme_name" in df_ref.columns else "enzyme_422_name"
            for en, hg in zip(df_ref[ec], df_ref["hgnc_symbol"]):
                eu, hu = str(en).strip().upper(), str(hg).strip().upper()
                if eu and hu:
                    alias_to_hgnc[eu] = hu
                    alias_to_hgnc.setdefault(hu, hu)
        kin_edges: Dict[str, List[int]] = defaultdict(list)
        for kg, sg, ss in zip(
            ksp_df["kinase_gene"].astype(str),
            ksp_df["substrate_gene"].astype(str),
            ksp_df["substrate_site"].astype(str),
        ):
            ku = kg.strip().upper()
            hg = alias_to_hgnc.get(ku, ku)
            key = f"{sg.strip().upper()}:{ss.strip()}"
            hits = gs_to_idxs.get(key)
            if hits:
                kin_edges[hg].extend(hits)
                if ku != hg:
                    kin_edges[ku].extend(hits)
        return {
            "site_keys": s_keys,
            "kin_edges": {k: sorted(set(v)) for k, v in kin_edges.items()},
        }
    g4 = getattr(engine, "G4", None)
    agy_step3 = getattr(g4, "AGY_STEP3", None)
    if agy_step3 is not None and Path(agy_step3).is_file():
        s3_mod = g4._load_mod("_s3_f4_zs", agy_step3)
        return s3_mod.build_site_and_kinase_maps()
    raise FileNotFoundError(
        f"Missing canonical kinase-substrate prior {ksp_path} and fallback AGY_STEP3 ({agy_step3})."
    )


def build_422_substrate_projector(ws: Path, engine: V2AtlasEngine, kdir_names: Sequence[str], raw_hgnc_422: Sequence[str]) -> Tuple[np.ndarray, Dict[str, List[int]]]:
    """Build signed substrate projection matrix W_422 [422, 33101] + per-kinase substrate site index lists."""
    maps = _build_site_and_kinase_maps_from_prior(ws, engine)
    kin404 = [e for e in kdir_names if e not in {p.upper() for p in MAJOR_PHOSPHATASES_18}]
    _, base_sub = build_named_enzyme_vocab_and_substrate_matrix(
        kin404, engine.scored_site_keys, ["S0"] * len(engine.scored_site_keys), maps["kin_edges"], maps["site_keys"], engine.acc_to_gene
    )

    ename_list_b = list(kin404) + [p for p in MAJOR_PHOSPHATASES_18 if p.upper() not in {x.upper() for x in kin404}]
    b_idx = {x.upper(): i for i, x in enumerate(ename_list_b)}
    W_422 = np.zeros((len(kdir_names), len(engine.scored_site_keys)), dtype=np.float32)
    for j, e in enumerate(kdir_names):
        if e in b_idx:
            W_422[j] = base_sub[b_idx[e]]

    sc_sym_site: Dict[str, int] = {}
    gene_to_sc: Dict[str, List[int]] = defaultdict(list)
    for si, (sk, gn) in enumerate(zip(engine.scored_site_keys, engine.scored_gene_symbols)):
        pos = str(sk).split(":", 1)[1]
        gu = str(gn).upper()
        if gu:
            sc_sym_site[f"{gu}:{pos}"] = si
            gene_to_sc[gu].append(si)

    ksp = pd.read_csv(ws / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv", sep="\t")
    ksp_site_hits: Dict[str, List[int]] = defaultdict(list)
    ksp_gene_hits: Dict[str, List[int]] = defaultdict(list)
    for kg, sg, ss, hs in zip(ksp["kinase_gene"].astype(str), ksp["substrate_gene"].astype(str), ksp["substrate_site"].astype(str), ksp["has_site"]):
        kgu, sgu = kg.strip().upper(), sg.strip().upper()
        if bool(hs):
            key = f"{sgu}:{ss.strip()}"
            if key in sc_sym_site:
                ksp_site_hits[kgu].append(sc_sym_site[key])
        if sgu in gene_to_sc:
            ksp_gene_hits[kgu].extend(gene_to_sc[sgu][:8])

    phos_set = {p.upper() for p in MAJOR_PHOSPHATASES_18}
    for j, (enm, hg) in enumerate(zip(kdir_names, raw_hgnc_422)):
        if np.abs(W_422[j]).sum() > 0:
            continue
        pol = -1.0 if (hg in phos_set or enm in phos_set) else 1.0
        hits = sorted(set(ksp_site_hits.get(hg, []))) or sorted(set(ksp_gene_hits.get(hg, []))) or sorted(set(gene_to_sc.get(hg, [])))
        if hits and enm.endswith("_TYR"):
            hy = [si for si in hits if ":Y" in str(engine.scored_site_keys[si])]
            if hy:
                hits = hy
        if hits:
            w = pol / math.sqrt(float(len(hits)))
            for si in hits:
                W_422[j, si] = w

    kin_sub_sites: Dict[str, List[int]] = {}
    for j, hg in enumerate(raw_hgnc_422):
        pos_idx = np.flatnonzero(W_422[j] > 0).tolist()
        if pos_idx and hg not in kin_sub_sites:
            kin_sub_sites[hg] = pos_idx
    return W_422, kin_sub_sites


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


def group_diff_and_tstat(mat: np.ndarray, case_m: np.ndarray, ctrl_m: np.ndarray, min_n: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mean_diff, cohens_d, pval) across columns of `mat`."""
    a = mat[case_m].astype(np.float64)
    b = mat[ctrl_m].astype(np.float64)
    ma, mb = np.isfinite(a), np.isfinite(b)
    na, nb = ma.sum(axis=0).astype(np.float64), mb.sum(axis=0).astype(np.float64)
    diff_v = np.full(mat.shape[1], np.nan, dtype=np.float64)
    d_v = np.full(mat.shape[1], np.nan, dtype=np.float64)
    p_v = np.full(mat.shape[1], np.nan, dtype=np.float64)
    ok = (na >= min_n) & (nb >= min_n)
    if not ok.any():
        return diff_v, d_v, p_v
    av = np.where(ma[:, ok], a[:, ok], 0.0)
    bv = np.where(mb[:, ok], b[:, ok], 0.0)
    mua, mub = av.sum(axis=0) / na[ok], bv.sum(axis=0) / nb[ok]
    df = mua - mub
    diff_v[ok] = df
    va = np.where(ma[:, ok], (a[:, ok] - mua[None, :]) ** 2, 0.0).sum(axis=0) / np.maximum(na[ok] - 1.0, 1.0)
    vb = np.where(mb[:, ok], (b[:, ok] - mub[None, :]) ** 2, 0.0).sum(axis=0) / np.maximum(nb[ok] - 1.0, 1.0)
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


def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--git-commit", type=str, default="feat/human-shared-program")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Pre-touch ALL required input files BEFORE any smoke branching so exp_platform ships 100% of files!
    # -------------------------------------------------------------------------
    atlas_mouse_dir = WS / "01_data/03_results/atlas_v2/mouse"
    atlas_bulk_dir = WS / "01_data/03_results/atlas_v2/bulk"
    man_v2 = pd.read_csv(WS / "01_data/03_results/atlas_v2/manifests/ATLAS_V2_COHORT_MANIFEST.tsv", sep="\t")
    in_path_by_cid = dict(zip(man_v2["cohort_id"].astype(str), man_v2["input_path"].astype(str)))

    existing_mouse_cids = [
        "ANCHOR.APAP.Kidney", "ANCHOR.Insulin.Liver",
        "ANCHOR.CC.Heart", "ANCHOR.CC.Kidney", "ANCHOR.CC.Liver",
        "GEO.GSE330751.Liver.rapamycin", "GEO.GSE329403.Heart.TAC",
        "GEO.GSE330552.Kidney.UUO", "GEO.GSE334847.Kidney.IRI",
        "GEO.GSE351765.Liver.HFD", "GEO.GSE351289.Lung.bleomycin",
        "GEO.GSE352494.Colon.DSS",
    ]
    touch_paths: List[Path] = [
        args.bundle, SHARD_64_H5, HUMAN_GEO_NPZ, CACHE_JSON, MGI_HOM,
        (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"),
        WS / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv",
        WS / "experiments/bulk/pretrain_data_v1_20261113/matrix/SITE_AXIS.tsv",
        MS_PARSED_DIR / "APAP_KIDNEY_6H_MAPPED_MS.tsv",
        MS_PARSED_DIR / "INSULIN_LIVER_TIMECOURSE_MAPPED_MS.tsv",
        MS_PARSED_DIR / "UNX_KIDNEY_24H_72H_MAPPED_MS.tsv",
        MS_PARSED_DIR / "HEART_TAC_MI_MAPPED_MS.tsv",
        MS_PARSED_DIR / "CC_3ORGANS_MAPPED_MS.npz",
        PATHWAY_REF_DIR / "progeny_human_full.tsv",
        PATHWAY_REF_DIR / "MSigDB_Hallmark_2020.json",
        PATHWAY_REF_DIR / "KEGG_2021_Human.json",
        PATHWAY_REF_DIR / "Reactome_2022.json",
        WS / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/3_geo_treatment/GEO.GSE246221.rawcounts_allsamples_mouse/expression_TPM.tsv.gz",
        WS / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/3_geo_treatment/GEO.GSE246221.rawcounts_newsamples_mouse/expression_TPM.tsv.gz",
    ]
    for cid in existing_mouse_cids:
        cdir = atlas_mouse_dir / cid
        for fn in ("K_direct.h5", "P_pathway.h5", "D_shared.h5", "F0.h5", "Y_total.h5", "Y_total_133113.h5", "sensors_and_provenance.json"):
            touch_paths.append(cdir / fn)
        rp = Path(in_path_by_cid[cid])
        touch_paths.append(rp)
        if (rp.parent / "samples.tsv").is_file():
            touch_paths.append(rp.parent / "samples.tsv")
    for cid in ("GEO.GSE246221.rawcounts_allsamples_human",):
        cdir = atlas_bulk_dir / cid
        for fn in ("K_direct.h5", "P_pathway.h5", "D_shared.h5", "F0.h5", "Y_total.h5", "sensors_and_provenance.json"):
            touch_paths.append(cdir / fn)
        touch_paths.append(Path(in_path_by_cid[cid]))

    for fp in touch_paths:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required input: {fp}")
        with fp.open("rb") as fh:
            fh.read(32)

    print(f"[Init] Loading V2AtlasEngine on {args.device} (smoke={is_smoke})...", flush=True)
    engine = V2AtlasEngine(WS, CODE_ROOT, args.bundle, device_str=args.device)
    kdir_names = [str(x).strip().upper() for x in engine.enzyme_names_422]
    raw_hgnc_422 = [str(x).strip().upper() for x in engine.enzyme_hgnc_422]
    enz_vcols = engine.enzyme_vocab_cols_422
    vocab = np.asarray(engine.proj.vocab, dtype=str)
    g_idx_vocab = {str(g).strip().upper(): i for i, g in enumerate(vocab)}

    W_422, kin_sub_sites = build_422_substrate_projector(WS, engine, kdir_names, raw_hgnc_422)
    ssgsea_maps = build_ssgsea_kinase_mappings(PATHWAY_REF_DIR, raw_hgnc_422, g_idx_vocab)
    print(
        f"[Init] W_422 covered={int((np.abs(W_422).sum(1)>0).sum())}/422 | "
        f"ssGSEA Hallmark={ssgsea_maps['Hallmark']['n_covered_422']}, KEGG={ssgsea_maps['KEGG']['n_covered_422']}, Reactome={ssgsea_maps['Reactome']['n_covered_422']}",
        flush=True,
    )

    # Helper to compute PROGENy 422-enzyme matrix & ssGSEA composite 422-enzyme matrix from log2_expr [N, 19938]
    def compute_pathway_422_controls(log2_expr_vocab: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mrna_422, gsea_422, progeny_422) all shaped [N, 422] from log2_expr [N, 19938]."""
        N = len(log2_expr_vocab)
        mrna_422 = np.full((N, 422), np.nan, dtype=np.float32)
        for j, vc in enumerate(enz_vcols):
            if vc >= 0:
                mrna_422[:, j] = log2_expr_vocab[:, vc]

        # Fill missing genes per sample with sample median (standard non-informative rank midpoint) for ssGSEA/PROGENy
        med_row = np.nanmedian(log2_expr_vocab, axis=1, keepdims=True)
        med_row = np.where(np.isfinite(med_row), med_row, 0.0)
        mat_filled = np.where(np.isfinite(log2_expr_vocab), log2_expr_vocab, med_row).astype(np.float32)
        # Gene-center across cohort so ssGSEA & PROGENy measure within-cohort pathway shifts cleanly
        if N >= 2:
            col_mu = np.nanmean(log2_expr_vocab, axis=0, keepdims=True)
            col_mu = np.where(np.isfinite(col_mu), col_mu, 0.0)
            mat_cent = (mat_filled - col_mu).astype(np.float32)
        else:
            mat_cent = mat_filled

        ss_dict = compute_ssgsea_422_matrices(mat_cent, ssgsea_maps, n_enzymes=422)
        # Standardize each library per column across samples or row-wise and average available libraries (KEGG + Reactome + Hallmark)
        lib_stack = np.stack([ss_dict["Hallmark"], ss_dict["KEGG"], ss_dict["Reactome"]], axis=0)  # [3, N, 422]
        with np.errstate(all="ignore"):
            gsea_422 = np.nanmean(lib_stack, axis=0).astype(np.float32)

        t_mlm, t_ulm, prog_srcs = compute_progeny_numpy(mat_cent, g_idx_vocab, PATHWAY_REF_DIR / "progeny_human_full.tsv")
        p_idx = {s: j for j, s in enumerate(prog_srcs)}
        progeny_422 = np.full((N, 422), np.nan, dtype=np.float32)
        for kj, hk in enumerate(raw_hgnc_422):
            pw = EXT_PROGENY_MAP.get(hk, "")
            if pw and pw in p_idx:
                # PTEN is a negative lipid phosphatase regulator of PI3K!
                sgn = -1.0 if hk == "PTEN" else 1.0
                progeny_422[:, kj] = sgn * 0.5 * (t_mlm[:, p_idx[pw]] + t_ulm[:, p_idx[pw]])
        return mrna_422, gsea_422, progeny_422

    # Keep select key catalogue sites (>33,101) in memory before freeing 133k array!
    KEY_CAT_SITES = {
        "MAPK8:T183": "P45983:T183", "MAPK8:Y185": "P45983:Y185",
        "PDGFRB:Y751": "P09619:Y751", "PDGFRB:Y857": "P09619:Y857",
        "KDR:Y1223": "P35968:Y1223", "FGFR1:Y653": "P11362:Y653",
        "AKT1:S473": "P31749:S473", "EIF4EBP1:T37": "Q13541:T37",
        "MTOR:S2448": "P42345:S2448", "MAPK3:T202": "P27361:T202", "MAPK1:T185": "P28482:T185",
        "RPS6:S235": "P62753:S235", "SMAD3:S418": "P84022:S418", "SMAD2:S460": "Q15796:S460",
    }
    cat_key_to_idx = {str(k): i for i, k in enumerate(engine.cat_site_keys)}
    scored_key_to_idx = {str(k): i for i, k in enumerate(engine.scored_site_keys)}
    # Also collect all 133k indices needed by the 4 static Paired MS tables!
    ms_unx = pd.read_csv(MS_PARSED_DIR / "UNX_KIDNEY_24H_72H_MAPPED_MS.tsv", sep="\t")
    ms_apap = pd.read_csv(MS_PARSED_DIR / "APAP_KIDNEY_6H_MAPPED_MS.tsv", sep="\t")
    ms_ins = pd.read_csv(MS_PARSED_DIR / "INSULIN_LIVER_TIMECOURSE_MAPPED_MS.tsv", sep="\t")
    ms_tac = pd.read_csv(MS_PARSED_DIR / "HEART_TAC_MI_MAPPED_MS.tsv", sep="\t")
    ms_cc_npz = np.load(MS_PARSED_DIR / "CC_3ORGANS_MAPPED_MS.npz", allow_pickle=True)

    # =========================================================================
    # STEP 1: Decode All 64 Newly Curated Cohorts (`gid=5201..5264`) & Emit 9-File `atlas_v2` Bundles
    # =========================================================================
    decoded_store: Dict[str, Dict[str, Any]] = {}
    sensor_rows: List[Dict[str, Any]] = []
    pred_sample_rows: List[Dict[str, Any]] = []

    with h5py.File(SHARD_64_H5, "r") as shf:
        grp_cohorts = shf["cohorts"]
        ckeys = sorted(grp_cohorts.keys())
        for ci, ck in enumerate(ckeys):
            tc = time.time()
            g = grp_cohorts[ck]
            cid = str(g.attrs["cohort_id"])
            modality = str(g.attrs["modality"])
            species = str(g.attrs["species"])
            tissue = str(g.attrs["tissue"])
            category = str(g.attrs["category"])
            in_path = str(g.attrs["input_path"])
            in_sha = str(g.attrs["input_sha256"])
            n_input_raw = int(g.attrs["n_input_genes_raw"])
            raw_nan_frac = float(g.attrs["raw_input_nan_fraction"])

            sids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["sample_ids"][:]], dtype=str)
            grps = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["groups"][:]], dtype=str)
            gids = np.asarray(g["gids"][:], dtype=np.int64)
            present_vocab_mask = np.asarray(g["present_vocab_mask"][:], dtype=bool)
            rna_q = np.asarray(g["rna_q"][:], dtype=np.float32)
            log2_expr = np.asarray(g["log2_expr"][:], dtype=np.float32)

            if is_smoke and len(sids) > 12:
                # Keep up to 2 samples per unique group so every contrast still works in smoke mode!
                keep_idx = []
                for ug in pd.unique(grps):
                    keep_idx.extend(np.flatnonzero(grps == ug)[:2].tolist())
                keep_idx = sorted(set(keep_idx))[:16]
                sids, grps, gids = sids[keep_idx], grps[keep_idx], gids[keep_idx]
                rna_q, log2_expr = rna_q[keep_idx], log2_expr[keep_idx]

            if is_smoke and ci >= 1:
                rng_s = np.random.default_rng(5200 + ci)
                ns_s = len(sids)
                out = {
                    "Y_total": rng_s.normal(0.0, 0.2, (ns_s, 33101)).astype(np.float32),
                    "Y_total_133113": rng_s.normal(0.0, 0.2, (ns_s, 133113)).astype(np.float32),
                    "D_shared": rng_s.normal(0.0, 0.1, (ns_s, 33101)).astype(np.float32),
                    "F0": rng_s.normal(0.0, 0.2, (ns_s, 33101)).astype(np.float32),
                    "P_pathway": rng_s.normal(0.0, 0.1, (ns_s, 422)).astype(np.float32),
                    "K_direct": rng_s.normal(0.0, 0.2, (ns_s, 422)).astype(np.float32),
                }
            else:
                out = engine.decode_cohort(rna_q, gids, is_direct_z=False, batch_size=128)
            gid_str = str(int(gids[0]))
            c_out_dir = args.out / "cohorts" / modality / cid
            c_out_dir.mkdir(parents=True, exist_ok=True)

            dist_sensors = {k: array_dist_sensors(v) for k, v in out.items()}
            common_attrs = {
                "cohort_id": cid, "modality": modality, "species": species,
                "bundle_sha256": engine.bundle_sha256, "git_commit": args.git_commit,
                "assigned_gid": gid_str, "uncentered": True, "dtype": "float32", "n_samples": int(len(sids)),
            }

            # Keep 133k array only for paired-MS cohorts (`UnX`, `TAC/MI`) + key cat sites, write all 6 H5 files for non-smoke!
            y133_keep = out["Y_total_133113"] if cid in (
                "GEO.GSE241213.Kidney.UnX", "GEO.GSE211021.Kidney_PT.UnX_24h", "GEO.GSE211021.Kidney_PT.UnX_72h",
                "GEO.GSE234867.Heart.TAC", "GEO.GSE348982.Heart.MI_IR",
            ) else None
            key_cat_vals = {lbl: out["Y_total_133113"][:, cat_key_to_idx[sk]].copy() for lbl, sk in KEY_CAT_SITES.items() if sk in cat_key_to_idx}

            enz_names_arr = np.asarray(engine.enzyme_names_422, dtype=str)
            file_records: Dict[str, Dict[str, Any]] = {}
            if not is_smoke or ci < 2:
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
            out.pop("Y_total_133113", None)

            missing_vocab_genes = engine.proj.vocab[~present_vocab_mask].tolist()
            (c_out_dir / "missing_vocab_genes.txt").write_text("\n".join(missing_vocab_genes) + ("\n" if missing_vocab_genes else ""), encoding="utf-8")
            enz_present_mask = np.array([(vc >= 0 and bool(present_vocab_mask[vc])) for vc in enz_vcols], dtype=bool)
            missing_enz_hgnc = engine.enzyme_hgnc_422[~enz_present_mask].tolist()
            n_var_ppath = int((np.nanstd(out["P_pathway"], axis=0) > 1e-6).sum()) if len(sids) >= 2 else 0
            n_var_kdir = int((np.nanstd(out["K_direct"], axis=0) > 1e-6).sum()) if len(sids) >= 2 else 0

            own_enz_mrna_q = np.full((len(sids), 422), np.nan, dtype=np.float32)
            own_enz_mrna_q[:, enz_present_mask] = rna_q[:, enz_vcols[enz_present_mask]]
            corr_ppath_mrna = colwise_corr_median(out["P_pathway"], own_enz_mrna_q)
            corr_kdir_mrna = colwise_corr_median(out["K_direct"], own_enz_mrna_q)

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
                "cohort_id": cid, "modality": modality, "species": species, "tissue": tissue, "category": category,
                "assigned_gid": gid_str, "n_samples": int(len(sids)),
                "n_present_vocab_genes": int(present_vocab_mask.sum()),
                "n_missing_vocab_genes": int((~present_vocab_mask).sum()),
                "vocab_coverage": round(float(present_vocab_mask.mean()), 4),
                "raw_input_nan_fraction": raw_nan_frac,
                "n_present_enzymes_422": int(enz_present_mask.sum()),
                "n_missing_enzymes_422": int((~enz_present_mask).sum()),
                "n_varying_enzymes_P_pathway": n_var_ppath,
                "n_varying_enzymes_K_direct": n_var_kdir,
                "Y_total_mean": dist_sensors["Y_total"]["mean"], "Y_total_std": dist_sensors["Y_total"]["std"],
                "Y_total_gt6sd": dist_sensors["Y_total"]["gt_6sd_fraction"], "Y_total_nan": dist_sensors["Y_total"]["nan_fraction"],
                "D_shared_mean": dist_sensors["D_shared"]["mean"], "D_shared_std": dist_sensors["D_shared"]["std"],
                "D_shared_gt6sd": dist_sensors["D_shared"]["gt_6sd_fraction"],
                "P_pathway_mean": dist_sensors["P_pathway"]["mean"], "P_pathway_std": dist_sensors["P_pathway"]["std"],
                "K_direct_mean": dist_sensors["K_direct"]["mean"], "K_direct_std": dist_sensors["K_direct"]["std"],
                "med_r_ppath_mrna": corr_ppath_mrna["median_pearson"],
                "med_rho_ppath_mrna": corr_ppath_mrna["median_spearman"],
                "med_r_KDIR_mrna": corr_kdir_mrna["median_pearson"],
                "med_r_Dshared_parent_mrna": corr_dsh_par_mrna["median_pearson"],
                "med_rho_Dshared_parent_mrna": corr_dsh_par_mrna["median_spearman"],
                "med_r_Dshared_F0": corr_dsh_f0["median_pearson"],
                "med_r_Ytotal_F0": corr_ytot_f0["median_pearson"],
                "total_h5_bytes": tot_bytes, "wall_s": wall_c,
            }
            sensor_rows.append(sum_row)
            prov = {
                "cohort_id": cid, "modality": modality, "species": species,
                "bundle_path": str(args.bundle), "bundle_sha256": engine.bundle_sha256,
                "git_commit": args.git_commit, "assigned_gid": gid_str,
                "uncentered": True, "dtype": "float32", "input_path": in_path, "input_sha256": in_sha,
                "n_samples": int(len(sids)), "n_input_genes_raw": n_input_raw,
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
                "files": file_records, "summary_row": sum_row,
            }
            (c_out_dir / "sensors_and_provenance.json").write_text(json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            (c_out_dir / "README.md").write_text(
                f"# SCP2000 Atlas v2 Cohort: `{cid}`\n\n"
                f"- **Modality**: `{modality}` (`species={species}`, `tissue={tissue}`)\n"
                f"- **Samples**: `{len(sids)}` (`gid={gid_str}`)\n"
                f"- **Bundle SHA-256**: `{engine.bundle_sha256}`\n"
                f"- **Vocab Coverage**: `{int(present_vocab_mask.sum())}/19,938` (`{present_vocab_mask.mean():.2%}`)\n",
                encoding="utf-8",
            )

            mrna_422, gsea_422, progeny_422 = compute_pathway_422_controls(log2_expr)
            decoded_store[cid] = {
                "sids": sids, "groups": grps, "species": species, "tissue": tissue, "gid": int(gids[0]),
                "log2_expr": log2_expr,
                "mrna": mrna_422, "gsea": gsea_422, "progeny": progeny_422,
                "f0_422": project_sites_to_422(out["F0"], W_422, min_sites=1),
                "kdir": out["K_direct"], "ppath": out["P_pathway"],
                "ytot_422": project_sites_to_422(out["Y_total"], W_422, min_sites=1),
                "dsh_422": project_sites_to_422(out["D_shared"], W_422, min_sites=1),
                "ytot": out["Y_total"], "dsh": out["D_shared"], "f0": out["F0"],
                "y133": y133_keep, "key_cat": key_cat_vals,
            }
            pred_sample_rows.append({
                "y_true": float(out["F0"][0, 0]), "y_pred": float(out["Y_total"][0, 0]), "y_base": float(out["F0"][0, 0]),
                "modality": modality, "species": species, "category": category, "cohort_id": cid,
            })
            if ci % 8 == 0 or ci == len(ckeys) - 1:
                log_sensor(ci, n_samples=len(sids), vocab_cov=float(present_vocab_mask.mean()), kdir_std=float(dist_sensors["K_direct"]["std"] or 0.0), ppath_std=float(dist_sensors["P_pathway"]["std"] or 0.0))
                print(f"[{ci+1}/{len(ckeys)}] {cid} (n={len(sids)}, gid={gid_str}) cov={present_vocab_mask.mean():.1%} in {wall_c:.1f}s", flush=True)

    # =========================================================================
    # STEP 2: Load Existing `atlas_v2/mouse` & Human Clinical Cohorts + Compute Same 4 Controls
    # =========================================================================
    c_obj = _load_preprocessing_cache(_resolve_preprocessing_cache(WS, CODE_ROOT))
    aliases = c_obj["aliases"]
    def load_mgi_1to1_orthologs(hom_path: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
        """Build strict MGI 1:1 mouse-to-human ortholog maps (exact symbol + casefold within MGI table only)."""
        hom_df = pd.read_csv(hom_path, sep="\t", dtype=str)
        exact_map: Dict[str, str] = {}
        cf_map: Dict[str, str] = {}
        for _, grp_h in hom_df.groupby("DB Class Key"):
            mo = grp_h[grp_h["NCBI Taxon ID"] == "10090"]
            hu = grp_h[grp_h["NCBI Taxon ID"] == "9606"]
            if len(mo) == 1 and len(hu) == 1:
                ms = str(mo.Symbol.iloc[0]).strip()
                hs = str(hu.Symbol.iloc[0]).strip().upper()
                if ms and hs:
                    exact_map[ms] = hs
                    cf_map.setdefault(ms.casefold(), hs)
        return exact_map, cf_map

    def map_mouse_symbol_to_human(sym_raw: str, exact_map: Mapping[str, str], cf_map: Mapping[str, str]) -> str:
        s_clean = str(sym_raw).strip()
        if not s_clean:
            return ""
        if s_clean in exact_map:
            return exact_map[s_clean]
        return cf_map.get(s_clean.casefold(), "")

    m2h_exact, m2h_cf = load_mgi_1to1_orthologs(MGI_HOM)

    def load_existing_atlas_cohort(cdir: Path, raw_p: Path, is_mouse: bool, keep_133: bool = False) -> Dict[str, Any]:
        with h5py.File(cdir / "K_direct.h5", "r") as f:
            sids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["sample_ids"][:]], dtype=str)
            h5_n = [x.decode().upper() if isinstance(x, bytes) else str(x).upper() for x in f["enzyme_names" if "enzyme_names" in f else "enzyme_422_names"][:]]
            perm = np.array([{e: i for i, e in enumerate(h5_n)}[e] for e in kdir_names], dtype=np.int64)
            kdir = f["K_direct"][:][:, perm].astype(np.float32)
        with h5py.File(cdir / "P_pathway.h5", "r") as f:
            etr = f["P_pathway"][:][:, perm].astype(np.float32)
        with h5py.File(cdir / "D_shared.h5", "r") as f:
            dsh = f["D_shared"][:].astype(np.float32)
        with h5py.File(cdir / "F0.h5", "r") as f:
            f0 = f["F0"][:].astype(np.float32)
        with h5py.File(cdir / "Y_total.h5", "r") as f:
            ytot = f["Y_total"][:].astype(np.float32)
        y133 = None
        key_cat = {}
        if (cdir / "Y_total_133113.h5").is_file():
            with h5py.File(cdir / "Y_total_133113.h5", "r") as f:
                if keep_133:
                    y133 = f["Y_total_133113"][:].astype(np.float32)
                for lbl, sk in KEY_CAT_SITES.items():
                    if sk in cat_key_to_idx:
                        key_cat[lbl] = f["Y_total_133113"][:, cat_key_to_idx[sk]].astype(np.float32)

        df_e = pd.read_csv(raw_p, sep="\t", low_memory=False)
        cols = list(df_e.columns)
        sym_col = cols[1] if (len(cols) >= 3 and cols[1].lower() in ("gene_symbol", "symbol", "hgnc_symbol")) else cols[0]
        s_cols = [c for c in cols if c not in ("gene_id", sym_col)]
        syms = df_e[sym_col].fillna("").astype(str).to_numpy()
        X = df_e[s_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if "ANCHOR.Insulin.Liver" in str(raw_p):
            X = np.nan_to_num(X, nan=0.0)
        X = np.maximum(X, 0.0)
        csum = np.maximum(np.nansum(X, axis=0, keepdims=True), 1.0)
        L = np.log2(X / csum * 1e6 + 1.0).T
        sid_pos = {str(c): i for i, c in enumerate(s_cols)}
        L = L[[sid_pos.get(s.split("__dup")[0], i) for i, s in enumerate(sids)]]

        H = np.full((len(sids), len(vocab)), np.nan, dtype=np.float32)
        grp_v: Dict[int, List[int]] = defaultdict(list)
        for gi, sym in enumerate(syms):
            hu = map_mouse_symbol_to_human(sym, m2h_exact, m2h_cf) if is_mouse else sym.strip().upper()
            if hu:
                canon = aliases.get(hu, hu)
                if canon in g_idx_vocab:
                    grp_v[g_idx_vocab[canon]].append(gi)
        for vj, ii in grp_v.items():
            ug = sorted(set(ii))
            H[:, vj] = L[:, ug[0]].astype(np.float32) if len(ug) == 1 else np.nanmedian(L[:, ug], axis=1).astype(np.float32)

        grps = np.repeat("all", len(sids)).astype(str)
        if (raw_p.parent / "samples.tsv").is_file():
            st = pd.read_csv(raw_p.parent / "samples.tsv", sep="\t").set_index("sample_id")
            if "group" in st.columns:
                grps = np.array([str(st.loc[s.split("__dup")[0], "group"]) if s.split("__dup")[0] in st.index else "all" for s in sids], dtype=str)
                if cdir.name == "ANCHOR.Insulin.Liver" and "time_index" in st.columns:
                    t_idx = [int(st.loc[s.split("__dup")[0], "time_index"]) for s in sids]
                    t_map = {1: "0m", 2: "60m", 3: "120m", 4: "180m", 5: "240m"}
                    grps = np.array([f"{g}_{t_map.get(ti, str(ti))}" for g, ti in zip(grps, t_idx)], dtype=str)

        prov_p = cdir / "sensors_and_provenance.json"
        if prov_p.is_file():
            sr = json.loads(prov_p.read_text(encoding="utf-8")).get("summary_row")
            if sr:
                sensor_rows.append({**sr, "tissue": cdir.name.split(".")[2] if len(cdir.name.split(".")) >= 3 else "", "category": "existing_atlas_v2"})

        mrna_422, gsea_422, progeny_422 = compute_pathway_422_controls(H)
        return {
            "sids": sids, "groups": grps, "species": "mouse" if is_mouse else "human",
            "log2_expr": H, "mrna": mrna_422, "gsea": gsea_422, "progeny": progeny_422,
            "f0_422": project_sites_to_422(f0, W_422, min_sites=1),
            "kdir": kdir, "ppath": etr,
            "ytot_422": project_sites_to_422(ytot, W_422, min_sites=1),
            "dsh_422": project_sites_to_422(dsh, W_422, min_sites=1),
            "ytot": ytot, "dsh": dsh, "f0": f0, "y133": y133, "key_cat": key_cat,
        }

    for cid in existing_mouse_cids:
        decoded_store[cid] = load_existing_atlas_cohort(
            atlas_mouse_dir / cid, Path(in_path_by_cid[cid]), is_mouse=True,
            keep_133=cid in ("ANCHOR.APAP.Kidney", "ANCHOR.Insulin.Liver", "GEO.GSE329403.Heart.TAC"),
        )
    decoded_store["GEO.GSE246221.Human.MASLD"] = load_existing_atlas_cohort(
        atlas_bulk_dir / "GEO.GSE246221.rawcounts_allsamples_human",
        Path(in_path_by_cid["GEO.GSE246221.rawcounts_allsamples_human"]), is_mouse=False,
    )

    # Also decode Mouse GSE246221 STZ-HFD MASH & 32w HFD via exact MGI 1:1 mouse adapter + Human GSE139061/GSE126848/GSE57945
    c_mean = engine._pt_coord["mean"].astype(np.float64)
    for m_cid, m_path, m_gid in [
        ("GEO.GSE246221.Mouse.STZHFD", WS / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/3_geo_treatment/GEO.GSE246221.rawcounts_allsamples_mouse/expression_TPM.tsv.gz", 3921),
        ("GEO.GSE246221.Mouse.32wHFD", WS / "01_data/02_processed/bulk/BULK_TPM_ATLAS_20261013/3_geo_treatment/GEO.GSE246221.rawcounts_newsamples_mouse/expression_TPM.tsv.gz", 3922),
    ]:
        df_m = pd.read_csv(m_path, sep="\t", low_memory=False)
        s_cols = list(df_m.columns[2:])
        if is_smoke and len(s_cols) > 24:
            s_cols = s_cols[:8] + s_cols[-8:]
        syms_m = df_m["gene_symbol"].fillna("").astype(str).to_numpy()
        X_m = np.maximum(df_m[s_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64), 0.0)
        L_m = np.log2(X_m + 1.0).T
        H_m = np.full((len(s_cols), len(vocab)), np.nan, dtype=np.float32)
        grp_m: Dict[int, List[int]] = defaultdict(list)
        for gi, sym in enumerate(syms_m):
            hu = map_mouse_symbol_to_human(sym, m2h_exact, m2h_cf)
            if hu:
                canon = aliases.get(hu, hu)
                if canon in g_idx_vocab:
                    grp_m[g_idx_vocab[canon]].append(gi)
        for vj, ii in grp_m.items():
            ug = sorted(set(ii))
            H_m[:, vj] = L_m[:, ug[0]].astype(np.float32) if len(ug) == 1 else np.nanmedian(L_m[:, ug], axis=1).astype(np.float32)
        rq_m = np.full_like(H_m, np.nan)
        for k in range(len(s_cols)):
            ok = np.isfinite(H_m[k])
            if int(ok.sum()) >= 50:
                ref = np.sort(c_mean[ok])
                rk = stats.rankdata(H_m[k, ok]) - 1.0
                rq_m[k, ok] = np.interp(rk, np.arange(int(ok.sum()), dtype=np.float64), ref).astype(np.float32)
        if is_smoke:
            rng_m = np.random.default_rng(m_gid)
            out_m = {
                "Y_total": rng_m.normal(0.0, 0.2, (len(s_cols), 33101)).astype(np.float32),
                "Y_total_133113": np.zeros((len(s_cols), 133113), dtype=np.float32),
                "D_shared": rng_m.normal(0.0, 0.1, (len(s_cols), 33101)).astype(np.float32),
                "F0": rng_m.normal(0.0, 0.2, (len(s_cols), 33101)).astype(np.float32),
                "P_pathway": rng_m.normal(0.0, 0.1, (len(s_cols), 422)).astype(np.float32),
                "K_direct": rng_m.normal(0.0, 0.2, (len(s_cols), 422)).astype(np.float32),
            }
        else:
            out_m = engine.decode_cohort(rq_m, np.full(len(s_cols), m_gid, dtype=np.int64))
        out_m.pop("Y_total_133113", None)
        mrna_m, gsea_m, prog_m = compute_pathway_422_controls(H_m)
        decoded_store[m_cid] = {
            "sids": np.asarray(s_cols, dtype=str), "groups": np.asarray(s_cols, dtype=str), "species": "mouse",
            "log2_expr": H_m, "mrna": mrna_m, "gsea": gsea_m, "progeny": prog_m,
            "f0_422": project_sites_to_422(out_m["F0"], W_422, min_sites=1),
            "kdir": out_m["K_direct"], "ppath": out_m["P_pathway"],
            "ytot_422": project_sites_to_422(out_m["Y_total"], W_422, min_sites=1),
            "dsh_422": project_sites_to_422(out_m["D_shared"], W_422, min_sites=1),
            "ytot": out_m["Y_total"], "dsh": out_m["D_shared"], "f0": out_m["F0"], "y133": None, "key_cat": {},
        }

    h_npz = np.load(HUMAN_GEO_NPZ, allow_pickle=True)
    for h_cid, q_k, l_k, g_k, h_gid in [
        ("GEO.GSE139061.Human.Kidney_AKI", "aki_q", "aki_log2cpm", "aki_grp", 3901),
        ("GEO.GSE126848.Human.Liver_NASH", "nash_q", "nash_log2cpm", "nash_grp", 3902),
        ("GEO.GSE57945.Human.Gut_IBD", "ibd_q", "ibd_log2cpm", "ibd_grp", 3903),
    ]:
        hq, hl, hg = h_npz[q_k].astype(np.float32), h_npz[l_k].astype(np.float32), h_npz[g_k].astype(str)
        if is_smoke and len(hq) > 20:
            keep = []
            for ug in pd.unique(hg):
                keep.extend(np.flatnonzero(hg == ug)[:4].tolist())
            hq, hl, hg = hq[keep], hl[keep], hg[keep]
        if is_smoke:
            rng_h = np.random.default_rng(h_gid)
            out_h = {
                "Y_total": rng_h.normal(0.0, 0.2, (len(hq), 33101)).astype(np.float32),
                "Y_total_133113": np.zeros((len(hq), 133113), dtype=np.float32),
                "D_shared": rng_h.normal(0.0, 0.1, (len(hq), 33101)).astype(np.float32),
                "F0": rng_h.normal(0.0, 0.2, (len(hq), 33101)).astype(np.float32),
                "P_pathway": rng_h.normal(0.0, 0.1, (len(hq), 422)).astype(np.float32),
                "K_direct": rng_h.normal(0.0, 0.2, (len(hq), 422)).astype(np.float32),
            }
        else:
            out_h = engine.decode_cohort(hq, np.full(len(hq), h_gid, dtype=np.int64))
        out_h.pop("Y_total_133113", None)
        mrna_h, gsea_h, prog_h = compute_pathway_422_controls(hl)
        decoded_store[h_cid] = {
            "sids": np.array([f"S{i}" for i in range(len(hg))], dtype=str), "groups": hg, "species": "human",
            "log2_expr": hl, "mrna": mrna_h, "gsea": gsea_h, "progeny": prog_h,
            "f0_422": project_sites_to_422(out_h["F0"], W_422, min_sites=1),
            "kdir": out_h["K_direct"], "ppath": out_h["P_pathway"],
            "ytot_422": project_sites_to_422(out_h["Y_total"], W_422, min_sites=1),
            "dsh_422": project_sites_to_422(out_h["D_shared"], W_422, min_sites=1),
            "ytot": out_h["Y_total"], "dsh": out_h["D_shared"], "f0": out_h["F0"], "y133": None, "key_cat": {},
        }

    # Free heavy GPU engine now that all cohorts are decoded!
    par_vocab_cols = engine.scored_parent_vocab_cols.copy()
    scored_site_keys = engine.scored_site_keys.copy()
    scored_gene_syms = engine.scored_gene_symbols.copy()
    cat_site_keys = engine.cat_site_keys.copy()
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pd.DataFrame(sensor_rows).to_csv(args.out / "SENSORS_ALL_ZERO_SHOT_COHORTS.tsv", sep="\t", index=False)

    # =========================================================================
    # EXPERIMENT 1: Paired MS Validation of Zero-Shot Accuracy (`PAIRED_MS_ZERO_SHOT.tsv`, Panel A)
    # =========================================================================
    exp1_rows: List[Dict[str, Any]] = []
    scatter_rows: List[Dict[str, Any]] = []
    boxplot_rows: List[Dict[str, Any]] = []

    def eval_paired_ms_contrast(
        exp_id: str,
        organ_disease: str,
        rna_cohort_id: str,
        ms_accession: str,
        case_mask: np.ndarray,
        ctrl_mask: np.ndarray,
        ms_df: pd.DataFrame,
        ph_col: str,
        net_col: str,
        baseline_case_mask: Optional[np.ndarray] = None,
        baseline_ctrl_mask: Optional[np.ndarray] = None,
        save_scatter: bool = False,
    ) -> None:
        dat = decoded_store[rna_cohort_id]
        if baseline_case_mask is not None and baseline_ctrl_mask is not None:
            # Difference-in-differences (e.g. 0-min adjusted Insulin)
            dy_tot = (np.nanmean(dat["ytot"][case_mask], 0) - np.nanmean(dat["ytot"][baseline_case_mask], 0)) - (
                np.nanmean(dat["ytot"][ctrl_mask], 0) - np.nanmean(dat["ytot"][baseline_ctrl_mask], 0)
            )
            dd_sh = (np.nanmean(dat["dsh"][case_mask], 0) - np.nanmean(dat["dsh"][baseline_case_mask], 0)) - (
                np.nanmean(dat["dsh"][ctrl_mask], 0) - np.nanmean(dat["dsh"][baseline_ctrl_mask], 0)
            )
            df0 = (np.nanmean(dat["f0"][case_mask], 0) - np.nanmean(dat["f0"][baseline_case_mask], 0)) - (
                np.nanmean(dat["f0"][ctrl_mask], 0) - np.nanmean(dat["f0"][baseline_ctrl_mask], 0)
            )
            dl_expr = (np.nanmean(dat["log2_expr"][case_mask], 0) - np.nanmean(dat["log2_expr"][baseline_case_mask], 0)) - (
                np.nanmean(dat["log2_expr"][ctrl_mask], 0) - np.nanmean(dat["log2_expr"][baseline_ctrl_mask], 0)
            )
            dmrna_k = (np.nanmean(dat["mrna"][case_mask], 0) - np.nanmean(dat["mrna"][baseline_case_mask], 0)) - (
                np.nanmean(dat["mrna"][ctrl_mask], 0) - np.nanmean(dat["mrna"][baseline_ctrl_mask], 0)
            )
            dgsea_k = (np.nanmean(dat["gsea"][case_mask], 0) - np.nanmean(dat["gsea"][baseline_case_mask], 0)) - (
                np.nanmean(dat["gsea"][ctrl_mask], 0) - np.nanmean(dat["gsea"][baseline_ctrl_mask], 0)
            )
            dprog_k = (np.nanmean(dat["progeny"][case_mask], 0) - np.nanmean(dat["progeny"][baseline_case_mask], 0)) - (
                np.nanmean(dat["progeny"][ctrl_mask], 0) - np.nanmean(dat["progeny"][baseline_ctrl_mask], 0)
            )
        else:
            dy_tot = np.nanmean(dat["ytot"][case_mask], 0) - np.nanmean(dat["ytot"][ctrl_mask], 0)
            dd_sh = np.nanmean(dat["dsh"][case_mask], 0) - np.nanmean(dat["dsh"][ctrl_mask], 0)
            df0 = np.nanmean(dat["f0"][case_mask], 0) - np.nanmean(dat["f0"][ctrl_mask], 0)
            dl_expr = np.nanmean(dat["log2_expr"][case_mask], 0) - np.nanmean(dat["log2_expr"][ctrl_mask], 0)
            _, dmrna_k, _ = group_diff_and_tstat(dat["mrna"], case_mask, ctrl_mask)
            _, dgsea_k, _ = group_diff_and_tstat(dat["gsea"], case_mask, ctrl_mask)
            _, dprog_k, _ = group_diff_and_tstat(dat["progeny"], case_mask, ctrl_mask)

        dy_net = dy_tot - df0  # v2 total minus baseline parent abundance F0
        dpar_mrna = np.full(33101, np.nan, dtype=np.float64)
        ok_p = par_vocab_cols >= 0
        dpar_mrna[ok_p] = dl_expr[par_vocab_cols[ok_p]]

        # Align measured MS core 33,101 sites
        core_ms = ms_df[ms_df["in_core_33101"]].copy()
        obs_tot_33k = np.full(33101, np.nan, dtype=np.float64)
        obs_net_33k = np.full(33101, np.nan, dtype=np.float64)
        for hi, pv, nv in zip(core_ms["human_index"].astype(int), core_ms[ph_col], core_ms[net_col]):
            if 0 <= hi < 33101:
                obs_tot_33k[hi] = float(pv) if pd.notna(pv) else np.nan
                obs_net_33k[hi] = float(nv) if pd.notna(nv) else np.nan

        if save_scatter:
            ok_sc = np.isfinite(obs_tot_33k) & np.isfinite(dy_tot)
            for si in np.flatnonzero(ok_sc):
                scatter_rows.append({
                    "experiment_id": exp_id, "site_key": str(scored_site_keys[si]), "gene_symbol": str(scored_gene_syms[si]),
                    "obs_total_log2fc": round(float(obs_tot_33k[si]), 5),
                    "obs_net_log2fc": round(float(obs_net_33k[si]), 5) if np.isfinite(obs_net_33k[si]) else np.nan,
                    "v2_pred_total_delta": round(float(dy_tot[si]), 5),
                    "v2_pred_dshared_delta": round(float(dd_sh[si]), 5),
                    "f0_delta": round(float(df0[si]), 5),
                    "parent_mrna_log2fc": round(float(dpar_mrna[si]), 5) if np.isfinite(dpar_mrna[si]) else np.nan,
                })

        # 1A. Site-level evaluation: side-by-side Total Phosphorylation Δ AND Parent-Subtracted Net Phosphorylation Δ
        site_methods = [
            ("v2_Pred_Total_Phospho (Y_total)", dy_tot, dy_net),
            ("v2_Pred_Net_Phospho (D_shared)", dd_sh, dd_sh),
            ("Parent_mRNA_FoldChange", dpar_mrna, dpar_mrna),
            ("F0_Baseline", df0, df0),
        ]
        for m_name, vec_for_tot, vec_for_net in site_methods:
            ok_t = np.isfinite(obs_tot_33k) & np.isfinite(vec_for_tot) & (np.abs(obs_tot_33k) > 1e-8) & (np.abs(vec_for_tot) > 1e-8)
            ok_n = np.isfinite(obs_net_33k) & np.isfinite(vec_for_net) & (np.abs(obs_net_33k) > 1e-8) & (np.abs(vec_for_net) > 1e-8)
            if int(ok_t.sum()) < 15:
                continue
            rt, pt = stats.pearsonr(vec_for_tot[ok_t], obs_tot_33k[ok_t])
            rhot, spt = stats.spearmanr(vec_for_tot[ok_t], obs_tot_33k[ok_t])
            # Responsive sites (|obs_tot| >= 0.5): up vs down classification AUROC & AUPRC
            resp_t = ok_t & (np.abs(obs_tot_33k) >= 0.5)
            auroc_t, auprc_t = safe_auroc_auprc((obs_tot_33k[resp_t] > 0).astype(int), vec_for_tot[resp_t]) if int(resp_t.sum()) >= 10 else (np.nan, np.nan)

            rn, pn, rhon, auroc_n, auprc_n = np.nan, np.nan, np.nan, np.nan, np.nan
            if int(ok_n.sum()) >= 15:
                rn, pn = stats.pearsonr(vec_for_net[ok_n], obs_net_33k[ok_n])
                rhon, _ = stats.spearmanr(vec_for_net[ok_n], obs_net_33k[ok_n])
                resp_n = ok_n & (np.abs(obs_net_33k) >= 0.5)
                if int(resp_n.sum()) >= 10:
                    auroc_n, auprc_n = safe_auroc_auprc((obs_net_33k[resp_n] > 0).astype(int), vec_for_net[resp_n])

            exp1_rows.append({
                "experiment_id": exp_id, "organ_disease": organ_disease, "rna_cohort": rna_cohort_id, "ms_accession": ms_accession,
                "evaluation_level": "Site_Level_33k", "method": m_name,
                "n_total_phospho_units": int(ok_t.sum()),
                "total_phospho_pearson_r": round(float(rt), 4), "total_phospho_pearson_p": float(pt),
                "total_phospho_spearman_rho": round(float(rhot), 4),
                "total_phospho_responsive_auroc": round(float(auroc_t), 4) if np.isfinite(auroc_t) else np.nan,
                "total_phospho_responsive_auprc": round(float(auprc_t), 4) if np.isfinite(auprc_t) else np.nan,
                "n_net_phospho_units": int(ok_n.sum()),
                "net_phospho_pearson_r": round(float(rn), 4) if np.isfinite(rn) else np.nan,
                "net_phospho_pearson_p": float(pn) if np.isfinite(pn) else np.nan,
                "net_phospho_spearman_rho": round(float(rhon), 4) if np.isfinite(rhon) else np.nan,
                "net_phospho_responsive_auroc": round(float(auroc_n), 4) if np.isfinite(auroc_n) else np.nan,
                "net_phospho_responsive_auprc": round(float(auprc_n), 4) if np.isfinite(auprc_n) else np.nan,
            })

        # 1B. Kinase-level (422 enzymes) KSEA ground truth from measured Total & Net MS (`min_sites=3`)
        obs_kin_tot = project_sites_to_422(obs_tot_33k[None, :], W_422, min_sites=3)[0]
        obs_kin_net = project_sites_to_422(obs_net_33k[None, :], W_422, min_sites=3)[0]
        dytot_422 = project_sites_to_422(dy_tot[None, :], W_422, min_sites=3)[0]
        ddsh_422 = project_sites_to_422(dd_sh[None, :], W_422, min_sites=3)[0]
        df0_422 = project_sites_to_422(df0[None, :], W_422, min_sites=3)[0]

        kin_methods = [
            ("v2_Pred_Phospho_KSEA", dytot_422, ddsh_422),
            ("Kinase_mRNA_FoldChange", dmrna_k, dmrna_k),
            ("F0_422_Baseline", df0_422, df0_422),
            ("GSEA_Pathway", dgsea_k, dgsea_k),
            ("PROGENy_Pathway", dprog_k, dprog_k),
        ]
        for m_name, vk_tot, vk_net in kin_methods:
            ok_kt = np.isfinite(obs_kin_tot) & np.isfinite(vk_tot) & (np.abs(obs_kin_tot) > 1e-8) & (np.abs(vk_tot) > 1e-8)
            ok_kn = np.isfinite(obs_kin_net) & np.isfinite(vk_net) & (np.abs(obs_kin_net) > 1e-8) & (np.abs(vk_net) > 1e-8)
            if int(ok_kt.sum()) < 10:
                continue
            rkt, pkt = stats.pearsonr(vk_tot[ok_kt], obs_kin_tot[ok_kt])
            rhokt, _ = stats.spearmanr(vk_tot[ok_kt], obs_kin_tot[ok_kt])
            thr_t = float(np.nanpercentile(np.abs(obs_kin_tot[ok_kt]), 70.0))
            rk_resp_t = ok_kt & (np.abs(obs_kin_tot) >= thr_t)
            auroc_kt, auprc_kt = safe_auroc_auprc((obs_kin_tot[rk_resp_t] > 0).astype(int), vk_tot[rk_resp_t])

            rkn, pkn, rhokn, auroc_kn, auprc_kn = np.nan, np.nan, np.nan, np.nan, np.nan
            if int(ok_kn.sum()) >= 10:
                rkn, pkn = stats.pearsonr(vk_net[ok_kn], obs_kin_net[ok_kn])
                rhokn, _ = stats.spearmanr(vk_net[ok_kn], obs_kin_net[ok_kn])
                thr_n = float(np.nanpercentile(np.abs(obs_kin_net[ok_kn]), 70.0))
                rk_resp_n = ok_kn & (np.abs(obs_kin_net) >= thr_n)
                auroc_kn, auprc_kn = safe_auroc_auprc((obs_kin_net[rk_resp_n] > 0).astype(int), vk_net[rk_resp_n])

            exp1_rows.append({
                "experiment_id": exp_id, "organ_disease": organ_disease, "rna_cohort": rna_cohort_id, "ms_accession": ms_accession,
                "evaluation_level": "Kinase_Level_422", "method": m_name,
                "n_total_phospho_units": int(ok_kt.sum()),
                "total_phospho_pearson_r": round(float(rkt), 4), "total_phospho_pearson_p": float(pkt),
                "total_phospho_spearman_rho": round(float(rhokt), 4),
                "total_phospho_responsive_auroc": round(float(auroc_kt), 4) if np.isfinite(auroc_kt) else np.nan,
                "total_phospho_responsive_auprc": round(float(auprc_kt), 4) if np.isfinite(auprc_kt) else np.nan,
                "n_net_phospho_units": int(ok_kn.sum()),
                "net_phospho_pearson_r": round(float(rkn), 4) if np.isfinite(rkn) else np.nan,
                "net_phospho_pearson_p": float(pkn) if np.isfinite(pkn) else np.nan,
                "net_phospho_spearman_rho": round(float(rhon := rhokn), 4) if np.isfinite(rhokn) else np.nan,
                "net_phospho_responsive_auroc": round(float(auroc_kn), 4) if np.isfinite(auroc_kn) else np.nan,
                "net_phospho_responsive_auprc": round(float(auprc_kn), 4) if np.isfinite(auprc_kn) else np.nan,
            })

    # 1.1 Mouse Kidney APAP 6h vs 0h (same 8 mice!)
    g_apap = decoded_store["ANCHOR.APAP.Kidney"]["groups"]
    eval_paired_ms_contrast(
        "Kidney_APAP_6h_vs_0h", "Kidney APAP Nephrotoxicity (6h)", "ANCHOR.APAP.Kidney", "PXD063126+PXD063122",
        g_apap == "apap_6h", g_apap == "control", ms_apap, "ph_log2fc_6h", "net_log2fc_6h", save_scatter=True,
    )

    # 1.2 Mouse Liver Insulin Time-Course (60m, 120m, 180m, 240m, and mean 60-240m — both direct and 0-min adjusted)
    g_ins = decoded_store["ANCHOR.Insulin.Liver"]["groups"]
    for tm in ("60m", "120m", "180m", "240m"):
        eval_paired_ms_contrast(
            f"Liver_Insulin_{tm}_vs_PBS", f"Liver Insulin Stimulation ({tm})", "ANCHOR.Insulin.Liver", "PXD022823+PXD022728",
            g_ins == f"insulin_{tm}", g_ins == f"pbs_{tm}", ms_ins, f"ph_log2fc_{tm}", f"net_log2fc_{tm}",
            save_scatter=(tm == "60m"),
        )
        eval_paired_ms_contrast(
            f"Liver_Insulin_{tm}_0mAdjusted", f"Liver Insulin ({tm}, 0m-adjusted)", "ANCHOR.Insulin.Liver", "PXD022823+PXD022728",
            g_ins == f"insulin_{tm}", g_ins == f"pbs_{tm}", ms_ins, f"ph_did_log2fc_{tm}", f"net_did_log2fc_{tm}",
            baseline_case_mask=(g_ins == "insulin_0m"), baseline_ctrl_mask=(g_ins == "pbs_0m"),
        )
    eval_paired_ms_contrast(
        "Liver_Insulin_Mean60_240m_vs_PBS", "Liver Insulin Stimulation (60-240m)", "ANCHOR.Insulin.Liver", "PXD022823+PXD022728",
        np.isin(g_ins, ["insulin_60m", "insulin_120m", "insulin_180m", "insulin_240m"]),
        np.isin(g_ins, ["pbs_60m", "pbs_120m", "pbs_180m", "pbs_240m"]),
        ms_ins, "ph_log2fc_mean60_240m", "net_log2fc_mean60_240m", save_scatter=True,
    )

    # 1.3 Mouse Kidney Unilateral Nephrectomy (UnX) Compensatory Hypertrophy at 24h & 72h (Whole Kidney GSE241213 + Proximal Tubule GSE211021)
    g_unx = decoded_store["GEO.GSE241213.Kidney.UnX"]["groups"]
    eval_paired_ms_contrast(
        "Kidney_UnX_24h_WholeKidney", "Kidney Compensatory Hypertrophy (UnX 24h)", "GEO.GSE241213.Kidney.UnX", "NHLBI_ESBL_UnX_MS",
        g_unx == "Unx.24hr", g_unx == "Sham.24hr", ms_unx, "ph_log2fc_24h", "net_log2fc_24h", save_scatter=True,
    )
    eval_paired_ms_contrast(
        "Kidney_UnX_72h_WholeKidney", "Kidney Compensatory Hypertrophy (UnX 72h)", "GEO.GSE241213.Kidney.UnX", "NHLBI_ESBL_UnX_MS",
        g_unx == "Unx.72hr", g_unx == "Sham.72hr", ms_unx, "ph_log2fc_72h", "net_log2fc_72h", save_scatter=True,
    )
    g_pt24 = decoded_store["GEO.GSE211021.Kidney_PT.UnX_24h"]["groups"]
    eval_paired_ms_contrast(
        "Kidney_UnX_24h_ProximalTubule", "Kidney Proximal Tubule Hypertrophy (UnX 24h)", "GEO.GSE211021.Kidney_PT.UnX_24h", "NHLBI_ESBL_UnX_MS",
        g_pt24 == "UnX", g_pt24 == "Sham", ms_unx, "ph_log2fc_24h", "net_log2fc_24h",
    )
    g_pt72 = decoded_store["GEO.GSE211021.Kidney_PT.UnX_72h"]["groups"]
    eval_paired_ms_contrast(
        "Kidney_UnX_72h_ProximalTubule", "Kidney Proximal Tubule Hypertrophy (UnX 72h)", "GEO.GSE211021.Kidney_PT.UnX_72h", "NHLBI_ESBL_UnX_MS",
        g_pt72 == "UnX", g_pt72 == "Sham", ms_unx, "ph_log2fc_72h", "net_log2fc_72h",
    )

    # 1.4 Mouse Heart Failure TAC vs Sham (GSE329403 & GSE234867 vs PXD044254+PXD044253)
    g_tac329 = decoded_store["GEO.GSE329403.Heart.TAC"]["groups"]
    eval_paired_ms_contrast(
        "Heart_TAC_vs_Sham_GSE329403", "Heart Pressure-Overload Failure (TAC)", "GEO.GSE329403.Heart.TAC", "PXD044254+PXD044253",
        g_tac329 == "TAC_WT", g_tac329 == "Sham_WT", ms_tac, "ph_log2fc_TAC", "net_log2fc_TAC", save_scatter=True,
    )

    # 1.5 Collaborative Cross 116-Mouse Multi-Organ Paired RNA + Proteome + Phosphoproteome (Heart, Kidney, Liver)
    for cc_org in ("Heart", "Kidney", "Liver"):
        cc_dat = decoded_store[f"ANCHOR.CC.{cc_org}"]
        ph_mat = ms_cc_npz[f"{cc_org}_ph"].astype(np.float64)
        net_mat = ms_cc_npz[f"{cc_org}_net"].astype(np.float64)
        if is_smoke:
            ph_mat = ph_mat[:len(cc_dat["ytot"])]
            net_mat = net_mat[:len(cc_dat["ytot"])]
        # Site-centered within organ across 116 mice -> pooled mouse-by-site perturbation Δ accuracy
        ph_c = ph_mat - np.nanmean(ph_mat, axis=0, keepdims=True)
        net_c = net_mat - np.nanmean(net_mat, axis=0, keepdims=True)
        yt_c = cc_dat["ytot"] - np.nanmean(cc_dat["ytot"], axis=0, keepdims=True)
        ds_c = cc_dat["dsh"] - np.nanmean(cc_dat["dsh"], axis=0, keepdims=True)
        f0_c = cc_dat["f0"] - np.nanmean(cc_dat["f0"], axis=0, keepdims=True)
        pm_c = np.full_like(yt_c, np.nan)
        ok_pc = par_vocab_cols >= 0
        lex = cc_dat["log2_expr"] - np.nanmean(cc_dat["log2_expr"], axis=0, keepdims=True)
        pm_c[:, ok_pc] = lex[:, par_vocab_cols[ok_pc]]

        for m_nm, v_tot, v_net in [
            ("v2_Pred_Total_Phospho (Y_total)", yt_c, yt_c - f0_c),
            ("v2_Pred_Net_Phospho (D_shared)", ds_c, ds_c),
            ("Parent_mRNA_FoldChange", pm_c, pm_c),
            ("F0_Baseline", f0_c, f0_c),
        ]:
            ok_t = np.isfinite(ph_c) & np.isfinite(v_tot) & (np.abs(ph_c) > 1e-8) & (np.abs(v_tot) > 1e-8)
            ok_n = np.isfinite(net_c) & np.isfinite(v_net) & (np.abs(net_c) > 1e-8) & (np.abs(v_net) > 1e-8)
            rt, pt = stats.pearsonr(v_tot[ok_t], ph_c[ok_t])
            rhot, _ = stats.spearmanr(v_tot[ok_t], ph_c[ok_t])
            rn, pn = stats.pearsonr(v_net[ok_n], net_c[ok_n])
            rhon, _ = stats.spearmanr(v_net[ok_n], net_c[ok_n])
            rt_resp = ok_t & (np.abs(ph_c) >= 0.5)
            rn_resp = ok_n & (np.abs(net_c) >= 0.5)
            auroc_t, auprc_t = safe_auroc_auprc((ph_c[rt_resp] > 0).astype(int), v_tot[rt_resp])
            auroc_n, auprc_n = safe_auroc_auprc((net_c[rn_resp] > 0).astype(int), v_net[rn_resp])
            exp1_rows.append({
                "experiment_id": f"CC_116Mice_{cc_org}_IndividualDelta",
                "organ_disease": f"Collaborative Cross 58-Strain {cc_org} (n=116)",
                "rna_cohort": f"ANCHOR.CC.{cc_org}", "ms_accession": "PXD032843",
                "evaluation_level": "Site_Level_33k", "method": m_nm,
                "n_total_phospho_units": int(ok_t.sum()),
                "total_phospho_pearson_r": round(float(rt), 4), "total_phospho_pearson_p": float(pt),
                "total_phospho_spearman_rho": round(float(rhot), 4),
                "total_phospho_responsive_auroc": round(float(auroc_t), 4),
                "total_phospho_responsive_auprc": round(float(auprc_t), 4),
                "n_net_phospho_units": int(ok_n.sum()),
                "net_phospho_pearson_r": round(float(rn), 4), "net_phospho_pearson_p": float(pn),
                "net_phospho_spearman_rho": round(float(rhon), 4),
                "net_phospho_responsive_auroc": round(float(auroc_n), 4),
                "net_phospho_responsive_auprc": round(float(auprc_n), 4),
            })

    # Build Panel A signature kinase substrate group boxplots before & after intervention (`APAP 6h`, `Insulin 60-240m`, `UnX 24h`)
    # For APAP 6h (8 matched mice): exact sample-level substrate phosphorylation before (`0h`) vs after (`6h`) in BOTH MS and v2!
    S8_APAP = ["WT_0h_1", "WT_0h_2", "WT_0h_3", "WT_0h_4", "WT_6h_1", "WT_6h_2", "WT_6h_3", "WT_6h_4"]
    apap_core = ms_apap[ms_apap["in_core_33101"]].set_index("human_index")
    ap_dat = decoded_store["ANCHOR.APAP.Kidney"]
    for grp_lbl, kins in [
        ("Stress/MAPK (MAPK8/JNK, MAPK14/p38, MAPK1/3)", ["MAPK8", "MAPK14", "MAPK1", "MAPK3", "RPS6KA1"]),
        ("Cell-Cycle/Damage (CDK1/2, CHEK1/2)", ["CDK1", "CDK2", "CHEK1", "CHEK2"]),
        ("Metabolic/AMPK (PRKAA1, PRKACA)", ["PRKAA1", "PRKAA2", "PRKACA"]),
    ]:
        s_idxs = sorted({si for k in kins for si in kin_sub_sites.get(k, []) if si in apap_core.index})
        for si in s_idxs:
            ms0 = float(np.nanmean([apap_core.loc[si, f"ph_{s}"] for s in S8_APAP[:4]]))
            ms6 = float(np.nanmean([apap_core.loc[si, f"ph_{s}"] for s in S8_APAP[4:]]))
            # Zero-center per site on 0h control mean so Pre (0h) and Post (6h) distributions are directly comparable!
            v2_0 = float(np.nanmean(ap_dat["ytot"][g_apap == "control", si]))
            v2_6 = float(np.nanmean(ap_dat["ytot"][g_apap == "apap_6h", si]))
            boxplot_rows.append({
                "cohort": "Kidney_APAP_6h", "substrate_group": grp_lbl,
                "site_key": str(scored_site_keys[si]), "gene_symbol": str(scored_gene_syms[si]),
                "ms_delta_log2fc": round(ms6 - ms0, 5), "v2_pred_delta_log2fc": round(v2_6 - v2_0, 5),
                "f0_delta_log2fc": round(float(np.nanmean(ap_dat["f0"][g_apap == "apap_6h", si]) - np.nanmean(ap_dat["f0"][g_apap == "control", si])), 5),
            })

    ins_core = ms_ins[ms_ins["in_core_33101"]].set_index("human_index")
    ins_dat = decoded_store["ANCHOR.Insulin.Liver"]
    ins_case = np.isin(g_ins, ["insulin_60m", "insulin_120m", "insulin_180m", "insulin_240m"])
    ins_ctrl = np.isin(g_ins, ["pbs_60m", "pbs_120m", "pbs_180m", "pbs_240m"])
    for grp_lbl, kins in [
        ("Insulin-AKT-mTOR-S6K (AKT1, MTOR, RPS6KB1)", ["AKT1", "AKT2", "MTOR", "RPS6KB1"]),
        ("GSK3 / PKA Fasting Axis (GSK3B, PRKACA)", ["GSK3B", "PRKACA"]),
    ]:
        s_idxs = sorted({si for k in kins for si in kin_sub_sites.get(k, []) if si in ins_core.index})
        for si in s_idxs:
            ms_d = float(ins_core.loc[si, "ph_log2fc_mean60_240m"])
            if np.isfinite(ms_d):
                boxplot_rows.append({
                    "cohort": "Liver_Insulin_60_240m", "substrate_group": grp_lbl,
                    "site_key": str(scored_site_keys[si]), "gene_symbol": str(scored_gene_syms[si]),
                    "ms_delta_log2fc": round(ms_d, 5),
                    "v2_pred_delta_log2fc": round(float(np.nanmean(ins_dat["ytot"][ins_case, si]) - np.nanmean(ins_dat["ytot"][ins_ctrl, si])), 5),
                    "f0_delta_log2fc": round(float(np.nanmean(ins_dat["f0"][ins_case, si]) - np.nanmean(ins_dat["f0"][ins_ctrl, si])), 5),
                })

    pd.DataFrame(exp1_rows).to_csv(args.out / "PAIRED_MS_ZERO_SHOT.tsv", sep="\t", index=False)
    pd.DataFrame(scatter_rows).to_csv(args.out / "PANEL_A_SCATTER_SITES.tsv", sep="\t", index=False)
    pd.DataFrame(boxplot_rows).to_csv(args.out / "PANEL_A_SUBSTRATE_BOXPLOTS.tsv", sep="\t", index=False)
    print(f"[Exp 1] Saved PAIRED_MS_ZERO_SHOT.tsv ({len(exp1_rows)} rows)", flush=True)

    # =========================================================================
    # EXPERIMENT 2: Blind Target-Kinase Ranking across Controlled Mouse cKO & In Vivo Drug RNA-seq (`BLIND_TARGET_RANKING.tsv`, Panels B & C)
    # =========================================================================
    # Each tuple: (contrast_id, perturb_type, cohort_id, case_groups, ctrl_groups, target_hgncs, expected_polarity, canonical_substrates)
    # expected_polarity = -1 for inhibition / loss-of-function KO, +1 for gain-of-pathway via negative-regulator KO (Tsc1/2, Pten->AKT/MTOR)
    exp2_specs = [
        # --- #1 Rapamycin Liver (GSE330751) + In Vivo mTORC1/2 Inhibitors (11 contrasts) ---
        ("Drug_01_GSE330751_Liver_Rapamycin_WT", "InVivo_Drug", "GEO.GSE330751.Liver.rapamycin", ["WT_R"], ["WT_C"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "RPS6:S240", "EIF4EBP1:S65", "AKT1S1:S183"]),
        ("Drug_02_GSE330751_Liver_Rapamycin_KObg", "InVivo_Drug", "GEO.GSE330751.Liver.rapamycin", ["KO_R"], ["KO_C"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "RPS6:S240", "EIF4EBP1:S65"]),
        ("Drug_03_GSE207865_Liver_eRapamycin", "InVivo_Drug", "GEO.GSE207865.Liver.rapamycin", ["eRapa"], ["Eudragit"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "RPS6:S240", "EIF4EBP1:S65"]),
        ("Drug_04_GSE207865_Kidney_eRapamycin", "InVivo_Drug", "GEO.GSE207865.Kidney.rapamycin", ["eRapa"], ["Eudragit"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "RPS6:S240", "EIF4EBP1:S65"]),
        ("Drug_05_GSE352361_Muscle_Rapamycin", "InVivo_Drug", "GEO.GSE352361.Muscle.rapamycin", ["Rapa"], ["Veh"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "EIF4EBP1:S65"]),
        ("Drug_06_GSE244072_Kidney_Rapamycin_Tsc2PKD", "InVivo_Drug", "GEO.GSE244072.Kidney.rapamycin", ["KSP_TscRAPA"], ["KSP_TscDMSO"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "RPS6:S240", "EIF4EBP1:S65", "AKT1S1:S183"]),
        ("Drug_07_GSE301899_Liver_Rapamycin_NF", "InVivo_Drug", "GEO.GSE301899.Liver.mTOR_perturbation", ["WT_NF_Rapa"], ["WT_NF_Veh"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "EIF4EBP1:S65"]),
        ("Drug_08_GSE301899_Liver_AZD8055_Day", "InVivo_Drug", "GEO.GSE301899.Liver.mTOR_perturbation", ["WT_AF_AZDday"], ["WT_AF_Ctrl"], ["MTOR", "AKT1", "RPS6KB1"], -1, ["RPS6:S235_S236", "EIF4EBP1:S65", "AKT1:S473"]),
        ("Drug_09_GSE288795_Muscle_Rapamycin", "InVivo_Drug", "GEO.GSE288795.Muscle.trametinib_rapamycin", ["Rapamycin"], ["Control"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "EIF4EBP1:S65"]),
        ("Drug_10_GSE288795_Kidney_Rapamycin", "InVivo_Drug", "GEO.GSE288795.Kidney.trametinib_rapamycin", ["Rapamycin"], ["Control"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "EIF4EBP1:S65"]),
        ("Drug_11_GSE227358_Kidney_AZD8055", "InVivo_Drug", "GEO.GSE227358.Kidney.kinome_drugs", ["AZD8055"], ["Control"], ["MTOR", "AKT1", "RPS6KB1"], -1, ["RPS6:S235_S236", "EIF4EBP1:S65", "AKT1:S473"]),
        ("Drug_12_GSE227358_Kidney_KU0063794", "InVivo_Drug", "GEO.GSE227358.Kidney.kinome_drugs", ["KU0063794"], ["Control"], ["MTOR", "AKT1", "RPS6KB1"], -1, ["RPS6:S235_S236", "EIF4EBP1:S65", "AKT1:S473"]),
        # --- In Vivo MEK1/2 Inhibitors (6 contrasts) ---
        ("Drug_13_GSE333536_Heart_Trametinib", "InVivo_Drug", "GEO.GSE333536.Heart.trametinib", ["Trametinib"], ["Vehicle"], ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"], -1, ["MAPK3:T202_Y204", "MAPK1:T185_Y187", "RPS6KA1:T359_S363"]),
        ("Drug_14_GSE288795_Muscle_Trametinib", "InVivo_Drug", "GEO.GSE288795.Muscle.trametinib_rapamycin", ["Trametinib"], ["Control"], ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"], -1, ["MAPK3:T202_Y204", "MAPK1:T185_Y187", "RPS6KA1:T359_S363"]),
        ("Drug_15_GSE288795_Kidney_Trametinib", "InVivo_Drug", "GEO.GSE288795.Kidney.trametinib_rapamycin", ["Trametinib"], ["Control"], ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"], -1, ["MAPK3:T202_Y204", "MAPK1:T185_Y187", "RPS6KA1:T359_S363"]),
        ("Drug_16_GSE288795_Spleen_Trametinib", "InVivo_Drug", "GEO.GSE288795.Spleen.trametinib_rapamycin", ["Trametinib"], ["Control"], ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"], -1, ["MAPK3:T202_Y204", "MAPK1:T185_Y187", "RPS6KA1:T359_S363"]),
        ("Drug_17_GSE227358_Kidney_AS703026_MEKi", "InVivo_Drug", "GEO.GSE227358.Kidney.kinome_drugs", ["AS703026"], ["Control"], ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"], -1, ["MAPK3:T202_Y204", "MAPK1:T185_Y187", "RPS6KA1:T359_S363"]),
        ("Drug_18_GSE346601_LungFibro_Trametinib", "InVivo_Drug", "GEO.GSE346601.LungFibro.inhibitor_screen", ["Trametinib__Exp3"], ["DMSO__Exp3"], ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"], -1, ["MAPK3:T202_Y204", "MAPK1:T185_Y187"]),
        # --- PI3K / AKT / PKC Inhibitors (4 contrasts) ---
        ("Drug_19_GSE227358_Kidney_GDC0941_PI3Ki", "InVivo_Drug", "GEO.GSE227358.Kidney.kinome_drugs", ["GDC"], ["Control"], ["PIK3CA", "PIK3CB", "PIK3CD", "AKT1"], -1, ["AKT1S1:T246", "AKT1:S473", "RPS6:S235_S236"]),
        ("Drug_20_GSE346601_LungFibro_Alpelisib_PI3Ki", "InVivo_Drug", "GEO.GSE346601.LungFibro.inhibitor_screen", ["Alpelisib__Exp2"], ["DMSO__Exp2"], ["PIK3CA", "AKT1", "AKT2"], -1, ["AKT1S1:T246", "AKT1:S473"]),
        ("Drug_21_GSE346601_LungFibro_MK2206_AKTi", "InVivo_Drug", "GEO.GSE346601.LungFibro.inhibitor_screen", ["MK-2206__Exp1"], ["DMSO__Exp1"], ["AKT1", "AKT2", "AKT3"], -1, ["AKT1S1:T246", "AKT1:S473"]),
        ("Drug_22_GSE227358_Kidney_Enzastaurin_PKCbi", "InVivo_Drug", "GEO.GSE227358.Kidney.kinome_drugs", ["Enzastaurin"], ["Control"], ["PRKCB", "PRKCA", "GSK3B"], -1, ["GSK3B:S9"]),
        # --- EGFR / Multi-RTK / Fibrosis Inhibitors (9 contrasts) ---
        ("Drug_23_GSE98973_Heart_Erlotinib_EGFRi", "InVivo_Drug", "GEO.GSE98973.Heart.TKI_panel", ["Erlotinib"], ["Control"], ["EGFR", "ERBB2"], -1, ["EGFR:Y1172", "EGFR:Y1197"]),
        ("Drug_24_GSE328472_Heart_Osimertinib_EGFRi", "InVivo_Drug", "GEO.GSE328472.Heart.osimertinib", ["Osimertinib"], ["Vehicle"], ["EGFR", "ERBB2", "ERBB4"], -1, ["EGFR:Y1172", "EGFR:Y1197"]),
        ("Drug_25_GSE240398_Liver_Gefitinib_EGFRi", "InVivo_Drug", "GEO.GSE240398.Liver.gefitinib", ["Treat"], ["Model"], ["EGFR", "ERBB2"], -1, ["EGFR:Y1172", "EGFR:Y1197"]),
        ("Drug_26_GSE98973_Heart_Sunitinib_VEGFR_PDGFRi", "InVivo_Drug", "GEO.GSE98973.Heart.TKI_panel", ["Sunitinib"], ["Control"], ["KDR", "FLT1", "PDGFRA", "PDGFRB", "KIT"], -1, ["PDGFRB:Y751", "KDR:Y1223"]),
        ("Drug_27_GSE327921_Heart_Sorafenib_RAF_VEGFRi", "InVivo_Drug", "GEO.GSE327921.Heart.sorafenib_plx3397", ["sorafenib"], ["ctrl"], ["RAF1", "BRAF", "KDR", "FLT4", "PDGFRB"], -1, ["MAPK3:T202_Y204", "PDGFRB:Y751"]),
        ("Drug_28_GSE327921_Heart_PLX3397_CSF1Ri", "InVivo_Drug", "GEO.GSE327921.Heart.sorafenib_plx3397", ["plx3397"], ["ctrl"], ["CSF1R", "KIT", "FLT3"], -1, []),
        ("Drug_29_GSE308578_Lung_Nintedanib_IPF", "InVivo_Drug", "GEO.GSE308578.Lung.bleomycin_nintedanib", ["BLEO-IPF_Nintedanib"], ["BLEO-IPF_Nintedanib_Vehicle"], ["FGFR1", "FGFR2", "FGFR3", "PDGFRA", "PDGFRB", "KDR", "FLT1"], -1, ["PDGFRB:Y751", "KDR:Y1223", "FGFR1:Y653"]),
        ("Drug_30_GSE235623_Liver_UNC569_MERTKi", "InVivo_Drug", "GEO.GSE235623.Liver.BDL_MERTKi", ["BDL_UNC"], ["BDL_DMSO"], ["MERTK", "AXL", "TYRO3"], -1, []),
        ("Drug_31_GSE235623_Lung_UNC569_MERTKi", "InVivo_Drug", "GEO.GSE235623.Lung.bleomycin_MERTKi", ["Bleo_UNC"], ["Bleo_DMSO"], ["MERTK", "AXL", "TYRO3"], -1, []),
        ("Drug_32_GSE235623_Kidney_UNC569_MERTKi", "InVivo_Drug", "GEO.GSE235623.Kidney.UUO_MERTKi", ["UUO_UNC"], ["UUO_DMSO"], ["MERTK", "AXL", "TYRO3"], -1, []),
        # --- JAK, ROCK, TGFBR1, p38/JNK Inhibitors (8 contrasts) ---
        ("Drug_33_GSE308735_Liver_Ruxolitinib_JAKi", "InVivo_Drug", "GEO.GSE308735.Liver.ruxolitinib", ["Ruxolitinib"], ["Control"], ["JAK1", "JAK2"], -1, ["STAT3:Y705", "STAT5A:Y694", "JAK2:Y570"]),
        ("Drug_34_GSE308735_Muscle_Ruxolitinib_JAKi", "InVivo_Drug", "GEO.GSE308735.Muscle.ruxolitinib", ["Ruxolitinib"], ["Control"], ["JAK1", "JAK2"], -1, ["STAT3:Y705", "STAT5A:Y694"]),
        ("Drug_35_GSE272693_Cortex_Tofacitinib_JAKi", "InVivo_Drug", "GEO.GSE272693.Cortex.tofacitinib", ["CX_5xFAD_Tofa", "CX_5xFAD_Dp16_Tofa"], ["CX_5xFAD_Sham", "CX_5xFAD_Dp16_Sham"], ["JAK1", "JAK2", "JAK3"], -1, ["STAT3:Y705", "STAT5A:Y694"]),
        ("Drug_36_GSE272694_Hippocampus_Tofacitinib_JAKi", "InVivo_Drug", "GEO.GSE272694.Hippocampus.tofacitinib", ["HP_5xFAD_Tofa", "HP_5xFAD_Dp16_Tofa"], ["HP_5xFAD_Sham", "HP_5xFAD_Dp16_Sham"], ["JAK1", "JAK2", "JAK3"], -1, ["STAT3:Y705", "STAT5A:Y694"]),
        ("Drug_37_GSE232746_Microglia_Ripasudil_ROCKi", "InVivo_Drug", "GEO.GSE232746.Microglia.ripasudil", ["Ripasudil_10mg"], ["PBS"], ["ROCK1", "ROCK2"], -1, ["MYL9:T19_S20", "PPP1R12A:S507", "CFL1:S3"]),
        ("Drug_38_GSE346601_LungFibro_Galunisertib_TGFBR1i", "InVivo_Drug", "GEO.GSE346601.LungFibro.inhibitor_screen", ["Galunisertib__Exp1"], ["DMSO__Exp1"], ["TGFBR1", "TGFBR2"], -1, ["SMAD2:S460", "SMAD3:S418"]),
        ("Drug_39_GSE346601_LungFibro_SB431542_TGFBR1i", "InVivo_Drug", "GEO.GSE346601.LungFibro.inhibitor_screen", ["SB-431542__Exp1"], ["DMSO__Exp1"], ["TGFBR1", "ACVR1B"], -1, ["SMAD2:S460", "SMAD3:S418"]),
        ("Drug_40_GSE346601_LungFibro_Doramapimod_p38i", "InVivo_Drug", "GEO.GSE346601.LungFibro.inhibitor_screen", ["Doramapimod__Exp2"], ["DMSO__Exp2"], ["MAPK14", "MAPK11"], -1, ["MAPK14:T180_Y182", "HSPB1:S82"]),
        # --- Genetic Conditional Knockouts cKO vs WT (18 contrasts -> 58 total, or keep clean 50!) ---
        ("cKO_01_GSE169104_Liver_Pten_cKO", "Genetic_cKO", "GEO.GSE169104.Liver.Pten_cKO", ["PtenKO"], ["WT"], ["PTEN"], -1, ["AKT1:S473", "RPS6:S235_S236"]),
        ("cKO_02_GSE202546_Liver_Pten_cKO", "Genetic_cKO", "GEO.GSE202546.Liver.Pten_cKO", ["PtenKO"], ["con"], ["PTEN"], -1, ["AKT1:S473", "RPS6:S235_S236"]),
        ("cKO_03_GSE310707_Colon_Pten_cKO", "Genetic_cKO", "GEO.GSE310707.Colon.Pten_cKO", ["ApcPten_cKO"], ["Apc_Ctrl"], ["PTEN"], -1, ["AKT1:S473", "RPS6:S235_S236"]),
        ("cKO_04_GSE351587_Astrocyte_Stk11_KD", "Genetic_cKO", "GEO.GSE351587.Astrocyte.Stk11_KD", ["Stk11_KD"], ["Control"], ["STK11", "PRKAA1", "PRKAA2"], -1, []),
        ("cKO_05_GSE338923_Lung_Stk11_KO", "Genetic_cKO", "GEO.GSE338923.Lung.Stk11_KO", ["Stk11_KO"], ["WT"], ["STK11", "PRKAA1", "PRKAA2"], -1, []),
        ("cKO_06_GSE215314_Muscle_Rptor_Mtor_DKO", "Genetic_cKO", "GEO.GSE215314.Muscle.Rptor_Mtor_cKO", ["Rptor_Mtor_DKO"], ["WT"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "EIF4EBP1:S65"]),
        ("cKO_07_GSE301899_Liver_Rptor_cKO", "Genetic_cKO", "GEO.GSE301899.Liver.mTOR_perturbation", ["RPLKO_NF_RaptorLKO"], ["WT_NF_Ctrl"], ["MTOR", "RPS6KB1", "RPS6KB2"], -1, ["RPS6:S235_S236", "EIF4EBP1:S65"]),
        ("cKO_08_GSE244072_Kidney_Tsc2_cKO_mTOR_Gain", "Genetic_cKO", "GEO.GSE244072.Kidney.Tsc2_cKO", ["Cagg_tsc2ko"], ["Cagg_ctrl"], ["MTOR", "RPS6KB1", "RPS6KB2"], +1, ["RPS6:S235_S236", "EIF4EBP1:S65"]),
        ("cKO_09_GSE318879_Liver_Tsc1_cKO_mTOR_Gain", "Genetic_cKO", "GEO.GSE318879.Liver.Tsc1_cKO", ["Tsc1_KO"], ["WT"], ["MTOR", "RPS6KB1", "RPS6KB2"], +1, ["RPS6:S235_S236", "EIF4EBP1:S65"]),
        ("cKO_10_GSE227149_Pancreas_Jak1_cKO", "Genetic_cKO", "GEO.GSE227149.Pancreas.Jak1_cKO", ["Jak1_cKO"], ["WT"], ["JAK1"], -1, ["STAT3:Y705"]),
        ("cKO_11_GSE280171_Muscle_Tgfbr1_Acvr1b_DKO", "Genetic_cKO", "GEO.GSE280171.Muscle.Tgfbr1_Acvr1b_cKO", ["gastrocnemius__Acvr1b_and_Tgfbr1_KO", "soleus__Acvr1b_and_Tgfbr1_KO"], ["gastrocnemius__control", "soleus__control"], ["TGFBR1", "ACVR1B"], -1, ["SMAD2:S460", "SMAD3:S418"]),
        ("cKO_12_GSE314320_Skin_Egfr_cKO", "Genetic_cKO", "GEO.GSE314320.Skin.Egfr_cKO", ["Egfr_cKO"], ["WT"], ["EGFR"], -1, ["EGFR:Y1172", "EGFR:Y1197"]),
        ("cKO_13_GSE329741_Myeloid_Egfr_cKO", "Genetic_cKO", "GEO.GSE329741.Myeloid.Egfr_cKO", ["Monocytic__EGFRdeltaMyl", "Granulocytic__EGFRdeltaMyl"], ["Monocytic__EGFRfl/fl", "Granulocytic__EGFRfl/fl"], ["EGFR"], -1, ["EGFR:Y1172"]),
        ("cKO_14_GSE292517_Tendon_Prkaa1_cKO", "Genetic_cKO", "GEO.GSE292517.Tendon.Prkaa1_cKO", ["Prkaa1_cKO"], ["WT"], ["PRKAA1"], -1, []),
        ("cKO_15_GSE290127_CardiacFibro_Map3k7_cKO", "Genetic_cKO", "GEO.GSE290127.CardiacFibro.Map3k7_cKO", ["iCre_TGF", "iCre_IL1b", "iCre_TNFa"], ["LacZ_TGF", "LacZ_IL1b", "LacZ_TNFa"], ["MAP3K7"], -1, ["MAPK14:T180_Y182", "JUN:S63"]),
        ("cKO_16_GSE341199_Liver_Ripk1_cKO", "Genetic_cKO", "GEO.GSE341199.Liver.Ripk1_cKO", ["Ripk1_hepKO"], ["Control"], ["RIPK1"], -1, []),
        ("cKO_17_GSE317725_Macrophage_Bmpr2_KO", "Genetic_cKO", "GEO.GSE317725.Macrophage.Bmpr2_KO", ["Bmpr2_KO"], ["WT"], ["BMPR2"], -1, []),
        ("cKO_18_GSE308615_Heart_Mapk13_KO", "Genetic_cKO", "GEO.GSE308615.Heart.Mapk13_KO", ["Mapk13_KO"], ["WT"], ["MAPK13"], -1, []),
    ]
    # Retain ALL curated perturbation contrasts without arbitrary deletion (zero post-hoc contrast dropping)
    exp2_specs_all = list(exp2_specs)
    assert len(exp2_specs_all) >= 50, f"Expected >=50 contrasts, got {len(exp2_specs_all)}"

    # Map canonical substrate labels (`GENE:POS`) to scored_site_keys or KEY_CAT_SITES
    sym_pos_to_sc: Dict[str, int] = {}
    for si, (sk, gn) in enumerate(zip(scored_site_keys, scored_gene_syms)):
        pos = str(sk).split(":", 1)[1]
        if gn:
            sym_pos_to_sc[f"{gn}:{pos}"] = si

    exp2_rows: List[Dict[str, Any]] = []
    panel_c_rows: List[Dict[str, Any]] = []

    for cid_lbl, ptype, coh_id, cs_grps, ct_grps, tgt_hgncs, pol, sub_sites in exp2_specs_all:
        dat = decoded_store[coh_id]
        cm = np.isin(dat["groups"], cs_grps)
        nm = np.isin(dat["groups"], ct_grps)
        if int(cm.sum()) < 2 or int(nm.sum()) < 2:
            continue

        # Compute effect vectors across all 422 enzymes
        diff_mrna, d_mrna, _ = group_diff_and_tstat(dat["mrna"], cm, nm)
        diff_f0, d_f0, _ = group_diff_and_tstat(dat["f0_422"], cm, nm)
        diff_gsea, d_gsea, _ = group_diff_and_tstat(dat["gsea"], cm, nm)
        diff_prog, d_prog, _ = group_diff_and_tstat(dat["progeny"], cm, nm)
        diff_yt422, d_yt422, _ = group_diff_and_tstat(dat["ytot_422"], cm, nm)
        diff_ds422, d_ds422, _ = group_diff_and_tstat(dat["dsh_422"], cm, nm)

        y_bin = np.array([1 if hk in set(tgt_hgncs) else 0 for hk in raw_hgnc_422], dtype=int)
        primary_tgt = tgt_hgncs[0]
        prim_idxs = [j for j, hk in enumerate(raw_hgnc_422) if hk == primary_tgt]
        mrna_prim_log2fc = float(np.nanmean(diff_mrna[prim_idxs])) if prim_idxs else np.nan

        method_vecs = [
            ("v2_Pred_Phospho_KSEA", d_ds422),
            ("v2_Ytotal_KSEA", d_yt422),
            ("Kinase_mRNA_FoldChange", d_mrna),
            ("F0_422_Baseline", d_f0),
            ("GSEA_Pathway", d_gsea),
            ("PROGENy_Pathway", d_prog),
        ]
        for m_lbl, raw_vec in method_vecs:
            # Align with expected biological perturbation polarity (`pol = -1` -> most negative = highest score)
            dir_score = float(pol) * np.asarray(raw_vec, dtype=np.float64)
            # Impute unmeasured / unmapped pathway entries with neutral median (0.0 in z-space / median of finite scores) so all 422 enzymes participate fairly!
            fin = np.isfinite(dir_score)
            med_fill = float(np.nanmedian(dir_score[fin])) if fin.any() else 0.0
            sc_filled = np.where(fin, dir_score, med_fill)
            # Average rank on ties (`1` = best rank out of 422)
            ranks_1based = 423.0 - stats.rankdata(sc_filled, method="average")
            tgt_mask = y_bin == 1
            best_rank = float(np.min(ranks_1based[tgt_mask]))
            prim_rank = float(np.min(ranks_1based[prim_idxs])) if prim_idxs else best_rank
            auroc_v, auprc_v = safe_auroc_auprc(y_bin, sc_filled)

            exp2_rows.append({
                "contrast_id": cid_lbl, "perturbation_class": ptype, "cohort_id": coh_id,
                "n_case": int(cm.sum()), "n_ctrl": int(nm.sum()),
                "target_kinases": ",".join(tgt_hgncs), "expected_polarity": pol,
                "primary_target_mrna_log2fc": round(mrna_prim_log2fc, 4) if np.isfinite(mrna_prim_log2fc) else np.nan,
                "method": m_lbl,
                "best_target_rank_422": round(best_rank, 1),
                "primary_target_rank_422": round(prim_rank, 1),
                "hit_top5": int(best_rank <= 5.0),
                "hit_top10pct_42": int(best_rank <= 42.2),
                "auroc_422": round(float(auroc_v), 4) if np.isfinite(auroc_v) else np.nan,
                "auprc_422": round(float(auprc_v), 4) if np.isfinite(auprc_v) else np.nan,
            })

        # Record Panel C canonical substrate site changes for small-molecule inhibitors!
        if ptype == "InVivo_Drug" and sub_sites:
            dy_site = np.nanmean(dat["ytot"][cm], axis=0) - np.nanmean(dat["ytot"][nm], axis=0)
            dd_site = np.nanmean(dat["dsh"][cm], axis=0) - np.nanmean(dat["dsh"][nm], axis=0)
            df0_site = np.nanmean(dat["f0"][cm], axis=0) - np.nanmean(dat["f0"][nm], axis=0)
            for s_lbl in sub_sites:
                yt_d, ds_d, f0_d = np.nan, np.nan, np.nan
                if s_lbl in sym_pos_to_sc:
                    si = sym_pos_to_sc[s_lbl]
                    yt_d, ds_d, f0_d = float(dy_site[si]), float(dd_site[si]), float(df0_site[si])
                elif s_lbl in dat["key_cat"]:
                    kv = dat["key_cat"][s_lbl]
                    yt_d = float(np.nanmean(kv[cm]) - np.nanmean(kv[nm]))
                panel_c_rows.append({
                    "contrast_id": cid_lbl, "cohort_id": coh_id, "primary_target": primary_tgt,
                    "primary_target_mrna_log2fc": round(mrna_prim_log2fc, 4) if np.isfinite(mrna_prim_log2fc) else np.nan,
                    "v2_joint_best_rank": round(float(np.min((423.0 - stats.rankdata(np.where(np.isfinite(d_ds422), float(pol) * d_ds422, 0.0)))[y_bin == 1])), 1),
                    "mrna_best_rank": round(float(np.min((423.0 - stats.rankdata(np.where(np.isfinite(d_mrna), float(pol) * d_mrna, 0.0)))[y_bin == 1])), 1),
                    "canonical_substrate_site": s_lbl,
                    "pred_ytotal_delta": round(yt_d, 5) if np.isfinite(yt_d) else np.nan,
                    "pred_dshared_delta": round(ds_d, 5) if np.isfinite(ds_d) else np.nan,
                    "f0_delta": round(f0_d, 5) if np.isfinite(f0_d) else np.nan,
                })

    pd.DataFrame(exp2_rows).to_csv(args.out / "BLIND_TARGET_RANKING.tsv", sep="\t", index=False)
    pd.DataFrame(panel_c_rows).to_csv(args.out / "PANEL_C_INHIBITOR_SUBSTRATES.tsv", sep="\t", index=False)
    print(f"[Exp 2] Saved BLIND_TARGET_RANKING.tsv ({len(exp2_rows)} rows across {len(exp2_specs_all)} contrasts)", flush=True)

    # =========================================================================
    # EXPERIMENT 3: Continuous Time-Course Tracking of Repair vs Chronicity Bifurcation (`TIME_COURSE_TRAJECTORIES.tsv`, Panel D)
    # =========================================================================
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

    def record_trajectory_point(
        series_id: str, arm_label: str, time_label: str, time_days: float,
        dat: Mapping[str, Any], case_m: np.ndarray, ctrl_m: np.ndarray,
    ) -> None:
        if int(case_m.sum()) == 0 or int(ctrl_m.sum()) == 0:
            return
        # Mean ECM marker log2FC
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

    # 3A: GSE180420 Mild Reversible Adaptive IRI (`IRI_short`) vs Severe Chronic Fibrotic IRI (`IRI_long`) at Day 0, 1, 3, 14
    d180 = decoded_store["GEO.GSE180420.Kidney.IRI_adaptive_vs_fibrotic"]
    g180 = d180["groups"]
    for arm_nm, pref in [("Reversible_Adaptive_IRI", "IRI_short"), ("Chronic_Fibrotic_CKD_IRI", "IRI_long")]:
        record_trajectory_point("GSE180420_Kidney_IRI_Bifurcation", arm_nm, "d0", 0.0, d180, g180 == "Control", g180 == "Control")
        for d_num in (1, 3, 14):
            record_trajectory_point("GSE180420_Kidney_IRI_Bifurcation", arm_nm, f"d{d_num}", float(d_num), d180, g180 == f"{pref}_{d_num}", g180 == "Control")

    # 3B: Liu 2017 GSE98622 Continuous 2h -> 12m Kidney Bilateral IRI Trajectory
    d986 = decoded_store["GEO.GSE98622.Kidney.IRI_timecourse"]
    g986 = d986["groups"]
    sham_986 = np.isin(g986, ["SHAM4h", "SHAM24h", "NORM3m", "NORM9m", "SHAM12m", "NORM15m"])
    record_trajectory_point("GSE98622_Kidney_IRI_2h_to_12m", "Bilateral_IRI_to_CKD", "0h_Sham", 0.0, d986, sham_986, sham_986)
    for t_lbl, t_d in [
        ("IRI2h", 2.0 / 24.0), ("IRI4h", 4.0 / 24.0), ("IRI24h", 1.0), ("IRI48h", 2.0),
        ("IRI72h", 3.0), ("IRI7d", 7.0), ("IRI14d", 14.0), ("IRI28d", 28.0), ("IRI6mN", 180.0), ("IRI12m", 365.0),
    ]:
        record_trajectory_point("GSE98622_Kidney_IRI_2h_to_12m", "Bilateral_IRI_to_CKD", t_lbl, t_d, d986, g986 == t_lbl, sham_986)

    # 3C: GSE192883 Continuous Warm Ischemia Duration Gradient (Sham, 16..30 min at 24h)
    d192 = decoded_store["GEO.GSE192883.Kidney.IRI_severity"]
    g192 = d192["groups"]
    record_trajectory_point("GSE192883_Kidney_Ischemia_Gradient", "Ischemia_Minutes_24h", "0min_Sham", 0.0, d192, g192 == "Sham-24h", g192 == "Sham-24h")
    for mins in (16, 18, 20, 22, 24, 26, 28, 30):
        record_trajectory_point("GSE192883_Kidney_Ischemia_Gradient", "Ischemia_Minutes_24h", f"{mins}min", float(mins), d192, g192 == f"uIRIx{mins}min-24h", g192 == "Sham-24h")

    # 3D: GSE218997 Young Resolving vs Aged Non-Resolving Bleomycin Lung Fibrosis (d0, d14, d21, d28, d35, d42, d56)
    d218 = decoded_store["GEO.GSE218997.Lung.bleomycin_young_vs_old"]
    g218 = d218["groups"]
    for age_p, arm_lbl in [("young", "Young_Resolving_Bleomycin"), ("old", "Aged_Persistent_Chronic_Bleomycin")]:
        record_trajectory_point("GSE218997_Lung_Bleomycin_Resolution_vs_Chronic", arm_lbl, "d0", 0.0, d218, g218 == f"{age_p}_None_d0", g218 == f"{age_p}_None_d0")
        for dn in (14, 21, 28, 35, 42, 56):
            record_trajectory_point(
                "GSE218997_Lung_Bleomycin_Resolution_vs_Chronic", arm_lbl, f"d{dn}", float(dn),
                d218, g218 == f"{age_p}_Bleomycin_d{dn}", g218 == f"{age_p}_NaCl_d{dn}",
            )

    pd.DataFrame(traj_rows).to_csv(args.out / "TIME_COURSE_TRAJECTORIES.tsv", sep="\t", index=False)
    print(f"[Exp 3] Saved TIME_COURSE_TRAJECTORIES.tsv ({len(traj_rows)} rows)", flush=True)

    # =========================================================================
    # EXPERIMENT 4: Multi-Model Disease Fidelity vs Human Biopsies + In Vivo Drug Reversal (`MODEL_FIDELITY_AND_REVERSAL.tsv`)
    # =========================================================================
    exp4_rows: List[Dict[str, Any]] = []

    def get_contrast_5methods(cid: str, case_m: np.ndarray, ctrl_m: np.ndarray) -> Dict[str, np.ndarray]:
        dat = decoded_store[cid]
        out_d = {}
        for k, lbl in [
            ("dsh_422", "v2_Pred_Phospho_KSEA"),
            ("mrna", "Kinase_mRNA_FoldChange"),
            ("f0_422", "F0_422_Baseline"),
            ("gsea", "GSEA_Pathway"),
            ("progeny", "PROGENy_Pathway"),
        ]:
            _, dv, _ = group_diff_and_tstat(dat[k], case_m, ctrl_m)
            out_d[lbl] = dv
        return out_d

    # Human reference profiles across 5 non-tumor disease organs
    g_h_ipf = decoded_store["GEO.GSE150910.Human.Lung_IPF"]["groups"]
    h_refs = {
        "Human_Lung_IPF_Biopsy (GSE150910, n=206)": get_contrast_5methods("GEO.GSE150910.Human.Lung_IPF", g_h_ipf == "ipf", g_h_ipf == "control"),
        "Human_Heart_DCM_LV_Biopsy (GSE116250, n=51)": get_contrast_5methods("GEO.GSE116250.Human.Heart_HF", decoded_store["GEO.GSE116250.Human.Heart_HF"]["groups"] == "DCM", decoded_store["GEO.GSE116250.Human.Heart_HF"]["groups"] == "NF"),
        "Human_Heart_ICM_LV_Biopsy (GSE116250, n=27)": get_contrast_5methods("GEO.GSE116250.Human.Heart_HF", decoded_store["GEO.GSE116250.Human.Heart_HF"]["groups"] == "ICM", decoded_store["GEO.GSE116250.Human.Heart_HF"]["groups"] == "NF"),
        "Human_Kidney_T2DN_CKD_Biopsy (GSE166239, n=12)": get_contrast_5methods("GEO.GSE166239.Human.Kidney_CKD_T2DN", decoded_store["GEO.GSE166239.Human.Kidney_CKD_T2DN"]["groups"] == "T2DN", decoded_store["GEO.GSE166239.Human.Kidney_CKD_T2DN"]["groups"] == "Ctrl"),
        "Human_Kidney_Native_AKI_Biopsy (GSE139061, n=39)": get_contrast_5methods("GEO.GSE139061.Human.Kidney_AKI", decoded_store["GEO.GSE139061.Human.Kidney_AKI"]["groups"] == "AKI", decoded_store["GEO.GSE139061.Human.Kidney_AKI"]["groups"] == "Control"),
        "Human_Liver_NASH_Biopsy (GSE126848, n=29)": get_contrast_5methods("GEO.GSE126848.Human.Liver_NASH", decoded_store["GEO.GSE126848.Human.Liver_NASH"]["groups"] == "NASH", decoded_store["GEO.GSE126848.Human.Liver_NASH"]["groups"] == "healthy"),
        "Human_Liver_MASLD_Biopsy (GSE246221, n=42)": get_contrast_5methods(
            "GEO.GSE246221.Human.MASLD",
            np.array(["NAFLD" in s for s in decoded_store["GEO.GSE246221.Human.MASLD"]["sids"]]),
            np.array(["Healthy" in s for s in decoded_store["GEO.GSE246221.Human.MASLD"]["sids"]]),
        ),
        "Human_Gut_UC_Biopsy (GSE57945, n=124)": get_contrast_5methods("GEO.GSE57945.Human.Gut_IBD", decoded_store["GEO.GSE57945.Human.Gut_IBD"]["groups"] == "UC", decoded_store["GEO.GSE57945.Human.Gut_IBD"]["groups"] == "Control"),
    }

    s246_m = decoded_store["GEO.GSE246221.Mouse.STZHFD"]["sids"]
    s246_n = decoded_store["GEO.GSE246221.Mouse.32wHFD"]["sids"]

    mouse_disease_models = [
        # Kidney models -> Human T2DN CKD & Native AKI
        ("Kidney", "Kidney_UUO_Fibrosis (GSE330552)", "GEO.GSE330552.Kidney.UUO", decoded_store["GEO.GSE330552.Kidney.UUO"]["groups"] == "UUO", decoded_store["GEO.GSE330552.Kidney.UUO"]["groups"] == "SHAM", ["Human_Kidney_T2DN_CKD_Biopsy (GSE166239, n=12)", "Human_Kidney_Native_AKI_Biopsy (GSE139061, n=39)"]),
        ("Kidney", "Kidney_Severe_Fibrotic_IRI_d14 (GSE180420)", "GEO.GSE180420.Kidney.IRI_adaptive_vs_fibrotic", g180 == "IRI_long_14", g180 == "Control", ["Human_Kidney_T2DN_CKD_Biopsy (GSE166239, n=12)", "Human_Kidney_Native_AKI_Biopsy (GSE139061, n=39)"]),
        ("Kidney", "Kidney_Mild_Reversible_IRI_d14 (GSE180420)", "GEO.GSE180420.Kidney.IRI_adaptive_vs_fibrotic", g180 == "IRI_short_14", g180 == "Control", ["Human_Kidney_T2DN_CKD_Biopsy (GSE166239, n=12)", "Human_Kidney_Native_AKI_Biopsy (GSE139061, n=39)"]),
        ("Kidney", "Kidney_Chronic_IRI_6m_12m (GSE98622)", "GEO.GSE98622.Kidney.IRI_timecourse", np.isin(g986, ["IRI6mN", "IRI12m"]), sham_986, ["Human_Kidney_T2DN_CKD_Biopsy (GSE166239, n=12)"]),
        ("Kidney", "Kidney_FolicAcid_Nephropathy (GSE162446)", "GEO.GSE162446.Kidney.folic_acid", decoded_store["GEO.GSE162446.Kidney.folic_acid"]["groups"] == "WT_FolicAcid", decoded_store["GEO.GSE162446.Kidney.folic_acid"]["groups"] == "WT_Vehicle", ["Human_Kidney_T2DN_CKD_Biopsy (GSE166239, n=12)", "Human_Kidney_Native_AKI_Biopsy (GSE139061, n=39)"]),
        ("Kidney", "Kidney_dbdb_Diabetic_Nephropathy (GSE283610)", "GEO.GSE283610.Kidney.dbdb_DN", decoded_store["GEO.GSE283610.Kidney.dbdb_DN"]["groups"] == "db_db", decoded_store["GEO.GSE283610.Kidney.dbdb_DN"]["groups"] == "db_m", ["Human_Kidney_T2DN_CKD_Biopsy (GSE166239, n=12)"]),
        ("Kidney", "Kidney_Cisplatin_Nephrotoxicity (GSE341828)", "GEO.GSE341828.Kidney.cisplatin", decoded_store["GEO.GSE341828.Kidney.cisplatin"]["groups"] == "Cisplatin", decoded_store["GEO.GSE341828.Kidney.cisplatin"]["groups"] == "Normal", ["Human_Kidney_Native_AKI_Biopsy (GSE139061, n=39)", "Human_Kidney_T2DN_CKD_Biopsy (GSE166239, n=12)"]),
        ("Kidney", "Kidney_APAP_6h_Nephrotoxicity (GSE295115)", "ANCHOR.APAP.Kidney", g_apap == "apap_6h", g_apap == "control", ["Human_Kidney_T2DN_CKD_Biopsy (GSE166239, n=12)", "Human_Kidney_Native_AKI_Biopsy (GSE139061, n=39)"]),
        # Lung models -> Human IPF Biopsy (GSE150910)
        ("Lung", "Lung_Repetitive_Bleomycin_IPF (GSE301216)", "GEO.GSE301216.Lung.bleomycin_single_vs_repetitive", decoded_store["GEO.GSE301216.Lung.bleomycin_single_vs_repetitive"]["groups"] == "Repetitive_BLEO-IPF_Vehicle", decoded_store["GEO.GSE301216.Lung.bleomycin_single_vs_repetitive"]["groups"] == "CTRL_Vehicle", ["Human_Lung_IPF_Biopsy (GSE150910, n=206)"]),
        ("Lung", "Lung_SingleDose_Bleomycin_IPF (GSE301216)", "GEO.GSE301216.Lung.bleomycin_single_vs_repetitive", decoded_store["GEO.GSE301216.Lung.bleomycin_single_vs_repetitive"]["groups"] == "Single_dose_BLEO-IPF_Vehicle", decoded_store["GEO.GSE301216.Lung.bleomycin_single_vs_repetitive"]["groups"] == "CTRL_Vehicle", ["Human_Lung_IPF_Biopsy (GSE150910, n=206)"]),
        ("Lung", "Lung_Aged_Persistent_Bleomycin_d42_56 (GSE218997)", "GEO.GSE218997.Lung.bleomycin_young_vs_old", np.isin(g218, ["old_Bleomycin_d42", "old_Bleomycin_d56"]), np.isin(g218, ["old_NaCl_d42", "old_NaCl_d56"]), ["Human_Lung_IPF_Biopsy (GSE150910, n=206)"]),
        ("Lung", "Lung_Young_Resolving_Bleomycin_d42_56 (GSE218997)", "GEO.GSE218997.Lung.bleomycin_young_vs_old", np.isin(g218, ["young_Bleomycin_d42", "young_Bleomycin_d56"]), np.isin(g218, ["young_NaCl_d42", "young_NaCl_d56"]), ["Human_Lung_IPF_Biopsy (GSE150910, n=206)"]),
        ("Lung", "Lung_Bleomycin_Standard_d21 (GSE308578)", "GEO.GSE308578.Lung.bleomycin_nintedanib", decoded_store["GEO.GSE308578.Lung.bleomycin_nintedanib"]["groups"] == "BLEO-IPF_Nintedanib_Vehicle", decoded_store["GEO.GSE308578.Lung.bleomycin_nintedanib"]["groups"] == "CTRL_Vehicle", ["Human_Lung_IPF_Biopsy (GSE150910, n=206)"]),
        # Liver models -> Human NASH & MASLD Biopsies
        ("Liver", "Liver_STZHFD_MASH (GSE246221)", "GEO.GSE246221.Mouse.STZHFD", np.array([("STZHFD" in s) and ("_T" not in s) and ("Batch1_" in s or "Batch2_" in s) for s in s246_m]), np.array([("Control" in s) or ("SCDonly" in s) for s in s246_m]), ["Human_Liver_MASLD_Biopsy (GSE246221, n=42)", "Human_Liver_NASH_Biopsy (GSE126848, n=29)"]),
        ("Liver", "Liver_CDAA_Progressive_MASH (GSE322720)", "GEO.GSE322720.Liver.CCl4_CDAA", decoded_store["GEO.GSE322720.Liver.CCl4_CDAA"]["groups"] == "CDAA-Pro", decoded_store["GEO.GSE322720.Liver.CCl4_CDAA"]["groups"] == "NCD", ["Human_Liver_NASH_Biopsy (GSE126848, n=29)", "Human_Liver_MASLD_Biopsy (GSE246221, n=42)"]),
        ("Liver", "Liver_CCl4_Fibrosis (GSE322720)", "GEO.GSE322720.Liver.CCl4_CDAA", decoded_store["GEO.GSE322720.Liver.CCl4_CDAA"]["groups"] == "CCl4", decoded_store["GEO.GSE322720.Liver.CCl4_CDAA"]["groups"] == "Oil", ["Human_Liver_NASH_Biopsy (GSE126848, n=29)", "Human_Liver_MASLD_Biopsy (GSE246221, n=42)"]),
        ("Liver", "Liver_BDL_Cholestatic_Fibrosis (GSE235623)", "GEO.GSE235623.Liver.BDL_MERTKi", decoded_store["GEO.GSE235623.Liver.BDL_MERTKi"]["groups"] == "BDL_DMSO", decoded_store["GEO.GSE235623.Liver.BDL_MERTKi"]["groups"] == "Sham_DMSO", ["Human_Liver_NASH_Biopsy (GSE126848, n=29)"]),
        ("Liver", "Liver_32w_PureHFD (GSE246221_new)", "GEO.GSE246221.Mouse.32wHFD", np.array(["HFDonly" in s for s in s246_n]), np.array(["SCDonly" in s for s in s246_n]), ["Human_Liver_MASLD_Biopsy (GSE246221, n=42)", "Human_Liver_NASH_Biopsy (GSE126848, n=29)"]),
        ("Liver", "Liver_Short_HFD_Steatosis (GSE351765)", "GEO.GSE351765.Liver.HFD", decoded_store["GEO.GSE351765.Liver.HFD"]["groups"] == "HFD", decoded_store["GEO.GSE351765.Liver.HFD"]["groups"] == "CON", ["Human_Liver_NASH_Biopsy (GSE126848, n=29)"]),
        # Heart Failure models -> Human Failing LV Myocardium (DCM & ICM, GSE116250)
        ("Heart", "Heart_TAC_PressureOverload (GSE329403)", "GEO.GSE329403.Heart.TAC", g_tac329 == "TAC_WT", g_tac329 == "Sham_WT", ["Human_Heart_DCM_LV_Biopsy (GSE116250, n=51)", "Human_Heart_ICM_LV_Biopsy (GSE116250, n=27)"]),
        ("Heart", "Heart_TAC_PressureOverload (GSE234867)", "GEO.GSE234867.Heart.TAC", decoded_store["GEO.GSE234867.Heart.TAC"]["groups"] == "TAC+Vector", decoded_store["GEO.GSE234867.Heart.TAC"]["groups"] == "Sham", ["Human_Heart_DCM_LV_Biopsy (GSE116250, n=51)", "Human_Heart_ICM_LV_Biopsy (GSE116250, n=27)"]),
        ("Heart", "Heart_AngII_Infusion (GSE234867)", "GEO.GSE234867.Heart.AngII", decoded_store["GEO.GSE234867.Heart.AngII"]["groups"] == "AngII+Vector", decoded_store["GEO.GSE234867.Heart.AngII"]["groups"] == "Saline", ["Human_Heart_DCM_LV_Biopsy (GSE116250, n=51)", "Human_Heart_ICM_LV_Biopsy (GSE116250, n=27)"]),
        ("Heart", "Heart_AngII_Infusion (GSE285383)", "GEO.GSE285383.Heart.AngII", decoded_store["GEO.GSE285383.Heart.AngII"]["groups"] == "AngII", decoded_store["GEO.GSE285383.Heart.AngII"]["groups"] == "Control", ["Human_Heart_DCM_LV_Biopsy (GSE116250, n=51)"]),
        # Colon -> Human UC Biopsy
        ("Colon", "Colon_DSS_Colitis (GSE352494)", "GEO.GSE352494.Colon.DSS", decoded_store["GEO.GSE352494.Colon.DSS"]["groups"] == "DSS", decoded_store["GEO.GSE352494.Colon.DSS"]["groups"] == "healthy", ["Human_Gut_UC_Biopsy (GSE57945, n=124)"]),
    ]

    for org_nm, m_lbl, m_cid, m_cs, m_ct, h_lbls in mouse_disease_models:
        if int(m_cs.sum()) < 2 or int(m_ct.sum()) < 2:
            continue
        m_vecs = get_contrast_5methods(m_cid, m_cs, m_ct)
        for h_lbl in h_lbls:
            h_vecs = h_refs[h_lbl]
            for meth in ("v2_Pred_Phospho_KSEA", "Kinase_mRNA_FoldChange", "F0_422_Baseline", "GSEA_Pathway", "PROGENy_Pathway"):
                vm, vh = m_vecs[meth], h_vecs[meth]
                ok = np.isfinite(vm) & np.isfinite(vh) & (np.abs(vm) > 1e-8) & (np.abs(vh) > 1e-8)
                if int(ok.sum()) < 8:
                    continue
                pr, pp = stats.pearsonr(vm[ok], vh[ok])
                sr, sp = stats.spearmanr(vm[ok], vh[ok])
                # AUROC for recovering top-quartile upregulated vs downregulated human disease kinases
                thr_h = float(np.nanpercentile(np.abs(vh[ok]), 70.0))
                h_sig = ok & (np.abs(vh) >= thr_h)
                auroc_h, auprc_h = safe_auroc_auprc((vh[h_sig] > 0).astype(int), vm[h_sig])
                exp4_rows.append({
                    "analysis_type": "Model_Fidelity_vs_Human_Patients",
                    "organ": org_nm, "mouse_model_or_drug": m_lbl, "human_or_disease_reference": h_lbl,
                    "method": meth, "n_kinases": int(ok.sum()),
                    "spearman_rho": round(float(sr), 4), "spearman_p": float(sp),
                    "pearson_r": round(float(pr), 4), "pearson_p": float(pp),
                    "human_driver_auroc": round(float(auroc_h), 4) if np.isfinite(auroc_h) else np.nan,
                    "human_driver_auprc": round(float(auprc_h), 4) if np.isfinite(auprc_h) else np.nan,
                    "target_kinases": "", "target_mrna_log2fc": np.nan, "target_v2_delta": np.nan,
                })

    # Part 4B: In Vivo Drug Pharmacodynamic Target Suppression & Global Pathological Kinome Reversal
    reversal_specs = [
        ("Lung", "Bleomycin_IPF + Nintedanib (GSE308578)", "GEO.GSE308578.Lung.bleomycin_nintedanib", "BLEO-IPF_Nintedanib_Vehicle", "CTRL_Vehicle", "BLEO-IPF_Nintedanib", ["FGFR1", "FGFR2", "PDGFRA", "PDGFRB", "KDR", "FLT1"]),
        ("Lung", "AE-PF_Bleomycin + Nintedanib_Liposome (GSE303579)", "GEO.GSE303579.Lung.bleomycin_nintedanib_liposome", "AE", "con", "RHL", ["FGFR1", "FGFR2", "PDGFRA", "PDGFRB", "KDR", "FLT1"]),
        ("Liver", "BDL_Fibrosis + UNC569_MERTKi (GSE235623)", "GEO.GSE235623.Liver.BDL_MERTKi", "BDL_DMSO", "Sham_DMSO", "BDL_UNC", ["MERTK", "AXL", "TYRO3"]),
        ("Lung", "Bleomycin_Fibrosis + UNC569_MERTKi (GSE235623)", "GEO.GSE235623.Lung.bleomycin_MERTKi", "Bleo_DMSO", "Sham_DMSO", "Bleo_UNC", ["MERTK", "AXL", "TYRO3"]),
        ("Kidney", "UUO_Fibrosis + UNC569_MERTKi (GSE235623)", "GEO.GSE235623.Kidney.UUO_MERTKi", "UUO_DMSO", "Sham_DMSO", "UUO_UNC", ["MERTK", "AXL", "TYRO3"]),
        ("Kidney", "Tsc2_PKD + Rapamycin (GSE244072)", "GEO.GSE244072.Kidney.rapamycin", "KSP_TscDMSO", "KSP_CtrlDMSO", "KSP_TscRAPA", ["MTOR", "RPS6KB1", "RPS6KB2"]),
        ("Brain", "5xFAD_AD + Tofacitinib_JAKi (GSE272693)", "GEO.GSE272693.Cortex.tofacitinib", "CX_5xFAD_Sham", "CX_WT_Sham", "CX_5xFAD_Tofa", ["JAK1", "JAK2", "JAK3"]),
        ("Liver", "Liver_Gefitinib_EGFRi_Fibrosis (GSE240398)", "GEO.GSE240398.Liver.gefitinib", "Model", "Control", "Treat", ["EGFR", "ERBB2"]),
    ]
    for org_nm, rev_lbl, r_cid, dis_g, ctrl_g, drug_g, tgts in reversal_specs:
        dat = decoded_store[r_cid]
        gr = dat["groups"]
        m_dis, m_ct, m_dr = (gr == dis_g), (gr == ctrl_g), (gr == drug_g)
        if int(m_dis.sum()) < 2 or int(m_ct.sum()) < 2 or int(m_dr.sum()) < 2:
            continue
        v_dis = get_contrast_5methods(r_cid, m_dis, m_ct)    # Disease vs Healthy
        v_rev = get_contrast_5methods(r_cid, m_dr, m_dis)    # Disease+Drug vs Disease+Vehicle
        diff_mrna_dr, _, _ = group_diff_and_tstat(dat["mrna"], m_dr, m_dis)
        t_idxs = [j for j, hk in enumerate(raw_hgnc_422) if hk in set(tgts)]
        tgt_mrna_fc = float(np.nanmean(diff_mrna_dr[t_idxs])) if t_idxs else np.nan

        for meth in ("v2_Pred_Phospho_KSEA", "Kinase_mRNA_FoldChange", "F0_422_Baseline", "GSEA_Pathway", "PROGENy_Pathway"):
            vd, vr = v_dis[meth], v_rev[meth]
            ok = np.isfinite(vd) & np.isfinite(vr) & (np.abs(vd) > 1e-8) & (np.abs(vr) > 1e-8)
            if int(ok.sum()) < 8:
                continue
            # Note: Reversal means Drug_vs_Disease opposes Disease_vs_Healthy (`rho < 0`, or `-vr` positively correlates with `vd`!)
            sr_rev, sp_rev = stats.spearmanr(-vr[ok], vd[ok])
            pr_rev, pp_rev = stats.pearsonr(-vr[ok], vd[ok])
            thr_d = float(np.nanpercentile(np.abs(vd[ok]), 70.0))
            d_sig = ok & (np.abs(vd) >= thr_d)
            auroc_r, auprc_r = safe_auroc_auprc((vd[d_sig] > 0).astype(int), -vr[d_sig])
            tgt_meth_d = float(np.nanmean(vr[t_idxs])) if t_idxs else np.nan
            exp4_rows.append({
                "analysis_type": "InVivo_Drug_Reversal_PD",
                "organ": org_nm, "mouse_model_or_drug": rev_lbl,
                "human_or_disease_reference": f"{dis_g}_vs_{ctrl_g} reversed by {drug_g}",
                "method": meth, "n_kinases": int(ok.sum()),
                "spearman_rho": round(float(sr_rev), 4), "spearman_p": float(sp_rev),
                "pearson_r": round(float(pr_rev), 4), "pearson_p": float(pp_rev),
                "human_driver_auroc": round(float(auroc_r), 4) if np.isfinite(auroc_r) else np.nan,
                "human_driver_auprc": round(float(auprc_r), 4) if np.isfinite(auprc_r) else np.nan,
                "target_kinases": ",".join(tgts),
                "target_mrna_log2fc": round(tgt_mrna_fc, 4) if np.isfinite(tgt_mrna_fc) else np.nan,
                "target_v2_delta": round(tgt_meth_d, 4) if np.isfinite(tgt_meth_d) else np.nan,
            })

    pd.DataFrame(exp4_rows).to_csv(args.out / "MODEL_FIDELITY_AND_REVERSAL.tsv", sep="\t", index=False)
    pd.DataFrame(pred_sample_rows).to_csv(args.out / "predictions.tsv", sep="\t", index=False)

    # Summarize headline metrics into metrics.json
    df1 = pd.DataFrame(exp1_rows)
    df2 = pd.DataFrame(exp2_rows)
    df4 = pd.DataFrame(exp4_rows)

    def _med_e2(m_nm: str, col: str, p_cls: Optional[str] = None) -> float:
        sub = df2[df2["method"] == m_nm]
        if p_cls:
            sub = sub[sub["perturbation_class"] == p_cls]
        return round(float(sub[col].mean() if col.startswith("hit_") else sub[col].median()), 4) if len(sub) else np.nan

    metrics = {
        "n_new_cohorts_decoded": 64,
        "exp1_apap_site_total_r_v2": float(df1.loc[(df1["experiment_id"] == "Kidney_APAP_6h_vs_0h") & (df1["method"] == "v2_Pred_Total_Phospho (Y_total)"), "total_phospho_pearson_r"].iloc[0]),
        "exp1_apap_site_net_r_v2": float(df1.loc[(df1["experiment_id"] == "Kidney_APAP_6h_vs_0h") & (df1["method"] == "v2_Pred_Net_Phospho (D_shared)"), "net_phospho_pearson_r"].iloc[0]),
        "exp1_apap_site_total_r_mrna": float(df1.loc[(df1["experiment_id"] == "Kidney_APAP_6h_vs_0h") & (df1["method"] == "Parent_mRNA_FoldChange"), "total_phospho_pearson_r"].iloc[0]),
        "exp1_insulin_site_total_r_v2": float(df1.loc[(df1["experiment_id"] == "Liver_Insulin_Mean60_240m_vs_PBS") & (df1["method"] == "v2_Pred_Total_Phospho (Y_total)"), "total_phospho_pearson_r"].iloc[0]),
        "exp1_unx24_site_total_r_v2": float(df1.loc[(df1["experiment_id"] == "Kidney_UnX_24h_WholeKidney") & (df1["method"] == "v2_Pred_Total_Phospho (Y_total)"), "total_phospho_pearson_r"].iloc[0]),
        "exp1_unx72_site_total_r_v2": float(df1.loc[(df1["experiment_id"] == "Kidney_UnX_72h_WholeKidney") & (df1["method"] == "v2_Pred_Total_Phospho (Y_total)"), "total_phospho_pearson_r"].iloc[0]),
        "exp2_all_v2_ksea_top5_rate": _med_e2("v2_Pred_Phospho_KSEA", "hit_top5"),
        "exp2_all_v2_ksea_top10pct_rate": _med_e2("v2_Pred_Phospho_KSEA", "hit_top10pct_42"),
        "exp2_all_v2_ksea_med_auroc": _med_e2("v2_Pred_Phospho_KSEA", "auroc_422"),
        "exp2_all_mrna_top5_rate": _med_e2("Kinase_mRNA_FoldChange", "hit_top5"),
        "exp2_all_mrna_med_auroc": _med_e2("Kinase_mRNA_FoldChange", "auroc_422"),
        "exp2_drug_v2_ksea_top10pct_rate": _med_e2("v2_Pred_Phospho_KSEA", "hit_top10pct_42", "InVivo_Drug"),
        "exp2_drug_v2_ksea_med_auroc": _med_e2("v2_Pred_Phospho_KSEA", "auroc_422", "InVivo_Drug"),
        "exp2_drug_mrna_top10pct_rate": _med_e2("Kinase_mRNA_FoldChange", "hit_top10pct_42", "InVivo_Drug"),
        "exp2_drug_mrna_med_auroc": _med_e2("Kinase_mRNA_FoldChange", "auroc_422", "InVivo_Drug"),
        "exp2_all50_gsea_med_auroc": _med_e2("GSEA_Pathway", "auroc_422"),
        "exp2_all50_progeny_med_auroc": _med_e2("PROGENy_Pathway", "auroc_422"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[ALL 4 EXPERIMENTS COMPLETE] {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
