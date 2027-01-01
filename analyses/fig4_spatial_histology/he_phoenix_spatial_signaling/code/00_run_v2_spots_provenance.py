#!/usr/bin/env python3
"""Run frozen phosphoproteomic inference on histology-predicted and measured Visium spatial spots.

Processes single spots and radius-2 count-summed neighborhoods from held-out Path2Space predictions
and matched Visium transcripts through the ensemble to materialize site-level predictions,
parent-protein baselines, and substrate-based KSEA scores using OmniPath and PhosphoSitePlus
priors. Saves compressed spot arrays for evaluating histology-to-signaling reconstruction fidelity.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import scipy.sparse as sp
import torch


def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        return Path("/set_SCP2000_RAW_COHORTS_ROOT")
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


def build_ksea_projection(
    site_keys: Sequence[str],
    site_genes: Sequence[str],
    enzyme_hgnc: Sequence[str],
    enzyme_names: Sequence[str],
    root: Path,
    bundle_path: Path,
    min_substrates: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build substrate-based KSEA projection matrix W_ksea ([n_sites, n_kinases])."""
    sk_list = [str(k).strip() for k in site_keys]
    sg_list = [str(g).strip().upper() for g in site_genes]
    sk_to_i = {k: i for i, k in enumerate(sk_list)}
    gs_to_i: Dict[str, List[int]] = defaultdict(list)
    for i, (k, g) in enumerate(zip(sk_list, sg_list)):
        if g and ":" in k:
            for tok in k.split(":", 1)[1].split("_"):
                gs_to_i[f"{g}:{tok}"].append(i)

    kin_cols: Dict[str, set] = defaultdict(set)
    loaded = False
    op_path = root / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv"
    ksp_path = root / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
    if op_path.is_file():
        op = pd.read_csv(op_path, sep="\t")
        if "modification" in op.columns:
            op = op[op["modification"] == "phosphorylation"]
        for r in op.itertuples(index=False):
            kg = str(getattr(r, "enzyme_genesymbol", "")).strip().upper()
            sk = f"{getattr(r, 'substrate', '')}:{getattr(r, 'residue_type', '')}{getattr(r, 'residue_offset', '')}"
            if sk in sk_to_i:
                kin_cols[kg].add(sk_to_i[sk])
        loaded = True
    if ksp_path.is_file():
        ksp = pd.read_csv(ksp_path, sep="\t")
        for kg, sg, ss, hs in zip(ksp["kinase_gene"], ksp["substrate_gene"], ksp["substrate_site"], ksp["has_site"]):
            if bool(hs):
                kin_cols[str(kg).strip().upper()].update(gs_to_i.get(f"{str(sg).strip().upper()}:{str(ss).strip()}", []))
        loaded = True
    if not loaded:
        from scp2000.bundle import resolve_assets_path
        assets_p = resolve_assets_path(None, bundle_path=bundle_path)
        with np.load(assets_p, allow_pickle=False) as az:
            for kg, us in zip(az["psp_edge_kinases"].astype(str), az["psp_edge_uniprot_sites"].astype(str)):
                if us in sk_to_i:
                    kin_cols[kg.strip().upper()].add(sk_to_i[us])

    hgnc = [str(x).strip().upper() for x in enzyme_hgnc]
    enz = [str(x).strip() for x in enzyme_names]
    W = np.zeros((len(sk_list), len(hgnc)), dtype=np.float32)
    valid = np.zeros(len(hgnc), dtype=bool)
    n_subs = np.zeros(len(hgnc), dtype=np.int32)
    for j, hk in enumerate(hgnc):
        cs = sorted(kin_cols.get(hk, ()))
        if enz[j].upper().endswith("_TYR"):
            cs = [c for c in cs if ":Y" in sk_list[c]]
        n_subs[j] = len(cs)
        if len(cs) >= min_substrates:
            W[cs, j] = 1.0 / math.sqrt(float(len(cs)))
            valid[j] = True
    return W, valid, n_subs


def compute_ksea_from_y_total(Y_total: np.ndarray, W_ksea: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Compute classical z-score KSEA `(mean_sub - mean_bg) * sqrt(m) / sd_bg` per spot."""
    Y = np.asarray(Y_total, dtype=np.float64)
    mu = np.nanmean(Y, axis=1, keepdims=True)
    sd = np.maximum(np.nanstd(Y, axis=1, ddof=1, keepdims=True), 1e-8)
    Z = np.nan_to_num((Y - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    out = (Z @ W_ksea).astype(np.float32)
    out[:, ~valid_mask] = np.nan
    return out


def main() -> int:
    root = _scp2000_raw_cohorts_root()
    base = root / "experiments/bulk/scp2000_release"
    d_dir = base / "he_path2space"
    o_dir = Path(os.environ.get("SPOT_DIR", str(d_dir / "spot_lopo")))
    repo_root = Path(__file__).resolve().parents[4]
    for p in (str(repo_root / "analyses/_shared"), str(repo_root / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from v2_inference import V2Runner

    bundle = Path(os.environ.get("SCP2000_BUNDLE_PATH", "weights/scp2000_frozen_ensemble.pt"))
    z = np.load(o_dir / os.environ.get("SPOT_PRED", "spot_heldout_pred.npz"), allow_pickle=True)
    genes = [str(g) for g in z["genes"]]
    slide = z["slide"].astype(str)
    grid = z["grid"]
    counts = {
        "meas": np.rint(10 ** z["measured"].astype(np.float64) - 1).clip(0).astype(np.float32),
        "pred": np.maximum(10 ** z["pred"].astype(np.float64) - 1, 0).astype(np.float32),
    }
    us = sorted(set(slide))
    gid = np.array([1001 + us.index(s) for s in slide], np.int64)
    rows, cols = [], []
    for s in us:
        m = np.flatnonzero(slide == s)
        tr = cKDTree(grid[m])
        for i, nb in zip(m, tr.query_ball_point(grid[m], r=2.0)):
            rows += [i] * len(nb)
            cols += list(m[nb])
    nb_mat = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(slide), len(slide)))
    print("spots", len(slide), "median neighbourhood size", np.median(np.asarray(nb_mat.sum(1)).ravel()), flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runner = V2Runner(bundle, None, ws=root, code_root=root, device=dev)
    emap = pd.read_csv(repo_root / "src/shared_program/kinase_hgnc_reference.tsv", sep="\t")
    enz_hgnc = [str(x).strip().upper() for x in emap["hgnc_symbol"]]
    enz_names = [str(x) for x in runner.enzyme_names_422]
    skeys = [str(x) for x in runner.scored_site_keys]
    sgenes = [runner.uniprot_acc_to_gene.get(k.split(":", 1)[0], "") for k in skeys]
    W_ksea, ksea_valid, ksea_n_subs = build_ksea_projection(skeys, sgenes, enz_hgnc, enz_names, root, bundle, min_substrates=5)

    np.savez(
        o_dir / "v2_meta.npz",
        enz=np.array(enz_names).astype(str),
        enz_hgnc=np.array(enz_hgnc).astype(str),
        ksea_valid=ksea_valid,
        ksea_n_substrates=ksea_n_subs,
    )
    for level in ("spot", "nb2"):
        for arm, X in counts.items():
            t0 = time.time()
            Xl = X if level == "spot" else np.asarray(nb_mat @ X, dtype=np.float32)
            rz, aud = runner.map_rna_to_fit_z(Xl, genes, input_kind="raw_counts")
            aud = {k: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else str(v)) for k, v in aud.items()}
            o = runner.predict(rz, gid, batch_size=64, h_anc_ref="fit", materialize_sites=True)
            Y_total = np.asarray(o["Y"], dtype=np.float32)
            Y_ksea = compute_ksea_from_y_total(Y_total, W_ksea, ksea_valid)
            F0_mat = np.asarray(o["F0"], np.float32) if "F0" in o else np.zeros((len(slide), 1), dtype=np.float32)
            F0_ksea = compute_ksea_from_y_total(F0_mat, W_ksea, ksea_valid) if F0_mat.shape[1] == W_ksea.shape[0] else np.full_like(Y_ksea, np.nan)
            np.savez(
                o_dir / f"v2_{arm}_{level}.npz",
                Y_KSEA=Y_ksea,
                F0_KSEA=F0_ksea,
                ksea_valid=ksea_valid,
                ksea_n_substrates=ksea_n_subs,
                F0=F0_mat,
                fit_z=rz.astype(np.float32),
                audit=json.dumps(aud),
            )
            print(
                level, arm,
                {k: aud.get(k) for k in ("genes_matched", "fit_z_std", "fit_z_gt6sd_rate")},
                f"ksea_covered={int(ksea_valid.sum())}/{len(ksea_valid)}",
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    print("V2_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
