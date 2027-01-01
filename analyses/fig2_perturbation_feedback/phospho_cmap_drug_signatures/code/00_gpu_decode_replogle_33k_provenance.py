#!/usr/bin/env python3
"""Materialize calibrated 33,101-site virtual phosphoproteomes for Replogle K562 genome-wide and essential Perturb-seq screens.

Runs chunked uncentered float32 ensemble inference in low memory, applies gemgroup depth de-trending and cell-count heteroscedastic calibration on core controls, and aggregates constructs via inverse-variance weighting. This produces full-site genetic perturbation references for drug-signature connectivity analysis.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
import torch
torch.set_num_threads(max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # type: ignore[assignment]

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import sys
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd

WS = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]

for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v2_inference as V2I
import importlib.util as _ilu05
_sp04 = _ilu05.spec_from_file_location("run_perturbseq_virtual_phospho_20261129", str(Path(__file__).resolve().parents[4] / "analyses/fig2_perturbation_feedback/perturbseq_decryptm/code/00_gpu_decode_perturbseq_provenance.py"))
_m04 = _ilu05.module_from_spec(_sp04)
sys.modules["run_perturbseq_virtual_phospho_20261129"] = _m04
_sp04.loader.exec_module(_m04)
from prep_cmap_sciplex_tahoe_20261129 import map_matrix_to_fit_z_fast
from run_perturbseq_virtual_phospho_20261129 import (
    build_gemgroup_design,
    calibrate_readout_matrix,
    parse_replogle_obs_id,
)

BUNDLE_PATH = WS / "weights/scp2000_frozen_ensemble.pt"
REPLOGLE_GWPS = WS / "01_data/01_raw/perturb_seq/replogle_2022_figshare20029387/K562_gwps_raw_bulk_01.h5ad"
REPLOGLE_ESS = WS / "01_data/01_raw/perturb_seq/replogle_2022_figshare20029387/K562_essential_raw_bulk_01.h5ad"
ATLAS_H5 = WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5"


def aggregate_constructs_vectorized(kd_rows: np.ndarray, target_genes: np.ndarray, delta_mat: np.ndarray, sigma_mat: np.ndarray):
    gene_to_rows = defaultdict(list)
    for r_i in kd_rows:
        gene_to_rows[str(target_genes[r_i])].append(int(r_i))
    uniq_genes = sorted(gene_to_rows.keys())
    G = len(uniq_genes)
    D = delta_mat.shape[1]

    single_gis, single_ris = [], []
    multi_items = []
    for gi, g in enumerate(uniq_genes):
        rr = gene_to_rows[g]
        if len(rr) == 1:
            single_gis.append(gi)
            single_ris.append(rr[0])
        else:
            multi_items.append((gi, rr))

    out_d = np.empty((G, D), dtype=np.float16)
    out_z = np.empty((G, D), dtype=np.float16)
    if single_gis:
        sg = np.asarray(single_gis, dtype=np.int64)
        sr = np.asarray(single_ris, dtype=np.int64)
        dv = delta_mat[sr]
        sv = np.maximum(sigma_mat[sr], 1e-8)
        out_d[sg] = dv.astype(np.float16)
        out_z[sg] = (dv / sv).astype(np.float16)

    for gi, rr in multi_items:
        d_sub = delta_mat[rr].astype(np.float64)
        s_sub = sigma_mat[rr].astype(np.float64)
        w = 1.0 / np.maximum(s_sub ** 2, 1e-12)
        w_sum = np.maximum(w.sum(axis=0), 1e-12)
        num = (w * d_sub).sum(axis=0)
        out_d[gi] = (num / w_sum).astype(np.float16)
        out_z[gi] = (num / np.sqrt(w_sum)).astype(np.float16)
    return uniq_genes, out_d, out_z


def decode_screen_33k(runner: V2I.V2Runner, h5ad_p: Path, gid: int, is_smoke: bool) -> dict:
    t0 = time.time()
    adata = ad.read_h5ad(h5ad_p)
    X_raw = np.maximum(np.asarray(adata.X, dtype=np.float32), 0.0)
    obs = adata.obs.copy()
    obs_ids = [str(x) for x in obs.index]
    gene_names = [str(x).strip().upper() for x in adata.var["gene_name"]]
    del adata
    gc.collect()

    parsed = [parse_replogle_obs_id(oid) for oid in obs_ids]
    target_genes = np.array([p[0] for p in parsed], dtype=object)
    is_nt_any = np.array([p[1] for p in parsed], dtype=bool)
    core_nt = obs["core_control"].to_numpy(dtype=bool) & np.isfinite(obs["num_cells_filtered"].to_numpy(dtype=np.float64))

    if is_smoke:
        nt_i = np.flatnonzero(core_nt)[:24]
        kd_i = np.flatnonzero(~is_nt_any)[:32]
        keep = np.unique(np.concatenate([nt_i, kd_i]))
        X_raw = X_raw[keep]
        obs = obs.iloc[keep].copy()
        target_genes = target_genes[keep]
        is_nt_any = is_nt_any[keep]
        core_nt = core_nt[keep]

    ncells = obs["num_cells_filtered"].to_numpy(dtype=np.float64)
    cnv_z = obs["cnv_score_z"].to_numpy(dtype=np.float64)

    # Fast vectorized mapping (exact same arithmetic as V2Runner.map_rna_to_fit_z, 3s vs 12m!)
    rna_z, audit = map_matrix_to_fit_z_fast(runner.proj, X_raw, gene_names)
    del X_raw
    gc.collect()
    print(f"[gid={gid}] Mapped {len(rna_z)} rows in {time.time()-t0:.1f}s", flush=True)

    N = len(rna_z)
    D = 33101
    # Store raw predictions in float16 (~0.74 GB per array instead of 18 GB!)
    y_raw = np.empty((N, D), dtype=np.float16)
    dsh_raw = np.empty((N, D), dtype=np.float16)
    f0_raw = np.empty((N, D), dtype=np.float16)

    sum_y, sum_y2, sum_d2 = 0.0, 0.0, 0.0
    row_blk = 1024
    for r0 in range(0, N, row_blk):
        r1 = min(r0 + row_blk, N)
        rz_b = rna_z[r0:r1]
        gids_b = np.full(r1 - r0, gid, dtype=np.int64)
        pred_b = runner.predict(rz_b, gids_b, materialize_sites=True, batch_size=256)
        yb = pred_b["Y"]
        db = pred_b["D_shared"]
        fb = pred_b["F0"]
        sum_y += float(np.sum(yb, dtype=np.float64))
        sum_y2 += float(np.sum(yb.astype(np.float64) ** 2))
        sum_d2 += float(np.sum(db.astype(np.float64) ** 2))
        y_raw[r0:r1] = yb.astype(np.float16)
        dsh_raw[r0:r1] = db.astype(np.float16)
        f0_raw[r0:r1] = fb.astype(np.float16)
        del pred_b, yb, db, fb
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del rna_z
    gc.collect()

    tot_el = float(N * D)
    raw_y_mean = sum_y / tot_el
    raw_y_sd = float(np.sqrt(max(sum_y2 / tot_el - raw_y_mean ** 2, 0.0)))
    raw_dsh_sd = float(np.sqrt(max(sum_d2 / tot_el, 0.0)))
    print(f"[gid={gid}] GPU forward done in {time.time()-t0:.1f}s | Y_mean={raw_y_mean:.4f}, Y_sd={raw_y_sd:.4f}", flush=True)

    X_batch, _ = build_gemgroup_design(obs, core_nt)
    kd_rows = np.flatnonzero(~is_nt_any)
    uniq_genes = sorted({str(target_genes[r_i]) for r_i in kd_rows})
    n_kd = len(uniq_genes)

    g_z_Y = np.empty((n_kd, D), dtype=np.float16)
    g_d_Y = np.empty((n_kd, D), dtype=np.float16)
    g_z_Dsh = np.empty((n_kd, D), dtype=np.float16)
    g_d_Dsh = np.empty((n_kd, D), dtype=np.float16)
    g_z_F0 = np.empty((n_kd, D), dtype=np.float16)

    chunk = 4096
    sens_first = {}
    for c0 in range(0, D, chunk):
        c1 = min(c0 + chunk, D)
        dy, _, sy, s_y = calibrate_readout_matrix(y_raw[:, c0:c1].astype(np.float32), core_nt, ncells, X_batch, cnv_z)
        if c0 == 0:
            sens_first = s_y
        g_order, gd_y, gz_y = aggregate_constructs_vectorized(kd_rows, target_genes, dy, sy)
        assert g_order == uniq_genes
        g_d_Y[:, c0:c1] = gd_y
        g_z_Y[:, c0:c1] = gz_y
        del dy, sy, gd_y, gz_y

        dd, _, sd, _ = calibrate_readout_matrix(dsh_raw[:, c0:c1].astype(np.float32), core_nt, ncells, X_batch, cnv_z)
        _, gd_d, gz_d = aggregate_constructs_vectorized(kd_rows, target_genes, dd, sd)
        g_d_Dsh[:, c0:c1] = gd_d
        g_z_Dsh[:, c0:c1] = gz_d
        del dd, sd, gd_d, gz_d

        df0, _, sf0, _ = calibrate_readout_matrix(f0_raw[:, c0:c1].astype(np.float32), core_nt, ncells, X_batch, cnv_z)
        _, _, gz_f = aggregate_constructs_vectorized(kd_rows, target_genes, df0, sf0)
        g_z_F0[:, c0:c1] = gz_f
        del df0, sf0, gz_f
        gc.collect()

    del y_raw, dsh_raw, f0_raw
    gc.collect()
    print(f"[33k Decode gid={gid}] ALL DONE in {time.time()-t0:.1f}s | cal_nt_sd={sens_first.get('cal_nt_sd')}", flush=True)
    return {
        "kd_genes": uniq_genes,
        "z_Y": g_z_Y,
        "d_Y": g_d_Y,
        "z_Dsh": g_z_Dsh,
        "d_Dsh": g_d_Dsh,
        "z_F0": g_z_F0,
        "raw_y_mean": round(raw_y_mean, 4),
        "raw_y_sd": round(raw_y_sd, 4),
        "raw_dsh_sd": round(raw_dsh_sd, 4),
        "cal_nt_sd": sens_first.get("cal_nt_sd", 1.0),
        "audit": audit,
        "wall_s": round(time.time() - t0, 2),
    }


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    is_smoke = os.environ.get("EXP_SMOKE") == "1"

    for fp in (
        BUNDLE_PATH,
        REPLOGLE_GWPS,
        REPLOGLE_ESS,
        ATLAS_H5,
        (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"),
        (Path(__file__).resolve().parents[4] / "analyses/_shared/v2_inference.py"),
    ):
        with open(fp, "rb") as fh:
            fh.read(32)
    b_ld = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    for sd in b_ld.get("seeds", []):
        cp = sd.get("ckpt_path") or sd.get("ckpt_original_path")
        if cp:
            p = Path(cp) if Path(cp).is_file() else (WS / str(cp))
            if p.is_file():
                with p.open("rb") as fh:
                    fh.read(32)
    del b_ld

    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")
    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=WS, code_root=CODE_ROOT, device=dev)

    gwps_res = decode_screen_33k(runner, REPLOGLE_GWPS, gid=1801, is_smoke=is_smoke)
    ess_res = decode_screen_33k(runner, REPLOGLE_ESS, gid=1802, is_smoke=is_smoke)

    if not is_smoke:
        with h5py.File(ATLAS_H5, "r") as hf:
            ref_gwps = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["K562_GWPS_9866Genes/knockdown_genes"][:]]
            ref_ess = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["K562_Essential_2057Genes/knockdown_genes"][:]]
        assert gwps_res["kd_genes"] == ref_gwps, "GWPS gene order mismatch!"
        assert ess_res["kd_genes"] == ref_ess, "Essential gene order mismatch!"

    dt_str = h5py.string_dtype("utf-8")
    out_h5 = args.out / "replogle_k562_33101_sites_calibrated.h5"
    with h5py.File(out_h5, "w") as hf:
        hf.create_dataset("site_keys_33101", data=np.asarray(runner.scored_site_keys, dtype=object), dtype=dt_str)
        for grp_nm, res in [("K562_GWPS_9866Genes", gwps_res), ("K562_Essential_2057Genes", ess_res)]:
            g = hf.create_group(grp_nm)
            g.create_dataset("knockdown_genes", data=np.asarray(res["kd_genes"], dtype=object), dtype=dt_str)
            g.create_dataset("z_cal_Y_total_33101", data=res["z_Y"])
            g.create_dataset("delta_Y_total_33101", data=res["d_Y"])
            g.create_dataset("z_cal_D_shared_33101", data=res["z_Dsh"])
            g.create_dataset("delta_D_shared_33101", data=res["d_Dsh"])
            g.create_dataset("z_cal_F0_33101", data=res["z_F0"])

    metrics = {
        "n_gwps_kds": len(gwps_res["kd_genes"]),
        "n_ess_kds": len(ess_res["kd_genes"]),
        "n_sites": 33101,
        "gwps_raw_Y_mean": gwps_res["raw_y_mean"],
        "gwps_raw_Y_sd": gwps_res["raw_y_sd"],
        "gwps_raw_Dsh_sd": gwps_res["raw_dsh_sd"],
        "gwps_cal_nt_sd": gwps_res["cal_nt_sd"],
        "ess_cal_nt_sd": ess_res["cal_nt_sd"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("[DONE]", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
