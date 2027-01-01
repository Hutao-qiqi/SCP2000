#!/usr/bin/env python3
"""Decode spatial niche pseudobulk shards into phosphosite predictions and substrate-based kinase activity matrices.

Runs the frozen ensemble in float32 precision on preprocessed Visium solid-tumor cohorts to write
per-cohort site predictions, shared components, and parent baselines with distribution audits,
plus a compact 422-kinase KSEA and matched-mRNA HDF5 matrix. Enables cross-cohort comparison of
spatial tumor signaling ecotypes.
"""
from __future__ import annotations
import os
import tempfile
from pathlib import Path

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
import pandas as pd
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (str((Path(__file__).resolve().parents[4] / "analyses/_shared")), str(Path(__file__).resolve().parents[4] / "src"), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_atlas_v2_shard import V2AtlasEngine, array_dist_sensors, colwise_corr_median, write_readout_h5

ROOT = Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"))
OUT_DIR = Path(os.environ.get("OUT_DIR", os.path.join(os.environ.get("SCP2000_TMPDIR", tempfile.gettempdir()), "c4_spatial_decode_out")))
SHARD_H5 = ROOT / "experiments/bulk/fig4_sc_spatial_phospho_ecotypes_20261201/expansion_20261207/c4_spatial_expansion_shard_01.h5"
BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
KSP_PATH = ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
OMNIPATH_PATH = ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv"


def build_ksea33_matrix(engine: V2AtlasEngine) -> tuple[np.ndarray, np.ndarray]:
    sk33 = [str(k) for k in engine.scored_site_keys]
    sg33 = [str(g).upper() for g in engine.scored_gene_symbols]
    s33_map = {k: i for i, k in enumerate(sk33)}
    sp33_map: Dict[str, List[int]] = defaultdict(list)
    for i, (k, g) in enumerate(zip(sk33, sg33)):
        if g and ":" in k:
            for tok in k.split(":", 1)[1].split("_"):
                sp33_map[f"{g}:{tok}"].append(i)

    ksp = pd.read_csv(KSP_PATH, sep="\t")
    op = pd.read_csv(OMNIPATH_PATH, sep="\t")
    op = op[op["modification"] == "phosphorylation"]

    kin_cols33: Dict[str, set[int]] = defaultdict(set)
    for _, r in op.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        sk = f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"
        if sk in s33_map:
            kin_cols33[kg].add(s33_map[sk])
    for kg, sg, ss, hs in zip(ksp["kinase_gene"], ksp["substrate_gene"], ksp["substrate_site"], ksp["has_site"]):
        if bool(hs):
            kin_cols33[str(kg).strip().upper()].update(sp33_map.get(f"{str(sg).strip().upper()}:{str(ss).strip()}", []))

    hgnc_422 = [str(x).strip().upper() for x in engine.enzyme_hgnc_422]
    enz_422 = [str(x).strip() for x in engine.enzyme_names_422]
    W_ksea = np.zeros((len(sk33), len(hgnc_422)), dtype=np.float32)
    valid = np.zeros(len(hgnc_422), dtype=bool)
    for j, hk in enumerate(hgnc_422):
        cs = sorted(kin_cols33.get(hk, ()))
        if enz_422[j].upper().endswith("_TYR"):
            cs = [c for c in cs if ":Y" in sk33[c]]
        if len(cs) >= 5:
            W_ksea[cs, j] = 1.0 / math.sqrt(float(len(cs)))
            valid[j] = True
    return W_ksea, valid


def compute_ksea(mat33: np.ndarray, W: np.ndarray, valid: np.ndarray) -> np.ndarray:
    mu = np.nanmean(mat33, axis=1, keepdims=True)
    sd = np.maximum(np.nanstd(mat33, axis=1, keepdims=True), 1e-6)
    out = (((mat33 - mu) / sd) @ W).astype(np.float32)
    out[:, ~valid] = np.nan
    return out


def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    for p in (SHARD_H5, BUNDLE_PATH, KSP_PATH, OMNIPATH_PATH):
        with p.open("rb") as fh:
            fh.read(64)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")
    engine = V2AtlasEngine(ROOT, CODE_ROOT, BUNDLE_PATH, device_str=dev)
    W_ksea, ksea_valid = build_ksea33_matrix(engine)
    enz_vcols = engine.enzyme_vocab_cols_422

    all_cids, all_sids, all_gids = [], [], []
    yk_list, dk_list, fk_list, mz_list, mq_list = [], [], [], [], []
    summary_rows = []

    with h5py.File(SHARD_H5, "r") as shf:
        grp_c = shf["cohorts"]
        ckeys = sorted(grp_c.keys())
        if is_smoke:
            ckeys = ckeys[:1]

        for ci, ck in enumerate(ckeys):
            tc = time.time()
            g = grp_c[ck]
            cid = str(g.attrs["cohort_id"])
            sids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["sample_ids"][:]], dtype=str)
            gids = np.asarray(g["gids"][:], dtype=np.int64)
            present_mask = np.asarray(g["present_vocab_mask"][:], dtype=bool)
            rna_q = np.asarray(g["rna_q"][:], dtype=np.float32)
            in_path = str(g.attrs["input_path"])
            in_sha = str(g.attrs["input_sha256"])
            n_in_raw = int(g.attrs["n_input_genes_raw"])

            if is_smoke:
                sids, gids, rna_q = sids[:2], gids[:2], rna_q[:2]

            rna_z = engine.proj.quantile_to_fit_z(rna_q, within_cohort_center=False)
            out = engine.decode_cohort(rna_z, gids, is_direct_z=True, batch_size=128)

            # Compute 422-column KSEA & matched mRNA
            yk = compute_ksea(out["Y_total"], W_ksea, ksea_valid)
            dk = compute_ksea(out["D_shared"], W_ksea, ksea_valid)
            fk = compute_ksea(out["F0"], W_ksea, ksea_valid)

            mq_422 = np.full((len(sids), 422), np.nan, dtype=np.float32)
            mz_422 = np.full((len(sids), 422), np.nan, dtype=np.float32)
            valid_ec = np.array([(vc >= 0 and bool(present_mask[vc])) for vc in enz_vcols], dtype=bool)
            mq_422[:, valid_ec] = rna_q[:, enz_vcols[valid_ec]]
            mz_422[:, valid_ec] = rna_z[:, enz_vcols[valid_ec]]

            all_cids.extend([cid] * len(sids))
            all_sids.extend(sids.tolist())
            all_gids.extend(gids.tolist())
            yk_list.append(yk)
            dk_list.append(dk)
            fk_list.append(fk)
            mz_list.append(mz_422)
            mq_list.append(mq_422)

            # Save clean zero-K_direct/zero-P_pathway per-cohort H5s (Y_total, D_shared, F0)
            c_dir = OUT_DIR / "cohorts" / "spatial" / cid
            c_dir.mkdir(parents=True, exist_ok=True)
            gid_str = str(int(gids[0]))
            common_attrs = {
                "cohort_id": cid, "modality": "spatial", "species": "human",
                "bundle_sha256": engine.bundle_sha256, "assigned_gid": gid_str,
                "uncentered": True, "dtype": "float32", "n_samples": int(len(sids)),
            }
            file_recs = {}
            dist_sensors = {}
            for fname, dname in [("Y_total.h5", "Y_total"), ("D_shared.h5", "D_shared"), ("F0.h5", "F0")]:
                dist_sensors[dname] = array_dist_sensors(out[dname])
                f_sha, f_bytes = write_readout_h5(
                    c_dir / fname, dname, out[dname], sids, engine.scored_site_keys, engine.scored_gene_symbols, False,
                    {**common_attrs, "readout": dname}
                )
                file_recs[dname] = {"file": fname, "sha256": f_sha, "bytes": f_bytes}

            missing_genes = engine.proj.vocab[~present_mask].tolist()
            (c_dir / "missing_vocab_genes.txt").write_text("\n".join(missing_genes) + "\n", encoding="utf-8")
            par_cols = engine.scored_parent_vocab_cols
            par_mrna = np.full((len(sids), 33101), np.nan, dtype=np.float32)
            valid_pc = np.array([(vc >= 0 and bool(present_mask[vc])) for vc in par_cols], dtype=bool)
            par_mrna[:, valid_pc] = rna_q[:, par_cols[valid_pc]]
            c_dsh_m = colwise_corr_median(out["D_shared"], par_mrna)
            c_yt_f0 = colwise_corr_median(out["Y_total"], out["F0"])

            wall_c = round(time.time() - tc, 2)
            srow = {
                "cohort_id": cid, "modality": "spatial", "species": "human", "assigned_gid": gid_str,
                "n_samples": int(len(sids)), "n_present_vocab_genes": int(present_mask.sum()),
                "vocab_coverage": round(float(present_mask.mean()), 4),
                "Y_total_mean": dist_sensors["Y_total"]["mean"], "Y_total_std": dist_sensors["Y_total"]["std"],
                "Y_total_nan": dist_sensors["Y_total"]["nan_fraction"],
                "D_shared_mean": dist_sensors["D_shared"]["mean"], "D_shared_std": dist_sensors["D_shared"]["std"],
                "med_r_Dshared_parent_mrna": c_dsh_m["median_pearson"],
                "med_r_Ytotal_F0": c_yt_f0["median_pearson"],
                "wall_s": wall_c,
            }
            summary_rows.append(srow)
            prov = {
                "cohort_id": cid, "modality": "spatial", "species": "human",
                "bundle_path": str(BUNDLE_PATH), "bundle_sha256": engine.bundle_sha256,
                "assigned_gid": gid_str, "uncentered": True, "dtype": "float32",
                "input_path": in_path, "input_sha256": in_sha,
                "n_samples": int(len(sids)), "n_input_genes_raw": n_in_raw,
                "sensors": {"distributions": dist_sensors},
                "files": file_recs, "summary_row": srow,
            }
            (c_dir / "sensors_and_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
            if ci % 15 == 0 or ci == len(ckeys) - 1:
                print(f"[{ci+1}/{len(ckeys)}] {cid} (n={len(sids)}) done in {wall_c:.1f}s", flush=True)

    dt_str = h5py.string_dtype("utf-8")
    with h5py.File(OUT_DIR / "c4_new98_ksea_matrices.h5", "w") as hf:
        hf.create_dataset("cohort_ids", data=np.asarray(all_cids, dtype=object), dtype=dt_str)
        hf.create_dataset("sample_ids", data=np.asarray(all_sids, dtype=object), dtype=dt_str)
        hf.create_dataset("gids", data=np.asarray(all_gids, dtype=np.int64))
        hf.create_dataset("enzyme_names", data=np.asarray(engine.enzyme_names_422, dtype=object), dtype=dt_str)
        hf.create_dataset("hgnc_symbols", data=np.asarray(engine.enzyme_hgnc_422, dtype=object), dtype=dt_str)
        hf.create_dataset("valid_ksea_mask", data=ksea_valid)
        hf.create_dataset("Y_KSEA_422", data=np.vstack(yk_list).astype(np.float32), compression="gzip", compression_opts=1)
        hf.create_dataset("D_KSEA_422", data=np.vstack(dk_list).astype(np.float32), compression="gzip", compression_opts=1)
        hf.create_dataset("F0_KSEA_422", data=np.vstack(fk_list).astype(np.float32), compression="gzip", compression_opts=1)
        hf.create_dataset("mRNA_z_422", data=np.vstack(mz_list).astype(np.float32), compression="gzip", compression_opts=1)
        hf.create_dataset("mRNA_q_422", data=np.vstack(mq_list).astype(np.float32), compression="gzip", compression_opts=1)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(OUT_DIR / "NEW98_DECODE_SUMMARY.tsv", sep="\t", index=False)
    metrics = {
        "n_new_cohorts_decoded": int(len(df_sum)),
        "n_new_niches_decoded": int(df_sum["n_samples"].sum()),
        "median_vocab_coverage": round(float(df_sum["vocab_coverage"].median()), 4),
        "max_Y_total_nan": float(df_sum["Y_total_nan"].max()),
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[C4 Spatial Expansion Decode DONE]: {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
