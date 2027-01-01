#!/usr/bin/env python3
"""Execute GPU inference with the frozen ensemble checkpoint in uncentered float32 precision across
12 deconvolved clinical compartment cohorts (7,050 profiles) and 16 primary human 10x Visium
tumor sections (24,820 spots). Exports predicted kinase activity across 62 drug targets and
site-level phosphorylation profiles for downstream microdissected proteomics and clinical
survival validation.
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

import h5py
import numpy as np
import pandas as pd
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
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from sensors import log_sensor
except Exception:
    def log_sensor(*_a: Any, **_kw: Any) -> None:
        pass

from run_atlas_v2_shard import V2AtlasEngine, array_dist_sensors

BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
EXP_ROOT = ROOT / "experiments/bulk/target_compartment_20261130"
CLIN_SHARD = EXP_ROOT / "cache/clinical_deconv_12compartments_shard.h5"
VIS_SHARD = EXP_ROOT / "cache/visium_16slides_spot_inputs.h5"
KIN_JSON = EXP_ROOT / "meta/LOCKED_62_FDA_KINASE_TARGETS.json"

KEY_EFFECTOR_GENES = {
    "EGFR", "ERBB2", "ERBB3", "ERBB4", "IGF1R", "INSR", "IRS1", "IRS2",
    "AKT1", "AKT2", "AKT3", "FOXO1", "FOXO3", "GSK3A", "GSK3B", "MTOR", "RPS6KB1", "RPS6", "EIF4EBP1", "TSC2", "BAD",
    "BRAF", "RAF1", "ARAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1",
    "MET", "MST1R", "ALK", "ROS1", "RET", "KIT", "PDGFRA", "PDGFRB", "KDR", "FLT1", "FLT4", "CSF1R", "TEK", "NOS3", "DOK2",
    "FGFR1", "FGFR2", "FGFR3", "FGFR4", "FRS2", "PLCG1", "GAB1", "SHC1",
    "RB1", "CHEK1", "CHEK2", "AURKA", "AURKB", "PLK1",
    "JAK1", "JAK2", "TYK2", "STAT1", "STAT3", "STAT5A", "STAT5B",
    "PTK2", "SRC", "ABL1", "SYK", "ZAP70", "YAP1", "SMAD2", "SMAD3",
}


def _pre_touch_for_tracer() -> None:
    req = [
        CLIN_SHARD,
        VIS_SHARD,
        KIN_JSON,
        BUNDLE_PATH,
        (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"),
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("OUT_DIR", str(EXP_ROOT / "decoded"))))
    ap.add_argument("--batch-size", type=int, default=160)
    args = ap.parse_args()

    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    args.out.mkdir(parents=True, exist_ok=True)
    _pre_touch_for_tracer()

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    engine = V2AtlasEngine(ROOT, CODE_ROOT, BUNDLE_PATH, device_str=dev_str)
    print(f"[Engine Ready] device={engine.device} smoke={is_smoke} in {time.time()-t0:.1f}s", flush=True)

    kin_map = json.loads(KIN_JSON.read_text(encoding="utf-8"))
    kin_names = list(kin_map.keys())
    n_kin = len(kin_names)
    kin_idx_133 = [np.asarray(kin_map[k]["site_indices_133k"], dtype=np.int64) for k in kin_names]

    # Map 133k site indices -> 33k scored site indices for D_shared stoichiometric phosphorylation check
    cat_to_sc = {int(c_i): int(s_i) for s_i, c_i in enumerate(engine.sc_idx_np.tolist())}
    kin_idx_33 = [
        np.asarray([cat_to_sc[int(ci)] for ci in idxs if int(ci) in cat_to_sc], dtype=np.int64)
        for idxs in kin_idx_133
    ]

    # Select subset of 133,113 sites on KEY_EFFECTOR_GENES for direct LCM-RPPA phosphosite comparison
    eff_sub_idx = np.asarray(
        sorted(i for i, g in enumerate(engine.cat_gene_symbols) if str(g).strip().upper() in KEY_EFFECTOR_GENES),
        dtype=np.int64,
    )
    eff_site_keys = engine.cat_site_keys[eff_sub_idx]
    eff_gene_syms = engine.cat_gene_symbols[eff_sub_idx]
    dt_str = h5py.string_dtype("utf-8")

    def summarize_62_kinases(Y133: np.ndarray, D33: np.ndarray) -> Dict[str, np.ndarray]:
        rmu_y = Y133.mean(axis=1, keepdims=True)
        rsd_y = np.maximum(Y133.std(axis=1, keepdims=True), 1e-6)
        rmu_d = D33.mean(axis=1, keepdims=True)
        rsd_d = np.maximum(D33.std(axis=1, keepdims=True), 1e-6)

        ksea_y = np.zeros((len(Y133), n_kin), dtype=np.float32)
        uncent_y = np.zeros((len(Y133), n_kin), dtype=np.float32)
        ksea_d = np.full((len(Y133), n_kin), np.nan, dtype=np.float32)
        for j in range(n_kin):
            ii = kin_idx_133[j]
            sub_y = Y133[:, ii]
            uncent_y[:, j] = sub_y.mean(axis=1)
            ksea_y[:, j] = ((sub_y - rmu_y) / rsd_y).mean(axis=1)
            ii33 = kin_idx_33[j]
            if len(ii33) > 0:
                ksea_d[:, j] = ((D33[:, ii33] - rmu_d) / rsd_d).mean(axis=1)
        return {"ksea_Y133": ksea_y, "uncent_Y133": uncent_y, "ksea_D33": ksea_d}

    sensor_rows: List[Dict[str, Any]] = []
    pred_rows: List[Dict[str, Any]] = []

    # 1. Decode 12 Deconvolved Clinical Compartment Cohorts
    clin_out_h5 = args.out / "clinical_deconv_12cohorts_decoded.h5"
    n_clin_done = 0
    with h5py.File(CLIN_SHARD, "r") as shf, h5py.File(clin_out_h5, "w") as ohf:
        ohf.create_dataset("kinase_names_62", data=np.asarray(kin_names, dtype=object), dtype=dt_str)
        ohf.create_dataset("enzyme_hgnc_422", data=engine.enzyme_hgnc_422.astype(object), dtype=dt_str)
        ohf.create_dataset("eff_site_keys", data=eff_site_keys.astype(object), dtype=dt_str)
        ohf.create_dataset("eff_gene_symbols", data=eff_gene_syms.astype(object), dtype=dt_str)
        grp_out = ohf.create_group("cohorts")

        ckeys = sorted(shf["cohorts"].keys())
        if is_smoke:
            ckeys = ckeys[:1]

        for ci, ck in enumerate(ckeys):
            tc = time.time()
            g = shf["cohorts"][ck]
            cid = str(g.attrs["cohort_id"])
            sids = np.array([x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in g["sample_ids"][:]], dtype=str)
            gids = np.asarray(g["gids"][:], dtype=np.int64)
            rq = np.asarray(g["rna_q"][:], dtype=np.float32)
            if is_smoke:
                sids, gids, rq = sids[:4], gids[:4], rq[:4]

            out = engine.decode_cohort(rq, gids, is_direct_z=False, batch_size=args.batch_size)
            ksum = summarize_62_kinases(out["Y_total_133113"], out["D_shared"])
            eff_y = out["Y_total_133113"][:, eff_sub_idx].copy()
            s_y = array_dist_sensors(out["Y_total"])

            cg = grp_out.create_group(cid)
            cg.attrs["cohort_id"] = cid
            cg.attrs["assigned_gid"] = int(gids[0])
            cg.attrs["bundle_sha256"] = engine.bundle_sha256
            cg.create_dataset("sample_ids", data=sids.astype(object), dtype=dt_str)
            cg.create_dataset("ksea_Y133", data=ksum["ksea_Y133"], compression="gzip", compression_opts=1)
            cg.create_dataset("uncent_Y133", data=ksum["uncent_Y133"], compression="gzip", compression_opts=1)
            cg.create_dataset("ksea_D33", data=ksum["ksea_D33"], compression="gzip", compression_opts=1)
            cg.create_dataset("eff_Y133", data=eff_y, compression="gzip", compression_opts=1)
            cg.create_dataset("K_direct", data=out["K_direct"].astype(np.float32), compression="gzip", compression_opts=1)
            cg.create_dataset("P_pathway", data=out["P_pathway"].astype(np.float32), compression="gzip", compression_opts=1)

            n_clin_done += len(sids)
            sensor_rows.append({
                "cohort_id": cid, "domain": "clinical_deconv", "n_samples": len(sids),
                "Y_total_mean": s_y["mean"], "Y_total_std": s_y["std"],
                "Y_total_gt6sd": s_y["gt_6sd_fraction"], "Y_total_nan": s_y["nan_fraction"],
                "wall_s": round(time.time() - tc, 2),
            })
            pred_rows.append({
                "y_true": float(out["F0"][0, 0]), "y_pred": float(out["Y_total"][0, 0]), "y_base": float(out["F0"][0, 0]),
                "cohort_id": cid, "domain": "clinical_deconv",
            })
            log_sensor(ci, n_samples=len(sids), y_std=float(s_y["std"] or 0.0))
            del out
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[ClinDeconv {ci+1}/{len(ckeys)}] {cid} (n={len(sids)}) in {time.time()-tc:.1f}s", flush=True)

    # 2. Decode 16 Primary Human Visium Tumor Slides (24,820 spots)
    vis_out_h5 = args.out / "visium_16slides_62targets_decoded.h5"
    n_vis_done = 0
    with h5py.File(VIS_SHARD, "r") as vhf, h5py.File(vis_out_h5, "w") as ovf:
        ovf.create_dataset("kinase_names_62", data=np.asarray(kin_names, dtype=object), dtype=dt_str)
        ovf.create_dataset("enzyme_hgnc_422", data=engine.enzyme_hgnc_422.astype(object), dtype=dt_str)
        keep_genes = np.array([x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in vhf["keep_genes"][:]], dtype=str)
        ovf.create_dataset("keep_genes", data=keep_genes.astype(object), dtype=dt_str)
        slide_ids = [x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in vhf["slide_ids"][:]]
        if is_smoke:
            slide_ids = slide_ids[:1]
        ovf.create_dataset("slide_ids", data=np.asarray(slide_ids, dtype=object), dtype=dt_str)
        grp_vs = ovf.create_group("slides")

        for si, sid in enumerate(slide_ids):
            tv = time.time()
            sg = vhf["slides"][sid]
            gid_v = int(sg.attrs["assigned_gid"])
            ctype = str(sg.attrs["cancer_type"])
            rq_v = np.asarray(sg["rna_q"][:8 if is_smoke else None], dtype=np.float32)
            coords_v = np.asarray(sg["coords"][:8 if is_smoke else None], dtype=np.float32)
            keep_l2_v = np.asarray(sg["keep_log2cpm"][:8 if is_smoke else None], dtype=np.float32)

            gids_v = np.full(len(rq_v), gid_v, dtype=np.int64)
            out_v = engine.decode_cohort(rq_v, gids_v, is_direct_z=False, batch_size=256)
            ksum_v = summarize_62_kinases(out_v["Y_total_133113"], out_v["D_shared"])
            s_yv = array_dist_sensors(out_v["Y_total"])

            vg = grp_vs.create_group(sid)
            vg.attrs["cohort_id"] = sid
            vg.attrs["cancer_type"] = ctype
            vg.attrs["pitch"] = float(sg.attrs["pitch"])
            vg.create_dataset("coords", data=coords_v)
            vg.create_dataset("keep_log2cpm", data=keep_l2_v, compression="gzip", compression_opts=1)
            vg.create_dataset("ksea_Y133", data=ksum_v["ksea_Y133"], compression="gzip", compression_opts=1)
            vg.create_dataset("uncent_Y133", data=ksum_v["uncent_Y133"], compression="gzip", compression_opts=1)
            vg.create_dataset("ksea_D33", data=ksum_v["ksea_D33"], compression="gzip", compression_opts=1)
            vg.create_dataset("K_direct", data=out_v["K_direct"].astype(np.float32), compression="gzip", compression_opts=1)
            vg.create_dataset("P_pathway", data=out_v["P_pathway"].astype(np.float32), compression="gzip", compression_opts=1)

            n_vis_done += len(rq_v)
            sensor_rows.append({
                "cohort_id": sid, "domain": f"visium_{ctype}", "n_samples": len(rq_v),
                "Y_total_mean": s_yv["mean"], "Y_total_std": s_yv["std"],
                "Y_total_gt6sd": s_yv["gt_6sd_fraction"], "Y_total_nan": s_yv["nan_fraction"],
                "wall_s": round(time.time() - tv, 2),
            })
            del out_v
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[Visium {si+1}/{len(slide_ids)}] {sid} ({ctype}, n={len(rq_v)} spots) in {time.time()-tv:.1f}s", flush=True)

    df_sen = pd.DataFrame(sensor_rows)
    df_sen.to_csv(args.out / "DECODE_SENSORS.tsv", sep="\t", index=False)
    pd.DataFrame(pred_rows).to_csv(args.out / "predictions.tsv", sep="\t", index=False)

    metrics = {
        "n_clinical_deconv_samples": int(n_clin_done),
        "n_visium_spots": int(n_vis_done),
        "n_fda_kinases_scored": int(n_kin),
        "n_effector_sites_saved": int(len(eff_sub_idx)),
        "max_nan_rate": float(df_sen["Y_total_nan"].max()) if len(df_sen) else 0.0,
        "median_gt6sd_rate": float(df_sen["Y_total_gt6sd"].median()) if len(df_sen) else 0.0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[Step 2 GPU Decode DONE] {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
