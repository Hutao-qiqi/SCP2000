#!/usr/bin/env python3
"""Decodes five clinical and patient-derived xenograft bulk cohorts together with five clear-cell renal cell carcinoma 10x Visium spatial sections on GPU using the frozen ensemble model in uncentered single-precision floating point. Verifies numerical reproducibility against the reference runner while extracting FGFR, KDR, FLT1, and PDGFRB phosphorylation readouts for bypass-resistance analysis."""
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

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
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
CACHE_DIR = ROOT / "experiments/bulk/fgfr1_bypass_20261130/cache"
SHARD_H5 = CACHE_DIR / "fgfr1_5cohorts_input_shard.h5"
VISIUM_IN_H5 = CACHE_DIR / "visium_5ccrcc_inputs.h5"
TK_SUB_TSV = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/tk_substrate_sets.tsv"
KS_SUB_TSV = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/priors/kinase_substrate_sets.tsv"

TARGET_VISIUM_GENES = {
    "FGFR1", "FGFR2", "FGFR3", "FGFR4",
    "FRS2", "PLCG1", "BCAR1", "CTTN", "PKM", "PGAM1",
    "CBL", "CRK", "GRB2", "TCF3", "DYRK1A", "PTK2", "HCLS1", "PPP1R13L",
    "MAPK1", "MAPK3", "MAP2K1", "MAP2K2", "GAB1", "SHC1", "STAT3", "STAT1",
    "KDR", "FLT1", "PDGFRB", "AKT1", "MTOR", "RPS6",
}


def _pre_touch_for_tracer() -> None:
    req = [
        SHARD_H5,
        VISIUM_IN_H5,
        BUNDLE_PATH,
        TK_SUB_TSV,
        KS_SUB_TSV,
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


def select_133k_fgfr_indices(engine: V2AtlasEngine) -> np.ndarray:
    tk_df = pd.read_csv(TK_SUB_TSV, sep="\t")
    tk_fgfr = set(tk_df[tk_df["kinase"].isin(["FGFR1", "FGFR2", "FGFR3", "FGFR4", "KDR", "FLT1", "PDGFRB"])]["site_key"].astype(str))
    keep_idx = []
    for idx, (sk, gn) in enumerate(zip(engine.cat_site_keys, engine.cat_gene_symbols)):
        if str(sk) in tk_fgfr or str(gn).upper() in TARGET_VISIUM_GENES:
            keep_idx.append(idx)
    return np.asarray(sorted(set(keep_idx)), dtype=np.int64)


def compute_f0_133k_subset(engine: V2AtlasEngine, rna_q: np.ndarray, sub_idx: np.ndarray) -> np.ndarray:
    rna_z = engine.proj.quantile_to_fit_z(rna_q, within_cohort_center=False)
    raw_dp = engine._predict_raw_dp_cached(rna_z)
    cat_pids = engine.pack.parent_ids.detach().cpu().numpy()[sub_idx]
    f0_sub = raw_dp[:, cat_pids].astype(np.float32)
    sc_map = {int(cat_i): sc_i for sc_i, cat_i in enumerate(engine.sc_idx_np.tolist())}
    f0_33k = (
        engine.fref["F_mean"][None, :] + engine.fref["F_beta"][None, :] * raw_dp[:, engine.fref["site_parent_index"]]
    ).astype(np.float32)
    for j_loc, c_idx in enumerate(sub_idx.tolist()):
        if c_idx in sc_map:
            f0_sub[:, j_loc] = f0_33k[:, sc_map[c_idx]]
    return f0_sub


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--git-commit", type=str, default="feat/human-shared-program")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    args.out.mkdir(parents=True, exist_ok=True)
    _pre_touch_for_tracer()
    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[FGFR1 GPU Decode] Loading V2AtlasEngine on {dev} (smoke={is_smoke})...", flush=True)
    engine = V2AtlasEngine(ROOT, CODE_ROOT, BUNDLE_PATH, device_str=dev)
    print(f"[FGFR1 GPU Decode] Engine ready in {time.time() - t0:.1f}s (seeds={len(engine.seeds)})", flush=True)

    summary_rows: List[Dict[str, Any]] = []
    pred_sample_rows: List[Dict[str, Any]] = []
    enz_names_arr = np.asarray(engine.enzyme_names_422, dtype=str)

    with h5py.File(SHARD_H5, "r") as shf:
        grp_cohorts = shf["cohorts"]
        ckeys = sorted(grp_cohorts.keys())
        if is_smoke:
            ckeys = ckeys[:1]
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
                sids = sids[:2]
                gids = gids[:2]
                rna_q = rna_q[:2]

            c_out_dir = args.out / "cohorts" / modality / cid
            c_out_dir.mkdir(parents=True, exist_ok=True)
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
                f"- **Samples**: `{len(sids)}` (`gid={gid_str}`)\n"
                f"- **Bundle SHA-256**: `{engine.bundle_sha256}`\n"
                f"- **Vocab Coverage**: `{int(present_vocab_mask.sum())} / 19,938` (`{present_vocab_mask.mean():.2%}`)\n",
                encoding="utf-8",
            )

            pred_sample_rows.append({
                "y_true": float(out["F0"][0, 0]),
                "y_pred": float(out["Y_total"][0, 0]),
                "y_base": float(out["F0"][0, 0]),
                "modality": modality,
                "species": species,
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
            print(f"[Bulk {ci+1}/{n_total_c}] {cid} (n={len(sids)}, gid={gid_str}) -> {tot_bytes/1e6:.1f} MB in {wall_c:.1f}s", flush=True)

    sub_133k_idx = select_133k_fgfr_indices(engine)
    vis_npz: Dict[str, np.ndarray] = {
        "sub_133k_idx": sub_133k_idx,
        "sub_133k_site_keys": engine.cat_site_keys[sub_133k_idx].astype(str),
        "sub_133k_gene_symbols": engine.cat_gene_symbols[sub_133k_idx].astype(str),
        "enzyme_names": enz_names_arr,
        "enzyme_hgnc_422": engine.enzyme_hgnc_422.astype(str),
    }
    vis_sensor_rows: List[Dict[str, Any]] = []
    n_vis_spots_total = 0

    with h5py.File(VISIUM_IN_H5, "r") as vhf:
        slide_ids = [x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in vhf["slide_ids"][:]]
        key_genes = np.array([x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in vhf["key_genes"][:]], dtype=str)
        vis_npz["key_genes"] = key_genes
        vis_npz["slide_ids"] = np.asarray(slide_ids[:1] if is_smoke else slide_ids, dtype=str)

        for si, sid in enumerate(slide_ids[:1] if is_smoke else slide_ids):
            tv = time.time()
            sg = vhf["slides"][sid]
            gid_v = int(sg.attrs["assigned_gid"])
            rq_v = np.asarray(sg["rna_q"][:16 if is_smoke else None], dtype=np.float32)
            coords_v = np.asarray(sg["coords"][:16 if is_smoke else None], dtype=np.float32)
            log10_umi_v = np.asarray(sg["log10_umi"][:16 if is_smoke else None], dtype=np.float32)
            key_umi_v = np.asarray(sg["key_umi"][:16 if is_smoke else None], dtype=np.float32)
            key_log2_v = np.asarray(sg["key_log2cpm"][:16 if is_smoke else None], dtype=np.float32)
            barcodes_v = np.array([x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in sg["barcodes"][:16 if is_smoke else None]], dtype=str)

            gids_v = np.full(len(rq_v), gid_v, dtype=np.int64)
            out_v = engine.decode_cohort(rq_v, gids_v, is_direct_z=False, batch_size=256)
            f0_sub_v = compute_f0_133k_subset(engine, rq_v, sub_133k_idx)
            y133_sub_v = out_v["Y_total_133113"][:, sub_133k_idx].copy()

            s_y133 = array_dist_sensors(out_v["Y_total_133113"])
            s_kdir = array_dist_sensors(out_v["K_direct"])
            s_etr = array_dist_sensors(out_v["P_pathway"])

            vis_npz[f"{sid}__barcodes"] = barcodes_v
            vis_npz[f"{sid}__coords"] = coords_v
            vis_npz[f"{sid}__pitch"] = np.asarray([float(sg.attrs["pitch"])], dtype=np.float32)
            vis_npz[f"{sid}__log10_umi"] = log10_umi_v
            vis_npz[f"{sid}__key_umi"] = key_umi_v
            vis_npz[f"{sid}__key_log2cpm"] = key_log2_v
            vis_npz[f"{sid}__y133_sub"] = y133_sub_v
            vis_npz[f"{sid}__f0_133_sub"] = f0_sub_v
            vis_npz[f"{sid}__K_direct"] = out_v["K_direct"].astype(np.float32)
            vis_npz[f"{sid}__P_pathway"] = out_v["P_pathway"].astype(np.float32)

            n_vis_spots_total += len(rq_v)
            vis_sensor_rows.append({
                "cohort_id": sid,
                "assigned_gid": gid_v,
                "n_spots": int(len(rq_v)),
                "vocab_coverage": round(float(sg.attrs["vocab_coverage"]), 4),
                "Y_total_133113_mean": s_y133["mean"],
                "Y_total_133113_std": s_y133["std"],
                "Y_total_133113_gt6sd": s_y133["gt_6sd_fraction"],
                "Y_total_133113_nan": s_y133["nan_fraction"],
                "K_direct_mean": s_kdir["mean"],
                "K_direct_std": s_kdir["std"],
                "P_pathway_mean": s_etr["mean"],
                "P_pathway_std": s_etr["std"],
                "wall_s": round(time.time() - tv, 2),
            })
            pred_sample_rows.append({
                "y_true": float(f0_sub_v[0, 0]),
                "y_pred": float(y133_sub_v[0, 0]),
                "y_base": float(f0_sub_v[0, 0]),
                "modality": "spatial",
                "species": "human",
                "cohort_id": sid,
            })
            del out_v
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[Visium {si+1}/{len(vis_npz['slide_ids'])}] {sid} ({len(rq_v)} spots, {len(sub_133k_idx)} 133k sites) in {time.time()-tv:.1f}s", flush=True)

    np.savez_compressed(args.out / "visium_5slides_fgfr_133k.npz", **vis_npz)
    pd.DataFrame(vis_sensor_rows).to_csv(args.out / "VISIUM_DECODE_SENSORS.tsv", sep="\t", index=False)

    repro: Dict[str, Any] = {"smoke": is_smoke}
    if not is_smoke:
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)
        with h5py.File(SHARD_H5, "r") as hf:
            rq0 = np.asarray(hf["cohorts/c_0000/rna_q"][:64], dtype=np.float32)
            gids0 = np.asarray(hf["cohorts/c_0000/gids"][:64], dtype=np.int64)
            rq0_full = np.asarray(hf["cohorts/c_0000/rna_q"][:], dtype=np.float32)
            gids0_full = np.asarray(hf["cohorts/c_0000/gids"][:], dtype=np.int64)
            cid0 = str(hf["cohorts/c_0000"].attrs["cohort_id"])
        rz0 = runner.proj.quantile_to_fit_z(rq0_full, within_cohort_center=False)
        pred0 = runner.predict(rz0, gids0_full, materialize_sites=True, batch_size=128)
        c_dir0 = args.out / "cohorts/bulk" / cid0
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
            "n_samples": int(len(rq0_full)),
            "max_abs_diff_K_direct": diff_e,
            "max_abs_diff_Y_total": diff_y,
        })

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(args.out / "SHARD_SUMMARY.tsv", sep="\t", index=False)
    pd.DataFrame(pred_sample_rows).to_csv(args.out / "predictions.tsv", sep="\t", index=False)
    (args.out / "V2RUNNER_REPRO_AUDIT.json").write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8")

    metrics = {
        "n_cohorts_done": int(len(df_sum)),
        "n_bulk_samples_done": int(df_sum["n_samples"].sum()) if len(df_sum) else 0,
        "n_visium_slides_done": int(len(vis_sensor_rows)),
        "n_visium_spots_done": int(n_vis_spots_total),
        "n_133k_fgfr_sites_saved": int(len(sub_133k_idx)),
        "median_vocab_coverage": round(float(df_sum["vocab_coverage"].median()), 4) if len(df_sum) else 0.0,
        "max_Y_total_nan": float(df_sum["Y_total_nan"].max()) if len(df_sum) else 0.0,
        "median_Y_total_gt6sd": round(float(df_sum["Y_total_gt6sd"].median()), 6) if len(df_sum) else 0.0,
        "median_varying_enzymes_P_pathway": float(df_sum.loc[df_sum["n_samples"] >= 2, "n_varying_enzymes_P_pathway"].median()) if (len(df_sum) and (df_sum["n_samples"] >= 2).any()) else 422.0,
        "total_h5_gb": round(float(df_sum["total_h5_bytes"].sum()) / 1e9, 3) if len(df_sum) else 0.0,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    if "max_abs_diff_K_direct" in repro:
        metrics["repro_max_abs_diff_K_direct"] = repro["max_abs_diff_K_direct"]
        metrics["repro_max_abs_diff_Y_total"] = repro["max_abs_diff_Y_total"]
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"[FGFR1 GPU Decode] ALL DONE: {json.dumps(metrics)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
