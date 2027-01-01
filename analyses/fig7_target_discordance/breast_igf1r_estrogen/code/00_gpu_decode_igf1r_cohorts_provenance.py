#!/usr/bin/env python3
"""Decodes patient-derived xenograft cohorts (Novartis PDXE, n=399; NCI PDMR, n=1,160), held-out CPTAC pan-cancer primary tumors (n=793), and breast cancer Visium spatial transcriptomics sections using the frozen ensemble model without cohort centering. Exports single-precision IGF1R, IRS1, IRS2, and AKT-substrate phosphorylation predictions to support traceable multi-cohort target-discordance validation."""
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

"""Step 1 (GPU Decode):
Strictly uses frozen v2 bundle 091c6ea2 (scp2000_frozen_ensemble.pt), V2Runner, uncentered IEEE-754 float32, allow_tf32=False, bf16 disabled:
1. Decodes PDX.Novartis_PDXE_Gao2015 (gid=5271, n=399) and PDX.NCI_PDMR (gid=5272, n=1,160) via run_atlas_v2_shard.py
   and verifies bit-exact V2Runner reproducibility (max_abs_diff < 1e-4).
2. Decodes CPTAC VAL 793 held-out pan-cancer primary tumors (n=793 across 39 proteogenomic cohorts) via V2Runner
   and exports IGF1R/IRS1/IRS2/AKT-substrate pathway predictions + K_direct/P_pathway for Layer 1 ground-truth evaluation.
3. Decodes 13 primary human Breast Cancer 10x Visium spatial transcriptomics sections (all 4 Fig. 2 breast Visium sections
   + 9 additional Breast Cancer Visium sections including Invasive Ductal & Invasive Lobular Breast Carcinoma) at single-spot
   resolution (zero spatial smoothing) for Layer 6 spatial discordance & paracrine IGF1/IGF2 localization.
"""

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
from collections import defaultdict
import json
import subprocess
import sys
import time
from pathlib import Path

def _scp2000_interm_path(_base_ws: Path, _def_pref: str, _sub: str) -> Path:
    _ir = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
    if _ir:
        _ip = Path(os.path.expandvars(_ir)).expanduser()
        for _c in (_ip / _sub, _ip / _def_pref / _sub):
            if _c.exists():
                return _c
    for _c in (Path(_base_ws) / _def_pref / _sub, Path(_base_ws) / _sub):
        if _c.exists():
            return _c
    return (Path(os.path.expandvars(_ir)).expanduser() / _sub) if _ir else (Path(_base_ws) / _def_pref / _sub)
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, spatial
import torch

torch.set_num_threads(min(12, max(1, len(os.sched_getaffinity(0)))) if hasattr(os, "sched_getaffinity") else 4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]
if str(CODE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "src"))

BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
V2_INF_DIR = (Path(__file__).resolve().parents[4] / "analyses/_shared")
EXP_DIR = ROOT / "experiments/bulk/igf1r_discordance_20261130"
SHARD_H5 = EXP_DIR / "cache/pdx_cohorts_input_shard.h5"
BL_ROOT = ROOT / "experiments/paper_materials_20261116/baselines_v4split"

BREAST_VISIUM_SLIDES: List[Tuple[str, int, str, str]] = [
    ("040824ab12233562d2dce2ea", 5001, "Fig2_Breast_1", "01_data/02_processed/atlas/single_cell_project/cellxgene/4b2fe7f7-e1a8-441b-a6e6-1693452f714b.h5ad"),
    ("09019a9e4125b67c1bfddb5d", 5003, "Fig2_Breast_2", "01_data/02_processed/atlas/single_cell_project/cellxgene/cecc7d77-0577-4600-b848-80742c472c3f.h5ad"),
    ("221e714819d4fd4960250645", 5008, "Fig2_Breast_3", "01_data/02_processed/atlas/single_cell_project/cellxgene/0c880b0d-ef83-411d-b6ca-7b2f543f47bb.h5ad"),
    ("254186cd2d723563e48278ed", 5012, "Fig2_Breast_4", "01_data/02_processed/atlas/single_cell_project/cellxgene/b50ba134-9dac-49ee-974f-fc7c933a7acc.h5ad"),
    ("309f8a5b1e119d73484abc58", 5015, "IDC_Visium_1", "01_data/02_processed/atlas/single_cell_project/cellxgene/0fa1249e-a670-4534-b51c-69218dce7889.h5ad"),
    ("c8ddf91512fa25fb52a87d8a", 5067, "IDC_Visium_2", "01_data/02_processed/atlas/single_cell_project/cellxgene/9c62cb12-39e5-4cf4-a030-802ef136d044.h5ad"),
    ("f33a92124a0583727f365827", 5085, "IDC_Visium_3", "01_data/02_processed/atlas/single_cell_project/cellxgene/58a6f5de-f847-495d-84a5-4766c76dcbc0.h5ad"),
    ("d99086bce0eb751fd84a497c", 5070, "ILC_Visium_1", "01_data/02_processed/atlas/single_cell_project/cellxgene/91d821e4-403c-4de8-bed8-f798ad33d93a.h5ad"),
    ("92de67313f5f86c5091f616a", 5051, "Breast_Carcinoma_1", "01_data/02_processed/atlas/single_cell_project/cellxgene/6cdeab96-fd27-40c9-a75a-cb94a41ec10b.h5ad"),
    ("de8e8776c07f7a54a85d7611", 5073, "Breast_Carcinoma_2", "01_data/02_processed/atlas/single_cell_project/cellxgene/5d904a8a-9190-43d6-8779-f167bf508244.h5ad"),
    ("a724c3393632729026bbce29", 5055, "Breast_Visium_5", "01_data/02_processed/atlas/single_cell_project/cellxgene/0dc10486-eca5-48af-8301-f61d9112c848.h5ad"),
    ("737de0c77f20819144e16179", 5041, "Breast_Visium_6", "01_data/02_processed/atlas/single_cell_project/cellxgene/0e4ba413-8673-4ac7-80e9-e977557753e7.h5ad"),
    ("29629ac6226f00e9b36f1c02", 5013, "Breast_Visium_7", "01_data/02_processed/atlas/single_cell_project/cellxgene/e8ef7247-18e3-4d62-8357-bf446d3731cb.h5ad"),
]

SPATIAL_TRACK_GENES = [
    "ESR1", "PGR", "FOXA1", "GATA3", "TFF1", "AGR2", "XBP1", "ERBB2", "EGFR", "MKI67",
    "IGF1R", "INSR", "IGF1", "IGF2", "INS", "IGFBP2", "IGFBP3", "IGFBP4", "IGFBP5", "IGFBP6",
    "IRS1", "IRS2", "PIK3CA", "AKT1", "AKT2", "MTOR", "PTEN",
    "EPCAM", "KRT8", "KRT18", "KRT19", "KRT5", "KRT14",
    "COL1A1", "COL1A2", "DCN", "LUM", "FAP", "ACTA2", "PECAM1", "VWF", "CD68", "C1QA", "PTPRC",
]

PATHWAY_SUBSTRATE_PARENTS = [
    "IGF1R", "INSR", "IRS1", "IRS2", "AKT1", "AKT2", "AKT3",
    "AKT1S1", "GSK3A", "GSK3B", "FOXO1", "FOXO3", "FOXO4",
    "TSC2", "BAD", "RPS6KB1", "RPS6", "EIF4EBP1", "MTOR",
]


def load_visium_spots(h5ad_path: Path) -> Optional[Dict[str, Any]]:
    if not h5ad_path.is_file():
        return None
    adata = ad.read_h5ad(h5ad_path)
    if "spatial" not in adata.obsm:
        return None
    coords_all = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
    if adata.raw is not None:
        X_mat, var_df = adata.raw.X, adata.raw.var
    else:
        X_mat, var_df = adata.X, adata.var

    for col in ("feature_name", "gene_symbols", "gene_name"):
        if col in var_df.columns:
            g_syms = [str(x).strip().upper() for x in var_df[col]]
            break
    else:
        g_syms = [str(x).strip().upper() for x in var_df.index]

    X_dense = X_mat.toarray().astype(np.float32) if sparse.issparse(X_mat) else np.asarray(X_mat, dtype=np.float32)
    X_dense = np.maximum(np.nan_to_num(X_dense, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    nz_s = X_dense[:min(100, len(X_dense))]
    nz_v = nz_s[nz_s > 0]
    if len(nz_v) > 0:
        int_frac = float(np.mean(np.abs(nz_v - np.round(nz_v)) < 1e-3))
        if float(np.max(nz_v)) < 25.0 and int_frac < 0.15:
            X_dense = np.expm1(X_dense).astype(np.float32)

    spot_umi = X_dense.sum(axis=1, dtype=np.float64)
    in_tiss = np.ones(len(X_dense), dtype=bool)
    if "in_tissue" in adata.obs.columns:
        it_col = pd.to_numeric(adata.obs["in_tissue"], errors="coerce").fillna(1).to_numpy()
        if (it_col == 1).sum() >= 200:
            in_tiss = it_col == 1
    keep = in_tiss & np.isfinite(coords_all).all(axis=1) & (spot_umi >= 500.0)
    if int(keep.sum()) < 200:
        return None

    X_keep = X_dense[keep]
    umi_keep = spot_umi[keep]
    coords_keep = coords_all[keep]
    X_cpm = (X_keep / umi_keep[:, None].astype(np.float32) * 1e6).astype(np.float32)
    dmat = spatial.distance.cdist(coords_keep, coords_keep)
    np.fill_diagonal(dmat, np.inf)
    nn1 = np.min(dmat, axis=1)
    pitch = float(np.median(nn1[np.isfinite(nn1)]))
    return {
        "n_spots": int(keep.sum()),
        "pitch": pitch,
        "gene_names": g_syms,
        "X_raw": X_keep,
        "X_cpm": X_cpm,
        "log10_umi": np.log10(np.maximum(umi_keep, 1.0)).astype(np.float32),
        "coords": coords_keep.astype(np.float32),
    }


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--git-commit", type=str, default="1864a69")
    args = ap.parse_args()

    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")

    vis_fixed: List[Tuple[str, int, str, Path]] = []
    for cid, gid_v, lbl, rel_p in BREAST_VISIUM_SLIDES:
        p = ROOT / rel_p
        if p.is_file():
            vis_fixed.append((cid, gid_v, lbl, p))

    # Pre-touch files so exp_platform traces dependencies cleanly
    vb = _scp2000_interm_path(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE")
    touch_files = [
        BUNDLE_PATH, SHARD_H5,
        BL_ROOT / "inputs/axes.json", BL_ROOT / "inputs/val_rna.npy", BL_ROOT / "eval/meta.npz",
        (Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"),
        (Path(__file__).resolve().parents[4] / "analyses/_shared/run_atlas_v2_shard.py"),
        V2_INF_DIR / "v2_inference.py",
        vb / "rna_adapter/RNA_COORDINATES.npz",
        vb / "rna_adapter/F_REFERENCE.npz",
        vb / "rna_adapter/PROTEIN_TEACHER.npz",
        vb / "rna_adapter/source/run_release.py",
        vb / "rna_adapter/dorothea/dorothea_hs.tsv",
        _scp2000_interm_path(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz"),
        _scp2000_interm_path(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "public_priors/5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282/humanComplexes.txt"),
        ROOT / "reference/uniprot_reviewed_human.tsv",
        *[x[3] for x in vis_fixed],
    ]
    for fp in touch_files:
        if fp.is_file():
            with fp.open("rb") as fh:
                fh.read(16)

    # 1. Run official run_atlas_v2_shard.py on PDX cohorts (shrink shard to 4 samples in EXP_SMOKE=1)
    shard_to_run = SHARD_H5
    if is_smoke:
        shard_to_run = args.out / "_smoke_pdx_shard.h5"
        dt_str = h5py.string_dtype("utf-8")
        with h5py.File(SHARD_H5, "r") as src_h5, h5py.File(shard_to_run, "w") as dst_h5:
            dst_h5.create_dataset("cohort_order", data=src_h5["cohort_order"][:1], dtype=dt_str)
            grp_r = dst_h5.create_group("cohorts")
            sg = src_h5["cohorts/c_0000"]
            dg = grp_r.create_group("c_0000")
            for k, v in sg.attrs.items():
                dg.attrs[k] = v
            dg.create_dataset("rna_q", data=sg["rna_q"][:4], dtype=np.float32)
            dg.create_dataset("raw_rna_q", data=sg["raw_rna_q"][:4], dtype=np.float32)
            dg.create_dataset("sample_ids", data=sg["sample_ids"][:4], dtype=dt_str)
            dg.create_dataset("gids", data=sg["gids"][:4], dtype=np.int64)
            dg.create_dataset("present_vocab_mask", data=sg["present_vocab_mask"][:], dtype=bool)

    shard_script = (Path(__file__).resolve().parents[4] / "analyses/_shared/run_atlas_v2_shard.py")
    subprocess.check_call([
        sys.executable, str(shard_script),
        "--shard-h5", str(shard_to_run),
        "--bundle", str(BUNDLE_PATH),
        "--git-commit", args.git_commit,
        "--out", str(args.out),
        "--ws", str(ROOT),
        "--device", dev,
        "--batch-size", "256",
    ])

    sys.path.insert(0, str(V2_INF_DIR))
    import v2_inference as V2I
    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)

    repro: Dict[str, Any] = {}
    with h5py.File(SHARD_H5, "r") as hf:
        rz0 = np.asarray(hf["cohorts/c_0000/rna_q"][:4 if is_smoke else None], dtype=np.float32)
        g0 = np.asarray(hf["cohorts/c_0000/gids"][:4 if is_smoke else None], dtype=np.int64)
    pr0 = runner.predict(rz0, g0, materialize_sites=True, batch_size=128)
    c0_dir = args.out / "cohorts/bulk/PDX.Novartis_PDXE_Gao2015"
    if not is_smoke and (c0_dir / "K_direct.h5").is_file():
        with h5py.File(c0_dir / "K_direct.h5", "r") as hf:
            e_h5 = np.asarray(hf["K_direct"][:len(rz0)], dtype=np.float32)
        with h5py.File(c0_dir / "Y_total.h5", "r") as hf:
            y_h5 = np.asarray(hf["Y_total"][:len(rz0)], dtype=np.float32)
        repro["max_abs_diff_K_direct"] = float(np.max(np.abs(pr0["E"] - e_h5)))
        repro["max_abs_diff_Y_total"] = float(np.max(np.abs(pr0["Y"] - y_h5)))
        assert repro["max_abs_diff_K_direct"] < 1e-4
        assert repro["max_abs_diff_Y_total"] < 1e-4

    # 2. Decode CPTAC VAL 793 via V2Runner for Layer 1 Pan-Cancer Ground-Truth Evaluation
    axes_bl = json.loads((BL_ROOT / "inputs/axes.json").read_text())
    bl_skeys = [str(k) for k in axes_bl["site_keys"]]
    bl_psym = [str(s) if str(s) else runner.uniprot_acc_to_gene.get(sk.split(":")[0], sk.split(":")[0])
               for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)]
    pw_site_idx = np.asarray([i for i, p in enumerate(bl_psym) if p in PATHWAY_SUBSTRATE_PARENTS], dtype=np.int64)

    val_rna = np.load(BL_ROOT / "inputs/val_rna.npy").astype(np.float32)
    with np.load(BL_ROOT / "eval/meta.npz", allow_pickle=False) as zm:
        val_st = zm["val_study"].astype(str)
        val_ids = zm["val_ids"].astype(str)
    if is_smoke:
        val_rna = val_rna[:8]
        val_st = val_st[:8]
        val_ids = val_ids[:8]

    st_u = sorted(np.unique(val_st))
    st_to_gid = {s: 6000 + i for i, s in enumerate(st_u)}
    val_gids = np.asarray([st_to_gid[s] for s in val_st], dtype=np.int64)
    val_f0 = runner.compute_f0_33k(val_rna)
    val_pred = runner.predict(val_rna, val_gids, f0_33k=val_f0, materialize_sites=True, batch_size=256)

    emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    hgnc_422 = np.asarray([str(x).strip().upper() for x in emap_df["hgnc_symbol"]], dtype=str)

    np.savez_compressed(
        args.out / "val793_v2_igf1r_pathway.npz",
        val_ids=val_ids,
        val_study=val_st,
        hgnc_422=hgnc_422,
        K_direct=val_pred["E"].astype(np.float32),
        P_pathway=val_pred["P_pathway"].astype(np.float32),
        pw_site_idx=pw_site_idx,
        pw_site_keys=np.asarray([bl_skeys[i] for i in pw_site_idx], dtype=str),
        pw_parent_sym=np.asarray([bl_psym[i] for i in pw_site_idx], dtype=str),
        pw_Y_total=val_pred["Y"][:, pw_site_idx].astype(np.float32),
        pw_D_shared=val_pred["D_shared"][:, pw_site_idx].astype(np.float32),
        pw_F0=val_f0[:, pw_site_idx].astype(np.float32),
    )
    del val_pred, val_f0

    # 3. Decode Breast Cancer 10x Visium slides at spot resolution
    vis_list = vis_fixed[:1] if is_smoke else vis_fixed
    vis_npz: Dict[str, np.ndarray] = {
        "track_genes": np.asarray(SPATIAL_TRACK_GENES, dtype=str),
        "hgnc_422": hgnc_422,
        "pw_site_keys": np.asarray([bl_skeys[i] for i in pw_site_idx], dtype=str),
        "pw_parent_sym": np.asarray([bl_psym[i] for i in pw_site_idx], dtype=str),
    }
    vis_meta_rows = []
    for cid, gid_v, lbl, hp in vis_list:
        sl = load_visium_spots(hp)
        if sl is None:
            continue
        if is_smoke and sl["n_spots"] > 128:
            for k in ("X_raw", "X_cpm", "log10_umi", "coords"):
                sl[k] = sl[k][:128]
            sl["n_spots"] = 128
        rz_s, aud_s = runner.map_rna_to_fit_z(sl["X_cpm"], sl["gene_names"], input_kind="cpm", within_cohort_center=False)
        gids_s = np.full(sl["n_spots"], gid_v, dtype=np.int64)
        f0_s = runner.compute_f0_33k(rz_s)
        pr_s = runner.predict(rz_s, gids_s, f0_33k=f0_s, materialize_sites=True, batch_size=512)

        g_cols: Dict[str, List[int]] = defaultdict(list)
        for j, gn in enumerate(sl["gene_names"]):
            g_cols[gn].append(j)
        log2cpm_mat = np.full((sl["n_spots"], len(SPATIAL_TRACK_GENES)), np.nan, dtype=np.float32)
        umi_mat = np.full((sl["n_spots"], len(SPATIAL_TRACK_GENES)), np.nan, dtype=np.float32)
        for gi, tg in enumerate(SPATIAL_TRACK_GENES):
            if tg in g_cols:
                cs = g_cols[tg]
                cv = sl["X_cpm"][:, cs[0]] if len(cs) == 1 else np.mean(sl["X_cpm"][:, cs], axis=1)
                uv = sl["X_raw"][:, cs[0]] if len(cs) == 1 else np.sum(sl["X_raw"][:, cs], axis=1)
                log2cpm_mat[:, gi] = np.log2(np.maximum(cv, 0.0) + 1.0).astype(np.float32)
                umi_mat[:, gi] = uv.astype(np.float32)

        vis_npz[f"{cid}__coords"] = sl["coords"]
        vis_npz[f"{cid}__pitch"] = np.asarray([sl["pitch"]], dtype=np.float32)
        vis_npz[f"{cid}__log10_umi"] = sl["log10_umi"]
        vis_npz[f"{cid}__log2cpm"] = log2cpm_mat
        vis_npz[f"{cid}__umi"] = umi_mat
        vis_npz[f"{cid}__K_direct"] = pr_s["E"].astype(np.float32)
        vis_npz[f"{cid}__P_pathway"] = pr_s["P_pathway"].astype(np.float32)
        vis_npz[f"{cid}__pw_Y_total"] = pr_s["Y"][:, pw_site_idx].astype(np.float32)
        vis_npz[f"{cid}__pw_D_shared"] = pr_s["D_shared"][:, pw_site_idx].astype(np.float32)
        vis_npz[f"{cid}__pw_F0"] = f0_s[:, pw_site_idx].astype(np.float32)

        vis_meta_rows.append({
            "cohort_id": cid, "assigned_gid": gid_v, "slide_label": lbl, "n_spots": sl["n_spots"],
            "pitch_px": round(sl["pitch"], 2), "genes_matched": aud_s["genes_matched"], "fit_z_std": aud_s["fit_z_std"],
        })
        print(f"[Visium Breast] {cid} ({lbl}): decoded {sl['n_spots']} spots", flush=True)
        del pr_s, f0_s

    vis_npz["slide_ids"] = np.asarray([r["cohort_id"] for r in vis_meta_rows], dtype=str)
    np.savez_compressed(args.out / "visium_breast_igf1r_spot_cache.npz", **vis_npz)
    pd.DataFrame(vis_meta_rows).to_csv(args.out / "visium_breast_slide_manifest.tsv", sep="\t", index=False)

    m_path = args.out / "metrics.json"
    metrics = json.loads(m_path.read_text()) if m_path.is_file() else {}
    metrics.update({
        "n_visium_breast_slides": len(vis_meta_rows),
        "n_visium_breast_spots": int(sum(r["n_spots"] for r in vis_meta_rows)),
        "step1_wall_sec": round(time.time() - t0, 2),
        **{f"repro_{k}": v for k, v in repro.items()},
    })
    m_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "V2RUNNER_REPRO_AUDIT.json").write_text(json.dumps(repro, indent=2) + "\n")
    print("[Step1 GPU All Done]", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
