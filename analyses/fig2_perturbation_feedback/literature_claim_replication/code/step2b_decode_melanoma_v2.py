#!/usr/bin/env python3
"""Decode the metastatic melanoma RNA-seq cohort into predicted kinase activities and phosphosite abundance profiles.

Maps log2 expression matrices to the frozen gene vocabulary, performs sample-wise quantile alignment against the training reference, and runs uncentered float32 ensemble inference. This provides out-of-sample phosphorylation predictions for paired mass-spectrometry validation and clinical survival replication analyses.
"""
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
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import hashlib
import json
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
import h5py
import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = _scp2000_raw_cohorts_root()
if not CODE_ROOT.exists():
    CODE_ROOT = Path.cwd()

BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
V2_INF_DIR = (Path(__file__).resolve().parents[4] / "analyses/_shared")
CACHE_JSON = (Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT")) / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json")
if not CACHE_JSON.exists():
    CACHE_JSON = ROOT / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json"
COORD_NPZ = _scp2000_interm_path(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/RNA_COORDINATES.npz")
FIT_IN_NPZ = _scp2000_interm_path(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz")
MEL_H5 = ROOT / "01_data/02_processed/bulk/multi_omics/paired_cohorts/melanoma_metastatic_2025_processed_source/matrices/melanoma_metastatic_2025_processed_source.native.h5"
REF_ATLAS_DIR = ROOT / "01_data/03_results/atlas_v2/bulk/Paired.kidney_clark2019.tumor"


def _pre_touch() -> None:
    for p in [MEL_H5, BUNDLE_PATH, CACHE_JSON, COORD_NPZ, FIT_IN_NPZ, V2_INF_DIR / "v2_inference.py", REF_ATLAS_DIR / "K_direct.h5", REF_ATLAS_DIR / "Y_total.h5"]:
        if p.is_file():
            with p.open("rb") as fh:
                fh.read(64)
    b_ld = torch.load(BUNDLE_PATH, map_location="cpu", weights_only=False)
    for sd in b_ld.get("seeds", []):
        cp = sd.get("ckpt_path") or sd.get("ckpt_original_path")
        if cp:
            p = Path(cp) if Path(cp).is_file() else (ROOT / str(cp))
            if p.is_file():
                with p.open("rb") as fh:
                    fh.read(64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    args.out.mkdir(parents=True, exist_ok=True)
    _pre_touch()

    with h5py.File(MEL_H5, "r") as hf:
        sids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["sample_id"][:]]
        gnames = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["rna/target_id"][:]]
        X_log2 = np.asarray(hf["rna/source_value"][:], dtype=np.float64)
    if is_smoke:
        sids = sids[:6]
        X_log2 = X_log2[:6]

    c_obj = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    lookup = {g: j for j, g in enumerate(vocab)}
    aliases = c_obj["aliases"]

    coord = dict(np.load(COORD_NPZ, allow_pickle=False))
    c_mean = coord["mean"].astype(np.float32)
    c_scale = np.maximum(coord["scale"].astype(np.float32), 1e-5)
    fit_in = dict(np.load(FIT_IN_NPZ, allow_pickle=False))
    fit_rna_q = (fit_in["rna"].astype(np.float32) * c_scale[None, :] + c_mean[None, :]).astype(np.float32)
    fit_cov_mask = ((fit_rna_q > 0.05).mean(axis=0) >= 0.10) & (c_scale >= 0.25)
    q_probs = np.linspace(0.0, 1.0, 1001, dtype=np.float64)

    gcols = {}
    for i, sym in enumerate(gnames):
        su = str(sym).strip().upper().split("|")[0]
        cn = aliases.get(su, su)
        if cn in lookup:
            gcols.setdefault(lookup[cn], []).append(i)
    mapped = np.full((len(X_log2), len(vocab)), np.nan, dtype=np.float32)
    for j, ii in gcols.items():
        mapped[:, j] = X_log2[:, ii[0]] if len(ii) == 1 else np.nanmedian(X_log2[:, ii], axis=1)

    obs_cov = np.isfinite(mapped) & fit_cov_mask[None, :]
    common_cov = obs_cov.any(axis=0) & fit_cov_mask
    dst_q = np.quantile(fit_rna_q[:, common_cov].ravel(), q_probs)
    rna_q = np.full(mapped.shape, np.nan, dtype=np.float32)
    for si in range(len(mapped)):
        oi = obs_cov[si]
        fin_i = np.isfinite(mapped[si])
        if oi.sum() >= 50:
            sq = np.quantile(mapped[si, oi], q_probs)
            us, inv = np.unique(sq, return_inverse=True)
            ud = np.bincount(inv, weights=dst_q) / np.maximum(np.bincount(inv), 1.0)
            rna_q[si, fin_i] = np.interp(mapped[si, fin_i], us, ud).astype(np.float32)

    with h5py.File(REF_ATLAS_DIR / "K_direct.h5", "r") as hf:
        enz_names = hf["enzyme_names" if "enzyme_names" in hf else "enzyme_422_names"][:]
        enz_hgnc = hf["hgnc_symbols"][:]
    with h5py.File(REF_ATLAS_DIR / "Y_total.h5", "r") as hf:
        site_keys = hf["site_keys"][:]
        site_genes = hf["gene_symbols"][:]

    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")
    sys.path.insert(0, str(V2_INF_DIR))
    import v2_inference as V2I

    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)
    rz = runner.proj.quantile_to_fit_z(rna_q, within_cohort_center=False)
    gids = np.full(len(rz), 5902, dtype=np.int64)
    pred = runner.predict(rz, gids, materialize_sites=True, batch_size=64)

    with h5py.File(args.out / "K_direct.h5", "w") as hf:
        hf.create_dataset("K_direct", data=pred["E"].astype(np.float32))
        hf.create_dataset("sample_ids", data=np.asarray(sids, dtype="S"))
        hf.create_dataset("enzyme_names", data=enz_names)
        hf.create_dataset("hgnc_symbols", data=enz_hgnc)
    with h5py.File(args.out / "Y_total.h5", "w") as hf:
        hf.create_dataset("Y_total", data=pred["Y"][:, :33101].astype(np.float32))
        hf.create_dataset("sample_ids", data=np.asarray(sids, dtype="S"))
        hf.create_dataset("site_keys", data=site_keys)
        hf.create_dataset("gene_symbols", data=site_genes)
    with h5py.File(args.out / "RNA_log2.h5", "w") as hf:
        hf.create_dataset("log2_expr", data=mapped.astype(np.float32))
        hf.create_dataset("sample_ids", data=np.asarray(sids, dtype="S"))
        hf.create_dataset("gene_symbols", data=np.asarray(vocab, dtype="S"))

    b_sha = hashlib.sha256(BUNDLE_PATH.read_bytes()).hexdigest()
    metrics = {
        "n_samples": int(len(sids)),
        "vocab_mapped_genes": int(len(gcols)),
        "kdir_mean": round(float(np.nanmean(pred["E"])), 5),
        "kdir_std": round(float(np.nanstd(pred["E"])), 5),
        "ytotal_mean": round(float(np.nanmean(pred["Y"][:, :33101])), 5),
        "ytotal_std": round(float(np.nanstd(pred["Y"][:, :33101])), 5),
        "bundle_sha256_prefix": b_sha[:8],
        "within_cohort_center": False,
        "evaluation_split": "Strictly_External_HeldOut",
        "wall_sec": round(time.time() - t0, 2),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("[Step2b Melanoma V2 Decode] Done:", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
