#!/usr/bin/env python3
"""Decode the external WiDr BRAF-V600E vemurafenib feedback RNA-seq cohort into predicted kinase activities and phosphosite profiles.

Normalizes raw counts to log2 CPM, applies frozen quantile mapping, and runs uncentered float32 ensemble inference to write HDF5 predictions and summary metrics. This enables out-of-sample evaluation of adaptive MAPK and cell-cycle drug-feedback signaling.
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
from io import StringIO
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
import pandas as pd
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
ENSG_H5_DIR = ROOT / "01_data/01_raw/public_sjs_ten_20261129/GSE235512"
WIDR_DIR = ROOT / "experiments/bulk/widr_feedback_validation_20261026/intermediates"
REF_ATLAS_DIR = ROOT / "01_data/03_results/atlas_v2/bulk/Paired.kidney_clark2019.tumor"


def _pre_touch() -> None:
    paths = (
        sorted(WIDR_DIR.glob("rna_normalised.tsv.part*"))
        + [
            WIDR_DIR / "rna_metadata.tsv",
            BUNDLE_PATH,
            CACHE_JSON,
            COORD_NPZ,
            V2_INF_DIR / "v2_inference.py",
            REF_ATLAS_DIR / "K_direct.h5",
            REF_ATLAS_DIR / "Y_total.h5",
        ]
    )
    h5s = sorted(ENSG_H5_DIR.glob("*.h5"))
    if h5s:
        paths.append(h5s[0])
    for p in paths:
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

    parts = sorted(WIDR_DIR.glob("rna_normalised.tsv.part*"))
    raw_txt = "".join(p.read_text(encoding="utf-8") for p in parts)
    df_rna = pd.read_csv(StringIO(raw_txt), sep="\t", index_col=0)
    if is_smoke:
        df_rna = df_rna.iloc[:, :6]

    h5s = sorted(ENSG_H5_DIR.glob("*.h5"))
    with h5py.File(h5s[0], "r") as hf:
        eids = [x.decode() for x in hf["matrix/features/id"][:63677]]
        esyms = [x.decode() for x in hf["matrix/features/name"][:63677]]
    ens2sym = {e.split(".")[0]: s for e, s in zip(eids, esyms)}

    c_obj = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    lookup = {g: j for j, g in enumerate(vocab)}
    aliases = c_obj["aliases"]
    src_knots = np.asarray(c_obj["src_knots"], dtype=np.float64)
    dst_knots = np.asarray(c_obj["dst_knots"], dtype=np.float64)

    X_counts = np.maximum(df_rna.to_numpy(dtype=np.float64).T, 0.0)
    tot = np.maximum(np.nansum(X_counts, axis=1, keepdims=True), 1.0)
    cpm = (X_counts / tot * 1e6).astype(np.float32)

    gcols = {}
    for i, eid in enumerate(df_rna.index):
        sym = ens2sym.get(str(eid).split(".")[0], str(eid)).strip().upper()
        cn = aliases.get(sym, sym)
        if cn in lookup:
            gcols.setdefault(lookup[cn], []).append(i)
    mapped_cpm = np.full((len(cpm), len(vocab)), np.nan, dtype=np.float32)
    for j, ii in gcols.items():
        mapped_cpm[:, j] = cpm[:, ii[0]] if len(ii) == 1 else np.nansum(cpm[:, ii], axis=1)
    log2_cpm1 = np.where(np.isfinite(mapped_cpm), np.log2(np.maximum(mapped_cpm, 0.0) + 1.0), np.nan).astype(np.float32)
    ok = np.isfinite(log2_cpm1)
    rna_q = np.full_like(log2_cpm1, np.nan, dtype=np.float32)
    rna_q[ok] = np.interp(log2_cpm1[ok], src_knots, dst_knots).astype(np.float32)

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
    gids = np.full(len(rz), 5901, dtype=np.int64)
    pred = runner.predict(rz, gids, materialize_sites=True, batch_size=64)

    sids = [str(c) for c in df_rna.columns]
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
    with h5py.File(args.out / "RNA_log2CPM1.h5", "w") as hf:
        hf.create_dataset("log2_cpm1", data=log2_cpm1.astype(np.float32))
        hf.create_dataset("sample_ids", data=np.asarray(sids, dtype="S"))
        hf.create_dataset("gene_symbols", data=np.asarray(vocab, dtype="S"))

    b_sha = hashlib.sha256(BUNDLE_PATH.read_bytes()).hexdigest()
    metrics = {
        "n_samples": int(len(sids)),
        "vocab_mapped_genes": int(len(gcols)),
        "vocab_coverage": round(float(len(gcols) / len(vocab)), 5),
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
    print("[Step2a WiDr V2 Decode] Done:", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
