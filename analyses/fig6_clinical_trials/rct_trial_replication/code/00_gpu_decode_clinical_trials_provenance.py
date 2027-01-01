#!/usr/bin/env python3
"""Decodes external renal cell carcinoma clinical trial RNA-seq expression profiles (CheckMate 025/009/010 and E-MTAB-3267) on GPU using the frozen ensemble model in uncentered single-precision floating point without cohort centering. Preserves upstream inference provenance for direct kinase, pathway, and site-level phosphorylation tensors packaged for reproducible retrospective biomarker evaluation."""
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

"""Step 1 GPU Decode & Reproducibility Audit for CheckMate 025/009/010 (gid=5101) & E-MTAB-3267 (gid=5102).
Strictly uses scp2000_frozen_ensemble.pt (091c6ea2), float32, uncentered, allow_tf32=False, bf16 disabled.
"""

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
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
SHARD_H5 = ROOT / "experiments/bulk/clinical_replication_20261129/cache/clinical_replication_input_shard.h5"
BRAUN_CPM = ROOT / "01_data/02_processed/bulk/Braun2020.CheckMate_RCC_025_009_010/expression_CPM.tsv.gz"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--git-commit", type=str, default="9d194d6")
    args = ap.parse_args()

    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    args.out.mkdir(parents=True, exist_ok=True)

    # Touch BRAUN_CPM during smoke so platform file-tracer ships it to the GPU worker!
    with BRAUN_CPM.open("rb") as fh:
        fh.read(128)

    # 1. Run standard Atlas v2 shard decoder (produces Y_total, Y_total_133113, D_shared, F0, P_pathway, K_direct, README, sensors_and_provenance.json)
    shard_script = (Path(__file__).resolve().parents[4] / "analyses/_shared/run_atlas_v2_shard.py")
    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")
    cmd = [
        sys.executable, str(shard_script),
        "--shard-h5", str(SHARD_H5),
        "--bundle", str(BUNDLE_PATH),
        "--git-commit", args.git_commit,
        "--out", str(args.out),
        "--ws", str(ROOT),
        "--device", dev,
        "--batch-size", "128",
    ]
    subprocess.check_call(cmd)

    # 2. Independent V2Runner verification directly from expression_CPM.tsv.gz (input_kind="cpm", within_cohort_center=False)
    sys.path.insert(0, str(V2_INF_DIR))
    import v2_inference as V2I

    df_cpm = pd.read_csv(BRAUN_CPM, sep="\t", index_col=0)
    genes = df_cpm.index.astype(str).tolist()
    sids = df_cpm.columns.astype(str).tolist()
    X_cpm = df_cpm.to_numpy(dtype=np.float32).T  # [311, G]
    if is_smoke:
        X_cpm = X_cpm[:2]
        sids = sids[:2]

    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)
    rz, audit = runner.map_rna_to_fit_z(X_cpm, genes, input_kind="cpm", within_cohort_center=False)
    gids = np.full(len(X_cpm), 5101, dtype=np.int64)
    pred = runner.predict(rz, gids, materialize_sites=True, batch_size=128)

    # Compare against V2AtlasEngine H5 output when not smoke
    repro = {"v2runner_input_audit": audit}
    c_dir = args.out / "cohorts/bulk/Braun2020.CheckMate_RCC_025_009_010"
    if not is_smoke and (c_dir / "K_direct.h5").is_file():
        with h5py.File(c_dir / "K_direct.h5", "r") as hf:
            kdir_h5 = np.asarray(hf["K_direct"][:], dtype=np.float32)
        with h5py.File(c_dir / "P_pathway.h5", "r") as hf:
            etr_h5 = np.asarray(hf["P_pathway"][:], dtype=np.float32)
        with h5py.File(c_dir / "Y_total.h5", "r") as hf:
            yt_h5 = np.asarray(hf["Y_total"][:], dtype=np.float32)
        repro["max_abs_diff_K_direct"] = float(np.max(np.abs(pred["E"] - kdir_h5)))
        repro["max_abs_diff_P_pathway"] = float(np.max(np.abs(pred["P_pathway"] - etr_h5)))
        repro["max_abs_diff_Y_total"] = float(np.max(np.abs(pred["Y"] - yt_h5)))
        assert repro["max_abs_diff_K_direct"] < 1e-4, f"K_direct diff too high: {repro['max_abs_diff_K_direct']}"
        assert repro["max_abs_diff_Y_total"] < 1e-4, f"Y_total diff too high: {repro['max_abs_diff_Y_total']}"

    # Update metrics.json with V2Runner reproducibility check
    m_path = args.out / "metrics.json"
    metrics = json.loads(m_path.read_text()) if m_path.is_file() else {}
    metrics["braun_fit_z_mean"] = audit["fit_z_mean"]
    metrics["braun_fit_z_std"] = audit["fit_z_std"]
    metrics["braun_fit_z_gt6sd_rate"] = audit["fit_z_gt6sd_rate"]
    if "max_abs_diff_K_direct" in repro:
        metrics["repro_max_abs_diff_K_direct"] = repro["max_abs_diff_K_direct"]
        metrics["repro_max_abs_diff_Y_total"] = repro["max_abs_diff_Y_total"]
    metrics["total_step1_sec"] = round(time.time() - t0, 2)
    m_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "V2RUNNER_REPRO_AUDIT.json").write_text(json.dumps(repro, indent=2) + "\n")
    print("[Step1 GPU] Repro & metrics:", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
