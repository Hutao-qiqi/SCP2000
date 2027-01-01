#!/usr/bin/env python3
"""Decodes the I-SPY2 breast cancer transcriptomic cohort (GSE194040) through the frozen
ensemble checkpoint using deterministic uncentered float32 inference with TF32 and bf16
disabled. Invokes the shared shard decoder and writes metrics and reproducibility audit JSON
files, preserving traceable upstream inference provenance for downstream drug-response
evaluation and clinical trial replication.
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

"""Step 1: GPU Decode & V2Runner Reproducibility Verification for GEO.GSE194040_ISPY2 (n=988, gid=5103).
Strictly uses scp2000_frozen_ensemble.pt (091c6ea2), float32, uncentered, allow_tf32=False, bf16 disabled.
"""

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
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
SHARD_H5 = ROOT / "experiments/bulk/patient_drug_recommendation_20261129/cache/ispy2_input_shard.h5"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--git-commit", type=str, default="9d194d6")
    args = ap.parse_args()

    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Run standard Atlas v2 shard decoder
    shard_script = (Path(__file__).resolve().parents[4] / "analyses/_shared/run_atlas_v2_shard.py")
    subprocess.check_call([
        sys.executable, str(shard_script),
        "--shard-h5", str(SHARD_H5),
        "--bundle", str(BUNDLE_PATH),
        "--git-commit", args.git_commit,
        "--out", str(args.out),
        "--ws", str(ROOT),
        "--device", dev,
        "--batch-size", "128",
    ])

    # 2. Run V2Runner directly (in smoke mode on 2 samples so platform file-tracer captures all bundle dependencies!)
    sys.path.insert(0, str(V2_INF_DIR))
    import v2_inference as V2I

    with h5py.File(SHARD_H5, "r") as hf:
        rz = np.asarray(hf["cohorts/c_0000/rna_q"][:2 if is_smoke else None], dtype=np.float32)
        gids = np.asarray(hf["cohorts/c_0000/gids"][:2 if is_smoke else None], dtype=np.int64)

    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)
    pred = runner.predict(rz, gids, materialize_sites=True, batch_size=128)

    c_dir = args.out / "cohorts/bulk/GEO.GSE194040_ISPY2"
    repro = {"n_evaluated": int(len(rz))}
    if not is_smoke and (c_dir / "K_direct.h5").is_file():
        with h5py.File(c_dir / "K_direct.h5", "r") as hf:
            kdir_h5 = np.asarray(hf["K_direct"][:], dtype=np.float32)
        with h5py.File(c_dir / "Y_total.h5", "r") as hf:
            yt_h5 = np.asarray(hf["Y_total"][:], dtype=np.float32)
        repro["max_abs_diff_K_direct"] = float(np.max(np.abs(pred["E"] - kdir_h5)))
        repro["max_abs_diff_Y_total"] = float(np.max(np.abs(pred["Y"] - yt_h5)))
        assert repro["max_abs_diff_K_direct"] < 1e-4, f"K_direct diff {repro['max_abs_diff_K_direct']}"
        assert repro["max_abs_diff_Y_total"] < 1e-4, f"Y_total diff {repro['max_abs_diff_Y_total']}"

    m_path = args.out / "metrics.json"
    metrics = json.loads(m_path.read_text()) if m_path.is_file() else {}
    if "max_abs_diff_K_direct" in repro:
        metrics["repro_max_abs_diff_K_direct"] = repro["max_abs_diff_K_direct"]
        metrics["repro_max_abs_diff_Y_total"] = repro["max_abs_diff_Y_total"]
    metrics["step1_wall_sec"] = round(time.time() - t0, 2)
    m_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "V2RUNNER_REPRO_AUDIT.json").write_text(json.dumps(repro, indent=2) + "\n")
    print("[Step1 ISPY2 GPU] Done:", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
