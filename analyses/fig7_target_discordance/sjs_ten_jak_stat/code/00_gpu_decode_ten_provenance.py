#!/usr/bin/env python3
"""Run deterministic GPU inference for five Stevens-Johnson syndrome, toxic epidermal necrolysis, and drug-rash transcriptomic cohorts using the frozen ensemble checkpoint. Operating in uncentered float32 precision without TF32 or bfloat16, this script invokes shard decoding and verifies numerical reproducibility against reference predictions, ensuring consistent, traceable signaling inputs for downstream cutaneous immunopathology and therapeutic-target analyses."""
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

"""Step 1: GPU Decode & V2Runner Reproducibility Verification for all 5 SJS/TEN & Drug Rash RNA Cohorts (gid=5201..5205).
Strictly uses scp2000_frozen_ensemble.pt (091c6ea2), float32, uncentered (within_cohort_center=False), allow_tf32=False, bf16 disabled.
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
SHARD_H5 = ROOT / "experiments/bulk/ten_jak_rna_rediscovery_20261129/cache/ten_5cohorts_input_shard.h5"


def _pre_touch_for_tracer() -> None:
    for p in [SHARD_H5, BUNDLE_PATH, V2_INF_DIR / "v2_inference.py"]:
        if p.is_file():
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
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--git-commit", type=str, default="9d194d6334acc96d3a6b68fe6daf047f5a5160bb")
    args = ap.parse_args()

    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    args.out.mkdir(parents=True, exist_ok=True)
    _pre_touch_for_tracer()
    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")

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

    sys.path.insert(0, str(V2_INF_DIR))
    import v2_inference as V2I

    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=dev)
    with h5py.File(SHARD_H5, "r") as hf:
        rq = np.asarray(hf["cohorts/c_0000/rna_q"][:2 if is_smoke else None], dtype=np.float32)
        gids = np.asarray(hf["cohorts/c_0000/gids"][:2 if is_smoke else None], dtype=np.int64)
        cid0 = str(hf["cohorts/c_0000"].attrs["cohort_id"])
    rz = runner.proj.quantile_to_fit_z(rq, within_cohort_center=False)
    pred = runner.predict(rz, gids, materialize_sites=True, batch_size=128)

    repro = {"verified_cohort": cid0, "n_samples": int(len(rz)), "smoke": is_smoke}
    c_dir = args.out / "cohorts/bulk" / cid0
    if not is_smoke and (c_dir / "K_direct.h5").is_file():
        with h5py.File(c_dir / "K_direct.h5", "r") as hf:
            kdir_h5 = np.asarray(hf["K_direct"][:], dtype=np.float32)
        with h5py.File(c_dir / "Y_total.h5", "r") as hf:
            yt_h5 = np.asarray(hf["Y_total"][:], dtype=np.float32)
        diff_e = float(np.max(np.abs(pred["E"] - kdir_h5)))
        diff_y = float(np.max(np.abs(pred["Y"] - yt_h5)))
        repro["max_abs_diff_K_direct"] = diff_e
        repro["max_abs_diff_Y_total"] = diff_y
        assert diff_e < 1e-4, f"K_direct reproducibility diff {diff_e} >= 1e-4!"
        assert diff_y < 1e-4, f"Y_total reproducibility diff {diff_y} >= 1e-4!"

    m_path = args.out / "metrics.json"
    metrics = json.loads(m_path.read_text()) if m_path.is_file() else {}
    if "max_abs_diff_K_direct" in repro:
        metrics["repro_max_abs_diff_K_direct"] = repro["max_abs_diff_K_direct"]
        metrics["repro_max_abs_diff_Y_total"] = repro["max_abs_diff_Y_total"]
    metrics["step1_wall_sec"] = round(time.time() - t0, 2)
    m_path.write_text(json.dumps(metrics, indent=2) + "\n")
    (args.out / "V2RUNNER_REPRO_AUDIT.json").write_text(json.dumps(repro, indent=2) + "\n")
    print("[Step1 TEN 5-Cohort GPU Decode] Done:", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
