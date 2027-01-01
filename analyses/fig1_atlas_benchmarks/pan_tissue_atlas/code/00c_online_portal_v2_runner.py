#!/usr/bin/env python3
"""Project user-uploaded bulk RNA expression matrices into uncentered phosphosite and protein-baseline readouts using the frozen SCP2000 ensemble.

Verifies bundle SHA-256 integrity, harmonizes gene symbols with HGNC aliases, rescales supported expression inputs, enforces sample gene-coverage quality control, and writes HDF5 readout matrices and audit reports supporting reproducible online profiling of bulk transcriptomes."""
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
import torch
torch.set_num_threads(max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

import argparse
import csv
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
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = _scp2000_raw_cohorts_root()
V2_INF_DIR = (Path(__file__).resolve().parents[4] / "analyses/_shared")
for _p in (str(V2_INF_DIR), str(Path(__file__).resolve().parents[4] / "src"), str(CODE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v2_inference import V2Runner

EXPECTED_BUNDLE_SHA256 = "091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"
FROZEN_BUNDLE_PATH = Path(os.environ.get("SCP2000_BUNDLE_PATH", "") or (WS / "weights/scp2000_frozen_ensemble.pt"))
ENZYME_HGNC_MAP_TSV = _scp2000_interm_path(WS, "experiments/expert_runs", "v2_full_evaluation_frozen_release_20261128/reference/kinase_hgnc_reference.tsv")
RELEASE_VERSION = "scp2000_v2_091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"
ONLINE_COHORT_GID = 2000

MISSING_TOKENS = {"", "NA", "NaN", "nan", "N/A", "null", "NULL", "None"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def load_hgnc_aliases(hgnc_path: Path | None) -> Dict[str, str]:
    aliases: Dict[str, str] = {}
    if hgnc_path is None or not hgnc_path.is_file():
        return aliases
    with hgnc_path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            sym = str(row.get("symbol", "")).strip().upper()
            if not sym:
                continue
            aliases[sym] = sym
            for col in ("alias_symbol", "prev_symbol"):
                raw = str(row.get(col, "")).strip().strip('"')
                if not raw:
                    continue
                for tok in raw.split("|"):
                    t_up = tok.strip().upper()
                    if t_up and t_up not in aliases:
                        aliases[t_up] = sym
    return aliases


def load_enzyme_hgnc_symbols(enzyme_names_422: List[str]) -> np.ndarray:
    if ENZYME_HGNC_MAP_TSV.is_file():
        r2h: Dict[str, str] = {}
        with ENZYME_HGNC_MAP_TSV.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                r2h[str((row["enzyme_name"] if "enzyme_name" in row else row["enzyme_422_name"])).strip()] = str(row["hgnc_symbol"]).strip().upper()
        return np.array([r2h.get(e, e) for e in enzyme_names_422], dtype=str)
    return np.asarray(enzyme_names_422, dtype=str)


def read_normalized_matrix(matrix_path: Path) -> Tuple[List[str], List[str], np.ndarray]:
    """Read genes_by_samples TSV (`gene\tS1\tS2...`) into sample_ids, gene_names, and X [N_samples, N_genes] float32."""
    csv.field_size_limit(1 << 20)
    with matrix_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        first = fh.readline()
        delim = "\t" if "\t" in first else ","
        fh.seek(0)
        rows = [r for r in csv.reader(fh, delimiter=delim) if any(r)]
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ValueError("Input matrix must contain a header and at least one gene row and sample column.")
    sample_ids = [str(c).strip() for c in rows[0][1:]]
    n_samples = len(sample_ids)
    n_genes = len(rows) - 1
    gene_names: List[str] = []
    X_gs = np.full((n_genes, n_samples), np.nan, dtype=np.float32)
    for gi, r in enumerate(rows[1:]):
        gene_names.append(str(r[0]).strip())
        for si in range(n_samples):
            tok = r[si + 1].strip() if (si + 1) < len(r) else ""
            if tok in MISSING_TOKENS:
                continue
            X_gs[gi, si] = float(tok)
    return sample_ids, gene_names, np.ascontiguousarray(X_gs.T, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Project bulk RNA matrix into SCP2000 v2 readouts using V2Runner (091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7)")
    p.add_argument("--source-id", required=True)
    p.add_argument("--matrix", type=Path, required=True)
    p.add_argument("--gene-mode", default="symbol")
    p.add_argument("--feature-level", default="gene")
    p.add_argument("--input-scale", required=True, choices=["tpm", "log2_tpm_plus_1", "toil_log2_tpm_plus_0p001", "fpkm", "counts"])
    p.add_argument("--model-root", type=Path, default=None)
    p.add_argument("--release", default=RELEASE_VERSION)
    p.add_argument("--frozen-rna-map", type=Path, default=None)
    p.add_argument("--hgnc-table", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--mapping-workers", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--minimum-gene-coverage", type=float, default=0.60)
    p.add_argument("--git-commit", default="unrecorded")
    p.add_argument("--device", default="cpu")
    args, _ = p.parse_known_args()
    return args


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    obs_sha = sha256_file(FROZEN_BUNDLE_PATH)
    if obs_sha != EXPECTED_BUNDLE_SHA256:
        raise RuntimeError(f"Frozen v2 bundle SHA-256 mismatch: {obs_sha} != {EXPECTED_BUNDLE_SHA256}")

    sample_ids, gene_names, X = read_normalized_matrix(args.matrix)
    n_samples = len(sample_ids)

    if args.input_scale == "toil_log2_tpm_plus_0p001":
        x_fin = np.where(np.isfinite(X), X.astype(np.float64), 0.0)
        X = np.where(np.isfinite(X), np.log2(np.maximum(np.power(2.0, x_fin) - 0.001, 0.0) + 1.0), np.nan).astype(np.float32)
    elif args.input_scale == "fpkm":
        x_pos = np.where(np.isfinite(X), np.maximum(X.astype(np.float64), 0.0), 0.0)
        row_sum = np.maximum(x_pos.sum(axis=1, keepdims=True), 1e-12)
        X = np.where(np.isfinite(X), x_pos / row_sum * 1e6, np.nan).astype(np.float32)

    scale_to_kind = {
        "tpm": "cpm",
        "fpkm": "cpm",
        "log2_tpm_plus_1": "log2_cpm1",
        "toil_log2_tpm_plus_0p001": "log2_cpm1",
        "counts": "raw_counts",
    }
    input_kind = scale_to_kind[args.input_scale]

    runner = V2Runner(bundle_path=FROZEN_BUNDLE_PATH, ws=WS, code_root=CODE_ROOT, device=args.device)
    hgnc_aliases = load_hgnc_aliases(args.hgnc_table)

    # Map RNA to v2 reference z-space strictly WITHOUT within-cohort centering
    rna_z, audit = runner.map_rna_to_fit_z(
        X,
        gene_names,
        input_kind=input_kind,
        within_cohort_center=False,
        extra_aliases=hgnc_aliases if hgnc_aliases else None,
    )

    # Compute exact per-sample vocabulary coverage against the 19,938-gene model vocabulary
    n_vocab = len(runner.proj.vocab)
    gene_cols: Dict[int, List[int]] = {}
    for i, sym in enumerate(gene_names):
        s_up = str(sym).strip().upper()
        if hgnc_aliases and s_up in hgnc_aliases:
            s_up = hgnc_aliases[s_up]
        mapped_sym = runner.proj.aliases.get(s_up, s_up)
        j = runner.proj.gene_lookup.get(mapped_sym)
        if j is not None:
            gene_cols.setdefault(j, []).append(i)

    sample_obs_vocab = np.zeros(n_samples, dtype=np.int64)
    for _, cols_i in gene_cols.items():
        sample_obs_vocab += np.isfinite(X[:, cols_i]).any(axis=1).astype(np.int64)
    sample_cov = sample_obs_vocab.astype(np.float64) / float(n_vocab)
    qc_pass = sample_cov >= float(args.minimum_gene_coverage)

    gids = np.full(n_samples, ONLINE_COHORT_GID, dtype=np.int64)
    out = runner.predict(rna_z, gids, materialize_sites=True, batch_size=max(1, int(args.batch_size)))

    raw_dp, _, _ = runner.C._predict_rna_proteins(WS, rna_z, runner.proj.rna_keys)
    raw_dp = np.asarray(raw_dp, dtype=np.float32)

    scored_keys = np.asarray(runner.scored_site_keys, dtype=str)
    scored_genes = np.array([runner.uniprot_acc_to_gene.get(k.split(":", 1)[0], "") for k in scored_keys], dtype=str)
    enz_names = np.asarray(runner.enzyme_names_422, dtype=str)
    enz_hgncs = load_enzyme_hgnc_symbols(list(runner.enzyme_names_422))
    parent_names = np.asarray([str(x) for x in runner.fref["parent_names"]], dtype=str)

    dt_str = h5py.string_dtype("utf-8")
    common_attrs = {
        "source_id": str(args.source_id),
        "release": RELEASE_VERSION,
        "bundle_sha256": EXPECTED_BUNDLE_SHA256,
        "git_commit": str(args.git_commit),
        "input_scale": str(args.input_scale),
        "assigned_gid": int(ONLINE_COHORT_GID),
        "uncentered": True,
        "dtype": "float32",
        "torch_num_threads": int(torch.get_num_threads()),
    }

    # 1. Write scp2000_v2_phosphosite.h5 (public v2 uncentered readouts only; zero internal kinase heads)
    ptm_h5 = args.output_dir / "scp2000_v2_phosphosite.h5"
    y_tot = np.asarray(out["Y"], dtype=np.float32)
    d_sh = np.asarray(out["D"], dtype=np.float32)
    f0_mat = np.asarray(out["F0"], dtype=np.float32)

    with h5py.File(ptm_h5, "w") as hf:
        hf.create_dataset("Y_total", data=y_tot, dtype=np.float32, compression="gzip", compression_opts=1)
        hf.create_dataset("scp2000_phosphosite", data=y_tot, dtype=np.float32, compression="gzip", compression_opts=1)
        hf.create_dataset("D", data=d_sh, dtype=np.float32, compression="gzip", compression_opts=1)
        hf.create_dataset("D_shared", data=d_sh, dtype=np.float32, compression="gzip", compression_opts=1)
        hf.create_dataset("F0", data=f0_mat, dtype=np.float32, compression="gzip", compression_opts=1)
        hf.create_dataset("sample_id", data=np.asarray(sample_ids, dtype=object), dtype=dt_str)
        hf.create_dataset("sample_ids", data=np.asarray(sample_ids, dtype=object), dtype=dt_str)
        hf.create_dataset("phosphosite_id", data=scored_keys.astype(object), dtype=dt_str)
        hf.create_dataset("site_keys", data=scored_keys.astype(object), dtype=dt_str)
        hf.create_dataset("gene_symbols", data=scored_genes.astype(object), dtype=dt_str)
        hf.create_dataset("qc_pass", data=qc_pass, dtype=bool)
        for k, v in common_attrs.items():
            hf.attrs[k] = v

    # 2. Write predicted_total_protein.h5
    prot_h5 = args.output_dir / "predicted_total_protein.h5"
    with h5py.File(prot_h5, "w") as hf:
        hf.create_dataset("F0", data=f0_mat, dtype=np.float32, compression="gzip", compression_opts=1)
        hf.create_dataset("predicted_total_protein", data=raw_dp, dtype=np.float32, compression="gzip", compression_opts=1)
        hf.create_dataset("sample_id", data=np.asarray(sample_ids, dtype=object), dtype=dt_str)
        hf.create_dataset("sample_ids", data=np.asarray(sample_ids, dtype=object), dtype=dt_str)
        hf.create_dataset("site_keys", data=scored_keys.astype(object), dtype=dt_str)
        hf.create_dataset("gene_symbols", data=scored_genes.astype(object), dtype=dt_str)
        hf.create_dataset("parent_names", data=parent_names.astype(object), dtype=dt_str)
        hf.create_dataset("qc_pass", data=qc_pass, dtype=bool)
        for k, v in common_attrs.items():
            hf.attrs[k] = v

    # 3. Write input_qc.tsv
    qc_tsv = args.output_dir / "input_qc.tsv"
    with qc_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow([
            "sample_id", "qc_pass", "matched_vocab_genes", "vocab_size",
            "gene_coverage", "input_scale", "release", "bundle_sha256",
        ])
        for si, sid in enumerate(sample_ids):
            w.writerow([
                sid,
                "true" if bool(qc_pass[si]) else "false",
                int(sample_obs_vocab[si]),
                int(n_vocab),
                f"{sample_cov[si]:.6f}",
                args.input_scale,
                RELEASE_VERSION,
                EXPECTED_BUNDLE_SHA256,
            ])

    # 4. Write projection_report.json
    n_pass = int(qc_pass.sum())
    n_rej = int((~qc_pass).sum())
    report = {
        "status": "complete" if n_pass >= 1 else "rejected",
        "source_id": str(args.source_id),
        "release": RELEASE_VERSION,
        "bundle_sha256": EXPECTED_BUNDLE_SHA256,
        "git_commit": str(args.git_commit),
        "input_scale": str(args.input_scale),
        "assigned_gid": int(ONLINE_COHORT_GID),
        "uncentered": True,
        "dtype": "float32",
        "torch_num_threads": int(torch.get_num_threads()),
        "total_samples": int(n_samples),
        "qc_pass_samples": n_pass,
        "qc_rejected_samples": n_rej,
        "minimum_gene_coverage": float(args.minimum_gene_coverage),
        "n_phosphosites": int(len(scored_keys)),
        "audit": audit,
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    (args.output_dir / "projection_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
