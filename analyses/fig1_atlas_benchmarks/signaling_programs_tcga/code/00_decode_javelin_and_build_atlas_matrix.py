#!/usr/bin/env python3
"""Decode bulk and deconvolved compartment transcriptomes from the JAVELIN Renal 101 clinical trial using the frozen SCP2000 ensemble.

Verifies bundle checksum integrity, applies linear CPM normalization with uncentered quantile mapping, aligns published clinical outcomes and pathway signatures, and writes float32 phosphosite, kinase, and substrate-baseline matrices enabling translational signaling analyses in renal cell carcinoma."""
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

"""Step 1: Uncentered float32 V2 inference on JAVELIN Renal 101 (n=726 Phase III trial).
Strictly uses scp2000_frozen_ensemble.pt (sha256 prefix 091c6ea2) via V2Runner,
linear CPM normalization, and zero row/column centering.
"""

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, str(max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 8))

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import openpyxl
import pandas as pd
import torch

n_threads = max(1, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 8
torch.set_num_threads(n_threads)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # pure IEEE-754 float32

ROOT = _scp2000_raw_cohorts_root()
OUT_ROOT = ROOT / "experiments/bulk/clinical_signaling_programs_20261129"
BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
V2_INF_DIR = (Path(__file__).resolve().parents[4] / "analyses/_shared")
CODE_ROOT = _scp2000_raw_cohorts_root()

sys.path.insert(0, str(V2_INF_DIR))
import v2_inference as V2I


def verify_bundle_sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    digest = h.hexdigest()
    assert digest.startswith("091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7"), f"Unexpected bundle sha256: {digest}"
    return digest


def map_linear_cpm_to_v2_rz(
    runner: V2I.V2Runner,
    linear_mat: np.ndarray,
    gene_symbols: List[str],
    apply_cpm: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Normalize linear expression to CPM (1e6 per sample), map via HGNC alias (nanmedian on duplicates),
    apply log2(v + 1) -> frozen knots -> quantile_to_fit_z(..., within_cohort_center=False).
    Strictly float32, strictly uncentered.
    """
    v = np.asarray(linear_mat, dtype=np.float64)
    v = np.maximum(v, 0.0)
    raw_sums = np.nansum(v, axis=1, keepdims=True)
    if apply_cpm:
        v = v * (1e6 / np.maximum(raw_sums, 1.0))
    cpm_sums = np.nansum(v, axis=1)

    vocab = runner.proj.vocab
    lookup = runner.proj.gene_lookup
    aliases = runner.proj.aliases

    gene_cols: Dict[int, List[int]] = {}
    for i, sym in enumerate(gene_symbols):
        s_up = str(sym).strip().upper()
        canon = aliases.get(s_up, aliases.get(s_up.split(".")[0], s_up))
        j = lookup.get(canon)
        if j is not None:
            gene_cols.setdefault(j, []).append(i)

    mapped = np.full((len(v), len(vocab)), np.nan, dtype=np.float64)
    for j, ii in gene_cols.items():
        if len(ii) == 1:
            mapped[:, j] = v[:, ii[0]]
        else:
            mapped[:, j] = np.nanmedian(v[:, ii], axis=1)

    ok = np.isfinite(mapped)
    x_log = np.full(mapped.shape, np.nan, dtype=np.float32)
    x_log[ok] = np.log2(np.maximum(mapped[ok], 0.0) + 1.0).astype(np.float32)

    rna_q = np.full(mapped.shape, np.nan, dtype=np.float32)
    rna_q[ok] = np.interp(x_log[ok], runner.proj.src_knots, runner.proj.dst_knots).astype(np.float32)
    rna_z = runner.proj.quantile_to_fit_z(rna_q, within_cohort_center=False).astype(np.float32)

    sensors = {
        "n_samples": int(len(v)),
        "n_input_genes": int(len(gene_symbols)),
        "n_vocab_matched": int(len(gene_cols)),
        "vocab_coverage": round(len(gene_cols) / float(len(vocab)), 4),
        "raw_colsum_median": round(float(np.median(raw_sums)), 2),
        "cpm_colsum_median": round(float(np.median(cpm_sums)), 2),
        "rna_z_mean": round(float(np.mean(rna_z)), 4),
        "rna_z_std": round(float(np.std(rna_z)), 4),
        "rna_z_gt6sd": round(float(np.mean(np.abs(rna_z) > 6.0)), 6),
    }
    return rna_z, x_log, sensors


def load_motzer_2020_tables(sample_order: List[str]) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Load clinical PFS, arms, PD-L1, official Motzer 2020 26-gene Immuno & 26-gene Angio signatures,
    pathway scores, and somatic mutations aligned to the 726 patients."""
    pt4 = pd.read_csv(
        ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/efficacy_v4/patients.tsv.gz",
        sep="\t",
    )
    pt = pt4[pt4["analysis_included"] == True].set_index("sample_id").loc[sample_order].copy()

    xlsx = ROOT / "01_data/clinical_treatment/raw/javelin_renal101/supplementary_tables.xlsx"
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)

    # S8: 26-gene Angio signature
    angio26: List[str] = []
    for i, r in enumerate(wb["S8_Renal101_Angio_signature"].iter_rows(values_only=True)):
        if i == 0:
            continue
        for x in r:
            if x is not None and str(x).strip():
                angio26.append(str(x).strip().upper())

    # S15: 26-gene Immuno signature
    immuno26: List[str] = []
    for r in wb["S15_Pathway_genesets"].iter_rows(values_only=True):
        if r[0] and str(r[0]).strip() == "B9991003_Javelin_Renal_101_genes26":
            immuno26 = [str(x).strip().upper() for x in r[2:] if x is not None and str(x).strip()]
            break

    # S16: Official per-patient pathway scores from Motzer et al. Nat Med 2020
    ws16 = wb["S16_Pathway_scores"]
    it16 = ws16.iter_rows(values_only=True)
    next(it16)  # title row
    hdr16 = [str(x).strip() for x in next(it16) if x is not None]
    rows16 = []
    for r in it16:
        if r and r[0] is not None:
            rows16.append(r[: len(hdr16)])
    df16 = pd.DataFrame(rows16, columns=hdr16).set_index("row_id")
    for col in [
        "B9991003_Javelin_Renal_101_genes26",
        "B9991003_rc3_Angiogenesis",
        "B9991003_c3_Angiogenesis",
        "MCDERMOTT_ANGIO",
        "MCDERMOTT_TEFF",
        "MCDERMOTT_MYELOID_INFLAMMATION",
        "Tcell_inflammed_GEP_MERCK",
        "B9991003_rc9_Cell_cycle",
        "B9991003_c9_Cell_cycle",
        "B9991003_rc11_EMT",
        "B9991003_c12_TNFa_signaling_via_NFkB",
    ]:
        if col in df16.columns:
            pt[f"motzer_{col}"] = pd.to_numeric(df16[col], errors="coerce").reindex(pt.index)

    # S12: CD8 IHC & tumor purity where available
    ws12 = wb["S12_CD8_IHC_data"]
    it12 = ws12.iter_rows(values_only=True)
    next(it12)
    hdr12 = [str(x).strip() for x in next(it12) if x is not None]
    rows12 = [r[: len(hdr12)] for r in it12 if r and r[0] is not None]
    df12 = pd.DataFrame(rows12, columns=hdr12).set_index("ID")
    for col in hdr12[1:]:
        pt[f"ihc_{col}"] = pd.to_numeric(df12[col], errors="coerce").reindex(pt.index)

    wb.close()
    return pt.reset_index(), {"JAVELIN_Immuno_26": immuno26, "JAVELIN_Angio_26": angio26}


def main() -> int:
    t0 = time.time()
    bundle_sha = verify_bundle_sha(BUNDLE_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Step1 JAVELIN] Initializing V2Runner on {device} (threads={n_threads}, bundle={bundle_sha[:12]})...", flush=True)

    runner = V2I.V2Runner(bundle_path=BUNDLE_PATH, ws=ROOT, code_root=CODE_ROOT, device=device)
    emap = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    kdir_names = emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"].astype(str).tolist()
    hgnc_symbols = emap["hgnc_symbol"].astype(str).tolist()
    rna_vocab_cols = emap["rna_vocab_col"].to_numpy(dtype=np.int64)

    # Ensure exact permutation matching Atlas v2 K_direct.h5 order
    b_map = {str(x).strip().upper(): i for i, x in enumerate(runner.enzyme_names_422)}
    perm_422 = np.array([b_map[str(x).strip().upper()] for x in kdir_names], dtype=np.int64)

    # 1. Bulk JAVELIN (726 patients)
    jav_pq = pd.read_parquet(ROOT / "01_data/clinical_treatment/intermediate/javelin_renal101/rna_log2_tpm_plus1.parquet")
    pt_df, sig_genes = load_motzer_2020_tables(jav_pq.index.astype(str).tolist())
    sample_ids = pt_df["sample_id"].astype(str).to_numpy()
    jav_pq = jav_pq.loc[sample_ids]

    linear_bulk = np.maximum(np.exp2(jav_pq.to_numpy(dtype=np.float64)) - 1.0, 0.0)
    rz_bulk_cpm, xlog_bulk_cpm, sens_bulk_cpm = map_linear_cpm_to_v2_rz(
        runner, linear_bulk, jav_pq.columns.astype(str).tolist(), apply_cpm=True
    )
    rz_bulk_raw, _, sens_bulk_raw = map_linear_cpm_to_v2_rz(
        runner, linear_bulk, jav_pq.columns.astype(str).tolist(), apply_cpm=False
    )
    cpm_vs_raw_r = float(np.corrcoef(rz_bulk_cpm.ravel(), rz_bulk_raw.ravel())[0, 1])

    gids_bulk = np.full(len(sample_ids), 2950, dtype=np.int64)
    pred_bulk = runner.predict(rz_bulk_cpm, gids_bulk, materialize_sites=True, batch_size=128)
    E_bulk = pred_bulk["E"][:, perm_422].astype(np.float32)
    Etr_bulk = pred_bulk["P_pathway"][:, perm_422].astype(np.float32)
    Y_bulk = pred_bulk["Y"].astype(np.float32)
    F0_bulk = pred_bulk["F0"].astype(np.float32)
    Dsh_bulk = pred_bulk["D_shared"].astype(np.float32)

    # Extract uncentered kinase mRNA (both fit_z and log2(CPM+1)) on the 422 axis
    mrna_z_422 = np.full((len(sample_ids), 422), np.nan, dtype=np.float32)
    mrna_log2cpm_422 = np.full((len(sample_ids), 422), np.nan, dtype=np.float32)
    for j, vc in enumerate(rna_vocab_cols):
        if vc >= 0:
            mrna_z_422[:, j] = rz_bulk_cpm[:, vc]
            mrna_log2cpm_422[:, j] = xlog_bulk_cpm[:, vc]

    # Also compute uncentered linear/log2(CPM+1) mean scores for Motzer 26-gene Immuno & 26-gene Angio directly from CPM
    vocab_lookup = runner.proj.gene_lookup
    aliases = runner.proj.aliases
    for sig_name, gl in sig_genes.items():
        vcols = [vocab_lookup[aliases.get(g, g)] for g in gl if aliases.get(g, g) in vocab_lookup]
        pt_df[f"cpm_uncentered_{sig_name}"] = np.nanmean(xlog_bulk_cpm[:, vcols], axis=1)

    # 2. Deconvolved malignant & T/NK compartments (strictly linear CPM, uncentered, single-lineage fit_rna anchor)
    deconv_dir = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/intermediates/mechanism_deconv/out"
    comp_results = {}
    for comp_key, fn, gid_val in [
        ("malignant", "javelin_Z_malignant.tsv.gz", 2951),
        ("tnk", "javelin_Z_T-NK.tsv.gz", 2952),
    ]:
        df_c = pd.read_csv(deconv_dir / fn, sep="\t", index_col=0)
        df_c.columns = [str(c).replace("JAVELIN101::", "") for c in df_c.columns]
        df_c = df_c[sample_ids]
        v_lin = df_c.to_numpy(dtype=np.float64).T  # [726, G]
        rz_c, xlog_c, sens_c = map_linear_cpm_to_v2_rz(runner, v_lin, df_c.index.astype(str).tolist(), apply_cpm=True)
        pred_c = runner.predict(rz_c, np.full(len(sample_ids), gid_val, dtype=np.int64), materialize_sites=False, batch_size=256)
        mrna_c = np.full((len(sample_ids), 422), np.nan, dtype=np.float32)
        for j, vc in enumerate(rna_vocab_cols):
            if vc >= 0:
                mrna_c[:, j] = rz_c[:, vc]
        comp_results[comp_key] = {
            "K_direct": pred_c["E"][:, perm_422].astype(np.float32),
            "P_pathway": pred_c["P_pathway"][:, perm_422].astype(np.float32),
            "mrna_z_422": mrna_c,
            "sensors": sens_c,
        }

    out_h5 = OUT_ROOT / "cache/javelin_v2_decoded.h5"
    dt_str = h5py.string_dtype("utf-8")
    with h5py.File(out_h5, "w") as hf:
        hf.attrs["bundle_sha256"] = bundle_sha
        hf.attrs["uncentered"] = True
        hf.attrs["dtype"] = "float32"
        hf.create_dataset("sample_ids", data=sample_ids.astype(object), dtype=dt_str)
        hf.create_dataset("enzyme_names", data=np.asarray(kdir_names, dtype=object), dtype=dt_str)
        hf.create_dataset("hgnc_symbols", data=np.asarray(hgnc_symbols, dtype=object), dtype=dt_str)
        hf.create_dataset("site_keys", data=runner.scored_site_keys.astype(object), dtype=dt_str)
        hf.create_dataset("K_direct", data=E_bulk)
        hf.create_dataset("P_pathway", data=Etr_bulk)
        hf.create_dataset("Y_total", data=Y_bulk)
        hf.create_dataset("F0", data=F0_bulk)
        hf.create_dataset("D_shared", data=Dsh_bulk)
        hf.create_dataset("mrna_z_422", data=mrna_z_422)
        hf.create_dataset("mrna_log2cpm_422", data=mrna_log2cpm_422)
        for ck, cd in comp_results.items():
            grp = hf.create_group(f"compartment_{ck}")
            grp.create_dataset("K_direct", data=cd["K_direct"])
            grp.create_dataset("P_pathway", data=cd["P_pathway"])
            grp.create_dataset("mrna_z_422", data=cd["mrna_z_422"])

    pt_df.to_csv(OUT_ROOT / "cache/javelin_726_clinical_and_signatures.tsv", sep="\t", index=False)

    sensor_report = {
        "bundle_sha256": bundle_sha,
        "elapsed_s": round(time.time() - t0, 2),
        "n_patients": int(len(sample_ids)),
        "arms": pt_df["arm_label"].value_counts().to_dict(),
        "bulk_cpm_vs_raw_tpm_fit_z_r": round(cpm_vs_raw_r, 6),
        "bulk_input_sensors": sens_bulk_cpm,
        "bulk_readout_sensors": {
            "K_direct_mean": round(float(np.mean(E_bulk)), 5),
            "K_direct_std": round(float(np.std(E_bulk)), 5),
            "K_direct_min": round(float(np.min(E_bulk)), 5),
            "K_direct_max": round(float(np.max(E_bulk)), 5),
            "K_direct_nan_rate": float(np.isnan(E_bulk).mean()),
            "Y_total_mean": round(float(np.mean(Y_bulk)), 5),
            "Y_total_std": round(float(np.std(Y_bulk)), 5),
            "Y_total_gt6sd": round(float(np.mean(np.abs(Y_bulk) > 6.0)), 6),
            "Y_total_nan_rate": float(np.isnan(Y_bulk).mean()),
            "F0_mean": round(float(np.mean(F0_bulk)), 5),
            "F0_std": round(float(np.std(F0_bulk)), 5),
        },
        "compartment_malignant_sensors": {
            **comp_results["malignant"]["sensors"],
            "K_direct_mean": round(float(np.mean(comp_results["malignant"]["K_direct"])), 5),
            "K_direct_std": round(float(np.std(comp_results["malignant"]["K_direct"])), 5),
        },
        "compartment_tnk_sensors": {
            **comp_results["tnk"]["sensors"],
            "K_direct_mean": round(float(np.mean(comp_results["tnk"]["K_direct"])), 5),
            "K_direct_std": round(float(np.std(comp_results["tnk"]["K_direct"])), 5),
        },
        "motzer_2020_signatures": {k: len(v) for k, v in sig_genes.items()},
    }
    (OUT_ROOT / "cache/JAVELIN_V2_SENSORS.json").write_text(json.dumps(sensor_report, indent=2) + "\n")
    print(json.dumps(sensor_report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
