#!/usr/bin/env python3
"""Preprocesses bulk human, murine cross-species, and single-cell reference transcriptomics cohorts into standardized quantile-aligned input shards while converting spatial GeoMx Excel matrices to tab-separated format. It streams large tables to bound memory, preserves missing values as NaN rather than zero, and records gene coverage and file checksums for reproducible downstream inference."""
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

import concurrent.futures as cf
import hashlib
import json
import os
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
import openpyxl
import pandas as pd
from scipy import stats

ROOT = _scp2000_raw_cohorts_root()
MAN_TSV = ROOT / "01_data/03_results/atlas_v2/manifests/ATLAS_V2_COHORT_MANIFEST.tsv"
CACHE_JSON = (Path(os.environ.get("SCP2000_RAW_COHORTS_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT")) / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/frozen_preprocessing_cache.json")
COORD_NPZ = _scp2000_interm_path(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/RNA_COORDINATES.npz")
MGI_HOM = ROOT / "01_data/01_raw/atlas/reference_genomes/mgi_homology_20261122/HOM_MouseHumanSequence.rpt"
BRCA30_SLIDE_MAN = ROOT / "01_data/01_raw/tcga_brca_diagnostic_slides_20261128/MANIFEST.tsv"
BRCA30_DIR = ROOT / "01_data/01_raw/tcga_brca_star_counts_20261128"
SC_SNAP_DIR = ROOT / "experiments/sc_reference_state_library_20261119/snapshot_v0.5"

SHARD_DIR = ROOT / "experiments/atlas/atlas_v2_input_shards_20261128"
XLSX_TSV_DIR = ROOT / "01_data/03_results/atlas_v2/spatial/_xlsx_converted_tsv"

_G: Dict[str, Any] = {}


def _init_worker() -> None:
    global _G
    c_obj = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    aliases = c_obj["aliases"]
    src_knots = np.asarray(c_obj["src_knots"], dtype=np.float64)
    dst_knots = np.asarray(c_obj["dst_knots"], dtype=np.float64)
    coord = dict(np.load(COORD_NPZ, allow_pickle=False))
    c_mean = coord["mean"].astype(np.float64)
    c_scale = np.maximum(coord["scale"].astype(np.float64), 1e-5)

    hom = pd.read_csv(MGI_HOM, sep="\t", dtype=str)
    m2h: Dict[str, str] = {}
    for _, g in hom.groupby("DB Class Key"):
        mo = g[g["NCBI Taxon ID"] == "10090"]
        hu = g[g["NCBI Taxon ID"] == "9606"]
        if len(mo) == 1 and len(hu) == 1:
            m2h[str(mo.Symbol.iloc[0]).strip()] = str(hu.Symbol.iloc[0]).strip().upper()
            m2h[str(mo.Symbol.iloc[0]).strip().upper()] = str(hu.Symbol.iloc[0]).strip().upper()

    _G = {
        "vocab": vocab,
        "lookup": {g: j for j, g in enumerate(vocab)},
        "aliases": aliases,
        "src_knots": src_knots,
        "dst_knots": dst_knots,
        "c_mean": c_mean,
        "c_scale": c_scale,
        "m2h": m2h,
    }


def sha256_path(p: Path) -> str:
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def dedup_ids(raw_ids: List[str]) -> np.ndarray:
    seen: Dict[str, int] = {}
    out: List[str] = []
    for s in raw_ids:
        c = seen.get(s, 0)
        seen[s] = c + 1
        out.append(s if c == 0 else f"{s}__dup{c}")
    return np.asarray(out, dtype=str)


def process_human_bulk_tsv(row_d: Dict[str, Any]) -> Dict[str, Any]:
    p = Path(row_d["input_path"])
    vocab = _G["vocab"]
    lookup = _G["lookup"]
    aliases = _G["aliases"]
    src_knots = _G["src_knots"]
    dst_knots = _G["dst_knots"]

    # Read header + gene columns first (low RAM even on 10,000-sample tables)
    hdr_df = pd.read_csv(p, sep="\t", nrows=0)
    cols = list(hdr_df.columns)
    if len(cols) >= 3 and cols[1].lower() in ("gene_symbol", "symbol", "hgnc_symbol"):
        sym_col_idx = 1
        sample_cols = cols[2:]
    elif cols[0].lower() in ("gene_symbol", "symbol", "gene", "gene_id"):
        sym_col_idx = 0
        sample_cols = cols[1:]
    else:
        sym_col_idx = 1
        sample_cols = cols[2:]

    sym_ser = pd.read_csv(p, sep="\t", usecols=[sym_col_idx], dtype=str).iloc[:, 0].fillna("")
    symbols = sym_ser.astype(str).to_numpy()
    n_input_genes = len(symbols)
    sample_ids = dedup_ids([str(x) for x in sample_cols])
    n_samples = len(sample_ids)

    gene_cols: Dict[int, List[int]] = {}
    for i, sym in enumerate(symbols):
        s_up = sym.strip().upper()
        canon = aliases.get(s_up, aliases.get(s_up.split(".")[0], s_up))
        j = lookup.get(canon)
        if j is not None:
            gene_cols.setdefault(j, []).append(i)

    rna_q = np.full((n_samples, len(vocab)), np.nan, dtype=np.float32)
    raw_nan_entries = 0
    raw_tot_entries = 0

    col_step = 512
    for c0 in range(0, n_samples, col_step):
        c1 = min(n_samples, c0 + col_step)
        use_c = sample_cols[c0:c1]
        sub_df = pd.read_csv(p, sep="\t", usecols=use_c, low_memory=False)
        blk = sub_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).T  # [B, G]
        raw_nan_entries += int(np.isnan(blk).sum())
        raw_tot_entries += int(blk.size)

        mapped = np.full((c1 - c0, len(vocab)), np.nan, dtype=np.float64)
        for j, ii in gene_cols.items():
            if len(ii) == 1:
                mapped[:, j] = blk[:, ii[0]]
            else:
                with np.errstate(all="ignore"):
                    mapped[:, j] = np.nanmedian(blk[:, ii], axis=1)

        ok = np.isfinite(mapped)
        x_log = np.full_like(mapped, np.nan, dtype=np.float32)
        x_log[ok] = np.log2(np.maximum(mapped[ok], 0.0) + 1.0).astype(np.float32)
        q_blk = np.full_like(x_log, np.nan, dtype=np.float32)
        q_blk[ok] = np.interp(x_log[ok], src_knots, dst_knots).astype(np.float32)
        rna_q[c0:c1] = q_blk

    present_mask = np.isfinite(rna_q).any(axis=0)
    gid = int(row_d["assigned_gid"])
    return {
        "cohort_id": row_d["cohort_id"],
        "modality": "bulk",
        "species": "human",
        "sample_ids": sample_ids,
        "gids": np.full(n_samples, gid, dtype=np.int64),
        "rna_q": rna_q,
        "is_direct_z": False,
        "present_vocab_mask": present_mask,
        "n_input_genes_raw": int(n_input_genes),
        "raw_input_nan_fraction": round(float(raw_nan_entries) / max(raw_tot_entries, 1), 6),
        "input_path": str(p),
        "input_sha256": sha256_path(p),
    }


def process_brca30(row_d: Dict[str, Any]) -> Dict[str, Any]:
    vocab = _G["vocab"]
    lookup = _G["lookup"]
    aliases = _G["aliases"]
    src_knots = _G["src_knots"]
    dst_knots = _G["dst_knots"]

    sl_man = pd.read_csv(BRCA30_SLIDE_MAN, sep="\t")
    star_rows = sl_man[sl_man["kind"] == "star_counts"].sort_values("case").reset_index(drop=True)
    assert len(star_rows) == 30

    sample_ids_l: List[str] = []
    tpm_cols: List[np.ndarray] = []
    symbols: np.ndarray | None = None
    h_comb = hashlib.sha256()

    for r in star_rows.itertuples(index=False):
        fp = BRCA30_DIR / str(r.file_name)
        h_comb.update(sha256_path(fp).encode("utf-8"))
        df = pd.read_csv(fp, sep="\t", comment="#")
        df = df[~df["gene_id"].astype(str).str.startswith("N_")].reset_index(drop=True)
        if symbols is None:
            symbols = df["gene_name"].fillna("").astype(str).to_numpy()
        tpm_cols.append(pd.to_numeric(df["tpm_unstranded"], errors="coerce").to_numpy(dtype=np.float64))
        sample_ids_l.append(str(r.case))

    assert symbols is not None
    blk = np.vstack(tpm_cols)  # [30, G]
    gene_cols: Dict[int, List[int]] = {}
    for i, sym in enumerate(symbols):
        s_up = sym.strip().upper()
        canon = aliases.get(s_up, s_up)
        j = lookup.get(canon)
        if j is not None:
            gene_cols.setdefault(j, []).append(i)

    mapped = np.full((30, len(vocab)), np.nan, dtype=np.float64)
    for j, ii in gene_cols.items():
        if len(ii) == 1:
            mapped[:, j] = blk[:, ii[0]]
        else:
            with np.errstate(all="ignore"):
                mapped[:, j] = np.nanmedian(blk[:, ii], axis=1)

    ok = np.isfinite(mapped)
    x_log = np.full_like(mapped, np.nan, dtype=np.float32)
    x_log[ok] = np.log2(np.maximum(mapped[ok], 0.0) + 1.0).astype(np.float32)
    rna_q = np.full_like(x_log, np.nan, dtype=np.float32)
    rna_q[ok] = np.interp(x_log[ok], src_knots, dst_knots).astype(np.float32)

    return {
        "cohort_id": "TCGA-BRCA_HE_paired_STAR_30",
        "modality": "bulk",
        "species": "human",
        "sample_ids": dedup_ids(sample_ids_l),
        "gids": np.full(30, 2942, dtype=np.int64),
        "rna_q": rna_q,
        "is_direct_z": False,
        "present_vocab_mask": np.isfinite(rna_q).any(axis=0),
        "n_input_genes_raw": int(len(symbols)),
        "raw_input_nan_fraction": round(float(np.isnan(blk).mean()), 6),
        "input_path": str(BRCA30_DIR),
        "input_sha256": h_comb.hexdigest(),
    }


def process_mouse_cohort(row_d: Dict[str, Any]) -> Dict[str, Any]:
    p = Path(row_d["input_path"])
    vocab = _G["vocab"]
    lookup = _G["lookup"]
    aliases = _G["aliases"]
    c_mean = _G["c_mean"]
    m2h = _G["m2h"]

    df = pd.read_csv(p, sep="\t", low_memory=False)
    sym = df["gene_symbol"].fillna("").astype(str).to_numpy()
    sids = dedup_ids([str(c) for c in df.columns[1:]])
    X = df.drop(columns="gene_symbol").apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)  # [G, N]
    raw_nan_frac = round(float(np.isnan(X).mean()), 6)

    if row_d["cohort_id"] == "ANCHOR.Insulin.Liver":
        # Perseus export stored 0.0 FPKM reads as NaN (0 exact zeros); restore 0.0 on measured mouse rows while keeping unmapped human genes NaN
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    unit_note = str(row_d.get("notes", ""))
    if ("unit=counts" in unit_note) or ("unit=fpkm" in unit_note):
        col_sums = np.maximum(np.nansum(np.maximum(X, 0.0), axis=0, keepdims=True), 1.0)
        X = np.where(np.isfinite(X), np.maximum(X, 0.0) / col_sums * 1e6, np.nan)
    L = np.where(np.isfinite(X), np.log2(np.maximum(X, 0.0) + 1.0), np.nan).T  # [N, G]

    grp: Dict[int, List[int]] = {}
    for i, s in enumerate(sym):
        hu = m2h.get(s.strip(), m2h.get(s.strip().upper(), ""))
        if hu:
            canon = aliases.get(hu, hu)
            j = lookup.get(canon)
            if j is not None:
                grp.setdefault(j, []).append(i)

    n_samp = len(sids)
    H = np.full((n_samp, len(vocab)), np.nan, dtype=np.float64)
    for j, ii in grp.items():
        if len(ii) == 1:
            H[:, j] = L[:, ii[0]]
        else:
            with np.errstate(all="ignore"):
                H[:, j] = np.nanmedian(L[:, ii], axis=1)

    rna_q = np.full((n_samp, len(vocab)), np.nan, dtype=np.float32)
    for k in range(n_samp):
        ok = np.isfinite(H[k])
        if int(ok.sum()) < 50:
            continue
        ref = np.sort(c_mean[ok])
        rk = stats.rankdata(H[k, ok]) - 1.0
        rna_q[k, ok] = np.interp(rk, np.arange(int(ok.sum()), dtype=np.float64), ref).astype(np.float32)

    gid = int(row_d["assigned_gid"])
    return {
        "cohort_id": row_d["cohort_id"],
        "modality": "mouse",
        "species": "mouse",
        "sample_ids": sids,
        "gids": np.full(n_samp, gid, dtype=np.int64),
        "rna_q": rna_q,
        "is_direct_z": False,
        "present_vocab_mask": np.isfinite(rna_q).any(axis=0),
        "n_input_genes_raw": int(len(sym)),
        "raw_input_nan_fraction": raw_nan_frac,
        "input_path": str(p),
        "input_sha256": sha256_path(p),
    }


def process_sc_state_library(row_d: Dict[str, Any]) -> Dict[str, Any]:
    vocab = _G["vocab"]
    lookup = _G["lookup"]
    aliases = _G["aliases"]
    src_knots = _G["src_knots"]
    dst_knots = _G["dst_knots"]

    df = pd.read_csv(SC_SNAP_DIR / "STATE_LIBRARY.tsv", sep="\t", low_memory=False)
    genes = pd.read_csv(SC_SNAP_DIR / "genes.tsv", sep="\t")["gene_symbol"].astype(str).to_numpy()
    X_cpm = np.load(SC_SNAP_DIR / "expr_means_cpm.npy", mmap_mode="r")
    n_rows = len(df)

    ds_names = df["dataset_key"].astype(str).tolist()
    uniq_ds = sorted(set(ds_names))
    ds_to_gid = {d: 4500 + i for i, d in enumerate(uniq_ds)}
    gids = np.array([ds_to_gid[d] for d in ds_names], dtype=np.int64)
    sids = dedup_ids(df["state_id"].astype(str).tolist())

    gene_cols: Dict[int, List[int]] = {}
    for i, sym in enumerate(genes):
        s_up = sym.strip().upper()
        canon = aliases.get(s_up, s_up)
        j = lookup.get(canon)
        if j is not None:
            gene_cols.setdefault(j, []).append(i)

    rna_q = np.full((n_rows, len(vocab)), np.nan, dtype=np.float32)
    raw_nan = 0
    raw_tot = 0
    for r0 in range(0, n_rows, 1024):
        r1 = min(n_rows, r0 + 1024)
        blk = np.asarray(X_cpm[r0:r1], dtype=np.float64)
        raw_nan += int(np.isnan(blk).sum())
        raw_tot += int(blk.size)
        mapped = np.full((r1 - r0, len(vocab)), np.nan, dtype=np.float64)
        for j, ii in gene_cols.items():
            if len(ii) == 1:
                mapped[:, j] = blk[:, ii[0]]
            else:
                with np.errstate(all="ignore"):
                    mapped[:, j] = np.nanmean(blk[:, ii], axis=1)
        ok = np.isfinite(mapped)
        x_log = np.full_like(mapped, np.nan, dtype=np.float32)
        x_log[ok] = np.log2(np.maximum(mapped[ok], 0.0) + 1.0).astype(np.float32)
        q_blk = np.full_like(x_log, np.nan, dtype=np.float32)
        q_blk[ok] = np.interp(x_log[ok], src_knots, dst_knots).astype(np.float32)
        rna_q[r0:r1] = q_blk

    return {
        "cohort_id": "SC_REFERENCE_STATE_LIBRARY_14936",
        "modality": "single_cell",
        "species": "human",
        "sample_ids": sids,
        "gids": gids,
        "rna_q": rna_q,
        "is_direct_z": False,
        "present_vocab_mask": np.isfinite(rna_q).any(axis=0),
        "n_input_genes_raw": int(len(genes)),
        "raw_input_nan_fraction": round(float(raw_nan) / max(raw_tot, 1), 6),
        "input_path": str(SC_SNAP_DIR / "expr_means_cpm.npy"),
        "input_sha256": sha256_path(SC_SNAP_DIR / "expr_means_cpm.npy"),
    }


def _worker_task(row_d: Dict[str, Any]) -> Dict[str, Any]:
    cid = row_d["cohort_id"]
    if cid == "TCGA-BRCA_HE_paired_STAR_30":
        return process_brca30(row_d)
    if cid == "SC_REFERENCE_STATE_LIBRARY_14936":
        return process_sc_state_library(row_d)
    if row_d["modality"] == "mouse":
        return process_mouse_cohort(row_d)
    return process_human_bulk_tsv(row_d)


def convert_4_geomx_xlsx_to_tsv() -> List[Dict[str, Any]]:
    """Pre-convert the 4 Spatial GeoMx .xlsx files (`TargetCountMatrix`) to .tsv on the server."""
    XLSX_TSV_DIR.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(MAN_TSV, sep="\t")
    xlsx_rows = man[(man["modality"] == "spatial") & (man["needs_xlsx_to_tsv"] == True)]
    converted = []
    for r in xlsx_rows.itertuples(index=False):
        xp = Path(str(r.input_path))
        if not xp.suffix.lower().endswith(".xlsx"):
            # Locate the .xlsx file in parent dir
            cands = sorted(xp.parent.glob("*.xlsx"))
            assert cands, f"No xlsx found near {xp}"
            xp = cands[0]
        out_tsv = XLSX_TSV_DIR / f"{r.cohort_id}__{xp.stem}.tsv"
        if not out_tsv.is_file():
            wb = openpyxl.load_workbook(xp, read_only=True, data_only=True)
            ws = wb["TargetCountMatrix"] if "TargetCountMatrix" in wb.sheetnames else wb[wb.sheetnames[0]]
            ws.reset_dimensions()
            with out_tsv.open("w", encoding="utf-8") as fh:
                it = ws.iter_rows(values_only=True)
                hdr = [str(x).strip() for x in next(it) if x is not None]
                n_cols = len(hdr)
                fh.write("\t".join(hdr) + "\n")
                for row_vals in it:
                    if not row_vals or row_vals[0] is None:
                        continue
                    cells = ["" if (k >= len(row_vals) or row_vals[k] is None) else str(row_vals[k]).strip() for k in range(n_cols)]
                    fh.write("\t".join(cells) + "\n")
            wb.close()
        converted.append({"cohort_id": r.cohort_id, "xlsx_path": str(xp), "tsv_path": str(out_tsv), "bytes": out_tsv.stat().st_size})
        print(f"[XLSX->TSV] {r.cohort_id}: {xp.name} -> {out_tsv.name} ({out_tsv.stat().st_size/1e6:.2f} MB)", flush=True)
    return converted


def write_shard_h5(shard_path: Path, items: List[Dict[str, Any]]) -> None:
    tmp_p = shard_path.with_suffix(".h5.tmp")
    dt_str = h5py.string_dtype("utf-8")
    with h5py.File(tmp_p, "w") as hf:
        order = [it["cohort_id"] for it in items]
        hf.create_dataset("cohort_order", data=np.asarray(order, dtype=object), dtype=dt_str)
        grp_root = hf.create_group("cohorts")
        for idx, it in enumerate(items):
            g = grp_root.create_group(f"c_{idx:04d}")
            g.attrs["cohort_id"] = it["cohort_id"]
            g.attrs["modality"] = it["modality"]
            g.attrs["species"] = it["species"]
            g.attrs["is_direct_z"] = bool(it["is_direct_z"])
            g.attrs["n_input_genes_raw"] = int(it["n_input_genes_raw"])
            g.attrs["raw_input_nan_fraction"] = float(it["raw_input_nan_fraction"])
            g.attrs["input_path"] = it["input_path"]
            g.attrs["input_sha256"] = it["input_sha256"]
            rq = it["rna_q"]
            cs = (min(128, max(1, len(rq))), min(4096, rq.shape[1]))
            g.create_dataset("rna_q", data=rq, dtype=np.float32, chunks=cs, compression="gzip", compression_opts=1)
            g.create_dataset("sample_ids", data=it["sample_ids"].astype(object), dtype=dt_str)
            g.create_dataset("gids", data=it["gids"], dtype=np.int64)
            g.create_dataset("present_vocab_mask", data=it["present_vocab_mask"], dtype=bool)
    os.replace(tmp_p, shard_path)


def main() -> None:
    t0 = time.time()
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    conv_xlsx = convert_4_geomx_xlsx_to_tsv()

    man = pd.read_csv(MAN_TSV, sep="\t")
    w1 = man[
        ((man["modality"].isin(["bulk", "mouse"])) & (man["status"] == "decode"))
        | (man["cohort_id"] == "SC_REFERENCE_STATE_LIBRARY_14936")
    ].copy()
    print(f"[Wave1] Preparing {len(w1)} cohorts ({int(w1['n_decode_units_est'].sum())} total rows) across 8 balanced shards...", flush=True)

    # Assign greedy balanced 8 shards by estimated row count
    bins: List[List[Dict[str, Any]]] = [[] for _ in range(8)]
    bin_loads = [0] * 8
    for r in w1.sort_values("n_decode_units_est", ascending=False).to_dict("records"):
        bi = int(np.argmin(bin_loads))
        bins[bi].append(r)
        bin_loads[bi] += int(r["n_decode_units_est"]) + 20

    shard_meta = []
    with cf.ProcessPoolExecutor(max_workers=16, initializer=_init_worker) as ex:
        for bi in range(8):
            shard_p = SHARD_DIR / f"wave1_shard_{bi+1:02d}.h5"
            if shard_p.is_file():
                print(f"[Wave1] Shard {bi+1:02d} already exists ({shard_p.stat().st_size/1e6:.1f} MB)", flush=True)
                shard_meta.append({"shard": f"wave1_shard_{bi+1:02d}", "path": str(shard_p), "n_cohorts": len(bins[bi]), "est_rows": bin_loads[bi]})
                continue
            ts = time.time()
            items = list(ex.map(_worker_task, bins[bi], chunksize=4))
            write_shard_h5(shard_p, items)
            tot_r = sum(len(x["sample_ids"]) for x in items)
            sz_mb = shard_p.stat().st_size / 1e6
            print(f"[Wave1] Built shard {bi+1:02d}/08: cohorts={len(items)}, rows={tot_r}, size={sz_mb:.1f} MB in {time.time()-ts:.1f}s", flush=True)
            shard_meta.append({"shard": f"wave1_shard_{bi+1:02d}", "path": str(shard_p), "n_cohorts": len(items), "rows": tot_r, "size_mb": round(sz_mb, 2)})

    (SHARD_DIR / "wave1_shards_manifest.json").write_text(
        json.dumps({"elapsed_s": round(time.time() - t0, 1), "xlsx_converted": conv_xlsx, "shards": shard_meta}, indent=2, ensure_ascii=False) + "\n"
    )
    print(f"[Wave1] ALL 8 SHARDS READY in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
