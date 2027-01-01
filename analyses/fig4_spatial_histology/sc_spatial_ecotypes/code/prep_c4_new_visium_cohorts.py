#!/usr/bin/env python3
"""Preprocess public 10x Visium solid-tumor slides into quantile-normalized spatial niche pseudobulk shards.

Loads HDF5 feature-barcode matrices and tissue coordinates, filters in-tissue spots, clusters spots
into microenvironmental niches using lineage-marker profiles and mini-batch k-means, and maps summed
expression onto the frozen reference vocabulary. Writes compressed HDF5 shards with SHA-256
provenance for downstream spatial kinase inference.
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

import concurrent.futures as cf
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans

ROOT = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
RAW_GEO = ROOT / "01_data/01_raw/spatial/geo_visium_expansion_20261207"
PAIRED_CRC = ROOT / "01_data/01_raw/atlas/spatial_transcriptomics_reference_atlas/paired_crc"


def _resolve_preprocessing_cache(root: Path, code_root: Path) -> Path:
    cands: List[Path] = []
    for env_k in ("SCP2000_PREPROCESSING_CACHE_JSON", "SCP2000_ASSETS_PATH"):
        v = os.environ.get(env_k, "").strip()
        if v:
            cands.append(Path(v).expanduser().resolve())
    cands.extend([
        root / "frozen_preprocessing_cache.json",
        root / "reference/frozen_preprocessing_cache.json",
        root / "01_data/reference/frozen_preprocessing_cache.json",
        root / "01_data/02_processed/frozen_preprocessing_cache.json",
        root / "weights/scp2000_inference_assets.npz",
    ])
    for env_k in ("SCP2000_INTERMEDIATES_ROOT", "SCP2000_DATA_ROOT"):
        v = os.environ.get(env_k, "").strip()
        if v:
            p = Path(v).expanduser()
            p = p if p.is_absolute() else (root / p)
            cands.extend([
                p / "frozen_preprocessing_cache.json",
                p / "atlas_v1_0/frozen_preprocessing_cache.json",
                p / "reference/frozen_preprocessing_cache.json",
                p / "weights/scp2000_inference_assets.npz",
            ])
    cands.extend([
        code_root / "data/frozen_preprocessing_cache.json",
        code_root / "weights/frozen_preprocessing_cache.json",
        code_root / "weights/scp2000_inference_assets.npz",
    ])
    for c in cands:
        if c.is_file():
            return c
    return root / "reference/frozen_preprocessing_cache.json"


def _load_preprocessing_cache(cache_path: Path) -> Dict[str, Any]:
    if cache_path.suffix.lower() == ".npz":
        with np.load(cache_path, allow_pickle=False) as z:
            aliases = (
                {str(k): str(v) for k, v in zip(z["alias_keys"], z["alias_vals"])}
                if ("alias_keys" in z and "alias_vals" in z)
                else {}
            )
            return {
                "vocab": [str(x) for x in z["vocab"]],
                "aliases": aliases,
                "src_knots": z["src_knots"],
                "dst_knots": z["dst_knots"],
            }
    return json.loads(cache_path.read_text(encoding="utf-8"))


CACHE_JSON = _resolve_preprocessing_cache(ROOT, CODE_ROOT)
OUT_SHARD_DIR = ROOT / "experiments/bulk/fig4_sc_spatial_phospho_ecotypes_20261201/expansion_20261207"
ATLAS_V2_SP = ROOT / "01_data/03_results/atlas_v2/spatial"

LINEAGE_MARKERS = {
    "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "KRT5", "KRT14", "CDH1", "CLDN4", "CLDN7", "MUC1", "SFN"],
    "prolif":     ["MKI67", "TOP2A", "PCNA", "MCM2", "STMN1", "CDK1", "AURKB", "PLK1", "CCNB1", "TYMS"],
    "T_NK":       ["CD3D", "CD3E", "CD3G", "CD2", "CD247", "TRAC", "CD8A", "CD4", "NKG7", "GNLY", "KLRD1", "PRF1"],
    "B_plasma":   ["CD79A", "CD79B", "MS4A1", "CD19", "MZB1", "SDC1", "JCHAIN", "IGKC", "IGHG1"],
    "myeloid":    ["LYZ", "CD68", "CD14", "AIF1", "TYROBP", "FCER1G", "C1QA", "C1QB", "S100A8", "S100A9", "ITGAM"],
    "fibroblast": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "PDGFRA", "PDGFRB", "THY1", "ACTA2", "TAGLN"],
    "endothelial":["PECAM1", "VWF", "CLDN5", "CDH5", "ENG", "KDR", "FLT1", "PLVAP", "ACKR1", "RAMP2"],
}
LINEAGE_NAMES = list(LINEAGE_MARKERS.keys())

SERIES_CANCER = {
    "GSE203612": "pan-cancer solid tumor",
    "GSE343118": "lung adenocarcinoma",
    "GSE308275": "ovarian carcinoma",
    "GSE179572": "colorectal cancer liver metastasis",
    "GSE327312": "high-grade serous ovarian carcinoma",
    "GSE354769": "medulloblastoma",
    "GSE333985": "perineural-invasion solid carcinoma",
    "PAIRED_CRC": "colorectal adenocarcinoma",
}

_G: Dict[str, Any] = {}


def _init_worker() -> None:
    global _G
    c_obj = _load_preprocessing_cache(_resolve_preprocessing_cache(ROOT, CODE_ROOT))
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    _G = {
        "vocab": vocab,
        "lookup": {g: j for j, g in enumerate(vocab)},
        "aliases": c_obj["aliases"],
        "src_knots": np.asarray(c_obj["src_knots"], dtype=np.float64),
        "dst_knots": np.asarray(c_obj["dst_knots"], dtype=np.float64),
    }


def decode_arr(arr: Any) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.kind == "S":
        return np.char.decode(a, "utf-8", errors="replace")
    if a.dtype.kind == "O":
        return np.array([x.decode("utf-8", "replace") if isinstance(x, (bytes, bytearray)) else str(x) for x in a], dtype=str)
    return a.astype(str)


def sanitize_id(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.:-]+", "_", str(s).strip()).strip("_") or "NA"


def sha256_path(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_10x_h5(p: Path) -> Tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Return (csr_spots_x_genes, barcodes, gene_symbols)."""
    with h5py.File(p, "r") as hf:
        if "matrix" in hf:
            mg = hf["matrix"]
            bcs = decode_arr(mg["barcodes"][:])
            fg = mg["features"]
            syms = decode_arr(fg["name"][:]) if "name" in fg else decode_arr(fg["id"][:])
            if "feature_type" in fg:
                ft = decode_arr(fg["feature_type"][:])
            else:
                ft = None
            data = np.asarray(mg["data"][:], dtype=np.float32)
            indices = np.asarray(mg["indices"][:], dtype=np.int32)
            indptr = np.asarray(mg["indptr"][:], dtype=np.int64)
            shape = tuple(int(x) for x in mg["shape"][:])  # (n_genes, n_spots)
            csc = sparse.csc_matrix((data, indices, indptr), shape=shape)
            csr = csc.T.tocsr()  # (n_spots, n_genes)
            if ft is not None:
                gex_m = np.array(["gene" in x.lower() for x in ft], dtype=bool)
                if gex_m.any() and not gex_m.all():
                    csr = csr[:, gex_m]
                    syms = syms[gex_m]
            return csr, bcs, syms
        else:
            # 10x v2 HDF5 format (top-level genome group)
            g0 = hf[list(hf.keys())[0]]
            bcs = decode_arr(g0["barcodes"][:])
            syms = decode_arr(g0["gene_names"][:]) if "gene_names" in g0 else decode_arr(g0["genes"][:])
            data = np.asarray(g0["data"][:], dtype=np.float32)
            indices = np.asarray(g0["indices"][:], dtype=np.int32)
            indptr = np.asarray(g0["indptr"][:], dtype=np.int64)
            shape = tuple(int(x) for x in g0["shape"][:])
            csc = sparse.csc_matrix((data, indices, indptr), shape=shape)
            return csc.T.tocsr(), bcs, syms


def parse_tissue_positions(pos_file: Optional[Path], barcodes: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Return (in_tissue_mask, x_coord, y_coord) aligned to barcodes."""
    n = len(barcodes)
    if pos_file is None or not pos_file.is_file():
        return np.ones(n, dtype=bool), None, None

    raw_bytes = None
    if pos_file.name.endswith(".tar.gz"):
        with tarfile.open(pos_file, "r:gz") as tf:
            cand = [m for m in tf.getmembers() if "tissue_positions" in m.name.lower() and m.isfile()]
            if cand:
                raw_bytes = tf.extractfile(cand[0]).read()
    elif pos_file.name.endswith(".gz"):
        raw_bytes = gzip.decompress(pos_file.read_bytes())
    else:
        raw_bytes = pos_file.read_bytes()

    if not raw_bytes:
        return np.ones(n, dtype=bool), None, None

    txt = raw_bytes.decode("utf-8", errors="ignore")
    first_line = txt.splitlines()[0] if txt else ""
    sep = "," if "," in first_line else "\t"
    has_hdr = "barcode" in first_line.lower() or "in_tissue" in first_line.lower()
    df = pd.read_csv(io.StringIO(txt), sep=sep, header=0 if has_hdr else None)
    if df.shape[1] < 4:
        return np.ones(n, dtype=bool), None, None

    df_bc = df.iloc[:, 0].astype(str).str.strip()
    it_col = pd.to_numeric(df.iloc[:, 1], errors="coerce").fillna(1).to_numpy()
    if df.shape[1] >= 6:
        px = pd.to_numeric(df.iloc[:, 4], errors="coerce").to_numpy(dtype=np.float64)
        py = pd.to_numeric(df.iloc[:, 5], errors="coerce").to_numpy(dtype=np.float64)
    else:
        px = pd.to_numeric(df.iloc[:, 2], errors="coerce").to_numpy(dtype=np.float64)
        py = pd.to_numeric(df.iloc[:, 3], errors="coerce").to_numpy(dtype=np.float64)

    bc_map = {b: i for i, b in enumerate(df_bc)}
    idx = np.array([bc_map.get(b, -1) for b in barcodes], dtype=np.int64)
    if (idx >= 0).mean() < 0.5:
        # Try stripping -1 suffix
        bc_map2 = {b.split("-")[0]: i for i, b in enumerate(df_bc)}
        idx = np.array([bc_map2.get(b.split("-")[0], -1) for b in barcodes], dtype=np.int64)

    if (idx >= 0).mean() < 0.5:
        return np.ones(n, dtype=bool), None, None

    in_t = np.zeros(n, dtype=bool)
    xc = np.zeros(n, dtype=np.float64)
    yc = np.zeros(n, dtype=np.float64)
    hit = idx >= 0
    in_t[hit] = it_col[idx[hit]] > 0
    if not in_t.any():
        in_t[hit] = True
    xc[hit] = np.nan_to_num(px[idx[hit]], nan=0.0)
    yc[hit] = np.nan_to_num(py[idx[hit]], nan=0.0)
    return in_t, xc, yc


def map_sums_to_rna_q(sums: np.ndarray, syms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vocab = _G["vocab"]
    lookup = _G["lookup"]
    aliases = _G["aliases"]
    src_knots = _G["src_knots"]
    dst_knots = _G["dst_knots"]

    gene_cols: Dict[int, List[int]] = {}
    for i, raw_sym in enumerate(syms):
        tok = str(raw_sym).strip()
        if not tok:
            continue
        up = tok.upper()
        canon = aliases.get(up, aliases.get(up.split(".")[0], up))
        j = lookup.get(canon)
        if j is not None:
            gene_cols.setdefault(j, []).append(i)

    tot = np.nansum(np.maximum(sums, 0.0), axis=1)
    keep = np.isfinite(tot) & (tot > 0)
    s_keep = sums[keep]
    t_keep = tot[keep]
    cpm_all = np.maximum(s_keep, 0.0) * (1e6 / t_keep[:, None])
    mapped = np.full((len(s_keep), len(vocab)), np.nan, dtype=np.float64)
    for j, ii in gene_cols.items():
        if len(ii) == 1:
            mapped[:, j] = cpm_all[:, ii[0]]
        else:
            mapped[:, j] = np.nanmedian(cpm_all[:, ii], axis=1)

    ok = np.isfinite(mapped)
    x_log = np.full_like(mapped, np.nan, dtype=np.float32)
    x_log[ok] = np.log2(np.maximum(mapped[ok], 0.0) + 1.0).astype(np.float32)
    rna_q = np.full_like(x_log, np.nan, dtype=np.float32)
    rna_q[ok] = np.interp(x_log[ok], src_knots, dst_knots).astype(np.float32)
    return rna_q, keep


def process_one_slide(item: Tuple[str, str, str, int, Path, Optional[Path]]) -> Optional[Dict[str, Any]]:
    cid, study, cancer, gid, h5_p, pos_p = item
    csr, bcs, syms = load_10x_h5(h5_p)
    in_t, xc, yc = parse_tissue_positions(pos_p, bcs)

    umi = np.asarray(csr.sum(axis=1)).ravel()
    ngenes = np.diff(csr.indptr)
    valid = in_t & (umi >= 250) & (ngenes >= 100)
    if valid.sum() < 40:
        valid = in_t & (umi >= 50)
    if valid.sum() < 20:
        valid = umi > 0
    if valid.sum() < 10:
        return None

    v_idx = np.flatnonzero(valid)
    sub_csr = csr[v_idx]
    tot_c = umi[v_idx]
    scale = (1e4 / np.maximum(tot_c, 1.0)).astype(np.float32)

    # Lineage / microenvironment dominant program + spatial tile -> clean multicellular spatial niches (>=20 spots)
    aliases = _G["aliases"]
    sym_to_cols: Dict[str, List[int]] = {}
    for j, s in enumerate(syms):
        su = str(s).strip().upper()
        ca = aliases.get(su, aliases.get(su.split(".")[0], su))
        sym_to_cols.setdefault(ca, []).append(j)

    scores = np.zeros((len(v_idx), len(LINEAGE_NAMES)), dtype=np.float32)
    for li, lin in enumerate(LINEAGE_NAMES):
        cols = sorted({j for g in LINEAGE_MARKERS[lin] for j in sym_to_cols.get(g, [])})
        if cols:
            lcp = np.log1p(sub_csr[:, cols].toarray().astype(np.float32) * scale[:, None]).mean(axis=1)
            sd = float(lcp.std())
            scores[:, li] = (lcp - float(lcp.mean())) / sd if sd > 1e-6 else lcp
    dom_lin = np.array([LINEAGE_NAMES[i] for i in scores.argmax(axis=1)], dtype=str)

    if xc is not None and yc is not None and np.std(xc[v_idx]) > 0 and np.std(yc[v_idx]) > 0:
        qx = pd.qcut(xc[v_idx], q=3, labels=False, duplicates="drop")
        qy = pd.qcut(yc[v_idx], q=3, labels=False, duplicates="drop")
        keys = np.array([f"reg_{int(qx[i])}_{int(qy[i])}__{dom_lin[i]}" for i in range(len(v_idx))], dtype=str)
    else:
        # Spatial coordinates absent (e.g. paired_crc filtered_feature_bc_matrix): cluster normalized lineage+top genes
        n_k = min(12, max(4, len(v_idx) // 150))
        km = MiniBatchKMeans(n_clusters=n_k, random_state=42, batch_size=512, n_init=5).fit_predict(scores)
        keys = np.array([f"niche_{int(km[i])}__{dom_lin[i]}" for i in range(len(v_idx))], dtype=str)

    uniq_k, inv, cnts = np.unique(keys, return_inverse=True, return_counts=True)
    keep_g = np.flatnonzero(cnts >= 20)
    if len(keep_g) < 3:
        # Fall back to dominant lineage niches (>=15 spots)
        uniq_k, inv, cnts = np.unique(dom_lin, return_inverse=True, return_counts=True)
        keep_g = np.flatnonzero(cnts >= (15 if (cnts >= 15).sum() >= 2 else 1))

    sums = np.vstack([np.asarray(sub_csr[inv == g_i].sum(axis=0)).ravel() for g_i in keep_g])
    kept_names = [f"{cid}__{uniq_k[g_i]}" for g_i in keep_g]
    rna_q, ok_rows = map_sums_to_rna_q(sums, syms)
    if not ok_rows.any():
        return None

    sids_final = np.array([kept_names[i] for i, ok in enumerate(ok_rows) if ok], dtype=str)
    # Write spot_to_state_index.parquet
    remap = np.full(len(uniq_k), -1, dtype=np.int32)
    pos_ok = 0
    for loc_i, g_old in enumerate(keep_g.tolist()):
        if ok_rows[loc_i]:
            remap[g_old] = pos_ok
            pos_ok += 1
    st_num = remap[inv]
    ok_sp = st_num >= 0
    out_sp_dir = ATLAS_V2_SP / cid
    out_sp_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "barcode": bcs[v_idx[ok_sp]],
        "sample_id": pd.Categorical([cid] * int(ok_sp.sum())),
        "state_id": pd.Categorical([str(sids_final[g_i]) for g_i in st_num[ok_sp]]),
        "state_index": st_num[ok_sp].astype(np.int32),
    }).to_parquet(out_sp_dir / "spot_to_state_index.parquet", index=False, compression="zstd")

    return {
        "cohort_id": cid,
        "modality": "spatial",
        "species": "human",
        "study": study,
        "cancer_or_tissue": cancer,
        "sample_ids": sids_final,
        "gids": np.full(len(sids_final), gid, dtype=np.int64),
        "rna_q": rna_q.astype(np.float32),
        "is_direct_z": False,
        "present_vocab_mask": np.isfinite(rna_q).any(axis=0),
        "n_input_genes_raw": int(len(syms)),
        "n_valid_spots": int(len(v_idx)),
        "raw_input_nan_fraction": 0.0,
        "input_path": str(h5_p),
        "input_sha256": sha256_path(h5_p),
    }


def main():
    import sys
    sys.path.insert(0, str((Path(__file__).resolve().parents[4] / "analyses/_shared")))
    from prepare_wave1_shards import write_shard_h5

    t0 = time.time()
    OUT_SHARD_DIR.mkdir(parents=True, exist_ok=True)

    slides: List[Tuple[str, str, str, int, Path, Optional[Path]]] = []
    gid_next = 5500

    for gse_dir in sorted(RAW_GEO.iterdir()):
        if not gse_dir.is_dir():
            continue
        gse = gse_dir.name
        cancer = SERIES_CANCER.get(gse, "solid tumor")
        h5_files = sorted(gse_dir.glob("*.h5"))
        other_files = [f for f in gse_dir.iterdir() if not f.name.endswith(".h5")]
        for h5_p in h5_files:
            # Match companion position/spatial file by GSM or sample prefix
            toks = h5_p.name.replace("_filtered_feature_bc_matrix.h5", "").replace(".h5", "")
            gsm = h5_p.name.split("_")[0]
            cands = [f for f in other_files if (gsm.startswith("GSM") and f.name.startswith(gsm + "_")) or f.name.startswith(toks[:18])]
            pos_p = cands[0] if cands else None
            short_tag = sanitize_id(toks)[:36]
            cid = f"GEO.{gse}.{short_tag}"
            # Refine cancer type for pan-cancer GSE203612
            c_type = cancer
            if gse == "GSE203612":
                tu = toks.upper()
                if "BRCA" in tu: c_type = "breast carcinoma"
                elif "GIST" in tu: c_type = "gastrointestinal stromal tumor"
                elif "LIHC" in tu: c_type = "hepatocellular carcinoma"
                elif "OVCA" in tu: c_type = "ovarian carcinoma"
                elif "PDAC" in tu: c_type = "pancreatic ductal adenocarcinoma"
                elif "UCEC" in tu: c_type = "endometrial carcinoma"
                elif "PDX" in tu: c_type = "patient-derived tumor xenograft"
            slides.append((cid, f"GEO::{gse}", c_type, gid_next, h5_p, pos_p))
            gid_next += 1

    # Add the 3 local Visium CRC slides in paired_crc (10k/5.6k/6.5k spots)
    for h5_p in sorted(PAIRED_CRC.glob("*BC*_count_filtered_feature_bc_matrix.h5")):
        gsm = h5_p.name.split("_")[0]
        tag = sanitize_id(h5_p.name.replace("_count_filtered_feature_bc_matrix.h5", ""))
        cid = f"GEO.PairedCRC.{tag}"
        slides.append((cid, "GEO::Paired_CRC_Visium", "colorectal adenocarcinoma", gid_next, h5_p, None))
        gid_next += 1

    print(f"Discovered {len(slides)} new Visium slide cohorts to preprocess...", flush=True)
    items = []
    with cf.ProcessPoolExecutor(max_workers=12, initializer=_init_worker) as ex:
        for res in ex.map(process_one_slide, slides):
            if res is not None and int(res["present_vocab_mask"].sum()) >= 5000:
                items.append(res)

    items.sort(key=lambda x: x["cohort_id"])
    tot_niches = sum(len(x["sample_ids"]) for x in items)
    tot_spots = sum(x["n_valid_spots"] for x in items)
    print(f"Prepared {len(items)} QC-passing new spatial cohorts: {tot_niches} niches from {tot_spots:,} in-tissue spots ({time.time()-t0:.1f}s)", flush=True)

    shard_h5 = OUT_SHARD_DIR / "c4_spatial_expansion_shard_01.h5"
    write_shard_h5(shard_h5, items)
    man_rows = [{
        "cohort_id": it["cohort_id"],
        "study": it["study"],
        "cancer_or_tissue": it["cancer_or_tissue"],
        "assigned_gid": int(it["gids"][0]),
        "n_niches": len(it["sample_ids"]),
        "n_valid_spots": it["n_valid_spots"],
        "n_present_vocab_genes": int(it["present_vocab_mask"].sum()),
        "input_path": it["input_path"],
        "input_sha256": it["input_sha256"],
    } for it in items]
    pd.DataFrame(man_rows).to_csv(OUT_SHARD_DIR / "NEW_SPATIAL_COHORTS_MANIFEST.tsv", sep="\t", index=False)
    print(f"Wrote {shard_h5} ({shard_h5.stat().st_size/1e6:.1f} MB) and NEW_SPATIAL_COHORTS_MANIFEST.tsv", flush=True)


if __name__ == "__main__":
    main()
