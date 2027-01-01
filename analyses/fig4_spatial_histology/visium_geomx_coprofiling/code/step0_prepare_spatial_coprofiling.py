#!/usr/bin/env python3
"""Prepare standardized uncentered RNA inputs alongside paired spatial antibody measurements for
two 10x Visium CytAssist human tumor slides and two GeoMx RNA-protein/phospho co-profiling
cohorts. Strictly separates transcriptome features from antibody readouts prior to normalization
and quantile mapping so that measured protein and phosphorylation signals never leak into
downstream model inference.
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

from collections import defaultdict
import gzip
import hashlib
import json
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
from typing import Any, Dict, List, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import sparse, spatial

ROOT = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
EXP_DIR = ROOT / "experiments/bulk/spatial_phospho_and_endothelial_deconv_20261130"
CACHE_DIR = EXP_DIR / "cache"
PROC_SPATIAL = ROOT / "01_data/02_processed/spatial"


def _preprocessing_cache_candidates(root: Path, code_root: Path) -> List[Path]:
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
    return cands


CACHE_JSON_CANDIDATES = _preprocessing_cache_candidates(ROOT, CODE_ROOT)
COORD_NPZ = _scp2000_interm_path(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/RNA_COORDINATES.npz")


def sha256_path(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class UncenteredRNAAdapter:
    """Exact uncentered RNA -> CPM -> log2(CPM+1) -> FIT quantile -> fit_z mapper matching V2Runner & Atlas v2."""

    def __init__(self) -> None:
        cands = _preprocessing_cache_candidates(ROOT, CODE_ROOT)
        c_path = next((p for p in cands if p.is_file()), None)
        if c_path is None:
            raise FileNotFoundError(
                "Missing frozen_preprocessing_cache.json (or scp2000_inference_assets.npz); searched: "
                + ", ".join(str(p) for p in cands[:6])
            )
        if c_path.suffix.lower() == ".npz":
            with np.load(c_path, allow_pickle=False) as z:
                c_obj = {
                    "vocab": [str(x) for x in z["vocab"]],
                    "aliases": (
                        {str(k): str(v) for k, v in zip(z["alias_keys"], z["alias_vals"])}
                        if ("alias_keys" in z and "alias_vals" in z)
                        else {}
                    ),
                    "src_knots": z["src_knots"],
                    "dst_knots": z["dst_knots"],
                }
        else:
            c_obj = json.loads(c_path.read_text(encoding="utf-8"))
        self.vocab = np.asarray(c_obj["vocab"], dtype=str)
        self.lookup = {str(g).strip().upper(): j for j, g in enumerate(self.vocab)}
        self.aliases: Dict[str, str] = {str(k).upper(): str(v).upper() for k, v in c_obj["aliases"].items()}
        self.src_knots = np.asarray(c_obj["src_knots"], dtype=np.float64)
        self.dst_knots = np.asarray(c_obj["dst_knots"], dtype=np.float64)

        coord = dict(np.load(COORD_NPZ, allow_pickle=False))
        self.c_mean = coord["mean"].astype(np.float32)
        self.c_scale = np.maximum(coord["scale"].astype(np.float32), 1e-5)

    def linear_to_cpm_rna_q_and_z(
        self,
        linear_samples_x_genes: np.ndarray,
        gene_names: Sequence[str],
        dup_agg: str = "sum",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        v = np.maximum(np.asarray(linear_samples_x_genes, dtype=np.float64), 0.0)
        raw_sums = np.nansum(v, axis=1, keepdims=True)
        cpm = (v / np.maximum(raw_sums, 1.0) * 1e6).astype(np.float32)

        gcols: Dict[int, List[int]] = defaultdict(list)
        for i, sym in enumerate(gene_names):
            su = str(sym).strip().upper()
            if not su or su == "NAN":
                continue
            cn = self.aliases.get(su, self.aliases.get(su.split(".")[0], su))
            if cn in self.lookup:
                gcols[self.lookup[cn]].append(i)

        mapped = np.full((len(v), len(self.vocab)), np.nan, dtype=np.float32)
        for j, ii in gcols.items():
            if len(ii) == 1:
                mapped[:, j] = cpm[:, ii[0]]
            elif dup_agg == "sum":
                mapped[:, j] = np.nansum(cpm[:, ii], axis=1)
            else:
                mapped[:, j] = np.nanmedian(cpm[:, ii], axis=1)

        present_mask = np.isfinite(mapped).any(axis=0)
        ok = np.isfinite(mapped)
        log2_cpm1 = np.full_like(mapped, np.nan, dtype=np.float32)
        log2_cpm1[ok] = np.log2(np.maximum(mapped[ok], 0.0) + 1.0).astype(np.float32)

        rna_q = np.full_like(log2_cpm1, np.nan, dtype=np.float32)
        rna_q[ok] = np.interp(log2_cpm1[ok], self.src_knots, self.dst_knots).astype(np.float32)

        rz = np.zeros_like(rna_q, dtype=np.float32)
        rz_raw = (rna_q - self.c_mean[None, :]) / self.c_scale[None, :]
        gt6 = float((np.abs(rz_raw[ok]) > 6.0).mean()) if ok.any() else 0.0
        rz[ok] = np.clip(rz_raw[ok], -5.0, 5.0)
        audit = {
            "n_samples": int(len(v)),
            "vocab_present": int(present_mask.sum()),
            "vocab_coverage": round(float(present_mask.mean()), 5),
            "fit_z_mean": round(float(rz[ok].mean()), 5),
            "fit_z_std": round(float(rz[ok].std()), 5),
            "fit_z_gt6sd_rate": round(gt6, 6),
        }
        return log2_cpm1, rna_q, rz, present_mask, audit


def load_tenx_cytassist_cohort(
    adapter: UncenteredRNAAdapter,
    raw_folder_name: str,
    cohort_id: str,
    gid: int,
    study_key: str,
    tissue: str,
    category: str,
) -> Dict[str, Any]:
    t0 = time.time()
    base = ROOT / "01_data/01_raw/spatial/tenx_cytassist_gex_pex" / raw_folder_name
    h5_p = base / f"{raw_folder_name}_filtered_feature_bc_matrix.h5"
    tp_p = base / "spatial/tissue_positions.csv"
    sf_p = base / "spatial/scalefactors_json.json"

    with h5py.File(h5_p, "r") as hf:
        mg = hf["matrix"]
        data = mg["data"][:]
        indices = mg["indices"][:]
        indptr = mg["indptr"][:]
        shape = tuple(int(x) for x in mg["shape"][:])
        csc = sparse.csc_matrix((data, indices, indptr), shape=shape)
        barcodes = [x.decode("utf-8") for x in mg["barcodes"][:]]
        feat_types = [x.decode("utf-8") for x in mg["features/feature_type"][:]]
        feat_names = [x.decode("utf-8") for x in mg["features/name"][:]]
        feat_ids = [x.decode("utf-8") for x in mg["features/id"][:]]

    gex_idx = [i for i, ft in enumerate(feat_types) if ft == "Gene Expression"]
    ab_idx = [i for i, ft in enumerate(feat_types) if ft == "Antibody Capture"]
    assert len(gex_idx) > 15000 and len(ab_idx) >= 30

    X_rna = csc[gex_idx, :].T.toarray().astype(np.float32)
    X_ab = csc[ab_idx, :].T.toarray().astype(np.float32)
    gex_genes = [feat_names[i] for i in gex_idx]
    ab_ids = [feat_ids[i] for i in ab_idx]
    ab_genes = [feat_names[i] for i in ab_idx]

    tp = pd.read_csv(tp_p).set_index("barcode").loc[barcodes]
    sf = json.loads(sf_p.read_text(encoding="utf-8"))
    spot_diam_px = float(sf["spot_diameter_fullres"])
    px_to_um = 55.0 / spot_diam_px

    coords_px = tp[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
    coords_um = coords_px * px_to_um
    dmat = spatial.distance.cdist(coords_um, coords_um)
    np.fill_diagonal(dmat, np.inf)
    pitch_um = float(np.median(np.min(dmat, axis=1)))

    rna_umi = np.sum(X_rna, axis=1, dtype=np.float64)
    ab_umi = np.sum(X_ab, axis=1, dtype=np.float64)
    keep = (tp["in_tissue"].to_numpy() == 1) & np.isfinite(coords_um).all(axis=1) & (rna_umi >= 100.0)

    X_rna_k = X_rna[keep]
    X_ab_k = X_ab[keep]
    barcodes_k = [barcodes[i] for i, m in enumerate(keep) if m]
    coords_px_k = coords_px[keep]
    coords_um_k = coords_um[keep]
    tp_k = tp.loc[barcodes_k]

    log2_cpm1, rna_q, fit_z, pmask, aud = adapter.linear_to_cpm_rna_q_and_z(X_rna_k, gex_genes, dup_agg="sum")

    samples_df = pd.DataFrame({
        "sample_id": barcodes_k,
        "barcode": barcodes_k,
        "in_tissue": tp_k["in_tissue"].to_numpy(dtype=int),
        "array_row": tp_k["array_row"].to_numpy(dtype=int),
        "array_col": tp_k["array_col"].to_numpy(dtype=int),
        "pxl_col_in_fullres": coords_px_k[:, 0],
        "pxl_row_in_fullres": coords_px_k[:, 1],
        "x_um": np.round(coords_um_k[:, 0], 3),
        "y_um": np.round(coords_um_k[:, 1], 3),
        "rna_total_umi": rna_umi[keep].astype(np.int64),
        "antibody_total_umi": ab_umi[keep].astype(np.int64),
    })

    print(
        f"[{cohort_id}] spots={len(samples_df)}/{len(barcodes)}, rna_genes={len(gex_genes)}, ab_features={len(ab_ids)}, "
        f"pitch_um={pitch_um:.2f} in {time.time()-t0:.1f}s | {aud}",
        flush=True,
    )
    return {
        "cohort_id": cohort_id,
        "gid": gid,
        "modality": "spatial",
        "study": study_key,
        "tissue": tissue,
        "category": category,
        "unit_type": "visium_cytassist_spot",
        "source_path": h5_p,
        "n_raw_genes": len(gex_genes),
        "raw_nan_frac": 0.0,
        "samples_df": samples_df,
        "mapped_expr": log2_cpm1,
        "rna_q": rna_q,
        "fit_z": fit_z,
        "present_mask": pmask,
        "audit": aud,
        "extra_npz": {
            "ab_counts": X_ab_k.astype(np.float32),
            "ab_ids": np.asarray(ab_ids, dtype=str),
            "ab_genes": np.asarray(ab_genes, dtype=str),
            "coords_um": coords_um_k.astype(np.float32),
            "coords_px": coords_px_k.astype(np.float32),
            "pitch_um": np.asarray([pitch_um], dtype=np.float32),
            "rna_umi": rna_umi[keep].astype(np.float32),
            "ab_umi": ab_umi[keep].astype(np.float32),
        },
    }


def load_gse305267_paired_cohorts(adapter: UncenteredRNAAdapter) -> List[Dict[str, Any]]:
    d305 = ROOT / "01_data/01_raw/atlas/spatial/reference_atlas/GSE305267"
    soft_p = d305 / "GSE305267_family.soft.gz"
    rna_map: Dict[str, Tuple[str, List[str]]] = {}
    prot_map: Dict[str, Tuple[str, List[str]]] = {}
    cur: Dict[str, Any] = {}
    with gzip.open(soft_p, "rt", errors="replace") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln.startswith("^SAMPLE = "):
                if cur and "title" in cur and "lib" in cur:
                    t = cur["title"]
                    if t.endswith("_RNA"):
                        rna_map[t[:-4]] = (cur["lib"], cur.get("chars", []))
                    elif t.endswith("_Protein"):
                        prot_map[t[:-8]] = (cur["lib"], cur.get("chars", []))
                cur = {"gsm": ln.split("= ")[1]}
            elif ln.startswith("!Sample_title = "):
                cur["title"] = ln.split("= ", 1)[1]
            elif ln.startswith("!Sample_description = Library name: "):
                cur["lib"] = ln.split("Library name: ", 1)[1]
            elif ln.startswith("!Sample_characteristics_ch1 = "):
                cur.setdefault("chars", []).append(ln.split("= ", 1)[1])
    if cur and "title" in cur and "lib" in cur:
        t = cur["title"]
        if t.endswith("_RNA"):
            rna_map[t[:-4]] = (cur["lib"], cur.get("chars", []))
        elif t.endswith("_Protein"):
            prot_map[t[:-8]] = (cur["lib"], cur.get("chars", []))

    out_cohorts: List[Dict[str, Any]] = []
    specs = [
        (
            "GEO.GSE305267_Glioma_Paired",
            5412,
            "GEO::GSE305267_Glioma",
            "Brain Glioma & Adjacent Brain",
            "geomx_wta_phosphoprotein_coprofiling",
            d305 / "GSE305267_Glioma_Raw_WTA_16S_counts.txt.gz",
            d305 / "GSE305267_Glioma_Normalized_Protein_expression.txt.gz",
            d305 / "GSE305267_Glioma_Raw_Protein_counts.txt.gz",
        ),
        (
            "GEO.GSE305267_BrM_Paired",
            5413,
            "GEO::GSE305267_BrainMetastasis",
            "Brain Metastasis & Adjacent Brain",
            "geomx_wta_phosphoprotein_coprofiling",
            d305 / "GSE305267_BrM_Raw_WTA_16S_counts.txt.gz",
            d305 / "GSE305267_BrM_Normalized_Protein_expression.txt.gz",
            d305 / "GSE305267_BrM_Raw_Protein_counts.txt.gz",
        ),
    ]
    for cid, gid, st_key, tiss, cat, raw_wta_p, norm_prot_p, raw_prot_p in specs:
        t0 = time.time()
        df_wta = pd.read_csv(raw_wta_p, sep="\t", index_col=0)
        human_mask = ~df_wta.index.astype(str).str.startswith("Microbial16S") & ~df_wta.index.astype(str).str.startswith("NegProbe")
        df_wta_h = df_wta.loc[human_mask]
        df_p_norm = pd.read_csv(norm_prot_p, sep="\t", index_col=0)
        df_p_raw = pd.read_csv(raw_prot_p, sep="\t", index_col=0)

        paired_rois = []
        for roi in sorted(set(rna_map) & set(prot_map)):
            if roi.startswith("No_template_control"):
                continue
            r_lib, chars = rna_map[roi]
            p_lib, _ = prot_map[roi]
            if r_lib in df_wta_h.columns and p_lib in df_p_norm.columns:
                cdict = {}
                for ch in chars:
                    if ": " in ch:
                        k, val = ch.split(": ", 1)
                        cdict[k.strip().lower().replace(" ", "_")] = val.strip()
                parts = roi.split("_")
                roi_num = int(parts[-1]) if parts[-1].isdigit() else 1
                is_ajn = ("AjN" in roi) or ("adjacent" in cdict.get("tissue", "").lower())
                def _parse_coord(keys: Sequence[str]) -> float:
                    for ck in keys:
                        if ck in cdict:
                            try:
                                return float(str(cdict[ck]).strip().split()[0])
                            except ValueError:
                                pass
                    return float("nan")
                x_coord = _parse_coord(("roi_coordinate_x", "roicoordinatex", "x_coord", "x_um", "stage_x", "x"))
                y_coord = _parse_coord(("roi_coordinate_y", "roicoordinatey", "y_coord", "y_um", "stage_y", "y"))
                paired_rois.append({
                    "sample_id": r_lib,
                    "roi_title": roi,
                    "rna_library_id": r_lib,
                    "protein_library_id": p_lib,
                    "patient_id": cdict.get("patient", parts[0]),
                    "roi_index": roi_num,
                    "x_coord": x_coord,
                    "y_coord": y_coord,
                    "region_class": "Adjacent_Normal" if is_ajn else "Tumor_Core",
                    "tissue": cdict.get("tissue", ""),
                    "primary_tumor": cdict.get("primary_tumor", "Glioma"),
                    "idh_mutation": cdict.get("idh_mutation", "N/A"),
                    "recurrence": cdict.get("recurrence", "N/A"),
                })

        samples_df = pd.DataFrame(paired_rois)
        r_cols = samples_df["rna_library_id"].tolist()
        p_cols = samples_df["protein_library_id"].tolist()
        X_lin = df_wta_h[r_cols].to_numpy(dtype=np.float64).T
        gene_syms = df_wta_h.index.astype(str).tolist()
        log2_cpm1, rna_q, fit_z, pmask, aud = adapter.linear_to_cpm_rna_q_and_z(X_lin, gene_syms, dup_agg="sum")

        p_raw_sub = df_p_raw[p_cols] if set(p_cols).issubset(df_p_raw.columns) else df_p_norm[p_cols]
        print(f"[{cid}] n={len(samples_df)} paired ROIs, wta_genes={len(gene_syms)}, prot_targets={len(df_p_norm)} in {time.time()-t0:.1f}s | {aud}", flush=True)
        out_cohorts.append({
            "cohort_id": cid,
            "gid": gid,
            "modality": "spatial",
            "study": st_key,
            "tissue": tiss,
            "category": cat,
            "unit_type": "geomx_paired_roi",
            "source_path": raw_wta_p,
            "n_raw_genes": len(gene_syms),
            "raw_nan_frac": float(np.isnan(X_lin).mean()),
            "samples_df": samples_df,
            "mapped_expr": log2_cpm1,
            "rna_q": rna_q,
            "fit_z": fit_z,
            "present_mask": pmask,
            "audit": aud,
            "extra_npz": {
                "prot_norm": df_p_norm[p_cols].to_numpy(dtype=np.float32).T,
                "prot_raw": p_raw_sub.to_numpy(dtype=np.float32).T,
                "prot_targets": df_p_norm.index.to_numpy(dtype=str),
                "coords_2d": samples_df[["x_coord", "y_coord"]].to_numpy(dtype=np.float32),
            },
        })
    return out_cohorts


def save_spatial_shard(cohorts: List[Dict[str, Any]], vocab: np.ndarray) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    shard_p = CACHE_DIR / "spatial_coprofiling_input_shard.h5"
    dt_str = h5py.string_dtype("utf-8")
    man_rows: List[Dict[str, Any]] = []

    with h5py.File(shard_p, "w") as hf:
        hf.create_dataset("cohort_order", data=np.asarray([c["cohort_id"] for c in cohorts], dtype=object), dtype=dt_str)
        grp_root = hf.create_group("cohorts")

        for ci, c in enumerate(cohorts):
            cid = c["cohort_id"]
            pdir = PROC_SPATIAL / cid
            pdir.mkdir(parents=True, exist_ok=True)

            df_s: pd.DataFrame = c["samples_df"]
            assert df_s["sample_id"].is_unique, f"Duplicate sample_ids in {cid}"
            df_s.to_csv(pdir / "samples.tsv", sep="\t", index=False)
            df_s.to_csv(CACHE_DIR / f"{cid}_samples.tsv", sep="\t", index=False)

            pmask = c["present_mask"]
            p_idx = np.flatnonzero(pmask)
            df_expr = pd.DataFrame(
                c["mapped_expr"][:, p_idx].T.astype(np.float32),
                index=vocab[p_idx],
                columns=df_s["sample_id"].tolist(),
            )
            df_expr.index.name = "gene_symbol"
            out_expr_gz = pdir / "expression_log2CPM1.tsv.gz"
            df_expr.to_csv(out_expr_gz, sep="\t", compression="gzip")
            p_sha = sha256_path(out_expr_gz)

            np.savez_compressed(
                CACHE_DIR / f"{cid}_paired_modalities.npz",
                sample_ids=df_s["sample_id"].to_numpy(dtype=str),
                vocab=vocab,
                fit_z=c["fit_z"].astype(np.float32),
                rna_q=c["rna_q"].astype(np.float32),
                mapped_log2=c["mapped_expr"].astype(np.float32),
                present_mask=pmask,
                **c["extra_npz"],
            )

            c_meta = {
                "cohort_id": cid,
                "assigned_gid": int(c["gid"]),
                "modality": c["modality"],
                "study": c["study"],
                "tissue": c["tissue"],
                "category": c["category"],
                "unit_type": c["unit_type"],
                "source_file": str(c["source_path"]),
                "processed_expression": str(out_expr_gz),
                "processed_sha256": p_sha,
                **c["audit"],
                "within_cohort_center": False,
            }
            (pdir / "cohort.json").write_text(json.dumps(c_meta, indent=2) + "\n", encoding="utf-8")

            g = grp_root.create_group(f"c_{ci:04d}")
            g.attrs["cohort_id"] = cid
            g.attrs["modality"] = c["modality"]
            g.attrs["species"] = "human"
            g.attrs["is_direct_z"] = False
            g.attrs["n_input_genes_raw"] = int(c["n_raw_genes"])
            g.attrs["raw_input_nan_fraction"] = float(c["raw_nan_frac"])
            g.attrs["input_path"] = str(out_expr_gz)
            g.attrs["input_sha256"] = p_sha
            g.create_dataset("rna_q", data=c["rna_q"].astype(np.float32), dtype=np.float32, compression="gzip", compression_opts=1)
            g.create_dataset("sample_ids", data=df_s["sample_id"].to_numpy(dtype=object), dtype=dt_str)
            g.create_dataset("gids", data=np.full(len(df_s), int(c["gid"]), dtype=np.int64), dtype=np.int64)
            g.create_dataset("present_vocab_mask", data=pmask, dtype=bool)

            man_rows.append({
                "cohort_id": cid,
                "modality": c["modality"],
                "species": "human",
                "canonical_study_key": c["study"],
                "canonical_cohort_key": cid,
                "tissue": c["tissue"],
                "category": c["category"],
                "unit_type": c["unit_type"],
                "assigned_gid": int(c["gid"]),
                "n_samples": int(len(df_s)),
                "unit": "CPM",
                "expression_path": str(out_expr_gz),
                "raw_source_path": str(c["source_path"]),
            })

    pd.DataFrame(man_rows).to_csv(CACHE_DIR / "SPATIAL_COPROFILING_MANIFEST.tsv", sep="\t", index=False)
    print(f"[Saved Spatial Shard] {shard_p} ({shard_p.stat().st_size / 1e6:.2f} MB)", flush=True)
    return shard_p


def main() -> int:
    t0 = time.time()
    adapter = UncenteredRNAAdapter()
    c_brca = load_tenx_cytassist_cohort(
        adapter,
        raw_folder_name="CytAssist_FFPE_Protein_Expression_Human_Breast_Cancer",
        cohort_id="TenX.CytAssist_FFPE_Human_Breast_Cancer",
        gid=5410,
        study_key="10xGenomics::CytAssist_FFPE_GEX_PEX_Human_Breast_Cancer_v2.1.0",
        tissue="Breast Invasive Carcinoma",
        category="tenx_visium_cytassist_rna_protein_coprofiling",
    )
    c_gbm = load_tenx_cytassist_cohort(
        adapter,
        raw_folder_name="CytAssist_FFPE_Protein_Expression_Human_Glioblastoma",
        cohort_id="TenX.CytAssist_FFPE_Human_Glioblastoma",
        gid=5411,
        study_key="10xGenomics::CytAssist_FFPE_GEX_PEX_Human_Glioblastoma_v2.1.0",
        tissue="Glioblastoma Multiforme",
        category="tenx_visium_cytassist_rna_protein_coprofiling",
    )
    c_305 = load_gse305267_paired_cohorts(adapter)
    save_spatial_shard([c_brca, c_gbm] + c_305, adapter.vocab)
    print(f"[Step 0 Spatial Co-Profiling Prep COMPLETE in {time.time()-t0:.1f}s]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
