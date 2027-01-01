#!/usr/bin/env python3
"""Reconstruct dense 35-um whole-slide histology-to-kinase signaling maps across breast carcinoma interfaces.

Extracts tiles from paired Stage III breast carcinomas, integrates the Phoenix conditional flow ODE
across eight Gaussian draws to predict transcript counts, and applies SCP2000 inference to obtain
substrate-based KSEA scores. Aggregates 140-um spatial blocks for Mann-Whitney, permutation, and
FDR tests contrasting immune-interface and stromal-barrier signaling.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import torch
import torch.nn.functional as F

_REPO_SRC = str(Path(__file__).resolve().parents[4] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from scp2000.inference import predict_from_tpm
from scp2000.spatial_he import (
    HISTOPATHOLOGY_IMG_MEAN,
    HISTOPATHOLOGY_IMG_STD,
    SpatialFlowReadout,
    build_official_dinov2_vitg,
    sample_tile_conditional_expectation,
    verify_spatial_flow_checkpoint,
)


def _scp2000_raw_cohorts_root() -> Path:
    val = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if val:
        return Path(val).expanduser().resolve()
    return Path("/set_SCP2000_RAW_COHORTS_ROOT")


IMMUNE_INTERFACE_KINASES = ["LCK", "ZAP70", "SYK", "JAK2", "RIPK2", "TBK1"]
STROMAL_BARRIER_KINASES = ["PTK2", "SRC", "ROCK1", "ROCK2", "TGFBR2", "PDGFRB"]
FIG4J_STAGE3_BRCA_FIELDS = [
    {"field_id": "Q4_TCGA_B6_A0RT", "case_id": "TCGA-B6-A0RT", "x0_um": 8500.0, "y0_um": 12500.0, "ncols": 44, "nrows": 24, "step_um": 35.0},
    {"field_id": "Q1_TCGA_AR_A1AR", "case_id": "TCGA-AR-A1AR", "x0_um": 10100.0, "y0_um": 4750.0, "ncols": 44, "nrows": 24, "step_um": 35.0},
]


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate adjustment ignoring NaNs."""
    arr = np.asarray(pvals, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(arr)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = np.clip(arr[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum(1.0, ranked * float(m) / np.arange(1, m + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = np.clip(adj[inv], 0.0, 1.0)
    return out


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    x1 = a[np.isfinite(a)]
    x0 = b[np.isfinite(b)]
    if len(x1) < 2 or len(x0) < 2:
        return np.nan
    n1, n0 = len(x1), len(x0)
    sp = math.sqrt(((n1 - 1) * float(np.var(x1, ddof=1)) + (n0 - 1) * float(np.var(x0, ddof=1))) / max(n1 + n0 - 2, 1))
    return float((float(np.mean(x1)) - float(np.mean(x0))) / max(sp, 1e-12))


def _resolve_phoenix_gene_names(
    phoenix_dir: Optional[Path],
    stats_npz: Optional[Any],
    n_genes: int,
    gene_list_path: Optional[Path] = None,
) -> List[str]:
    """Resolve HGNC gene symbols aligned to Phoenix conditional flow outputs."""
    if gene_list_path is not None and gene_list_path.is_file():
        if gene_list_path.suffix.lower() == ".json":
            obj = json.loads(gene_list_path.read_text(encoding="utf-8"))
            genes = [str(g).strip() for g in (obj if isinstance(obj, list) else obj.get("genes", []))]
        else:
            genes = [ln.strip().split("\t")[0] for ln in gene_list_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(genes) == n_genes:
            return genes

    if stats_npz is not None:
        for key in ("gene_names", "genes", "var_names", "gene_symbols", "symbols"):
            if key in stats_npz:
                genes = [str(x).strip() for x in stats_npz[key]]
                if len(genes) == n_genes:
                    return genes

    if phoenix_dir is not None:
        for cand in ("gene_names.txt", "genes.txt", "gene_list.tsv", "genes.json", "var_names.txt"):
            p = phoenix_dir / cand
            if p.is_file():
                if p.suffix.lower() == ".json":
                    obj = json.loads(p.read_text(encoding="utf-8"))
                    genes = [str(g).strip() for g in (obj if isinstance(obj, list) else obj.get("genes", []))]
                else:
                    genes = [ln.strip().split("\t")[0] for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if len(genes) == n_genes:
                    return genes

    raise FileNotFoundError(
        f"Unable to locate Phoenix gene symbol list matching n_genes={n_genes}. "
        "Provide `--gene-list <path>` or ensure `stats_table.npz` / `--phoenix-dir` contains `gene_names`."
    )


@torch.no_grad()
def extract_roi_conditional_expectation(
    flow_model,
    optimized_flow_cls,
    svs_path: Path,
    xy_um: np.ndarray,
    p_mean: np.ndarray,
    p_std: np.ndarray,
    *,
    mc_draws: int = 8,
    rk4_steps: int = 4,
    batch_size: int = 192,
) -> SpatialFlowReadout:
    """Extract 0.5 um/px (112 x 112 um) patches and compute K=8 conditional expectation + MC dispersion."""
    import openslide

    device = next(flow_model.parameters()).device
    with openslide.OpenSlide(str(svs_path)) as osv:
        mpp0 = float(osv.properties["openslide.mpp-x"])
        csz = int(round(224.0 * 0.5 / mpp0))
        w0, h0 = osv.dimensions
        cx = xy_um[:, 0] / mpp0
        cy = xy_um[:, 1] / mpp0
        rx0 = max(0, int(math.floor(cx.min() - 0.5 * csz)) - 2)
        ry0 = max(0, int(math.floor(cy.min() - 0.5 * csz)) - 2)
        rx1 = min(w0, int(math.ceil(cx.max() + 0.5 * csz)) + 2)
        ry1 = min(h0, int(math.ceil(cy.max() + 0.5 * csz)) + 2)
        roi_rgb = np.asarray(osv.read_region((rx0, ry0), 0, (rx1 - rx0, ry1 - ry0)).convert("RGB"))

    h_roi, w_roi = roi_rgb.shape[:2]
    xs0 = np.clip(np.rint(xy_um[:, 0] / mpp0 - 0.5 * csz).astype(int) - rx0, 0, w_roi - csz)
    ys0 = np.clip(np.rint(xy_um[:, 1] / mpp0 - 0.5 * csz).astype(int) - ry0, 0, h_roi - csz)

    mean_t = torch.tensor(HISTOPATHOLOGY_IMG_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(HISTOPATHOLOGY_IMG_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    n_pts = len(xy_um)
    n_genes = len(p_mean)
    mean_cnt_parts, std_cnt_parts, sem_cnt_parts = [], [], []
    mean_lp_parts, std_lp_parts = [], []

    opt = optimized_flow_cls(flow_model)
    for start in range(0, n_pts, batch_size):
        end = min(n_pts, start + batch_size)
        crops_np = np.stack([roi_rgb[ys0[i] : ys0[i] + csz, xs0[i] : xs0[i] + csz] for i in range(start, end)], axis=0)
        t_u8 = torch.from_numpy(crops_np).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        img_b = F.interpolate(t_u8, size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
        img_b = (img_b - mean_t) / std_t

        feats = flow_model.vision_forward(img_b).float()
        opt.prep(feats)

        batch_readout = sample_tile_conditional_expectation(
            lambda t_val, state: opt.velocity(t_val, state, y=None, device=device).float(),
            n_tiles=end - start,
            n_genes=n_genes,
            mc_draws=mc_draws,
            solver="rk4",
            n_steps=rk4_steps,
            rtol=1e-5,
            atol=1e-5,
            base_seed=42,
            tile_offset=start,
            gene_mean=p_mean,
            gene_std=p_std,
            device=device,
        )
        mean_cnt_parts.append(batch_readout.mean_counts)
        std_cnt_parts.append(batch_readout.std_counts)
        sem_cnt_parts.append(batch_readout.sem_counts)
        mean_lp_parts.append(batch_readout.mean_log1p)
        std_lp_parts.append(batch_readout.std_log1p)

    return SpatialFlowReadout(
        mean_counts=np.concatenate(mean_cnt_parts, axis=0),
        std_counts=np.concatenate(std_cnt_parts, axis=0),
        sem_counts=np.concatenate(sem_cnt_parts, axis=0),
        mean_log1p=np.concatenate(mean_lp_parts, axis=0),
        std_log1p=np.concatenate(std_lp_parts, axis=0),
        mc_draws=mc_draws,
        solver="rk4",
        n_steps=rk4_steps,
        rtol=1e-5,
        atol=1e-5,
    )


def decode_phoenix_rna_with_scp2000(
    field_payload: Dict[str, np.ndarray],
    gene_names: Sequence[str],
    out_dir: Path,
    *,
    bundle_path: Optional[Path] = None,
    assets_path: Optional[Path] = None,
    min_substrates: int = 5,
    block_size: int = 4,
    n_perm: int = 1000,
    batch_size: int = 256,
    device: str = "cuda",
    verify_checksum: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Bridge Phoenix H&E predicted-RNA micro-grid exports through `scp2000.predict_from_tpm`
    to obtain `Y_total` + substrate-based `KSEA(Y_total)` and spatial block-level Q4 vs Q1
    interface signaling statistics with Benjamini-Hochberg FDR.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_use = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    gene_index = pd.Index([str(g).strip().upper() for g in gene_names], name="gene_symbol")

    tile_dfs: List[pd.DataFrame] = []
    block_dfs: List[pd.DataFrame] = []
    npz_out: Dict[str, np.ndarray] = {}
    audits: Dict[str, Any] = {}
    target_kinases = IMMUNE_INTERFACE_KINASES + STROMAL_BARRIER_KINASES

    for spec in FIG4J_STAGE3_BRCA_FIELDS:
        fid = spec["field_id"]
        cid = spec["case_id"]
        mean_counts = np.asarray(field_payload[f"{fid}__mean_counts"], dtype=np.float32)
        xy_um = np.asarray(field_payload[f"{fid}__xy_um"], dtype=np.float32)
        n_tiles = len(xy_um)
        tile_ids = [f"{fid}__t{i:04d}" for i in range(n_tiles)]

        # genes x tiles DataFrame fed directly to `scp2000.predict_from_tpm`
        df_rna = pd.DataFrame(mean_counts.T, index=gene_index, columns=tile_ids)
        df_rna = df_rna.groupby(level=0).sum()

        pred = predict_from_tpm(
            df_rna,
            bundle_path=bundle_path,
            assets_path=assets_path,
            verify_checksum=verify_checksum,
            input_kind="raw_counts",
            cohort_mode="shared_cohort",
            within_cohort_center=False,
            min_substrates=min_substrates,
            batch_size=batch_size,
            device=dev_use,
        )

        # Pivot substrate-based KSEA(Y_total) strictly on covered kinases (zero P_pathway/K_direct)
        ksea_df = pred.ksea.copy()
        ksea_piv = ksea_df.pivot(index="sample_id", columns="kinase", values="ksea_z").reindex(tile_ids)
        cov_piv = ksea_df.pivot(index="sample_id", columns="kinase", values="covered").reindex(tile_ids)
        nsub_ser = ksea_df.groupby("kinase")["n_substrates"].max()
        kin_cols = list(ksea_piv.columns)
        ksea_mat = ksea_piv.to_numpy(dtype=np.float32)
        cov_mask = np.asarray(cov_piv.fillna(False).all(axis=0).to_numpy(dtype=bool))
        ksea_mat[:, ~cov_mask] = np.nan

        # Composite immune-interface and stromal-barrier KSEA axes
        imm_cols = [k for k in IMMUNE_INTERFACE_KINASES if k in ksea_piv.columns and bool(cov_piv[k].all())]
        str_cols = [k for k in STROMAL_BARRIER_KINASES if k in ksea_piv.columns and bool(cov_piv[k].all())]
        imm_score = np.nanmean(ksea_piv[imm_cols].to_numpy(dtype=np.float64), axis=1) if imm_cols else np.full(n_tiles, np.nan)
        str_score = np.nanmean(ksea_piv[str_cols].to_numpy(dtype=np.float64), axis=1) if str_cols else np.full(n_tiles, np.nan)
        sbcs_score = str_score - imm_score

        # Spatial block indices (non-overlapping block_size x block_size tiles = 140 um x 140 um)
        ncols = int(spec["ncols"])
        nrows = int(spec["nrows"])
        cols_g, rows_g = np.meshgrid(np.arange(ncols), np.arange(nrows))
        col_i = cols_g.ravel()[:n_tiles]
        row_i = rows_g.ravel()[:n_tiles]
        blk_id = [f"{fid}__b{int(r // block_size):02d}_{int(c // block_size):02d}" for r, c in zip(row_i, col_i)]

        tdf = pd.DataFrame({
            "field_id": fid,
            "case_id": cid,
            "tile_id": tile_ids,
            "block_id": blk_id,
            "grid_row": row_i,
            "grid_col": col_i,
            "x_um": xy_um[:, 0],
            "y_um": xy_um[:, 1],
            "Immune_Interface_KSEA": imm_score,
            "Stromal_Barrier_KSEA": str_score,
            "SBCS_Barrier_Minus_Immune_KSEA": sbcs_score,
        })
        for k in target_kinases:
            if k in ksea_piv.columns and bool(cov_piv[k].all()):
                tdf[f"KSEA_{k}"] = ksea_piv[k].to_numpy(dtype=np.float64)
            else:
                tdf[f"KSEA_{k}"] = np.nan
        tile_dfs.append(tdf)

        score_cols = ["Immune_Interface_KSEA", "Stromal_Barrier_KSEA", "SBCS_Barrier_Minus_Immune_KSEA"] + [f"KSEA_{k}" for k in target_kinases]
        bdf = tdf.groupby(["field_id", "case_id", "block_id"], as_index=False)[score_cols].mean(numeric_only=True)
        block_dfs.append(bdf)

        npz_out[f"{fid}__xy_um"] = xy_um
        npz_out[f"{fid}__tile_ids"] = np.asarray(tile_ids, dtype=str)
        npz_out[f"{fid}__Y_total"] = pred.sites.to_numpy(dtype=np.float32).T  # [n_tiles, n_sites]
        npz_out[f"{fid}__ksea_z"] = ksea_mat
        npz_out[f"{fid}__ksea_covered"] = cov_mask
        npz_out[f"{fid}__ksea_n_substrates"] = np.asarray([int(nsub_ser.get(k, 0)) for k in kin_cols], dtype=np.int32)
        npz_out[f"{fid}__immune_interface_ksea"] = imm_score.astype(np.float32)
        npz_out[f"{fid}__stromal_barrier_ksea"] = str_score.astype(np.float32)
        npz_out[f"{fid}__sbcs_ksea"] = sbcs_score.astype(np.float32)
        if "site_ids" not in npz_out:
            npz_out["site_ids"] = np.asarray(pred.sites.index.astype(str), dtype=str)
            npz_out["ksea_kinases"] = np.asarray(kin_cols, dtype=str)
        audits[fid] = {
            **pred.audit,
            "n_tiles": int(n_tiles),
            "n_spatial_blocks": int(len(bdf)),
            "n_covered_kinases": int(cov_mask.sum()),
            "covered_immune_kinases": imm_cols,
            "covered_stromal_kinases": str_cols,
        }

    df_tiles = pd.concat(tile_dfs, ignore_index=True)
    df_blocks = pd.concat(block_dfs, ignore_index=True)

    # Spatial block-level Q4 vs Q1 statistical contrasts + 1,000x block permutation + BH-FDR
    rng = np.random.default_rng(20261224)
    q4_b = df_blocks[df_blocks["field_id"] == "Q4_TCGA_B6_A0RT"]
    q1_b = df_blocks[df_blocks["field_id"] == "Q1_TCGA_AR_A1AR"]

    contrast_specs: List[Tuple[str, str, str]] = [
        ("Immune_Interface_KSEA", "Composite", "Immune_Interface_Composite"),
        ("Stromal_Barrier_KSEA", "Composite", "Stromal_Barrier_Composite"),
        ("SBCS_Barrier_Minus_Immune_KSEA", "Composite", "SBCS_Barrier_Minus_Immune"),
    ] + [(f"KSEA_{k}", "Immune_Interface", k) for k in IMMUNE_INTERFACE_KINASES] + [
        (f"KSEA_{k}", "Stromal_Barrier", k) for k in STROMAL_BARRIER_KINASES
    ]

    stat_rows: List[Dict[str, Any]] = []
    for col, axis_grp, feat_nm in contrast_specs:
        v4 = q4_b[col].to_numpy(dtype=np.float64)
        v1 = q1_b[col].to_numpy(dtype=np.float64)
        v4 = v4[np.isfinite(v4)]
        v1 = v1[np.isfinite(v1)]
        if len(v4) < 3 or len(v1) < 3:
            stat_rows.append({
                "feature": feat_nm,
                "axis_group": axis_grp,
                "ksea_coverage_status": "uncovered (<5 substrates)",
                "n_blocks_Q4": int(len(v4)),
                "n_blocks_Q1": int(len(v1)),
                "mean_Q4_block_ksea": np.nan,
                "mean_Q1_block_ksea": np.nan,
                "delta_Q4_minus_Q1": np.nan,
                "cohens_d_block": np.nan,
                "mwu_p_two_sided": np.nan,
                "block_perm_p_two_sided": np.nan,
            })
            continue
        obs_diff = float(np.mean(v4) - np.mean(v1))
        cd = _cohens_d(v4, v1)
        mwu_p = float(stats.mannwhitneyu(v4, v1, alternative="two-sided").pvalue)
        comb = np.concatenate([v4, v1])
        n4 = len(v4)
        p_diffs = np.empty(n_perm, dtype=np.float64)
        for bi in range(n_perm):
            sh = rng.permutation(comb)
            p_diffs[bi] = float(np.mean(sh[:n4]) - np.mean(sh[n4:]))
        perm_p = float((1 + np.sum(np.abs(p_diffs) >= abs(obs_diff))) / (n_perm + 1))
        stat_rows.append({
            "feature": feat_nm,
            "axis_group": axis_grp,
            "ksea_coverage_status": "covered",
            "n_blocks_Q4": int(len(v4)),
            "n_blocks_Q1": int(len(v1)),
            "mean_Q4_block_ksea": round(float(np.mean(v4)), 4),
            "mean_Q1_block_ksea": round(float(np.mean(v1)), 4),
            "delta_Q4_minus_Q1": round(obs_diff, 4),
            "cohens_d_block": round(cd, 4),
            "mwu_p_two_sided": mwu_p,
            "block_perm_p_two_sided": round(perm_p, 5),
        })

    df_stats = pd.DataFrame(stat_rows)
    df_stats["bh_fdr_q_mwu"] = np.round(bh_fdr(df_stats["mwu_p_two_sided"].to_numpy()), 6)
    df_stats["bh_fdr_q_block_perm"] = np.round(bh_fdr(df_stats["block_perm_p_two_sided"].to_numpy()), 6)

    np.savez_compressed(out_dir / "brca_35um_mc8_scp2000_y_total_and_ksea.npz", **npz_out)
    df_tiles.to_csv(out_dir / "brca_35um_mc8_ksea_by_tile.tsv", sep="\t", index=False)
    df_stats.to_csv(out_dir / "brca_35um_mc8_interface_ksea_stats.tsv", sep="\t", index=False)
    metrics_obj = {
        "pipeline_bridge": "Phoenix_HE_RNA -> scp2000.predict_from_tpm(Y_total + KSEA) -> spatial_block_tests + BH_FDR",
        "headline_kinase_readout": "KSEA(Y_total)",
        "spatial_block_size_tiles": int(block_size),
        "n_block_permutations": int(n_perm),
        "fields": audits,
        "n_features_tested": int((df_stats["ksea_coverage_status"] == "covered").sum()),
        "n_features_fdr_lt_0_05": int((df_stats["bh_fdr_q_mwu"] < 0.05).sum()),
    }
    (out_dir / "brca_35um_mc8_pipeline_metrics.json").write_text(json.dumps(metrics_obj, indent=2) + "\n", encoding="utf-8")
    return df_tiles, df_stats, metrics_obj


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Reconstruct 35-um whole-slide BRCA interface signaling (Phoenix H&E RNA -> scp2000.predict_from_tpm Y_total + KSEA + BH-FDR)."
    )
    ap.add_argument("--phoenix-dir", type=Path, default=(_scp2000_raw_cohorts_root() / "01_data/01_raw/models/phoenix_hf" if (_scp2000_raw_cohorts_root() / "01_data/01_raw/models/phoenix_hf").is_dir() else _scp2000_raw_cohorts_root() / "models/phoenix_hf"), help="Directory containing upstream flow_model.pth and stats_table.npz")
    ap.add_argument("--svs-dir", type=Path, default=_scp2000_raw_cohorts_root() / "tcga_brca_diagnostic_slides", help="Directory containing GDC diagnostic .svs slides")
    ap.add_argument("--out-dir", type=Path, default=Path("output/fig4j_brca_35um_mc8"), help="Output directory for Phoenix RNA, SCP2000 Y_total+KSEA, and BH-FDR stats")
    ap.add_argument("--from-rna-npz", type=Path, default=None, help="Optional precomputed brca_35um_mc8_conditional_expectation.npz to run only the scp2000.predict_from_tpm KSEA bridge")
    ap.add_argument("--gene-list", type=Path, default=None, help="Optional gene symbol list matching Phoenix output columns")
    ap.add_argument("--bundle-path", type=Path, default=None, help="Path to scp2000_frozen_ensemble.pt (defaults to SCP2000_BUNDLE_PATH)")
    ap.add_argument("--assets-path", type=Path, default=None, help="Path to scp2000_inference_assets.npz (defaults to SCP2000_ASSETS_PATH)")
    ap.add_argument("--mc-draws", type=int, default=8, help="Number of independent seeded Gaussian flow draws per 35-um tile (>= 2)")
    ap.add_argument("--rk4-steps", type=int, default=4, help="Number of 4th-order Runge-Kutta integration steps (>= 4)")
    ap.add_argument("--min-substrates", type=int, default=5, help="Minimum curated substrates per kinase for KSEA(Y_total)")
    ap.add_argument("--block-size", type=int, default=4, help="Spatial block side length in tiles (default 4 -> 140 um blocks)")
    ap.add_argument("--device", type=str, default="cuda", help="Torch execution device")
    ap.add_argument("--skip-scp2000-decode", action="store_true", help="Skip Stage 2 scp2000.predict_from_tpm bridge (export Phoenix RNA only)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats_npz = None
    payload: Dict[str, np.ndarray] = {}
    summary_rows: List[Dict[str, Any]] = []

    if args.from_rna_npz is not None:
        with np.load(args.from_rna_npz, allow_pickle=True) as zf:
            payload = {k: zf[k] for k in zf.files}
        if (args.phoenix_dir / "stats_table.npz").is_file():
            stats_npz = np.load(args.phoenix_dir / "stats_table.npz", allow_pickle=True)
    else:
        verify_spatial_flow_checkpoint(args.phoenix_dir / "flow_model.pth")
        stats_npz = np.load(args.phoenix_dir / "stats_table.npz", allow_pickle=True)
        p_mean = stats_npz["mean"].astype(np.float32)
        p_std = stats_npz["std"].astype(np.float32)

        sys.path.insert(0, str(args.phoenix_dir / "phoenix_repo/src"))
        try:
            from phoenix.helpers.fast_sampler import OptimizedFlow
            from phoenix.models.flow_simple import FlowTransformerConfig, FlowTransformerModel
        except ImportError as exc:
            raise ImportError(
                "Optional upstream H&E flow package `peng-lab/phoenix` is required to rerun raw WSI tile sampling "
                "(see README.md Weights & Data; not bundled in SCP2000 due to PolyForm NC 1.0 upstream terms)."
            ) from exc

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        vision_model = build_official_dinov2_vitg(pretrained=False)
        flow_model = FlowTransformerModel(
            FlowTransformerConfig(
                d_genes=1, d_image=1536, d_model=512, d_cross=512,
                n_heads=8, n_layers=8, qkv_bias=False, ffn_bias=False,
                ffn_mult=4, attn_drop=0.0, proj_drop=0.0,
                n_classes=0, cls_drop=0.1, checkpoint=False,
            ),
            vision_model=vision_model,
        )
        state = torch.load(args.phoenix_dir / "flow_model.pth", map_location="cpu", weights_only=True)
        flow_model.load_state_dict(state, strict=True)
        flow_model = flow_model.eval().to(device)

        for spec in FIG4J_STAGE3_BRCA_FIELDS:
            fid = spec["field_id"]
            cid = spec["case_id"]
            matches = sorted(args.svs_dir.glob(f"{cid}-01Z-00-DX1*.svs"))
            if not matches:
                raise FileNotFoundError(f"Diagnostic WSI not found for {cid} under {args.svs_dir}")
            cols_g, rows_g = np.meshgrid(np.arange(spec["ncols"]), np.arange(spec["nrows"]))
            xy_grid = np.column_stack([
                spec["x0_um"] + (cols_g.ravel() + 0.5) * spec["step_um"],
                spec["y0_um"] + (rows_g.ravel() + 0.5) * spec["step_um"],
            ])
            readout = extract_roi_conditional_expectation(
                flow_model,
                OptimizedFlow,
                matches[0],
                xy_grid,
                p_mean,
                p_std,
                mc_draws=args.mc_draws,
                rk4_steps=args.rk4_steps,
            )
            payload[f"{fid}__xy_um"] = xy_grid.astype(np.float32)
            payload[f"{fid}__mean_counts"] = readout.mean_counts
            payload[f"{fid}__std_counts"] = readout.std_counts
            payload[f"{fid}__sem_counts"] = readout.sem_counts
            payload[f"{fid}__mean_log1p"] = readout.mean_log1p
            payload[f"{fid}__std_log1p"] = readout.std_log1p
            summary_rows.append({
                "field_id": fid,
                "n_tiles": int(len(xy_grid)),
                "mc_draws": readout.mc_draws,
                "solver": readout.solver,
                "rk4_steps": readout.n_steps,
                "median_tile_log1p_mc_sd": round(float(np.median(readout.std_log1p)), 5),
                "median_tile_log1p_mc_sem": round(float(np.median(readout.std_log1p) / math.sqrt(readout.mc_draws)), 5),
            })

        np.savez_compressed(args.out_dir / "brca_35um_mc8_conditional_expectation.npz", **payload)
        pd.DataFrame(summary_rows).to_csv(args.out_dir / "brca_35um_mc8_sampling_dispersion.tsv", sep="\t", index=False)
        print(json.dumps(summary_rows, indent=2))

    if not args.skip_scp2000_decode:
        sample_fid = FIG4J_STAGE3_BRCA_FIELDS[0]["field_id"]
        n_genes = int(payload[f"{sample_fid}__mean_counts"].shape[1])
        gene_names = _resolve_phoenix_gene_names(args.phoenix_dir, stats_npz, n_genes, gene_list_path=args.gene_list)
        _, df_stats, metrics_obj = decode_phoenix_rna_with_scp2000(
            payload,
            gene_names,
            args.out_dir,
            bundle_path=args.bundle_path,
            assets_path=args.assets_path,
            min_substrates=args.min_substrates,
            block_size=args.block_size,
            device=args.device,
        )
        print("\n=== BRCA 35-um Interface KSEA(Y_total) Block-Level Contrasts (with BH-FDR) ===")
        print(df_stats.to_string(index=False))
        print(json.dumps(metrics_obj, indent=2))


if __name__ == "__main__":
    main()
