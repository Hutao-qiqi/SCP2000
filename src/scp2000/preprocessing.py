"""Normalize bulk or single-cell RNA expression matrices onto the frozen CPTAC reference coordinate and map mouse-to-human orthologs.

Supports piecewise log2 knot interpolation, single-sample rank quantile mapping, training-moment z-scoring, and probabilistic PCA basis fitting from training tumors. Processing each sample independently eliminates batch-composition and permutation drift while keeping cross-cohort transcriptomic inputs aligned with learned phosphoproteomic weights."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ._matrix import read_sample_matrix
from .bundle import resolve_assets_path

ReferenceKnotsInput = Union[
    str,
    Path,
    np.ndarray,
    Tuple[np.ndarray, np.ndarray],
    Mapping[str, Any],
]


def build_default_reference_knots(num_knots: int = 1001) -> np.ndarray:
    """Return a synthetic smooth log2(TPM + 1) reference quantile curve for isolated unit testing ONLY."""
    q = np.linspace(0.0, 1.0, num_knots, dtype=np.float64)
    active = np.clip((q - 0.18) / 0.82, 0.0, 1.0)
    knots = (active ** 1.35) * 11.5
    return knots.astype(np.float32)


_REFERENCE_KEYS = (
    "src_knots", "dst_knots", "reference_knots", "knots", "vocab",
    "alias_keys", "alias_vals", "fit_gene_mean", "fit_gene_sd",
)


def _validate_knots(values: Any, name: str) -> np.ndarray:
    knots = np.asarray(values, dtype=np.float64)
    if knots.ndim != 1 or knots.size < 2 or not np.isfinite(knots).all():
        raise ValueError(f"{name} must be a finite 1D array with at least two knots.")
    if name == "src_knots" and np.any(np.diff(knots) <= 0):
        raise ValueError("src_knots must be strictly increasing.")
    if name == "dst_knots" and np.any(np.diff(knots) < 0):
        raise ValueError("dst_knots must be nondecreasing.")
    return knots


def load_reference_assets(
    reference_knots: Optional[ReferenceKnotsInput] = None,
    *,
    bundle_path: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, Any]]:
    """Load just the calibration arrays, vocabulary and aliases from an inference archive.

    A destination curve alone defines rank quantiles. Paired source and destination
    knots define a log2-space interpolation. The returned mapping can be reused.
    """
    cand = reference_knots
    if cand is None:
        cand = resolve_assets_path(None, bundle_path=bundle_path)
        if not cand.is_file():
            return None

    if isinstance(cand, (str, Path)):
        path = Path(cand).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Reference knots file not found: {path}")
        if path.suffix.lower() == ".json":
            cand = json.loads(path.read_text(encoding="utf-8"))
        else:
            with np.load(path, allow_pickle=False) as archive:
                cand = {key: archive[key] for key in _REFERENCE_KEYS if key in archive.files}

    if not isinstance(cand, Mapping):
        arr = np.asarray(cand, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == 2:
            cand = {"src_knots": arr[0], "dst_knots": arr[1]}
        else:
            cand = {"dst_knots": arr}

    dst = _validate_knots(cand.get("dst_knots", cand.get("reference_knots", cand.get("knots"))), "dst_knots")
    src = None
    if cand.get("src_knots") is not None:
        src = _validate_knots(cand["src_knots"], "src_knots")
        if src.shape != dst.shape:
            raise ValueError("src_knots and dst_knots must have the same length.")

    if isinstance(cand.get("aliases"), Mapping):
        pairs = cand["aliases"].items()
    else:
        pairs = zip(cand.get("alias_keys", ()), cand.get("alias_vals", ()), strict=True)
    aliases = {str(k).strip().upper(): str(v).strip().upper() for k, v in pairs}
    vocab = None if cand.get("vocab") is None else np.asarray(cand["vocab"], dtype=str)
    if vocab is not None and (vocab.ndim != 1 or not vocab.size):
        raise ValueError("vocab must be a non-empty 1D sequence of genes.")
    mu, sd = cand.get("fit_gene_mean"), cand.get("fit_gene_sd")
    return {
        "mode": "rank_quantile" if src is None else "piecewise_log2",
        "src_knots": src,
        "dst_knots": dst,
        "vocab": vocab,
        "aliases": aliases,
        "fit_gene_mean": None if mu is None else np.asarray(mu, dtype=np.float32),
        "fit_gene_sd": None if sd is None else np.asarray(sd, dtype=np.float32),
    }


def _moments(mean: Any, sd: Any, size: int) -> tuple[np.ndarray, np.ndarray]:
    mu = np.asarray(mean, dtype=np.float32)
    scale = np.asarray(sd, dtype=np.float32)
    if mu.shape != (size,) or scale.shape != (size,):
        raise ValueError(f"Expected one fit_gene_mean and fit_gene_sd for each of {size} genes.")
    if not (np.isfinite(mu).all() and np.isfinite(scale).all()) or (scale < 0).any():
        raise ValueError("Gene moments must be finite and standard deviations non-negative.")
    return mu, np.maximum(scale, 1e-5)


def _gene_index(genes: Sequence[str]) -> pd.Index:
    index = pd.Index([str(g).strip().upper() if not pd.isna(g) else "" for g in genes])
    if index.empty or index.has_duplicates or "" in index:
        raise ValueError("The gene vocabulary must contain unique, non-empty identifiers.")
    return index


def _align_expression(
    df: pd.DataFrame,
    ref: Mapping[str, Any],
    vocabulary: Optional[Sequence[str]] = None,
) -> tuple[np.ndarray, pd.Index, int]:
    """Align by gene name once for both normalization and prediction."""
    reference = _gene_index(ref["vocab"]) if ref.get("vocab") is not None else None
    target = _gene_index(vocabulary) if vocabulary is not None else reference
    aliases = ref.get("aliases", {})
    # A frozen reference symbol can be an alias in a newer nomenclature release.
    # Keep these coordinates stable even if a caller requests only a subset.
    exact = set(reference if reference is not None else ())
    if target is not None:
        exact.update(target)

    def symbol(value: Any) -> str:
        name = str(value).strip().upper()
        return name if name in exact else aliases.get(name, name)

    if df.index.hasnans or "" in df.index.astype(str).str.strip():
        raise ValueError("Missing gene identifier in the expression matrix.")
    genes = pd.Index([symbol(g) for g in df.index], name=df.index.name)
    values = df.to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    values[~np.isfinite(values)] = np.nan
    frame = pd.DataFrame(values, index=genes, columns=df.columns)
    if genes.has_duplicates:
        frame = frame.groupby(level=0, sort=False).mean()
    matched = len(frame.index)
    if target is not None:
        matched = int(target.isin(frame.index).sum())
        if not matched:
            transposed = any(symbol(c) in target for c in df.columns)
            hint = " The matrix appears transposed." if transposed else ""
            raise ValueError(
                f"Zero input gene symbols matched the {len(target)}-gene vocabulary.{hint} "
                "Expected HGNC symbols in rows and samples in columns."
            )
        frame = frame.reindex(target.rename(df.index.name or "gene_symbol"))

    aligned = np.ascontiguousarray(frame.to_numpy(dtype=np.float32).T)
    missing = ~np.isfinite(aligned).any(axis=1)
    if missing.any():
        raise ValueError(f"No finite expression for matched genes in sample(s): {list(df.columns[missing])[:5]}")
    return aligned, frame.index, matched


def _require_reference(
    knots: Optional[ReferenceKnotsInput],
    bundle_path: Optional[Union[str, Path]],
    allow_synthetic: bool,
) -> Dict[str, Any]:
    ref = load_reference_assets(knots, bundle_path=bundle_path)
    if ref is not None:
        return ref
    if not allow_synthetic:
        raise FileNotFoundError(
            "Frozen CPTAC reference knots were not found. Supply reference_knots or set "
            "SCP2000_ASSETS_PATH to scp2000_inference_assets.npz."
        )
    warnings.warn("Using synthetic reference knots for unit testing only.", UserWarning, stacklevel=3)
    return {"mode": "rank_quantile", "dst_knots": build_default_reference_knots()}


def normalize_tpm_array(
    tpm_samples_by_genes: np.ndarray,
    reference_knots: Optional[ReferenceKnotsInput] = None,
    *,
    gene_mean: Optional[np.ndarray] = None,
    gene_sd: Optional[np.ndarray] = None,
    clip_z: Optional[float] = None,
    input_kind: str = "tpm",
    allow_synthetic_reference: bool = False,
    bundle_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Map `[N_samples, N_genes]` non-negative expression profiles onto the frozen CPTAC reference coordinate.

    Never silently falls back to a synthetic curve: when `reference_knots` is omitted and
    `scp2000_inference_assets.npz` is not present on disk, raises `FileNotFoundError` unless
    `allow_synthetic_reference=True` is explicitly set for unit testing.
    Every row (sample) is processed independently (`within_cohort_center=False`), guaranteeing
    zero sample-permutation or batch-composition drift (`max |diff| == 0.0`).
    """
    x = np.asarray(tpm_samples_by_genes, dtype=np.float32)
    if x.ndim != 2 or not x.size:
        raise ValueError(f"Expected 2D [samples, genes] array, got shape {x.shape}")

    ref = _require_reference(reference_knots, bundle_path, allow_synthetic_reference)
    return _normalize_array(x, ref, input_kind=input_kind, gene_mean=gene_mean, gene_sd=gene_sd, clip_z=clip_z)


def _normalize_array(
    x: np.ndarray,
    ref: Mapping[str, Any],
    *,
    input_kind: str,
    gene_mean: Optional[np.ndarray] = None,
    gene_sd: Optional[np.ndarray] = None,
    clip_z: Optional[float] = None,
) -> np.ndarray:
    """Apply an already-loaded calibration reference to aligned samples."""
    ik = input_kind.strip().lower()
    ok = np.isfinite(x)
    if not ok.any(axis=1).all():
        raise ValueError("Each sample must contain at least one finite input.")
    if clip_z is not None and (not np.isfinite(clip_z) or clip_z < 0):
        raise ValueError("clip_z must be finite and non-negative.")
    if ik in ("tpm", "cpm"):
        x_log = np.where(ok, np.log2(np.maximum(x, 0.0) + 1.0), np.nan).astype(np.float32)
    elif ik == "raw_counts":
        pos = np.where(ok, np.maximum(x, 0.0), 0.0)
        row_sum = np.maximum(np.sum(pos, axis=1, keepdims=True), 1.0)
        x_log = np.where(ok, np.log2(pos / row_sum * 1e6 + 1.0), np.nan).astype(np.float32)
    elif ik == "log1p_cp10k":
        x_log = np.where(ok, np.log2(np.expm1(np.maximum(x, 0.0)) * 100.0 + 1.0), np.nan).astype(np.float32)
    elif ik in ("log2_tpm1", "log2_cpm1"):
        x_log = np.where(ok, x, np.nan).astype(np.float32)
    else:
        raise ValueError(f"Unsupported input_kind '{input_kind}'; expected tpm, cpm, raw_counts, log1p_cp10k, or log2_tpm1.")

    if ref["mode"] == "piecewise_log2":
        rna_q = np.full(x.shape, np.nan, dtype=np.float32)
        rna_q[ok] = np.interp(x_log[ok], ref["src_knots"], ref["dst_knots"]).astype(np.float32)
    else:
        knots = np.asarray(ref["dst_knots"], dtype=np.float64)
        knot_grid = np.linspace(0.0, 1.0, len(knots), dtype=np.float64)
        rna_q = np.full(x.shape, np.nan, dtype=np.float32)
        for i in range(x_log.shape[0]):
            row = x_log[i]
            fin = np.isfinite(row)
            n_fin = int(fin.sum())
            if n_fin == 0:
                continue
            if n_fin == 1:
                q_vals = np.array([0.5], dtype=np.float64)
            else:
                ranks = rankdata(row[fin], method="average")
                q_vals = (ranks - 1.0) / float(n_fin - 1)
            rna_q[i, fin] = np.interp(q_vals, knot_grid, knots).astype(np.float32)

    eff_mu = gene_mean if gene_mean is not None else ref.get("fit_gene_mean")
    eff_sd = gene_sd if gene_sd is not None else ref.get("fit_gene_sd")
    if eff_mu is None and eff_sd is None:
        return rna_q
    mu, sd = _moments(eff_mu, eff_sd, x.shape[1])
    q_clean = np.where(np.isfinite(rna_q), rna_q, mu)
    z = (q_clean - mu) / sd
    if clip_z is not None:
        z = np.clip(z, -float(clip_z), float(clip_z))
    return z


def normalize_tpm_matrix(
    matrix: Union[str, Path, pd.DataFrame],
    *,
    vocabulary: Optional[Sequence[str]] = None,
    reference_knots: Optional[ReferenceKnotsInput] = None,
    output_scale: str = "fit_z",
    input_kind: str = "tpm",
    allow_synthetic_reference: bool = False,
    bundle_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Read a `genes x samples` TSV/CSV or DataFrame and return calibrated `genes x samples` float32 DataFrame.

    When `scp2000_inference_assets.npz` is loaded (automatically or via `reference_knots`),
    resolves HGNC gene aliases, aligns onto the 19,938-gene model vocabulary (unless custom
    `vocabulary` is explicitly passed), maps via CPTAC `(src_knots, dst_knots)`, and outputs
    either `"fit_z"` (default, exact model input coordinate) or `"reference_quantile"`.
    """
    df = read_sample_matrix(matrix)
    scale_key = output_scale.strip().lower()
    if scale_key not in ("fit_z", "reference_quantile"):
        raise ValueError(f"Unsupported output_scale '{output_scale}'; expected 'fit_z' or 'reference_quantile'.")

    ref = _require_reference(reference_knots, bundle_path, allow_synthetic_reference)
    arr_sg, out_index, _ = _align_expression(df, ref, vocabulary)
    if scale_key == "reference_quantile":
        ref = dict(ref, fit_gene_mean=None, fit_gene_sd=None)
    elif vocabulary is not None and ref.get("vocab") is not None:
        original = _gene_index(ref["vocab"])
        positions = original.get_indexer(out_index)
        if (positions < 0).any():
            raise ValueError(f"No reference moments for genes: {list(out_index[positions < 0])[:5]}")
        mu, sd = _moments(ref["fit_gene_mean"], ref["fit_gene_sd"], len(original))
        ref = dict(ref, fit_gene_mean=mu[positions], fit_gene_sd=sd[positions])
    elif ref.get("fit_gene_mean") is None and ref.get("fit_gene_sd") is None and not allow_synthetic_reference:
        raise ValueError("fit_z requires gene means and standard deviations. For knots alone use output_scale='reference_quantile'.")
    norm_sg = _normalize_array(arr_sg, ref, input_kind=input_kind)
    return pd.DataFrame(norm_sg.T, index=out_index, columns=df.columns, dtype=np.float32)


def map_mouse_to_human_orthologs(
    mouse_expr_genes_by_samples: pd.DataFrame,
    orthology_map: Optional[Mapping[str, str]] = None,
) -> pd.DataFrame:
    """Project murine gene symbols onto human HGNC symbols via 1:1 MGI orthology."""
    df = mouse_expr_genes_by_samples.copy()
    if orthology_map is not None:
        clean_map: Dict[str, str] = {str(k).strip(): str(v).strip().upper() for k, v in orthology_map.items()}
        mapped = [clean_map.get(str(g).strip(), "") for g in df.index]
        keep = [bool(h) for h in mapped]
        df = df.loc[keep].copy()
        df.index = [h for h in mapped if h]
    else:
        df.index = df.index.astype(str).str.strip().str.upper()
    return df.groupby(level=0).mean(numeric_only=True)


def fit_ppca_basis_from_training_tumors(
    train_expression: np.ndarray,
    rank: int = 256,
) -> dict[str, np.ndarray]:
    """Fit a deterministic float32 rank-`k` SVD/PPCA basis strictly on training primary tumors."""
    x = np.asarray(train_expression, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError(f"Expected a non-empty finite (n_train_tumors, n_genes) matrix, got shape={x.shape}")
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank < 1:
        raise ValueError("rank must be a positive integer.")
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    xc = (x - mean).astype(np.float32)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = min(int(rank), vt.shape[0])
    comps = vt[:k].copy()
    max_abs_cols = np.argmax(np.abs(comps), axis=1)
    signs = np.sign(comps[np.arange(k), max_abs_cols])
    signs[signs == 0] = 1.0
    comps = (comps * signs[:, None]).astype(np.float32)
    explained_var = ((s[:k] ** 2) / max(1, x.shape[0] - 1)).astype(np.float32)
    return {
        "mean": mean,
        "components": comps,
        "singular_values": s[:k].astype(np.float32),
        "explained_variance": explained_var,
    }
