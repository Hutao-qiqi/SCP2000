"""Compute substrate-based kinase-substrate enrichment analysis (KSEA) and integrative kinase activity (INKA) scores from phosphorylation site matrices.

Accepts site-by-sample tables with duplicate aggregation and kinase-substrate edge lists, returning z-scores, two-sided p-values, Benjamini-Hochberg false discovery rates, and geometric-mean kinase-centric plus substrate-centric scores. These readouts translate predicted or measured phosphosites into interpretable signaling activity."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

from ._matrix import delimiter, read_sample_matrix


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg false discovery rate adjustment ignoring NaNs."""
    out = np.full(pvals.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(pvals)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = pvals[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum(1.0, ranked * float(m) / np.arange(1, m + 1, dtype=np.float64))
    for i in range(m - 2, -1, -1):
        adj[i] = min(adj[i], adj[i + 1])
    inv = np.empty_like(order)
    inv[order] = np.arange(m)
    out[valid] = adj[inv]
    return out


_KSEA_COLUMNS = [
    "sample_id",
    "kinase",
    "n_substrates",
    "covered",
    "coverage_status",
    "substrate_mean",
    "ksea_z",
    "p_value",
    "fdr_q",
]

_INKA_COLUMNS = [
    "sample_id",
    "kinase",
    "n_substrates",
    "n_kinase_sites",
    "covered",
    "coverage_status",
    "inka_score",
]


def _load_site_df(
    site_matrix: Union[str, Path, pd.DataFrame],
    *,
    dedup: str = "mean",
) -> pd.DataFrame:
    df = read_sample_matrix(site_matrix)
    if df.index.hasnans or "" in df.index.astype(str).str.strip():
        raise ValueError("Missing site identifier in the site matrix.")
    df.index = df.index.astype(str).str.strip().str.upper()

    dedup_mode = str(dedup).strip().lower()
    if dedup_mode not in ("mean", "median", "max", "first", "raise", "error"):
        raise ValueError(
            f"Unsupported dedup mode '{dedup}'; expected 'mean', 'median', 'max', 'first', or 'raise'."
        )
    if df.index.has_duplicates:
        n_dup_rows = int(df.index.duplicated(keep=False).sum())
        dup_ids = list(pd.unique(df.index[df.index.duplicated()]))
        if dedup_mode in ("raise", "error"):
            raise ValueError(
                f"Duplicate site_id rows detected ({len(dup_ids)} unique duplicated IDs, e.g. {dup_ids[:5]}); "
                "pass dedup='mean' (default) to aggregate finite values."
            )
        warnings.warn(
            f"Duplicate site_id rows detected ({n_dup_rows} rows across {len(dup_ids)} unique IDs); "
            f"aggregating finite values using dedup='{dedup_mode}'.",
            UserWarning,
            stacklevel=3,
        )
        arr = df.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        clean_df = pd.DataFrame(arr, index=df.index, columns=df.columns)
        grouped = clean_df.groupby(level=0, sort=False)
        if dedup_mode == "mean":
            df = grouped.mean()
        elif dedup_mode == "median":
            df = grouped.median()
        elif dedup_mode == "max":
            df = grouped.max()
        elif dedup_mode == "first":
            df = grouped.first()
    return df


EdgeInput = Union[
    str,
    Path,
    pd.DataFrame,
    Mapping[str, Sequence[str]],
    Sequence[Tuple[str, str]],
]


def _load_edges_df(substrate_edges: EdgeInput) -> pd.DataFrame:
    """Read named or positional endpoints and deduplicate normalized pairs."""
    if isinstance(substrate_edges, (str, Path)):
        path = Path(substrate_edges).expanduser()
        edges = pd.read_csv(path, sep=delimiter(path))
    elif isinstance(substrate_edges, pd.DataFrame):
        edges = substrate_edges
    elif isinstance(substrate_edges, Mapping):
        edges = pd.DataFrame(
            [(k, s) for k, sites in substrate_edges.items()
             for s in ([sites] if isinstance(sites, str) else sites)],
            columns=["kinase", "site_id"],
        )
    else:
        edges = pd.DataFrame(list(substrate_edges), columns=["kinase", "site_id"])

    if edges.shape[1] < 2:
        raise ValueError("Substrate edge table must contain at least two columns (kinase, site_id).")
    names = [str(c).strip().lower() for c in edges.columns]
    k = names.index("kinase") if "kinase" in names else None
    s = next((names.index(c) for c in ("site_id", "substrate_site", "site") if c in names), None)
    if k is None:
        k = 1 if s == 0 else 0
    if s is None:
        s = 1 if k == 0 else 0
    out = edges.iloc[:, [k, s]].copy()
    out.columns = ["kinase", "site_id"]
    for col in out:
        values = out[col].astype("string").str.strip().str.upper()
        if values.isna().any() or values.eq("").any():
            raise ValueError(f"Missing {col} in the substrate edge table.")
        out[col] = values
    return out.drop_duplicates()


def _site_positions(edges: pd.DataFrame, index: pd.Index) -> Dict[str, np.ndarray]:
    """Resolve each kinase's unique substrates once in stable site order."""
    positions = {}
    indices = index.get_indexer(edges["site_id"])
    for kinase, rows in edges.groupby("kinase", sort=True).indices.items():
        matched = indices[rows]
        positions[kinase] = np.sort(matched[matched >= 0])
    return positions


def compute_ksea(
    site_matrix: Union[str, Path, pd.DataFrame],
    substrate_edges: EdgeInput,
    *,
    min_substrates: int = 5,
    dedup: str = "mean",
) -> pd.DataFrame:
    """Compute classical z-score KSEA `(mean_sub - mean_bg) * sqrt(m) / sd_bg` per sample and kinase."""
    if isinstance(min_substrates, bool) or not isinstance(min_substrates, (int, np.integer)) or min_substrates < 1:
        raise ValueError("min_substrates must be >= 1")
    sites_df = _load_site_df(site_matrix, dedup=dedup)
    edges_df = _load_edges_df(substrate_edges)

    positions = _site_positions(edges_df, sites_df.index)
    if not positions:
        return pd.DataFrame(columns=_KSEA_COLUMNS)
    mat = sites_df.to_numpy(dtype=np.float64, na_value=np.nan)
    n_samples = mat.shape[1]
    bg_mean = np.full(n_samples, np.nan)
    bg_sd = np.full(n_samples, np.nan)
    for i, col in enumerate(mat.T):
        bg = col[np.isfinite(col)]
        if bg.size >= max(10, min_substrates):
            bg_mean[i] = bg.mean()
            bg_sd[i] = bg.std(ddof=1)

    # Reductions are per kinase across sites. Missingness and FDR stay sample-specific.
    counts = np.zeros((n_samples, len(positions)), dtype=np.int64)
    means = np.full(counts.shape, np.nan)
    usable_bg = np.isfinite(bg_sd) & (bg_sd > 1e-8)
    for j, indices in enumerate(positions.values()):
        values = mat[indices]
        finite = np.isfinite(values)
        counts[:, j] = finite.sum(axis=0)
        totals = np.sum(values, where=finite, axis=0)
        valid = usable_bg & (counts[:, j] >= min_substrates)
        np.divide(totals, counts[:, j], where=valid, out=means[:, j])

    covered = np.isfinite(means)
    z = np.full_like(means, np.nan)
    np.divide((means - bg_mean[:, None]) * np.sqrt(counts), bg_sd[:, None], where=covered, out=z)
    p = 2.0 * norm.sf(np.abs(z))
    q = np.stack([_bh_fdr(row) for row in p])
    return pd.DataFrame({
        "sample_id": np.repeat(sites_df.columns.astype(str), len(positions)),
        "kinase": np.tile(list(positions), n_samples),
        "n_substrates": counts.ravel(),
        "covered": covered.ravel(),
        "coverage_status": np.where(covered.ravel(), "covered", "uncovered"),
        "substrate_mean": means.ravel(),
        "ksea_z": z.ravel(),
        "p_value": p.ravel(),
        "fdr_q": q.ravel(),
    }, columns=_KSEA_COLUMNS)


def compute_inka(
    site_matrix: Union[str, Path, pd.DataFrame],
    substrate_edges: EdgeInput,
    kinase_site_map: Mapping[str, Sequence[str]],
    *,
    min_substrates: int = 5,
    is_log2: bool = False,
    dedup: str = "mean",
) -> pd.DataFrame:
    """Compute geometric-mean kinase-centric + substrate-centric INKA score (Beekhof et al., 2019).

    When ``is_log2=False`` (default), input values are used directly as non-negative linear
    intensities and negative finite values raise ``ValueError``. Set ``is_log2=True`` to convert
    log2-scale values via ``2 ** clip(x, -20, 20)``.
    """
    if isinstance(min_substrates, bool) or not isinstance(min_substrates, (int, np.integer)) or min_substrates < 1:
        raise ValueError("min_substrates must be >= 1")
    sites_df = _load_site_df(site_matrix, dedup=dedup)
    edges_df = _load_edges_df(substrate_edges)
    kin_to_subs = _site_positions(edges_df, sites_df.index)
    kin_to_own = _site_positions(_load_edges_df(kinase_site_map), sites_df.index)

    raw_mat = sites_df.to_numpy(dtype=np.float64, na_value=np.nan)
    if is_log2:
        # Clipping an infinity would turn a missing site into a measured intensity.
        logs = np.where(np.isfinite(raw_mat), raw_mat, np.nan)
        pos_df = np.exp2(np.clip(logs, -20.0, 20.0))
    else:
        if bool((np.isfinite(raw_mat) & (raw_mat < 0.0)).any()):
            raise ValueError(
                "compute_inka expects linear non-negative intensities when is_log2=False; "
                "pass is_log2=True for log2-transformed phosphosite matrices."
            )
        pos_df = raw_mat
    empty = np.empty(0, dtype=np.intp)
    rows: List[Dict[str, object]] = []

    for s_idx, sample_id in enumerate(sites_df.columns):
        col = pos_df[:, s_idx]
        finite = np.isfinite(col)
        for kinase, indices in kin_to_subs.items():
            sub_idxs = indices[finite[indices]]
            own = kin_to_own.get(kinase, empty)
            kin_idxs = own[finite[own]]
            m = len(sub_idxs)
            covered = m >= min_substrates and len(kin_idxs) >= 1
            if covered:
                sub_sum = float(np.sum(col[sub_idxs]))
                kin_sum = float(np.sum(col[kin_idxs]))
                score = float(np.sqrt(kin_sum) * np.sqrt(sub_sum))
                status = "covered"
            else:
                score = np.nan
                status = "uncovered"
            rows.append(
                {
                    "sample_id": str(sample_id),
                    "kinase": kinase,
                    "n_substrates": m,
                    "n_kinase_sites": len(kin_idxs),
                    "covered": bool(covered),
                    "coverage_status": status,
                    "inka_score": score,
                }
            )
    return pd.DataFrame(rows, columns=_INKA_COLUMNS)
