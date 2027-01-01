"""Provide a memory-cached sparse-plus-low-rank affine fusion implementation of the frozen RNA-to-protein teacher model.

Aligns input gene symbols with Ensembl suffix normalization, precomputes combined local sparse and global low-rank weights with optional GPU CSR execution, and outputs predicted parent-protein abundance offsets. Accelerating this frozen teacher enables rapid, numerically equivalent baseline estimation during training and phosphoproteomic inference."""
from __future__ import annotations

import hashlib
import os
import re
import warnings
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
from typing import Any, Dict, Tuple

import numpy as np
import torch

_PROTEIN_TEACHER_CACHE: Dict[str, Dict[str, Any]] = {}


def _canonical_gene(gene: Any) -> str:
    """Normalize gene identifiers by uppercasing and stripping Ensembl version suffixes."""
    return re.sub(r"^(ENSG\d+)\.\d+$", r"\1", str(gene).strip().upper())


def _build_fused_protein_teacher(bundle_dir: Path) -> Dict[str, Any]:
    """Load V11_BUNDLE arrays and precompute fused sparse + low-rank affine teacher tensors."""
    import scipy.sparse as sp

    fref = dict(np.load(bundle_dir / "F_REFERENCE.npz", allow_pickle=False))
    coord = dict(np.load(bundle_dir / "RNA_COORDINATES.npz", allow_pickle=False))
    teacher_npz = dict(np.load(bundle_dir / "PROTEIN_TEACHER.npz", allow_pickle=False))
    if bool(np.asarray(teacher_npz["calibration_selected"]).item()):
        raise RuntimeError("runtime declares calibration but this schema has no calibration state")

    coord_genes_up = [str(g).strip().upper() for g in coord["genes"]]
    coord_map = {_canonical_gene(g): i for i, g in enumerate(coord["genes"])}
    t_axis = np.array([coord_map.get(_canonical_gene(g), -1) for g in teacher_npz["rna_vocabulary"]], dtype=np.int64)
    gm = t_axis >= 0
    tcols = fref["teacher_columns"].astype(np.int64)
    avail = tcols >= 0
    p_idx = tcols[avail]
    p_means = fref["parent_mean"].astype(np.float64)[avail]

    u_rna = {str(n): i for i, n in enumerate(teacher_npz["rna_study_vocabulary"])}.get("<unknown>", 0)
    u_prot = {str(n): i for i, n in enumerate(teacher_npz["protein_study_vocabulary"])}.get("<unknown>", 0)
    imp_mean = teacher_npz["rna_imputation_mean"].astype(np.float32)
    rna_mu = teacher_npz["rna_study_gene_mean"][u_rna].astype(np.float32)
    rna_sc = teacher_npz["rna_gene_scale"].astype(np.float32)

    w_base = teacher_npz["base_global_weight"][p_idx].astype(np.float64)
    w_sup = teacher_npz["supervised_fusion_weight"][p_idx].astype(np.float64)
    safe_range = teacher_npz["protein_safe_range"][p_idx].astype(np.float64)
    prot_lower = teacher_npz["protein_lower"][p_idx].astype(np.float64)
    base_prot = teacher_npz["protein_study_mean"][u_prot, p_idx].astype(np.float64)

    c_str = (1.0 - w_sup) * (1.0 - w_base) * safe_range
    c_glob = (1.0 - w_sup) * w_base * safe_range
    c_sup = w_sup * safe_range

    has_str = teacher_npz["string_gene_mask"][p_idx].any(axis=1)
    has_sup = teacher_npz["supervised_gene_mask"][p_idx].any(axis=1)
    b_tot = (
        base_prot * safe_range
        + c_str * np.where(has_str, teacher_npz["string_bias"][p_idx], 0.0)
        + c_glob * teacher_npz["global_intercept"][p_idx]
        + c_sup * np.where(has_sup, teacher_npz["supervised_bias"][p_idx], 0.0)
        + prot_lower
        - p_means
    ).astype(np.float32)

    str_mask = teacher_npz["string_gene_mask"][p_idx]
    str_rows, str_cols = np.nonzero(str_mask)
    str_genes = teacher_npz["string_gene_index"][p_idx][str_rows, str_cols]
    str_vals = (teacher_npz["string_weight"][p_idx][str_rows, str_cols].astype(np.float64) * c_str[str_rows]).astype(np.float32)

    sup_mask = teacher_npz["supervised_gene_mask"][p_idx]
    sup_rows, sup_cols = np.nonzero(sup_mask)
    sup_genes = teacher_npz["supervised_gene_index"][p_idx][sup_rows, sup_cols]
    sup_vals = (teacher_npz["supervised_weight"][p_idx][sup_rows, sup_cols].astype(np.float64) * c_sup[sup_rows]).astype(np.float32)

    n_avail = len(p_idx)
    n_vocab = len(teacher_npz["rna_vocabulary"])
    w_loc_coo = sp.coo_matrix(
        (
            np.concatenate([str_vals, sup_vals]),
            (np.concatenate([str_rows, sup_rows]), np.concatenate([str_genes, sup_genes])),
        ),
        shape=(n_avail, n_vocab),
        dtype=np.float32,
    )
    w_loc_csr = w_loc_coo.tocsr()
    w_loc_csc_t = w_loc_coo.T.tocsc()
    a_glob = (teacher_npz["global_axes"] / teacher_npz["global_score_scale"][:, None]).T.astype(np.float32)
    b_glob = (teacher_npz["global_coefficient"][p_idx] * c_glob[:, None]).T.astype(np.float32)

    gpu_pack = None
    gpu_failed = False
    if torch.cuda.is_available() and os.environ.get("SCP_PROTEIN_TEACHER_CPU", "0") != "1":
        dev: Any = "cuda"
        try:
            dev = torch.device("cuda", torch.cuda.current_device())
            gpu_pack = {
                "dev": dev,
                "W_csr": torch.sparse_csr_tensor(
                    torch.from_numpy(w_loc_csr.indptr.astype(np.int64)),
                    torch.from_numpy(w_loc_csr.indices.astype(np.int64)),
                    torch.from_numpy(w_loc_csr.data),
                    size=(n_avail, n_vocab),
                ).to(dev),
                "A": torch.from_numpy(a_glob).to(dev),
                "B": torch.from_numpy(b_glob).to(dev),
                "b": torch.from_numpy(b_tot).to(dev),
                "imp": torch.from_numpy(imp_mean).to(dev),
                "mu": torch.from_numpy(rna_mu).to(dev),
                "sc": torch.from_numpy(rna_sc).to(dev),
            }
        except RuntimeError as exc:
            warnings.warn(
                f"fast_protein_teacher GPU CSR initialization failed on {dev}; falling back to CPU CSC: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            gpu_pack = None
            gpu_failed = True

    return {
        "fref": fref,
        "coord": coord,
        "global_coefficient": teacher_npz["global_coefficient"],
        "coord_genes_up": coord_genes_up,
        "t_axis": t_axis,
        "gm": gm,
        "avail": avail,
        "n_vocab": n_vocab,
        "imp_mean": imp_mean,
        "rna_mu": rna_mu,
        "rna_sc": rna_sc,
        "b_tot": b_tot,
        "W_loc_csc_T": w_loc_csc_t,
        "A_glob": a_glob,
        "B_glob": b_glob,
        "gpu_pack": gpu_pack,
        "gpu_failed": gpu_failed,
        "axis_cache": {},
    }


def _predict_rna_proteins(root: Path, rna_fit_z: np.ndarray, rna_keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Exact affine-fused RNA->protein prediction via frozen V11_BUNDLE teacher (study='<unknown>')."""
    bundle_dir = (
        _scp2000_interm_path(root, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter")
    )
    cache_key = str(bundle_dir.resolve())
    force_cpu = os.environ.get("SCP_PROTEIN_TEACHER_CPU", "0") == "1"
    want_gpu = torch.cuda.is_available() and not force_cpu
    entry = _PROTEIN_TEACHER_CACHE.get(cache_key)
    if entry is None or (
        want_gpu
        and not entry.get("gpu_failed", False)
        and (entry["gpu_pack"] is None or entry["gpu_pack"]["dev"].index != torch.cuda.current_device())
    ):
        entry = _build_fused_protein_teacher(bundle_dir)
        _PROTEIN_TEACHER_CACHE[cache_key] = entry

    fref = entry["fref"]
    coord = entry["coord"]
    t_axis = entry["t_axis"]
    gm = entry["gm"]
    avail = entry["avail"]
    n_vocab = entry["n_vocab"]

    rna_keys_sig = (len(rna_keys), hashlib.sha1("\t".join(str(g) for g in rna_keys).encode("utf-8")).hexdigest())
    axis_hit = entry["axis_cache"].get(rna_keys_sig)
    if axis_hit is None:
        axis_map = {str(g).strip().upper(): i for i, g in enumerate(rna_keys)}
        idx_coord = np.array([axis_map.get(g, -1) for g in entry["coord_genes_up"]], dtype=np.int64)
        active = idx_coord >= 0
        n_coord = len(idx_coord)
        coord_src = np.full(n_coord, -1, dtype=np.int64)
        coord_src[active] = idx_coord[active]
        coord_scale = np.zeros(n_coord, dtype=np.float32)
        coord_scale[active] = coord["scale"][active]
        coord_mean = np.zeros(n_coord, dtype=np.float32)
        coord_mean[active] = coord["mean"][active]
        vocab_src = np.full(n_vocab, -1, dtype=np.int64)
        vocab_src[gm] = coord_src[t_axis[gm]]
        vocab_ok = vocab_src >= 0
        v_ok_idx = np.flatnonzero(vocab_ok).astype(np.int64)
        v_src_ok = vocab_src[vocab_ok].astype(np.int64)
        v_sc_ok = coord_scale[t_axis[vocab_ok]].astype(np.float32)
        v_mn_ok = coord_mean[t_axis[vocab_ok]].astype(np.float32)
        gpu_ax = None
        if not force_cpu and entry["gpu_pack"] is not None:
            dev = entry["gpu_pack"]["dev"]
            gpu_ax = (
                torch.from_numpy(v_ok_idx).to(dev),
                torch.from_numpy(v_src_ok).to(dev),
                torch.from_numpy(v_sc_ok).to(dev),
                torch.from_numpy(v_mn_ok).to(dev),
            )
        axis_hit = (v_ok_idx, v_src_ok, v_sc_ok, v_mn_ok, gpu_ax)
        if len(entry["axis_cache"]) < 16:
            entry["axis_cache"][rna_keys_sig] = axis_hit
    v_ok_idx, v_src_ok, v_sc_ok, v_mn_ok, gpu_ax = axis_hit

    n_rows = len(rna_fit_z)
    pred_all = np.zeros((n_rows, len(fref["parent_names"])), dtype=np.float32)
    smoke_cap = 16 if os.environ.get("EXP_SMOKE") == "1" else n_rows
    n_run = min(smoke_cap, n_rows)

    gpu_pack = None if force_cpu else entry["gpu_pack"]
    if gpu_pack is not None and gpu_ax is None:
        dev = gpu_pack["dev"]
        gpu_ax = (
            torch.from_numpy(v_ok_idx).to(dev),
            torch.from_numpy(v_src_ok).to(dev),
            torch.from_numpy(v_sc_ok).to(dev),
            torch.from_numpy(v_mn_ok).to(dev),
        )
        if rna_keys_sig in entry["axis_cache"]:
            entry["axis_cache"][rna_keys_sig] = (v_ok_idx, v_src_ok, v_sc_ok, v_mn_ok, gpu_ax)
    if gpu_pack is not None and gpu_ax is not None and n_run >= 1:
        dev = gpu_pack["dev"]
        v_ok_t, v_src_t, v_sc_t, v_mn_t = gpu_ax
        imp_ok = gpu_pack["imp"].index_select(0, v_ok_t).unsqueeze(0)
        with torch.no_grad():
            for row_start in range(0, n_run, 2048):
                row_stop = min(row_start + 2048, n_run)
                rna_chunk_t = torch.from_numpy(
                    np.ascontiguousarray(rna_fit_z[row_start:row_stop], dtype=np.float32)
                ).to(dev, non_blocking=True)
                aligned = gpu_pack["imp"].unsqueeze(0).expand(row_stop - row_start, -1).clone()
                vals = rna_chunk_t.index_select(1, v_src_t) * v_sc_t + v_mn_t
                vals = torch.where(torch.isfinite(vals), vals, imp_ok)
                aligned.index_copy_(1, v_ok_t, vals)
                standardized = (aligned - gpu_pack["mu"]) / gpu_pack["sc"]
                loc = torch.sparse.mm(gpu_pack["W_csr"], standardized.T).T
                glob = (standardized @ gpu_pack["A"]) @ gpu_pack["B"]
                pred_all[row_start:row_stop, avail] = (loc + glob + gpu_pack["b"]).cpu().numpy()
        return pred_all, entry["global_coefficient"], fref

    imp_mean = entry["imp_mean"]
    rna_mu = entry["rna_mu"]
    rna_sc = entry["rna_sc"]
    w_loc_csc_t = entry["W_loc_csc_T"]
    a_glob = entry["A_glob"]
    b_glob = entry["B_glob"]
    b_tot = entry["b_tot"]
    for row_start in range(0, n_run, 1024):
        row_stop = min(row_start + 1024, n_run)
        batch_size = row_stop - row_start
        aligned_np = np.broadcast_to(imp_mean[None, :], (batch_size, n_vocab)).copy()
        vals_np = rna_fit_z[row_start:row_stop, v_src_ok] * v_sc_ok + v_mn_ok
        finite_mask = np.isfinite(vals_np)
        if not finite_mask.all():
            vals_np = np.where(finite_mask, vals_np, imp_mean[v_ok_idx][None, :])
        aligned_np[:, v_ok_idx] = vals_np
        standardized_np = (aligned_np - rna_mu[None, :]) / rna_sc[None, :]
        pred_all[row_start:row_stop, avail] = (
            (standardized_np @ w_loc_csc_t) + (standardized_np @ a_glob) @ b_glob + b_tot[None, :]
        )
    return pred_all, entry["global_coefficient"], fref
