"""Inspect, safely load, and execute the frozen three-seed SCP2000 ensemble for end-to-end RNA-to-phosphoproteome inference.

Combines safe checkpoint deserialization, reference gene mapping, fused protein priors, holoenzyme and ligand-receptor signaling features, and out-of-distribution gating to decompose site phosphorylation into parent abundance and dynamic components alongside enzyme activities and substrate-based KSEA scores."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import pickle
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from shared_program.curriculum import ParentBucketPack, bounded_residual
from shared_program.phase22_post_backbone import (
    predict_named_enzyme_bypass,
    transform_neural_hidden,
)

from .architecture import (
    BatchedSharedProgram,
    build_model_from_seed_entry,
    infer_model_dims_from_seed_entry,
)
from .bundle import (
    DEFAULT_BUNDLE_SHA256,
    get_expected_assets_sha256,
    resolve_assets_path,
    resolve_bundle_path,
    verify_bundle_sha256,
)
from .calibration import BundleCalibrationParams, configure_deterministic_float32
from ._matrix import read_sample_matrix
from .preprocessing import _align_expression, _normalize_array, _require_reference
from .ksea import EdgeInput, compute_ksea
from .manifest import load_model_manifest

EXPECTED_CORE_SITES = 33_101
EXPECTED_BUNDLE_SIZE_BYTES = 1_386_994_371

_HOLOENZYME: Dict[str, Tuple[List[List[str]], List[str]]] = {
    "CDK4_6": ([["CCND1", "CCND2", "CCND3"], ["CDK4", "CDK6"]], ["CDKN2A", "CDKN2B", "CDKN2C", "CDKN2D", "CDKN1B"]),
    "CDK2": ([["CCNE1", "CCNE2", "CCNA2"], ["CDK2"]], ["CDKN1A", "CDKN1B", "CDKN1C"]),
    "CDK1": ([["CCNB1", "CCNB2", "CCNA2"], ["CDK1"]], ["CDKN1A", "CDKN1B", "WEE1", "PKMYT1"]),
    "PKA": ([["PRKACA", "PRKACB"]], ["PRKAR1A", "PRKAR1B", "PRKAR2A", "PRKAR2B", "PKIA"]),
    "mTORC1": ([["MTOR"], ["RPTOR"], ["MLST8"], ["RHEB"]], ["DEPTOR", "TSC1", "TSC2", "AKT1S1"]),
    "mTORC2": ([["MTOR"], ["RICTOR"], ["MAPKAP1"], ["MLST8"]], ["DEPTOR"]),
    "PP1": ([["PPP1CA", "PPP1CB", "PPP1CC"]], ["PPP1R1A", "PPP1R1B", "PPP1R2", "PPP1R8", "PPP1R14A"]),
    "PP2A": ([["PPP2CA", "PPP2CB"], ["PPP2R1A", "PPP2R1B"]], ["SET", "CIP2A", "ARPP19", "ENSA", "PPP2R4"]),
    "AMPK": ([["PRKAA1", "PRKAA2"], ["PRKAB1", "PRKAB2"], ["PRKAG1", "PRKAG2", "PRKAG3"]], []),
    "CK2": ([["CSNK2A1", "CSNK2A2"], ["CSNK2B"]], []),
    "PI3K": ([["PIK3CA", "PIK3CB", "PIK3CD"], ["PIK3R1", "PIK3R2", "PIK3R3"]], ["PTEN", "INPP4B", "INPPL1"]),
    "AURKA": ([["AURKA"], ["TPX2"]], []),
    "PLK1": ([["PLK1"], ["BORA"]], []),
    "CaMKII": ([["CAMK2A", "CAMK2B", "CAMK2D", "CAMK2G"], ["CALM1", "CALM2", "CALM3"]], []),
    "PKC": ([["PRKCA", "PRKCB", "PRKCD", "PRKCE"]], ["DGKA", "DGKZ"]),
    "ERK": ([["MAPK1", "MAPK3"], ["MAP2K1", "MAP2K2"]], ["DUSP1", "DUSP4", "DUSP5", "DUSP6"]),
    "p38": ([["MAPK14", "MAPK11"], ["MAP2K3", "MAP2K6"]], ["DUSP1", "DUSP10"]),
    "JNK": ([["MAPK8", "MAPK9"], ["MAP2K4", "MAP2K7"]], ["DUSP10", "DUSP16"]),
}

_LIGAND_RECEPTOR: Dict[str, List[str]] = {
    "EGFR": ["EGF", "TGFA", "AREG", "EREG", "HBEGF", "BTC", "EPGN"],
    "ERBB2": ["NRG1", "NRG2"],
    "ERBB3": ["NRG1", "NRG2"],
    "ERBB4": ["NRG1", "NRG2", "NRG3", "NRG4", "BTC", "HBEGF"],
    "MET": ["HGF"],
    "KDR": ["VEGFA", "VEGFC", "VEGFD"],
    "FLT1": ["VEGFA", "VEGFB", "PGF"],
    "FGFR1": ["FGF1", "FGF2", "FGF8"],
    "FGFR2": ["FGF1", "FGF7", "FGF10"],
    "FGFR3": ["FGF1", "FGF2", "FGF9", "FGF18"],
    "PDGFRA": ["PDGFA", "PDGFB", "PDGFC"],
    "PDGFRB": ["PDGFB", "PDGFD"],
    "IGF1R": ["IGF1", "IGF2"],
    "INSR": ["INS", "IGF2"],
    "AXL": ["GAS6"],
    "MERTK": ["GAS6", "PROS1"],
    "KIT": ["KITLG"],
    "RET": ["GDNF", "NRTN", "ARTN"],
    "NTRK1": ["NGF"],
    "NTRK2": ["BDNF", "NTF4"],
    "CSF1R": ["CSF1", "IL34"],
    "EPHA2": ["EFNA1", "EFNA3", "EFNA4"],
    "TGFBR2": ["TGFB1", "TGFB2", "TGFB3"],
    "ACVR1B": ["INHBA", "INHBB"],
    "BMPR1A": ["BMP2", "BMP4", "BMP7"],
    "IL6ST": ["IL6", "OSM", "LIF", "IL11"],
    "IFNGR1": ["IFNG"],
    "IFNAR1": ["IFNA1", "IFNB1"],
    "TNFRSF1A": ["TNF", "LTA"],
    "IL1R1": ["IL1A", "IL1B"],
    "CXCR4": ["CXCL12"],
    "NOTCH1": ["DLL1", "DLL4", "JAG1", "JAG2"],
}


@dataclass(frozen=True)
class PredictionOutput:
    """End-to-end SCP2000 inference outputs (`Y_total = F + D`, 422 enzyme activities, and KSEA)."""

    sites: pd.DataFrame
    f_parent: pd.DataFrame
    d_dynamic: pd.DataFrame
    d_shared: pd.DataFrame
    f0_baseline: pd.DataFrame
    enzymes: pd.DataFrame
    pathway_enzymes: pd.DataFrame
    ksea: pd.DataFrame
    rna_fit_z: pd.DataFrame
    audit: Dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        mapping = {
            "Y": self.sites,
            "Y_total": self.sites,
            "sites": self.sites,
            "F": self.f_parent,
            "F_parent": self.f_parent,
            "D": self.d_dynamic,
            "D_dynamic": self.d_dynamic,
            "D_shared": self.d_shared,
            "F0": self.f0_baseline,
            "E": self.enzymes,
            "K_direct": self.enzymes,
            "enzymes": self.enzymes,
            "P_pathway": self.pathway_enzymes,
            "ksea": self.ksea,
            "rna_fit_z": self.rna_fit_z,
            "audit": self.audit,
        }
        if key in mapping:
            return mapping[key]
        raise KeyError(key)


def _numpy_safe_globals() -> List[Any]:
    """Allowlist minimal NumPy container globals required to deserialize frozen bundles safely."""
    safe: List[Any] = [np.ndarray, np.dtype]
    for mod_name in ("numpy._core.multiarray", "numpy.core.multiarray"):
        try:
            mod = __import__(mod_name, fromlist=["_reconstruct", "scalar"])
            for attr in ("_reconstruct", "scalar"):
                obj = getattr(mod, attr, None)
                if obj is not None and obj not in safe:
                    safe.append(obj)
        except Exception:
            pass
    dtypes_mod = getattr(np, "dtypes", None)
    if dtypes_mod is not None:
        for attr in dir(dtypes_mod):
            if attr.endswith("DType"):
                obj = getattr(dtypes_mod, attr, None)
                if obj is not None and obj not in safe:
                    safe.append(obj)
    for scalar_name in ("bool_", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float16", "float32", "float64", "str_", "bytes_"):
        obj = getattr(np, scalar_name, None)
        if obj is not None and obj not in safe:
            safe.append(obj)
    return safe


def _safe_torch_load(path: Union[str, Path], *, map_location: Union[str, torch.device] = "cpu") -> Any:
    """Load a PyTorch checkpoint with ``weights_only=True`` and an explicit NumPy safe-globals allowlist."""
    if hasattr(torch, "serialization") and hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(_numpy_safe_globals()):
            return torch.load(path, map_location=map_location, weights_only=True)
    if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals(_numpy_safe_globals())
        return torch.load(path, map_location=map_location, weights_only=True)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        raise RuntimeError(
            f"Safe weights_only load of {path} failed on PyTorch {torch.__version__} "
            "(missing `torch.serialization.safe_globals` to allowlist NumPy containers safely). "
            "Upgrade to PyTorch >= 2.4."
        ) from exc


def _summarize_field(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, torch.Tensor):
        return {"type": "Tensor", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.ndarray):
        return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, Mapping):
        return {"type": "mapping", "num_keys": len(value)}
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "length": len(value)}
    return {"type": type(value).__name__}


def inspect_frozen_ensemble_bundle(
    bundle_path: Union[str, Path],
    *,
    expected_sha256: Optional[str] = None,
    verify_checksum: bool = True,
    verify_strict_load: bool = True,
) -> Dict[str, Any]:
    """Summarize checkpoint metadata and verify strict parameter loading."""
    path = Path(bundle_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    size_bytes = int(path.stat().st_size)
    sha256_hex: Optional[str] = None
    if verify_checksum:
        sha256_hex = verify_bundle_sha256(path, expected_sha256=expected_sha256)

    payload = _safe_torch_load(path, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise TypeError(f"Expected dict checkpoint payload, got {type(payload).__name__}")

    seeds_raw = payload.get("seeds")
    if not isinstance(seeds_raw, (list, tuple)) or not seeds_raw:
        raise ValueError("Checkpoint payload missing 'seeds' list.")

    seed_summaries = []
    all_strict_ok = True
    for idx, entry in enumerate(seeds_raw):
        state_dict = entry.get("model_state_dict", {})
        n_params = sum(int(t.numel()) for t in state_dict.values() if isinstance(t, torch.Tensor))
        dims = infer_model_dims_from_seed_entry(entry)
        strict_ok: Optional[bool] = None
        if verify_strict_load:
            model = build_model_from_seed_entry(entry, device="cpu")
            incompat = model.load_state_dict(state_dict, strict=True)
            model_keys = set(model.state_dict().keys())
            ckpt_keys = set(state_dict.keys())
            allowed_runtime_buffers = {"prot_post_head.emb_mean", "prot_post_head.fit_col_mean"}
            strict_ok = (
                len(incompat.missing_keys) == 0
                and len(incompat.unexpected_keys) == 0
                and ckpt_keys.issubset(model_keys)
                and (model_keys - ckpt_keys).issubset(allowed_runtime_buffers)
            )
            all_strict_ok = all_strict_ok and strict_ok
        seed_summaries.append({
            "seed_number": int(entry.get("seed_number", idx + 1)),
            "state_tensors": len(state_dict),
            "parameter_count": n_params,
            "dims": dims,
            "strict_load_ok": strict_ok,
            "delta_w": _summarize_field(entry.get("delta_w")),
            "gate_vec": _summarize_field(entry.get("gate_vec")),
        })

    return {
        "bundle_path": str(path),
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
        "num_seeds": len(seed_summaries),
        "strict_load_ok": all_strict_ok if verify_strict_load else None,
        "seeds": seed_summaries,
    }


def load_frozen_ensemble(
    bundle_path: Union[str, Path],
    *,
    expected_sha256: Optional[str] = None,
    verify_checksum: bool = True,
    device: Union[str, torch.device] = "cpu",
) -> List[BatchedSharedProgram]:
    """Load all three frozen ensemble models with strict=True weight verification."""
    configure_deterministic_float32()
    path = Path(bundle_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if verify_checksum:
        verify_bundle_sha256(path, expected_sha256=expected_sha256)

    payload = _safe_torch_load(path, map_location="cpu")
    seeds_raw = payload.get("seeds") if isinstance(payload, Mapping) else None
    if not isinstance(seeds_raw, (list, tuple)) or not seeds_raw:
        raise ValueError("Checkpoint payload missing 'seeds' list.")
    return [build_model_from_seed_entry(entry, device=device) for entry in seeds_raw]


def _map_input_df_to_fit_z(
    df_genes_by_samples: pd.DataFrame,
    assets: Mapping[str, np.ndarray],
    *,
    input_kind: str = "tpm",
    within_cohort_center: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    ref = _require_reference(assets, None, False)
    mapped, genes, n_matched = _align_expression(df_genes_by_samples, ref)
    ik = input_kind.strip().lower()
    if ik == "fit_z":
        rna_z = np.nan_to_num(mapped, nan=0.0)
    else:
        if ref["fit_gene_mean"] is None or ref["fit_gene_sd"] is None:
            raise ValueError("Prediction requires both fit_gene_mean and fit_gene_sd.")
        rna_z = _normalize_array(mapped, ref, input_kind=ik)
    if within_cohort_center and len(rna_z) >= 2:
        rna_z = (rna_z - rna_z.mean(axis=0, keepdims=True)).astype(np.float32)
    return rna_z, {
        "n_samples": len(rna_z),
        "genes_matched": n_matched,
        "gene_hit_rate": round(n_matched / len(genes), 4),
        "finite_entry_rate": round(float(np.mean(np.isfinite(mapped))), 4),
        "input_kind": ik,
        "fit_z_mean": round(float(np.mean(rna_z)), 4),
        "fit_z_std": round(float(np.std(rna_z)), 4),
        "fit_z_gt6sd_rate": round(float(np.mean(np.abs(rna_z) > 6.0)), 5),
    }


def _predict_fused_proteins(rna_z: np.ndarray, assets: Mapping[str, np.ndarray]) -> np.ndarray:
    n_rows = len(rna_z)
    n_parents = int(np.asarray(assets["pt_n_parents"]).item())
    n_vocab = int(np.asarray(assets["pt_n_vocab"]).item())
    avail = assets["pt_avail"].astype(bool)
    v_ok_idx = assets["pt_v_ok_idx"].astype(np.int64)
    v_src_ok = assets["pt_v_src_ok"].astype(np.int64)
    v_sc_ok = assets["pt_v_sc_ok"].astype(np.float32)
    v_mn_ok = assets["pt_v_mn_ok"].astype(np.float32)
    imp_mean = assets["pt_imp_mean"].astype(np.float32)
    rna_mu = assets["pt_rna_mu"].astype(np.float32)
    rna_sc = assets["pt_rna_sc"].astype(np.float32)
    W_csc = sp.csc_matrix(
        (
            assets["pt_W_data"].astype(np.float32),
            assets["pt_W_indices"].astype(np.int32),
            assets["pt_W_indptr"].astype(np.int32),
        ),
        shape=(n_vocab, int(avail.sum())),
        dtype=np.float32,
    )
    A_glob = assets["pt_A_glob"].astype(np.float32)
    B_glob = assets["pt_B_glob"].astype(np.float32)
    b_tot = assets["pt_b_tot"].astype(np.float32)

    pred_all = np.zeros((n_rows, n_parents), dtype=np.float32)
    for s0 in range(0, n_rows, 1024):
        s1 = min(s0 + 1024, n_rows)
        bs = s1 - s0
        aln = np.broadcast_to(imp_mean[None, :], (bs, n_vocab)).copy()
        vals = rna_z[s0:s1, v_src_ok] * v_sc_ok + v_mn_ok
        fin = np.isfinite(vals)
        if not fin.all():
            vals = np.where(fin, vals, imp_mean[v_ok_idx][None, :])
        aln[:, v_ok_idx] = vals
        tr = (aln - rna_mu[None, :]) / rna_sc[None, :]
        pred_all[s0:s1, avail] = (tr @ W_csc) + (tr @ A_glob) @ B_glob + b_tot[None, :]
    return pred_all


def _build_priors_and_dp_standalone(
    rna_z: np.ndarray,
    raw_dp: np.ndarray,
    gids: np.ndarray,
    assets: Mapping[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    dp_global = assets["dp_global"].astype(np.float32)
    dp_c = np.empty_like(raw_dp)
    for g in np.unique(gids):
        sel = gids == g
        mu = raw_dp[sel].mean(axis=0, keepdims=True) if int(sel.sum()) >= 2 else dp_global[None, :]
        dp_c[sel] = raw_dp[sel] - mu

    # 1. CORUM subunit stoichiometry proxies
    corum_offsets = assets["corum_offsets"].astype(np.int32)
    corum_cols = assets["corum_cols"].astype(np.int32)
    corum_has_copy = assets["corum_has_copy"].astype(np.uint8)
    corum_copy_offsets = assets["corum_copy_offsets"].astype(np.int32)
    corum_copy_vals = assets["corum_copy_vals"].astype(np.float32)
    c_gmean = assets["corum_gene_mean"].astype(np.float32)
    c_gscale = assets["corum_gene_scale"].astype(np.float32)

    n_cx = len(corum_has_copy)
    corum_ext = np.empty((len(rna_z), 2 * n_cx), dtype=np.float32)
    for c_i in range(n_cx):
        c0, c1 = int(corum_offsets[c_i]), int(corum_offsets[c_i + 1])
        cols = corum_cols[c0:c1]
        member_rna = rna_z[:, cols]
        if corum_has_copy[c_i]:
            k0, k1 = int(corum_copy_offsets[c_i]), int(corum_copy_offsets[c_i + 1])
            copies = corum_copy_vals[k0:k1].astype(np.float64)
            log_rna = member_rna.astype(np.float64) * c_gscale[cols] + c_gmean[cols]
            linear = np.maximum(np.exp2(log_rna) - 1.0, 0.0)
            member_rna = np.log2(1.0 + linear / copies)
        low = member_rna.min(axis=1)
        high = member_rna.max(axis=1)
        corum_ext[:, 2 * c_i] = low
        corum_ext[:, 2 * c_i + 1] = high - low

    # 2. Pathway features: holoenzyme (18) + ligand-receptor (32) + DoRothEA TF footprint (255)
    vocab = assets["vocab"].astype(str)
    gene_idx = {str(g): i for i, g in enumerate(vocab)}
    holo_cols: List[np.ndarray] = []
    for _, (groups, inhibitors) in _HOLOENZYME.items():
        parts = [[gene_idx[g] for g in grp if g in gene_idx] for grp in groups]
        if any(not p for p in parts):
            continue
        act = np.min(np.stack([rna_z[:, p].max(axis=1) for p in parts], axis=1), axis=1)
        inh = [gene_idx[g] for g in inhibitors if g in gene_idx]
        holo_cols.append((act - (rna_z[:, inh].max(axis=1) if inh else 0.0)).astype(np.float32))

    lr_cols: List[np.ndarray] = []
    for rec, ligands in _LIGAND_RECEPTOR.items():
        r_c = [gene_idx[g] for g in (rec,) if g in gene_idx]
        l_c = [gene_idx[g] for g in ligands if g in gene_idx]
        if r_c and l_c:
            lr_cols.append((rna_z[:, r_c[0]] + rna_z[:, l_c].mean(axis=1)).astype(np.float32))

    tf_ext = (rna_z.astype(np.float64) @ assets["tf_W"].astype(np.float64)).astype(np.float32)
    pw_ext = np.hstack([
        np.stack(holo_cols, axis=1),
        np.stack(lr_cols, axis=1),
        tf_ext,
    ]).astype(np.float32)

    # 3. Protein teacher low-rank projection (192)
    dp_proj_ext = (raw_dp @ assets["v_dp"].astype(np.float32)).astype(np.float32)

    def _apply(arr: np.ndarray, mu: np.ndarray, sd: np.ndarray, scale: float) -> np.ndarray:
        c = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return ((c - mu.astype(np.float32)) / sd.astype(np.float32) * scale).astype(np.float32)

    priors = np.hstack([
        _apply(pw_ext, assets["pw_mu"], assets["pw_sd"], 1.0),
        _apply(corum_ext, assets["co_mu"], assets["co_sd"], 0.8),
        _apply(dp_proj_ext, assets["dp_mu"], assets["dp_sd"], 1.2),
    ]).astype(np.float32)
    return priors, dp_c.astype(np.float32)


_OOD_GID_BASE = 256
_OOD_GID_LIMIT = 950
_OOD_GID_CHUNK = _OOD_GID_LIMIT - _OOD_GID_BASE  # 694


def _compute_ood_gate(
    rna_z: np.ndarray,
    cohort_mode: str,
    ood_state: Mapping[str, Any],
) -> np.ndarray:
    """Evaluate `compute_pure_fit_lineage_ood_gate` using valid external-clinical gids in `[256, 950)`."""
    from shared_program.phase24_sc_drug_and_rtk import compute_pure_fit_lineage_ood_gate

    n_rows = int(rna_z.shape[0])
    if n_rows == 0:
        return np.ones((0, 1), dtype=np.float32)

    if cohort_mode == "independent":
        parts: List[np.ndarray] = []
        for start in range(0, n_rows, _OOD_GID_CHUNK):
            stop = min(start + _OOD_GID_CHUNK, n_rows)
            ood_gids = _OOD_GID_BASE + np.arange(stop - start, dtype=np.int64)
            parts.append(compute_pure_fit_lineage_ood_gate(rna_z[start:stop], ood_gids, ood_state))
        return np.concatenate(parts, axis=0).astype(np.float32)[:, None]

    ood_gids = np.full((n_rows,), _OOD_GID_BASE, dtype=np.int64)
    return compute_pure_fit_lineage_ood_gate(
        rna_z, ood_gids, ood_state, independent_samples=False
    ).astype(np.float32)[:, None]


@torch.no_grad()
def predict_from_tpm(
    tpm_matrix: Union[str, Path, pd.DataFrame],
    *,
    bundle_path: Optional[Union[str, Path]] = None,
    assets_path: Optional[Union[str, Path]] = None,
    expected_sha256: Optional[str] = None,
    expected_assets_sha256: Optional[str] = None,
    verify_checksum: bool = True,
    input_kind: str = "tpm",
    cohort_mode: str = "independent",
    within_cohort_center: bool = False,
    site_id_format: str = "uniprot",
    substrate_edges: Optional[EdgeInput] = None,
    min_substrates: int = 5,
    batch_size: int = 256,
    film_chunk: int = 0,
    device: Union[str, torch.device] = "cpu",
) -> PredictionOutput:
    """Run end-to-end 3-seed frozen SCP2000 ensemble inference from an RNA expression matrix (`genes x samples`).

    Requires only `scp2000_frozen_ensemble.pt` and `scp2000_inference_assets.npz` (zero raw training
    cohorts or server intermediates). By default (`cohort_mode='independent'`, `within_cohort_center=False`),
    each sample uses the frozen reference. Small numerical differences may arise from batched float32 operations.
    """
    for name, value, minimum in (("batch_size", batch_size, 1), ("film_chunk", film_chunk, 0),
                                 ("min_substrates", min_substrates, 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    cohort_mode_key = cohort_mode.strip().lower()
    if cohort_mode_key not in ("independent", "shared_cohort", "cohort", "unseen_cohort"):
        raise ValueError(f"Unsupported cohort_mode '{cohort_mode}'; expected 'independent' or 'shared_cohort'.")
    site_format_key = site_id_format.strip().lower()
    if site_format_key not in ("uniprot", "uniprot_site", "gene", "gene_site", "hgnc"):
        raise ValueError(f"Unsupported site_id_format '{site_id_format}'; expected 'uniprot' or 'gene'.")
    configure_deterministic_float32()
    resolved_bundle = resolve_bundle_path(bundle_path).expanduser().resolve()
    if not resolved_bundle.is_file():
        raise FileNotFoundError(
            f"SCP2000 checkpoint not found: {resolved_bundle}. "
            "Download `scp2000_frozen_ensemble.pt` from https://huggingface.co/HuTaoqiqi/SCP2000 "
            "into `weights/` or pass `bundle_path=...` / `SCP2000_BUNDLE_PATH`."
        )
    resolved_assets = resolve_assets_path(assets_path, bundle_path=resolved_bundle).expanduser().resolve()
    if not resolved_assets.is_file():
        raise FileNotFoundError(
            f"SCP2000 companion inference assets not found: {resolved_assets}. "
            "Download `scp2000_inference_assets.npz` from https://huggingface.co/HuTaoqiqi/SCP2000 "
            "alongside `scp2000_frozen_ensemble.pt` or pass `assets_path=...` / `SCP2000_ASSETS_PATH`."
        )

    bundle_sha256_verified: Optional[str] = None
    assets_sha256_verified: Optional[str] = None
    if verify_checksum:
        bundle_sha256_verified = verify_bundle_sha256(resolved_bundle, expected_sha256=expected_sha256)
        canonical_bundle_sha = DEFAULT_BUNDLE_SHA256.lower()
        try:
            manifest_ckpt = load_model_manifest().get("checkpoint")
            if isinstance(manifest_ckpt, Mapping) and str(manifest_ckpt.get("sha256", "")).strip():
                canonical_bundle_sha = str(manifest_ckpt["sha256"]).strip().lower()
        except FileNotFoundError:
            pass
        has_explicit_assets_sha = (
            expected_assets_sha256 is not None
            or bool(os.environ.get("SCP2000_ASSETS_SHA256", "").strip())
            or bool(os.environ.get("SCP2000_MANIFEST_PATH", "").strip())
        )
        if has_explicit_assets_sha or bundle_sha256_verified == canonical_bundle_sha:
            exp_assets_sha = get_expected_assets_sha256(expected_assets_sha256)
            assets_sha256_verified = verify_bundle_sha256(resolved_assets, expected_sha256=exp_assets_sha)

    df_in = read_sample_matrix(tpm_matrix)

    with np.load(resolved_assets, allow_pickle=False) as assets_npz:
        assets: Dict[str, np.ndarray] = {k: assets_npz[k] for k in assets_npz.files}

    rna_z, audit = _map_input_df_to_fit_z(
        df_in,
        assets,
        input_kind=input_kind,
        within_cohort_center=within_cohort_center,
    )
    n_rows = len(rna_z)
    if cohort_mode_key == "independent":
        group_ids = np.arange(2001, 2001 + n_rows, dtype=np.int64)
    else:
        group_ids = np.full((n_rows,), 2001, dtype=np.int64)

    raw_dp = _predict_fused_proteins(rna_z, assets)
    f0_all = (
        assets["F_mean"].astype(np.float32)[None, :]
        + assets["F_beta"].astype(np.float32)[None, :] * raw_dp[:, assets["site_parent_index"].astype(np.int64)]
    ).astype(np.float32)
    priors, dp = _build_priors_and_dp_standalone(rna_z, raw_dp, group_ids, assets)

    torch_device = torch.device(device if (str(device) == "cpu" or torch.cuda.is_available()) else "cpu")
    bundle_payload = _safe_torch_load(resolved_bundle, map_location="cpu")
    enzyme_names = [
        str(x)
        for x in (bundle_payload.get("kinase_names") or bundle_payload.get("enzyme_names_422") or assets["enzyme_names_422"])
    ]
    alpha_ext_top = float(bundle_payload.get("alpha_ext_fit_loso", 1.0))
    alpha_dw_top = float(bundle_payload.get("alpha_dw_ext_for_d", 0.25))
    seed_entries = list(bundle_payload.get("seeds", []))
    if not seed_entries:
        raise ValueError("Checkpoint bundle contains zero seed entries.")

    cond_pack = ParentBucketPack(
        torch.from_numpy(assets["cond_parent_ids"].astype(np.int64)),
        assets["cond_geometry_pairs"].astype(np.int64),
        assets["cond_geometry_distances"].astype(np.float32),
    ).to(torch_device)
    cond_pos_t = torch.from_numpy(assets["cond_pos"].astype(np.int64)).to(torch_device)
    sc_idx_t = torch.from_numpy(assets["sc_idx"].astype(np.int64)).to(torch_device)
    scored_pids = torch.from_numpy(assets["scored_pids"].astype(np.int64)).to(torch_device)

    n_sites = len(assets["scored_site_keys"])
    n_seeds = len(seed_entries)
    f_acc = np.zeros((n_rows, n_sites), dtype=np.float32)
    dsh_acc = np.zeros((n_rows, n_sites), dtype=np.float32)
    d_acc = np.zeros((n_rows, n_sites), dtype=np.float32)
    y_acc = np.zeros((n_rows, n_sites), dtype=np.float32)
    e_acc = np.zeros((n_rows, len(enzyme_names)), dtype=np.float32)
    pathway_acc = np.zeros((n_rows, len(enzyme_names)), dtype=np.float32)
    cal = BundleCalibrationParams()
    has_ext_rows = n_rows > 0 and bool((group_ids >= 256).any())
    scored_tiers_arr = assets.get("scored_tiers")
    site_ext_gate_applied = False
    ood_gate_applied = False
    ood_gate_mins: List[float] = []
    ood_gate_maxs: List[float] = []
    ood_gate_means: List[float] = []
    m_var_means: List[float] = []

    if film_chunk == 0:
        if torch_device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(torch_device).total_memory / (1024 ** 3)
            eff_film_chunk = 32 if vram_gb >= 40.0 else (12 if vram_gb >= 20.0 else 4)
        else:
            eff_film_chunk = 4
    else:
        eff_film_chunk = int(film_chunk)

    rna_t = torch.from_numpy(rna_z).to(torch_device)
    priors_t = torch.from_numpy(priors).to(torch_device)
    group_ids_t = torch.from_numpy(group_ids).to(torch_device)
    dp_t_all = torch.from_numpy(dp).to(torch_device)

    for seed_idx, seed_entry in enumerate(seed_entries):
        model = build_model_from_seed_entry(seed_entry, device=torch_device)
        seed_prefix = f"seed{seed_idx}_"
        global_h_anchor = torch.from_numpy(assets[f"{seed_prefix}global_h_anchor"].astype(np.float32)).to(torch_device)
        global_w_anchor = torch.from_numpy(assets[f"{seed_prefix}global_w_anchor"].astype(np.float32)).to(torch_device)
        lin_ref_mean = torch.from_numpy(assets[f"{seed_prefix}lin_ref_mean"].astype(np.float32)).to(torch_device)
        static_sc = torch.from_numpy(assets[f"{seed_prefix}static_sc"].astype(np.float32)).to(torch_device)
        alpha_sc = torch.from_numpy(assets[f"{seed_prefix}alpha_sc"].astype(np.float32)).to(torch_device)
        beta_raw = assets[f"{seed_prefix}beta_p_sc"].astype(np.float32)
        beta_p_sc = torch.from_numpy(beta_raw).to(torch_device) if beta_raw.size > 0 else None
        res_site_sc = torch.from_numpy(assets[f"{seed_prefix}res_site_sc"].astype(np.float32)).to(torch_device)
        shallow_c = torch.from_numpy(assets[f"{seed_prefix}shallow_c"].astype(np.float32)).to(torch_device)
        base_cond_sc = torch.from_numpy(assets[f"{seed_prefix}base_cond_sc"].astype(np.float32)).to(torch_device)

        eff_priors_t = model.augment_priors(rna_t, priors_t)
        encoder = model.sample_encoder
        pre_norm_h = encoder._forward_pre_norm(rna_t, eff_priors_t, apply_dropout=False)

        max_group_id = int(group_ids_t.max().item()) + 1
        h_anchors = global_h_anchor.expand(max_group_id, -1).clone()
        q_sum = pre_norm_h.new_zeros((max_group_id, encoder.condition_dim))
        q_cnt = pre_norm_h.new_zeros((max_group_id, 1))
        q_sum.index_add_(0, group_ids_t, pre_norm_h)
        q_cnt.index_add_(0, group_ids_t, pre_norm_h.new_ones((pre_norm_h.shape[0], 1)))
        unseen_multi = q_cnt >= 2
        eb_weight = q_cnt / (q_cnt + 8.0)
        q_mean = q_sum / q_cnt.clamp_min(1.0)
        h_anchors = torch.where(unseen_multi, eb_weight * q_mean + (1.0 - eb_weight) * global_h_anchor, h_anchors)

        h_within = pre_norm_h - h_anchors.index_select(0, group_ids_t)
        nonzero_mask = h_within.abs().max(dim=-1, keepdim=True).values > 1e-7
        emb = torch.where(nonzero_mask, encoder.out_norm(h_within), torch.zeros_like(h_within))
        delta_c = torch.where(nonzero_mask, emb - global_w_anchor, torch.zeros_like(emb))

        u_steady = model.steady_program(emb)
        du_cond = model.condition_program(delta_c)
        d_acute_sites_all = None
        if model.acute_feedback_head is not None:
            du_acute, d_acute_sites_all = model.acute_feedback_head.forward_du_and_site_delta(rna_t, group_ids_t, sc_idx_t)
            du_cond = du_cond + du_acute

        if model.lineage_encoder is not None:
            lineage_enc = model.lineage_encoder
            if not bool(lineage_enc.ready.item()):
                c_film = rna_t.new_zeros((n_rows, lineage_enc.out_dim))
            else:
                c_film = (lineage_enc._encode_uncentered(rna_t, eff_priors_t, deterministic=True) - lin_ref_mean).to(rna_t.dtype)
        else:
            c_film = delta_c

        samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))

        has_prot_post = model.prot_post_head is not None and beta_p_sc is not None and bool(model.prot_post_head.ready.item())
        dp_post_par_all = None
        if has_prot_post:
            rna_for_prot = rna_t
            if n_rows >= 2:
                rna_for_prot = rna_t.clone()
                for ug in torch.unique(group_ids_t).tolist():
                    sel_u = group_ids_t == int(ug)
                    group_size = int(sel_u.sum().item())
                    if group_size >= 2:
                        shrink_w = float(group_size) / (float(group_size) + 8.0)
                        mu_fit = model.prot_post_head.rna_mean[None, :]
                        rna_for_prot[sel_u] = rna_for_prot[sel_u] - shrink_w * (rna_for_prot[sel_u].mean(0, keepdim=True) - mu_fit)
            dp_post_par_all = model.prot_post_head(emb, rna_for_prot, group_ids_t)

        if encoder.use_emb_within and encoder.enable_unseen_eb_anchor and n_rows >= 2:
            emb_w, dc_anc = emb, delta_c
        else:
            hw_base = pre_norm_h - global_h_anchor
            nz_base = hw_base.abs().max(dim=-1, keepdim=True).values > 1e-7
            emb_w = torch.where(nz_base, encoder.out_norm(hw_base), torch.zeros_like(hw_base))
            dc_anc = torch.where(nz_base, emb_w - global_w_anchor, torch.zeros_like(emb_w))
        samp_res_anc = model.residual_sample(emb_w if model.config.use_emb_within else (emb_w + dc_anc))

        u_np = u_steady.cpu().numpy().astype(np.float32)
        du_np = du_cond.cpu().numpy().astype(np.float32)
        emb_w_np = emb_w.cpu().numpy().astype(np.float32)
        sr_w_np = samp_res_anc.cpu().numpy().astype(np.float32)
        u_prog_np = (u_np + du_np).astype(np.float32)

        h_anc = transform_neural_hidden(u_prog_np, emb_w_np, sr_w_np, group_ids, seed_entry["proj_state"])
        e_acc += predict_named_enzyme_bypass(h_anc, rna_z, seed_entry["enzyme_bypass"]) / n_seeds
        w_hid = seed_entry["enzyme_bypass"]["w_enz_hidden"].astype(np.float32)
        pathway_acc += (h_anc @ w_hid.T).astype(np.float32) / n_seeds

        l_basis_sc = static_sc if model.config.residual_mode == "orth_rms" else None
        dl_offset = (
            model.fit_delta_l_mean.unsqueeze(0)
            if (model.fit_delta_l_mean is not None and model.fit_delta_l_mean.shape[0] == static_sc.shape[0])
            else None
        )
        gamma_dsh = float(seed_entry["gamma_nn_dsh"])
        gamma_dw = float(seed_entry["gamma_nn_dw"])
        alpha_ext = float(seed_entry.get("alpha_ext_fit_loso", alpha_ext_top))
        alpha_dw_ext = float(seed_entry.get("alpha_dw_ext_for_d", alpha_dw_top))
        eff_scale = alpha_ext if alpha_ext < 0.9999 else 1.0
        eff_dw_scale = alpha_dw_ext if alpha_dw_ext < 0.9999 else 1.0

        site_ext_gate = seed_entry.get("site_ext_gate", bundle_payload.get("site_ext_gate"))
        ood_state = seed_entry.get("ood_state", bundle_payload.get("ood_state"))
        use_ext_cal = has_ext_rows and (site_ext_gate is not None or ood_state is not None or alpha_ext < 0.9999)
        if use_ext_cal:
            if site_ext_gate is not None:
                site_gate_1d = np.asarray(site_ext_gate, dtype=np.float32).reshape(-1)
                if site_gate_1d.shape[0] != n_sites:
                    raise ValueError(f"site_ext_gate length {site_gate_1d.shape[0]} != n_sites {n_sites}")
                site_gate_row = site_gate_1d[None, :]
                site_ext_gate_applied = True
            else:
                site_gate_row = np.ones((1, n_sites), dtype=np.float32)

            m_var_1d = np.ones((n_rows, 1), dtype=np.float32)
            if isinstance(ood_state, Mapping):
                fit_f0_sd = float(ood_state.get("fit_f0_within_sd", cal.fit_f0_within_sd))
                f0_var_cap = float(ood_state.get("f0_var_cap", cal.f0_var_cap))
            else:
                fit_f0_sd = 0.0
                f0_var_cap = 1.0
            if fit_f0_sd > cal.ref_sd_min and f0_var_cap > 1.0 and n_rows >= cal.min_cohort_n:
                s0_cols_mask = (
                    np.asarray(scored_tiers_arr, dtype=str) == "S0"
                    if scored_tiers_arr is not None
                    else np.ones((n_sites,), dtype=bool)
                )
                for ug_e in np.unique(group_ids[group_ids >= 256]).tolist():
                    sel_ge = group_ids == int(ug_e)
                    if int(sel_ge.sum()) >= cal.min_cohort_n:
                        f0_sub = np.asarray(f0_all[sel_ge][:, s0_cols_mask], dtype=np.float64)
                        fin_cols = np.isfinite(f0_sub).all(axis=0)
                        if int(fin_cols.sum()) >= cal.min_valid_cols:
                            col_sds = np.std(f0_sub[:, fin_cols], axis=0)
                            nonzero_sds = col_sds > 1e-6
                            if int(nonzero_sds.sum()) >= cal.min_valid_cols:
                                sd_coh = float(np.median(col_sds[nonzero_sds]))
                                m_var_1d[sel_ge, 0] = float(
                                    np.clip((fit_f0_sd / max(sd_coh, cal.sd_floor)) ** 2, 1.0, f0_var_cap)
                                )
            m_var_means.append(float(m_var_1d.mean()))

            if ood_state is not None:
                ood_gate = _compute_ood_gate(rna_z, cohort_mode_key, ood_state)
                ood_gate_applied = True
            else:
                ood_gate = np.ones((n_rows, 1), dtype=np.float32)
            if ood_gate.size > 0:
                ood_gate_mins.append(float(ood_gate.min()))
                ood_gate_maxs.append(float(ood_gate.max()))
                ood_gate_means.append(float(ood_gate.mean()))
        else:
            site_gate_row = np.ones((1, n_sites), dtype=np.float32)
            m_var_1d = np.ones((n_rows, 1), dtype=np.float32)
            ood_gate = np.ones((n_rows, 1), dtype=np.float32)

        delta_w_matrix = seed_entry["delta_w"].astype(np.float32)
        gate_vector = seed_entry["gate_vec"].astype(np.float32)
        has_cond = bool(delta_c.ne(0).any().item() or c_film.ne(0).any().item() or du_cond.ne(0).any().item())
        use_lin_film = model.lineage_encoder is not None

        q_cast = None
        if model.config.residual_mode == "orth_rms" and float(model.config.residual_fraction) > 0.0 and l_basis_sc is not None:
            lf_cpu = l_basis_sc.detach().float().cpu()
            l_aug_cpu = torch.cat((lf_cpu, torch.ones((lf_cpu.shape[0], 1), dtype=torch.float32)), dim=1)
            q_cpu, _ = torch.linalg.qr(l_aug_cpu, mode="reduced")
            q_cast = q_cpu.to(device=torch_device, dtype=torch.float32)

        for r0 in range(0, n_rows, batch_size):
            r1 = min(r0 + batch_size, n_rows)
            d_steady = torch.matmul(u_steady[r0:r1], static_sc.T)
            if has_cond:
                dc_parts = []
                for s0 in range(r0, r1, eff_film_chunk):
                    s1 = min(s0 + eff_film_chunk, r1)
                    cf_sub = c_film[s0:s1]
                    du_sub = du_cond[s0:s1]
                    us_sub = u_steady[s0:s1]
                    # Run strictly in float32 to match configs/model_manifest.json precision contract.
                    h_in = shallow_c.unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
                    h1, _ = model.site_tower.film1(h_in, cf_sub, enabled=True)
                    h2 = model.site_tower.attention.forward_all_sites(h1, cond_pack)
                    h2, _ = model.site_tower.film2(h2, cf_sub, enabled=True)
                    l_c, _ = model.site_tower.film3(model.site_tower.cond_head(h2) / 2.5, cf_sub, enabled=True)
                    l_sc = l_c.index_select(1, cond_pos_t).float()
                    delta_l = l_sc - base_cond_sc.unsqueeze(0)
                    if dl_offset is not None:
                        delta_l = delta_l - dl_offset
                    active_row = cf_sub.ne(0).any(dim=-1)[:, None, None]
                    delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
                    u_for_dl = (us_sub + du_sub) if use_lin_film else du_sub
                    dc_parts.append(torch.matmul(du_sub, static_sc.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1))
                d_cond = torch.cat(dc_parts, dim=0)
            else:
                d_cond = torch.zeros_like(d_steady)
            if d_acute_sites_all is not None:
                d_cond = d_cond + d_acute_sites_all[r0:r1]
            prog = d_steady + d_cond

            df_chunk = dp_t_all[r0:r1].index_select(1, scored_pids) * alpha_sc[None, :]
            if dp_post_par_all is not None and beta_p_sc is not None:
                df_chunk = df_chunk + dp_post_par_all[r0:r1].index_select(1, scored_pids) * beta_p_sc[None, :]
            f_parent_chunk = torch.from_numpy(f0_all[r0:r1]).to(torch_device) + df_chunk

            res_raw = torch.matmul(samp_res[r0:r1], res_site_sc.T) / math.sqrt(model.config.hidden_dim)
            if q_cast is not None:
                rho_res = float(model.config.residual_fraction) / (1.0 + float(model.config.residual_fraction))
                r_orth = res_raw - (res_raw @ q_cast) @ q_cast.T
                a_rms = prog.detach().square().mean(dim=-1, keepdim=True).sqrt()
                r_rms = (r_orth.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                cap_res = rho_res * a_rms
                sc_res = cap_res * torch.tanh(r_rms / cap_res.clamp_min(1e-12)) / r_rms
                res_chunk = torch.where(a_rms > 1e-12, r_orth * sc_res, torch.zeros_like(res_raw))
            else:
                res_chunk = bounded_residual(
                    prog, res_raw, model.config.residual_fraction, mode=model.config.residual_mode, l_basis=l_basis_sc
                )
            d_shared_chunk = prog + res_chunk

            f_parent_np = f_parent_chunk.cpu().numpy().astype(np.float32)
            d_shared_np = d_shared_chunk.cpu().numpy().astype(np.float32)
            d_dw = ((h_anc[r0:r1] @ delta_w_matrix.T) * gate_vector[None, :]).astype(np.float32)
            d_gated = (gamma_dsh * d_shared_np + (gamma_dw * eff_dw_scale) * d_dw).astype(np.float32)
            if use_ext_cal:
                f0_chunk = f0_all[r0:r1]
                f_np = (f0_chunk + ood_gate[r0:r1] * (f_parent_np - f0_chunk)).astype(np.float32)
                d_eff = (ood_gate[r0:r1] * m_var_1d[r0:r1] * site_gate_row * (eff_scale * d_gated)).astype(np.float32)
            else:
                f_np = f_parent_np
                d_eff = (eff_scale * d_gated).astype(np.float32)
            y_np = (f_np + d_eff).astype(np.float32)

            f_acc[r0:r1] += f_np / n_seeds
            dsh_acc[r0:r1] += d_shared_np / n_seeds
            d_acc[r0:r1] += d_eff / n_seeds
            y_acc[r0:r1] += y_np / n_seeds

        del model
        if torch_device.type == "cuda":
            torch.cuda.empty_cache()

    if site_format_key in ("gene", "gene_site", "hgnc"):
        site_index = pd.Index(assets["scored_gene_sites"].astype(str), name="site_id")
        default_edges = pd.DataFrame({
            "kinase": assets["psp_edge_kinases"].astype(str),
            "site_id": assets["psp_edge_sites"].astype(str),
        })
    else:
        site_index = pd.Index(assets["scored_site_keys"].astype(str), name="site_id")
        default_edges = pd.DataFrame({
            "kinase": assets["psp_edge_kinases"].astype(str),
            "site_id": assets["psp_edge_uniprot_sites"].astype(str),
        })

    sample_cols = pd.Index([str(c) for c in df_in.columns], name="sample_id")
    sites_df = pd.DataFrame(y_acc.T, index=site_index, columns=sample_cols, dtype=np.float32)
    f_df = pd.DataFrame(f_acc.T, index=site_index, columns=sample_cols, dtype=np.float32)
    d_df = pd.DataFrame(d_acc.T, index=site_index, columns=sample_cols, dtype=np.float32)
    dsh_df = pd.DataFrame(dsh_acc.T, index=site_index, columns=sample_cols, dtype=np.float32)
    f0_df = pd.DataFrame(f0_all.T, index=site_index, columns=sample_cols, dtype=np.float32)

    enz_idx = pd.Index(enzyme_names, name="enzyme")
    enz_df = pd.DataFrame(e_acc.T, index=enz_idx, columns=sample_cols, dtype=np.float32)
    pathway_df = pd.DataFrame(pathway_acc.T, index=enz_idx, columns=sample_cols, dtype=np.float32)
    rna_z_df = pd.DataFrame(
        rna_z.T,
        index=pd.Index(assets["vocab"].astype(str), name="gene_symbol"),
        columns=sample_cols,
        dtype=np.float32,
    )

    edges_use: EdgeInput = substrate_edges if substrate_edges is not None else default_edges
    ksea_df = compute_ksea(sites_df, edges_use, min_substrates=min_substrates)
    audit_full = {
        **audit,
        "bundle_path": str(resolved_bundle),
        "assets_path": str(resolved_assets),
        "cohort_mode": cohort_mode_key,
        "within_cohort_center": bool(within_cohort_center),
        "site_id_format": site_format_key,
        "n_scored_sites": int(n_sites),
        "n_enzymes": int(len(enzyme_names)),
        "n_ksea_rows": int(len(ksea_df)),
        "precision": "float32",
        "bundle_sha256_verified": bundle_sha256_verified,
        "assets_sha256_verified": assets_sha256_verified,
        "site_ext_gate_applied": site_ext_gate_applied,
        "ood_gate_applied": ood_gate_applied,
        "ood_gate_min": float(np.min(ood_gate_mins)) if ood_gate_mins else 1.0,
        "ood_gate_max": float(np.max(ood_gate_maxs)) if ood_gate_maxs else 1.0,
        "ood_gate_mean": float(np.mean(ood_gate_means)) if ood_gate_means else 1.0,
        "m_var_1d_mean": float(np.mean(m_var_means)) if m_var_means else 1.0,
    }
    return PredictionOutput(
        sites=sites_df,
        f_parent=f_df,
        d_dynamic=d_df,
        d_shared=dsh_df,
        f0_baseline=f0_df,
        enzymes=enz_df,
        pathway_enzymes=pathway_df,
        ksea=ksea_df,
        rna_fit_z=rna_z_df,
        audit=audit_full,
    )


__all__ = [
    "EXPECTED_BUNDLE_SIZE_BYTES",
    "EXPECTED_CORE_SITES",
    "PredictionOutput",
    "inspect_frozen_ensemble_bundle",
    "load_frozen_ensemble",
    "predict_from_tpm",
]
