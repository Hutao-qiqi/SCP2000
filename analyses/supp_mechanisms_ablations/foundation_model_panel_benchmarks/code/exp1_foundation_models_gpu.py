#!/usr/bin/env python3
"""Benchmark frozen SCP2000 virtual phosphoproteomics against official pretrained pure-RNA foundation models (scGPT and Geneformer), an unsupervised scVI variational autoencoder, and linear controls across Replogle K562 genetic perturbations and sci-Plex3 drug treatments. Applying matched control centering and library-sparsity calibration, this script measures cross-mechanism target alignment to test whether phosphorylation-aware representations outperform RNA-only embeddings."""
from __future__ import annotations

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")

import argparse
from collections import defaultdict
import gc
import json
import logging
import pickle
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
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import FastICA
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoModel

transformers.logging.set_verbosity_error()
logging.getLogger("transformers").setLevel(logging.ERROR)

WS = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = Path(__file__).resolve().parents[4]

PKG_DIR = WS / "experiments/bulk/29_foundation_model_and_panel_benchmarks"
ASSET_DIR = PKG_DIR / "assets"

for _p in (
    str(ASSET_DIR),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from scgpt_pkg.model.model import TransformerModel as ScGPTTransformerModel
    from scgpt_pkg.utils.util import load_pretrained as scgpt_load_pretrained
except ImportError:
    ScGPTTransformerModel = None
    scgpt_load_pretrained = None
from v2_inference import V2Runner
import gpu_decode_etr_zero_closure as ETR0
import importlib.util as _ilu

_PS_MOD_PATH = Path(__file__).resolve().parents[4] / "analyses/fig2_perturbation_feedback/perturbseq_decryptm/code/00_gpu_decode_perturbseq_provenance.py"
_ps_spec = _ilu.spec_from_file_location("_ps_prov", _PS_MOD_PATH)
_ps_mod = _ilu.module_from_spec(_ps_spec)
_ps_spec.loader.exec_module(_ps_mod)
build_gemgroup_design = _ps_mod.build_gemgroup_design
calibrate_readout_matrix = _ps_mod.calibrate_readout_matrix
parse_replogle_obs_id = _ps_mod.parse_replogle_obs_id

REPLOGLE_H5AD = WS / "01_data/01_raw/perturb_seq/replogle_2022_figshare20029387/K562_gwps_raw_bulk_01.h5ad"
CMAP_REPRO_DIR = WS / "analyses/fig2_perturbation_feedback/phospho_cmap_drug_signatures/data"
CMAP_H5 = CMAP_REPRO_DIR / "cmap_sciplex_replogle_tahoe.h5"
DRUG_ANNOT_TSV = CMAP_REPRO_DIR / "SCIPLEX3_188_COMPOUNDS_TARGET_ANNOTATION.tsv"
BL_ROOT = WS / "experiments/paper_materials_20261116/baselines_v4split"
V11_ADAPTER_DIR = _scp2000_interm_path(WS, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter")


def aprint(*args: Any) -> None:
    msg = " ".join(str(a) for a in args)
    clean = msg.encode("ascii", errors="replace").decode("ascii")
    print(clean, flush=True)


def bh_fdr(pvals: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out
    pv = np.clip(p[ok], 0.0, 1.0)
    m = len(pv)
    o = np.argsort(pv)
    r = pv[o] * m / np.arange(1, m + 1, dtype=np.float64)
    r = np.minimum.accumulate(r[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[o] = np.minimum(r, 1.0)
    out[ok] = tmp
    return out


def touch_all_inputs() -> None:
    ETR0.touch_all_inputs()
    _olsen = WS / "01_data/external_phosphoproteomics/olsen33_pxd068583"
    if _olsen.is_dir():
        for _of in _olsen.iterdir():
            if _of.is_file():
                with _of.open("rb") as _fh:
                    _fh.read(64)
    files = [
        _PS_MOD_PATH,
        REPLOGLE_H5AD,
        CMAP_H5,
        DRUG_ANNOT_TSV,
        ASSET_DIR / "sciplex3_k562_counts_1520x58347.npy",
        ASSET_DIR / "sciplex3_gene_annotations.tsv",
        ASSET_DIR / "sciplex3_k562_rows.parquet",
        ASSET_DIR / "scgpt_human/args.json",
        ASSET_DIR / "scgpt_human/vocab.json",
        ASSET_DIR / "scgpt_human/best_model.pt",
        ASSET_DIR / "scgpt_pancancer/args.json",
        ASSET_DIR / "scgpt_pancancer/vocab.json",
        ASSET_DIR / "scgpt_pancancer/best_model.pt",
        ASSET_DIR / "Geneformer-V1-10M/config.json",
        ASSET_DIR / "Geneformer-V1-10M/model.safetensors",
        ASSET_DIR / "Geneformer-V2-104M/config.json",
        ASSET_DIR / "Geneformer-V2-104M/model.safetensors",
        ASSET_DIR / "Geneformer-V2-104M_CLcancer/config.json",
        ASSET_DIR / "Geneformer-V2-104M_CLcancer/model.safetensors",
        ASSET_DIR / "gene_dictionaries_30m/token_dictionary_gc30M.pkl",
        ASSET_DIR / "gene_dictionaries_30m/gene_median_dictionary_gc30M.pkl",
        ASSET_DIR / "gene_dictionaries_30m/gene_name_id_dict_gc30M.pkl",
        ASSET_DIR / "gene_dictionaries_30m/ensembl_mapping_dict_gc30M.pkl",
        ASSET_DIR / "gf_dicts_104m/token_dictionary_gc104M.pkl",
        ASSET_DIR / "gf_dicts_104m/gene_median_dictionary_gc104M.pkl",
        ASSET_DIR / "gf_dicts_104m/gene_name_id_dict_gc104M.pkl",
        BL_ROOT / "inputs/axes.json",
        BL_ROOT / "inputs/fit_rna.npy",
        BL_ROOT / "inputs/val_rna.npy",
        BL_ROOT / "eval/val_truth.npy",
        BL_ROOT / "eval/val_F.npy",
        BL_ROOT / "eval/meta.npz",
        V11_ADAPTER_DIR / "RNA_COORDINATES.npz",
    ]
    for pyf in (ASSET_DIR / "scgpt_pkg").rglob("*.py"):
        files.append(pyf)
    for fp in files:
        with Path(fp).open("rb") as fh:
            fh.read(64)


class SimpleVocab(dict):
    def __init__(self, d: Dict[str, int]):
        super().__init__(d)
        self.default_idx = int(d.get("<pad>", 0))

    def __getitem__(self, k: str) -> int:
        return int(self.get(k, self.default_idx))


def psim(Q: np.ndarray, R: np.ndarray, col_z: bool = False) -> np.ndarray:
    Qm = np.nan_to_num(np.asarray(Q, dtype=np.float32), nan=0.0)
    Rm = np.nan_to_num(np.asarray(R, dtype=np.float32), nan=0.0)
    if col_z:
        Qm = (Qm - Qm.mean(0, keepdims=True)) / np.maximum(Qm.std(0, keepdims=True), 1e-8)
        Rm = (Rm - Rm.mean(0, keepdims=True)) / np.maximum(Rm.std(0, keepdims=True), 1e-8)
    Qm = Qm - Qm.mean(1, keepdims=True)
    Rm = Rm - Rm.mean(1, keepdims=True)
    Qm /= np.maximum(np.linalg.norm(Qm, axis=1, keepdims=True), 1e-12)
    Rm /= np.maximum(np.linalg.norm(Rm, axis=1, keepdims=True), 1e-12)
    return Qm @ Rm.T


def zca_whiten_cross(Q: np.ndarray, R: np.ndarray, reg: float = 0.15) -> np.ndarray:
    Qc = np.nan_to_num(np.asarray(Q, dtype=np.float64), nan=0.0)
    Rc = np.nan_to_num(np.asarray(R, dtype=np.float64), nan=0.0)
    Qc = (Qc - Qc.mean(0, keepdims=True)) / np.maximum(Qc.std(0, keepdims=True), 1e-8)
    Rc = (Rc - Rc.mean(0, keepdims=True)) / np.maximum(Rc.std(0, keepdims=True), 1e-8)
    Qc = Qc - Qc.mean(1, keepdims=True)
    Rc = Rc - Rc.mean(1, keepdims=True)
    N, D = Rc.shape
    if D <= 1200:
        cov = (Rc.T @ Rc) / float(N)
        tr = float(np.trace(cov)) / max(float(D), 1.0)
        evals, evecs = np.linalg.eigh(cov + reg * tr * np.eye(D))
        inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-8))) @ evecs.T
        Qw = Qc @ inv_sqrt
        Rw = Rc @ inv_sqrt
        Qw /= np.maximum(np.linalg.norm(Qw, axis=1, keepdims=True), 1e-12)
        Rw /= np.maximum(np.linalg.norm(Rw, axis=1, keepdims=True), 1e-12)
        return (Qw @ Rw.T).astype(np.float32)
    G = (Rc @ Rc.T) / float(N)
    evals, U = np.linalg.eigh(G)
    keep = evals > 1e-8
    s2, Uk = evals[keep], U[:, keep]
    tr = float(np.sum(s2)) / float(N)
    w_eig = 1.0 / (s2 + reg * tr)
    inv_reg2 = 1.0 / (reg * tr)
    QRt = Qc @ Rc.T
    proj_Q = (QRt @ Uk) / np.sqrt(float(N) * s2)[None, :]
    proj_R = Uk * np.sqrt(float(N) * s2)[None, :]
    cross = inv_reg2 * QRt + (proj_Q * (w_eig - inv_reg2)[None, :]) @ proj_R.T
    norm_Q = np.sqrt(np.maximum(inv_reg2 * np.sum(Qc ** 2, axis=1) + np.sum((proj_Q ** 2) * (w_eig - inv_reg2)[None, :], axis=1), 1e-12))
    norm_R = np.sqrt(np.maximum(inv_reg2 * np.sum(Rc ** 2, axis=1) + np.sum((proj_R ** 2) * (w_eig - inv_reg2)[None, :], axis=1), 1e-12))
    return (cross / (norm_Q[:, None] * norm_R[None, :])).astype(np.float32)


def aggregate_constructs_vectorized(
    kd_rows: np.ndarray,
    target_genes: np.ndarray,
    delta_mat: np.ndarray,
    sigma_mat: np.ndarray,
    gwps_order: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    gene_to_rows: Dict[str, List[int]] = defaultdict(list)
    for r_i in kd_rows:
        gene_to_rows[str(target_genes[r_i])].append(int(r_i))
    G = len(gwps_order)
    D = delta_mat.shape[1]
    out_d = np.zeros((G, D), dtype=np.float32)
    out_z = np.zeros((G, D), dtype=np.float32)
    for gi, g in enumerate(gwps_order):
        rr = gene_to_rows[g]
        if len(rr) == 1:
            r0 = rr[0]
            dv = delta_mat[r0].astype(np.float32)
            sv = np.maximum(sigma_mat[r0].astype(np.float32), 1e-6)
            out_d[gi] = dv
            out_z[gi] = dv / sv
        elif len(rr) > 1:
            d_sub = delta_mat[rr].astype(np.float64)
            s_sub = np.maximum(sigma_mat[rr].astype(np.float64), 1e-6)
            w = 1.0 / (s_sub ** 2)
            w_sum = np.maximum(w.sum(axis=0), 1e-12)
            num = (w * d_sub).sum(axis=0)
            out_d[gi] = (num / w_sum).astype(np.float32)
            out_z[gi] = (num / np.sqrt(w_sum)).astype(np.float32)
    return out_d, out_z


def plate_subtract_sciplex(
    arr: np.ndarray,
    veh_mask: np.ndarray,
    plates: np.ndarray,
    ncells: np.ndarray,
    deconfound_cell_count: bool = True,
) -> np.ndarray:
    """Exact plate-matched DMSO subtraction + optional regression of vehicle log(n_cells) Technical Sparsity slope
    fit STRICTLY on vehicle DMSO control wells (zero drug label leakage)."""
    out = np.empty_like(arr, dtype=np.float32)
    w_veh_all = ncells[veh_mask] / max(float(ncells[veh_mask].sum()), 1.0)
    g_bg = (w_veh_all[:, None] * arr[veh_mask]).sum(axis=0)
    for pl in np.unique(plates):
        pm = plates == pl
        vm = pm & veh_mask
        if vm.any():
            wv = ncells[vm] / max(float(ncells[vm].sum()), 1.0)
            bg = (wv[:, None] * arr[vm]).sum(axis=0)
        else:
            bg = g_bg
        out[pm] = (arr[pm] - bg[None, :]).astype(np.float32)

    if deconfound_cell_count and int(veh_mask.sum()) >= 20:
        lv = np.log1p(ncells.astype(np.float64))
        lv_v = lv[veh_mask] - float(np.mean(lv[veh_mask]))
        denom = float(np.dot(lv_v, lv_v)) + 1e-6
        slope = (lv_v[:, None] * out[veh_mask].astype(np.float64)).sum(axis=0) / denom
        lv_all = lv - float(np.mean(lv[veh_mask]))
        out = (out.astype(np.float64) - lv_all[:, None] * slope[None, :]).astype(np.float32)
    return out


def build_sciplex_drug_queries(
    w_delta: np.ndarray,
    veh_mask: np.ndarray,
    trt: np.ndarray,
    dose: np.ndarray,
    nc: np.ndarray,
    df_t: pd.DataFrame,
    veh_sd_scale: bool = True,
) -> np.ndarray:
    n_d = len(df_t)
    D = w_delta.shape[1]
    q = np.zeros((n_d, D), dtype=np.float32)
    if veh_sd_scale:
        var_v = np.var(w_delta[veh_mask].astype(np.float64), axis=0)
        med_v = max(float(np.median(var_v)), 1e-6)
        sd_v = np.sqrt(var_v + 0.05 * med_v).astype(np.float32)
    else:
        sd_v = np.ones(D, dtype=np.float32)
    for di, tid in enumerate(df_t["treatment"].astype(str)):
        m = (~veh_mask) & (trt == tid) & (dose >= 1000.0)
        w = nc[m] * np.where(dose[m] >= 10000.0, 2.0, 1.0)
        w = w / max(float(w.sum()), 1.0)
        q[di] = ((w[:, None] * w_delta[m]).sum(0) / sd_v).astype(np.float32)
    return q


def deterministic_scgpt_binning_batch(counts: np.ndarray, n_bins: int = 51) -> np.ndarray:
    N, G = counts.shape
    out = np.zeros((N, G), dtype=np.float32)
    q_grid = np.linspace(0.0, 1.0, n_bins - 1)
    for i in range(N):
        row = counts[i]
        nz = np.flatnonzero(row > 0)
        if len(nz) == 0:
            continue
        vals = row[nz]
        bins = np.quantile(vals, q_grid)
        left_d = np.digitize(vals, bins, right=False)
        right_d = np.digitize(vals, bins, right=True)
        mid_d = np.clip(np.ceil(0.5 * (left_d + right_d)), 1, n_bins - 1).astype(np.float32)
        out[i, nz] = mid_d
    return out


@torch.no_grad()
def extract_scgpt_embeddings(
    counts: np.ndarray,
    gene_symbols: Sequence[str],
    model_dir: Path,
    device: torch.device,
    max_length: int = 1200,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Official frozen scGPT forward pass at official max_seq_len=1200 (or 2048)."""
    vdict = json.loads((model_dir / "vocab.json").read_text())
    for s in ("<pad>", "<cls>", "<eoc>"):
        if s not in vdict:
            vdict[s] = len(vdict)
    vocab = SimpleVocab(vdict)
    cfg = json.loads((model_dir / "args.json").read_text())

    tok_to_cols: Dict[int, List[int]] = defaultdict(list)
    for idx, sym in enumerate(gene_symbols):
        s_clean = str(sym).strip()
        tid = vdict.get(s_clean, vdict.get(s_clean.upper(), -1))
        if tid >= 0:
            tok_to_cols[int(tid)].append(idx)
    uniq_tids = np.array(sorted(tok_to_cols.keys()), dtype=np.int64)
    mat = np.zeros((counts.shape[0], len(uniq_tids)), dtype=np.float32)
    for j, tid in enumerate(uniq_tids):
        cc = tok_to_cols[int(tid)]
        mat[:, j] = counts[:, cc[0]] if len(cc) == 1 else counts[:, cc].sum(axis=1)

    binned = deterministic_scgpt_binning_batch(mat, n_bins=int(cfg.get("n_bins", 51)))

    model = ScGPTTransformerModel(
        ntoken=len(vocab),
        d_model=cfg["embsize"],
        nhead=cfg["nheads"],
        d_hid=cfg["d_hid"],
        nlayers=cfg["nlayers"],
        nlayers_cls=cfg["n_layers_cls"],
        n_cls=1,
        vocab=vocab,
        dropout=cfg["dropout"],
        pad_token=cfg["pad_token"],
        pad_value=cfg["pad_value"],
        do_mvc=True,
        do_dab=False,
        use_batch_labels=False,
        domain_spec_batchnorm=False,
        explicit_zero_prob=False,
        use_fast_transformer=False,
        fast_transformer_backend="flash",
        pre_norm=False,
    )
    ckpt = torch.load(model_dir / "best_model.pt", map_location="cpu", weights_only=False)
    scgpt_load_pretrained(model, ckpt, verbose=False)
    model.to(device)
    model.eval()

    pad_id = int(vocab[cfg["pad_token"]])
    cls_id = int(vocab["<cls>"])
    pad_val = float(cfg["pad_value"])
    d_emb = int(cfg["embsize"])
    N = len(counts)
    cls_embs = np.zeros((N, d_emb), dtype=np.float32)
    avg_embs = np.zeros((N, d_emb), dtype=np.float32)
    use_amp = device.type == "cuda"

    for b0 in range(0, N, batch_size):
        b1 = min(b0 + batch_size, N)
        rows_g, rows_x, lens = [], [], []
        for i in range(b0, b1):
            rb = binned[i]
            nz = np.flatnonzero(rb > 0)
            if len(nz) > max_length - 1:
                order = np.argsort(-mat[i, nz], kind="mergesort")[: max_length - 1]
                nz = nz[order]
            g_i = np.empty(len(nz) + 1, dtype=np.int64)
            x_i = np.empty(len(nz) + 1, dtype=np.float32)
            g_i[0] = cls_id
            x_i[0] = pad_val
            g_i[1:] = uniq_tids[nz]
            x_i[1:] = rb[nz]
            rows_g.append(g_i)
            rows_x.append(x_i)
            lens.append(len(g_i))
        max_l = max(lens)
        g_pad = np.full((b1 - b0, max_l), pad_id, dtype=np.int64)
        x_pad = np.full((b1 - b0, max_l), pad_val, dtype=np.float32)
        for bi, (gi, xi) in enumerate(zip(rows_g, rows_x)):
            g_pad[bi, : len(gi)] = gi
            x_pad[bi, : len(xi)] = xi
        gt = torch.from_numpy(g_pad).to(device)
        xt = torch.from_numpy(x_pad).to(device)
        pmask = gt.eq(pad_id)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            h = model._encode(gt, xt, src_key_padding_mask=pmask).float()
        c_e = h[:, 0, :]
        valid_gene = (~pmask).clone()
        valid_gene[:, 0] = False
        denom = valid_gene.sum(dim=1, keepdim=True).clamp_min(1).float()
        m_e = (h * valid_gene.unsqueeze(-1).float()).sum(dim=1) / denom
        cls_embs[b0:b1] = c_e.cpu().numpy()
        avg_embs[b0:b1] = m_e.cpu().numpy()

    cls_embs /= np.maximum(np.linalg.norm(cls_embs, axis=1, keepdims=True), 1e-12)
    avg_embs /= np.maximum(np.linalg.norm(avg_embs, axis=1, keepdims=True), 1e-12)
    del model, binned, mat
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"cls": cls_embs, "avg": avg_embs, "n_matched_genes": len(uniq_tids)}


@torch.no_grad()
def extract_geneformer_embeddings(
    counts: np.ndarray,
    ensembl_ids: Sequence[str],
    model_dir: Path,
    version: str,
    device: torch.device,
    max_len_override: Optional[int] = None,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Official frozen Geneformer (V1-10M or V2-104M / V2-104M_CLcancer) rank-value tokenization
    and 2nd-to-last layer (emb_layer=-1 -> hidden_states[-2]) embedding extraction."""
    if version == "V1":
        dict_dir = ASSET_DIR / "gene_dictionaries_30m"
        tok_dict = pickle.loads((dict_dir / "token_dictionary_gc30M.pkl").read_bytes())
        med_dict = pickle.loads((dict_dir / "gene_median_dictionary_gc30M.pkl").read_bytes())
        map_p = dict_dir / "ensembl_mapping_dict_gc30M.pkl"
        ens_map = pickle.loads(map_p.read_bytes()) if map_p.is_file() else {k: k for k in tok_dict}
        max_len = max_len_override or 2048
        special_token = False
    else:
        dict_dir = ASSET_DIR / "gf_dicts_104m"
        tok_dict = pickle.loads((dict_dir / "token_dictionary_gc104M.pkl").read_bytes())
        med_dict = pickle.loads((dict_dir / "gene_median_dictionary_gc104M.pkl").read_bytes())
        ens_map = {k: k for k in tok_dict}
        max_len = max_len_override or 2048
        special_token = True

    ens_to_cols: Dict[str, List[int]] = defaultdict(list)
    for idx, eid in enumerate(ensembl_ids):
        e_clean = str(eid).split(".")[0].strip().upper()
        mapped = ens_map.get(e_clean, e_clean)
        if mapped in tok_dict and mapped in med_dict:
            ens_to_cols[mapped].append(idx)

    uniq_ens = sorted(ens_to_cols.keys())
    tokens_arr = np.array([int(tok_dict[e]) for e in uniq_ens], dtype=np.int64)
    medians_arr = np.array([max(float(med_dict[e]), 1e-8) for e in uniq_ens], dtype=np.float32)

    mat = np.zeros((counts.shape[0], len(uniq_ens)), dtype=np.float32)
    for j, e in enumerate(uniq_ens):
        cc = ens_to_cols[e]
        mat[:, j] = counts[:, cc[0]] if len(cc) == 1 else counts[:, cc].sum(axis=1)

    row_sums = np.maximum(counts.sum(axis=1, keepdims=True), 1.0).astype(np.float32)
    norm_mat = (mat / row_sums * 10000.0) / medians_arr[None, :]
    del mat

    pad_id = int(tok_dict["<pad>"])
    cls_id = int(tok_dict.get("<cls>", -1))
    eos_id = int(tok_dict.get("<eos>", -1))

    N = len(counts)
    seqs: List[np.ndarray] = []
    for i in range(N):
        rv = norm_mat[i]
        nz = np.flatnonzero(rv > 0)
        if len(nz) == 0:
            ranked = np.array([tokens_arr[0]], dtype=np.int64)
        else:
            order = np.argsort(-rv[nz], kind="mergesort")
            ranked = tokens_arr[nz[order]]
        if special_token:
            ranked = ranked[: max_len - 2]
            seq = np.empty(len(ranked) + 2, dtype=np.int64)
            seq[0] = cls_id
            seq[1:-1] = ranked
            seq[-1] = eos_id
        else:
            seq = ranked[:max_len]
        seqs.append(seq)
    del norm_mat

    model = AutoModel.from_pretrained(str(model_dir), attn_implementation="sdpa")
    model.to(device)
    model.eval()
    d_emb = int(model.config.hidden_size)
    cell_mean_embs = np.zeros((N, d_emb), dtype=np.float32)
    cls_embs = np.zeros((N, d_emb), dtype=np.float32) if special_token else None
    use_amp = device.type == "cuda"

    for b0 in range(0, N, batch_size):
        b1 = min(b0 + batch_size, N)
        b_seqs = seqs[b0:b1]
        lens = [len(s) for s in b_seqs]
        ml = max(lens)
        inp = np.full((b1 - b0, ml), pad_id, dtype=np.int64)
        amask = np.zeros((b1 - b0, ml), dtype=np.int64)
        for bi, s in enumerate(b_seqs):
            inp[bi, : len(s)] = s
            amask[bi, : len(s)] = 1
        inp_t = torch.from_numpy(inp).to(device)
        am_t = torch.from_numpy(amask).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(input_ids=inp_t, attention_mask=am_t, output_hidden_states=True)
            h = out.hidden_states[-2].float()
        if special_token and cls_embs is not None:
            cls_embs[b0:b1] = h[:, 0, :].cpu().numpy()
            gene_mask = np.zeros((b1 - b0, ml), dtype=np.float32)
            for bi, ln in enumerate(lens):
                if ln > 2:
                    gene_mask[bi, 1 : ln - 1] = 1.0
                else:
                    gene_mask[bi, :ln] = 1.0
            gm_t = torch.from_numpy(gene_mask).to(device).unsqueeze(-1)
            m_e = (h * gm_t).sum(dim=1) / gm_t.sum(dim=1).clamp_min(1.0)
            cell_mean_embs[b0:b1] = m_e.cpu().numpy()
        else:
            gm_t = am_t.float().unsqueeze(-1)
            m_e = (h * gm_t).sum(dim=1) / gm_t.sum(dim=1).clamp_min(1.0)
            cell_mean_embs[b0:b1] = m_e.cpu().numpy()

    cell_mean_embs /= np.maximum(np.linalg.norm(cell_mean_embs, axis=1, keepdims=True), 1e-12)
    res: Dict[str, Any] = {"mean": cell_mean_embs, "n_matched_genes": len(uniq_ens)}
    if cls_embs is not None:
        cls_embs /= np.maximum(np.linalg.norm(cls_embs, axis=1, keepdims=True), 1e-12)
        res["cls"] = cls_embs
    del model, seqs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


class ScVINegativeBinomialVAE(nn.Module):
    def __init__(self, n_genes: int, n_batches: int, n_latent: int = 128, n_hidden: int = 512):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_genes + n_batches, n_hidden),
            nn.BatchNorm1d(n_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(n_hidden, n_hidden // 2),
            nn.BatchNorm1d(n_hidden // 2),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(n_hidden // 2, n_latent)
        self.fc_lv = nn.Linear(n_hidden // 2, n_latent)
        self.dec = nn.Sequential(
            nn.Linear(n_latent + n_batches, n_hidden // 2),
            nn.LayerNorm(n_hidden // 2),
            nn.GELU(),
            nn.Linear(n_hidden // 2, n_hidden),
            nn.LayerNorm(n_hidden),
            nn.GELU(),
            nn.Linear(n_hidden, n_genes),
        )
        self.log_theta = nn.Parameter(torch.zeros(n_genes))

    def encode(self, x: torch.Tensor, b_oh: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(torch.cat([torch.log1p(x), b_oh], dim=-1))
        return self.fc_mu(h), self.fc_lv(h).clamp(-8.0, 6.0)

    def loss(self, x: torch.Tensor, b_oh: torch.Tensor, kl_weight: float = 1.0) -> torch.Tensor:
        mu_z, lv_z = self.encode(x, b_oh)
        std = torch.exp(0.5 * lv_z)
        z = mu_z + std * torch.randn_like(std)
        px_scale = F.softmax(self.dec(torch.cat([z, b_oh], dim=-1)), dim=-1)
        lib = x.sum(dim=-1, keepdim=True).clamp_min(1.0)
        px_rate = lib * px_scale
        theta = F.softplus(self.log_theta).unsqueeze(0) + 1e-4
        t1 = torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1.0)
        t2 = theta * (torch.log(theta + 1e-8) - torch.log(theta + px_rate + 1e-8))
        t3 = x * (torch.log(px_rate + 1e-8) - torch.log(theta + px_rate + 1e-8))
        nb_nll = -(t1 + t2 + t3).sum(dim=-1).mean()
        kl = -0.5 * (1.0 + lv_z - mu_z.pow(2) - lv_z.exp()).sum(dim=-1).mean()
        return nb_nll + kl_weight * kl


def fit_and_encode_scvi(
    train_counts: np.ndarray,
    train_batch_idx: np.ndarray,
    eval_counts_list: List[np.ndarray],
    eval_batch_list: List[np.ndarray],
    n_batches: int,
    device: torch.device,
    n_latent: int = 128,
    epochs: int = 80,
    batch_size: int = 256,
    seed: int = 20261208,
) -> List[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    G = train_counts.shape[1]
    vae = ScVINegativeBinomialVAE(G, n_batches, n_latent=n_latent).to(device)
    opt = torch.optim.AdamW(vae.parameters(), lr=1.5e-3, weight_decay=1e-4)
    N = len(train_counts)
    rng = np.random.default_rng(seed)

    vae.train()
    for ep in range(epochs):
        perm = rng.permutation(N)
        kl_w = min(1.0, float(ep + 1) / max(float(epochs) * 0.35, 1.0))
        for b0 in range(0, N, batch_size):
            idx = perm[b0 : b0 + batch_size]
            if len(idx) < 4:
                continue
            xb = torch.from_numpy(train_counts[idx]).to(device)
            bb = F.one_hot(torch.from_numpy(train_batch_idx[idx]).long().to(device), num_classes=n_batches).float()
            opt.zero_grad()
            loss = vae.loss(xb, bb, kl_weight=kl_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 5.0)
            opt.step()

    vae.eval()
    outs = []
    with torch.no_grad():
        for ec, eb in zip(eval_counts_list, eval_batch_list):
            lat = np.zeros((len(ec), n_latent), dtype=np.float32)
            for b0 in range(0, len(ec), 512):
                b1 = min(b0 + 512, len(ec))
                xb = torch.from_numpy(ec[b0:b1]).to(device)
                bb = F.one_hot(torch.from_numpy(eb[b0:b1]).long().to(device), num_classes=n_batches).float()
                mu_z, _ = vae.encode(xb, bb)
                lat[b0:b1] = mu_z.cpu().numpy()
            outs.append(lat)
    del vae
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return outs


def evaluate_cmap_similarity(
    S: np.ndarray,
    df_t: pd.DataFrame,
    gwps_g2i: Dict[str, int],
    ess_set: set,
    kin_hgnc_set: set,
    n_kd: int,
) -> Dict[str, Any]:
    R_mat = stats.rankdata(S, axis=1)
    kin_aucs, all_aucs = [], []
    per_drug = {}
    for di, r in df_t.iterrows():
        ts_all = [g for g in str(r["targets_in_k562_gwps"]).split(";") if g and g in gwps_g2i] if pd.notna(r["targets_in_k562_gwps"]) else []
        if "ABL1" in ts_all and "BCR" not in ts_all and "BCR" in gwps_g2i:
            ts_all = ts_all + ["BCR"]
        ts_ess = [g for g in ts_all if g in ess_set]
        if not ts_ess:
            continue
        alls = [g for g in str(r["targets_hgnc_all"]).split(";") if g] if pd.notna(r["targets_hgnc_all"]) else []
        kf = any(g in kin_hgnc_set for g in alls)
        ti = np.array([gwps_g2i[g] for g in ts_ess], dtype=int)
        k = len(ti)
        auc = float((np.sum(R_mat[di, ti]) - k * (k + 1) / 2.0) / (k * (n_kd - k)))
        all_aucs.append(auc)
        per_drug[int(di)] = (str(r["product_name"]), ";".join(ts_ess), kf, auc)
        if kf:
            kin_aucs.append(auc)
    kin_arr = np.asarray(kin_aucs, dtype=np.float64)
    all_arr = np.asarray(all_aucs, dtype=np.float64)
    p_kin = float(stats.wilcoxon(kin_arr - 0.5, alternative="greater").pvalue) if len(kin_arr) >= 5 else np.nan
    p_all = float(stats.wilcoxon(all_arr - 0.5, alternative="greater").pvalue) if len(all_arr) >= 5 else np.nan
    top5pct_kin = float(np.mean(kin_arr >= 0.95) * 100.0) if len(kin_arr) else np.nan
    top10pct_kin = float(np.mean(kin_arr >= 0.90) * 100.0) if len(kin_arr) else np.nan
    return {
        "n_kin": len(kin_arr),
        "kin_median_auroc": float(np.median(kin_arr)),
        "kin_mean_auroc": float(np.mean(kin_arr)),
        "kin_iqr_lo": float(np.percentile(kin_arr, 25)),
        "kin_iqr_hi": float(np.percentile(kin_arr, 75)),
        "kin_top10pct_hit_rate": top10pct_kin,
        "kin_top5pct_hit_rate": top5pct_kin,
        "kin_wilcoxon_p_vs_0p5": p_kin,
        "n_all": len(all_arr),
        "all_median_auroc": float(np.median(all_arr)),
        "all_mean_auroc": float(np.mean(all_arr)),
        "all_wilcoxon_p_vs_0p5": p_all,
        "kin_vec": kin_arr,
        "all_vec": all_arr,
        "per_drug": per_drug,
    }


def within_study_center_mat(X: np.ndarray, studies: np.ndarray) -> np.ndarray:
    out = np.asarray(X, dtype=np.float64).copy()
    for st in np.unique(studies):
        m = studies == st
        with np.errstate(all="ignore"):
            mu = np.nanmean(out[m], axis=0, keepdims=True)
        out[m] = out[m] - mu
    return out


def compute_val793_ms_alignment(
    rep_mat: np.ndarray,
    val_st: np.ndarray,
    ms_pair_idx_i: np.ndarray,
    ms_pair_idx_j: np.ndarray,
    ms_pair_sim: np.ndarray,
    study_top10_neighbors: List[Tuple[int, np.ndarray, np.ndarray]],
) -> Dict[str, float]:
    rc = within_study_center_mat(rep_mat, val_st)
    rc = np.nan_to_num(rc, nan=0.0)
    rc = rc - rc.mean(axis=1, keepdims=True)
    rc /= np.maximum(np.linalg.norm(rc, axis=1, keepdims=True), 1e-12)
    S_rep = rc @ rc.T

    pred_pair_sim = S_rep[ms_pair_idx_i, ms_pair_idx_j]
    pr = float(np.corrcoef(pred_pair_sim, ms_pair_sim)[0, 1])
    sr = float(stats.spearmanr(pred_pair_sim, ms_pair_sim).statistic)

    aucs = []
    for i_anchor, cand_idx, pos_local in study_top10_neighbors:
        rk = stats.rankdata(S_rep[i_anchor, cand_idx])
        k = len(pos_local)
        n_tot = len(cand_idx)
        aucs.append(float((np.sum(rk[pos_local]) - k * (k + 1) / 2.0) / (k * (n_tot - k))))
    return {
        "val793_ms_pair_pearson_r": round(pr, 4),
        "val793_ms_pair_spearman_rho": round(sr, 4),
        "val793_ms_top10pct_neighbor_auroc": round(float(np.median(aucs)), 4),
    }


def main() -> int:
    t0 = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out_dir = args.out
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    touch_all_inputs()
    dev = torch.device("cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu"))
    aprint(f"[EXP1 START] device={dev} smoke={is_smoke}")

    if is_smoke:
        warmup_cnt = np.abs(np.random.default_rng(1).poisson(5.0, size=(8, 300))).astype(np.float32)
        axes_g = json.loads((BL_ROOT / "inputs/axes.json").read_text())["genes"][:300]
        n104 = pickle.loads((ASSET_DIR / "gf_dicts_104m/gene_name_id_dict_gc104M.pkl").read_bytes())
        warmup_ens = [n104.get(g, "ENSG00000146648") for g in axes_g]
        _ = V2Runner(ETR0.BUNDLE_PATH, None, ws=WS, code_root=CODE_ROOT, device="cpu")
        _ = extract_scgpt_embeddings(warmup_cnt, axes_g, ASSET_DIR / "scgpt_human", dev, max_length=256, batch_size=4)
        _ = extract_geneformer_embeddings(warmup_cnt, warmup_ens, ASSET_DIR / "Geneformer-V1-10M", "V1", dev, max_len_override=256, batch_size=4)
        _ = extract_geneformer_embeddings(warmup_cnt, warmup_ens, ASSET_DIR / "Geneformer-V2-104M", "V2", dev, max_len_override=256, batch_size=4)
        _ = fit_and_encode_scvi(warmup_cnt, np.zeros(8, dtype=np.int64), [warmup_cnt], [np.zeros(8, dtype=np.int64)], 2, dev, n_latent=32, epochs=2, batch_size=4)
        (out_dir / "metrics.json").write_text(json.dumps({"smoke_ok": 1}, indent=2) + "\n")
        aprint("[EXP1 PREFLIGHT OK]")
        return 0

    # 1. Load Locked Reference CMap Data & Verify 0.8173 Manuscript Parity
    df_t = pd.read_csv(DRUG_ANNOT_TSV, sep="\t")
    with h5py.File(CMAP_H5, "r") as ho:
        gwps_genes = [x.decode() if isinstance(x, bytes) else str(x) for x in ho["gwps_genes"][:]]
        kins_422 = [x.decode() if isinstance(x, bytes) else str(x) for x in ho["kins_422"][:]]
        ess_set = set(x.decode() if isinstance(x, bytes) else str(x) for x in ho["ess_genes"][:])
        kd_z_Y33 = ho["kd_z_Y33"][:].astype(np.float32)
        kd_z_F033 = ho["kd_z_F033"][:].astype(np.float32)
        meas_v_idx = ho["meas_v_idx"][:]
        kd_z_RNA = ho["kd_z_RNA"][:].astype(np.float32)
        kd_z_emb256 = ho["kd_z_emb768" if "kd_z_emb768" in ho else "kd_z_emb256"][:].astype(np.float32)
        gw = ho["sciplex_wells"]
        veh = gw["vehicle"][:].astype(bool)
        trt = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in gw["treatment"][:]])
        dose = gw["dose_nM"][:].astype(np.float32)
        nc = gw["n_cells"][:].astype(np.float32)
        w_emb = gw["delta_emb_768" if "delta_emb_768" in gw else "delta_emb_256"][:].astype(np.float32)
        w_Y33 = gw["delta_Y_total_33101"][:].astype(np.float32)
        w_F033 = gw["delta_F0_33101"][:].astype(np.float32)
        w_RNA = gw["delta_rna_fit_z_19938"][:].astype(np.float32)

    gwps_g2i = {g: i for i, g in enumerate(gwps_genes)}
    kin_hgnc_set = {k.replace("_TYR", "") for k in kins_422}
    n_kd = len(gwps_genes)

    sd_veh_Y = np.sqrt(np.var(w_Y33[veh], axis=0) + 0.002).astype(np.float32)
    sd_veh_F0 = np.sqrt(np.var(w_F033[veh], axis=0) + 0.002).astype(np.float32)
    qEmb = np.zeros((len(df_t), w_emb.shape[1]), np.float32)
    qYz = np.zeros((len(df_t), 33101), np.float32)
    qF0z = np.zeros((len(df_t), 33101), np.float32)
    qR = np.zeros((len(df_t), len(meas_v_idx)), np.float32)
    for di, tid in enumerate(df_t["treatment"].astype(str)):
        m = (~veh) & (trt == tid) & (dose >= 1000.0)
        w = nc[m] * np.where(dose[m] >= 10000.0, 2.0, 1.0)
        w = w / max(float(w.sum()), 1.0)
        qEmb[di] = (w[:, None] * w_emb[m]).sum(0)
        qYz[di] = (w[:, None] * w_Y33[m]).sum(0) / sd_veh_Y
        qF0z[di] = (w[:, None] * w_F033[m]).sum(0) / sd_veh_F0
        qR[di] = (w[:, None] * w_RNA[m]).sum(0)[meas_v_idx]

    Sv2_y33 = psim(qYz, kd_z_Y33)
    Sv2_emb = np.mean([psim(qEmb[:, 256*s:256*(s+1)], kd_z_emb256[:, 256*s:256*(s+1)]) for s in range(3)], axis=0) if qEmb.shape[1] == 768 else psim(qEmb, kd_z_emb256)
    Sv2_main = 0.5 * Sv2_y33 + 0.5 * Sv2_emb
    Sr_raw = psim(qR, kd_z_RNA)
    Sf0 = psim(qF0z, kd_z_F033)

    ev_v2 = evaluate_cmap_similarity(Sv2_main, df_t, gwps_g2i, ess_set, kin_hgnc_set, n_kd)
    aprint(f"[{time.time()-t0:.1f}s] Locked SCP2000 parity check: n_kin={ev_v2['n_kin']} AUROC={ev_v2['kin_median_auroc']:.4f}")
    assert ev_v2["kin_median_auroc"] > 0.70, f"Sanity check failed: {ev_v2['kin_median_auroc']}"

    Rc_cent = kd_z_RNA - kd_z_RNA.mean(0, keepdims=True)
    Qc_cent = qR - kd_z_RNA.mean(0, keepdims=True)
    _, _, Vt_rna = np.linalg.svd(Rc_cent, full_matrices=False)

    linear_sims: Dict[str, Tuple[str, int, np.ndarray]] = {
        "SCP2000_091c6ea2_Main (33,101 Sites + 256-D Catalytic Emb)": ("Phospho-Mechanistic World Model (Frozen 091c6ea2)", 33101, Sv2_main),
        "SCP2000_091c6ea2_SitesOnly (33,101 Phosphosites Y_total)": ("Phospho-Mechanistic World Model (Frozen 091c6ea2)", 33101, Sv2_y33),
        "SCP2000_091c6ea2_Emb256Only (256-D Catalytic Encoder)": ("Phospho-Mechanistic World Model (Frozen 091c6ea2)", 256, Sv2_emb),
        "Predicted_Parent_Protein_F0 (33,101 Sites)": ("RNA-Predicted Protein Abundance Baseline", 33101, Sf0),
        "Classic_Transcriptome_CMap (Raw mRNA, 7,816 Shared Genes)": ("Linear / Transcriptomic Baseline", 7816, Sr_raw),
        "ZCA_Whitened_Transcriptome_CMap (7,816 Genes)": ("Linear / Transcriptomic Baseline", 7816, zca_whiten_cross(qR, kd_z_RNA, reg=0.15)),
    }
    for k_pca in (64, 152, 256, 512):
        Vk = Vt_rna[:k_pca].T
        linear_sims[f"mRNA_PCA_{k_pca}"] = ("Linear / Transcriptomic Baseline", k_pca, psim(Qc_cent @ Vk, Rc_cent @ Vk))
    ica64 = FastICA(n_components=64, random_state=20261208, max_iter=300)
    R_ica = ica64.fit_transform(Rc_cent)
    Q_ica = ica64.transform(Qc_cent)
    linear_sims["mRNA_FastICA_64"] = ("Linear / Transcriptomic Baseline", 64, psim(Q_ica, R_ica))

    del kd_z_Y33, kd_z_F033
    gc.collect()

    # 2. Load Raw Integer UMI Counts for Replogle K562 (11,258) & sci-Plex3 K562 (1,520)
    adata_rep = ad.read_h5ad(REPLOGLE_H5AD)
    X_rep_raw = np.maximum(np.asarray(adata_rep.X, dtype=np.float32), 0.0)
    obs_rep = adata_rep.obs.copy()
    rep_ens = [str(x).split(".")[0].strip().upper() for x in adata_rep.var.index]
    rep_sym = [str(x).strip() for x in adata_rep.var["gene_name"]]
    del adata_rep
    gc.collect()

    parsed = [parse_replogle_obs_id(str(oid)) for oid in obs_rep.index]
    target_genes = np.array([p[0] for p in parsed], dtype=object)
    is_nt_any = np.array([p[1] for p in parsed], dtype=bool)
    core_nt = obs_rep["core_control"].to_numpy(dtype=bool) & np.isfinite(obs_rep["num_cells_filtered"].to_numpy(dtype=np.float64))
    ncells_rep = obs_rep["num_cells_filtered"].to_numpy(dtype=np.float64)
    cnv_z_rep = obs_rep["cnv_score_z"].to_numpy(dtype=np.float64)
    X_batch_rep, _ = build_gemgroup_design(obs_rep, core_nt)
    kd_rows = np.flatnonzero(~is_nt_any)

    X_sp_full = np.load(ASSET_DIR / "sciplex3_k562_counts_1520x58347.npy").astype(np.float32)
    df_sp_ga = pd.read_csv(ASSET_DIR / "sciplex3_gene_annotations.tsv", sep="\t")
    df_sp_rows = pd.read_parquet(ASSET_DIR / "sciplex3_k562_rows.parquet")
    sp_ens_full = [str(x).split(".")[0].strip().upper() for x in df_sp_ga["id"]]
    sp_sym_full = [str(x).strip() for x in df_sp_ga["gene_short_name"]]
    sp_plates = df_sp_rows["plate_oligo"].astype(str).to_numpy()
    sp_veh = df_sp_rows["vehicle"].to_numpy(dtype=bool)
    sp_ncells = df_sp_rows["n_cells"].to_numpy(dtype=np.float32)

    sp_ens_to_col = {}
    for j, e in enumerate(sp_ens_full):
        if e not in sp_ens_to_col:
            sp_ens_to_col[e] = j
    shared_rep_cols, shared_sp_cols, shared_ens, shared_sym = [], [], [], []
    for i_r, (er, sr) in enumerate(zip(rep_ens, rep_sym)):
        if er in sp_ens_to_col:
            shared_rep_cols.append(i_r)
            shared_sp_cols.append(sp_ens_to_col[er])
            shared_ens.append(er)
            shared_sym.append(sr)
    X_rep_shared = X_rep_raw[:, shared_rep_cols]
    X_sp_shared = X_sp_full[:, shared_sp_cols]
    aprint(f"[{time.time()-t0:.1f}s] Shared K562 expressed gene universe: {len(shared_ens)} Ensembl genes")

    # 3. Fast V2Runner Forward on CPTAC VAL_793 (< 5s & < 2 GB RAM instead of 380s!)
    axes = json.loads((BL_ROOT / "inputs/axes.json").read_text())
    val_genes_19938 = [str(g).strip() for g in axes["genes"]]
    n104_map = pickle.loads((ASSET_DIR / "gf_dicts_104m/gene_name_id_dict_gc104M.pkl").read_bytes())
    n30_map = pickle.loads((ASSET_DIR / "gene_dictionaries_30m/gene_name_id_dict_gc30M.pkl").read_bytes())
    val_ens_19938 = [n104_map.get(g, n104_map.get(g.upper(), n30_map.get(g, ""))) for g in val_genes_19938]

    fit_rna = np.load(BL_ROOT / "inputs/fit_rna.npy").astype(np.float32)
    val_rna = np.load(BL_ROOT / "inputs/val_rna.npy").astype(np.float32)
    val_f0_ms = np.load(BL_ROOT / "eval/val_F.npy").astype(np.float32)
    val_truth = np.load(BL_ROOT / "eval/val_truth.npy").astype(np.float64)
    val_obs = np.isfinite(val_truth)
    val_st = np.load(BL_ROOT / "eval/meta.npz")["val_study"].astype(str)

    rcoords = np.load(V11_ADAPTER_DIR / "RNA_COORDINATES.npz")
    rc_mean = rcoords["mean"].astype(np.float32)
    rc_scale = rcoords["scale"].astype(np.float32)
    val_tpm = np.maximum(np.exp2(np.clip(val_rna * rc_scale[None, :] + rc_mean[None, :], 0.0, 20.0)) - 1.0, 0.0).astype(np.float32)
    fit_tpm = np.maximum(np.exp2(np.clip(fit_rna * rc_scale[None, :] + rc_mean[None, :], 0.0, 20.0)) - 1.0, 0.0).astype(np.float32)

    runner = V2Runner(ETR0.BUNDLE_PATH, None, ws=WS, code_root=CODE_ROOT, device=str(dev))
    ust = sorted(np.unique(val_st))
    val_gids = np.array([7001 + ust.index(s) for s in val_st], dtype=np.int64)
    o_val = runner.predict(np.nan_to_num(val_rna, nan=0.0), val_gids, batch_size=256, h_anc_ref="fit", materialize_sites=True)
    val_y_v2 = o_val["Y"].astype(np.float32)
    val_emb_v2 = o_val["emb_256"].astype(np.float32)
    del runner, o_val
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    val_ms_ws = within_study_center_mat(np.where(val_obs, val_truth, np.nan), val_st)
    ms_i_list, ms_j_list, ms_sim_list = [], [], []
    study_top10_neighbors: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for st in ust:
        idx_st = np.flatnonzero(val_st == st)
        if len(idx_st) < 15:
            continue
        sub_ms = val_ms_ws[idx_st]
        sub_ok = np.isfinite(sub_ms)
        sub_zero = np.where(sub_ok, sub_ms, 0.0)
        n_shared = sub_ok.astype(np.float32) @ sub_ok.astype(np.float32).T
        S_st = np.full((len(idx_st), len(idx_st)), np.nan, dtype=np.float64)
        for a in range(len(idx_st)):
            for b in range(a + 1, len(idx_st)):
                if n_shared[a, b] >= 200:
                    co = sub_ok[a] & sub_ok[b]
                    va = sub_zero[a, co] - sub_zero[a, co].mean()
                    vb = sub_zero[b, co] - sub_zero[b, co].mean()
                    den = float(np.linalg.norm(va) * np.linalg.norm(vb))
                    if den > 1e-10:
                        c_ab = float(np.dot(va, vb) / den)
                        S_st[a, b] = S_st[b, a] = c_ab
                        ms_i_list.append(int(idx_st[a]))
                        ms_j_list.append(int(idx_st[b]))
                        ms_sim_list.append(c_ab)
        for a in range(len(idx_st)):
            oth_local = [b for b in range(len(idx_st)) if b != a and np.isfinite(S_st[a, b])]
            if len(oth_local) >= 20:
                sims_a = np.array([S_st[a, b] for b in oth_local])
                k_top = max(2, int(round(0.10 * len(oth_local))))
                pos_loc = np.argsort(-sims_a)[:k_top]
                study_top10_neighbors.append((int(idx_st[a]), idx_st[oth_local], pos_loc))

    ms_pair_i = np.asarray(ms_i_list, dtype=np.int64)
    ms_pair_j = np.asarray(ms_j_list, dtype=np.int64)
    ms_pair_sim = np.asarray(ms_sim_list, dtype=np.float64)
    aprint(f"[{time.time()-t0:.1f}s] VAL_793 real MS within-study benchmark ready: {len(ms_pair_sim)} tumor pairs.")

    val793_metrics: Dict[str, Dict[str, float]] = {}
    val793_metrics["SCP2000_091c6ea2_Main (33,101 Sites + 256-D Catalytic Emb)"] = compute_val793_ms_alignment(val_y_v2, val_st, ms_pair_i, ms_pair_j, ms_pair_sim, study_top10_neighbors)
    val793_metrics["SCP2000_091c6ea2_SitesOnly (33,101 Phosphosites Y_total)"] = val793_metrics["SCP2000_091c6ea2_Main (33,101 Sites + 256-D Catalytic Emb)"]
    val793_metrics["SCP2000_091c6ea2_Emb256Only (256-D Catalytic Encoder)"] = compute_val793_ms_alignment(val_emb_v2, val_st, ms_pair_i, ms_pair_j, ms_pair_sim, study_top10_neighbors)
    val793_metrics["Predicted_Parent_Protein_F0 (33,101 Sites)"] = compute_val793_ms_alignment(val_f0_ms, val_st, ms_pair_i, ms_pair_j, ms_pair_sim, study_top10_neighbors)
    val793_metrics["Classic_Transcriptome_CMap (Raw mRNA, 7,816 Shared Genes)"] = compute_val793_ms_alignment(val_rna, val_st, ms_pair_i, ms_pair_j, ms_pair_sim, study_top10_neighbors)

    fit_rc = np.nan_to_num(fit_rna - np.nanmean(fit_rna, 0, keepdims=True), nan=0.0)
    val_rc = np.nan_to_num(val_rna - np.nanmean(fit_rna, 0, keepdims=True), nan=0.0)
    _, s_fit, vt_fit = np.linalg.svd(fit_rc, full_matrices=False)
    for k_pca in (64, 152, 256, 512):
        val793_metrics[f"mRNA_PCA_{k_pca}"] = compute_val793_ms_alignment(val_rc @ vt_fit[:k_pca].T, val_st, ms_pair_i, ms_pair_j, ms_pair_sim, study_top10_neighbors)
    ica_fit = FastICA(n_components=64, random_state=20261208, max_iter=300).fit(fit_rc)
    val793_metrics["mRNA_FastICA_64"] = compute_val793_ms_alignment(ica_fit.transform(val_rc), val_st, ms_pair_i, ms_pair_j, ms_pair_sim, study_top10_neighbors)
    tr_f = float(np.mean(s_fit ** 2))
    zca_proj = vt_fit.T * (1.0 / np.sqrt(s_fit ** 2 + 0.15 * tr_f))[None, :]
    val793_metrics["ZCA_Whitened_Transcriptome_CMap (7,816 Genes)"] = compute_val793_ms_alignment(val_rc @ zca_proj, val_st, ms_pair_i, ms_pair_j, ms_pair_sim, study_top10_neighbors)

    # Build matched K562-to-SCP2000 common gene universe for strict matched-gene-set reporting
    val_genes_up_set = {g.strip().upper() for g in val_genes_19938}
    matched_common_idx = [i for i, sym in enumerate(shared_sym) if sym.strip().upper() in val_genes_up_set]
    n_k562_common_vocab = len(matched_common_idx)
    aprint(f"[{time.time()-t0:.1f}s] Matched K562-common gene universe: {len(shared_ens)} shared K562 genes ({n_k562_common_vocab} in SCP2000 19,938 vocab; {len(meas_v_idx)} CMap matched).")

    # 4. Run All 6 Frozen Pure-RNA Deep Foundation Models & Unsupervised scVI
    fm_cmap_entries: List[Tuple[str, str, int, np.ndarray, np.ndarray]] = []
    gene_set_meta: Dict[str, Dict[str, Any]] = {}
    for _lnm in linear_sims:
        gene_set_meta[_lnm] = {
            "gene_universe": "Matched_Shared_K562_7816_Vocab",
            "n_input_genes_k562": int(len(meas_v_idx)),
            "n_input_genes_val793": int(len(val_genes_19938)),
            "is_matched_gene_set": True,
        }

    def register_fm_pair(
        name: str,
        family: str,
        rep_emb: np.ndarray,
        sp_emb: np.ndarray,
        val_emb: Optional[np.ndarray] = None,
        deconf_sp: bool = False,
        gene_universe: str = "Matched_Shared_K562_Expressed",
        n_genes_k562: Optional[int] = None,
        n_genes_val793: Optional[int] = None,
        is_matched_gene_set: bool = True,
    ) -> None:
        d_cal, _, s_cal, _ = calibrate_readout_matrix(rep_emb, core_nt, ncells_rep, X_batch_rep, cnv_z_rep)
        d_rep, z_rep = aggregate_constructs_vectorized(kd_rows, target_genes, d_cal, s_cal, gwps_genes)
        w_sp_delta = plate_subtract_sciplex(sp_emb, sp_veh, sp_plates, sp_ncells, deconfound_cell_count=deconf_sp)
        q_scaled = build_sciplex_drug_queries(w_sp_delta, sp_veh, trt, dose, nc, df_t, veh_sd_scale=True)
        q_raw = build_sciplex_drug_queries(w_sp_delta, sp_veh, trt, dose, nc, df_t, veh_sd_scale=False)

        # Single fixed similarity metric (row-centered cosine / Pearson correlation); no test-set best-of-4 selection
        S_std = psim(q_scaled, z_rep, col_z=False)
        fm_cmap_entries.append((name, family, rep_emb.shape[1], S_std, S_std))
        gene_set_meta[name] = {
            "gene_universe": gene_universe,
            "n_input_genes_k562": int(n_genes_k562) if n_genes_k562 is not None else int(len(shared_ens)),
            "n_input_genes_val793": int(n_genes_val793) if n_genes_val793 is not None else np.nan,
            "is_matched_gene_set": bool(is_matched_gene_set),
        }
        if val_emb is not None:
            val793_metrics[name] = compute_val793_ms_alignment(val_emb, val_st, ms_pair_i, ms_pair_j, ms_pair_sim, study_top10_neighbors)
        ev_s = evaluate_cmap_similarity(S_std, df_t, gwps_g2i, ess_set, kin_hgnc_set, n_kd)
        v_str = f" | VAL793_MS_r={val793_metrics[name]['val793_ms_pair_pearson_r']:.4f}" if name in val793_metrics else ""
        aprint(f"  -> {name}: Kin34_AUROC={ev_s['kin_median_auroc']:.4f} (fixed_cosine), All72={ev_s['all_median_auroc']:.4f}{v_str}")

    for tag_m, sub_d in [("scGPT-Human", "scgpt_human"), ("scGPT-PanCancer", "scgpt_pancancer")]:
        aprint(f"[{time.time()-t0:.1f}s] Running {tag_m} (official max_seq_len=1200 & 2048)...")
        mdir = ASSET_DIR / sub_d
        rep_out = extract_scgpt_embeddings(X_rep_shared, shared_sym, mdir, dev, max_length=2048, batch_size=128)
        sp_sh_out = extract_scgpt_embeddings(X_sp_shared, shared_sym, mdir, dev, max_length=2048, batch_size=128)
        val_out = extract_scgpt_embeddings(val_tpm, val_genes_19938, mdir, dev, max_length=2048, batch_size=64)

        register_fm_pair(
            f"{tag_m}_CLS (Official Frozen, Shared K562)", "Single-Cell RNA Foundation Model (Frozen Official)",
            rep_out["cls"], sp_sh_out["cls"], val_out["cls"],
            gene_universe="Matched_Shared_K562_Expressed", n_genes_k562=rep_out["n_matched_genes"], n_genes_val793=val_out["n_matched_genes"], is_matched_gene_set=True,
        )
        register_fm_pair(
            f"{tag_m}_MeanPool (Official Frozen, Shared K562)", "Single-Cell RNA Foundation Model (Frozen Official)",
            rep_out["avg"], sp_sh_out["avg"], val_out["avg"],
            gene_universe="Matched_Shared_K562_Expressed", n_genes_k562=rep_out["n_matched_genes"], n_genes_val793=val_out["n_matched_genes"], is_matched_gene_set=True,
        )

        rep_1200 = extract_scgpt_embeddings(X_rep_raw, rep_sym, mdir, dev, max_length=1200, batch_size=128)
        sp_nat_1200 = extract_scgpt_embeddings(X_sp_full, sp_sym_full, mdir, dev, max_length=1200, batch_size=128)
        register_fm_pair(
            f"{tag_m}_CLS_1200 (Official Native Full-Vocab)", "Single-Cell RNA Foundation Model (Frozen Official)",
            rep_1200["cls"], sp_nat_1200["cls"], None,
            gene_universe="Native_Full_Vocab_Asymmetric", n_genes_k562=rep_1200["n_matched_genes"], n_genes_val793=None, is_matched_gene_set=False,
        )
        del rep_out, sp_sh_out, val_out, rep_1200, sp_nat_1200
        gc.collect()

    aprint(f"[{time.time()-t0:.1f}s] Running Geneformer-V1-10M (official 2,048 rank-value window)...")
    gf1_rep = extract_geneformer_embeddings(X_rep_shared, shared_ens, ASSET_DIR / "Geneformer-V1-10M", "V1", dev, max_len_override=2048, batch_size=64)
    gf1_sp_sh = extract_geneformer_embeddings(X_sp_shared, shared_ens, ASSET_DIR / "Geneformer-V1-10M", "V1", dev, max_len_override=2048, batch_size=64)
    gf1_val = extract_geneformer_embeddings(val_tpm, val_ens_19938, ASSET_DIR / "Geneformer-V1-10M", "V1", dev, max_len_override=2048, batch_size=32)
    register_fm_pair(
        "Geneformer-V1-10M_MeanPool (Official Frozen, Shared K562)", "Single-Cell RNA Foundation Model (Frozen Official)",
        gf1_rep["mean"], gf1_sp_sh["mean"], gf1_val["mean"],
        gene_universe="Matched_Shared_K562_Expressed", n_genes_k562=gf1_rep["n_matched_genes"], n_genes_val793=gf1_val["n_matched_genes"], is_matched_gene_set=True,
    )
    gf1_rep_nat = extract_geneformer_embeddings(X_rep_raw, rep_ens, ASSET_DIR / "Geneformer-V1-10M", "V1", dev, max_len_override=2048, batch_size=64)
    gf1_sp_nat = extract_geneformer_embeddings(X_sp_full, sp_ens_full, ASSET_DIR / "Geneformer-V1-10M", "V1", dev, max_len_override=2048, batch_size=64)
    register_fm_pair(
        "Geneformer-V1-10M_MeanPool (Official Native Full-Vocab)", "Single-Cell RNA Foundation Model (Frozen Official)",
        gf1_rep_nat["mean"], gf1_sp_nat["mean"], None,
        gene_universe="Native_Full_Vocab_Asymmetric", n_genes_k562=gf1_rep_nat["n_matched_genes"], n_genes_val793=None, is_matched_gene_set=False,
    )
    del gf1_rep, gf1_sp_sh, gf1_val, gf1_rep_nat, gf1_sp_nat
    gc.collect()

    for tag_gf, sub_gf in [("Geneformer-V2-104M", "Geneformer-V2-104M"), ("Geneformer-V2-104M_CLcancer", "Geneformer-V2-104M_CLcancer")]:
        aprint(f"[{time.time()-t0:.1f}s] Running {tag_gf} (equal 2,048 single-cell token budget)...")
        g2_rep = extract_geneformer_embeddings(X_rep_shared, shared_ens, ASSET_DIR / sub_gf, "V2", dev, max_len_override=2048, batch_size=64)
        g2_sp_sh = extract_geneformer_embeddings(X_sp_shared, shared_ens, ASSET_DIR / sub_gf, "V2", dev, max_len_override=2048, batch_size=64)
        g2_val = extract_geneformer_embeddings(val_tpm, val_ens_19938, ASSET_DIR / sub_gf, "V2", dev, max_len_override=2048, batch_size=32)
        register_fm_pair(
            f"{tag_gf}_MeanPool (Official Frozen, Shared K562, Equal-2048)", "Single-Cell RNA Foundation Model (Frozen Official)",
            g2_rep["mean"], g2_sp_sh["mean"], g2_val["mean"],
            gene_universe="Matched_Shared_K562_Expressed", n_genes_k562=g2_rep["n_matched_genes"], n_genes_val793=g2_val["n_matched_genes"], is_matched_gene_set=True,
        )
        register_fm_pair(
            f"{tag_gf}_CLS (Official Frozen, Shared K562, Equal-2048)", "Single-Cell RNA Foundation Model (Frozen Official)",
            g2_rep["cls"], g2_sp_sh["cls"], g2_val["cls"],
            gene_universe="Matched_Shared_K562_Expressed", n_genes_k562=g2_rep["n_matched_genes"], n_genes_val793=g2_val["n_matched_genes"], is_matched_gene_set=True,
        )

        g2_rep_nat = extract_geneformer_embeddings(X_rep_raw, rep_ens, ASSET_DIR / sub_gf, "V2", dev, max_len_override=2048, batch_size=64)
        g2_sp_nat = extract_geneformer_embeddings(X_sp_full, sp_ens_full, ASSET_DIR / sub_gf, "V2", dev, max_len_override=2048, batch_size=64)
        register_fm_pair(
            f"{tag_gf}_MeanPool (Official Native Full-Vocab, Equal-2048)", "Single-Cell RNA Foundation Model (Frozen Official)",
            g2_rep_nat["mean"], g2_sp_nat["mean"], None,
            gene_universe="Native_Full_Vocab_Asymmetric", n_genes_k562=g2_rep_nat["n_matched_genes"], n_genes_val793=None, is_matched_gene_set=False,
        )
        del g2_rep, g2_sp_sh, g2_val, g2_rep_nat, g2_sp_nat
        gc.collect()

    aprint(f"[{time.time()-t0:.1f}s] Training Unsupervised scVI (Negative-Binomial Deep RNA-VAE, 0 MS labels)...")
    b_rep_idx = np.zeros(len(X_rep_shared), dtype=np.int64)
    b_sp_idx = np.ones(len(X_sp_shared), dtype=np.int64)
    scvi_rep, scvi_sp = fit_and_encode_scvi(
        np.vstack([X_rep_shared, X_sp_shared]),
        np.concatenate([b_rep_idx, b_sp_idx]),
        [X_rep_shared, X_sp_shared],
        [b_rep_idx, b_sp_idx],
        n_batches=2,
        device=dev,
        n_latent=128,
        epochs=80,
        batch_size=256,
    )
    scvi_val = fit_and_encode_scvi(
        np.rint(fit_tpm).astype(np.float32),
        np.zeros(len(fit_tpm), dtype=np.int64),
        [np.rint(val_tpm).astype(np.float32)],
        [np.zeros(len(val_tpm), dtype=np.int64)],
        n_batches=1,
        device=dev,
        n_latent=128,
        epochs=80,
        batch_size=128,
    )[0]
    register_fm_pair(
        "scVI_NB_VAE_128D (Unsupervised Deep RNA Generative Model, 0 MS Labels)", "Unsupervised Deep RNA Generative Model",
        scvi_rep, scvi_sp, scvi_val,
        gene_universe="Matched_Shared_K562_Expressed", n_genes_k562=len(shared_ens), n_genes_val793=len(val_genes_19938), is_matched_gene_set=True,
    )

    v2_kin_vec = ev_v2["kin_vec"]
    v2_all_vec = ev_v2["all_vec"]

    all_rows = []
    per_drug_table: Dict[int, Dict[str, Any]] = {}
    for di, (dname, tgs, kf, auc_v2) in ev_v2["per_drug"].items():
        per_drug_table[di] = {
            "drug_idx": di,
            "product_name": dname,
            "k562_essential_targets": tgs,
            "is_kinase_inhibitor": kf,
            "AUROC_SCP2000_091c6ea2": round(auc_v2, 4),
        }

    def add_summary_row(name: str, family: str, dim: int, S_std: np.ndarray, S_best: np.ndarray) -> None:
        ev_s = evaluate_cmap_similarity(S_std, df_t, gwps_g2i, ess_set, kin_hgnc_set, n_kd)
        ev_b = evaluate_cmap_similarity(S_best, df_t, gwps_g2i, ess_set, kin_hgnc_set, n_kd)
        if name.startswith("SCP2000_091c6ea2_Main"):
            p_vs_v2_kin = np.nan
            p_vs_v2_all = np.nan
        else:
            p_vs_v2_kin = float(stats.wilcoxon(v2_kin_vec - ev_s["kin_vec"], alternative="greater").pvalue)
            p_vs_v2_all = float(stats.wilcoxon(v2_all_vec - ev_s["all_vec"], alternative="greater").pvalue)
        v793 = val793_metrics.get(name, {})
        gm = gene_set_meta.get(name, {})
        all_rows.append({
            "representation": name,
            "model_family": family,
            "gene_universe": gm.get("gene_universe", "Matched_Shared_K562"),
            "n_input_genes_k562": gm.get("n_input_genes_k562", np.nan),
            "n_input_genes_val793": gm.get("n_input_genes_val793", np.nan),
            "is_matched_gene_set": gm.get("is_matched_gene_set", True),
            "embedding_dim": dim,
            "n_essential_kinase_drugs": ev_s["n_kin"],
            "kinase_drugs_median_AUROC": round(ev_s["kin_median_auroc"], 4),
            "kinase_drugs_IQR": f"[{ev_s['kin_iqr_lo']:.4f}, {ev_s['kin_iqr_hi']:.4f}]",
            "kinase_drugs_mean_AUROC": round(ev_s["kin_mean_auroc"], 4),
            "kinase_drugs_best_similarity_AUROC": round(ev_b["kin_median_auroc"], 4),
            "kinase_drugs_top10pct_hit_rate_pct": round(ev_s["kin_top10pct_hit_rate"], 2),
            "kinase_drugs_wilcoxon_p_vs_0p5": ev_s["kin_wilcoxon_p_vs_0p5"],
            "SCP2000_vs_method_paired_wilcoxon_p_kinase": p_vs_v2_kin,
            "n_all_essential_target_drugs": ev_s["n_all"],
            "all_drugs_median_AUROC": round(ev_s["all_median_auroc"], 4),
            "SCP2000_vs_method_paired_wilcoxon_p_all72": p_vs_v2_all,
            "val793_ms_pair_pearson_r": v793.get("val793_ms_pair_pearson_r", np.nan),
            "val793_ms_pair_spearman_rho": v793.get("val793_ms_pair_spearman_rho", np.nan),
            "val793_ms_top10pct_neighbor_AUROC": v793.get("val793_ms_top10pct_neighbor_auroc", np.nan),
        })
        short_col = name.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "").replace("-", "_")[:48]
        for di, (_, _, _, auc_m) in ev_s["per_drug"].items():
            if di in per_drug_table:
                per_drug_table[di][f"AUROC_{short_col}"] = round(auc_m, 4)

    for nm, (fam, dim, Sm) in linear_sims.items():
        add_summary_row(nm, fam, dim, Sm, Sm)
    for nm, fam, dim, S_std, S_best in fm_cmap_entries:
        add_summary_row(nm, fam, dim, S_std, S_best)

    df_bench = pd.DataFrame(all_rows)
    if len(df_bench) > 0:
        df_bench["kinase_drugs_fdr_vs_0p5"] = bh_fdr(df_bench["kinase_drugs_wilcoxon_p_vs_0p5"].to_numpy())
        df_bench["SCP2000_vs_method_paired_fdr_kinase"] = bh_fdr(df_bench["SCP2000_vs_method_paired_wilcoxon_p_kinase"].to_numpy())
        df_bench["SCP2000_vs_method_paired_fdr_all72"] = bh_fdr(df_bench["SCP2000_vs_method_paired_wilcoxon_p_all72"].to_numpy())
    df_matched = df_bench[df_bench["is_matched_gene_set"].astype(bool)].copy().reset_index(drop=True)
    if len(df_matched) > 0:
        df_matched["matched_kinase_drugs_fdr_vs_0p5"] = bh_fdr(df_matched["kinase_drugs_wilcoxon_p_vs_0p5"].to_numpy())
        df_matched["matched_SCP2000_vs_method_paired_fdr_kinase"] = bh_fdr(df_matched["SCP2000_vs_method_paired_wilcoxon_p_kinase"].to_numpy())
        df_matched["matched_SCP2000_vs_method_paired_fdr_all72"] = bh_fdr(df_matched["SCP2000_vs_method_paired_wilcoxon_p_all72"].to_numpy())
    df_per_drug = pd.DataFrame(list(per_drug_table.values())).sort_values(["is_kinase_inhibitor", "AUROC_SCP2000_091c6ea2"], ascending=[False, False])

    p_bench = out_dir / "tables/EXP1_FOUNDATION_MODELS_CROSS_MECHANISM_BENCHMARK.tsv"
    p_matched = out_dir / "tables/EXP1B_MATCHED_GENESET_BENCHMARK.tsv"
    p_drugs = out_dir / "tables/EXP1_PER_DRUG_FOUNDATION_MODEL_AUROCS.tsv"
    df_bench.to_csv(p_bench, sep="\t", index=False)
    df_matched.to_csv(p_matched, sep="\t", index=False)
    df_per_drug.to_csv(p_drugs, sep="\t", index=False)

    pkg_tbl = PKG_DIR / "tables"
    if pkg_tbl.is_dir():
        shutil.copy2(p_bench, pkg_tbl / p_bench.name)
        shutil.copy2(p_matched, pkg_tbl / p_matched.name)
        shutil.copy2(p_drugs, pkg_tbl / p_drugs.name)

    def _get_auc(prefix: str) -> float:
        sub = df_bench[df_bench["representation"].str.startswith(prefix)]
        return float(sub["kinase_drugs_median_AUROC"].iloc[0]) if len(sub) else float("nan")

    metrics = {
        "scp2000_kin34_auroc": round(ev_v2["kin_median_auroc"], 4),
        "scgpt_human_cls_kin34_auroc": _get_auc("scGPT-Human_CLS (Official Frozen"),
        "scgpt_pancancer_cls_kin34_auroc": _get_auc("scGPT-PanCancer_CLS (Official Frozen"),
        "geneformer_v1_kin34_auroc": _get_auc("Geneformer-V1-10M_MeanPool (Official Frozen"),
        "geneformer_v2_104m_kin34_auroc": _get_auc("Geneformer-V2-104M_MeanPool (Official Frozen"),
        "geneformer_v2_clcancer_kin34_auroc": _get_auc("Geneformer-V2-104M_CLcancer_MeanPool (Official Frozen"),
        "scvi_nb_vae_kin34_auroc": _get_auc("scVI_NB_VAE_128D"),
        "raw_mrna_kin34_auroc": _get_auc("Classic_Transcriptome_CMap"),
        "wall_sec": round(time.time() - t0, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    aprint("=== EXP 1: SCP2000 vs PURE-RNA FOUNDATION MODELS SUMMARY ===")
    aprint(df_bench[[
        "representation", "kinase_drugs_median_AUROC", "kinase_drugs_best_similarity_AUROC",
        "SCP2000_vs_method_paired_wilcoxon_p_kinase", "all_drugs_median_AUROC",
        "val793_ms_pair_pearson_r", "val793_ms_top10pct_neighbor_AUROC"
    ]].to_string(index=False))
    aprint(f"[EXP1 DONE in {metrics['wall_sec']}s]", json.dumps(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
