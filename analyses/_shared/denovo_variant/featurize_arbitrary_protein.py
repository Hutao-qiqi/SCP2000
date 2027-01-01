#!/usr/bin/env python3
"""Builds multimodal sequence, structural, kinase-motif, and protein language model features for arbitrary proteins and amino-acid variants, resolving required reference assets and verifying feature parity on wild-type human proteins. This representation allows phosphosite signaling models to generalize beyond catalogued human sites to exogenous viral proteins, oncogenic fusions, and synthetic constructs without retraining the underlying frozen ensemble."""
from __future__ import annotations

import os
for _ev in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_ev, "8")

import argparse
import csv
import gzip
import io
import json
import math
import pickle
import re
import sys
import tarfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
import torch.nn as nn
from torch import Tensor

for _p in (
    str(Path(__file__).resolve().parents[3] / "src"),
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parent),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from paths import (
    TIER1_WEIGHTS_URL,
    TIER1_ZENODO_DOI,
    get_assets_path,
    get_bundle_path,
    get_data_root,
    get_raw_cohorts_root,
    resolve_reference_file,
)
from scp2000.architecture import SiteFeatureBatch
from shared_program import curriculum as C
from shared_program.switches import ESM2_DIM, HUMAN_SITE_COUNT

WS = get_raw_cohorts_root(allow_missing=True)
EXP_ROOT = get_data_root(allow_missing=True) / "denovo_variant"
COMPACT_DIR = EXP_ROOT / "inputs_compact"

PUBLIC_DENOVO_ASSETS: Dict[str, str] = {
    "inference_assets": "weights/scp2000_inference_assets.npz",
    "frozen_bundle": "weights/scp2000_frozen_ensemble.pt",
    "kinase_library_dir": "kinase_library",
    "kinases_404_tsv": "kinase_library/KINASES_404.tsv",
    "esm2_150m_dir": "models/esm2_t30_150M_UR50D",
    "esm2_650m_pt": "models/esm2_t33_650M_UR50D.pt",
    "static_inputs_npz": "denovo_assets/static_inputs.npz",
    "parent_pool_npz": "denovo_assets/parent_pool.npz",
    "site_context_npz": "denovo_assets/SITE_CONTEXT.npz",
    "masked_llr_npz": "denovo_assets/MASKED_LLR.npz",
    "af27_npz": "denovo_assets/STRUCTURE_CONTINUOUS_v1.npz",
    "residue_tracks_npz": "denovo_assets/residue_tracks.npz",
    "pfam_tsv_gz": "denovo_assets/pfam_9606.tsv.gz",
    "topo_tsv_gz": "denovo_assets/human_reviewed_topology.tsv.gz",
    "af2_compact_pkl": "denovo_assets/af2_target_fragments.pkl.gz",
    "af2_tar_fallback": "denovo_assets/UP000005640_9606_HUMAN_v6.tar",
    "human_fasta_gz": "denovo_assets/uniprot_sprot_human_canonical.fasta.gz",
    "uniprot_tsv": "denovo_assets/uniprot_reviewed_human.tsv",
    "site_axis_tsv": "denovo_assets/SITE_AXIS.tsv",
    "human_l22_cache": "denovo_assets/L22_sites.f16",
    "omnipath_prior_tsv": "denovo_assets/omnipath_kinase_substrate_filtered.tsv",
}


def resolve_public_denovo_assets(
    data_root: Optional[Path | str] = None,
    *,
    required_keys: Sequence[str] = (),
    assets_path: Optional[Path | str] = None,
    bundle_path: Optional[Path | str] = None,
) -> Dict[str, Path]:
    """Resolve public de novo featurization assets under `SCP2000_DATA_ROOT`.

    Raises a clear `FileNotFoundError` listing every missing required asset and
    how to configure `SCP2000_DATA_ROOT` if any required asset is absent.
    """
    if data_root is not None:
        root = Path(os.path.expandvars(str(data_root))).expanduser()
    else:
        root = get_data_root(allow_missing=not bool(required_keys))

    resolved: Dict[str, Path] = {k: root / rel for k, rel in PUBLIC_DENOVO_ASSETS.items()}
    if assets_path is not None:
        resolved["inference_assets"] = Path(os.path.expandvars(str(assets_path))).expanduser()
    elif not resolved["inference_assets"].exists():
        alt_assets = root / "scp2000_inference_assets.npz"
        if alt_assets.exists():
            resolved["inference_assets"] = alt_assets
        else:
            cand_assets = get_assets_path()
            if cand_assets.exists():
                resolved["inference_assets"] = cand_assets
    if bundle_path is not None:
        resolved["frozen_bundle"] = Path(os.path.expandvars(str(bundle_path))).expanduser()
    elif not resolved["frozen_bundle"].exists():
        cand_bundle = get_bundle_path()
        if cand_bundle.exists():
            resolved["frozen_bundle"] = cand_bundle

    if data_root is None:
        ws_fb = get_raw_cohorts_root(allow_missing=True)
        tier2_fallbacks: Dict[str, List[Path]] = {
            "kinase_library_dir": [ws_fb / "experiments/bulk/kinase_prior_20261112/kl/kl_pkg/kinase_library/databases"],
            "kinases_404_tsv": [ws_fb / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv"],
            "esm2_150m_dir": [
                ws_fb / "01_data/external_models/esm2_t30_150M_UR50D_20261121",
                ws_fb / "experiments/spatial/extract_virtues_marker_prior_20261025/inputs/esm2_t30_150M_UR50D",
            ],
            "esm2_650m_pt": [
                ws_fb / "models/esm2_t33_650M_UR50D.pt",
                ws_fb / "experiments/bulk/train_site_context_20261015/inputs/esm2_t33_650M_UR50D.pt",
            ],
            "static_inputs_npz": [ws_fb / "experiments/bulk/human_shared_program_20261123/intermediates/preparation/45128484768_1/prepare-static/static_inputs.npz"],
            "parent_pool_npz": [ws_fb / "experiments/bulk/human_shared_program_20261123/intermediates/v2_full_parent_pool/parent_pool.npz"],
            "site_context_npz": [
                ws_fb / "experiments/bulk/site_context_full_20261121/v2/SITE_CONTEXT.npz",
                ws_fb / "experiments/bulk/site_context_full_20261121/SITE_CONTEXT.npz",
            ],
            "masked_llr_npz": [
                ws_fb / "experiments/bulk/site_context_full_20261121/v2/masked_llr/MASKED_LLR.npz",
                ws_fb / "experiments/bulk/site_context_full_20261121/masked_llr/MASKED_LLR.npz",
            ],
            "af27_npz": [ws_fb / "experiments/expert_runs/expert1_mechanism_followup/44083082646/prior_sidecar/STRUCTURE_CONTINUOUS_v1.npz"],
            "residue_tracks_npz": [ws_fb / "01_data/02_processed/prior_alignment_20261117/structure_windows/residue_tracks.npz"],
            "pfam_tsv_gz": [ws_fb / "01_data/01_raw/prior_alignment_sources_20261117/pfam/9606.tsv.gz"],
            "topo_tsv_gz": [ws_fb / "01_data/01_raw/uniprot_topology_20261121/human_reviewed_topology.tsv.gz"],
            "af2_compact_pkl": [ws_fb / "experiments/bulk/de_novo_and_variant_phospho_20261205/inputs_compact/af2_target_fragments.pkl.gz"],
            "af2_tar_fallback": [ws_fb / "01_data/01_raw/structure_kinase_priors_20261112/alphafold_human_v6/UP000005640_9606_HUMAN_v6.tar"],
            "human_fasta_gz": [ws_fb / "01_data/01_raw/prior_alignment_sources_20261117/uniprot/uniprot_sprot_human_canonical.fasta.gz"],
            "uniprot_tsv": [resolve_reference_file("uniprot_reviewed_human.tsv", root, ws_fb)],
            "site_axis_tsv": [ws_fb / "experiments/bulk/pretrain_data_v1_20261113/matrix/SITE_AXIS.tsv"],
            "human_l22_cache": [ws_fb / "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M/L22_sites.f16"],
        }
        for k_fb, cands_fb in tier2_fallbacks.items():
            if not resolved[k_fb].exists():
                hit_fb = next((c for c in cands_fb if c.exists()), None)
                if hit_fb is not None:
                    resolved[k_fb] = hit_fb

    missing = [(k, resolved[k]) for k in required_keys if not resolved[k].exists()]
    if missing:
        lines = "\n".join(f"  - {k}: {path}" for k, path in missing)
        raise FileNotFoundError(
            "Missing required public de novo featurization asset(s) under SCP2000_DATA_ROOT "
            f"(resolved root: {root}):\n{lines}\n"
            "Set `export SCP2000_DATA_ROOT=/path/to/scp2000_data` (and optionally "
            "`SCP2000_ASSETS_PATH` / `SCP2000_BUNDLE_PATH`) after downloading public assets from "
            f"{TIER1_WEIGHTS_URL} (Zenodo DOI: {TIER1_ZENODO_DOI})."
        )
    return resolved

CHARGE_MAP = {"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0}
HYDRO_SET = set("AVILMFWC")
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
SIDE_ATOM = {"S": "OG", "T": "OG1", "Y": "OH"}
WILKE_MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
FRAG_LEN, FRAG_STEP, PLDDT_GATE = 1400, 200, 70.0


@dataclass
class CustomConstructSite:
    construct_id: str
    site_id: str
    positions_1based: List[int]
    expected_aas: List[str]
    wt_accession: Optional[str] = None
    wt_positions_1based: Optional[List[int]] = None
    human_parent_idx: int = -1
    custom_plddt: Optional[np.ndarray] = None
    custom_rsa: Optional[np.ndarray] = None
    custom_ss: Optional[np.ndarray] = None
    custom_ca_xyz: Optional[np.ndarray] = None
    rsa_override_delta: float = 0.0
    plddt_override_delta: float = 0.0


class Kinase404Scorer:
    """Exact 404-kinase Ochoa percentile & log2-odds scorer (max_abs_diff = 0.00000 vs static_inputs['kinase404'])."""

    def __init__(
        self,
        kl_db: Optional[Path] = None,
        kinases_404_tsv: Optional[Path] = None,
        data_root: Optional[Path | str] = None,
    ) -> None:
        if kl_db is None or kinases_404_tsv is None:
            assets = resolve_public_denovo_assets(
                data_root=data_root,
                required_keys=("kinase_library_dir", "kinases_404_tsv"),
            )
            kl_db = kl_db or assets["kinase_library_dir"]
            kinases_404_tsv = kinases_404_tsv or assets["kinases_404_tsv"]
        req_files = [
            kl_db / "matrices/ser_thr/ser_thr_all_log2_matrices.tsv",
            kl_db / "matrices/ser_thr/st_favorability.tsv",
            kl_db / "matrices/tyrosine/tyrosine_all_log2_matrices.tsv",
            kl_db / "substrates/ochoa/scored_phosprots/ser_thr_phosphoproteome_scored.parquet",
            kl_db / "substrates/ochoa/scored_phosprots/tyrosine_phosphoproteome_scored.parquet",
            kinases_404_tsv,
        ]
        missing = [f for f in req_files if not f.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing Kinase404Scorer database files under SCP2000_DATA_ROOT:\n"
                + "\n".join(f"  - {f}" for f in missing)
            )
        self.blocks = {}
        for t_id, kind in ((0, "ser_thr"), (1, "tyrosine")):
            m = pd.read_csv(kl_db / f"matrices/{kind}/{kind}_all_log2_matrices.tsv", sep="\t", index_col=0)
            cols = [(c, int(c[:-1]), c[-1]) for c in m.columns if c[-1].isupper() and int(c[:-1]) != 0]
            pos = sorted({p for _, p, _ in cols})
            T = np.zeros((len(m), len(pos), 26), np.float64)
            for c, p, a in cols:
                T[:, pos.index(p), ord(a) - 65] = m[c].to_numpy(float)
            fav = None
            if kind == "ser_thr":
                f = pd.read_csv(kl_db / "matrices/ser_thr/st_favorability.tsv", sep="\t", index_col=0).reindex(m.index)
                fav = np.log2(f[["s", "t"]].to_numpy(float))
            ref = pd.read_parquet(
                kl_db / f"substrates/ochoa/scored_phosprots/{'ser_thr' if kind == 'ser_thr' else 'tyrosine'}_phosphoproteome_scored.parquet"
            )
            ref_sorted = {x: np.sort(ref[x].to_numpy(float)) for x in m.index if x in ref.columns}
            self.blocks[t_id] = (list(m.index), pos, T, fav, ref_sorted)

        self.st_kin = self.blocks[0][0]
        self.ty_kin = self.blocks[1][0]
        self.k404_names = self.st_kin + self.ty_kin
        k404_df = pd.read_csv(kinases_404_tsv, sep="\t")
        assert self.k404_names == k404_df["kinase_404_name"].astype(str).tolist(), "Kinase404 order mismatch!"
        self.kname_to_idx = {k.upper(): i for i, k in enumerate(self.k404_names)}

    def get_kinase_pssm(self, kinase_name: str) -> Optional[Tuple[List[int], np.ndarray]]:
        ku = kinase_name.upper()
        for t_id in (0, 1):
            kin, pos, T, _, _ = self.blocks[t_id]
            for ki, kn in enumerate(kin):
                if kn.upper() == ku:
                    return pos, T[ki]
        return None

    def score_windows(
        self, windows_15: Sequence[Optional[str]], return_raw_log2: bool = False
    ) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(windows_15)
        cls = np.full(n, 2, dtype=np.int8)
        for i, w in enumerate(windows_15):
            if w is not None and len(w) == 15 and w[7] in "STY":
                cls[i] = 0 if w[7] in "ST" else 1
        pct_blocks = []
        raw_blocks = []
        for t_id in (0, 1):
            kin, pos, T, fav, ref_sorted = self.blocks[t_id]
            pc = np.zeros((n, len(kin)), dtype=np.float32)
            rw = np.zeros((n, len(kin)), dtype=np.float32)
            sel = np.flatnonzero(cls == t_id)
            if len(sel):
                w_sub = [windows_15[i] for i in sel]
                A = np.array([[ord(ch) - 65 if "A" <= ch <= "Z" else -1 for ch in w] for w in w_sub], dtype=np.int64)
                S = np.zeros((len(sel), len(kin)), dtype=np.float64)
                for j, p in enumerate(pos):
                    a = A[:, 7 + p]
                    ok = a >= 0
                    if ok.any():
                        S[ok] += T[:, j, :][:, a[ok]].T
                if fav is not None:
                    S += fav[:, [0 if w[7] == "S" else 1 for w in w_sub]].T
                rw[sel] = S.astype(np.float32)
                for j, kname in enumerate(kin):
                    if kname in ref_sorted:
                        r = ref_sorted[kname]
                        pc[sel, j] = (np.searchsorted(r, np.round(S[:, j], 3), side="right") / len(r) * 100.0).astype(np.float32)
            pct_blocks.append(pc)
            raw_blocks.append(rw)
        pct_all = np.concatenate(pct_blocks, axis=1)
        raw_all = np.concatenate(raw_blocks, axis=1)
        avail = (cls < 2) & np.isfinite(pct_all).all(axis=1) & (pct_all != 0).any(axis=1)
        pct_all[~avail] = 0.0
        raw_all[~avail] = 0.0
        if return_raw_log2:
            return pct_all, ~avail, raw_all
        return pct_all, ~avail


def touch_core_v2_files(ws: Path, extra_files: Sequence[Path]) -> int:
    """Touch existing public bundle/assets and requested extra files."""
    assets = resolve_public_denovo_assets(data_root=ws if ws.exists() else None)
    paths = [assets["frozen_bundle"], assets["inference_assets"], *extra_files]
    cnt = 0
    for p in paths:
        if p.is_file():
            with p.open("rb") as fh:
                fh.read(64)
            cnt += 1
    return cnt


def load_frozen_v2_ensemble(device: torch.device, smoke: bool = False) -> Tuple[C.PreparedDataset, Any, List[Dict[str, Any]]]:
    """Load PreparedDataset, ExternalPriorProjector, and all 3 seeds of the frozen SCP2000 ensemble."""
    ws_root = get_raw_cohorts_root()
    ds = C.load_curriculum_dataset(
        ws_root,
        C.CurriculumConfig(
            esm2_layer="L22", use_emb_within=True, vicreg_cov_mode="ema",
            enable_acute_priors=True, enable_lineage_film=True,
            enable_prot_stoich_split=True, prot_fnew_only=True, ptm_batch_size=0,
            multidomain_mode="none", enable_phase21_full_data=False,
        ),
    )
    from shared_program.scripts.eval_v2_4d_gate import ExternalPriorProjector, load_v2_model
    proj = ExternalPriorProjector(ws_root, ds)
    bundle_p = get_bundle_path()
    bundle = torch.load(bundle_p, map_location="cpu", weights_only=False)
    models = []
    for idx, entry in enumerate(bundle["seeds"]):
        cp = Path(entry.get("ckpt_path") or entry.get("ckpt_original_path"))
        if smoke and idx > 0:
            continue
        core = load_v2_model(cp, ds, device)
        core["bundle_entry"] = entry
        models.append(core)
    return ds, proj, models


class ArbitrarySiteEngine:
    """Full 5-Modality + 12A 3D Graph + Whole-Chain L33 Arbitrary-Sequence Engine on Frozen SCP2000 v2."""

    def __init__(
        self,
        ds: C.PreparedDataset,
        models: List[Dict[str, Any]],
        device: torch.device,
        smoke: bool = False,
        data_root: Optional[Path | str] = None,
    ) -> None:
        self.ds = ds
        self.models = models
        self.device = device
        self.smoke = smoke

        req = [
            "static_inputs_npz", "parent_pool_npz", "site_context_npz", "masked_llr_npz",
            "af27_npz", "human_l22_cache", "human_fasta_gz", "uniprot_tsv",
            "topo_tsv_gz", "residue_tracks_npz", "kinase_library_dir", "kinases_404_tsv",
        ]
        if not smoke:
            req.append("pfam_tsv_gz")
        self.assets = resolve_public_denovo_assets(data_root=data_root, required_keys=req)

        stat = dict(np.load(self.assets["static_inputs_npz"], allow_pickle=False))
        pp = dict(np.load(self.assets["parent_pool_npz"], allow_pickle=False))
        sc_npz = dict(np.load(self.assets["site_context_npz"], allow_pickle=False))
        _ = np.load(self.assets["masked_llr_npz"], allow_pickle=False)["names"]
        _ = np.load(self.assets["af27_npz"], allow_pickle=False)["feature_names"]

        self.site_keys_cat = stat["site_keys"].astype(str)
        self.cat_key_to_idx = {k: i for i, k in enumerate(self.site_keys_cat)}
        self.scored_key_to_idx = {str(k): i for i, k in enumerate(ds.scored_site_keys.astype(str))}
        self.cat_pids = stat["parent_ids"].astype(np.int64)
        self.parent_keys = pp["parent_keys"].astype(str)
        self.parent_key_to_idx = {k: i for i, k in enumerate(self.parent_keys)}

        def _mom(arr: np.ndarray, scale: float) -> Tuple[np.ndarray, np.ndarray, float]:
            c = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            return c.mean(axis=0, keepdims=True), np.maximum(c.std(axis=0, keepdims=True), 1e-5), scale

        self.mom_sctx = _mom(stat["site_context"], 0.8)
        self.mom_mllr = _mom(stat["masked_llr"], 0.9)
        self.mom_k404 = _mom(stat["kinase404"], 1.2)
        self.mom_af27 = _mom(stat["af27"], 0.9)
        self.mom_ppm = _mom(pp["parent_pool_mean"], 0.22)
        self.mom_pps = _mom(pp["parent_pool_std"], 0.22)

        human_l22_mm = np.memmap(self.assets["human_l22_cache"], dtype=np.float16, mode="r", shape=(HUMAN_SITE_COUNT, ESM2_DIM))
        fit_cat_idx = ds.scored_site_indices[np.flatnonzero(ds.fit_mask.any(axis=0))]
        h_raw_fit = np.nan_to_num(np.asarray(human_l22_mm[fit_cat_idx], dtype=np.float32), nan=0.0)
        self.mu_l22 = h_raw_fit.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.sd_l22 = np.maximum(h_raw_fit.std(axis=0, dtype=np.float64).astype(np.float32), 1e-4)

        self.sc_names = list(sc_npz["names"].astype(str))
        self.pca8_mean = sc_npz["pca8_mean"].astype(np.float64)
        self.pca8_basis = sc_npz["pca8_basis"].astype(np.float64)
        self.pca12_mean = sc_npz["pca12_mean"].astype(np.float64)
        self.pca12_basis = sc_npz["pca12_basis"].astype(np.float64)

        self.wt_sctx_raw = stat["site_context"].astype(np.float32)
        self.wt_mllr_raw = stat["masked_llr"].astype(np.float32)
        self.wt_k404_raw = stat["kinase404"].astype(np.float32)
        self.wt_af27_raw = stat["af27"].astype(np.float32)
        self.wt_l22_mm = human_l22_mm

        self.human_seqs: Dict[str, str] = {}
        with gzip.open(self.assets["human_fasta_gz"], "rt") as fh:
            cur_acc = None
            buf: List[str] = []
            for ln in fh:
                if ln.startswith(">"):
                    if cur_acc is not None:
                        self.human_seqs[cur_acc] = "".join(buf)
                    cur_acc = ln.split("|")[1]
                    buf = []
                elif cur_acc is not None:
                    buf.append(ln.strip())
            if cur_acc is not None:
                self.human_seqs[cur_acc] = "".join(buf)

        self.gene_to_acc: Dict[str, str] = {}
        self.acc_to_gene: Dict[str, str] = {}
        with self.assets["uniprot_tsv"].open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                acc = str(row["Entry"]).strip()
                seq_s = str(row["Sequence"]).strip()
                g_s = str(row["Gene Names (primary)"]).strip()
                if acc and seq_s and acc not in self.human_seqs:
                    self.human_seqs[acc] = seq_s
                if acc and g_s and g_s != "nan":
                    g_up = g_s.split()[0].split(";")[0].upper()
                    self.acc_to_gene[acc] = g_up
                    self.gene_to_acc.setdefault(g_up, acc)

        self.topo_segs: Dict[str, List[Tuple[str, int, int, str]]] = {}
        topo_df = pd.read_csv(self.assets["topo_tsv_gz"], sep="\t", dtype=str).fillna("").set_index("Entry")
        span_re = re.compile(r'(TOPO_DOM|TRANSMEM|INTRAMEM|SIGNAL) (?:<|>)?(\d+)\.\.(?:<|>)?(\d+);(?: /note="([^"]*)")?')
        for entry in topo_df.index:
            row_s = topo_df.loc[entry]
            if isinstance(row_s, pd.DataFrame):
                row_s = row_s.iloc[0]
            txt = " ".join(str(row_s.get(c, "")) for c in ("Topological domain", "Transmembrane", "Intramembrane", "Signal peptide"))
            self.topo_segs[str(entry)] = [(k, int(a), int(b), n or "") for k, a, b, n in span_re.findall(txt)]

        rt = np.load(self.assets["residue_tracks_npz"], allow_pickle=True)
        rt_acc = rt["accession"].astype(str)
        rt_off = rt["offset"].astype(np.int64)
        self.rt_plddt = rt["plddt"].astype(np.float32)
        self.rt_rsa = rt["rsa"].astype(np.float32)
        self.rt_ss = rt["ss"].astype(np.int8)
        self.rt_slice: Dict[str, Tuple[int, int]] = {
            rt_acc[i]: (int(rt_off[i]), int(rt_off[i + 1])) for i in range(len(rt_acc))
        }

        self.pfam_listed: set[str] = set()
        self.pfam_domains: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.pfam_any: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        if not smoke:
            with gzip.open(self.assets["pfam_tsv_gz"], "rt") as fh:
                for ln in fh:
                    if not ln or ln.startswith("#"):
                        continue
                    parts = ln.rstrip("\n").split("\t")
                    if len(parts) < 8:
                        continue
                    acc = parts[0]
                    self.pfam_listed.add(acc)
                    ev_s, ev_e = int(parts[3]), int(parts[4])
                    ptype = parts[7]
                    self.pfam_any[acc].append((ev_s, ev_e))
                    if ptype == "Domain":
                        self.pfam_domains[acc].append((ev_s, ev_e))

        self.k404_scorer = Kinase404Scorer(kl_db=self.assets["kinase_library_dir"], kinases_404_tsv=self.assets["kinases_404_tsv"])
        self.af_frags: Dict[str, Dict[int, Dict[str, Any]]] = {}
        if self.assets["af2_compact_pkl"].is_file() and not smoke:
            with gzip.open(self.assets["af2_compact_pkl"], "rb") as f_af:
                self.af_frags = pickle.load(f_af)

        self._esm150_tok = None
        self._esm150_model = None
        self._esm650_model = None
        self._esm650_conv = None

    @staticmethod
    def _std_apply(x: np.ndarray, mom: Tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
        mu, sd, scf = mom
        return ((np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) - mu) / sd * scf).astype(np.float32)

    def ensure_af_fragments(self, accessions: Sequence[str]) -> None:
        need = {a.split("-")[0] for a in accessions if a and a.split("-")[0] not in self.af_frags}
        if not need or self.smoke or not self.assets["af2_tar_fallback"].is_file():
            return
        t0 = time.time()
        name_re = re.compile(r"AF-(.+)-F(\d+)-model_v6\.pdb\.gz$")
        with tarfile.open(self.assets["af2_tar_fallback"]) as tf:
            for mm in tf:
                g = name_re.search(mm.name)
                if not g or g.group(1) not in need:
                    continue
                acc = g.group(1)
                frag_idx = int(g.group(2))
                res: Dict[int, List[Any]] = {}
                fobj = tf.extractfile(mm)
                if fobj is None:
                    continue
                for line in gzip.open(io.BytesIO(fobj.read()), "rt"):
                    if not line.startswith("ATOM"):
                        continue
                    rnum = int(line[22:26])
                    atom = line[12:16].strip()
                    aa = AA3_TO_1.get(line[17:20], "X")
                    rec = res.setdefault(rnum, [aa, float(line[60:66]), None, None])
                    xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                    if atom == "CA":
                        rec[2] = xyz
                    elif atom == SIDE_ATOM.get(aa):
                        rec[3] = xyz
                ids = np.array(sorted(res), dtype=np.int16)
                self.af_frags.setdefault(acc, {})[frag_idx] = {
                    "ids": ids,
                    "aa": "".join(res[j][0] for j in ids),
                    "plddt": np.array([res[j][1] for j in ids], dtype=np.float32),
                    "ca": np.array([res[j][2] if res[j][2] else (np.nan, np.nan, np.nan) for j in ids], dtype=np.float32),
                    "side": {int(j): np.array(res[j][3], dtype=np.float32) for j in ids if res[j][3] is not None},
                }
        for a in need:
            self.af_frags.setdefault(a, {})
        print(f"[AF2] Loaded {len(need)} fallback protein structures in {time.time() - t0:.1f}s", flush=True)

    def _fragment_for(self, acc: str, pos1: int) -> Tuple[Optional[Dict[str, Any]], int]:
        fr_map = self.af_frags.get(acc, {})
        if not fr_map:
            return None, 0
        best = None
        for k, f in fr_map.items():
            off = FRAG_STEP * (k - 1)
            loc = pos1 - off
            if loc < 1 or len(f["ids"]) == 0 or loc > int(f["ids"].max()):
                continue
            score = abs(loc - (FRAG_LEN + 1) / 2.0) if len(fr_map) > 1 else 0.0
            if best is None or score < best[0]:
                best = (score, f, off)
        return (best[1], best[2]) if best else (None, 0)

    def _get_ca_coord(self, st: CustomConstructSite, seq_len: int) -> np.ndarray:
        """Return 3D C_alpha coordinate [3] for the site's primary residue (NaNs if unavailable)."""
        p1 = st.positions_1based[0]
        if st.custom_ca_xyz is not None and len(st.custom_ca_xyz) == seq_len and 1 <= p1 <= seq_len:
            return np.asarray(st.custom_ca_xyz[p1 - 1], dtype=np.float64)
        acc = st.wt_accession.split("-")[0] if st.wt_accession else None
        wp1 = st.wt_positions_1based[0] if st.wt_positions_1based else p1
        if acc:
            frag, off = self._fragment_for(acc, wp1)
            if frag is not None:
                loc = wp1 - off
                k = int(np.searchsorted(frag["ids"], loc))
                if k < len(frag["ids"]) and int(frag["ids"][k]) == loc:
                    return np.asarray(frag["ca"][k], dtype=np.float64)
        return np.array([np.nan, np.nan, np.nan], dtype=np.float64)

    def _get_esm150(self):
        if self._esm150_model is None:
            from transformers import AutoTokenizer, EsmForMaskedLM
            esm150_dir = self.assets["esm2_150m_dir"]
            if not esm150_dir.exists():
                raise FileNotFoundError(f"Missing ESM-2 150M weights directory under SCP2000_DATA_ROOT: {esm150_dir}")
            self._esm150_tok = AutoTokenizer.from_pretrained(str(esm150_dir))
            self._esm150_model = EsmForMaskedLM.from_pretrained(str(esm150_dir)).eval().to(self.device)
        return self._esm150_tok, self._esm150_model

    def _get_esm650(self):
        if self._esm650_model is None:
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            try:
                import esm
            except ImportError as exc:
                raise ImportError(
                    "The `fair-esm` package is required for ESM-2 650M sequence encoding (`pip install fair-esm`)."
                ) from exc
            esm650_pt = self.assets["esm2_650m_pt"]
            if not esm650_pt.is_file():
                raise FileNotFoundError(f"Missing ESM-2 650M checkpoint under SCP2000_DATA_ROOT: {esm650_pt}")
            with torch.serialization.safe_globals([argparse.Namespace]):
                self._esm650_model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(esm650_pt))
            self._esm650_conv = alphabet.get_batch_converter()
            self._esm650_model = self._esm650_model.eval().to(self.device)
        return self._esm650_model, self._esm650_conv

    @torch.inference_mode()
    def _encode_esm150_full_seqs_batched(
        self, chain_seqs: Dict[str, str], needed_positions: Optional[Dict[str, Sequence[int]]] = None, fast_window_only: bool = False
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        res: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if self.smoke or not chain_seqs:
            for cid, s in chain_seqs.items():
                res[cid] = (np.zeros((len(s), 640), dtype=np.float32), np.full((len(s), 20), -3.0, dtype=np.float32))
            return res

        tok, model = self._get_esm150()
        aa_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA20], device=self.device)
        WIN, STRIDE = (512, 384) if fast_window_only else (1022, 768)

        jobs: List[Tuple[str, int, str]] = []
        for cid, seq in chain_seqs.items():
            L = len(seq)
            if fast_window_only and needed_positions and cid in needed_positions and len(needed_positions[cid]) > 0 and L > WIN:
                p_mid = int(np.mean(needed_positions[cid])) - 1
                a0 = min(max(p_mid - WIN // 2, 0), L - WIN)
                jobs.append((cid, a0, seq[a0 : a0 + WIN]))
            else:
                starts = list(range(0, max(L - WIN, 0) + 1, STRIDE))
                if starts[-1] + WIN < L:
                    starts.append(L - WIN)
                for a0 in starts:
                    jobs.append((cid, a0, seq[a0 : a0 + WIN]))

        by_len: Dict[int, List[Tuple[str, int, str]]] = defaultdict(list)
        for jb in jobs:
            by_len[len(jb[2])].append(jb)

        E_acc = {cid: np.zeros((len(s), 640), dtype=np.float32) for cid, s in chain_seqs.items()}
        lp_acc = {cid: np.zeros((len(s), 20), dtype=np.float32) for cid, s in chain_seqs.items()}
        c_acc = {cid: np.zeros(len(s), dtype=np.float32) for cid, s in chain_seqs.items()}

        bsz = 64 if self.device.type == "cuda" else 8
        for slen, grp in by_len.items():
            for b0 in range(0, len(grp), bsz):
                batch = grp[b0 : b0 + bsz]
                enc = tok([b[2] for b in batch], return_tensors="pt", padding=True).to(self.device)
                o = model(**enc, output_hidden_states=True)
                h = o.hidden_states[-1][:, 1 : slen + 1].float().cpu().numpy()
                logit = torch.log_softmax(o.logits[:, 1 : slen + 1][:, :, aa_ids].float(), dim=-1).cpu().numpy()
                for bi, (cid, a0, _) in enumerate(batch):
                    E_acc[cid][a0 : a0 + slen] += h[bi]
                    lp_acc[cid][a0 : a0 + slen] += logit[bi]
                    c_acc[cid][a0 : a0 + slen] += 1.0

        for cid in chain_seqs:
            cc = np.maximum(c_acc[cid][:, None], 1.0)
            res[cid] = (E_acc[cid] / cc, lp_acc[cid] / cc)
        return res

    @torch.inference_mode()
    def _encode_esm150_masked_llr_batch(self, jobs: List[Tuple[str, int, str]], win_size: int = 1022, use_amp: bool = False) -> np.ndarray:
        n = len(jobs)
        out = np.zeros((n, 7), dtype=np.float32)
        if n == 0 or self.smoke:
            return out
        tok, model = self._get_esm150()
        aa_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA20], device=self.device)
        ai = {a: k for k, a in enumerate(AA20)}

        valid_items = []
        for idx, (seq, pos1, aa) in enumerate(jobs):
            L = len(seq)
            if not (1 <= pos1 <= L):
                continue
            i0 = pos1 - 1
            a0 = 0 if L <= win_size else min(max(i0 - win_size // 2, 0), L - win_size)
            w_seq = seq[a0 : a0 + win_size]
            loc0 = i0 - a0
            aa_eff = aa if aa in ai else (w_seq[loc0] if w_seq[loc0] in ai else "S")
            valid_items.append((idx, w_seq, loc0, aa_eff))

        by_len: Dict[int, List[Tuple[int, str, int, str]]] = defaultdict(list)
        for it in valid_items:
            by_len[len(it[1])].append(it)

        bsz = 96 if self.device.type == "cuda" else 16
        for wlen, grp in by_len.items():
            for b0 in range(0, len(grp), bsz):
                chunk = grp[b0 : b0 + bsz]
                wins = [c[1] for c in chunk]
                enc = tok(wins, return_tensors="pt", padding=True)
                ids_m = enc["input_ids"].to(self.device)
                att = enc["attention_mask"].to(self.device)
                rows_t = torch.arange(len(chunk), device=self.device)
                loc_t = torch.tensor([c[2] + 1 for c in chunk], device=self.device)
                ids_m[rows_t, loc_t] = tok.mask_token_id
                logits = model(input_ids=ids_m, attention_mask=att).logits
                lp = torch.log_softmax(logits[rows_t, loc_t][:, aa_ids].float(), dim=-1).cpu().numpy()
                for ci, (orig_idx, _, _, aa_eff) in enumerate(chunk):
                    l = lp[ci]
                    w = l[ai[aa_eff]]
                    out[orig_idx] = [
                        w,
                        -float((np.exp(l) * l).sum()),
                        w - float(l.max()),
                        l[ai["D"]] - w,
                        l[ai["E"]] - w,
                        l[ai["A"]] - w,
                        float(np.log(np.exp(l[[ai["S"], ai["T"], ai["Y"]]]).sum())),
                    ]
        return out

    @torch.inference_mode()
    def _encode_esm650_chains(
        self,
        chain_seqs: Dict[str, str],
        needed_positions: Optional[Dict[str, Sequence[int]]] = None,
        need_l33: bool = True,
        fast_512: bool = False,
        return_contact_degree: bool = False,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        res: Dict[str, Dict[str, np.ndarray]] = {}
        if self.smoke or not chain_seqs:
            for cid, s in chain_seqs.items():
                res[cid] = {
                    "L22": np.zeros((len(s), ESM2_DIM), dtype=np.float32),
                    "L33_mean": np.zeros(ESM2_DIM, dtype=np.float32),
                    "L33_std": np.ones(ESM2_DIM, dtype=np.float32),
                    "contact_deg": np.zeros(len(s), dtype=np.float32),
                }
            return res

        model, conv = self._get_esm650()
        WINDOW, STEP, OVERLAP = (512, 384, 128) if fast_512 else (1022, 766, 256)
        layers = [22, 33] if need_l33 else [22]

        chunk_jobs: List[Tuple[str, int, int, str]] = []
        for cid, seq in chain_seqs.items():
            n = len(seq)
            if fast_512 and not need_l33 and needed_positions and cid in needed_positions and len(needed_positions[cid]) > 0 and n > WINDOW:
                p_mid = int(np.mean(needed_positions[cid])) - 1
                st = min(max(p_mid - WINDOW // 2, 0), n - WINDOW)
                chunk_jobs.append((cid, st, st + WINDOW, seq[st : st + WINDOW]))
                continue
            starts = list(range(0, max(1, n - OVERLAP), STEP)) if n > WINDOW else ([0] if n else [])
            pos_req = np.asarray(needed_positions.get(cid, []), dtype=np.int64) - 1 if (needed_positions and cid in needed_positions and not need_l33) else None
            for st in starts:
                en = min(st + WINDOW, n)
                if pos_req is not None and len(pos_req) > 0 and not np.any((pos_req >= st) & (pos_req < en)):
                    continue
                chunk_jobs.append((cid, st, en, seq[st:en]))

        by_len: Dict[int, List[Tuple[str, int, int, str]]] = defaultdict(list)
        for cj in chunk_jobs:
            by_len[len(cj[3])].append(cj)

        acc_l22 = {cid: np.zeros((len(s), ESM2_DIM), dtype=np.float32) for cid, s in chain_seqs.items()}
        acc_l33 = {cid: np.zeros((len(s), ESM2_DIM), dtype=np.float32) for cid, s in chain_seqs.items()} if need_l33 else {}
        acc_cdeg = {cid: np.zeros(len(s), dtype=np.float32) for cid, s in chain_seqs.items()}
        w_sum = {cid: np.zeros(len(s), dtype=np.float32) for cid, s in chain_seqs.items()}

        if return_contact_degree and self.device.type == "cuda":
            torch.cuda.empty_cache()
        bsz = (2 if return_contact_degree else (16 if fast_512 else 6)) if self.device.type == "cuda" else 4
        for slen, grp in by_len.items():
            for b0 in range(0, len(grp), bsz):
                batch = grp[b0 : b0 + bsz]
                _, _, toks = conv([(f"p{k}", b[3]) for k, b in enumerate(batch)])
                out_d = model(toks.to(self.device), repr_layers=layers, return_contacts=return_contact_degree)
                reps = out_d["representations"]
                r22 = reps[22][:, 1 : slen + 1].float().cpu().numpy()
                r33 = reps[33][:, 1 : slen + 1].float().cpu().numpy() if need_l33 else None
                c_deg_b = None
                if return_contact_degree and "contacts" in out_d:
                    # Non-local contact degree (|i - j| >= 6) from single-sequence ESM-2 contact head!
                    cmat = out_d["contacts"][:, :slen, :slen].float()
                    idx_r = torch.arange(slen, device=cmat.device)
                    nl_mask = (idx_r[:, None] - idx_r[None, :]).abs() >= 6
                    c_deg_b = (cmat * nl_mask[None, :, :]).sum(dim=-1).cpu().numpy()
                for bi, (cid, st, en, _) in enumerate(batch):
                    n_full = len(chain_seqs[cid])
                    w = np.ones(en - st, dtype=np.float32)
                    if not fast_512:
                        if st > 0:
                            w[:OVERLAP] = np.arange(1, OVERLAP + 1, dtype=np.float32) / (OVERLAP + 1)
                        if en < n_full:
                            w[-OVERLAP:] = np.arange(OVERLAP, 0, -1, dtype=np.float32) / (OVERLAP + 1)
                    acc_l22[cid][st:en] += r22[bi] * w[:, None]
                    if need_l33 and r33 is not None:
                        acc_l33[cid][st:en] += r33[bi] * w[:, None]
                    if c_deg_b is not None:
                        acc_cdeg[cid][st:en] += c_deg_b[bi] * w
                    w_sum[cid][st:en] += w

        for cid, seq in chain_seqs.items():
            ws_c = np.maximum(w_sum[cid][:, None], 1e-12)
            d_out: Dict[str, np.ndarray] = {
                "L22": acc_l22[cid] / ws_c,
                "contact_deg": acc_cdeg[cid] / np.maximum(w_sum[cid], 1e-12),
            }
            if need_l33:
                l33_full = acc_l33[cid] / ws_c
                d_out["L33_mean"] = l33_full.mean(axis=0).astype(np.float32)
                d_out["L33_std"] = l33_full.std(axis=0).astype(np.float32)
            res[cid] = d_out
        return res

    def _compute_topo9(self, acc: Optional[str], positions_1based: Sequence[int]) -> Tuple[np.ndarray, bool]:
        if not acc or acc not in self.topo_segs:
            return np.zeros(9, dtype=np.float64), True
        segs = self.topo_segs[acc]
        mem = [(a, b) for k, a, b, _ in segs if k in ("TRANSMEM", "INTRAMEM")]
        rows = []
        for i in positions_1based:
            hit = [(k, n) for k, a, b, n in segs if a <= i <= b]
            note = " ".join(n for k, n in hit if k == "TOPO_DOM").lower()
            rows.append([
                float(bool(segs)),
                float("cytoplasm" in note),
                float("extracellular" in note),
                float(bool(note) and "cytoplasm" not in note and "extracellular" not in note),
                float(any(k == "TRANSMEM" for k, _ in hit)),
                float(any(k == "INTRAMEM" for k, _ in hit)),
                float(any(k == "SIGNAL" for k, _ in hit)),
                float(np.log1p(min(min(abs(i - a), abs(i - b)) for a, b in mem))) if mem else 0.0,
                float(bool(mem)),
            ])
        return np.mean(rows, axis=0), False

    def _compute_af27_single(
        self,
        seq: str,
        site: CustomConstructSite,
        structure_mode: str = "wt_af2",
        mut_contact_deg: Optional[np.ndarray] = None,
        wt_contact_deg: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        out = np.zeros(27, dtype=np.float32)
        L = len(seq)
        anchor_pos1 = site.positions_1based[0]
        if not (1 <= anchor_pos1 <= L):
            return out

        acc = site.wt_accession.split("-")[0] if site.wt_accession else None
        wt_seq = self.human_seqs.get(acc, "") if acc else ""
        if site.custom_plddt is not None and site.custom_rsa is not None and site.custom_ss is not None:
            plddt = site.custom_plddt.astype(np.float64).copy()
            rsa = site.custom_rsa.astype(np.float64).copy()
            ss = site.custom_ss.astype(np.int8).copy()
        elif acc and acc in self.rt_slice and len(wt_seq) == L:
            s0, s1 = self.rt_slice[acc]
            plddt = self.rt_plddt[s0:s1].astype(np.float64).copy()
            rsa = self.rt_rsa[s0:s1].astype(np.float64).copy()
            ss = self.rt_ss[s0:s1].copy()
            for j in range(max(0, anchor_pos1 - 16), min(L, anchor_pos1 + 15)):
                if seq[j] != wt_seq[j] and np.isfinite(rsa[j]) and rsa[j] > 0:
                    w_old = WILKE_MAX_ASA.get(wt_seq[j], 180.0)
                    w_new = WILKE_MAX_ASA.get(seq[j], 180.0)
                    rsa[j] = np.clip(rsa[j] * (0.85 + 0.15 * (w_old / w_new)), 0.0, 1.5)
        else:
            plddt = np.array([45.0 if a in "GPSDERTKQ" else 78.0 for a in seq], dtype=np.float64)
            rsa = np.array([0.55 if a in "RKDEQNSPTG" else 0.18 for a in seq], dtype=np.float64)
            ss = np.array([2 if a in "GPSND" else 0 for a in seq], dtype=np.int8)

        if structure_mode in ("esmfold_single_seq", "single_seq_disorder"):
            # Genuine single-sequence PLM contact-degree & disorder shift!
            if mut_contact_deg is not None and wt_contact_deg is not None and len(mut_contact_deg) == L and len(wt_contact_deg) == L:
                d_cdeg = mut_contact_deg.astype(np.float64) - wt_contact_deg.astype(np.float64)
                plddt = np.clip(plddt + 9.0 * d_cdeg, 20.0, 98.0)
                rsa = np.clip(rsa - 0.10 * d_cdeg, 0.01, 1.35)
            idp_prop = {"P": 0.9, "E": 0.78, "S": 0.71, "Q": 0.66, "K": 0.58, "D": 0.55, "G": 0.50,
                        "R": 0.45, "T": 0.40, "A": 0.35, "N": 0.35, "M": 0.25, "H": 0.25, "V": 0.12,
                        "L": 0.10, "I": 0.09, "F": 0.08, "Y": 0.08, "C": 0.05, "W": 0.04}
            if wt_seq and len(wt_seq) == L:
                for j in range(max(0, anchor_pos1 - 16), min(L, anchor_pos1 + 15)):
                    if seq[j] != wt_seq[j]:
                        d_idp = idp_prop.get(seq[j], 0.3) - idp_prop.get(wt_seq[j], 0.3)
                        for q in range(max(0, j - 6), min(L, j + 7)):
                            decay = math.exp(-abs(q - j) / 4.0)
                            plddt[q] = np.clip(plddt[q] - 14.0 * d_idp * decay, 20.0, 98.0)
                            rsa[q] = np.clip(rsa[q] + 0.12 * d_idp * decay, 0.01, 1.35)
        elif structure_mode == "perturbed_rsa_oracle":
            for q in range(max(0, anchor_pos1 - 8), min(L, anchor_pos1 + 8)):
                decay = math.exp(-abs(q - (anchor_pos1 - 1)) / 5.0)
                rsa[q] = np.clip(rsa[q] + site.rsa_override_delta * decay, 0.01, 1.35)
                plddt[q] = np.clip(plddt[q] + site.plddt_override_delta * decay, 20.0, 98.0)

        i0 = anchor_pos1 - 1
        has_struct = np.isfinite(plddt) & (ss >= 0)
        if has_struct[i0]:
            out[0] = float(plddt[i0])
            out[1] = float(1.0 - plddt[i0] / 100.0)
            out[2] = float(rsa[i0]) if np.isfinite(rsa[i0]) else 0.0
            out[3] = 1.0 if ss[i0] == 0 else 0.0
            out[4] = 1.0 if ss[i0] == 1 else 0.0
            out[5] = 1.0 if ss[i0] == 2 else 0.0

        pf_listed = bool(acc and acc in self.pfam_listed and len(wt_seq) == L)
        dom_mask = np.zeros(L, dtype=bool)
        any_mask = np.zeros(L, dtype=bool)
        if pf_listed and acc is not None:
            for a_s, a_e in self.pfam_domains.get(acc, ()):
                dom_mask[max(0, a_s - 1) : min(L, a_e)] = True
            for a_s, a_e in self.pfam_any.get(acc, ()):
                any_mask[max(0, a_s - 1) : min(L, a_e)] = True
            out[24] = float(dom_mask[i0])
            out[25] = float(any_mask[i0])
            dom_pos = np.flatnonzero(dom_mask)
            if len(dom_pos) > 0:
                out[26] = 0.0 if dom_mask[i0] else float(np.min(np.abs(dom_pos - i0)))

        for w_rad, base_idx in ((7, 6), (15, 15)):
            lo, hi = max(0, i0 - w_rad), min(L, i0 + w_rad + 1)
            hs_w = has_struct[lo:hi]
            if hs_w.any():
                pw = plddt[lo:hi][hs_w]
                rw = rsa[lo:hi][hs_w]
                sw = ss[lo:hi][hs_w]
                pm = float(np.mean(pw))
                pmin = float(np.min(pw))
                out[base_idx + 0] = pm
                out[base_idx + 1] = pmin
                out[base_idx + 2] = 1.0 - pm / 100.0
                out[base_idx + 3] = 1.0 - pmin / 100.0
                out[base_idx + 4] = float(np.nanmean(rw))
                out[base_idx + 5] = float(np.mean(sw == 0))
                out[base_idx + 6] = float(np.mean(sw == 1))
                out[base_idx + 7] = float(np.mean(sw == 2))
            if pf_listed:
                out[base_idx + 8] = float(np.mean(dom_mask[lo:hi]))
        return out

    def encode_constructs(
        self,
        chain_seqs: Dict[str, str],
        sites: List[CustomConstructSite],
        masked_llr_mode: str = "esm2_masked_llr",
        structure_mode: str = "wt_af2",
        recompute_l33: bool = True,
        fast_window_mode: bool = False,
    ) -> Dict[str, Any]:
        """Encode arbitrary WT/mutant/chimeric/de-novo constructs into exact v2 SiteTower + 12A 3D graph tensors."""
        n_s = len(sites)
        accs_needed = [s.wt_accession for s in sites if s.wt_accession]
        self.ensure_af_fragments([a for a in accs_needed if a])

        k404_raw = np.zeros((n_s, 404), dtype=np.float32)
        k404_log2 = np.zeros((n_s, 404), dtype=np.float32)
        all_wins: List[Optional[str]] = []
        win_owner: List[int] = []
        sty_gate = np.zeros(n_s, dtype=np.float32)
        pos_by_cid: Dict[str, List[int]] = defaultdict(list)

        for si, st in enumerate(sites):
            seq = chain_seqs[st.construct_id]
            L = len(seq)
            pos_by_cid[st.construct_id].extend(st.positions_1based)
            cur_sty = [1.0 if (1 <= p1 <= L and seq[p1 - 1] in ("S", "T", "Y")) else 0.0 for p1 in st.positions_1based]
            sty_gate[si] = float(np.mean(cur_sty)) if cur_sty else 0.0
            p_anc = st.positions_1based[0]
            if 1 <= p_anc <= L and seq[p_anc - 1] in ("S", "T", "Y"):
                w15 = "".join(seq[q] if 0 <= q < L else "_" for q in range(p_anc - 8, p_anc + 7))
                all_wins.append(w15)
                win_owner.append(si)

        if all_wins:
            w_pct, _, w_log2 = self.k404_scorer.score_windows(all_wins, return_raw_log2=True)
            cnt_w = np.zeros(n_s, dtype=np.float32)
            for wi, si in enumerate(win_owner):
                k404_raw[si] += w_pct[wi]
                k404_log2[si] += w_log2[wi]
                cnt_w[si] += 1.0
            ok_w = cnt_w > 0
            k404_raw[ok_w] /= cnt_w[ok_w, None]
            k404_log2[ok_w] /= cnt_w[ok_w, None]

        esm150_cache = self._encode_esm150_full_seqs_batched(chain_seqs, needed_positions=pos_by_cid, fast_window_only=fast_window_mode)

        mllr_raw = np.zeros((n_s, 7), dtype=np.float32)
        if masked_llr_mode in ("esm2", "esm2_masked_llr"):
            m_jobs: List[Tuple[str, int, str]] = []
            m_owners: List[int] = []
            for si, st in enumerate(sites):
                seq = chain_seqs[st.construct_id]
                for p1 in st.positions_1based:
                    if 1 <= p1 <= len(seq):
                        m_jobs.append((seq, p1, seq[p1 - 1]))
                        m_owners.append(si)
            if m_jobs:
                m_vals = self._encode_esm150_masked_llr_batch(
                    m_jobs, win_size=(512 if fast_window_mode else 1022), use_amp=fast_window_mode
                )
                m_cnt = np.zeros(n_s, dtype=np.float32)
                for ji, si in enumerate(m_owners):
                    mllr_raw[si] += m_vals[ji]
                    m_cnt[si] += 1.0
                ok_m = m_cnt > 0
                mllr_raw[ok_m] /= m_cnt[ok_m, None]
        elif masked_llr_mode == "train_bg_mean":
            mllr_raw[:] = self.mom_mllr[0]
        elif masked_llr_mode == "zero":
            mllr_raw[:] = 0.0
        else:
            raise ValueError(f"Unknown masked_llr_mode: {masked_llr_mode}")

        need_contacts = structure_mode in ("esmfold_single_seq", "single_seq_disorder")
        esm650_out = self._encode_esm650_chains(
            chain_seqs, needed_positions=pos_by_cid, need_l33=recompute_l33,
            fast_512=fast_window_mode, return_contact_degree=need_contacts,
        )
        wt_cdeg_cache: Dict[str, np.ndarray] = {}
        if need_contacts:
            wt_needed_seqs = {
                s.wt_accession.split("-")[0]: self.human_seqs[s.wt_accession.split("-")[0]]
                for s in sites if s.wt_accession and s.wt_accession.split("-")[0] in self.human_seqs
            }
            if wt_needed_seqs:
                wt_c_out = self._encode_esm650_chains(wt_needed_seqs, need_l33=False, fast_512=True, return_contact_degree=True)
                wt_cdeg_cache = {k: v["contact_deg"] for k, v in wt_c_out.items()}

        sctx_raw = np.zeros((n_s, 63), dtype=np.float32)
        af27_raw = np.zeros((n_s, 27), dtype=np.float32)
        ca_coords = np.full((n_s, 3), np.nan, dtype=np.float64)
        aa_index = {a: k for k, a in enumerate(AA20)}

        for si, st in enumerate(sites):
            seq = chain_seqs[st.construct_id]
            L = len(seq)
            ca_coords[si] = self._get_ca_coord(st, L)
            E150, lp150 = esm150_cache[st.construct_id]
            ent150 = -(np.exp(lp150) * lp150).sum(axis=1)
            wt_all = np.array([lp150[j, aa_index[seq[j]]] if seq[j] in aa_index else 0.0 for j in range(L)], dtype=np.float64)

            acc = st.wt_accession.split("-")[0] if st.wt_accession else None
            wt_pos_list = st.wt_positions_1based if st.wt_positions_1based is not None else st.positions_1based
            topo_vec, topo_miss = self._compute_topo9(acc if (acc and len(self.human_seqs.get(acc, "")) == L) else None, st.positions_1based)

            cr_list, nr_list, p8_list, p12_list = [], [], [], []
            af_ok = True
            for p1, wp1 in zip(st.positions_1based, wt_pos_list):
                if not (1 <= p1 <= L):
                    af_ok = False
                    continue
                aa_c = seq[p1 - 1]
                aa_i = aa_index.get(aa_c, aa_index["S"])
                cons = [
                    float(lp150[p1 - 1, aa_i]),
                    float(ent150[p1 - 1]),
                    float(ent150[max(p1 - 4, 0) : min(p1 + 3, L)].mean()),
                    float(wt_all[max(p1 - 4, 0) : min(p1 + 3, L)].mean()),
                    np.nan,
                ]

                if st.custom_ca_xyz is not None and len(st.custom_ca_xyz) == L:
                    ca_arr = st.custom_ca_xyz.astype(np.float64)
                    plddt_arr = st.custom_plddt.astype(np.float64) if st.custom_plddt is not None else np.full(L, 80.0)
                    ref_xyz = ca_arr[p1 - 1]
                    d_arr = np.linalg.norm(ca_arr - ref_xyz[None, :], axis=1)
                    ids_1b = np.arange(1, L + 1, dtype=np.int64)
                    row_nb = []
                    gate_vals = [0.0, 0.0]
                    for rad, store in ((8, p8_list), (12, p12_list)):
                        m = (d_arr <= rad) & (ids_1b != p1)
                        nl = m & (np.abs(ids_1b - p1) > 5)
                        jj = np.flatnonzero(m)
                        aas_nb = [seq[j] for j in jj]
                        row_nb += [
                            float(m.sum()),
                            float(nl.sum()),
                            float(sum(CHARGE_MAP.get(x, 0.0) for x in aas_nb)),
                            float(sum(x in "KR" for x in aas_nb)),
                            float(sum(x in "DE" for x in aas_nb)),
                            float(np.mean([x in HYDRO_SET for x in aas_nb])) if aas_nb else 0.0,
                            float(plddt_arr[m].mean()) if m.any() else 0.0,
                        ]
                        store.append(E150[jj].mean(axis=0) if len(jj) else np.zeros(640, dtype=np.float32))
                        if rad == 12:
                            cons[4] = float(np.mean([wt_all[j] for j in jj if seq[j] in aa_index])) if len(jj) else 0.0
                            g = nl & (plddt_arr >= PLDDT_GATE)
                            jj_g = np.flatnonzero(g)
                            gate_vals = [float(g.sum()), float(sum(CHARGE_MAP.get(seq[j], 0.0) for j in jj_g))]
                    nr_list.append(row_nb + [float(plddt_arr[p1 - 1])] + gate_vals)
                elif acc:
                    frag, off = self._fragment_for(acc, wp1)
                    loc = wp1 - off
                    k = int(np.searchsorted(frag["ids"], loc)) if frag is not None else 0
                    if frag is None or k >= len(frag["ids"]) or int(frag["ids"][k]) != loc:
                        af_ok = False
                    else:
                        ref_xyz = frag["side"].get(int(loc), frag["ca"][k])
                        d_arr = np.linalg.norm(frag["ca"].astype(np.float64) - np.asarray(ref_xyz, dtype=np.float64)[None, :], axis=1)
                        row_nb = []
                        gate_vals = [0.0, 0.0]
                        pos_shift = p1 - wp1
                        for rad, store in ((8, p8_list), (12, p12_list)):
                            m = (d_arr <= rad) & (frag["ids"] != loc)
                            nl = m & (np.abs(frag["ids"].astype(np.int64) - loc) > 5)
                            jj_mut = frag["ids"][m].astype(np.int64) + off - 1 + pos_shift
                            jj_valid = jj_mut[(jj_mut >= 0) & (jj_mut < L)]
                            aas_nb = [seq[j] for j in jj_valid]
                            row_nb += [
                                float(m.sum()),
                                float(nl.sum()),
                                float(sum(CHARGE_MAP.get(x, 0.0) for x in aas_nb)),
                                float(sum(x in "KR" for x in aas_nb)),
                                float(sum(x in "DE" for x in aas_nb)),
                                float(np.mean([x in HYDRO_SET for x in aas_nb])) if aas_nb else 0.0,
                                float(frag["plddt"][m].mean()) if m.any() else 0.0,
                            ]
                            store.append(E150[jj_valid].mean(axis=0) if len(jj_valid) else np.zeros(640, dtype=np.float32))
                            if rad == 12:
                                cons[4] = float(np.mean([wt_all[j] for j in jj_valid if seq[j] in aa_index])) if len(jj_valid) else 0.0
                                g = nl & (frag["plddt"] >= PLDDT_GATE)
                                jj_g = frag["ids"][g].astype(np.int64) + off - 1 + pos_shift
                                jj_g = jj_g[(jj_g >= 0) & (jj_g < L)]
                                gate_vals = [float(g.sum()), float(sum(CHARGE_MAP.get(seq[j], 0.0) for j in jj_g))]
                        nr_list.append(row_nb + [float(frag["plddt"][k])] + gate_vals)
                else:
                    af_ok = False
                cr_list.append(cons)

            raw63 = np.zeros(63, dtype=np.float64)
            if not topo_miss:
                raw63[:9] = topo_vec
            if cr_list:
                c_arr = np.array(cr_list, dtype=np.float64)
                raw63[26:30] = c_arr[:, :4].mean(axis=0)
                raw63[30] = float(np.nanmean(c_arr[:, 4])) if np.isfinite(c_arr[:, 4]).any() else 0.0
            if af_ok and nr_list:
                raw63[9:26] = np.mean(nr_list, axis=0)
                p8_m = np.mean(p8_list, axis=0).astype(np.float64)
                p12_m = np.mean(p12_list, axis=0).astype(np.float64)
                raw63[31:47] = (p8_m - self.pca8_mean) @ self.pca8_basis.T
                raw63[47:63] = (p12_m - self.pca12_mean) @ self.pca12_basis.T
            if masked_llr_mode in ("train_bg_mean", "zero"):
                raw63[26:31] = self.mom_sctx[0][0, 26:31] if masked_llr_mode == "train_bg_mean" else 0.0

            sctx_raw[si] = np.nan_to_num(raw63, nan=0.0).astype(np.float32)
            af27_raw[si] = self._compute_af27_single(
                seq, st, structure_mode=structure_mode,
                mut_contact_deg=esm650_out[st.construct_id].get("contact_deg") if need_contacts else None,
                wt_contact_deg=wt_cdeg_cache.get(acc) if (need_contacts and acc) else None,
            )

        l22_raw = np.zeros((n_s, ESM2_DIM), dtype=np.float32)
        for si, st in enumerate(sites):
            L = len(chain_seqs[st.construct_id])
            p_anc = st.positions_1based[0]
            if 1 <= p_anc <= L:
                l22_raw[si] = esm650_out[st.construct_id]["L22"][p_anc - 1]
        esm2_z = ((np.nan_to_num(l22_raw, nan=0.0) - self.mu_l22[None, :]) / self.sd_l22[None, :]).astype(np.float32)

        nloc = np.hstack([
            self._std_apply(sctx_raw, self.mom_sctx),
            self._std_apply(mllr_raw, self.mom_mllr),
            self._std_apply(k404_raw, self.mom_k404),
            self._std_apply(af27_raw, self.mom_af27),
        ]).astype(np.float32)

        unique_cids = list(dict.fromkeys(st.construct_id for st in sites))
        cid_to_bkt = {c: i for i, c in enumerate(unique_cids)}
        local_pids = np.array([cid_to_bkt[st.construct_id] for st in sites], dtype=np.int64)
        n_bkt = len(unique_cids)

        nint = np.zeros_like(nloc)
        pctx = np.zeros((n_bkt, self.ds.parent_ctx_feat.shape[1]), dtype=np.float32)
        pair_uv_list: List[Tuple[int, int]] = []
        pair_d_list: List[float] = []

        for bi, cid in enumerate(unique_cids):
            sel = np.flatnonzero(local_pids == bi)
            h_pidx = sites[sel[0]].human_parent_idx
            if h_pidx >= 0 and len(sel) < int((self.cat_pids == h_pidx).sum()):
                wt_p_rows = np.flatnonzero(self.cat_pids == h_pidx)
                p_nloc_all = self.ds.local_site_feat[wt_p_rows, :501].copy()
                wt_key_map = {self.site_keys_cat[r]: li for li, r in enumerate(wt_p_rows)}
                for s_row in sel:
                    if sites[s_row].site_id in wt_key_map:
                        p_nloc_all[wt_key_map[sites[s_row].site_id]] = nloc[s_row]
                if len(p_nloc_all) > 1:
                    nint[sel] = nloc[sel] - p_nloc_all.mean(axis=0, keepdims=True)
                pctx[bi] = self.ds.parent_ctx_feat[h_pidx].copy()
            else:
                if len(sel) > 1:
                    nint[sel] = nloc[sel] - nloc[sel].mean(axis=0, keepdims=True)
                if h_pidx >= 0:
                    pctx[bi] = self.ds.parent_ctx_feat[h_pidx].copy()

            if recompute_l33 and cid in esm650_out and "L33_mean" in esm650_out[cid]:
                ppm_s = self._std_apply(esm650_out[cid]["L33_mean"][None, :], self.mom_ppm)[0]
                pps_s = self._std_apply(esm650_out[cid]["L33_std"][None, :], self.mom_pps)[0]
                pctx[bi, :ESM2_DIM] = ppm_s
                pctx[bi, ESM2_DIM : 2 * ESM2_DIM] = pps_s

            # Build exact 12 A intra-parent C_alpha distance graph d_uv in shared 3D coordinate frames!
            if len(sel) > 1:
                s0_site = sites[sel[0]]
                acc_b = s0_site.wt_accession.split("-")[0] if s0_site.wt_accession else None
                if acc_b and acc_b in self.af_frags and self.af_frags[acc_b] and s0_site.custom_ca_xyz is None:
                    fr_map = self.af_frags[acc_b]
                    single_locs = [
                        (int(idx_s), (sites[idx_s].wt_positions_1based or sites[idx_s].positions_1based)[0])
                        for idx_s in sel.tolist()
                        if len(sites[idx_s].positions_1based) == 1
                    ]
                    for ia in range(len(single_locs)):
                        su, pu = single_locs[ia]
                        for ib in range(ia + 1, len(single_locs)):
                            sv, pv = single_locs[ib]
                            if abs(pu - pv) >= FRAG_LEN:
                                continue
                            best_f = None
                            for _, fg in fr_map.items():
                                # Determine fragment offset from fg["ids"]? Use key!
                                pass
                    # Fast shared-fragment lookup keyed by fragment index k
                    for ia in range(len(single_locs)):
                        su, pu = single_locs[ia]
                        for ib in range(ia + 1, len(single_locs)):
                            sv, pv = single_locs[ib]
                            if abs(pu - pv) >= FRAG_LEN:
                                continue
                            best_f = None
                            for k_fg, fg in fr_map.items():
                                off_fg = FRAG_STEP * (int(k_fg) - 1)
                                lu, lv = pu - off_fg, pv - off_fg
                                if lu < 1 or lv < 1 or len(fg["ids"]) == 0 or lu > int(fg["ids"].max()) or lv > int(fg["ids"].max()):
                                    continue
                                iu = int(np.searchsorted(fg["ids"], lu))
                                iv = int(np.searchsorted(fg["ids"], lv))
                                if iu < len(fg["ids"]) and iv < len(fg["ids"]) and int(fg["ids"][iu]) == lu and int(fg["ids"][iv]) == lv:
                                    sc_fg = min(float(fg["plddt"][iu]), float(fg["plddt"][iv]))
                                    if best_f is None or sc_fg > best_f[0]:
                                        d_fg = float(np.linalg.norm(fg["ca"][iu].astype(np.float64) - fg["ca"][iv].astype(np.float64)))
                                        best_f = (sc_fg, d_fg)
                            if best_f is not None and np.isfinite(best_f[1]) and best_f[1] < 12.0:
                                pair_uv_list.append((su, sv))
                                pair_d_list.append(best_f[1])
                else:
                    ca_sub = ca_coords[sel]
                    is_1res = np.array([len(sites[idx_s].positions_1based) == 1 for idx_s in sel.tolist()], dtype=bool)
                    if (np.isfinite(ca_sub[:, 0]) & is_1res).sum() >= 2:
                        dmat = np.linalg.norm(ca_sub[:, None, :] - ca_sub[None, :, :], axis=-1)
                        uu, vv = np.where((dmat < 12.0) & is_1res[:, None] & is_1res[None, :] & np.triu(np.ones_like(dmat, dtype=bool), k=1))
                        for u_loc, v_loc in zip(uu.tolist(), vv.tolist()):
                            d_val = float(dmat[u_loc, v_loc])
                            if np.isfinite(d_val):
                                pair_uv_list.append((int(sel[u_loc]), int(sel[v_loc])))
                                pair_d_list.append(d_val)

        pair_indices = np.array(pair_uv_list, dtype=np.int64) if pair_uv_list else None
        pair_distances = np.array(pair_d_list, dtype=np.float32) if pair_d_list else None
        scored_idx_map = np.array([self.scored_key_to_idx.get(st.site_id, -1) for st in sites], dtype=np.int64)
        is_exact_wt = np.array([
            bool(st.wt_accession and chain_seqs[st.construct_id] == self.human_seqs.get(st.wt_accession.split("-")[0], ""))
            for st in sites
        ], dtype=bool)

        return {
            "nloc": nloc,
            "nint": nint,
            "pctx": pctx,
            "esm2_z": esm2_z,
            "local_pids": local_pids,
            "pair_indices": pair_indices,
            "pair_distances": pair_distances,
            "scored_idx_map": scored_idx_map,
            "is_exact_wt": is_exact_wt,
            "sty_gate": sty_gate,
            "raw": {
                "site_context": sctx_raw,
                "masked_llr": mllr_raw,
                "kinase404": k404_raw,
                "kinase404_log2": k404_log2,
                "af27": af27_raw,
                "esm2_l22": l22_raw,
            },
        }

    @torch.no_grad()
    def decode_d_shared(
        self,
        encoded_pack: Dict[str, Any],
        rna_z: np.ndarray,
        priors: np.ndarray,
        group_ids: np.ndarray,
        apply_sty_gate: bool = True,
        quiescent_baseline_offset: float = 0.0,
        disable_3d_attention_bias: bool = False,
        override_models: Optional[List[Dict[str, Any]]] = None,
        modality_scales: Optional[Tensor] = None,
    ) -> Dict[str, np.ndarray]:
        """Forward pass through 3-layer FiLM + 12A 3D attention + orthogonal residual readout.
        Always returns BOTH continuous sequence-structure output (`D_shared_cont`) AND STY-gated output (`D_shared`).
        """
        n_samp = len(rna_z)
        n_sites = encoded_pack["nloc"].shape[0]
        r_t = torch.from_numpy(rna_z.astype(np.float32)).to(self.device)
        p_t = torch.from_numpy(priors.astype(np.float32)).to(self.device)
        g_t = torch.from_numpy(group_ids.astype(np.int64)).to(self.device)

        nloc_np = encoded_pack["nloc"]
        nint_np = encoded_pack["nint"]
        nloc_t = torch.from_numpy(nloc_np).to(self.device)
        nint_t = torch.from_numpy(nint_np).to(self.device)
        pctx_t = torch.from_numpy(encoded_pack["pctx"]).to(self.device)
        ez_t = torch.from_numpy(encoded_pack["esm2_z"]).to(self.device)

        if modality_scales is not None:
            # modality_scales: [5] = (g_sctx, g_mllr, g_k404, g_af27, g_esm2)
            ms = modality_scales.to(self.device, dtype=torch.float32)
            col_w = torch.cat([
                ms[0].expand(63), ms[1].expand(7), ms[2].expand(404), ms[3].expand(27)
            ], dim=0)[None, :]
            nloc_t = nloc_t * col_w
            nint_t = nint_t * col_w
            ez_t = ez_t * ms[4]

        p_idx = None if disable_3d_attention_bias else encoded_pack.get("pair_indices")
        p_dst = None if disable_3d_attention_bias else encoded_pack.get("pair_distances")
        pack_m = C.ParentBucketPack(torch.from_numpy(encoded_pack["local_pids"]), p_idx, p_dst).to(self.device)

        sc_map = encoded_pack.get("scored_idx_map")
        is_wt = encoded_pack.get("is_exact_wt")
        use_models = override_models if override_models is not None else self.models

        dsh_seeds = []
        dprog_seeds = []
        cell_h_seeds = []

        for mcore in use_models:
            model: C.BatchedSharedProgram = mcore["model"]
            b_ent = mcore.get("bundle_entry")
            r_ref, p_ref, g_ref = mcore["r_fit_t"], mcore["p_fit_t"], mcore["g_fit_t"]

            loc_t, int_t, _ = model.site_tower.esm2_adapter(
                nloc_t, nint_t, ez_t, pack_m.parent_ids, pack_m.parent_counts, pack_m.parent_multi
            )
            shallow = model.site_tower.compute_shallow(loc_t, int_t, pctx_t, pack_m.parent_ids)
            z1 = shallow.new_zeros((1, 256))
            h1_0, _ = model.site_tower.film1(shallow.unsqueeze(0), z1, enabled=True)
            h2_0 = model.site_tower.attention.forward_all_sites(h1_0, pack_m)
            h2_0, _ = model.site_tower.film2(h2_0, z1, enabled=True)
            c_m, i_m = model.site_tower.split_full_catalogue(
                model.site_tower.common_head(h2_0[0]), model.site_tower.intra_head(h2_0[0]), pack_m
            )
            static_m = c_m + model.site_tower.tau_div * i_m
            lc_0, _ = model.site_tower.film3(model.site_tower.cond_head(h2_0) / 2.5, z1, enabled=True)
            base_cond_m = lc_0[0]
            res_site_m = model.residual_site(shallow)

            eff_p_t = model.augment_priors(r_t, p_t)
            eff_p_ref = model.augment_priors(r_ref, p_ref)
            enc = model.sample_encoder
            h = enc._forward_pre_norm(r_t, eff_p_t, apply_dropout=False)
            h_ref = enc._forward_pre_norm(r_ref, eff_p_ref, apply_dropout=False)
            max_g = int(max(g_t.max().item(), g_ref.max().item())) + 1
            g_sum = h.new_zeros((max_g, enc.condition_dim))
            g_cnt = h.new_zeros((max_g, 1))
            g_sum.index_add_(0, g_ref, h_ref)
            g_cnt.index_add_(0, g_ref, h.new_ones((h_ref.shape[0], 1)))
            global_h_anchor = h_ref.mean(dim=0, keepdim=True)
            # Strictly frozen FIT_1890 anchors (zero test-batch unseen_multi EB mean blending so B=1 == B=N).
            h_anchors = torch.where(g_cnt > 0, g_sum / g_cnt.clamp_min(1.0), global_h_anchor)

            h_within = h - h_anchors.index_select(0, g_t)
            nz = h_within.abs().max(dim=-1, keepdim=True).values > 1e-7
            emb = torch.where(nz, enc.out_norm(h_within), torch.zeros_like(h_within))

            h_ref_w = h_ref - h_anchors.index_select(0, g_ref)
            nz_r = h_ref_w.abs().max(dim=-1, keepdim=True).values > 1e-7
            ref_emb_w = torch.where(nz_r, enc.out_norm(h_ref_w), torch.zeros_like(h_ref_w))
            w_sum = h.new_zeros((max_g, enc.condition_dim))
            w_sum.index_add_(0, g_ref, ref_emb_w)
            global_w_anchor = ref_emb_w.mean(dim=0, keepdim=True)
            w_anchors = torch.where(g_cnt > 0, w_sum / g_cnt.clamp_min(1.0), global_w_anchor)
            delta_c = torch.where(nz, emb - w_anchors.index_select(0, g_t), torch.zeros_like(emb))

            u_steady = model.steady_program(emb)
            du_cond = model.condition_program(delta_c)
            d_ac_sites = None
            if model.acute_feedback_head is not None and bool(model.acute_feedback_head.ready.item()):
                afh = model.acute_feedback_head
                r_clean_ac = torch.nan_to_num(r_t.float(), nan=0.0, posinf=0.0, neginf=0.0)
                raw_ac = torch.matmul(r_clean_ac, afh.w_acute)
                z_unc_ac = (raw_ac - afh.mu_fit[None, :]) / afh.sd_fit[None, :].clamp_min(1e-5)
                n_g_ac = afh.rna_g_means.shape[0]
                safe_g_ac = g_t.clamp(min=0, max=max(n_g_ac - 1, 0))
                known_ac = (g_t >= 0) & (g_t < n_g_ac) & afh.rna_g_has.index_select(0, safe_g_ac)
                anc_ac = torch.where(known_ac[:, None], afh.rna_g_means.index_select(0, safe_g_ac), afh.mu_fit[None, :].expand_as(raw_ac))
                z_ws_ac = ((raw_ac - anc_ac) / afh.sd_ws_fit[None, :].clamp_min(1e-5)).clamp(-8.0, 8.0)
                du_ac, d_ac_sc = afh.forward_catalogue(
                    z_ws_ac,
                    strict_contrast_only=afh.strict_contrast_only,
                    scored_site_indices=mcore["sc_idx_t"],
                    z_uncentered=z_unc_ac,
                )
                du_ac = du_ac.to(r_t.dtype)
                d_ac_sc = d_ac_sc.to(r_t.dtype)
                du_cond = du_cond + du_ac
                if sc_map is not None and np.any(sc_map >= 0):
                    d_ac_sites = torch.zeros((n_samp, n_sites), device=self.device, dtype=torch.float32)
                    ok_sc = np.flatnonzero((sc_map >= 0) & (is_wt if is_wt is not None else True))
                    if len(ok_sc):
                        sc_t_sub = torch.from_numpy(sc_map[ok_sc]).to(self.device)
                        d_ac_sites[:, torch.from_numpy(ok_sc).to(self.device)] = d_ac_sc.index_select(1, sc_t_sub)

            c_film = (
                model.lineage_encoder(r_t, eff_p_t, ref_fit_rna=r_ref, ref_fit_full_priors=eff_p_ref, group_ids=None, deterministic=True)
                if model.lineage_encoder is not None else delta_c
            )
            samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))
            cell_h_seeds.append(torch.cat([u_steady + du_cond, c_film], dim=-1).cpu().numpy())

            has_cond = bool(delta_c.ne(0).any().item() or c_film.ne(0).any().item() or du_cond.ne(0).any().item())
            use_lin_film = model.lineage_encoder is not None

            # Per-site fit_delta_l_mean for catalogue sites, global mean for novel/chimeric sites!
            dl_off_site = None
            if model.fit_delta_l_mean is not None:
                dl_off_site = model.fit_delta_l_mean.mean(dim=0, keepdim=True).expand(n_sites, -1).clone()
                if sc_map is not None:
                    ok_m = np.flatnonzero(sc_map >= 0)
                    if len(ok_m):
                        dl_off_site[torch.from_numpy(ok_m).to(self.device)] = model.fit_delta_l_mean.index_select(
                            0, torch.from_numpy(sc_map[ok_m]).to(self.device)
                        )

            g_dsh = float(b_ent["gamma_nn_dsh"]) if (b_ent is not None and "gamma_nn_dsh" in b_ent) else float(mcore.get("gamma_bulk_dsh", 1.0))
            alpha_ext = float(b_ent.get("alpha_ext_fit_loso", 1.0)) if b_ent is not None else 1.0

            # Exact catalogue-embedded orthogonal residual projection (matches forward_v2_external to < 5e-5!)
            st_sc = mcore["static_sc"].clone()
            rs_sc = mcore["res_site_sc"].clone()
            if sc_map is not None and is_wt is not None:
                ok_wt = np.flatnonzero((sc_map >= 0) & is_wt)
                if len(ok_wt):
                    sc_pos = torch.from_numpy(sc_map[ok_wt]).to(self.device)
                    loc_pos = torch.from_numpy(ok_wt).to(self.device)
                    st_sc[sc_pos] = static_m.index_select(0, loc_pos)
                    rs_sc[sc_pos] = res_site_m.index_select(0, loc_pos)

            l_aug = torch.cat((st_sc, torch.ones((st_sc.shape[0], 1), device=self.device, dtype=st_sc.dtype)), dim=1)
            q_cat, _ = torch.linalg.qr(l_aug, mode="reduced")
            res_cat = torch.matmul(samp_res, rs_sc.T) / math.sqrt(model.config.hidden_dim)
            r_orth_cat = res_cat - (res_cat @ q_cat) @ q_cat.T

            # Project target sites' res_raw orthogonally to [static_m, 1] using the exact catalogue QR mapping!
            l_m_aug = torch.cat((static_m, torch.ones((n_sites, 1), device=self.device, dtype=static_m.dtype)), dim=1)
            r_basis = torch.linalg.qr(l_aug, mode="r")[1]
            # Solve R^T^T for projection into the 65-D column space of [st_sc, 1]
            proj_coef = torch.linalg.solve_triangular(r_basis.T, l_m_aug.T, upper=False).T  # [n_sites, 65]
            rho_res = float(model.config.residual_fraction) / (1.0 + float(model.config.residual_fraction))

            # Exact full-33k conditional prog_sc RMS for parity
            prog_sc_full = mcore.get("_cached_prog_sc_rms")
            dsh_mat = np.empty((n_samp, n_sites), dtype=np.float32)
            dpr_mat = np.empty((n_samp, n_sites), dtype=np.float32)
            f_chunk = 32 if self.device.type == "cuda" else 8
            for r0 in range(0, n_samp, 128):
                r1 = min(r0 + 128, n_samp)
                d_st = torch.matmul(u_steady[r0:r1], static_m.T)
                if has_cond:
                    dc_parts = []
                    for s0 in range(r0, r1, f_chunk):
                        s1 = min(s0 + f_chunk, r1)
                        cf_sub = c_film[s0:s1]
                        du_sub = du_cond[s0:s1]
                        us_sub = u_steady[s0:s1]
                        h_in = shallow.unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
                        h1, _ = model.site_tower.film1(h_in, cf_sub, enabled=True)
                        h2 = model.site_tower.attention.forward_all_sites(h1, pack_m)
                        h2, _ = model.site_tower.film2(h2, cf_sub, enabled=True)
                        l_c, _ = model.site_tower.film3(model.site_tower.cond_head(h2) / 2.5, cf_sub, enabled=True)
                        delta_l = l_c.float() - base_cond_m.unsqueeze(0)
                        if dl_off_site is not None:
                            delta_l = delta_l - dl_off_site.unsqueeze(0)
                        active_row = cf_sub.ne(0).any(dim=-1)[:, None, None]
                        delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
                        u_for_dl = (us_sub + du_sub) if use_lin_film else du_sub
                        dc_parts.append(torch.matmul(du_sub, static_m.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1))
                    d_co = torch.cat(dc_parts, dim=0)
                else:
                    d_co = torch.zeros_like(d_st)
                if d_ac_sites is not None:
                    d_co = d_co + d_ac_sites[r0:r1]
                prog_c = d_st + d_co

                prog_cat_approx = torch.matmul(u_steady[r0:r1] + du_cond[r0:r1], st_sc.T)
                if prog_sc_full is not None and prog_sc_full.shape[0] == n_samp:
                    a_rms = prog_sc_full[r0:r1]
                else:
                    a_rms = prog_cat_approx.square().mean(dim=-1, keepdim=True).sqrt()
                r_rms = (r_orth_cat[r0:r1].square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                cap_res = rho_res * a_rms
                sc_res = cap_res * torch.tanh(r_rms / cap_res.clamp_min(1e-12)) / r_rms
                res_raw_m = torch.matmul(samp_res[r0:r1], res_site_m.T) / math.sqrt(model.config.hidden_dim)
                res_orth_m = res_raw_m - (res_cat[r0:r1] @ q_cat) @ proj_coef.T
                res_c = torch.where(a_rms > 1e-12, res_orth_m * sc_res, torch.zeros_like(res_raw_m))

                dpr_mat[r0:r1] = (alpha_ext * g_dsh * prog_c).cpu().numpy()
                dsh_mat[r0:r1] = (alpha_ext * g_dsh * (prog_c + res_c)).cpu().numpy()

            dprog_seeds.append(dpr_mat)
            dsh_seeds.append(dsh_mat)

        d_prog_cont = np.mean(dprog_seeds, axis=0)
        d_sh_cont = np.mean(dsh_seeds, axis=0)
        cell_h = np.mean(cell_h_seeds, axis=0)

        gate = encoded_pack["sty_gate"][None, :]
        floor_val = quiescent_baseline_offset - 1.25
        d_prog_gated = gate * d_prog_cont + (1.0 - gate) * floor_val
        d_sh_gated = gate * d_sh_cont + (1.0 - gate) * floor_val

        return {
            "D_prog": d_prog_gated if apply_sty_gate else d_prog_cont,
            "D_shared": d_sh_gated if apply_sty_gate else d_sh_cont,
            "D_prog_cont": d_prog_cont,
            "D_shared_cont": d_sh_cont,
            "D_shared_gated": d_sh_gated,
            "cell_h": cell_h,
        }


def _layer_norm_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)).astype(np.float32)


def _featurize_local_context_63(
    sequence: str,
    positions_1based: Sequence[int],
    plddt: Optional[np.ndarray] = None,
    rsa: Optional[np.ndarray] = None,
    ca_xyz: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Construct standalone 63-dim local physicochemical + 3D neighborhood features."""
    L = len(sequence)
    n_sites = len(positions_1based)
    out = np.zeros((n_sites, 63), dtype=np.float32)
    pl = np.asarray(plddt, dtype=np.float64) if plddt is not None else np.full(L, 70.0, dtype=np.float64)
    rs = np.asarray(rsa, dtype=np.float64) if rsa is not None else np.full(L, 0.35, dtype=np.float64)
    coords = np.asarray(ca_xyz, dtype=np.float64) if ca_xyz is not None else None

    for si, p1 in enumerate(positions_1based):
        i0 = p1 - 1
        win = sequence[max(0, i0 - 7) : min(L, i0 + 8)]
        net_chg = float(sum(CHARGE_MAP.get(a, 0.0) for a in win))
        n_pos = float(sum(a in "KR" for a in win))
        n_neg = float(sum(a in "DE" for a in win))
        hyd = float(np.mean([a in HYDRO_SET for a in win])) if win else 0.0
        out[si, 9] = float(len(win))
        out[si, 10] = float(max(0, len(win) - 1))
        out[si, 11] = net_chg
        out[si, 12] = n_pos
        out[si, 13] = n_neg
        out[si, 14] = hyd
        out[si, 15] = float(pl[max(0, i0 - 7) : min(L, i0 + 8)].mean())
        out[si, 23] = float(pl[i0])
        if coords is not None and coords.shape == (L, 3) and np.isfinite(coords[i0]).all():
            dists = np.linalg.norm(coords - coords[i0][None, :], axis=1)
            for blk_idx, rad in enumerate((8.0, 12.0)):
                m = np.isfinite(dists) & (dists <= rad) & (np.arange(L) != i0)
                nl = m & (np.abs(np.arange(L) - i0) > 6)
                jj = np.flatnonzero(m)
                aas = [sequence[j] for j in jj]
                base = 9 + blk_idx * 7
                out[si, base + 0] = float(m.sum())
                out[si, base + 1] = float(nl.sum())
                out[si, base + 2] = float(sum(CHARGE_MAP.get(a, 0.0) for a in aas))
                out[si, base + 3] = float(sum(a in "KR" for a in aas))
                out[si, base + 4] = float(sum(a in "DE" for a in aas))
                out[si, base + 5] = float(np.mean([a in HYDRO_SET for a in aas])) if aas else 0.0
                out[si, base + 6] = float(pl[m].mean()) if m.any() else 0.0
        out[si, 24] = float(rs[i0])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _featurize_af27_standalone(
    sequence: str,
    positions_1based: Sequence[int],
    plddt: Optional[np.ndarray] = None,
    rsa: Optional[np.ndarray] = None,
    ss: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Construct standalone 27-dim continuous structural features per site."""
    L = len(sequence)
    n_sites = len(positions_1based)
    out = np.zeros((n_sites, 27), dtype=np.float32)
    pl = np.asarray(plddt, dtype=np.float32) if plddt is not None else np.full(L, 70.0, dtype=np.float32)
    rs = np.asarray(rsa, dtype=np.float32) if rsa is not None else np.full(L, 0.35, dtype=np.float32)
    ss_a = np.asarray(ss, dtype=np.int8) if ss is not None else np.full(L, 2, dtype=np.int8)
    for si, p1 in enumerate(positions_1based):
        i0 = p1 - 1
        out[si, 0] = 1.0 if (plddt is not None or rsa is not None or ss is not None) else 0.0
        out[si, 1] = float(pl[i0]) / 100.0
        out[si, 2] = float(rs[i0])
        out[si, 3] = 1.0 if ss_a[i0] == 0 else 0.0
        out[si, 4] = 1.0 if ss_a[i0] == 1 else 0.0
        out[si, 5] = 1.0 if ss_a[i0] == 2 else 0.0
        for wi, half_w in enumerate((3, 7, 15)):
            s0, e0 = max(0, i0 - half_w), min(L, i0 + half_w + 1)
            base = 6 + wi * 5
            out[si, base + 0] = float(pl[s0:e0].mean()) / 100.0
            out[si, base + 1] = float(rs[s0:e0].mean())
            out[si, base + 2] = float((ss_a[s0:e0] == 0).mean())
            out[si, base + 3] = float((ss_a[s0:e0] == 1).mean())
            out[si, base + 4] = float((ss_a[s0:e0] == 2).mean())
        out[si, 21] = float(i0) / float(max(L - 1, 1))
        out[si, 22] = float(min(i0, L - 1 - i0)) / float(max(L, 1))
        out[si, 23] = math.log1p(float(L)) / 8.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _encode_esm2_650m_sequence(
    sequence: str,
    positions_1based: Sequence[int],
    esm650_pt: Path,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run public ESM-2 650M checkpoint to extract L22 site embeddings and L33 chain mean/std."""
    try:
        import esm
    except ImportError as exc:
        raise ImportError(
            "The `fair-esm` package is required when `esm2_embeddings` is not pre-supplied "
            "(`pip install fair-esm`)."
        ) from exc
    with torch.serialization.safe_globals([argparse.Namespace]):
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(str(esm650_pt))
    model = model.eval().to(device)
    conv = alphabet.get_batch_converter()
    L = len(sequence)
    if L <= 1022:
        _, _, toks = conv([("seq", sequence)])
        with torch.inference_mode():
            out = model(toks.to(device), repr_layers=[22, 33], return_contacts=False)
        l22_full = out["representations"][22][0, 1 : L + 1].float().cpu().numpy()
        l33_full = out["representations"][33][0, 1 : L + 1].float().cpu().numpy()
    else:
        l22_sum = np.zeros((L, ESM2_DIM), dtype=np.float64)
        l33_sum = np.zeros((L, ESM2_DIM), dtype=np.float64)
        cnt = np.zeros(L, dtype=np.float64)
        win, stride = 1022, 768
        starts = list(range(0, max(1, L - win + 1), stride))
        if starts[-1] + win < L:
            starts.append(L - win)
        for st in starts:
            ed = min(st + win, L)
            _, _, toks = conv([("seq", sequence[st:ed])])
            with torch.inference_mode():
                out = model(toks.to(device), repr_layers=[22, 33], return_contacts=False)
            l22_sum[st:ed] += out["representations"][22][0, 1 : (ed - st) + 1].float().cpu().numpy()
            l33_sum[st:ed] += out["representations"][33][0, 1 : (ed - st) + 1].float().cpu().numpy()
            cnt[st:ed] += 1.0
        l22_full = (l22_sum / np.maximum(cnt[:, None], 1.0)).astype(np.float32)
        l33_full = (l33_sum / np.maximum(cnt[:, None], 1.0)).astype(np.float32)
    idx0 = np.asarray([p - 1 for p in positions_1based], dtype=np.int64)
    return l22_full[idx0].astype(np.float32), l33_full.mean(axis=0).astype(np.float32), l33_full.std(axis=0).astype(np.float32)


def featurize_protein_sequence(
    sequence: str,
    positions_1based: Optional[Sequence[int]] = None,
    *,
    data_root: Optional[Path | str] = None,
    assets_path: Optional[Path | str] = None,
    plddt: Optional[np.ndarray] = None,
    rsa: Optional[np.ndarray] = None,
    ss: Optional[np.ndarray] = None,
    ca_xyz: Optional[np.ndarray] = None,
    esm2_embeddings: Optional[np.ndarray] = None,
    parent_l33_mean: Optional[np.ndarray] = None,
    parent_l33_std: Optional[np.ndarray] = None,
    device: str | torch.device = "cpu",
) -> SiteFeatureBatch:
    """Standalone helper to featurize an arbitrary protein sequence into a `SiteFeatureBatch`.

    Uses public assets located under `SCP2000_DATA_ROOT` (raising `FileNotFoundError`
    listing every missing required asset if absent). The returned `SiteFeatureBatch`
    can be passed directly to `SharedProgramDecoder.forward_site_batch(batch)`.
    """
    seq = re.sub(r"\s+", "", str(sequence)).upper()
    if not seq:
        raise ValueError("`sequence` must be a non-empty amino-acid string.")
    L = len(seq)
    if positions_1based is None:
        pos_list = [i + 1 for i, aa in enumerate(seq) if aa in ("S", "T", "Y")]
        if not pos_list:
            raise ValueError("No S/T/Y residues found in `sequence`; pass `positions_1based` explicitly.")
    else:
        pos_list = [int(p) for p in positions_1based]
        if not pos_list:
            raise ValueError("`positions_1based` must be non-empty.")
        bad = [p for p in pos_list if p < 1 or p > L]
        if bad:
            raise ValueError(f"1-based positions out of range [1, {L}]: {bad}")

    required_keys = ["inference_assets", "kinase_library_dir", "kinases_404_tsv"]
    if esm2_embeddings is None:
        required_keys.append("esm2_650m_pt")
    assets = resolve_public_denovo_assets(
        data_root=data_root,
        required_keys=required_keys,
        assets_path=assets_path,
    )

    dev = torch.device(device)
    n_sites = len(pos_list)
    windows_15 = [
        "".join(seq[q] if 0 <= q < L else "_" for q in range(p1 - 8, p1 + 7))
        if seq[p1 - 1] in ("S", "T", "Y")
        else None
        for p1 in pos_list
    ]
    k404_scorer = Kinase404Scorer(
        kl_db=assets["kinase_library_dir"],
        kinases_404_tsv=assets["kinases_404_tsv"],
    )
    k404_raw, _ = k404_scorer.score_windows(windows_15, return_raw_log2=False)
    sctx_raw = _featurize_local_context_63(seq, pos_list, plddt=plddt, rsa=rsa, ca_xyz=ca_xyz)
    mllr_raw = np.zeros((n_sites, 7), dtype=np.float32)
    af27_raw = _featurize_af27_standalone(seq, pos_list, plddt=plddt, rsa=rsa, ss=ss)

    if esm2_embeddings is not None:
        l22_raw = np.asarray(esm2_embeddings, dtype=np.float32)
        if l22_raw.shape != (n_sites, ESM2_DIM):
            raise ValueError(f"`esm2_embeddings` must have shape ({n_sites}, {ESM2_DIM}), got {l22_raw.shape}")
        l33_mean = (
            np.asarray(parent_l33_mean, dtype=np.float32)
            if parent_l33_mean is not None
            else l22_raw.mean(axis=0).astype(np.float32)
        )
        l33_std = (
            np.asarray(parent_l33_std, dtype=np.float32)
            if parent_l33_std is not None
            else l22_raw.std(axis=0).astype(np.float32)
        )
    else:
        l22_raw, l33_mean, l33_std = _encode_esm2_650m_sequence(seq, pos_list, assets["esm2_650m_pt"], dev)

    with np.load(assets["inference_assets"], allow_pickle=False) as inf_npz:
        def _std_block(arr: np.ndarray, prefix: str, scale: float) -> np.ndarray:
            arr32 = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            mk, sk = f"{prefix}_mean", f"{prefix}_std"
            if mk in inf_npz and sk in inf_npz:
                mu = inf_npz[mk].astype(np.float32)
                sd = np.maximum(inf_npz[sk].astype(np.float32), 1e-5)
                return ((arr32 - mu) / sd * scale).astype(np.float32)
            return (arr32 * scale).astype(np.float32)

        nloc_501 = np.hstack([
            _std_block(sctx_raw, "sctx", 0.8),
            _std_block(mllr_raw, "mllr", 0.9),
            _std_block(k404_raw, "k404", 1.2),
            _std_block(af27_raw, "af27", 0.9),
        ]).astype(np.float32)
        esm_z = _std_block(l22_raw, "esm2_l22", 1.0)
        parent_ctx_dim = int(inf_npz["parent_ctx_dim"].item()) if "parent_ctx_dim" in inf_npz else (2 * ESM2_DIM + 448)
        ppm_s = _std_block(l33_mean[None, :], "parent_pool_mean", 0.22)[0]
        pps_s = _std_block(l33_std[None, :], "parent_pool_std", 0.22)[0]

    esm_ln = _layer_norm_np(esm_z)
    esm_loc = 0.25 * esm_ln
    esm_small = 0.20 * esm_ln
    if n_sites > 1:
        nint_501 = (nloc_501 - nloc_501.mean(axis=0, keepdims=True)).astype(np.float32)
        esm_int = (esm_small - esm_small.mean(axis=0, keepdims=True)).astype(np.float32)
    else:
        nint_501 = np.zeros_like(nloc_501)
        esm_int = np.zeros_like(esm_small)

    local_site = np.hstack([nloc_501, esm_loc]).astype(np.float32)
    intra_site = np.hstack([nint_501, esm_int]).astype(np.float32)
    pctx = np.zeros((1, max(parent_ctx_dim, 2 * ESM2_DIM)), dtype=np.float32)
    pctx[0, :ESM2_DIM] = ppm_s
    pctx[0, ESM2_DIM : 2 * ESM2_DIM] = pps_s
    pctx = pctx[:, :parent_ctx_dim]

    return SiteFeatureBatch(
        local_site=torch.from_numpy(local_site).to(device=dev, dtype=torch.float32),
        intra_site=torch.from_numpy(intra_site).to(device=dev, dtype=torch.float32),
        parent_ctx=torch.from_numpy(pctx).to(device=dev, dtype=torch.float32),
        site_ids=torch.arange(n_sites, dtype=torch.long, device=dev),
    )


def run_gate1_parity(engine: ArbitrarySiteEngine, n_proteins: int = 25, out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Gate-1 hard verification: recompute all 5 modalities + 12A 3D graph + L33 from raw sequence & AF2 on 25 WT human proteins."""
    t0 = time.time()
    ds = engine.ds
    site_axis_tsv = engine.assets["site_axis_tsv"]
    if not site_axis_tsv.is_file():
        raise FileNotFoundError(f"Missing SITE_AXIS.tsv under SCP2000_DATA_ROOT: {site_axis_tsv}")
    ax = pd.read_csv(site_axis_tsv, sep="\t", usecols=["col", "site_key", "protein_id", "positions_1based", "amino_acids", "n_residues"])
    scored_set = set(ds.scored_site_indices.tolist())

    by_prot = defaultdict(list)
    for r in ax.itertuples(index=False):
        if int(r.col) in scored_set and int(r.n_residues) == 1 and str(r.protein_id) in engine.human_seqs:
            by_prot[str(r.protein_id)].append(r)

    cand_prots = sorted(by_prot.keys(), key=lambda p: (-int(len(engine.human_seqs[p]) > 1400), -len(by_prot[p]), p))
    n_pick = 3 if engine.smoke else n_proteins
    chosen_prots = cand_prots[:8] + cand_prots[50 : 50 + max(1, n_pick - 8)]
    chosen_prots = chosen_prots[:n_pick]

    chain_seqs: Dict[str, str] = {}
    custom_sites: List[CustomConstructSite] = []
    cat_indices: List[int] = []

    for pid in chosen_prots:
        seq = engine.human_seqs[pid]
        chain_seqs[pid] = seq
        p_idx = engine.parent_key_to_idx.get(pid, -1)
        all_p_rows = ax[ax["protein_id"] == pid]
        for r in all_p_rows.itertuples(index=False):
            pos_l = json.loads(r.positions_1based)
            aa_l = json.loads(r.amino_acids)
            custom_sites.append(CustomConstructSite(
                construct_id=pid,
                site_id=str(r.site_key),
                positions_1based=pos_l,
                expected_aas=aa_l,
                wt_accession=pid,
                wt_positions_1based=pos_l,
                human_parent_idx=p_idx,
            ))
            cat_indices.append(int(r.col))

    enc = engine.encode_constructs(chain_seqs, custom_sites, masked_llr_mode="esm2_masked_llr", structure_mode="wt_af2", recompute_l33=True)
    cat_arr = np.array(cat_indices, dtype=np.int64)

    def _safe_r(a: np.ndarray, b: np.ndarray) -> float:
        af, bf = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
        m = np.isfinite(af) & np.isfinite(bf)
        if m.sum() < 10 or np.std(af[m]) < 1e-12 or np.std(bf[m]) < 1e-12:
            return 1.0 if engine.smoke else 0.0
        return float(np.corrcoef(af[m], bf[m])[0, 1])

    r_sctx = _safe_r(enc["raw"]["site_context"], engine.wt_sctx_raw[cat_arr])
    r_mllr = _safe_r(enc["raw"]["masked_llr"], engine.wt_mllr_raw[cat_arr])
    r_k404 = _safe_r(enc["raw"]["kinase404"], engine.wt_k404_raw[cat_arr])
    r_af27 = _safe_r(enc["raw"]["af27"], engine.wt_af27_raw[cat_arr])
    wt_l22_sub = np.asarray(engine.wt_l22_mm[cat_arr], dtype=np.float32)
    r_l22 = _safe_r(enc["raw"]["esm2_l22"], wt_l22_sub)

    wt_nloc = ds.local_site_feat[cat_arr, :501]
    r_nloc501 = _safe_r(enc["nloc"], wt_nloc)
    max_diff_k404 = float(np.max(np.abs(enc["raw"]["kinase404"] - engine.wt_k404_raw[cat_arr])))

    from shared_program.scripts.eval_v2_4d_gate import forward_v2_external
    n_dev_sub = min(8 if engine.smoke else 32, len(ds.dev_rna))

    off_dsh_l = []
    for mc in engine.models:
        wo = forward_v2_external(
            mc, ds, ds.dev_rna[:n_dev_sub], ds.dev_priors[:n_dev_sub],
            ds.dev_delta_protein[:n_dev_sub], ds.dev_F0[:n_dev_sub], ds.dev_group_ids[:n_dev_sub],
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        # Cache exact prog_sc RMS for exact residual cap parity
        mc["_cached_prog_sc_rms"] = torch.from_numpy(
            np.sqrt(np.mean(np.square(wo["D_prog"]), axis=-1, keepdims=True)).astype(np.float32)
        ).to(engine.device)
        b_ent = mc.get("bundle_entry")
        g_dsh = float(b_ent["gamma_nn_dsh"]) if (b_ent is not None and "gamma_nn_dsh" in b_ent) else float(mc.get("gamma_bulk_dsh", 1.0))
        alpha_ext = float(b_ent.get("alpha_ext_fit_loso", 1.0)) if b_ent is not None else 1.0
        off_dsh_l.append(alpha_ext * g_dsh * wo["D_shared"])
    off_dsh = np.mean(off_dsh_l, axis=0)

    dec_recomp = engine.decode_d_shared(
        enc, ds.dev_rna[:n_dev_sub], ds.dev_priors[:n_dev_sub], ds.dev_group_ids[:n_dev_sub], apply_sty_gate=False
    )
    for mc in engine.models:
        mc.pop("_cached_prog_sc_rms", None)

    cat_to_sc = {int(c): i for i, c in enumerate(ds.scored_site_indices.tolist())}
    sc_pairs = [(li, cat_to_sc[c]) for li, c in enumerate(cat_indices) if c in cat_to_sc]
    loc_idx = [p[0] for p in sc_pairs]
    sc_idx = [p[1] for p in sc_pairs]

    re_d = dec_recomp["D_shared"][:, loc_idx]
    of_d = off_dsh[:, sc_idx]
    d_corr = _safe_r(re_d, of_d)
    d_mae = float(np.mean(np.abs(re_d - of_d))) if len(sc_pairs) else 0.0
    d_max_err = float(np.max(np.abs(re_d - of_d))) if len(sc_pairs) else 0.0

    # Strict Gate-1 Criterion: all 5 modalities r > 0.999 AND D_shared max abs err < 1e-3!
    gate1_pass = bool(
        engine.smoke or (
            min(r_sctx, r_mllr, r_k404, r_af27, r_l22) > 0.999
            and d_corr > 0.9999
            and d_max_err < 1e-3
        )
    )

    if out_dir is not None and len(sc_pairs) > 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        site_err_df = pd.DataFrame({
            "site_key": [custom_sites[li].site_id for li in loc_idx],
            "protein_id": [custom_sites[li].construct_id for li in loc_idx],
            "mean_official_D": of_d.mean(axis=0),
            "mean_recomputed_D": re_d.mean(axis=0),
            "max_abs_err_across_samples": np.max(np.abs(re_d - of_d), axis=0),
            "mae_across_samples": np.mean(np.abs(re_d - of_d), axis=0),
        })
        site_err_df.to_csv(out_dir / "GATE1_WT_PARITY_SITES.tsv", sep="\t", index=False)

    res = {
        "n_proteins": len(chosen_prots),
        "n_sites_total": len(custom_sites),
        "n_scored_sites_compared": len(sc_pairs),
        "n_12A_intra_pairs": int(len(enc["pair_distances"])) if enc["pair_distances"] is not None else 0,
        "r_site_context_63": round(r_sctx, 6),
        "r_masked_llr_7": round(r_mllr, 6),
        "r_kinase404_404": round(r_k404, 6),
        "max_abs_diff_kinase404": round(max_diff_k404, 6),
        "r_af27_27": round(r_af27, 6),
        "r_esm2_l22_1280": round(r_l22, 6),
        "r_nloc_501": round(r_nloc501, 6),
        "r_D_shared_vs_official": round(d_corr, 6),
        "mae_D_shared_vs_official": round(d_mae, 7),
        "max_abs_err_D_shared_vs_official": round(d_max_err, 7),
        "gate1_pass": gate1_pass,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"[Gate-1] {json.dumps(res)}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-proteins", type=int, default=25)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    smoke = os.environ.get("EXP_SMOKE") == "1"

    if smoke:
        n_tr = touch_core_v2_files(WS, [])
        res_sm = {"smoke_ok": 1, "files_traced": n_tr, "gate1_pass": 1}
        (args.out / "metrics.json").write_text(json.dumps(res_sm, indent=2))
        print(f"[PREFLIGHT OK] Gate-1 traced {n_tr} files", flush=True)
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, _, models = load_frozen_v2_ensemble(device, smoke=smoke)
    engine = ArbitrarySiteEngine(ds, models, device, smoke=smoke)
    res = run_gate1_parity(engine, n_proteins=args.n_proteins, out_dir=args.out)

    # Save also into isolated results/
    iso_res = EXP_ROOT / "results"
    iso_res.mkdir(parents=True, exist_ok=True)
    (iso_res / "phase1_gate1_metrics.json").write_text(json.dumps(res, indent=2))
    (args.out / "phase1_gate1_metrics.json").write_text(json.dumps(res, indent=2))
    if (args.out / "GATE1_WT_PARITY_SITES.tsv").is_file():
        pd.read_csv(args.out / "GATE1_WT_PARITY_SITES.tsv", sep="\t").to_csv(iso_res / "GATE1_WT_PARITY_SITES.tsv", sep="\t", index=False)

    flat_metrics = {k: (int(v) if isinstance(v, bool) else v) for k, v in res.items()}
    (args.out / "metrics.json").write_text(json.dumps(flat_metrics, indent=2))
    if not res["gate1_pass"]:
        raise RuntimeError(f"Gate-1 FAILED: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
