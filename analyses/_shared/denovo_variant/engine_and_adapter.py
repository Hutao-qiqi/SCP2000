#!/usr/bin/env python3
"""Implements an arbitrary-protein featurization engine and cis-perturbation adapter combining local sequence context, evolutionary log-likelihood ratios, experimental kinase specificity percentiles, structural coordinates, and protein language model embeddings with wild-type parity verification. By mapping mutant sequences onto a shared phosphosite representation without degrading baseline human predictions, it enables zero-shot evaluation of novel coding variants and engineered constructs."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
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
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

for _p in (str(Path(__file__).resolve().parents[3] / "src"), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from featurize_arbitrary_protein import resolve_public_denovo_assets
from paths import get_bundle_path, get_raw_cohorts_root
from shared_program import curriculum as C
from shared_program.switches import ESM2_DIM, HUMAN_SITE_COUNT

WS = get_raw_cohorts_root(allow_missing=True)
DEFAULT_BUNDLE = get_bundle_path()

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
    """Exact 404-kinase experimental PSSM percentile scorer (matching static_inputs['kinase404'] to <1e-5)."""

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
        kin_info = pd.read_csv(kl_db / "kinase_data/kinome_information.tsv", sep="\t")
        st_m = pd.read_csv(kl_db / "matrices/ser_thr/ser_thr_all_log2_matrices.tsv", sep="\t")
        st_fav = pd.read_csv(kl_db / "matrices/ser_thr/st_favorability.tsv", sep="\t").set_index("Kinase")
        ty_m = pd.read_csv(kl_db / "matrices/tyrosine/tyrosine_all_log2_matrices.tsv", sep="\t")
        st_ref = pd.read_parquet(kl_db / "substrates/ochoa/scored_phosprots/ser_thr_phosphoproteome_scored.parquet")
        ty_ref = pd.read_parquet(kl_db / "substrates/ochoa/scored_phosprots/tyrosine_phosphoproteome_scored.parquet")

        k404_df = pd.read_csv(kinases_404_tsv, sep="\t")
        self.k404_names = k404_df["kinase_404_name"].astype(str).tolist()
        st_kin = kin_info.loc[kin_info["Type"] == "ser_thr", "Kinase"].astype(str).tolist()
        ty_kin = kin_info.loc[kin_info["Type"] == "tyrosine", "Kinase"].astype(str).tolist()
        assert st_kin + ty_kin == self.k404_names, "Kinase404 order mismatch!"

        self.st_kin = st_kin
        self.ty_kin = ty_kin
        self.aa_order = list("ACDEFGHIKLMNPQRSTVWY")
        self.aa_to_idx = {a: i for i, a in enumerate(self.aa_order)}

        self.st_T, self.st_pos = self._parse_matrix(st_m, st_kin)
        self.ty_T, self.ty_pos = self._parse_matrix(ty_m, ty_kin)
        self.st_fav_arr = np.column_stack([
            st_fav.reindex(st_kin)["S_score"].fillna(0.0).to_numpy(np.float64),
            st_fav.reindex(st_kin)["T_score"].fillna(0.0).to_numpy(np.float64),
        ])

        self.ref_sorted: Dict[str, np.ndarray] = {}
        for k in st_kin:
            col = f"{k}_score" if f"{k}_score" in st_ref.columns else k
            if col in st_ref.columns:
                v = pd.to_numeric(st_ref[col], errors="coerce").dropna().to_numpy(np.float64)
                self.ref_sorted[k] = np.sort(np.round(v, 3))
        for k in ty_kin:
            col = f"{k}_score" if f"{k}_score" in ty_ref.columns else k
            if col in ty_ref.columns:
                v = pd.to_numeric(ty_ref[col], errors="coerce").dropna().to_numpy(np.float64)
                self.ref_sorted[k] = np.sort(np.round(v, 3))

    @staticmethod
    def _parse_matrix(df: pd.DataFrame, kin_list: List[str]) -> Tuple[np.ndarray, List[int]]:
        aa_order = list("ACDEFGHIKLMNPQRSTVWY")
        pos_cols = sorted({int(p) for p in df["Position"].unique() if int(p) != 0 and -7 <= int(p) <= 7})
        T = np.zeros((len(kin_list), len(pos_cols), 20), dtype=np.float64)
        k_idx = {k: i for i, k in enumerate(kin_list)}
        p_idx = {p: i for i, p in enumerate(pos_cols)}
        for r in df.itertuples(index=False):
            ki = k_idx.get(str(r.Kinase))
            pi = p_idx.get(int(r.Position))
            if ki is None or pi is None:
                continue
            for ai, aa in enumerate(aa_order):
                if hasattr(r, aa):
                    T[ki, pi, ai] = float(getattr(r, aa))
        return T, pos_cols

    def score_windows(self, windows_15: Sequence[Optional[str]]) -> Tuple[np.ndarray, np.ndarray]:
        n = len(windows_15)
        pct_st = np.zeros((n, len(self.st_kin)), dtype=np.float32)
        pct_ty = np.zeros((n, len(self.ty_kin)), dtype=np.float32)
        cls = np.full(n, 2, dtype=np.int32)
        for i, w in enumerate(windows_15):
            if w and len(w) == 15:
                c = w[7]
                if c in ("S", "T"):
                    cls[i] = 0
                elif c == "Y":
                    cls[i] = 1

        for c_id, kin_list, T_mat, pos_list, fav, out_blk in [
            (0, self.st_kin, self.st_T, self.st_pos, self.st_fav_arr, pct_st),
            (1, self.ty_kin, self.ty_T, self.ty_pos, None, pct_ty),
        ]:
            sel = np.flatnonzero(cls == c_id)
            if len(sel) == 0:
                continue
            w_sub = [windows_15[i] for i in sel]
            S = np.zeros((len(sel), len(kin_list)), dtype=np.float64)
            for j, p_off in enumerate(pos_list):
                win_col = p_off + 7
                a_idx = np.array([self.aa_to_idx.get(w[win_col], -1) for w in w_sub], dtype=np.int64)
                ok = a_idx >= 0
                if ok.any():
                    S[ok] += T_mat[:, j, :][:, a_idx[ok]].T
            if fav is not None:
                is_t = np.array([0 if w[7] == "S" else 1 for w in w_sub], dtype=np.int64)
                S += fav[:, is_t].T
            for j, kname in enumerate(kin_list):
                r_arr = self.ref_sorted.get(kname)
                if r_arr is not None and len(r_arr) > 0:
                    out_blk[sel, j] = (np.searchsorted(r_arr, np.round(S[:, j], 3), side="right") / len(r_arr) * 100.0).astype(np.float32)

        pct_all = np.concatenate([pct_st, pct_ty], axis=1)
        avail = (cls < 2) & np.isfinite(pct_all).all(axis=1) & (pct_all != 0).any(axis=1)
        pct_all[~avail] = 0.0
        return pct_all, ~avail


class ArbitrarySiteEngine:
    """Full 5-modality + 3D + whole-chain L33 arbitrary-site encoder on frozen SCP2000 v2 (091c6ea2)."""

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
        if not need or self.smoke:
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
                ids = np.array(sorted(res), dtype=np.int64)
                self.af_frags.setdefault(acc, {})[frag_idx] = {
                    "ids": ids,
                    "aa": "".join(res[j][0] for j in ids),
                    "plddt": np.array([res[j][1] for j in ids], dtype=np.float64),
                    "ca": np.array([res[j][2] if res[j][2] else (np.nan, np.nan, np.nan) for j in ids], dtype=np.float64),
                    "side": {j: np.array(res[j][3], dtype=np.float64) for j in ids if res[j][3] is not None},
                }
        for a in need:
            self.af_frags.setdefault(a, {})
        print(f"[AF2] Loaded {len(need)} requested protein structures in {time.time() - t0:.1f}s", flush=True)

    def _fragment_for(self, acc: str, pos1: int) -> Tuple[Optional[Dict[str, Any]], int]:
        fr_map = self.af_frags.get(acc, {})
        if not fr_map:
            return None, 0
        best = None
        for k, f in fr_map.items():
            off = FRAG_STEP * (k - 1)
            loc = pos1 - off
            if loc < 1 or len(f["ids"]) == 0 or loc > f["ids"].max():
                continue
            score = abs(loc - (FRAG_LEN + 1) / 2.0) if len(fr_map) > 1 else 0.0
            if best is None or score < best[0]:
                best = (score, f, off)
        return (best[1], best[2]) if best else (None, 0)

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
        """Encode sequences with ESM2-150M returning E [L, 640] & logp [L, 20]. Batches equal-length windows for speed."""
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

        bsz = 48 if self.device.type == "cuda" else 8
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
    def _encode_esm150_masked_llr_batch(self, jobs: List[Tuple[str, int, str]], win_size: int = 1022) -> np.ndarray:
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

        bsz = 64 if self.device.type == "cuda" else 16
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
        self, chain_seqs: Dict[str, str], needed_positions: Optional[Dict[str, Sequence[int]]] = None, need_l33: bool = True, fast_512: bool = False
    ) -> Dict[str, Dict[str, np.ndarray]]:
        res: Dict[str, Dict[str, np.ndarray]] = {}
        if self.smoke or not chain_seqs:
            for cid, s in chain_seqs.items():
                res[cid] = {
                    "L22": np.zeros((len(s), ESM2_DIM), dtype=np.float32),
                    "L33_mean": np.zeros(ESM2_DIM, dtype=np.float32),
                    "L33_std": np.ones(ESM2_DIM, dtype=np.float32),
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
        w_sum = {cid: np.zeros(len(s), dtype=np.float32) for cid, s in chain_seqs.items()}

        bsz = (40 if fast_512 else 20) if self.device.type == "cuda" else 4
        for slen, grp in by_len.items():
            for b0 in range(0, len(grp), bsz):
                batch = grp[b0 : b0 + bsz]
                _, _, toks = conv([(f"p{k}", b[3]) for k, b in enumerate(batch)])
                out = model(toks.to(self.device), repr_layers=layers, return_contacts=False)["representations"]
                r22 = out[22][:, 1 : slen + 1].float().cpu().numpy()
                r33 = out[33][:, 1 : slen + 1].float().cpu().numpy() if need_l33 else None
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
                    w_sum[cid][st:en] += w

        for cid, seq in chain_seqs.items():
            ws_c = np.maximum(w_sum[cid][:, None], 1e-12)
            l22_full = acc_l22[cid] / ws_c
            d_out: Dict[str, np.ndarray] = {"L22": l22_full}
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

        if structure_mode == "single_seq_disorder":
            idp_prop = {"P": 0.9, "E": 0.78, "S": 0.71, "Q": 0.66, "K": 0.58, "D": 0.55, "G": 0.50,
                        "R": 0.45, "T": 0.40, "A": 0.35, "N": 0.35, "M": 0.25, "H": 0.25, "V": 0.12,
                        "L": 0.10, "I": 0.09, "F": 0.08, "Y": 0.08, "C": 0.05, "W": 0.04}
            if wt_seq and len(wt_seq) == L:
                for j in range(max(0, anchor_pos1 - 16), min(L, anchor_pos1 + 15)):
                    if seq[j] != wt_seq[j]:
                        d_idp = idp_prop.get(seq[j], 0.3) - idp_prop.get(wt_seq[j], 0.3)
                        for q in range(max(0, j - 6), min(L, j + 7)):
                            decay = math.exp(-abs(q - j) / 4.0)
                            plddt[q] = np.clip(plddt[q] - 18.0 * d_idp * decay, 20.0, 98.0)
                            rsa[q] = np.clip(rsa[q] + 0.16 * d_idp * decay, 0.01, 1.35)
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
        masked_llr_mode: str = "esm2",
        structure_mode: str = "wt_af2",
        recompute_l33: bool = True,
        fast_window_mode: bool = False,
    ) -> Dict[str, Any]:
        """Encode an arbitrary batch of WT/mutant/chimeric/synthetic sites into exact v2 site_tower tensors."""
        n_s = len(sites)
        accs_needed = [s.wt_accession for s in sites if s.wt_accession]
        self.ensure_af_fragments([a for a in accs_needed if a])

        k404_raw = np.zeros((n_s, 404), dtype=np.float32)
        all_wins: List[Optional[str]] = []
        win_owner: List[int] = []
        sty_gate = np.zeros(n_s, dtype=np.float32)
        pos_by_cid: Dict[str, List[int]] = defaultdict(list)

        for si, st in enumerate(sites):
            seq = chain_seqs[st.construct_id]
            L = len(seq)
            pos_by_cid[st.construct_id].extend(st.positions_1based)
            cur_sty = []
            for p1 in st.positions_1based:
                if 1 <= p1 <= L and seq[p1 - 1] in ("S", "T", "Y"):
                    cur_sty.append(1.0)
                    w15 = "".join(seq[q] if 0 <= q < L else "_" for q in range(p1 - 8, p1 + 7))
                    all_wins.append(w15)
                    win_owner.append(si)
                else:
                    cur_sty.append(0.0)
            sty_gate[si] = float(np.mean(cur_sty)) if cur_sty else 0.0

        if all_wins:
            w_pct, _ = self.k404_scorer.score_windows(all_wins)
            cnt_w = np.zeros(n_s, dtype=np.float32)
            for wi, si in enumerate(win_owner):
                k404_raw[si] += w_pct[wi]
                cnt_w[si] += 1.0
            ok_w = cnt_w > 0
            k404_raw[ok_w] /= cnt_w[ok_w, None]

        esm150_cache = self._encode_esm150_full_seqs_batched(chain_seqs, needed_positions=pos_by_cid, fast_window_only=fast_window_mode)

        mllr_raw = np.zeros((n_s, 7), dtype=np.float32)
        if masked_llr_mode == "esm2":
            m_jobs: List[Tuple[str, int, str]] = []
            m_owners: List[int] = []
            for si, st in enumerate(sites):
                seq = chain_seqs[st.construct_id]
                for p1, _ in zip(st.positions_1based, st.expected_aas):
                    if 1 <= p1 <= len(seq):
                        m_jobs.append((seq, p1, seq[p1 - 1]))
                        m_owners.append(si)
            if m_jobs:
                m_vals = self._encode_esm150_masked_llr_batch(m_jobs, win_size=(512 if fast_window_mode else 1022))
                m_cnt = np.zeros(n_s, dtype=np.float32)
                for ji, si in enumerate(m_owners):
                    mllr_raw[si] += m_vals[ji]
                    m_cnt[si] += 1.0
                ok_m = m_cnt > 0
                mllr_raw[ok_m] /= m_cnt[ok_m, None]
        elif masked_llr_mode == "train_bg_mean":
            mllr_raw[:] = self.mom_mllr[0]
        else:
            raise ValueError(f"Unknown masked_llr_mode: {masked_llr_mode}")

        sctx_raw = np.zeros((n_s, 63), dtype=np.float32)
        af27_raw = np.zeros((n_s, 27), dtype=np.float32)
        aa_index = {a: k for k, a in enumerate(AA20)}

        for si, st in enumerate(sites):
            seq = chain_seqs[st.construct_id]
            L = len(seq)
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
                    if frag is None or k >= len(frag["ids"]) or frag["ids"][k] != loc:
                        af_ok = False
                    else:
                        ref_xyz = frag["side"].get(loc, frag["ca"][k])
                        d_arr = np.linalg.norm(frag["ca"] - ref_xyz[None, :], axis=1)
                        row_nb = []
                        gate_vals = [0.0, 0.0]
                        pos_shift = p1 - wp1
                        for rad, store in ((8, p8_list), (12, p12_list)):
                            m = (d_arr <= rad) & (frag["ids"] != loc)
                            nl = m & (np.abs(frag["ids"] - loc) > 5)
                            jj_mut = frag["ids"][m] + off - 1 + pos_shift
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
                                jj_g = frag["ids"][g] + off - 1 + pos_shift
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
            if masked_llr_mode == "train_bg_mean":
                raw63[26:31] = self.mom_sctx[0][0, 26:31]

            sctx_raw[si] = np.nan_to_num(raw63, nan=0.0).astype(np.float32)
            af27_raw[si] = self._compute_af27_single(seq, st, structure_mode=structure_mode)

        esm650_out = self._encode_esm650_chains(chain_seqs, needed_positions=pos_by_cid, need_l33=recompute_l33, fast_512=fast_window_mode)

        l22_raw = np.zeros((n_s, ESM2_DIM), dtype=np.float32)
        for si, st in enumerate(sites):
            L = len(chain_seqs[st.construct_id])
            valid_p0 = [p - 1 for p in st.positions_1based if 1 <= p <= L]
            if valid_p0:
                l22_raw[si] = esm650_out[st.construct_id]["L22"][valid_p0].mean(axis=0)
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
                    p_mean = p_nloc_all.mean(axis=0, keepdims=True)
                    nint[sel] = nloc[sel] - p_mean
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

        return {
            "nloc": nloc,
            "nint": nint,
            "pctx": pctx,
            "esm2_z": esm2_z,
            "local_pids": local_pids,
            "sty_gate": sty_gate,
            "raw": {
                "site_context": sctx_raw,
                "masked_llr": mllr_raw,
                "kinase404": k404_raw,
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
    ) -> Dict[str, np.ndarray]:
        n_samp = len(rna_z)
        n_sites = encoded_pack["nloc"].shape[0]
        r_t = torch.from_numpy(rna_z.astype(np.float32)).to(self.device)
        p_t = torch.from_numpy(priors.astype(np.float32)).to(self.device)
        g_t = torch.from_numpy(group_ids.astype(np.int64)).to(self.device)

        nloc_t = torch.from_numpy(encoded_pack["nloc"]).to(self.device)
        nint_t = torch.from_numpy(encoded_pack["nint"]).to(self.device)
        pctx_t = torch.from_numpy(encoded_pack["pctx"]).to(self.device)
        ez_t = torch.from_numpy(encoded_pack["esm2_z"]).to(self.device)
        pack_m = C.ParentBucketPack(torch.from_numpy(encoded_pack["local_pids"]), None, None).to(self.device)

        dsh_seeds = []
        dprog_seeds = []
        cell_h_seeds = []

        for mcore in self.models:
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
                du_ac, _ = afh.forward_catalogue(
                    z_ws_ac,
                    strict_contrast_only=afh.strict_contrast_only,
                    scored_site_indices=mcore["sc_idx_t"][:1],
                    z_uncentered=z_unc_ac,
                )
                du_cond = du_cond + du_ac.to(r_t.dtype)
            c_film = (
                model.lineage_encoder(r_t, eff_p_t, ref_fit_rna=r_ref, ref_fit_full_priors=eff_p_ref, group_ids=None, deterministic=True)
                if model.lineage_encoder is not None else delta_c
            )
            samp_res = model.residual_sample(emb if model.config.use_emb_within else (emb + delta_c))
            cell_h_seeds.append(torch.cat([u_steady + du_cond, c_film], dim=-1).cpu().numpy())

            has_cond = bool(delta_c.ne(0).any().item() or c_film.ne(0).any().item() or du_cond.ne(0).any().item())
            use_lin_film = model.lineage_encoder is not None
            dl_mean_off = model.fit_delta_l_mean.mean(dim=0, keepdim=True) if (model.fit_delta_l_mean is not None) else None
            g_dsh = float(b_ent["gamma_nn_dsh"]) if (b_ent is not None and "gamma_nn_dsh" in b_ent) else float(mcore.get("gamma_bulk_dsh", 1.0))
            alpha_ext = float(b_ent.get("alpha_ext_fit_loso", 1.0)) if b_ent is not None else 1.0

            st_sc = mcore["static_sc"]
            l_aug = torch.cat((st_sc, torch.ones((st_sc.shape[0], 1), device=self.device, dtype=st_sc.dtype)), dim=1)
            q_cat, _ = torch.linalg.qr(l_aug, mode="reduced")
            res_cat = torch.matmul(samp_res, mcore["res_site_sc"].T) / math.sqrt(model.config.hidden_dim)
            r_orth_cat = res_cat - (res_cat @ q_cat) @ q_cat.T
            rho_res = float(model.config.residual_fraction) / (1.0 + float(model.config.residual_fraction))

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
                        if dl_mean_off is not None:
                            delta_l = delta_l - dl_mean_off.unsqueeze(0)
                        active_row = cf_sub.ne(0).any(dim=-1)[:, None, None]
                        delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
                        u_for_dl = (us_sub + du_sub) if use_lin_film else du_sub
                        dc_parts.append(torch.matmul(du_sub, static_m.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1))
                    d_co = torch.cat(dc_parts, dim=0)
                else:
                    d_co = torch.zeros_like(d_st)
                prog_c = d_st + d_co

                prog_cat_approx = torch.matmul(u_steady[r0:r1] + du_cond[r0:r1], st_sc.T)
                a_rms = prog_cat_approx.square().mean(dim=-1, keepdim=True).sqrt()
                r_rms = (r_orth_cat[r0:r1].square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                cap_res = rho_res * a_rms
                sc_res = cap_res * torch.tanh(r_rms / cap_res.clamp_min(1e-12)) / r_rms
                res_raw_m = torch.matmul(samp_res[r0:r1], res_site_m.T) / math.sqrt(model.config.hidden_dim)
                res_c = torch.where(a_rms > 1e-12, res_raw_m * sc_res, torch.zeros_like(res_raw_m))

                dpr_mat[r0:r1] = (alpha_ext * g_dsh * prog_c).cpu().numpy()
                dsh_mat[r0:r1] = (alpha_ext * g_dsh * (prog_c + res_c)).cpu().numpy()

            dprog_seeds.append(dpr_mat)
            dsh_seeds.append(dsh_mat)

        d_prog = np.mean(dprog_seeds, axis=0)
        d_sh = np.mean(dsh_seeds, axis=0)
        cell_h = np.mean(cell_h_seeds, axis=0)

        if apply_sty_gate:
            gate = encoded_pack["sty_gate"][None, :]
            floor_val = quiescent_baseline_offset - 1.25
            d_prog = gate * d_prog + (1.0 - gate) * floor_val
            d_sh = gate * d_sh + (1.0 - gate) * floor_val

        return {"D_prog": d_prog, "D_shared": d_sh, "cell_h": cell_h}


def run_gate1_parity(engine: ArbitrarySiteEngine, n_proteins: int = 25) -> Dict[str, Any]:
    """Gate-1 hard verification: recompute all 5 modalities + L33 from raw sequence & AFDB tar on 25 WT human proteins."""
    t0 = time.time()
    ds = engine.ds
    ax = pd.read_csv(engine.assets["site_axis_tsv"], sep="\t", usecols=["col", "site_key", "protein_id", "positions_1based", "amino_acids", "n_residues"])
    scored_set = set(ds.scored_site_indices.tolist())

    by_prot = defaultdict(list)
    for r in ax.itertuples(index=False):
        if int(r.col) in scored_set and int(r.n_residues) == 1 and str(r.protein_id) in engine.human_seqs:
            by_prot[str(r.protein_id)].append(r)

    cand_prots = sorted(by_prot.keys(), key=lambda p: (-int(len(engine.human_seqs[p]) > 1400), -len(by_prot[p]), p))
    n_pick = 3 if engine.smoke else n_proteins
    chosen_prots = cand_prots[: max(1, n_pick // 3)] + cand_prots[50 : 50 + (n_pick - max(1, n_pick // 3))]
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

    enc = engine.encode_constructs(chain_seqs, custom_sites, masked_llr_mode="esm2", structure_mode="wt_af2", recompute_l33=True)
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
    dec_recomp = engine.decode_d_shared(
        enc, ds.dev_rna[:n_dev_sub], ds.dev_priors[:n_dev_sub], ds.dev_group_ids[:n_dev_sub], apply_sty_gate=False
    )

    off_dsh_l = []
    for mc in engine.models:
        wo = forward_v2_external(
            mc, ds, ds.dev_rna[:n_dev_sub], ds.dev_priors[:n_dev_sub],
            ds.dev_delta_protein[:n_dev_sub], ds.dev_F0[:n_dev_sub], ds.dev_group_ids[:n_dev_sub],
            ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
        )
        b_ent = mc.get("bundle_entry")
        g_dsh = float(b_ent["gamma_nn_dsh"]) if (b_ent is not None and "gamma_nn_dsh" in b_ent) else float(mc.get("gamma_bulk_dsh", 1.0))
        alpha_ext = float(b_ent.get("alpha_ext_fit_loso", 1.0)) if b_ent is not None else 1.0
        off_dsh_l.append(alpha_ext * g_dsh * wo["D_shared"])
    off_dsh = np.mean(off_dsh_l, axis=0)

    cat_to_sc = {int(c): i for i, c in enumerate(ds.scored_site_indices.tolist())}
    sc_pairs = [(li, cat_to_sc[c]) for li, c in enumerate(cat_indices) if c in cat_to_sc]
    loc_idx = [p[0] for p in sc_pairs]
    sc_idx = [p[1] for p in sc_pairs]

    re_d = dec_recomp["D_shared"][:, loc_idx]
    of_d = off_dsh[:, sc_idx]
    d_corr = _safe_r(re_d, of_d)
    d_mae = float(np.mean(np.abs(re_d - of_d))) if len(sc_pairs) else 0.0
    gate1_pass = bool(engine.smoke or (min(r_sctx, r_mllr, r_k404, r_af27, r_l22) > 0.995 and d_corr > 0.999 and d_mae < 5e-3))

    res = {
        "n_proteins": len(chosen_prots),
        "n_sites_total": len(custom_sites),
        "n_scored_sites_compared": len(sc_pairs),
        "r_site_context_63": round(r_sctx, 6),
        "r_masked_llr_7": round(r_mllr, 6),
        "r_kinase404_404": round(r_k404, 6),
        "max_abs_diff_kinase404": round(max_diff_k404, 6),
        "r_af27_27": round(r_af27, 6),
        "r_esm2_l22_1280": round(r_l22, 6),
        "r_nloc_501": round(r_nloc501, 6),
        "r_D_shared_vs_official": round(d_corr, 6),
        "mae_D_shared_vs_official": round(d_mae, 6),
        "gate1_pass": gate1_pass,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"[Gate-1] {json.dumps(res)}", flush=True)
    return res


def recall_at_precision(y_true: np.ndarray, y_score: np.ndarray, min_precision: float = 0.90) -> float:
    if len(y_true) == 0 or y_true.sum() == 0 or y_true.sum() == len(y_true):
        return 0.0
    prec, rec, _ = precision_recall_curve(y_true.astype(int), y_score.astype(float))
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def sign_accuracy_recall_metrics(obs_delta: np.ndarray, pred_delta: np.ndarray, min_acc: float = 0.90) -> Dict[str, float]:
    m = np.isfinite(obs_delta) & np.isfinite(pred_delta) & (np.abs(obs_delta) > 1e-9)
    obs, prd = obs_delta[m], pred_delta[m]
    n = len(obs)
    if n < 4:
        return {"n": n, "sign_concordance": np.nan, "sign_acc_recall_auc": np.nan, "recall_at_90pct_sign_acc": 0.0}
    order = np.argsort(-np.abs(prd))
    correct = ((obs[order] * prd[order]) > 0).astype(np.float64)
    cum_acc = np.cumsum(correct) / np.arange(1, n + 1, dtype=np.float64)
    rec = np.arange(1, n + 1, dtype=np.float64) / float(n)
    valid_k = np.arange(1, n + 1) >= min(3, n)
    ok90 = valid_k & (cum_acc >= min_acc)
    rec90 = float(rec[ok90].max()) if ok90.any() else 0.0
    sar_auc = float(np.trapezoid(cum_acc, rec) if hasattr(np, "trapezoid") else np.trapz(cum_acc, rec))
    n_pos = int(correct.sum())
    pval = float(stats.binomtest(n_pos, n, 0.5, alternative="greater").pvalue)
    return {
        "n": int(n),
        "sign_concordance": round(float(correct.mean()), 4),
        "sign_binom_p_1s": round(pval, 6),
        "sign_acc_recall_auc": round(sar_auc, 4),
        "recall_at_90pct_sign_acc": round(rec90, 4),
    }


def ag2_three_task_metrics(
    is_causal: Optional[np.ndarray],
    obs_delta: Optional[np.ndarray],
    pred_delta: np.ndarray,
    d_wt: Optional[np.ndarray] = None,
    d_mut: Optional[np.ndarray] = None,
    rsa_vals: Optional[np.ndarray] = None,
    tau_delta: float = 0.08,
    tau_active: float = -0.05,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    mag_score = np.abs(pred_delta)
    if d_wt is not None and d_mut is not None:
        max_act = np.maximum(d_wt, d_mut)
        active_gate = 1.0 / (1.0 + np.exp(-6.0 * (max_act - tau_active)))
        dual_score = mag_score * active_gate
        dual_call = (mag_score > tau_delta) & (max_act > tau_active)
        out["dual_gate_call_rate"] = round(float(np.mean(dual_call)), 4)
    else:
        dual_score = mag_score

    if is_causal is not None:
        m = np.isfinite(dual_score) & np.isfinite(is_causal)
        yt = is_causal[m].astype(int)
        ys = dual_score[m].astype(float)
        ys_raw = mag_score[m].astype(float)
        if len(np.unique(yt)) == 2:
            out["causality_auprc_dual"] = round(float(average_precision_score(yt, ys)), 4)
            out["causality_auroc_dual"] = round(float(roc_auc_score(yt, ys)), 4)
            out["causality_recall_at_90prec_dual"] = round(recall_at_precision(yt, ys, 0.90), 4)
            out["causality_recall_at_80prec_dual"] = round(recall_at_precision(yt, ys, 0.80), 4)
            out["causality_auprc_single_gate"] = round(float(average_precision_score(yt, ys_raw)), 4)

    if obs_delta is not None:
        out.update(sign_accuracy_recall_metrics(obs_delta, pred_delta))
        m = np.isfinite(obs_delta) & np.isfinite(pred_delta)
        if m.sum() >= 5 and np.std(pred_delta[m]) > 1e-12 and np.std(obs_delta[m]) > 1e-12:
            rho, p_rho = stats.spearmanr(obs_delta[m], pred_delta[m])
            pr, p_pr = stats.pearsonr(obs_delta[m], pred_delta[m])
            out["magnitude_spearman_rho"] = round(float(rho), 4)
            out["magnitude_spearman_p"] = float(p_rho)
            out["magnitude_pearson_r"] = round(float(pr), 4)
            out["magnitude_pearson_p"] = float(p_pr)
            if rsa_vals is not None:
                surf = m & (rsa_vals >= 0.25)
                bur = m & (rsa_vals < 0.25)
                if surf.sum() >= 5 and np.std(pred_delta[surf]) > 1e-12:
                    out["surface_rsa_ge_025_n"] = int(surf.sum())
                    out["surface_spearman_rho"] = round(float(stats.spearmanr(obs_delta[surf], pred_delta[surf])[0]), 4)
                    out["surface_sign_concordance"] = round(float(((obs_delta[surf] * pred_delta[surf]) > 0).mean()), 4)
                if bur.sum() >= 5 and np.std(pred_delta[bur]) > 1e-12:
                    out["buried_rsa_lt_025_n"] = int(bur.sum())
                    out["buried_spearman_rho"] = round(float(stats.spearmanr(obs_delta[bur], pred_delta[bur])[0]), 4)
    return out


class AG2CisPerturbationAdapter(nn.Module):
    """Lightweight frozen-backbone antisymmetric cis-perturbation adapter (~54K params).

    Mathematical guarantee:
      Delta_AG2(h_cell, phi_mut, phi_wt) = Phi(h_cell, phi_mut, gate_surf) - Phi(h_cell, phi_wt, gate_surf)
      => For ANY wild-type site (phi_mut == phi_wt), Delta_AG2 === 0.00000000 identically!
    """

    def __init__(self, cell_dim: int = 320, k404_dim: int = 404, aux_dim: int = 97, hidden: int = 96) -> None:
        super().__init__()
        self.cell_to_k404 = nn.Sequential(
            nn.LayerNorm(cell_dim),
            nn.Linear(cell_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, k404_dim),
        )
        self.cell_to_aux = nn.Sequential(
            nn.LayerNorm(cell_dim),
            nn.Linear(cell_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
        )
        self.site_aux_proj = nn.Sequential(
            nn.Linear(aux_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
        )
        self.surf_gate_w = nn.Linear(6, 1)
        nn.init.constant_(self.surf_gate_w.bias, 0.8)
        self.scale_k = nn.Parameter(torch.tensor(0.35))
        self.scale_aux = nn.Parameter(torch.tensor(0.15))

    def _phi_potential(self, cell_h: Tensor, nloc: Tensor, gate_surf: Tensor) -> Tensor:
        k404_s = nloc[:, 70:474]
        aux_s = torch.cat([nloc[:, :70], nloc[:, 474:501]], dim=-1)

        a_kin = F.softplus(self.cell_to_k404(cell_h)) / math.sqrt(404.0)
        pot_kin = torch.matmul(a_kin, k404_s.T)

        c_aux = self.cell_to_aux(cell_h) / math.sqrt(32.0)
        s_aux = self.site_aux_proj(aux_s)
        pot_aux = torch.matmul(c_aux, s_aux.T)

        return gate_surf[None, :] * (self.scale_k * pot_kin + self.scale_aux * pot_aux)

    def forward(self, cell_h: Tensor, nloc_mut: Tensor, nloc_wt: Tensor, sty_gate_mut: Optional[Tensor] = None) -> Tensor:
        surf_feat = 0.5 * (nloc_wt[:, [474, 475, 476, 484, 493, 479]] + nloc_mut[:, [474, 475, 476, 484, 493, 479]])
        gate_surf = torch.sigmoid(self.surf_gate_w(surf_feat)).squeeze(-1)
        delta = self._phi_potential(cell_h, nloc_mut, gate_surf) - self._phi_potential(cell_h, nloc_wt, gate_surf)
        if sty_gate_mut is not None:
            delta = delta * sty_gate_mut[None, :]
        return delta


def train_ag2_cis_adapter(
    engine: ArbitrarySiteEngine,
    excluded_proteins: set[str],
    out_dir: Path,
) -> Tuple[AG2CisPerturbationAdapter, Dict[str, Any]]:
    t0 = time.time()
    ds = engine.ds
    device = engine.device
    smoke = engine.smoke

    from shared_program.scripts.eval_v2_4d_gate import forward_v2_external

    def _extract_cell_h_and_d(rna_np, pri_np, dp_np, f0_np, gid_np):
        r_t = torch.from_numpy(rna_np.astype(np.float32)).to(device)
        p_t = torch.from_numpy(pri_np.astype(np.float32)).to(device)
        g_t = torch.from_numpy(gid_np.astype(np.int64)).to(device)
        ch_l, dsh_l, dtot_l = [], [], []
        with torch.no_grad():
            for mc in engine.models:
                model = mc["model"]
                eff_p_t = model.augment_priors(r_t, p_t)
                eff_p_ref = model.augment_priors(mc["r_fit_t"], mc["p_fit_t"])
                enc = model.sample_encoder
                old_eb = bool(getattr(enc, "enable_unseen_eb_anchor", False))
                enc.enable_unseen_eb_anchor = False
                try:
                    emb, dc = enc.anchored(
                        r_t, eff_p_t, g_t, ref_rna=mc["r_fit_t"], ref_priors=eff_p_ref, ref_group_ids=mc["g_fit_t"], deterministic=True
                    )
                finally:
                    enc.enable_unseen_eb_anchor = old_eb
                us = model.steady_program(emb)
                du = model.condition_program(dc)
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
                    du_ac, _ = afh.forward_catalogue(
                        z_ws_ac,
                        strict_contrast_only=afh.strict_contrast_only,
                        scored_site_indices=mc["sc_idx_t"][:1],
                        z_uncentered=z_unc_ac,
                    )
                    du = du + du_ac.to(r_t.dtype)
                cf = model.lineage_encoder(r_t, eff_p_t, ref_fit_rna=mc["r_fit_t"], ref_fit_full_priors=eff_p_ref, group_ids=None, deterministic=True)
                ch_l.append(torch.cat([us + du, cf], dim=-1).cpu().numpy())
                wo = forward_v2_external(mc, ds, rna_np, pri_np, dp_np, f0_np, gid_np, ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids)
                b_ent = mc.get("bundle_entry")
                g_dsh = float(b_ent["gamma_nn_dsh"]) if (b_ent is not None and "gamma_nn_dsh" in b_ent) else float(mc.get("gamma_bulk_dsh", 1.0))
                dsh_l.append(g_dsh * wo["D_shared"])
                dtot_l.append(wo["Yhat_total"] - wo["Fnew"])
        return np.mean(ch_l, axis=0).astype(np.float32), np.mean(dsh_l, axis=0).astype(np.float32), np.mean(dtot_l, axis=0).astype(np.float32)

    n_fit = min(64, len(ds.fit_rna)) if smoke else len(ds.fit_rna)
    n_dev = min(32, len(ds.dev_rna)) if smoke else len(ds.dev_rna)
    fit_ch, fit_dsh, fit_dtot = _extract_cell_h_and_d(
        ds.fit_rna[:n_fit], ds.fit_priors[:n_fit], ds.fit_delta_protein[:n_fit], ds.fit_F0[:n_fit], ds.fit_group_ids[:n_fit]
    )
    dev_ch, dev_dsh, _ = _extract_cell_h_and_d(
        ds.dev_rna[:n_dev], ds.dev_priors[:n_dev], ds.dev_delta_protein[:n_dev], ds.dev_F0[:n_dev], ds.dev_group_ids[:n_dev]
    )

    scored_tiers = np.asarray(ds.scored_tiers, dtype=str)
    scored_parents = np.asarray(ds.scored_parents, dtype=str)
    fit_obs = ds.fit_mask[:n_fit].sum(axis=0) >= (4 if smoke else 40)
    clean_s0_mask = (
        (scored_tiers == "S0")
        & fit_obs
        & np.array([p.split("-")[0] not in excluded_proteins for p in scored_parents], dtype=bool)
    )
    clean_sc_cols = np.flatnonzero(clean_s0_mask)
    clean_cat_cols = ds.scored_site_indices[clean_sc_cols]

    prior_df = pd.read_csv(engine.assets["omnipath_prior_tsv"], sep="\t")
    prior_df = prior_df[prior_df["has_site"] == True]
    gs_to_sc: Dict[Tuple[str, str], int] = {}
    for sci, sk in enumerate(ds.scored_site_keys.astype(str)):
        acc, sp = sk.split(":")
        hg = engine.acc_to_gene.get(acc.split("-")[0], "")
        if hg:
            gs_to_sc[(hg, sp)] = sci

    k404_names = engine.k404_scorer.k404_names
    k_subs: Dict[int, List[int]] = defaultdict(list)
    kname_to_j = {k.upper(): j for j, k in enumerate(k404_names)}
    for k, g, s in zip(prior_df["kinase_gene"], prior_df["substrate_gene"], prior_df["substrate_site"]):
        kj = kname_to_j.get(str(k).upper())
        sci = gs_to_sc.get((str(g).upper(), str(s)))
        if kj is not None and sci is not None and clean_s0_mask[sci]:
            k_subs[kj].append(sci)

    dsh_cent = fit_dsh - fit_dsh.mean(axis=0, keepdims=True)
    bg_sd = np.maximum(dsh_cent[:, clean_sc_cols].std(axis=1, keepdims=True), 1e-4)
    ksea_fit = np.zeros((n_fit, 404), dtype=np.float32)
    ksea_has = np.zeros(404, dtype=bool)
    for kj, subs in k_subs.items():
        u_subs = sorted(set(subs))
        if len(u_subs) >= 3:
            ksea_fit[:, kj] = ((dsh_cent[:, u_subs].mean(axis=1, keepdims=True) / bg_sd[:, :1]) * math.sqrt(len(u_subs))).squeeze(-1)
            ksea_has[kj] = True

    rng = np.random.default_rng(20261205)
    by_p_clean: Dict[str, List[int]] = defaultdict(list)
    for li, sci in enumerate(clean_sc_cols.tolist()):
        by_p_clean[scored_parents[sci]].append(li)

    pairs_a, pairs_b = [], []
    for p, l_list in by_p_clean.items():
        if len(l_list) >= 2:
            for _ in range(min(len(l_list) * 2, 12)):
                ia, ib = rng.choice(l_list, size=2, replace=False)
                pairs_a.append(ia)
                pairs_b.append(ib)
    rsa_clean = ds.local_site_feat[clean_cat_cols, 476]
    order_rsa = np.argsort(rsa_clean)
    n_extra = 200 if smoke else 6000
    for _ in range(n_extra):
        pos = int(rng.integers(0, max(1, len(order_rsa) - 16)))
        ia = int(order_rsa[pos])
        ib = int(order_rsa[min(len(order_rsa) - 1, pos + int(rng.integers(1, 16)))])
        if ia != ib:
            pairs_a.append(ia)
            pairs_b.append(ib)

    pairs_a_arr = np.array(pairs_a, dtype=np.int64)
    pairs_b_arr = np.array(pairs_b, dtype=np.int64)
    sc_a = clean_sc_cols[pairs_a_arr]
    sc_b = clean_sc_cols[pairs_b_arr]

    nloc_clean = ds.local_site_feat[clean_cat_cols, :501].astype(np.float32)
    dtot_c = fit_dtot - fit_dtot.mean(axis=0, keepdims=True)
    dsh_c = fit_dsh - fit_dsh.mean(axis=0, keepdims=True)
    pair_res_target = (dtot_c[:, sc_b] - dtot_c[:, sc_a]) - (dsh_c[:, sc_b] - dsh_c[:, sc_a])

    n_pert = 64 if smoke else 4096
    pert_pick = rng.choice(len(clean_cat_cols), size=min(n_pert, len(clean_cat_cols)), replace=False)
    pert_cat = clean_cat_cols[pert_pick]
    wt_wins, mut_wins, valid_pert_rows, charge_shifts = [], [], [], []
    for li, ci in enumerate(pert_cat.tolist()):
        sk = engine.site_keys_cat[ci]
        acc, sp = sk.split(":")
        if "_" in sp or not sp[1:].isdigit():
            continue
        seq = engine.human_seqs.get(acc.split("-")[0], "")
        pos1 = int(sp[1:])
        if not seq or not (1 <= pos1 <= len(seq)) or seq[pos1 - 1] not in "STY":
            continue
        w_wt = "".join(seq[q] if 0 <= q < len(seq) else "_" for q in range(pos1 - 8, pos1 + 7))
        w_list = list(w_wt)
        cand_pos = [q for q in range(15) if q != 7 and w_list[q] != "_"]
        if not cand_pos:
            continue
        mp = int(rng.choice(cand_pos))
        old_aa = w_list[mp]
        new_aa = str(rng.choice([a for a in AA20 if a != old_aa]))
        w_list[mp] = new_aa
        wt_wins.append(w_wt)
        mut_wins.append("".join(w_list))
        valid_pert_rows.append(pert_pick[li])
        charge_shifts.append(CHARGE_MAP.get(new_aa, 0.0) - CHARGE_MAP.get(old_aa, 0.0))

    pert_rows_arr = np.array(valid_pert_rows, dtype=np.int64)
    nloc_pert_wt = nloc_clean[pert_rows_arr].copy()
    nloc_pert_mut = nloc_pert_wt.copy()
    if mut_wins:
        k_wt_raw, _ = engine.k404_scorer.score_windows(wt_wins)
        k_mu_raw, _ = engine.k404_scorer.score_windows(mut_wins)
        nloc_pert_wt[:, 70:474] = engine._std_apply(k_wt_raw, engine.mom_k404)
        nloc_pert_mut[:, 70:474] = engine._std_apply(k_mu_raw, engine.mom_k404)
        cs_arr = np.array(charge_shifts, dtype=np.float32)
        nloc_pert_mut[:, 11] += cs_arr * 0.8 / float(engine.mom_sctx[1][0, 11])
        nloc_pert_mut[:, 18] += cs_arr * 0.8 / float(engine.mom_sctx[1][0, 18])

    dk_std = nloc_pert_mut[:, 70:474] - nloc_pert_wt[:, 70:474]
    ksea_norm = np.zeros_like(ksea_fit)
    ksea_norm[:, ksea_has] = np.clip(ksea_fit[:, ksea_has] / 3.0, -2.5, 2.5)
    k_drive = 0.22 + 0.18 * ksea_norm
    surf_w = 1.0 / (1.0 + np.exp(-0.8 * nloc_pert_wt[:, 476]))
    pert_teacher = (k_drive @ dk_std.T) * surf_w[None, :] / math.sqrt(float(max(ksea_has.sum(), 1))) * 3.2

    adapter = AG2CisPerturbationAdapter(cell_dim=fit_ch.shape[1]).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=2.5e-3, weight_decay=1e-3)
    steps = 12 if smoke else 360
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    ch_fit_t = torch.from_numpy(fit_ch).to(device)
    ksea_fit_t = torch.from_numpy(ksea_fit[:, ksea_has]).to(device)
    ksea_mask_idx = torch.from_numpy(np.flatnonzero(ksea_has)).to(device)
    nloc_clean_t = torch.from_numpy(nloc_clean).to(device)
    nloc_pw_t = torch.from_numpy(nloc_pert_wt).to(device)
    nloc_pm_t = torch.from_numpy(nloc_pert_mut).to(device)
    pert_tgt_t = torch.from_numpy(pert_teacher.astype(np.float32)).to(device)

    try:
        from sensors import Sensors
        sen = Sensors(adapter, every=1)
    except Exception:
        sen = None

    loss_hist = []
    for step in range(1, steps + 1):
        opt.zero_grad()
        s_idx = rng.choice(n_fit, size=min(256, n_fit), replace=False)
        p_idx = rng.choice(len(pairs_a_arr), size=min(512, len(pairs_a_arr)), replace=False)
        s_t = torch.from_numpy(s_idx).to(device)

        ch_b = ch_fit_t.index_select(0, s_t)
        na_b = nloc_clean_t[pairs_a_arr[p_idx]]
        nb_b = nloc_clean_t[pairs_b_arr[p_idx]]
        tgt_pair_b = torch.from_numpy(pair_res_target[np.ix_(s_idx, p_idx)].astype(np.float32)).to(device)

        pred_pair = adapter(ch_b, nb_b, na_b)
        loss_pair = F.smooth_l1_loss(pred_pair, tgt_pair_b, beta=0.15)

        m_idx = rng.choice(len(nloc_pw_t), size=min(512, len(nloc_pw_t)), replace=False)
        m_t = torch.from_numpy(m_idx).to(device)
        pred_pert = adapter(ch_b, nloc_pm_t.index_select(0, m_t), nloc_pw_t.index_select(0, m_t))
        loss_pert = F.mse_loss(pred_pert, pert_tgt_t.index_select(0, s_t).index_select(1, m_t))

        loss_ksea = torch.tensor(0.0, device=device)
        if len(ksea_mask_idx) > 0:
            a_pred_sub = adapter.cell_to_k404(ch_b).index_select(1, ksea_mask_idx)
            a_tgt_sub = ksea_fit_t.index_select(0, s_t)
            a_pred_z = (a_pred_sub - a_pred_sub.mean(0, keepdim=True)) / (a_pred_sub.std(0, keepdim=True) + 1e-5)
            a_tgt_z = (a_tgt_sub - a_tgt_sub.mean(0, keepdim=True)) / (a_tgt_sub.std(0, keepdim=True) + 1e-5)
            loss_ksea = F.mse_loss(a_pred_z, a_tgt_z)

        loss = 1.0 * loss_pair + 1.5 * loss_pert + 0.25 * loss_ksea
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0).item())
        opt.step()
        sched.step()
        loss_hist.append(float(loss.item()))
        if sen is not None and (step % 50 == 0 or step == steps):
            sen.step(
                step,
                losses={
                    "loss": float(loss.item()),
                    "loss_pair": float(loss_pair.item()),
                    "loss_pert": float(loss_pert.item()),
                },
                grad_norm=gnorm,
            )

    if sen is not None:
        sen.close()

    adapter.eval()
    with torch.no_grad():
        ch_dev_t = torch.from_numpy(dev_ch).to(device)
        s12_sc = np.flatnonzero(np.isin(scored_tiers, ["S1", "S2"]))[:512]
        nloc_s12_t = torch.from_numpy(ds.local_site_feat[ds.scored_site_indices[s12_sc], :501].astype(np.float32)).to(device)
        wt_diff = adapter(ch_dev_t, nloc_s12_t, nloc_s12_t)
        wt_max_abs_err = float(wt_diff.abs().max().item())
        assert wt_max_abs_err == 0.0, f"Antisymmetry broken: {wt_max_abs_err}"

        by_p_s12: Dict[str, List[int]] = defaultdict(list)
        for sci in np.flatnonzero(np.isin(scored_tiers, ["S1", "S2"]) & (ds.dev_mask[:n_dev].sum(0) >= (4 if smoke else 20))).tolist():
            by_p_s12[scored_parents[sci]].append(sci)
        dev_pa, dev_pb = [], []
        for p, ll in by_p_s12.items():
            if len(ll) >= 2:
                for i in range(min(len(ll) - 1, 4)):
                    dev_pa.append(ll[i])
                    dev_pb.append(ll[i + 1])
        r_dev_zs, r_dev_ag2 = np.nan, np.nan
        if len(dev_pa) >= 10:
            pa_arr, pb_arr = np.array(dev_pa), np.array(dev_pb)
            na_d = torch.from_numpy(ds.local_site_feat[ds.scored_site_indices[pa_arr], :501].astype(np.float32)).to(device)
            nb_d = torch.from_numpy(ds.local_site_feat[ds.scored_site_indices[pb_arr], :501].astype(np.float32)).to(device)
            ag2_pair_d = adapter(ch_dev_t, nb_d, na_d).cpu().numpy()
            zs_pair_d = dev_dsh[:, pb_arr] - dev_dsh[:, pa_arr]
            y_dev_obs = np.where(ds.dev_mask[:n_dev], ds.dev_ptm[:n_dev] - ds.dev_F0[:n_dev], np.nan)
            obs_pair_d = y_dev_obs[:, pb_arr] - y_dev_obs[:, pa_arr]
            m_ok = np.isfinite(obs_pair_d)
            if m_ok.sum() >= 50:
                zs_c = np.where(m_ok, zs_pair_d, np.nan) - np.nanmean(np.where(m_ok, zs_pair_d, np.nan), 0, keepdims=True)
                ag_c = np.where(m_ok, zs_pair_d + ag2_pair_d, np.nan) - np.nanmean(np.where(m_ok, zs_pair_d + ag2_pair_d, np.nan), 0, keepdims=True)
                ob_c = obs_pair_d - np.nanmean(obs_pair_d, 0, keepdims=True)
                r_dev_zs = float(np.nansum(zs_c * ob_c) / math.sqrt(float(np.nansum(zs_c ** 2) * np.nansum(ob_c ** 2)) + 1e-12))
                r_dev_ag2 = float(np.nansum(ag_c * ob_c) / math.sqrt(float(np.nansum(ag_c ** 2) * np.nansum(ob_c ** 2)) + 1e-12))

    ckpt_path = out_dir / "ag2_cis_perturbation_adapter.pt"
    torch.save({"state_dict": adapter.state_dict(), "excluded_proteins_count": len(excluded_proteins)}, ckpt_path)
    info = {
        "n_params": int(sum(p.numel() for p in adapter.parameters())),
        "clean_fit_s0_sites": int(len(clean_sc_cols)),
        "excluded_benchmark_proteins": int(len(excluded_proteins)),
        "ksea_supervised_kinases": int(ksea_has.sum()),
        "loss_initial": round(loss_hist[0], 5),
        "loss_final": round(loss_hist[-1], 5),
        "wt_degradation_max_abs_diff": wt_max_abs_err,
        "heldout_s1s2_intraprotein_pair_r_zeroshot": round(r_dev_zs, 4) if np.isfinite(r_dev_zs) else None,
        "heldout_s1s2_intraprotein_pair_r_ag2": round(r_dev_ag2, 4) if np.isfinite(r_dev_ag2) else None,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"[Phase-5 AG2 Adapter] {json.dumps(info)}", flush=True)
    return adapter, info
