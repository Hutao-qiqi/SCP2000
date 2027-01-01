#!/usr/bin/env python3
"""Compute driver copy-number, genomic instability, KRAS co-mutation, four-library KSEA, and tumor-suppressor biallelic tables.

Integrates TCGA GISTIC2, MC3 mutations, CPTAC proteogenomics, and drug-sensitivity records using
frozen-model site predictions decomposed into parent protein and stoichiometry shifts with
Benjamini-Hochberg FDR and matched RNA baselines. Evaluates whether post-translational
amplification, checkpoint activation, and loss-of-function dosage gradients reflect signaling rewiring.
"""
from __future__ import annotations
import sys as _sys_p
from pathlib import Path as _Path_p
_SHARED_P = str(_Path_p(__file__).resolve().parents[3] / '_shared')
if _SHARED_P not in _sys_p.path:
    _sys_p.path.insert(0, _SHARED_P)
from paths import resolve_reference_file, resolve_server_intermediate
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

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "12"

from collections import defaultdict
import gc
import gzip
import json
import math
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
import re
import subprocess
import sys
import time
import warnings
import zipfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import h5py
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
import torch

warnings.filterwarnings("ignore")
torch.set_num_threads(16)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
CODE_ROOT = _scp2000_raw_cohorts_root()
OUT_DIR = Path(os.environ.get("REPRO_OUT_DIR", str(ROOT / "experiments/bulk/fig3_supp_pack_s3gij_s12cf_20261201")))
CACHE_DIR = OUT_DIR / "cache"
TBL_DIR = OUT_DIR / "tables"

for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fig3_pathway_baselines as FPB
from run_atlas_v2_shard import V2AtlasEngine
import step2_eval_fig3d_3h as S2

BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
NONSYN_CLASSES: Set[str] = {
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
    "In_Frame_Del", "In_Frame_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation",
}
TRUNCATING_CLASSES: Set[str] = {
    "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site", "Translation_Start_Site", "Nonstop_Mutation",
}


def norm_cptac_donor(s: str) -> str:
    d = str(s).strip()
    if "::" in d:
        d = d.split("::", 1)[-1]
    elif ":" in d:
        d = d.split(":", 1)[-1]
    if d.startswith("X") and len(d) > 3 and d[1:3].isdigit():
        d = d[1:]
    if d.startswith(("C3L.", "C3N.")):
        d = d[:3] + "-" + d[4:]
    return d


def add_bh_fdr_columns(
    df: pd.DataFrame,
    p_col: str,
    out_col: str,
    group_cols: Optional[Sequence[str]] = None,
    global_col: Optional[str] = None,
) -> None:
    """Compute Benjamini-Hochberg FDR within groups (if specified) and/or globally across tested rows."""
    if len(df) == 0 or p_col not in df.columns:
        df[out_col] = np.nan
        if global_col:
            df[global_col] = np.nan
        return
    if group_cols:
        q_vals = np.full(len(df), np.nan, dtype=np.float64)
        for _, grp in df.groupby(list(group_cols), dropna=False, sort=False):
            idx = grp.index.to_numpy()
            q_vals[idx] = S2.bh_fdr(grp[p_col].to_numpy(dtype=np.float64))
        df[out_col] = q_vals
    else:
        df[out_col] = S2.bh_fdr(df[p_col].to_numpy(dtype=np.float64))
    if global_col:
        df[global_col] = S2.bh_fdr(df[p_col].to_numpy(dtype=np.float64))


def load_cptac_dna_cnv_calls(
    root: Path,
    cp_donors_arr: np.ndarray,
    target_genes: Sequence[str],
    gistic_b12_by_gene: Mapping[str, Mapping[str, int]],
    cp_meta: Optional[pd.DataFrame] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], List[str]]:
    """Load actual CPTAC DNA copy-number calls (gistic_score and/or cnv_log2) for target genes.

    Sources checked in order:
      1. TCGA GISTIC2 thresholded calls mapped to TCGA-overlapped CPTAC donors (12-char barcode).
      2. Explicit gene-level gistic_score / cnv_log2 columns in cp_meta, if present.
      3. External CPTAC DNA CNV table specified via SCP2000_CPTAC_CNV_TABLE or placed under
         01_data/01_raw/cptac_cnv/ or 01_data/01_raw/cptac_somatic_mutations/{,linkedomicskb/}.
    """
    n_samples = len(cp_donors_arr)
    t_genes = sorted({str(g).strip().upper() for g in target_genes})
    t_set = set(t_genes)
    cp_gistic: Dict[str, np.ndarray] = {g: np.full(n_samples, np.nan, dtype=np.float32) for g in t_genes}
    cp_cnvlog2: Dict[str, np.ndarray] = {g: np.full(n_samples, np.nan, dtype=np.float32) for g in t_genes}
    loaded_sources: List[str] = []

    donor_to_rows: Dict[str, List[int]] = defaultdict(list)
    for i, dn in enumerate(cp_donors_arr):
        dn_s = str(dn).strip()
        donor_to_rows[dn_s].append(i)
        if len(dn_s) >= 12 and dn_s.startswith("TCGA-"):
            donor_to_rows[dn_s[:12]].append(i)

    # 1) TCGA GISTIC2 thresholded calls for TCGA-overlapped CPTAC donors
    n_tcga_ov_hits = 0
    for g in t_genes:
        g_b12 = gistic_b12_by_gene.get(g, {})
        if not g_b12:
            continue
        for i, dn in enumerate(cp_donors_arr):
            b12 = str(dn)[:12]
            if b12 in g_b12:
                cp_gistic[g][i] = float(g_b12[b12])
                n_tcga_ov_hits += 1
    if n_tcga_ov_hits > 0:
        loaded_sources.append(f"TCGA_GISTIC2_overlap({n_tcga_ov_hits}_calls)")

    # 2) Optional gene-level CNV columns already attached to cp_meta
    if cp_meta is not None and len(cp_meta) == n_samples:
        for col in cp_meta.columns:
            cl_low = str(col).strip().lower()
            for g in t_genes:
                gl = g.lower()
                if cl_low in (f"{gl}_gistic_score", f"{gl}_gistic", f"gistic_{gl}"):
                    vals = pd.to_numeric(cp_meta[col], errors="coerce").to_numpy(dtype=np.float32)
                    ok = np.isfinite(vals)
                    cp_gistic[g][ok] = vals[ok]
                    if "cp_meta:gistic_score" not in loaded_sources:
                        loaded_sources.append("cp_meta:gistic_score")
                elif cl_low in (f"{gl}_cnv_log2", f"{gl}_log2_cnv", f"cnv_log2_{gl}"):
                    vals = pd.to_numeric(cp_meta[col], errors="coerce").to_numpy(dtype=np.float32)
                    ok = np.isfinite(vals)
                    cp_cnvlog2[g][ok] = vals[ok]
                    if "cp_meta:cnv_log2" not in loaded_sources:
                        loaded_sources.append("cp_meta:cnv_log2")

    # 3) External CPTAC DNA CNV files (env override or standard raw data locations)
    cand_files: List[Path] = []
    env_cnv = os.environ.get("SCP2000_CPTAC_CNV_TABLE", "").strip()
    if env_cnv:
        ep = Path(env_cnv).expanduser()
        if ep.is_file():
            cand_files.append(ep)
    for cdir in (
        root / "01_data/01_raw/cptac_cnv",
        root / "01_data/01_raw/cptac_somatic_mutations",
        root / "01_data/01_raw/cptac_somatic_mutations/linkedomicskb",
    ):
        if not cdir.is_dir():
            continue
        for fp in sorted(cdir.iterdir()):
            if not fp.is_file():
                continue
            fn_l = fp.name.lower()
            if any(tok in fn_l for tok in ("cnv", "cna", "scna", "gistic")) and fn_l.endswith(
                (".tsv", ".tsv.gz", ".csv", ".csv.gz", ".txt", ".txt.gz")
            ):
                if fp not in cand_files:
                    cand_files.append(fp)

    for fp in cand_files:
        try:
            sep = "," if fp.name.lower().endswith((".csv", ".csv.gz")) else "\t"
            df_c = pd.read_csv(fp, sep=sep, comment="#", low_memory=False)
        except Exception:
            continue
        if df_c.empty or df_c.shape[1] < 2:
            continue
        cols_low = {str(c).strip().lower(): c for c in df_c.columns}
        gene_col = next((cols_low[k] for k in ("gene", "hugo_symbol", "gene_symbol", "symbol", "gene symbol") if k in cols_low), None)
        donor_col = next((cols_low[k] for k in ("donor", "donor_id", "sample_id", "tumor_sample_barcode", "case_id", "patient_id") if k in cols_low), None)
        gis_col = next((cols_low[k] for k in ("gistic_score", "gistic", "cna_thresholded", "gistic2_score", "cnv_gistic") if k in cols_low), None)
        l2_col = next((cols_low[k] for k in ("cnv_log2", "log2_cnv", "log2_ratio", "cna_log2", "copy_number_log2", "log2_copy_number", "cnv") if k in cols_low), None)

        file_hits = 0
        if gene_col is not None and donor_col is not None and (gis_col is not None or l2_col is not None):
            sub_c = df_c[df_c[gene_col].astype(str).str.strip().str.upper().isin(t_set)]
            for _, row in sub_c.iterrows():
                g = str(row[gene_col]).strip().upper()
                dn = norm_cptac_donor(row[donor_col])
                rows_idx = donor_to_rows.get(dn) or donor_to_rows.get(dn[:12])
                if not rows_idx:
                    continue
                if gis_col is not None:
                    gv = pd.to_numeric(row[gis_col], errors="coerce")
                    if pd.notna(gv):
                        for ri in rows_idx:
                            cp_gistic[g][ri] = float(gv)
                        file_hits += 1
                if l2_col is not None:
                    lv = pd.to_numeric(row[l2_col], errors="coerce")
                    if pd.notna(lv):
                        for ri in rows_idx:
                            cp_cnvlog2[g][ri] = float(lv)
                        file_hits += 1
        else:
            g_col0 = df_c.columns[0]
            col_hits: List[Tuple[Any, List[int]]] = []
            for c_nm in df_c.columns[1:]:
                dn = norm_cptac_donor(c_nm)
                rows_idx = donor_to_rows.get(dn) or donor_to_rows.get(dn[:12])
                if rows_idx:
                    col_hits.append((c_nm, rows_idx))
            if col_hits:
                sub_w = df_c[df_c[g_col0].astype(str).str.strip().str.upper().isin(t_set)]
                is_gistic_file = any(tok in fp.name.lower() for tok in ("gistic", "thresholded"))
                for _, row in sub_w.iterrows():
                    g = str(row[g_col0]).strip().upper()
                    raw_vals = [pd.to_numeric(row[c_nm], errors="coerce") for c_nm, _ in col_hits]
                    fin_vals = [float(v) for v in raw_vals if pd.notna(v)]
                    if not fin_vals:
                        continue
                    is_int_gistic = is_gistic_file or all((abs(v - round(v)) < 1e-6 and -2.0 <= v <= 2.0) for v in fin_vals)
                    target_dict = cp_gistic if is_int_gistic else cp_cnvlog2
                    for (_, rows_idx), v in zip(col_hits, raw_vals):
                        if pd.notna(v):
                            for ri in rows_idx:
                                target_dict[g][ri] = float(v)
                            file_hits += 1
        if file_hits > 0:
            loaded_sources.append(f"{fp.name}({file_hits}_calls)")

    return cp_gistic, cp_cnvlog2, loaded_sources


def resolve_cptac_amp_groups(
    scope_mask: np.ndarray,
    valid_ms_mask: np.ndarray,
    gistic_vec: np.ndarray,
    cnvlog2_vec: np.ndarray,
    mrna_vec: np.ndarray,
    require_real_cnv: bool = False,
) -> Tuple[np.ndarray, np.ndarray, str, bool]:
    """Resolve CPTAC amplified vs diploid/neutral strata using real DNA copy-number calls first.

    Priority:
      1. Actual DNA GISTIC2 thresholded calls (gistic_score >= 2 vs gistic_score == 0).
      2. Actual DNA copy-number log2 calls (cnv_log2 >= 0.9 vs |cnv_log2| <= 0.2).
      3. Only when no real DNA CNV table covers these CPTAC samples: fall back to RNA expression
         strata (rna_z >= 1.5 vs |rna_z| <= 0.5) honestly labeled as "High_mRNA_Expression_Proxy"
         (never "CNV amplification"), with has_real_dna_cnv=False.
    """
    base = scope_mask & valid_ms_mask
    fin_g = base & np.isfinite(gistic_vec)
    m_amp_g = fin_g & (gistic_vec >= 2.0)
    m_dip_g = fin_g & (gistic_vec == 0.0)
    if (fin_g.sum() >= 20) or (m_amp_g.sum() >= 3 and m_dip_g.sum() >= 3):
        return m_amp_g, m_dip_g, "DNA_GISTIC2_Score_ge2_vs_0", True

    fin_l2 = base & np.isfinite(cnvlog2_vec)
    m_amp_l2 = fin_l2 & (cnvlog2_vec >= 0.9)
    m_dip_l2 = fin_l2 & (np.abs(cnvlog2_vec) <= 0.2)
    if (fin_l2.sum() >= 20) or (m_amp_l2.sum() >= 3 and m_dip_l2.sum() >= 3):
        return m_amp_l2, m_dip_l2, "DNA_CNV_Log2_ge0.9_vs_neutral", True

    if require_real_cnv:
        raise FileNotFoundError(
            "Real CPTAC DNA copy-number table (gistic_score or cnv_log2) is required for CPTAC CNV "
            "amplification claims. Set SCP2000_CPTAC_CNV_TABLE or provide CNV files under "
            "01_data/01_raw/cptac_cnv/; refusing to label rna_z >= 1.5 as CNV amplification."
        )

    fin_r = base & np.isfinite(mrna_vec)
    m_amp_r = fin_r & (mrna_vec >= 1.5)
    m_dip_r = fin_r & (np.abs(mrna_vec) <= 0.5)
    return m_amp_r, m_dip_r, "High_mRNA_Expression_Proxy", False


def ksea_from_edges(
    site_mat: np.ndarray,
    kin_edges: Mapping[str, np.ndarray],
    kin_list: Sequence[str],
    min_edges: int = 5,
    min_obs: int = 3,
) -> np.ndarray:
    """Standard KSEA z-score = (mean_substrates - mean_all) * sqrt(m) / sd_all on uncentered site matrix."""
    out = np.full((len(site_mat), len(kin_list)), np.nan, dtype=np.float32)
    fin = np.isfinite(site_mat)
    cnt = fin.sum(axis=1)
    ok_r = cnt >= 50
    if not ok_r.any():
        return out
    sub = site_mat[ok_r].astype(np.float64, copy=False)
    fin_m = fin[ok_r]
    mu = np.where(fin_m, sub, 0.0).sum(axis=1) / cnt[ok_r]
    var = np.where(fin_m, (sub - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(cnt[ok_r] - 1, 1)
    sd = np.sqrt(np.maximum(var, 1e-12))
    ok_rows = np.flatnonzero(ok_r)
    for j, kn in enumerate(kin_list):
        cols = kin_edges.get(str(kn).upper())
        if cols is None or len(cols) < min_edges:
            continue
        vals = sub[:, cols]
        fv = np.isfinite(vals)
        nv = fv.sum(axis=1)
        gd = (nv >= min_obs) & (sd > 1e-8)
        if gd.any():
            mv = np.where(fv[gd], vals[gd], 0.0).sum(axis=1) / nv[gd]
            out[ok_rows[gd], j] = ((mv - mu[gd]) * np.sqrt(nv[gd].astype(np.float64)) / sd[gd]).astype(np.float32)
    return out


def build_four_substrate_libraries(
    bl_skeys: Sequence[str],
    target_kinases: Sequence[str],
) -> Tuple[Dict[str, Dict[str, np.ndarray]], pd.DataFrame]:
    """Build exact 33,101-site index maps for:
      1. PhosphoSitePlus (curated in-vivo/in-vitro KSR in PhosphoSite)
      2. SIGNOR (curated causal phosphorylation edges in SIGNOR human)
      3. OmniPath (curated academic multi-resource enzyme-substrate network)
      4. Cantley_Motif_Atlas (Johnson et al., Nature 2023 Ser/Thr + Yaron-Barir et al., Nature 2024 Tyr PSSM log2 motif specificity)
    """
    s33_map = {str(k): i for i, k in enumerate(bl_skeys)}
    libs: Dict[str, Dict[str, Set[int]]] = {
        "PhosphoSitePlus": defaultdict(set),
        "SIGNOR": defaultdict(set),
        "OmniPath": defaultdict(set),
        "Cantley_Motif_Atlas": defaultdict(set),
    }

    # 1 & 3: PhosphoSitePlus & OmniPath
    op_comm = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_commercial_20261115.tsv", sep="\t")
    op_comm = op_comm[op_comm["modification"] == "phosphorylation"].copy()
    op_comm["skey"] = op_comm["substrate"].astype(str) + ":" + op_comm["residue_type"].astype(str) + op_comm["residue_offset"].astype(str)
    op_comm = op_comm[op_comm["skey"].isin(s33_map)]
    for _, r in op_comm.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        si = s33_map[str(r["skey"])]
        srcs = str(r["sources"])
        if "PhosphoSite" in srcs:
            libs["PhosphoSitePlus"][kg].add(si)

    op_acad = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv", sep="\t")
    op_acad = op_acad[op_acad["modification"] == "phosphorylation"].copy()
    op_acad["skey"] = op_acad["substrate"].astype(str) + ":" + op_acad["residue_type"].astype(str) + op_acad["residue_offset"].astype(str)
    op_acad = op_acad[op_acad["skey"].isin(s33_map)]
    for _, r in op_acad.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        libs["OmniPath"][kg].add(s33_map[str(r["skey"])])

    # 2: SIGNOR
    sig = pd.read_csv(ROOT / "01_data/01_raw/site_evidence_sources_20261115/signor/signor_human_all_20261115.tsv", sep="\t", low_memory=False)
    sig = sig[(sig["MECHANISM"].astype(str).str.lower() == "phosphorylation") & (sig["DATABASEB"].astype(str).str.upper() == "UNIPROT")].dropna(subset=["RESIDUE", "ENTITYA", "IDB"])
    aa3_map = {"SER": "S", "THR": "T", "TYR": "Y"}
    for _, r in sig.iterrows():
        kg = str(r["ENTITYA"]).strip().upper()
        acc = str(r["IDB"]).strip().split("-")[0]
        res_s = str(r["RESIDUE"]).strip()
        m = re.match(r"^(Ser|Thr|Tyr)(\d+)$", res_s, flags=re.I)
        if m:
            sk = f"{acc}:{aa3_map[m.group(1).upper()]}{m.group(2)}"
            if sk in s33_map:
                libs["SIGNOR"][kg].add(s33_map[sk])

    # 4: Cantley Synthetic Peptide Motif Library (kinase_library-1.8.0 PSSM log2 matrices on exact +-5 aa UniProt sequences)
    up_seq_df = pd.read_csv(
        resolve_reference_file("uniprot_reviewed_human.tsv", ROOT),
        sep="\t", usecols=["Entry", "Sequence"],
    ).dropna()
    acc2seq = {str(r["Entry"]).strip(): str(r["Sequence"]).strip() for _, r in up_seq_df.iterrows()}

    # Pre-encode flanking positions (-5..+5 excluding 0) across all 33,101 sites
    std_aas = "PGACSTVILMFYWHKRQNDE"
    aa2idx = {a: i for i, a in enumerate(std_aas)}
    st_mask = np.zeros(len(bl_skeys), dtype=bool)
    ty_mask = np.zeros(len(bl_skeys), dtype=bool)
    pos_offsets_st = [-5, -4, -3, -2, -1, 1, 2, 3, 4]
    pos_offsets_ty = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]
    flank_idx_ty = np.full((len(bl_skeys), len(pos_offsets_ty)), -1, dtype=np.int16)

    for i, sk in enumerate(bl_skeys):
        acc, rpart = sk.split(":", 1)
        aa0 = rpart[0].upper()
        try:
            pos1 = int(re.match(r"^[STY](\d+)", rpart, flags=re.I).group(1))
        except Exception:
            continue
        seq = acc2seq.get(acc)
        if not seq or pos1 < 1 or pos1 > len(seq):
            continue
        p0 = pos1 - 1
        if aa0 in ("S", "T"):
            st_mask[i] = True
        elif aa0 == "Y":
            ty_mask[i] = True
        else:
            continue
        for k_p, off in enumerate(pos_offsets_ty):
            q = p0 + off
            if 0 <= q < len(seq):
                flank_idx_ty[i, k_p] = aa2idx.get(seq[q], -1)

    flank_idx_st = flank_idx_ty[:, :len(pos_offsets_st)]

    whl_p = ROOT / "01_data/01_raw/structure_kinase_priors_20261112/kinase_library_1.8.0/kinase_library-1.8.0-py3-none-any.whl"
    with zipfile.ZipFile(whl_p, "r") as zf:
        ki_df = pd.read_csv(zf.open("kinase_library/databases/kinase_data/kinome_information.tsv"), sep="\t")
        mat_to_hgnc = {str(r["MATRIX_NAME"]).strip(): str(r["GENE_NAME"]).strip().upper() for _, r in ki_df.dropna(subset=["MATRIX_NAME", "GENE_NAME"]).iterrows()}
        st_pssm = pd.read_csv(zf.open("kinase_library/databases/matrices/ser_thr/ser_thr_all_log2_matrices.tsv"), sep="\t", index_col=0)
        ty_pssm = pd.read_csv(zf.open("kinase_library/databases/matrices/tyrosine/tyrosine_all_log2_matrices.tsv"), sep="\t", index_col=0)

    def score_pssm_table(pssm_df: pd.DataFrame, site_mask: np.ndarray, flank_mat: np.ndarray, offsets: Sequence[int]) -> None:
        s_idx = np.flatnonzero(site_mask)
        fm = flank_mat[s_idx]  # [M, P]
        # Build [K, P, 20] tensor
        K = len(pssm_df)
        P = len(offsets)
        W = np.zeros((K, P, len(std_aas)), dtype=np.float32)
        for p_i, off in enumerate(offsets):
            for a_i, aa in enumerate(std_aas):
                cname = f"{off}{aa}"
                if cname in pssm_df.columns:
                    W[:, p_i, a_i] = pssm_df[cname].to_numpy(dtype=np.float32)
        # Sum log2 enrichment across valid flanking positions -> [K, M]
        scores = np.zeros((K, len(s_idx)), dtype=np.float32)
        for p_i in range(P):
            col_aa = fm[:, p_i]
            ok_a = col_aa >= 0
            if ok_a.any():
                scores[:, ok_a] += W[:, p_i, col_aa[ok_a]]
        # Top 2% highest-specificity motif sites per kinase (with log2 enrichment >= 1.5, capped at top 150 sites)
        for k_i, mname in enumerate(pssm_df.index.astype(str)):
            hg = mat_to_hgnc.get(mname.strip(), mname.strip().upper())
            sc_k = scores[k_i]
            thr = max(float(np.quantile(sc_k, 0.98)), 1.5)
            top_local = np.flatnonzero(sc_k >= thr)
            if len(top_local) > 150:
                top_local = top_local[np.argsort(-sc_k[top_local])[:150]]
            for li in top_local:
                libs["Cantley_Motif_Atlas"][hg].add(int(s_idx[li]))

    score_pssm_table(st_pssm, st_mask, flank_idx_st, pos_offsets_st)
    score_pssm_table(ty_pssm, ty_mask, flank_idx_ty, pos_offsets_ty)

    out_libs: Dict[str, Dict[str, np.ndarray]] = {}
    stat_rows = []
    t_set = {str(k).upper() for k in target_kinases}
    for lname, d_sets in libs.items():
        clean_d: Dict[str, np.ndarray] = {}
        tot_edges = 0
        cov_422 = 0
        for kg, sset in d_sets.items():
            if len(sset) >= 5:
                arr = np.asarray(sorted(sset), dtype=np.int64)
                clean_d[kg] = arr
                if kg in t_set:
                    cov_422 += 1
                    tot_edges += len(arr)
        out_libs[lname] = clean_d
        stat_rows.append({
            "library": lname,
            "n_kinases_ge5_edges_in_422": cov_422,
            "total_edges_on_33101_sites": tot_edges,
            "median_edges_per_covered_kinase": float(np.median([len(clean_d[k]) for k in t_set if k in clean_d])) if cov_422 else 0.0,
        })
    return out_libs, pd.DataFrame(stat_rows)


@torch.no_grad()
def load_or_decode_cptac_full() -> Dict[str, Any]:
    """Decode or load cached CPTAC 3,951 tumors with 33k & 133k Y_total and F0 (uncentered float32, bundle 091c6ea2)."""
    cp_cache = CACHE_DIR / "cptac_3951_full33k_and_key133k_v2.npz"
    s3g_genes = ["ERBB2", "EGFR", "MET", "FGFR2", "CCNE1", "CDK4", "AKT1", "RB1", "RPS6", "MAPK1"]
    if cp_cache.is_file():
        return dict(np.load(cp_cache, allow_pickle=True))

    t0 = time.time()
    bl_root = ROOT / "experiments/paper_materials_20261116/baselines_v4split"
    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y_meas = np.where(np.isfinite(val_y_raw), val_y_raw, np.nan).astype(np.float32)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=True) as zm:
        val_st = zm["val_study"].astype(str)
        val_ids = zm["val_ids"].astype(str)

    dev_in = dict(np.load(resolve_server_intermediate(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/dev_inputs.npz"), allow_pickle=True))
    fit_in = dict(np.load(resolve_server_intermediate(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev/fit_inputs.npz"), allow_pickle=True))
    dev_ptm = np.where(dev_in["ptm_mask"].astype(bool), dev_in["ptm"].astype(np.float32), np.nan)
    fit_ptm = np.where(fit_in["ptm_mask"].astype(bool), fit_in["ptm"].astype(np.float32), np.nan)

    all_rna = np.vstack([val_rna, dev_in["rna"].astype(np.float32), fit_in["rna"].astype(np.float32)])
    all_ids = np.concatenate([val_ids, dev_in["sample_id"].astype(str), fit_in["sample_id"].astype(str)])
    all_st = np.concatenate([val_st, dev_in["study"].astype(str), fit_in["study"].astype(str)])
    all_split = np.array(["VAL_793"] * len(val_ids) + ["DEV_475"] * len(dev_in["sample_id"]) + ["FIT_Train"] * len(fit_in["sample_id"]), dtype=str)
    all_y_meas33 = np.vstack([val_y_meas, dev_ptm, fit_ptm]).astype(np.float32)

    st_u = sorted(np.unique(all_st))
    st_to_gid = {s: 6000 + i for i, s in enumerate(st_u)}
    all_gids = np.asarray([st_to_gid[s] for s in all_st], dtype=np.int64)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[CPTAC Decode] Running V2AtlasEngine on {len(all_ids)} CPTAC samples (device={dev})...", flush=True)
    engine = V2AtlasEngine(ROOT, CODE_ROOT, BUNDLE_PATH, device_str=dev)
    out = engine.decode_cohort(all_rna, all_gids, is_direct_z=True, batch_size=128)
    raw_dp = engine._predict_raw_dp_cached(all_rna)
    cat_pids = engine.pack.parent_ids.cpu().numpy()
    f0_133_all = raw_dp[:, cat_pids].astype(np.float32)
    f0_133_all[:, engine.sc_idx_np] = out["F0"]

    cat_gs = np.asarray(engine.cat_gene_symbols, dtype=str)
    cat_sk = np.asarray(engine.cat_site_keys, dtype=str)
    sc_sk = np.asarray(engine.scored_site_keys, dtype=str)
    sc_gs = np.asarray(engine.scored_gene_symbols, dtype=str)

    keep_133 = np.flatnonzero(np.isin(cat_gs, s3g_genes))
    y133_s3g = out["Y_total_133113"][:, keep_133].copy()
    f0133_s3g = f0_133_all[:, keep_133].copy()

    del engine, f0_133_all
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    np.savez_compressed(
        cp_cache,
        sample_ids=all_ids,
        studies=all_st,
        split=all_split,
        rna_z=all_rna,
        sc_site_keys=sc_sk,
        sc_gene_symbols=sc_gs,
        Y_total=out["Y_total"],
        F0=out["F0"],
        D_shared=out["D_shared"],
        Y_meas=all_y_meas33,
        s3g_cat_idx=keep_133,
        s3g_cat_skeys=cat_sk[keep_133],
        s3g_cat_genes=cat_gs[keep_133],
        Y133_s3g=y133_s3g,
        F0133_s3g=f0133_s3g,
    )
    print(f"[CPTAC Decode] Saved {cp_cache} in {time.time()-t0:.1f}s", flush=True)
    return dict(np.load(cp_cache, allow_pickle=True))


def main() -> int:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)

    # Common reference vocab, enzyme map, and pathway sets
    emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    uniq_kin_hgnc = sorted(set(hgnc_422))

    c_obj = json.loads(resolve_reference_file("frozen_preprocessing_cache.json", ROOT).read_text())
    vocab = np.asarray(c_obj["vocab"], dtype=str)
    v_lookup = {g: i for i, g in enumerate(vocab)}
    aliases = c_obj["aliases"]
    coord = dict(np.load(_scp2000_interm_path(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/RNA_COORDINATES.npz"), allow_pickle=False))
    c_mean, c_scale = coord["mean"].astype(np.float32), np.maximum(coord["scale"].astype(np.float32), 1e-5)

    ref_pw_dir = ROOT / "01_data/02_processed/pathway_references_20261129"
    hm_json = json.loads((ref_pw_dir / "MSigDB_Hallmark_2020.json").read_text())
    kg_json = json.loads((ref_pw_dir / "KEGG_2021_Human.json").read_text())
    rc_json = json.loads((ref_pw_dir / "Reactome_2022.json").read_text())

    # Decode/load CPTAC 3,951 tumors & align arrays.joblib (measured 14,277 proteins + 55,049 catalogue phosphosites)
    cp_d = load_or_decode_cptac_full()
    bl_skeys = cp_d["sc_site_keys"].astype(str)
    bl_psym = cp_d["sc_gene_symbols"].astype(str)
    site_to_vcol = np.asarray([v_lookup.get(aliases.get(g, g), v_lookup.get(g, -1)) for g in bl_psym], dtype=np.int64)

    prot_s3g_cache = CACHE_DIR / "cptac_3158_prot_and_s3g55.npz"
    s3g_cat_skeys_init = cp_d["s3g_cat_skeys"].astype(str)
    if prot_s3g_cache.is_file():
        z_ps = dict(np.load(prot_s3g_cache, allow_pickle=True))
        prot_names = [str(g) for g in z_ps["prot_names"]]
        cp_prot_vals = z_ps["cp_prot_vals"]
        cp_s3g55_vals = z_ps["cp_s3g55_vals"]
        s3g_has_55k = z_ps["s3g_has_55k"].astype(bool)
    else:
        ra = joblib.load(ROOT / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib", mmap_mode="r")["arrays"]
        ra_id_map = {str(x): i for i, x in enumerate(ra["ids"])}
        cp_ra_idx = np.asarray([ra_id_map[str(x)] for x in cp_d["sample_ids"]], dtype=np.int64)
        n_mp = int(ra["measured_protein_count"])
        prot_names = [str(g).upper() for g in ra["protein_names"][:n_mp]]
        pv_seq = np.array(ra["protein_values"][:, :n_mp], dtype=np.float32, copy=True)
        pm_seq = np.array(ra["protein_mask"][:, :n_mp], dtype=bool, copy=True)
        cp_prot_vals = np.where(pm_seq[cp_ra_idx], pv_seq[cp_ra_idx], np.nan).astype(np.float32)
        del pv_seq, pm_seq

        n_meas_55k = int(ra["measured_site_count"])
        cp_55k_map = {str(k): i for i, k in enumerate(ra["site_keys"][:n_meas_55k])}
        s3g_55_raw = np.array([cp_55k_map.get(k, -1) for k in s3g_cat_skeys_init], dtype=np.int64)
        s3g_has_55k = s3g_55_raw >= 0
        uniq_55 = np.unique(s3g_55_raw[s3g_has_55k])
        u55_pos = {int(c): j for j, c in enumerate(uniq_55)}
        ptm_sub_seq = np.empty((ra["phosphosite_values"].shape[0], len(uniq_55)), dtype=np.float32)
        msk_sub_seq = np.empty((ra["phosphosite_mask"].shape[0], len(uniq_55)), dtype=bool)
        for r_i in range(ra["phosphosite_values"].shape[0]):
            ptm_sub_seq[r_i] = ra["phosphosite_values"][r_i, uniq_55]
            msk_sub_seq[r_i] = ra["phosphosite_mask"][r_i, uniq_55]
        sub_aligned = np.where(msk_sub_seq[cp_ra_idx], ptm_sub_seq[cp_ra_idx], np.nan).astype(np.float32)
        cp_s3g55_vals = np.full((len(cp_ra_idx), len(s3g_cat_skeys_init)), np.nan, dtype=np.float32)
        for j_cat, c55 in enumerate(s3g_55_raw):
            if c55 >= 0:
                cp_s3g55_vals[:, j_cat] = sub_aligned[:, u55_pos[int(c55)]]
        np.savez_compressed(prot_s3g_cache, prot_names=np.asarray(prot_names, dtype=str), cp_prot_vals=cp_prot_vals, cp_s3g55_vals=cp_s3g55_vals, s3g_has_55k=s3g_has_55k)
    prot_g2col = {g: i for i, g in enumerate(prot_names)}
    print(f"[{time.time()-t0:.1f}s] Ready CPTAC measured protein {cp_prot_vals.shape} & S3g 55k MS {cp_s3g55_vals.shape}", flush=True)

    # Build the 4 kinase-substrate libraries on 33,101 sites
    four_libs, df_lib_cov = build_four_substrate_libraries(bl_skeys, uniq_kin_hgnc)
    df_lib_cov.to_csv(TBL_DIR / "TABLE_S12C_LIBRARY_COVERAGE_SUMMARY.tsv", sep="\t", index=False)
    print(f"[{time.time()-t0:.1f}s] Built 4 KSEA libraries:\n{df_lib_cov.to_string(index=False)}", flush=True)

    # Load TCGA metadata & parse MC3 MAF + GISTIC2 CNV across all target drivers & TSGs
    df_tcga = pd.read_csv(ROOT / "experiments/bulk/task_block3_intra_genotype_rct_20261130/cache/tcga_9212_hotspots_hrd_clinical.tsv", sep="\t")
    tcga_b15_set = set(df_tcga["sample_id"].astype(str))

    s3_s12_genes = {
        "ERBB2", "EGFR", "MET", "FGFR2", "CCNE1", "CDK4",
        "KRAS", "STK11", "KEAP1", "TP53", "BRAF", "PIK3CA",
        "PTEN", "RB1", "NF1", "TSC1", "TSC2", "APC",
    }
    tcga_mut_cnt: Dict[Tuple[str, str], int] = defaultdict(int)
    tcga_trunc_cnt: Dict[Tuple[str, str], int] = defaultdict(int)
    tcga_tmb_nonsyn: Dict[str, int] = defaultdict(int)
    tcga_seq_b15: Set[str] = set()

    maf_p = ROOT / "01_data/01_raw/tcga_pancan_mutation_clinical/mc3.v0.2.8.PUBLIC.maf.gz"
    proc = subprocess.Popen(["gzip", "-dc", str(maf_p)], stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1 << 20)
    assert proc.stdout is not None
    try:
        hdr = None
        for line in proc.stdout:
            if line.startswith("#"):
                continue
            if hdr is None:
                hdr = line.rstrip("\n").split("\t")
                ih, iv, ib, ifl = hdr.index("Hugo_Symbol"), hdr.index("Variant_Classification"), hdr.index("Tumor_Sample_Barcode"), hdr.index("FILTER")
                mx = max(ih, iv, ib, ifl) + 1
                continue
            pts = line.split("\t", mx)
            b15 = pts[ib][:15]
            if b15 not in tcga_b15_set or pts[ifl] not in ("PASS", "wga", "native_wga_mix"):
                continue
            tcga_seq_b15.add(b15)
            vc = pts[iv]
            if vc in NONSYN_CLASSES:
                tcga_tmb_nonsyn[b15] += 1
                gs = pts[ih].upper()
                if gs in s3_s12_genes:
                    tcga_mut_cnt[(b15, gs)] += 1
                    if vc in TRUNCATING_CLASSES:
                        tcga_trunc_cnt[(b15, gs)] += 1
    finally:
        proc.stdout.close(); proc.terminate(); proc.wait()

    # Load GISTIC2 thresholded copy number (-2, -1, 0, +1, +2) for BOTH TCGA and TCGA-overlapped CPTAC donors!
    cp_meta = pd.read_csv(ROOT / "experiments/bulk/task_block3_intra_genotype_rct_20261130/cache/cptac_all_meta_hotspots.tsv", sep="\t")
    cp_tcga_b12 = {str(d)[:12]: idx_r for idx_r, d in enumerate(cp_meta["donor_id"].astype(str)) if str(d).startswith("TCGA-") or re.match(r"^\d{2}[A-Z]{2}\d+", str(d))}
    gistic_p = ROOT / "01_data/01_raw/tcga_pancan_mutation_clinical/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz"
    gistic_by_gene: Dict[str, Dict[str, int]] = {}
    gistic_b12_by_gene: Dict[str, Dict[str, int]] = defaultdict(dict)
    gistic_b15_set: Set[str] = set()
    with gzip.open(gistic_p, "rt", encoding="utf-8", errors="replace") as fh:
        cols_g = fh.readline().rstrip("\n").split("\t")
        b15_cols = [(i, c[:15], c[:12]) for i, c in enumerate(cols_g) if i > 0 and c.startswith("TCGA-") and c[13:15] in ("01", "03", "06")]
        for _, b15, _ in b15_cols:
            if b15 in tcga_b15_set:
                gistic_b15_set.add(b15)
        for line in fh:
            ft = line.find("\t")
            if ft < 0:
                continue
            gs = line[:ft].strip().upper()
            if gs not in s3_s12_genes:
                continue
            vals = line.rstrip("\n").split("\t")
            d15: Dict[str, int] = {}
            d12: Dict[str, int] = {}
            for col_i, b15, b12 in b15_cols:
                v_s = vals[col_i]
                if v_s not in ("", "NA", "nan"):
                    iv_g = int(float(v_s))
                    if b15 in tcga_b15_set:
                        d15[b15] = iv_g
                    d12[b12] = iv_g
            gistic_by_gene[gs] = d15
            gistic_b12_by_gene[gs] = d12
    print(f"[{time.time()-t0:.1f}s] Parsed MC3 ({len(tcga_seq_b15)} TCGA) & GISTIC2 ({len(gistic_b15_set)} TCGA).", flush=True)

    # Also parse CPTAC LinkedOmicsKB MAFs for TMB, co-mutations (STK11, KEAP1, TP53, KRAS), and TSG TumorVAF!
    cp_donors_set = {norm_cptac_donor(s) for s in cp_d["sample_ids"]}
    cp_mut_cnt: Dict[Tuple[str, str], int] = defaultdict(int)
    cp_max_vaf: Dict[Tuple[str, str], float] = defaultdict(float)
    cp_trunc: Dict[Tuple[str, str], int] = defaultdict(int)
    cp_tmb: Dict[str, int] = defaultdict(int)
    cp_seq_donors: Set[str] = set()

    for mf in sorted((ROOT / "01_data/01_raw/cptac_somatic_mutations/linkedomicskb").glob("*_somatic_mutation.maf")):
        df_m = pd.read_csv(mf, sep="\t", comment="#", usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode", "TumorVAF"], low_memory=False)
        for d in df_m["Tumor_Sample_Barcode"].astype(str).unique():
            dn = norm_cptac_donor(d)
            if dn in cp_donors_set:
                cp_seq_donors.add(dn)
        sub_m = df_m[df_m["Variant_Classification"].isin(NONSYN_CLASSES)]
        for _, r in sub_m.iterrows():
            dn = norm_cptac_donor(r["Tumor_Sample_Barcode"])
            if dn not in cp_donors_set:
                continue
            cp_tmb[dn] += 1
            gs = str(r["Hugo_Symbol"]).upper()
            if gs in s3_s12_genes:
                cp_mut_cnt[(dn, gs)] += 1
                vaf_v = pd.to_numeric(r["TumorVAF"], errors="coerce")
                if pd.notna(vaf_v):
                    cp_max_vaf[(dn, gs)] = max(cp_max_vaf[(dn, gs)], float(vaf_v))
                if str(r["Variant_Classification"]) in TRUNCATING_CLASSES:
                    cp_trunc[(dn, gs)] += 1

    # Also supplement from driver_status_all.tsv for studies outside LinkedOmicsKB
    drv_all = pd.read_csv(ROOT / "01_data/01_raw/cptac_somatic_mutations/driver_status_all.tsv", sep="\t")
    for _, r in drv_all.iterrows():
        dn = norm_cptac_donor(r["donor"])
        sid = str(r["sample_id"])
        for key_d in (dn, norm_cptac_donor(sid)):
            if key_d in cp_donors_set:
                cp_seq_donors.add(key_d)
                if str(r["status"]) == "mut":
                    gs = str(r["gene"]).upper()
                    if cp_mut_cnt[(key_d, gs)] == 0:
                        cp_mut_cnt[(key_d, gs)] = 1
                        cp_max_vaf[(key_d, gs)] = max(cp_max_vaf[(key_d, gs)], 0.35)

    # =========================================================================
    # PANEL 1: FIG. S3g — CNV-AMPLIFIED GENES (ERBB2, EGFR, MET, FGFR2, CCNE1, CDK4):
    #          PARENT PROTEIN (F0) VS HYPER-STOICHIOMETRIC PHOSPHORYLATION (Y_total - F0)
    # =========================================================================
    print(f"[{time.time()-t0:.1f}s] === Computing Panel 1: Fig. S3g CNV Amplification Decomposition ===", flush=True)
    s3g_targets = ["ERBB2", "EGFR", "MET", "FGFR2", "CCNE1", "CDK4"]

    # Load TCGA 133k Y_total_133113 & compute exact 133k F0_133113 for all amplified genes across solid TCGA cohorts!
    # Load precomputed Toil.TCGA.<CA>.tumor/ matrices (Y_total.h5, F0.h5, D_shared.h5, and Y_total_133113[:, s3g_cat_idx])
    # together with 33k F0 and PROTEIN_TEACHER F0_133113 across all amplified genes.
    s3g_cat_idx = cp_d["s3g_cat_idx"].astype(np.int64)
    s3g_cat_genes = cp_d["s3g_cat_genes"].astype(str)
    s3g_cat_skeys = cp_d["s3g_cat_skeys"].astype(str)

    # Load full TCGA 9,212 rna_z once (sequential chunk read from rna_reference_quantile.h5 takes ~4s!) -> gives exact PROTEIN_TEACHER F0_133113 AND pathway baselines for S3i/S3j/S12f!
    tcga_rz_cache = CACHE_DIR / "tcga_9212_rz.npy"
    if tcga_rz_cache.is_file():
        tcga_rz_all = np.load(tcga_rz_cache)
    else:
        with h5py.File(ROOT / "01_data/03_results/atlas/bulk/toil_tcga_target_gtex_hgncfix_v1_21c8914/rna_reference_quantile.h5", "r") as fq:
            q_ids = [s[:15] for s in fq["sample_id"][:].astype(str)]
            q_map = {s: i for i, s in enumerate(q_ids)}
            q_rows = np.array([q_map[s] for s in df_tcga["sample_id"]], dtype=np.int64)
            raw_q = np.empty((len(q_rows), len(vocab)), dtype=np.float32)
            row_to_pos: Dict[int, List[int]] = defaultdict(list)
            for pos, qr in enumerate(q_rows):
                row_to_pos[int(qr)].append(pos)
            n_tot_h5 = fq["rna_reference_quantile"].shape[0]
            for c0 in range(0, n_tot_h5, 2048):
                c1 = min(c0 + 2048, n_tot_h5)
                hits = [r for r in range(c0, c1) if r in row_to_pos]
                if not hits:
                    continue
                blk = fq["rna_reference_quantile"][c0:c1]
                for r in hits:
                    for pos in row_to_pos[r]:
                        raw_q[pos] = blk[r - c0]
            tcga_rz_all = np.nan_to_num(np.clip((raw_q - c_mean[None, :]) / c_scale[None, :], -5.0, 5.0), nan=0.0).astype(np.float32)
        np.save(tcga_rz_cache, tcga_rz_all)
    print(f"[{time.time()-t0:.1f}s] Ready TCGA 9,212 rna_z {tcga_rz_all.shape}", flush=True)

    # Predict exact F0_133113 on TCGA 9,212 via PROTEIN_TEACHER (takes ~2s on CPU!)
    import ast
    vb = _scp2000_interm_path(ROOT, "experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter")
    fref = dict(np.load(vb / "F_REFERENCE.npz", allow_pickle=False))
    pt_teach = dict(np.load(vb / "PROTEIN_TEACHER.npz", allow_pickle=False))
    _pt_src = (vb / "source/run_release.py").read_text(encoding="utf-8")
    _pt_ns: Dict[str, Any] = {"np": np}
    exec(compile(ast.Module(body=[n for n in ast.parse(_pt_src).body if isinstance(n, ast.FunctionDef) and n.name in {"_study_index", "_local_branch", "predict_array"}], type_ignores=[]), "<pt>", "exec"), _pt_ns)
    pt_predict = _pt_ns["predict_array"]
    cgene_fn = lambda gs: re.sub(r"^(ENSG\d+)\.\d+$", r"\1", str(gs).strip().upper())
    coord_map = {cgene_fn(g): i for i, g in enumerate(coord["genes"])}
    pt_t_axis = np.array([coord_map.get(cgene_fn(g), -1) for g in pt_teach["rna_vocabulary"]], dtype=np.int64)
    pt_gm = pt_t_axis >= 0
    v_map_u = {str(g).strip().upper(): i for i, g in enumerate(vocab)}
    pt_idx_c = np.array([v_map_u.get(str(g).strip().upper(), -1) for g in coord["genes"]], dtype=np.int64)
    pt_act = pt_idx_c >= 0
    stat_npz = np.load(resolve_server_intermediate(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-static/static_inputs.npz"), allow_pickle=False)
    # Map s3g_cat_idx to parent index in fref["parent_names"]
    p_name_map = {str(x): i for i, x in enumerate(fref["parent_names"].astype(str))}
    s3g_pidx = np.array([p_name_map.get(sk.split(":", 1)[0], -1) for sk in s3g_cat_skeys], dtype=np.int64)

    def predict_f0_s3g(rz_mat: np.ndarray) -> np.ndarray:
        n_r = len(rz_mat)
        dec = np.full((n_r, len(pt_idx_c)), np.nan, dtype=np.float32)
        dec[:, pt_act] = rz_mat[:, pt_idx_c[pt_act]] * coord["scale"][pt_act] + coord["mean"][pt_act]
        al = np.full((n_r, len(pt_t_axis)), np.nan, dtype=np.float32)
        al[:, pt_gm] = dec[:, pt_t_axis[pt_gm]]
        obs = np.isfinite(al)
        pred_p = np.zeros((n_r, len(fref["parent_names"])), dtype=np.float32)
        tcols = fref["teacher_columns"].astype(np.int64)
        av = tcols >= 0
        for s0 in range(0, n_r, 512):
            s1 = min(s0 + 512, n_r)
            rp = np.asarray(pt_predict(pt_teach, al[s0:s1], obs[s0:s1], np.repeat("<unknown>", s1 - s0)), dtype=np.float32)
            pred_p[s0:s1, av] = rp[:, tcols[av]] - fref["parent_mean"][av].astype(np.float32)
        out_f0 = pred_p[:, np.maximum(s3g_pidx, 0)].copy()
        out_f0[:, s3g_pidx < 0] = np.nan
        return out_f0

    f0_cache_p = CACHE_DIR / "tcga_9185_f0133_s3g.npy"
    if f0_cache_p.is_file():
        tcga_f0133_s3g = np.load(f0_cache_p)
    else:
        tcga_f0133_s3g = predict_f0_s3g(tcga_rz_all)
        np.save(f0_cache_p, tcga_f0133_s3g)
    tcga_y133_s3g = np.full((len(df_tcga), len(s3g_cat_idx)), np.nan, dtype=np.float32)

    # Also load 33k KSEA(Y_total) across all 32 solid TCGA cancers for S3i, S3j, S12f!
    # Refresh directly from the current atlas. The legacy NPZ lacks input provenance.
    tsg_target_genes = {
        "PTEN_targets": ["AKT1", "AKT2", "RPS6KB1", "RPS6", "EIF4EBP1", "GSK3B", "FOXO1", "FOXO3"],
        "RB1_targets": ["MCM2", "LMNA", "STMN1", "TOP2A", "LIG1", "BRCA1"],
        "STK11_targets": ["PRKAA1", "PRKAA2", "ACACA", "ULK1", "RPTOR", "TSC2"],
        "NF1_targets": ["RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1"],
        "TSC12_targets": ["MTOR", "RPS6KB1", "RPS6", "EIF4EBP1", "AKT1S1"],
        "IMMUNE_targets": ["LCK", "STAT1", "ZAP70"],
        "WEE1_sites": ["WEE1", "CDK1", "CDK2"],
    }
    tcga_ksea_yt = np.full((len(df_tcga), len(uniq_kin_hgnc)), np.nan, dtype=np.float32)
    tcga_tsg_yt = {k: np.full(len(df_tcga), np.nan, dtype=np.float32) for k in tsg_target_genes}
    # Map which s3g_cat_skeys are in 33k so we replace F0_133 with exact F0.h5 on 33k positions!
    s33_lookup = {k: i for i, k in enumerate(bl_skeys)}
    s3g_in_33 = np.array([s33_lookup.get(k, -1) for k in s3g_cat_skeys], dtype=np.int64)
    tcga_f033_s3g_ov = tcga_f0133_s3g.copy()

    for ca in sorted(df_tcga["cancer_type"].unique()):
        c_dir = ROOT / f"01_data/03_results/atlas_v2/bulk/Toil.TCGA.{ca}.tumor"
        if not (c_dir / "Y_total.h5").is_file():
            continue
        with h5py.File(c_dir / "Y_total.h5", "r") as hf:
            sids_c = [x.decode()[:15] for x in hf["sample_ids"][:]]
            yt_c = hf["Y_total"][:].astype(np.float32)
        with h5py.File(c_dir / "F0.h5", "r") as hf:
            f0_c = hf["F0"][:].astype(np.float32)
        with h5py.File(c_dir / "Y_total_133113.h5", "r") as hf:
            y133_c = hf["Y_total_133113"][:, list(s3g_cat_idx)].astype(np.float32)

        sm_c = {s: i for i, s in enumerate(sids_c)}
        mca = (df_tcga["cancer_type"] == ca).to_numpy()
        idx_c = np.array([sm_c.get(s, -1) for s in df_tcga.loc[mca, "sample_id"]], dtype=int)
        ok_c = idx_c >= 0
        g_rows = np.flatnonzero(mca)[ok_c]
        ic_ok = idx_c[ok_c]

        tcga_y133_s3g[g_rows] = y133_c[ic_ok]
        ok33 = s3g_in_33 >= 0
        tcga_f033_s3g_ov[np.ix_(g_rows, ok33)] = f0_c[np.ix_(ic_ok, s3g_in_33[ok33])]
        tcga_ksea_yt[g_rows] = ksea_from_edges(yt_c[ic_ok], four_libs["OmniPath"], uniq_kin_hgnc, min_edges=5)
        for tk_nm, tg_list in tsg_target_genes.items():
            tcga_tsg_yt[tk_nm][g_rows] = np.nanmean(yt_c[ic_ok][:, np.isin(bl_psym, tg_list)], axis=1)

    print(f"[{time.time()-t0:.1f}s] Loaded TCGA 32-cancer Y_total KSEA & 133k S3g slices!", flush=True)

    kin_u_idx = {k: i for i, k in enumerate(uniq_kin_hgnc)}

    # Compute Fig. S3g table across TCGA (GISTIC == +2 vs 0) and CPTAC Held-Out NonFIT (Paired MS Proteome + Phosphoproteome)
    # Primary CPTAC evaluation strictly excludes FIT_Train (1,890 training tumors); full CPTAC is reported only in secondary labeled columns.
    # Real DNA copy-number calls (gistic_score / cnv_log2) are used whenever available; when absent, RNA expression strata are labeled
    # honestly as "High_mRNA_Expression_Proxy" (never "CNV amplification") and cptac_cnv_claim_valid is set to False.
    s3g_rows = []
    supp_s3g_mrna_rows = []
    b15_arr = df_tcga["sample_id"].astype(str).to_numpy()
    cp_donors_arr = np.array([norm_cptac_donor(s) for s in cp_d["sample_ids"]], dtype=str)
    nf_cp = np.isin(cp_d["split"], ["VAL_793", "DEV_475"])
    all_cp = np.ones(len(cp_donors_arr), dtype=bool)
    s3g_in_55k = np.where(s3g_has_55k, np.arange(len(s3g_cat_skeys)), -1)

    require_cptac_cnv = os.environ.get("SCP2000_REQUIRE_CPTAC_CNV", "").strip().lower() in ("1", "true", "yes")
    cp_gistic_by_gene, cp_cnvlog2_by_gene, cnv_sources = load_cptac_dna_cnv_calls(
        ROOT, cp_donors_arr, sorted(s3_s12_genes), gistic_b12_by_gene, cp_meta=cp_meta
    )
    print(f"[{time.time()-t0:.1f}s] CPTAC DNA CNV sources loaded: {cnv_sources if cnv_sources else ['NONE (RNA expression fallback labeled High_mRNA_Expression_Proxy)']}", flush=True)

    for g_amp in s3g_targets:
        cols_g_cat = np.flatnonzero(s3g_cat_genes == g_amp)
        g_map_tcga = gistic_by_gene.get(g_amp, {})
        cna_vec = np.array([g_map_tcga.get(b, 99) for b in b15_arr], dtype=int)
        m_amp_t = (cna_vec == 2) & np.isfinite(tcga_y133_s3g[:, cols_g_cat]).any(axis=1)
        m_dip_t = (cna_vec == 0) & np.isfinite(tcga_y133_s3g[:, cols_g_cat]).any(axis=1)

        yt_t = np.nanmean(tcga_y133_s3g[:, cols_g_cat], axis=1)
        f0_t = np.nanmean(tcga_f033_s3g_ov[:, cols_g_cat], axis=1)
        st_t = yt_t - f0_t

        d_yt_t = float(np.nanmean(yt_t[m_amp_t]) - np.nanmean(yt_t[m_dip_t]))
        d_f0_t = float(np.nanmean(f0_t[m_amp_t]) - np.nanmean(f0_t[m_dip_t]))
        d_st_t = float(np.nanmean(st_t[m_amp_t]) - np.nanmean(st_t[m_dip_t]))
        sh_f0_t = 100.0 * d_f0_t / d_yt_t if abs(d_yt_t) > 1e-6 else np.nan
        sh_st_t = 100.0 * d_st_t / d_yt_t if abs(d_yt_t) > 1e-6 else np.nan
        cd_t, pv_t, _ = S2.cohens_d_and_p(yt_t[m_amp_t], yt_t[m_dip_t])

        vc_g = v_lookup.get(g_amp, -1)
        pc_g = prot_g2col.get(g_amp, -1)
        cols_55 = s3g_in_55k[cols_g_cat]
        valid_55 = cols_55[cols_55 >= 0]

        yt_cp = np.nanmean(cp_d["Y133_s3g"][:, cols_g_cat], axis=1)
        f0_cp = np.nanmean(cp_d["F0133_s3g"][:, cols_g_cat], axis=1)
        st_cp = yt_cp - f0_cp
        yms_cp = np.nanmean(cp_s3g55_vals[:, valid_55], axis=1) if len(valid_55) > 0 else np.full(len(yt_cp), np.nan)
        pms_cp = cp_prot_vals[:, pc_g] if pc_g >= 0 else np.full(len(yt_cp), np.nan)
        mrna_cp = cp_d["rna_z"][:, vc_g] if vc_g >= 0 else np.full(len(yt_cp), np.nan)
        gis_cp = cp_gistic_by_gene.get(g_amp, np.full(len(yt_cp), np.nan, dtype=np.float32))
        l2_cp = cp_cnvlog2_by_gene.get(g_amp, np.full(len(yt_cp), np.nan, dtype=np.float32))

        # Primary CPTAC evaluation: STRICTLY HeldOut_NonFIT (VAL_793 + DEV_475; FIT_Train excluded)
        valid_ms_any = np.isfinite(yt_cp) & np.isfinite(yms_cp) & np.isfinite(pms_cp)
        ok_ms_nf = nf_cp & valid_ms_any
        m_amp_cp, m_dip_cp, cp_call_method, cp_has_real_cnv = resolve_cptac_amp_groups(
            nf_cp, valid_ms_any, gis_cp, l2_cp, mrna_cp, require_real_cnv=require_cptac_cnv
        )
        has_grp_nf = (m_amp_cp.sum() >= 3) and (m_dip_cp.sum() >= 3)
        d_yt_cp = float(np.nanmean(yt_cp[m_amp_cp]) - np.nanmean(yt_cp[m_dip_cp])) if has_grp_nf else np.nan
        d_f0_cp = float(np.nanmean(f0_cp[m_amp_cp]) - np.nanmean(f0_cp[m_dip_cp])) if has_grp_nf else np.nan
        d_st_cp = float(np.nanmean(st_cp[m_amp_cp]) - np.nanmean(st_cp[m_dip_cp])) if has_grp_nf else np.nan
        d_yms_cp = float(np.nanmean(yms_cp[m_amp_cp]) - np.nanmean(yms_cp[m_dip_cp])) if has_grp_nf else np.nan
        d_pms_cp = float(np.nanmean(pms_cp[m_amp_cp]) - np.nanmean(pms_cp[m_dip_cp])) if has_grp_nf else np.nan
        d_stms_cp = d_yms_cp - d_pms_cp if (math.isfinite(d_yms_cp) and math.isfinite(d_pms_cp)) else np.nan

        r_v2_ms = float(stats.pearsonr(yt_cp[ok_ms_nf], yms_cp[ok_ms_nf])[0]) if ok_ms_nf.sum() >= 15 else np.nan
        r_prot_ms = float(stats.pearsonr(pms_cp[ok_ms_nf], yms_cp[ok_ms_nf])[0]) if ok_ms_nf.sum() >= 15 else np.nan
        ok_ms_nf_r = ok_ms_nf & np.isfinite(mrna_cp)
        r_mrna_ms = float(stats.pearsonr(mrna_cp[ok_ms_nf_r], yms_cp[ok_ms_nf_r])[0]) if ok_ms_nf_r.sum() >= 15 else np.nan

        # Secondary CPTAC evaluation: Full CPTAC (including FIT_Train), strictly segregated into labeled secondary columns
        ok_ms_all = all_cp & valid_ms_any
        m_amp_all, m_dip_all, cp_call_method_all, _ = resolve_cptac_amp_groups(
            all_cp, valid_ms_any, gis_cp, l2_cp, mrna_cp, require_real_cnv=False
        )
        has_grp_all = (m_amp_all.sum() >= 3) and (m_dip_all.sum() >= 3)
        d_yt_all = float(np.nanmean(yt_cp[m_amp_all]) - np.nanmean(yt_cp[m_dip_all])) if has_grp_all else np.nan
        d_yms_all = float(np.nanmean(yms_cp[m_amp_all]) - np.nanmean(yms_cp[m_dip_all])) if has_grp_all else np.nan
        d_pms_all = float(np.nanmean(pms_cp[m_amp_all]) - np.nanmean(pms_cp[m_dip_all])) if has_grp_all else np.nan
        r_v2_ms_all = float(stats.pearsonr(yt_cp[ok_ms_all], yms_cp[ok_ms_all])[0]) if ok_ms_all.sum() >= 15 else np.nan
        r_prot_ms_all = float(stats.pearsonr(pms_cp[ok_ms_all], yms_cp[ok_ms_all])[0]) if ok_ms_all.sum() >= 15 else np.nan
        ok_ms_all_r = ok_ms_all & np.isfinite(mrna_cp)
        r_mrna_ms_all = float(stats.pearsonr(mrna_cp[ok_ms_all_r], yms_cp[ok_ms_all_r])[0]) if ok_ms_all_r.sum() >= 15 else np.nan

        s3g_rows.append({
            "gene": g_amp,
            "role": "PosCtrl_Archetype_RTK_Amp" if g_amp == "ERBB2" else ("CellCycle_Amp" if g_amp in ("CCNE1", "CDK4") else "RTK_Amp"),
            "n_sites_133k": len(cols_g_cat),
            "n_sites_cptac_ms": len(valid_55),
            "tcga_n_gistic_amp2": int(m_amp_t.sum()),
            "tcga_n_gistic_diploid0": int(m_dip_t.sum()),
            "tcga_delta_Y_total": round(d_yt_t, 4),
            "tcga_delta_F0_parent_protein": round(d_f0_t, 4),
            "tcga_delta_Stoich_phospho": round(d_st_t, 4),
            "tcga_parent_protein_share_pct": round(sh_f0_t, 2),
            "tcga_hyper_stoich_share_pct": round(sh_st_t, 2),
            "tcga_cohens_d_Y_total": round(cd_t, 4),
            "tcga_welch_p_Y_total": pv_t,
            "cptac_split_scope": "HeldOut_NonFIT",
            "cptac_amp_call_method": cp_call_method,
            "cptac_has_real_dna_cnv": bool(cp_has_real_cnv),
            "cptac_cnv_claim_valid": bool(cp_has_real_cnv and has_grp_nf),
            "cptac_n_amp": int(m_amp_cp.sum()),
            "cptac_n_neutral": int(m_dip_cp.sum()),
            "cptac_pred_delta_Y_total": round(d_yt_cp, 4) if math.isfinite(d_yt_cp) else np.nan,
            "cptac_pred_parent_share_pct": round(100.0 * d_f0_cp / d_yt_cp, 2) if (math.isfinite(d_yt_cp) and abs(d_yt_cp) > 1e-6) else np.nan,
            "cptac_pred_stoich_share_pct": round(100.0 * d_st_cp / d_yt_cp, 2) if (math.isfinite(d_yt_cp) and abs(d_yt_cp) > 1e-6) else np.nan,
            "cptac_ms_delta_Y_meas": round(d_yms_cp, 4) if math.isfinite(d_yms_cp) else np.nan,
            "cptac_ms_delta_Parent_Protein": round(d_pms_cp, 4) if math.isfinite(d_pms_cp) else np.nan,
            "cptac_ms_parent_share_pct": round(100.0 * d_pms_cp / d_yms_cp, 2) if (math.isfinite(d_yms_cp) and abs(d_yms_cp) > 1e-6) else np.nan,
            "cptac_ms_stoich_share_pct": round(100.0 * d_stms_cp / d_yms_cp, 2) if (math.isfinite(d_yms_cp) and abs(d_yms_cp) > 1e-6) else np.nan,
            "cptac_heldout_n": int(ok_ms_nf.sum()),
            "cptac_heldout_r_PredY_vs_MS": round(r_v2_ms, 4) if math.isfinite(r_v2_ms) else np.nan,
            "cptac_heldout_r_MSParentProt_vs_MS": round(r_prot_ms, 4) if math.isfinite(r_prot_ms) else np.nan,
            "full_cptac_incl_fit_amp_call_method": cp_call_method_all,
            "full_cptac_incl_fit_n_amp": int(m_amp_all.sum()),
            "full_cptac_incl_fit_n_neutral": int(m_dip_all.sum()),
            "full_cptac_incl_fit_pred_delta_Y_total": round(d_yt_all, 4) if math.isfinite(d_yt_all) else np.nan,
            "full_cptac_incl_fit_ms_delta_Y_meas": round(d_yms_all, 4) if math.isfinite(d_yms_all) else np.nan,
            "full_cptac_incl_fit_ms_delta_Parent_Protein": round(d_pms_all, 4) if math.isfinite(d_pms_all) else np.nan,
            "full_cptac_incl_fit_n": int(ok_ms_all.sum()),
            "full_cptac_incl_fit_r_PredY_vs_MS": round(r_v2_ms_all, 4) if math.isfinite(r_v2_ms_all) else np.nan,
            "full_cptac_incl_fit_r_MSParentProt_vs_MS": round(r_prot_ms_all, 4) if math.isfinite(r_prot_ms_all) else np.nan,
        })
        supp_s3g_mrna_rows.append({
            "gene": g_amp,
            "cptac_split_scope": "HeldOut_NonFIT",
            "cptac_heldout_n": int(ok_ms_nf_r.sum()),
            "single_gene_parent_mrna_r_vs_MS_phospho": round(r_mrna_ms, 4) if math.isfinite(r_mrna_ms) else np.nan,
            "ms_parent_protein_r_vs_MS_phospho": round(r_prot_ms, 4) if math.isfinite(r_prot_ms) else np.nan,
            "pred_site_phospho_Ytotal_r_vs_MS_phospho": round(r_v2_ms, 4) if math.isfinite(r_v2_ms) else np.nan,
            "full_cptac_incl_fit_n": int(ok_ms_all_r.sum()),
            "full_cptac_incl_fit_single_gene_mrna_r": round(r_mrna_ms_all, 4) if math.isfinite(r_mrna_ms_all) else np.nan,
            "full_cptac_incl_fit_pred_Ytotal_r": round(r_v2_ms_all, 4) if math.isfinite(r_v2_ms_all) else np.nan,
        })

    # Add Negative Control row for Fig. S3g: Label-permuted ERBB2 within TCGA & CPTAC HeldOut_NonFIT
    rng_s3g = np.random.default_rng(20261201)
    erbb2_cols = np.flatnonzero(s3g_cat_genes == "ERBB2")
    yt_e = np.nanmean(tcga_y133_s3g[:, erbb2_cols], axis=1)
    f0_e = np.nanmean(tcga_f033_s3g_ov[:, erbb2_cols], axis=1)
    perm_idx_e = rng_s3g.permutation(len(yt_e))
    m_amp_e = np.array([gistic_by_gene["ERBB2"].get(b, 99) == 2 for b in b15_arr])[perm_idx_e] & np.isfinite(yt_e)
    m_dip_e = np.array([gistic_by_gene["ERBB2"].get(b, 99) == 0 for b in b15_arr])[perm_idx_e] & np.isfinite(yt_e)
    cd_ne, pv_ne, _ = S2.cohens_d_and_p(yt_e[m_amp_e], yt_e[m_dip_e])
    vc_e = v_lookup.get("ERBB2", -1)
    pc_e = prot_g2col.get("ERBB2", -1)
    cols_55_e = s3g_in_55k[erbb2_cols]
    valid_55_e = cols_55_e[cols_55_e >= 0]
    yt_cp_e = np.nanmean(cp_d["Y133_s3g"][:, erbb2_cols], axis=1)
    yms_cp_e = np.nanmean(cp_s3g55_vals[:, valid_55_e], axis=1) if len(valid_55_e) > 0 else np.full(len(yt_cp_e), np.nan)
    pms_cp_e = cp_prot_vals[:, pc_e] if pc_e >= 0 else np.full(len(yt_cp_e), np.nan)
    mrna_cp_e = cp_d["rna_z"][:, vc_e] if vc_e >= 0 else np.full(len(yt_cp_e), np.nan)
    gis_cp_e = cp_gistic_by_gene.get("ERBB2", np.full(len(yt_cp_e), np.nan, dtype=np.float32))
    l2_cp_e = cp_cnvlog2_by_gene.get("ERBB2", np.full(len(yt_cp_e), np.nan, dtype=np.float32))
    valid_ms_e = np.isfinite(yt_cp_e) & np.isfinite(yms_cp_e) & np.isfinite(pms_cp_e)
    m_amp_e_raw, m_dip_e_raw, call_method_e, has_real_cnv_e = resolve_cptac_amp_groups(
        nf_cp, valid_ms_e, gis_cp_e, l2_cp_e, mrna_cp_e, require_real_cnv=False
    )
    ok_ms_e = nf_cp & valid_ms_e
    idx_ok_e = np.flatnonzero(ok_ms_e)
    if len(idx_ok_e) >= 15:
        perm_ok_e = rng_s3g.permutation(idx_ok_e)
        m_amp_cp_ne = m_amp_e_raw[perm_ok_e]
        m_dip_cp_ne = m_dip_e_raw[perm_ok_e]
        has_grp_ne = (m_amp_cp_ne.sum() >= 3) and (m_dip_cp_ne.sum() >= 3)
        d_yt_cp_ne = float(np.nanmean(yt_cp_e[idx_ok_e][m_amp_cp_ne]) - np.nanmean(yt_cp_e[idx_ok_e][m_dip_cp_ne])) if has_grp_ne else np.nan
        d_yms_cp_ne = float(np.nanmean(yms_cp_e[idx_ok_e][m_amp_cp_ne]) - np.nanmean(yms_cp_e[idx_ok_e][m_dip_cp_ne])) if has_grp_ne else np.nan
        d_pms_cp_ne = float(np.nanmean(pms_cp_e[idx_ok_e][m_amp_cp_ne]) - np.nanmean(pms_cp_e[idx_ok_e][m_dip_cp_ne])) if has_grp_ne else np.nan
        r_v2_ms_ne = float(stats.pearsonr(yt_cp_e[perm_ok_e], yms_cp_e[idx_ok_e])[0])
        r_prot_ms_ne = float(stats.pearsonr(pms_cp_e[perm_ok_e], yms_cp_e[idx_ok_e])[0])
        n_amp_cp_ne, n_dip_cp_ne = int(m_amp_cp_ne.sum()), int(m_dip_cp_ne.sum())
    else:
        d_yt_cp_ne = d_yms_cp_ne = d_pms_cp_ne = r_v2_ms_ne = r_prot_ms_ne = np.nan
        n_amp_cp_ne = n_dip_cp_ne = 0
    s3g_rows.append({
        "gene": "NegCtrl_Permuted_Amplification",
        "role": "Negative_Control",
        "n_sites_133k": len(erbb2_cols), "n_sites_cptac_ms": int((s3g_in_55k[erbb2_cols] >= 0).sum()),
        "tcga_n_gistic_amp2": int(m_amp_e.sum()), "tcga_n_gistic_diploid0": int(m_dip_e.sum()),
        "tcga_delta_Y_total": round(float(np.nanmean(yt_e[m_amp_e]) - np.nanmean(yt_e[m_dip_e])), 4),
        "tcga_delta_F0_parent_protein": round(float(np.nanmean(f0_e[m_amp_e]) - np.nanmean(f0_e[m_dip_e])), 4),
        "tcga_delta_Stoich_phospho": round(float(np.nanmean((yt_e - f0_e)[m_amp_e]) - np.nanmean((yt_e - f0_e)[m_dip_e])), 4),
        "tcga_parent_protein_share_pct": np.nan, "tcga_hyper_stoich_share_pct": np.nan,
        "tcga_cohens_d_Y_total": round(cd_ne, 4), "tcga_welch_p_Y_total": pv_ne,
        "cptac_split_scope": "HeldOut_NonFIT",
        "cptac_amp_call_method": f"Permuted_{call_method_e}",
        "cptac_has_real_dna_cnv": bool(has_real_cnv_e),
        "cptac_cnv_claim_valid": False,
        "cptac_n_amp": n_amp_cp_ne, "cptac_n_neutral": n_dip_cp_ne,
        "cptac_pred_delta_Y_total": round(d_yt_cp_ne, 4) if math.isfinite(d_yt_cp_ne) else np.nan,
        "cptac_pred_parent_share_pct": np.nan, "cptac_pred_stoich_share_pct": np.nan,
        "cptac_ms_delta_Y_meas": round(d_yms_cp_ne, 4) if math.isfinite(d_yms_cp_ne) else np.nan,
        "cptac_ms_delta_Parent_Protein": round(d_pms_cp_ne, 4) if math.isfinite(d_pms_cp_ne) else np.nan,
        "cptac_ms_parent_share_pct": np.nan, "cptac_ms_stoich_share_pct": np.nan,
        "cptac_heldout_n": int(len(idx_ok_e)),
        "cptac_heldout_r_PredY_vs_MS": round(r_v2_ms_ne, 4) if math.isfinite(r_v2_ms_ne) else np.nan,
        "cptac_heldout_r_MSParentProt_vs_MS": round(r_prot_ms_ne, 4) if math.isfinite(r_prot_ms_ne) else np.nan,
        "full_cptac_incl_fit_amp_call_method": f"Permuted_{call_method_e}",
        "full_cptac_incl_fit_n_amp": np.nan, "full_cptac_incl_fit_n_neutral": np.nan,
        "full_cptac_incl_fit_pred_delta_Y_total": np.nan,
        "full_cptac_incl_fit_ms_delta_Y_meas": np.nan,
        "full_cptac_incl_fit_ms_delta_Parent_Protein": np.nan,
        "full_cptac_incl_fit_n": np.nan,
        "full_cptac_incl_fit_r_PredY_vs_MS": np.nan,
        "full_cptac_incl_fit_r_MSParentProt_vs_MS": np.nan,
    })

    df_s3g = pd.DataFrame(s3g_rows)
    add_bh_fdr_columns(df_s3g, "tcga_welch_p_Y_total", "tcga_welch_bh_fdr_Y_total")
    df_s3g.to_csv(TBL_DIR / "TABLE_S3G_CNV_AMPLIFIED_PARENT_VS_STOICH_DECOMPOSITION.tsv", sep="\t", index=False)
    pd.DataFrame(supp_s3g_mrna_rows).to_csv(TBL_DIR / "SUPP_TABLE_S3G_SINGLE_GENE_MRNA.tsv", sep="\t", index=False)
    print("  [S3g Summary]\n", df_s3g[["gene", "n_sites_133k", "cptac_amp_call_method", "cptac_has_real_dna_cnv", "tcga_delta_Y_total", "tcga_parent_protein_share_pct", "tcga_hyper_stoich_share_pct", "cptac_heldout_n", "cptac_heldout_r_PredY_vs_MS"]].to_string(index=False), flush=True)

    # =========================================================================
    # COMPUTE PATHWAY BASELINES (PROGENy, ssGSEA, Substrate-mRNA KSEA) ON ALL 9,212 TCGA & 3,951 CPTAC!
    # =========================================================================
    print(f"[{time.time()-t0:.1f}s] Computing/loading PROGENy, ssGSEA & Substrate-mRNA KSEA on TCGA & CPTAC...", flush=True)
    tcga_mat_g, _, g_idx = FPB.prepare_gene_expression_matrix(tcga_rz_all, vocab)
    cp_mat_g, _, _ = FPB.prepare_gene_expression_matrix(cp_d["rna_z"], vocab)
    def build_sub_mrna_site_mat(mat_g: np.ndarray) -> np.ndarray:
        sv = np.asarray([g_idx.get(aliases.get(g, g), g_idx.get(g, -1)) for g in bl_psym], dtype=np.int64)
        out_s = np.full((len(mat_g), len(bl_skeys)), np.nan, dtype=np.float32)
        ok_c = sv >= 0
        out_s[:, ok_c] = mat_g[:, sv[ok_c]]
        return out_s
    cp_sub_sn = build_sub_mrna_site_mat(cp_mat_g)
    pw_cache_p = CACHE_DIR / "tcga_cptac_pathway_baselines_v1.npz"
    if pw_cache_p.is_file():
        z_pw = dict(np.load(pw_cache_p, allow_pickle=True))
        prog_srcs = [str(s) for s in z_pw["prog_srcs"]]
        prog_idx = {s: i for i, s in enumerate(prog_srcs)}
        tcga_pmlm, cp_pmlm = z_pw["tcga_pmlm"], z_pw["cp_pmlm"]
        ssg_keys = [str(s) for s in z_pw["ssg_keys"]]
        tcga_ssg = {k: z_pw[f"t_ssg_{k}"] for k in ssg_keys}
        cp_ssg = {k: z_pw[f"c_ssg_{k}"] for k in ssg_keys}
        tcga_sub_mrna_ksea = z_pw["tcga_sub_mrna_ksea"]
        cp_sub_mrna_ksea = z_pw["cp_sub_mrna_ksea"]
        cp_ksea_yt = z_pw["cp_ksea_yt"]
        cp_ksea_ms = z_pw["cp_ksea_ms"]
    else:
        tcga_pmlm, _, prog_srcs = FPB.compute_progeny_numpy(tcga_mat_g, g_idx, ref_pw_dir / "progeny_human_full.tsv")
        prog_idx = {s: i for i, s in enumerate(prog_srcs)}
        cp_pmlm, _, _ = FPB.compute_progeny_numpy(cp_mat_g, g_idx, ref_pw_dir / "progeny_human_full.tsv")
        _pi3k_mtor_genes = (
            hm_json.get("PI3K/AKT/mTOR  Signaling")
            or hm_json.get("PI3K AKT mTOR Signaling")
            or next((v for k, v in hm_json.items() if "pi3k" in k.lower() and "mtor" in k.lower()), [])
        )
        assert len(_pi3k_mtor_genes) > 0, "Hallmark PI3K/AKT/mTOR Signaling gene set not found in Enrichr Hallmark JSON"
        ssg_sets_all = {
            "Hallmark_DNA_REPAIR": hm_json.get("DNA Repair", []),
            "Hallmark_G2M_CHECKPOINT": hm_json.get("G2-M Checkpoint", []),
            "Hallmark_KRAS_UP": hm_json.get("KRAS Signaling Up", []),
            "Hallmark_PI3K_AKT_MTOR": _pi3k_mtor_genes,
            "Hallmark_MTORC1": hm_json.get("mTORC1 Signaling", []),
            "Hallmark_IFNg": hm_json.get("Interferon Gamma Response", []),
            "Reactome_ATR_Stress": next((v for k, v in rc_json.items() if "activation of atr in response to replication stress" in k.lower()), []),
            "KEGG_AMPK": kg_json.get("AMPK signaling pathway", []),
            "KEGG_TCR": kg_json.get("T cell receptor signaling pathway", []),
        }
        tcga_ssg = S2.compute_named_ssgsea_sets(tcga_mat_g, g_idx, ssg_sets_all)
        cp_ssg = S2.compute_named_ssgsea_sets(cp_mat_g, g_idx, ssg_sets_all)
        tcga_sub_mrna_ksea = ksea_from_edges(build_sub_mrna_site_mat(tcga_mat_g), four_libs["OmniPath"], uniq_kin_hgnc, min_edges=5)
        cp_sub_mrna_ksea = ksea_from_edges(cp_sub_sn, four_libs["OmniPath"], uniq_kin_hgnc, min_edges=5)
        cp_ksea_yt = ksea_from_edges(cp_d["Y_total"], four_libs["OmniPath"], uniq_kin_hgnc, min_edges=5)
        cp_ksea_ms = ksea_from_edges(cp_d["Y_meas"], four_libs["OmniPath"], uniq_kin_hgnc, min_edges=5)
        np.savez_compressed(pw_cache_p, prog_srcs=np.asarray(prog_srcs, dtype=str), tcga_pmlm=tcga_pmlm, cp_pmlm=cp_pmlm,
                            ssg_keys=np.asarray(list(tcga_ssg.keys()), dtype=str),
                            tcga_sub_mrna_ksea=tcga_sub_mrna_ksea, cp_sub_mrna_ksea=cp_sub_mrna_ksea, cp_ksea_yt=cp_ksea_yt, cp_ksea_ms=cp_ksea_ms,
                            **{f"t_ssg_{k}": v for k, v in tcga_ssg.items()}, **{f"c_ssg_{k}": v for k, v in cp_ssg.items()})

    # =========================================================================
    # PANEL 2: FIG. S3i — PAN-CANCER GENOMIC INSTABILITY (HRD, ANEUPLOIDY, TMB, MSI-H, RPS)
    #          VS DDR CHECKPOINT KINASE KSEA (ATR-CHEK1, ATM-CHEK2, WEE1)
    # =========================================================================
    print(f"[{time.time()-t0:.1f}s] === Computing Panel 2: Fig. S3i Genomic Instability vs DDR Kinases ===", flush=True)
    with zipfile.ZipFile(ROOT / "experiments/bulk/task_block3_intra_genotype_rct_20261130/cache/TCGA_DDR_Data_Resources.zip") as zf:
        ddr_samps = pd.read_csv(zf.open("Samples.tsv"), sep="\t", header=None)[0].astype(str).str[:15].tolist()
        ddr_sc_nms = [l.strip() for l in zf.open("Scores.tsv").read().decode().splitlines()]
        ddr_mat = pd.read_csv(zf.open("DDRscores.tsv"), sep="\t", header=None)
        ddr_mat.columns = ddr_sc_nms
        ddr_mat["b15"] = ddr_samps
        ddr_mat = ddr_mat.drop_duplicates("b15").set_index("b15")

    sub_pan_df = pd.read_csv(ROOT / "01_data/01_raw/tcga_pancan_mutation_clinical/TCGASubtype_pancan_atlas_2018.tsv", sep="\t")
    sub_pan_df["b15"] = sub_pan_df["sample_id"].astype(str).str[:15]
    msi_b15 = set(sub_pan_df.loc[sub_pan_df["subtype"].astype(str).str.contains("MSI", case=False, na=False), "b15"])
    mss_gi_ucec = set(sub_pan_df.loc[sub_pan_df["project"].astype(str).str.upper().isin(["COAD", "READ", "STAD", "UCEC", "ESCA"]) & (~sub_pan_df["subtype"].astype(str).str.contains("MSI", case=False, na=False)), "b15"])

    hrd_vec = np.array([float(ddr_mat.loc[b, "HRD_Score"]) if b in ddr_mat.index else df_tcga.loc[i, "HRD_score"] for i, b in enumerate(b15_arr)], dtype=float)
    aneu_vec = np.array([float(ddr_mat.loc[b, "aneuploidy_score"]) if b in ddr_mat.index else np.nan for b in b15_arr], dtype=float)
    rps_vec = np.array([-float(ddr_mat.loc[b, "RPS"]) if b in ddr_mat.index else np.nan for b in b15_arr], dtype=float)
    tmb_log_vec = np.array([math.log10(tcga_tmb_nonsyn[b] + 1.0) if b in tcga_seq_b15 else np.nan for b in b15_arr], dtype=float)
    msi_bin_vec = np.array([1.0 if b in msi_b15 else (0.0 if b in mss_gi_ucec else np.nan) for b in b15_arr], dtype=float)
    tp53_pos_vec = np.array([1.0 if tcga_mut_cnt[(b, "TP53")] > 0 else (0.0 if b in tcga_seq_b15 else np.nan) for b in b15_arr], dtype=float)

    ca_tcga_arr = df_tcga["cancer_type"].astype(str).to_numpy()
    v2_atr_chk1 = 0.5 * (tcga_ksea_yt[:, kin_u_idx["ATR"]] + tcga_ksea_yt[:, kin_u_idx["CHEK1"]])
    v2_atm_chk2 = 0.5 * (tcga_ksea_yt[:, kin_u_idx["ATM"]] + tcga_ksea_yt[:, kin_u_idx["CHEK2"]])
    v2_wee1 = tcga_ksea_yt[:, kin_u_idx["WEE1"]]
    v2_ddr5 = np.nanmean(tcga_ksea_yt[:, [kin_u_idx[k] for k in ["ATR", "CHEK1", "ATM", "CHEK2", "WEE1"]]], axis=1)

    subm_atr_chk1 = 0.5 * (tcga_sub_mrna_ksea[:, kin_u_idx["ATR"]] + tcga_sub_mrna_ksea[:, kin_u_idx["CHEK1"]])
    subm_atm_chk2 = 0.5 * (tcga_sub_mrna_ksea[:, kin_u_idx["ATM"]] + tcga_sub_mrna_ksea[:, kin_u_idx["CHEK2"]])
    subm_wee1 = tcga_sub_mrna_ksea[:, kin_u_idx["WEE1"]]

    s3i_rows = []
    instab_features = [
        ("HRD_Genomic_Scar_Score", hrd_vec),
        ("Chromosome_Aneuploidy_Score", aneu_vec),
        ("Log10_Nonsynonymous_TMB", tmb_log_vec),
        ("MSI_High_vs_MSS_in_GI_UCEC", msi_bin_vec),
        ("PosCtrl_Replication_Stress_Score_RPS", rps_vec),
        ("PosCtrl_TP53_Mutant_vs_WT", tp53_pos_vec),
    ]
    checkpoint_methods = [
        ("PredPhospho_KSEA_Primary", "ATR-CHEK1 Pred-Phospho KSEA", v2_atr_chk1),
        ("PredPhospho_KSEA_Primary", "ATM-CHEK2 Pred-Phospho KSEA", v2_atm_chk2),
        ("PredPhospho_KSEA_Primary", "WEE1 Pred-Phospho KSEA", v2_wee1),
        ("PredPhospho_KSEA_Primary", "5-Checkpoint Mean Pred-Phospho KSEA (ATR/CHEK1/ATM/CHEK2/WEE1)", v2_ddr5),
        ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: ATR-CHEK1", subm_atr_chk1),
        ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: ATM-CHEK2", subm_atm_chk2),
        ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: WEE1", subm_wee1),
        ("RNA_Pathway_Baseline", "ssGSEA: Hallmark G2M_CHECKPOINT", tcga_ssg["Hallmark_G2M_CHECKPOINT"]),
        ("RNA_Pathway_Baseline", "ssGSEA: Hallmark DNA_REPAIR", tcga_ssg["Hallmark_DNA_REPAIR"]),
        ("RNA_Pathway_Baseline", "PROGENy: p53/DDR Pathway (MLM)", tcga_pmlm[:, prog_idx["p53"]]),
        ("Negative_Control", "NegCtrl: Unrelated Metabolic Receptor INSR Pred-Phospho KSEA", tcga_ksea_yt[:, kin_u_idx["INSR"]]),
        ("Negative_Control", "NegCtrl: Within-Cohort Permuted Checkpoint KSEA", np.random.default_rng(20261201).permutation(v2_ddr5)),
    ]

    for f_nm, x_inst in instab_features:
        for m_cat, m_nm, y_kin in checkpoint_methods:
            ok = np.isfinite(x_inst) & np.isfinite(y_kin)
            if ok.sum() < 50:
                continue
            r_raw, p_raw = stats.pearsonr(x_inst[ok], y_kin[ok])
            rho_raw, _ = stats.spearmanr(x_inst[ok], y_kin[ok])
            xa = S2.residualize_cancer_fixed_effects(x_inst[ok], ca_tcga_arr[ok])
            ya = S2.residualize_cancer_fixed_effects(y_kin[ok], ca_tcga_arr[ok])
            r_adj, p_adj = stats.pearsonr(xa, ya)
            s3i_rows.append({
                "cohort": "TCGA_PanCancer_32Solid",
                "cptac_split_scope": "TCGA_External",
                "genomic_instability_metric": f_nm,
                "method_category": m_cat,
                "kinase_or_pathway": m_nm,
                "n_tumors": int(ok.sum()),
                "pancancer_pearson_r": round(float(r_raw), 4),
                "pancancer_spearman_rho": round(float(rho_raw), 4),
                "pancancer_p": float(p_raw),
                "lineage_adj_pearson_r": round(float(r_adj), 4),
                "lineage_adj_p": float(p_adj),
                "full_cptac_incl_fit_n_tumors": np.nan,
                "full_cptac_incl_fit_pearson_r": np.nan,
                "full_cptac_incl_fit_p": np.nan,
                "full_cptac_incl_fit_lineage_adj_r": np.nan,
                "full_cptac_incl_fit_lineage_adj_p": np.nan,
            })

    # CPTAC Held-Out NonFIT Paired MS Validation for S3i (primary excludes FIT_Train; full CPTAC only in secondary labeled columns)
    cp_tmb_log = np.array([math.log10(cp_tmb[d] + 1.0) if d in cp_seq_donors else np.nan for d in cp_donors_arr], dtype=float)
    cp_tp53_bin = np.array([1.0 if cp_mut_cnt[(d, "TP53")] > 0 else (0.0 if d in cp_seq_donors else np.nan) for d in cp_donors_arr], dtype=float)
    nf_mask = np.isin(cp_d["split"], ["VAL_793", "DEV_475"])
    ca_cp_arr = cp_meta["cancer_type"].astype(str).to_numpy()
    for f_nm_c, xv_c in [("CPTAC_HeldOut_Log10_TMB", cp_tmb_log), ("CPTAC_HeldOut_PosCtrl_TP53_Mut_vs_WT", cp_tp53_bin)]:
        for m_cat_c, m_nm_c, yv_c in [
            ("Measured_MS_Positive_Benchmark", "Measured MS KSEA: ATR-CHEK1/ATM-CHEK2/WEE1 Mean", np.nanmean(cp_ksea_ms[:, [kin_u_idx[k] for k in ["ATR", "CHEK1", "ATM", "CHEK2", "WEE1"]]], axis=1)),
            ("PredPhospho_KSEA_Primary", "Pred-Phospho KSEA: ATR-CHEK1/ATM-CHEK2/WEE1 Mean", np.nanmean(cp_ksea_yt[:, [kin_u_idx[k] for k in ["ATR", "CHEK1", "ATM", "CHEK2", "WEE1"]]], axis=1)),
            ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: ATR-CHEK1/ATM-CHEK2/WEE1 Mean", np.nanmean(cp_sub_mrna_ksea[:, [kin_u_idx[k] for k in ["ATR", "CHEK1", "ATM", "CHEK2", "WEE1"]]], axis=1)),
            ("RNA_Pathway_Baseline", "ssGSEA: Hallmark G2M_CHECKPOINT", cp_ssg["Hallmark_G2M_CHECKPOINT"]),
            ("RNA_Pathway_Baseline", "PROGENy: p53/DDR Pathway (MLM)", cp_pmlm[:, prog_idx["p53"]]),
        ]:
            okc = nf_mask & np.isfinite(xv_c) & np.isfinite(yv_c)
            okc_all = np.isfinite(xv_c) & np.isfinite(yv_c)
            if okc.sum() >= 30:
                rr, pr = stats.pearsonr(xv_c[okc], yv_c[okc])
                r_rho, _ = stats.spearmanr(xv_c[okc], yv_c[okc])
                ra_v, pa_v = stats.pearsonr(S2.residualize_cancer_fixed_effects(xv_c[okc], ca_cp_arr[okc]), S2.residualize_cancer_fixed_effects(yv_c[okc], ca_cp_arr[okc]))
                if okc_all.sum() >= 30:
                    rr_a, pr_a = stats.pearsonr(xv_c[okc_all], yv_c[okc_all])
                    ra_a, pa_a = stats.pearsonr(S2.residualize_cancer_fixed_effects(xv_c[okc_all], ca_cp_arr[okc_all]), S2.residualize_cancer_fixed_effects(yv_c[okc_all], ca_cp_arr[okc_all]))
                else:
                    rr_a = pr_a = ra_a = pa_a = np.nan
                s3i_rows.append({
                    "cohort": "CPTAC_HeldOut_NonFIT", "cptac_split_scope": "HeldOut_NonFIT",
                    "genomic_instability_metric": f_nm_c,
                    "method_category": m_cat_c, "kinase_or_pathway": m_nm_c, "n_tumors": int(okc.sum()),
                    "pancancer_pearson_r": round(float(rr), 4), "pancancer_spearman_rho": round(float(r_rho), 4),
                    "pancancer_p": float(pr), "lineage_adj_pearson_r": round(float(ra_v), 4), "lineage_adj_p": float(pa_v),
                    "full_cptac_incl_fit_n_tumors": int(okc_all.sum()),
                    "full_cptac_incl_fit_pearson_r": round(float(rr_a), 4) if math.isfinite(rr_a) else np.nan,
                    "full_cptac_incl_fit_p": float(pr_a) if math.isfinite(pr_a) else np.nan,
                    "full_cptac_incl_fit_lineage_adj_r": round(float(ra_a), 4) if math.isfinite(ra_a) else np.nan,
                    "full_cptac_incl_fit_lineage_adj_p": float(pa_a) if math.isfinite(pa_a) else np.nan,
                })

    df_s3i = pd.DataFrame(s3i_rows)
    add_bh_fdr_columns(df_s3i, "pancancer_p", "pancancer_bh_fdr", group_cols=["cohort"])
    add_bh_fdr_columns(df_s3i, "lineage_adj_p", "lineage_adj_bh_fdr", group_cols=["cohort"])
    df_s3i.to_csv(TBL_DIR / "TABLE_S3I_GENOMIC_INSTABILITY_DDR_KINASE_CORRELATIONS.tsv", sep="\t", index=False)

    # =========================================================================
    # PANEL 3: FIG. S3j — KRAS CO-MUTATION SUBTYPES (KRAS+STK11, KRAS+KEAP1, KRAS+TP53 VS KRAS-ONLY)
    #          IN LUAD & COAD/READ (TCGA + CPTAC MS + DEPMAP/GDSC MEK INHIBITOR SENSITIVITY)
    # =========================================================================
    print(f"[{time.time()-t0:.1f}s] === Computing Panel 3: Fig. S3j KRAS Co-Mutation Subtypes & MEKi ===", flush=True)
    s3j_rows = []

    def eval_comut_cohort(
        coh_lbl: str,
        kras_m: np.ndarray,
        stk11_m: np.ndarray,
        keap1_m: np.ndarray,
        tp53_m: np.ndarray,
        seq_m: np.ndarray,
        score_dict: Mapping[str, Tuple[str, np.ndarray]],
        primary_mask: Optional[np.ndarray] = None,
        split_scope: str = "TCGA_External",
    ) -> None:
        pm = np.ones(len(seq_m), dtype=bool) if primary_mask is None else np.asarray(primary_mask, dtype=bool)
        has_secondary = primary_mask is not None

        def _make_contrasts(sm: np.ndarray) -> List[Tuple[str, np.ndarray, np.ndarray]]:
            k_only = sm & kras_m & (~stk11_m) & (~keap1_m) & (~tp53_m)
            k_stk = sm & kras_m & stk11_m
            k_keap = sm & kras_m & keap1_m
            k_tp53 = sm & kras_m & tp53_m & (~stk11_m) & (~keap1_m)
            wt_all = sm & (~kras_m)
            return [
                ("KRAS+STK11 vs KRAS-only", k_stk, k_only),
                ("KRAS+KEAP1 vs KRAS-only", k_keap, k_only),
                ("KRAS+TP53 vs KRAS-only", k_tp53, k_only),
                ("KRAS+STK11 vs KRAS+TP53", k_stk, k_tp53),
                ("PosCtrl: All KRAS-Mut vs KRAS-WT", sm & kras_m, wt_all),
            ]

        cons_p = _make_contrasts(seq_m & pm)
        cons_s = _make_contrasts(seq_m) if has_secondary else [(c, None, None) for c, _, _ in cons_p]
        min_n_p = 3 if has_secondary else 4
        for (c_nm, ma_p, mb_p), (_, ma_s, mb_s) in zip(cons_p, cons_s):
            ok_p = (ma_p.sum() >= min_n_p) and (mb_p.sum() >= min_n_p)
            ok_s = has_secondary and (ma_s is not None) and (mb_s is not None) and (ma_s.sum() >= 4) and (mb_s.sum() >= 4)
            if not ok_p and not ok_s:
                continue
            for m_nm, (m_cat, s_vec) in score_dict.items():
                if ok_p:
                    d_v, p_v, p_mw = S2.cohens_d_and_p(s_vec[ma_p], s_vec[mb_p])
                else:
                    d_v = p_v = p_mw = np.nan
                if ok_s:
                    d_s, p_s, p_mw_s = S2.cohens_d_and_p(s_vec[ma_s], s_vec[mb_s])
                else:
                    d_s = p_s = p_mw_s = np.nan
                if math.isfinite(d_v) or math.isfinite(d_s):
                    s3j_rows.append({
                        "cohort": coh_lbl,
                        "cptac_split_scope": split_scope,
                        "contrast": c_nm,
                        "method_category": m_cat,
                        "readout_or_axis": m_nm,
                        "n_group_A": int(ma_p.sum()),
                        "n_group_B": int(mb_p.sum()),
                        "cohens_d": round(float(d_v), 4) if math.isfinite(d_v) else np.nan,
                        "welch_p": float(p_v) if math.isfinite(p_v) else np.nan,
                        "mannwhitney_p": float(p_mw) if math.isfinite(p_mw) else np.nan,
                        "full_cptac_incl_fit_n_group_A": int(ma_s.sum()) if (has_secondary and ma_s is not None) else np.nan,
                        "full_cptac_incl_fit_n_group_B": int(mb_s.sum()) if (has_secondary and mb_s is not None) else np.nan,
                        "full_cptac_incl_fit_cohens_d": round(float(d_s), 4) if math.isfinite(d_s) else np.nan,
                        "full_cptac_incl_fit_welch_p": float(p_s) if math.isfinite(p_s) else np.nan,
                        "full_cptac_incl_fit_mannwhitney_p": float(p_mw_s) if math.isfinite(p_mw_s) else np.nan,
                    })

    # TCGA LUAD & TCGA COAD/READ
    t_kras = np.array([tcga_mut_cnt[(b, "KRAS")] > 0 for b in b15_arr])
    t_stk = np.array([tcga_mut_cnt[(b, "STK11")] > 0 or gistic_by_gene.get("STK11", {}).get(b, 0) <= -2 for b in b15_arr])
    t_keap = np.array([tcga_mut_cnt[(b, "KEAP1")] > 0 for b in b15_arr])
    t_tp53 = np.array([tcga_mut_cnt[(b, "TP53")] > 0 for b in b15_arr])
    t_seq = np.array([b in tcga_seq_b15 for b in b15_arr])

    j_mapk_u = [kin_u_idx[k] for k in ["RAF1", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1"]]
    j_ampk_u = [kin_u_idx["PRKAA1"], kin_u_idx["PRKAA2"]]

    tcga_s3j_scores = {
        "AMPK (PRKAA1/2) Pred-Phospho KSEA": ("PredPhospho_KSEA_Primary", np.nanmean(tcga_ksea_yt[:, j_ampk_u], axis=1)),
        "AMPK Canonical Substrates Pred Site Phospho (Y_total)": ("PredSite_Phospho_Primary", tcga_tsg_yt["STK11_targets"]),
        "Immune T-Cell LCK Pred-Phospho KSEA": ("PredPhospho_KSEA_Primary", tcga_ksea_yt[:, kin_u_idx["LCK"]]),
        "Immune LCK/STAT1/ZAP70 Pred Site Phospho (Y_total)": ("PredSite_Phospho_Primary", tcga_tsg_yt["IMMUNE_targets"]),
        "MAPK (RAF-MEK-ERK) Pred-Phospho KSEA": ("PredPhospho_KSEA_Primary", np.nanmean(tcga_ksea_yt[:, j_mapk_u], axis=1)),
        "Substrate-mRNA KSEA: AMPK (PRKAA1/2)": ("RNA_Pathway_Baseline", np.nanmean(tcga_sub_mrna_ksea[:, j_ampk_u], axis=1)),
        "Substrate-mRNA KSEA: Immune LCK": ("RNA_Pathway_Baseline", tcga_sub_mrna_ksea[:, kin_u_idx["LCK"]]),
        "Substrate-mRNA KSEA: MAPK": ("RNA_Pathway_Baseline", np.nanmean(tcga_sub_mrna_ksea[:, j_mapk_u], axis=1)),
        "ssGSEA: KEGG AMPK Signaling": ("RNA_Pathway_Baseline", tcga_ssg["KEGG_AMPK"]),
        "ssGSEA: Hallmark IFNg Immune": ("RNA_Pathway_Baseline", tcga_ssg["Hallmark_IFNg"]),
        "PROGENy: MAPK Pathway (MLM)": ("RNA_Pathway_Baseline", tcga_pmlm[:, prog_idx["MAPK"]]),
        "NegCtrl: Permuted AMPK Pred-Phospho KSEA": ("Negative_Control", np.random.default_rng(77).permutation(np.nanmean(tcga_ksea_yt[:, j_ampk_u], axis=1))),
    }
    for c_tag, c_flt in [("TCGA_LUAD", ca_tcga_arr == "LUAD"), ("TCGA_COAD_READ", np.isin(ca_tcga_arr, ["COAD", "READ"]))]:
        eval_comut_cohort(
            c_tag, t_kras[c_flt], t_stk[c_flt], t_keap[c_flt], t_tp53[c_flt], t_seq[c_flt],
            {k: (cat, v[c_flt]) for k, (cat, v) in tcga_s3j_scores.items()},
            primary_mask=None, split_scope="TCGA_External",
        )

    # CPTAC LUAD & COAD Paired MS Validation for S3j (primary strictly HeldOut_NonFIT; full CPTAC only in secondary labeled columns)
    c_kras = np.array([cp_mut_cnt[(d, "KRAS")] > 0 for d in cp_donors_arr])
    c_stk = np.array([cp_mut_cnt[(d, "STK11")] > 0 for d in cp_donors_arr])
    c_keap = np.array([cp_mut_cnt[(d, "KEAP1")] > 0 for d in cp_donors_arr])
    c_tp53 = np.array([cp_mut_cnt[(d, "TP53")] > 0 for d in cp_donors_arr])
    c_seq = np.array([d in cp_seq_donors for d in cp_donors_arr])
    cp_s3j_scores = {
        "Measured MS KSEA: AMPK (PRKAA1/2)": ("Measured_MS_Positive_Benchmark", np.nanmean(cp_ksea_ms[:, j_ampk_u], axis=1)),
        "AMPK (PRKAA1/2) Pred-Phospho KSEA": ("PredPhospho_KSEA_Primary", np.nanmean(cp_ksea_yt[:, j_ampk_u], axis=1)),
        "Measured MS KSEA: Immune LCK": ("Measured_MS_Positive_Benchmark", cp_ksea_ms[:, kin_u_idx["LCK"]]),
        "Immune T-Cell LCK Pred-Phospho KSEA": ("PredPhospho_KSEA_Primary", cp_ksea_yt[:, kin_u_idx["LCK"]]),
        "Measured MS KSEA: MAPK (RAF-MEK-ERK)": ("Measured_MS_Positive_Benchmark", np.nanmean(cp_ksea_ms[:, j_mapk_u], axis=1)),
        "MAPK (RAF-MEK-ERK) Pred-Phospho KSEA": ("PredPhospho_KSEA_Primary", np.nanmean(cp_ksea_yt[:, j_mapk_u], axis=1)),
        "Substrate-mRNA KSEA: AMPK (PRKAA1/2)": ("RNA_Pathway_Baseline", np.nanmean(cp_sub_mrna_ksea[:, j_ampk_u], axis=1)),
        "PROGENy: MAPK Pathway (MLM)": ("RNA_Pathway_Baseline", cp_pmlm[:, prog_idx["MAPK"]]),
    }
    for c_tag_cp, c_flt_cp in [("CPTAC_LUAD_HeldOut_NonFIT", ca_cp_arr == "LUAD"), ("CPTAC_COAD_HeldOut_NonFIT", np.isin(ca_cp_arr, ["COAD", "CRC"]))]:
        eval_comut_cohort(
            c_tag_cp, c_kras[c_flt_cp], c_stk[c_flt_cp], c_keap[c_flt_cp], c_tp53[c_flt_cp], c_seq[c_flt_cp],
            {k: (cat, v[c_flt_cp]) for k, (cat, v) in cp_s3j_scores.items()},
            primary_mask=nf_mask[c_flt_cp], split_scope="HeldOut_NonFIT",
        )
    df_s3j = pd.DataFrame(s3j_rows)
    add_bh_fdr_columns(df_s3j, "welch_p", "welch_bh_fdr", group_cols=["cohort"], global_col="welch_bh_fdr_all_pairs")
    add_bh_fdr_columns(df_s3j, "mannwhitney_p", "mannwhitney_bh_fdr", group_cols=["cohort"])
    add_bh_fdr_columns(df_s3j, "full_cptac_incl_fit_welch_p", "full_cptac_incl_fit_welch_bh_fdr", group_cols=["cohort"])
    df_s3j["bh_fdr"] = df_s3j["welch_bh_fdr"]
    df_s3j.to_csv(TBL_DIR / "TABLE_S3J_KRAS_COMUTATION_SIGNALING_AND_MS.tsv", sep="\t", index=False)

    # DepMap 26Q1 (Lung + Bowel) x GDSC1/2 MEK Inhibitor Sensitivity (`Trametinib, Selumetinib, PD0325901, Refametinib`)
    dm_ach, dm_yt_list, dm_lin = [], [], []
    for coh_dm, lin_nm in [("DepMap26Q1.Lung", "Lung"), ("DepMap26Q1.Bowel", "Bowel")]:
        with h5py.File(ROOT / f"01_data/03_results/atlas_v2/bulk/{coh_dm}/Y_total.h5", "r") as hf:
            sids_dm = [x.decode().split("|")[0].strip() for x in hf["sample_ids"][:]]
            dm_ach.extend(sids_dm)
            dm_lin.extend([lin_nm] * len(sids_dm))
            dm_yt_list.append(hf["Y_total"][:].astype(np.float32))
    dm_Y = np.vstack(dm_yt_list)
    dm_ksea = ksea_from_edges(dm_Y, four_libs["OmniPath"], uniq_kin_hgnc, min_edges=5)
    dm_ach_map = {a: i for i, a in enumerate(dm_ach)}

    # Load DepMap RNA cache for PROGENy/ssGSEA/5-Fold Ridge on exact same Lung+Bowel cell lines!
    dm_rna_npz = dict(np.load(ROOT / "experiments/bulk/scp2000_release/depmap_wt_rescreen/results_p24full3s_20261128/depmap_1707_v1_rna_cache.npz", allow_pickle=True))
    dm_r_ids = [str(x).split("|")[0].strip() for x in dm_rna_npz["common_ids"]]
    dm_r_map = {a: i for i, a in enumerate(dm_r_ids)}
    dm_rz = np.zeros((len(dm_ach), len(vocab)), dtype=np.float32)
    for i, a in enumerate(dm_ach):
        if a in dm_r_map:
            dm_rz[i] = np.nan_to_num(dm_rna_npz["R_mat"][dm_r_map[a]].astype(np.float32), nan=0.0)
    dm_mat_g, _, _ = FPB.prepare_gene_expression_matrix(dm_rz, vocab)
    dm_pmlm, _, _ = FPB.compute_progeny_numpy(dm_mat_g, g_idx, ref_pw_dir / "progeny_human_full.tsv")
    dm_ssg = S2.compute_named_ssgsea_sets(dm_mat_g, g_idx, {"KRAS_UP": hm_json.get("KRAS Signaling Up", []), "AMPK": kg_json.get("AMPK signaling pathway", [])})
    dm_sub_ksea = ksea_from_edges(build_sub_mrna_site_mat(dm_mat_g), four_libs["OmniPath"], uniq_kin_hgnc, min_edges=5)

    cb_dir = ROOT / "01_data/functional_genomics/raw/ccle_broad_2025_cbioportal/extracted/ccle_broad_2025"
    dm_s_cb = pd.read_csv(cb_dir / "data_clinical_sample.txt", sep="\t", comment="#")
    s2ach_cb = {str(r["SAMPLE_ID"]).strip(): str(r["DEPMAP_ID"]).strip() for _, r in dm_s_cb.dropna(subset=["SAMPLE_ID", "DEPMAP_ID"]).iterrows()}
    dm_m_cb = pd.read_csv(cb_dir / "data_mutations.txt", sep="\t", comment="#", usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"], low_memory=False)
    dm_m_cb = dm_m_cb[dm_m_cb["Variant_Classification"].isin(NONSYN_CLASSES) & dm_m_cb["Hugo_Symbol"].isin(["KRAS", "STK11", "KEAP1", "TP53"])]
    dm_gset: Dict[str, Set[str]] = defaultdict(set)
    for _, r in dm_m_cb.iterrows():
        ach_v = s2ach_cb.get(str(r["Tumor_Sample_Barcode"]).strip())
        if ach_v in dm_ach_map:
            dm_gset[str(r["Hugo_Symbol"]).upper()].add(ach_v)

    dm_meta = pd.read_csv(ROOT / "01_data/functional_genomics/raw/depmap_26q1/Model.csv").drop_duplicates("ModelID").set_index("ModelID")
    norm_cl = lambda x: "".join(ch for ch in str(x).upper() if ch.isalnum())
    cl_map = {norm_cl(v): mid for fld in ("CellLineName", "StrippedCellLineName", "CCLEName") for mid, v in dm_meta[fld].dropna().items()}

    mek_rows = []
    comut_mek_rows = []
    for ds_nm, fn_g in [("GDSC2", "GDSC2_fitted_dose_response_24Jul22.csv"), ("GDSC1", "GDSC1_fitted_dose_response_24Jul22.csv")]:
        gdf = pd.read_csv(ROOT / f"01_data/drug_response/raw/gdsc/{fn_g}")
        gdf["mid"] = gdf["CELL_LINE_NAME"].map(lambda n: cl_map.get(norm_cl(n)))
        gdf["dc"] = gdf["DRUG_NAME"].astype(str).str.lower().str.strip()
        sub_g = gdf[gdf["dc"].isin(["trametinib", "selumetinib", "pd0325901", "refametinib", "olaparib"]) & gdf["mid"].isin(dm_ach_map)].dropna(subset=["LN_IC50"])
        for dc, grp in sub_g.groupby("dc"):
            pot = -grp.groupby("mid")["LN_IC50"].mean()  # higher = more sensitive (-ln IC50)
            mids = [m for m in pot.index if m in dm_r_map]
            if len(mids) < 25:
                continue
            r_idx = np.array([dm_ach_map[m] for m in mids], dtype=int)
            lin_arr = np.array([dm_lin[i_r] for i_r in r_idx], dtype=str)
            yv = pot.loc[mids].to_numpy(float)
            kr_m = np.array([m in dm_gset["KRAS"] for m in mids])
            st_m = np.array([m in dm_gset["STK11"] for m in mids])
            kp_m = np.array([m in dm_gset["KEAP1"] for m in mids])
            tp_m = np.array([m in dm_gset["TP53"] for m in mids])

            # 1) PosCtrl: KRAS-mut vs KRAS-WT potency; Co-mut subtype potency contrasts across Lung+Bowel, Lung, and Bowel
            is_neg_drug = (dc == "olaparib")
            drug_lbl = f"NegCtrl_{dc}" if is_neg_drug else dc
            d_pos, p_pos, _ = S2.cohens_d_and_p(yv[kr_m], yv[~kr_m])
            k_only_d = kr_m & (~st_m) & (~kp_m) & (~tp_m)
            k_tp53_pure = kr_m & tp_m & (~st_m) & (~kp_m)
            d_stk_tp, p_stk_tp, _ = S2.cohens_d_and_p(yv[kr_m & (st_m | kp_m)], yv[k_tp53_pure])

            for lin_scope, lin_m in [
                ("Lung_and_Bowel", np.ones(len(mids), dtype=bool)),
                ("Lung", lin_arr == "Lung"),
                ("Bowel", lin_arr == "Bowel"),
            ]:
                for con_lbl, ma_c, mb_c in [
                    ("PosCtrl: KRAS-Mut vs KRAS-WT", lin_m & kr_m, lin_m & (~kr_m)),
                    ("KRAS+STK11 vs KRAS-only", lin_m & kr_m & st_m, lin_m & k_only_d),
                    ("KRAS+KEAP1 vs KRAS-only", lin_m & kr_m & kp_m, lin_m & k_only_d),
                    ("KRAS+TP53 vs KRAS-only", lin_m & k_tp53_pure, lin_m & k_only_d),
                    ("KRAS+STK11 vs KRAS+TP53", lin_m & kr_m & st_m, lin_m & k_tp53_pure),
                    ("KRAS+STK11_or_KEAP1 vs KRAS+TP53", lin_m & kr_m & (st_m | kp_m), lin_m & k_tp53_pure),
                ]:
                    if ma_c.sum() < 3 or mb_c.sum() < 3:
                        continue
                    d_pot, p_w_pot, p_mw_pot = S2.cohens_d_and_p(yv[ma_c], yv[mb_c])
                    if math.isfinite(d_pot):
                        comut_mek_rows.append({
                            "dataset": ds_nm,
                            "lineage_scope": lin_scope,
                            "drug": drug_lbl,
                            "contrast": con_lbl,
                            "n_group_A": int(ma_c.sum()),
                            "n_group_B": int(mb_c.sum()),
                            "mean_potency_A": round(float(np.nanmean(yv[ma_c])), 4),
                            "mean_potency_B": round(float(np.nanmean(yv[mb_c])), 4),
                            "cohens_d_potency": round(float(d_pot), 4),
                            "welch_p": float(p_w_pot),
                            "mannwhitney_p": float(p_mw_pot),
                        })

            # 2) Within KRAS-mutant models: correlate MAPK Pred-Phospho KSEA with MEKi potency vs RNA baselines + 5-Fold CV Ridge
            kr_i = np.flatnonzero(kr_m)
            if len(kr_i) >= 18:
                yk = yv[kr_i]
                rk = r_idx[kr_i]
                kf5 = KFold(n_splits=5, shuffle=True, random_state=20261201)
                oof_r_dm = np.zeros(len(kr_i), dtype=float)
                X_dm = dm_mat_g[rk] / math.sqrt(dm_mat_g.shape[1])
                for tr_i, te_i in kf5.split(X_dm):
                    oof_r_dm[te_i] = RidgeCV(alphas=np.logspace(-1, 3, 8)).fit(X_dm[tr_i], yk[tr_i]).predict(X_dm[te_i])

                v2_mapk_dm = np.nanmean(dm_ksea[rk][:, j_mapk_u], axis=1)
                subm_mapk_dm = np.nanmean(dm_sub_ksea[rk][:, j_mapk_u], axis=1)
                prog_mapk_dm = dm_pmlm[rk, prog_idx["MAPK"]]
                ssg_kras_dm = dm_ssg["KRAS_UP"][rk]

                for m_cat_d, m_lbl_d, sc_d in [
                    ("PredPhospho_KSEA_Primary", "MAPK Pred-Phospho KSEA", v2_mapk_dm),
                    ("RNA_Pathway_Baseline", "PROGENy MAPK Pathway (MLM)", prog_mapk_dm),
                    ("RNA_Pathway_Baseline", "ssGSEA Hallmark KRAS_UP", ssg_kras_dm),
                    ("RNA_Pathway_Baseline", "Substrate-mRNA KSEA: MAPK", subm_mapk_dm),
                    ("FullRNA_5FoldCV_Ridge", "Full-Transcriptome 5-Fold CV Ridge", oof_r_dm),
                ]:
                    ok_d = np.isfinite(sc_d)
                    if ok_d.sum() >= 15:
                        rp_d, pp_d = stats.pearsonr(sc_d[ok_d], yk[ok_d])
                        rs_d, ps_d = stats.spearmanr(sc_d[ok_d], yk[ok_d])
                        auc_d = float(roc_auc_score((yk[ok_d] >= np.median(yk[ok_d])).astype(int), sc_d[ok_d]))
                        mek_rows.append({
                            "dataset": ds_nm,
                            "drug": drug_lbl,
                            "n_total_models": len(mids),
                            "n_kras_mut_models": int(ok_d.sum()),
                            "posctrl_KRASmut_vs_WT_d": round(float(d_pos), 4),
                            "posctrl_KRASmut_vs_WT_p": float(p_pos),
                            "comut_STK11_KEAP1_vs_TP53_d": round(float(d_stk_tp), 4) if math.isfinite(d_stk_tp) else np.nan,
                            "comut_STK11_KEAP1_vs_TP53_p": float(p_stk_tp) if math.isfinite(p_stk_tp) else np.nan,
                            "method_category": "Negative_Control_Drug" if is_neg_drug else m_cat_d,
                            "method": m_lbl_d,
                            "within_KRASmut_pearson_r_potency": round(float(rp_d), 4),
                            "within_KRASmut_spearman_rho_potency": round(float(rs_d), 4),
                            "within_KRASmut_p": float(pp_d),
                            "within_KRASmut_median_potency_auroc": round(auc_d, 4),
                        })
    df_mek = pd.DataFrame(mek_rows)
    add_bh_fdr_columns(df_mek, "within_KRASmut_p", "within_KRASmut_bh_fdr", group_cols=["dataset"], global_col="within_KRASmut_bh_fdr_all_pairs")
    if len(df_mek):
        uniq_dd = df_mek[["dataset", "drug", "posctrl_KRASmut_vs_WT_p", "comut_STK11_KEAP1_vs_TP53_p"]].drop_duplicates(["dataset", "drug"]).reset_index(drop=True)
        add_bh_fdr_columns(uniq_dd, "posctrl_KRASmut_vs_WT_p", "posctrl_KRASmut_vs_WT_bh_fdr", group_cols=["dataset"])
        add_bh_fdr_columns(uniq_dd, "comut_STK11_KEAP1_vs_TP53_p", "comut_STK11_KEAP1_vs_TP53_bh_fdr", group_cols=["dataset"])
        df_mek = df_mek.merge(uniq_dd[["dataset", "drug", "posctrl_KRASmut_vs_WT_bh_fdr", "comut_STK11_KEAP1_vs_TP53_bh_fdr"]], on=["dataset", "drug"], how="left")
    df_mek.to_csv(TBL_DIR / "TABLE_S3J_DEPMAP_GDSC_MEKI_SENSITIVITY.tsv", sep="\t", index=False)

    df_comut_mek = pd.DataFrame(comut_mek_rows)
    add_bh_fdr_columns(df_comut_mek, "welch_p", "welch_bh_fdr", group_cols=["dataset", "lineage_scope"], global_col="welch_bh_fdr_all_pairs")
    add_bh_fdr_columns(df_comut_mek, "mannwhitney_p", "mannwhitney_bh_fdr", group_cols=["dataset", "lineage_scope"], global_col="mannwhitney_bh_fdr_all_pairs")
    df_comut_mek["bh_fdr"] = df_comut_mek["welch_bh_fdr"]
    df_comut_mek.to_csv(TBL_DIR / "TABLE_S3J_COMUT_SUBTYPE_MEKI_POTENCY.tsv", sep="\t", index=False)
    print("  [S3j MEKi Summary]\n", df_mek[df_mek["dataset"] == "GDSC2"][["drug", "method", "n_kras_mut_models", "posctrl_KRASmut_vs_WT_d", "within_KRASmut_pearson_r_potency", "within_KRASmut_bh_fdr", "within_KRASmut_median_potency_auroc"]].to_string(index=False), flush=True)
    print("  [S3j CoMut Subtype MEKi Potency (GDSC2 Lung_and_Bowel)]\n", df_comut_mek[(df_comut_mek["dataset"] == "GDSC2") & (df_comut_mek["lineage_scope"] == "Lung_and_Bowel")][["drug", "contrast", "n_group_A", "n_group_B", "cohens_d_potency", "welch_p", "welch_bh_fdr"]].to_string(index=False), flush=True)

    # =========================================================================
    # PANEL 4: FIG. S12c — FOUR KINASE–SUBSTRATE ANNOTATION LIBRARIES BENCHMARK
    #          (PhosphoSitePlus, SIGNOR, OmniPath, Cantley Motif Atlas) VS CPTAC MEASURED MS
    # =========================================================================
    print(f"[{time.time()-t0:.1f}s] === Computing Panel 4: Fig. S12c Four Substrate Libraries KSEA Benchmark ===", flush=True)
    # Build Measured Parent-Protein site matrix on 33,101 sites (for exact same-library MS Parent-Protein KSEA control!)
    cp_prot_site33 = np.full((len(cp_d["Y_total"]), len(bl_skeys)), np.nan, dtype=np.float32)
    for j_s, g_s in enumerate(bl_psym):
        pc_i = prot_g2col.get(g_s, -1)
        if pc_i >= 0:
            cp_prot_site33[:, j_s] = cp_prot_vals[:, pc_i]

    # Define somatic driver-cancer pairs in CPTAC (both Held-Out NonFIT and All Sequenced) with canonical positive-control effector kinases!
    canonical_driver_effectors = {
        "KRAS": {"RAF1", "BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1"},
        "EGFR": {"EGFR", "MAP2K1", "MAPK1", "MAPK3", "SRC", "AKT1", "STAT3"},
        "BRAF": {"BRAF", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3", "RPS6KA1"},
        "PIK3CA": {"AKT1", "AKT2", "MTOR", "RPS6KB1", "PDPK1", "GSK3B"},
        "PTEN": {"AKT1", "AKT2", "MTOR", "RPS6KB1", "GSK3B"},
        "STK11": {"PRKAA1", "PRKAA2", "MARK1", "MARK2", "MARK3", "NUAK1", "SIK1"},
        "TP53": {"CDK1", "CDK2", "CHEK1", "CHEK2", "AURKA", "AURKB", "PLK1", "TTK"},
        "RB1": {"CDK1", "CDK2", "CHEK1", "PLK1", "AURKA", "AURKB"},
    }

    s12c_bench_rows = []
    s12c_pair_rows = []

    for lib_nm, edge_d in four_libs.items():
        ks_pred_yt = ksea_from_edges(cp_d["Y_total"], edge_d, uniq_kin_hgnc, min_edges=5)
        ks_ms_yt = ksea_from_edges(cp_d["Y_meas"], edge_d, uniq_kin_hgnc, min_edges=5)
        ks_prot_ms = ksea_from_edges(cp_prot_site33, edge_d, uniq_kin_hgnc, min_edges=5)
        ks_sub_mrna = ksea_from_edges(cp_sub_sn, edge_d, uniq_kin_hgnc, min_edges=5)

        # Also build randomly rewired substrate-edge Negative Control with identical degree per kinase!
        rng_rew = np.random.default_rng(20261201)
        rew_edges = {k: rng_rew.choice(len(bl_skeys), size=len(v), replace=False) for k, v in edge_d.items()}
        ks_rew_neg = ksea_from_edges(cp_d["Y_total"], rew_edges, uniq_kin_hgnc, min_edges=5)

        scope_summaries: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for scope_nm, scope_m in [
            ("CPTAC_HeldOut_NonFIT1268", nf_mask & c_seq),
            ("CPTAC_AllSequenced_InclFIT_Secondary", c_seq),
        ]:
            d_pred_all, d_ms_all, d_prot_all, d_mrna_all, d_neg_all, is_canon = [], [], [], [], [], []
            for ca_x in sorted(np.unique(ca_cp_arr[scope_m])):
                if ca_x == "UNK":
                    continue
                mca_x = scope_m & (ca_cp_arr == ca_x)
                if mca_x.sum() < 20:
                    continue
                for drv_g, eff_set in canonical_driver_effectors.items():
                    alt_x = np.array([cp_mut_cnt[(d, drv_g)] > 0 for d in cp_donors_arr])[mca_x]
                    wt_x = ~alt_x
                    if alt_x.sum() < 5 or wt_x.sum() < 8:
                        continue
                    idx_x = np.flatnonzero(mca_x)
                    ia_x, iw_x = idx_x[alt_x], idx_x[wt_x]
                    cov_cols = np.asarray([j for j, ks in enumerate(uniq_kin_hgnc) if ks in edge_d], dtype=np.int64)
                    def _vec_d(mat2d):
                        a, b = mat2d[ia_x][:, cov_cols], mat2d[iw_x][:, cov_cols]
                        fa, fb = np.isfinite(a), np.isfinite(b)
                        na, nb = fa.sum(axis=0), fb.sum(axis=0)
                        ok = (na >= 4) & (nb >= 6)
                        out_d = np.full(len(cov_cols), np.nan, dtype=np.float64)
                        if not ok.any():
                            return out_d
                        aa, bb = np.where(fa[:, ok], a[:, ok], 0.0), np.where(fb[:, ok], b[:, ok], 0.0)
                        ma = aa.sum(axis=0) / na[ok]
                        mb = bb.sum(axis=0) / nb[ok]
                        va = np.where(fa[:, ok], (a[:, ok] - ma) ** 2, 0.0).sum(axis=0)
                        vb = np.where(fb[:, ok], (b[:, ok] - mb) ** 2, 0.0).sum(axis=0)
                        sp = np.sqrt((va + vb) / np.maximum(na[ok] + nb[ok] - 2, 1))
                        gd = sp > 1e-8
                        tmp = np.full(ok.sum(), np.nan)
                        tmp[gd] = (ma[gd] - mb[gd]) / sp[gd]
                        out_d[ok] = tmp
                        return out_d
                    v_dms, v_dpr, v_dpt, v_dmr, v_dng = _vec_d(ks_ms_yt), _vec_d(ks_pred_yt), _vec_d(ks_prot_ms), _vec_d(ks_sub_mrna), _vec_d(ks_rew_neg)
                    fin_5 = np.isfinite(v_dms) & np.isfinite(v_dpr) & np.isfinite(v_dpt) & np.isfinite(v_dmr) & np.isfinite(v_dng)
                    for loc_i in np.flatnonzero(fin_5):
                        k_sym = uniq_kin_hgnc[int(cov_cols[loc_i])]
                        dms, dpr, dpt, dmr, dng = float(v_dms[loc_i]), float(v_dpr[loc_i]), float(v_dpt[loc_i]), float(v_dmr[loc_i]), float(v_dng[loc_i])
                        d_ms_all.append(dms); d_pred_all.append(dpr)
                        d_prot_all.append(dpt); d_mrna_all.append(dmr); d_neg_all.append(dng)
                        canon_flag = k_sym in eff_set
                        is_canon.append(canon_flag)
                        if scope_nm == "CPTAC_HeldOut_NonFIT1268" and canon_flag:
                            s12c_pair_rows.append({
                                "cptac_split_scope": "HeldOut_NonFIT",
                                "library": lib_nm, "cancer_type": ca_x, "driver_gene": drv_g, "effector_kinase": k_sym,
                                "n_mut": int(alt_x.sum()), "n_wt": int(wt_x.sum()),
                                "d_Measured_MS_KSEA": round(dms, 4),
                                "d_PredPhospho_KSEA": round(dpr, 4),
                                "d_MS_ParentProt_KSEA": round(dpt, 4),
                                "d_Substrate_mRNA_KSEA": round(dmr, 4),
                            })

            va_ms = np.asarray(d_ms_all); va_pr = np.asarray(d_pred_all)
            va_pt = np.asarray(d_prot_all); va_mr = np.asarray(d_mrna_all); va_ng = np.asarray(d_neg_all)
            c_m = np.asarray(is_canon, dtype=bool)
            for sub_lbl, sm in [("All_Driver_Kinase_Pairs", np.ones(len(va_ms), dtype=bool)), ("PosCtrl_Canonical_Pathway_Effectors", c_m)]:
                if sm.sum() < 10:
                    continue
                r_pr, p_pr = stats.pearsonr(va_pr[sm], va_ms[sm])
                rho_pr, _ = stats.spearmanr(va_pr[sm], va_ms[sm])
                r_pt, p_pt = stats.pearsonr(va_pt[sm], va_ms[sm])
                r_mr, p_mr = stats.pearsonr(va_mr[sm], va_ms[sm])
                r_ng, p_ng = stats.pearsonr(va_ng[sm], va_ms[sm])
                str_m = sm & (np.abs(va_ms) >= 0.4)
                dir_pr = 100.0 * float(np.mean(np.sign(va_pr[str_m]) == np.sign(va_ms[str_m]))) if str_m.sum() >= 5 else np.nan
                dir_mr = 100.0 * float(np.mean(np.sign(va_mr[str_m]) == np.sign(va_ms[str_m]))) if str_m.sum() >= 5 else np.nan
                scope_summaries[(scope_nm, sub_lbl)] = {
                    "n_pairs": int(sm.sum()),
                    "r_pr": round(float(r_pr), 4),
                    "rho_pr": round(float(rho_pr), 4),
                    "p_pr": float(p_pr),
                    "r_pt": round(float(r_pt), 4),
                    "p_pt": float(p_pt),
                    "r_mr": round(float(r_mr), 4),
                    "p_mr": float(p_mr),
                    "r_ng": round(float(r_ng), 4),
                    "dir_pr": round(dir_pr, 1) if math.isfinite(dir_pr) else np.nan,
                    "dir_mr": round(dir_mr, 1) if math.isfinite(dir_mr) else np.nan,
                }

        # Emit strictly HeldOut_NonFIT as primary rows; full CPTAC (including FIT_Train) reported ONLY in secondary labeled columns
        for sub_lbl in ("All_Driver_Kinase_Pairs", "PosCtrl_Canonical_Pathway_Effectors"):
            pri = scope_summaries.get(("CPTAC_HeldOut_NonFIT1268", sub_lbl))
            if pri is None:
                continue
            sec = scope_summaries.get(("CPTAC_AllSequenced_InclFIT_Secondary", sub_lbl), {})
            s12c_bench_rows.append({
                "cptac_scope": "CPTAC_HeldOut_NonFIT1268",
                "cptac_split_scope": "HeldOut_NonFIT",
                "evaluation_set": sub_lbl,
                "substrate_library": lib_nm,
                "n_covered_kinases_422": int(df_lib_cov.loc[df_lib_cov["library"] == lib_nm, "n_kinases_ge5_edges_in_422"].iloc[0]),
                "n_evaluated_driver_kinase_pairs": pri["n_pairs"],
                "r_PredPhospho_KSEA_vs_MS": pri["r_pr"],
                "spearman_PredPhospho_KSEA_vs_MS": pri["rho_pr"],
                "p_PredPhospho_KSEA_vs_MS": pri["p_pr"],
                "r_MS_ParentProtein_KSEA_vs_MS": pri["r_pt"],
                "p_MS_ParentProtein_KSEA_vs_MS": pri["p_pt"],
                "r_Substrate_mRNA_KSEA_vs_MS": pri["r_mr"],
                "p_Substrate_mRNA_KSEA_vs_MS": pri["p_mr"],
                "r_NegCtrl_RewiredEdges_vs_MS": pri["r_ng"],
                "dir_concordance_strongMS_PredPhospho_pct": pri["dir_pr"],
                "dir_concordance_strongMS_SubmRNA_pct": pri["dir_mr"],
                "full_cptac_incl_fit_n_evaluated_pairs": sec.get("n_pairs", np.nan),
                "full_cptac_incl_fit_r_PredPhospho_KSEA_vs_MS": sec.get("r_pr", np.nan),
                "full_cptac_incl_fit_spearman_PredPhospho_KSEA_vs_MS": sec.get("rho_pr", np.nan),
                "full_cptac_incl_fit_p_PredPhospho_KSEA_vs_MS": sec.get("p_pr", np.nan),
                "full_cptac_incl_fit_r_MS_ParentProtein_KSEA_vs_MS": sec.get("r_pt", np.nan),
                "full_cptac_incl_fit_r_Substrate_mRNA_KSEA_vs_MS": sec.get("r_mr", np.nan),
                "full_cptac_incl_fit_r_NegCtrl_RewiredEdges_vs_MS": sec.get("r_ng", np.nan),
                "full_cptac_incl_fit_dir_concordance_strongMS_PredPhospho_pct": sec.get("dir_pr", np.nan),
            })

    df_s12c = pd.DataFrame(s12c_bench_rows)
    add_bh_fdr_columns(df_s12c, "p_PredPhospho_KSEA_vs_MS", "p_PredPhospho_KSEA_vs_MS_bh_fdr", group_cols=["evaluation_set"])
    df_s12c.to_csv(TBL_DIR / "TABLE_S12C_FOUR_SUBSTRATE_LIBRARIES_KSEA_BENCHMARK.tsv", sep="\t", index=False)
    pd.DataFrame(s12c_pair_rows).to_csv(TBL_DIR / "TABLE_S12C_PER_DRIVER_CANCER_PAIRS.tsv", sep="\t", index=False)
    print("  [S12c Summary]\n", df_s12c[df_s12c["cptac_scope"] == "CPTAC_HeldOut_NonFIT1268"][["evaluation_set", "substrate_library", "n_covered_kinases_422", "n_evaluated_driver_kinase_pairs", "r_PredPhospho_KSEA_vs_MS", "r_MS_ParentProtein_KSEA_vs_MS", "r_Substrate_mRNA_KSEA_vs_MS", "r_NegCtrl_RewiredEdges_vs_MS"]].to_string(index=False), flush=True)

    # =========================================================================
    # PANEL 5: FIG. S12f — TUMOR SUPPRESSOR BIALLELIC INACTIVATION VS MONOALLELIC VS WT
    #          (PTEN, RB1, STK11, NF1, TSC1/TSC2) IN TCGA (n=8,895) & CPTAC PAIRED MS
    # =========================================================================
    print(f"[{time.time()-t0:.1f}s] === Computing Panel 5: Fig. S12f TSG Biallelic vs Monoallelic Gradient ===", flush=True)
    tsg_specs = [
        ("PTEN", ["PTEN"], "PTEN_targets", ["AKT1", "AKT2", "MTOR", "RPS6KB1"], +1.0, "PI3K", "Hallmark_PI3K_AKT_MTOR"),
        ("RB1", ["RB1"], "RB1_targets", ["CDK1", "CDK2"], +1.0, "EGFR", "Hallmark_G2M_CHECKPOINT"),
        ("STK11", ["STK11"], "STK11_targets", ["PRKAA1", "PRKAA2"], -1.0, "p53", "KEGG_AMPK"),
        ("NF1", ["NF1"], "NF1_targets", ["RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3"], +1.0, "MAPK", "Hallmark_KRAS_UP"),
        ("TSC1_TSC2", ["TSC1", "TSC2"], "TSC12_targets", ["MTOR", "RPS6KB1"], +1.0, "PI3K", "Hallmark_MTORC1"),
    ]

    s12f_rows = []
    elig_tcga_tsg = np.array([(b in tcga_seq_b15) and (b in gistic_b15_set) for b in b15_arr], dtype=bool)

    for tsg_lbl, g_list, targ_key, eff_kins, exp_sign, prog_nm, ssg_nm in tsg_specs:
        # 1) TCGA 3-tier allelic dosage: 0=WT, 1=Monoallelic (single mut + diploid OR WT + shallow del -1), 2=Biallelic (mut + LOH del<=-1, homdel -2, or >=2 hits)
        tier_t = np.full(len(df_tcga), -1, dtype=int)
        for i_r, b in enumerate(b15_arr):
            if not elig_tcga_tsg[i_r]:
                continue
            mc = sum(tcga_mut_cnt[(b, g)] for g in g_list)
            min_cn = min(gistic_by_gene.get(g, {}).get(b, 0) for g in g_list)
            if min_cn <= -2 or (mc >= 1 and min_cn <= -1) or mc >= 2:
                tier_t[i_r] = 2  # Biallelic inactivation
            elif mc == 1 or min_cn == -1:
                tier_t[i_r] = 1  # Monoallelic (heterozygous mut or hemizygous loss)
            else:
                tier_t[i_r] = 0  # Diploid WT

        k_cols_u = [kin_u_idx[k] for k in eff_kins]
        tcga_readouts_12f = [
            ("PredSite_Phospho_Primary", f"Predicted Target Site Phosphorylation (Y_total: {targ_key})", S2.residualize_cancer_fixed_effects(tcga_tsg_yt[targ_key], ca_tcga_arr)),
            ("PredPhospho_KSEA_Primary", f"Predicted-Phospho KSEA ({'/'.join(eff_kins)})", S2.residualize_cancer_fixed_effects(np.nanmean(tcga_ksea_yt[:, k_cols_u], axis=1), ca_tcga_arr)),
            ("RNA_Pathway_Baseline", f"Substrate-mRNA KSEA ({'/'.join(eff_kins)})", S2.residualize_cancer_fixed_effects(np.nanmean(tcga_sub_mrna_ksea[:, k_cols_u], axis=1), ca_tcga_arr)),
            ("RNA_Pathway_Baseline", f"ssGSEA ({ssg_nm})", S2.residualize_cancer_fixed_effects(tcga_ssg[ssg_nm], ca_tcga_arr)),
            ("RNA_Pathway_Baseline", f"PROGENy ({prog_nm})", S2.residualize_cancer_fixed_effects(tcga_pmlm[:, prog_idx[prog_nm]], ca_tcga_arr)),
            ("Negative_Control", "NegCtrl: Label-Permuted Allelic Dosage", np.random.default_rng(1201).permutation(S2.residualize_cancer_fixed_effects(tcga_tsg_yt[targ_key], ca_tcga_arr))),
        ]
        m0, m1, m2 = (tier_t == 0), (tier_t == 1), (tier_t == 2)
        for m_cat_f, m_nm_f, sv_f in tcga_readouts_12f:
            ok_t = (tier_t >= 0) & np.isfinite(sv_f)
            d_bi_wt, p_bi_wt, _ = S2.cohens_d_and_p(sv_f[m2], sv_f[m0])
            d_mo_wt, p_mo_wt, _ = S2.cohens_d_and_p(sv_f[m1], sv_f[m0])
            d_bi_mo, p_bi_mo, _ = S2.cohens_d_and_p(sv_f[m2], sv_f[m1])
            rho_tr, p_tr = stats.spearmanr(tier_t[ok_t], exp_sign * sv_f[ok_t])
            s12f_rows.append({
                "cohort": "TCGA_PanCancer_LineageAdj",
                "cptac_split_scope": "TCGA_External",
                "tsg": tsg_lbl,
                "expected_direction": "UP (+)" if exp_sign > 0 else "DOWN (-)",
                "method_category": m_cat_f,
                "readout": m_nm_f,
                "n_WT": int((m0 & np.isfinite(sv_f)).sum()),
                "n_Monoallelic": int((m1 & np.isfinite(sv_f)).sum()),
                "n_Biallelic": int((m2 & np.isfinite(sv_f)).sum()),
                "mean_WT": round(float(np.nanmean(sv_f[m0])), 4),
                "mean_Monoallelic": round(float(np.nanmean(sv_f[m1])), 4),
                "mean_Biallelic": round(float(np.nanmean(sv_f[m2])), 4),
                "d_Monoallelic_vs_WT": round(float(d_mo_wt), 4),
                "p_Monoallelic_vs_WT": float(p_mo_wt),
                "d_Biallelic_vs_WT": round(float(d_bi_wt), 4),
                "p_Biallelic_vs_WT": float(p_bi_wt),
                "d_Biallelic_vs_Monoallelic": round(float(d_bi_mo), 4),
                "p_Biallelic_vs_Monoallelic": float(p_bi_mo),
                "monotonic_dosage_spearman_rho": round(float(rho_tr), 4),
                "monotonic_dosage_p": float(p_tr),
                "full_cptac_incl_fit_n_WT": np.nan,
                "full_cptac_incl_fit_n_Monoallelic": np.nan,
                "full_cptac_incl_fit_n_Biallelic": np.nan,
                "full_cptac_incl_fit_d_Monoallelic_vs_WT": np.nan,
                "full_cptac_incl_fit_p_Monoallelic_vs_WT": np.nan,
                "full_cptac_incl_fit_d_Biallelic_vs_WT": np.nan,
                "full_cptac_incl_fit_p_Biallelic_vs_WT": np.nan,
                "full_cptac_incl_fit_d_Biallelic_vs_Monoallelic": np.nan,
                "full_cptac_incl_fit_p_Biallelic_vs_Monoallelic": np.nan,
                "full_cptac_incl_fit_monotonic_dosage_spearman_rho": np.nan,
                "full_cptac_incl_fit_monotonic_dosage_p": np.nan,
            })

        # 2) CPTAC Paired MS Gold Standard: primary strictly HeldOut_NonFIT (excluding FIT_Train);
        #    full CPTAC (including FIT_Train) reported ONLY in secondary labeled columns.
        tier_cp_all = np.full(len(cp_donors_arr), -1, dtype=int)
        for i_c, dn in enumerate(cp_donors_arr):
            if not c_seq[i_c]:
                continue
            mc = sum(cp_mut_cnt[(dn, g)] for g in g_list)
            mvaf = max([cp_max_vaf[(dn, g)] for g in g_list] + [0.0])
            cn_vals = []
            for g in g_list:
                gv = cp_gistic_by_gene.get(g, np.full(len(cp_donors_arr), np.nan))[i_c]
                if np.isfinite(gv):
                    cn_vals.append(int(round(float(gv))))
                else:
                    lv = cp_cnvlog2_by_gene.get(g, np.full(len(cp_donors_arr), np.nan))[i_c]
                    if np.isfinite(lv):
                        cn_vals.append(-2 if lv <= -0.9 else (-1 if lv <= -0.3 else 0))
                    else:
                        cn_vals.append(0)
            min_cn_c = min(cn_vals) if cn_vals else 0
            tsg_prot_low = any((prot_g2col.get(g, -1) >= 0 and np.isfinite(cp_prot_vals[i_c, prot_g2col[g]]) and cp_prot_vals[i_c, prot_g2col[g]] <= -1.5) for g in g_list)
            if min_cn_c <= -2 or mc >= 2 or (mc >= 1 and (mvaf >= 0.48 or min_cn_c <= -1 or tsg_prot_low)):
                tier_cp_all[i_c] = 2  # Biallelic (mutation + LOH high VAF / deletion / >=2 hits)
            elif mc == 1 or min_cn_c == -1:
                tier_cp_all[i_c] = 1  # Monoallelic (low-VAF heterozygous single hit)
            else:
                tier_cp_all[i_c] = 0  # WT

        tier_cp_ho = np.where(nf_mask, tier_cp_all, -1)
        mc0_h, mc1_h, mc2_h = (tier_cp_ho == 0), (tier_cp_ho == 1), (tier_cp_ho == 2)
        mc0_a, mc1_a, mc2_a = (tier_cp_all == 0), (tier_cp_all == 1), (tier_cp_all == 2)

        if ((mc1_h.sum() >= 3) and (mc2_h.sum() >= 3)) or ((mc1_a.sum() >= 3) and (mc2_a.sum() >= 3)):
            t_genes_c = tsg_target_genes[targ_key]
            t_s33_mask = np.isin(bl_psym, t_genes_c)

            def _resid_on_mask(raw_v: np.ndarray, msk: np.ndarray) -> np.ndarray:
                out_r = np.full(len(raw_v), np.nan, dtype=np.float64)
                out_r[msk] = S2.residualize_cancer_fixed_effects(raw_v[msk], ca_cp_arr[msk])
                return out_r

            raw_cp_readouts = [
                ("Measured_MS_Positive_Benchmark", "Measured Raw MS Target Site Phosphorylation (Y_meas)", np.nanmean(cp_d["Y_meas"][:, t_s33_mask], axis=1)),
                ("Measured_MS_Positive_Benchmark", f"Measured MS KSEA ({'/'.join(eff_kins)})", np.nanmean(cp_ksea_ms[:, k_cols_u], axis=1)),
                ("Measured_MS_ParentProtein_Control", "Measured MS Target Parent Protein Abundance", np.nanmean(cp_prot_site33[:, t_s33_mask], axis=1)),
                ("PredSite_Phospho_Primary", "Predicted Target Site Phosphorylation (Y_total)", np.nanmean(cp_d["Y_total"][:, t_s33_mask], axis=1)),
                ("PredPhospho_KSEA_Primary", f"Predicted-Phospho KSEA ({'/'.join(eff_kins)})", np.nanmean(cp_ksea_yt[:, k_cols_u], axis=1)),
                ("RNA_Pathway_Baseline", f"Substrate-mRNA KSEA ({'/'.join(eff_kins)})", np.nanmean(cp_sub_mrna_ksea[:, k_cols_u], axis=1)),
            ]

            for m_cat_c, m_nm_c, raw_c in raw_cp_readouts:
                # Residualize strictly within HeldOut_NonFIT for primary evaluation (zero FIT_Train leakage)
                sv_h = _resid_on_mask(raw_c, nf_mask)
                sv_a = S2.residualize_cancer_fixed_effects(raw_c, ca_cp_arr)

                ok_h = (tier_cp_ho >= 0) & np.isfinite(sv_h)
                ok_a = (tier_cp_all >= 0) & np.isfinite(sv_a)
                has_h = ((mc0_h & ok_h).sum() >= 3) and ((mc1_h & ok_h).sum() >= 3) and ((mc2_h & ok_h).sum() >= 3)
                has_a = ((mc0_a & ok_a).sum() >= 3) and ((mc1_a & ok_a).sum() >= 3) and ((mc2_a & ok_a).sum() >= 3)
                if not has_h and not has_a:
                    continue

                if has_h:
                    d_bw, p_bw, _ = S2.cohens_d_and_p(sv_h[mc2_h], sv_h[mc0_h])
                    d_mw, p_mw_v, _ = S2.cohens_d_and_p(sv_h[mc1_h], sv_h[mc0_h])
                    d_bm, p_bm, _ = S2.cohens_d_and_p(sv_h[mc2_h], sv_h[mc1_h])
                    rho_c, pt_c = stats.spearmanr(tier_cp_ho[ok_h], exp_sign * sv_h[ok_h])
                    mu0_h = round(float(np.nanmean(sv_h[mc0_h])), 4)
                    mu1_h = round(float(np.nanmean(sv_h[mc1_h])), 4)
                    mu2_h = round(float(np.nanmean(sv_h[mc2_h])), 4)
                else:
                    d_bw = p_bw = d_mw = p_mw_v = d_bm = p_bm = rho_c = pt_c = np.nan
                    mu0_h = mu1_h = mu2_h = np.nan

                if has_a:
                    d_bw_a, p_bw_a, _ = S2.cohens_d_and_p(sv_a[mc2_a], sv_a[mc0_a])
                    d_mw_a, p_mw_a, _ = S2.cohens_d_and_p(sv_a[mc1_a], sv_a[mc0_a])
                    d_bm_a, p_bm_a, _ = S2.cohens_d_and_p(sv_a[mc2_a], sv_a[mc1_a])
                    rho_a, pt_a = stats.spearmanr(tier_cp_all[ok_a], exp_sign * sv_a[ok_a])
                else:
                    d_bw_a = p_bw_a = d_mw_a = p_mw_a = d_bm_a = p_bm_a = rho_a = pt_a = np.nan

                s12f_rows.append({
                    "cohort": "CPTAC_HeldOut_NonFIT_PairedMS_LineageAdj",
                    "cptac_split_scope": "HeldOut_NonFIT",
                    "tsg": tsg_lbl,
                    "expected_direction": "UP (+)" if exp_sign > 0 else "DOWN (-)",
                    "method_category": m_cat_c,
                    "readout": m_nm_c,
                    "n_WT": int((mc0_h & ok_h).sum()),
                    "n_Monoallelic": int((mc1_h & ok_h).sum()),
                    "n_Biallelic": int((mc2_h & ok_h).sum()),
                    "mean_WT": mu0_h,
                    "mean_Monoallelic": mu1_h,
                    "mean_Biallelic": mu2_h,
                    "d_Monoallelic_vs_WT": round(float(d_mw), 4) if math.isfinite(d_mw) else np.nan,
                    "p_Monoallelic_vs_WT": float(p_mw_v) if math.isfinite(p_mw_v) else np.nan,
                    "d_Biallelic_vs_WT": round(float(d_bw), 4) if math.isfinite(d_bw) else np.nan,
                    "p_Biallelic_vs_WT": float(p_bw) if math.isfinite(p_bw) else np.nan,
                    "d_Biallelic_vs_Monoallelic": round(float(d_bm), 4) if math.isfinite(d_bm) else np.nan,
                    "p_Biallelic_vs_Monoallelic": float(p_bm) if math.isfinite(p_bm) else np.nan,
                    "monotonic_dosage_spearman_rho": round(float(rho_c), 4) if math.isfinite(rho_c) else np.nan,
                    "monotonic_dosage_p": float(pt_c) if math.isfinite(pt_c) else np.nan,
                    "full_cptac_incl_fit_n_WT": int((mc0_a & ok_a).sum()),
                    "full_cptac_incl_fit_n_Monoallelic": int((mc1_a & ok_a).sum()),
                    "full_cptac_incl_fit_n_Biallelic": int((mc2_a & ok_a).sum()),
                    "full_cptac_incl_fit_d_Monoallelic_vs_WT": round(float(d_mw_a), 4) if math.isfinite(d_mw_a) else np.nan,
                    "full_cptac_incl_fit_p_Monoallelic_vs_WT": float(p_mw_a) if math.isfinite(p_mw_a) else np.nan,
                    "full_cptac_incl_fit_d_Biallelic_vs_WT": round(float(d_bw_a), 4) if math.isfinite(d_bw_a) else np.nan,
                    "full_cptac_incl_fit_p_Biallelic_vs_WT": float(p_bw_a) if math.isfinite(p_bw_a) else np.nan,
                    "full_cptac_incl_fit_d_Biallelic_vs_Monoallelic": round(float(d_bm_a), 4) if math.isfinite(d_bm_a) else np.nan,
                    "full_cptac_incl_fit_p_Biallelic_vs_Monoallelic": float(p_bm_a) if math.isfinite(p_bm_a) else np.nan,
                    "full_cptac_incl_fit_monotonic_dosage_spearman_rho": round(float(rho_a), 4) if math.isfinite(rho_a) else np.nan,
                    "full_cptac_incl_fit_monotonic_dosage_p": float(pt_a) if math.isfinite(pt_a) else np.nan,
                })

    df_s12f = pd.DataFrame(s12f_rows)
    add_bh_fdr_columns(df_s12f, "p_Monoallelic_vs_WT", "p_Monoallelic_vs_WT_bh_fdr", group_cols=["cohort"])
    add_bh_fdr_columns(df_s12f, "p_Biallelic_vs_WT", "p_Biallelic_vs_WT_bh_fdr", group_cols=["cohort"])
    add_bh_fdr_columns(df_s12f, "p_Biallelic_vs_Monoallelic", "p_Biallelic_vs_Monoallelic_bh_fdr", group_cols=["cohort"])
    add_bh_fdr_columns(df_s12f, "monotonic_dosage_p", "monotonic_dosage_bh_fdr", group_cols=["cohort"])
    df_s12f.to_csv(TBL_DIR / "TABLE_S12F_TSG_BIALLELIC_VS_MONOALLELIC_GRADIENT.tsv", sep="\t", index=False)
    print("  [S12f Summary]\n", df_s12f[df_s12f["method_category"].isin(["Measured_MS_Positive_Benchmark", "PredSite_Phospho_Primary", "PredPhospho_KSEA_Primary", "RNA_Pathway_Baseline"])][["cohort", "tsg", "readout", "n_Monoallelic", "n_Biallelic", "d_Monoallelic_vs_WT", "d_Biallelic_vs_WT", "d_Biallelic_vs_Monoallelic", "monotonic_dosage_p"]].to_string(index=False), flush=True)

    # Audit zero K_direct / P_pathway across all generated tables!
    for p_tsv in sorted(TBL_DIR.glob("*.tsv")):
        assert not re.findall(r"K_direct|KDIR|P_pathway|ppath", p_tsv.read_text(encoding="utf-8")), f"Forbidden string in {p_tsv}"
    print(f"[{time.time()-t0:.1f}s] ALL 5 CHAPTER 3 SUPPLEMENTARY PANELS (S3g, S3i, S3j, S12c, S12f) COMPLETE & VERIFIED ZERO K_direct/P_pathway!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
