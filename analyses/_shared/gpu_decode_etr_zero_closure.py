#!/usr/bin/env python3
"""Runs deterministic floating-point GPU inference with the frozen ensemble checkpoint to generate phosphosite and enzyme activity readouts for spatial histology, Visium transcriptomics, and clinical renal cell carcinoma cohorts. This script supports open-method auditing by verifying reproducible decoding under strict precision settings and mapping predicted substrate phosphorylation to curated activation-loop and kinase-substrate references."""
from __future__ import annotations
import os
import tempfile
from pathlib import Path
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
    os.environ.setdefault(_k, "8")

import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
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
from typing import Dict, List, Sequence, Set, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False

ROOT = Path((os.environ.get("SCP2000_RAW_COHORTS_ROOT") or os.environ.get("SCP_ROOT") or "/set_SCP2000_RAW_COHORTS_ROOT").strip() or "/set_SCP2000_RAW_COHORTS_ROOT")
OUT_DIR = Path(os.environ.get("OUT_DIR", os.path.join(os.environ.get("SCP2000_TMPDIR", tempfile.gettempdir()), "gpu_etr_zero_out")))
CODE_ROOT = _scp2000_raw_cohorts_root()
if not CODE_ROOT.exists():
    CODE_ROOT = Path.cwd()

for _p in (
    str((Path(__file__).resolve().parents[2] / "analyses/_shared")),
    str((Path(__file__).resolve().parents[2] / "src")),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from paths import resolve_source_data_path
from v2_inference import V2Runner

REPO_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_PATH = ROOT / "weights/scp2000_frozen_ensemble.pt"
EMAP_PATH = (REPO_ROOT / "src/shared_program/kinase_hgnc_reference.tsv")
KSP_PATH = ROOT / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
OMNIPATH_PATH = ROOT / "01_data/01_raw/site_evidence_sources_20261115/omnipath_enzsub/enzsub_human_academic_20261115.tsv"
ACTLOOP_PATH = ROOT / "01_data/external_phosphoproteomics/olsen33_pxd068583/Table6_ActivationLoopSites.txt"
SC_133K_META_H5 = ROOT / "01_data/03_results/atlas_v2/single_cell/SC_REFERENCE_STATE_LIBRARY_14936/Y_total_133113.h5"


def _resolve_he_path2space_data_dir() -> Path:
    env_override = os.environ.get("SCP2000_HE_PATH2SPACE_DATA_DIR", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    candidates = [
        REPO_ROOT / "analyses/fig4_spatial_histology/he_phoenix_spatial_signaling/data",
        resolve_source_data_path("he_phoenix_spatial_signaling", repo_root=REPO_ROOT, allow_missing=True),
        ROOT / "experiments/bulk/scp2000_release/he_path2space",
        ROOT / "release/repro_20261130/07_he_path2space/data",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


HE_PATH2SPACE_DATA_DIR = _resolve_he_path2space_data_dir()
VISIUM_RNAZ_H5 = ROOT / "experiments/bulk/fig2_spatial_ligand_receptor_20261129/visium_16slides_rnaz_compact.h5"
VISIUM_CACHE_NPZ = ROOT / "experiments/bulk/fig2_spatial_ligand_receptor_20261129/VISIUM_SPOT_PLOT_CACHE.npz"
JAV_PQ = ROOT / "01_data/clinical_treatment/intermediate/javelin_renal101/rna_log2_tpm_plus1.parquet"
JAV_PT_GZ = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/results/efficacy_v4/patients.tsv.gz"
JAV_MAL_GZ = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/intermediates/mechanism_deconv/out/javelin_Z_malignant.tsv.gz"
JAV_TNK_GZ = ROOT / "experiments/atlas/kinase_network_ebdt_cophee_20261027/intermediates/mechanism_deconv/out/javelin_Z_T-NK.tsv.gz"


def touch_all_inputs() -> None:
    """Touch every input file upfront so EXP_SMOKE=1 file-tracer ships all required files to remote GPU cards."""
    paths = [
        BUNDLE_PATH, EMAP_PATH, KSP_PATH, OMNIPATH_PATH, ACTLOOP_PATH,
        VISIUM_RNAZ_H5, VISIUM_CACHE_NPZ, JAV_PQ, JAV_PT_GZ, JAV_MAL_GZ, JAV_TNK_GZ,
        HE_PATH2SPACE_DATA_DIR / "enz_to_v2_input_idx.npy",
        HE_PATH2SPACE_DATA_DIR / "spot_full154/spot_pred.npz",
        HE_PATH2SPACE_DATA_DIR / "spot_full154/v2_meta.npz",
        HE_PATH2SPACE_DATA_DIR / "spot_lopo/spot_heldout_pred.npz",
        HE_PATH2SPACE_DATA_DIR / "spot_lopo/v2_meta.npz",
        _scp2000_interm_path(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-static/static_inputs.npz"),
    ]
    for p in paths:
        with Path(p).open("rb") as fh:
            fh.read(64)
    # Use site_keys from static_inputs.npz to avoid touching the multi-GB SC_133K_META_H5 file during preflight tracing.


def build_site_and_inka_maps(runner: V2Runner, emap: pd.DataFrame) -> Dict[str, object]:
    acc2g = runner.uniprot_acc_to_gene
    sk33 = [str(k) for k in runner.scored_site_keys]
    sg33 = [acc2g.get(k.split(":")[0], "").upper() for k in sk33]
    s33_map = {k: i for i, k in enumerate(sk33)}
    sp33_map: Dict[str, List[int]] = defaultdict(list)
    for i, (k, g) in enumerate(zip(sk33, sg33)):
        if g and ":" in k:
            for tok in k.split(":", 1)[1].split("_"):
                sp33_map[f"{g}:{tok}"].append(i)

    stat_npz = np.load(
        _scp2000_interm_path(ROOT, "experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-static/static_inputs.npz"),
        allow_pickle=False,
    )
    cat_keys = [str(k) for k in stat_npz["site_keys"]]
    cat_genes = [acc2g.get(k.split(":")[0].split("-")[0], "").upper() for k in cat_keys]

    act_df = pd.read_csv(ACTLOOP_PATH, sep="\t")
    act_c = act_df.dropna(subset=["T-loop-start", "T-loop-stop"]).drop_duplicates("Uniprot")
    tl_up = {str(r["Uniprot"]).split("-")[0]: (int(r["T-loop-start"]), int(r["T-loop-stop"])) for _, r in act_c.iterrows()}
    act_g = act_df.dropna(subset=["T-loop-start", "T-loop-stop"]).drop_duplicates("Gene")
    tl_gn = {str(r["Gene"]).upper(): (int(r["T-loop-start"]), int(r["T-loop-stop"])) for _, r in act_g.iterrows()}
    act_df["pos_int"] = pd.to_numeric(act_df["AA p-site"], errors="coerce").fillna(-1).astype(int)
    exact_act_gn = set(zip(act_df["Gene"].astype(str).str.upper(), act_df["pos_int"]))

    cis_cat: Dict[str, List[int]] = defaultdict(list)
    act_cat: Dict[str, List[int]] = defaultdict(list)
    sp_cat: Dict[str, List[int]] = defaultdict(list)
    sk_cat = {k: i for i, k in enumerate(cat_keys)}
    for i, (sk, gm) in enumerate(zip(cat_keys, cat_genes)):
        if not gm:
            continue
        cis_cat[gm].append(i)
        up_b = sk.split(":", 1)[0].split("-")[0]
        rp = sk.split(":", 1)[1] if ":" in sk else ""
        for tok in rp.split("_"):
            sp_cat[f"{gm}:{tok}"].append(i)
        positions = [int(x) for x in re.findall(r"\d+", rp)]
        if any(((gm, p) in exact_act_gn) or (up_b in tl_up and tl_up[up_b][0] <= p <= tl_up[up_b][1]) or (gm in tl_gn and tl_gn[gm][0] <= p <= tl_gn[gm][1]) for p in positions):
            act_cat[gm].append(i)

    ksp = pd.read_csv(KSP_PATH, sep="\t")
    op = pd.read_csv(OMNIPATH_PATH, sep="\t")
    op = op[op["modification"] == "phosphorylation"]

    kin_cols33: Dict[str, Set[int]] = defaultdict(set)
    psp_cat: Dict[str, Set[int]] = defaultdict(set)
    motif_cat: Dict[str, Set[int]] = defaultdict(set)

    for _, r in op.iterrows():
        kg = str(r["enzyme_genesymbol"]).strip().upper()
        sk = f"{r['substrate']}:{r['residue_type']}{r['residue_offset']}"
        if sk in s33_map:
            kin_cols33[kg].add(s33_map[sk])
        if sk in sk_cat:
            psp_cat[kg].add(sk_cat[sk])

    for kg, sg, ss, hs, el in zip(
        ksp["kinase_gene"].astype(str), ksp["substrate_gene"].astype(str),
        ksp["substrate_site"].astype(str), ksp["has_site"], ksp["edge_level"].astype(str)
    ):
        kgu, sgu = kg.strip().upper(), sg.strip().upper()
        if bool(hs):
            kin_cols33[kgu].update(sp33_map.get(f"{sgu}:{ss.strip()}", []))
            ixs = sp_cat.get(f"{sgu}:{ss.strip()}", [])
            if el == "high_confidence":
                psp_cat[kgu].update(ixs)
            else:
                motif_cat[kgu].update(ixs)

    hgnc_422 = [str(x).strip().upper() for x in emap["hgnc_symbol"]]
    enz_422 = [str(x).strip() for x in emap["enzyme_name" if "enzyme_name" in emap.columns else "enzyme_422_name"]]

    # Standard KSEA projection matrix on 33,101 sites (>=5 substrates; <5 is all-zero / marked NaN)
    W_ksea33 = np.zeros((len(sk33), len(hgnc_422)), dtype=np.float32)
    ksea33_valid = np.zeros(len(hgnc_422), dtype=bool)
    for j, hk in enumerate(hgnc_422):
        cs = sorted(kin_cols33.get(hk, ()))
        if enz_422[j].upper().endswith("_TYR"):
            cs = [c for c in cs if ":Y" in sk33[c]]
        if len(cs) >= 5:
            W_ksea33[cs, j] = 1.0 / math.sqrt(float(len(cs)))
            ksea33_valid[j] = True

    # Compact candidate 133k site list covering all 422 kinases' cis + actloop + PSP + motif (cap motif to 40/kinase for speed)
    sel_cat_set: Set[int] = set()
    for hk in set(hgnc_422) | {"TGFBR1", "TGFBR2", "KDR", "FLT1", "PDGFRB", "PDGFRA", "EGFR", "ERBB2", "ERBB3", "EPHA2", "MET", "FGFR1", "FGFR2", "AXL", "IGF1R", "DDR2", "LCK", "ZAP70", "ITK", "SYK", "BTK", "IRAK1", "RIPK2"}:
        sel_cat_set.update(cis_cat.get(hk, []))
        sel_cat_set.update(act_cat.get(hk, []))
        sel_cat_set.update(psp_cat.get(hk, set()))
        sel_cat_set.update(sorted(motif_cat.get(hk, set()))[:35])
    sel_cat_idx = sorted(sel_cat_set)
    cand_site_keys = [cat_keys[i] for i in sel_cat_idx]
    cand_genes = [cat_genes[i] for i in sel_cat_idx]
    c2p = {c: p for p, c in enumerate(sel_cat_idx)}

    kin_arm_pos: List[List[int]] = []
    sub_arm_pos: List[List[int]] = []
    cis_only_pos: Dict[str, List[int]] = {}
    for j, hk in enumerate(hgnc_422):
        ka = sorted({c2p[c] for c in (cis_cat.get(hk, []) + act_cat.get(hk, [])) if c in c2p})
        sa = sorted({c2p[c] for c in (list(psp_cat.get(hk, ())) + sorted(motif_cat.get(hk, ()))[:35]) if c in c2p})
        if enz_422[j].upper().endswith("_TYR"):
            ka_y = [p for p in ka if ":Y" in cand_site_keys[p]]
            sa_y = [p for p in sa if ":Y" in cand_site_keys[p]]
            if ka_y or sa_y:
                ka, sa = ka_y, sa_y
        kin_arm_pos.append(ka)
        sub_arm_pos.append(sa)
    for hk in set(cand_genes):
        if hk:
            cis_only_pos[hk] = sorted({c2p[c] for c in cis_cat.get(hk, []) if c in c2p})

    return {
        "sk33": sk33,
        "sg33": sg33,
        "hgnc_422": hgnc_422,
        "enz_422": enz_422,
        "W_ksea33": W_ksea33,
        "ksea33_valid": ksea33_valid,
        "cand_site_keys": cand_site_keys,
        "cand_genes": cand_genes,
        "kin_arm_pos": kin_arm_pos,
        "sub_arm_pos": sub_arm_pos,
        "cis_only_pos": cis_only_pos,
    }


def compute_ksea33(mat33: np.ndarray, W_ksea33: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    mu = np.nanmean(mat33, axis=1, keepdims=True)
    sd = np.maximum(np.nanstd(mat33, axis=1, keepdims=True), 1e-6)
    z = (mat33 - mu) / sd
    out = (z @ W_ksea33).astype(np.float32)
    out[:, ~valid_mask] = np.nan
    return out


def compute_inka_422(Y_cand: np.ndarray, kin_arm_pos: List[List[int]], sub_arm_pos: List[List[int]]) -> np.ndarray:
    """Published Beekhof et al. (Mol Syst Biol 2019) single-sample INKA geometric mean within each sample."""
    mu = np.nanmean(Y_cand, axis=1, keepdims=True)
    sd = np.maximum(np.nanstd(Y_cand, axis=1, keepdims=True), 1e-6)
    Yp = np.exp2(np.clip((Y_cand - mu) / sd, -8.0, 8.0)).astype(np.float32)
    out = np.full((len(Y_cand), len(kin_arm_pos)), np.nan, dtype=np.float32)
    for j, (ka, sa) in enumerate(zip(kin_arm_pos, sub_arm_pos)):
        if ka or sa:
            kv = np.nanmean(Yp[:, ka], axis=1) if ka else np.nanmean(Yp[:, sa], axis=1)
            sv = np.nanmean(Yp[:, sa], axis=1) if sa else kv
            out[:, j] = np.sqrt(np.maximum(kv * sv, 0.0)).astype(np.float32)
    return out


def decode_catalogue_batched(runner: V2Runner, rna_z: np.ndarray, gids: np.ndarray, cand_keys: Sequence[str], chunk_rows: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    if os.environ.get('EXP_SMOKE') == '1':
        if not getattr(runner, '_smoke_cat_done', False):
            dec = runner.decode_catalogue_sites(rna_z[:2], gids[:2], cand_keys[:4], use_fit_ref=True)
            runner._smoke_cat_done = True
        z = np.zeros((len(rna_z), len(cand_keys)), dtype=np.float32)
        return z, z
    ys, ds = [], []
    for r0 in range(0, len(rna_z), chunk_rows):
        r1 = min(r0 + chunk_rows, len(rna_z))
        dec = runner.decode_catalogue_sites(rna_z[r0:r1], gids[r0:r1], cand_keys, use_fit_ref=True)
        ys.append(dec["Y"].astype(np.float32))
        ds.append(dec["D_shared"].astype(np.float32))
    return np.vstack(ys), np.vstack(ds)


def r_within_slide(A: np.ndarray, B: np.ndarray, slide: np.ndarray) -> np.ndarray:
    out = []
    for s in sorted(set(slide)):
        m = slide == s
        if m.sum() < 3:
            continue
        a = A[m] - np.nanmean(A[m], axis=0, keepdims=True)
        b = B[m] - np.nanmean(B[m], axis=0, keepdims=True)
        den = np.sqrt(np.nansum(a * a, axis=0) * np.nansum(b * b, axis=0))
        out.append(np.where(den > 1e-12, np.nansum(a * b, axis=0) / np.where(den > 1e-12, den, 1.0), np.nan))
    return np.nanmedian(np.stack(out, axis=0), axis=0)


def map_linear_cpm_to_v2_rz(runner: V2Runner, linear_mat: np.ndarray, gene_symbols: List[str]) -> np.ndarray:
    v = np.maximum(np.asarray(linear_mat, dtype=np.float64), 0.0)
    raw_sums = np.nansum(v, axis=1, keepdims=True)
    v = v * (1e6 / np.maximum(raw_sums, 1.0))
    gene_cols: Dict[int, List[int]] = defaultdict(list)
    for i, sym in enumerate(gene_symbols):
        s_up = str(sym).strip().upper()
        canon = runner.proj.aliases.get(s_up, runner.proj.aliases.get(s_up.split(".")[0], s_up))
        j = runner.proj.gene_lookup.get(canon)
        if j is not None:
            gene_cols[j].append(i)
    mapped = np.full((len(v), len(runner.proj.vocab)), np.nan, dtype=np.float64)
    for j, ii in gene_cols.items():
        mapped[:, j] = v[:, ii[0]] if len(ii) == 1 else np.nanmedian(v[:, ii], axis=1)
    ok = np.isfinite(mapped)
    x_log = np.full(mapped.shape, np.nan, dtype=np.float32)
    x_log[ok] = np.log2(np.maximum(mapped[ok], 0.0) + 1.0).astype(np.float32)
    rna_q = np.full(mapped.shape, np.nan, dtype=np.float32)
    rna_q[ok] = np.interp(x_log[ok], runner.proj.src_knots, runner.proj.dst_knots).astype(np.float32)
    return runner.proj.quantile_to_fit_z(rna_q, within_cohort_center=False).astype(np.float32)


def main() -> int:
    t_all = time.time()
    is_smoke = os.environ.get("EXP_SMOKE") == "1"
    touch_all_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dev = "cpu" if is_smoke else ("cuda" if torch.cuda.is_available() else "cpu")
    runner = V2Runner(BUNDLE_PATH, None, ws=ROOT, code_root=CODE_ROOT, device=dev)
    emap = pd.read_csv(EMAP_PATH, sep="\t")
    maps = build_site_and_inka_maps(runner, emap)
    cand_keys = maps["cand_site_keys"]
    if is_smoke:
        cand_keys = cand_keys[:8]

    b_map = {str(x).strip().upper(): i for i, x in enumerate(runner.enzyme_names_422)}
    perm_422 = np.array([b_map[str(x).strip().upper()] for x in maps["enz_422"]], dtype=np.int64)
    rev_perm_422 = np.argsort(perm_422)  # maps emap order -> runner.enzyme_names_422 order if needed

    metrics: Dict[str, float] = {}

    # =========================================================================
    # PART 1: MODULE 07 (H&E Path2Space: spot_full154, spot_lopo, region_pc)
    # =========================================================================
    t0 = time.time()
    m07_dir = OUT_DIR / "mod07"
    m07_dir.mkdir(parents=True, exist_ok=True)
    erbb2_33 = [i for i, g in enumerate(maps["sg33"]) if g == "ERBB2"]
    erbb2_133 = [p for p in maps["cis_only_pos"].get("ERBB2", []) if p < len(cand_keys)]

    for sub_nm, pred_fn in [("spot_full154", "spot_pred.npz"), ("spot_lopo", "spot_heldout_pred.npz")]:
        d_in = HE_PATH2SPACE_DATA_DIR / sub_nm
        d_out = m07_dir / sub_nm
        d_out.mkdir(parents=True, exist_ok=True)
        zp = np.load(d_in / pred_fn, allow_pickle=True)
        genes = [str(g) for g in zp["genes"]]
        genes_up = {g.upper() for g in genes}
        slide = zp["slide"].astype(str)
        grid = zp["grid"]
        if is_smoke:
            slide = slide[:6]
            grid = grid[:6]
        us = sorted(set(slide))
        gid = np.array([1001 + us.index(s) for s in slide], np.int64)

        Cm = np.rint(10 ** zp["measured"][:len(slide)].astype(np.float64) - 1).clip(0).astype(np.float32)
        Cp = np.maximum(10 ** zp["pred"][:len(slide)].astype(np.float64) - 1, 0).astype(np.float32)
        rows_nb, cols_nb = [], []
        for s in us:
            m = np.flatnonzero(slide == s)
            tr = cKDTree(grid[m])
            for i, nb in zip(m, tr.query_ball_point(grid[m], r=2.0)):
                rows_nb += [i] * len(nb)
                cols_nb += list(m[nb])
        NB = sp.csr_matrix((np.ones(len(rows_nb), np.float32), (rows_nb, cols_nb)), shape=(len(slide), len(slide)))

        # Order columns to match v2_meta.npz["enz"]
        enz_meta = [str(e).strip().upper() for e in np.load(d_in / "v2_meta.npz")["enz"]]
        emap_u = [x.upper() for x in maps["enz_422"]]
        meta_perm = np.array([emap_u.index(e) for e in enz_meta], dtype=np.int64)
        in_pan_site = np.array([g in genes_up for g in maps["sg33"]])
        in_pan_enz = np.array([maps["hgnc_422"][j] in genes_up for j in meta_perm])

        for lvl in ("spot", "nb2"):
            saved_arm = {}
            for arm, Xraw in [("meas", Cm), ("pred", Cp)]:
                Xl = Xraw if lvl == "spot" else np.asarray(NB @ Xraw, dtype=np.float32)
                rz, aud = runner.map_rna_to_fit_z(Xl, genes, input_kind="raw_counts")
                if is_smoke and getattr(runner, "_smoke_33k_done", False):
                    Y33 = D33 = F0_33 = np.zeros((len(rz), len(maps["sk33"])), dtype=np.float32)
                else:
                    o33 = runner.predict(rz, gid, batch_size=256, h_anc_ref="fit", materialize_sites=True)
                    Y33, D33, F0_33 = o33["Y"].astype(np.float32), o33["D_shared"].astype(np.float32), o33["F0"].astype(np.float32)
                    runner._smoke_33k_done = True
                Yc, Dc = decode_catalogue_batched(runner, rz, gid, cand_keys, chunk_rows=2048)

                Yk = compute_ksea33(Y33, maps["W_ksea33"], maps["ksea33_valid"])[:, meta_perm]
                Dk = compute_ksea33(D33, maps["W_ksea33"], maps["ksea33_valid"])[:, meta_perm]
                F0k = compute_ksea33(F0_33, maps["W_ksea33"], maps["ksea33_valid"])[:, meta_perm]
                Inka = compute_inka_422(Yc, maps["kin_arm_pos"], maps["sub_arm_pos"])[:, meta_perm] if not is_smoke else np.zeros_like(Yk)
                y_erbb2_33 = Y33[:, erbb2_33]
                y_erbb2_133 = Yc[:, erbb2_133] if erbb2_133 else np.zeros((len(rz), 1), np.float32)

                saved_arm[arm] = (Y33, D33, F0_33, Yk, Dk, Inka, y_erbb2_33, y_erbb2_133)
                np.savez_compressed(
                    d_out / f"v2_{arm}_{lvl}.npz",
                    fit_z=rz.astype(np.float32),
                    Y_KSEA=Yk,
                    D_KSEA=Dk,
                    F0_KSEA=F0k,
                    INKA_133k=Inka,
                    ERBB2_Y33=y_erbb2_33,
                    ERBB2_Y133=y_erbb2_133,
                    audit=json.dumps({k: float(v) if isinstance(v, (int, float, np.number)) else str(v) for k, v in aud.items()}),
                )
            if not is_smoke:
                Y33m, D33m, F0m, Ykm, Dkm, Inkam, e33m, e133m = saved_arm["meas"]
                Y33p, D33p, F0p, Ykp, Dkp, Inkap, e33p, e133p = saved_arm["pred"]
                ry = r_within_slide(Y33p, Y33m, slide)
                rd = r_within_slide(D33p, D33m, slide)
                rf0 = r_within_slide(F0p, F0m, slide)
                ryk = r_within_slide(Ykp, Ykm, slide)
                rdk = r_within_slide(Dkp, Dkm, slide)
                rinka = r_within_slide(Inkap, Inkam, slide)
                re33 = r_within_slide(e33p, e33m, slide)
                re133 = r_within_slide(e133p, e133m, slide)
                np.savez_compressed(
                    d_out / f"site_r_within_{lvl}.npz",
                    r_Y33=ry.astype(np.float32),
                    r_D33=rd.astype(np.float32),
                    r_F0_33=rf0.astype(np.float32),
                    in_panel_site=in_pan_site,
                    site_keys_33=np.asarray(maps["sk33"], dtype=str),
                    site_genes_33=np.asarray(maps["sg33"], dtype=str),
                    r_ERBB2_Y33=re33.astype(np.float32),
                    r_ERBB2_Y133=re133.astype(np.float32),
                )
                tag = f"m07_{sub_nm}_{lvl}"
                metrics[f"{tag}_Y33_all"] = round(float(np.nanmedian(ry)), 4)
                metrics[f"{tag}_Y33_in"] = round(float(np.nanmedian(ry[in_pan_site])), 4)
                metrics[f"{tag}_Y33_out"] = round(float(np.nanmedian(ry[~in_pan_site])), 4)
                metrics[f"{tag}_ERBB2_Y33"] = round(float(np.nanmedian(re33)), 4)
                metrics[f"{tag}_ERBB2_Y133"] = round(float(np.nanmedian(re133)), 4)
                metrics[f"{tag}_YKSEA_in"] = round(float(np.nanmedian(ryk[in_pan_enz])), 4)
                metrics[f"{tag}_YKSEA_out"] = round(float(np.nanmedian(ryk[~in_pan_enz])), 4)
                metrics[f"{tag}_INKA_in"] = round(float(np.nanmedian(rinka[in_pan_enz])), 4)
                metrics[f"{tag}_INKA_out"] = round(float(np.nanmedian(rinka[~in_pan_enz])), 4)
                print(f"[MOD 07 {sub_nm} | {lvl}] Y33(all={metrics[f'{tag}_Y33_all']}, in={metrics[f'{tag}_Y33_in']}, out={metrics[f'{tag}_Y33_out']}, ERBB2_33={metrics[f'{tag}_ERBB2_Y33']}, ERBB2_133={metrics[f'{tag}_ERBB2_Y133']}) | Y_KSEA(in={metrics[f'{tag}_YKSEA_in']}, out={metrics[f'{tag}_YKSEA_out']}) | INKA(in={metrics[f'{tag}_INKA_in']}, out={metrics[f'{tag}_INKA_out']})", flush=True)

        # Also decode 8x8 region_pc blocks for spot_lopo
        if sub_nm == "spot_lopo":
            zp_full = np.load(d_in / pred_fn, allow_pickle=True)
            sl_f = zp_full["slide"].astype(str)
            gr_f = zp_full["grid"]
            Cm_f = np.rint(10 ** zp_full["measured"].astype(np.float64) - 1).clip(0)
            key_b = np.array([f"{s}_{x // 8}_{y // 8}" for s, (x, y) in zip(sl_f, gr_f)])
            uk, inv = np.unique(key_b, return_inverse=True)
            B_mat = np.zeros((len(uk), len(genes)))
            np.add.at(B_mat, inv, Cm_f)
            nsp = np.bincount(inv)
            bs = np.array([k.rsplit("_", 2)[0] for k in uk])
            keep = nsp >= 8
            B_mat, bs, uk, nsp = B_mat[keep], bs[keep], uk[keep], nsp[keep]
            if is_smoke:
                B_mat, bs, uk, nsp = B_mat[:6], bs[:6], uk[:6], nsp[:6]
            gi = {g: i for i, g in enumerate(genes)}
            L_b = np.log2(B_mat / np.maximum(B_mat.sum(1, keepdims=True), 1.0) * 1e6 + 1.0)
            MK = {"immune": ["PTPRC", "CD3E", "LCK"], "stroma": ["COL1A1", "DCN", "LUM"], "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19"]}
            sc_b = {}
            for r_nm, gl in MK.items():
                cols_m = [gi[g] for g in gl if g in gi]
                v_m = L_b[:, cols_m].mean(1)
                sc_b[r_nm] = np.zeros_like(v_m)
                for s in set(bs):
                    ms = bs == s
                    sc_b[r_nm][ms] = (v_m[ms] - v_m[ms].mean()) / (v_m[ms].std() + 1e-9)
            S_b = np.stack([sc_b[r_nm] for r_nm in MK], 1)
            ord_b = np.argsort(-S_b, 1)
            lead_b = S_b[np.arange(len(S_b)), ord_b[:, 0]] - S_b[np.arange(len(S_b)), ord_b[:, 1]]
            lab_b = np.where(lead_b >= 0.5, np.array(list(MK))[ord_b[:, 0]], "mixed")
            gid_b = np.array([1001 + sorted(set(sl_f)).index(s) for s in bs], np.int64)
            rz_b, _ = runner.map_rna_to_fit_z(B_mat.astype(np.float32), genes, input_kind="raw_counts")
            o33_b = {"Y": np.zeros((len(rz_b), len(maps["sk33"])), np.float32), "D_shared": np.zeros((len(rz_b), len(maps["sk33"])), np.float32)} if is_smoke else runner.predict(rz_b, gid_b, batch_size=128, h_anc_ref="fit", materialize_sites=True)
            Yc_b, _ = decode_catalogue_batched(runner, rz_b, gid_b, cand_keys, chunk_rows=1024)
            Yk_b = compute_ksea33(o33_b["Y"].astype(np.float32), maps["W_ksea33"], maps["ksea33_valid"])[:, meta_perm]
            Dk_b = compute_ksea33(o33_b["D_shared"].astype(np.float32), maps["W_ksea33"], maps["ksea33_valid"])[:, meta_perm]
            Inka_b = compute_inka_422(Yc_b, maps["kin_arm_pos"], maps["sub_arm_pos"])[:, meta_perm] if not is_smoke else np.zeros_like(Yk_b)
            Cis133_b = np.full_like(Yk_b, np.nan)
            if not is_smoke:
                for j_m, j_em in enumerate(meta_perm):
                    hk = maps["hgnc_422"][j_em]
                    cp_l = maps["cis_only_pos"].get(hk, [])
                    if cp_l:
                        Cis133_b[:, j_m] = np.nanmean(Yc_b[:, cp_l], axis=1)
            np.savez_compressed(
                d_out / "region_pc_v2.npz",
                Y_KSEA=Yk_b, D_KSEA=Dk_b, INKA_133k=Inka_b, Cis_Y133=Cis133_b,
                blocks=uk, slide=bs, label=lab_b, n_spots=nsp, enz=np.asarray(enz_meta, dtype=str),
            )
    print(f"[PART 1 / MOD 07] Completed in {time.time()-t0:.1f}s", flush=True)

    # =========================================================================
    # PART 2: MODULE 06 (16 Visium Slides Single-Spot 133k Sites & INKA)
    # =========================================================================
    t1 = time.time()
    m06_dir = OUT_DIR / "mod06"
    m06_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(VISIUM_RNAZ_H5, "r") as fv:
        if is_smoke:
            rz_vis = fv["rna_z_f16"][:8].astype(np.float32)
            gids_vis = fv["gids"][:8].astype(np.int64)
            cids_vis = [x.decode() if isinstance(x, bytes) else str(x) for x in fv["cids"][:8]]
        else:
            rz_vis = fv["rna_z_f16"][:].astype(np.float32)
            gids_vis = fv["gids"][:].astype(np.int64)
            cids_vis = [x.decode() if isinstance(x, bytes) else str(x) for x in fv["cids"][:]]

    o33_vis = {"Y": np.zeros((len(rz_vis), len(maps["sk33"])), np.float32)} if is_smoke else runner.predict(rz_vis, gids_vis, batch_size=512, h_anc_ref="fit", materialize_sites=True)
    Yc_vis, Dc_vis = decode_catalogue_batched(runner, rz_vis, gids_vis, cand_keys, chunk_rows=4096)
    Yk_vis = compute_ksea33(o33_vis["Y"].astype(np.float32), maps["W_ksea33"], maps["ksea33_valid"])
    Inka_vis = compute_inka_422(Yc_vis, maps["kin_arm_pos"], maps["sub_arm_pos"]) if not is_smoke else np.zeros_like(Yk_vis)

    z_vis_cache = np.load(VISIUM_CACHE_NPZ, allow_pickle=True)
    cache_recs = [str(x).strip().upper() for x in z_vis_cache["receptors"]]
    rec_y133_self = np.full((len(rz_vis), len(cache_recs)), np.nan, dtype=np.float32)
    rec_d133_self = np.full((len(rz_vis), len(cache_recs)), np.nan, dtype=np.float32)
    rec_inka = np.full((len(rz_vis), len(cache_recs)), np.nan, dtype=np.float32)
    if not is_smoke:
        h2j = {}
        for j, hk in enumerate(maps["hgnc_422"]):
            h2j.setdefault(hk, j)
        for ri, rc in enumerate(cache_recs):
            cp_l = maps["cis_only_pos"].get(rc, [])
            if cp_l:
                rec_y133_self[:, ri] = np.nanmean(Yc_vis[:, cp_l], axis=1)
                rec_d133_self[:, ri] = np.nanmean(Dc_vis[:, cp_l], axis=1)
            if rc in h2j:
                rec_inka[:, ri] = Inka_vis[:, h2j[rc]]

    np.savez_compressed(
        m06_dir / "visium_16slides_133k_decoded.npz",
        cids=np.asarray(cids_vis, dtype=str),
        cache_recs=np.asarray(cache_recs, dtype=str),
        hgnc_422=np.asarray(maps["hgnc_422"], dtype=str),
        rec_y133_self=rec_y133_self,
        rec_d133_self=rec_d133_self,
        rec_inka=rec_inka,
        Inka_422=Inka_vis.astype(np.float16),
        Y_KSEA_422=Yk_vis.astype(np.float16),
    )
    metrics["m06_n_spots_decoded"] = int(len(rz_vis))
    print(f"[PART 2 / MOD 06] Decoded {len(rz_vis)} Visium spots in {time.time()-t1:.1f}s", flush=True)

    # =========================================================================
    # PART 3: MODULES 09 & 11 (JAVELIN Deconvolved Malignant & T/NK Compartments)
    # =========================================================================
    t2 = time.time()
    m09_dir = OUT_DIR / "mod09_11"
    m09_dir.mkdir(parents=True, exist_ok=True)
    pt4 = pd.read_csv(JAV_PT_GZ, sep="\t")
    jav_pq = pd.read_parquet(JAV_PQ)
    sids_jav = pt4[pt4["analysis_included"] == True].set_index("sample_id").reindex(jav_pq.index.astype(str)).dropna(how="all").index.astype(str).tolist()
    # Match exact order in 00_decode_javelin_and_build_atlas_matrix.py
    pt_inc = pt4[pt4["analysis_included"] == True].set_index("sample_id")
    sids_jav = [s for s in jav_pq.index.astype(str) if s in pt_inc.index]
    if is_smoke:
        sids_jav = sids_jav[:6]

    dt_str = h5py.string_dtype("utf-8")
    with h5py.File(m09_dir / "javelin_deconv_sites_decoded.h5", "w") as hf:
        hf.create_dataset("sample_ids", data=np.asarray(sids_jav, dtype=object), dtype=dt_str)
        hf.create_dataset("hgnc_422", data=np.asarray(maps["hgnc_422"], dtype=object), dtype=dt_str)
        hf.create_dataset("site_keys_33k", data=np.asarray(maps["sk33"], dtype=object), dtype=dt_str)
        hf.create_dataset("cand_site_keys_133k", data=np.asarray(cand_keys, dtype=object), dtype=dt_str)
        for comp_key, gz_p, gid_val in [("malignant", JAV_MAL_GZ, 2951), ("tnk", JAV_TNK_GZ, 2952)]:
            df_c = pd.read_csv(gz_p, sep="\t", index_col=0)
            df_c.columns = [str(c).replace("JAVELIN101::", "") for c in df_c.columns]
            df_c = df_c[sids_jav]
            rz_c = map_linear_cpm_to_v2_rz(runner, df_c.to_numpy(dtype=np.float64).T, df_c.index.astype(str).tolist())
            g_arr = np.full(len(sids_jav), gid_val, dtype=np.int64)
            o33_c = {"Y": np.zeros((len(rz_c), len(maps["sk33"])), np.float32), "D_shared": np.zeros((len(rz_c), len(maps["sk33"])), np.float32), "F0": np.zeros((len(rz_c), len(maps["sk33"])), np.float32)} if is_smoke else runner.predict(rz_c, g_arr, batch_size=256, materialize_sites=True)
            Yc_c, Dc_c = decode_catalogue_batched(runner, rz_c, g_arr, cand_keys, chunk_rows=1024)
            Yk_c = compute_ksea33(o33_c["Y"].astype(np.float32), maps["W_ksea33"], maps["ksea33_valid"])
            Inka_c = compute_inka_422(Yc_c, maps["kin_arm_pos"], maps["sub_arm_pos"]) if not is_smoke else np.zeros_like(Yk_c)

            grp = hf.create_group(comp_key)
            grp.create_dataset("Y_33k", data=o33_c["Y"].astype(np.float32))
            grp.create_dataset("D_33k", data=o33_c["D_shared"].astype(np.float32))
            grp.create_dataset("F0_33k", data=o33_c["F0"].astype(np.float32))
            grp.create_dataset("Y_cand_133k", data=Yc_c.astype(np.float32))
            grp.create_dataset("D_cand_133k", data=Dc_c.astype(np.float32))
            grp.create_dataset("Y_KSEA_422", data=Yk_c.astype(np.float32))
            grp.create_dataset("INKA_422", data=Inka_c.astype(np.float32))
            if not is_smoke:
                kdr_p = maps["cis_only_pos"]["KDR"]
                flt1_p = maps["cis_only_pos"]["FLT1"]
                fgfr1_p = maps["cis_only_pos"]["FGFR1"]
                tcr_p = sorted(set(maps["cis_only_pos"]["LCK"] + maps["cis_only_pos"]["ZAP70"] + maps["cis_only_pos"]["ITK"]))
                grp.create_dataset("Y133_VEGFR", data=(0.5 * (np.nanmean(Yc_c[:, kdr_p], 1) + np.nanmean(Yc_c[:, flt1_p], 1))).astype(np.float32))
                grp.create_dataset("Y133_FGFR1", data=np.nanmean(Yc_c[:, fgfr1_p], 1).astype(np.float32))
                grp.create_dataset("Y133_TCR", data=np.nanmean(Yc_c[:, tcr_p], 1).astype(np.float32))

    metrics["m09_11_javelin_patients"] = int(len(sids_jav))
    metrics["total_elapsed_s"] = round(time.time() - t_all, 2)
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"[ALL GPU DECODE CLOSURE DONE in {metrics['total_elapsed_s']}s]", json.dumps(metrics), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
