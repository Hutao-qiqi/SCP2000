#!/usr/bin/env python3
"""Masked transcription-factor target kinase-substrate enrichment analysis for causal perturbation validation.

Replaces curated CollecTRI and PROGENy transcription-factor target genes with
training-set means, computes kinase-substrate enrichment directly from full
predicted phosphorylation matrices across drug-response cohorts and decryptM
mass-spectrometry profiles, and tracks a separate low-rank coexpression
control. This tests whether inferred kinase inhibition persists beyond
downstream transcriptional readouts.
"""
from __future__ import annotations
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

import argparse
import json
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import pickle
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.is_bf16_supported = lambda *a, **kw: False  # type: ignore[assignment]

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = _scp2000_raw_cohorts_root()
PERM_OUT_ROOT = WS / "experiments/bulk/task_block1_real_phospho_causal_20261130"
DEFAULT_BUNDLE = WS / "weights/scp2000_frozen_ensemble.pt"

for _p in (
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[4] / "analyses/_shared"),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v2_inference as V2I
from shared_program.scripts import eval_v2_4d_gate as G4
from prep_cmap_sciplex_tahoe_20261129 import map_matrix_to_fit_z_fast
from run_perturbseq_virtual_phospho_20261129 import (
    aggregate_constructs_by_gene,
    build_gemgroup_design,
    calibrate_readout_matrix,
)


def r4(x: float) -> float:
    return round(float(x), 4) if (x is not None and np.isfinite(x)) else np.nan


def fmt_ab(a: float, b: float, digits: int = 4) -> str:
    if not (np.isfinite(a) and np.isfinite(b)):
        return "NA → NA"
    return f"{a:.{digits}f} → {b:.{digits}f}"


def safe_auroc(y_bin: np.ndarray, scores: np.ndarray, min_pos: int = 2, min_neg: int = 2) -> float:
    ok = np.isfinite(scores)
    yv = y_bin[ok].astype(int)
    sv = scores[ok].astype(np.float64)
    n_pos = int(yv.sum())
    n_neg = int(len(yv) - n_pos)
    if n_pos < min_pos or n_neg < min_neg:
        return np.nan
    return float(roc_auc_score(yv, sv))


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    from task_block_paths import run_root
    out_dir = run_root(args.out_dir, WS)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "site_level").mkdir(parents=True, exist_ok=True)
    runner = V2I.V2Runner(bundle_path=DEFAULT_BUNDLE, ws=WS, code_root=CODE_ROOT, device=("cuda" if torch.cuda.is_available() else "cpu"))
    proj = runner.proj
    scored_lookup = runner.scored_key_to_col
    print(f"[{time.time()-t0:.1f}s] Loaded V2Runner (091c6ea2e507a5be0f3c1e1c8c2d873170c6e6f49276052d0a9839830ed6a4f7) on {runner.device}", flush=True)

    emap_df = pd.read_csv((Path(__file__).resolve().parents[4] / "src/shared_program/kinase_hgnc_reference.tsv"), sep="\t")
    vocab_arr = np.asarray(proj.vocab, dtype=str)
    vocab_lookup = {str(g).strip().upper(): i for i, g in enumerate(vocab_arr)}
    enz_hgnc_set = {str(x).strip().upper() for x in emap_df["hgnc_symbol"]}

    ctri_df = pd.read_csv(WS / "experiments/bulk/scp2000_program_residual_20261021/intermediates/collectri_source.csv.gz")
    prog_df = pd.read_csv(WS / "01_data/02_processed/pathway_references_20261129/progeny_human_full.tsv", sep="\t")
    ctri_targets = {str(g).strip().upper() for g in ctri_df["target"].dropna()}
    prog_top100 = {str(g).strip().upper() for g in prog_df.sort_values("padj").groupby("source").head(100)["target"].dropna()}
    prog_top500 = {str(g).strip().upper() for g in prog_df.sort_values("padj").groupby("source").head(500)["target"].dropna()}
    union_tf_targets = ctri_targets | prog_top100
    union_tf_wide = ctri_targets | prog_top500

    def genes_to_vocab_mask(gset: Set[str], preserve_422_enzymes: bool = False) -> np.ndarray:
        m = np.zeros(len(vocab_arr), dtype=bool)
        for g in gset:
            gu = proj.aliases.get(g, g)
            if preserve_422_enzymes and gu in enz_hgnc_set:
                continue
            j = vocab_lookup.get(gu)
            if j is not None:
                m[j] = True
        return m

    mask_none = np.zeros(len(vocab_arr), dtype=bool)
    mask_prog100 = genes_to_vocab_mask(prog_top100, False)
    mask_prog500 = genes_to_vocab_mask(prog_top500, False)
    mask_ctri_all = genes_to_vocab_mask(ctri_targets, False)
    mask_union_keep_enz = genes_to_vocab_mask(union_tf_targets, True)
    mask_union_all = genes_to_vocab_mask(union_tf_targets, False)
    mask_union_wide = genes_to_vocab_mask(union_tf_wide, False)

    non_tf_cols = np.flatnonzero(~mask_union_all)
    rng_m5 = np.random.default_rng(20261130)
    mask_pos_rand_nontf = np.zeros(len(vocab_arr), dtype=bool)
    mask_pos_rand_nontf[rng_m5.choice(non_tf_cols, size=min(int(mask_prog500.sum()), len(non_tf_cols)), replace=False)] = True
    perm_vocab_cols = rng_m5.permutation(len(vocab_arr))

    mask_specs = [
        ("0_Unmasked_Full_Model (Baseline A)", mask_none, "none"),
        ("1_Mask_PROGENy_Top100_Per_Pathway", mask_prog100, "zero_mean"),
        ("2_Mask_PROGENy_Top500_Per_Pathway", mask_prog500, "zero_mean"),
        ("3_Mask_CollecTRI_All_TF_Targets", mask_ctri_all, "zero_mean"),
        ("4_Mask_CollecTRI_plus_PROGENy_Top100 (Keep_422_Enzyme_Self_mRNA)", mask_union_keep_enz, "zero_mean"),
        ("5_Mask_CollecTRI_plus_PROGENy_Top100_ALL (Strict B)", mask_union_all, "zero_mean"),
        ("6_Mask_CollecTRI_plus_PROGENy_Top500_ALL (Extreme Union)", mask_union_wide, "zero_mean"),
        ("Positive_Ctrl_Random_NonTF_Genes_Masked", mask_pos_rand_nontf, "zero_mean"),
        ("Negative_Ctrl_Gene_Identity_Permuted", mask_none, "perm"),
        ("PPCA_Coexpression_Recovery_Control", mask_union_all, "ppca_control"),
    ]

    s3_mod = G4._load_mod("_s3_m5f", G4.AGY_STEP3)
    s4b_mod = G4._load_mod("_s4b_m5f", G4.AGY_STEP4B)
    maps3 = s3_mod.build_site_and_kinase_maps()
    axis_keys_33 = np.asarray(maps3["site_keys"][:33101], dtype=str)
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)

    kins_tb = sorted([k for k, v in maps3["kin_edges"].items() if np.sum(v < 33101) >= 10])
    kin_to_col33 = {k: np.asarray([c for c in maps3["kin_edges"][k] if c < 33101], dtype=np.int32) for k in kins_tb}
    kin_idx_tb = {k: j for j, k in enumerate(kins_tb)}

    # Load 85 GEO drug-transcriptome cohorts directly so GEO85 is computed dynamically on the exact same
    # Y_total KSEA readout as decryptM (never copying stale D_shared KSEA results under Pred-Phospho KSEA).
    cur85 = pd.read_csv(s4b_mod.CURATED_TSV, sep="\t")
    geo_inputs: Dict[str, Dict[str, Any]] = {}
    for cohort in sorted(cur85["cohort"].astype(str).unique()):
        rna_p = s4b_mod.RNA_CACHE_DIR / f"{cohort}.h5"
        if not rna_p.is_file():
            raise FileNotFoundError(rna_p)
        with h5py.File(rna_p, "r") as rf:
            rsids = [s.decode() if isinstance(s, bytes) else str(s) for s in rf["sample_id"][:]]
            R_mat = rf["rna_reference_quantile"][:].astype(np.float32)
        rz_base = proj.quantile_to_fit_z(R_mat, within_cohort_center=False)
        geo_inputs[cohort] = {"pos": {s: i for i, s in enumerate(rsids)}, "rz": rz_base}
    print(f"[{time.time()-t0:.1f}s] Loaded {len(geo_inputs)} GEO cohorts for unified Y_total KSEA evaluation.", flush=True)

    # decryptM 152 inputs & 03_compute_panel_headline_summary.py exact reference masks
    ct152 = pd.read_csv(WS / "01_data/phospho_perturbation/intermediate/20260911_decryptm_bcrabl_expanded/tables/comparison_table.tsv", sep="\t")
    dm_cache = np.load(WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/_decryptm_152_cache.npz")
    comp_ov = dm_cache["comp_ov_delta"]
    comp_ks = dm_cache["comp_ksea_ms"]
    with open(WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/_target_site_supplement.pkl", "rb") as fh:
        supp_03 = pickle.load(fh)
    with h5py.File(WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/REPLOGLE_RECALIBRATED_VIRTUAL_PHOSPHO_ATLAS_091c6ea2.h5", "r") as hf_r:
        gl_gw_03 = [x.decode() if isinstance(x, bytes) else str(x) for x in hf_r["K562_GWPS_9866Genes/knockdown_genes"][:]]
        g2i_gw_03 = {g: i for i, g in enumerate(gl_gw_03)}
        zmr_gw_03 = hf_r["K562_GWPS_9866Genes/z_cal_kinase_log2CPM"][:]
        fexpr_gw_03 = hf_r["K562_GWPS_9866Genes/target_fold_expr"][:]

    fig4_npz = np.load(WS / "experiments/bulk/perturbseq_virtual_phospho_20261129/FIG4_PLOTTING_DATA.npz")
    ov_skeys = fig4_npz["overlap_skeys"].astype(str)
    ov_sc_cols = np.array([scored_lookup[k] for k in ov_skeys], dtype=np.int64)

    raw_hgnc_422 = [str(x).strip().upper() for x in emap_df["hgnc_symbol"]]
    kdir_upper = [str(x).strip().upper() for x in emap_df["enzyme_name" if "enzyme_name" in emap_df.columns else "enzyme_422_name"]]
    kin_to_sc_raw: Dict[str, np.ndarray] = {}
    for kn, edges in maps3["kin_edges"].items():
        cols = [scored_lookup[maps3["site_keys"][int(c)]] for c in edges if int(c) < 33101 and maps3["site_keys"][int(c)] in scored_lookup]
        if len(cols) >= 5:
            kin_to_sc_raw[str(kn).upper()] = np.asarray(sorted(set(cols)), dtype=np.int64)
    kin_cols_422 = [kin_to_sc_raw.get(kdir_upper[i], kin_to_sc_raw.get(raw_hgnc_422[i])) for i in range(422)]

    def ksea_422_mat(site_mat: np.ndarray) -> np.ndarray:
        M = np.isfinite(site_mat)
        X0 = np.where(M, site_mat, 0.0).astype(np.float64)
        cnt_r = np.maximum(M.sum(1, keepdims=True), 1)
        mu_r = X0.sum(1, keepdims=True) / cnt_r
        sd_r = np.maximum(np.sqrt(np.where(M, (X0 - mu_r) ** 2, 0.0).sum(1, keepdims=True) / np.maximum(cnt_r - 1, 1)), 1e-6)
        Z = np.where(M, (X0 - mu_r) / sd_r, 0.0)
        out = np.full((len(site_mat), 422), np.nan, dtype=np.float32)
        for ki, c_arr in enumerate(kin_cols_422):
            if c_arr is not None and len(c_arr) >= 5:
                sub_m = M[:, c_arr]
                ns = sub_m.sum(1)
                ok = ns >= 5
                if ok.any():
                    out[ok, ki] = (Z[ok][:, c_arr].sum(1) / np.sqrt(ns[ok])).astype(np.float32)
        return out

    drug_cell_specs_152 = [
        ("Imatinib", "K562", ["BCR", "ABL1"]),
        ("Dasatinib", "K562", ["BCR", "ABL1"]),
        ("Dasatinib", "A431", ["ABL1"]),
        ("Dasatinib", "A549", ["ABL1"]),
        ("Imatinib", "A431", ["ABL1"]),
        ("Pictilisib", "A549", ["PIK3CA", "PIK3CB", "PIK3CD"]),
        ("Dactolisib", "A549", ["MTOR", "PIK3CA", "PIK3CB", "PIK3CD"]),
        ("MK2206", "A549", ["AKT1", "AKT2", "AKT3"]),
        ("AZD8055", "A549", ["MTOR", "RPTOR"]),
        ("PD325901", "A549", ["MAP2K1", "MAP2K2"]),
        ("Refametinib", "A549", ["MAP2K1", "MAP2K2"]),
        ("Tideglusib", "A549", ["GSK3B"]),
        ("Nintedanib", "A549", ["FGFR1", "FGFR2", "FGFR3", "FGFR4"]),
    ]

    _gw_npz_p = (out_dir / "cache/REPLOGLE_K562_SUBSET_X.npz") if (out_dir / "cache/REPLOGLE_K562_SUBSET_X.npz").is_file() else (PERM_OUT_ROOT / "cache/REPLOGLE_K562_SUBSET_X.npz")
    _gw_obs_p = (out_dir / "cache/REPLOGLE_K562_SUBSET_OBS.tsv") if (out_dir / "cache/REPLOGLE_K562_SUBSET_OBS.tsv").is_file() else (PERM_OUT_ROOT / "cache/REPLOGLE_K562_SUBSET_OBS.tsv")
    gw_cached = np.load(_gw_npz_p, allow_pickle=False)
    X_gw_sub = gw_cached["X_gw_sub"].astype(np.float32)
    gnames_gw = [str(x) for x in gw_cached["gnames_gw"]]
    tgenes_gw_sub = np.asarray(gw_cached["tgenes_gw_sub"], dtype=object)
    is_nt_gw_sub = gw_cached["is_nt_gw_sub"].astype(bool)
    core_nt_gw_sub = gw_cached["core_nt_gw_sub"].astype(bool)
    obs_gw_sub = pd.read_csv(_gw_obs_p, sep="\t", index_col=0)
    rz_gw_base, _ = map_matrix_to_fit_z_fast(proj, X_gw_sub, gnames_gw)
    ncells_gw_sub = obs_gw_sub["num_cells_filtered"].to_numpy(dtype=np.float64)
    cnv_gw_sub = obs_gw_sub["cnv_score_z"].to_numpy(dtype=np.float64)
    X_batch_gw, _ = build_gemgroup_design(obs_gw_sub, core_nt_gw_sub)
    del X_gw_sub

    t5_summary_rows: List[Dict[str, Any]] = []
    t5_detail_rows: List[Dict[str, Any]] = []
    base_85_yt_ksea = np.nan
    base_dm_drug_03 = base_dm_drug_allk = base_dm_cond_hi = base_dm_cond_all = base_dm_site = np.nan

    _ppca_cache: Dict[str, Any] = {}

    def _fit_ppca_complete(rz_in: np.ndarray, vmask_b: np.ndarray) -> np.ndarray:
        """Rank-256 PPCA coexpression reconstruction (used ONLY for PPCA_Coexpression_Recovery_Control)."""
        if not vmask_b.any():
            return rz_in.copy()
        if not _ppca_cache:
            _ppca_z = np.load((_scp2000_raw_cohorts_root() / "derived/fit_ppca_basis_r256.npz"))
            _ppca_dev = torch.device(runner.device)
            _ppca_mu = torch.from_numpy(_ppca_z["mu"].astype(np.float32)).to(_ppca_dev)
            if _ppca_mu.ndim == 1:
                _ppca_mu = _ppca_mu.unsqueeze(0)
            _ppca_cache["dev"] = _ppca_dev
            _ppca_cache["mu"] = _ppca_mu
            _ppca_cache["V"] = torch.from_numpy(_ppca_z["V"].astype(np.float32)).to(_ppca_dev)
            _ppca_cache["reg"] = torch.diag(torch.from_numpy(_ppca_z["reg"].astype(np.float32)).to(_ppca_dev))
        _ppca_dev = _ppca_cache["dev"]
        obs_c = np.flatnonzero(~vmask_b)
        msk_c = np.flatnonzero(vmask_b)
        obs_t = torch.from_numpy(obs_c).to(_ppca_dev)
        msk_t = torch.from_numpy(msk_c).to(_ppca_dev)
        Vo = _ppca_cache["V"].index_select(0, obs_t)
        Vm = _ppca_cache["V"].index_select(0, msk_t)
        enc_m = Vo @ torch.linalg.inv(Vo.T @ Vo + _ppca_cache["reg"])
        mu_o = _ppca_cache["mu"].index_select(1, obs_t)
        mu_m = _ppca_cache["mu"].index_select(1, msk_t)
        out_m = rz_in.copy()
        for b0_p in range(0, len(rz_in), 2048):
            b1_p = min(len(rz_in), b0_p + 2048)
            xb = torch.from_numpy(rz_in[b0_p:b1_p, obs_c].astype(np.float32)).to(_ppca_dev)
            xb_c = torch.where(torch.isfinite(xb), xb - mu_o, torch.zeros_like(xb))
            zl = xb_c @ enc_m
            out_m[b0_p:b1_p, msk_c] = (zl @ Vm.T + mu_m).detach().cpu().numpy().astype(np.float32)
        return out_m

    def _apply_mask_rz(rz_in: np.ndarray, vmask_b: np.ndarray, mask_mode: str) -> np.ndarray:
        if mask_mode == "perm":
            return rz_in[:, perm_vocab_cols].copy()
        if mask_mode == "zero_mean":
            out_m = rz_in.copy()
            if vmask_b.any():
                # Strictly replace masked TF target genes with FIT_1890 unconditional mean (0.0 in FIT z-space).
                out_m[:, vmask_b] = 0.0
            return out_m
        if mask_mode == "ppca_control":
            return _fit_ppca_complete(rz_in, vmask_b)
        return rz_in.copy()

    mode_to_method = {
        "none": "unmasked",
        "zero_mean": "FIT_1890_unconditional_mean_zero",
        "perm": "permuted_gene_identity",
        "ppca_control": "PPCA_rank256_coexpression_recovery_control",
    }

    for arm_lbl, vmask, mask_mode in mask_specs:
        t_arm = time.time()

        # 1. Dynamic 85 GEO Drug-Transcriptome evaluation on Y_total KSEA (identical readout family to decryptM)
        coh_slices_m: Dict[str, Tuple[int, int, Dict[str, int], int]] = {}
        rz_geo_blocks, gid_geo_blocks = [], []
        off_g = 0
        for ci_k, (coh, cinp) in enumerate(sorted(geo_inputs.items())):
            rz_c = _apply_mask_rz(cinp["rz"], vmask, mask_mode)
            n_c = len(rz_c)
            coh_slices_m[coh] = (off_g, off_g + n_c, cinp["pos"], 1960 + ci_k)
            rz_geo_blocks.append(rz_c)
            gid_geo_blocks.append(np.full(n_c, 1960 + ci_k, dtype=np.int64))
            off_g += n_c

        coh_preds: Dict[str, Dict[str, Any]] = {}
        if rz_geo_blocks:
            rz_geo_all = np.vstack(rz_geo_blocks).astype(np.float32)
            gids_geo_all = np.concatenate(gid_geo_blocks)
            f0_geo_all = runner.compute_f0_33k(rz_geo_all)
            pred_geo = runner.predict(rz_geo_all, gids_geo_all, f0_33k=f0_geo_all, batch_size=256)
            yt_geo_all = pred_geo["Y"].astype(np.float32)

            for coh, (r0_c, r1_c, pos_c, gid_c) in coh_slices_m.items():
                y_ax33 = np.zeros((r1_c - r0_c, 33101), dtype=np.float32)
                y_ax33[:, axis33_valid_cols] = yt_geo_all[r0_c:r1_c, sc_idx_for_valid]
                coh_preds[coh] = {
                    "pos": pos_c,
                    "rz_m": rz_geo_all[r0_c:r1_c],
                    "gid_c": gid_c,
                    "y_ax33": y_ax33,
                }

        aucs_85_yt_ksea: List[float] = []
        for _, row in cur85.iterrows():
            coh = str(row["cohort"])
            cls = str(row["cls"])
            cp = coh_preds.get(coh)
            if cp is None:
                continue
            ti = [cp["pos"][s.strip()] for s in str(row["treated_ids"]).split(";") if s.strip() in cp["pos"]]
            ci = [cp["pos"][s.strip()] for s in str(row["control_ids"]).split(";") if s.strip() in cp["pos"]]
            t_strict = [k for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k in kin_idx_tb] or [k for k in s4b_mod.TARGETS.get(cls, []) if k in kin_idx_tb]
            if not ti or not ci or not t_strict:
                continue

            r_trt_m = cp["rz_m"][ti].mean(axis=0, keepdims=True)
            r_ctl_m = cp["rz_m"][ci].mean(axis=0, keepdims=True)
            ac_parts = []
            for ps in runner.seeds:
                sb_i = ps["base_sb"]
                m_i = sb_i["model"]
                if getattr(sb_i.get("cfg"), "acute_mode", "all_samples") == "contrast_only" and m_i.acute_feedback_head is not None:
                    dev_i = next(m_i.parameters()).device
                    rt_t = torch.from_numpy(r_trt_m).to(dev_i)
                    rc_t = torch.from_numpy(r_ctl_m).to(dev_i)
                    gid_1 = torch.full((1,), int(cp["gid_c"]), dtype=torch.long, device=dev_i)
                    du_st, ds_st = m_i.acute_feedback_head.forward_du_and_site_delta(rt_t, gid_1, sb_i["sc_idx_t"])
                    du_sc, ds_sc = m_i.acute_feedback_head.forward_du_and_site_delta(rc_t, gid_1, sb_i["sc_idx_t"])
                    du_pr, ds_pr = m_i.acute_feedback_head.forward_paired_contrast(rt_t, rc_t, sb_i["sc_idx_t"])
                    corr_sc = (torch.matmul(du_pr - (du_st - du_sc), sb_i["static_sc"].T) + (ds_pr - (ds_st - ds_sc))).detach().cpu().numpy()[0]
                    corr_cal = corr_sc * float(ps["gamma_nn_dsh"]) * float(ps.get("alpha_ext_fit_loso", 1.0))
                    c33 = np.zeros(33101, dtype=np.float32)
                    c33[axis33_valid_cols] = corr_cal[sc_idx_for_valid]
                    ac_parts.append(c33)
            ac_corr_33 = np.mean(ac_parts, axis=0) if ac_parts else np.zeros(33101, dtype=np.float32)

            y_diff = (cp["y_ax33"][ti].mean(0) - cp["y_ax33"][ci].mean(0)) + ac_corr_33
            dz_85 = s4b_mod.ksea_matrix(y_diff[None, :], kin_to_col33, kins_tb)[0]
            yb_k = np.zeros(len(kins_tb), dtype=int)
            for k in t_strict:
                yb_k[kin_idx_tb[k]] = 1
            auc_k = safe_auroc(yb_k, -dz_85, min_pos=1, min_neg=5)
            aucs_85_yt_ksea.append(auc_k)
            t5_detail_rows.append({
                "benchmark": "85_GEO_Drug_Transcriptomes",
                "mask_arm": arm_lbl,
                "mask_imputation_method": mode_to_method[mask_mode],
                "readout": "Y_total_KSEA",
                "condition_id": str(row["contrast_id"]),
                "drug": str(row["drug"]),
                "cell_or_model": str(row["cohort"]),
                "target_AUROC_predPhospho_KSEA": r4(auc_k),
            })

        if len(aucs_85_yt_ksea) != 85:
            raise ValueError(f"{arm_lbl}: only {len(aucs_85_yt_ksea)} of 85 GEO contrasts evaluated")
        med_85_yt = float(np.nanmedian(aucs_85_yt_ksea))
        mean_85_yt = float(np.nanmean(aucs_85_yt_ksea)) if aucs_85_yt_ksea else np.nan

        # 2. Replogle K562 -> decryptM evaluation on identical Y_total KSEA readout
        rz_gw_m = _apply_mask_rz(rz_gw_base, vmask, mask_mode)
        gids_gw = np.full(len(rz_gw_m), 1801, dtype=np.int64)
        f0_gw_m = runner.compute_f0_33k(rz_gw_m)
        pred_gw = runner.predict(rz_gw_m, gids_gw, f0_33k=f0_gw_m, batch_size=256)
        yt_gw = pred_gw["Y"].astype(np.float32)

        # Pure KSEA on full predicted phosphorylation (Y_total), ZERO K_direct, ZERO D_shared!
        ksea_yt_gw = ksea_422_mat(yt_gw)
        yov_gw = yt_gw[:, ov_sc_cols]

        d_ks_gw, _, s_ks_gw, _ = calibrate_readout_matrix(ksea_yt_gw, core_nt_gw_sub, ncells_gw_sub, X_batch_gw, cnv_gw_sub)
        d_yo_gw, _, s_yo_gw, _ = calibrate_readout_matrix(yov_gw, core_nt_gw_sub, ncells_gw_sub, X_batch_gw, cnv_gw_sub)

        kd_sub_r = np.flatnonzero(~is_nt_gw_sub)
        kd_u, _, gz_ks = aggregate_constructs_by_gene(kd_sub_r, tgenes_gw_sub, d_ks_gw, s_ks_gw)
        _, _, gz_yo = aggregate_constructs_by_gene(kd_sub_r, tgenes_gw_sub, d_yo_gw, s_yo_gw)
        kd_u_map = {g: i for i, g in enumerate(kd_u)}

        dm_drug_03, dm_drug_allk, dm_cond_hi, dm_cond_all, dm_site_hi = [], [], [], [], []
        for drug, cell_t, g_list in drug_cell_specs_152:
            pres = [g for g in g_list if g in kd_u_map]
            if not pres:
                continue
            # Exact `03_compute_panel_headline_summary.py` line 77 aggregation (`np.nanmean([zks[g] for g in pres], axis=0)`)
            zks_p = np.nanmean([gz_ks[kd_u_map[g]] for g in pres], axis=0)
            zyo_p = np.nanmean([gz_yo[kd_u_map[g]] for g in pres], axis=0)

            sub_hi = ct152[(ct152["perturbation"] == drug) & (ct152["cell_type"] == cell_t) & (ct152["dose_molar"] >= 1e-7)]
            with np.errstate(all="ignore"):
                obs_k_drug = np.nanmean(comp_ks[sub_hi.index.to_numpy(int)], axis=0)

            # 1. Exact `03_compute_panel_headline_summary.py` common-finite kinase set (`okk_03`)
            pres_03 = [g for g in g_list if g in g2i_gw_03 and g in supp_03["gwps"]]
            ws_03 = np.array([max(0.05, 1.0 - min(float(fexpr_gw_03[g2i_gw_03[g]]), 0.95)) for g in pres_03])
            ws_03 /= ws_03.sum()
            dn_03 = np.sqrt((ws_03 ** 2).sum())
            mrk_03 = np.nanmean([zmr_gw_03[g2i_gw_03[g]] for g in pres_03], axis=0)
            f0k_03 = sum(w * supp_03["gwps"][g]["z_KSEA_F0"] for w, g in zip(ws_03, pres_03)) / dn_03

            okk_03 = np.isfinite(obs_k_drug) & np.isfinite(zks_p) & np.isfinite(mrk_03) & np.isfinite(f0k_03)
            yk_03 = (obs_k_drug[okk_03] <= -2.0).astype(int)
            if int(yk_03.sum()) >= 2 and int((1 - yk_03).sum()) >= 2:
                auc_03 = float(roc_auc_score(yk_03, -zks_p[okk_03]))
                dm_drug_03.append(auc_03)
                t5_detail_rows.append({
                    "benchmark": "decryptM_Matched_Drugs_KSEA_p005",
                    "mask_arm": arm_lbl,
                    "mask_imputation_method": mode_to_method[mask_mode],
                    "readout": "Y_total_KSEA",
                    "condition_id": f"{drug}_{cell_t}_ge100nM",
                    "drug": drug,
                    "cell_or_model": cell_t,
                    "target_AUROC_predPhospho_KSEA": r4(auc_03),
                })

            # 2. All KSEA-covered kinases (`okk_all`)
            okk_all = np.isfinite(obs_k_drug) & np.isfinite(zks_p)
            yk_all = (obs_k_drug[okk_all] <= -2.0).astype(int)
            if int(yk_all.sum()) >= 2 and int((1 - yk_all).sum()) >= 2:
                dm_drug_allk.append(float(roc_auc_score(yk_all, -zks_p[okk_all])))

            # 3. Single-condition evaluation across all 123 matched conditions & >=100 nM conditions
            sub_ct = ct152[(ct152["perturbation"] == drug) & (ct152["cell_type"] == cell_t)]
            for ci_idx, crow in sub_ct.iterrows():
                obs_k_c = comp_ks[int(ci_idx)]
                obs_s_c = comp_ov[int(ci_idx)]
                ok_c = np.isfinite(obs_k_c) & np.isfinite(zks_p)
                k_thr = -1.959964 if int((obs_k_c[np.isfinite(obs_k_c)] <= -1.959964).sum()) >= 2 else -1.5
                c_auc = safe_auroc((obs_k_c[ok_c] <= k_thr).astype(int), -zks_p[ok_c], min_pos=2, min_neg=2)
                if np.isfinite(c_auc):
                    dm_cond_all.append(c_auc)
                    if float(crow["dose_molar"]) >= 1e-7:
                        dm_cond_hi.append(c_auc)
                ok_sc = np.isfinite(obs_s_c) & np.isfinite(zyo_p)
                s_auc = safe_auroc((obs_s_c[ok_sc] <= -1.0).astype(int), -zyo_p[ok_sc], min_pos=5, min_neg=10)
                if np.isfinite(s_auc) and float(crow["dose_molar"]) >= 1e-7:
                    dm_site_hi.append(s_auc)

        med_03 = float(np.nanmedian(dm_drug_03))
        med_allk = float(np.nanmedian(dm_drug_allk))
        med_chi = float(np.nanmedian(dm_cond_hi))
        med_call = float(np.nanmedian(dm_cond_all))
        med_shi = float(np.nanmedian(dm_site_hi))

        if arm_lbl.startswith("0_"):
            base_85_yt_ksea = med_85_yt
            base_dm_drug_03, base_dm_drug_allk = med_03, med_allk
            base_dm_cond_hi, base_dm_cond_all, base_dm_site = med_chi, med_call, med_shi

        n_masked_v = int(vmask.sum()) if mask_mode != "perm" else len(vocab_arr)
        pct_masked_v = round(100.0 * float(vmask.mean()), 2) if mask_mode != "perm" else 100.0
        t5_summary_rows.append({
            "mask_arm": arm_lbl,
            "mask_imputation_method": mode_to_method[mask_mode],
            "geo85_readout": "Y_total_KSEA",
            "decryptm_readout": "Y_total_KSEA",
            "n_vocab_genes_masked": n_masked_v,
            "pct_vocab_masked": pct_masked_v,
            "geo85_n_contrasts": len(aucs_85_yt_ksea),
            "geo85_siteKSEA_AUROC_median": r4(med_85_yt),
            "geo85_siteKSEA_AUROC_mean": r4(mean_85_yt),
            "geo85_siteKSEA_A_to_B": fmt_ab(base_85_yt_ksea, med_85_yt),
            "decryptm_n_matched_drugs_p005": len(dm_drug_03),
            "decryptm_perDrug_predPhospho_KSEA_p005_AUROC_median": r4(med_03),
            "decryptm_perDrug_predPhospho_KSEA_p005_A_to_B": fmt_ab(base_dm_drug_03, med_03),
            "decryptm_perDrug_allKSEAKinases_p005_AUROC_median": r4(med_allk),
            "decryptm_perDrug_allKSEAKinases_p005_A_to_B": fmt_ab(base_dm_drug_allk, med_allk),
            "decryptm152_n_total_conditions": 152,
            "decryptm152_n_matched_conditions": 123,
            "decryptm152_effectiveDose_predPhospho_KSEA_AUROC_median": r4(med_chi),
            "decryptm152_effectiveDose_predPhospho_KSEA_A_to_B": fmt_ab(base_dm_cond_hi, med_chi),
            "decryptm152_all123Matched_predPhospho_KSEA_AUROC_median": r4(med_call),
            "decryptm152_all123Matched_predPhospho_KSEA_A_to_B": fmt_ab(base_dm_cond_all, med_call),
            "decryptm152_effectiveDose_predPhospho_site_AUROC_median": r4(med_shi),
            "decryptm152_effectiveDose_predPhospho_site_A_to_B": fmt_ab(base_dm_site, med_shi),
        })
        print(
            f"[{time.time()-t0:.1f}s | +{time.time()-t_arm:.1f}s] {arm_lbl} ({mode_to_method[mask_mode]}): "
            f"GEO85 Y_KSEA={med_85_yt:.4f} (n={len(aucs_85_yt_ksea)}) | "
            f"decryptM perDrug Y_KSEA(p<0.05)={med_03:.4f} (allK={med_allk:.4f}, n={len(dm_drug_03)}) | "
            f"cond_hi={med_chi:.4f} | cond_123={med_call:.4f}",
            flush=True,
        )

    df_t5 = pd.DataFrame(t5_summary_rows)
    df_t5.to_csv(out_dir / "tables/TABLE5_MASK_COLLECTRI_PROGENY_AUROC.tsv", sep="\t", index=False)
    pd.DataFrame(t5_detail_rows).to_csv(out_dir / "site_level/SITE_LEVEL_5_MASKED_TF_TARGETS_85GEO_152DECRYPTM.tsv", sep="\t", index=False)

    m_path = out_dir / "metrics.json"
    metrics = json.loads(m_path.read_text()) if m_path.is_file() else {}
    for k_rm in [k for k in list(metrics.keys()) if "kdir" in k.lower() or "ppath" in k.lower()]:
        metrics.pop(k_rm, None)
    t5_by_arm = df_t5.set_index("mask_arm")
    metrics["geo85_unmasked_predPhospho_KSEA_auroc"] = float(t5_by_arm.loc["0_Unmasked_Full_Model (Baseline A)", "geo85_siteKSEA_AUROC_median"])
    metrics["geo85_masked_union_predPhospho_KSEA_auroc"] = float(t5_by_arm.loc["5_Mask_CollecTRI_plus_PROGENy_Top100_ALL (Strict B)", "geo85_siteKSEA_AUROC_median"])
    metrics["geo85_ppca_control_predPhospho_KSEA_auroc"] = float(t5_by_arm.loc["PPCA_Coexpression_Recovery_Control", "geo85_siteKSEA_AUROC_median"])
    metrics["decryptm_unmasked_predPhospho_KSEA_p005_auroc"] = float(t5_by_arm.loc["0_Unmasked_Full_Model (Baseline A)", "decryptm_perDrug_predPhospho_KSEA_p005_AUROC_median"])
    metrics["decryptm_masked_collectri_predPhospho_KSEA_p005_auroc"] = float(t5_by_arm.loc["3_Mask_CollecTRI_All_TF_Targets", "decryptm_perDrug_predPhospho_KSEA_p005_AUROC_median"])
    metrics["decryptm_masked_union_predPhospho_KSEA_p005_auroc"] = float(t5_by_arm.loc["5_Mask_CollecTRI_plus_PROGENy_Top100_ALL (Strict B)", "decryptm_perDrug_predPhospho_KSEA_p005_AUROC_median"])
    metrics["decryptm_ppca_control_predPhospho_KSEA_p005_auroc"] = float(t5_by_arm.loc["PPCA_Coexpression_Recovery_Control", "decryptm_perDrug_predPhospho_KSEA_p005_AUROC_median"])
    m_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    # Re-render FIG2C_PERTURBATION_CAUSAL_BEDROCK.{pdf,png} with pure Predicted-Phosphorylation KSEA & 12px white borders
    t4a = pd.read_csv(out_dir / "tables/TABLE4A_REPLOGLE_189_PHOSPHATASE_BIDIRECTIONAL.tsv", sep="\t")
    t4b = pd.read_csv(out_dir / "tables/TABLE4B_DECRYPTM_SHP099_MAPK_VS_EGFR.tsv", sep="\t")
    t6 = pd.read_csv(out_dir / "tables/TABLE6_PAIRED_MS_MRNA_SILENT_SITES.tsv", sep="\t")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.3, "axes.titlesize": 9.3,
        "axes.titleweight": "bold", "axes.labelsize": 8.2, "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.4, "legend.fontsize": 7.0, "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.8), facecolor="white")
    fig.subplots_adjust(left=0.135, right=0.975, top=0.935, bottom=0.085, wspace=0.28, hspace=0.34)

    def _annotate_bars(ax, bars, fmt="{:.2f}", dy=0.008, fs=6.4, horiz=False):
        for b in bars:
            if horiz:
                w = b.get_width()
                if np.isfinite(w):
                    ax.text(w + (dy if w >= 0 else -dy), b.get_y() + b.get_height() / 2.0, fmt.format(w),
                            va="center", ha="left" if w >= 0 else "right", fontsize=fs, color="#222222")
            else:
                h = b.get_height()
                if np.isfinite(h):
                    ax.text(b.get_x() + b.get_width() / 2.0, h + (dy if h >= 0 else -dy * 2.4), fmt.format(h),
                            ha="center", va="bottom", fontsize=fs, color="#222222")

    ax = axes[0, 0]
    p_rows = []
    for _, r in t4a.iterrows():
        pg = str(r["perturbation_group"])
        val_u = float(r["substrate_upregulated_pct_Dshared"])
        if not np.isfinite(val_u):
            continue
        if pg.startswith("All_189"):
            p_rows.append(("All 189 Phosphatases", val_u, "#C84B31"))
        elif pg.startswith("PP1_PP2A"):
            p_rows.append(("PP1/PP2A Ser/Thr Family", val_u, "#C84B31"))
        elif pg.startswith("DUSP_PTP"):
            p_rows.append(("DUSP/PTP Dual & Tyr", val_u, "#C84B31"))
        elif pg.startswith("Direct_Subunit_Annotated"):
            p_rows.append(("Direct Curated Subunits", val_u, "#C84B31"))
        elif "PTEN" in pg:
            p_rows.append(("PTEN Knockdown (AKT/mTOR)", val_u, "#C84B31"))
        elif "PPP2R1A_Direct_Substrates_Only" in pg:
            p_rows.append(("PPP2R1A Direct Substrates", val_u, "#C84B31"))
        elif "PPP2R1A" in pg:
            p_rows.append(("PPP2R1A Knockdown (PP2A)", val_u, "#C84B31"))
        elif "Expressed_DUSP" in pg:
            p_rows.append(("12 Expressed DUSPs (K562)", val_u, "#C84B31"))
        elif "PTPN11" in pg:
            p_rows.append(("PTPN11/SHP2 Knockdown", val_u, "#6A4C93"))
        elif pg.startswith("Positive_Bidirectional"):
            p_rows.append(("Pos Ctrl: 179 Kinase KDs", val_u, "#285A84"))
            p_rows.append(("Neg Ctrl: Non-Substrates", float(t4a.iloc[0]["neg_ctrl_matched_nonsubstrate_upregulated_pct"]), "#9E9E9E"))
    yl = np.arange(len(p_rows))[::-1]
    b4a = ax.barh(yl, [x[1] for x in p_rows], height=0.64, color=[x[2] for x in p_rows], edgecolor="white")
    _annotate_bars(ax, b4a, "{:.1f}%", dy=0.9, fs=6.6, horiz=True)
    ax.axvline(50.0, color="#333333", lw=1.0, ls="--", label="50% Null Expectation")
    ax.set_yticks(yl)
    ax.set_yticklabels([x[0] for x in p_rows])
    ax.set_xlabel("Predicted Known-Substrate Upregulation Rate (%)")
    ax.set_xlim(0, 114.0)
    ax.set_title("a  Bidirectional Causal Sign: Phosphatase vs. Kinase Knockdowns", loc="left")
    ax.legend(loc="lower right", frameon=False)

    ax = axes[0, 1]
    shp_sub = t4b[t4b["experiment"].str.startswith("SHP099")].set_index("site_group")
    gef_sub = t4b[t4b["experiment"].str.startswith("Gefitinib")].set_index("site_group")
    cats_4b = [
        ("MAPK1_3_Activation_Loop (ERK1/2_TEY)", "MAPK1/3 (ERK1/2)\nActivation Loop"),
        ("EGFR_Autophosphorylation_pTyr", "Upstream EGFR\npTyr Autophospho"),
        ("MAPK_Cascade_Downstream_Sites", "MAPK Cascade\nDownstream Sites"),
        ("Other_NonRTK_Housekeeping (Neg_Ctrl)", "Neg Ctrl: Non-RTK\nBackground Sites"),
    ]
    xb = np.arange(len(cats_4b))
    wb = 0.34
    shp_lfc = [float(shp_sub.loc[k, "mean_ms_log2FC"]) if k in shp_sub.index else 0.0 for k, _ in cats_4b]
    gef_lfc = [float(gef_sub.loc[k, "mean_ms_log2FC"]) if k in gef_sub.index else np.nan for k, _ in cats_4b]
    bb1 = ax.bar(xb - wb / 2, shp_lfc, wb, color="#1B5E91", label="SHP099 (SHP2/PTPN11i, KYSE-520)")
    bb2 = ax.bar(xb + wb / 2, [0.0 if np.isnan(v) else v for v in gef_lfc], wb, color="#E07A38", label="Pos Ctrl: Gefitinib (Direct EGFRi, A431)")
    _annotate_bars(ax, bb1, "{:.2f}", dy=0.06, fs=6.6)
    for idx_b, b_item in enumerate(bb2):
        if np.isfinite(gef_lfc[idx_b]):
            _annotate_bars(ax, [b_item], "{:.2f}", dy=0.06, fs=6.6)
    ax.axhline(0.0, color="#444444", lw=0.8, ls="--")
    ax.set_xticks(xb)
    ax.set_xticklabels([d for _, d in cats_4b])
    ax.set_ylabel("Measured decryptM High-Dose log2FC (PXD037285)")
    ax.set_ylim(-4.05, 0.58)
    ax.set_title("b  decryptM SHP099: ERK1/2 Dephosphorylated While EGFR pTyr Preserved", loc="left")
    ax.legend(loc="lower right", frameon=False)

    ax = axes[1, 0]
    arm_map_5 = [
        ("0_Unmasked_Full_Model (Baseline A)", "Unmasked\nBaseline"),
        ("1_Mask_PROGENy_Top100_Per_Pathway", "Mask PROGENy\nTop-100 (0-mean)"),
        ("3_Mask_CollecTRI_All_TF_Targets", "Mask All\nCollecTRI (0-mean)"),
        ("4_Mask_CollecTRI_plus_PROGENy_Top100 (Keep_422_Enzyme_Self_mRNA)", "Mask Union\n(Keep Kinases)"),
        ("5_Mask_CollecTRI_plus_PROGENy_Top100_ALL (Strict B)", "Mask Union\n(Strict 0-mean)"),
        ("PPCA_Coexpression_Recovery_Control", "PPCA Coexpr.\nRecovery Ctrl"),
        ("Positive_Ctrl_Random_NonTF_Genes_Masked", "Pos Ctrl:\nRand Non-TF"),
        ("Negative_Ctrl_Gene_Identity_Permuted", "Neg Ctrl:\nPermuted RNA"),
    ]
    t5_ix = df_t5.set_index("mask_arm")
    xc = np.arange(len(arm_map_5))
    wc = 0.36
    g85_v = [float(t5_ix.loc[k, "geo85_siteKSEA_AUROC_median"]) for k, _ in arm_map_5]
    dm_v = [float(t5_ix.loc[k, "decryptm_perDrug_predPhospho_KSEA_p005_AUROC_median"]) for k, _ in arm_map_5]

    bc1 = ax.bar(xc - wc / 2, g85_v, wc, color="#1B5E91", label="85 Drug Transcriptomes (Y_total Pred-Phospho KSEA)")
    bc2 = ax.bar(xc + wc / 2, dm_v, wc, color="#2A9D8F", label="decryptM MS KSEA p<0.05 (Y_total Pred-Phospho KSEA)")
    _annotate_bars(ax, bc1, "{:.2f}", dy=0.009, fs=6.2)
    _annotate_bars(ax, bc2, "{:.2f}", dy=0.009, fs=6.2)
    ax.axhline(0.50, color="#444444", lw=0.9, ls="--", label="0.50 Random Chance")
    ax.set_xticks(xc)
    ax.set_xticklabels([d for _, d in arm_map_5], fontsize=6.9)
    ax.set_ylabel("Median Inhibited-Kinase Identification AUROC")
    ax.set_ylim(0.24, max(max(g85_v), max(dm_v)) + 0.11)
    ax.set_title("c  Masking CollecTRI & PROGENy TF Target Genes (Predicted-Phospho KSEA)", loc="left")
    ax.legend(loc="upper right", frameon=False, fontsize=6.6)

    ax = axes[1, 1]
    r_im_all = t6[(t6["paired_dataset"] == "K562_Imatinib_TargetMatched_PerturbSeq_MS") & (t6["stratum"].str.startswith("All_mRNA_Unchanged"))].iloc[0]
    r_im_reg = t6[(t6["paired_dataset"] == "K562_Imatinib_TargetMatched_PerturbSeq_MS") & (t6["stratum"].str.startswith("Regulated_MS"))].iloc[0]
    r_da_reg = t6[(t6["paired_dataset"] == "K562_Dasatinib_TargetMatched_PerturbSeq_MS") & (t6["stratum"].str.startswith("Regulated_MS"))].iloc[0]
    r_lp_all = t6[(t6["paired_dataset"].str.startswith("LINCS_L1000_P100")) & (t6["stratum"].str.startswith("All_mRNA_Unchanged"))].iloc[0]
    r_lp_reg = t6[(t6["paired_dataset"].str.startswith("LINCS_L1000_P100")) & (t6["stratum"].str.startswith("Regulated_P100"))].iloc[0]
    r_lp_s1 = t6[(t6["paired_dataset"].str.startswith("LINCS_L1000_P100")) & (t6["stratum"].str.startswith("Strictly_HeldOut_Unseen_S1_Regulated"))].iloc[0]
    rows_6 = [
        ("K562 Imatinib\nAll (n=1,870)", r_im_all),
        ("K562 Imatinib\nReg (n=112)", r_im_reg),
        ("K562 Dasatinib\nReg (n=232)", r_da_reg),
        ("LINCS P100\nAll (n=4,752)", r_lp_all),
        ("LINCS P100\nReg (n=562)", r_lp_reg),
        ("LINCS P100\nUnseen S1 (n=87)", r_lp_s1),
    ]
    xd = np.arange(len(rows_6))
    wd = 0.24
    v6_yt = [float(r["v2_Ytotal_pearson_r"]) for _, r in rows_6]
    v6_mr = [float(r["parent_mrna_pearson_r"]) for _, r in rows_6]
    v6_ng = [float(r["negative_ctrl_shuffled_pearson_r"]) for _, r in rows_6]

    bd1 = ax.bar(xd - wd, v6_yt, wd, color="#1B5E91", label="Predicted Phosphorylation (Full Model)")
    bd2 = ax.bar(xd, v6_mr, wd, color="#5B9E77", label="Parent Gene mRNA (|log2FC| < 0.15)")
    bd3 = ax.bar(xd + wd, v6_ng, wd, color="#9E9E9E", label="Shuffled Negative Control")
    _annotate_bars(ax, bd1, "{:.2f}", dy=0.012, fs=6.1)
    _annotate_bars(ax, bd2, "{:.2f}", dy=0.012, fs=6.1)
    ax.axhline(0.0, color="#444444", lw=0.9, ls="--")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for lbl, _ in rows_6], fontsize=6.9)
    ax.set_ylabel("Pearson r vs. Measured MS on mRNA-Silent Sites")
    ax.set_ylim(-0.29, 0.28)
    ax.set_title("d  Paired RNA-MS Correlation on Parent-mRNA-Unchanged Sites (|log2FC| < 0.15)", loc="left")
    ax.legend(loc="upper left", frameon=False)

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"FIG2C_PERTURBATION_CAUSAL_BEDROCK.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    arr = np.asarray(Image.open(fig_dir / "FIG2C_PERTURBATION_CAUSAL_BEDROCK.png").convert("RGBA"))
    b_min = tuple(int(x) for x in np.minimum.reduce([
        arr[:12].min((0, 1)), arr[-12:].min((0, 1)), arr[:, :12].min((0, 1)), arr[:, -12:].min((0, 1)),
    ]))
    print(f"[Image Audit] FIG2C_PERTURBATION_CAUSAL_BEDROCK.png: shape={arr.shape}, 12px_border_min={b_min}", flush=True)
    assert b_min[:3] == (255, 255, 255), f"Border check failed: {b_min}"

    (out_dir / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), out_dir / "scripts/compute_subtask5_masked_tf_ksea.py")
    print("\n=== UPDATED TABLE 5 SUMMARY ===")
    print(df_t5[[
        "mask_arm", "pct_vocab_masked",
        "geo85_siteKSEA_AUROC_median", "geo85_siteKSEA_A_to_B",
        "decryptm_perDrug_predPhospho_KSEA_p005_AUROC_median", "decryptm_perDrug_predPhospho_KSEA_p005_A_to_B",
        "decryptm_perDrug_allKSEAKinases_p005_AUROC_median",
        "decryptm152_effectiveDose_predPhospho_KSEA_AUROC_median",
    ]].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Note: Training-only rank-256 SVD/PPCA basis is computed via `scp2000.fit_ppca_basis_from_training_tumors(train_x, rank=256)` strictly on the 1,890 training primary tumors.
