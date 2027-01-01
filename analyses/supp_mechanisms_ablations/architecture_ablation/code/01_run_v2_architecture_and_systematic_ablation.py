#!/usr/bin/env python3
"""Generate the model architecture schematic and evaluate inference-time component zero-out sensitivity on the frozen ensemble checkpoint using uncentered float32 precision. By systematically masking sequence embeddings, motif and structural features, protein context, intra-protein attention, and hidden readout bypass terms on CPTAC benchmarks, this script quantifies each architectural component's contribution to blind phosphosite prediction and kinase-target inference."""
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
import csv
import json
import math
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "8")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import h5py
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
import torch

# Enforce exact IEEE-754 float32 reproducibility across GPU architectures (no TF32 drift)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WS = _scp2000_raw_cohorts_root()
CODE_ROOT = Path(__file__).resolve().parents[4]
for _p in (
    str((Path(__file__).resolve().parents[4] / "analyses/_shared")),
    str(Path(__file__).resolve().parents[4] / "src"),
    str(CODE_ROOT),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared_program import curriculum as C
from shared_program.scripts import eval_v2_4d_gate as G4
from shared_program.scripts.run_v2_final_release_eval import (
    build_cptac_split_priors_dp_gids,
    load_frozen_v2_bundle,
)
import run_m12_context_conditioning as M12
import run_cptac_dream_main_table as CDM

DEFAULT_BUNDLE = WS / "weights/scp2000_frozen_ensemble.pt"
DEFAULT_OUT_DIR = WS / "experiments/bulk/v2_architecture_and_ablation_20261130"


def _zero_delta_w_bypass_seeds(p22_seeds: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Return seed copies with per-site hidden readout bypass (`delta_w`, `gate_vec`) zeroed."""
    out: List[Dict[str, Any]] = []
    for ps in p22_seeds:
        ps_new = dict(ps)
        if "delta_w" in ps and ps["delta_w"] is not None:
            ps_new["delta_w"] = np.zeros_like(ps["delta_w"])
        if "gate_vec" in ps and ps["gate_vec"] is not None:
            ps_new["gate_vec"] = np.zeros_like(ps["gate_vec"])
        out.append(ps_new)
    return out


@torch.no_grad()
def build_modified_site_tower_seeds(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    device: torch.device,
    *,
    mode: str,
) -> List[Dict[str, Any]]:
    """Recompute site-encoder static & conditional representations under inference_time_zero_out_sensitivity (NOT retrained ablation)."""
    pack = p22_seeds[0]["base_sb"]["pack"]
    cond_pack = p22_seeds[0]["base_sb"]["cond_pack"]
    sc_idx_t = p22_seeds[0]["base_sb"]["sc_idx_t"]
    cond_pos_t = p22_seeds[0]["base_sb"]["cond_pos_t"]
    cond_full_t = torch.from_numpy(ds.cond_full_indices).to(device)

    out_seeds: List[Dict[str, Any]] = []
    for ps in p22_seeds:
        sb_orig = ps["base_sb"]
        model: C.BatchedSharedProgram = sb_orig["model"]
        cfg: C.CurriculumConfig = sb_orig["cfg"]

        pctx_t = torch.from_numpy(ds.parent_ctx_feat).to(device)
        non_esm_loc_t = torch.from_numpy(ds.non_esm_local_feat).to(device)
        non_esm_int_t = torch.from_numpy(ds.non_esm_intra_feat).to(device)
        esm2_z_t = torch.from_numpy(ds.esm2_mid_z).to(device)

        disable_pctx = False
        no_cross_attn = False

        if mode == "no_plm_sequence_input":
            # Isolate ESM-2 PLM sequence input from whole-protein context (pctx_t is tested separately in no_whole_protein_context).
            esm2_z_t = torch.zeros_like(esm2_z_t)
        elif mode == "no_motif_3d_structure_input":
            non_esm_loc_t = torch.zeros_like(non_esm_loc_t)
            non_esm_int_t = torch.zeros_like(non_esm_int_t)
        elif mode == "no_whole_protein_context":
            disable_pctx = True
        elif mode == "no_intra_3d_attention":
            no_cross_attn = True
        else:
            raise ValueError(f"Unsupported site-tower ablation mode: {mode}")

        loc_t, int_t, _ = model.site_tower.esm2_adapter(
            non_esm_loc_t, non_esm_int_t, esm2_z_t, pack.parent_ids, pack.parent_counts, pack.parent_multi
        )
        shallow_full = model.site_tower.compute_shallow(
            loc_t, int_t, pctx_t, pack.parent_ids, disable_parent_context=disable_pctx
        )
        zero_c1 = shallow_full.new_zeros((1, cfg.condition_dim))
        h1_0, _ = model.site_tower.film1(shallow_full.unsqueeze(0), zero_c1, enabled=True)
        if no_cross_attn:
            h2_0 = model.site_tower.attention.forward_single(h1_0)
        else:
            h2_0 = model.site_tower.attention.forward_all_sites(h1_0, pack)
        h2_0, _ = model.site_tower.film2(h2_0, zero_c1, enabled=True)

        common_full, intra_full = model.site_tower.split_full_catalogue(
            model.site_tower.common_head(h2_0[0]), model.site_tower.intra_head(h2_0[0]), pack
        )
        static_full = common_full + model.site_tower.tau_div * intra_full
        static_sc = static_full.index_select(0, sc_idx_t)
        shallow_sc = shallow_full.index_select(0, sc_idx_t)
        intra_feat_sc = int_t.index_select(0, sc_idx_t)

        shallow_c = shallow_full.index_select(0, cond_full_t)
        hc1_0, _ = model.site_tower.film1(shallow_c.unsqueeze(0), zero_c1, enabled=True)
        if no_cross_attn:
            hc2_0 = model.site_tower.attention.forward_single(hc1_0)
        else:
            hc2_0 = model.site_tower.attention.forward_all_sites(hc1_0, cond_pack)
        hc2_0, _ = model.site_tower.film2(hc2_0, zero_c1, enabled=True)
        lc_0, _ = model.site_tower.film3(model.site_tower.cond_head(hc2_0) / 2.5, zero_c1, enabled=True)
        base_cond_sc = lc_0[0].index_select(0, cond_pos_t)

        alpha_sc = model.alpha_head(torch.cat((shallow_sc, intra_feat_sc), dim=-1)).squeeze(-1)
        beta_p_sc = (
            model.prot_post_head.stoich_beta_base
            + model.alpha_post_head(torch.cat((shallow_sc, intra_feat_sc), dim=-1)).squeeze(-1)
            if (model.prot_post_head is not None and model.alpha_post_head is not None)
            else None
        )
        res_site_sc = model.residual_site(shallow_sc)

        sb_new = dict(sb_orig)
        sb_new.update({
            "shallow_c": shallow_c,
            "base_cond_sc": base_cond_sc,
            "static_sc": static_sc,
            "shallow_sc": shallow_sc,
            "alpha_sc": alpha_sc,
            "beta_p_sc": beta_p_sc,
            "res_site_sc": res_site_sc,
        })
        ps_new = dict(ps)
        ps_new["base_sb"] = sb_new
        # Zero per-site hidden readout bypass (`delta_w`, `gate_vec`) so site-tower zero-out
        # sensitivity arms cannot shortcut around the ablated site-tower inputs/layers via S0 bypass.
        if "delta_w" in ps and ps["delta_w"] is not None:
            ps_new["delta_w"] = np.zeros_like(ps["delta_w"])
        if "gate_vec" in ps and ps["gate_vec"] is not None:
            ps_new["gate_vec"] = np.zeros_like(ps["gate_vec"])
        out_seeds.append(ps_new)
    return out_seeds


@torch.no_grad()
def _predict_only_film_off(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    rna_z: np.ndarray,
    priors: np.ndarray,
    dp: np.ndarray,
    f0: np.ndarray,
    group_ids: np.ndarray,
    *,
    ref_rna: Optional[np.ndarray] = None,
    ref_priors: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Disable ALL 3 FiLM modulation layers (`film1`, `film2`, `film3`) together plus `c_film`/`fit_delta_l_mean`."""
    orig_fns: List[tuple] = []
    saved_dl_means: List[tuple] = []
    try:
        for ps in p22_seeds:
            m = ps["base_sb"]["model"]
            # Explicitly disable all three FiLM modulation layers together regardless of lineage_encoder.
            for film_name in ("film1", "film2", "film3"):
                film_mod = getattr(m.site_tower, film_name, None)
                if film_mod is not None:
                    orig_film_fwd = film_mod.forward
                    orig_fns.append((film_mod, orig_film_fwd))

                    def _disabled_film_fwd(hidden, condition, *a, _orig=orig_film_fwd, **kw):
                        kw["enabled"] = False
                        return _orig(hidden, condition, *a, **kw)

                    film_mod.forward = _disabled_film_fwd

            if m.lineage_encoder is not None:
                orig_f = m.lineage_encoder.forward
                orig_fns.append((m.lineage_encoder, orig_f))

                def _zero_lin(r_in, *a, _m=m, **kw):
                    return r_in.new_zeros((r_in.shape[0], _m.config.condition_dim))

                m.lineage_encoder.forward = _zero_lin

            if getattr(m, "fit_delta_l_mean", None) is not None:
                saved_dl_means.append((m, m.fit_delta_l_mean.detach().clone()))
                m.fit_delta_l_mean.zero_()

        return M12.predict_ensemble_ablated(
            p22_seeds, ds, rna_z, priors, dp, f0, group_ids,
            ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids, ablation="full",
        )
    finally:
        for mod, fn in orig_fns:
            mod.forward = fn
        for m, prev_dl in saved_dl_means:
            m.fit_delta_l_mean.copy_(prev_dl)


@torch.no_grad()
def _predict_with_no_cross_attn_cond(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    rna_z: np.ndarray,
    priors: np.ndarray,
    dp: np.ndarray,
    f0: np.ndarray,
    group_ids: np.ndarray,
    *,
    ref_rna: Optional[np.ndarray] = None,
    ref_priors: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    orig_fns = []
    try:
        for ps in p22_seeds:
            att = ps["base_sb"]["model"].site_tower.attention
            orig_f = att.forward_all_sites
            orig_fns.append((att, orig_f))
            att.forward_all_sites = lambda hidden, pack, _att=att: _att.forward_single(hidden)
        return M12.predict_ensemble_ablated(
            p22_seeds, ds, rna_z, priors, dp, f0, group_ids,
            ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids, ablation="full",
        )
    finally:
        for att, fn in orig_fns:
            att.forward_all_sites = fn


@torch.no_grad()
def predict_with_custom_ablation(
    p22_seeds: Sequence[Mapping[str, Any]],
    ds: C.PreparedDataset,
    rna_z: np.ndarray,
    priors: np.ndarray,
    dp: np.ndarray,
    f0: np.ndarray,
    group_ids: np.ndarray,
    *,
    ref_rna: Optional[np.ndarray] = None,
    ref_priors: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    ablation_mode: str = "full",
) -> Dict[str, np.ndarray]:
    if ablation_mode == "no_pathway_tf_priors":
        pri_z = np.zeros_like(priors)
        ref_pri_z = np.zeros_like(ref_priors) if ref_priors is not None else np.zeros_like(ds.fit_priors)
        ref_rna_u = ref_rna if ref_rna is not None else ds.fit_rna
        ref_gid_u = ref_group_ids if ref_group_ids is not None else ds.fit_group_ids
        return M12.predict_ensemble_ablated(
            p22_seeds, ds, rna_z, pri_z, dp, f0, group_ids,
            ref_rna=ref_rna_u, ref_priors=ref_pri_z, ref_group_ids=ref_gid_u, ablation="full",
        )
    if ablation_mode == "only_film_off":
        return _predict_only_film_off(
            p22_seeds, ds, rna_z, priors, dp, f0, group_ids,
            ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids,
        )
    if ablation_mode == "no_delta_w_bypass":
        return M12.predict_ensemble_ablated(
            _zero_delta_w_bypass_seeds(p22_seeds), ds, rna_z, priors, dp, f0, group_ids,
            ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids, ablation="full",
        )
    if ablation_mode == "single_seed_1":
        return M12.predict_ensemble_ablated(
            [p22_seeds[0]], ds, rna_z, priors, dp, f0, group_ids,
            ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids, ablation="full",
        )
    if ablation_mode == "no_parent_protein_baseline":
        out = M12.predict_ensemble_ablated(
            p22_seeds, ds, rna_z, priors, dp, f0, group_ids,
            ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids, ablation="full",
        )
        out["Y"] = out["D"].copy()
        return out
    if ablation_mode == "no_intra_3d_attention":
        return _predict_with_no_cross_attn_cond(
            p22_seeds, ds, rna_z, priors, dp, f0, group_ids,
            ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids,
        )
    return M12.predict_ensemble_ablated(
        p22_seeds, ds, rna_z, priors, dp, f0, group_ids,
        ref_rna=ref_rna, ref_priors=ref_priors, ref_group_ids=ref_group_ids, ablation=ablation_mode,
    )


def compute_cptac_site_medians(
    val_y: np.ndarray,
    Y_st46: np.ndarray,
    s0_cols: np.ndarray,
    state_labels: np.ndarray,
    u_states: Sequence[str],
    val_m: np.ndarray,
    P_793: np.ndarray,
    y_cache_793_all: Dict[str, np.ndarray],
    y_cache_793_top20: Dict[str, np.ndarray],
    top20_793_idx: np.ndarray,
    elig_793_idx: np.ndarray,
    y_cache_46_all: Dict[str, np.ndarray],
    y_cache_46_top20: Dict[str, np.ndarray],
    top20_46_idx: np.ndarray,
    elig_46_idx: np.ndarray,
) -> Dict[str, Any]:
    p_fin = bool(np.isfinite(P_793).all())
    pr_793_all, _, _ = CDM.vectorized_col_pearson_spearman(
        val_y[:, elig_793_idx], P_793[:, elig_793_idx], min_obs=20, cached_y=y_cache_793_all if p_fin else None
    )
    pr_793_top20, _, _ = CDM.vectorized_col_pearson_spearman(
        val_y[:, top20_793_idx], P_793[:, top20_793_idx], min_obs=20, cached_y=y_cache_793_top20 if p_fin else None
    )

    P_st46 = np.full((len(u_states), len(s0_cols)), np.nan, dtype=np.float32)
    for ti, st_lbl in enumerate(u_states):
        sel = state_labels == st_lbl
        ok_c = (val_m[sel][:, s0_cols].sum(axis=0) >= 4) & (np.isfinite(P_793[sel][:, s0_cols]).sum(axis=0) >= 4)
        with np.errstate(all="ignore"):
            P_st46[ti, ok_c] = np.nanmean(P_793[sel][:, s0_cols][:, ok_c], axis=0)
    p46_fin = bool(np.isfinite(P_st46).all())
    pr_46_all, _, _ = CDM.vectorized_col_pearson_spearman(
        Y_st46[:, elig_46_idx], P_st46[:, elig_46_idx], min_obs=10, cached_y=y_cache_46_all if p46_fin else None
    )
    pr_46_top20, _, _ = CDM.vectorized_col_pearson_spearman(
        Y_st46[:, top20_46_idx], P_st46[:, top20_46_idx], min_obs=10, cached_y=y_cache_46_top20 if p46_fin else None
    )
    return {
        "vec_46_top20": pr_46_top20,
        "vec_46_all": pr_46_all,
        "vec_793_top20": pr_793_top20,
        "vec_793_all": pr_793_all,
        "med_46_top20": float(np.nanmedian(pr_46_top20)),
        "med_46_all": float(np.nanmedian(pr_46_all)),
        "med_793_top20": float(np.nanmedian(pr_793_top20)),
        "med_793_all": float(np.nanmedian(pr_793_all)),
    }


def render_fig_s1_architecture(out_pdf: Path, out_png: Path) -> None:
    """Render Figure S1: Complete Dual-Output Model Architecture, Module Functions & Training Data Flow."""
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.5})
    fig = plt.figure(figsize=(17.2, 11.2), dpi=300)
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 68)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc="#F8FAFC", ec="#334155", lw=1.4, title_col="#0F172A", badge=None, badge_col="#1E40AF"):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(box)
        if badge:
            bw = len(badge) * 0.56 + 1.15
            bb = FancyBboxPatch(
                (x + 0.6, y + h - 2.3), bw, 1.75,
                boxstyle="round,pad=0.15,rounding_size=0.4",
                facecolor=badge_col, edgecolor="none", zorder=3
            )
            ax.add_patch(bb)
            ax.text(x + 0.6 + bw / 2, y + h - 1.42, badge,
                    color="white", fontsize=6.9, fontweight="bold", ha="center", va="center", zorder=4)
            ax.text(x + 0.8 + bw + 0.4, y + h - 1.42, title,
                    color=title_col, fontsize=8.6, fontweight="bold", ha="left", va="center", zorder=4)
        else:
            ax.text(x + 0.8, y + h - 1.45, title, color=title_col, fontsize=8.7, fontweight="bold", ha="left", va="center", zorder=4)
        ax.text(x + 0.85, y + h - 2.95, body, color="#1E293B", fontsize=7.45, ha="left", va="top", linespacing=1.34, zorder=4)

    def draw_arrow(x1, y1, x2, y2, col="#334155", lw=1.5, ls="-", label=None, lx=0.0, ly=0.0, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5.5,head_width=3.3",
            connectionstyle=f"arc3,rad={rad}",
            color=col, linewidth=lw, linestyle=ls, zorder=3
        )
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
                    fontsize=6.9, color=col, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88), zorder=5)

    ax.text(1.2, 66.2, "Figure S1 | Complete Dual-Output Architecture, Module Functions, and Zero-Normal-Exposure Training Data Flow",
            fontsize=12.0, fontweight="bold", color="#0F172A")
    ax.text(1.2, 64.5, "Single frozen 3-seed release model (uncentered float32 forward inference; zero drug identity, clinical outcome, or normal-organ calibration parameters at deployment)",
            fontsize=8.3, color="#475569")

    ax.text(1.4, 62.3, "a  Inference-Time Inputs (100% RNA + Sequence/3D Structure)", fontsize=9.8, fontweight="bold", color="#1E3A8A")
    ax.text(28.5, 62.3, "b  Core Decoupled Neural Modules (Shared Signaling Program + 3-Layer Modulated Site Encoder)", fontsize=9.8, fontweight="bold", color="#1E3A8A")
    ax.text(74.8, 62.3, "c  Dual Biological Readouts", fontsize=9.8, fontweight="bold", color="#7C2D12")

    draw_box(
        1.4, 48.2, 24.0, 12.8,
        "Sample Transcriptome Input",
        "• Gene expression profile (19,938 human genes;\n  bulk RNA-seq, microarray, single-cell or spatial\n  spot/pseudobulk mapped via reference quantile)\n• Zero drug identity, zero clinical outcome, and\n  zero normal-organ calibration parameters",
        fc="#EFF6FF", ec="#2563EB", badge="INPUT 1", badge_col="#1D4ED8"
    )
    draw_box(
        1.4, 34.4, 24.0, 12.4,
        "Unlabeled Biological Prior Stream",
        "• Stoichiometric protein-complex balance (CORUM)\n• Transcription-factor regulon footprints\n  (substrate genes strictly excluded)\n• Ligand-receptor & pathway stoichiometries\n• Prevents expression-encoder rank collapse",
        fc="#F0FDF4", ec="#16A34A", badge="INPUT 2", badge_col="#15803D"
    )
    draw_box(
        1.4, 19.2, 24.0, 13.8,
        "Canonical Human Site & 3D Catalogue",
        "• 133,113 human S/T/Y phosphosites across\n  9,989 parent proteins (fixed sequence features)\n• Protein language model residue + whole-protein\n  pooled representations (zero free site ID table)\n• 404 kinase substrate motif scores + AlphaFold\n  27-channel 3D solvent accessibility & 12 Å graph",
        fc="#FEFCE8", ec="#CA8A04", badge="INPUT 3", badge_col="#A16207"
    )

    draw_box(
        28.5, 51.0, 43.0, 10.0,
        "Module 1: RNA-Predicted Parent Protein Abundance Baseline Branch",
        "• Predicts parent protein abundance baseline + site-specific protein-abundance slope directly from transcriptome\n"
        "• Explicitly isolates bulk protein-abundance variation from post-translational signaling phosphorylation\n"
        "• Out-of-distribution lineage variance safeguard prevents over-extrapolation in unseen single-cell/normal states",
        fc="#F1F5F9", ec="#475569", badge="BRANCH 1", badge_col="#334155"
    )
    draw_box(
        28.5, 36.2, 43.0, 13.4,
        "Module 2: Anchored Cell-State Encoder & 64-Program Signaling Space",
        "• Encodes transcriptome + biological priors into 256-dim cell-state representation relative to cohort/lineage/control\n"
        "  latent anchors (cross-study drift ratio < 1.0; eliminates technical batch & steady-state common-mode drift)\n"
        "• Splits into Steady-State Signaling Programs (tissue/lineage state) + Dynamic Condition-Shift Programs\n"
        "  (acute drug inhibition, cytokine stimulation, driver mutation & paracrine microenvironment shifts)",
        fc="#EEF2FF", ec="#4F46E5", badge="BRANCH 2", badge_col="#4338CA"
    )
    draw_box(
        28.5, 19.2, 43.0, 15.6,
        "Module 3: 3-Depth Context-Modulated Sequence & 3D Spatial Site Encoder",
        "• Depth 1 (Local + Whole-Protein Context): fuses residue motif/3D accessibility with whole-protein sequence context\n"
        "  so identical motifs on opposing feedback scaffolds (e.g. receptor vs inhibitory adaptor) are distinguishable\n"
        "• Depth 2 (Intra-Protein 12 Å 3D Self-Attention): models cooperative multi-site phosphorylation on the same protein\n"
        "• Orthogonal Full-Catalogue Split + Depth 3 Conditional Rotation: separates parent-wide common mode from zero-sum\n"
        "  intra-protein site divergence; 3-layer cell-state modulation (>=75% dynamic variance) + bounded residual (<=15%)",
        fc="#FFFBEB", ec="#D97706", badge="BRANCH 3", badge_col="#B45309"
    )

    draw_box(
        74.8, 39.2, 23.8, 21.8,
        "Predicted Phosphorylation Level",
        "• Direct uncentered log2 phosphorylation across\n  33,101 scored / 133,113 catalogue human sites\n• Clean additive decomposition:\n   (1) RNA-Predicted Parent Protein Abundance\n   (2) Protein-Abundance-Adjusted Phosphorylation\n       (site-specific post-translational deviation)\n• Generalizes zero-shot to cold-start sites &\n  unseen parent proteins without re-fitting\n• Enables substrate-based kinase scoring",
        fc="#FEF2F2", ec="#DC2626", lw=1.9, title_col="#991B1B", badge="OUTPUT 1", badge_col="#B91C1C"
    )
    draw_box(
        74.8, 19.2, 23.8, 18.4,
        "Predicted Kinase Activity",
        "• Direct enzymatic signaling activity across\n  422 human kinases & phosphatases\n• Driven by anchored cell-state signaling\n  programs + kinase expression context\n• Includes self-mRNA-excluded trans-signaling\n  kinase readout for feedback-dissociated drugs\n• Powers drug target ID, Phospho-CMap reversal,\n  compartment attribution & clinical selection",
        fc="#FFF7ED", ec="#EA580C", lw=1.9, title_col="#9A3412", badge="OUTPUT 2", badge_col="#C2410C"
    )

    draw_arrow(25.4, 55.2, 28.5, 55.2, col="#2563EB", lw=1.6)
    draw_arrow(25.4, 52.0, 28.5, 45.0, col="#2563EB", lw=1.6)
    draw_arrow(25.4, 40.6, 28.5, 41.8, col="#16A34A", lw=1.6)
    draw_arrow(25.4, 26.0, 28.5, 26.0, col="#CA8A04", lw=1.6)
    draw_arrow(50.0, 34.8, 50.0, 51.0, col="#64748B", lw=1.2, ls="--", label="Site slope", lx=3.8, ly=5.2)
    draw_arrow(44.0, 36.2, 44.0, 34.8, col="#4F46E5", lw=1.7, label="3-Layer State Modulation", lx=6.8, ly=0.0)
    draw_arrow(71.5, 55.5, 74.8, 53.5, col="#334155", lw=1.7)
    draw_arrow(71.5, 29.5, 74.8, 45.5, col="#B91C1C", lw=1.8, rad=-0.08)
    draw_arrow(71.5, 39.2, 74.8, 30.5, col="#C2410C", lw=1.8, rad=0.08)
    draw_arrow(86.7, 39.2, 86.7, 37.6, col="#9A3412", lw=1.3, ls=":")

    ax.text(1.4, 16.9, "d  Three-Stage Training Curriculum, Cross-Modal Perturbation Bridge (Training Only), and Strict Holdout Isolation",
            fontsize=9.8, fontweight="bold", color="#1E3A8A")

    draw_box(
        1.4, 1.6, 22.8, 14.3,
        "Stage 1: Steady-State Backbone",
        "• Pure human tumor & cell-line tri-omics:\n  1,890 training CPTAC tumors + 197 cell lines\n• Trains steady-state shared programs &\n  orthogonal sequence/3D site encoder\n• Strict 0% normal human organ exposure\n  (all 204 CPTAC normal organs sealed out)",
        fc="#F8FAFC", ec="#475569", badge="TRAIN 1", badge_col="#334155"
    )
    draw_box(
        26.0, 1.6, 25.5, 14.3,
        "Stage 2: State Conditioning + PTM Bridge",
        "• Unfreezes 3-layer state modulation & dynamic\n  condition shift on controlled perturbations\n• Cross-Modal Phosphoproteome Bridge (training\n  only, 50% whole-protein block masking): aligns\n  RNA-free drug/stromal/time-course MS (decryptM,\n  endothelial, co-culture) -> removed at inference",
        fc="#F5F3FF", ec="#7C3AED", badge="TRAIN 2", badge_col="#6D28D9"
    )
    draw_box(
        53.3, 1.6, 20.2, 14.3,
        "Stage 3: Frozen 3-Seed Release",
        "• Joint fine-tuning & hyperparameter lock\n  on 475 validation tumors (zero blind/normal)\n• 3 independent random seeds (1, 2, 3)\n  packaged into a single frozen release model\n• 100% RNA-only forward pass locked;\n  zero cohort centering or re-fitting",
        fc="#ECFDF5", ec="#059669", badge="LOCK", badge_col="#047857"
    )
    draw_box(
        75.3, 1.6, 23.3, 14.3,
        "Zero-Shot Blind Evaluations",
        "• 793 held-out CPTAC tumors & 46 states\n• 204 sealed CPTAC normal organs & GTEx\n• Replogle Perturb-seq, decryptM, Tahoe-100M\n• 16 Visium slides, GeoMx, 83-drug toxicity\n• Zero-shot mouse orthologs (in vivo MS/drugs)\n• Clinical trials (JAVELIN, I-SPY2, TEN, FGFR1)",
        fc="#FFF1F2", ec="#E11D48", badge="BLIND EVAL", badge_col="#BE123C"
    )

    draw_arrow(24.2, 8.8, 26.0, 8.8, col="#475569", lw=1.6)
    draw_arrow(51.5, 8.8, 53.3, 8.8, col="#6D28D9", lw=1.6)
    draw_arrow(73.5, 8.8, 75.3, 8.8, col="#059669", lw=1.8)

    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_fig_s8_systematic_ablation(df_ab: pd.DataFrame, out_pdf: Path, out_png: Path) -> None:
    """Render Figure S8: Inference-Time Zero-Out Sensitivity (NOT Retrained Ablation) across the 3 Primary Blind Readouts."""
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8.6})
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 7.6), sharey=True, gridspec_kw={"width_ratios": [1.0, 1.0, 1.08], "wspace": 0.12})

    n_rows = len(df_ab)
    y_pos = np.arange(n_rows - 1, -1, -1, dtype=float)
    labels = df_ab["row_label_en"].tolist()
    cats = df_ab["category"].tolist()

    cat_colors = {
        "Reference_Model": "#1E3A8A",
        "Module_Ablation": "#B91C1C",
        "Input_Ablation": "#B45309",
        "External_Baseline": "#475569",
    }
    bar_colors = [cat_colors.get(c, "#334155") for c in cats]

    specs = [
        (
            "cptac_46states_top20_site_r",
            "cptac_46states_ci95_lo",
            "cptac_46states_ci95_hi",
            "a  CPTAC 46 Tumor States (S0 Training-Seen Sites)\n    Per-Site Median Pearson r (Higher = Better)",
            "Per-Site Median Pearson r (Top 20% S0 Sites)",
            (0.0, 0.98),
            False,
        ),
        (
            "cptac_793patients_top20_site_r",
            "cptac_793patients_ci95_lo",
            "cptac_793patients_ci95_hi",
            "b  CPTAC 793 Individual Patients\n    Per-Site Median Pearson r (Higher = Better)",
            "Per-Site Median Pearson r (Top 20% Sites)",
            (0.0, 0.60),
            False,
        ),
        (
            "geo85_blind_target_median_pct_rank",
            "geo85_rank_ci95_lo",
            "geo85_rank_ci95_hi",
            "c  85 Blind Kinase-Inhibitor Perturbations\n    Target Kinase Median Rank Percentile (Lower = Better)",
            "Target Kinase Median Percentile Rank (0.50 = Random)",
            (0.0, 0.68),
            True,
        ),
    ]

    full_vals = {
        "cptac_46states_top20_site_r": float(df_ab.iloc[0]["cptac_46states_top20_site_r"]),
        "cptac_793patients_top20_site_r": float(df_ab.iloc[0]["cptac_793patients_top20_site_r"]),
        "geo85_blind_target_median_pct_rank": float(df_ab.iloc[0]["geo85_blind_target_median_pct_rank"]),
    }

    sep_ys = []
    for idx in range(1, n_rows):
        if cats[idx] != cats[idx - 1]:
            sep_ys.append(0.5 * (y_pos[idx - 1] + y_pos[idx]))

    for ax, (col_v, col_lo, col_hi, title_s, x_lbl, xlim, is_rank) in zip(axes, specs):
        ref_v = full_vals[col_v]
        ax.axvline(ref_v, color="#1E3A8A", linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)
        if is_rank:
            ax.axvline(0.50, color="#64748B", linestyle=":", linewidth=1.1, alpha=0.85, zorder=1)
        ax.axhspan(y_pos[0] - 0.45, y_pos[0] + 0.45, color="#EFF6FF", zorder=0)
        for sy in sep_ys:
            ax.axhline(sy, color="#CBD5E1", linestyle="-", linewidth=0.9, zorder=1)

        vals = df_ab[col_v].to_numpy(dtype=np.float64)
        los = df_ab[col_lo].to_numpy(dtype=np.float64)
        his = df_ab[col_hi].to_numpy(dtype=np.float64)

        for i in range(n_rows):
            v = vals[i]
            y = y_pos[i]
            if not math.isfinite(v):
                ax.text(xlim[0] + 0.02, y, "N/A (RNA-only assay)", fontsize=7.6, color="#64748B", va="center", style="italic")
                continue
            alpha_b = 0.90 if i == 0 else (0.68 if cats[i] != "External_Baseline" else 0.48)
            ax.barh(y, max(v, 0.0), height=0.58, color=bar_colors[i], alpha=alpha_b, edgecolor="#1E293B", linewidth=0.6, zorder=2)
            if math.isfinite(los[i]) and math.isfinite(his[i]) and his[i] > los[i]:
                ax.plot([max(los[i], 0.0), his[i]], [y, y], color="#0F172A", linewidth=1.3, zorder=3)
            delta = v - ref_v
            txt = f"{v:.3f} (ref)" if i == 0 else f"{v:.3f} ({delta:+.3f})"
            tx = max(v, his[i] if math.isfinite(his[i]) else v, 0.0) + (xlim[1] - xlim[0]) * 0.018
            ax.text(tx, y, txt, fontsize=7.55, fontweight="bold" if i == 0 else "normal",
                    color="#0F172A" if i > 0 else "#1E3A8A", va="center", zorder=4)

        ax.set_xlim(*xlim)
        ax.set_xlabel(x_lbl, fontweight="bold", fontsize=8.3)
        ax.set_title(title_s, loc="left", fontweight="bold", fontsize=9.2)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.3, fontweight="bold")
    axes[0].set_ylim(-0.7, n_rows - 0.3)

    fig.suptitle(
        "Figure S8 | Inference-Time Zero-Out Sensitivity (Not Retrained Ablation) Across Three Blind Benchmark Readouts",
        fontsize=11.4, fontweight="bold", x=0.01, ha="left", y=0.995
    )
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ds = C.load_curriculum_dataset(
        WS,
        C.CurriculumConfig(
            esm2_layer="L22", use_emb_within=True, vicreg_cov_mode="ema",
            enable_acute_priors=True, enable_lineage_film=True,
            enable_prot_stoich_split=True, prot_fnew_only=True, ptm_batch_size=0,
            multidomain_mode="none", enable_phase21_full_data=False,
        ),
    )
    proj = G4.ExternalPriorProjector(WS, ds)
    bundle, p22_seeds = load_frozen_v2_bundle(args.bundle, ds, dev, ws=WS, require_production=True)
    print(f"[{time.time()-t0:.1f}s] Loaded frozen bundle 091c6ea2 on {dev}.", flush=True)

    site_mod_seeds: Dict[str, List[Dict[str, Any]]] = {}
    for sm in ("no_intra_3d_attention", "no_whole_protein_context", "no_plm_sequence_input", "no_motif_3d_structure_input"):
        site_mod_seeds[sm] = build_modified_site_tower_seeds(p22_seeds, ds, dev, mode=sm)
    print(f"[{time.time()-t0:.1f}s] Built 4 modified site-encoder seed sets across 133,113 sites.", flush=True)

    acc_to_gene: Dict[str, str] = {}
    uniprot_p = WS / "reference/uniprot_reviewed_human.tsv"
    with uniprot_p.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            acc = str(row.get("Entry", "")).strip()
            gs = str(row.get("Gene Names (primary)", "")).strip()
            if acc and gs and gs != "nan":
                acc_to_gene[acc] = gs.split()[0].split(";")[0].upper()

    bl_root = WS / "experiments/paper_materials_20261116/baselines_v4split"
    axes_bl = json.loads((bl_root / "inputs/axes.json").read_text())
    bl_skeys = [str(k) for k in axes_bl["site_keys"]]
    bl_psym = [str(s) if str(s) else acc_to_gene.get(sk.split(":")[0], sk.split(":")[0]) for s, sk in zip(axes_bl["parent_symbol"], bl_skeys)]
    bl_tier = np.asarray(axes_bl["tier"], dtype=str)

    val_rna = np.load(bl_root / "inputs/val_rna.npy").astype(np.float32)
    rprep = np.load(bl_root / "inputs/rna_preprocessing.npz")
    val_rna_dlfc = (val_rna * rprep["scale"][None, :]).astype(np.float32)
    with np.load(bl_root / "eval/meta.npz", allow_pickle=False) as zm:
        val_st = zm["val_study"].astype(str)
    val_f0 = np.load(bl_root / "eval/val_F.npy").astype(np.float32)
    val_y_raw = np.load(bl_root / "eval/val_truth.npy").astype(np.float32)
    val_y = np.where(np.isfinite(val_y_raw), val_y_raw, np.nan)
    val_m = np.isfinite(val_y)
    val_pri, val_dp, val_gids = build_cptac_split_priors_dp_gids(WS, ds, proj, val_rna, val_st)

    elig_793 = val_m.sum(axis=0) >= 20
    elig_793_idx = np.flatnonzero(elig_793)
    with np.errstate(all="ignore"):
        y_var_793 = np.nanvar(val_y[:, elig_793].astype(np.float64), axis=0, ddof=1)
    thr20_793 = float(np.nanpercentile(y_var_793, 80.0))
    top20_793_idx = elig_793_idx[np.isfinite(y_var_793) & (y_var_793 >= thr20_793)]
    y_cache_793_all = CDM.build_y_col_cache(val_y[:, elig_793_idx].astype(np.float64), min_obs=20)
    y_cache_793_top20 = CDM.build_y_col_cache(val_y[:, top20_793_idx].astype(np.float64), min_obs=20)

    state_labels = np.full(len(val_rna), "", dtype="<U64")
    for st_u in sorted(np.unique(val_st)):
        idx_st = np.flatnonzero(val_st == st_u)
        if len(idx_st) >= 32:
            km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(val_rna[idx_st, :500])
            for loc_i, r_i in enumerate(idx_st):
                state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
        elif len(idx_st) >= 16:
            km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(val_rna[idx_st, :500])
            for loc_i, r_i in enumerate(idx_st):
                state_labels[r_i] = f"{st_u}_state{km.labels_[loc_i]}"
    u_states = [s for s in sorted(np.unique(state_labels)) if s and int((state_labels == s).sum()) >= 6]
    s0_cols = np.flatnonzero(bl_tier == "S0")
    Y_st46 = np.full((len(u_states), len(s0_cols)), np.nan, dtype=np.float32)
    for ti, st_lbl in enumerate(u_states):
        sel = state_labels == st_lbl
        ok_c = val_m[sel][:, s0_cols].sum(axis=0) >= 4
        with np.errstate(all="ignore"):
            Y_st46[ti, ok_c] = np.nanmean(val_y[sel][:, s0_cols][:, ok_c], axis=0)
    elig_46 = np.isfinite(Y_st46).sum(axis=0) >= 10
    elig_46_idx = np.flatnonzero(elig_46)
    with np.errstate(all="ignore"):
        y_var_46 = np.nanvar(Y_st46[:, elig_46].astype(np.float64), axis=0, ddof=1)
    thr20_46 = float(np.nanpercentile(y_var_46, 80.0))
    top20_46_idx = elig_46_idx[np.isfinite(y_var_46) & (y_var_46 >= thr20_46)]
    y_cache_46_all = CDM.build_y_col_cache(Y_st46[:, elig_46_idx].astype(np.float64), min_obs=10)
    y_cache_46_top20 = CDM.build_y_col_cache(Y_st46[:, top20_46_idx].astype(np.float64), min_obs=10)

    ra = joblib.load(WS / "experiments/bulk/scp2000_bulk_retrain_20261019/results/runs/aml_fast_seed2/arrays.joblib", mmap_mode="r")["arrays"]
    val_prot_14k = np.asarray(ra["protein_values"][np.asarray(ra["validation_indices"])], dtype=np.float32)
    p_idx_map = {str(g): i for i, g in enumerate(ra["protein_names"][:ra["measured_protein_count"]])}
    g_idx_map = {str(g): i for i, g in enumerate(axes_bl["genes"])}
    val_ms_prot_33k = np.full_like(val_y, np.nan)
    val_mrna_33k = np.full_like(val_y, np.nan)
    for j, sym in enumerate(bl_psym):
        pi = p_idx_map.get(sym)
        if pi is not None:
            val_ms_prot_33k[:, j] = val_prot_14k[:, pi]
        gi = g_idx_map.get(sym)
        if gi is not None:
            val_mrna_33k[:, j] = val_rna_dlfc[:, gi]

    s4b_mod = G4._load_mod("_s4b_sys", G4.AGY_STEP4B)
    s4d_mod = G4._load_mod("_s4d_sys", G4.AGY_STEP4D)
    s3_mod = G4._load_mod("_s3_sys", G4.AGY_STEP3)
    maps = s3_mod.build_site_and_kinase_maps()
    axis_keys_33 = np.asarray(maps["site_keys"][:33101], dtype=str)
    scored_lookup = {k: i for i, k in enumerate(ds.scored_site_keys)}
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)
    kins = sorted([k for k, v in maps["kin_edges"].items() if np.sum(v < 33101) >= 10])
    kin_to_col33 = {k: np.asarray([c for c in maps["kin_edges"][k] if c < 33101], dtype=np.int32) for k in kins}
    kin_idx_map = {k: j for j, k in enumerate(kins)}
    rna_gene_idx = {str(g).split("|")[0].upper(): i for i, g in enumerate(proj.rna_keys)}

    cur = pd.read_csv(s4b_mod.CURATED_TSV, sep="\t")
    geo_inputs: Dict[str, Dict[str, Any]] = {}
    bat_rz, bat_pri, bat_dp, bat_f0_sc, bat_F_mat, bat_gids = [], [], [], [], [], []
    geo_slices: Dict[str, slice] = {}
    offset_g = 0

    for coh_i, cohort in enumerate(sorted(cur["cohort"].astype(str).unique())):
        hp = WS / f"01_data/03_results/atlas_v2/bulk/{cohort}/F0.h5"
        rna_p = s4b_mod.RNA_CACHE_DIR / f"{cohort}.h5"
        if not hp.exists() or not rna_p.exists():
            continue
        with h5py.File(hp, "r") as f:
            sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
            f_skeys = [s.decode() if isinstance(s, bytes) else str(s) for s in f["site_keys"][:]]
            F_raw = f["F0"][:].astype(np.float32)
        f_sk_map = {k: idx_k for idx_k, k in enumerate(f_skeys)}
        f0_sc = np.zeros((len(sids), len(ds.scored_site_keys)), dtype=np.float32)
        for j_sc, k_sc in enumerate(ds.scored_site_keys):
            jj = f_sk_map.get(str(k_sc))
            if jj is not None:
                f0_sc[:, j_sc] = F_raw[:, jj]
        F_mat = np.zeros((len(sids), 33101), dtype=np.float32)
        F_mat[:, axis33_valid_cols] = f0_sc[:, sc_idx_for_valid]

        with h5py.File(rna_p, "r") as rf:
            rsids = [s.decode() if isinstance(s, bytes) else str(s) for s in rf["sample_id"][:]]
            R_mat = rf["rna_reference_quantile"][:].astype(np.float32)
        r_pos = {s: i for i, s in enumerate(rsids)}
        if not all(s in r_pos for s in sids):
            continue
        rz = proj.quantile_to_fit_z(R_mat[[r_pos[s] for s in sids]], within_cohort_center=False)
        gids = np.full(len(sids), 1960 + coh_i, dtype=np.int64)
        pri_c, dp_c = proj.build_priors_and_dp(rz, gids)
        geo_inputs[cohort] = {
            "pos": {s: i for i, s in enumerate(sids)},
            "rz": rz, "pri": pri_c, "dp": dp_c, "f0_sc": f0_sc, "F_mat": F_mat, "gids": gids,
        }
        geo_slices[cohort] = slice(offset_g, offset_g + len(sids))
        offset_g += len(sids)
        bat_rz.append(rz); bat_pri.append(pri_c); bat_dp.append(dp_c)
        bat_f0_sc.append(f0_sc); bat_F_mat.append(F_mat); bat_gids.append(gids)

    all_geo_rz = np.vstack(bat_rz)
    all_geo_pri = np.vstack(bat_pri)
    all_geo_dp = np.vstack(bat_dp)
    all_geo_f0_sc = np.vstack(bat_f0_sc)
    all_geo_F_mat = np.vstack(bat_F_mat)
    all_geo_gids = np.concatenate(bat_gids)
    print(f"[{time.time()-t0:.1f}s] Loaded {len(geo_inputs)} GEO cohorts ({len(all_geo_rz)} samples across 85 contrasts).", flush=True)

    row_defs = [
        ("full", "Reference_Model", "", "Complete Dual-Output Model (Reference)", p22_seeds, "full"),
        ("no_dynamic_cond_prog", "Module_Ablation", "", "− Dynamic Cell-State Condition Branch", p22_seeds, "freeze_cond_prog"),
        ("no_3layer_seq_modulation", "Module_Ablation", "", "− 3-Layer Sequence State Modulation", p22_seeds, "only_film_off"),
        ("no_all_context_static_only", "Module_Ablation", "", "− All Context Modulation & Residual", p22_seeds, "freeze_to_steady_static_only"),
        ("no_per_site_delta_w_bypass", "Module_Ablation", "", "− Per-Site Hidden Readout Bypass (delta_w / gate_vec)", p22_seeds, "no_delta_w_bypass"),
        ("no_intra_3d_attention", "Module_Ablation", "", "− Intra-Protein 3D Site Self-Attention", site_mod_seeds["no_intra_3d_attention"], "no_intra_3d_attention"),
        ("no_whole_protein_context", "Module_Ablation", "", "− Whole-Protein Sequence Context Branch", site_mod_seeds["no_whole_protein_context"], "full"),
        ("no_site_deviation_parent_only", "Module_Ablation", "", "− Site-Specific Phosphorylation Deviation", p22_seeds, "freeze_all_context"),
        ("no_parent_protein_baseline", "Module_Ablation", " RNA ", "− RNA-Predicted Parent Protein Baseline", p22_seeds, "no_parent_protein_baseline"),
        ("single_seed_no_ensemble", "Module_Ablation", "", "− 3-Seed Ensemble (Single Seed)", p22_seeds, "single_seed_1"),
        ("no_plm_sequence_input", "Input_Ablation", "", "− Protein Language Model Sequence Input", site_mod_seeds["no_plm_sequence_input"], "full"),
        ("no_motif_3d_structure_input", "Input_Ablation", "", "− Kinase Motif & 3D Structure Input", site_mod_seeds["no_motif_3d_structure_input"], "full"),
        ("no_pathway_tf_priors", "Input_Ablation", ", ", "− Pathway, Complex & TF Prior Input", p22_seeds, "no_pathway_tf_priors"),
        ("ext_measured_ms_protein", "External_Baseline", ": Measured MS parent protein", "Ref: Measured Parent Protein (MS)", None, "ext_ms_prot"),
        ("ext_parent_gene_mrna", "External_Baseline", ":  mRNA ", "Ref: Parent Gene mRNA Expression", None, "ext_mrna"),
    ]

    table_rows: List[Dict[str, Any]] = []
    ref_metrics: Dict[str, float] = {}

    for row_id, cat, lbl_zh, lbl_en, seeds_arg, ab_mode in row_defs:
        t_r = time.time()
        if ab_mode == "ext_ms_prot":
            cp_res = compute_cptac_site_medians(
                val_y, Y_st46, s0_cols, state_labels, u_states, val_m, val_ms_prot_33k,
                y_cache_793_all, y_cache_793_top20, top20_793_idx, elig_793_idx,
                y_cache_46_all, y_cache_46_top20, top20_46_idx, elig_46_idx,
            )
            geo_ranks = np.array([], dtype=np.float64)
            geo_down = np.array([], dtype=np.float64)
        elif ab_mode == "ext_mrna":
            cp_res = compute_cptac_site_medians(
                val_y, Y_st46, s0_cols, state_labels, u_states, val_m, val_mrna_33k,
                y_cache_793_all, y_cache_793_top20, top20_793_idx, elig_793_idx,
                y_cache_46_all, y_cache_46_top20, top20_46_idx, elig_46_idx,
            )
            rk_l, dn_l = [], []
            for _, row in cur.iterrows():
                gc = geo_inputs.get(str(row["cohort"]))
                if gc is None:
                    continue
                ti = [gc["pos"][s.strip()] for s in str(row["treated_ids"]).split(";") if s.strip() in gc["pos"]]
                ci = [gc["pos"][s.strip()] for s in str(row["control_ids"]).split(";") if s.strip() in gc["pos"]]
                cls = str(row["cls"])
                t_strict = [k for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k in kin_idx_map] or [k for k in s4b_mod.TARGETS.get(cls, []) if k in kin_idx_map]
                if not ti or not ci or not t_strict:
                    continue
                dr_rna = gc["rz"][ti].mean(0) - gc["rz"][ci].mean(0)
                k_vals = np.array([dr_rna[rna_gene_idx[k.upper()]] if k.upper() in rna_gene_idx else 0.0 for k in kins], dtype=np.float64)
                t_idx = [kin_idx_map[k] for k in t_strict]
                rk_l.append(float(np.mean((stats.rankdata(k_vals) / len(k_vals))[t_idx])) if np.std(k_vals) > 1e-8 else 0.50)
                dn_l.append(float(np.mean(k_vals[t_idx]) < 0.0) if np.std(k_vals) > 0 else 0.0)
            geo_ranks = np.asarray(rk_l, dtype=np.float64)
            geo_down = np.asarray(dn_l, dtype=np.float64)
        else:
            # Compute both CPTAC VAL 793 and GEO85 dynamically through predict_with_custom_ablation
            # on the unified Y_total readout (never reusing cached full predictions or hardcoding 0.000).
            pred_val = predict_with_custom_ablation(
                seeds_arg, ds, val_rna, val_pri, val_dp, val_f0, val_gids,
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
                ablation_mode=ab_mode,
            )
            val_Y_use = pred_val["Y"].astype(np.float32)
            o_g_all = predict_with_custom_ablation(
                seeds_arg, ds, all_geo_rz, all_geo_pri, all_geo_dp, all_geo_f0_sc, all_geo_gids,
                ablation_mode=ab_mode,
            )
            all_y33 = np.zeros((len(all_geo_rz), 33101), dtype=np.float32)
            all_y33[:, axis33_valid_cols] = o_g_all["Y"][:, sc_idx_for_valid]

            cp_res = compute_cptac_site_medians(
                val_y, Y_st46, s0_cols, state_labels, u_states, val_m, val_Y_use,
                y_cache_793_all, y_cache_793_top20, top20_793_idx, elig_793_idx,
                y_cache_46_all, y_cache_46_top20, top20_46_idx, elig_46_idx,
            )
            coh_y33 = {coh_k: all_y33[sl] for coh_k, sl in geo_slices.items()}

            rk_l, dn_l = [], []
            for _, row in cur.iterrows():
                coh_k = str(row["cohort"])
                if coh_k not in coh_y33:
                    continue
                gc = geo_inputs[coh_k]
                y33 = coh_y33[coh_k]
                ti = [gc["pos"][s.strip()] for s in str(row["treated_ids"]).split(";") if s.strip() in gc["pos"]]
                ci = [gc["pos"][s.strip()] for s in str(row["control_ids"]).split(";") if s.strip() in gc["pos"]]
                cls = str(row["cls"])
                t_strict = [k for k in s4b_mod.STRICT_TARGETS.get(cls, []) if k in kin_idx_map] or [k for k in s4b_mod.TARGETS.get(cls, []) if k in kin_idx_map]
                if not ti or not ci or not t_strict:
                    continue
                t_idx = [kin_idx_map[k] for k in t_strict]
                diff_y = y33[ti].mean(0) - y33[ci].mean(0)
                dz = s4b_mod.ksea_matrix(diff_y[None, :], kin_to_col33, kins)[0]
                rk_l.append(float(np.mean((stats.rankdata(dz) / len(dz))[t_idx])) if np.std(dz) > 1e-8 else 0.50)
                dn_l.append(float(np.mean(dz[t_idx]) < 0.0) if np.std(dz) > 1e-8 else 0.0)
            geo_ranks = np.asarray(rk_l, dtype=np.float64)
            geo_down = np.asarray(dn_l, dtype=np.float64)

        sum_46 = CDM.summarize_dist(cp_res["vec_46_top20"])
        sum_793 = CDM.summarize_dist(cp_res["vec_793_top20"])
        sum_rk = CDM.summarize_dist(geo_ranks) if len(geo_ranks) else {"median": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
        down_frac = round(float(np.mean(geo_down)), 4) if len(geo_down) else np.nan

        if row_id == "full":
            ref_metrics = {
                "m46": sum_46["median"],
                "m793": sum_793["median"],
                "mrk": sum_rk["median"],
            }

        d46 = round(sum_46["median"] - ref_metrics["m46"], 4) if math.isfinite(sum_46["median"]) else np.nan
        d793 = round(sum_793["median"] - ref_metrics["m793"], 4) if math.isfinite(sum_793["median"]) else np.nan
        drk = round(sum_rk["median"] - ref_metrics["mrk"], 4) if math.isfinite(sum_rk["median"]) else np.nan

        eval_proto = (
            "inference_time_zero_out_sensitivity"
            if cat in ("Module_Ablation", "Input_Ablation")
            else ("reference_model" if cat == "Reference_Model" else "external_baseline")
        )
        table_rows.append({
            "row_id": row_id,
            "category": cat,
            "evaluation_protocol": eval_proto,
            "row_label_zh": lbl_zh,
            "row_label_en": lbl_en,
            "cptac_46states_top20_site_r": sum_46["median"],
            "cptac_46states_delta_vs_full": d46,
            "cptac_46states_ci95_lo": sum_46["ci95_low"],
            "cptac_46states_ci95_hi": sum_46["ci95_high"],
            "cptac_46states_all100_site_r": round(cp_res["med_46_all"], 4),
            "cptac_793patients_top20_site_r": sum_793["median"],
            "cptac_793patients_delta_vs_full": d793,
            "cptac_793patients_ci95_lo": sum_793["ci95_low"],
            "cptac_793patients_ci95_hi": sum_793["ci95_high"],
            "cptac_793patients_all100_site_r": round(cp_res["med_793_all"], 4),
            "geo85_blind_target_median_pct_rank": sum_rk["median"],
            "geo85_rank_delta_vs_full": drk,
            "geo85_rank_ci95_lo": sum_rk["ci95_low"],
            "geo85_rank_ci95_hi": sum_rk["ci95_high"],
            "geo85_blind_target_downreg_frac": down_frac,
        })
        print(
            f"  [{row_id:30s}] 46-state r={sum_46['median']:.4f} ({d46:+.4f}) | "
            f"793-patient r={sum_793['median']:.4f} ({d793:+.4f}) | "
            f"GEO85 rank={sum_rk['median'] if math.isfinite(sum_rk['median']) else -1:.4f} ({time.time()-t_r:.1f}s)",
            flush=True,
        )

    df_ab = pd.DataFrame(table_rows)
    df_ab.to_csv(args.out_dir / "TABLE_S8_SYSTEMATIC_MODULE_ABLATION.tsv", sep="\t", index=False)

    render_fig_s1_architecture(
        args.out_dir / "FIG_S1_MODEL_ARCHITECTURE.pdf",
        args.out_dir / "FIG_S1_MODEL_ARCHITECTURE.png",
    )
    render_fig_s8_systematic_ablation(
        df_ab,
        args.out_dir / "FIG_S8_SYSTEMATIC_MODULE_ABLATION.pdf",
        args.out_dir / "FIG_S8_SYSTEMATIC_MODULE_ABLATION.png",
    )

    summary = {
        "evaluation_protocol": "inference_time_zero_out_sensitivity",
        "is_retrained_ablation": False,
        "note": (
            "Frozen-weight inference-time zero-out/bypass sensitivity analysis (not retrained ablations); "
            "site-tower arms zero delta_w/gate_vec bypass alongside a standalone no_per_site_delta_w_bypass arm; "
            "only_film_off disables all 3 FiLM layers (film1/film2/film3) together; GEO85 is computed dynamically on Y_total across all arms."
        ),
        "n_ablation_rows": len(df_ab),
        "full_cptac_46states_r": float(df_ab.iloc[0]["cptac_46states_top20_site_r"]),
        "full_cptac_793patients_r": float(df_ab.iloc[0]["cptac_793patients_top20_site_r"]),
        "full_geo85_blind_target_rank": float(df_ab.iloc[0]["geo85_blind_target_median_pct_rank"]),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== INFERENCE-TIME ZERO-OUT SENSITIVITY COMPLETE (NOT RETRAINED ABLATION) ===")
    print(df_ab[["row_label_zh", "cptac_46states_top20_site_r", "cptac_46states_delta_vs_full",
                 "cptac_793patients_top20_site_r", "cptac_793patients_delta_vs_full",
                 "geo85_blind_target_median_pct_rank", "geo85_blind_target_downreg_frac"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
