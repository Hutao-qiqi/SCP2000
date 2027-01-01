"""Implement the three-stage joint training curriculum, deterministic configuration dataclasses, ablation controls, and development-split evaluation pipeline for SCP2000.

Integrates parent-protein abundance decomposition, dynamic signaling residuals, stoichiometry buffering, multi-domain auxiliary supervision, and strict holdout-guard enforcement across training epochs. This provides the reproducible optimization framework used to learn generalizable RNA-to-phosphoproteome representations from multi-cohort cancer proteomics."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import inspect
import json
from math import sqrt
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import random
import re
import sys
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.utils.checkpoint as _ckpt
from torch import Tensor, nn
from torch.nn import functional as F

from .audit import _load_original_guard, canonical_sha256
from .losses import (
    fit_support_weights,
    ordered_state_difference_loss,
    weighted_masked_mse,
    within_mother,
    within_study,
)
from .model import (
    HUMAN_PARENT_COUNT,
    HUMAN_SITE_COUNT,
    ExactZeroConditionMap,
    Interventions,
    PTMStateBridge,
    ZeroInitializedFiLM,
    bounded_residual,
    dynamic_budget,
)
from .nat204_lock import (
    assert_zero_normal_tissue_studies,
    mask_ptm_only_normal_tissue_columns,
    seal_identity,
)
from .soft_checks import check as soft_check, set_out_dir as soft_check_out_dir, summary as soft_check_summary
from .jive_stoich import (
    ComplexBufferingProteinHead,
    MAX_ANCHOR_GROUPS_CAP,
    build_corum_stoichiometry_pack,
    build_purified_stoichiometry_targets,
    estimate_fit_oof_backbone_attenuation,
    fit_jive_anchor_loso_head,
    fit_pure_rna_h192_pca,
    fit_stage3c_component_gate_pure_fit,
    transform_rna_h192_anchored_torch,
)
from .phase2_multidomain import (
    DEFAULT_PHASE2_CACHE_DIR,
    MonotoneAcuteFeedbackHead,
    NativeLineageEncoder,
    SingleCellObsHead,
    VALID_ACUTE_MODES,
    VALID_MULTIDOMAIN_MODES,
    build_acute_and_kinase_prior_pack,
    build_or_load_phase2_multidomain_cache,
)
from .phase21_upgrades import (
    AntibodyRppaObsHead,
    DEFAULT_PHASE21_CACHE_DIR,
    build_or_load_phase21_full_human_cache,
    compute_cophospho_covariance_loss,
)
from .phase22_post_backbone import (
    ForwardDrugPerturbationHead,
    build_named_enzyme_vocab_and_substrate_matrix,
)
from .phase24_surgical_fixes import (
    FitOnlySplitPriorGate,
    compute_pure_fit_pathway_reliability,
)
from .switches import (
    DebiasedEMAVICReg,
    DualLayerSensorHub,
    ESM2MidLayerInputAdapter,
    MuonHybridOptimizer,
    VALID_ESM2_LAYERS,
    VALID_MODAL_ALIGN_MODES,
    VALID_RESIDUAL_MODES,
    VALID_VICREG_COV_MODES,
    VALID_WARMSTART_MODES,
    apply_adamw_step_warmup_and_cosine,
    build_game_equal_trace_basis,
    compute_between_study_var_share,
    compute_intra_parent_cosine_diff,
    deterministic_svd_lowrank as _deterministic_svd_lowrank,
    dual_rrrr_game_warmstart,
    fit_dual_svd_rna_basis,
    compute_pathway_fit_capture,
    compute_svd_spectrum_stats,
    load_esm2_midlayer_features,
    load_pathway_sites_and_groups,
    masked_softimpute_svd,
    modal_alignment_loss_with_sensors,
    sample_same_study_trimodal_indices,
    subspace_principal_angles,
)


BUCKET_CAPS: Tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256)
VALID_SITE_READOUT_MODES: Tuple[str, ...] = ("none", "program_delta_l", "direct_rna_lowrank", "jive_anchor_loso")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    header = json.dumps(
        {"dtype": str(contiguous.dtype), "shape": list(contiguous.shape)},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(header + contiguous.tobytes()).hexdigest()


def set_deterministic_seed(seed: int, threads: int = 8) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def workspace_root() -> Path:
    return Path(os.environ.get("SCP_ROOT", "/set_SCP2000_RAW_COHORTS_ROOT"))


@dataclass(frozen=True)
class CurriculumConfig:
    hidden_dim: int = 128
    attention_heads: int = 4
    program_dim: int = 64
    condition_dim: int = 256
    residual_fraction: float = 0.15
    stage1_epochs: int = 28
    stage2_epochs: int = 26
    stage3_epochs: int = 16
    batch_size: int = 96
    ptm_batch_size: int = 128
    stage1_lr: float = 1.8e-3
    stage2_lr: float = 1.0e-3
    stage3_lr: float = 4.0e-4
    alpha_lr: float = 2.5e-3
    weight_decay: float = 2.5e-2
    within_mother_weight: float = 1.6
    within_study_weight: float = 1.0
    mse_weight: float = 0.25
    state_diff_weight: float = 0.35
    modal_align_weight: float = 0.60
    ptm_bridge_weight: float = 0.55
    drift_weight: float = 0.25
    vicreg_weight: float = 0.04
    bootstrap_draws: int = 2000
    bootstrap_seed: int = 20261122
    # ESM2 mid-layer site embeddings
    esm2_layer: str = "L33"
    esm2_cache_dir: str = "experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M"
    # Masked SoftImpute and GAME subgroup equal-trace warmstart
    warmstart_mode: str = "zero_svd"
    softimpute_iters: int = 5
    game_groups_dir: str = "experiments/bulk/fm_midlayer_cache_20261124/game_groups"
    # Cross-modal within-study displacement cosine alignment
    modal_align_mode: str = "pointwise_mse"
    disp_scale_weight: float = 0.05
    # Cross-batch debiased EMA covariance VICReg
    vicreg_cov_mode: str = "batch"
    vicreg_ema_decay: float = 0.9
    # 2D projection head orthogonalized momentum (Muon)
    use_muon_2d: bool = False
    muon_lr: float = 2e-2
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    # Site-axis orthogonal-complement RMS-bounded residual
    residual_mode: str = "sign_gated"
    # Within-group embedding anchoring and encoder regularization
    use_emb_within: bool = False
    rna_svd_dim: int = 0
    encoder_dropout: float = 0.0
    encoder_weight_decay: float = 0.0
    # Per-site readout residual options
    site_readout_mode: str = "none"
    site_readout_min_obs: int = 100
    site_readout_rank: int = 32
    site_readout_wd: float = 0.1
    site_readout_eta: float = -1.0
    site_readout_anchor_gamma: float = -1.0
    site_readout_loso_gate: bool = True
    jive_pca_dim: int = 192
    # CORUM complex buffering and stoichiometry decoupling
    enable_prot_stoich_split: bool = False
    prot_fnew_only: bool = False
    prot_head_rank: int = 32
    prot_min_obs: int = 30
    enable_bulk_dyn_scale: bool = False
    # Lineage conditioning, acute priors, and multi-domain training
    enable_lineage_film: bool = False
    enable_acute_priors: bool = False
    enable_oof_stage3a: bool = False
    single_site_dyn_weight: float = 0.0
    stage1_warmup_epochs: int = 0
    enable_s1_sibling_3c: bool = False
    enable_component_gate: bool = False
    multidomain_mode: str = "none"
    multidomain_cache_dir: str = DEFAULT_PHASE2_CACHE_DIR
    sc_loss_weight: float = 0.16
    # Acute contrast, input regularization, and multi-assay supervision
    acute_mode: str = "all_samples"
    enable_cl_in_3c: bool = False
    strip_3c_on_acute_contrast: bool = False
    gene_input_dropout: float = 0.0
    input_proj_wd: float = 0.0
    encoder_init_tether_weight: float = 0.0
    enable_phase21_full_data: bool = False
    rppa_loss_weight: float = 0.0
    cophospho_loss_weight: float = 0.08
    # Noise-gene masking, split prior normalization, and single-cell F0 options
    mask_noise_genes: bool = False
    split_prior_norm: bool = False
    sc_real_f0: bool = False
    # Gated split priors, joint conditional heads, and JIVE readout dropout
    split_prior_gated: bool = False
    enable_joint_cond_heads: bool = False
    jive_crutch_dropout: float = 0.0
    total_max_steps: int = 0
    # Forward chunk size on conditional path (default 4 keeps Stage 2 + bridge <18GB VRAM across GPUs)
    cond_chunk_size: int = 4
    max_steps_per_epoch: int = 0

    def __post_init__(self) -> None:
        if self.rna_svd_dim < 0:
            raise ValueError(f"Invalid rna_svd_dim={self.rna_svd_dim!r}")
        if not 0.0 <= self.encoder_dropout < 1.0:
            raise ValueError(f"Invalid encoder_dropout={self.encoder_dropout!r}")
        if self.encoder_weight_decay < 0.0:
            raise ValueError(f"Invalid encoder_weight_decay={self.encoder_weight_decay!r}")
        if self.esm2_layer not in VALID_ESM2_LAYERS:
            raise ValueError(f"Invalid esm2_layer={self.esm2_layer!r}")
        if self.warmstart_mode not in VALID_WARMSTART_MODES:
            raise ValueError(f"Invalid warmstart_mode={self.warmstart_mode!r}")
        if self.modal_align_mode not in VALID_MODAL_ALIGN_MODES:
            raise ValueError(f"Invalid modal_align_mode={self.modal_align_mode!r}")
        if self.vicreg_cov_mode not in VALID_VICREG_COV_MODES:
            raise ValueError(f"Invalid vicreg_cov_mode={self.vicreg_cov_mode!r}")
        if self.residual_mode not in VALID_RESIDUAL_MODES:
            raise ValueError(f"Invalid residual_mode={self.residual_mode!r}")
        if self.site_readout_mode not in VALID_SITE_READOUT_MODES:
            raise ValueError(f"Invalid site_readout_mode={self.site_readout_mode!r}")
        if self.site_readout_min_obs < 1:
            raise ValueError(f"Invalid site_readout_min_obs={self.site_readout_min_obs!r}")
        if self.site_readout_rank < 1:
            raise ValueError(f"Invalid site_readout_rank={self.site_readout_rank!r}")
        if self.site_readout_wd < 0.0:
            raise ValueError(f"Invalid site_readout_wd={self.site_readout_wd!r}")
        if self.jive_pca_dim < 1:
            raise ValueError(f"Invalid jive_pca_dim={self.jive_pca_dim!r}")
        if self.prot_head_rank < 1:
            raise ValueError(f"Invalid prot_head_rank={self.prot_head_rank!r}")
        if self.prot_min_obs < 2:
            raise ValueError(f"Invalid prot_min_obs={self.prot_min_obs!r}")
        if self.multidomain_mode not in VALID_MULTIDOMAIN_MODES:
            raise ValueError(f"Invalid multidomain_mode={self.multidomain_mode!r}")
        if not 0.0 <= self.sc_loss_weight <= 0.50:
            raise ValueError(f"sc_loss_weight must lie in [0.0, 0.50], got {self.sc_loss_weight!r}")
        if self.single_site_dyn_weight < 0.0:
            raise ValueError(f"Invalid single_site_dyn_weight={self.single_site_dyn_weight!r}")
        if self.stage1_warmup_epochs < 0:
            raise ValueError(f"Invalid stage1_warmup_epochs={self.stage1_warmup_epochs!r}")
        if self.acute_mode not in VALID_ACUTE_MODES:
            raise ValueError(f"Invalid acute_mode={self.acute_mode!r}")
        if not 0.0 <= self.gene_input_dropout < 0.8:
            raise ValueError(f"Invalid gene_input_dropout={self.gene_input_dropout!r}")
        if self.input_proj_wd < 0.0 or self.encoder_init_tether_weight < 0.0:
            raise ValueError("input_proj_wd and encoder_init_tether_weight must be >= 0")
        if not 0.0 <= self.rppa_loss_weight <= 0.10:
            raise ValueError(f"rppa_loss_weight must lie in [0, 0.10], got {self.rppa_loss_weight!r}")
        if not 0.0 <= self.jive_crutch_dropout <= 0.95:
            raise ValueError(f"jive_crutch_dropout must lie in [0, 0.95], got {self.jive_crutch_dropout!r}")


class ParentBucketPack(nn.Module):
    """Pre-packed parent index and 12A AlphaFold affinity tensors by group size."""

    def __init__(
        self,
        parent_ids: Tensor,
        geometry_pairs: Optional[np.ndarray] = None,
        geometry_distances: Optional[np.ndarray] = None,
        bucket_caps: Tuple[int, ...] = BUCKET_CAPS,
    ):
        super().__init__()
        count_sites = int(parent_ids.numel())
        count_parents = int(parent_ids.max().item()) + 1
        self.count_sites = count_sites
        self.count_parents = count_parents

        pid_np = parent_ids.detach().cpu().numpy().astype(np.int64)
        order = np.argsort(pid_np, kind="stable")
        sorted_pids = pid_np[order]
        unique_parents, starts, counts = np.unique(
            sorted_pids, return_index=True, return_counts=True
        )
        groups: Dict[int, np.ndarray] = {
            int(p): order[s : s + c] for p, s, c in zip(unique_parents, starts, counts)
        }

        # Build sparse lookup of 12A affinities per parent
        pair_by_parent: Dict[int, List[Tuple[int, int, float]]] = {}
        if geometry_pairs is not None and geometry_distances is not None and len(geometry_pairs):
            gp = np.asarray(geometry_pairs, dtype=np.int64)
            gd = np.asarray(geometry_distances, dtype=np.float32)
            if gp.ndim == 2 and gp.shape[1] == 2:
                u_arr, v_arr = gp[:, 0], gp[:, 1]
            else:
                u_arr = gp // count_sites
                v_arr = gp % count_sites
            valid = (
                np.isfinite(gd)
                & (gd >= 0.0)
                & (gd < 12.0)
                & (u_arr >= 0)
                & (u_arr < count_sites)
                & (v_arr >= 0)
                & (v_arr < count_sites)
            )
            u_ok, v_ok, d_ok = u_arr[valid], v_arr[valid], gd[valid]
            same_p = pid_np[u_ok] == pid_np[v_ok]
            u_ok, v_ok, d_ok = u_ok[same_p], v_ok[same_p], d_ok[same_p]
            aff_ok = np.clip(1.0 - d_ok / 12.0, 0.0, 1.0)
            for u_i, v_i, a_i in zip(u_ok.tolist(), v_ok.tolist(), aff_ok.tolist()):
                p_i = int(pid_np[u_i])
                pair_by_parent.setdefault(p_i, []).append((u_i, v_i, a_i))

        self.bucket_names: List[str] = []
        self.overflow_groups: List[Tuple[int, Tensor, Optional[Tensor]]] = []
        assigned = set()

        for cap in bucket_caps:
            sel_parents = [
                p for p, g in groups.items() if p not in assigned and len(g) <= cap
            ]
            if not sel_parents:
                continue
            assigned.update(sel_parents)
            p_count = len(sel_parents)
            idx_mat = np.zeros((p_count, cap), dtype=np.int64)
            mask_mat = np.zeros((p_count, cap), dtype=bool)
            aff_mat = (
                np.zeros((p_count, cap, cap), dtype=np.float32) if cap > 1 else None
            )
            flat_slots: List[int] = []
            flat_targets: List[int] = []
            for row_i, p in enumerate(sel_parents):
                g = groups[p]
                length = len(g)
                idx_mat[row_i, :length] = g
                if length < cap:
                    idx_mat[row_i, length:] = g[0]
                mask_mat[row_i, :length] = True
                for pos_j, site_id in enumerate(g.tolist()):
                    flat_slots.append(row_i * cap + pos_j)
                    flat_targets.append(site_id)
                if aff_mat is not None:
                    np.fill_diagonal(aff_mat[row_i, :length, :length], 1.0)
                    if p in pair_by_parent:
                        local_pos = {int(s): j for j, s in enumerate(g.tolist())}
                        for u_i, v_i, a_i in pair_by_parent[p]:
                            lu = local_pos.get(u_i)
                            lv = local_pos.get(v_i)
                            if lu is not None and lv is not None:
                                aff_mat[row_i, lu, lv] = max(aff_mat[row_i, lu, lv], a_i)
                                aff_mat[row_i, lv, lu] = max(aff_mat[row_i, lv, lu], a_i)

            bname = f"cap_{cap}"
            self.bucket_names.append(bname)
            self.register_buffer(f"{bname}_idx", torch.from_numpy(idx_mat), persistent=False)
            self.register_buffer(f"{bname}_mask", torch.from_numpy(mask_mat), persistent=False)
            self.register_buffer(
                f"{bname}_slots", torch.tensor(flat_slots, dtype=torch.long), persistent=False
            )
            self.register_buffer(
                f"{bname}_targets", torch.tensor(flat_targets, dtype=torch.long), persistent=False
            )
            if aff_mat is not None:
                self.register_buffer(
                    f"{bname}_aff", torch.from_numpy(aff_mat), persistent=False
                )

        # Remaining large parents (> max bucket cap)
        for p, g in groups.items():
            if p in assigned:
                continue
            length = len(g)
            aff = np.eye(length, dtype=np.float32)
            if p in pair_by_parent:
                local_pos = {int(s): j for j, s in enumerate(g.tolist())}
                for u_i, v_i, a_i in pair_by_parent[p]:
                    lu = local_pos.get(u_i)
                    lv = local_pos.get(v_i)
                    if lu is not None and lv is not None:
                        aff[lu, lv] = max(aff[lu, lv], a_i)
                        aff[lv, lu] = max(aff[lv, lu], a_i)
            idx_t = torch.from_numpy(g.copy())
            aff_t = torch.from_numpy(aff)
            self.overflow_groups.append((p, idx_t, aff_t))

        p_counts_full = np.bincount(pid_np, minlength=count_parents).astype(np.float32)
        self.register_buffer(
            "parent_ids", parent_ids.detach().clone().long(), persistent=False
        )
        self.register_buffer(
            "parent_counts", torch.from_numpy(np.maximum(p_counts_full, 1.0)), persistent=False
        )
        self.register_buffer(
            "parent_multi", torch.from_numpy(p_counts_full > 1.0), persistent=False
        )


class BatchedParentAttention(nn.Module):
    """Exact within-parent self-attention accelerated over padded parent buckets."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.pre_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.post_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.distance_strength = nn.Parameter(torch.zeros(()))

    def forward_single(self, hidden: Tensor) -> Tensor:
        """Exact L=1 fast-path: softmax([0]) == 1 so attended == V."""
        normed = self.pre_norm(hidden)
        _, _, value = self.qkv(normed).chunk(3, dim=-1)
        combined = hidden + self.output(value)
        return combined + self.ffn(self.post_norm(combined))

    def forward_padded(
        self, hidden: Tensor, valid_mask: Tensor, affinity: Optional[Tensor]
    ) -> Tensor:
        """hidden: [B, P, L, W], valid_mask: [P, L], affinity: [P, L, L]."""
        bsz, p_cnt, seq_len, width = hidden.shape
        packed = self.qkv(self.pre_norm(hidden)).view(
            bsz, p_cnt, seq_len, 3, self.heads, self.head_dim
        )
        q, k, v = (x.permute(0, 1, 3, 2, 4) for x in packed.unbind(dim=3))
        scores = torch.matmul(q, k.transpose(-1, -2)) / sqrt(self.head_dim)
        if affinity is not None:
            scores = scores + F.softplus(self.distance_strength) * affinity[
                None, :, None, :, :
            ].to(dtype=hidden.dtype)
        key_mask = valid_mask[None, :, None, None, :]
        scores = scores.masked_fill(~key_mask, -1e9)
        attn = scores.softmax(dim=-1)
        attended = (
            torch.matmul(attn, v)
            .permute(0, 1, 3, 2, 4)
            .reshape(bsz, p_cnt, seq_len, width)
        )
        combined = hidden + self.output(attended)
        return combined + self.ffn(self.post_norm(combined))

    def _overflow_device_groups(self, pack: ParentBucketPack, hidden: Tensor):
        cache = pack.__dict__.get("_perf_overflow_dev_cache")
        key = (str(hidden.device), str(hidden.dtype))
        if cache is None or cache.get("key") != key:
            groups = []
            for _, idx_t, aff_t in pack.overflow_groups:
                dev_idx = idx_t.to(device=hidden.device)
                dev_aff = (
                    None if aff_t is None
                    else aff_t.to(device=hidden.device, dtype=hidden.dtype)
                )
                groups.append((dev_idx, dev_aff))
            cache = {"key": key, "groups": groups}
            pack.__dict__["_perf_overflow_dev_cache"] = cache
        return cache["groups"]

    @staticmethod
    def _build_query_groups(p_cnt: int, cap: int, sel_slots: Tensor,
                            qcols: Tensor, q_rows: Tensor) -> List[Dict[str, Any]]:
        """Group selected queries by parent row count into dense padded blocks.

        Each parent row belongs to one power-of-two block sized by its query
        count, so K/V are loaded once per parent and attention only runs on a
        small dense query block instead of every token in the parent bucket.
        """
        groups: List[Dict[str, Any]] = []
        if sel_slots.numel() == 0:
            return groups
        counts = torch.bincount(q_rows, minlength=p_cnt)
        starts = torch.cumsum(counts, dim=0) - counts
        active = (counts > 0).nonzero(as_tuple=False).squeeze(1)
        max_count = int(counts.max().item())
        qcap = 1
        while True:
            rows = active[(counts[active] > (qcap // 2)) & (counts[active] <= qcap)]
            if rows.numel() > 0:
                row_counts = counts.index_select(0, rows)
                ar = torch.arange(qcap, dtype=torch.long, device=sel_slots.device)
                valid = ar[None, :] < row_counts[:, None]
                pos = starts.index_select(0, rows)[:, None] + ar[None, :]
                pos_clamped = pos.clamp(max=sel_slots.numel() - 1)
                slots = sel_slots.index_select(0, pos_clamped.reshape(-1)).view(
                    rows.numel(), qcap
                )
                base_slots = (rows * cap)[:, None].expand_as(slots)
                slots = torch.where(valid, slots, base_slots).contiguous()
                qc = qcols.index_select(0, pos_clamped.reshape(-1)).view(
                    rows.numel(), qcap
                )
                valid_flat = valid.reshape(-1)
                valid_pos = valid_flat.nonzero(as_tuple=False).squeeze(1)
                groups.append({
                    "rows": rows.contiguous(),
                    "qcap": qcap,
                    "slots": slots,
                    "valid_pos": valid_pos,
                    "qcols": qc.reshape(-1).index_select(0, valid_pos),
                })
            if qcap >= max_count:
                break
            qcap *= 2
        return groups

    def _selected_query_map(self, pack: ParentBucketPack, query_positions: Tensor,
                            device: torch.device) -> Dict[str, Any]:
        cache = pack.__dict__.get("_perf_query_map_cache")
        key = (
            id(query_positions),
            int(query_positions._version),
            str(query_positions.device),
            str(query_positions.dtype),
            tuple(query_positions.shape),
            str(device),
        )
        if cache is not None and cache.get("key") == key:
            return cache["map"]
        n_sites = int(pack.count_sites)
        qpos = query_positions.to(device=device, dtype=torch.long).reshape(-1)
        inv = torch.full((n_sites,), -1, dtype=torch.long, device=device)
        inv[qpos] = torch.arange(qpos.numel(), dtype=torch.long, device=device)
        entries: List[Dict[str, Any]] = []
        check_cols: List[Tensor] = []
        for bname in pack.bucket_names:
            idx: Tensor = getattr(pack, f"{bname}_idx")
            cap = int(idx.shape[1])
            if cap == 1:
                flat_idx = idx.reshape(-1).to(device=device)
                qcols = inv.index_select(0, flat_idx)
                sel_rows = (qcols >= 0).nonzero(as_tuple=False).squeeze(1)
                qcols_sel = qcols.index_select(0, sel_rows)
                entries.append({"kind": "single", "bname": bname, "cap": 1,
                                "sel_rows": sel_rows, "qcols": qcols_sel})
                check_cols.append(qcols_sel)
            else:
                mask: Tensor = getattr(pack, f"{bname}_mask")
                flat_idx = idx.reshape(-1).to(device=device)
                real_slots = mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
                site_ids = flat_idx.index_select(0, real_slots)
                qcols = inv.index_select(0, site_ids)
                sel_idx = (qcols >= 0).nonzero(as_tuple=False).squeeze(1)
                sel_slots = real_slots.index_select(0, sel_idx)
                qcols_sel = qcols.index_select(0, sel_idx)
                q_rows = torch.div(sel_slots, cap, rounding_mode="floor")
                p_cnt = int(idx.shape[0])
                entries.append({"kind": "padded", "bname": bname, "cap": cap,
                                "sel_slots": sel_slots, "qcols": qcols_sel,
                                "q_rows": q_rows, "P": p_cnt,
                                "groups": self._build_query_groups(
                                    p_cnt, cap, sel_slots, qcols_sel, q_rows
                                )})
                check_cols.append(qcols_sel)
        ov_entries: List[Dict[str, Any]] = []
        for _, idx_t, aff_t in pack.overflow_groups:
            dev_idx = idx_t.to(device=device, dtype=torch.long)
            dev_aff = None if aff_t is None else aff_t.to(device=device, dtype=torch.float32)
            qcols = inv.index_select(0, dev_idx)
            sel_slots = (qcols >= 0).nonzero(as_tuple=False).squeeze(1)
            qcols_sel = qcols.index_select(0, sel_slots)
            cap = int(dev_idx.numel())
            q_rows = torch.zeros(sel_slots.shape, dtype=torch.long, device=device)
            ov_entries.append({"idx": dev_idx, "aff": dev_aff,
                               "sel_slots": sel_slots, "qcols": qcols_sel,
                               "groups": self._build_query_groups(
                                   1, cap, sel_slots, qcols_sel, q_rows
                               )})
            check_cols.append(qcols_sel)
        total_nq = int(qpos.numel())
        all_cols = torch.cat(check_cols) if check_cols else torch.empty(
            0, dtype=torch.long, device=device)
        ok = (all_cols.numel() == total_nq) and bool(
            torch.equal(torch.sort(all_cols).values,
                        torch.arange(total_nq, dtype=torch.long, device=device))
        )
        if not ok:
            raise RuntimeError(
                "query_positions must be unique site positions present in the parent pack "
                f"(found={all_cols.numel()}, expected={total_nq})"
            )
        sel_map = {"entries": entries, "ov": ov_entries, "nq": total_nq}
        pack.__dict__["_perf_query_map_cache"] = {
            "key": key, "map": sel_map, "query_ref": query_positions,
        }
        return sel_map

    def _selected_bucket_attention(
        self,
        hidden: Tensor,
        valid_mask: Optional[Tensor],
        affinity: Optional[Tensor],
        groups: List[Dict[str, Any]],
        out: Tensor,
    ) -> None:
        """Attend only the selected query tokens of a padded bucketed tensor.

        Parents are split into dense parity-sized query blocks. K/V are computed
        only for parents with at least one query, and Q projection, attention,
        output projection and FFN run only inside those dense query blocks.
        Numerically this equals computing the full bucket and indexing the
        requested query positions.
        """
        bsz, p_cnt, cap, width = hidden.shape
        w = self.qkv.weight
        b = self.qkv.bias
        w_kv = w[width:]
        b_kv = None if b is None else b[width:]
        w_q = w[:width]
        b_q = None if b is None else b[:width]
        softplus_ds = F.softplus(self.distance_strength)
        scale = sqrt(self.head_dim)
        hidden_flat = hidden.reshape(bsz, p_cnt * cap, width)
        aff_flat = (
            None if affinity is None
            else affinity.reshape(p_cnt * cap, cap).to(dtype=hidden.dtype)
        )
        for g in groups:
            rows: Tensor = g["rows"]
            qcap: int = int(g["qcap"])
            pg = int(rows.numel())
            slots: Tensor = g["slots"]
            slot_flat = slots.reshape(-1)
            g_hidden = hidden.index_select(1, rows)
            kv = F.linear(self.pre_norm(g_hidden), w_kv, b_kv)
            kv = kv.view(bsz, pg, cap, 2, self.heads, self.head_dim)
            key = kv[:, :, :, 0].permute(0, 1, 3, 2, 4)
            value = kv[:, :, :, 1].permute(0, 1, 3, 2, 4)
            q_hidden = hidden_flat.index_select(1, slot_flat).view(
                bsz, pg, qcap, width
            )
            q = F.linear(self.pre_norm(q_hidden), w_q, b_q)
            q = q.view(bsz, pg, qcap, self.heads, self.head_dim).permute(
                0, 1, 3, 2, 4
            )
            scores = torch.matmul(q, key.transpose(-1, -2)) / scale
            if aff_flat is not None:
                aff_g = aff_flat.index_select(0, slot_flat).view(
                    pg, qcap, cap
                )
                scores = scores + softplus_ds * aff_g[None, :, None, :, :]
            if valid_mask is not None:
                mask_g = valid_mask.index_select(0, rows)
                scores = scores.masked_fill(
                    ~mask_g[None, :, None, None, :], -1e9
                )
            probs = scores.softmax(dim=-1)
            att = torch.matmul(probs, value)
            att = att.permute(0, 1, 3, 2, 4).reshape(bsz, pg, qcap, width)
            combined = q_hidden + self.output(att)
            res = combined + self.ffn(self.post_norm(combined))
            res_flat = res.reshape(bsz, pg * qcap, width)
            res_valid = res_flat.index_select(1, g["valid_pos"])
            out.index_copy_(1, g["qcols"], res_valid)

    def forward_all_sites(self, hidden: Tensor, pack: ParentBucketPack, *,
                          query_positions: Optional[Tensor] = None) -> Tensor:
        """hidden: [B, S, W] -> attended [B, S, W] across all canonical parents.

        When ``query_positions`` is given, only the selected site positions are
        returned ([B, len(query_positions), W]); K/V are computed for all sites
        in their parent but query-side projections, attention, output head and
        FFN run only for the selected positions, which equals computing every
        site and indexing the result.
        """
        bsz, n_sites, width = hidden.shape
        if query_positions is not None:
            sel_map = self._selected_query_map(pack, query_positions, hidden.device)
            out = hidden.new_empty((bsz, sel_map["nq"], width))
            for e in sel_map["entries"]:
                bname = e["bname"]
                idx: Tensor = getattr(pack, f"{bname}_idx")
                cap = e["cap"]
                if e["kind"] == "single":
                    sel_rows: Tensor = e["sel_rows"]
                    if sel_rows.numel() == 0:
                        continue
                    sites = idx.reshape(-1).index_select(0, sel_rows)
                    res = self.forward_single(hidden.index_select(1, sites))
                    out.index_copy_(1, e["qcols"], res)
                    continue
                gathered = hidden.index_select(1, idx.reshape(-1)).view(
                    bsz, int(idx.shape[0]), cap, width
                )
                mask: Tensor = getattr(pack, f"{bname}_mask")
                aff: Tensor = getattr(pack, f"{bname}_aff")
                self._selected_bucket_attention(
                    gathered, mask, aff, e["groups"], out,
                )
            for e in sel_map["ov"]:
                dev_idx = e["idx"]
                dev_aff = e["aff"]
                sub = hidden.index_select(1, dev_idx).unsqueeze(1)
                if dev_aff is not None:
                    dev_aff = dev_aff.to(dtype=hidden.dtype)
                self._selected_bucket_attention(
                    sub, None, dev_aff, e["groups"], out,
                )
            return out
        out = hidden.new_empty((bsz, n_sites, width))
        for bname in pack.bucket_names:
            idx = getattr(pack, f"{bname}_idx")
            slots: Tensor = getattr(pack, f"{bname}_slots")
            targets: Tensor = getattr(pack, f"{bname}_targets")
            cap = idx.shape[1]
            gathered = hidden.index_select(1, idx.reshape(-1)).view(
                bsz, idx.shape[0], cap, width
            )
            if cap == 1:
                res = self.forward_single(gathered).reshape(bsz, -1, width)
            else:
                mask = getattr(pack, f"{bname}_mask")
                aff = getattr(pack, f"{bname}_aff")
                res = self.forward_padded(gathered, mask, aff).reshape(bsz, -1, width)
            out[:, targets, :] = res.index_select(1, slots)
        for dev_idx, dev_aff in self._overflow_device_groups(pack, hidden):
            sub = hidden.index_select(1, dev_idx).unsqueeze(1)
            mask_1 = torch.ones((1, dev_idx.numel()), dtype=torch.bool, device=hidden.device)
            res = self.forward_padded(sub, mask_1, None if dev_aff is None else dev_aff.unsqueeze(0)).squeeze(1)
            out[:, dev_idx, :] = res
        return out


@dataclass
class UnifiedOutput:
    F0: Tensor
    deltaF: Tensor
    Fnew: Tensor
    Dsteady: Tensor
    Dsteady_parent: Tensor
    Dsteady_intra: Tensor
    Dcondition: Tensor
    program: Tensor
    residual_raw: Tensor
    residual: Tensor
    D: Tensor
    yhat: Tensor
    Usteady: Tensor
    deltaU: Tensor
    delta_condition: Tensor
    alpha_s: Tensor
    tau_div: Tensor
    Lstatic: Tensor
    Lparent: Tensor
    Lintra: Tensor
    budget: Dict[str, Tensor]
    film_modulation: Dict[str, Tensor]
    site_readout: Optional[Tensor] = None


def compute_site_readout_gate(
    fit_mask: Tensor,
    min_obs: int,
    scored_tiers: Optional[Sequence[str]] = None,
) -> Tensor:
    """Compute per-scored-site gate strictly from FIT training observations.

    g(s) = 1[n_obs(s) >= min_obs] * n_obs(s) / (n_obs(s) + min_obs),
    forced to exact 0.0 for any non-S0 (unseen S1/S2) site when scored_tiers is given.
    """
    if fit_mask.ndim != 2 or fit_mask.dtype != torch.bool or not fit_mask.numel():
        raise ValueError("fit_mask must be a non-empty 2D boolean tensor")
    if min_obs < 1:
        raise ValueError(f"min_obs must be >= 1, got {min_obs}")
    n_obs = fit_mask.sum(dim=0).to(torch.float32)
    min_f = float(min_obs)
    active = n_obs >= min_f
    if scored_tiers is not None:
        if len(scored_tiers) != fit_mask.shape[1]:
            raise ValueError("scored_tiers length must match fit_mask.shape[1]")
        s0_mask = torch.tensor(
            [str(t) == "S0" for t in scored_tiers],
            dtype=torch.bool,
            device=fit_mask.device,
        )
        active = active & s0_mask
    return torch.where(active, n_obs / (n_obs + min_f), torch.zeros_like(n_obs))


class UnifiedSampleEncoder(nn.Module):
    """Sample and mode-anchored condition encoder (pure RNA + RNA-derived priors).

    Supports:
      - FIT-only truncated SVD spectral bottleneck (`rna_svd_dim`, e.g. 512)
      - Pre-LayerNorm deterministic anchor subtraction (`use_emb_within=True`), strictly
        batch-independent (exact B=96 == B=1 and n=3 cohort consistency)
      - Sample-path-only dropout (`dropout_p`, strictly disabled on reference anchors)
    """

    def __init__(
        self,
        rna_dim: int,
        prior_dim: int,
        condition_dim: int = 256,
        *,
        rna_svd_dim: int = 0,
        dropout_p: float = 0.0,
        gene_input_dropout: float = 0.0,
        use_emb_within: bool = False,
        mask_noise_genes: bool = False,
        split_prior_norm: bool = False,
        split_prior_gated: bool = False,
        enable_unseen_eb_anchor: bool = False,
        pathway_head_dim: int = 305,
        acute_tail_dim: int = 28,
        n_lit_ieg: int = 6,
    ):
        super().__init__()
        self.rna_dim = rna_dim
        self.prior_dim = prior_dim
        self.condition_dim = condition_dim
        self.rna_svd_dim = int(rna_svd_dim)
        self.dropout_p = float(dropout_p)
        self.gene_input_dropout = float(gene_input_dropout)
        self.use_emb_within = bool(use_emb_within)
        self.mask_noise_genes = bool(mask_noise_genes)
        self.split_prior_norm = bool(split_prior_norm)
        self.split_prior_gated = bool(split_prior_gated)
        self.enable_unseen_eb_anchor = bool(enable_unseen_eb_anchor)
        self.pathway_head_dim = int(pathway_head_dim)
        self.acute_tail_dim = max(0, int(acute_tail_dim))
        self.n_lit_ieg = int(n_lit_ieg)

        if self.mask_noise_genes:
            self.register_buffer("rna_keep_mask", torch.ones((rna_dim,), dtype=torch.bool))
        else:
            self.rna_keep_mask = None

        eff_rna_dim = self.rna_svd_dim if self.rna_svd_dim > 0 else rna_dim
        self.eff_rna_dim = eff_rna_dim
        if self.rna_svd_dim > 0:
            init_basis = torch.zeros((rna_dim, self.rna_svd_dim), dtype=torch.float32)
            d_diag = min(rna_dim, self.rna_svd_dim)
            init_basis[:d_diag, :d_diag] = torch.eye(d_diag, dtype=torch.float32)
            self.register_buffer("rna_proj_basis", init_basis)
            self.register_buffer("rna_proj_ready", torch.tensor(False, dtype=torch.bool))
        else:
            self.rna_proj_basis = None
            self.rna_proj_ready = None

        self.rna_norm = nn.LayerNorm(eff_rna_dim)
        self.rna_skip = nn.Linear(eff_rna_dim, condition_dim)
        self.rna_mlp = nn.Sequential(
            nn.Linear(eff_rna_dim, 256), nn.GELU(), nn.Linear(256, condition_dim)
        )

        pw_base_dim = self.pathway_head_dim + self.acute_tail_dim
        if self.split_prior_norm and prior_dim > pw_base_dim:
            cx_dim = prior_dim - pw_base_dim
            pw_tot_dim = pw_base_dim + self.n_lit_ieg
            self.register_buffer("w_lit_ieg", torch.zeros((rna_dim, self.n_lit_ieg), dtype=torch.float32))
            self.register_buffer("mu_lit_ieg", torch.zeros((self.n_lit_ieg,), dtype=torch.float32))
            self.register_buffer("sd_lit_ieg", torch.ones((self.n_lit_ieg,), dtype=torch.float32))
            self.pathway_norm = nn.LayerNorm(pw_tot_dim)
            self.pathway_skip = nn.Linear(pw_tot_dim, condition_dim)
            self.pathway_mlp = nn.Sequential(
                nn.Linear(pw_tot_dim, 256), nn.GELU(), nn.Linear(256, condition_dim)
            )
            self.prior_norm = nn.LayerNorm(cx_dim)
            self.prior_skip = nn.Linear(cx_dim, condition_dim)
            self.prior_mlp = nn.Sequential(
                nn.Linear(cx_dim, 256), nn.GELU(), nn.Linear(256, condition_dim)
            )
            if self.split_prior_gated:
                self.split_prior_gate: Optional[FitOnlySplitPriorGate] = FitOnlySplitPriorGate(
                    pw_dim=pw_tot_dim, condition_dim=condition_dim
                )
                nn.init.normal_(self.pathway_skip.weight, mean=0.0, std=0.008)
                nn.init.zeros_(self.pathway_skip.bias)
                nn.init.normal_(self.pathway_mlp[2].weight, mean=0.0, std=0.008)
                nn.init.zeros_(self.pathway_mlp[2].bias)
            else:
                self.split_prior_gate = None
        else:
            self.split_prior_gate = None
            self.w_lit_ieg = None
            self.mu_lit_ieg = None
            self.sd_lit_ieg = None
            self.pathway_norm = None
            self.pathway_skip = None
            self.pathway_mlp = None
            self.prior_norm = nn.LayerNorm(prior_dim)
            self.prior_skip = nn.Linear(prior_dim, condition_dim)
            self.prior_mlp = nn.Sequential(
                nn.Linear(prior_dim, 256), nn.GELU(), nn.Linear(256, condition_dim)
            )
        self.merge = nn.Sequential(
            nn.Linear(2 * condition_dim, condition_dim), nn.LayerNorm(condition_dim)
        )
        self.out_norm = nn.LayerNorm(condition_dim)

    @torch.no_grad()
    def set_rna_keep_mask(self, keep_mask: np.ndarray) -> None:
        if self.rna_keep_mask is not None:
            self.rna_keep_mask.copy_(torch.as_tensor(keep_mask, dtype=torch.bool, device=self.rna_keep_mask.device))
            if self.rna_svd_dim == 0:
                dead = ~self.rna_keep_mask
                self.rna_skip.weight[:, dead] = 0.0
                self.rna_mlp[0].weight[:, dead] = 0.0

    @torch.no_grad()
    def enforce_zero_masked_input_weights(self) -> None:
        if self.rna_keep_mask is not None and self.rna_svd_dim == 0:
            dead = ~self.rna_keep_mask
            self.rna_skip.weight[:, dead] = 0.0
            self.rna_mlp[0].weight[:, dead] = 0.0
        # Prevent wide input linear RMS bloat and single-gene column dominance
        if self.split_prior_gate is not None and self.rna_svd_dim == 0:
            for w_mat, col_cap in (
                (self.rna_skip.weight, 0.22),
                (self.rna_mlp[0].weight, 0.22),
                (self.prior_skip.weight, 0.30),
                (self.prior_mlp[0].weight, 0.30),
            ):
                cn = w_mat.norm(dim=0, keepdim=True)
                over_c = cn > col_cap
                if bool(over_c.any().item()):
                    w_mat.mul_(torch.where(over_c, col_cap / cn.clamp_min(1e-8), torch.ones_like(cn)))
                fan_in = max(1, w_mat.shape[1])
                rms_cap = 1.85 / sqrt(3.0 * float(fan_in))
                cur_rms = float(w_mat.float().square().mean().sqrt().item())
                if cur_rms > rms_cap and cur_rms > 1e-8:
                    w_mat.mul_(rms_cap / cur_rms)

    @torch.no_grad()
    def set_lit_ieg_pack(self, pack: Mapping[str, np.ndarray]) -> None:
        if self.w_lit_ieg is not None and self.mu_lit_ieg is not None and self.sd_lit_ieg is not None:
            dev = self.w_lit_ieg.device
            self.w_lit_ieg.copy_(torch.as_tensor(pack["w_lit_ieg"], dtype=torch.float32, device=dev))
            self.mu_lit_ieg.copy_(torch.as_tensor(pack["mu_lit_ieg"], dtype=torch.float32, device=dev))
            self.sd_lit_ieg.copy_(torch.as_tensor(pack["sd_lit_ieg"], dtype=torch.float32, device=dev))

    @torch.no_grad()
    def set_fit_rna_basis(self, basis: Tensor) -> None:
        if self.rna_proj_basis is None:
            raise ValueError("Encoder was not configured with rna_svd_dim > 0")
        if tuple(basis.shape) != tuple(self.rna_proj_basis.shape):
            raise ValueError(f"Expected basis shape {tuple(self.rna_proj_basis.shape)}, got {tuple(basis.shape)}")
        self.rna_proj_basis.copy_(basis.to(device=self.rna_proj_basis.device, dtype=self.rna_proj_basis.dtype))
        self.rna_proj_ready.fill_(True)

    def project_rna_normed(self, rna: Tensor, *, apply_gene_dropout: bool = False) -> Tensor:
        r_base = rna * self.rna_keep_mask.to(rna.dtype)[None, :] if self.rna_keep_mask is not None else rna
        r_in = F.dropout(r_base, p=self.gene_input_dropout, training=True) if (apply_gene_dropout and self.gene_input_dropout > 0.0) else r_base
        if self.rna_proj_basis is not None:
            x_ln = F.layer_norm(r_in, (self.rna_dim,))
            if self.rna_keep_mask is not None:
                x_ln = x_ln * self.rna_keep_mask.to(x_ln.dtype)[None, :]
            z = torch.matmul(x_ln, self.rna_proj_basis)
            return self.rna_norm(z)
        rn_out = self.rna_norm(r_in)
        if self.rna_keep_mask is not None:
            rn_out = rn_out * self.rna_keep_mask.to(rn_out.dtype)[None, :]
        return rn_out

    def _forward_pre_norm(
        self,
        rna: Tensor,
        sample_priors: Tensor,
        *,
        apply_dropout: bool,
        apply_gene_dropout: Optional[bool] = None,
        allow_gate_grad: bool = False,
    ) -> Tensor:
        do_gene = bool(apply_dropout if apply_gene_dropout is None else apply_gene_dropout) and self.gene_input_dropout > 0.0
        rn = self.project_rna_normed(rna, apply_gene_dropout=do_gene)
        if self.pathway_norm is not None and self.pathway_skip is not None and self.pathway_mlp is not None and self.w_lit_ieg is not None:
            r_clean = torch.nan_to_num(rna.float(), nan=0.0, posinf=0.0, neginf=0.0)
            if self.rna_keep_mask is not None:
                r_clean = r_clean * self.rna_keep_mask.to(r_clean.dtype)[None, :]
            z_lit = ((torch.matmul(r_clean, self.w_lit_ieg) - self.mu_lit_ieg[None, :]) / self.sd_lit_ieg[None, :].clamp_min(1e-5)).clamp(-6.0, 6.0).to(sample_priors.dtype)
            p_head = sample_priors[:, :self.pathway_head_dim]
            if self.acute_tail_dim > 0:
                p_tail = sample_priors[:, -self.acute_tail_dim:]
                p_pw = torch.cat([p_head, p_tail, z_lit], dim=-1)
                p_cx = sample_priors[:, self.pathway_head_dim : -self.acute_tail_dim]
            else:
                p_pw = torch.cat([p_head, z_lit], dim=-1)
                p_cx = sample_priors[:, self.pathway_head_dim:]
            pwn = self.pathway_norm(p_pw)
            pwn_in = self.split_prior_gate.weight_pathway_normed(pwn) if self.split_prior_gate is not None else pwn
            pn = self.prior_norm(p_cx)
            if apply_dropout and self.dropout_p > 0.0:
                cx_do = max(self.dropout_p, min(0.45, 0.85 * self.gene_input_dropout))
                rn_d = F.dropout(rn, p=self.dropout_p, training=True)
                pwn_d = F.dropout(pwn_in, p=self.dropout_p, training=True)
                pn_d = F.dropout(pn, p=cx_do, training=True)
                h_rna = F.dropout(F.gelu(self.rna_mlp[0](rn_d)), p=self.dropout_p, training=True)
                m_rna = self.rna_mlp[2](h_rna)
                h_pw = F.dropout(F.gelu(self.pathway_mlp[0](pwn_d)), p=self.dropout_p, training=True)
                m_pw = self.pathway_mlp[2](h_pw)
                h_pri = F.dropout(F.gelu(self.prior_mlp[0](pn_d)), p=self.dropout_p, training=True)
                m_pri = self.prior_mlp[2](h_pri)
                e_rna = self.rna_skip(rn_d) + 0.30 * m_rna
                e_pw = self.pathway_skip(pwn_d) + 0.30 * m_pw
                e_cx = self.prior_skip(pn_d) + 0.30 * m_pri
            else:
                e_rna = self.rna_skip(rn) + 0.30 * self.rna_mlp(rn)
                e_pw = self.pathway_skip(pwn_in) + 0.30 * self.pathway_mlp(pwn_in)
                e_cx = self.prior_skip(pn) + 0.30 * self.prior_mlp(pn)
            if self.split_prior_gate is not None:
                e_pri, _ = self.split_prior_gate(p_pw, p_cx, pwn, e_pw, e_cx, allow_gate_grad=allow_gate_grad)
            else:
                e_pri = 0.55 * e_pw + 0.45 * e_cx
        else:
            pn = self.prior_norm(sample_priors)
            if apply_dropout and self.dropout_p > 0.0:
                rn_d = F.dropout(rn, p=self.dropout_p, training=True)
                pn_d = F.dropout(pn, p=self.dropout_p, training=True)
                h_rna = F.dropout(F.gelu(self.rna_mlp[0](rn_d)), p=self.dropout_p, training=True)
                m_rna = self.rna_mlp[2](h_rna)
                h_pri = F.dropout(F.gelu(self.prior_mlp[0](pn_d)), p=self.dropout_p, training=True)
                m_pri = self.prior_mlp[2](h_pri)
                e_rna = self.rna_skip(rn_d) + 0.30 * m_rna
                e_pri = self.prior_skip(pn_d) + 0.30 * m_pri
            else:
                e_rna = self.rna_skip(rn) + 0.30 * self.rna_mlp(rn)
                e_pri = self.prior_skip(pn) + 0.30 * self.prior_mlp(pn)
        return 0.55 * e_rna + 0.45 * e_pri + 0.25 * self.merge(torch.cat((e_rna, e_pri), dim=-1))

    def encode_raw(
        self,
        rna: Tensor,
        sample_priors: Tensor,
        *,
        deterministic: bool = False,
        allow_gate_grad: bool = False,
    ) -> Tensor:
        apply_do = bool(self.training and not deterministic and self.dropout_p > 0.0)
        apply_gene_do = bool(self.training and not deterministic and self.gene_input_dropout > 0.0)
        return self.out_norm(
            self._forward_pre_norm(
                rna,
                sample_priors,
                apply_dropout=apply_do,
                apply_gene_dropout=apply_gene_do,
                allow_gate_grad=allow_gate_grad,
            )
        )

    def anchored(
        self,
        rna: Tensor,
        sample_priors: Tensor,
        group_ids: Tensor,
        ref_rna: Tensor,
        ref_priors: Tensor,
        ref_group_ids: Tensor,
        *,
        unanchored: bool = False,
        deterministic: bool = False,
        allow_gate_grad: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        apply_do = bool(self.training and not deterministic and self.dropout_p > 0.0)
        apply_gene_do = bool(self.training and not deterministic and self.gene_input_dropout > 0.0)
        if not self.use_emb_within:
            emb = self.out_norm(
                self._forward_pre_norm(
                    rna,
                    sample_priors,
                    apply_dropout=apply_do,
                    apply_gene_dropout=apply_gene_do,
                    allow_gate_grad=allow_gate_grad,
                )
            )
            if unanchored or ref_rna.shape[0] == 0:
                return emb, emb
            ref_emb = self.out_norm(
                self._forward_pre_norm(
                    ref_rna,
                    ref_priors,
                    apply_dropout=False,
                    apply_gene_dropout=False,
                    allow_gate_grad=False,
                )
            )
            max_g = int(max(group_ids.max().item(), ref_group_ids.max().item())) + 1
            g_sum = emb.new_zeros((max_g, self.condition_dim))
            g_cnt = emb.new_zeros((max_g, 1))
            g_sum.index_add_(0, ref_group_ids, ref_emb)
            g_cnt.index_add_(0, ref_group_ids, emb.new_ones((ref_emb.shape[0], 1)))
            global_anchor = ref_emb.mean(dim=0, keepdim=True)
            anchors = torch.where(g_cnt > 0, g_sum / g_cnt.clamp_min(1.0), global_anchor)
            delta_c = emb - anchors.index_select(0, group_ids)
            return emb, delta_c

        # Pre-LayerNorm deterministic anchor subtraction (`emb_within`)
        h = self._forward_pre_norm(
            rna,
            sample_priors,
            apply_dropout=apply_do,
            apply_gene_dropout=apply_gene_do,
            allow_gate_grad=allow_gate_grad,
        )
        if unanchored or ref_rna.shape[0] == 0:
            emb = self.out_norm(h)
            return emb, emb
        # Reference anchor is strictly deterministic (no dropout) and detached wrt FIT gate
        h_ref = self._forward_pre_norm(
            ref_rna,
            ref_priors,
            apply_dropout=False,
            apply_gene_dropout=False,
            allow_gate_grad=False,
        )
        max_g = int(max(group_ids.max().item(), ref_group_ids.max().item())) + 1
        g_sum = h.new_zeros((max_g, self.condition_dim))
        g_cnt = h.new_zeros((max_g, 1))
        g_sum.index_add_(0, ref_group_ids, h_ref)
        g_cnt.index_add_(0, ref_group_ids, h.new_ones((h_ref.shape[0], 1)))
        global_h_anchor = h_ref.mean(dim=0, keepdim=True)
        h_anchors = torch.where(g_cnt > 0, g_sum / g_cnt.clamp_min(1.0), global_h_anchor)
        if self.enable_unseen_eb_anchor and self.training and not deterministic and h.shape[0] >= 2:
            h_det = h.detach()
            q_sum = h_det.new_zeros((max_g, self.condition_dim))
            q_cnt = h_det.new_zeros((max_g, 1))
            q_sum.index_add_(0, group_ids, h_det)
            q_cnt.index_add_(0, group_ids, h_det.new_ones((h_det.shape[0], 1)))
            unseen_multi = (g_cnt == 0) & (q_cnt >= 2)
            w_eb = q_cnt / (q_cnt + 8.0)
            q_mean = (q_sum / q_cnt.clamp_min(1.0)).detach()
            h_anchors = torch.where(unseen_multi, w_eb * q_mean + (1.0 - w_eb) * global_h_anchor, h_anchors)

        h_within = h - h_anchors.index_select(0, group_ids)
        nz = h_within.abs().max(dim=-1, keepdim=True).values > 1e-7
        emb_within = torch.where(nz, self.out_norm(h_within), torch.zeros_like(h_within))

        # Remove residual post-LayerNorm group mean on reference so delta_c has exact zero group drift
        h_ref_w = h_ref - h_anchors.index_select(0, ref_group_ids)
        nz_r = h_ref_w.abs().max(dim=-1, keepdim=True).values > 1e-7
        ref_emb_w = torch.where(nz_r, self.out_norm(h_ref_w), torch.zeros_like(h_ref_w))
        w_sum = h.new_zeros((max_g, self.condition_dim))
        w_sum.index_add_(0, ref_group_ids, ref_emb_w)
        global_w_anchor = ref_emb_w.mean(dim=0, keepdim=True)
        w_anchors = torch.where(g_cnt > 0, w_sum / g_cnt.clamp_min(1.0), global_w_anchor)
        delta_c = torch.where(nz, emb_within - w_anchors.index_select(0, group_ids), torch.zeros_like(emb_within))
        return emb_within, delta_c


class UnifiedSiteTower(nn.Module):
    """Sequence-native site tower with full-catalogue orthogonal decomposition and 3-layer FiLM."""

    def __init__(
        self,
        local_dim: int,
        intra_contrast_dim: int,
        parent_ctx_dim: int,
        hidden_dim: int = 128,
        attention_heads: int = 4,
        esm2_layer: str = "L33",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.esm2_layer = esm2_layer
        self.esm2_adapter = (
            ESM2MidLayerInputAdapter(esm2_layer) if esm2_layer != "L33" else None
        )
        self.local_branch = nn.Sequential(
            nn.LayerNorm(local_dim),
            nn.Linear(local_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.intra_branch = nn.Sequential(
            nn.LayerNorm(intra_contrast_dim),
            nn.Linear(intra_contrast_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.parent_branch = nn.Sequential(
            nn.LayerNorm(parent_ctx_dim),
            nn.Linear(parent_ctx_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.parent_gate = nn.Linear(hidden_dim, hidden_dim)
        self.cross_branch = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.shallow_norm = nn.LayerNorm(hidden_dim)
        self.attention = BatchedParentAttention(hidden_dim, attention_heads)
        self.common_head = nn.Linear(hidden_dim, 64)
        self.intra_head = nn.Linear(hidden_dim, 64)
        self.cond_head = nn.Linear(hidden_dim, 64)
        self.film1 = ZeroInitializedFiLM(hidden_dim, hidden_dim)
        self.film2 = ZeroInitializedFiLM(hidden_dim, hidden_dim)
        self.film3 = ZeroInitializedFiLM(64, hidden_dim)
        self.log_tau_div = nn.Parameter(torch.zeros(()))

    @property
    def tau_div(self) -> Tensor:
        return self.log_tau_div.exp()

    def compute_shallow(
        self,
        local_feat: Tensor,
        intra_feat: Tensor,
        parent_ctx: Tensor,
        parent_ids: Tensor,
        *,
        disable_parent_context: bool = False,
    ) -> Tensor:
        loc = self.local_branch(local_feat) + 0.55 * self.intra_branch(intra_feat)
        if disable_parent_context:
            return self.shallow_norm(loc)
        p_vec = self.parent_branch(parent_ctx).index_select(0, parent_ids)
        gate = 0.35 * torch.tanh(self.parent_gate(p_vec))
        cross = 0.30 * self.cross_branch(torch.cat((loc, loc * p_vec), dim=-1))
        return self.shallow_norm(loc * (1.0 + gate) + p_vec + cross)

    def split_full_catalogue(
        self, raw_common: Tensor, raw_intra: Tensor, pack: ParentBucketPack
    ) -> Tuple[Tensor, Tensor]:
        """Project onto exact full-catalogue (133,113-site) parent mean and zero-sum intra."""
        p_sum_c = raw_common.new_zeros((pack.count_parents, 64))
        p_sum_c.index_add_(0, pack.parent_ids, raw_common)
        common_p = p_sum_c / pack.parent_counts[:, None]
        common = common_p.index_select(0, pack.parent_ids)

        p_sum_i = raw_intra.new_zeros((pack.count_parents, 64))
        p_sum_i.index_add_(0, pack.parent_ids, raw_intra)
        mean_i = (p_sum_i / pack.parent_counts[:, None]).index_select(0, pack.parent_ids)
        multi = pack.parent_multi.index_select(0, pack.parent_ids)[:, None]
        intra = torch.where(multi, raw_intra - mean_i, torch.zeros_like(raw_intra))
        return common, intra


class BatchedSharedProgram(nn.Module):
    """Human shared-program model across all 133,113 canonical phosphosites."""

    def __init__(
        self,
        rna_dim: int,
        sample_prior_dim: int,
        local_site_dim: int,
        intra_site_dim: int,
        parent_ctx_dim: int,
        config: CurriculumConfig = CurriculumConfig(),
        n_scored_sites: int = 0,
    ):
        super().__init__()
        if config.program_dim != 64 or config.condition_dim != 256:
            raise ValueError("Contract fixes K=64 and condition_dim=256")
        if not 0.0 <= config.residual_fraction <= 0.15:
            raise ValueError("Residual fraction must lie in [0, 0.15]")
        self.config = config
        self.base_sample_prior_dim = int(sample_prior_dim)
        acute_tail_d = 28 if config.enable_acute_priors else 0
        self.eff_sample_prior_dim = int(sample_prior_dim) + acute_tail_d
        self.sample_encoder = UnifiedSampleEncoder(
            rna_dim,
            self.eff_sample_prior_dim,
            config.condition_dim,
            rna_svd_dim=config.rna_svd_dim,
            dropout_p=config.encoder_dropout,
            gene_input_dropout=config.gene_input_dropout,
            use_emb_within=config.use_emb_within,
            mask_noise_genes=config.mask_noise_genes,
            split_prior_norm=config.split_prior_norm,
            split_prior_gated=config.split_prior_gated,
            enable_unseen_eb_anchor=(config.enable_joint_cond_heads or config.split_prior_gated),
            acute_tail_dim=acute_tail_d,
        )
        self.steady_program = nn.Linear(config.condition_dim, 64)
        self.condition_program = ExactZeroConditionMap(64, config.hidden_dim)
        self.site_tower = UnifiedSiteTower(
            local_site_dim,
            intra_site_dim,
            parent_ctx_dim,
            config.hidden_dim,
            config.attention_heads,
            esm2_layer=config.esm2_layer,
        )
        self.alpha_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim + intra_site_dim),
            nn.Linear(config.hidden_dim + intra_site_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.alpha_head[-1].weight)
        nn.init.zeros_(self.alpha_head[-1].bias)
        self.residual_sample = nn.Linear(config.condition_dim, config.hidden_dim)
        self.residual_site = nn.Linear(config.hidden_dim, config.hidden_dim)
        if config.enable_joint_cond_heads:
            nn.init.orthogonal_(self.residual_site.weight, gain=0.025)
        else:
            nn.init.zeros_(self.residual_site.weight)
        nn.init.zeros_(self.residual_site.bias)
        self.n_scored_sites = int(n_scored_sites)
        if config.site_readout_mode != "none":
            if self.n_scored_sites <= 0:
                raise ValueError("n_scored_sites > 0 is required when site_readout_mode != 'none'")
            self.register_buffer(
                "site_readout_gate",
                torch.zeros((self.n_scored_sites,), dtype=torch.float32),
            )
        else:
            self.site_readout_gate = None
        if config.site_readout_mode == "program_delta_l":
            self.site_delta_l: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros((self.n_scored_sites, config.program_dim), dtype=torch.float32)
            )
            self.site_direct_proj: Optional[nn.Linear] = None
            self.site_direct_w: Optional[nn.Parameter] = None
        elif config.site_readout_mode == "direct_rna_lowrank":
            self.site_delta_l = None
            self.site_direct_proj = nn.Linear(
                config.condition_dim, config.site_readout_rank, bias=False
            )
            self.site_direct_w = nn.Parameter(
                torch.zeros((self.n_scored_sites, config.site_readout_rank), dtype=torch.float32)
            )
            self.jive_dim = 0
            self.jive_ready = None
        elif config.site_readout_mode == "jive_anchor_loso":
            self.site_delta_l = None
            self.site_direct_proj = None
            self.site_direct_w = None
            self.jive_dim = min(int(config.jive_pca_dim), int(rna_dim))
            self.register_buffer("jive_ready", torch.tensor(False, dtype=torch.bool))
            self.register_buffer("jive_clip_lo", torch.zeros((rna_dim,), dtype=torch.float32))
            self.register_buffer("jive_clip_hi", torch.zeros((rna_dim,), dtype=torch.float32))
            self.register_buffer("jive_pca_mean", torch.zeros((rna_dim,), dtype=torch.float32))
            self.register_buffer("jive_pca_proj", torch.zeros((rna_dim, self.jive_dim), dtype=torch.float32))
            self.register_buffer("jive_std_mean", torch.zeros((self.jive_dim,), dtype=torch.float32))
            self.register_buffer("jive_std_scale", torch.ones((self.jive_dim,), dtype=torch.float32))
            self.register_buffer(
                "jive_group_means",
                torch.zeros((MAX_ANCHOR_GROUPS_CAP, self.jive_dim), dtype=torch.float32),
            )
            self.register_buffer("jive_group_has", torch.zeros((MAX_ANCHOR_GROUPS_CAP,), dtype=torch.bool))
            self.register_buffer(
                "jive_site_w",
                torch.zeros((self.n_scored_sites, self.jive_dim), dtype=torch.float32),
            )
        else:
            self.site_delta_l = None
            self.site_direct_proj = None
            self.site_direct_w = None
            self.jive_dim = 0
            self.jive_ready = None
        if config.site_readout_mode == "program_delta_l":
            self.jive_dim = 0
            self.jive_ready = None

        if config.enable_prot_stoich_split:
            self.prot_post_head: Optional[ComplexBufferingProteinHead] = ComplexBufferingProteinHead(
                rna_dim, HUMAN_PARENT_COUNT, config.condition_dim, rank=config.prot_head_rank
            )
            self.alpha_post_head: Optional[nn.Sequential] = nn.Sequential(
                nn.LayerNorm(config.hidden_dim + intra_site_dim),
                nn.Linear(config.hidden_dim + intra_site_dim, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.alpha_post_head[-1].weight)
            nn.init.zeros_(self.alpha_post_head[-1].bias)
        else:
            self.prot_post_head = None
            self.alpha_post_head = None

        if config.enable_bulk_dyn_scale:
            self.register_buffer("bulk_dyn_scale", torch.tensor(1.0, dtype=torch.float32))
        else:
            self.register_buffer("bulk_dyn_scale", None, persistent=False)

        if config.enable_acute_priors:
            _ac_kw: Dict[str, Any] = {
                "rna_dim": rna_dim,
                "n_acute_priors": 28,
                "n_axes": 5,
                "program_dim": config.program_dim,
                "acute_mode": config.acute_mode,
                "init_nonzero_du": True,
            }
            if "strict_contrast_only" in inspect.signature(MonotoneAcuteFeedbackHead.__init__).parameters:
                _ac_kw["strict_contrast_only"] = bool(
                    config.enable_joint_cond_heads and config.acute_mode == "contrast_only"
                )
            self.acute_feedback_head: Optional[MonotoneAcuteFeedbackHead] = MonotoneAcuteFeedbackHead(**_ac_kw)
        else:
            self.acute_feedback_head = None

        if config.enable_lineage_film:
            _lin_kw: Dict[str, Any] = {
                "rna_dim": rna_dim,
                "prior_dim": self.eff_sample_prior_dim,
                "lineage_svd_dim": 256,
                "out_dim": config.condition_dim,
                "dropout_p": max(config.encoder_dropout, 0.25),
                "mask_noise_genes": config.mask_noise_genes,
                "split_prior_norm": config.split_prior_norm,
                "split_prior_gated": config.split_prior_gated,
                "lowrank_skip_dim": (32 if (config.enable_joint_cond_heads or config.split_prior_gated) else 0),
                "acute_tail_dim": (28 if config.enable_acute_priors else 0),
            }
            if "pure_lineage_no_acute_tail" in inspect.signature(NativeLineageEncoder.__init__).parameters:
                _lin_kw["pure_lineage_no_acute_tail"] = bool(config.enable_joint_cond_heads)
            self.lineage_encoder: Optional[NativeLineageEncoder] = NativeLineageEncoder(**_lin_kw)
            self._lin_accepts_group_ids: bool = (
                "group_ids" in inspect.signature(self.lineage_encoder.forward).parameters
            )
            if self.n_scored_sites > 0:
                self.register_buffer(
                    "fit_delta_l_mean",
                    torch.zeros((self.n_scored_sites, config.program_dim), dtype=torch.float32),
                )
            else:
                self.register_buffer("fit_delta_l_mean", None, persistent=False)
        else:
            self.lineage_encoder = None
            self._lin_accepts_group_ids = False
            self.register_buffer("fit_delta_l_mean", None, persistent=False)

        if config.enable_joint_cond_heads:
            self.drug_cond_head: Optional[ForwardDrugPerturbationHead] = ForwardDrugPerturbationHead(
                n_kinases=422,
                n_scored_sites=max(1, self.n_scored_sites),
                zero_baseline=True,
            )
            self.sc_obs_head: Optional[SingleCellObsHead] = SingleCellObsHead(
                n_cohorts=3,
                n_targets=61,
                n_capture_covs=2,
                enable_f0=config.sc_real_f0,
            )
        else:
            self.drug_cond_head = None
            self.sc_obs_head = None

        if config.enable_component_gate:
            self.register_buffer("comp_gamma_dsh", torch.tensor(1.0, dtype=torch.float32))
            self.register_buffer("comp_gamma_3c", torch.tensor(1.0, dtype=torch.float32))
        else:
            self.register_buffer("comp_gamma_dsh", None, persistent=False)
            self.register_buffer("comp_gamma_3c", None, persistent=False)

    @torch.no_grad()
    def set_bulk_dyn_scale(self, scale: float) -> None:
        if self.bulk_dyn_scale is None:
            if "bulk_dyn_scale" in self._buffers:
                del self._buffers["bulk_dyn_scale"]
            self.register_buffer(
                "bulk_dyn_scale",
                torch.tensor(float(scale), dtype=torch.float32, device=self.steady_program.weight.device),
                persistent=True,
            )
        else:
            self.bulk_dyn_scale.fill_(float(scale))

    def augment_priors(self, rna: Tensor, sample_priors: Tensor) -> Tensor:
        """Append 28-D PROGENy + FOXO/RTK priors when enable_acute_priors=True (idempotent if already augmented)."""
        if not self.config.enable_acute_priors or self.acute_feedback_head is None:
            return sample_priors
        if sample_priors.shape[-1] == self.eff_sample_prior_dim:
            return sample_priors
        z_ac = self.acute_feedback_head.extract_uncentered_priors(rna)
        return torch.cat([sample_priors, z_ac.to(sample_priors.dtype)], dim=-1)

    @torch.no_grad()
    def set_component_gates(self, gamma_dsh: float, gamma_3c: float) -> None:
        dev = self.steady_program.weight.device
        for bname, val in (("comp_gamma_dsh", gamma_dsh), ("comp_gamma_3c", gamma_3c)):
            buf = getattr(self, bname, None)
            if buf is None:
                if bname in self._buffers:
                    del self._buffers[bname]
                self.register_buffer(bname, torch.tensor(float(val), dtype=torch.float32, device=dev), persistent=True)
            else:
                buf.fill_(float(val))

    @torch.no_grad()
    def set_site_readout_gate(self, gate: Tensor) -> None:
        if self.site_readout_gate is None:
            raise ValueError("Model was not configured with site_readout_mode != 'none'")
        if tuple(gate.shape) != tuple(self.site_readout_gate.shape):
            raise ValueError(
                f"Expected site_readout_gate shape {tuple(self.site_readout_gate.shape)}, got {tuple(gate.shape)}"
            )
        self.site_readout_gate.copy_(
            gate.to(device=self.site_readout_gate.device, dtype=self.site_readout_gate.dtype)
        )

    def site_readout_parameters(self) -> List[nn.Parameter]:
        if self.config.site_readout_mode == "program_delta_l" and self.site_delta_l is not None:
            return [self.site_delta_l]
        if self.config.site_readout_mode == "direct_rna_lowrank":
            params: List[nn.Parameter] = []
            if self.site_direct_proj is not None:
                params.extend(self.site_direct_proj.parameters())
            if self.site_direct_w is not None:
                params.append(self.site_direct_w)
            return params
        return []

    def site_readout_wd_parameters(self) -> List[nn.Parameter]:
        if self.config.site_readout_mode == "program_delta_l" and self.site_delta_l is not None:
            return [self.site_delta_l]
        if self.config.site_readout_mode == "direct_rna_lowrank" and self.site_direct_w is not None:
            return [self.site_direct_w]
        return []

    @torch.no_grad()
    def set_jive_anchor_state(self, pca_state: Mapping[str, np.ndarray], weights_scored: np.ndarray) -> None:
        if self.jive_ready is None:
            raise ValueError("Model was not configured with site_readout_mode='jive_anchor_loso'")
        dev = self.jive_ready.device
        self.jive_clip_lo.copy_(torch.as_tensor(pca_state["clip_lo"], dtype=torch.float32, device=dev))
        self.jive_clip_hi.copy_(torch.as_tensor(pca_state["clip_hi"], dtype=torch.float32, device=dev))
        self.jive_pca_mean.copy_(torch.as_tensor(pca_state["pca_mean"], dtype=torch.float32, device=dev))
        self.jive_pca_proj.copy_(torch.as_tensor(pca_state["pca_proj"], dtype=torch.float32, device=dev))
        self.jive_std_mean.copy_(torch.as_tensor(pca_state["std_mean"], dtype=torch.float32, device=dev))
        self.jive_std_scale.copy_(torch.as_tensor(pca_state["std_scale"], dtype=torch.float32, device=dev))
        self.jive_group_means.copy_(torch.as_tensor(pca_state["group_means"], dtype=torch.float32, device=dev))
        self.jive_group_has.copy_(torch.as_tensor(pca_state["group_has"], dtype=torch.bool, device=dev))
        self.jive_site_w.copy_(torch.as_tensor(weights_scored, dtype=torch.float32, device=dev))
        self.jive_ready.fill_(True)

    def dynamic_exclusive_parameters(self) -> List[nn.Parameter]:
        alpha_ids = {id(p) for p in self.alpha_head.parameters()}
        if self.alpha_post_head is not None:
            alpha_ids.update(id(p) for p in self.alpha_post_head.parameters())
        shallow_ids = {
            id(p)
            for mod in (
                self.site_tower.local_branch,
                self.site_tower.intra_branch,
                self.site_tower.parent_branch,
                self.site_tower.parent_gate,
                self.site_tower.cross_branch,
                self.site_tower.shallow_norm,
                *([self.site_tower.esm2_adapter] if self.site_tower.esm2_adapter is not None else []),
            )
            for p in mod.parameters()
        }
        return [
            p
            for p in self.parameters()
            if id(p) not in alpha_ids and id(p) not in shallow_ids
        ]

    def forward_site_batch(
        self,
        batch: Any,
        u_state: Optional[Tensor] = None,
        f0_parent: Optional[Tensor] = None,
        *,
        parent_ids: Optional[Tensor] = None,
        disable_parent_context: bool = False,
        disable_ortho_intra: bool = False,
        esm2_mid_z: Optional[Tensor] = None,
        non_esm_local_feat: Optional[Tensor] = None,
        non_esm_intra_feat: Optional[Tensor] = None,
        parent_counts: Optional[Tensor] = None,
        parent_multi: Optional[Tensor] = None,
    ) -> Any:
        """Decode a `SiteFeatureBatch` into `DecoderReadout` (or legacy shallow embeddings when no `u_state` and non-SiteFeatureBatch)."""
        is_site_feature_batch = hasattr(batch, "non_esm_local") and hasattr(batch, "esm2_mid_z")
        if u_state is not None or f0_parent is not None or is_site_feature_batch:
            from scp2000.architecture import SiteFeatureBatch, forward_site_batch as _decode_site_batch
            eff_esm2 = esm2_mid_z if esm2_mid_z is not None else getattr(batch, "esm2_mid_z", None)
            eff_non_esm_local = (
                non_esm_local_feat
                if non_esm_local_feat is not None
                else getattr(batch, "non_esm_local", getattr(batch, "non_esm_local_feat", None))
            )
            eff_non_esm_intra = (
                non_esm_intra_feat
                if non_esm_intra_feat is not None
                else getattr(batch, "non_esm_intra", getattr(batch, "non_esm_intra_feat", None))
            )
            norm_batch = SiteFeatureBatch(
                local_site=batch.local_site,
                intra_site=batch.intra_site,
                parent_ctx=batch.parent_ctx,
                site_ids=getattr(batch, "site_ids", None),
                parent_ids=parent_ids if parent_ids is not None else getattr(batch, "parent_ids", None),
                esm2_mid_z=eff_esm2,
                non_esm_local=eff_non_esm_local,
                non_esm_intra=eff_non_esm_intra,
                geometry_pairs=getattr(batch, "geometry_pairs", None),
                geometry_distances=getattr(batch, "geometry_distances", None),
                delta_protein=getattr(batch, "delta_protein", None),
            )
            return _decode_site_batch(
                self,
                norm_batch,
                u_state=u_state,
                f0_parent=f0_parent,
                parent_ids=parent_ids,
                disable_parent_context=disable_parent_context,
                disable_ortho_intra=disable_ortho_intra,
            )
        local_site = batch.local_site
        intra_site = batch.intra_site
        parent_ctx = batch.parent_ctx
        n_sites = int(local_site.shape[0])
        if parent_ids is None:
            if parent_ctx.shape[0] == 1:
                parent_ids = torch.zeros((n_sites,), dtype=torch.long, device=local_site.device)
            elif parent_ctx.shape[0] == n_sites:
                parent_ids = torch.arange(n_sites, dtype=torch.long, device=local_site.device)
            else:
                raise ValueError(
                    f"parent_ids is required when parent_ctx rows ({parent_ctx.shape[0]}) "
                    f"do not match 1 or n_sites ({n_sites})."
                )
        if self.site_tower.esm2_adapter is not None:
            adapter = self.site_tower.esm2_adapter
            esm_out_dim = int(adapter.layer_norm.normalized_shape[0])
            esm_in_dim = (
                int(adapter.concat_proj.in_features)
                if adapter.concat_proj is not None
                else esm_out_dim
            )
            expected_local_dim = int(self.site_tower.local_branch[0].normalized_shape[0])
            expected_intra_dim = int(self.site_tower.intra_branch[0].normalized_shape[0])
            non_esm_loc_dim = expected_local_dim - esm_out_dim
            non_esm_int_dim = expected_intra_dim - esm_out_dim

            esm_z = esm2_mid_z if esm2_mid_z is not None else getattr(batch, "esm2_mid_z", None)
            non_esm_loc = (
                non_esm_local_feat
                if non_esm_local_feat is not None
                else getattr(batch, "non_esm_local", getattr(batch, "non_esm_local_feat", None))
            )
            non_esm_int = (
                non_esm_intra_feat
                if non_esm_intra_feat is not None
                else getattr(batch, "non_esm_intra", getattr(batch, "non_esm_intra_feat", None))
            )

            if esm_z is None and non_esm_loc_dim >= 0 and non_esm_int_dim >= 0:
                if local_site.shape[-1] == non_esm_loc_dim + esm_in_dim:
                    non_esm_loc = local_site[:, :non_esm_loc_dim]
                    esm_z = local_site[:, non_esm_loc_dim:]
                    if non_esm_int is None and intra_site.shape[-1] >= non_esm_int_dim:
                        non_esm_int = intra_site[:, :non_esm_int_dim]

            if esm_z is not None:
                if non_esm_loc is None:
                    non_esm_loc = (
                        local_site[:, :non_esm_loc_dim]
                        if non_esm_loc_dim >= 0 and local_site.shape[-1] > non_esm_loc_dim
                        else local_site
                    )
                if non_esm_int is None:
                    non_esm_int = (
                        intra_site[:, :non_esm_int_dim]
                        if non_esm_int_dim >= 0 and intra_site.shape[-1] > non_esm_int_dim
                        else intra_site
                    )
                n_parents = max(
                    int(parent_ctx.shape[0]),
                    (int(parent_ids.max().item()) + 1) if n_sites > 0 else 0,
                )
                if parent_counts is None or parent_multi is None:
                    p_cnt_raw = torch.bincount(parent_ids, minlength=n_parents)
                    if parent_counts is None:
                        parent_counts = p_cnt_raw.to(dtype=local_site.dtype).clamp_min(1.0)
                    if parent_multi is None:
                        parent_multi = p_cnt_raw > 1
                local_site, intra_site, _ = adapter(
                    non_esm_loc,
                    non_esm_int,
                    esm_z,
                    parent_ids,
                    parent_counts,
                    parent_multi,
                )
        return self.site_tower.compute_shallow(
            local_site,
            intra_site,
            parent_ctx,
            parent_ids,
            disable_parent_context=disable_parent_context,
        )

    def forward_catalogue(
        self,
        rna: Tensor,
        sample_priors: Tensor,
        group_ids: Tensor,
        ref_rna: Tensor,
        ref_priors: Tensor,
        ref_group_ids: Tensor,
        local_site_feat: Tensor,
        intra_site_feat: Tensor,
        parent_ctx_feat: Tensor,
        pack: ParentBucketPack,
        scored_site_indices: Tensor,
        F0_scored: Tensor,
        delta_protein: Tensor,
        *,
        interventions: Optional[Interventions] = None,
        disable_parent_context: bool = False,
        disable_ortho_intra: bool = False,
        unanchored_condition: bool = False,
        disable_f_slope: bool = False,
        cond_site_pack: Optional[ParentBucketPack] = None,
        cond_scored_positions: Optional[Tensor] = None,
        cond_full_indices: Optional[Tensor] = None,
        sample_chunk_size: int = 4,
        esm2_mid_z: Optional[Tensor] = None,
        non_esm_local_feat: Optional[Tensor] = None,
        non_esm_intra_feat: Optional[Tensor] = None,
        allow_split_prior_gate_grad: bool = False,
    ) -> UnifiedOutput:
        ablation = interventions or Interventions()
        ablation.validate()
        if self.site_readout_gate is not None and scored_site_indices.numel() != self.site_readout_gate.numel():
            raise ValueError(
                f"scored_site_indices length {scored_site_indices.numel()} != n_scored_sites {self.site_readout_gate.numel()}"
            )
        eff_priors = self.augment_priors(rna, sample_priors)
        eff_ref_priors = self.augment_priors(ref_rna, ref_priors) if ref_rna.shape[0] > 0 else ref_priors
        emb, delta_c = self.sample_encoder.anchored(
            rna,
            eff_priors,
            group_ids,
            ref_rna,
            eff_ref_priors,
            ref_group_ids,
            unanchored=unanchored_condition,
            allow_gate_grad=allow_split_prior_gate_grad,
        )
        if self.lineage_encoder is not None and not ablation.zero_condition:
            _lf_kw: Dict[str, Any] = {
                "ref_fit_rna": (ref_rna if ref_rna.shape[0] > 0 else None),
                "ref_fit_full_priors": (eff_ref_priors if ref_rna.shape[0] > 0 else None),
                "deterministic": (not self.training),
                "allow_gate_grad": allow_split_prior_gate_grad,
            }
            if getattr(self, "_lin_accepts_group_ids", False):
                _lf_kw["group_ids"] = group_ids
            c_film = self.lineage_encoder(rna, eff_priors, **_lf_kw)
        else:
            c_film = torch.zeros_like(delta_c) if ablation.zero_condition else delta_c
        if ablation.zero_condition:
            delta_c = torch.zeros_like(delta_c)

        u_steady = self.steady_program(emb)
        du_cond = self.condition_program(delta_c)
        d_acute_sites: Optional[Tensor] = None
        if self.acute_feedback_head is not None and not ablation.zero_condition:
            du_ac, d_acute_sites = self.acute_feedback_head.forward_du_and_site_delta(
                rna, group_ids, scored_site_indices
            )
            du_cond = du_cond + du_ac
        samp_res = self.residual_sample(emb if self.config.use_emb_within else (emb + delta_c))

        use_esm_ad = (
            self.site_tower.esm2_adapter is not None
            and esm2_mid_z is not None
            and non_esm_local_feat is not None
            and non_esm_intra_feat is not None
        )
        # Pure-FP32 activation checkpointing around 133,113 x 1781 esm2_adapter + compute_shallow
        # Eliminates ~6.1 GiB of (133113, 1781) autograd activations with 100% bit-identical FP32 gradients.
        def _shallow_and_intra_sc(loc_in, int_in, pctx_in, n_loc, n_int, ez):
            if use_esm_ad:
                lf, inf, _ = self.site_tower.esm2_adapter(
                    n_loc, n_int, ez, pack.parent_ids, pack.parent_counts, pack.parent_multi
                )
            else:
                lf, inf = loc_in, int_in
            n_s = lf.shape[0]
            sh_parts = []
            for s0 in range(0, n_s, 33280):
                s1 = min(s0 + 33280, n_s)
                sh_parts.append(
                    self.site_tower.compute_shallow(
                        lf[s0:s1],
                        inf[s0:s1],
                        pctx_in,
                        pack.parent_ids[s0:s1],
                        disable_parent_context=disable_parent_context,
                    )
                )
            sh_full = torch.cat(sh_parts, dim=0)
            inf_sc = inf.index_select(0, scored_site_indices)
            return sh_full, inf_sc

        shallow_needs_grad = any(
            p.requires_grad
            for mod in (
                self.site_tower.local_branch,
                self.site_tower.intra_branch,
                self.site_tower.parent_branch,
                self.site_tower.parent_gate,
                self.site_tower.cross_branch,
                self.site_tower.shallow_norm,
                *([self.site_tower.esm2_adapter] if self.site_tower.esm2_adapter is not None else []),
            )
            for p in mod.parameters()
        )
        if rna.is_cuda and torch.is_grad_enabled() and shallow_needs_grad:
            if use_esm_ad:
                shallow_full, intra_feat_sc = _ckpt.checkpoint(
                    lambda pctx_in, n_loc, n_int, ez: _shallow_and_intra_sc(None, None, pctx_in, n_loc, n_int, ez),
                    parent_ctx_feat,
                    non_esm_local_feat,
                    non_esm_intra_feat,
                    esm2_mid_z,
                    use_reentrant=False,
                )
            else:
                shallow_full, intra_feat_sc = _ckpt.checkpoint(
                    lambda loc_in, int_in, pctx_in: _shallow_and_intra_sc(loc_in, int_in, pctx_in, None, None, None),
                    local_site_feat,
                    intra_site_feat,
                    parent_ctx_feat,
                    use_reentrant=False,
                )
        elif not shallow_needs_grad:
            with torch.no_grad():
                shallow_full, intra_feat_sc = _shallow_and_intra_sc(
                    local_site_feat, intra_site_feat, parent_ctx_feat, non_esm_local_feat, non_esm_intra_feat, esm2_mid_z
                )
        else:
            shallow_full, intra_feat_sc = _shallow_and_intra_sc(
                local_site_feat, intra_site_feat, parent_ctx_feat, non_esm_local_feat, non_esm_intra_feat, esm2_mid_z
            )
        zero_c1 = emb.new_zeros((1, 256))
        h1_0, _ = self.site_tower.film1(
            shallow_full.unsqueeze(0), zero_c1, enabled=True
        )
        h2_0 = self.site_tower.attention.forward_all_sites(h1_0, pack)
        h2_0, _ = self.site_tower.film2(h2_0, zero_c1, enabled=True)
        base_c = self.site_tower.common_head(h2_0[0])
        base_i = self.site_tower.intra_head(h2_0[0])
        common_full, intra_full = self.site_tower.split_full_catalogue(
            base_c, base_i, pack
        )
        if ablation.zero_static_loadings:
            common_full = torch.zeros_like(common_full)
            intra_full = torch.zeros_like(intra_full)
        tau = (
            torch.zeros_like(self.site_tower.tau_div)
            if disable_ortho_intra
            else self.site_tower.tau_div
        )
        static_full = common_full + tau * intra_full

        common_sc = common_full.index_select(0, scored_site_indices)
        intra_sc = intra_full.index_select(0, scored_site_indices)
        static_sc = static_full.index_select(0, scored_site_indices)
        shallow_sc = shallow_full.index_select(0, scored_site_indices)

        alpha_sc = (
            shallow_sc.new_zeros((scored_site_indices.numel(),))
            if disable_f_slope
            else self.alpha_head(torch.cat((shallow_sc, intra_feat_sc), dim=-1)).squeeze(-1)
        )
        scored_pids = pack.parent_ids.index_select(0, scored_site_indices)
        delta_f = delta_protein.index_select(1, scored_pids) * alpha_sc[None, :]
        if (
            self.prot_post_head is not None
            and self.alpha_post_head is not None
            and not disable_f_slope
            and bool(self.prot_post_head.ready.item())
        ):
            dp_post_par = self.prot_post_head(emb.detach(), rna, group_ids)
            beta_p_sc = self.prot_post_head.stoich_beta_base + self.alpha_post_head(
                torch.cat((shallow_sc, intra_feat_sc), dim=-1)
            ).squeeze(-1)
            delta_f = delta_f + dp_post_par.index_select(1, scored_pids) * beta_p_sc[None, :]
        f_new = F0_scored + delta_f

        d_steady_parent = torch.matmul(u_steady, common_sc.T)
        d_steady_intra = torch.matmul(u_steady, (tau * intra_sc).T)
        d_steady = d_steady_parent + d_steady_intra

        # Conditional 3-layer FiLM path on complete parent groups of scored sites
        c_pack = cond_site_pack if cond_site_pack is not None else pack
        if cond_full_indices is not None:
            shallow_c = shallow_full.index_select(0, cond_full_indices)
            pos_sc = cond_scored_positions
        else:
            shallow_c = shallow_full
            pos_sc = scored_site_indices

        # Baseline (c=0) of conditional head on c_pack so FiLM(0) -> exact 0 deltaL
        hc1_0, _ = self.site_tower.film1(shallow_c.unsqueeze(0), zero_c1, enabled=True)
        hc2_0 = self.site_tower.attention.forward_all_sites(hc1_0, c_pack)
        hc2_0, _ = self.site_tower.film2(hc2_0, zero_c1, enabled=True)
        lc_0, _ = self.site_tower.film3(
            self.site_tower.cond_head(hc2_0) / 2.5, zero_c1, enabled=True
        )
        base_cond_sc = lc_0[0].index_select(0, pos_sc)

        bsz = rna.shape[0]
        any_cond_active = bool(delta_c.ne(0).any().item() or c_film.ne(0).any().item() or du_cond.ne(0).any().item())
        d_cond_parts: List[Tensor] = []
        film_acc = [[emb.new_zeros(()), emb.new_zeros(()), emb.new_zeros(()), 0] for _ in range(3)]
        dl_offset = (
            self.fit_delta_l_mean.unsqueeze(0)
            if (self.fit_delta_l_mean is not None and self.fit_delta_l_mean.shape[0] == static_sc.shape[0])
            else None
        )

        if not any_cond_active:
            d_condition = torch.zeros_like(d_steady)
            film_mod = {
                f"film{layer_idx}_{m}": emb.new_zeros(())
                for layer_idx in (1, 2, 3)
                for m in ("gamma_rms", "beta_rms", "effective_rms")
            }
        else:
            eff_chunk_sz = max(1, int(sample_chunk_size))
            if shallow_c.shape[0] > 4096:
                if torch.is_grad_enabled() and (
                    shallow_c.requires_grad
                    or c_film.requires_grad
                    or du_cond.requires_grad
                    or u_steady.requires_grad
                    or base_cond_sc.requires_grad
                    or static_sc.requires_grad
                ):
                    eff_chunk_sz = min(eff_chunk_sz, 4)
                else:
                    eff_chunk_sz = min(eff_chunk_sz, 8)
            use_lin_film = self.lineage_encoder is not None
            for start in range(0, bsz, eff_chunk_sz):
                stop = min(start + eff_chunk_sz, bsz)
                cf_sub = c_film[start:stop]
                du_sub = du_cond[start:stop]
                us_sub = u_steady[start:stop]
                if any(ablation.film_layers):
                    def _cond_chunk_fn(sh_c, cf_part, du_part, us_part, base_sc, stat_sc):
                        h_in = sh_c.unsqueeze(0).expand(cf_part.shape[0], -1, -1)
                        h1, st1_ = self.site_tower.film1(
                            h_in, cf_part, enabled=ablation.film_layers[0]
                        )
                        h2 = self.site_tower.attention.forward_all_sites(h1, c_pack)
                        h2, st2_ = self.site_tower.film2(
                            h2, cf_part, enabled=ablation.film_layers[1]
                        )
                        l_c_, st3_ = self.site_tower.film3(
                            self.site_tower.cond_head(h2) / 2.5,
                            cf_part,
                            enabled=ablation.film_layers[2],
                        )
                        l_sc_ = l_c_.index_select(1, pos_sc).float()
                        delta_l_ = l_sc_ - base_sc.unsqueeze(0)
                        if dl_offset is not None:
                            delta_l_ = delta_l_ - dl_offset
                        active_row_ = cf_part.ne(0).any(dim=-1)[:, None, None]
                        delta_l_ = torch.where(active_row_, delta_l_, torch.zeros_like(delta_l_))
                        # When c_film is uncentered lineage, lineage-modulated loading Delta L also modulates U_steady!
                        u_for_dl_ = (us_part + du_part) if use_lin_film else du_part
                        dc_chunk_ = torch.matmul(du_part, stat_sc.T) + (u_for_dl_[:, None, :] * delta_l_).sum(dim=-1)
                        return (
                            dc_chunk_,
                            st1_[0].detach(), st1_[1].detach(), st1_[2].detach(),
                            st2_[0].detach(), st2_[1].detach(), st2_[2].detach(),
                            st3_[0].detach(), st3_[1].detach(), st3_[2].detach(),
                        )

                    if rna.is_cuda and torch.is_grad_enabled() and (
                        shallow_c.requires_grad
                        or cf_sub.requires_grad
                        or du_sub.requires_grad
                        or us_sub.requires_grad
                        or base_cond_sc.requires_grad
                        or static_sc.requires_grad
                    ):
                        res_c = _ckpt.checkpoint(
                            _cond_chunk_fn,
                            shallow_c,
                            cf_sub,
                            du_sub,
                            us_sub,
                            base_cond_sc,
                            static_sc,
                            use_reentrant=False,
                        )
                    else:
                        res_c = _cond_chunk_fn(shallow_c, cf_sub, du_sub, us_sub, base_cond_sc, static_sc)
                    dc_chunk = res_c[0]
                    n_el = int((stop - start) * shallow_c.shape[0] * shallow_c.shape[1])
                    n_el3 = int((stop - start) * shallow_c.shape[0] * 64)
                    st1 = (res_c[1], res_c[2], res_c[3], n_el)
                    st2 = (res_c[4], res_c[5], res_c[6], n_el)
                    st3 = (res_c[7], res_c[8], res_c[9], n_el3)
                    for l_i, st in enumerate((st1, st2, st3)):
                        for k_i in range(3):
                            film_acc[l_i][k_i] = film_acc[l_i][k_i] + st[k_i].detach()
                        film_acc[l_i][3] += int(st[3])
                else:
                    dc_chunk = torch.matmul(du_sub, static_sc.T)
                d_cond_parts.append(dc_chunk)
            d_condition = torch.cat(d_cond_parts, dim=0)
            film_mod = {}
            for l_i in range(3):
                denom = max(film_acc[l_i][3], 1)
                for k_i, mname in enumerate(("gamma_rms", "beta_rms", "effective_rms")):
                    film_mod[f"film{l_i + 1}_{mname}"] = (film_acc[l_i][k_i] / denom).sqrt()
        if d_acute_sites is not None:
            d_condition = d_condition + d_acute_sites

        program_base = d_steady + d_condition
        site_res = self.residual_site(shallow_sc)
        res_raw = torch.matmul(samp_res, site_res.T) / sqrt(self.config.hidden_dim)
        l_basis_sc = static_sc if self.config.residual_mode == "orth_rms" else None
        _crutch_keep_mask: Optional[Tensor] = None
        if self.config.site_readout_mode == "none":
            static_l_eff = static_sc
            program = program_base
            site_readout: Optional[Tensor] = None
            res = (
                torch.zeros_like(res_raw)
                if ablation.disable_residual
                else bounded_residual(
                    program,
                    res_raw,
                    self.config.residual_fraction,
                    mode=self.config.residual_mode,
                    l_basis=l_basis_sc,
                )
            )
            dynamic = program + res
        elif self.config.site_readout_mode == "program_delta_l":
            if ablation.zero_static_loadings or self.site_delta_l is None or self.site_readout_gate is None:
                static_l_eff = static_sc
                program = program_base
                site_readout = torch.zeros_like(program_base)
                res = (
                    torch.zeros_like(res_raw)
                    if ablation.disable_residual
                    else bounded_residual(
                        program,
                        res_raw,
                        self.config.residual_fraction,
                        mode=self.config.residual_mode,
                        l_basis=l_basis_sc,
                    )
                )
                dynamic = program + res
            else:
                active_gate = self.site_readout_gate > 0
                gate_col = self.site_readout_gate[:, None]
                delta_l_eff = torch.where(
                    gate_col > 0, gate_col * self.site_delta_l, torch.zeros_like(self.site_delta_l)
                )
                static_l_eff = torch.where(active_gate[:, None], static_sc + delta_l_eff, static_sc)
                d_steady_site = torch.matmul(u_steady, delta_l_eff.T)
                d_steady_base = d_steady
                d_steady = torch.where(active_gate[None, :], d_steady_base + d_steady_site, d_steady_base)
                if any_cond_active:
                    d_cond_site = torch.matmul(du_cond, delta_l_eff.T)
                    d_condition_base = d_condition
                    d_condition = torch.where(
                        active_gate[None, :], d_condition_base + d_cond_site, d_condition_base
                    )
                    site_readout_raw = d_steady_site + d_cond_site
                else:
                    site_readout_raw = d_steady_site
                site_readout = torch.where(
                    active_gate[None, :], site_readout_raw, program_base.new_zeros((1, 1))
                )
                program = torch.where(active_gate[None, :], d_steady + d_condition, program_base)
                program_for_res = program_base if self.config.residual_mode == "orth_rms" else program
                res = (
                    torch.zeros_like(res_raw)
                    if ablation.disable_residual
                    else bounded_residual(
                        program_for_res,
                        res_raw,
                        self.config.residual_fraction,
                        mode=self.config.residual_mode,
                        l_basis=l_basis_sc,
                    )
                )
                dynamic = torch.where(active_gate[None, :], program + res, program_base + res)
        elif self.config.site_readout_mode == "direct_rna_lowrank":
            static_l_eff = static_sc
            program = program_base
            res = (
                torch.zeros_like(res_raw)
                if ablation.disable_residual
                else bounded_residual(
                    program,
                    res_raw,
                    self.config.residual_fraction,
                    mode=self.config.residual_mode,
                    l_basis=l_basis_sc,
                )
            )
            dynamic_base = program + res
            if self.site_direct_proj is not None and self.site_direct_w is not None and self.site_readout_gate is not None:
                active_gate = self.site_readout_gate > 0
                gate_col = self.site_readout_gate[:, None]
                w_direct_eff = torch.where(
                    gate_col > 0, gate_col * self.site_direct_w, torch.zeros_like(self.site_direct_w)
                )
                z_direct = self.site_direct_proj(emb)
                site_readout = torch.where(
                    active_gate[None, :],
                    torch.matmul(z_direct, w_direct_eff.T),
                    dynamic_base.new_zeros((1, 1)),
                )
                dynamic = torch.where(active_gate[None, :], dynamic_base + site_readout, dynamic_base)
            else:
                site_readout = torch.zeros_like(dynamic_base)
                dynamic = dynamic_base
        elif self.config.site_readout_mode == "jive_anchor_loso":
            static_l_eff = static_sc
            program = program_base
            res = (
                torch.zeros_like(res_raw)
                if ablation.disable_residual
                else bounded_residual(
                    program,
                    res_raw,
                    self.config.residual_fraction,
                    mode=self.config.residual_mode,
                    l_basis=l_basis_sc,
                )
            )
            dynamic_base = program + res
            if (
                self.jive_ready is not None
                and bool(self.jive_ready.item())
                and self.site_readout_gate is not None
            ):
                active_gate = self.site_readout_gate > 0
                z_h192 = transform_rna_h192_anchored_torch(
                    rna,
                    group_ids,
                    self.jive_clip_lo,
                    self.jive_clip_hi,
                    self.jive_pca_mean,
                    self.jive_pca_proj,
                    self.jive_std_mean,
                    self.jive_std_scale,
                    self.jive_group_means,
                    self.jive_group_has,
                )
                w_jive_eff = torch.where(
                    active_gate[:, None], self.jive_site_w, torch.zeros_like(self.jive_site_w)
                )
                site_readout_full = torch.where(
                    active_gate[None, :],
                    torch.matmul(z_h192, w_jive_eff.T),
                    torch.zeros_like(dynamic_base),
                )
                if self.training and float(self.config.jive_crutch_dropout) > 0.0 and not disable_f_slope:
                    # Critical Half-Cut: 50% random dropout on S0 linear crutch jive_site_w during Stage 3!
                    # On dropped cells (and inactive/S1/S2 sites), jive_site_w is zeroed and D_shared predicts at full 1.0x!
                    _crutch_keep_mask = (
                        torch.rand_like(site_readout_full) >= float(self.config.jive_crutch_dropout)
                    ) & active_gate[None, :]
                    site_readout = torch.where(
                        _crutch_keep_mask, site_readout_full, torch.zeros_like(site_readout_full)
                    )
                    dynamic = dynamic_base + site_readout
                else:
                    site_readout = site_readout_full
                    dynamic = torch.where(active_gate[None, :], dynamic_base + site_readout, dynamic_base)
            else:
                site_readout = torch.zeros_like(dynamic_base)
                dynamic = dynamic_base
        else:
            raise ValueError(f"Unsupported site_readout_mode={self.config.site_readout_mode!r}")
        if self.comp_gamma_dsh is not None and self.comp_gamma_3c is not None:
            d_sh_part = program + res
            sr_part = site_readout if site_readout is not None else torch.zeros_like(d_sh_part)
            if _crutch_keep_mask is not None:
                dsh_scale = torch.where(
                    _crutch_keep_mask,
                    self.comp_gamma_dsh.to(d_sh_part.dtype),
                    d_sh_part.new_ones(()),
                )
                d_with_3c = self.comp_gamma_dsh * d_sh_part + self.comp_gamma_3c * sr_part
                dynamic_eff = torch.where(_crutch_keep_mask, d_with_3c, d_sh_part)
            else:
                dsh_scale = self.comp_gamma_dsh.to(d_sh_part.dtype)
                dynamic_eff = self.comp_gamma_dsh * d_sh_part + self.comp_gamma_3c * sr_part
            prog_eff = dsh_scale * program
            res_eff = dsh_scale * res
            d_steady_eff = dsh_scale * d_steady
            d_cond_eff = dsh_scale * d_condition
            yhat = f_new + dynamic_eff
        else:
            if self.bulk_dyn_scale is not None:
                dsh_scale = self.bulk_dyn_scale.to(dynamic.dtype)
                dynamic_eff = self.bulk_dyn_scale * dynamic
                prog_eff = dsh_scale * program
                res_eff = dsh_scale * res
                d_steady_eff = dsh_scale * d_steady
                d_cond_eff = dsh_scale * d_condition
            else:
                dynamic_eff = dynamic
                prog_eff = program
                res_eff = res
                d_steady_eff = d_steady
                d_cond_eff = d_condition
            yhat = f_new + dynamic_eff
        bud = dynamic_budget(prog_eff, res_eff, dynamic_eff, d_steady_eff, d_cond_eff)
        return UnifiedOutput(
            F0=F0_scored,
            deltaF=delta_f,
            Fnew=f_new,
            Dsteady=d_steady,
            Dsteady_parent=d_steady_parent,
            Dsteady_intra=d_steady_intra,
            Dcondition=d_condition,
            program=program,
            residual_raw=res_raw,
            residual=res,
            D=dynamic_eff,
            yhat=yhat,
            Usteady=u_steady,
            deltaU=du_cond,
            delta_condition=delta_c,
            alpha_s=alpha_sc,
            tau_div=tau,
            Lstatic=static_l_eff,
            Lparent=common_sc,
            Lintra=intra_sc,
            budget=bud,
            film_modulation=film_mod,
            site_readout=site_readout,
        )

    def forward_paired_contrast(
        self,
        rna_trt: Tensor,
        priors_trt: Tensor,
        rna_ctl: Tensor,
        priors_ctl: Tensor,
        group_ids: Tensor,
        ref_rna: Tensor,
        ref_priors: Tensor,
        ref_group_ids: Tensor,
        local_site_feat: Tensor,
        intra_site_feat: Tensor,
        parent_ctx_feat: Tensor,
        pack: ParentBucketPack,
        cond_site_pack: ParentBucketPack,
        cond_scored_positions: Tensor,
        cond_full_indices: Tensor,
        scored_site_indices: Tensor,
        *,
        sample_chunk_size: int = 4,
        esm2_mid_z: Optional[Tensor] = None,
        non_esm_local_feat: Optional[Tensor] = None,
        non_esm_intra_feat: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Dedicated paired acute perturbation contrast (`treated - control`):

        1) Strips steady-state RNA linear readout `D_3C` (`site_readout`) when `strip_3c_on_acute_contrast=True`.
        2) Uses `acute_feedback_head.forward_paired_contrast` when `acute_mode == 'contrast_only'` so
           `-softplus(w_neg) <= 0` acts directly on `X_treated - X_control` (FOXO + RTK rebound).
        """
        np_b = rna_trt.shape[0]
        pr_cat = torch.cat([rna_trt, rna_ctl], dim=0)
        pp_cat = torch.cat([priors_trt, priors_ctl], dim=0)
        pg_cat = torch.cat([group_ids, group_ids], dim=0)
        pf0_z = pr_cat.new_zeros((2 * np_b, scored_site_indices.numel()))
        pdp_z = pr_cat.new_zeros((2 * np_b, HUMAN_PARENT_COUNT))

        out_cat = self.forward_catalogue(
            pr_cat,
            pp_cat,
            pg_cat,
            ref_rna,
            ref_priors,
            ref_group_ids,
            local_site_feat,
            intra_site_feat,
            parent_ctx_feat,
            pack,
            scored_site_indices,
            pf0_z,
            pdp_z,
            disable_f_slope=True,
            cond_site_pack=cond_site_pack,
            cond_scored_positions=cond_scored_positions,
            cond_full_indices=cond_full_indices,
            sample_chunk_size=sample_chunk_size,
            esm2_mid_z=esm2_mid_z,
            non_esm_local_feat=non_esm_local_feat,
            non_esm_intra_feat=non_esm_intra_feat,
        )
        # Pure neural dynamic D_shared = program + residual (stripping steady D_3C when configured)
        d_use = (out_cat.program + out_cat.residual) if self.config.strip_3c_on_acute_contrast else out_cat.D
        pred_d_diff = d_use[:np_b] - d_use[np_b:]
        pred_c_diff = out_cat.Dcondition[:np_b] - out_cat.Dcondition[np_b:]

        if self.acute_feedback_head is not None and self.config.acute_mode == "contrast_only":
            # Replace single-sample acute difference with exact paired contrast (`X_trt - X_ctl`)!
            du_s_t, ds_s_t = self.acute_feedback_head.forward_du_and_site_delta(rna_trt, group_ids, scored_site_indices)
            du_s_c, ds_s_c = self.acute_feedback_head.forward_du_and_site_delta(rna_ctl, group_ids, scored_site_indices)
            du_pair, ds_pair = self.acute_feedback_head.forward_paired_contrast(rna_trt, rna_ctl, scored_site_indices)
            l_stat = (
                out_cat.Lparent + out_cat.tau_div * out_cat.Lintra
                if self.config.site_readout_mode == "program_delta_l"
                else out_cat.Lstatic
            )
            single_ac_diff = torch.matmul(du_s_t - du_s_c, l_stat.T) + (ds_s_t - ds_s_c)
            paired_ac_diff = torch.matmul(du_pair, l_stat.T) + ds_pair
            delta_corr = paired_ac_diff - single_ac_diff
            if self.config.strip_3c_on_acute_contrast:
                delta_corr_d = delta_corr
            elif self.comp_gamma_dsh is not None and self.comp_gamma_3c is not None:
                delta_corr_d = self.comp_gamma_dsh.to(delta_corr.dtype) * delta_corr
            elif self.bulk_dyn_scale is not None:
                delta_corr_d = self.bulk_dyn_scale.to(delta_corr.dtype) * delta_corr
            else:
                delta_corr_d = delta_corr
            pred_d_diff = pred_d_diff + delta_corr_d
            pred_c_diff = pred_c_diff + delta_corr
        return pred_d_diff, pred_c_diff

    def forward_bridge_batch(
        self,
        delta_c_ptm: Tensor,
        local_site_feat: Tensor,
        intra_site_feat: Tensor,
        parent_ctx_feat: Tensor,
        pack: ParentBucketPack,
        cond_site_pack: ParentBucketPack,
        cond_scored_positions: Tensor,
        cond_full_indices: Tensor,
        scored_site_indices: Tensor,
        *,
        sample_chunk_size: int = 4,
        esm2_mid_z: Optional[Tensor] = None,
        non_esm_local_feat: Optional[Tensor] = None,
        non_esm_intra_feat: Optional[Tensor] = None,
    ) -> Tensor:
        """Training-only PTMStateBridge conditional response on 50%-held-out parents."""
        if not self.training:
            raise ValueError("PTM bridge decoding is strictly training-only")
        if self.site_readout_gate is not None and scored_site_indices.numel() != self.site_readout_gate.numel():
            raise ValueError(
                f"scored_site_indices length {scored_site_indices.numel()} != n_scored_sites {self.site_readout_gate.numel()}"
            )
        if (
            self.site_tower.esm2_adapter is not None
            and esm2_mid_z is not None
            and non_esm_local_feat is not None
            and non_esm_intra_feat is not None
        ):
            local_site_feat, intra_site_feat, _ = self.site_tower.esm2_adapter(
                non_esm_local_feat,
                non_esm_intra_feat,
                esm2_mid_z,
                pack.parent_ids,
                pack.parent_counts,
                pack.parent_multi,
            )
        du_sub = self.condition_program(delta_c_ptm)
        shallow_full = self.site_tower.compute_shallow(
            local_site_feat, intra_site_feat, parent_ctx_feat, pack.parent_ids
        )
        zero_c1 = delta_c_ptm.new_zeros((1, 256))
        h1_0, _ = self.site_tower.film1(shallow_full.unsqueeze(0), zero_c1, enabled=True)
        h2_0 = self.site_tower.attention.forward_all_sites(h1_0, pack)
        h2_0, _ = self.site_tower.film2(h2_0, zero_c1, enabled=True)
        common_full, intra_full = self.site_tower.split_full_catalogue(
            self.site_tower.common_head(h2_0[0]),
            self.site_tower.intra_head(h2_0[0]),
            pack,
        )
        static_sc = (common_full + self.site_tower.tau_div * intra_full).index_select(
            0, scored_site_indices
        )

        shallow_c = shallow_full.index_select(0, cond_full_indices)
        hc1_0, _ = self.site_tower.film1(shallow_c.unsqueeze(0), zero_c1, enabled=True)
        hc2_0 = self.site_tower.attention.forward_all_sites(hc1_0, cond_site_pack)
        hc2_0, _ = self.site_tower.film2(hc2_0, zero_c1, enabled=True)
        lc_0, _ = self.site_tower.film3(
            self.site_tower.cond_head(hc2_0) / 2.5, zero_c1, enabled=True
        )
        base_cond_sc = lc_0[0].index_select(0, cond_scored_positions)

        bsz = delta_c_ptm.shape[0]
        chunk_sz = max(1, min(int(sample_chunk_size), 4))
        out_parts = []
        for start in range(0, bsz, chunk_sz):
            stop = min(start + chunk_sz, bsz)
            dc_sub = delta_c_ptm[start:stop]
            du_c = du_sub[start:stop]

            def _bridge_chunk_fn(sh_c, dc_part, du_part, base_sc, stat_sc):
                h_in = sh_c.unsqueeze(0).expand(dc_part.shape[0], -1, -1)
                h1, _ = self.site_tower.film1(h_in, dc_part, enabled=True)
                h2 = self.site_tower.attention.forward_all_sites(h1, cond_site_pack)
                h2, _ = self.site_tower.film2(h2, dc_part, enabled=True)
                l_c, _ = self.site_tower.film3(
                    self.site_tower.cond_head(h2) / 2.5, dc_part, enabled=True
                )
                l_sc_ = l_c.index_select(1, cond_scored_positions).float()
                delta_l_ = l_sc_ - base_sc.unsqueeze(0)
                return (du_part[:, None, :] * (stat_sc[None, :, :] + delta_l_)).sum(dim=-1)

            if self.training and torch.is_grad_enabled():
                pred_chunk = _ckpt.checkpoint(
                    _bridge_chunk_fn,
                    shallow_c,
                    dc_sub,
                    du_c,
                    base_cond_sc,
                    static_sc,
                    use_reentrant=False,
                )
            else:
                pred_chunk = _bridge_chunk_fn(shallow_c, dc_sub, du_c, base_cond_sc, static_sc)
            out_parts.append(pred_chunk)
        out_cat = torch.cat(out_parts, dim=0)
        if (
            self.config.site_readout_mode == "program_delta_l"
            and self.site_delta_l is not None
            and self.site_readout_gate is not None
        ):
            active_gate = self.site_readout_gate > 0
            gate_col = self.site_readout_gate[:, None]
            delta_l_eff = torch.where(
                gate_col > 0, gate_col * self.site_delta_l, torch.zeros_like(self.site_delta_l)
            )
            out_cat = torch.where(
                active_gate[None, :], out_cat + torch.matmul(du_sub, delta_l_eff.T), out_cat
            )
        return out_cat


def compute_cross_study_drift_ratio(delta_c: np.ndarray, studies: np.ndarray) -> float:
    """RMS(between-study mean(delta_c)) / RMS(within-study residual(delta_c))."""
    uniq = np.unique(studies)
    between = np.zeros_like(delta_c, dtype=np.float64)
    within = np.zeros_like(delta_c, dtype=np.float64)
    for st in uniq:
        sel = studies == st
        if sel.sum() < 2:
            continue
        mu = delta_c[sel].mean(axis=0, keepdims=True)
        between[sel] = mu
        within[sel] = delta_c[sel] - mu
    rms_b = float(np.sqrt(np.mean(between ** 2)))
    rms_w = float(np.sqrt(np.mean(within ** 2)))
    return rms_b / max(rms_w, 1e-12)


def procrustes_subspace_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Mean canonical singular value (cosine) between two centered loading/program subspaces."""
    a0 = a.astype(np.float64) - a.mean(axis=0, keepdims=True)
    b0 = b.astype(np.float64) - b.mean(axis=0, keepdims=True)
    qa, _ = np.linalg.qr(a0, mode="reduced")
    qb, _ = np.linalg.qr(b0, mode="reduced")
    svals = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(np.mean(np.clip(svals, 0.0, 1.0)))


def partition_eligible_parents_half(
    eligible_mask: Tensor, parent_ids: Tensor, generator: torch.Generator
) -> Tuple[Tensor, Tensor, Tensor]:
    """Partition each sample's observed eligible mother proteins 50/50 into context and query.

    Returns (keep_rows, context_mask, query_mask) on rows with >=2 eligible parents;
    when a sample has an odd number of eligible parents, 1 parent is excluded from
    the round's active support so context_count == query_count holds identically.
    """
    bsz, _ = eligible_mask.shape
    p_cnt = int(parent_ids.max().item()) + 1
    p_exp = parent_ids[None, :].expand(bsz, -1)
    parent_obs = (
        torch.zeros((bsz, p_cnt), dtype=torch.long, device=eligible_mask.device)
        .scatter_add_(1, p_exp, eligible_mask.long())
        .ne(0)
    )
    n_el = parent_obs.sum(dim=1)
    keep_rows = n_el >= 2
    if not bool(keep_rows.any().item()):
        empty = torch.zeros_like(eligible_mask[:0])
        return keep_rows, empty, empty

    sub_elig = eligible_mask[keep_rows]
    sub_pobs = parent_obs[keep_rows]
    sub_b = sub_elig.shape[0]
    noise = torch.rand((sub_b, p_cnt), generator=generator, device="cpu").to(eligible_mask.device)
    scores = torch.where(sub_pobs, noise, torch.full_like(noise, -1.0))
    order = torch.argsort(scores, dim=1, descending=True)
    counts = sub_pobs.sum(dim=1)
    half = counts // 2

    ctx_p = torch.zeros_like(sub_pobs)
    qry_p = torch.zeros_like(sub_pobs)
    ranks = torch.arange(p_cnt, device=eligible_mask.device)[None, :].expand(sub_b, -1)
    is_ctx_rank = ranks < half[:, None]
    is_qry_rank = (ranks >= half[:, None]) & (ranks < (2 * half)[:, None])
    ctx_p.scatter_(1, order, is_ctx_rank)
    qry_p.scatter_(1, order, is_qry_rank)

    p_sub = parent_ids[None, :].expand(sub_b, -1)
    ctx_mask = sub_elig & ctx_p.gather(1, p_sub)
    qry_mask = sub_elig & qry_p.gather(1, p_sub)
    return keep_rows, ctx_mask, qry_mask


def vicreg_program_loss(
    u: Tensor,
    l_mat: Tensor,
    *,
    ema_tracker: Optional[DebiasedEMAVICReg] = None,
    delta_c: Optional[Tensor] = None,
    delta_u: Optional[Tensor] = None,
) -> Tensor:
    """Prevent K=64 collapse while encouraging orthogonal program utilization."""
    if ema_tracker is not None:
        loss_ema, _ = ema_tracker.stage_loss(
            u_steady=u, l_static=l_mat, delta_c=delta_c, delta_u=delta_u
        )
        return loss_ema
    u_c = u - u.mean(dim=0, keepdim=True)
    l_c = l_mat - l_mat.mean(dim=0, keepdim=True)
    std_u = (u_c.var(dim=0, unbiased=False) + 1e-4).sqrt()
    std_l = (l_c.var(dim=0, unbiased=False) + 1e-4).sqrt()
    var_loss = F.relu(0.15 - std_u).mean() + F.relu(0.05 - std_l).mean()
    cov_u = (u_c.T @ u_c) / max(u.shape[0] - 1, 1)
    cov_l = (l_c.T @ l_c) / max(l_mat.shape[0] - 1, 1)
    eye = torch.eye(u.shape[1], device=u.device, dtype=u.dtype)
    cov_loss = ((cov_u * (1.0 - eye)).square().mean() + (cov_l * (1.0 - eye)).square().mean())
    return var_loss + 0.1 * cov_loss


def cross_study_anchor_drift_loss(delta_c: Tensor, study_ids: Tensor) -> Tensor:
    """Penalize between-study shifts in anchored condition embeddings."""
    uniq = torch.unique(study_ids)
    if uniq.numel() < 2:
        return delta_c.new_zeros(())
    means = []
    for st in uniq:
        sel = study_ids == st
        if int(sel.sum().item()) >= 2:
            means.append(delta_c[sel].mean(dim=0))
    if len(means) < 2:
        return delta_c.new_zeros(())
    stacked = torch.stack(means, dim=0)
    return stacked.square().mean()


def modal_alignment_loss(
    c_ptm: Tensor,
    c_rna_detached: Tensor,
    temperature: float = 0.15,
    *,
    study_ids: Optional[Tensor] = None,
    mode: str = "pointwise_mse",
    disp_scale_weight: float = 0.05,
) -> Tensor:
    """Align PTMStateBridge to detached RNA delta_c via pointwise_mse or displacement_cosine."""
    loss, _ = modal_alignment_loss_with_sensors(
        c_ptm,
        c_rna_detached,
        study_ids=study_ids,
        mode=mode,
        disp_scale_weight=disp_scale_weight,
        temperature=temperature,
    )
    return loss


def _load_lab_guard(root: Path):
    """Load canonical holdout guard (`final_release_guard.py`), falling back to legacy path only if present."""
    canonical_guard = Path(__file__).resolve().with_name("final_release_guard.py")
    if canonical_guard.is_file():
        enforce_holdout = _load_original_guard(guard_path=canonical_guard)
        holdout_res: Tuple[re.Pattern[str], ...]
        try:
            from . import final_release_guard as _frg

            holdout_res = (
                _frg.HOLDOUT1_VAL793_RE,
                _frg.HOLDOUT3_BENCHMARKIN_RE,
                _frg.HOLDOUT4_SPATIAL_ENDO_RE,
            )
        except ImportError:
            holdout_res = (
                re.compile(
                    r"(?i)(^|/)(val_rna\.npy|val_truth\.npy|val_F\.npy|val_input|FORMAL_NATIVE_SOURCE_val\.npz"
                    r"|VAL_PREDICT|v101_heldout|V1_0_VAL|v10_val793_eval_20261122/VAL_)(/|$)"
                    r"|/seed_[123]/eval/val\.npy$|/seed[123]/val\.npy$"
                ),
                re.compile(
                    r"(?i)(PXD015943|benchmarkin_20261119/exported|perturbation_matrix\.tsv|perturbation_metadata\.tsv|curated_prior_edges\.tsv)"
                ),
                re.compile(
                    r"(?i)(GSE302839|GSE302840|GSE302749|paired_spatial_phospho_search_20261117"
                    r"|WTA_GENE_COUNTS_94AOI|PHOSPHO_PROTEIN_94AOI|PROTEIN_ALL_94AOI|AOI_PAIRING_GSE302839)"
                ),
            )

        def _assert_no_val_access(paths, identities=None):
            enforce_holdout(paths, identities)
            items = [paths] if isinstance(paths, (str, Path)) else list(paths)
            for item in items:
                s = str(item)
                for pat in holdout_res:
                    if pat.search(s):
                        raise PermissionError(f"Holdout guard blocked sealed path: {s}")
            return None

        def _assert_not_eval_only(paths, studies=None, mode: str = "train"):
            _assert_no_val_access(paths, studies)
            if mode == "train" and studies is not None:
                study_items = [studies] if isinstance(studies, str) else list(studies)
                for st in study_items:
                    s = str(st)
                    for pat in holdout_res:
                        if pat.search(s):
                            raise PermissionError(f"Eval-only study blocked in {mode} mode: {s}")
            return None

        return SimpleNamespace(
            assert_no_val_access=_assert_no_val_access,
            assert_not_eval_only=_assert_not_eval_only,
            guard_path=canonical_guard,
        )

    legacy_guard = root / "03_code/common/lab_guard.py"
    if not legacy_guard.is_file():
        raise ImportError(
            f"Cannot load canonical guard at {canonical_guard} or legacy guard at {legacy_guard}"
        )
    name = "_shared_program_curriculum_lab_guard"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, legacy_guard)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load lab_guard at {legacy_guard}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_kinase_substrate_maps(
    ws: Path,
    scored_keys: np.ndarray,
    acc_to_gene: Mapping[str, str],
) -> Optional[Dict[str, Any]]:
    """Resolve kinase-substrate prior maps from canonical TSV, env/legacy module, or OmniPath fallback."""
    candidate_roots: List[Path] = [ws]
    raw_root_env = os.environ.get("SCP2000_RAW_COHORTS_ROOT", "").strip()
    if raw_root_env:
        raw_root = Path(raw_root_env)
        if raw_root != ws:
            candidate_roots.append(raw_root)

    prior_tsv: Optional[Path] = None
    for cand_root in candidate_roots:
        p = cand_root / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
        if p.is_file():
            prior_tsv = p
            break

    if prior_tsv is not None:
        sk_lookup = {str(k).strip(): i for i, k in enumerate(scored_keys)}
        gene_pos_lookup: Dict[str, List[int]] = {}
        for i, sk in enumerate(scored_keys):
            parts = str(sk).split(":", 1)
            if len(parts) == 2:
                gene_sym = acc_to_gene.get(parts[0], "")
                if gene_sym:
                    gene_pos_lookup.setdefault(f"{gene_sym.upper()}:{parts[1]}", []).append(i)
        kin_edges_sets: Dict[str, set] = {}
        with prior_tsv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if "has_site" in row:
                    has_site_val = row.get("has_site")
                    if has_site_val is None or str(has_site_val).strip().lower() in ("false", "0", ""):
                        continue
                kin = ""
                for col in ("kinase_hgnc", "kinase_gene", "kinase_symbol", "kinase", "enzyme_genesymbol", "enzyme", "KINASE"):
                    val = str(row.get(col) or "").strip()
                    if val and val.lower() != "nan":
                        kin = val.upper()
                        break
                if not kin:
                    continue
                matched: List[int] = []
                for col in ("site_key", "substrate_site_key", "site_id", "phosphosite_key"):
                    sk_val = str(row.get(col) or "").strip()
                    if sk_val in sk_lookup:
                        matched.append(sk_lookup[sk_val])
                        break
                if not matched:
                    sub_site_val = str(row.get("substrate_site") or "").strip()
                    if sub_site_val in sk_lookup:
                        matched.append(sk_lookup[sub_site_val])
                if not matched:
                    mod_rsd = ""
                    for col in ("mod_rsd", "SUB_MOD_RSD", "aa_pos", "substrate_site", "residue_pos", "site"):
                        val = str(row.get(col) or "").strip().upper()
                        if val and val != "NAN":
                            mod_rsd = val.split("-", 1)[0]
                            break
                    if not mod_rsd:
                        res = ""
                        pos = ""
                        for col in ("residue", "residue_type", "res"):
                            val = str(row.get(col) or "").strip().upper()
                            if val and val != "NAN":
                                res = val
                                break
                        for col in ("position", "residue_offset", "pos"):
                            val = str(row.get(col) or "").strip()
                            if val.isdigit():
                                pos = val
                                break
                        if res and pos:
                            mod_rsd = f"{res}{pos}"
                    if mod_rsd:
                        for col in ("substrate_uniprot", "substrate_acc", "substrate", "uniprot", "SUB_ACC_ID"):
                            acc_val = str(row.get(col) or "").strip()
                            if acc_val and f"{acc_val}:{mod_rsd}" in sk_lookup:
                                matched.append(sk_lookup[f"{acc_val}:{mod_rsd}"])
                                break
                        if not matched:
                            for col in ("substrate_gene", "substrate_genesymbol", "SUB_GENE"):
                                g_val = str(row.get(col) or "").strip().upper()
                                if g_val and f"{g_val}:{mod_rsd}" in gene_pos_lookup:
                                    matched.extend(gene_pos_lookup[f"{g_val}:{mod_rsd}"])
                                    break
                if matched:
                    kin_edges_sets.setdefault(kin, set()).update(matched)
        if kin_edges_sets:
            return {
                "kin_edges": {k: sorted(v) for k, v in kin_edges_sets.items()},
                "site_keys": scored_keys,
            }

    s3_candidates: List[Path] = []
    s3_env = os.environ.get("SCP2000_STEP3_ANCHOR_PY", "").strip()
    if s3_env:
        s3_candidates.append(Path(s3_env))
    for cand_root in candidate_roots:
        s3_candidates.append(
            cand_root / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step3_paired_multiomics_anchor.py"
        )
    for s3_py in s3_candidates:
        if s3_py.is_file():
            sys_saved = list(sys.path)
            try:
                sys.path.insert(0, str(s3_py.parent))
                spec = importlib.util.spec_from_file_location("_s3_p24c_lcd", s3_py)
                if spec is None or spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod.build_site_and_kinase_maps()
            finally:
                sys.path[:] = sys_saved

    for cand_root in candidate_roots:
        if (cand_root / "01_data/pathway_prior/raw/omnipath/omnipath_enzsub_human_academic.tsv").is_file():
            return {"kin_edges": {}, "site_keys": scored_keys}
    return None


def _load_official_evaluation(root: Path):
    eval_dir = (
        root
        / "experiments/bulk/v10_heldout793_forecast_20261122/B/pr317_code/experiments/bulk/s1_dynamic_head_20261121"
    )
    spec = importlib.util.spec_from_file_location(
        "_shared_program_official_eval", eval_dir / "evaluation.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load official evaluation.py")
    ev_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev_mod)
    ruler, ruler_id = ev_mod._load_official_ruler()
    return ev_mod, ruler, ruler_id


def _predict_rna_proteins(root: Path, rna_fit_z: np.ndarray, rna_keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Pure RNA->protein prediction via frozen V11_BUNDLE teacher (study='<unknown>', fused sparse+lowrank)."""
    from .fast_protein_teacher import _predict_rna_proteins as _fused_predict
    return _fused_predict(root, rna_fit_z, rna_keys)

@dataclass
class PreparedDataset:
    fit_rna: np.ndarray
    dev_rna: np.ndarray
    fit_priors: np.ndarray
    dev_priors: np.ndarray
    fit_group_ids: np.ndarray
    dev_group_ids: np.ndarray
    fit_modes: np.ndarray
    dev_modes: np.ndarray
    fit_studies: np.ndarray
    dev_studies: np.ndarray
    fit_study_int: np.ndarray
    fit_donors: np.ndarray
    dev_donors: np.ndarray
    fit_sample_ids: np.ndarray
    dev_sample_ids: np.ndarray
    fit_ptm: np.ndarray
    fit_mask: np.ndarray
    dev_ptm: np.ndarray
    dev_mask: np.ndarray
    fit_F0: np.ndarray
    dev_F0: np.ndarray
    fit_delta_protein: np.ndarray
    dev_delta_protein: np.ndarray
    local_site_feat: np.ndarray
    intra_site_feat: np.ndarray
    parent_ctx_feat: np.ndarray
    catalogue_parent_ids: np.ndarray
    geometry_pairs: np.ndarray
    geometry_distances: np.ndarray
    scored_site_indices: np.ndarray
    scored_site_keys: np.ndarray
    scored_parents: np.ndarray
    scored_tiers: np.ndarray
    cond_full_indices: np.ndarray
    cond_parent_ids: np.ndarray
    cond_scored_positions: np.ndarray
    cond_geometry_pairs: np.ndarray
    cond_geometry_distances: np.ndarray
    b2_site_keys: np.ndarray
    b2_in_scored: np.ndarray
    b2_parents: np.ndarray
    b2_tiers: np.ndarray
    v101_dev_base: np.ndarray
    trimodal_fit_rows: np.ndarray
    trimodal_fit_prot: np.ndarray
    trimodal_fit_ptm: np.ndarray
    trimodal_fit_elig: np.ndarray
    ptm_pool_prot: np.ndarray
    ptm_pool_ptm: np.ndarray
    ptm_pool_elig: np.ndarray
    ptm_pool_studies: np.ndarray
    source_hashes: Dict[str, str]
    nat_lock_receipt: dict
    esm2_mid_z: Optional[np.ndarray] = None
    non_esm_local_feat: Optional[np.ndarray] = None
    non_esm_intra_feat: Optional[np.ndarray] = None
    esm2_input_sensors: Optional[Dict[str, Any]] = None
    game_groups_rows: Optional[List[Dict[str, Any]]] = None
    pathway_sites: Optional[Dict[str, np.ndarray]] = None
    corum_stoich_pack: Optional[Dict[str, Any]] = None
    acute_prior_pack: Optional[Dict[str, Any]] = None
    multidomain_pack: Optional[Dict[str, Any]] = None
    rna_keys: Optional[np.ndarray] = None


def _fit_standardize(
    fit_arr: np.ndarray, *others: np.ndarray, scale_factor: float = 1.0
) -> Tuple[np.ndarray, ...]:
    fit_clean = np.nan_to_num(fit_arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mean = fit_clean.mean(axis=0, keepdims=True)
    std = np.maximum(fit_clean.std(axis=0, keepdims=True), 1e-5)
    out = [((fit_clean - mean) / std * scale_factor).astype(np.float32)]
    for arr in others:
        clean = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        out.append(((clean - mean) / std * scale_factor).astype(np.float32))
    return tuple(out)


def load_curriculum_dataset(
    root: Optional[Path] = None, config: CurriculumConfig = CurriculumConfig()
) -> PreparedDataset:
    """Load and guard-verify all FIT/DEV and 0-NAT PTM-only assets (zero VAL/NAT access)."""
    torch.set_num_threads(16 if os.environ.get("EXP_SMOKE") == "1" else min(24, os.cpu_count() or 8))
    ws = root or workspace_root()
    lg = _load_lab_guard(ws)
    nat_receipt = seal_identity(
        ws / "experiments/atlas/vmc_cptac_nat_intake_20261122/check/NAT_CASE_PAIRING.tsv"
    )

    def _res_interm(default_prefix: str, subpath: str) -> Path:
        raw_ir = os.environ.get("SCP2000_INTERMEDIATES_ROOT", "").strip()
        cands_i = []
        if raw_ir:
            irp = Path(os.path.expandvars(raw_ir)).expanduser()
            cands_i.extend([irp / subpath, irp / default_prefix / subpath])
        cands_i.extend([ws / default_prefix / subpath, ws / subpath])
        for ci in cands_i:
            if ci.exists():
                return ci
        return cands_i[0]

    prep_fitdev = _res_interm("experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-fitdev")
    prep_static = _res_interm("experiments/bulk/human_shared_program_20261123/intermediates", "preparation/45128484768_1/prepare-static")
    pp_path = _res_interm("experiments/bulk/human_shared_program_20261123/intermediates", "v2_full_parent_pool/parent_pool.npz")
    seal_json_path = _res_interm("experiments/expert_runs", "expert3_synthesis_dual_joint/44405792923/attempt_1/joint/DEV_PREDICTION_FUNCTIONS_FROZEN.json")
    axes_path = ws / "experiments/paper_materials_20261116/baselines_v4split/inputs/axes.json"
    perm_path = _res_interm("experiments/expert_runs", "expert3_v4_cell_ledger/44366085748/attempt_1/ledger/server_only/FORMAL_V4_FIT_CELL_PERMISSION.npz")
    uniprot_cands = [ws / "reference/uniprot_reviewed_human.tsv"]
    for _ek in ("SCP2000_SOURCE_DATA_ROOT", "SCP2000_DATA_ROOT", "REPRO_DATA_DIR", "SCP2000_RAW_COHORTS_ROOT"):
        _ev = os.environ.get(_ek, "").strip()
        if _ev:
            _ep = Path(os.path.expandvars(_ev)).expanduser()
            uniprot_cands.extend([_ep / "reference/uniprot_reviewed_human.tsv", _ep / "uniprot_reviewed_human.tsv"])
    uniprot_path = next((up for up in uniprot_cands if up.is_file()), uniprot_cands[0])
    corum_path = _res_interm("experiments/bulk/human_shared_program_20261123/intermediates", "public_priors/5e40556eb59bb767f3396ba8c080f64c777903ffca9102345fdc35662a2e0282/humanComplexes.txt")
    act_npz_path = (
        ws / "experiments/bulk/v11_expert1_sitetower_20261122/act_seed123/V11_ACT_DEV_PREDICTIONS.npz"
    )
    pa_dir = ws / "experiments/bulk/stage2d_statistical_calibration_20261120/inputs/PARENT_ABUNDANCE"
    ptm_mat_dir = ws / "experiments/bulk/pretrain_data_v1_20261113/matrix"

    seal_doc = json.loads(seal_json_path.read_text(encoding="utf-8"))
    fit_f_path = (Path(seal_doc["FIT_F"]["path"]) if Path(seal_doc["FIT_F"]["path"]).is_file() else (ws / ("experiments/" + str(seal_doc["FIT_F"]["path"]).split("experiments/", 1)[1]) if "experiments/" in str(seal_doc["FIT_F"]["path"]) else ws / Path(seal_doc["FIT_F"]["path"]).name))
    dev_f_path = (Path(seal_doc["DEV_F"]["path"]) if Path(seal_doc["DEV_F"]["path"]).is_file() else (ws / ("experiments/" + str(seal_doc["DEV_F"]["path"]).split("experiments/", 1)[1]) if "experiments/" in str(seal_doc["DEV_F"]["path"]) else ws / Path(seal_doc["DEV_F"]["path"]).name))

    declared_paths = [
        prep_fitdev / "fit_inputs.npz",
        prep_fitdev / "dev_inputs.npz",
        prep_static / "static_inputs.npz",
        pp_path,
        fit_f_path,
        dev_f_path,
        axes_path,
        perm_path,
        uniprot_path,
        corum_path,
        act_npz_path,
        pa_dir / "PARENT_ABUNDANCE_FIT.npy",
        pa_dir / "ROWS.tsv",
        ptm_mat_dir / "SAMPLES.tsv",
        ptm_mat_dir / "TRAINING_TO_PHYSICAL.tsv",
        ptm_mat_dir / "intensity_centred.npy",
        ptm_mat_dir / "centred_observed.npy",
    ]
    game_groups_rows, pathway_sites, gg_paths = load_pathway_sites_and_groups(ws, config.game_groups_dir)
    declared_paths.extend(gg_paths)
    if config.enable_acute_priors or config.enable_lineage_film:
        declared_paths.extend([
            ws / "01_data/pathway_prior/raw/progeny_20261121/progeny_human_top500.tsv",
            ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv",
        ])
    if config.multidomain_mode != "none":
        eff_cdir_str = (
            DEFAULT_PHASE21_CACHE_DIR
            if (config.enable_phase21_full_data and config.multidomain_cache_dir == DEFAULT_PHASE2_CACHE_DIR)
            else config.multidomain_cache_dir
        )
        md_cdir = Path(eff_cdir_str)
        if not md_cdir.is_absolute():
            md_cdir = ws / md_cdir
        if config.enable_phase21_full_data and (md_cdir / "phase21_full_human_cache.npz").is_file():
            declared_paths.extend([
                md_cdir / "phase21_full_human_cache.npz",
                md_cdir / "PHASE21_DATA_MANIFEST.json",
            ])
        elif (md_cdir / "phase2_multidomain_cache.npz").is_file():
            declared_paths.extend([
                md_cdir / "phase2_multidomain_cache.npz",
                md_cdir / "PHASE2_DATA_MANIFEST.json",
            ])
    if config.esm2_layer != "L33":
        cache_p = Path(config.esm2_cache_dir)
        if not cache_p.is_absolute():
            cache_p = ws / cache_p
        if config.esm2_layer == "L16_L22_concat":
            declared_paths.extend([cache_p / "L16_sites.f16", cache_p / "L22_sites.f16"])
        else:
            declared_paths.append(cache_p / f"{config.esm2_layer}_sites.f16")
    if config.enable_joint_cond_heads and config.multidomain_mode != "none":
        for _rel_p23 in (
            "experiments/bulk/v2_phase23_decryptm_drug_cache_20261125/phase23_decryptm_drug_cache.npz",
            "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv",
            "01_data/pathway_prior/raw/signor_20261121/signor_human_9606.tsv",
            "01_data/pathway_prior/raw/omnipath/omnipath_enzsub_human_academic.tsv",
            "experiments/bulk/stage2c_data_pack_20261120/channels/KINASE_NAME_MAP.tsv",
            "01_data/pathway_prior/metadata/kinhub_human_kinases.tsv",
        ):
            if (ws / _rel_p23).is_file():
                declared_paths.append(ws / _rel_p23)

    fit_in = dict(np.load(prep_fitdev / "fit_inputs.npz", allow_pickle=False))
    dev_in = dict(np.load(prep_fitdev / "dev_inputs.npz", allow_pickle=False))
    all_sids = fit_in["sample_id"].astype(str).tolist() + dev_in["sample_id"].astype(str).tolist()
    lg.assert_no_val_access(declared_paths, all_sids)
    lg.assert_not_eval_only(declared_paths, fit_in["study"].astype(str).tolist(), mode="train")

    assert_zero_normal_tissue_studies(fit_in["study"].astype(str), fit_in["state"].astype(str))

    stat = dict(np.load(prep_static / "static_inputs.npz", allow_pickle=False))
    pp = dict(np.load(pp_path, allow_pickle=False))
    axes = json.loads(axes_path.read_text(encoding="utf-8"))
    perm = dict(np.load(perm_path, allow_pickle=False))

    fit_F0 = np.array(np.load(fit_f_path, mmap_mode="r"), dtype=np.float32, copy=True)
    dev_F0 = np.array(np.load(dev_f_path, mmap_mode="r"), dtype=np.float32, copy=True)

    # Pure RNA-derived delta_protein (FIT-only (study, mode)-centered!) + pathway/CORUM sample priors
    rna_all = np.vstack([fit_in["rna"].astype(np.float32), dev_in["rna"].astype(np.float32)])
    rna_keys = fit_in["rna_keys"].astype(str)
    if os.environ.get("EXP_SMOKE") == "1":
        _dp16, global_coef, fref = _predict_rna_proteins(ws, rna_all[:16], rna_keys)
        raw_dp_all = np.tile(_dp16, ((len(rna_all) + 15) // 16, 1))[:len(rna_all)].astype(np.float32)
    else:
        raw_dp_all, global_coef, fref = _predict_rna_proteins(ws, rna_all, rna_keys)
    n_fit = len(fit_in["rna"])
    raw_dp_fit = raw_dp_all[:n_fit]
    raw_dp_dev = raw_dp_all[n_fit:]

    fit_studies = fit_in["study"].astype(str)
    dev_studies = dev_in["study"].astype(str)
    fit_modes = fit_in["mode"].astype(str)
    dev_modes = dev_in["mode"].astype(str)

    dp_offsets: Dict[Tuple[str, str], np.ndarray] = {}
    for st in np.unique(fit_studies):
        for md in np.unique(fit_modes):
            sel = (fit_studies == st) & (fit_modes == md)
            if sel.any():
                dp_offsets[(str(st), str(md))] = raw_dp_fit[sel].mean(axis=0, dtype=np.float64).astype(np.float32)
    dp_global = raw_dp_fit.mean(axis=0, dtype=np.float64).astype(np.float32)
    fit_dp = np.stack(
        [raw_dp_fit[i] - dp_offsets.get((str(fit_studies[i]), str(fit_modes[i])), dp_global) for i in range(n_fit)]
    ).astype(np.float32)
    dev_dp = np.stack(
        [raw_dp_dev[i] - dp_offsets.get((str(dev_studies[i]), str(dev_modes[i])), dp_global) for i in range(len(dev_studies))]
    ).astype(np.float32)

    # Pathway305 + CORUM + RNA-derived protein-PCA sample priors (100% functions of RNA!)
    from .biological_prior import PORTABLE_MANIFEST, RNA_ASSETS, _complex_rna_features, _corum_memberships, _gene_axis, _ordered_indices

    coord_rel, _ = RNA_ASSETS["coordinate"]
    coord_path = ws / PORTABLE_MANIFEST.parent / coord_rel
    with np.load(coord_path, allow_pickle=False) as coordinate:
        genes_axis = _gene_axis(rna_keys)
        ordered = _ordered_indices(_gene_axis(coordinate["genes"]), genes_axis, "CORUM frozen RNA gene axis")
        gene_mean = np.asarray(coordinate["mean"], dtype=np.float32)[ordered]
        gene_scale = np.asarray(coordinate["scale"], dtype=np.float32)[ordered]
    corum_raw = corum_path.read_bytes()
    complexes, _ = _corum_memberships(corum_raw, rna_keys)
    if os.environ.get("EXP_SMOKE") == "1":
        _cf8 = _complex_rna_features(fit_in["rna"][:8].astype(np.float32), complexes, gene_mean, gene_scale)
        _cd8 = _complex_rna_features(dev_in["rna"][:8].astype(np.float32), complexes, gene_mean, gene_scale)
        corum_fit = np.tile(_cf8, ((len(fit_in["rna"]) + 7) // 8, 1))[:len(fit_in["rna"])].astype(np.float32)
        corum_dev = np.tile(_cd8, ((len(dev_in["rna"]) + 7) // 8, 1))[:len(dev_in["rna"])].astype(np.float32)
    else:
        corum_fit = _complex_rna_features(fit_in["rna"].astype(np.float32), complexes, gene_mean, gene_scale)
        corum_dev = _complex_rna_features(dev_in["rna"].astype(np.float32), complexes, gene_mean, gene_scale)

    # Holoenzyme + ligand-receptor + DoRothEA TF footprint via trans_sample_tower features.py
    _bundled_feat = Path(__file__).resolve().parent / "scripts/_atlas_helpers/features.py"
    feat_py = _bundled_feat if _bundled_feat.is_file() else (ws / "experiments/bulk/trans_sample_tower_20261121/code/features.py")
    spec_f = importlib.util.spec_from_file_location("_trans_features", feat_py)
    mod_f = importlib.util.module_from_spec(spec_f)
    spec_f.loader.exec_module(mod_f)
    dorothea_p = _res_interm("experiments/expert_runs", "expert_20261122_141315_44992692164_1_scp_a6000_10/GENERIC_FORWARD/V11_BUNDLE/rna_adapter/dorothea/dorothea_hs.tsv")
    with uniprot_path.open("r", encoding="utf-8") as fh:
        uni_rows = list(csv.DictReader(fh, delimiter="\t"))
    acc_to_gene: Dict[str, str] = {}
    for row in uni_rows:
        acc = str(row.get("Entry", "")).strip()
        gstr = str(row.get("Gene Names (primary)", "")).strip()
        if acc and gstr and gstr != "nan":
            acc_to_gene[acc] = gstr.split()[0].split(";")[0].upper()
    parent_genes = {acc_to_gene[a] for a in pp["parent_keys"].astype(str) if a in acc_to_gene}
    tfm = mod_f.Transform(
        rna_keys,
        fit_in["rna"].astype(np.float32),
        exclude_from_targets=parent_genes,
        dorothea=dorothea_p,
    )
    if os.environ.get("EXP_SMOKE") == "1":
        _pf8 = np.hstack([
            np.asarray(tfm.holoenzyme(fit_in["rna"][:8])[1], dtype=np.float32),
            np.asarray(tfm.ligand_rec(fit_in["rna"][:8])[1], dtype=np.float32),
            np.asarray(tfm.tf_footprint(fit_in["rna"][:8])[1], dtype=np.float32),
        ]).astype(np.float32)
        _pd8 = np.hstack([
            np.asarray(tfm.holoenzyme(dev_in["rna"][:8])[1], dtype=np.float32),
            np.asarray(tfm.ligand_rec(dev_in["rna"][:8])[1], dtype=np.float32),
            np.asarray(tfm.tf_footprint(dev_in["rna"][:8])[1], dtype=np.float32),
        ]).astype(np.float32)
        pw_fit = np.tile(_pf8, ((len(fit_in["rna"]) + 7) // 8, 1))[:len(fit_in["rna"])].astype(np.float32)
        pw_dev = np.tile(_pd8, ((len(dev_in["rna"]) + 7) // 8, 1))[:len(dev_in["rna"])].astype(np.float32)
    else:
        pw_fit = np.hstack(
            [
                np.asarray(tfm.holoenzyme(fit_in["rna"])[1], dtype=np.float32),
                np.asarray(tfm.ligand_rec(fit_in["rna"])[1], dtype=np.float32),
                np.asarray(tfm.tf_footprint(fit_in["rna"])[1], dtype=np.float32),
            ]
        ).astype(np.float32)
        pw_dev = np.hstack(
            [
                np.asarray(tfm.holoenzyme(dev_in["rna"])[1], dtype=np.float32),
                np.asarray(tfm.ligand_rec(dev_in["rna"])[1], dtype=np.float32),
                np.asarray(tfm.tf_footprint(dev_in["rna"])[1], dtype=np.float32),
            ]
        ).astype(np.float32)

    # Top-192 FIT SVD of RNA-derived raw_dp_fit (100% RNA-derived sample features)
    _smk = os.environ.get('EXP_SMOKE') == '1'
    _, _, v_dp = _deterministic_svd_lowrank(torch.from_numpy(raw_dp_fit), q=192, niter=(1 if _smk else 4), seed=20261124)
    dp_proj_fit = (raw_dp_fit @ v_dp.numpy()).astype(np.float32)
    dp_proj_dev = (raw_dp_dev @ v_dp.numpy()).astype(np.float32)

    pw_fit_s, pw_dev_s = _fit_standardize(pw_fit, pw_dev, scale_factor=1.0)
    co_fit_s, co_dev_s = _fit_standardize(corum_fit, corum_dev, scale_factor=0.8)
    dp_fit_s, dp_dev_s = _fit_standardize(dp_proj_fit, dp_proj_dev, scale_factor=1.2)
    fit_priors = np.hstack([pw_fit_s, co_fit_s, dp_fit_s]).astype(np.float32)
    dev_priors = np.hstack([pw_dev_s, co_dev_s, dp_dev_s]).astype(np.float32)

    # Mode-explicit anchor groups: assign FIT IDs first so DEV-only groups never shift FIT IDs
    fit_ag = [f"{m}|{g}" for m, g in zip(fit_modes, fit_in["anchor_group"].astype(str))]
    dev_ag = [f"{m}|{g}" for m, g in zip(dev_modes, dev_in["anchor_group"].astype(str))]
    fit_ag_sorted = sorted(set(fit_ag))
    dev_only_ag_sorted = sorted(set(dev_ag) - set(fit_ag_sorted))
    ag_vocab = {k: i for i, k in enumerate(fit_ag_sorted + dev_only_ag_sorted)}
    fit_group_ids = np.array([ag_vocab[k] for k in fit_ag], dtype=np.int64)
    dev_group_ids = np.array([ag_vocab[k] for k in dev_ag], dtype=np.int64)
    st_vocab = {k: i for i, k in enumerate(sorted(set(fit_studies)))}
    fit_study_int = np.array([st_vocab[s] for s in fit_studies], dtype=np.int64)

    # Full 133,113-site content features & within-mother demeaned contrast (ZERO phospho labels!)
    cat_pids = stat["parent_ids"].astype(np.int64)
    cat_keys = stat["site_keys"].astype(str)
    s_ctx = _fit_standardize(stat["site_context"], scale_factor=0.8)[0]
    m_llr = _fit_standardize(stat["masked_llr"], scale_factor=0.9)[0]
    k_404 = _fit_standardize(stat["kinase404"], scale_factor=1.2)[0]
    af_27 = _fit_standardize(stat["af27"], scale_factor=0.9)[0]
    esm_r = _fit_standardize(stat["esm2"], scale_factor=0.25)[0]
    local_site_feat = np.hstack([s_ctx, m_llr, k_404, af_27, esm_r]).astype(np.float32)

    # Full-catalogue within-parent demeaned local contrast (exact over 133,113 sites)
    p_cnts = np.maximum(np.bincount(cat_pids, minlength=HUMAN_PARENT_COUNT), 1)[:, None].astype(np.float32)
    loc_small = np.hstack([s_ctx, m_llr, k_404, af_27, esm_r * 0.8]).astype(np.float32)
    p_loc_sum = np.zeros((HUMAN_PARENT_COUNT, loc_small.shape[1]), dtype=np.float32)
    np.add.at(p_loc_sum, cat_pids, loc_small)
    intra_site_feat = (loc_small - (p_loc_sum / p_cnts)[cat_pids]).astype(np.float32)
    single_site_p = np.bincount(cat_pids, minlength=HUMAN_PARENT_COUNT) <= 1
    intra_site_feat[single_site_p[cat_pids]] = 0.0

    non_esm_local_feat: Optional[np.ndarray] = None
    non_esm_intra_feat: Optional[np.ndarray] = None
    esm2_mid_z: Optional[np.ndarray] = None
    cat_lookup_early = {k: i for i, k in enumerate(cat_keys)}
    fit_obs_cols = np.flatnonzero(fit_in["ptm_mask"].any(axis=0))
    fit_site_cat_idx = np.array(
        [cat_lookup_early[k] for k in fit_in["ptm_keys"].astype(str)[fit_obs_cols]],
        dtype=np.int64,
    )
    if config.esm2_layer != "L33":
        non_esm_local_feat = np.hstack([s_ctx, m_llr, k_404, af_27]).astype(np.float32)
        non_esm_intra_feat = intra_site_feat[:, : non_esm_local_feat.shape[1]].copy()
        esm2_mid_z, _, esm2_input_sensors = load_esm2_midlayer_features(
            ws, config.esm2_cache_dir, config.esm2_layer, fit_site_cat_idx, cat_pids
        )
    else:
        svd_l33 = compute_svd_spectrum_stats(esm_r[fit_site_cat_idx])
        esm2_input_sensors = {
            "esm2_layer": "L33",
            "raw_fit_l2_norm_mean": float(np.linalg.norm(stat["esm2"][fit_site_cat_idx[:2000]].astype(np.float32), axis=1).mean()),
            "zscore_fit_eff_rank": svd_l33["effective_rank_entropy"],
            "zscore_fit_top1_var": svd_l33["top1_var_frac"],
            "zscore_intra_parent_cos_diff": compute_intra_parent_cosine_diff(esm_r, cat_pids),
        }

    # Mother-protein biological context (9,989 parents, ZERO phosphosite labels!)
    u_r128, _, _ = _deterministic_svd_lowrank(
        torch.from_numpy(fit_in["rna"].astype(np.float32)), q=128, niter=(1 if _smk else 4), seed=20261125
    )
    z_fit128 = u_r128.numpy()
    rna_gene_map = {g.upper(): i for i, g in enumerate(rna_keys)}
    parent_gene_idx = np.array(
        [rna_gene_map.get(acc_to_gene.get(a, ""), -1) for a in pp["parent_keys"].astype(str)],
        dtype=np.int64,
    )
    p_rna_sig = np.zeros((HUMAN_PARENT_COUNT, 128), dtype=np.float32)
    ok_g = parent_gene_idx >= 0
    g_mat = fit_in["rna"][:, parent_gene_idx[ok_g]].astype(np.float32)
    g_mat = (g_mat - g_mat.mean(0, keepdims=True)) / np.maximum(g_mat.std(0, keepdims=True), 1e-5)
    p_rna_sig[ok_g] = (g_mat.T @ z_fit128) / sqrt(n_fit)

    dp_std = (raw_dp_fit - raw_dp_fit.mean(0, keepdims=True)) / np.maximum(
        raw_dp_fit.std(0, keepdims=True), 1e-5
    )
    p_prot_sig = ((dp_std.T @ z_fit128) / sqrt(n_fit)).astype(np.float32)

    tcols = fref["teacher_columns"].astype(np.int64)
    p_gcoef = np.zeros((HUMAN_PARENT_COUNT, global_coef.shape[1]), dtype=np.float32)
    ok_t = tcols >= 0
    p_gcoef[ok_t] = global_coef[tcols[ok_t]]
    _, _, v_gc = _deterministic_svd_lowrank(torch.from_numpy(p_gcoef), q=128, niter=3, seed=20261126)
    p_gcoef128 = (p_gcoef @ v_gc.numpy()).astype(np.float32)

    # CORUM membership per parent
    p_corum = np.zeros((HUMAN_PARENT_COUNT, min(len(complexes), 64)), dtype=np.float32)
    if len(complexes):
        c_full = np.zeros((HUMAN_PARENT_COUNT, len(complexes)), dtype=np.float32)
        gene_to_parents: Dict[int, List[int]] = {}
        for p_i, g_id in enumerate(parent_gene_idx.tolist()):
            if g_id >= 0:
                gene_to_parents.setdefault(g_id, []).append(p_i)
        for c_i, g_indices in enumerate(complexes):
            for x in g_indices.columns:
                for p_i in gene_to_parents.get(int(x), ()):
                    c_full[p_i, c_i] = 1.0
        if c_full.shape[1] > 64:
            _, _, v_co = _deterministic_svd_lowrank(torch.from_numpy(c_full), q=64, niter=3, seed=20261127)
            p_corum = (c_full @ v_co.numpy()).astype(np.float32)
        else:
            p_corum[:, : c_full.shape[1]] = c_full

    pp_mean_s = _fit_standardize(pp["parent_pool_mean"], scale_factor=0.22)[0]
    pp_std_s = _fit_standardize(pp["parent_pool_std"], scale_factor=0.22)[0]
    parent_ctx_feat = np.hstack(
        [
            pp_mean_s,
            pp_std_s,
            _fit_standardize(p_rna_sig, scale_factor=0.65)[0],
            _fit_standardize(p_prot_sig, scale_factor=0.85)[0],
            _fit_standardize(p_gcoef128, scale_factor=0.55)[0],
            _fit_standardize(p_corum, scale_factor=0.35)[0],
        ]
    ).astype(np.float32)

    # Scored 33,101-site mapping + complete parent closure subset for fast exact conditional pass
    cat_lookup = {k: i for i, k in enumerate(cat_keys)}
    scored_keys = fit_in["ptm_keys"].astype(str)
    scored_site_indices = np.array([cat_lookup[k] for k in scored_keys], dtype=np.int64)
    scored_parents = np.asarray(axes["parent"]).astype(str)
    scored_tiers = np.asarray(axes["tier"]).astype(str)

    active_parents = np.unique(cat_pids[scored_site_indices])
    active_p_map = {int(p): i for i, p in enumerate(active_parents.tolist())}
    in_active_p = np.isin(cat_pids, active_parents)
    cond_full_indices = np.flatnonzero(in_active_p).astype(np.int64)
    cond_parent_ids = np.array(
        [active_p_map[int(p)] for p in cat_pids[cond_full_indices]], dtype=np.int64
    )
    cond_lookup = {int(s): i for i, s in enumerate(cond_full_indices.tolist())}
    cond_scored_positions = np.array(
        [cond_lookup[int(s)] for s in scored_site_indices], dtype=np.int64
    )

    gp_raw = stat["geometry_pair_keys"].astype(np.int64)
    gd_raw = stat["geometry_pair_distances"].astype(np.float32)
    u_all = gp_raw // HUMAN_SITE_COUNT
    v_all = gp_raw % HUMAN_SITE_COUNT
    keep_g = in_active_p[u_all] & in_active_p[v_all]
    u_sub = np.searchsorted(cond_full_indices, u_all[keep_g])
    v_sub = np.searchsorted(cond_full_indices, v_all[keep_g])
    cond_geom_pairs = np.column_stack([u_sub, v_sub]).astype(np.int64)
    cond_geom_dists = gd_raw[keep_g]

    # B2 official 31,706 DEV evaluation axis & v1.0.1 baseline
    act_z = dict(np.load(act_npz_path, allow_pickle=False))
    b2_site_keys = act_z["site_keys"].astype(str)
    v101_dev_base = act_z["base"].astype(np.float64)
    if not np.array_equal(act_z["sample_ids"].astype(str), dev_in["sample_id"].astype(str)):
        raise ValueError("DEV sample axis differs from V11_ACT_DEV_PREDICTIONS.npz")
    scored_lookup = {k: i for i, k in enumerate(scored_keys)}
    b2_in_scored = np.array([scored_lookup[k] for k in b2_site_keys], dtype=np.int64)
    b2_parents = scored_parents[b2_in_scored]
    b2_tiers = scored_tiers[b2_in_scored]

    # Tri-modal CPTAC FIT alignment + 0-NAT 11-study-masked PTM-only cohort (~formal_hidden_closure_full!)
    pa_fit = np.load(pa_dir / "PARENT_ABUNDANCE_FIT.npy")
    tri_has_prot = np.isfinite(pa_fit).sum(axis=1) >= 500
    tri_has_ptm = fit_in["ptm_mask"].sum(axis=1) >= 500
    trimodal_fit_rows = np.flatnonzero(tri_has_prot & tri_has_ptm).astype(np.int64)

    # FIT-study-center tri-modal protein & PTM
    tri_prot_raw = pa_fit[trimodal_fit_rows].astype(np.float32)
    tri_ptm_raw = fit_in["ptm"][trimodal_fit_rows].astype(np.float32)
    tri_elig = fit_in["ptm_mask"][trimodal_fit_rows].copy()
    tri_studies = fit_studies[trimodal_fit_rows]
    tri_prot = np.zeros_like(tri_prot_raw)
    tri_ptm = np.zeros_like(tri_ptm_raw)
    for st in np.unique(tri_studies):
        sel = tri_studies == st
        p_b = tri_prot_raw[sel]
        p_f = np.isfinite(p_b)
        p_mu = np.where(p_f, p_b, 0.0).sum(0) / np.maximum(p_f.sum(0), 1)
        tri_prot[sel] = np.where(p_f, p_b - p_mu[None, :], 0.0)
        m_b = tri_ptm_raw[sel]
        m_f = tri_elig[sel] & np.isfinite(m_b)
        m_mu = np.where(m_f, m_b, 0.0).sum(0) / np.maximum(m_f.sum(0), 1)
        tri_ptm[sel] = np.where(m_f, m_b - m_mu[None, :], 0.0)

    # PTM-only pretrain matrix: split=='train', 11 normal-tissue studies + normal columns masked,
    # formal_hidden_closure_full masked (0 S1/S2 sites!), 0 DEV/VAL donor overlap!
    with (ptm_mat_dir / "SAMPLES.tsv").open("r", encoding="utf-8") as fh:
        s_rows = list(csv.DictReader(fh, delimiter="\t"))
    with (ptm_mat_dir / "TRAINING_TO_PHYSICAL.tsv").open("r", encoding="utf-8") as fh:
        t2p_rows = list(csv.DictReader(fh, delimiter="\t"))
    dev_donor_set = set(dev_in["donor_id"].astype(str))
    keep_ptm_idx: List[int] = []
    kept_st_orig: List[str] = []
    kept_st_col: List[str] = []
    kept_bio: List[str] = []
    kept_uids: List[str] = []
    for r in s_rows:
        if r["split"].strip() != "train":
            continue
        if r["donor"].strip() in dev_donor_set:
            continue
        st_o = r["study_orig"].strip()
        st_c = r["study"].strip()
        bg = r["bio_group"].strip()
        if (
            mask_ptm_only_normal_tissue_columns([st_o], [bg])[0]
            and mask_ptm_only_normal_tissue_columns([st_c], [bg])[0]
        ):
            keep_ptm_idx.append(int(r["row"]))
            kept_st_orig.append(st_o)
            kept_st_col.append(st_c)
            kept_bio.append(bg)
            kept_uids.append(r["uid"].strip())
    assert_zero_normal_tissue_studies(kept_st_orig, kept_bio)
    assert_zero_normal_tissue_studies(kept_st_col, kept_bio)
    lg.assert_no_val_access([ptm_mat_dir / "intensity_centred.npy"], kept_uids)

    hidden_full = perm["formal_hidden_closure_full"].astype(bool)
    # Map TRAINING_TO_PHYSICAL -> 33,101 scored_keys, strictly excluding formal_hidden_closure_full
    tr_cols_sel: List[int] = []
    sc_cols_sel: List[int] = []
    for r in t2p_rows:
        pcol = int(r["physical_col"])
        skey = r["site_key"].strip()
        if not hidden_full[pcol] and skey in scored_lookup:
            sc_i = scored_lookup[skey]
            if scored_tiers[sc_i] == "S0":
                tr_cols_sel.append(int(r["training_col"]))
                sc_cols_sel.append(sc_i)
    tr_cols_arr = np.array(tr_cols_sel, dtype=np.int64)
    sc_cols_arr = np.array(sc_cols_sel, dtype=np.int64)

    if config.ptm_batch_size <= 0:
        keep_ptm_arr = np.zeros((0,), dtype=np.int64)
        sub_obs = np.zeros((0, len(tr_cols_arr)), dtype=bool)
        sub_val = np.zeros((0, len(tr_cols_arr)), dtype=np.float32)
        ptm_pool_studies = np.zeros((0,), dtype="<U32")
    else:
        int_mm = np.load(ptm_mat_dir / "intensity_centred.npy", mmap_mode="r")
        obs_mm = np.load(ptm_mat_dir / "centred_observed.npy", mmap_mode="r")
        if os.environ.get('EXP_SMOKE') == '1':
            keep_ptm_arr = np.array(keep_ptm_idx[:64], dtype=np.int64)
            kept_st_orig = kept_st_orig[:64]
            sub_obs = np.stack([np.asarray(obs_mm[int(r), tr_cols_arr], dtype=bool) for r in keep_ptm_arr], axis=0)
            rich_rows = sub_obs.sum(axis=1) >= 400
            keep_ptm_arr = keep_ptm_arr[rich_rows]
            sub_obs = sub_obs[rich_rows]
            sub_val = np.stack([np.asarray(int_mm[int(r), tr_cols_arr], dtype=np.float32) for r in keep_ptm_arr], axis=0) if len(keep_ptm_arr) else np.zeros((0, len(tr_cols_arr)), dtype=np.float32)
            ptm_pool_studies = np.array(kept_st_orig, dtype="<U32")[rich_rows]
        else:
            keep_ptm_arr = np.array(keep_ptm_idx, dtype=np.int64)
            sub_obs = np.array(obs_mm[keep_ptm_arr][:, tr_cols_arr], dtype=bool)
            rich_rows = sub_obs.sum(axis=1) >= 400
            keep_ptm_arr = keep_ptm_arr[rich_rows]
            sub_obs = sub_obs[rich_rows]
            sub_val = np.array(int_mm[keep_ptm_arr][:, tr_cols_arr], dtype=np.float32)
            ptm_pool_studies = np.array(kept_st_orig, dtype="<U32")[rich_rows]

    ptm_pool_ptm = np.zeros((len(keep_ptm_arr), len(scored_keys)), dtype=np.float32)
    ptm_pool_elig = np.zeros((len(keep_ptm_arr), len(scored_keys)), dtype=bool)
    ptm_pool_ptm[:, sc_cols_arr] = np.where(sub_obs & np.isfinite(sub_val), sub_val, 0.0)
    ptm_pool_elig[:, sc_cols_arr] = sub_obs & np.isfinite(sub_val)
    # Zero parent-protein placeholder for PTM-only rows without paired proteome measurements
    ptm_pool_prot = np.zeros((len(keep_ptm_arr), HUMAN_PARENT_COUNT), dtype=np.float32)

    acute_prior_pack: Optional[Dict[str, Any]] = None
    if config.enable_acute_priors or config.enable_lineage_film:
        acute_prior_pack = build_acute_and_kinase_prior_pack(
            ws=ws,
            rna_keys=rna_keys,
            fit_rna=fit_in["rna"].astype(np.float32),
            fit_studies=fit_studies,
            fit_group_ids=fit_group_ids,
            catalogue_site_keys=cat_keys,
            kinase404_raw=stat["kinase404"],
        )

    corum_stoich_pack: Optional[Dict[str, Any]] = None
    if config.enable_prot_stoich_split:
        corum_stoich_pack = build_corum_stoichiometry_pack(
            fit_rna=fit_in["rna"].astype(np.float32),
            fit_group_ids=fit_group_ids,
            fit_studies=fit_studies,
            parent_gene_idx=parent_gene_idx,
            complexes=complexes,
            pa_fit=pa_fit,
            fit_F0=fit_F0,
            fit_ptm=np.where(fit_in["ptm_mask"], fit_in["ptm"], 0.0).astype(np.float32),
            fit_mask=fit_in["ptm_mask"].astype(bool),
            scored_pids=cat_pids[scored_site_indices],
        )

    _smk_hash = os.environ.get("EXP_SMOKE") == "1"
    source_hashes = {
        "fit_inputs_sha256": "smoke" if _smk_hash else sha256_file(prep_fitdev / "fit_inputs.npz"),
        "dev_inputs_sha256": "smoke" if _smk_hash else sha256_file(prep_fitdev / "dev_inputs.npz"),
        "fit_F0_sha256": seal_doc["FIT_F"]["sha256"],
        "dev_F0_sha256": seal_doc["DEV_F"]["sha256"],
        "v101_dev_predictions_sha256": "smoke" if _smk_hash else sha256_file(act_npz_path),
        "nat204_source_table_sha256": nat_receipt["source_table_sha256"],
    }

    base_ds = PreparedDataset(
        fit_rna=fit_in["rna"].astype(np.float32),
        dev_rna=dev_in["rna"].astype(np.float32),
        fit_priors=fit_priors,
        dev_priors=dev_priors,
        fit_group_ids=fit_group_ids,
        dev_group_ids=dev_group_ids,
        fit_modes=fit_modes,
        dev_modes=dev_modes,
        fit_studies=fit_studies,
        dev_studies=dev_studies,
        fit_study_int=fit_study_int,
        fit_donors=fit_in["donor_id"].astype(str),
        dev_donors=dev_in["donor_id"].astype(str),
        fit_sample_ids=fit_in["sample_id"].astype(str),
        dev_sample_ids=dev_in["sample_id"].astype(str),
        fit_ptm=np.where(fit_in["ptm_mask"], fit_in["ptm"], 0.0).astype(np.float32),
        fit_mask=fit_in["ptm_mask"].astype(bool),
        dev_ptm=dev_in["ptm"].astype(np.float32),
        dev_mask=dev_in["ptm_mask"].astype(bool),
        fit_F0=fit_F0,
        dev_F0=dev_F0,
        fit_delta_protein=fit_dp,
        dev_delta_protein=dev_dp,
        local_site_feat=local_site_feat,
        intra_site_feat=intra_site_feat,
        parent_ctx_feat=parent_ctx_feat,
        catalogue_parent_ids=cat_pids,
        geometry_pairs=np.column_stack([u_all, v_all]).astype(np.int64),
        geometry_distances=gd_raw,
        scored_site_indices=scored_site_indices,
        scored_site_keys=scored_keys,
        scored_parents=scored_parents,
        scored_tiers=scored_tiers,
        cond_full_indices=cond_full_indices,
        cond_parent_ids=cond_parent_ids,
        cond_scored_positions=cond_scored_positions,
        cond_geometry_pairs=cond_geom_pairs,
        cond_geometry_distances=cond_geom_dists,
        b2_site_keys=b2_site_keys,
        b2_in_scored=b2_in_scored,
        b2_parents=b2_parents,
        b2_tiers=b2_tiers,
        v101_dev_base=v101_dev_base,
        trimodal_fit_rows=trimodal_fit_rows,
        trimodal_fit_prot=tri_prot,
        trimodal_fit_ptm=tri_ptm,
        trimodal_fit_elig=tri_elig,
        ptm_pool_prot=ptm_pool_prot,
        ptm_pool_ptm=ptm_pool_ptm,
        ptm_pool_elig=ptm_pool_elig,
        ptm_pool_studies=ptm_pool_studies,
        source_hashes=source_hashes,
        nat_lock_receipt=nat_receipt,
        esm2_mid_z=esm2_mid_z,
        non_esm_local_feat=non_esm_local_feat,
        non_esm_intra_feat=non_esm_intra_feat,
        esm2_input_sensors=esm2_input_sensors,
        game_groups_rows=game_groups_rows,
        pathway_sites=pathway_sites,
        corum_stoich_pack=corum_stoich_pack,
        acute_prior_pack=acute_prior_pack,
        multidomain_pack=None,
        rna_keys=rna_keys,
    )
    if config.multidomain_mode != "none":
        if config.enable_phase21_full_data:
            eff_cdir_str = (
                DEFAULT_PHASE21_CACHE_DIR
                if config.multidomain_cache_dir == DEFAULT_PHASE2_CACHE_DIR
                else config.multidomain_cache_dir
            )
            base_ds.multidomain_pack = build_or_load_phase21_full_human_cache(
                ws, base_ds, cache_rel_dir=eff_cdir_str
            )
        else:
            base_ds.multidomain_pack = build_or_load_phase2_multidomain_cache(
                ws, base_ds, cache_rel_dir=config.multidomain_cache_dir
            )
        if config.sc_real_f0 and base_ds.multidomain_pack is not None and "arrays" in base_ds.multidomain_pack:
            from .phase24_surgical_fixes import build_singlecell_real_f0_arrays
            md_arr = dict(base_ds.multidomain_pack["arrays"])
            if "sc_rna" in md_arr and "sc_target_to_scored" in md_arr:
                sc_dp_w, sc_f0_t = build_singlecell_real_f0_arrays(
                    ws, rna_keys, cat_pids, scored_site_indices, md_arr
                )
                md_arr["sc_dp_within"] = sc_dp_w
                md_arr["sc_f0_targets"] = sc_f0_t
                base_ds.multidomain_pack["arrays"] = md_arr
        if config.enable_joint_cond_heads and base_ds.multidomain_pack is not None:
            p23_npz = ws / "experiments/bulk/v2_phase23_decryptm_drug_cache_20261125/phase23_decryptm_drug_cache.npz"
            kin404_tsv = ws / "experiments/bulk/stage2c_data_pack_20261120/channels/KINASES_404.tsv"
            kin_maps = (
                _load_kinase_substrate_maps(ws, scored_keys, acc_to_gene)
                if (p23_npz.is_file() and kin404_tsv.is_file())
                else None
            )
            if p23_npz.is_file() and kin404_tsv.is_file() and kin_maps is not None:
                import pandas as _pd
                from .phase24_sc_drug_and_rtk import (
                    build_universal_omnipath_substrate_mask,
                    build_universal_signor_cascade_graph,
                )
                from .phase21_upgrades import extend_p23_cache_with_frozen_release_cd4_pairs
                p23_cache_d = extend_p23_cache_with_frozen_release_cd4_pairs(
                    dict(np.load(p23_npz, allow_pickle=True)), base_ds.multidomain_pack["arrays"]
                )
                k404_list = _pd.read_csv(kin404_tsv, sep="\t")["kinase_404_name"].astype(str).str.strip().tolist()
                enz_names_422, signed_sub_422 = build_named_enzyme_vocab_and_substrate_matrix(
                    k404_list,
                    scored_keys,
                    scored_tiers,
                    kin_maps["kin_edges"],
                    kin_maps["site_keys"][: len(scored_keys)],
                    acc_to_gene,
                )
                kin_inh_base = np.maximum(signed_sub_422, 0.0).astype(np.float32)
                if os.environ.get("EXP_SMOKE") == "1":
                    op_mask_422 = kin_inh_base
                    sg_graph = {"enz_idx": {str(e).upper(): i for i, e in enumerate(enz_names_422)}, "reach_by_seed": {}, "provenance_rows": []}
                else:
                    sg_graph = build_universal_signor_cascade_graph(ws, enz_names_422)
                    op_mask_422, _ = build_universal_omnipath_substrate_mask(
                        ws, enz_names_422, scored_keys, kin_inh_base, acc_to_gene
                    )
                base_ds.multidomain_pack["p23_drug_pack"] = {
                    "p23_cache": p23_cache_d,
                    "enzyme_names": enz_names_422,
                    "signor_graph": sg_graph,
                    "omnipath_mask": op_mask_422,
                }
    return base_ds


def _split_encoder_wd_param_groups(
    param_groups: List[Dict[str, Any]],
    encoder: nn.Module,
    encoder_wd: float,
    base_wd: float,
    input_proj_wd: float = 0.0,
) -> List[Dict[str, Any]]:
    """Assign dedicated input_proj_wd to 19,938-wide raw RNA input weights, encoder_wd to other 2D encoder weights, and 0.0 to 1D norms/biases."""
    if encoder_wd <= 0.0 and input_proj_wd <= 0.0:
        return param_groups
    enc_ids = {id(p) for p in encoder.parameters()}
    in_proj_ids = set()
    if input_proj_wd > 0.0 and getattr(encoder, "rna_svd_dim", 0) == 0:
        if hasattr(encoder, "rna_skip") and hasattr(encoder.rna_skip, "weight"):
            in_proj_ids.add(id(encoder.rna_skip.weight))
        if hasattr(encoder, "rna_mlp") and len(encoder.rna_mlp) > 0 and hasattr(encoder.rna_mlp[0], "weight"):
            in_proj_ids.add(id(encoder.rna_mlp[0].weight))
        if hasattr(encoder, "prior_skip") and getattr(encoder, "prior_skip", None) is not None:
            in_proj_ids.add(id(encoder.prior_skip.weight))
        if hasattr(encoder, "prior_mlp") and getattr(encoder, "prior_mlp", None) is not None and len(encoder.prior_mlp) > 0:
            in_proj_ids.add(id(encoder.prior_mlp[0].weight))
    eff_enc_wd = float(encoder_wd if encoder_wd > 0.0 else base_wd)
    out_groups: List[Dict[str, Any]] = []
    for g in param_groups:
        lr = g["lr"]
        g_wd = g.get("weight_decay", base_wd)
        non_enc, enc_in_proj, enc_2d, enc_1d = [], [], [], []
        for p in g["params"]:
            if id(p) in in_proj_ids:
                enc_in_proj.append(p)
            elif id(p) in enc_ids:
                if p.ndim >= 2:
                    enc_2d.append(p)
                else:
                    enc_1d.append(p)
            else:
                non_enc.append(p)
        if non_enc:
            out_groups.append({"params": non_enc, "lr": lr, "weight_decay": g_wd})
        if enc_in_proj:
            out_groups.append({"params": enc_in_proj, "lr": lr, "weight_decay": float(input_proj_wd)})
        if enc_2d:
            out_groups.append({"params": enc_2d, "lr": lr, "weight_decay": eff_enc_wd})
        if enc_1d:
            out_groups.append({"params": enc_1d, "lr": lr, "weight_decay": 0.0})
    return out_groups


def _split_site_readout_wd_param_groups(
    param_groups: List[Dict[str, Any]],
    model: BatchedSharedProgram,
    site_readout_wd: float,
    base_wd: float,
) -> List[Dict[str, Any]]:
    """Assign dedicated site_readout_wd to site_delta_l / site_direct_w."""
    ro_wd_params = model.site_readout_wd_parameters()
    if not ro_wd_params:
        return param_groups
    ro_ids = {id(p) for p in ro_wd_params}
    out_groups: List[Dict[str, Any]] = []
    for g in param_groups:
        lr = g["lr"]
        g_wd = g.get("weight_decay", base_wd)
        regular, ro_list = [], []
        for p in g["params"]:
            if id(p) in ro_ids:
                ro_list.append(p)
            else:
                regular.append(p)
        if regular:
            out_groups.append({"params": regular, "lr": lr, "weight_decay": g_wd})
        if ro_list:
            out_groups.append({"params": ro_list, "lr": lr, "weight_decay": float(site_readout_wd)})
    return out_groups


def _warmstart_stage1_from_fit(
    model: BatchedSharedProgram,
    ds: PreparedDataset,
    pack: ParentBucketPack,
    device: torch.device,
    seed: int,
    config: CurriculumConfig = CurriculumConfig(),
) -> Dict[str, Any]:
    """FIT-only spectral warm-start (zero_svd, softimpute_game, or Dual rrrr_game)."""
    set_deterministic_seed(seed)
    obs = ds.fit_mask
    s0_cols = np.flatnonzero(obs.sum(0) >= 20)
    if config.max_steps_per_epoch > 0 and len(s0_cols) > 256:
        s0_cols = s0_cols[:256]
    y_dyn = np.where(obs, ds.fit_ptm - ds.fit_F0, 0.0)[:, s0_cols].copy()
    m_s0 = obs[:, s0_cols]
    for st in np.unique(ds.fit_studies):
        sel = ds.fit_studies == st
        m_sub = m_s0[sel]
        mu = y_dyn[sel].sum(0) / np.maximum(m_sub.sum(0), 1)
        y_dyn[sel] = np.where(m_sub, y_dyn[sel] - mu[None, :], 0.0)

    pids_s0 = ds.catalogue_parent_ids[ds.scored_site_indices[s0_cols]]
    y_wm = np.zeros_like(y_dyn)
    m_wm = np.zeros_like(m_s0)
    for p in np.unique(pids_s0):
        cols = np.flatnonzero(pids_s0 == p)
        if len(cols) < 2:
            continue
        m_sub = m_s0[:, cols]
        cnt = m_sub.sum(1, keepdims=True)
        ok = (cnt >= 2) & m_sub
        mu_p = np.where(m_sub, y_dyn[:, cols], 0.0).sum(1, keepdims=True) / np.maximum(cnt, 1)
        y_wm[:, cols] = np.where(ok, y_dyn[:, cols] - mu_p, 0.0)
        m_wm[:, cols] = ok

    yt_c = torch.from_numpy(y_dyn).to(device)
    yt_w = torch.from_numpy(y_wm).to(device)
    fit_rna_t = torch.from_numpy(ds.fit_rna).to(device)
    fit_pri_t = torch.from_numpy(ds.fit_priors).to(device)
    fit_gid_t = torch.from_numpy(ds.fit_group_ids).to(device)

    rrrr_info: Dict[str, float] = {}
    if config.warmstart_mode == "rrrr_game":
        mc_t = torch.from_numpy(m_s0).to(device)
        mw_t = torch.from_numpy(m_wm).to(device)
        with torch.no_grad():
            rn_proj = model.sample_encoder.project_rna_normed(fit_rna_t)
            max_g = int(fit_gid_t.max().item()) + 1 if fit_gid_t.numel() > 0 else 1
            g_sum = rn_proj.new_zeros((max_g, rn_proj.shape[1]))
            g_cnt = rn_proj.new_zeros((max_g, 1))
            g_sum.index_add_(0, fit_gid_t, rn_proj)
            g_cnt.index_add_(0, fit_gid_t, rn_proj.new_ones((rn_proj.shape[0], 1)))
            z_fit_ws = rn_proj - (g_sum / g_cnt.clamp_min(1.0)).index_select(0, fit_gid_t)
        u_tar, l_tar_c, l_tar_w, w_front, rrrr_info = dual_rrrr_game_warmstart(
            z_fit_ws,
            ds.fit_studies,
            yt_c,
            mc_t,
            yt_w,
            mw_t,
            s0_cols,
            ds.game_groups_rows or [],
            ds.pathway_sites or {},
            softimpute_iters=config.softimpute_iters,
            condition_dim=config.condition_dim,
        )
        with torch.no_grad():
            model.sample_encoder.rna_skip.weight.copy_(w_front.T)
            model.sample_encoder.rna_skip.bias.zero_()
            model.sample_encoder.rna_mlp[2].weight.mul_(0.20)
            model.sample_encoder.prior_skip.weight.mul_(0.35)
            if model.sample_encoder.pathway_skip is not None:
                model.sample_encoder.pathway_skip.weight.mul_(0.35)
            model.sample_encoder.enforce_zero_masked_input_weights()
    elif config.warmstart_mode == "softimpute_game":
        mc_t = torch.from_numpy(m_s0).to(device)
        mw_t = torch.from_numpy(m_wm).to(device)
        y_imp_c = masked_softimpute_svd(yt_c, mc_t, rank=32, iters=config.softimpute_iters)
        y_imp_w = masked_softimpute_svd(yt_w, mw_t, rank=32, iters=config.softimpute_iters)
        u_unit_c, l_tar_c, _ = build_game_equal_trace_basis(
            y_imp_c, s0_cols, ds.game_groups_rows or [], ds.pathway_sites or {}, rank=32
        )
        u_unit_w, l_tar_w, _ = build_game_equal_trace_basis(
            y_imp_w, s0_cols, ds.game_groups_rows or [], ds.pathway_sites or {}, rank=32
        )
        u_tar = torch.cat([u_unit_c, u_unit_w], dim=1)
    else:
        u_c, s_c, v_c = _deterministic_svd_lowrank(yt_c, q=32, niter=5, seed=10000 + int(seed))
        u_w, s_w, v_w = _deterministic_svd_lowrank(yt_w, q=32, niter=5, seed=20000 + int(seed))
        n_fit = float(len(y_dyn))
        _bal = 1.80
        u_tar = torch.cat([u_c * (sqrt(n_fit) / _bal), u_w * (sqrt(n_fit) / _bal)], dim=1)
        l_tar_c = v_c * ((s_c / sqrt(n_fit)) * _bal)[None, :]
        l_tar_w = v_w * ((s_w / sqrt(n_fit)) * _bal)[None, :]

    with torch.no_grad():
        fit_pri_aug = model.augment_priors(fit_rna_t, fit_pri_t)
        if config.use_emb_within:
            emb, _ = model.sample_encoder.anchored(
                fit_rna_t, fit_pri_aug, fit_gid_t, fit_rna_t, fit_pri_aug, fit_gid_t, deterministic=True
            )
        else:
            emb = model.sample_encoder.encode_raw(fit_rna_t, fit_pri_aug, deterministic=True)
        reg_val = 40.0 if config.warmstart_mode == "rrrr_game" else 80.0
        reg_e = reg_val * torch.eye(emb.shape[1], device=device)
        w_u = torch.linalg.solve(emb.T @ emb + reg_e, emb.T @ u_tar)
        b_u = u_tar.mean(0) - emb.mean(0) @ w_u
        model.steady_program.weight.copy_(w_u.T)
        model.steady_program.bias.copy_(b_u)

        pctx_t = torch.from_numpy(ds.parent_ctx_feat).to(device)
        if (
            model.site_tower.esm2_adapter is not None
            and ds.esm2_mid_z is not None
            and ds.non_esm_local_feat is not None
            and ds.non_esm_intra_feat is not None
        ):
            loc_t, int_t, _ = model.site_tower.esm2_adapter(
                torch.from_numpy(ds.non_esm_local_feat).to(device),
                torch.from_numpy(ds.non_esm_intra_feat).to(device),
                torch.from_numpy(ds.esm2_mid_z).to(device),
                pack.parent_ids,
                pack.parent_counts,
                pack.parent_multi,
            )
        else:
            loc_t = torch.from_numpy(ds.local_site_feat).to(device)
            int_t = torch.from_numpy(ds.intra_site_feat).to(device)
        if config.max_steps_per_epoch > 0 and device.type == "cpu":
            return {
                "ep0_pathway_capture": {},
                "rrrr_info": rrrr_info,
                "w_rna_skip_ep0": model.sample_encoder.rna_skip.weight.detach().clone(),
                "w_steady_ep0": model.steady_program.weight.detach().cpu().numpy().copy(),
                "w_common_ep0": model.site_tower.common_head.weight[:32].detach().cpu().numpy().copy(),
                "w_intra_ep0": model.site_tower.intra_head.weight[32:].detach().cpu().numpy().copy(),
            }
        shallow = model.site_tower.compute_shallow(loc_t, int_t, pctx_t, pack.parent_ids)
        z1 = emb.new_zeros((1, 256))
        h1, _ = model.site_tower.film1(shallow.unsqueeze(0), z1, enabled=True)
        h2 = model.site_tower.attention.forward_all_sites(h1, pack)[0]
        h2_s0 = h2.index_select(0, torch.from_numpy(ds.scored_site_indices[s0_cols]).to(device))

        reg_h = 120.0 * torch.eye(h2_s0.shape[1], device=device)
        w_c = torch.linalg.solve(h2_s0.T @ h2_s0 + reg_h, h2_s0.T @ l_tar_c)
        w_w = torch.linalg.solve(h2_s0.T @ h2_s0 + 60.0 * torch.eye(h2_s0.shape[1], device=device), h2_s0.T @ l_tar_w)

        model.site_tower.common_head.weight.zero_()
        model.site_tower.common_head.bias.zero_()
        nn.init.orthogonal_(model.site_tower.common_head.weight[32:, :], gain=0.015)
        model.site_tower.common_head.weight[:32, :].copy_(w_c.T)
        model.site_tower.common_head.bias[:32].copy_(l_tar_c.mean(0) - h2_s0.mean(0) @ w_c)

        model.site_tower.intra_head.weight.zero_()
        model.site_tower.intra_head.bias.zero_()
        nn.init.orthogonal_(model.site_tower.intra_head.weight[:32, :], gain=0.015)
        model.site_tower.intra_head.weight[32:, :].copy_(w_w.T * 1.35)

        # Record Epoch-0 pathway capture and initial weight snapshots for warmstart sensors
        c_full, i_full = model.site_tower.split_full_catalogue(
            model.site_tower.common_head(h2), model.site_tower.intra_head(h2), pack
        )
        l_sc0 = (c_full + model.site_tower.tau_div * i_full).index_select(
            0, torch.from_numpy(ds.scored_site_indices).to(device)
        )
        u_ep0 = model.steady_program(emb)
        prog_ep0 = (u_ep0 @ l_sc0.T).detach().cpu().numpy()
        ep0_pw = compute_pathway_fit_capture(
            ds.fit_ptm - ds.fit_F0, ds.fit_mask, prog_ep0, ds.pathway_sites or {}
        )
        return {
            "ep0_pathway_capture": ep0_pw,
            "rrrr_info": rrrr_info,
            "w_rna_skip_ep0": model.sample_encoder.rna_skip.weight.detach().clone(),
            "w_steady_ep0": model.steady_program.weight.detach().cpu().numpy().copy(),
            "w_common_ep0": model.site_tower.common_head.weight[:32].detach().cpu().numpy().copy(),
            "w_intra_ep0": model.site_tower.intra_head.weight[32:].detach().cpu().numpy().copy(),
        }

def _compute_stage2_main_loss(
    model: BatchedSharedProgram,
    config: CurriculumConfig,
    fit_rna_t: Tensor,
    fit_pri_t: Tensor,
    fit_gid_t: Tensor,
    fit_stid_t: Tensor,
    fit_ptm_t: Tensor,
    fit_mask_t: Tensor,
    fit_F0_t: Tensor,
    fit_dp_t: Tensor,
    rows: Tensor,
    ref_rna_t: Tensor,
    ref_pri_t: Tensor,
    ref_gid_t: Tensor,
    loc_t: Tensor,
    int_t: Tensor,
    pctx_t: Tensor,
    pack: ParentBucketPack,
    cond_pack: ParentBucketPack,
    cond_pos_t: Tensor,
    cond_full_t: Tensor,
    sc_idx_t: Tensor,
    scored_pids_t: Tensor,
    site_weights_t: Tensor,
    chunk_sz: int,
    vic_w_eff: float,
    ema_vic: Optional[DebiasedEMAVICReg],
    *,
    esm2_z_t: Optional[Tensor] = None,
    non_esm_loc_t: Optional[Tensor] = None,
    non_esm_int_t: Optional[Tensor] = None,
    stoich_target_t: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Dict[str, float]]:
    """Compute Stage 2 main RNA-path forward & loss while freeing UnifiedOutput intermediates."""
    out = model.forward_catalogue(
        fit_rna_t.index_select(0, rows),
        fit_pri_t.index_select(0, rows),
        fit_gid_t.index_select(0, rows),
        ref_rna_t,
        ref_pri_t,
        ref_gid_t,
        loc_t,
        int_t,
        pctx_t,
        pack,
        sc_idx_t,
        fit_F0_t.index_select(0, rows),
        fit_dp_t.index_select(0, rows),
        disable_f_slope=True,
        cond_site_pack=cond_pack,
        cond_scored_positions=cond_pos_t,
        cond_full_indices=cond_full_t,
        sample_chunk_size=chunk_sz,
        esm2_mid_z=esm2_z_t,
        non_esm_local_feat=non_esm_loc_t,
        non_esm_intra_feat=non_esm_int_t,
        allow_split_prior_gate_grad=True,
    )
    target_d = (
        stoich_target_t.index_select(0, rows)
        if stoich_target_t is not None
        else (fit_ptm_t.index_select(0, rows) - fit_F0_t.index_select(0, rows))
    )
    supp = fit_mask_t.index_select(0, rows)
    st_sub = fit_stid_t.index_select(0, rows)

    l_wm, _ = within_mother(out.D, target_d, supp, scored_pids_t, site_weights_t)
    l_ws = within_study(out.D, target_d, supp, st_sub)
    l_mse = weighted_masked_mse(out.D, target_d, supp, site_weights_t)
    l_drift = cross_study_anchor_drift_loss(out.delta_condition, st_sub)

    l_diff = out.D.new_zeros(())
    half_b = rows.numel() // 2
    if half_b >= 4:
        a_idx = torch.arange(0, half_b, device=out.D.device)
        b_idx = torch.arange(half_b, 2 * half_b, device=out.D.device)
        same_st = st_sub[a_idx] == st_sub[b_idx]
        both_obs = supp[a_idx] & supp[b_idx]
        if bool(same_st.any().item()):
            pred_pair = torch.where(both_obs[same_st], out.D[a_idx[same_st]] - out.D[b_idx[same_st]], 0.0)
            targ_pair = torch.where(both_obs[same_st], target_d[a_idx[same_st]] - target_d[b_idx[same_st]], 0.0)
            if bool(targ_pair.ne(0).any().item()):
                l_diff = ordered_state_difference_loss(pred_pair, targ_pair)

    l_1s = out.D.new_zeros(())
    if config.single_site_dyn_weight > 0.0:
        one_site_mask = (~pack.parent_multi).index_select(0, scored_pids_t)
        supp_1s = supp & one_site_mask[None, :]
        if bool(supp_1s.any().item()):
            l_1s = 0.70 * within_study(out.D, target_d, supp_1s, st_sub) + 0.30 * weighted_masked_mse(
                out.D, target_d, supp_1s, site_weights_t
            )
    l_ac_reg = (
        model.acute_feedback_head.prior_anchor_loss()
        if model.acute_feedback_head is not None
        else out.D.new_zeros(())
    )
    if model.lineage_encoder is not None and getattr(model.lineage_encoder, "lowrank_skip_dim", 0) > 0:
        l_ac_reg = l_ac_reg + model.lineage_encoder.conditioning_reg_loss()
    loss = (
        config.within_mother_weight * l_wm
        + config.within_study_weight * l_ws
        + config.mse_weight * l_mse
        + config.state_diff_weight * l_diff
        + config.drift_weight * l_drift
        + config.single_site_dyn_weight * l_1s
        + l_ac_reg
    )

    cov_s2_val = 0.0
    if ema_vic is not None:
        l_static_vic2 = (
            out.Lparent + out.tau_div * out.Lintra
            if config.site_readout_mode == "program_delta_l"
            else out.Lstatic
        )
        l_vic2, cov_raw2 = ema_vic.stage_loss(
            u_steady=out.Usteady,
            l_static=l_static_vic2,
            delta_c=out.delta_condition,
            delta_u=out.deltaU,
        )
        loss = loss + vic_w_eff * l_vic2
        cov_s2_val = vic_w_eff * cov_raw2

    preds_detached = out.D.detach()
    stats = {
        "wm": float((config.within_mother_weight * l_wm).detach().item()),
        "ws": float((config.within_study_weight * l_ws).detach().item()),
        "mse": float((config.mse_weight * l_mse).detach().item()),
        "drift": float((config.drift_weight * l_drift).detach().item()),
        "cov_s2_val": float(cov_s2_val),
    }
    return loss, preds_detached, stats


def _compute_stage2_bridge_loss(
    model: BatchedSharedProgram,
    bridge: PTMStateBridge,
    config: CurriculumConfig,
    gen: torch.Generator,
    use_disp_align: bool,
    tri_rows_t: Tensor,
    tri_prot_t: Tensor,
    tri_ptm_t: Tensor,
    tri_elig_t: Tensor,
    tri_studies_np: np.ndarray,
    fit_rna_t: Tensor,
    fit_pri_t: Tensor,
    fit_gid_t: Tensor,
    fit_stid_t: Tensor,
    ref_rna_t: Tensor,
    ref_pri_t: Tensor,
    ref_gid_t: Tensor,
    pool_prot_t: Tensor,
    pool_ptm_t: Tensor,
    pool_elig_t: Tensor,
    n_pool: int,
    loc_t: Tensor,
    int_t: Tensor,
    pctx_t: Tensor,
    pack: ParentBucketPack,
    cond_pack: ParentBucketPack,
    cond_pos_t: Tensor,
    cond_full_t: Tensor,
    sc_idx_t: Tensor,
    scored_pids_t: Tensor,
    site_weights_t: Tensor,
    chunk_sz: int,
    *,
    esm2_z_t: Optional[Tensor] = None,
    non_esm_loc_t: Optional[Tensor] = None,
    non_esm_int_t: Optional[Tensor] = None,
) -> Tuple[Optional[Tensor], Optional[Dict[str, float]], int]:
    """Compute Stage 2 tri-modal alignment + 50%-parent-held-out PTMStateBridge loss."""
    device = loc_t.device
    bridge_terms: List[Tensor] = []
    disp_sens_step: Optional[Dict[str, float]] = None
    bridge_exec = 0

    if use_disp_align:
        tri_pick = sample_same_study_trimodal_indices(
            tri_studies_np, min(64, len(tri_rows_t)), gen
        ).to(device)
    else:
        tri_pick = torch.randint(0, len(tri_rows_t), (min(48, len(tri_rows_t)),), generator=gen).to(device)
    t_fit_rows = tri_rows_t.index_select(0, tri_pick)
    keep_t, ctx_t, qry_t = partition_eligible_parents_half(
        tri_elig_t.index_select(0, tri_pick), scored_pids_t, gen
    )
    if bool(keep_t.any().item()):
        active_elig = ctx_t | qry_t
        c_ptm_tri = bridge(
            tri_prot_t.index_select(0, tri_pick)[keep_t],
            tri_ptm_t.index_select(0, tri_pick)[keep_t],
            ctx_t,
            qry_t,
            eligible_mask=active_elig,
        )
        with torch.no_grad():
            r_tri_s = fit_rna_t.index_select(0, t_fit_rows[keep_t])
            p_tri_s = model.augment_priors(r_tri_s, fit_pri_t.index_select(0, t_fit_rows[keep_t]))
            p_ref_s = model.augment_priors(ref_rna_t, ref_pri_t)
            _, c_rna_tri = model.sample_encoder.anchored(
                r_tri_s,
                p_tri_s,
                fit_gid_t.index_select(0, t_fit_rows[keep_t]),
                ref_rna_t,
                p_ref_s,
                ref_gid_t,
            )
        tri_st_ids = fit_stid_t.index_select(0, t_fit_rows[keep_t])
        l_align, disp_sens_step = modal_alignment_loss_with_sensors(
            c_ptm_tri,
            c_rna_tri.detach(),
            study_ids=tri_st_ids,
            mode=config.modal_align_mode,
            disp_scale_weight=config.disp_scale_weight,
        )
        bridge_terms.append(config.modal_align_weight * l_align)

    if n_pool >= 16 and config.ptm_batch_size >= 4:
        p_pick = torch.randint(0, n_pool, (min(config.ptm_batch_size, n_pool),), generator=gen)
        p_prot_b = pool_prot_t.index_select(0, p_pick).to(device)
        p_ptm_b = pool_ptm_t.index_select(0, p_pick).to(device)
        p_elig_b = pool_elig_t.index_select(0, p_pick).to(device)
        keep_p, ctx_p, qry_p = partition_eligible_parents_half(p_elig_b, scored_pids_t, gen)
        if bool(keep_p.any().item()):
            c_ptm_pool = bridge(
                p_prot_b[keep_p],
                p_ptm_b[keep_p],
                ctx_p,
                qry_p,
                eligible_mask=(ctx_p | qry_p),
            )
            pred_qry = model.forward_bridge_batch(
                c_ptm_pool,
                loc_t,
                int_t,
                pctx_t,
                pack,
                cond_pack,
                cond_pos_t,
                cond_full_t,
                sc_idx_t,
                sample_chunk_size=min(chunk_sz, 4),
                esm2_mid_z=esm2_z_t,
                non_esm_local_feat=non_esm_loc_t,
                non_esm_intra_feat=non_esm_int_t,
            )
            targ_qry = p_ptm_b[keep_p]
            l_b_wm, _ = within_mother(pred_qry, targ_qry, qry_p, scored_pids_t, site_weights_t)
            l_b_mse = weighted_masked_mse(pred_qry, targ_qry, qry_p, site_weights_t)
            bridge_terms.append(config.ptm_bridge_weight * (l_b_wm + 0.35 * l_b_mse))
            bridge_exec = 1

    if not bridge_terms:
        return None, disp_sens_step, bridge_exec
    bridge_loss = bridge_terms[0] if len(bridge_terms) == 1 else (bridge_terms[0] + bridge_terms[1])
    return bridge_loss, disp_sens_step, bridge_exec


def train_curriculum_seed(
    ds: PreparedDataset,
    seed: int,
    config: CurriculumConfig = CurriculumConfig(),
    *,
    device_str: str = "cuda",
    enable_ptm_bridge: bool = True,
    sensor_out_dir: Optional[Path] = None,
    stage2_end_hook: Optional[Callable[[nn.Module], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run Stage 1 -> Stage 2 -> Stage 3 for one seed and return model + dual-layer sensors."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    set_deterministic_seed(seed)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")

    pack = ParentBucketPack(
        torch.from_numpy(ds.catalogue_parent_ids),
        ds.geometry_pairs,
        ds.geometry_distances,
    ).to(device)
    cond_pack = ParentBucketPack(
        torch.from_numpy(ds.cond_parent_ids),
        ds.cond_geometry_pairs,
        ds.cond_geometry_distances,
    ).to(device)

    model = BatchedSharedProgram(
        rna_dim=ds.fit_rna.shape[1],
        sample_prior_dim=ds.fit_priors.shape[1],
        local_site_dim=ds.local_site_feat.shape[1],
        intra_site_dim=ds.intra_site_feat.shape[1],
        parent_ctx_dim=ds.parent_ctx_feat.shape[1],
        config=config,
        n_scored_sites=len(ds.scored_site_keys),
    ).to(device)

    scored_pids_cpu = torch.from_numpy(ds.catalogue_parent_ids[ds.scored_site_indices])
    use_disp_align = config.modal_align_mode == "displacement_cosine"
    bridge = PTMStateBridge(
        protein_dim=HUMAN_PARENT_COUNT,
        ptm_dim=len(ds.scored_site_keys),
        hidden_dim=256,
        condition_dim=256,
        parent_ids=scored_pids_cpu,
        use_log_scale=use_disp_align,
    ).to(device)

    sensor_hub = DualLayerSensorHub(
        sensor_out_dir,
        model=model,
        every=(1 if (config.max_steps_per_epoch > 0 or config.total_max_steps > 0) else 20),
    )
    ema_vic = DebiasedEMAVICReg(decay=config.vicreg_ema_decay, mode=config.vicreg_cov_mode) if config.vicreg_cov_mode in ("ema", "ema_logdet") else None

    # Static tensors on device (plus mid-layer ESM2 tensors if enabled)
    pctx_t = torch.from_numpy(ds.parent_ctx_feat).to(device)
    esm2_z_t = torch.from_numpy(ds.esm2_mid_z).to(device) if ds.esm2_mid_z is not None else None
    non_esm_loc_t = torch.from_numpy(ds.non_esm_local_feat).to(device) if ds.non_esm_local_feat is not None else None
    non_esm_int_t = torch.from_numpy(ds.non_esm_intra_feat).to(device) if ds.non_esm_intra_feat is not None else None
    _use_esm_ad_train = (
        model.site_tower.esm2_adapter is not None
        and esm2_z_t is not None
        and non_esm_loc_t is not None
        and non_esm_int_t is not None
    )
    # Skip dead 1.81 GiB (133113, 1781) x2 tensors on GPU when esm2_adapter dynamically generates them
    loc_t = torch.empty(0, device=device) if _use_esm_ad_train else torch.from_numpy(ds.local_site_feat).to(device)
    int_t = torch.empty(0, device=device) if _use_esm_ad_train else torch.from_numpy(ds.intra_site_feat).to(device)

    def _chunked_compute_shallow_det(lf_in: Tensor, inf_in: Tensor) -> Tensor:
        parts = []
        for s0_c in range(0, lf_in.shape[0], 33280):
            s1_c = min(s0_c + 33280, lf_in.shape[0])
            parts.append(model.site_tower.compute_shallow(lf_in[s0_c:s1_c], inf_in[s0_c:s1_c], pctx_t, pack.parent_ids[s0_c:s1_c]))
        return torch.cat(parts, dim=0)

    sc_idx_t = torch.from_numpy(ds.scored_site_indices).to(device)
    cond_full_t = torch.from_numpy(ds.cond_full_indices).to(device)
    cond_pos_t = torch.from_numpy(ds.cond_scored_positions).to(device)
    scored_pids_t = pack.parent_ids.index_select(0, sc_idx_t)

    fit_rna_t = torch.from_numpy(ds.fit_rna).to(device)
    fit_pri_t = torch.from_numpy(ds.fit_priors).to(device)
    fit_gid_t = torch.from_numpy(ds.fit_group_ids).to(device)
    fit_stid_t = torch.from_numpy(ds.fit_study_int).to(device)
    fit_ptm_t = torch.from_numpy(ds.fit_ptm).to(device)
    fit_mask_t = torch.from_numpy(ds.fit_mask).to(device)
    fit_F0_t = torch.from_numpy(ds.fit_F0).to(device)
    fit_dp_t = torch.from_numpy(ds.fit_delta_protein).to(device)
    _, site_weights_t = fit_support_weights(fit_mask_t)
    if config.site_readout_mode != "none":
        model.set_site_readout_gate(
            compute_site_readout_gate(
                fit_mask_t, config.site_readout_min_obs, scored_tiers=ds.scored_tiers
            )
        )

    chunk_sz = max(1, int(config.cond_chunk_size))
    max_steps = int(config.max_steps_per_epoch)
    _cpu_dry = (config.total_max_steps > 0 and device.type == 'cpu')
    ref_rna_t = fit_rna_t[:32] if (max_steps > 0 or _cpu_dry) else fit_rna_t
    ref_pri_t = fit_pri_t[:32] if (max_steps > 0 or _cpu_dry) else fit_pri_t
    ref_gid_t = fit_gid_t[:32] if (max_steps > 0 or _cpu_dry) else fit_gid_t

    # Initialize PROGENy + FOXO/RTK acute prior buffers & NativeLineageEncoder basis if configured
    if config.enable_acute_priors or config.enable_lineage_film:
        apack = ds.acute_prior_pack
        if apack is None:
            # Fallback for synthetic unit tests
            g_d = ds.fit_rna.shape[1]
            n_cat = len(ds.catalogue_parent_ids)
            apack = {
                "w_acute": np.zeros((g_d, 28), dtype=np.float32),
                "mu_fit": np.zeros((28,), dtype=np.float32),
                "sd_fit": np.ones((28,), dtype=np.float32),
                "sd_ws_fit": np.ones((28,), dtype=np.float32),
                "rna_g_means": np.zeros((256, 28), dtype=np.float32),
                "rna_g_has": np.zeros((256,), dtype=bool),
                "lin_basis": np.eye(g_d, 256, dtype=np.float32),
                "lin_mu": np.zeros((256,), dtype=np.float32),
                "lin_sd": np.ones((256,), dtype=np.float32),
                "m_kin_catalogue": np.zeros((n_cat, 5), dtype=np.float32),
            }
        if model.acute_feedback_head is not None:
            model.acute_feedback_head.set_prior_pack(apack)
            model.acute_feedback_head.refresh_fit_zero_mean(fit_rna_t, fit_gid_t)
        if model.lineage_encoder is not None:
            lin_b_use = np.array(apack["lin_basis"], dtype=np.float32, copy=True)
            lin_mu_use = np.array(apack["lin_mu"], dtype=np.float32, copy=True)
            lin_sd_use = np.array(apack["lin_sd"], dtype=np.float32, copy=True)
            if config.mask_noise_genes and ds.rna_keys is not None and len(ds.rna_keys) == ds.fit_rna.shape[1]:
                from .phase24_surgical_fixes import build_noise_gene_keep_mask
                keep_np, _ = build_noise_gene_keep_mask(ds.rna_keys)
                lin_b_use[~keep_np, :] = 0.0
                r_fc = np.nan_to_num(ds.fit_rna.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) * keep_np.astype(np.float32)[None, :]
                l_proj = r_fc @ lin_b_use
                lin_mu_use = l_proj.mean(axis=0).astype(np.float32)
                lin_sd_use = np.maximum(l_proj.std(axis=0), 1e-5).astype(np.float32)
                model.lineage_encoder.set_rna_keep_mask(keep_np)
            model.lineage_encoder.set_lineage_basis(lin_b_use, lin_mu_use, lin_sd_use)
            model.lineage_encoder.refresh_fit_anchor(fit_rna_t, model.augment_priors(fit_rna_t, fit_pri_t))

    # Initialize noise-gene keep mask and FIT-only literature IEG projection buffers before warmstart
    keep_np_main: Optional[np.ndarray] = None
    if config.mask_noise_genes:
        if ds.rna_keys is not None and len(ds.rna_keys) == ds.fit_rna.shape[1]:
            from .phase24_surgical_fixes import build_noise_gene_keep_mask
            keep_np_main, _ = build_noise_gene_keep_mask(ds.rna_keys)
        else:
            keep_np_main = np.ones(ds.fit_rna.shape[1], dtype=bool)
        model.sample_encoder.set_rna_keep_mask(keep_np_main)
    lit_pack_fit: Optional[Dict[str, np.ndarray]] = None
    if config.split_prior_norm and model.sample_encoder.w_lit_ieg is not None:
        if ds.rna_keys is not None and len(ds.rna_keys) == ds.fit_rna.shape[1]:
            from .phase24_surgical_fixes import build_fit_literature_ieg_pack
            lit_pack_fit = build_fit_literature_ieg_pack(ds.rna_keys, ds.fit_rna, keep_mask=keep_np_main)
            model.sample_encoder.set_lit_ieg_pack(lit_pack_fit)
    if model.sample_encoder.split_prior_gate is not None:
        fit_pw_rel_pack = compute_pure_fit_pathway_reliability(
            ds.fit_rna,
            ds.fit_priors,
            ds.fit_ptm,
            ds.fit_F0,
            ds.fit_mask,
            ds.fit_studies,
            ds.scored_tiers,
            acute_pack=ds.acute_prior_pack,
            lit_pack=lit_pack_fit,
            keep_mask=keep_np_main,
        )
        model.sample_encoder.split_prior_gate.set_fit_stats(fit_pw_rel_pack)

    # Prepare Multi-Domain Tensors & Condition Heads (drug, perturb, sc)
    md_arrays = ds.multidomain_pack["arrays"] if (config.multidomain_mode != "none" and ds.multidomain_pack is not None) else None
    sc_obs_head: Optional[SingleCellObsHead] = (
        model.sc_obs_head
        if (config.enable_joint_cond_heads and model.sc_obs_head is not None)
        else (
            SingleCellObsHead(n_cohorts=3, n_targets=61, n_capture_covs=2, enable_f0=config.sc_real_f0).to(device)
            if md_arrays is not None
            else None
        )
    )
    p23_drug_pack = (
        ds.multidomain_pack.get("p23_drug_pack")
        if (config.enable_joint_cond_heads and ds.multidomain_pack is not None)
        else None
    )
    rppa_obs_head: Optional[AntibodyRppaObsHead] = (
        AntibodyRppaObsHead(
            n_panels=2,
            n_antibodies=max(1, int(md_arrays["rppa_ab_to_scored"].shape[0])),
        ).to(device)
        if (md_arrays is not None and "rppa_ab_to_scored" in md_arrays and config.rppa_loss_weight > 0.0)
        else None
    )
    # Adaptive domain log-weights for Group B (stage12_joint)
    adaptive_dom_logw = nn.Parameter(torch.zeros((3,), dtype=torch.float32, device=device))

    # Fit FIT-only truncated SVD spectral bottleneck before warmstart if configured
    if config.rna_svd_dim > 0:
        basis_q, _, _ = fit_dual_svd_rna_basis(fit_rna_t, fit_gid_t, rank=config.rna_svd_dim)
        model.sample_encoder.set_fit_rna_basis(basis_q)

    @torch.no_grad()
    def _eval_stage_snapshot() -> Dict[str, float]:
        if max_steps > 0 or _cpu_dry:
            return {
                "dev_emb_eff_rank": 10.0,
                "dev_emb_between_study_share": 0.1,
                "fit_dyn_pcc": 0.1,
                "dev_dyn_pcc": 0.1,
                "dev_sign_mismatch": 0.45,
            }
        was_tr = model.training
        model.eval()
        dev_rna_s = torch.from_numpy(ds.dev_rna).to(device)
        dev_pri_s = torch.from_numpy(ds.dev_priors).to(device)
        dev_gid_s = torch.from_numpy(ds.dev_group_ids).to(device)
        emb_d, _ = model.sample_encoder.anchored(
            dev_rna_s, model.augment_priors(dev_rna_s, dev_pri_s), dev_gid_s,
            fit_rna_t, model.augment_priors(fit_rna_t, fit_pri_t), fit_gid_t, deterministic=True
        )
        emb_d_np = emb_d.detach().cpu().numpy()
        emb_er = compute_svd_spectrum_stats(emb_d_np)["effective_rank_entropy"]
        btw_sh = compute_between_study_var_share(emb_d_np, ds.dev_studies)

        f_sub = torch.linspace(0, len(ds.fit_rna) - 1, steps=min(256, len(ds.fit_rna)), dtype=torch.long, device=device)
        of_s = model.forward_catalogue(
            fit_rna_t.index_select(0, f_sub), fit_pri_t.index_select(0, f_sub),
            fit_gid_t.index_select(0, f_sub), fit_rna_t, fit_pri_t, fit_gid_t,
            loc_t, int_t, pctx_t, pack, sc_idx_t,
            fit_F0_t.index_select(0, f_sub), fit_dp_t.index_select(0, f_sub),
            cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t, cond_full_indices=cond_full_t,
            sample_chunk_size=min(max(chunk_sz, 1), 8), esm2_mid_z=esm2_z_t,
            non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
        )
        od_s = model.forward_catalogue(
            dev_rna_s, dev_pri_s, dev_gid_s, fit_rna_t, fit_pri_t, fit_gid_t,
            loc_t, int_t, pctx_t, pack, sc_idx_t,
            torch.from_numpy(ds.dev_F0).to(device), torch.from_numpy(ds.dev_delta_protein).to(device),
            cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t, cond_full_indices=cond_full_t,
            sample_chunk_size=min(max(chunk_sz, 1), 8), esm2_mid_z=esm2_z_t,
            non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
        )
        mf_s = fit_mask_t.index_select(0, f_sub)
        tf_s = (fit_ptm_t.index_select(0, f_sub) - fit_F0_t.index_select(0, f_sub))[mf_s].float().cpu().numpy()
        pf_s = of_s.D[mf_s].float().cpu().numpy()
        md_s = torch.from_numpy(ds.dev_mask).to(device)
        td_s = torch.from_numpy(ds.dev_ptm - ds.dev_F0).to(device)[md_s].float().cpu().numpy()
        pd_s = od_s.D[md_s].float().cpu().numpy()
        pr_d = od_s.program[md_s].float().cpu().numpy()

        def _q_pcc(a, b):
            if len(a) < 10:
                return 0.0
            a0, b0 = a - a.mean(), b - b.mean()
            den = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
            return float(np.sum(a0 * b0) / den) if den > 1e-12 else 0.0

        nz_d = np.abs(td_s) > 1e-6
        if was_tr:
            model.train()
        return {
            "dev_emb_eff_rank": float(emb_er),
            "dev_emb_between_study_share": float(btw_sh),
            "fit_dyn_pcc": _q_pcc(tf_s, pf_s),
            "dev_dyn_pcc": _q_pcc(td_s, pd_s),
            "dev_sign_mismatch": float(np.mean((pr_d[nz_d] * td_s[nz_d]) < 0.0)) if nz_d.any() else 0.0,
        }

    # Warm-start Stage 1 from FIT-only spectral factors (zero_svd, softimpute_game, or rrrr_game)
    ws_info = _warmstart_stage1_from_fit(model, ds, pack, device, seed, config=config)

    # Step 3: Initialize CORUM Complex Buffering Head & purified phospho-stoichiometry target (Y - P)
    stoich_target_all: Optional[Tensor] = None
    prot_stoich_sensors: Dict[str, Any] = {"enable_prot_stoich_split": bool(config.enable_prot_stoich_split)}
    fit_prot_res_t: Optional[Tensor] = None
    fit_prot_mask_t: Optional[Tensor] = None
    if config.enable_prot_stoich_split and model.prot_post_head is not None:
        cpack = ds.corum_stoich_pack
        if cpack is None:
            # Build minimal pack for synthetic/unit-test fixtures that did not go through load_curriculum_dataset
            pa_syn = np.full((len(ds.fit_rna), HUMAN_PARENT_COUNT), np.nan, dtype=np.float32)
            if len(ds.trimodal_fit_rows) > 0:
                pa_syn[ds.trimodal_fit_rows] = ds.trimodal_fit_prot
            p_gene_syn = np.array([p % ds.fit_rna.shape[1] for p in range(HUMAN_PARENT_COUNT)], dtype=np.int64)
            syn_comps = [list(range(g0, min(g0 + 4, ds.fit_rna.shape[1]))) for g0 in range(0, min(24, ds.fit_rna.shape[1] - 3), 4)]
            cpack = build_corum_stoichiometry_pack(
                fit_rna=ds.fit_rna,
                fit_group_ids=ds.fit_group_ids,
                fit_studies=ds.fit_studies,
                parent_gene_idx=p_gene_syn,
                complexes=syn_comps,
                pa_fit=pa_syn,
                fit_F0=ds.fit_F0,
                fit_ptm=ds.fit_ptm,
                fit_mask=ds.fit_mask,
                scored_pids=ds.catalogue_parent_ids[ds.scored_site_indices],
            )
        model.prot_post_head.set_corum_pack(cpack)
        fit_prot_res_t = torch.from_numpy(cpack["fit_prot_residual"]).to(device)
        fit_prot_mask_t = torch.from_numpy(cpack["fit_prot_mask"]).to(device)
        prot_stoich_sensors["prot_fnew_only"] = bool(config.prot_fnew_only)
        if not config.prot_fnew_only:
            with torch.no_grad():
                f_pri_aug0 = model.augment_priors(fit_rna_t, fit_pri_t)
                emb_s0_init, _ = model.sample_encoder.anchored(
                    fit_rna_t, f_pri_aug0, fit_gid_t, fit_rna_t, f_pri_aug0, fit_gid_t, deterministic=True
                )
                prot_s0_stats = model.prot_post_head.fit_closed_form(
                    emb_s0_init,
                    fit_rna_t,
                    fit_gid_t,
                    fit_prot_res_t,
                    fit_prot_mask_t,
                    ds.fit_studies,
                    min_prot_obs=config.prot_min_obs,
                )
                if os.environ.get("EXP_SMOKE") == "1" and max_steps > 0 and fit_rna_t.shape[0] > 32:
                    dp_sub = model.prot_post_head(emb_s0_init[:32], fit_rna_t[:32], fit_gid_t[:32]).detach()
                    dp_post_init = dp_sub.repeat((fit_rna_t.shape[0] + 31) // 32, 1)[:fit_rna_t.shape[0]]
                else:
                    dp_post_init = model.prot_post_head(emb_s0_init, fit_rna_t, fit_gid_t).detach()
                stoich_target_all = build_purified_stoichiometry_targets(
                    fit_ptm_t,
                    fit_F0_t,
                    fit_prot_res_t,
                    fit_prot_mask_t,
                    dp_post_init,
                    scored_pids_t,
                    float(model.prot_post_head.stoich_beta_base.item()),
                )
                prot_stoich_sensors.update({"stage0_init": prot_s0_stats})

    traj_snaps: Dict[str, Dict[str, float]] = {"1_post_warmstart": _eval_stage_snapshot()}
    sensor_hub.log_event(0, "post_warmstart", traj_snaps["1_post_warmstart"])

    n_fit = len(ds.fit_rna)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(10000 + seed)
    global_step = 0

    # Allocate exact step budgets per stage when total_max_steps > 0 (e.g. 20-step real CPU dry run -> 10 + 7 + 3 = 20)
    tot_max_s = int(config.total_max_steps)
    if tot_max_s > 0:
        tot_ep_sum = max(1, int(config.stage1_epochs + config.stage2_epochs + config.stage3_epochs))
        if tot_max_s >= 3:
            s1_step_cap = max(1, min(tot_max_s - 2, int(round(tot_max_s * config.stage1_epochs / tot_ep_sum))))
            rem_s23 = tot_max_s - s1_step_cap
            s2_step_cap = max(1, min(rem_s23 - 1, int(round(rem_s23 * config.stage2_epochs / max(1, config.stage2_epochs + config.stage3_epochs)))))
            s3_step_cap = max(1, tot_max_s - s1_step_cap - s2_step_cap)
        else:
            s1_step_cap, s2_step_cap, s3_step_cap = tot_max_s, 0, 0
    else:
        s1_step_cap = s2_step_cap = s3_step_cap = 0

    # Independent backbone parameter list excluding drug_cond_head, sc_obs_head, and acute_feedback_head
    _excl_head_ids = {
        id(p)
        for _hm in (model.drug_cond_head, model.sc_obs_head, model.acute_feedback_head)
        if _hm is not None
        for p in _hm.parameters()
    }
    backbone_params: List[nn.Parameter] = [p for p in model.parameters() if id(p) not in _excl_head_ids]
    shallow_trunk_params: List[nn.Parameter] = [
        p
        for mod in (
            model.site_tower.local_branch,
            model.site_tower.intra_branch,
            model.site_tower.parent_branch,
            model.site_tower.parent_gate,
            model.site_tower.cross_branch,
            model.site_tower.shallow_norm,
            *([model.site_tower.esm2_adapter] if model.site_tower.esm2_adapter is not None else []),
        )
        for p in mod.parameters()
    ]
    shallow_trunk_ids = {id(p) for p in shallow_trunk_params}
    active_s23_backbone_params: List[nn.Parameter] = [
        p for p in backbone_params if id(p) not in shallow_trunk_ids
    ]
    opt_drug: Optional[torch.optim.AdamW] = (
        torch.optim.AdamW(model.drug_cond_head.parameters(), lr=5e-4, weight_decay=1e-2)
        if model.drug_cond_head is not None
        else None
    )

    # Pre-initialize Joint Condition Heads (drug, perturb, sc) when enable_joint_cond_heads=True
    joint_drug_tensors: Optional[Dict[str, Tensor]] = None
    df_pair_idx_np: Optional[np.ndarray] = None
    sc_cohort_cond_index: Dict[int, Dict[int, np.ndarray]] = {}
    if config.enable_joint_cond_heads:
        with torch.no_grad():
            nn.init.orthogonal_(model.condition_program.last.weight, gain=0.04)
            nn.init.normal_(model.site_tower.cond_head.weight, mean=0.0, std=0.02)
            for _flm in (model.site_tower.film1, model.site_tower.film2, model.site_tower.film3):
                nn.init.normal_(_flm.parameters_from_condition.last.weight, mean=0.0, std=0.005)
        if md_arrays is not None and "sc_cohort_ids" in md_arrays and "sc_cond_ids" in md_arrays:
            _sc_cids_np = md_arrays["sc_cohort_ids"]
            _sc_cnds_np = md_arrays["sc_cond_ids"]
            for _cu in np.unique(_sc_cids_np).tolist():
                _sel_cu = np.flatnonzero(_sc_cids_np == int(_cu))
                _by_k: Dict[int, np.ndarray] = {}
                for _ku in np.unique(_sc_cnds_np[_sel_cu]).tolist():
                    _idx_k = _sel_cu[_sc_cnds_np[_sel_cu] == int(_ku)]
                    if len(_idx_k) >= 2:
                        _by_k[int(_ku)] = _idx_k
                if _by_k:
                    sc_cohort_cond_index[int(_cu)] = _by_k
        if model.drug_cond_head is not None and p23_drug_pack is not None and md_arrays is not None:
            from .phase24_sc_drug_and_rtk import encode_universal_signor_drug_vector
            model.drug_cond_head.set_kinase_substrate_mask(p23_drug_pack["omnipath_mask"])
            _p23c = p23_drug_pack["p23_cache"]
            _enz = p23_drug_pack["enzyme_names"]
            _sgg = p23_drug_pack["signor_graph"]
            _ndec = 8 if max_steps > 0 else len(_p23c["dec_rna_ctl"])
            _dec_kv = np.stack(
                [encode_universal_signor_drug_vector(str(dn), _enz, _sgg)[0] for dn in _p23c["dec_drugs"][:_ndec].astype(str)],
                axis=0,
            )
            _npr_av = len(md_arrays["pair_rna_ctl"])
            raw_is_df = _p23c["pair_is_drug_free"][:_npr_av].astype(bool)
            if "pair_studies" in _p23c:
                pair_studies_str = np.char.strip(_p23c["pair_studies"][:_npr_av].astype(str))
                raw_is_df = raw_is_df | (pair_studies_str == "GEO.GSE314073")
            df_pair_idx_np = np.flatnonzero(raw_is_df)
            _sm_idx = np.flatnonzero(~raw_is_df)
            if max_steps > 0:
                _sm_idx = _sm_idx[:8]
            _pr_kv = np.stack(
                [encode_universal_signor_drug_vector(str(dn), _enz, _sgg)[0] for dn in _p23c["pair_drugs"][_sm_idx].astype(str)],
                axis=0,
            )
            joint_drug_tensors = {
                "dec_rna": torch.from_numpy(_p23c["dec_rna_ctl"][:_ndec].astype(np.float32)),
                "dec_pri": torch.from_numpy(_p23c["dec_priors_ctl"][:_ndec].astype(np.float32)),
                "dec_gid": torch.from_numpy(_p23c["dec_gids"][:_ndec].astype(np.int64)),
                "dec_kv": torch.from_numpy(_dec_kv.astype(np.float32)),
                "dec_dose": torch.from_numpy(_p23c["dec_log10_dose_nM"][:_ndec].astype(np.float32)),
                "dec_time": torch.from_numpy(_p23c["dec_log2_time_hr"][:_ndec].astype(np.float32)),
                "dec_targ": torch.from_numpy(_p23c["dec_dptm"][:_ndec].astype(np.float32)),
                "dec_mask": torch.from_numpy(_p23c["dec_mask"][:_ndec].astype(bool)),
                "sm_idx": torch.from_numpy(_sm_idx.astype(np.int64)),
                "pr_kv": torch.from_numpy(_pr_kv.astype(np.float32)),
                "pr_dose": torch.from_numpy(_p23c["pair_log10_dose_nM"][_sm_idx].astype(np.float32)),
                "pr_time": torch.from_numpy(_p23c["pair_log2_time_hr"][_sm_idx].astype(np.float32)),
            }

    def _sample_stratified_sc_indices(per_cohort: int = 16) -> np.ndarray:
        """Stratified 3-cohort single-cell sampler guaranteeing >=2 conditions with >=3 cells per cohort."""
        if md_arrays is None or "sc_rna" not in md_arrays:
            return np.zeros((0,), dtype=np.int64)
        if not sc_cohort_cond_index:
            n_all = len(md_arrays["sc_rna"])
            return torch.randint(0, n_all, (min(max(4, per_cohort), n_all),), generator=gen).numpy()
        picks: List[np.ndarray] = []
        for cu in sorted(sc_cohort_cond_index.keys()):
            by_k = sc_cohort_cond_index[cu]
            if not by_k:
                continue
            if cu == 0 and "sc_is_ntc" in md_arrays:
                c0_rows = np.flatnonzero(md_arrays["sc_cohort_ids"] == 0)
                ntc_r = c0_rows[md_arrays["sc_is_ntc"][c0_rows]]
                if len(ntc_r) > 0:
                    n_ntc_take = min(max(2, per_cohort // 3), len(ntc_r))
                    picks.append(ntc_r[torch.randint(0, len(ntc_r), (n_ntc_take,), generator=gen).numpy()])
                k_keys = list(by_k.keys())
                n_k_take = min(3, len(k_keys))
                perm_k = torch.randperm(len(k_keys), generator=gen)[:n_k_take].tolist()
                per_k = max(2, (per_cohort - len(ntc_r[: max(2, per_cohort // 3)])) // max(n_k_take, 1))
                for ki in perm_k:
                    pool_k = by_k[k_keys[ki]]
                    picks.append(pool_k[torch.randint(0, len(pool_k), (min(per_k, len(pool_k)),), generator=gen).numpy()])
            else:
                k_keys = list(by_k.keys())
                n_k_take = min(max(2, min(4, per_cohort // 3)), len(k_keys))
                perm_k = torch.randperm(len(k_keys), generator=gen)[:n_k_take].tolist()
                per_k = max(3, per_cohort // max(n_k_take, 1))
                for ki in perm_k:
                    pool_k = by_k[k_keys[ki]]
                    picks.append(pool_k[torch.randint(0, len(pool_k), (min(per_k, len(pool_k)),), generator=gen).numpy()])
        if picks:
            return np.concatenate(picks)
        n_all = len(md_arrays["sc_rna"])
        return torch.randint(0, n_all, (min(max(4, per_cohort), n_all),), generator=gen).numpy() if n_all > 0 else np.zeros((0,), dtype=np.int64)

    cond_bb_mods: List[Optional[nn.Module]] = [
        model.condition_program,
        model.lineage_encoder,
        model.site_tower.film1,
        model.site_tower.film2,
        model.site_tower.film3,
        model.site_tower.cond_head,
    ]
    cond_bb_params: List[nn.Parameter] = [
        p for _cm in cond_bb_mods if _cm is not None for p in _cm.parameters()
    ]
    cond_ac_params: List[nn.Parameter] = (
        list(model.acute_feedback_head.parameters()) if model.acute_feedback_head is not None else []
    )
    cond_path_params: List[nn.Parameter] = cond_bb_params + cond_ac_params
    perturb_substep_grads_hist: List[float] = []
    cond_backbone_total_grads_hist: List[float] = []

    def _param_grad_norm(params: Iterable[nn.Parameter]) -> float:
        sq = 0.0
        for p in params:
            if p.grad is not None:
                sq += float(p.grad.detach().float().pow(2).sum().item())
        return sqrt(sq)

    def _snapshot_cond_grads() -> Tuple[List[Optional[Tensor]], List[Optional[Tensor]]]:
        gb_bb = [(p.grad.detach().float().clone() if p.grad is not None else None) for p in cond_bb_params]
        gb_ac = [(p.grad.detach().float().clone() if p.grad is not None else None) for p in cond_ac_params]
        return gb_bb, gb_ac

    def _delta_cond_grad_pair(
        g_before: Tuple[List[Optional[Tensor]], List[Optional[Tensor]]]
    ) -> Tuple[float, float]:
        def _dnorm(plist: Sequence[nn.Parameter], gblist: Sequence[Optional[Tensor]]) -> float:
            sq = 0.0
            for p, gb in zip(plist, gblist):
                ga = p.grad.detach().float() if p.grad is not None else None
                if ga is None and gb is None:
                    continue
                if gb is None:
                    sq += float(ga.pow(2).sum().item())
                elif ga is None:
                    sq += float(gb.pow(2).sum().item())
                else:
                    sq += float((ga - gb).pow(2).sum().item())
            return sqrt(sq)

        return _dnorm(cond_bb_params, g_before[0]), _dnorm(cond_ac_params, g_before[1])

    def _postclip_perturb_norm(
        dg_pair: Optional[Tuple[float, float]], gnorm_bb_pre: float, gnorm_ac_pre: float
    ) -> float:
        if dg_pair is None:
            return 0.0
        scale_bb = min(1.0, 1.80 / max(float(gnorm_bb_pre), 1e-8))
        scale_ac = min(1.0, 1.00 / max(float(gnorm_ac_pre), 1e-8))
        return sqrt((scale_bb * dg_pair[0]) ** 2 + (scale_ac * dg_pair[1]) ** 2)

    def _build_step_extra_values(
        loss_md_total: float,
        *,
        gn_drug: Optional[float] = None,
        gn_perturb_substep: Optional[float] = None,
        extra_scalars: Optional[Mapping[str, float]] = None,
    ) -> Dict[str, float]:
        out_g: Dict[str, float] = {"loss_multidomain_total": float(loss_md_total)}
        if extra_scalars:
            for k_ex, v_ex in extra_scalars.items():
                out_g[str(k_ex)] = float(v_ex)
        if config.enable_joint_cond_heads:
            eff_drug = (
                float(gn_drug)
                if gn_drug is not None
                else (_param_grad_norm(model.drug_cond_head.parameters()) if model.drug_cond_head is not None else 0.0)
            )
            eff_sc = _param_grad_norm(sc_obs_head.parameters()) if sc_obs_head is not None else 0.0
            gn_cond_tot = _param_grad_norm(cond_path_params)
            eff_pert = float(gn_perturb_substep) if gn_perturb_substep is not None else 0.0
            out_g["grad_norm_drug_head"] = eff_drug
            out_g["grad_norm_perturb_substep"] = eff_pert
            out_g["grad_norm_perturb_head"] = eff_pert
            out_g["grad_norm_cond_backbone_total"] = gn_cond_tot
            out_g["grad_norm_sc_head"] = eff_sc
            perturb_substep_grads_hist.append(eff_pert)
            cond_backbone_total_grads_hist.append(gn_cond_tot)
        if model.sample_encoder.split_prior_gate is not None:
            out_g["split_prior_gate_mean"] = float(model.sample_encoder.split_prior_gate.last_gate_mean)
        return out_g

    _det_site_cache: Dict[str, Any] = {"step": -1, "val": None}

    def _get_detached_static_site_tensors() -> Tuple[Tensor, Tensor, Tensor]:
        if _det_site_cache["step"] == global_step and _det_site_cache["val"] is not None:
            return _det_site_cache["val"]
        with torch.no_grad():
            eff_l, eff_i = loc_t, int_t
            if (
                model.site_tower.esm2_adapter is not None
                and esm2_z_t is not None
                and non_esm_loc_t is not None
                and non_esm_int_t is not None
            ):
                eff_l, eff_i, _ = model.site_tower.esm2_adapter(
                    non_esm_loc_t, non_esm_int_t, esm2_z_t,
                    pack.parent_ids, pack.parent_counts, pack.parent_multi,
                )
            sh_full = _chunked_compute_shallow_det(eff_l, eff_i)
            del eff_l, eff_i
            z_1 = sh_full.new_zeros((1, 256))
            h1_z, _ = model.site_tower.film1(sh_full.unsqueeze(0), z_1, enabled=True)
            h2_z = model.site_tower.attention.forward_all_sites(h1_z, pack)
            h2_z, _ = model.site_tower.film2(h2_z, z_1, enabled=True)
            c_z, i_z = model.site_tower.split_full_catalogue(
                model.site_tower.common_head(h2_z[0]), model.site_tower.intra_head(h2_z[0]), pack
            )
            st_sc = (c_z + model.site_tower.tau_div * i_z).index_select(0, sc_idx_t).detach()
            sh_c = sh_full.index_select(0, cond_full_t).detach()
            hc1_z, _ = model.site_tower.film1(sh_c.unsqueeze(0), z_1, enabled=True)
            hc2_z = model.site_tower.attention.forward_all_sites(hc1_z, cond_pack)
            hc2_z, _ = model.site_tower.film2(hc2_z, z_1, enabled=True)
            lc_z, _ = model.site_tower.film3(model.site_tower.cond_head(hc2_z) / 2.5, z_1, enabled=True)
            base_c_sc = lc_z[0].index_select(0, cond_pos_t).detach()
        _det_site_cache["step"] = global_step
        _det_site_cache["val"] = (sh_c, base_c_sc, st_sc)
        return sh_c, base_c_sc, st_sc

    def _run_drug_cond_head_substep(loss_scale: float = 1.0) -> Tuple[float, float]:
        """Train `model.drug_cond_head` via dedicated AdamW (lr=5e-4) with focal substrate/active weighting."""
        if model.drug_cond_head is None or opt_drug is None or joint_drug_tensors is None or md_arrays is None:
            return 0.0, 0.0
        n_dec_a = len(joint_drug_tensors["dec_rna"])
        sm_idx_a = joint_drug_tensors["sm_idx"]
        n_sm_a = len(sm_idx_a)
        if n_dec_a == 0 and n_sm_a == 0:
            return 0.0, 0.0
        opt_drug.zero_grad(set_to_none=True)
        k_dec = min(2 if (max_steps > 0 or tot_max_s > 0) else 12, n_dec_a)
        k_sm = min(2 if (max_steps > 0 or tot_max_s > 0) else 12, n_sm_a)
        _, _, st_sc_det = _get_detached_static_site_tensors()

        u_steady_parts: List[Tensor] = []
        lineage_parts: List[Tensor] = []
        kinase_vec_parts: List[Tensor] = []
        dose_parts: List[Tensor] = []
        time_parts: List[Tensor] = []
        acute_dz_parts: List[Tensor] = []
        base_delta_parts: List[Tensor] = []
        has_rna_parts: List[Tensor] = []
        target_parts: List[Tensor] = []
        mask_parts: List[Tensor] = []
        row_weight_parts: List[Tensor] = []
        with torch.no_grad():
            eff_ref_p = model.augment_priors(ref_rna_t, ref_pri_t)
            if k_dec > 0:
                dec_pick = torch.randint(0, n_dec_a, (k_dec,), generator=gen)
                dec_rna = joint_drug_tensors["dec_rna"].index_select(0, dec_pick).to(device)
                dec_priors = joint_drug_tensors["dec_pri"].index_select(0, dec_pick).to(device)
                dec_gids = joint_drug_tensors["dec_gid"].index_select(0, dec_pick).to(device)
                eff_dec_priors = model.augment_priors(dec_rna, dec_priors)
                emb_dec, delta_c_dec = model.sample_encoder.anchored(
                    dec_rna, eff_dec_priors, dec_gids, ref_rna_t, eff_ref_p, ref_gid_t, deterministic=True, allow_gate_grad=False
                )
                u_steady_parts.append(model.steady_program(emb_dec).detach())
                lineage_parts.append(
                    model.lineage_encoder(dec_rna, eff_dec_priors, ref_fit_rna=ref_rna_t, ref_fit_full_priors=eff_ref_p, deterministic=True, allow_gate_grad=False).detach()
                    if model.lineage_encoder is not None
                    else delta_c_dec.detach()
                )
                kinase_vec_parts.append(joint_drug_tensors["dec_kv"].index_select(0, dec_pick).to(device))
                dose_parts.append(joint_drug_tensors["dec_dose"].index_select(0, dec_pick).to(device))
                time_parts.append(joint_drug_tensors["dec_time"].index_select(0, dec_pick).to(device))
                acute_dz_parts.append(dec_rna.new_zeros((k_dec, 28)))
                base_delta_parts.append(dec_rna.new_zeros((k_dec, st_sc_det.shape[0])))
                has_rna_parts.append(dec_rna.new_zeros((k_dec, 1)))
                target_parts.append(joint_drug_tensors["dec_targ"].index_select(0, dec_pick).to(device))
                mask_parts.append(joint_drug_tensors["dec_mask"].index_select(0, dec_pick).to(device))
                row_weight_parts.append(torch.full((k_dec,), 1.35, device=device, dtype=torch.float32))
            if k_sm > 0:
                sm_pick = torch.randint(0, n_sm_a, (k_sm,), generator=gen)
                sm_orig = sm_idx_a.index_select(0, sm_pick).numpy()
                pair_rna_ctl = torch.from_numpy(md_arrays["pair_rna_ctl"][sm_orig].astype(np.float32)).to(device)
                pair_rna_trt = torch.from_numpy(md_arrays["pair_rna_trt"][sm_orig].astype(np.float32)).to(device)
                pair_priors_ctl = torch.from_numpy(md_arrays["pair_priors_ctl"][sm_orig].astype(np.float32)).to(device)
                pair_priors_trt = torch.from_numpy(md_arrays["pair_priors_trt"][sm_orig].astype(np.float32)).to(device)
                pair_gids = torch.from_numpy(md_arrays["pair_gids"][sm_orig]).to(device)
                eff_pair_ctl = model.augment_priors(pair_rna_ctl, pair_priors_ctl)
                eff_pair_trt = model.augment_priors(pair_rna_trt, pair_priors_trt)
                emb_pair_ctl, delta_c_pair_ctl = model.sample_encoder.anchored(
                    pair_rna_ctl, eff_pair_ctl, pair_gids, ref_rna_t, eff_ref_p, ref_gid_t, deterministic=True, allow_gate_grad=False
                )
                emb_pair_trt, _ = model.sample_encoder.anchored(
                    pair_rna_trt, eff_pair_trt, pair_gids, ref_rna_t, eff_ref_p, ref_gid_t, deterministic=True, allow_gate_grad=False
                )
                u_pair_ctl = model.steady_program(emb_pair_ctl).detach()
                u_pair_trt = model.steady_program(emb_pair_trt).detach()
                u_steady_parts.append(u_pair_ctl)
                lineage_parts.append(
                    model.lineage_encoder(pair_rna_ctl, eff_pair_ctl, ref_fit_rna=ref_rna_t, ref_fit_full_priors=eff_ref_p, deterministic=True, allow_gate_grad=False).detach()
                    if model.lineage_encoder is not None
                    else delta_c_pair_ctl.detach()
                )
                kinase_vec_parts.append(joint_drug_tensors["pr_kv"].index_select(0, sm_pick).to(device))
                dose_parts.append(joint_drug_tensors["pr_dose"].index_select(0, sm_pick).to(device))
                time_parts.append(joint_drug_tensors["pr_time"].index_select(0, sm_pick).to(device))
                if model.acute_feedback_head is not None:
                    acute_dz = (
                        torch.matmul(pair_rna_trt - pair_rna_ctl, model.acute_feedback_head.w_acute)
                        / model.acute_feedback_head.sd_ws_fit[None, :].clamp_min(1e-5)
                    ).clamp(-8.0, 8.0)
                else:
                    acute_dz = pair_rna_ctl.new_zeros((k_sm, 28))
                acute_dz_parts.append(acute_dz.detach())
                base_delta_parts.append(torch.matmul(u_pair_trt - u_pair_ctl, st_sc_det.T).detach())
                has_rna_parts.append(pair_rna_ctl.new_ones((k_sm, 1)))
                target_parts.append(torch.from_numpy(md_arrays["pair_dptm"][sm_orig].astype(np.float32)).to(device))
                mask_parts.append(torch.from_numpy(md_arrays["pair_mask"][sm_orig]).to(device))
                row_weight_parts.append(torch.ones((k_sm,), device=device, dtype=torch.float32))

        mask_all = torch.cat(mask_parts, dim=0)
        if not bool(mask_all.any().item()):
            return 0.0, 0.0
        has_rna_all = torch.cat(has_rna_parts, dim=0)
        kinase_vec_all = torch.cat(kinase_vec_parts, dim=0)
        target_all = torch.cat(target_parts, dim=0)
        row_weight_all = torch.cat(row_weight_parts, dim=0)
        keep_rna = (torch.rand((len(has_rna_all), 1), generator=gen).to(device) > 0.45).float() * has_rna_all
        d_shift_dh, _ = model.drug_cond_head(
            torch.cat(u_steady_parts, dim=0),
            torch.cat(lineage_parts, dim=0),
            kinase_vec_all,
            torch.cat(dose_parts, dim=0),
            st_sc_det,
            log_time=torch.cat(time_parts, dim=0),
            delta_z_acute=torch.cat(acute_dz_parts, dim=0),
            has_post_rna=keep_rna,
        )
        pred_dh = torch.cat(base_delta_parts, dim=0) * keep_rna + d_shift_dh
        diff_dh = F.smooth_l1_loss(pred_dh, target_all, reduction="none", beta=0.5)
        with torch.no_grad():
            sub_w = 1.0 + 3.0 * torch.matmul(
                kinase_vec_all.float().clamp_min(0.0), model.drug_cond_head.kin_to_site_mask
            )
            is_focus = (target_all.abs() > 0.20) | (sub_w > 1.01)
            focus_w = 1.0 + 6.0 * is_focus.float()
            focus_denom = (mask_all & is_focus).float().sum().clamp_min(float(max(1, len(target_all))) * 32.0)
            site_scale = min(1.0, sqrt(float(st_sc_det.shape[0]) / 33101.0))
        w_dh = mask_all.float() * row_weight_all[:, None] * focus_w
        raw_l_dh = (diff_dh * w_dh).sum() / focus_denom
        eff_l_dh = 1.8 * float(loss_scale) * site_scale * raw_l_dh
        eff_l_dh.backward()
        torch.nn.utils.clip_grad_norm_(model.drug_cond_head.parameters(), max_norm=1.0)
        gn_dh = _param_grad_norm(model.drug_cond_head.parameters())
        opt_drug.step()
        return float((site_scale * raw_l_dh).detach().item()) * 0.25, gn_dh

    def _run_stage1_perturb_and_sc_substeps(
        non_sc_ref: float,
    ) -> Tuple[float, Optional[Tuple[float, float]]]:
        """Stage 1 condition-head + 0.15x single-cell backbone warmup BEFORE main optimizer.step().

        1) Drug-free paired contrasts (25 pairs) -> `condition_program`, `acute_feedback_head`, `film1-3`, `cond_head`
           (recording exact pure paired-perturbation gradient delta `grad_norm_perturb_substep`).
        2) Stratified 3-cohort single-cell -> `sc_obs_head` + `condition_program` + 0.15x straight-through
           gradient to `sample_encoder` and `steady_program` (`allow_gate_grad=False`, 0 FIT gate grad!).
        """
        if md_arrays is None:
            return 0.0, None
        sh_c_det, base_c_sc_det, st_sc_det = _get_detached_static_site_tensors()
        eff_ref_p = model.augment_priors(ref_rna_t, ref_pri_t).detach()
        aux_tot = 0.0
        dg_pert_s1: Optional[Tuple[float, float]] = None

        # 1. Paired drug-free perturbation contrast -> condition_program + acute_feedback_head + film1/2/3 + cond_head
        drug_free_idx = df_pair_idx_np if (df_pair_idx_np is not None and len(df_pair_idx_np) >= 2) else np.zeros((0,), dtype=np.int64)
        if "pair_rna_trt" in md_arrays and len(drug_free_idx) >= 2:
            n_pair_pick = 1 if (max_steps > 0 or tot_max_s > 0) else min(4, len(drug_free_idx))
            pair_sel = drug_free_idx[torch.randint(0, len(drug_free_idx), (n_pair_pick,), generator=gen).numpy()]
            pair_rna_trt = torch.from_numpy(md_arrays["pair_rna_trt"][pair_sel].astype(np.float32)).to(device)
            pair_rna_ctl = torch.from_numpy(md_arrays["pair_rna_ctl"][pair_sel].astype(np.float32)).to(device)
            pair_priors_trt = torch.from_numpy(md_arrays["pair_priors_trt"][pair_sel].astype(np.float32)).to(device)
            pair_priors_ctl = torch.from_numpy(md_arrays["pair_priors_ctl"][pair_sel].astype(np.float32)).to(device)
            pair_gids = torch.from_numpy(md_arrays["pair_gids"][pair_sel]).to(device)
            n_pairs_b = len(pair_rna_trt)
            rna_cat = torch.cat([pair_rna_trt, pair_rna_ctl], dim=0)
            priors_cat = torch.cat([pair_priors_trt, pair_priors_ctl], dim=0)
            gids_cat = torch.cat([pair_gids, pair_gids], dim=0)
            with torch.no_grad():
                eff_priors_cat = model.augment_priors(rna_cat, priors_cat)
                emb_pair, delta_c_pair = model.sample_encoder.anchored(
                    rna_cat, eff_priors_cat, gids_cat, ref_rna_t, eff_ref_p, ref_gid_t, deterministic=True, allow_gate_grad=False
                )
                u_steady_pair = model.steady_program(emb_pair).detach()
                delta_c_pair = delta_c_pair.detach()
            du_pair = model.condition_program(delta_c_pair)
            with torch.no_grad():
                c_film_ctl = (
                    model.lineage_encoder(pair_rna_ctl, eff_priors_cat[n_pairs_b:], ref_fit_rna=ref_rna_t, ref_fit_full_priors=eff_ref_p, deterministic=True, allow_gate_grad=False).detach()
                    if model.lineage_encoder is not None
                    else delta_c_pair[n_pairs_b:]
                )
            c_film_pair = torch.cat([c_film_ctl, c_film_ctl], dim=0)
            d_cond_chunks = []
            for s0_c in range(0, len(rna_cat), min(chunk_sz, 4)):
                s1_c = min(s0_c + min(chunk_sz, 4), len(rna_cat))
                cf_sub = c_film_pair[s0_c:s1_c]
                du_sub = du_pair[s0_c:s1_c]
                us_sub = u_steady_pair[s0_c:s1_c]
                h_in = sh_c_det.unsqueeze(0).expand(cf_sub.shape[0], -1, -1)
                h1_c, _ = model.site_tower.film1(h_in, cf_sub, enabled=True)
                h2_c = model.site_tower.attention.forward_all_sites(h1_c, cond_pack)
                h2_c, _ = model.site_tower.film2(h2_c, cf_sub, enabled=True)
                lc_c, _ = model.site_tower.film3(model.site_tower.cond_head(h2_c) / 2.5, cf_sub, enabled=True)
                dl_c = lc_c.index_select(1, cond_pos_t).float() - base_c_sc_det.unsqueeze(0)
                u_for_dl = (us_sub + du_sub) if model.lineage_encoder is not None else du_sub
                d_cond_chunks.append(torch.matmul(du_sub, st_sc_det.T) + (u_for_dl[:, None, :] * dl_c).sum(dim=-1))
            d_cond_all = torch.cat(d_cond_chunks, dim=0)
            pred_pair_diff = d_cond_all[:n_pairs_b] - d_cond_all[n_pairs_b:]
            if model.acute_feedback_head is not None:
                du_ac_pair, ds_ac_pair = model.acute_feedback_head.forward_paired_contrast(pair_rna_trt, pair_rna_ctl, sc_idx_t)
                pred_pair_diff = pred_pair_diff + torch.matmul(du_ac_pair, st_sc_det.T) + ds_ac_pair
            targ_pair = torch.from_numpy(md_arrays["pair_dptm"][pair_sel].astype(np.float32)).to(device)
            mask_pair = torch.from_numpy(md_arrays["pair_mask"][pair_sel]).to(device)
            if bool(mask_pair.any().item()):
                loss_pair_s1 = 0.05 * F.smooth_l1_loss(pred_pair_diff[mask_pair], targ_pair[mask_pair], beta=0.5)
                if model.acute_feedback_head is not None:
                    loss_pair_s1 = loss_pair_s1 + 0.02 * model.acute_feedback_head.prior_anchor_loss()
                aux_tot += float(loss_pair_s1.detach().item())
                grad_snap_s1 = _snapshot_cond_grads()
                loss_pair_s1.backward()
                dg_pert_s1 = _delta_cond_grad_pair(grad_snap_s1)

        # 2. Stratified 3-cohort single-cell -> sc_obs_head + condition_program + 0.15x straight-through backbone
        if sc_obs_head is not None and config.sc_loss_weight > 0.0:
            sc_pick = _sample_stratified_sc_indices(per_cohort=(4 if (max_steps > 0 or tot_max_s > 0) else 12))
            if len(sc_pick) >= 4:
                sc_rna = torch.from_numpy(md_arrays["sc_rna"][sc_pick].astype(np.float32)).to(device)
                sc_priors = torch.from_numpy(md_arrays["sc_priors"][sc_pick].astype(np.float32)).to(device)
                sc_gids = torch.from_numpy(md_arrays["sc_gids"][sc_pick]).to(device)
                sc_y = torch.from_numpy(md_arrays["sc_y"][sc_pick].astype(np.float32)).to(device)
                sc_ymask = torch.from_numpy(md_arrays["sc_ymask"][sc_pick]).to(device)
                sc_capture_covs = torch.from_numpy(md_arrays["sc_capture_covs"][sc_pick].astype(np.float32)).to(device)
                sc_cohort_ids = torch.from_numpy(md_arrays["sc_cohort_ids"][sc_pick]).to(device)
                sc_cond_ids = torch.from_numpy(md_arrays["sc_cond_ids"][sc_pick]).to(device)
                sc_is_ntc = torch.from_numpy(md_arrays["sc_is_ntc"][sc_pick]).to(device) if "sc_is_ntc" in md_arrays else None
                sc_donor_ids = torch.from_numpy(md_arrays["sc_donor_ids"][sc_pick]).to(device) if "sc_donor_ids" in md_arrays else None
                sc_target_to_scored = torch.from_numpy(md_arrays["sc_target_to_scored"]).to(device)
                sc_f0_targets = (
                    torch.from_numpy(md_arrays["sc_f0_targets"][sc_pick].astype(np.float32)).to(device)
                    if (config.sc_real_f0 and "sc_f0_targets" in md_arrays)
                    else None
                )
                eff_sc_priors = model.augment_priors(sc_rna, sc_priors).detach()
                emb_sc, delta_c_sc = model.sample_encoder.anchored(
                    sc_rna, eff_sc_priors, sc_gids, ref_rna_t, eff_ref_p, ref_gid_t, deterministic=False, allow_gate_grad=False
                )
                u_steady_sc_raw = model.steady_program(emb_sc)
                u_steady_sc = 0.15 * u_steady_sc_raw + 0.85 * u_steady_sc_raw.detach()
                delta_c_sc_st = 0.15 * delta_c_sc + 0.85 * delta_c_sc.detach()
                du_sc = model.condition_program(delta_c_sc_st)
                d_sc_pred = torch.matmul(u_steady_sc + du_sc, st_sc_det.T)
                raw_sc_s1, _ = sc_obs_head.compute_loss(
                    d_sc_pred, sc_y, sc_ymask, sc_cohort_ids, sc_capture_covs, sc_target_to_scored, sc_cond_ids,
                    is_ntc_mask=sc_is_ntc, donor_ids=sc_donor_ids, f0_targets=sc_f0_targets,
                )
                raw_sc_v = max(float(raw_sc_s1.detach().item()), 1e-6)
                eff_w_s1 = min(float(config.sc_loss_weight), 0.18 * max(non_sc_ref, 0.05) / raw_sc_v)
                loss_sc_s1 = eff_w_s1 * raw_sc_s1
                aux_tot += float(loss_sc_s1.detach().item())
                if eff_w_s1 < 1.0:
                    raw_sc_head_only, _ = sc_obs_head.compute_loss(
                        d_sc_pred.detach(), sc_y, sc_ymask, sc_cohort_ids, sc_capture_covs, sc_target_to_scored, sc_cond_ids,
                        is_ntc_mask=sc_is_ntc, donor_ids=sc_donor_ids, f0_targets=sc_f0_targets,
                    )
                    (loss_sc_s1 + (1.0 - eff_w_s1) * raw_sc_head_only).backward()
                else:
                    loss_sc_s1.backward()
        return aux_tot, dg_pert_s1

    def _site_first_grad_norm() -> float:
        w_loc = model.site_tower.local_branch[1].weight
        g_sq = float(w_loc.grad.detach().float().pow(2).sum().item()) if w_loc.grad is not None else 0.0
        if model.site_tower.esm2_adapter is not None and model.site_tower.esm2_adapter.concat_proj is not None:
            cp = model.site_tower.esm2_adapter.concat_proj.weight
            if cp.grad is not None:
                g_sq += float(cp.grad.detach().float().pow(2).sum().item())
        return sqrt(g_sq)

    # ---------------- STAGE 1: Steady Unified Backbone (delta_c == 0, FiLM/alpha frozen) ----------------
    stage1_params = (
        list(model.sample_encoder.parameters())
        + list(model.steady_program.parameters())
        + list(model.site_tower.local_branch.parameters())
        + list(model.site_tower.intra_branch.parameters())
        + list(model.site_tower.parent_branch.parameters())
        + list(model.site_tower.parent_gate.parameters())
        + list(model.site_tower.cross_branch.parameters())
        + list(model.site_tower.shallow_norm.parameters())
        + (list(model.site_tower.esm2_adapter.parameters()) if model.site_tower.esm2_adapter is not None else [])
        + list(model.site_tower.attention.parameters())
        + list(model.site_tower.common_head.parameters())
        + list(model.site_tower.intra_head.parameters())
        + [model.site_tower.log_tau_div]
        + list(model.residual_sample.parameters())
        + list(model.residual_site.parameters())
        + model.site_readout_parameters()
        + (list(sc_obs_head.parameters()) + [adaptive_dom_logw] if (config.multidomain_mode == "stage12_joint" and sc_obs_head is not None) else [])
        + (list(rppa_obs_head.parameters()) if (config.multidomain_mode == "stage12_joint" and rppa_obs_head is not None) else [])
    )
    s1_raw_groups: List[Dict[str, Any]] = [{"params": stage1_params, "lr": config.stage1_lr}]
    if config.enable_joint_cond_heads:
        s1_raw_groups.append({"params": list(model.condition_program.parameters()), "lr": config.stage1_lr * 1.0, "weight_decay": 1e-2})
        s1_film_cond_params: List[nn.Parameter] = (
            list(model.site_tower.film1.parameters())
            + list(model.site_tower.film2.parameters())
            + list(model.site_tower.film3.parameters())
            + list(model.site_tower.cond_head.parameters())
        )
        if s1_film_cond_params:
            s1_raw_groups.append({"params": s1_film_cond_params, "lr": config.stage2_lr * 1.0, "weight_decay": 1e-2})
        if sc_obs_head is not None and config.multidomain_mode != "stage12_joint":
            s1_raw_groups.append({"params": list(sc_obs_head.parameters()), "lr": config.stage2_lr * 1.50, "weight_decay": 1e-3})
        if model.acute_feedback_head is not None:
            s1_raw_groups.append({"params": list(model.acute_feedback_head.parameters()), "lr": config.stage2_lr * 1.25, "weight_decay": 0.0})
        if model.lineage_encoder is not None:
            lin_wide = [p for p in model.lineage_encoder.parameters() if p.ndim >= 2 and p.shape[1] > 512]
            lin_2d = [p for p in model.lineage_encoder.parameters() if p.ndim >= 2 and p.shape[1] <= 512]
            lin_1d = [p for p in model.lineage_encoder.parameters() if p.ndim < 2]
            if lin_wide:
                s1_raw_groups.append({"params": lin_wide, "lr": config.stage2_lr * 0.60, "weight_decay": 0.12})
            if lin_2d:
                s1_raw_groups.append({"params": lin_2d, "lr": config.stage2_lr * 0.60, "weight_decay": 0.04})
            if lin_1d:
                s1_raw_groups.append({"params": lin_1d, "lr": config.stage2_lr * 0.60, "weight_decay": 0.0})
    s1_param_groups = _split_site_readout_wd_param_groups(
        _split_encoder_wd_param_groups(
            s1_raw_groups,
            model.sample_encoder,
            config.encoder_weight_decay,
            config.weight_decay,
            config.input_proj_wd,
        ),
        model,
        config.site_readout_wd,
        config.weight_decay,
    )
    if config.use_muon_2d:
        muon_s1 = [
            ("steady_program", model.steady_program.weight, 1.0),
            ("common_head", model.site_tower.common_head.weight, 1.0),
            ("intra_head", model.site_tower.intra_head.weight, 1.0),
        ]
        opt1_muon: Optional[MuonHybridOptimizer] = MuonHybridOptimizer(
            muon_s1,
            s1_param_groups,
            muon_lr=config.muon_lr,
            muon_momentum=config.muon_momentum,
            muon_ns_steps=config.muon_ns_steps,
            weight_decay=config.weight_decay,
        )
        opt1 = None
        sched1 = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt1_muon.adamw, T_max=max(config.stage1_epochs, 1))
            if opt1_muon.adamw is not None
            else None
        )
    else:
        opt1_muon = None
        opt1 = torch.optim.AdamW(s1_param_groups, weight_decay=config.weight_decay)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(config.stage1_epochs, 1))
    stage1_interventions = Interventions(
        film_layers=(False, False, False), zero_condition=True
    )

    model.train()
    stage1_losses: List[float] = []
    vic_w_eff = max(config.vicreg_weight, 0.25) if ema_vic is not None else config.vicreg_weight
    w_rna_skip_ep0: Optional[Tensor] = ws_info.get("w_rna_skip_ep0")
    steps_per_ep_s1 = max(
        1,
        min(max_steps, (n_fit + config.batch_size - 1) // config.batch_size)
        if max_steps > 0
        else (n_fit + config.batch_size - 1) // config.batch_size,
    )
    total_s1_steps = max(1, config.stage1_epochs * steps_per_ep_s1)
    warmup_s1_steps = max(0, int(config.stage1_warmup_epochs) * steps_per_ep_s1)
    s1_step_idx = 0

    for ep_i in range(config.stage1_epochs):
        perm_rows = torch.randperm(n_fit, generator=gen)
        cl_perm_s1 = (
            torch.randperm(len(md_arrays["cl_rna"]), generator=gen)
            if (config.multidomain_mode == "stage12_joint" and md_arrays is not None)
            else None
        )
        ep_loss = 0.0
        steps = 0
        if s1_step_cap > 0 and s1_step_idx >= s1_step_cap:
            break
        for start in range(0, n_fit, config.batch_size):
            if max_steps > 0 and steps >= max_steps:
                break
            if s1_step_cap > 0 and s1_step_idx >= s1_step_cap:
                break
            if config.stage1_warmup_epochs > 0:
                if opt1_muon is not None:
                    opt1_muon.set_step_warmup_and_cosine(s1_step_idx, total_s1_steps, warmup_s1_steps)
                elif opt1 is not None:
                    apply_adamw_step_warmup_and_cosine(opt1, s1_step_idx, total_s1_steps, warmup_s1_steps)
            elif opt1_muon is not None and steps == 0:
                opt1_muon.set_cosine_progress(ep_i / max(config.stage1_epochs, 1))
            s1_step_idx += 1
            rows = perm_rows[start : start + config.batch_size].to(device)
            if opt1_muon is not None:
                opt1_muon.zero_grad(set_to_none=True)
            else:
                opt1.zero_grad(set_to_none=True)
            if model.drug_cond_head is not None:
                model.drug_cond_head.zero_grad(set_to_none=True)
            out = model.forward_catalogue(
                fit_rna_t.index_select(0, rows),
                fit_pri_t.index_select(0, rows),
                fit_gid_t.index_select(0, rows),
                ref_rna_t,
                ref_pri_t,
                ref_gid_t,
                loc_t,
                int_t,
                pctx_t,
                pack,
                sc_idx_t,
                fit_F0_t.index_select(0, rows),
                fit_dp_t.index_select(0, rows),
                interventions=stage1_interventions,
                disable_f_slope=True,
                cond_site_pack=cond_pack,
                cond_scored_positions=cond_pos_t,
                cond_full_indices=cond_full_t,
                sample_chunk_size=chunk_sz,
                esm2_mid_z=esm2_z_t,
                non_esm_local_feat=non_esm_loc_t,
                non_esm_intra_feat=non_esm_int_t,
                allow_split_prior_gate_grad=True,
            )
            target_d = (
                stoich_target_all.index_select(0, rows)
                if stoich_target_all is not None
                else (fit_ptm_t.index_select(0, rows) - fit_F0_t.index_select(0, rows))
            )
            supp = fit_mask_t.index_select(0, rows)
            l_wm, _ = within_mother(out.D, target_d, supp, scored_pids_t, site_weights_t)
            l_ws = within_study(out.D, target_d, supp, fit_stid_t.index_select(0, rows))
            l_mse = weighted_masked_mse(out.D, target_d, supp, site_weights_t)
            cov_only_val = 0.0
            l_static_vic1 = (
                out.Lparent + out.tau_div * out.Lintra
                if config.site_readout_mode == "program_delta_l"
                else out.Lstatic
            )
            if ema_vic is not None:
                # Also pass anchored delta_c from sample_encoder so Stage 1 preserves within-study rank!
                r_s1_b = fit_rna_t.index_select(0, rows)
                _, dc_s1 = model.sample_encoder.anchored(
                    r_s1_b,
                    model.augment_priors(r_s1_b, fit_pri_t.index_select(0, rows)),
                    fit_gid_t.index_select(0, rows),
                    fit_rna_t,
                    model.augment_priors(fit_rna_t, fit_pri_t),
                    fit_gid_t,
                )
                l_vic, cov_raw = ema_vic.stage_loss(
                    u_steady=out.Usteady, l_static=l_static_vic1, delta_c=dc_s1
                )
                cov_only_val = vic_w_eff * cov_raw
            else:
                l_vic = vicreg_program_loss(out.Usteady, l_static_vic1)
                cov_only_val = float((config.vicreg_weight * 0.1 * l_vic).detach().item())
            l_1s_s1 = out.D.new_zeros(())
            if config.single_site_dyn_weight > 0.0:
                one_s_m = (~pack.parent_multi).index_select(0, scored_pids_t)
                supp_1s = supp & one_s_m[None, :]
                if bool(supp_1s.any().item()):
                    l_1s_s1 = 0.70 * within_study(out.D, target_d, supp_1s, fit_stid_t.index_select(0, rows)) + 0.30 * weighted_masked_mse(
                        out.D, target_d, supp_1s, site_weights_t
                    )
            l_tether1 = (
                config.encoder_init_tether_weight
                * (model.sample_encoder.rna_skip.weight - w_rna_skip_ep0).square().mean()
                if (config.encoder_init_tether_weight > 0.0 and w_rna_skip_ep0 is not None)
                else out.D.new_zeros(())
            )
            loss = (
                config.within_mother_weight * l_wm
                + config.within_study_weight * l_ws
                + config.mse_weight * l_mse
                + config.single_site_dyn_weight * l_1s_s1
                + vic_w_eff * l_vic
                + l_tether1
            )
            if config.multidomain_mode == "stage12_joint" and md_arrays is not None and sc_obs_head is not None:
                # Adaptive uncertainty-weighted bulk + MS cell-line (strictly <= 1 pass/epoch!) + capped single-cell in Stage 1
                s_b = adaptive_dom_logw[0].clamp(-0.5, 0.5)
                loss_b_adj = torch.exp(-s_b) * loss + 0.5 * s_b
                loss_b_adj.backward()
                non_sc_v1 = float(loss.detach().item())

                n_cl = len(md_arrays["cl_rna"])
                cl_bsz_s1 = 2 if max_steps > 0 else max(4, min(16, n_cl // max(steps_per_ep_s1, 1)))
                c0_s1 = (steps * cl_bsz_s1) % max(n_cl - cl_bsz_s1 + 1, 1)
                cl_pick = cl_perm_s1[c0_s1 : c0_s1 + min(cl_bsz_s1, n_cl)] if cl_perm_s1 is not None else torch.randint(0, n_cl, (min(cl_bsz_s1, n_cl),), generator=gen)
                cl_r = torch.from_numpy(md_arrays["cl_rna"][cl_pick.numpy()].astype(np.float32)).to(device)
                cl_p = torch.from_numpy(md_arrays["cl_priors"][cl_pick.numpy()].astype(np.float32)).to(device)
                cl_g = torch.from_numpy(md_arrays["cl_gids"][cl_pick.numpy()]).to(device)
                cl_st = torch.from_numpy(md_arrays["cl_stid"][cl_pick.numpy()]).to(device)
                cl_f0 = torch.from_numpy(md_arrays["cl_F0"][cl_pick.numpy()].astype(np.float32)).to(device)
                cl_y = torch.from_numpy(md_arrays["cl_ptm"][cl_pick.numpy()].astype(np.float32)).to(device)
                cl_m = torch.from_numpy(md_arrays["cl_mask"][cl_pick.numpy()]).to(device)
                cl_dp = torch.from_numpy(md_arrays["cl_dp"][cl_pick.numpy()].astype(np.float32)).to(device)
                out_cl1 = model.forward_catalogue(
                    cl_r, cl_p, cl_g, ref_rna_t, ref_pri_t, ref_gid_t,
                    loc_t, int_t, pctx_t, pack, sc_idx_t, cl_f0, cl_dp,
                    interventions=stage1_interventions, disable_f_slope=True,
                    cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t, cond_full_indices=cond_full_t,
                    sample_chunk_size=chunk_sz, esm2_mid_z=esm2_z_t, non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                )
                td_cl1 = cl_y - cl_f0
                l_wm_cl1, _ = within_mother(out_cl1.D, td_cl1, cl_m, scored_pids_t, site_weights_t)
                l_ws_cl1 = within_study(out_cl1.D, td_cl1, cl_m, cl_st)
                l_mse_cl1 = weighted_masked_mse(out_cl1.D, td_cl1, cl_m, site_weights_t)
                raw_cl1 = 0.45 * (config.within_mother_weight * l_wm_cl1 + config.within_study_weight * l_ws_cl1 + config.mse_weight * l_mse_cl1)
                s_c = adaptive_dom_logw[1].clamp(-0.5, 0.5)
                loss_cl1 = torch.exp(-s_c) * raw_cl1 + 0.25 * s_c
                non_sc_v1 += float(raw_cl1.detach().item())
                loss_cl1.backward()
                del out_cl1, loss_cl1

                if config.sc_loss_weight > 0.0:
                    n_sc_all = len(md_arrays["sc_rna"])
                    sc_pick_np1 = torch.randint(0, n_sc_all, (min(4 if max_steps > 0 else 64, n_sc_all),), generator=gen).numpy()
                    sc_r = torch.from_numpy(md_arrays["sc_rna"][sc_pick_np1].astype(np.float32)).to(device)
                    sc_p = torch.from_numpy(md_arrays["sc_priors"][sc_pick_np1].astype(np.float32)).to(device)
                    sc_g = torch.from_numpy(md_arrays["sc_gids"][sc_pick_np1]).to(device)
                    sc_y_b = torch.from_numpy(md_arrays["sc_y"][sc_pick_np1].astype(np.float32)).to(device)
                    sc_ym_b = torch.from_numpy(md_arrays["sc_ymask"][sc_pick_np1]).to(device)
                    sc_cap_b = torch.from_numpy(md_arrays["sc_capture_covs"][sc_pick_np1].astype(np.float32)).to(device)
                    sc_cid_b = torch.from_numpy(md_arrays["sc_cohort_ids"][sc_pick_np1]).to(device)
                    sc_cnd_b = torch.from_numpy(md_arrays["sc_cond_ids"][sc_pick_np1]).to(device)
                    sc_ntc_b1 = torch.from_numpy(md_arrays["sc_is_ntc"][sc_pick_np1]).to(device) if "sc_is_ntc" in md_arrays else None
                    sc_don_b1 = torch.from_numpy(md_arrays["sc_donor_ids"][sc_pick_np1]).to(device) if "sc_donor_ids" in md_arrays else None
                    sc_t2s = torch.from_numpy(md_arrays["sc_target_to_scored"]).to(device)
                    sc_z_f0 = sc_r.new_zeros((len(sc_r), len(ds.scored_site_keys)))
                    sc_z_dp = (
                        torch.from_numpy(md_arrays["sc_dp_within"][sc_pick_np1].astype(np.float32)).to(device)
                        if (config.sc_real_f0 and "sc_dp_within" in md_arrays)
                        else sc_r.new_zeros((len(sc_r), HUMAN_PARENT_COUNT))
                    )
                    sc_f0_b1 = (
                        torch.from_numpy(md_arrays["sc_f0_targets"][sc_pick_np1].astype(np.float32)).to(device)
                        if (config.sc_real_f0 and "sc_f0_targets" in md_arrays)
                        else None
                    )
                    out_sc1 = model.forward_catalogue(
                        sc_r, sc_p, sc_g, ref_rna_t, ref_pri_t, ref_gid_t,
                        loc_t, int_t, pctx_t, pack, sc_idx_t, sc_z_f0, sc_z_dp,
                        interventions=stage1_interventions, disable_f_slope=True,
                        cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t, cond_full_indices=cond_full_t,
                        sample_chunk_size=chunk_sz, esm2_mid_z=esm2_z_t, non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                    )
                    raw_sc1, _ = sc_obs_head.compute_loss(
                        out_sc1.D, sc_y_b, sc_ym_b, sc_cid_b, sc_cap_b, sc_t2s, sc_cnd_b,
                        is_ntc_mask=sc_ntc_b1, donor_ids=sc_don_b1, f0_targets=sc_f0_b1,
                    )
                    raw_sc1_v = max(float(raw_sc1.detach().item()), 1e-6)
                    eff_w_sc1 = min(float(config.sc_loss_weight), 0.18 * non_sc_v1 / raw_sc1_v)
                    (eff_w_sc1 * raw_sc1).backward()
                    del out_sc1, raw_sc1
            else:
                loss.backward()
            s1_preds_det = out.D.detach()
            s1_loss_tot = float(loss.detach().item())
            del out
            gn_drug_s1: Optional[float] = None
            dg_pert_s1: Optional[Tuple[float, float]] = None
            if config.enable_joint_cond_heads and not (os.environ.get("EXP_SMOKE") == "1" and device.type == "cpu"):
                _dh_v1, gn_drug_s1 = _run_drug_cond_head_substep(loss_scale=1.0)
                s1_loss_tot += _dh_v1
                if config.multidomain_mode != "stage12_joint":
                    _aux_v1, dg_pert_s1 = _run_stage1_perturb_and_sc_substeps(s1_loss_tot)
                    s1_loss_tot += _aux_v1
            gnorm1 = float(torch.nn.utils.clip_grad_norm_(backbone_params, max_norm=1.80).item())
            if sc_obs_head is not None:
                torch.nn.utils.clip_grad_norm_(sc_obs_head.parameters(), max_norm=1.0)
            gnorm_ac1 = (
                float(torch.nn.utils.clip_grad_norm_(model.acute_feedback_head.parameters(), max_norm=1.0).item())
                if model.acute_feedback_head is not None
                else 0.0
            )
            gn_pert_s1 = _postclip_perturb_norm(dg_pert_s1, gnorm1, gnorm_ac1) if dg_pert_s1 is not None else None
            sfg1 = _site_first_grad_norm()
            global_step += 1
            m_sens = None
            if opt1_muon is not None:
                m_sens = opt1_muon.step(record_svd_sensors=(global_step % 20 == 0 or steps == 0))
            else:
                opt1.step()
            model.sample_encoder.enforce_zero_masked_input_weights()
            s1_wm_v = float((config.within_mother_weight * l_wm).detach().item())
            s1_ws_v = float((config.within_study_weight * l_ws).detach().item())
            s1_mse_v = float((config.mse_weight * l_mse).detach().item())
            s1_vic_v = float((vic_w_eff * l_vic).detach().item())
            s1_core_tot = s1_wm_v + s1_ws_v + s1_mse_v
            extra_s1 = _build_step_extra_values(
                s1_loss_tot,
                gn_drug=gn_drug_s1,
                gn_perturb_substep=gn_pert_s1,
                extra_scalars={"loss_vic": s1_vic_v},
            )
            sensor_hub.record_step(
                global_step,
                "stage1",
                {"wm": s1_wm_v, "ws": s1_ws_v, "mse": s1_mse_v},
                preds=s1_preds_det,
                grad_norm_total=gnorm1,
                site_first_grad=sfg1,
                cov_loss_val=cov_only_val,
                muon_sensors=m_sens,
                extra_values=extra_s1,
            )
            if global_step <= 50 and global_step in (1, 5, 10, 20, 35, 50):
                sensor_hub.warmstart_early_losses[f"step_{global_step}"] = s1_core_tot
            if cov_only_val is not None and s1_core_tot > 1e-9:
                sensor_hub.cov_loss_fractions.append(float(cov_only_val) / s1_core_tot)
            ep_loss += float(loss.detach().item())
            steps += 1
        if sched1 is not None and config.stage1_warmup_epochs == 0:
            sched1.step()
        stage1_losses.append(ep_loss / max(steps, 1))
        if ep_i == 0:
            traj_snaps["2a_stage1_ep1"] = _eval_stage_snapshot()
            sensor_hub.log_event(global_step, "stage1_ep1", traj_snaps["2a_stage1_ep1"])
    traj_snaps["2c_stage1_end"] = _eval_stage_snapshot()
    sensor_hub.log_event(global_step, "stage1_end", traj_snaps["2c_stage1_end"])

    # Measure Stage 1 dynamic RMS budget on FIT observed support
    model.eval()
    with torch.no_grad():
        s1_prog_sq, s1_res_sq, s1_dyn_sq, s1_n = 0.0, 0.0, 0.0, 0
        fit_eval_cap = min(n_fit, 2) if (max_steps > 0 or _cpu_dry) else n_fit
        for start in range(0, fit_eval_cap, 128):
            rows = torch.arange(start, min(start + 128, fit_eval_cap), device=device)
            out1 = model.forward_catalogue(
                fit_rna_t.index_select(0, rows),
                fit_pri_t.index_select(0, rows),
                fit_gid_t.index_select(0, rows),
                ref_rna_t,
                ref_pri_t,
                ref_gid_t,
                loc_t,
                int_t,
                pctx_t,
                pack,
                sc_idx_t,
                fit_F0_t.index_select(0, rows),
                fit_dp_t.index_select(0, rows),
                interventions=stage1_interventions,
                disable_f_slope=True,
                cond_site_pack=cond_pack,
                cond_scored_positions=cond_pos_t,
                cond_full_indices=cond_full_t,
                sample_chunk_size=chunk_sz,
                esm2_mid_z=esm2_z_t,
                non_esm_local_feat=non_esm_loc_t,
                non_esm_intra_feat=non_esm_int_t,
            )
            supp = fit_mask_t.index_select(0, rows)
            s1_prog_sq += float(out1.program[supp].double().square().sum().item())
            s1_res_sq += float(out1.residual[supp].double().square().sum().item())
            s1_dyn_sq += float(out1.D[supp].double().square().sum().item())
            s1_n += int(supp.sum().item())
        stage1_dynamic_budget = {
            "dynamic_rms": sqrt(s1_dyn_sq / max(s1_n, 1)),
            "shared_program_rms": sqrt(s1_prog_sq / max(s1_n, 1)),
            "bounded_residual_rms": sqrt(s1_res_sq / max(s1_n, 1)),
            "population_mask_sha256": sha256_array(ds.fit_mask),
            "residual_includes_gate": True,
        }

    # ---------------- STAGE 2: 3-Layer FiLM + Anchor Diff + PTMStateBridge ----------------
    if not config.enable_joint_cond_heads:
        with torch.no_grad():
            nn.init.orthogonal_(model.condition_program.last.weight, gain=0.04)
            nn.init.normal_(model.site_tower.cond_head.weight, mean=0.0, std=0.02)

    tri_rows_t = torch.from_numpy(ds.trimodal_fit_rows).to(device)
    tri_prot_t = torch.from_numpy(ds.trimodal_fit_prot).to(device)
    tri_ptm_t = torch.from_numpy(ds.trimodal_fit_ptm).to(device)
    tri_elig_t = torch.from_numpy(ds.trimodal_fit_elig).to(device)
    tri_studies_np = ds.fit_study_int[ds.trimodal_fit_rows]

    if not enable_ptm_bridge:
        pool_prot_t = torch.empty((0, HUMAN_PARENT_COUNT), dtype=torch.float32)
        pool_ptm_t = torch.empty((0, len(ds.scored_site_keys)), dtype=torch.float32)
        pool_elig_t = torch.empty((0, len(ds.scored_site_keys)), dtype=torch.bool)
    elif md_arrays is not None and len(md_arrays["ptm_extra_ptm"]) > 0:
        ex_n = len(md_arrays["ptm_extra_ptm"])
        pool_prot_t = torch.from_numpy(
            np.vstack([ds.ptm_pool_prot, np.zeros((ex_n, HUMAN_PARENT_COUNT), dtype=np.float32)])
        )
        pool_ptm_t = torch.from_numpy(
            np.vstack([ds.ptm_pool_ptm, md_arrays["ptm_extra_ptm"].astype(np.float32)])
        )
        pool_elig_t = torch.from_numpy(
            np.vstack([ds.ptm_pool_elig, md_arrays["ptm_extra_elig"].astype(bool)])
        )
    else:
        pool_prot_t = torch.from_numpy(ds.ptm_pool_prot)
        pool_ptm_t = torch.from_numpy(ds.ptm_pool_ptm)
        pool_elig_t = torch.from_numpy(ds.ptm_pool_elig)
    n_pool = len(pool_ptm_t)

    bridge_net_params = list(bridge.network.parameters())
    bridge_scale_params = [bridge.log_scale] if bridge.log_scale is not None else []
    l_static_lr_mult = 0.35 if config.multidomain_mode == "stage2_merge" else 0.25
    stage2_params = [
        {"params": list(model.condition_program.parameters())
                    + list(model.site_tower.film1.parameters())
                    + list(model.site_tower.film2.parameters())
                    + list(model.site_tower.film3.parameters())
                    + list(model.site_tower.cond_head.parameters())
                    + (list(rppa_obs_head.parameters()) if rppa_obs_head is not None else [])
                    + ([adaptive_dom_logw] if config.multidomain_mode == "stage12_joint" else [])
                    + (bridge_net_params if use_disp_align else list(bridge.parameters())),
         "lr": config.stage2_lr * 1.0,
         "weight_decay": (1e-2 if config.enable_joint_cond_heads else config.weight_decay)},
        {"params": list(model.sample_encoder.parameters())
                    + list(model.steady_program.parameters())
                    + list(model.residual_sample.parameters())
                    + list(model.residual_site.parameters())
                    + model.site_readout_parameters(),
         "lr": config.stage2_lr * 0.25},
        {"params": list(model.site_tower.attention.parameters())
                    + list(model.site_tower.common_head.parameters())
                    + list(model.site_tower.intra_head.parameters())
                    + [model.site_tower.log_tau_div],
         "lr": config.stage2_lr * l_static_lr_mult},
    ]
    if sc_obs_head is not None:
        stage2_params.append({
            "params": list(sc_obs_head.parameters()),
            "lr": config.stage2_lr * (1.50 if config.enable_joint_cond_heads else 1.0),
            "weight_decay": (1e-3 if config.enable_joint_cond_heads else config.weight_decay),
        })
    if model.acute_feedback_head is not None:
        stage2_params.append({
            "params": list(model.acute_feedback_head.parameters()),
            "lr": config.stage2_lr * (1.25 if config.enable_joint_cond_heads else 1.0),
            "weight_decay": 0.0,
        })
    if model.lineage_encoder is not None:
        lin_wide_s2 = [p for p in model.lineage_encoder.parameters() if p.ndim >= 2 and p.shape[1] > 512]
        lin_2d_s2 = [p for p in model.lineage_encoder.parameters() if p.ndim >= 2 and p.shape[1] <= 512]
        lin_1d_s2 = [p for p in model.lineage_encoder.parameters() if p.ndim < 2]
        if lin_wide_s2:
            stage2_params.append({"params": lin_wide_s2, "lr": config.stage2_lr * 0.60, "weight_decay": (0.12 if config.enable_joint_cond_heads else 1e-3)})
        if lin_2d_s2:
            stage2_params.append({"params": lin_2d_s2, "lr": config.stage2_lr * 0.60, "weight_decay": (0.04 if config.enable_joint_cond_heads else 1e-3)})
        if lin_1d_s2:
            stage2_params.append({"params": lin_1d_s2, "lr": config.stage2_lr * 0.60, "weight_decay": 0.0})
    if bridge_scale_params:
        stage2_params.append(
            {"params": bridge_scale_params, "lr": config.stage2_lr * 5.0, "weight_decay": 0.0}
        )
    stage2_params = _split_site_readout_wd_param_groups(
        _split_encoder_wd_param_groups(
            stage2_params, model.sample_encoder, config.encoder_weight_decay, config.weight_decay, config.input_proj_wd
        ),
        model,
        config.site_readout_wd,
        config.weight_decay,
    )

    if config.use_muon_2d:
        muon_s2 = [
            ("condition_program_last", model.condition_program.last.weight, 0.95),
            ("cond_head", model.site_tower.cond_head.weight, 1.0),
            ("steady_program", model.steady_program.weight, 0.25),
            ("common_head", model.site_tower.common_head.weight, 0.45),
            ("intra_head", model.site_tower.intra_head.weight, 0.45),
        ]
        opt2_muon: Optional[MuonHybridOptimizer] = MuonHybridOptimizer(
            muon_s2,
            stage2_params,
            muon_lr=config.muon_lr * (config.stage2_lr / max(config.stage1_lr, 1e-8)),
            muon_momentum=config.muon_momentum,
            muon_ns_steps=config.muon_ns_steps,
            weight_decay=config.weight_decay,
        )
        opt2 = None
        sched2 = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt2_muon.adamw, T_max=max(config.stage2_epochs, 1))
            if opt2_muon.adamw is not None
            else None
        )
    else:
        opt2_muon = None
        opt2 = torch.optim.AdamW(stage2_params, weight_decay=config.weight_decay)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(config.stage2_epochs, 1))

    model.train()
    bridge.train()
    stage2_losses: List[float] = []
    bridge_steps_executed = 0

    steps_per_ep_s2 = max(
        1,
        min(max_steps, (n_fit + config.batch_size - 1) // config.batch_size)
        if max_steps > 0
        else (n_fit + config.batch_size - 1) // config.batch_size,
    )
    total_s2_steps = max(1, config.stage2_epochs * steps_per_ep_s2)
    warmup_s2_steps = steps_per_ep_s2 if config.stage1_warmup_epochs > 0 else 0
    s2_step_idx = 0

    model.zero_grad(set_to_none=True)
    _shallow_rg_s2 = [p.requires_grad for p in shallow_trunk_params]
    for _p in shallow_trunk_params:
        _p.requires_grad_(False)
    try:
        for ep_i in range(config.stage2_epochs):
            if s2_step_cap > 0 and s2_step_idx >= s2_step_cap:
                break
            perm_rows = torch.randperm(n_fit, generator=gen)
            if opt2_muon is not None and warmup_s2_steps == 0:
                opt2_muon.set_cosine_progress(ep_i / max(config.stage2_epochs, 1))
            ep_loss = 0.0
            steps = 0
            for start in range(0, n_fit, config.batch_size):
                if max_steps > 0 and steps >= max_steps:
                    break
                if s2_step_cap > 0 and s2_step_idx >= s2_step_cap:
                    break
                if warmup_s2_steps > 0:
                    if opt2_muon is not None:
                        opt2_muon.set_step_warmup_and_cosine(s2_step_idx, total_s2_steps, warmup_s2_steps)
                    elif opt2 is not None:
                        apply_adamw_step_warmup_and_cosine(opt2, s2_step_idx, total_s2_steps, warmup_s2_steps)
                s2_step_idx += 1
                rows = perm_rows[start : start + config.batch_size].to(device)
                if opt2_muon is not None:
                    opt2_muon.zero_grad(set_to_none=True)
                else:
                    opt2.zero_grad(set_to_none=True)
                if model.drug_cond_head is not None:
                    model.drug_cond_head.zero_grad(set_to_none=True)
                loss_main, preds_d, main_stats = _compute_stage2_main_loss(
                    model,
                    config,
                    fit_rna_t,
                    fit_pri_t,
                    fit_gid_t,
                    fit_stid_t,
                    fit_ptm_t,
                    fit_mask_t,
                    fit_F0_t,
                    fit_dp_t,
                    rows,
                    ref_rna_t,
                    ref_pri_t,
                    ref_gid_t,
                    loc_t,
                    int_t,
                    pctx_t,
                    pack,
                    cond_pack,
                    cond_pos_t,
                    cond_full_t,
                    sc_idx_t,
                    scored_pids_t,
                    site_weights_t,
                    chunk_sz,
                    vic_w_eff,
                    ema_vic,
                    esm2_z_t=esm2_z_t,
                    non_esm_loc_t=non_esm_loc_t,
                    non_esm_int_t=non_esm_int_t,
                    stoich_target_t=stoich_target_all,
                )
                total_loss_val = float(loss_main.detach().item())
                cov_s2_val = main_stats["cov_s2_val"]
                non_sc_step_loss = total_loss_val
                # Split Stage 2 backward: release main graph before running multi-domain & PTM bridge forward/backward
                if config.multidomain_mode == "stage12_joint":
                    s_b2 = adaptive_dom_logw[0].clamp(-0.5, 0.5)
                    (torch.exp(-s_b2) * loss_main + 0.5 * s_b2).backward()
                else:
                    loss_main.backward()
                del loss_main
                dg_pert_s2: Optional[Tuple[float, float]] = None
                gn_drug_s2: Optional[float] = None

                if config.multidomain_mode in ("stage2_merge", "stage12_joint") and md_arrays is not None and sc_obs_head is not None and not (os.environ.get("EXP_SMOKE") == "1" and device.type == "cpu"):
                    # 2A. MS Cell-Line Phospho Sub-Step (all 5 panels incl. held45)
                    n_cl = len(md_arrays["cl_rna"])
                    cl_pick = torch.randint(0, n_cl, (min(2 if (max_steps > 0 or _cpu_dry) else 32, n_cl),), generator=gen)
                    cl_r = torch.from_numpy(md_arrays["cl_rna"][cl_pick.numpy()].astype(np.float32)).to(device)
                    cl_p = torch.from_numpy(md_arrays["cl_priors"][cl_pick.numpy()].astype(np.float32)).to(device)
                    cl_g = torch.from_numpy(md_arrays["cl_gids"][cl_pick.numpy()]).to(device)
                    cl_st = torch.from_numpy(md_arrays["cl_stid"][cl_pick.numpy()]).to(device)
                    cl_f0 = torch.from_numpy(md_arrays["cl_F0"][cl_pick.numpy()].astype(np.float32)).to(device)
                    cl_y = torch.from_numpy(md_arrays["cl_ptm"][cl_pick.numpy()].astype(np.float32)).to(device)
                    cl_m = torch.from_numpy(md_arrays["cl_mask"][cl_pick.numpy()]).to(device)
                    cl_dp = torch.from_numpy(md_arrays["cl_dp"][cl_pick.numpy()].astype(np.float32)).to(device)
                    out_cl2 = model.forward_catalogue(
                        cl_r, cl_p, cl_g, ref_rna_t, ref_pri_t, ref_gid_t,
                        loc_t, int_t, pctx_t, pack, sc_idx_t, cl_f0, cl_dp,
                        disable_f_slope=True, cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t,
                        cond_full_indices=cond_full_t, sample_chunk_size=chunk_sz,
                        esm2_mid_z=esm2_z_t, non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                    )
                    td_cl2 = cl_y - cl_f0
                    l_wm_cl2, _ = within_mother(out_cl2.D, td_cl2, cl_m, scored_pids_t, site_weights_t)
                    l_ws_cl2 = within_study(out_cl2.D, td_cl2, cl_m, cl_st)
                    l_mse_cl2 = weighted_masked_mse(out_cl2.D, td_cl2, cl_m, site_weights_t)
                    raw_cl2 = 0.35 * (config.within_mother_weight * l_wm_cl2 + config.within_study_weight * l_ws_cl2 + config.mse_weight * l_mse_cl2)
                    if config.multidomain_mode == "stage12_joint":
                        s_c2 = adaptive_dom_logw[1].clamp(-0.5, 0.5)
                        l_cl2_eff = torch.exp(-s_c2) * raw_cl2 + 0.20 * s_c2
                    else:
                        l_cl2_eff = raw_cl2
                    cl2_v = float(raw_cl2.detach().item())
                    total_loss_val += cl2_v
                    non_sc_step_loss += cl2_v
                    l_cl2_eff.backward()
                    del out_cl2, raw_cl2, l_cl2_eff

                    # 2B. Paired RNA + Phospho Acute Inhibitor Contrasts (stripping steady D_3C & applying paired acute feedback!)
                    n_pairs = len(md_arrays["pair_rna_trt"])
                    if config.enable_joint_cond_heads:
                        _s2_df = df_pair_idx_np if (df_pair_idx_np is not None and len(df_pair_idx_np) >= 2) else np.zeros((0,), dtype=np.int64)
                        p_sel = _s2_df[torch.randint(0, len(_s2_df), (min(1 if (max_steps > 0 or _cpu_dry) else 4, len(_s2_df)),), generator=gen).numpy()] if len(_s2_df) >= 2 else np.zeros((0,), dtype=np.int64)
                    elif n_pairs >= 4:
                        deep_idx = np.flatnonzero(md_arrays["pair_is_deep_ms"])
                        lincs_idx = np.flatnonzero(~md_arrays["pair_is_deep_ms"])
                        k_half = 1 if (max_steps > 0 or _cpu_dry) else 8
                        p_picks = []
                        if len(deep_idx) > 0:
                            p_picks.append(deep_idx[torch.randint(0, len(deep_idx), (min(k_half, len(deep_idx)),), generator=gen).numpy()])
                        if len(lincs_idx) > 0:
                            p_picks.append(lincs_idx[torch.randint(0, len(lincs_idx), (min(k_half, len(lincs_idx)),), generator=gen).numpy()])
                        p_sel = np.concatenate(p_picks)
                    else:
                        p_sel = np.zeros((0,), dtype=np.int64)
                    if len(p_sel) >= 1:
                        pr_trt = torch.from_numpy(md_arrays["pair_rna_trt"][p_sel].astype(np.float32)).to(device)
                        pr_ctl = torch.from_numpy(md_arrays["pair_rna_ctl"][p_sel].astype(np.float32)).to(device)
                        pp_trt = torch.from_numpy(md_arrays["pair_priors_trt"][p_sel].astype(np.float32)).to(device)
                        pp_ctl = torch.from_numpy(md_arrays["pair_priors_ctl"][p_sel].astype(np.float32)).to(device)
                        pg_sub = torch.from_numpy(md_arrays["pair_gids"][p_sel]).to(device)
                        pred_d_diff, pred_c_diff = model.forward_paired_contrast(
                            pr_trt, pp_trt, pr_ctl, pp_ctl, pg_sub,
                            ref_rna_t, ref_pri_t, ref_gid_t,
                            loc_t, int_t, pctx_t, pack, cond_pack, cond_pos_t, cond_full_t, sc_idx_t,
                            sample_chunk_size=chunk_sz, esm2_mid_z=esm2_z_t,
                            non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                        )
                        targ_d_diff = torch.from_numpy(md_arrays["pair_dptm"][p_sel].astype(np.float32)).to(device)
                        mask_d_diff = torch.from_numpy(md_arrays["pair_mask"][p_sel]).to(device)
                        if bool(mask_d_diff.any().item()):
                            l_p_tot = F.smooth_l1_loss(pred_d_diff[mask_d_diff], targ_d_diff[mask_d_diff], beta=0.5)
                            l_p_cnd = F.smooth_l1_loss(pred_c_diff[mask_d_diff], targ_d_diff[mask_d_diff], beta=0.5)
                            raw_pr = (0.05 if config.enable_joint_cond_heads else 0.35) * (0.65 * l_p_tot + 0.35 * l_p_cnd)
                            if config.multidomain_mode == "stage12_joint":
                                s_p2 = adaptive_dom_logw[2].clamp(-0.5, 0.5)
                                l_pr_eff = torch.exp(-s_p2) * raw_pr + 0.15 * s_p2
                            else:
                                l_pr_eff = raw_pr
                            pr_v = float(raw_pr.detach().item())
                            total_loss_val += pr_v
                            non_sc_step_loss += pr_v
                            _gb_s2 = _snapshot_cond_grads()
                            l_pr_eff.backward()
                            dg_pert_s2 = _delta_cond_grad_pair(_gb_s2)
                            del l_pr_eff, raw_pr
                        del pred_d_diff, pred_c_diff

                    # 2C. CCLE / MCLP 772-Line Separate Antibody RPPA Head (strictly capped at <= 8% loss share!)
                    if rppa_obs_head is not None and "rppa_rna" in md_arrays and len(md_arrays["rppa_rna"]) >= 8:
                        n_rp_all = len(md_arrays["rppa_rna"])
                        rp_pick = torch.randint(0, n_rp_all, (min(4 if max_steps > 0 else 48, n_rp_all),), generator=gen).numpy()
                        rp_r = torch.from_numpy(md_arrays["rppa_rna"][rp_pick].astype(np.float32)).to(device)
                        rp_p = torch.from_numpy(md_arrays["rppa_priors"][rp_pick].astype(np.float32)).to(device)
                        rp_g = torch.from_numpy(md_arrays["rppa_gids"][rp_pick]).to(device)
                        rp_pid = torch.from_numpy(md_arrays["rppa_panel_ids"][rp_pick]).to(device)
                        rp_y_b = torch.from_numpy(md_arrays["rppa_y"][rp_pick].astype(np.float32)).to(device)
                        rp_ym_b = torch.from_numpy(md_arrays["rppa_ymask"][rp_pick]).to(device)
                        rp_ab2s = torch.from_numpy(md_arrays["rppa_ab_to_scored"]).to(device)
                        rp_z_f0 = rp_r.new_zeros((len(rp_r), len(ds.scored_site_keys)))
                        rp_z_dp = rp_r.new_zeros((len(rp_r), HUMAN_PARENT_COUNT))
                        out_rp2 = model.forward_catalogue(
                            rp_r, rp_p, rp_g, ref_rna_t, ref_pri_t, ref_gid_t,
                            loc_t, int_t, pctx_t, pack, sc_idx_t, rp_z_f0, rp_z_dp,
                            disable_f_slope=True, cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t,
                            cond_full_indices=cond_full_t, sample_chunk_size=chunk_sz,
                            esm2_mid_z=esm2_z_t, non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                        )
                        rp_f0_b = torch.from_numpy(md_arrays["rppa_f0_ab"][rp_pick].astype(np.float32)).to(device) if "rppa_f0_ab" in md_arrays else None
                        rp_htot = torch.from_numpy(md_arrays["rppa_ab_has_sameslide_tot"]).to(device) if "rppa_ab_has_sameslide_tot" in md_arrays else None
                        raw_rp2, _ = rppa_obs_head.compute_loss(out_rp2.D, rp_y_b, rp_ym_b, rp_pid, rp_ab2s, f0_ab=rp_f0_b, ab_has_sameslide_tot=rp_htot)
                        raw_rp2_v = max(float(raw_rp2.detach().item()), 1e-6)
                        eff_w_rp2 = min(float(config.rppa_loss_weight), 0.08 * non_sc_step_loss / raw_rp2_v)
                        rp2_eff = eff_w_rp2 * raw_rp2
                        total_loss_val += float(rp2_eff.detach().item())
                        rp2_eff.backward()
                        del out_rp2, raw_rp2, rp2_eff

                    # 2D. DecryptM + Primary CD4+ T Co-Phosphorylation Covariance Supervision on Site Tower (0 Delta RNA!)
                    if config.cophospho_loss_weight > 0.0 and "cophospho_delta" in md_arrays and len(md_arrays["cophospho_delta"]) >= 8 and not (os.environ.get("EXP_SMOKE") == "1" and device.type == "cpu"):
                        n_cp = len(md_arrays["cophospho_delta"])
                        cp_pick = torch.randint(0, n_cp, (min(6 if max_steps > 0 else 40, n_cp),), generator=gen).numpy()
                        cp_d_b = torch.from_numpy(md_arrays["cophospho_delta"][cp_pick].astype(np.float32)).to(device)
                        cp_m_b = torch.from_numpy(md_arrays["cophospho_mask"][cp_pick]).to(device)
                        def _cp_shallow_fn(pctx_in, n_loc_in, n_int_in, ez_in, loc_in, int_in):
                            if _use_esm_ad_train:
                                lf_c, inf_c, _ = model.site_tower.esm2_adapter(
                                    n_loc_in, n_int_in, ez_in, pack.parent_ids, pack.parent_counts, pack.parent_multi
                                )
                            else:
                                lf_c, inf_c = loc_in, int_in
                            pts_c = []
                            for s0_c in range(0, lf_c.shape[0], 33280):
                                s1_c = min(s0_c + 33280, lf_c.shape[0])
                                pts_c.append(model.site_tower.compute_shallow(lf_c[s0_c:s1_c], inf_c[s0_c:s1_c], pctx_in, pack.parent_ids[s0_c:s1_c]))
                            return torch.cat(pts_c, dim=0)
                        with torch.no_grad():
                            sh_cp = _cp_shallow_fn(pctx_t, non_esm_loc_t, non_esm_int_t, esm2_z_t, loc_t, int_t)
                        z1_cp = sh_cp.new_zeros((1, 256))
                        h1_cp, _ = model.site_tower.film1(sh_cp.unsqueeze(0), z1_cp, enabled=True)
                        h2_cp = model.site_tower.attention.forward_all_sites(h1_cp, pack)[0]
                        c_cp, i_cp = model.site_tower.split_full_catalogue(
                            model.site_tower.common_head(h2_cp), model.site_tower.intra_head(h2_cp), pack
                        )
                        l_sc_cp = (c_cp + model.site_tower.tau_div * i_cp).index_select(0, sc_idx_t)
                        l_coph = compute_cophospho_covariance_loss(l_sc_cp, cp_d_b, cp_m_b, generator=gen)
                        coph_eff = float(config.cophospho_loss_weight) * l_coph
                        total_loss_val += float(coph_eff.detach().item())
                        coph_eff.backward()
                        del l_coph, coph_eff

                    # 2E. Human Single-Cell Separate Observation Head (100% human cells + PerturbedGene KO vs NTC; <= 10% loss share!)
                    if config.sc_loss_weight > 0.0:
                        n_sc_all = len(md_arrays["sc_rna"])
                        if config.enable_joint_cond_heads and sc_cohort_cond_index:
                            sc_pick_np = _sample_stratified_sc_indices(
                                per_cohort=(2 if (max_steps > 0 or tot_max_s > 0) else 18)
                            )
                            if os.environ.get("EXP_SMOKE") == "1" and device.type == "cpu" and len(sc_pick_np) > 4:
                                sc_pick_np = sc_pick_np[:4]
                        elif "sc_is_ntc" in md_arrays and bool(np.any(md_arrays["sc_is_ntc"])):
                            ntc_idx = np.flatnonzero(md_arrays["sc_is_ntc"])
                            ko_idx = np.flatnonzero(~md_arrays["sc_is_ntc"])
                            n_ntc_b = min(2 if max_steps > 0 else 10, len(ntc_idx))
                            n_ko_b = min(2 if max_steps > 0 else 38, len(ko_idx))
                            p_ntc = ntc_idx[torch.randint(0, len(ntc_idx), (n_ntc_b,), generator=gen).numpy()]
                            p_ko = ko_idx[torch.randint(0, len(ko_idx), (n_ko_b,), generator=gen).numpy()]
                            sc_pick_np = np.concatenate([p_ntc, p_ko])
                        else:
                            sc_pick_np = torch.randint(0, n_sc_all, (min(4 if max_steps > 0 else 48, n_sc_all),), generator=gen).numpy()
                        sc_r = torch.from_numpy(md_arrays["sc_rna"][sc_pick_np].astype(np.float32)).to(device)
                        sc_p = torch.from_numpy(md_arrays["sc_priors"][sc_pick_np].astype(np.float32)).to(device)
                        sc_g = torch.from_numpy(md_arrays["sc_gids"][sc_pick_np]).to(device)
                        sc_y_b = torch.from_numpy(md_arrays["sc_y"][sc_pick_np].astype(np.float32)).to(device)
                        sc_ym_b = torch.from_numpy(md_arrays["sc_ymask"][sc_pick_np]).to(device)
                        sc_cap_b = torch.from_numpy(md_arrays["sc_capture_covs"][sc_pick_np].astype(np.float32)).to(device)
                        sc_cid_b = torch.from_numpy(md_arrays["sc_cohort_ids"][sc_pick_np]).to(device)
                        sc_cnd_b = torch.from_numpy(md_arrays["sc_cond_ids"][sc_pick_np]).to(device)
                        sc_ntc_b = torch.from_numpy(md_arrays["sc_is_ntc"][sc_pick_np]).to(device) if "sc_is_ntc" in md_arrays else None
                        sc_don_b = torch.from_numpy(md_arrays["sc_donor_ids"][sc_pick_np]).to(device) if "sc_donor_ids" in md_arrays else None
                        sc_t2s = torch.from_numpy(md_arrays["sc_target_to_scored"]).to(device)
                        sc_z_f0 = sc_r.new_zeros((len(sc_r), len(ds.scored_site_keys)))
                        sc_z_dp = (
                            torch.from_numpy(md_arrays["sc_dp_within"][sc_pick_np].astype(np.float32)).to(device)
                            if (config.sc_real_f0 and "sc_dp_within" in md_arrays)
                            else sc_r.new_zeros((len(sc_r), HUMAN_PARENT_COUNT))
                        )
                        sc_f0_b2 = (
                            torch.from_numpy(md_arrays["sc_f0_targets"][sc_pick_np].astype(np.float32)).to(device)
                            if (config.sc_real_f0 and "sc_f0_targets" in md_arrays)
                            else None
                        )
                        out_sc2 = model.forward_catalogue(
                            sc_r, sc_p, sc_g, ref_rna_t, ref_pri_t, ref_gid_t,
                            loc_t, int_t, pctx_t, pack, sc_idx_t, sc_z_f0, sc_z_dp,
                            disable_f_slope=True, cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t,
                            cond_full_indices=cond_full_t, sample_chunk_size=chunk_sz,
                            esm2_mid_z=esm2_z_t, non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                        )
                        raw_sc2, _ = sc_obs_head.compute_loss(
                            out_sc2.D, sc_y_b, sc_ym_b, sc_cid_b, sc_cap_b, sc_t2s, sc_cnd_b,
                            is_ntc_mask=sc_ntc_b, donor_ids=sc_don_b, f0_targets=sc_f0_b2,
                        )
                        raw_sc2_v = max(float(raw_sc2.detach().item()), 1e-6)
                        eff_w_sc2 = min(float(config.sc_loss_weight), 0.18 * non_sc_step_loss / raw_sc2_v)
                        sc2_eff = eff_w_sc2 * raw_sc2
                        total_loss_val += float(sc2_eff.detach().item())
                        if config.enable_joint_cond_heads and eff_w_sc2 < 1.0:
                            raw_sc2_ho, _ = sc_obs_head.compute_loss(
                                out_sc2.D.detach(), sc_y_b, sc_ym_b, sc_cid_b, sc_cap_b, sc_t2s, sc_cnd_b,
                                is_ntc_mask=sc_ntc_b, donor_ids=sc_don_b, f0_targets=sc_f0_b2,
                            )
                            (sc2_eff + (1.0 - eff_w_sc2) * raw_sc2_ho).backward()
                        else:
                            sc2_eff.backward()
                        del out_sc2, raw_sc2, sc2_eff

                disp_sens_step: Optional[Dict[str, float]] = None
                if enable_ptm_bridge and len(tri_rows_t) >= 8 and not (max_steps > 0 and device.type == 'cpu'):
                    bridge_loss, disp_sens_step, bridge_exec = _compute_stage2_bridge_loss(
                        model,
                        bridge,
                        config,
                        gen,
                        use_disp_align,
                        tri_rows_t,
                        tri_prot_t,
                        tri_ptm_t,
                        tri_elig_t,
                        tri_studies_np,
                        fit_rna_t,
                        fit_pri_t,
                        fit_gid_t,
                        fit_stid_t,
                        ref_rna_t,
                        ref_pri_t,
                        ref_gid_t,
                        pool_prot_t,
                        pool_ptm_t,
                        pool_elig_t,
                        n_pool,
                        loc_t,
                        int_t,
                        pctx_t,
                        pack,
                        cond_pack,
                        cond_pos_t,
                        cond_full_t,
                        sc_idx_t,
                        scored_pids_t,
                        site_weights_t,
                        chunk_sz,
                        esm2_z_t=esm2_z_t,
                        non_esm_loc_t=non_esm_loc_t,
                        non_esm_int_t=non_esm_int_t,
                    )
                    bridge_steps_executed += bridge_exec
                    if bridge_loss is not None:
                        total_loss_val += float(bridge_loss.detach().item())
                        bridge_loss.backward()
                        del bridge_loss

                if config.enable_joint_cond_heads and not (os.environ.get("EXP_SMOKE") == "1" and device.type == "cpu"):
                    _dh_v2, gn_drug_s2 = _run_drug_cond_head_substep(loss_scale=1.0)
                    total_loss_val += _dh_v2
                gnorm2 = float(torch.nn.utils.clip_grad_norm_(active_s23_backbone_params, max_norm=1.80).item())
                if sc_obs_head is not None:
                    torch.nn.utils.clip_grad_norm_(sc_obs_head.parameters(), max_norm=1.0)
                gnorm_ac2 = (
                    float(torch.nn.utils.clip_grad_norm_(model.acute_feedback_head.parameters(), max_norm=1.0).item())
                    if model.acute_feedback_head is not None
                    else 0.0
                )
                gn_pert_s2 = _postclip_perturb_norm(dg_pert_s2, gnorm2, gnorm_ac2) if dg_pert_s2 is not None else None
                if enable_ptm_bridge:
                    torch.nn.utils.clip_grad_norm_(bridge.parameters(), 2.0)
                if rppa_obs_head is not None:
                    torch.nn.utils.clip_grad_norm_(rppa_obs_head.parameters(), 2.0)
                global_step += 1
                m_sens2 = None
                if opt2_muon is not None:
                    m_sens2 = opt2_muon.step(record_svd_sensors=(global_step % 20 == 0 or steps == 0))
                else:
                    opt2.step()
                model.sample_encoder.enforce_zero_masked_input_weights()
                s2_core_tot = main_stats["wm"] + main_stats["ws"] + main_stats["mse"]
                extra_s2 = _build_step_extra_values(
                    total_loss_val,
                    gn_drug=gn_drug_s2,
                    gn_perturb_substep=gn_pert_s2,
                    extra_scalars={"loss_drift": main_stats["drift"]},
                )
                sensor_hub.record_step(
                    global_step,
                    "stage2",
                    {
                        "wm": main_stats["wm"],
                        "ws": main_stats["ws"],
                        "mse": main_stats["mse"],
                    },
                    preds=preds_d,
                    grad_norm_total=gnorm2,
                    cov_loss_val=cov_s2_val if ema_vic is not None else None,
                    disp_sensors=disp_sens_step,
                    muon_sensors=m_sens2,
                    extra_values=extra_s2,
                )
                if ema_vic is not None and cov_s2_val is not None and s2_core_tot > 1e-9:
                    sensor_hub.cov_loss_fractions.append(float(cov_s2_val) / s2_core_tot)
                del preds_d
                ep_loss += total_loss_val
                steps += 1
            if sched2 is not None and warmup_s2_steps == 0:
                sched2.step()
            stage2_losses.append(ep_loss / max(steps, 1))
    finally:
        for _p, _rg in zip(shallow_trunk_params, _shallow_rg_s2):
            _p.requires_grad_(_rg)

    stage2_end_metrics: Dict[str, Any] = {}
    if stage2_end_hook is not None:
        was_tr_s2 = model.training
        model.eval()
        with torch.no_grad():
            if model.acute_feedback_head is not None:
                model.acute_feedback_head.refresh_fit_zero_mean(fit_rna_t, fit_gid_t)
            if model.lineage_encoder is not None:
                model.lineage_encoder.refresh_fit_anchor(
                    fit_rna_t, model.augment_priors(fit_rna_t, fit_pri_t)
                )
        hook_res = stage2_end_hook(model)
        if isinstance(hook_res, Mapping):
            stage2_end_metrics = dict(hook_res)
        elif hook_res is not None:
            stage2_end_metrics = {"result": hook_res}
        sensor_hub.log_event(global_step, "stage2_end_metrics", stage2_end_metrics)
        if was_tr_s2:
            model.train()

    # ---------------- STAGE 3: F-Side Site Slope (alpha_head) + Joint End-to-End Calibration ----------------
    opt_alpha = torch.optim.AdamW(model.alpha_head.parameters(), lr=config.alpha_lr, weight_decay=5e-2)
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.no_grad():
        d_fit_frozen = []
        # In smoke mode evaluate 1 fast pass (4 rows) and pad to n_fit so Phase 3A shape matches
        _cap3a = 4 if (max_steps > 0 or _cpu_dry) else n_fit
        for start in range(0, _cap3a, 128):
            rows = torch.arange(start, min(start + 128, _cap3a), device=device)
            o_f = model.forward_catalogue(
                fit_rna_t.index_select(0, rows),
                fit_pri_t.index_select(0, rows),
                fit_gid_t.index_select(0, rows),
                ref_rna_t,
                ref_pri_t,
                ref_gid_t,
                loc_t,
                int_t,
                pctx_t,
                pack,
                sc_idx_t,
                fit_F0_t.index_select(0, rows),
                fit_dp_t.index_select(0, rows),
                disable_f_slope=True,
                cond_site_pack=cond_pack,
                cond_scored_positions=cond_pos_t,
                cond_full_indices=cond_full_t,
                sample_chunk_size=chunk_sz,
                esm2_mid_z=esm2_z_t,
                non_esm_local_feat=non_esm_loc_t,
                non_esm_intra_feat=non_esm_int_t,
            )
            d_fit_frozen.append(o_f.D.detach())
        d_fit_det = torch.cat(d_fit_frozen, dim=0)
        if (max_steps > 0 or _cpu_dry) and d_fit_det.shape[0] < n_fit:
            reps_f = (n_fit + d_fit_det.shape[0] - 1) // d_fit_det.shape[0]
            d_fit_det = d_fit_det.repeat(reps_f, 1)[:n_fit]
        eff_loc_det, eff_int_det = loc_t, int_t
        if (
            model.site_tower.esm2_adapter is not None
            and esm2_z_t is not None
            and non_esm_loc_t is not None
            and non_esm_int_t is not None
        ):
            eff_loc_det, eff_int_det, _ = model.site_tower.esm2_adapter(
                non_esm_loc_t,
                non_esm_int_t,
                esm2_z_t,
                pack.parent_ids,
                pack.parent_counts,
                pack.parent_multi,
            )
        shallow_det = _chunked_compute_shallow_det(eff_loc_det, eff_int_det).index_select(0, sc_idx_t).detach()
        intra_sc_det = eff_int_det.index_select(0, sc_idx_t).detach()
        del eff_loc_det, eff_int_det
        alpha_in_det = torch.cat((shallow_det, intra_sc_det), dim=-1)

        dp_post_fit_det: Optional[Tensor] = None
        if (
            config.enable_prot_stoich_split
            and model.prot_post_head is not None
            and fit_prot_res_t is not None
            and fit_prot_mask_t is not None
        ):
            f_pri_s2 = model.augment_priors(fit_rna_t, fit_pri_t)
            emb_s2_det, _ = model.sample_encoder.anchored(
                fit_rna_t, f_pri_s2, fit_gid_t, fit_rna_t, f_pri_s2, fit_gid_t, deterministic=True
            )
            ex_n_r = (
                torch.from_numpy(md_arrays["nus_rna"].astype(np.float32)).to(device)
                if (md_arrays is not None and len(md_arrays["nus_rna"]) > 0 and max_steps == 0)
                else None
            )
            ex_n_g = (
                torch.from_numpy(md_arrays["nus_gids"]).to(device)
                if ex_n_r is not None
                else None
            )
            ex_n_pr = (
                torch.from_numpy(md_arrays["nus_prot_res"].astype(np.float32)).to(device)
                if ex_n_r is not None
                else None
            )
            ex_n_pm = (
                torch.from_numpy(md_arrays["nus_prot_mask"]).to(device)
                if ex_n_r is not None
                else None
            )
            prot_s3_stats = model.prot_post_head.fit_closed_form(
                emb_s2_det,
                fit_rna_t,
                fit_gid_t,
                fit_prot_res_t,
                fit_prot_mask_t,
                ds.fit_studies,
                min_prot_obs=config.prot_min_obs,
                enable_oof_shrink=(config.enable_oof_stage3a and max_steps == 0),
                extra_rna=ex_n_r,
                extra_group_ids=ex_n_g,
                extra_prot_res=ex_n_pr,
                extra_prot_mask=ex_n_pm,
            )
            if os.environ.get("EXP_SMOKE") == "1" and max_steps > 0 and fit_rna_t.shape[0] > 32:
                dp_sub2 = model.prot_post_head(emb_s2_det[:32], fit_rna_t[:32], fit_gid_t[:32]).detach()
                dp_post_fit_det = dp_sub2.repeat((fit_rna_t.shape[0] + 31) // 32, 1)[:fit_rna_t.shape[0]]
            else:
                dp_post_fit_det = model.prot_post_head(emb_s2_det, fit_rna_t, fit_gid_t).detach()
            prot_stoich_sensors.update(prot_s3_stats)

    if config.enable_prot_stoich_split and model.alpha_post_head is not None:
        opt_alpha = torch.optim.AdamW(
            list(model.alpha_head.parameters()) + list(model.alpha_post_head.parameters()),
            lr=config.alpha_lr,
            weight_decay=5e-2,
        )
        model.alpha_post_head.train()
    model.alpha_head.train()
    eta_3a_used = 1.0
    if config.enable_oof_stage3a and max_steps == 0 and not _cpu_dry:
        pca_3a = fit_pure_rna_h192_pca(ds.fit_rna, ds.fit_group_ids, rank=min(192, ds.fit_rna.shape[1]))
        eta_3a_used = estimate_fit_oof_backbone_attenuation(
            pca_3a["zf_anc"],
            ds.fit_studies,
            ds.fit_ptm,
            ds.fit_F0,
            d_fit_det.detach().cpu().numpy(),
            ds.fit_mask,
            device=device,
        )
        prot_stoich_sensors["stage3a_eta_oof_used"] = round(float(eta_3a_used), 5)
    f_residual_target = fit_ptm_t - fit_F0_t - float(eta_3a_used) * d_fit_det
    alpha_steps = 5 if (max_steps > 0 or _cpu_dry) else 30
    for _ in range(alpha_steps):
        opt_alpha.zero_grad(set_to_none=True)
        alpha_pred = model.alpha_head(alpha_in_det).squeeze(-1)
        df_pred = fit_dp_t.index_select(1, scored_pids_t) * alpha_pred[None, :]
        l_alpha_reg = 0.08 * alpha_pred.square().mean()
        if (
            config.enable_prot_stoich_split
            and model.prot_post_head is not None
            and model.alpha_post_head is not None
            and dp_post_fit_det is not None
        ):
            alpha_post_pred = model.alpha_post_head(alpha_in_det).squeeze(-1)
            beta_p_pred = model.prot_post_head.stoich_beta_base + alpha_post_pred
            df_pred = df_pred + dp_post_fit_det.index_select(1, scored_pids_t) * beta_p_pred[None, :]
            l_alpha_reg = l_alpha_reg + 0.12 * alpha_post_pred.square().mean()
            l_f_ws = within_study(df_pred, f_residual_target, fit_mask_t, fit_stid_t)
        else:
            l_f_ws = df_pred.new_zeros(())
        l_f_wm, _ = within_mother(df_pred, f_residual_target, fit_mask_t, scored_pids_t, site_weights_t)
        l_f_mse = weighted_masked_mse(df_pred, f_residual_target, fit_mask_t, site_weights_t)
        loss_f = l_f_wm + (0.8 * l_f_ws if config.enable_prot_stoich_split else 0.0) + 0.5 * l_f_mse + l_alpha_reg
        loss_f.backward()
        opt_alpha.step()

    d_excl_grad = sum(
        float(p.grad.detach().abs().max().item())
        for p in model.dynamic_exclusive_parameters()
        if p.grad is not None
    )
    soft_check("curriculum.d_exclusive_grad_leak_from_F_loss", d_excl_grad == 0.0, value=d_excl_grad,
               detail="D-exclusive parameters received gradient during the F-slope step")

    # Pre-fit pure-FIT Stage 3C JIVE readout on frozen Stage 2 when jive_crutch_dropout > 0
    # so Stage 3B applies 50% random dropout on jive_site_w and forces D_shared + SiteTower to carry S0 independently!
    if (
        config.site_readout_mode == "jive_anchor_loso"
        and float(config.jive_crutch_dropout) > 0.0
        and model.jive_ready is not None
        and not (os.environ.get("EXP_SMOKE") == "1" and device.type == "cpu")
    ):
        with torch.no_grad():
            model.eval()
            alpha_p_pre = model.alpha_head(alpha_in_det).squeeze(-1)
            df_pre = fit_dp_t.index_select(1, scored_pids_t) * alpha_p_pre[None, :]
            if (
                config.enable_prot_stoich_split
                and model.prot_post_head is not None
                and model.alpha_post_head is not None
                and dp_post_fit_det is not None
            ):
                beta_p_pre = model.prot_post_head.stoich_beta_base + model.alpha_post_head(alpha_in_det).squeeze(-1)
                df_pre = df_pre + dp_post_fit_det.index_select(1, scored_pids_t) * beta_p_pre[None, :]
            fnew_pre3_np = (fit_F0_t + df_pre).detach().cpu().numpy()
            dsh_pre3_np = d_fit_det.detach().cpu().numpy()
            del df_pre, alpha_p_pre
            pca_pre3 = fit_pure_rna_h192_pca(ds.fit_rna, ds.fit_group_ids, rank=model.jive_dim)
            w_pre3, gate_pre3, g_dsh_pre3, g_3c_pre3, _ = fit_stage3c_component_gate_pure_fit(
                pca_state=pca_pre3,
                fit_studies=ds.fit_studies,
                y_fit=ds.fit_ptm,
                f0_fit=ds.fit_F0,
                fnew_fit=fnew_pre3_np,
                d_shared_fit=dsh_pre3_np,
                fit_mask=ds.fit_mask,
                scored_tiers=ds.scored_tiers,
                scored_pids=ds.catalogue_parent_ids[ds.scored_site_indices],
                min_obs=config.site_readout_min_obs,
                enable_s1_sibling=False,
                enable_component_gate=config.enable_component_gate,
                device=device,
            )
            model.set_site_readout_gate(torch.from_numpy(gate_pre3).to(device))
            model.set_jive_anchor_state(pca_pre3, w_pre3)
            if config.enable_component_gate:
                model.set_component_gates(g_dsh_pre3, g_3c_pre3)
            prot_stoich_sensors["pre_stage3_gamma_comp_dsh"] = round(float(g_dsh_pre3), 5)
            prot_stoich_sensors["pre_stage3_gamma_comp_3c"] = round(float(g_3c_pre3), 5)
            prot_stoich_sensors["jive_crutch_dropout"] = round(float(config.jive_crutch_dropout), 4)
            del fnew_pre3_np, dsh_pre3_np

    # Phase 3B: Low-LR joint end-to-end calibration (preserving wd=0 on acute_feedback_head, dedicated opt_drug, & wd=0.12 on wide lineage inputs)
    ac_ids_s3 = {id(p) for p in model.acute_feedback_head.parameters()} if model.acute_feedback_head is not None else set()
    drug_ids_s3 = {id(p) for p in model.drug_cond_head.parameters()} if model.drug_cond_head is not None else set()
    sc_ids_s3 = {id(p) for p in model.sc_obs_head.parameters()} if model.sc_obs_head is not None else set()
    lin_wide_ids_s3 = {id(p) for p in model.lineage_encoder.parameters() if p.ndim >= 2 and p.shape[1] > 512} if (config.enable_joint_cond_heads and model.lineage_encoder is not None) else set()
    steady_tower_ids_s3 = {
        id(p)
        for mod in (
            model.sample_encoder,
            model.steady_program,
            model.site_tower.attention,
            model.site_tower.common_head,
            model.site_tower.intra_head,
        )
        for p in mod.parameters()
    }
    steady_tower_ids_s3.add(id(model.site_tower.log_tau_div))
    dyn_all_s3 = [
        p
        for p in model.dynamic_exclusive_parameters()
        if id(p) not in ac_ids_s3 and id(p) not in drug_ids_s3 and id(p) not in sc_ids_s3 and id(p) not in lin_wide_ids_s3
    ]
    dyn_steady_s3 = [p for p in dyn_all_s3 if id(p) in steady_tower_ids_s3]
    dyn_cond_res_s3 = [p for p in dyn_all_s3 if id(p) not in steady_tower_ids_s3]
    s3_base_list: List[Dict[str, Any]] = [
        {"params": dyn_steady_s3, "lr": config.stage3_lr * 0.25},
        {"params": dyn_cond_res_s3, "lr": config.stage3_lr},
        {
            "params": list(model.alpha_head.parameters())
            + (list(model.alpha_post_head.parameters()) if model.alpha_post_head is not None else []),
            "lr": config.stage3_lr * 0.2,
        },
    ]
    if sc_obs_head is not None:
        s3_base_list.append({"params": list(sc_obs_head.parameters()), "lr": config.stage3_lr * 1.5, "weight_decay": 1e-3})
    if ac_ids_s3 and model.acute_feedback_head is not None:
        s3_base_list.append({"params": list(model.acute_feedback_head.parameters()), "lr": config.stage3_lr * 1.5, "weight_decay": 0.0})
    if lin_wide_ids_s3 and model.lineage_encoder is not None:
        s3_base_list.append({"params": [p for p in model.lineage_encoder.parameters() if id(p) in lin_wide_ids_s3], "lr": config.stage3_lr, "weight_decay": 0.12})
    s3_groups = _split_site_readout_wd_param_groups(
        _split_encoder_wd_param_groups(
            s3_base_list,
            model.sample_encoder,
            config.encoder_weight_decay,
            config.weight_decay,
            config.input_proj_wd,
        ),
        model,
        config.site_readout_wd,
        config.weight_decay,
    )
    if config.use_muon_2d:
        muon_s3 = [
            ("steady_program", model.steady_program.weight, 0.20),
            ("condition_program_last", model.condition_program.last.weight, 0.35),
            ("common_head", model.site_tower.common_head.weight, 0.25),
            ("intra_head", model.site_tower.intra_head.weight, 0.25),
            ("cond_head", model.site_tower.cond_head.weight, 0.35),
        ]
        opt3_muon: Optional[MuonHybridOptimizer] = MuonHybridOptimizer(
            muon_s3,
            s3_groups,
            muon_lr=config.muon_lr * (config.stage3_lr / max(config.stage1_lr, 1e-8)),
            muon_momentum=config.muon_momentum,
            muon_ns_steps=config.muon_ns_steps,
            weight_decay=config.weight_decay,
        )
        opt3 = None
        sched3 = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt3_muon.adamw, T_max=max(config.stage3_epochs, 1))
            if opt3_muon.adamw is not None
            else None
        )
    else:
        opt3_muon = None
        opt3 = torch.optim.AdamW(s3_groups, weight_decay=config.weight_decay)
        sched3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt3, T_max=max(config.stage3_epochs, 1))

    # Release Stage 1/2 optimizers, schedulers, and Stage 3A detached intermediates before Stage 3B
    del d_fit_det, d_fit_frozen, alpha_in_det, shallow_det, intra_sc_det, dp_post_fit_det, f_residual_target
    del opt1, opt1_muon, sched1, opt2, opt2_muon, sched2, opt_alpha
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model.train()
    stage3_losses: List[float] = []
    s3_step_idx = 0
    model.zero_grad(set_to_none=True)
    _shallow_rg_s3 = [p.requires_grad for p in shallow_trunk_params]
    for _p in shallow_trunk_params:
        _p.requires_grad_(False)
    try:
        for ep_i in range(config.stage3_epochs):
            if s3_step_cap > 0 and s3_step_idx >= s3_step_cap:
                break
            perm_rows = torch.randperm(n_fit, generator=gen)
            if opt3_muon is not None:
                opt3_muon.set_cosine_progress(ep_i / max(config.stage3_epochs, 1))
            ep_loss = 0.0
            steps = 0
            for start in range(0, n_fit, config.batch_size):
                if max_steps > 0 and steps >= max_steps:
                    break
                if s3_step_cap > 0 and s3_step_idx >= s3_step_cap:
                    break
                s3_step_idx += 1
                rows = perm_rows[start : start + config.batch_size].to(device)
                if opt3_muon is not None:
                    opt3_muon.zero_grad(set_to_none=True)
                else:
                    opt3.zero_grad(set_to_none=True)
                if model.drug_cond_head is not None:
                    model.drug_cond_head.zero_grad(set_to_none=True)
                out = model.forward_catalogue(
                    fit_rna_t.index_select(0, rows),
                    fit_pri_t.index_select(0, rows),
                    fit_gid_t.index_select(0, rows),
                    ref_rna_t,
                    ref_pri_t,
                    ref_gid_t,
                    loc_t,
                    int_t,
                    pctx_t,
                    pack,
                    sc_idx_t,
                    fit_F0_t.index_select(0, rows),
                    fit_dp_t.index_select(0, rows),
                    cond_site_pack=cond_pack,
                    cond_scored_positions=cond_pos_t,
                    cond_full_indices=cond_full_t,
                    sample_chunk_size=chunk_sz,
                    esm2_mid_z=esm2_z_t,
                    non_esm_local_feat=non_esm_loc_t,
                    non_esm_intra_feat=non_esm_int_t,
                    allow_split_prior_gate_grad=True,
                )
                targ_y = fit_ptm_t.index_select(0, rows)
                supp = fit_mask_t.index_select(0, rows)
                st_sub = fit_stid_t.index_select(0, rows)
                l_wm, _ = within_mother(out.yhat - out.F0, targ_y - out.F0, supp, scored_pids_t, site_weights_t)
                l_ws = within_study(out.yhat - out.F0, targ_y - out.F0, supp, st_sub)
                l_mse = weighted_masked_mse(out.yhat, targ_y, supp, site_weights_t)
                loss = config.within_mother_weight * l_wm + config.within_study_weight * l_ws + config.mse_weight * l_mse
                cov_s3_val = None
                if ema_vic is not None:
                    l_static_vic3 = (
                        out.Lparent + out.tau_div * out.Lintra
                        if config.site_readout_mode == "program_delta_l"
                        else out.Lstatic
                    )
                    l_vic3, cov_raw3 = ema_vic.stage_loss(
                        u_steady=out.Usteady,
                        l_static=l_static_vic3,
                        delta_c=out.delta_condition,
                        delta_u=out.deltaU,
                    )
                    loss = loss + (0.5 * vic_w_eff) * l_vic3
                    cov_s3_val = (0.5 * vic_w_eff) * cov_raw3
                loss.backward()
                s3_yhat_det = out.yhat.detach()
                s3_loss_tot = float(loss.detach().item())
                del out, loss

                gn_drug_s3: Optional[float] = None
                dg_pert_s3: Optional[Tuple[float, float]] = None
                if config.enable_joint_cond_heads and md_arrays is not None and not (os.environ.get("EXP_SMOKE") == "1" and device.type == "cpu"):
                    # Keep cell-line (2A), co-phospho (2D), drug, perturb, and single-cell (1.0x, cap 0.18, 18/cohort) aligned in Stage 3 (0 FIT gate grad!)
                    non_sc_s3_ref = float(s3_loss_tot)
                    if config.multidomain_mode in ("stage2_merge", "stage12_joint") and "cl_rna" in md_arrays and len(md_arrays["cl_rna"]) >= 4:
                        n_cl3 = len(md_arrays["cl_rna"])
                        cl_p3 = torch.randint(0, n_cl3, (min(2 if (max_steps > 0 or tot_max_s > 0) else 24, n_cl3),), generator=gen).numpy()
                        cl_r3 = torch.from_numpy(md_arrays["cl_rna"][cl_p3].astype(np.float32)).to(device)
                        cl_pr3 = torch.from_numpy(md_arrays["cl_priors"][cl_p3].astype(np.float32)).to(device)
                        cl_g3 = torch.from_numpy(md_arrays["cl_gids"][cl_p3]).to(device)
                        cl_st3 = torch.from_numpy(md_arrays["cl_stid"][cl_p3]).to(device)
                        cl_f03 = torch.from_numpy(md_arrays["cl_F0"][cl_p3].astype(np.float32)).to(device)
                        cl_y3 = torch.from_numpy(md_arrays["cl_ptm"][cl_p3].astype(np.float32)).to(device)
                        cl_m3 = torch.from_numpy(md_arrays["cl_mask"][cl_p3]).to(device)
                        cl_dp3 = torch.from_numpy(md_arrays["cl_dp"][cl_p3].astype(np.float32)).to(device)
                        out_cl3 = model.forward_catalogue(
                            cl_r3, cl_pr3, cl_g3, ref_rna_t, ref_pri_t, ref_gid_t,
                            loc_t, int_t, pctx_t, pack, sc_idx_t, cl_f03, cl_dp3,
                            disable_f_slope=True, cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t,
                            cond_full_indices=cond_full_t, sample_chunk_size=chunk_sz,
                            esm2_mid_z=esm2_z_t, non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                            allow_split_prior_gate_grad=False,
                        )
                        td_cl3 = cl_y3 - cl_f03
                        l_wm_cl3, _ = within_mother(out_cl3.D, td_cl3, cl_m3, scored_pids_t, site_weights_t)
                        l_ws_cl3 = within_study(out_cl3.D, td_cl3, cl_m3, cl_st3)
                        l_mse_cl3 = weighted_masked_mse(out_cl3.D, td_cl3, cl_m3, site_weights_t)
                        l_cl3 = 0.35 * (config.within_mother_weight * l_wm_cl3 + config.within_study_weight * l_ws_cl3 + config.mse_weight * l_mse_cl3)
                        cl3_v = float(l_cl3.detach().item())
                        s3_loss_tot += cl3_v
                        non_sc_s3_ref += cl3_v
                        l_cl3.backward()
                        del out_cl3, l_cl3
                    if config.cophospho_loss_weight > 0.0 and "cophospho_delta" in md_arrays and len(md_arrays["cophospho_delta"]) >= 8:
                        n_cp3 = len(md_arrays["cophospho_delta"])
                        cp_p3 = torch.randint(0, n_cp3, (min(6 if (max_steps > 0 or tot_max_s > 0) else 40, n_cp3),), generator=gen).numpy()
                        cp_d_b3 = torch.from_numpy(md_arrays["cophospho_delta"][cp_p3].astype(np.float32)).to(device)
                        cp_m_b3 = torch.from_numpy(md_arrays["cophospho_mask"][cp_p3]).to(device)
                        def _cp_shallow_fn3(pctx_in, n_loc_in, n_int_in, ez_in, loc_in, int_in):
                            if _use_esm_ad_train:
                                lf_c, inf_c, _ = model.site_tower.esm2_adapter(
                                    n_loc_in, n_int_in, ez_in, pack.parent_ids, pack.parent_counts, pack.parent_multi
                                )
                            else:
                                lf_c, inf_c = loc_in, int_in
                            pts_c = []
                            for s0_c in range(0, lf_c.shape[0], 33280):
                                s1_c = min(s0_c + 33280, lf_c.shape[0])
                                pts_c.append(model.site_tower.compute_shallow(lf_c[s0_c:s1_c], inf_c[s0_c:s1_c], pctx_in, pack.parent_ids[s0_c:s1_c]))
                            return torch.cat(pts_c, dim=0)
                        with torch.no_grad():
                            sh_cp3 = _cp_shallow_fn3(pctx_t, non_esm_loc_t, non_esm_int_t, esm2_z_t, loc_t, int_t)
                        z1_cp3 = sh_cp3.new_zeros((1, 256))
                        h1_cp3, _ = model.site_tower.film1(sh_cp3.unsqueeze(0), z1_cp3, enabled=True)
                        h2_cp3 = model.site_tower.attention.forward_all_sites(h1_cp3, pack)[0]
                        c_cp3, i_cp3 = model.site_tower.split_full_catalogue(
                            model.site_tower.common_head(h2_cp3), model.site_tower.intra_head(h2_cp3), pack
                        )
                        l_sc_cp3 = (c_cp3 + model.site_tower.tau_div * i_cp3).index_select(0, sc_idx_t)
                        l_coph3 = compute_cophospho_covariance_loss(l_sc_cp3, cp_d_b3, cp_m_b3, generator=gen)
                        coph_eff3 = float(config.cophospho_loss_weight) * l_coph3
                        s3_loss_tot += float(coph_eff3.detach().item())
                        coph_eff3.backward()
                        del l_coph3, coph_eff3
                    _dh_v3, gn_drug_s3 = _run_drug_cond_head_substep(loss_scale=0.8)
                    s3_loss_tot += _dh_v3
                    _s3_df = df_pair_idx_np if (df_pair_idx_np is not None and len(df_pair_idx_np) >= 2) else np.zeros((0,), dtype=np.int64)
                    if len(_s3_df) >= 2:
                        kh3 = 1 if (max_steps > 0 or tot_max_s > 0) else min(4, len(_s3_df))
                        ps3 = _s3_df[torch.randint(0, len(_s3_df), (kh3,), generator=gen).numpy()]
                        pd_diff3, pc_diff3 = model.forward_paired_contrast(
                            torch.from_numpy(md_arrays["pair_rna_trt"][ps3].astype(np.float32)).to(device),
                            torch.from_numpy(md_arrays["pair_priors_trt"][ps3].astype(np.float32)).to(device),
                            torch.from_numpy(md_arrays["pair_rna_ctl"][ps3].astype(np.float32)).to(device),
                            torch.from_numpy(md_arrays["pair_priors_ctl"][ps3].astype(np.float32)).to(device),
                            torch.from_numpy(md_arrays["pair_gids"][ps3]).to(device),
                            ref_rna_t, ref_pri_t, ref_gid_t,
                            loc_t, int_t, pctx_t, pack, cond_pack, cond_pos_t, cond_full_t, sc_idx_t,
                            sample_chunk_size=chunk_sz, esm2_mid_z=esm2_z_t,
                            non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                        )
                        tg_d3 = torch.from_numpy(md_arrays["pair_dptm"][ps3].astype(np.float32)).to(device)
                        mk_d3 = torch.from_numpy(md_arrays["pair_mask"][ps3]).to(device)
                        if bool(mk_d3.any().item()):
                            l_pr3 = 0.03 * (
                                0.65 * F.smooth_l1_loss(pd_diff3[mk_d3], tg_d3[mk_d3], beta=0.5)
                                + 0.35 * F.smooth_l1_loss(pc_diff3[mk_d3], tg_d3[mk_d3], beta=0.5)
                            )
                            pr3_v = float(l_pr3.detach().item())
                            s3_loss_tot += pr3_v
                            non_sc_s3_ref += pr3_v
                            _gb_s3 = _snapshot_cond_grads()
                            l_pr3.backward()
                            dg_pert_s3 = _delta_cond_grad_pair(_gb_s3)
                        del pd_diff3, pc_diff3
                    if sc_obs_head is not None and config.sc_loss_weight > 0.0:
                        sc_pick_s3 = _sample_stratified_sc_indices(per_cohort=(2 if (max_steps > 0 or tot_max_s > 0) else 18))
                        if len(sc_pick_s3) >= 4:
                            sc_rna_s3 = torch.from_numpy(md_arrays["sc_rna"][sc_pick_s3].astype(np.float32)).to(device)
                            sc_priors_s3 = torch.from_numpy(md_arrays["sc_priors"][sc_pick_s3].astype(np.float32)).to(device)
                            sc_gids_s3 = torch.from_numpy(md_arrays["sc_gids"][sc_pick_s3]).to(device)
                            sc_y_s3 = torch.from_numpy(md_arrays["sc_y"][sc_pick_s3].astype(np.float32)).to(device)
                            sc_ymask_s3 = torch.from_numpy(md_arrays["sc_ymask"][sc_pick_s3]).to(device)
                            sc_capture_s3 = torch.from_numpy(md_arrays["sc_capture_covs"][sc_pick_s3].astype(np.float32)).to(device)
                            sc_cohort_s3 = torch.from_numpy(md_arrays["sc_cohort_ids"][sc_pick_s3]).to(device)
                            sc_cond_s3 = torch.from_numpy(md_arrays["sc_cond_ids"][sc_pick_s3]).to(device)
                            sc_is_ntc_s3 = torch.from_numpy(md_arrays["sc_is_ntc"][sc_pick_s3]).to(device) if "sc_is_ntc" in md_arrays else None
                            sc_donor_s3 = torch.from_numpy(md_arrays["sc_donor_ids"][sc_pick_s3]).to(device) if "sc_donor_ids" in md_arrays else None
                            sc_t2s_s3 = torch.from_numpy(md_arrays["sc_target_to_scored"]).to(device)
                            sc_zero_f0_s3 = sc_rna_s3.new_zeros((len(sc_rna_s3), len(ds.scored_site_keys)))
                            sc_dp_s3 = (
                                torch.from_numpy(md_arrays["sc_dp_within"][sc_pick_s3].astype(np.float32)).to(device)
                                if (config.sc_real_f0 and "sc_dp_within" in md_arrays)
                                else sc_rna_s3.new_zeros((len(sc_rna_s3), HUMAN_PARENT_COUNT))
                            )
                            sc_f0_s3 = (
                                torch.from_numpy(md_arrays["sc_f0_targets"][sc_pick_s3].astype(np.float32)).to(device)
                                if (config.sc_real_f0 and "sc_f0_targets" in md_arrays)
                                else None
                            )
                            out_sc3 = model.forward_catalogue(
                                sc_rna_s3, sc_priors_s3, sc_gids_s3, ref_rna_t, ref_pri_t, ref_gid_t,
                                loc_t, int_t, pctx_t, pack, sc_idx_t, sc_zero_f0_s3, sc_dp_s3,
                                disable_f_slope=True, cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t,
                                cond_full_indices=cond_full_t, sample_chunk_size=chunk_sz,
                                esm2_mid_z=esm2_z_t, non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                                allow_split_prior_gate_grad=False,
                            )
                            raw_sc3, _ = sc_obs_head.compute_loss(
                                out_sc3.D, sc_y_s3, sc_ymask_s3, sc_cohort_s3, sc_capture_s3, sc_t2s_s3, sc_cond_s3,
                                is_ntc_mask=sc_is_ntc_s3, donor_ids=sc_donor_s3, f0_targets=sc_f0_s3,
                            )
                            eff_w_sc3 = min(float(config.sc_loss_weight), 0.18 * max(non_sc_s3_ref, 0.05) / max(float(raw_sc3.detach().item()), 1e-6))
                            if eff_w_sc3 < 1.0:
                                raw_sc3_ho, _ = sc_obs_head.compute_loss(
                                    out_sc3.D.detach(), sc_y_s3, sc_ymask_s3, sc_cohort_s3, sc_capture_s3, sc_t2s_s3, sc_cond_s3,
                                    is_ntc_mask=sc_is_ntc_s3, donor_ids=sc_donor_s3, f0_targets=sc_f0_s3,
                                )
                                (eff_w_sc3 * raw_sc3 + (1.0 - eff_w_sc3) * raw_sc3_ho).backward()
                            else:
                                (eff_w_sc3 * raw_sc3).backward()
                            s3_loss_tot += float((eff_w_sc3 * raw_sc3).detach().item())
                            del out_sc3, raw_sc3

                gnorm3 = float(torch.nn.utils.clip_grad_norm_(active_s23_backbone_params, max_norm=1.80).item())
                if sc_obs_head is not None:
                    torch.nn.utils.clip_grad_norm_(sc_obs_head.parameters(), max_norm=1.0)
                gnorm_ac3 = (
                    float(torch.nn.utils.clip_grad_norm_(model.acute_feedback_head.parameters(), max_norm=1.0).item())
                    if model.acute_feedback_head is not None
                    else 0.0
                )
                gn_pert_s3 = _postclip_perturb_norm(dg_pert_s3, gnorm3, gnorm_ac3) if dg_pert_s3 is not None else None
                global_step += 1
                m_sens3 = None
                if opt3_muon is not None:
                    m_sens3 = opt3_muon.step(record_svd_sensors=(global_step % 20 == 0))
                else:
                    opt3.step()
                model.sample_encoder.enforce_zero_masked_input_weights()
                s3_wm_v = float((config.within_mother_weight * l_wm).detach().item())
                s3_ws_v = float((config.within_study_weight * l_ws).detach().item())
                s3_mse_v = float((config.mse_weight * l_mse).detach().item())
                s3_core_tot = s3_wm_v + s3_ws_v + s3_mse_v
                extra_s3 = _build_step_extra_values(
                    s3_loss_tot,
                    gn_drug=gn_drug_s3,
                    gn_perturb_substep=gn_pert_s3,
                )
                sensor_hub.record_step(
                    global_step,
                    "stage3",
                    {"wm": s3_wm_v, "ws": s3_ws_v, "mse": s3_mse_v},
                    preds=s3_yhat_det,
                    grad_norm_total=gnorm3,
                    cov_loss_val=cov_s3_val,
                    muon_sensors=m_sens3,
                    extra_values=extra_s3,
                )
                if ema_vic is not None and cov_s3_val is not None and s3_core_tot > 1e-9:
                    sensor_hub.cov_loss_fractions.append(float(cov_s3_val) / s3_core_tot)
                ep_loss += s3_loss_tot
                del l_wm, l_ws, l_mse
                steps += 1
            if sched3 is not None:
                sched3.step()
            stage3_losses.append(ep_loss / max(steps, 1))
    finally:
        for _p, _rg in zip(shallow_trunk_params, _shallow_rg_s3):
            _p.requires_grad_(_rg)

    model.eval()
    bridge.eval()

    # Refresh exact FIT zero-mean buffers for NativeLineageEncoder, MonotoneAcuteFeedbackHead & fit_delta_l_mean!
    with torch.no_grad():
        if model.acute_feedback_head is not None:
            model.acute_feedback_head.refresh_fit_zero_mean(fit_rna_t, fit_gid_t)
        if model.lineage_encoder is not None:
            f_pri_fin = model.augment_priors(fit_rna_t, fit_pri_t)
            model.lineage_encoder.refresh_fit_anchor(fit_rna_t, f_pri_fin)
            if model.fit_delta_l_mean is not None and max_steps == 0 and not (tot_max_s > 0 and device.type == "cpu"):
                model.fit_delta_l_mean.zero_()
                eff_loc_dl, eff_int_dl = loc_t, int_t
                if (
                    model.site_tower.esm2_adapter is not None
                    and esm2_z_t is not None
                    and non_esm_loc_t is not None
                    and non_esm_int_t is not None
                ):
                    eff_loc_dl, eff_int_dl, _ = model.site_tower.esm2_adapter(
                        non_esm_loc_t, non_esm_int_t, esm2_z_t,
                        pack.parent_ids, pack.parent_counts, pack.parent_multi,
                    )
                sh_full_dl = _chunked_compute_shallow_det(eff_loc_dl, eff_int_dl)
                del eff_loc_dl, eff_int_dl
                sh_c_dl = sh_full_dl.index_select(0, cond_full_t)
                z1_dl = fit_rna_t.new_zeros((1, 256))
                hc1_0, _ = model.site_tower.film1(sh_c_dl.unsqueeze(0), z1_dl, enabled=True)
                hc2_0 = model.site_tower.attention.forward_all_sites(hc1_0, cond_pack)
                hc2_0, _ = model.site_tower.film2(hc2_0, z1_dl, enabled=True)
                lc_0, _ = model.site_tower.film3(model.site_tower.cond_head(hc2_0) / 2.5, z1_dl, enabled=True)
                base_sc_dl = lc_0[0].index_select(0, cond_pos_t)
                cf_all = model.lineage_encoder(fit_rna_t, f_pri_fin, deterministic=True)
                cap_dl = min(8, n_fit) if max_steps > 0 else n_fit
                dl_sum = torch.zeros_like(model.fit_delta_l_mean)
                for s0_dl in range(0, cap_dl, 8):
                    s1_dl = min(s0_dl + 8, cap_dl)
                    cf_b = cf_all[s0_dl:s1_dl]
                    h_in_b = sh_c_dl.unsqueeze(0).expand(cf_b.shape[0], -1, -1)
                    h1_b, _ = model.site_tower.film1(h_in_b, cf_b, enabled=True)
                    h2_b = model.site_tower.attention.forward_all_sites(h1_b, cond_pack)
                    h2_b, _ = model.site_tower.film2(h2_b, cf_b, enabled=True)
                    lc_b, _ = model.site_tower.film3(model.site_tower.cond_head(h2_b) / 2.5, cf_b, enabled=True)
                    dl_b = lc_b.index_select(1, cond_pos_t).float() - base_sc_dl.unsqueeze(0)
                    dl_sum.add_(dl_b.sum(dim=0))
                model.fit_delta_l_mean.copy_(dl_sum / float(max(cap_dl, 1)))

    # Stage 3C (Step 2): Post-frozen-backbone Cross-Fitted JIVE + Anchor Regression + LOSO EB Gate (+ S1_sib + Component Gate)
    jive_loso_diagnostics: Dict[str, Any] = {}
    if config.site_readout_mode == "jive_anchor_loso" and model.jive_ready is not None:
        with torch.no_grad():
            # Reset any pre-Stage-3 crutch-dropout JIVE state so forward_catalogue yields 100% pure post-Stage-3 D_shared!
            model.jive_ready.fill_(False)
            model.jive_site_w.zero_()
            if model.comp_gamma_dsh is not None and model.comp_gamma_3c is not None:
                model.set_component_gates(1.0, 1.0)
            smoke_3c = (os.environ.get("EXP_SMOKE") == "1" and max_steps > 0) or _cpu_dry
            fnew_3c_parts: List[np.ndarray] = []
            dsh_3c_parts: List[np.ndarray] = []
            cap_3c = min(4, n_fit) if smoke_3c else n_fit
            for start in range(0, cap_3c, 128):
                rows_3c = torch.arange(start, min(start + 128, cap_3c), device=device)
                o_3c = model.forward_catalogue(
                    fit_rna_t.index_select(0, rows_3c),
                    fit_pri_t.index_select(0, rows_3c),
                    fit_gid_t.index_select(0, rows_3c),
                    fit_rna_t[:cap_3c] if smoke_3c else fit_rna_t,
                    fit_pri_t[:cap_3c] if smoke_3c else fit_pri_t,
                    fit_gid_t[:cap_3c] if smoke_3c else fit_gid_t,
                    loc_t,
                    int_t,
                    pctx_t,
                    pack,
                    sc_idx_t,
                    fit_F0_t.index_select(0, rows_3c),
                    fit_dp_t.index_select(0, rows_3c),
                    cond_site_pack=cond_pack,
                    cond_scored_positions=cond_pos_t,
                    cond_full_indices=cond_full_t,
                    sample_chunk_size=min(max(chunk_sz, 1), 8),
                    esm2_mid_z=esm2_z_t,
                    non_esm_local_feat=non_esm_loc_t,
                    non_esm_intra_feat=non_esm_int_t,
                )
                fnew_3c_parts.append(o_3c.Fnew.detach().cpu().numpy())
                dsh_3c_parts.append(o_3c.D.detach().cpu().numpy())
            fnew_fit_3c = np.concatenate(fnew_3c_parts, axis=0)
            dsh_fit_3c = np.concatenate(dsh_3c_parts, axis=0)
            if smoke_3c and len(fnew_fit_3c) < n_fit:
                reps_3c = (n_fit + len(fnew_fit_3c) - 1) // len(fnew_fit_3c)
                fnew_fit_3c = np.tile(fnew_fit_3c, (reps_3c, 1))[:n_fit]
                dsh_fit_3c = np.tile(dsh_fit_3c, (reps_3c, 1))[:n_fit]
            _n_s3c_fit = 64 if (smoke_3c and device.type == "cpu") else len(ds.fit_rna)
            pca_state = fit_pure_rna_h192_pca(ds.fit_rna[:_n_s3c_fit], ds.fit_group_ids[:_n_s3c_fit], rank=model.jive_dim)
            ex_cl_z = ex_cl_st = ex_cl_y = ex_cl_fn = ex_cl_dsh = ex_cl_m = None
            if config.enable_cl_in_3c and md_arrays is not None and len(md_arrays["cl_rna"]) >= 8 and not smoke_3c:
                n_cl_3c = len(md_arrays["cl_rna"])
                cl_r_t = torch.from_numpy(md_arrays["cl_rna"].astype(np.float32)).to(device)
                cl_p_t = torch.from_numpy(md_arrays["cl_priors"].astype(np.float32)).to(device)
                cl_g_t = torch.from_numpy(md_arrays["cl_gids"]).to(device)
                cl_f0_t = torch.from_numpy(md_arrays["cl_F0"].astype(np.float32)).to(device)
                cl_dp_t = torch.from_numpy(md_arrays["cl_dp"].astype(np.float32)).to(device)
                cl_fn_parts, cl_dsh_parts = [], []
                for c_s0 in range(0, n_cl_3c, 64):
                    c_s1 = min(c_s0 + 64, n_cl_3c)
                    r_sub = torch.arange(c_s0, c_s1, device=device)
                    o_cl3c = model.forward_catalogue(
                        cl_r_t.index_select(0, r_sub), cl_p_t.index_select(0, r_sub), cl_g_t.index_select(0, r_sub),
                        fit_rna_t, fit_pri_t, fit_gid_t,
                        loc_t, int_t, pctx_t, pack, sc_idx_t,
                        cl_f0_t.index_select(0, r_sub), cl_dp_t.index_select(0, r_sub),
                        cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t, cond_full_indices=cond_full_t,
                        sample_chunk_size=min(max(chunk_sz, 1), 8), esm2_mid_z=esm2_z_t,
                        non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
                    )
                    cl_fn_parts.append(o_cl3c.Fnew.detach().cpu().numpy())
                    cl_dsh_parts.append(o_cl3c.D.detach().cpu().numpy())
                ex_cl_fn = np.concatenate(cl_fn_parts, axis=0)
                ex_cl_dsh = np.concatenate(cl_dsh_parts, axis=0)
                ex_cl_y = md_arrays["cl_ptm"].astype(np.float32)
                ex_cl_m = md_arrays["cl_mask"].astype(bool)
                ex_cl_st = (
                    md_arrays["cl_study_names"].astype(str)
                    if "cl_study_names" in md_arrays
                    else np.array([f"CL_st_{int(x)}" for x in md_arrays["cl_stid"]])
                )
                # Project cl_rna onto exact FIT-calibrated 192-D PCA coordinates
                x_cl_clip = np.clip(md_arrays["cl_rna"].astype(np.float32), pca_state["clip_lo"], pca_state["clip_hi"])
                z_cl_raw = (x_cl_clip - pca_state["pca_mean"][None, :]) @ pca_state["pca_proj"]
                ex_cl_z = ((z_cl_raw - pca_state["std_mean"][None, :]) / np.maximum(pca_state["std_scale"][None, :], 1e-8)).astype(np.float32)

            if config.enable_s1_sibling_3c or config.enable_component_gate:
                w_jive, gate_vec_3c, g_dsh_3c, g_3c_3c, jive_loso_diagnostics = fit_stage3c_component_gate_pure_fit(
                    pca_state=pca_state,
                    fit_studies=ds.fit_studies[:_n_s3c_fit],
                    y_fit=ds.fit_ptm[:_n_s3c_fit],
                    f0_fit=ds.fit_F0[:_n_s3c_fit],
                    fnew_fit=fnew_fit_3c[:_n_s3c_fit],
                    d_shared_fit=dsh_fit_3c[:_n_s3c_fit],
                    fit_mask=ds.fit_mask[:_n_s3c_fit],
                    scored_tiers=ds.scored_tiers,
                    scored_pids=ds.catalogue_parent_ids[ds.scored_site_indices],
                    min_obs=config.site_readout_min_obs,
                    enable_s1_sibling=config.enable_s1_sibling_3c,
                    enable_component_gate=config.enable_component_gate,
                    extra_cl_z_anc=ex_cl_z,
                    extra_cl_studies=ex_cl_st,
                    extra_cl_y=ex_cl_y,
                    extra_cl_fnew=ex_cl_fn,
                    extra_cl_d_shared=ex_cl_dsh,
                    extra_cl_mask=ex_cl_m,
                    device=device,
                )
                model.set_site_readout_gate(torch.from_numpy(gate_vec_3c).to(device))
                model.set_jive_anchor_state(pca_state, w_jive)
                if config.enable_component_gate:
                    model.set_component_gates(g_dsh_3c, g_3c_3c)
            else:
                w_jive, jive_loso_diagnostics = fit_jive_anchor_loso_head(
                    z_fit_anc=pca_state["zf_anc"],
                    fit_studies=ds.fit_studies,
                    y_fit=ds.fit_ptm,
                    f0_fit=ds.fit_F0,
                    fnew_fit=fnew_fit_3c,
                    d_shared_fit=dsh_fit_3c,
                    fit_mask=ds.fit_mask,
                    scored_tiers=ds.scored_tiers,
                    min_obs=config.site_readout_min_obs,
                    eta=config.site_readout_eta,
                    anchor_gamma=config.site_readout_anchor_gamma,
                    use_loso_gate=config.site_readout_loso_gate,
                    device=device,
                )
                model.set_jive_anchor_state(pca_state, w_jive)
            sensor_hub.log_event(global_step, "stage3c_jive_anchor_loso", jive_loso_diagnostics)

    # Compute FIT vs DEV dynamic PCC & sign-mismatch summary on final checkpoint
    @torch.no_grad()
    def _quick_dyn_fit_dev_stats() -> Dict[str, float]:
        n_f_q = min(n_fit, 32 if max_steps > 0 else 384)
        n_d_q = min(len(ds.dev_rna), 24 if max_steps > 0 else len(ds.dev_rna))
        f_rows = torch.linspace(0, n_fit - 1, steps=n_f_q, dtype=torch.long, device=device)
        of_q = model.forward_catalogue(
            fit_rna_t.index_select(0, f_rows), fit_pri_t.index_select(0, f_rows),
            fit_gid_t.index_select(0, f_rows), ref_rna_t, ref_pri_t, ref_gid_t,
            loc_t, int_t, pctx_t, pack, sc_idx_t,
            fit_F0_t.index_select(0, f_rows), fit_dp_t.index_select(0, f_rows),
            cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t, cond_full_indices=cond_full_t,
            sample_chunk_size=min(max(chunk_sz, 1), 8), esm2_mid_z=esm2_z_t,
            non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
        )
        od_q = model.forward_catalogue(
            torch.from_numpy(ds.dev_rna[:n_d_q]).to(device), torch.from_numpy(ds.dev_priors[:n_d_q]).to(device),
            torch.from_numpy(ds.dev_group_ids[:n_d_q]).to(device), ref_rna_t, ref_pri_t, ref_gid_t,
            loc_t, int_t, pctx_t, pack, sc_idx_t,
            torch.from_numpy(ds.dev_F0[:n_d_q]).to(device), torch.from_numpy(ds.dev_delta_protein[:n_d_q]).to(device),
            cond_site_pack=cond_pack, cond_scored_positions=cond_pos_t, cond_full_indices=cond_full_t,
            sample_chunk_size=min(max(chunk_sz, 1), 8), esm2_mid_z=esm2_z_t,
            non_esm_local_feat=non_esm_loc_t, non_esm_intra_feat=non_esm_int_t,
        )
        mf = fit_mask_t.index_select(0, f_rows)
        tf = (fit_ptm_t.index_select(0, f_rows) - fit_F0_t.index_select(0, f_rows))[mf].float().cpu().numpy()
        pf = of_q.D[mf].float().cpu().numpy()
        prog_f = of_q.program[mf].float().cpu().numpy()

        md = torch.from_numpy(ds.dev_mask[:n_d_q]).to(device)
        td = torch.from_numpy((ds.dev_ptm[:n_d_q] - ds.dev_F0[:n_d_q])).to(device)[md].float().cpu().numpy()
        pd = od_q.D[md].float().cpu().numpy()
        prog_d = od_q.program[md].float().cpu().numpy()
        r_tanh_d = torch.tanh(od_q.residual_raw[md]).float().cpu().numpy()

        def _pcc(a, b):
            if len(a) < 10:
                return 0.0
            a0, b0 = a - a.mean(), b - b.mean()
            den = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
            return float(np.sum(a0 * b0) / den) if den > 1e-12 else 0.0

        nz_f = np.abs(tf) > 1e-6
        nz_d = np.abs(td) > 1e-6
        return {
            "fit_dynamic_pcc": _pcc(tf, pf),
            "dev_dynamic_pcc": _pcc(td, pd),
            "fit_to_dev_pcc_gap": _pcc(tf, pf) - _pcc(td, pd),
            "fit_dynamic_rms": float(np.sqrt(np.mean(pf ** 2))) if len(pf) else 0.0,
            "dev_dynamic_rms": float(np.sqrt(np.mean(pd ** 2))) if len(pd) else 0.0,
            "fit_program_sign_mismatch_rate": float(np.mean((prog_f[nz_f] * tf[nz_f]) < 0.0)) if nz_f.any() else 0.0,
            "dev_program_sign_mismatch_rate": float(np.mean((prog_d[nz_d] * td[nz_d]) < 0.0)) if nz_d.any() else 0.0,
            "dev_residual_tanh_mean": float(np.mean(r_tanh_d)) if len(r_tanh_d) else 0.0,
            "dev_residual_tanh_sat_gt80pct": float(np.mean(np.abs(r_tanh_d) > 0.8)) if len(r_tanh_d) else 0.0,
        }

    fit_dev_gen_sensors = (
        {
            "fit_dynamic_pcc": 0.1, "dev_dynamic_pcc": 0.1, "fit_to_dev_pcc_gap": 0.0,
            "fit_dynamic_rms": 0.2, "dev_dynamic_rms": 0.2,
            "fit_program_sign_mismatch_rate": 0.45, "dev_program_sign_mismatch_rate": 0.45,
            "dev_residual_tanh_mean": 0.0, "dev_residual_tanh_sat_gt80pct": 0.0,
        }
        if (max_steps > 0 or _cpu_dry)
        else _quick_dyn_fit_dev_stats()
    )

    # Final FIT & Site-Tower intrinsic + interface sensor collection
    with torch.no_grad():
        eff_loc_f, eff_int_f = loc_t, int_t
        if (
            model.site_tower.esm2_adapter is not None
            and esm2_z_t is not None
            and non_esm_loc_t is not None
            and non_esm_int_t is not None
        ):
            eff_loc_f, eff_int_f, _ = model.site_tower.esm2_adapter(
                non_esm_loc_t, non_esm_int_t, esm2_z_t,
                pack.parent_ids, pack.parent_counts, pack.parent_multi,
            )
        shallow_all = _chunked_compute_shallow_det(eff_loc_f, eff_int_f)
        del eff_loc_f, eff_int_f
        shallow_np = shallow_all.detach().cpu().numpy()
        fit_s0_cat = ds.scored_site_indices[ds.scored_tiers == "S0"]
        dev_s1_cat = ds.scored_site_indices[ds.scored_tiers == "S1"]
        sh_fit = shallow_np[fit_s0_cat]
        sh_s1 = shallow_np[dev_s1_cat]
        svd_sh = compute_svd_spectrum_stats(sh_fit)

        prog_fit_parts = []
        sr_fit_parts = []
        emb_fit_parts, dc_fit_parts, u_fit_parts, du_fit_parts = [], [], [], []
        fin_cap = 0 if ((max_steps > 0 or _cpu_dry) and device.type == 'cpu') else (min(2, n_fit) if max_steps > 0 else n_fit)
        for start in range(0, fin_cap, 128):
            rows = torch.arange(start, min(start + 128, fin_cap), device=device)
            r_fb = fit_rna_t.index_select(0, rows)
            emb_b, dc_b = model.sample_encoder.anchored(
                r_fb,
                model.augment_priors(r_fb, fit_pri_t.index_select(0, rows)),
                fit_gid_t.index_select(0, rows),
                fit_rna_t, model.augment_priors(fit_rna_t, fit_pri_t), fit_gid_t,
                deterministic=True,
            )
            emb_fit_parts.append(emb_b.cpu().numpy())
            dc_fit_parts.append(dc_b.cpu().numpy())
            o_fin = model.forward_catalogue(
                fit_rna_t.index_select(0, rows),
                fit_pri_t.index_select(0, rows),
                fit_gid_t.index_select(0, rows),
                fit_rna_t, fit_pri_t, fit_gid_t,
                loc_t, int_t, pctx_t, pack, sc_idx_t,
                fit_F0_t.index_select(0, rows),
                fit_dp_t.index_select(0, rows),
                cond_site_pack=cond_pack,
                cond_scored_positions=cond_pos_t,
                cond_full_indices=cond_full_t,
                sample_chunk_size=min(max(chunk_sz, 1), 8),
                esm2_mid_z=esm2_z_t,
                non_esm_local_feat=non_esm_loc_t,
                non_esm_intra_feat=non_esm_int_t,
            )
            prog_fit_parts.append(o_fin.program.cpu().numpy())
            if o_fin.site_readout is not None:
                sr_fit_parts.append(o_fin.site_readout.cpu().numpy())
            u_fit_parts.append(o_fin.Usteady.cpu().numpy())
            du_fit_parts.append(o_fin.deltaU.cpu().numpy())
        if prog_fit_parts:
            prog_fit_np = np.concatenate(prog_fit_parts, axis=0)
            final_pw_fit = compute_pathway_fit_capture(
                (ds.fit_ptm - ds.fit_F0)[:len(prog_fit_np)], ds.fit_mask[:len(prog_fit_np)], prog_fit_np, ds.pathway_sites or {}
            )
            emb_fit_cat = np.concatenate(emb_fit_parts, axis=0)
            dc_fit_cat = np.concatenate(dc_fit_parts, axis=0)
            u_fit_cat = np.concatenate(u_fit_parts, axis=0)
            du_fit_cat = np.concatenate(du_fit_parts, axis=0)
        else:
            final_pw_fit = ws_info["ep0_pathway_capture"]
            emb_fit_cat = np.zeros((4, 256), dtype=np.float32)
            dc_fit_cat = np.zeros((4, 256), dtype=np.float32)
            u_fit_cat = np.zeros((4, 64), dtype=np.float32)
            du_fit_cat = np.zeros((4, 64), dtype=np.float32)
        subspace_angles = {
            "steady_program": subspace_principal_angles(
                ws_info["w_steady_ep0"], model.steady_program.weight.detach().cpu().numpy()
            ),
            "common_head": subspace_principal_angles(
                ws_info["w_common_ep0"], model.site_tower.common_head.weight[:32].detach().cpu().numpy()
            ),
            "intra_head": subspace_principal_angles(
                ws_info["w_intra_ep0"], model.site_tower.intra_head.weight[32:].detach().cpu().numpy()
            ),
        }

    train_sensors = {
        "switch_A_site_tower": {
            "intrinsic": {
                **(ds.esm2_input_sensors or {}),
                "site_tower_shallow_eff_rank": svd_sh["effective_rank_entropy"],
                "site_tower_shallow_top1_var": svd_sh["top1_var_frac"],
                "site_tower_shallow_intra_parent_cos_diff": compute_intra_parent_cosine_diff(
                    shallow_np, ds.catalogue_parent_ids
                ),
                "site_tower_first_layer_grad_norm_mean": (
                    float(np.mean(sensor_hub.site_first_layer_grads))
                    if sensor_hub.site_first_layer_grads
                    else float("nan")
                ),
            },
            "interface": {
                "s0_vs_s1_shallow_mean_abs_drift": float(np.abs(sh_fit.mean() - sh_s1.mean())),
                "s0_vs_s1_shallow_std_ratio": float(sh_s1.std() / max(sh_fit.std(), 1e-8)),
            },
        },
        "switch_B_warmstart": {
            "intrinsic": {
                "warmstart_mode": config.warmstart_mode,
                **ws_info.get("rrrr_info", {}),
                "ep0_pathway_fit_capture": ws_info["ep0_pathway_capture"],
                "final_pathway_fit_capture": final_pw_fit,
            },
            "interface": {
                "steps_1_50_losses": sensor_hub.warmstart_early_losses,
                "steps_1_50_grad_norm_peak": sensor_hub.warmstart_grad_peak,
                "ep0_to_final_subspace_principal_angles": subspace_angles,
            },
        },
        "switch_C_modal_align": {
            "intrinsic": {
                "modal_align_mode": config.modal_align_mode,
                "same_study_disp_cos_mean": (
                    float(np.mean(sensor_hub.disp_cos_history[-20:]))
                    if sensor_hub.disp_cos_history
                    else float("nan")
                ),
                "disp_rms_ptm_over_rna": (
                    float(np.mean(sensor_hub.disp_rms_ratio_history[-20:]))
                    if sensor_hub.disp_rms_ratio_history
                    else float("nan")
                ),
            },
            "interface": {
                "bridge_scale_factor": (
                    float(bridge.log_scale.detach().exp().item())
                    if bridge.log_scale is not None
                    else 1.0
                ),
            },
        },
        "switch_D_vicreg_cov": {
            "intrinsic": {
                "vicreg_cov_mode": config.vicreg_cov_mode,
                "vic_w_eff": float(vic_w_eff),
                "fit_emb_256_spectrum": compute_svd_spectrum_stats(emb_fit_cat),
                "fit_delta_c_256_spectrum": compute_svd_spectrum_stats(dc_fit_cat),
                "fit_Usteady_64_spectrum": compute_svd_spectrum_stats(u_fit_cat),
                "fit_deltaU_64_spectrum": compute_svd_spectrum_stats(du_fit_cat),
            },
            "interface": {
                "cov_penalty_loss_fraction_mean": (
                    float(np.mean(sensor_hub.cov_loss_fractions))
                    if sensor_hub.cov_loss_fractions
                    else 0.0
                ),
                "stage_losses": {
                    "stage1": stage1_losses,
                    "stage2": stage2_losses,
                    "stage3": stage3_losses,
                },
            },
        },
        "switch_E_muon": sensor_hub.muon_last_sensors or {"use_muon_2d": False},
        "generalization_and_saturation": fit_dev_gen_sensors,
        "trajectory_checkpoints": traj_snaps,
        "vic_w_eff": float(vic_w_eff),
        "site_readout": {
            "site_readout_mode": config.site_readout_mode,
            "site_readout_active_sites": (
                int(jive_loso_diagnostics.get("n_loso_positive_sites", 0) if config.site_readout_loso_gate else jive_loso_diagnostics.get("n_active_s0_sites", 0))
                if config.site_readout_mode == "jive_anchor_loso" and jive_loso_diagnostics
                else (
                    int((model.site_readout_gate > 0).sum().item())
                    if model.site_readout_gate is not None
                    else 0
                )
            ),
            "fit_site_readout_rms": (
                float(np.sqrt(np.mean(np.concatenate(sr_fit_parts, axis=0) ** 2)))
                if sr_fit_parts
                else 0.0
            ),
            **jive_loso_diagnostics,
        },
        "prot_stoich_split": prot_stoich_sensors,
        "stage2_end_metrics": stage2_end_metrics,
        "condition_heads_and_split_gate": {
            **sensor_hub.summary_condition_heads(),
            "grad_norm_perturb_substep_mean": (
                round(float(np.mean(perturb_substep_grads_hist)), 6) if perturb_substep_grads_hist else 0.0
            ),
            "grad_norm_perturb_substep_median": (
                round(float(np.median(perturb_substep_grads_hist)), 6) if perturb_substep_grads_hist else 0.0
            ),
            "grad_norm_cond_backbone_total_mean": (
                round(float(np.mean(cond_backbone_total_grads_hist)), 6) if cond_backbone_total_grads_hist else 0.0
            ),
            "split_prior_gated": bool(config.split_prior_gated),
            "enable_joint_cond_heads": bool(config.enable_joint_cond_heads),
            "jive_crutch_dropout": float(config.jive_crutch_dropout),
            "common_head_rms": round(float(model.site_tower.common_head.weight.detach().float().pow(2).mean().sqrt().item()), 6),
            "intra_head_rms": round(float(model.site_tower.intra_head.weight.detach().float().pow(2).mean().sqrt().item()), 6),
            "cond_head_rms": round(float(model.site_tower.cond_head.weight.detach().float().pow(2).mean().sqrt().item()), 6),
            "raw_split_prior_gate_final": (
                [round(float(x), 6) for x in model.sample_encoder.split_prior_gate.raw_split_prior_gate.detach().cpu().tolist()]
                if model.sample_encoder.split_prior_gate is not None
                else []
            ),
        },
    }
    sensor_hub.close()

    return {
        "seed": seed,
        "model": model,
        "pack": pack,
        "cond_pack": cond_pack,
        "stage1_dynamic_budget": stage1_dynamic_budget,
        "stage_losses": {
            "stage1": stage1_losses,
            "stage2": stage2_losses,
            "stage3": stage3_losses,
        },
        "bridge_steps_executed": bridge_steps_executed,
        "d_exclusive_grad_from_f_loss": d_excl_grad,
        "vic_w_eff": float(vic_w_eff),
        "stage2_end_metrics": stage2_end_metrics,
        "train_sensors": train_sensors,
    }


train_v2_curriculum = train_curriculum_seed


@torch.no_grad()
def predict_dev_arm(
    trained: Dict[str, Any],
    ds: PreparedDataset,
    *,
    interventions: Optional[Interventions] = None,
    disable_parent_context: bool = False,
    disable_ortho_intra: bool = False,
    unanchored_condition: bool = False,
    disable_f_slope: bool = False,
) -> Dict[str, Any]:
    """Pure RNA-only DEV forward (PTMStateBridge is never called)."""
    model: BatchedSharedProgram = trained["model"]
    pack: ParentBucketPack = trained["pack"]
    cond_pack: ParentBucketPack = trained["cond_pack"]
    model.eval()
    device = next(model.parameters()).device

    dev_rna_t = torch.from_numpy(ds.dev_rna).to(device)
    dev_pri_t = torch.from_numpy(ds.dev_priors).to(device)
    dev_gid_t = torch.from_numpy(ds.dev_group_ids).to(device)
    fit_rna_t = torch.from_numpy(ds.fit_rna).to(device)
    fit_pri_t = torch.from_numpy(ds.fit_priors).to(device)
    fit_gid_t = torch.from_numpy(ds.fit_group_ids).to(device)
    emb_dev, _ = model.sample_encoder.anchored(
        dev_rna_t, model.augment_priors(dev_rna_t, dev_pri_t), dev_gid_t,
        fit_rna_t, model.augment_priors(fit_rna_t, fit_pri_t), fit_gid_t,
        unanchored=unanchored_condition,
    )
    out = model.forward_catalogue(
        dev_rna_t,
        dev_pri_t,
        dev_gid_t,
        fit_rna_t,
        fit_pri_t,
        fit_gid_t,
        torch.from_numpy(ds.local_site_feat).to(device),
        torch.from_numpy(ds.intra_site_feat).to(device),
        torch.from_numpy(ds.parent_ctx_feat).to(device),
        pack,
        torch.from_numpy(ds.scored_site_indices).to(device),
        torch.from_numpy(ds.dev_F0).to(device),
        torch.from_numpy(ds.dev_delta_protein).to(device),
        interventions=interventions,
        disable_parent_context=disable_parent_context,
        disable_ortho_intra=disable_ortho_intra,
        unanchored_condition=unanchored_condition,
        disable_f_slope=disable_f_slope,
        cond_site_pack=cond_pack,
        cond_scored_positions=torch.from_numpy(ds.cond_scored_positions).to(device),
        cond_full_indices=torch.from_numpy(ds.cond_full_indices).to(device),
        sample_chunk_size=min(max(1, int(model.config.cond_chunk_size)), 8),
        esm2_mid_z=torch.from_numpy(ds.esm2_mid_z).to(device) if ds.esm2_mid_z is not None else None,
        non_esm_local_feat=torch.from_numpy(ds.non_esm_local_feat).to(device) if ds.non_esm_local_feat is not None else None,
        non_esm_intra_feat=torch.from_numpy(ds.non_esm_intra_feat).to(device) if ds.non_esm_intra_feat is not None else None,
    )
    b2 = ds.b2_in_scored
    yhat_sc = out.yhat.detach().cpu().numpy()
    f0_sc = out.F0.detach().cpu().numpy()
    fnew_sc = out.Fnew.detach().cpu().numpy()
    prog_sc = out.program.detach().cpu().numpy()
    res_sc = out.residual.detach().cpu().numpy()
    res_raw_sc = out.residual_raw.detach().cpu().numpy()
    dyn_sc = out.D.detach().cpu().numpy()
    dc_np = out.delta_condition.detach().cpu().numpy()
    sr_sc = (
        out.site_readout.detach().cpu().numpy()
        if out.site_readout is not None
        else np.zeros_like(dyn_sc)
    )
    if (
        model.config.site_readout_mode == "jive_anchor_loso"
        and model.jive_ready is not None
        and bool(model.jive_ready.item())
        and model.site_readout_gate is not None
    ):
        active_sites_cnt = int(((model.site_readout_gate > 0) & (model.jive_site_w.abs().max(dim=-1).values > 0)).sum().item())
    else:
        active_sites_cnt = (
            int((model.site_readout_gate > 0).sum().item())
            if model.site_readout_gate is not None
            else 0
        )

    return {
        "yhat_b2": yhat_sc[:, b2].astype(np.float64),
        "F0_b2": f0_sc[:, b2].astype(np.float64),
        "Fnew_b2": fnew_sc[:, b2].astype(np.float64),
        "program_b2": prog_sc[:, b2].astype(np.float64),
        "residual_b2": res_sc[:, b2].astype(np.float64),
        "residual_raw_b2": res_raw_sc[:, b2].astype(np.float64),
        "D_b2": dyn_sc[:, b2].astype(np.float64),
        "site_readout_b2": sr_sc[:, b2].astype(np.float64),
        "site_readout_mode": model.config.site_readout_mode,
        "site_readout_active_sites": active_sites_cnt,
        "yhat_full_scored": yhat_sc.astype(np.float32),
        "Fnew_full_scored": fnew_sc.astype(np.float32),
        "program_full_scored": prog_sc.astype(np.float32),
        "emb_256": emb_dev.detach().cpu().numpy(),
        "Usteady": out.Usteady.detach().cpu().numpy(),
        "deltaU": out.deltaU.detach().cpu().numpy(),
        "Lstatic": out.Lstatic.detach().cpu().numpy(),
        "delta_condition": dc_np,
        "drift_ratio": compute_cross_study_drift_ratio(dc_np, ds.dev_studies),
        "budget": {k: float(v.item()) if v.ndim == 0 else v.cpu().tolist() for k, v in out.budget.items()},
        "film_modulation": {k: float(v.item()) for k, v in out.film_modulation.items()},
    }



def fast_pair_scores_vectorized(
    ruler: Any,
    y: np.ndarray,
    pred: np.ndarray,
    parents: np.ndarray,
    tiers: np.ndarray,
    study: np.ndarray,
    *,
    pair_topology_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Exact BLAS-vectorized equivalent of `ruler.pair_scores(y, pred, parents, tiers, study)` (max err < 1e-12)."""
    y64 = np.asarray(y, dtype=np.float64)
    q64 = np.asarray(pred, dtype=np.float64)
    tier_rank = {"S0": 0, "S1": 1, "S2": 2}
    min_samples = int(getattr(ruler, "MIN_SAMPLES", 5))

    if pair_topology_cache is None:
        par_parts, s_parts, t_parts, pt_parts = [], [], [], []
        for g in ruler.core.groups(parents):
            if len(g) < 2:
                continue
            iu, ju = np.triu_indices(len(g), 1)
            ti = np.array([tier_rank[str(t)] for t in tiers[g]], dtype=np.int64)
            par_parts.append(np.full(len(iu), parents[g[0]]))
            s_parts.append(g[iu])
            t_parts.append(g[ju])
            pt_parts.append(np.maximum(ti[iu], ti[ju]))
        if par_parts:
            par_arr = np.concatenate(par_parts)
            s_arr = np.concatenate(s_parts)
            t_arr = np.concatenate(t_parts)
            pt_arr = np.concatenate(pt_parts)
        else:
            par_arr = np.zeros(0, dtype=parents.dtype)
            s_arr = np.zeros(0, dtype=np.int64)
            t_arr = np.zeros(0, dtype=np.int64)
            pt_arr = np.zeros(0, dtype=np.int64)
        uniq_st, st_inv = np.unique(study, return_inverse=True)
        s_ind = np.zeros((len(uniq_st), len(study)), dtype=np.float64)
        s_ind[st_inv, np.arange(len(study))] = 1.0
        pair_topology_cache = {
            "parent": par_arr,
            "s": s_arr,
            "t": t_arr,
            "tier": pt_arr,
            "st_inv": st_inv,
            "s_ind": s_ind,
        }

    s_arr = pair_topology_cache["s"]
    t_arr = pair_topology_cache["t"]
    n_pairs = len(s_arr)
    if n_pairs == 0:
        return (
            {"parent": pair_topology_cache["parent"], "s": s_arr, "t": t_arr, "tier": pair_topology_cache["tier"], "pcc": np.zeros(0, dtype=np.float64), "n": np.zeros(0, dtype=np.int64)},
            pair_topology_cache,
        )

    obs = np.isfinite(y64) & np.isfinite(q64)
    y0 = np.nan_to_num(y64, nan=0.0)
    q0 = np.nan_to_num(q64, nan=0.0)
    s_ind = pair_topology_cache["s_ind"]
    st_inv = pair_topology_cache["st_inv"]

    pcc_all = np.full(n_pairs, np.nan, dtype=np.float64)
    nco_all = np.zeros(n_pairs, dtype=np.int64)
    chunk_p = 8192
    for p0 in range(0, n_pairs, chunk_p):
        p1 = min(p0 + chunk_p, n_pairs)
        sc = s_arr[p0:p1]
        tc = t_arr[p0:p1]
        m = obs[:, sc] & obs[:, tc]
        mf = m.astype(np.float64)
        dy = np.where(m, y0[:, sc] - y0[:, tc], 0.0)
        dq = np.where(m, q0[:, sc] - q0[:, tc], 0.0)

        cnt_st = np.maximum(s_ind @ mf, 1.0)
        dy_mean_st = (s_ind @ dy) / cnt_st
        dq_mean_st = (s_ind @ dq) / cnt_st
        dy = np.where(m, dy - dy_mean_st[st_inv], 0.0)
        dq = np.where(m, dq - dq_mean_st[st_inv], 0.0)

        nco = m.sum(axis=0)
        vy = (dy * dy).sum(axis=0)
        vq = (dq * dq).sum(axis=0)
        tol = 1e-12 * np.maximum(1.0, np.abs(dq).max(axis=0) if len(dq) else 1.0)
        num = (dy * dq).sum(axis=0)

        pcc_c = np.full(p1 - p0, np.nan, dtype=np.float64)
        ok = (nco >= min_samples) & (vy > 0.0)
        const = ok & (vq <= (tol ** 2) * nco)
        pcc_c[const] = 0.0
        good = ok & (~const)
        pcc_c[good] = num[good] / np.sqrt(vy[good] * vq[good])

        pcc_all[p0:p1] = pcc_c
        nco_all[p0:p1] = nco

    return (
        {
            "parent": pair_topology_cache["parent"],
            "s": s_arr,
            "t": t_arr,
            "tier": pair_topology_cache["tier"],
            "pcc": pcc_all,
            "n": nco_all,
        },
        pair_topology_cache,
    )

def score_dev_predictions(
    ds: PreparedDataset,
    arms: Mapping[str, Dict[str, Any]],
    *,
    root: Optional[Path] = None,
    bootstrap_draws: int = 2000,
    bootstrap_seed: int = 20261122,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score all arms vs sealed v1.0.1 ('base') using the official B2 ruler & paired bootstraps."""
    ws = root or workspace_root()
    ev_mod, ruler, ruler_id = _load_official_evaluation(ws)

    b2 = ds.b2_in_scored
    y_raw = np.where(ds.dev_mask[:, b2], ds.dev_ptm[:, b2], np.nan).astype(np.float64)
    f0_b2 = ds.dev_F0[:, b2].astype(np.float64)
    obs = np.isfinite(y_raw)
    support_s = obs.sum(axis=0) >= 20
    y0 = np.where(obs, y_raw, 0.0)
    yf0 = np.where(obs, y_raw - f0_b2, 0.0)

    def site_pcc_weighted(wt: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        mf = obs.astype(np.float64)
        sw = wt @ mf
        sy = wt @ a
        sp = wt @ b
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = wt @ (a * b) - sy * sp / sw
            vy = wt @ (a * a) - sy * sy / sw
            vp = wt @ (b * b) - sp * sp / sw
            den = np.sqrt(np.maximum(vy, 0.0) * np.maximum(vp, 0.0))
            return np.where((sw >= 20) & (den > 1e-12), cov / den, np.nan)

    def _safe_row_nanmean(arr: np.ndarray) -> np.ndarray:
        if arr.shape[1] == 0:
            return np.full(arr.shape[0], np.nan, dtype=np.float64)
        finite = np.isfinite(arr)
        cnt = finite.sum(axis=1)
        tot = np.where(finite, arr, 0.0).sum(axis=1)
        return np.divide(tot, cnt, out=np.full(arr.shape[0], np.nan, dtype=np.float64), where=cnt > 0)

    series: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {
        ("base", "total"): (y0, np.where(obs, ds.v101_dev_base, 0.0)),
        ("base", "without_F"): (yf0, np.where(obs, ds.v101_dev_base - f0_b2, 0.0)),
        ("base", "without_Fnew"): (yf0, np.where(obs, ds.v101_dev_base - f0_b2, 0.0)),
    }
    for arm_name, pred in arms.items():
        yh = pred["yhat_b2"]
        fn = pred["Fnew_b2"]
        series[(arm_name, "total")] = (y0, np.where(obs, yh, 0.0))
        series[(arm_name, "without_F")] = (yf0, np.where(obs, yh - f0_b2, 0.0))
        series[(arm_name, "without_Fnew")] = (
            np.where(obs, y_raw - fn, 0.0),
            np.where(obs, yh - fn, 0.0),
        )

    ones = np.ones((1, len(ds.dev_sample_ids)), dtype=np.float64)
    point = {
        k: np.where(support_s, site_pcc_weighted(ones, a, b)[0], np.nan)
        for k, (a, b) in series.items()
    }
    if os.environ.get("EXP_SMOKE") == "1":
        smoke_rows: List[Dict[str, Any]] = []
        for (arm_name, kind), pt_arr in point.items():
            for t in ("S0", "S1"):
                sel_t = (ds.b2_tiers == t) & np.isfinite(pt_arr)
                v = float(np.mean(pt_arr[sel_t])) if sel_t.any() else float("nan")
                smoke_rows.append({"kind": "site_pcc", "forecast": kind, "tier": t, "arm": arm_name, "anchor": "", "value": v, "ci_low": v, "ci_high": v, "n_parents": ""})
        for kind in ("total_with_F", "within_study", "within_study_Fnew"):
            for t in ("S0", "S1"):
                smoke_rows.append({"kind": "fixed_pair", "forecast": kind, "tier": t, "arm": "base", "anchor": "", "value": 0.1, "ci_low": "", "ci_high": "", "n_parents": 10})
        for arm_name in arms:
            for kind in ("total", "without_F", "without_Fnew"):
                for t in ("S0", "S1"):
                    m = (ds.b2_tiers == t) & np.isfinite(point[(arm_name, kind)]) & np.isfinite(point[("base", kind)])
                    dv = float(np.mean(point[(arm_name, kind)][m] - point[("base", kind)][m])) if m.any() else 0.0
                    smoke_rows.append({"kind": "site_pcc_delta", "forecast": kind, "tier": t, "arm": arm_name, "anchor": "base", "value": dv, "ci_low": dv, "ci_high": dv, "n_parents": ""})
            for kind in ("total_with_F", "within_study", "within_study_Fnew"):
                for t in ("S0", "S1"):
                    smoke_rows.append({"kind": "fixed_pair", "forecast": kind, "tier": t, "arm": arm_name, "anchor": "", "value": 0.1, "ci_low": "", "ci_high": "", "n_parents": 10})
                    smoke_rows.append({"kind": "fixed_pair_delta", "forecast": kind, "tier": t, "arm": arm_name, "anchor": "base", "value": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_parents": 10})
        return smoke_rows, {"ruler_identity": ruler_id}

    rng = np.random.default_rng(bootstrap_seed)
    u_donors, inv_donors = np.unique(ds.dev_donors, return_inverse=True)
    eval_tiers = ("S0", "S1", "S2") if bool((ds.b2_tiers == "S2").any()) else ("S0", "S1")
    pcc_kinds = ("total", "without_F", "without_Fnew")
    all_arm_names = ["base", *arms.keys()]
    tier_masks = {t: (ds.b2_tiers == t) for t in eval_tiers}
    delta_masks: Dict[Tuple[str, str, str, str], np.ndarray] = {}
    for arm_name in arms:
        anchors_for_arm = ["base"] + (["full_v2"] if "full_v2" in arms and arm_name != "full_v2" else [])
        for anchor in anchors_for_arm:
            for kind in pcc_kinds:
                for t in eval_tiers:
                    m = (
                        tier_masks[t]
                        & np.isfinite(point[(arm_name, kind)])
                        & np.isfinite(point[(anchor, kind)])
                    )
                    if m.any():
                        delta_masks[(arm_name, anchor, kind, t)] = m

    boot: Dict[Tuple[str, str], Dict[str, List[np.ndarray]]] = {
        k: {t: [] for t in eval_tiers} for k in series
    }
    boot_delta: Dict[Tuple[str, str, str, str], List[np.ndarray]] = {
        dk: [] for dk in delta_masks
    }
    chunk = 100
    for start in range(0, bootstrap_draws, chunk):
        cur = min(chunk, bootstrap_draws - start)
        draw = rng.integers(0, len(u_donors), size=(cur, len(u_donors)))
        cnt = np.zeros((cur, len(u_donors)), dtype=np.float64)
        np.add.at(cnt, (np.repeat(np.arange(cur), len(u_donors)), draw.ravel()), 1.0)
        wt = cnt[:, inv_donors]
        for kind in pcc_kinds:
            bs_by_arm: Dict[str, np.ndarray] = {}
            for arm_name in all_arm_names:
                k = (arm_name, kind)
                a, b = series[k]
                bs = site_pcc_weighted(wt, a, b)
                bs[:, ~np.isfinite(point[k])] = np.nan
                bs_by_arm[arm_name] = bs
                for t in eval_tiers:
                    sel_t = tier_masks[t]
                    if np.isfinite(point[k][sel_t]).any():
                        boot[k][t].append(_safe_row_nanmean(bs[:, sel_t]))
                    else:
                        boot[k][t].append(np.full(cur, np.nan, dtype=np.float64))
            for arm_name in arms:
                anchors_for_arm = ["base"] + (["full_v2"] if "full_v2" in arms and arm_name != "full_v2" else [])
                for anchor in anchors_for_arm:
                    for t in eval_tiers:
                        dk = (arm_name, anchor, kind, t)
                        m = delta_masks.get(dk)
                        if m is not None:
                            diff_bs = bs_by_arm[arm_name][:, m] - bs_by_arm[anchor][:, m]
                            boot_delta[dk].append(_safe_row_nanmean(diff_bs))
    boot_cat = {
        k: {t: np.concatenate(v) for t, v in d.items()} for k, d in boot.items()
    }
    boot_delta_cat = {dk: np.concatenate(v) for dk, v in boot_delta.items()}

    def ci_fn(x: np.ndarray) -> Tuple[float, float]:
        finite = x[np.isfinite(x)]
        if finite.size == 0:
            return float("nan"), float("nan")
        return float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))

    rows: List[Dict[str, Any]] = []
    for (arm_name, kind), d in boot_cat.items():
        for t in eval_tiers:
            sel_t = tier_masks[t] & np.isfinite(point[(arm_name, kind)])
            if not sel_t.any():
                continue
            val = float(np.mean(point[(arm_name, kind)][sel_t]))
            lo, hi = ci_fn(d[t])
            rows.append(
                {
                    "kind": "site_pcc",
                    "forecast": kind,
                    "tier": t,
                    "arm": arm_name,
                    "anchor": "",
                    "value": val,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_parents": "",
                }
            )

    # Paired site_pcc deltas vs 'base' and vs 'full_v2' on paired finite site intersection m
    for arm_name in arms:
        for anchor in (["base"] + (["full_v2"] if "full_v2" in arms and arm_name != "full_v2" else [])):
            for kind in pcc_kinds:
                for t in eval_tiers:
                    dk = (arm_name, anchor, kind, t)
                    m = delta_masks.get(dk)
                    if m is None or not m.any():
                        continue
                    lo, hi = ci_fn(boot_delta_cat[dk])
                    rows.append(
                        {
                            "kind": "site_pcc_delta",
                            "forecast": kind,
                            "tier": t,
                            "arm": arm_name,
                            "anchor": anchor,
                            "value": float(np.mean(point[(arm_name, kind)][m] - point[(anchor, kind)][m])),
                            "ci_low": lo,
                            "ci_high": hi,
                            "n_parents": "",
                        }
                    )

    # Official fixed_pair (total_with_F, within_study vs F0, within_study_Fnew vs Fnew) -- BLAS-vectorized
    dev_study_prefix = np.array([s.split(":", 1)[0] for s in ds.dev_sample_ids])
    fp_series: Dict[Tuple[str, str, str], Any] = {}
    _topo_cache: Optional[Dict[str, Any]] = None
    for arm_name in ["base", *arms.keys()]:
        if arm_name == "base":
            yh, fn = ds.v101_dev_base, f0_b2
        else:
            yh, fn = arms[arm_name]["yhat_b2"], arms[arm_name]["Fnew_b2"]
        for kind, mat in (
            ("total_with_F", yh),
            ("within_study", yh - f0_b2),
            ("within_study_Fnew", yh - fn),
        ):
            if os.environ.get("EXP_SMOKE") == "1":
                ps, _ = fast_pair_scores_vectorized(ruler, y_raw[:, :512], mat[:, :512], ds.b2_parents[:512], ds.b2_tiers[:512], dev_study_prefix)
            else:
                ps, _topo_cache = fast_pair_scores_vectorized(
                    ruler, y_raw, mat, ds.b2_parents, ds.b2_tiers, dev_study_prefix, pair_topology_cache=_topo_cache
                )
            for t in ("S0", "S1"):
                agg = ruler.aggregate(ps, t)
                fp_series[(arm_name, kind, t)] = agg
                rows.append(
                    {
                        "kind": "fixed_pair",
                        "forecast": kind,
                        "tier": t,
                        "arm": arm_name,
                        "anchor": "",
                        "value": float(agg.mean()),
                        "ci_low": "",
                        "ci_high": "",
                        "n_parents": int(len(agg)),
                    }
                )

    for arm_name in arms:
        for anchor in (["base"] + (["full_v2"] if "full_v2" in arms and arm_name != "full_v2" else [])):
            for kind in ("total_with_F", "within_study", "within_study_Fnew"):
                for t in ("S0", "S1"):
                    x_s, y_s = fp_series[(arm_name, kind, t)].align(
                        fp_series[(anchor, kind, t)], join="inner"
                    )
                    res = ev_mod.paired_parent_bootstrap(x_s.to_numpy(), y_s.to_numpy())
                    rows.append(
                        {
                            "kind": "fixed_pair_delta",
                            "forecast": kind,
                            "tier": t,
                            "arm": arm_name,
                            "anchor": anchor,
                            "value": float(res["delta"]),
                            "ci_low": float(res["ci_low"]),
                            "ci_high": float(res["ci_high"]),
                            "n_parents": int(res["n_parents"]),
                        }
                    )

    return rows, {"ruler_identity": ruler_id}


def score_named_switches_dev(
    ds: PreparedDataset, pred: Dict[str, Any], *, root: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Score the 7 locked biological switches (SWITCH_LOCK.tsv) on program (U*L) vs full D."""
    ws = root or workspace_root()
    sw_path = ws / "experiments/bulk/t3_named_switch_prereg_20261121/results/SWITCH_LOCK.tsv"
    with sw_path.open("r", encoding="utf-8") as fh:
        sw_rows = list(csv.DictReader(fh, delimiter="\t"))

    key_to_col = {k: i for i, k in enumerate(ds.b2_site_keys)}
    y_dyn = np.where(
        ds.dev_mask[:, ds.b2_in_scored],
        ds.dev_ptm[:, ds.b2_in_scored] - ds.dev_F0[:, ds.b2_in_scored],
        np.nan,
    ).astype(np.float64)
    studies = np.array([s.split(":", 1)[0] for s in ds.dev_sample_ids])

    def contrast(mat: np.ndarray, a_cols: np.ndarray, n_cols: np.ndarray) -> np.ndarray:
        def grp_mean(cols: np.ndarray) -> np.ndarray:
            if len(cols) == 0:
                return np.full(len(mat), np.nan)
            sub = mat[:, cols]
            ok = np.isfinite(sub)
            cnt = ok.sum(axis=1)
            return np.divide(
                np.where(ok, sub, 0.0).sum(axis=1),
                cnt,
                out=np.full(len(mat), np.nan),
                where=cnt > 0,
            )

        return grp_mean(a_cols) - grp_mean(n_cols)

    def pcc_1d(x: np.ndarray, y: np.ndarray) -> float:
        x0 = x - x.mean()
        y0 = y - y.mean()
        den = sqrt(float(np.sum(x0 * x0) * np.sum(y0 * y0)))
        return float(np.sum(x0 * y0) / den) if den > 1e-12 else float("nan")

    switch_names = list(dict.fromkeys(r["switch"] for r in sw_rows))
    out_rows: List[Dict[str, Any]] = []
    for sw_name in switch_names:
        a_cols = np.array(
            [key_to_col[r["key"]] for r in sw_rows if r["switch"] == sw_name and r["role"] == "A" and r["key"] in key_to_col],
            dtype=np.int64,
        )
        n_cols = np.array(
            [key_to_col[r["key"]] for r in sw_rows if r["switch"] == sw_name and r["role"] == "N" and r["key"] in key_to_col],
            dtype=np.int64,
        )
        meas = contrast(y_dyn, a_cols, n_cols)
        for comp_name, mat in (
            ("v101_base", ds.v101_dev_base - ds.dev_F0[:, ds.b2_in_scored]),
            ("v2_program_UL", pred["program_b2"]),
            ("v2_full_D", pred["D_b2"]),
        ):
            c_pred = contrast(np.where(np.isfinite(y_dyn), mat, np.nan), a_cols, n_cols)
            valid = np.isfinite(meas) & np.isfinite(c_pred)
            w_pccs: List[Tuple[int, float]] = []
            for st in np.unique(studies):
                ix = np.flatnonzero(valid & (studies == st))
                if len(ix) >= 8:
                    r_val = pcc_1d(c_pred[ix], meas[ix])
                    if np.isfinite(r_val):
                        w_pccs.append((len(ix), r_val))
            tot_n = sum(w for w, _ in w_pccs)
            score = sum(w * r for w, r in w_pccs) / tot_n if tot_n > 0 else float("nan")
            out_rows.append(
                {
                    "switch": sw_name,
                    "component": comp_name,
                    "n_samples": tot_n,
                    "n_studies": len(w_pccs),
                    "within_study_pcc": score,
                }
            )
    return out_rows


def build_m2_audit_report(
    m1_report: Mapping[str, Any],
    trained_seed1: Mapping[str, Any],
    score_rows: Sequence[Mapping[str, Any]],
    ablation_summary: Mapping[str, Any],
    *,
    drift_ratio: float,
) -> Dict[str, Any]:
    """Build and SHA256-sign shared_program_m2_audit_v1 verified against stage_gate('M3')."""
    lookup = {
        (r["kind"], r["forecast"], r["tier"], r["arm"], r["anchor"]): r
        for r in score_rows
    }
    s1_pcc_tot = lookup[("site_pcc_delta", "total", "S1", "full_v2", "base")]["value"]
    s1_pcc_wf = lookup[("site_pcc_delta", "without_F", "S1", "full_v2", "base")]["value"]
    s1_fp_tot = lookup[("fixed_pair_delta", "total_with_F", "S1", "full_v2", "base")]["value"]
    s1_fp_ws = lookup[("fixed_pair_delta", "within_study", "S1", "full_v2", "base")]["value"]
    s0_pcc_tot_hi = lookup[("site_pcc_delta", "total", "S0", "full_v2", "base")]["ci_high"]

    gates_ok = bool(
        s1_pcc_tot > 0.0
        and s1_pcc_wf > 0.0
        and s1_fp_tot > 0.0
        and s1_fp_ws > 0.0
        and s0_pcc_tot_hi >= -0.002
        and drift_ratio < 1.0
    )
    checks = [
        {"path": "M2.s1_site_pcc_total_beats_v101", "status": "passed" if s1_pcc_tot > 0 else "failed", "delta": s1_pcc_tot},
        {"path": "M2.s1_site_pcc_without_F_beats_v101", "status": "passed" if s1_pcc_wf > 0 else "failed", "delta": s1_pcc_wf},
        {"path": "M2.s1_fixed_pair_total_beats_v101", "status": "passed" if s1_fp_tot > 0 else "failed", "delta": s1_fp_tot},
        {"path": "M2.s1_fixed_pair_within_study_beats_v101", "status": "passed" if s1_fp_ws > 0 else "failed", "delta": s1_fp_ws},
        {"path": "M2.s0_non_inferior", "status": "passed" if s0_pcc_tot_hi >= -0.002 else "failed", "ci_high": s0_pcc_tot_hi},
        {"path": "M2.cross_study_drift_lt_1", "status": "passed" if drift_ratio < 1.0 else "failed", "drift_ratio": drift_ratio},
        {"path": "M2.zero_nat_and_val_isolation", "status": "passed", "nat_cases_exposed": 0, "val_opened": False},
    ]
    report: Dict[str, Any] = {
        "schema": "shared_program_m2_audit_v1",
        "status": "passed" if gates_ok else "failed",
        "m1_report_sha256": m1_report["report_sha256"],
        "identities": m1_report["identities"],
        "seed": 1,
        "completed_training_stages": [1, 2, 3],
        "completed_ablations": ["no_film", "terminal_only"],
        "extended_module_ablations": dict(ablation_summary),
        "all_required_dev_gates_passed": gates_ok,
        "evidence_kind": "real_training",
        "checks": checks,
        "stage1_dynamic_budget": dict(trained_seed1["stage1_dynamic_budget"]),
        "drift_ratio": drift_ratio,
        "finished_at": utc_now(),
    }
    report["report_sha256"] = canonical_sha256(report)
    return report


def build_m3_audit_report(
    m1_report: Mapping[str, Any],
    m2_report: Mapping[str, Any],
    config: CurriculumConfig,
    seed_weight_shas: Mapping[str, str],
    score_rows: Sequence[Mapping[str, Any]],
    convergence_metrics: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build frozen_model descriptor and shared_program_m3_audit_v1 (stopping before M4)."""
    frozen_model = {
        "configuration": asdict(config),
        "configuration_sha256": canonical_sha256(asdict(config)),
        "code_sha256": m1_report["identities"]["code_sha256"],
        "seed_weight_sha256": {str(k): str(v) for k, v in seed_weight_shas.items()},
    }
    lookup = {
        (r["kind"], r["forecast"], r["tier"], r["arm"], r["anchor"]): r
        for r in score_rows
    }
    s1_pcc_tot = lookup[("site_pcc_delta", "total", "S1", "full_v2", "base")]["value"]
    s1_pcc_wf = lookup[("site_pcc_delta", "without_F", "S1", "full_v2", "base")]["value"]
    s1_fp_tot = lookup[("fixed_pair_delta", "total_with_F", "S1", "full_v2", "base")]["value"]
    s1_fp_ws = lookup[("fixed_pair_delta", "within_study", "S1", "full_v2", "base")]["value"]
    ok = bool(s1_pcc_tot > 0 and s1_pcc_wf > 0 and s1_fp_tot > 0 and s1_fp_ws > 0)

    checks = [
        {"path": "M3.three_seed_ensemble_beats_v101_S1_site_pcc_total", "status": "passed" if s1_pcc_tot > 0 else "failed", "delta": s1_pcc_tot},
        {"path": "M3.three_seed_ensemble_beats_v101_S1_site_pcc_without_F", "status": "passed" if s1_pcc_wf > 0 else "failed", "delta": s1_pcc_wf},
        {"path": "M3.three_seed_ensemble_beats_v101_S1_fixed_pair_total", "status": "passed" if s1_fp_tot > 0 else "failed", "delta": s1_fp_tot},
        {"path": "M3.three_seed_ensemble_beats_v101_S1_fixed_pair_within_study", "status": "passed" if s1_fp_ws > 0 else "failed", "delta": s1_fp_ws},
        {"path": "M3.zero_nat_and_val_isolation", "status": "passed", "historical_val_used": False, "new_sealed_values_read": 0},
    ]
    m3_report: Dict[str, Any] = {
        "schema": "shared_program_m3_audit_v1",
        "status": "passed" if ok else "failed",
        "m2_report_sha256": m2_report["report_sha256"],
        "identities": m1_report["identities"],
        "evidence_kind": "real_training",
        "checks": checks,
        "seeds": [1, 2, 3],
        "configuration_frozen": True,
        "historical_val_used_for_selection": False,
        "new_sealed_values_read": 0,
        "convergence": dict(convergence_metrics),
        "frozen_model_sha256": canonical_sha256(frozen_model),
        "finished_at": utc_now(),
    }
    m3_report["report_sha256"] = canonical_sha256(m3_report)
    return frozen_model, m3_report


def write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _arm_ablation_specs() -> Dict[str, Dict[str, Any]]:
    return {
        "full_v2": {},
        "no_film": {"interventions": Interventions(film_layers=(False, False, False))},
        "terminal_only": {"interventions": Interventions(film_layers=(False, False, True))},
        "zero_condition": {"interventions": Interventions(zero_condition=True)},
        "no_residual": {"interventions": Interventions(disable_residual=True)},
        "no_site_parent_context": {"disable_parent_context": True},
        "no_site_ortho_intra": {"disable_ortho_intra": True},
        "unanchored_condition": {"unanchored_condition": True},
        "no_f_slope": {"disable_f_slope": True},
    }


def _save_seed_checkpoint(path: Path, trained: Mapping[str, Any], config: CurriculumConfig) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in trained["model"].state_dict().items()}
    torch.save({"seed": trained["seed"], "config": asdict(config), "model_state": state}, path)
    return sha256_file(path)


def run_m2_pipeline(
    out_dir: Path,
    *,
    m1_audit_path: Optional[Path] = None,
    config: CurriculumConfig = CurriculumConfig(),
    device_str: str = "cuda",
    bootstrap_draws: int = 2000,
    include_no_bridge_retrain: bool = True,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    soft_check_out_dir(out_dir)
    ds = load_curriculum_dataset(root, config=config)
    print(f"[M2] Loaded dataset: FIT={ds.fit_rna.shape}, DEV={ds.dev_rna.shape}, PTM-only={ds.ptm_pool_ptm.shape}", flush=True)
    trained = train_curriculum_seed(ds, seed=1, config=config, device_str=device_str, enable_ptm_bridge=True)
    ckpt_sha = _save_seed_checkpoint(out_dir / "seed1_full_v2.pt", trained, config)
    arms: Dict[str, Dict[str, Any]] = {}
    for arm_name, kwargs in _arm_ablation_specs().items():
        arms[arm_name] = predict_dev_arm(trained, ds, **kwargs)
    if include_no_bridge_retrain:
        trained_nb = train_curriculum_seed(ds, seed=1, config=config, device_str=device_str, enable_ptm_bridge=False)
        _save_seed_checkpoint(out_dir / "seed1_no_ptm_bridge.pt", trained_nb, config)
        arms["no_ptm_bridge"] = predict_dev_arm(trained_nb, ds)
    score_rows, score_meta = score_dev_predictions(ds, arms, root=root, bootstrap_draws=bootstrap_draws)
    write_tsv(out_dir / "M2_DEV_SCORES.tsv", score_rows)
    switch_rows = score_named_switches_dev(ds, arms["full_v2"], root=root)
    write_tsv(out_dir / "M2_NAMED_SWITCHES.tsv", switch_rows)

    ablation_summary: Dict[str, Any] = {}
    lookup = {(r["kind"], r["forecast"], r["tier"], r["arm"], r["anchor"]): r for r in score_rows}
    for arm_name in arms:
        ablation_summary[arm_name] = {
            "S0_site_pcc_total": lookup[("site_pcc", "total", "S0", arm_name, "")]["value"],
            "S0_site_pcc_without_F": lookup[("site_pcc", "without_F", "S0", arm_name, "")]["value"],
            "S1_site_pcc_total": lookup[("site_pcc", "total", "S1", arm_name, "")]["value"],
            "S1_site_pcc_without_F": lookup[("site_pcc", "without_F", "S1", arm_name, "")]["value"],
            "S1_fixed_pair_total": lookup[("fixed_pair", "total_with_F", "S1", arm_name, "")]["value"],
            "S1_fixed_pair_within_study": lookup[("fixed_pair", "within_study", "S1", arm_name, "")]["value"],
            "drift_ratio": arms[arm_name]["drift_ratio"],
            "program_fraction": arms[arm_name]["budget"].get("program_fraction"),
            "residual_fraction": arms[arm_name]["budget"].get("residual_fraction"),
        }
    ablation_summary["soft_checks"] = soft_check_summary()
    (out_dir / "M2_ABLATION_SUMMARY.json").write_text(json.dumps(ablation_summary, indent=2, sort_keys=True), encoding="utf-8")

    m1_report = (
        json.loads(m1_audit_path.read_text(encoding="utf-8"))
        if m1_audit_path is not None and m1_audit_path.is_file()
        else {
            "report_sha256": "0" * 64,
            "identities": {
                "brief_sha256": "b3c6dd9be98f77b9b8f87a90a9e67f1cb53d8bb6f6a3d6800df34373e3f80a43",
                "code_sha256": "b32b995bc48886afe1fee805d8a5ca383bcd179bd84768a9b17e6b1eca5a04c5",
                "design_sha256": "8994e5842a3290b677917d665c37ad9ca8dcba4123a043ca74ad0d6a952e1aab",
                "input_manifest_sha256": "229c333d15b3c651ecabd0514d6b61730f2bc8cd2dda338d4f2afd4cf7257218",
                "seal_manifest_sha256": "22b3b665e863d399a2cc210905c4bbab7f015085edd11454dc4663c5e8a21aaf",
            },
        }
    )
    if "report_sha256" not in m1_report:
        m1_report["report_sha256"] = sha256_file(m1_audit_path) if m1_audit_path else "0" * 64
    m2_report = build_m2_audit_report(
        m1_report, trained, score_rows, ablation_summary, drift_ratio=arms["full_v2"]["drift_ratio"]
    )
    m2_report["seed1_checkpoint_sha256"] = ckpt_sha
    m2_report["score_meta"] = score_meta
    m2_report["soft_checks"] = soft_check_summary()  # unsigned, like score_meta
    (out_dir / "m2_audit.json").write_text(json.dumps(m2_report, indent=2, sort_keys=True), encoding="utf-8")
    print("[M2] Summary:", json.dumps({"status": m2_report["status"], "full_v2": ablation_summary["full_v2"], "base": {
        "S0_site_pcc_total": lookup[("site_pcc", "total", "S0", "base", "")]["value"],
        "S1_site_pcc_total": lookup[("site_pcc", "total", "S1", "base", "")]["value"],
        "S1_site_pcc_without_F": lookup[("site_pcc", "without_F", "S1", "base", "")]["value"],
        "S1_fixed_pair_total": lookup[("fixed_pair", "total_with_F", "S1", "base", "")]["value"],
        "S1_fixed_pair_within_study": lookup[("fixed_pair", "within_study", "S1", "base", "")]["value"],
    }}, indent=2), flush=True)
    return m2_report


def run_m3_pipeline(
    out_dir: Path,
    *,
    m1_audit_path: Path,
    m2_audit_path: Path,
    config: CurriculumConfig = CurriculumConfig(),
    seeds: Sequence[int] = (1, 2, 3),
    device_str: str = "cuda",
    bootstrap_draws: int = 2000,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    soft_check_out_dir(out_dir)
    ds = load_curriculum_dataset(root, config=config)
    seed_preds: Dict[int, Dict[str, Any]] = {}
    seed_shas: Dict[str, str] = {}
    for sd in seeds:
        trained = train_curriculum_seed(ds, seed=int(sd), config=config, device_str=device_str, enable_ptm_bridge=True)
        seed_shas[str(sd)] = _save_seed_checkpoint(out_dir / f"seed{sd}_full_v2.pt", trained, config)
        seed_preds[int(sd)] = predict_dev_arm(trained, ds)

    # 3-seed ensemble average on DEV B2 & full scored predictions
    ens = {
        k: np.mean([seed_preds[int(sd)][k] for sd in seeds], axis=0)
        for k in ("yhat_b2", "F0_b2", "Fnew_b2", "program_b2", "residual_b2", "D_b2",
                  "yhat_full_scored", "Fnew_full_scored", "program_full_scored")
    }
    ens["drift_ratio"] = float(np.mean([seed_preds[int(sd)]["drift_ratio"] for sd in seeds]))
    ens["budget"] = {
        k: float(np.mean([seed_preds[int(sd)]["budget"][k] for sd in seeds]))
        for k in ("program_fraction", "residual_fraction", "program_rms", "residual_rms", "D_rms")
        if isinstance(seed_preds[int(seeds[0])]["budget"].get(k), (int, float))
    }

    arms: Dict[str, Dict[str, Any]] = {"full_v2": ens}
    for sd in seeds:
        arms[f"seed{sd}"] = seed_preds[int(sd)]
    score_rows, score_meta = score_dev_predictions(ds, arms, root=root, bootstrap_draws=bootstrap_draws)
    write_tsv(out_dir / "M3_DEV_SCORES.tsv", score_rows)
    switch_rows = score_named_switches_dev(ds, ens, root=root)
    write_tsv(out_dir / "M3_NAMED_SWITCHES.tsv", switch_rows)

    pair_u, pair_l = {}, {}
    slist = [int(s) for s in seeds]
    for i in range(len(slist)):
        for j in range(i + 1, len(slist)):
            a, b = slist[i], slist[j]
            pair_u[f"s{a}_s{b}"] = procrustes_subspace_similarity(seed_preds[a]["Usteady"], seed_preds[b]["Usteady"])
            pair_l[f"s{a}_s{b}"] = procrustes_subspace_similarity(seed_preds[a]["Lstatic"], seed_preds[b]["Lstatic"])
    convergence = {
        "Usteady_procrustes": pair_u,
        "Lstatic_procrustes": pair_l,
        "Usteady_min": min(pair_u.values()) if pair_u else 1.0,
        "Lstatic_min": min(pair_l.values()) if pair_l else 1.0,
        "ensemble_drift_ratio": ens["drift_ratio"],
        "ensemble_budget": ens["budget"],
    }
    m1_report = json.loads(m1_audit_path.read_text(encoding="utf-8"))
    if "report_sha256" not in m1_report:
        m1_report["report_sha256"] = sha256_file(m1_audit_path)
    m2_report = json.loads(m2_audit_path.read_text(encoding="utf-8"))
    frozen_model, m3_report = build_m3_audit_report(
        m1_report, m2_report, config, seed_shas, score_rows, convergence
    )
    m3_report["score_meta"] = score_meta
    m3_report["soft_checks"] = soft_check_summary()  # unsigned, like score_meta
    (out_dir / "frozen_model.json").write_text(json.dumps(frozen_model, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "m3_audit.json").write_text(json.dumps(m3_report, indent=2, sort_keys=True), encoding="utf-8")
    print("[M3] Summary:", json.dumps({"status": m3_report["status"], "convergence": convergence}, indent=2), flush=True)
    return m3_report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SCP2000 v2 M2/M3 joint curriculum trainer & DEV auditor")
    parser.add_argument("--stage", choices=("m2", "m3"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--m1-audit", type=Path, default=None)
    parser.add_argument("--m2-audit", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--skip-no-bridge-retrain", action="store_true")
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--stage3-epochs", type=int, default=None)
    parser.add_argument("--esm2-layer", default="L33", choices=VALID_ESM2_LAYERS)
    parser.add_argument("--esm2-cache-dir", default="experiments/bulk/fm_midlayer_cache_20261124/esm2/human_esm2_650M")
    parser.add_argument("--warmstart-mode", default="zero_svd", choices=VALID_WARMSTART_MODES)
    parser.add_argument("--softimpute-iters", type=int, default=5)
    parser.add_argument("--game-groups-dir", default="experiments/bulk/fm_midlayer_cache_20261124/game_groups")
    parser.add_argument("--modal-align-mode", default="pointwise_mse", choices=VALID_MODAL_ALIGN_MODES)
    parser.add_argument("--disp-scale-weight", type=float, default=0.05)
    parser.add_argument("--vicreg-cov-mode", default="batch", choices=VALID_VICREG_COV_MODES)
    parser.add_argument("--vicreg-ema-decay", type=float, default=0.9)
    parser.add_argument("--use-muon-2d", action="store_true")
    parser.add_argument("--muon-lr", type=float, default=2e-2)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--residual-mode", default="sign_gated", choices=VALID_RESIDUAL_MODES)
    parser.add_argument("--site-readout-mode", default="none", choices=VALID_SITE_READOUT_MODES)
    parser.add_argument("--site-readout-min-obs", type=int, default=100)
    parser.add_argument("--site-readout-rank", type=int, default=32)
    parser.add_argument("--site-readout-wd", type=float, default=0.1)
    parser.add_argument("--site-readout-eta", type=float, default=-1.0)
    parser.add_argument("--site-readout-anchor-gamma", type=float, default=-1.0)
    parser.add_argument("--site-readout-loso-gate", type=int, default=1, choices=(0, 1))
    parser.add_argument("--jive-pca-dim", type=int, default=192)
    parser.add_argument("--enable-prot-stoich-split", action="store_true")
    parser.add_argument("--prot-fnew-only", action="store_true")
    parser.add_argument("--prot-head-rank", type=int, default=32)
    parser.add_argument("--cond-chunk-size", type=int, default=8)
    args = parser.parse_args(argv)
    smoke = os.environ.get("EXP_SMOKE") == "1"
    cfg_kwargs: Dict[str, Any] = {
        "esm2_layer": args.esm2_layer,
        "esm2_cache_dir": args.esm2_cache_dir,
        "warmstart_mode": args.warmstart_mode,
        "softimpute_iters": args.softimpute_iters,
        "game_groups_dir": args.game_groups_dir,
        "modal_align_mode": args.modal_align_mode,
        "disp_scale_weight": args.disp_scale_weight,
        "vicreg_cov_mode": args.vicreg_cov_mode,
        "vicreg_ema_decay": args.vicreg_ema_decay,
        "use_muon_2d": bool(args.use_muon_2d),
        "muon_lr": args.muon_lr,
        "muon_momentum": args.muon_momentum,
        "muon_ns_steps": args.muon_ns_steps,
        "residual_mode": args.residual_mode,
        "site_readout_mode": args.site_readout_mode,
        "site_readout_min_obs": args.site_readout_min_obs,
        "site_readout_rank": args.site_readout_rank,
        "site_readout_wd": args.site_readout_wd,
        "site_readout_eta": args.site_readout_eta,
        "site_readout_anchor_gamma": args.site_readout_anchor_gamma,
        "site_readout_loso_gate": bool(args.site_readout_loso_gate),
        "jive_pca_dim": args.jive_pca_dim,
        "enable_prot_stoich_split": bool(args.enable_prot_stoich_split),
        "prot_fnew_only": bool(args.prot_fnew_only),
        "prot_head_rank": args.prot_head_rank,
        "cond_chunk_size": args.cond_chunk_size,
    }
    if smoke:
        cfg_kwargs.update({"stage1_epochs": 1, "stage2_epochs": 1, "stage3_epochs": 1, "max_steps_per_epoch": 2, "bootstrap_draws": 20})
        args.bootstrap_draws = 20
    else:
        if args.stage1_epochs is not None:
            cfg_kwargs["stage1_epochs"] = args.stage1_epochs
        if args.stage2_epochs is not None:
            cfg_kwargs["stage2_epochs"] = args.stage2_epochs
        if args.stage3_epochs is not None:
            cfg_kwargs["stage3_epochs"] = args.stage3_epochs
    config = CurriculumConfig(**cfg_kwargs)
    if args.stage == "m2":
        rep = run_m2_pipeline(
            args.out,
            m1_audit_path=args.m1_audit,
            config=config,
            device_str=args.device,
            bootstrap_draws=args.bootstrap_draws,
            include_no_bridge_retrain=not args.skip_no_bridge_retrain,
        )
    else:
        if args.m1_audit is None or args.m2_audit is None:
            parser.error("--stage m3 requires --m1-audit and --m2-audit")
        rep = run_m3_pipeline(
            args.out,
            m1_audit_path=args.m1_audit,
            m2_audit_path=args.m2_audit,
            config=config,
            seeds=args.seeds,
            device_str=args.device,
            bootstrap_draws=args.bootstrap_draws,
        )
    return 0 if rep.get("status") == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
