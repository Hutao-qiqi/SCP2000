"""
Public model architecture interface and checkpoint-backed builder for SCP2000. Exports
SCP2000Model, SiteFeatureBatch, and DecoderReadout dataclasses representing the
factorized decomposition of site phosphorylation into baseline parent-protein abundance
and dynamic shared-program activity, and provides helpers to infer dimensions and load
state dicts strictly. Enables reproducible inference and downstream signaling
attribution across cohorts.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Dict, Mapping, Optional, Union

import torch

from shared_program.curriculum import (
    BatchedSharedProgram,
    CurriculumConfig,
    ParentBucketPack,
    UnifiedSampleEncoder,
    UnifiedSiteTower,
)
from shared_program.model import HumanSharedProgram, SiteFeatures

ACUTE_PRIOR_TAIL_DIM = 28
N_LIT_IEG = 6
DEFAULT_N_SCORED_SITES = 33_101

SharedProgramDecoder = BatchedSharedProgram


class SCP2000Model(BatchedSharedProgram):
    """Public SCP2000 model class exposing `forward_site_batch(batch, u_state=..., f0_parent=...) -> DecoderReadout`."""

    def forward_site_batch(
        self,
        batch: SiteFeatureBatch,
        u_state: Optional[torch.Tensor] = None,
        f0_parent: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> DecoderReadout:
        return forward_site_batch(self, batch, u_state=u_state, f0_parent=f0_parent, **kwargs)


@dataclass(frozen=True)
class SiteFeatureBatch:
    """Per-site input tensors for BatchedSharedProgram."""

    local_site: torch.Tensor
    intra_site: torch.Tensor
    parent_ctx: torch.Tensor
    site_ids: Optional[torch.Tensor] = None
    parent_ids: Optional[torch.Tensor] = None
    esm2_mid_z: Optional[torch.Tensor] = None
    non_esm_local: Optional[torch.Tensor] = None
    non_esm_intra: Optional[torch.Tensor] = None
    geometry_pairs: Optional[Any] = None
    geometry_distances: Optional[Any] = None
    delta_protein: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class DecoderReadout:
    """Factorized site phosphorylation output container (`Y_total = F_parent + D_shared`)."""

    Y_total: torch.Tensor
    F_parent: Optional[torch.Tensor] = None
    D_dynamic: Optional[torch.Tensor] = None
    D_shared: Optional[torch.Tensor] = None
    L_static: Optional[torch.Tensor] = None
    L_parent: Optional[torch.Tensor] = None
    L_intra: Optional[torch.Tensor] = None
    shallow: Optional[torch.Tensor] = None
    alpha_s: Optional[torch.Tensor] = None


def infer_model_dims_from_seed_entry(seed_entry: Mapping[str, Any]) -> Dict[str, int]:
    """Infer BatchedSharedProgram input dimensions from a checkpoint seed entry."""
    sd: Mapping[str, torch.Tensor] = seed_entry["model_state_dict"]
    cfg = CurriculumConfig(**seed_entry["config_dict"])

    if "sample_encoder.rna_proj_basis" in sd:
        rna_dim = int(sd["sample_encoder.rna_proj_basis"].shape[0])
    else:
        rna_dim = int(sd["sample_encoder.rna_norm.weight"].shape[0])

    prior_norm_weight = sd.get("sample_encoder.prior_norm.weight")
    if not isinstance(prior_norm_weight, torch.Tensor) or prior_norm_weight.ndim < 1:
        raise KeyError("Checkpoint state_dict missing 'sample_encoder.prior_norm.weight'.")
    prior_norm_dim = int(prior_norm_weight.shape[0])

    acute_d = ACUTE_PRIOR_TAIL_DIM if getattr(cfg, "enable_acute_priors", False) else 0
    pathway_norm_weight = sd.get("sample_encoder.pathway_norm.weight")
    if isinstance(pathway_norm_weight, torch.Tensor) and pathway_norm_weight.ndim >= 1:
        pathway_norm_dim = int(pathway_norm_weight.shape[0])
        sample_prior_dim = pathway_norm_dim + prior_norm_dim - acute_d - N_LIT_IEG
    else:
        pathway_norm_dim = 0
        sample_prior_dim = prior_norm_dim - acute_d

    local_site_dim = int(sd["site_tower.local_branch.0.weight"].shape[0])
    intra_site_dim = int(sd["site_tower.intra_branch.0.weight"].shape[0])
    parent_ctx_dim = int(sd["site_tower.parent_branch.0.weight"].shape[0])
    n_scored_sites = (
        int(sd["site_readout_gate"].shape[0])
        if "site_readout_gate" in sd
        else DEFAULT_N_SCORED_SITES
    )
    return {
        "rna_dim": rna_dim,
        "pathway_norm_dim": pathway_norm_dim,
        "prior_norm_dim": prior_norm_dim,
        "acute_tail_dim": acute_d,
        "sample_prior_dim": sample_prior_dim,
        "local_site_dim": local_site_dim,
        "intra_site_dim": intra_site_dim,
        "parent_ctx_dim": parent_ctx_dim,
        "n_scored_sites": n_scored_sites,
    }


def build_model_from_seed_entry(
    seed_entry: Mapping[str, Any],
    device: Union[str, torch.device] = "cpu",
) -> BatchedSharedProgram:
    """Instantiate BatchedSharedProgram and load checkpoint tensors with strict=True."""
    sd: Mapping[str, torch.Tensor] = seed_entry["model_state_dict"]
    cfg = CurriculumConfig(**seed_entry["config_dict"])
    dims = infer_model_dims_from_seed_entry(seed_entry)

    model = BatchedSharedProgram(
        dims["rna_dim"],
        dims["sample_prior_dim"],
        dims["local_site_dim"],
        dims["intra_site_dim"],
        dims["parent_ctx_dim"],
        config=cfg,
        n_scored_sites=dims["n_scored_sites"],
    )
    model.load_state_dict(sd, strict=True)
    model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


def _resolve_f0_parent_tensor(
    f0_parent: Optional[torch.Tensor],
    *,
    batch_size: int,
    n_sites: int,
    n_parents: int,
    parent_ids: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if f0_parent is None:
        return torch.zeros((batch_size, n_sites), dtype=torch.float32, device=device)
    f0 = f0_parent.to(device=device, dtype=torch.float32)
    if f0.ndim == 1:
        if f0.shape[0] == n_sites:
            return f0.unsqueeze(0).expand(batch_size, n_sites)
        if f0.shape[0] == n_parents:
            return f0.index_select(0, parent_ids).unsqueeze(0).expand(batch_size, n_sites)
        raise ValueError(
            f"1D f0_parent length ({f0.shape[0]}) must match n_sites ({n_sites}) or n_parents ({n_parents})."
        )
    if f0.ndim == 2:
        if f0.shape[0] == 1 and batch_size > 1:
            f0 = f0.expand(batch_size, f0.shape[1])
        elif f0.shape[0] != batch_size:
            raise ValueError(f"f0_parent batch dim ({f0.shape[0]}) does not match u_state batch dim ({batch_size}).")
        if f0.shape[1] == n_sites:
            return f0
        if f0.shape[1] == n_parents:
            return f0.index_select(1, parent_ids)
        raise ValueError(
            f"2D f0_parent second dim ({f0.shape[1]}) must match n_sites ({n_sites}) or n_parents ({n_parents})."
        )
    raise ValueError(f"Expected 1D or 2D f0_parent tensor, got shape {tuple(f0.shape)}.")


def forward_site_batch(
    model: BatchedSharedProgram,
    batch: SiteFeatureBatch,
    u_state: Optional[torch.Tensor] = None,
    f0_parent: Optional[torch.Tensor] = None,
    *,
    parent_ids: Optional[torch.Tensor] = None,
    disable_parent_context: bool = False,
    disable_ortho_intra: bool = False,
) -> DecoderReadout:
    """Decode a `SiteFeatureBatch` through optional `esm2_adapter`, `site_tower`, and `u_state` projection."""
    first_param = next(model.parameters(), None)
    dev = first_param.device if first_param is not None else batch.local_site.device

    local_feat = batch.local_site.to(device=dev, dtype=torch.float32)
    intra_feat = batch.intra_site.to(device=dev, dtype=torch.float32)
    parent_ctx = batch.parent_ctx.to(device=dev, dtype=torch.float32)
    n_sites = int(local_feat.shape[0])
    n_parents = int(parent_ctx.shape[0])

    eff_pids = parent_ids if parent_ids is not None else batch.parent_ids
    if eff_pids is None:
        if n_parents == 1:
            eff_pids = torch.zeros((n_sites,), dtype=torch.long, device=dev)
        elif n_parents == n_sites:
            eff_pids = torch.arange(n_sites, dtype=torch.long, device=dev)
        else:
            raise ValueError(
                f"parent_ids is required when parent_ctx rows ({n_parents}) "
                f"do not match 1 or n_sites ({n_sites})."
            )
    else:
        eff_pids = eff_pids.to(device=dev, dtype=torch.long)

    pack = ParentBucketPack(
        eff_pids,
        geometry_pairs=batch.geometry_pairs,
        geometry_distances=batch.geometry_distances,
    ).to(dev)

    site_tower = model.site_tower
    adapter = getattr(model, "esm2_adapter", None)
    if adapter is None:
        adapter = getattr(site_tower, "esm2_adapter", None)

    if adapter is not None:
        n_adapter_params = len(inspect.signature(adapter.forward).parameters)
        if batch.esm2_mid_z is not None:
            esm2_z = batch.esm2_mid_z.to(device=dev, dtype=torch.float32)
            if n_adapter_params >= 6:
                if batch.non_esm_local is not None:
                    non_esm_loc = batch.non_esm_local.to(device=dev, dtype=torch.float32)
                else:
                    if hasattr(adapter, "layer_norm"):
                        expected_local_dim = int(site_tower.local_branch[0].normalized_shape[0])
                        esm_out_dim = int(adapter.layer_norm.normalized_shape[0])
                        non_esm_loc_dim = expected_local_dim - esm_out_dim
                    else:
                        non_esm_loc_dim = -1
                    if non_esm_loc_dim >= 0 and int(local_feat.shape[-1]) > non_esm_loc_dim:
                        non_esm_loc = local_feat[..., :non_esm_loc_dim]
                    else:
                        non_esm_loc = local_feat
                if batch.non_esm_intra is not None:
                    non_esm_int = batch.non_esm_intra.to(device=dev, dtype=torch.float32)
                else:
                    if hasattr(adapter, "layer_norm"):
                        expected_intra_dim = int(site_tower.intra_branch[0].normalized_shape[0])
                        esm_out_dim = int(adapter.layer_norm.normalized_shape[0])
                        non_esm_int_dim = expected_intra_dim - esm_out_dim
                    else:
                        non_esm_int_dim = -1
                    if non_esm_int_dim >= 0 and int(intra_feat.shape[-1]) > non_esm_int_dim:
                        non_esm_int = intra_feat[..., :non_esm_int_dim]
                    else:
                        non_esm_int = intra_feat
                local_feat, intra_feat, _ = adapter(
                    non_esm_loc,
                    non_esm_int,
                    esm2_z,
                    pack.parent_ids,
                    pack.parent_counts,
                    pack.parent_multi,
                )
            else:
                adapted = adapter(esm2_z)
                if isinstance(adapted, tuple) and len(adapted) >= 2:
                    local_feat, intra_feat = adapted[0], adapted[1]
                else:
                    local_feat = torch.cat((local_feat, adapted), dim=-1)
        elif n_adapter_params >= 6 and hasattr(adapter, "layer_norm"):
            expected_local_dim = int(site_tower.local_branch[0].normalized_shape[0])
            expected_intra_dim = int(site_tower.intra_branch[0].normalized_shape[0])
            esm_out_dim = int(adapter.layer_norm.normalized_shape[0])
            concat_proj = getattr(adapter, "concat_proj", None)
            esm_in_dim = int(concat_proj.in_features) if concat_proj is not None else esm_out_dim
            non_esm_loc_dim = expected_local_dim - esm_out_dim
            non_esm_int_dim = expected_intra_dim - esm_out_dim
            if (
                non_esm_loc_dim >= 0
                and non_esm_int_dim >= 0
                and esm_in_dim != esm_out_dim
                and int(local_feat.shape[-1]) == non_esm_loc_dim + esm_in_dim
            ):
                non_esm_loc = local_feat[..., :non_esm_loc_dim]
                esm2_z = local_feat[..., non_esm_loc_dim:]
                non_esm_int = intra_feat[..., :non_esm_int_dim]
                local_feat, intra_feat, _ = adapter(
                    non_esm_loc,
                    non_esm_int,
                    esm2_z,
                    pack.parent_ids,
                    pack.parent_counts,
                    pack.parent_multi,
                )

    shallow = site_tower.compute_shallow(
        local_feat,
        intra_feat,
        parent_ctx,
        pack.parent_ids,
        disable_parent_context=disable_parent_context,
    )
    cond_dim = int(getattr(getattr(model, "config", None), "condition_dim", 256))
    zero_c1 = shallow.new_zeros((1, cond_dim))
    h1_0, _ = site_tower.film1(shallow.unsqueeze(0), zero_c1, enabled=True)
    h2_0 = site_tower.attention.forward_all_sites(h1_0, pack)
    h2_0, _ = site_tower.film2(h2_0, zero_c1, enabled=True)
    base_c = site_tower.common_head(h2_0[0])
    base_i = site_tower.intra_head(h2_0[0])
    common_l, intra_l = site_tower.split_full_catalogue(base_c, base_i, pack)
    tau = (
        torch.zeros_like(site_tower.tau_div)
        if disable_ortho_intra
        else site_tower.tau_div
    )
    static_l = common_l + tau * intra_l

    prog_dim = int(static_l.shape[-1])
    if u_state is None:
        u = static_l.new_zeros((1, prog_dim))
    else:
        u = u_state.to(device=dev, dtype=torch.float32)
        if u.ndim == 1:
            u = u.unsqueeze(0)
        elif u.ndim != 2:
            raise ValueError(f"u_state must be 1D [K] or 2D [B, K], got shape {tuple(u.shape)}.")
        if int(u.shape[-1]) != prog_dim:
            raise ValueError(f"u_state last dim ({u.shape[-1]}) != program_dim ({prog_dim}).")

    batch_size = int(u.shape[0])
    d_shared = torch.matmul(u, static_l.T)

    alpha_s: Optional[torch.Tensor] = None
    if hasattr(model, "alpha_head") and model.alpha_head is not None:
        alpha_s = model.alpha_head(torch.cat((shallow, intra_feat), dim=-1)).squeeze(-1)

    f_parent = _resolve_f0_parent_tensor(
        f0_parent,
        batch_size=batch_size,
        n_sites=n_sites,
        n_parents=n_parents,
        parent_ids=pack.parent_ids,
        device=dev,
    )
    if batch.delta_protein is not None and alpha_s is not None:
        dp = batch.delta_protein.to(device=dev, dtype=torch.float32)
        if dp.ndim == 1:
            dp = dp.unsqueeze(0)
        if dp.shape[0] == 1 and batch_size > 1:
            dp = dp.expand(batch_size, dp.shape[1])
        f_parent = f_parent + dp.index_select(1, pack.parent_ids) * alpha_s[None, :]

    y_total = f_parent + d_shared
    return DecoderReadout(
        Y_total=y_total,
        F_parent=f_parent,
        D_dynamic=d_shared,
        D_shared=d_shared,
        L_static=static_l,
        L_parent=common_l,
        L_intra=intra_l,
        shallow=shallow,
        alpha_s=alpha_s,
    )


__all__ = [
    "ACUTE_PRIOR_TAIL_DIM",
    "BatchedSharedProgram",
    "CurriculumConfig",
    "DEFAULT_N_SCORED_SITES",
    "DecoderReadout",
    "HumanSharedProgram",
    "N_LIT_IEG",
    "ParentBucketPack",
    "SCP2000Model",
    "SharedProgramDecoder",
    "SiteFeatureBatch",
    "SiteFeatures",
    "UnifiedSampleEncoder",
    "UnifiedSiteTower",
    "build_model_from_seed_entry",
    "forward_site_batch",
    "infer_model_dims_from_seed_entry",
]
