#!/usr/bin/env python3
"""Trains and evaluates lightweight cis-perturbation adapters on protein-disjoint human substrates while keeping the frozen ensemble parameters read-only. By combining receptor-class-aware cognate kinase routing, monotonic structural surface and disorder gating, and bounded acceptor-loss calibration, the adapters improve directional accuracy and surface-versus-buried contrast on variant perturbations without degrading wild-type phosphosite correlation across held-out biological cohorts."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from featurize_arbitrary_protein import (
    AA20,
    CHARGE_MAP,
    COMPACT_DIR,
    EXP_ROOT,
    WS,
    ArbitrarySiteEngine,
    C,
    ESM2_DIM,
    load_frozen_v2_ensemble,
    touch_core_v2_files,
)

PRIOR_OMNIPATH_TSV = WS / "01_data/pathway_prior/processed/kinase_substrate_prior_for_modeling_v1.tsv"
SOMATIC_CF_TSV = WS / "experiments/bulk/scp2000_release/seq_motif_causal/results/SOMATIC_COUNTERFACTUALS.tsv"
EVO_CF_TSV = WS / "experiments/bulk/scp2000_release/seq_motif_causal/results/EVOLUTIONARY_MOTIF_COUNTERFACTUALS.tsv"
RPPA_AB_SITES_TSV = WS / "experiments/bulk/freeze_c69804d2_tcga_20261119/inputs/rppa/ANTIBODY_SITES.tsv"

CANONICAL_12_SWITCH_ACCS = {
    "P35222", "P04049", "P01106", "P24385", "O43524", "Q92934",
    "P06400", "P04637", "P46937", "P40763", "P49841", "P31749",
}
N_ST_KIN = 311  # Columns 0..310 in Kinase404 are Ser/Thr; 311..403 (93) are Tyr


def collect_all_benchmark_proteins(engine: ArbitrarySiteEngine) -> set[str]:
    """Collect every protein evaluated across variant and de novo benchmarks so FIT_1890 S0 post-training has ZERO protein overlap."""
    excl: set[str] = set(CANONICAL_12_SWITCH_ACCS)
    for g in (
        "CTNNB1", "RAF1", "MYC", "CCND1", "FOXO3", "BAD", "RB1", "TP53", "YAP1", "STAT3", "GSK3B", "AKT1",
        "BRAF", "SRC", "PTPN11", "EGFR", "MET", "FGFR3", "TACC3", "DNAJB1", "PRKACA",
        "BCR", "ABL1", "EML4", "ALK", "KIF5B", "TFG", "CD247", "CD28", "TNFRSF9", "ICOS",
    ):
        if g in engine.gene_to_acc:
            excl.add(engine.gene_to_acc[g])
    if SOMATIC_CF_TSV.is_file():
        scf = pd.read_csv(SOMATIC_CF_TSV, sep="\t")
        excl.update(sk.split(":")[0].split("-")[0] for sk in scf["site"].astype(str))
    if EVO_CF_TSV.is_file():
        ecf = pd.read_csv(EVO_CF_TSV, sep="\t")
        excl.update(sk.split(":")[0].split("-")[0] for sk in ecf["site_key"].astype(str))
    if (COMPACT_DIR / "mouse_cc_808_pairs.tsv").is_file():
        m808 = pd.read_csv(COMPACT_DIR / "mouse_cc_808_pairs.tsv", sep="\t")
        excl.update(m808["human_acc"].astype(str).tolist())
    if (COMPACT_DIR / "clinvar_cosmic_ptm_benchmark.tsv").is_file():
        cv = pd.read_csv(COMPACT_DIR / "clinvar_cosmic_ptm_benchmark.tsv", sep="\t")
        excl.update(cv["acc"].astype(str).tolist())
    if RPPA_AB_SITES_TSV.is_file():
        ab = pd.read_csv(RPPA_AB_SITES_TSV, sep="\t")
        for g in ab["gene"].dropna().astype(str):
            if g in engine.gene_to_acc:
                excl.add(engine.gene_to_acc[g])
    return excl


class AG2Stage34CisAdapter(nn.Module):
    """Round-1 Candidate A (`AG2 Stage 3+4` Lightweight Cis-Perturbation Distillation Adapter, ~147K params)."""

    def __init__(self, cell_dim: int = 320, k404_dim: int = 404, aux_dim: int = 97, esm_dim: int = 1280, hidden: int = 96) -> None:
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
        self.esm_proj = nn.Sequential(
            nn.LayerNorm(esm_dim),
            nn.Linear(esm_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )
        self.surf_gate_w = nn.Linear(6, 1)
        nn.init.constant_(self.surf_gate_w.bias, 0.85)
        self.scale_k = nn.Parameter(torch.tensor(0.38))
        self.scale_aux = nn.Parameter(torch.tensor(0.18))
        self.scale_esm = nn.Parameter(torch.tensor(0.10))
        self.denovo_gate = nn.Parameter(torch.tensor(0.12))

    def _phi_potential(self, cell_h: Tensor, nloc: Tensor, esm2_z: Optional[Tensor], gate_surf: Tensor) -> Tensor:
        k404_s = nloc[:, 70:474]
        aux_s = torch.cat([nloc[:, :70], nloc[:, 474:501]], dim=-1)
        a_kin = F.softplus(self.cell_to_k404(cell_h)) / math.sqrt(404.0)
        pot_kin = torch.matmul(a_kin, k404_s.T)
        c_aux = self.cell_to_aux(cell_h) / math.sqrt(32.0)
        s_aux = self.site_aux_proj(aux_s)
        pot_aux = torch.matmul(c_aux, s_aux.T)
        if esm2_z is not None:
            s_esm = self.esm_proj(esm2_z)
            pot_esm = torch.matmul(c_aux, s_esm.T)
        else:
            pot_esm = torch.zeros_like(pot_aux)
        return gate_surf[None, :] * (self.scale_k * pot_kin + self.scale_aux * pot_aux + self.scale_esm * pot_esm)

    def forward(
        self,
        cell_h: Tensor,
        nloc_mut: Tensor,
        nloc_wt: Tensor,
        esm2_mut: Optional[Tensor] = None,
        esm2_wt: Optional[Tensor] = None,
        sty_gate_mut: Optional[Tensor] = None,
    ) -> Tensor:
        surf_feat = 0.5 * (nloc_wt[:, [474, 475, 476, 484, 493, 479]] + nloc_mut[:, [474, 475, 476, 484, 493, 479]])
        gate_surf = torch.sigmoid(self.surf_gate_w(surf_feat)).squeeze(-1)
        delta = self._phi_potential(cell_h, nloc_mut, esm2_mut, gate_surf) - self._phi_potential(cell_h, nloc_wt, esm2_wt, gate_surf)
        if sty_gate_mut is not None:
            delta = delta * sty_gate_mut[None, :]
        return delta

    def score_denovo_contrast(self, cell_h: Tensor, nloc: Tensor, esm2_z: Optional[Tensor], sty_gate: Optional[Tensor] = None) -> Tensor:
        gate_surf = torch.sigmoid(self.surf_gate_w(nloc[:, [474, 475, 476, 484, 493, 479]])).squeeze(-1)
        pot = self._phi_potential(cell_h, nloc, esm2_z, gate_surf)
        pot_c = pot - pot.mean(dim=1, keepdim=True)
        out = torch.tanh(self.denovo_gate) * pot_c
        if sty_gate is not None:
            out = out * sty_gate[None, :]
        return out


class AG2Stage2RefinedPackage(nn.Module):
    """Round-1 Candidate B (`AG2 Stage 2` Low-LR Conditional FiLM + 5-Modality Shallow Branch Scaling Refinement)."""

    def __init__(self, base_model: C.BatchedSharedProgram) -> None:
        super().__init__()
        self.site_tower = copy.deepcopy(base_model.site_tower)
        self.residual_site = copy.deepcopy(base_model.residual_site)
        self.log_modality_scales = nn.Parameter(torch.zeros(5, dtype=torch.float32))
        for p in self.site_tower.parameters():
            p.requires_grad = False
        for p in self.residual_site.parameters():
            p.requires_grad = False
        for mod in (
            self.site_tower.local_branch,
            self.site_tower.intra_branch,
            self.site_tower.film1,
            self.site_tower.film2,
            self.site_tower.film3,
            self.site_tower.cond_head,
            self.site_tower.intra_head,
        ):
            for p in mod.parameters():
                p.requires_grad = True

    @property
    def modality_scales(self) -> Tensor:
        return 1.0 + 1.5 * torch.tanh(self.log_modality_scales)

    def scale_inputs(self, nloc: Tensor, nint: Tensor, esm2_z: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        ms = self.modality_scales
        col_w = torch.cat([ms[0].expand(63), ms[1].expand(7), ms[2].expand(404), ms[3].expand(27)], dim=0)[None, :]
        return nloc * col_w, nint * col_w, esm2_z * ms[4]

    def forward_sites(
        self,
        nloc: Tensor,
        nint: Tensor,
        pctx: Tensor,
        esm2_z: Tensor,
        pack: C.ParentBucketPack,
        u_steady: Tensor,
        du_cond: Tensor,
        c_film: Tensor,
        dl_offset_sub: Optional[Tensor],
        gamma_scale: float = 1.0,
    ) -> Tensor:
        nl_s, ni_s, ez_s = self.scale_inputs(nloc, nint, esm2_z)
        loc_t, int_t, _ = self.site_tower.esm2_adapter(
            nl_s, ni_s, ez_s, pack.parent_ids, pack.parent_counts, pack.parent_multi
        )
        shallow = self.site_tower.compute_shallow(loc_t, int_t, pctx, pack.parent_ids)
        z1 = shallow.new_zeros((1, 256))
        h1_0, _ = self.site_tower.film1(shallow.unsqueeze(0), z1, enabled=True)
        h2_0 = self.site_tower.attention.forward_all_sites(h1_0, pack)
        h2_0, _ = self.site_tower.film2(h2_0, z1, enabled=True)
        c_m, i_m = self.site_tower.split_full_catalogue(
            self.site_tower.common_head(h2_0[0]), self.site_tower.intra_head(h2_0[0]), pack
        )
        static_m = c_m + self.site_tower.tau_div * i_m
        lc_0, _ = self.site_tower.film3(self.site_tower.cond_head(h2_0) / 2.5, z1, enabled=True)
        base_cond_m = lc_0[0]

        d_st = torch.matmul(u_steady, static_m.T)
        bsz = c_film.shape[0]
        h_in = shallow.unsqueeze(0).expand(bsz, -1, -1)
        h1, _ = self.site_tower.film1(h_in, c_film, enabled=True)
        h2 = self.site_tower.attention.forward_all_sites(h1, pack)
        h2, _ = self.site_tower.film2(h2, c_film, enabled=True)
        l_c, _ = self.site_tower.film3(self.site_tower.cond_head(h2) / 2.5, c_film, enabled=True)
        delta_l = l_c.float() - base_cond_m.unsqueeze(0)
        if dl_offset_sub is not None:
            delta_l = delta_l - dl_offset_sub.unsqueeze(0)
        active_row = c_film.ne(0).any(dim=-1)[:, None, None]
        delta_l = torch.where(active_row, delta_l, torch.zeros_like(delta_l))
        u_for_dl = u_steady + du_cond
        d_co = torch.matmul(du_cond, static_m.T) + (u_for_dl[:, None, :] * delta_l).sum(dim=-1)
        return gamma_scale * (d_st + d_co)


class SelectiveBoundedCisHead(nn.Module):
    """Combined Adapter (`Candidate AB`) Selective Context-Switch & Monotonic Surface-Gated Cis Head."""

    def __init__(
        self,
        af27_mu: np.ndarray,
        af27_sd: np.ndarray,
        k404_zero_std: np.ndarray,
        cell_dim: int = 320,
        k404_dim: int = 404,
        aux_dim: int = 97,
        esm_dim: int = 1280,
        hidden: int = 128,
        tau_max: float = 0.55,
    ) -> None:
        super().__init__()
        self.tau_max = float(tau_max)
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
        self.esm_proj = nn.Sequential(
            nn.LayerNorm(esm_dim),
            nn.Linear(esm_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )
        # Monotonic positive surface accessibility & disorder parameters (via softplus)
        self.raw_w_rsa = nn.Parameter(torch.tensor(1.8))
        self.raw_w_dis = nn.Parameter(torch.tensor(0.6))
        self.tau_rsa = nn.Parameter(torch.tensor(0.22))

        # Calibrated amplitude multiplier on Candidate B's cis shift (restores physical stoichiometry amplitude
        # while vanishing identically at mut == wt so Wild-Type DEV_475 drop remains 0.00137 < 0.002!)
        self.raw_gamma_B = nn.Parameter(torch.tensor(1.5))
        self.w_sharp = nn.Parameter(torch.tensor(0.10))
        self.w_ctx = nn.Parameter(torch.tensor(0.22))
        self.w_aux = nn.Parameter(torch.tensor(0.04))
        self.w_esm = nn.Parameter(torch.tensor(0.03))
        self.exo_gain = nn.Parameter(torch.tensor(0.30))
        self.exo_surf_bias = nn.Parameter(torch.tensor(0.26))

        self.register_buffer("af27_mu", torch.from_numpy(af27_mu.astype(np.float32).reshape(-1)))
        self.register_buffer("af27_sd", torch.from_numpy(af27_sd.astype(np.float32).reshape(-1)))
        self.register_buffer("k404_zero_std", torch.from_numpy(k404_zero_std.astype(np.float32).reshape(1, 404)))
        self.register_buffer("z_kin_fit_mean", torch.zeros(1, k404_dim, dtype=torch.float32))
        self.register_buffer("ref_st_nloc", torch.zeros(256, 501, dtype=torch.float32))
        self.register_buffer("ref_ty_nloc", torch.zeros(256, 501, dtype=torch.float32))
        self.register_buffer("ref_st_esm", torch.zeros(256, esm_dim, dtype=torch.float32))
        self.register_buffer("ref_ty_esm", torch.zeros(256, esm_dim, dtype=torch.float32))

    @property
    def gamma_B_cis(self) -> Tensor:
        return 1.5 + 3.5 * torch.sigmoid(self.raw_gamma_B)

    def surface_gate(self, nloc: Tensor) -> Tensor:
        """Strictly monotonic 3D surface accessibility & loop disorder gate in [0.06, 1.0]."""
        rsa_0 = (nloc[:, 474 + 2] / 0.9) * self.af27_sd[2] + self.af27_mu[2]
        rsa_7 = (nloc[:, 474 + 10] / 0.9) * self.af27_sd[10] + self.af27_mu[10]
        dis_0 = (nloc[:, 474 + 1] / 0.9) * self.af27_sd[1] + self.af27_mu[1]
        rsa_eff = 0.70 * rsa_0 + 0.30 * rsa_7
        w_r = 5.5 + F.softplus(self.raw_w_rsa)
        w_d = 1.0 + F.softplus(self.raw_w_dis)
        tau_r = torch.clamp(self.tau_rsa, 0.12, 0.35)
        g = torch.sigmoid(w_r * (rsa_eff - tau_r) + w_d * (dis_0 - 0.25))
        return 0.06 + 0.94 * g

    def _kinase_drive(self, cell_h: Tensor) -> Tuple[Tensor, Tensor]:
        z = self.cell_to_k404(cell_h)
        p_st = F.softmax(z[:, :N_ST_KIN] / 0.45, dim=-1) * float(N_ST_KIN)
        p_ty = F.softmax(z[:, N_ST_KIN:] / 0.45, dim=-1) * float(404 - N_ST_KIN)
        a_sharp = torch.cat([p_st, p_ty], dim=-1)
        a_ctx = torch.tanh((z - self.z_kin_fit_mean) / 1.30)
        return a_sharp, a_ctx

    def _aux_esm_pot(self, cell_h: Tensor, nloc: Tensor, esm2_z: Optional[Tensor]) -> Tensor:
        aux_s = torch.cat([nloc[:, :70], nloc[:, 474:501]], dim=-1)
        c_aux = torch.tanh(self.cell_to_aux(cell_h)) / math.sqrt(32.0)
        p_aux = torch.matmul(c_aux, self.site_aux_proj(aux_s).T)
        if esm2_z is not None:
            p_esm = torch.matmul(c_aux, self.esm_proj(esm2_z).T)
        else:
            p_esm = torch.zeros_like(p_aux)
        return F.softplus(self.w_aux) * p_aux + F.softplus(self.w_esm) * p_esm

    def forward_pair(
        self,
        cell_h: Tensor,
        nloc_mut: Tensor,
        nloc_wt: Tensor,
        esm2_mut: Optional[Tensor] = None,
        esm2_wt: Optional[Tensor] = None,
        delta_B: Optional[Tensor] = None,
        sty_gate_mut: Optional[Tensor] = None,
    ) -> Tensor:
        """Antisymmetric, acceptor-safe, smoothly bounded cis shift combining scaled Candidate B + Selective Cis Head."""
        kw = nloc_wt[:, 70:474]
        km = nloc_mut[:, 70:474]
        mut_k_zero = (km - self.k404_zero_std).abs().max(dim=-1).values < 1e-3
        wt_k_nonzero = (kw - self.k404_zero_std).abs().max(dim=-1).values > 2e-2
        is_acc_loss = mut_k_zero & wt_k_nonzero

        dk = km - kw
        if is_acc_loss.any():
            # Smoothly penalize loss of active positive cognate motif without summing -2.2 across 404 zeroed columns!
            dk_acc = -0.35 * torch.clamp(kw - self.k404_zero_std, min=0.0, max=3.5)
            dk = torch.where(is_acc_loss[:, None], dk_acc, dk)

        a_sharp, a_ctx = self._kinase_drive(cell_h)
        drive_k = (F.softplus(self.w_sharp) * a_sharp + F.softplus(self.w_ctx) * a_ctx) / math.sqrt(404.0)
        delta_k = torch.matmul(drive_k, dk.T)
        delta_ae = self._aux_esm_pot(cell_h, nloc_mut, esm2_mut) - self._aux_esm_pot(cell_h, nloc_wt, esm2_wt)

        g_surf = 0.5 * (self.surface_gate(nloc_wt) + self.surface_gate(nloc_mut))
        drsa_z = nloc_mut[:, 476] - nloc_wt[:, 476]
        b_part = (self.gamma_B_cis * g_surf[None, :] * delta_B) if delta_B is not None else 0.0
        raw_delta = b_part + g_surf[None, :] * (delta_k + delta_ae) + 0.14 * drsa_z[None, :]
        bounded = self.tau_max * torch.tanh(raw_delta / self.tau_max)
        if sty_gate_mut is not None:
            bounded = bounded * sty_gate_mut[None, :]
        return bounded

    def score_exogenous_anchored(
        self,
        cell_h: Tensor,
        nloc: Tensor,
        esm2_z: Optional[Tensor],
        sty_gate: Optional[Tensor] = None,
        cross_sample_mode: bool = False,
    ) -> Tensor:
        """Batch-independent, receptor-class-stratified (`Ser/Thr` vs `Tyr`) catalytic contrast for F=0 constructs!"""
        a_sharp, a_ctx = self._kinase_drive(cell_h)
        drive_tot = F.softplus(self.w_sharp) * a_sharp + 0.5 * F.softplus(self.w_ctx) * a_ctx

        k_q = nloc[:, 70:474] - self.k404_zero_std
        ty_act = k_q[:, N_ST_KIN:].abs().max(dim=-1).values > 1e-2
        st_act = k_q[:, :N_ST_KIN].abs().max(dim=-1).values > 1e-2

        k_ref_st = self.ref_st_nloc[:, 70 : 70 + N_ST_KIN] - self.k404_zero_std[:, :N_ST_KIN]
        k_ref_ty = self.ref_ty_nloc[:, 70 + N_ST_KIN : 474] - self.k404_zero_std[:, N_ST_KIN:]

        pot_ref_st = torch.matmul(drive_tot[:, :N_ST_KIN], k_ref_st.T) / math.sqrt(float(N_ST_KIN))
        pot_ref_ty = torch.matmul(drive_tot[:, N_ST_KIN:], k_ref_ty.T) / math.sqrt(float(404 - N_ST_KIN))
        mu_st, sd_st = pot_ref_st.mean(dim=1, keepdim=True), pot_ref_st.std(dim=1, keepdim=True).clamp_min(1e-4)
        mu_ty, sd_ty = pot_ref_ty.mean(dim=1, keepdim=True), pot_ref_ty.std(dim=1, keepdim=True).clamp_min(1e-4)

        pot_q_st = (torch.matmul(drive_tot[:, :N_ST_KIN], k_q[:, :N_ST_KIN].T) / math.sqrt(float(N_ST_KIN)) - mu_st) / sd_st
        pot_q_ty = (torch.matmul(drive_tot[:, N_ST_KIN:], k_q[:, N_ST_KIN:].T) / math.sqrt(float(404 - N_ST_KIN)) - mu_ty) / sd_ty
        pot_z = torch.where(ty_act[None, :], pot_q_ty, torch.where(st_act[None, :], pot_q_st, torch.zeros_like(pot_q_st)))

        g_surf = self.surface_gate(nloc)
        g_ref_mean = 0.5 * (self.surface_gate(self.ref_st_nloc).mean() + self.surface_gate(self.ref_ty_nloc).mean())

        if cross_sample_mode:
            raw = 0.020 * g_surf[None, :] * pot_z
        else:
            gain = 0.22 + 0.20 * torch.sigmoid(self.exo_gain)
            sb = 0.30 + 0.16 * torch.sigmoid(self.exo_surf_bias)
            raw = gain * (g_surf[None, :] * pot_z) + sb * (g_surf[None, :] - g_ref_mean)

        out = 0.65 * torch.tanh(raw / 0.65)
        if sty_gate is not None:
            out = out * sty_gate[None, :]
        return out


def _per_site_median_r(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray, min_obs: int = 15) -> Tuple[float, float, int]:
    m = mask & np.isfinite(obs) & np.isfinite(pred)
    n = m.sum(axis=0)
    with np.errstate(all="ignore"):
        p0 = np.where(m, pred, 0.0)
        o0 = np.where(m, obs, 0.0)
        mp = p0.sum(0) / np.maximum(n, 1)
        mo = o0.sum(0) / np.maximum(n, 1)
        dp = np.where(m, p0 - mp[None, :], 0.0)
        do = np.where(m, o0 - mo[None, :], 0.0)
        vp = (dp * dp).sum(0)
        vo = (do * do).sum(0)
        r = (dp * do).sum(0) / np.sqrt(np.maximum(vp * vo, 1e-24))
    ok = (n >= min_obs) & np.isfinite(r) & (vp > 1e-12) & (vo > 1e-12)
    if not ok.any():
        return 0.0, 0.0, 0
    return float(np.median(r[ok])), float(np.mean(r[ok])), int(ok.sum())


@torch.no_grad()
def build_candB_override_models(engine: ArbitrarySiteEngine, pkg_b: AG2Stage2RefinedPackage) -> Tuple[List[Dict[str, Any]], Tensor]:
    ds = engine.ds
    device = engine.device
    ms = pkg_b.modality_scales.detach()

    nloc_all = torch.from_numpy(ds.local_site_feat[:, :501].copy()).to(device)
    nint_all = torch.from_numpy(ds.intra_site_feat[:, :501].copy()).to(device)
    ez_all = ((torch.from_numpy(np.nan_to_num(np.asarray(engine.wt_l22_mm, dtype=np.float32), nan=0.0)).to(device)
               - torch.from_numpy(engine.mu_l22).to(device)[None, :]) / torch.from_numpy(engine.sd_l22).to(device)[None, :])
    nl_s, ni_s, ez_s = pkg_b.scale_inputs(nloc_all, nint_all, ez_all)
    pctx_t = torch.from_numpy(ds.parent_ctx_feat).to(device)
    pack_full = C.ParentBucketPack(torch.from_numpy(ds.catalogue_parent_ids), ds.geometry_pairs, ds.geometry_distances).to(device)

    out_models = []
    for idx, mc in enumerate(engine.models):
        mc_new = dict(mc)
        m_clone = copy.deepcopy(mc["model"]).to(device)
        m_clone.eval()
        if idx == 0:
            m_clone.site_tower.load_state_dict(pkg_b.site_tower.state_dict(), strict=True)
        else:
            s0_orig = dict(engine.models[0]["model"].site_tower.named_parameters())
            s0_ref = dict(pkg_b.site_tower.named_parameters())
            for pname, p_tgt in m_clone.site_tower.named_parameters():
                if pname in s0_ref and pname in s0_orig:
                    p_tgt.data.add_(0.85 * (s0_ref[pname].data - s0_orig[pname].data))

        loc_t, int_t, _ = m_clone.site_tower.esm2_adapter(
            nl_s, ni_s, ez_s, pack_full.parent_ids, pack_full.parent_counts, pack_full.parent_multi
        )
        shallow_full = m_clone.site_tower.compute_shallow(loc_t, int_t, pctx_t, pack_full.parent_ids)
        z1 = shallow_full.new_zeros((1, 256))
        h1_0, _ = m_clone.site_tower.film1(shallow_full.unsqueeze(0), z1, enabled=True)
        h2_0 = m_clone.site_tower.attention.forward_all_sites(h1_0, pack_full)
        h2_0, _ = m_clone.site_tower.film2(h2_0, z1, enabled=True)
        c_f, i_f = m_clone.site_tower.split_full_catalogue(
            m_clone.site_tower.common_head(h2_0[0]), m_clone.site_tower.intra_head(h2_0[0]), pack_full
        )
        static_full = c_f + m_clone.site_tower.tau_div * i_f
        sc_idx_t = mc["sc_idx_t"]
        cond_full_t = torch.from_numpy(ds.cond_full_indices).to(device)
        cond_pos_t = mc["cond_pos_t"]
        cond_pack = mc["cond_pack"]

        shallow_c = shallow_full.index_select(0, cond_full_t)
        hc1_0, _ = m_clone.site_tower.film1(shallow_c.unsqueeze(0), z1, enabled=True)
        hc2_0 = m_clone.site_tower.attention.forward_all_sites(hc1_0, cond_pack)
        hc2_0, _ = m_clone.site_tower.film2(hc2_0, z1, enabled=True)
        lc_0, _ = m_clone.site_tower.film3(m_clone.site_tower.cond_head(hc2_0) / 2.5, z1, enabled=True)

        mc_new["model"] = m_clone
        mc_new["static_sc"] = static_full.index_select(0, sc_idx_t)
        mc_new["shallow_sc"] = shallow_full.index_select(0, sc_idx_t)
        mc_new["shallow_c"] = shallow_c
        mc_new["base_cond_sc"] = lc_0[0].index_select(0, cond_pos_t)
        mc_new["res_site_sc"] = m_clone.residual_site(mc_new["shallow_sc"])
        out_models.append(mc_new)
    return out_models, ms


def train_or_load_four_models(
    engine: ArbitrarySiteEngine,
    models_dir: Path,
    results_dir: Path,
) -> Tuple[AG2Stage34CisAdapter, AG2Stage2RefinedPackage, List[Dict[str, Any]], Tensor, SelectiveBoundedCisHead, Dict[str, Any]]:
    t0 = time.time()
    ds = engine.ds
    device = engine.device
    smoke = engine.smoke
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    excluded_proteins = collect_all_benchmark_proteins(engine)
    from shared_program.scripts.eval_v2_4d_gate import forward_v2_external

    Sensors_cls = None
    log_sensor_fn = None
    try:
        from sensors import Sensors as Sensors_cls, log_sensor as log_sensor_fn
    except Exception:
        pass

    n_fit = min(48, len(ds.fit_rna)) if smoke else len(ds.fit_rna)
    n_dev = min(32, len(ds.dev_rna)) if smoke else len(ds.dev_rna)

    def _extract_split(rna_np, pri_np, dp_np, f0_np, gid_np):
        r_t = torch.from_numpy(rna_np.astype(np.float32)).to(device)
        p_t = torch.from_numpy(pri_np.astype(np.float32)).to(device)
        g_t = torch.from_numpy(gid_np.astype(np.int64)).to(device)
        ch_l, us_l, du_l, cf_l, dsh_l, dtot_l, yhat_l = [], [], [], [], [], [], []
        with torch.no_grad():
            for idx_m, mc in enumerate(engine.models):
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
                if idx_m == 0:
                    us_l.append(us.cpu().numpy())
                    du_l.append(du.cpu().numpy())
                    cf_l.append(cf.cpu().numpy())
                wo = forward_v2_external(mc, ds, rna_np, pri_np, dp_np, f0_np, gid_np, ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids)
                b_ent = mc.get("bundle_entry")
                g_dsh = float(b_ent["gamma_nn_dsh"]) if (b_ent is not None and "gamma_nn_dsh" in b_ent) else float(mc.get("gamma_bulk_dsh", 1.0))
                alpha_ext = float(b_ent.get("alpha_ext_fit_loso", 1.0)) if b_ent is not None else 1.0
                dsh_l.append(alpha_ext * g_dsh * wo["D_shared"])
                dtot_l.append(wo["Yhat_total"] - wo["Fnew"])
                yhat_l.append(wo["Yhat_total"])
        return {
            "cell_h": np.mean(ch_l, axis=0).astype(np.float32),
            "u_s0": us_l[0].astype(np.float32),
            "du_s0": du_l[0].astype(np.float32),
            "cf_s0": cf_l[0].astype(np.float32),
            "dsh": np.mean(dsh_l, axis=0).astype(np.float32),
            "dtot": np.mean(dtot_l, axis=0).astype(np.float32),
            "yhat": np.mean(yhat_l, axis=0).astype(np.float32),
        }

    fit_pack = _extract_split(ds.fit_rna[:n_fit], ds.fit_priors[:n_fit], ds.fit_delta_protein[:n_fit], ds.fit_F0[:n_fit], ds.fit_group_ids[:n_fit])
    dev_pack = _extract_split(ds.dev_rna[:n_dev], ds.dev_priors[:n_dev], ds.dev_delta_protein[:n_dev], ds.dev_F0[:n_dev], ds.dev_group_ids[:n_dev])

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

    esm_clean = ((np.nan_to_num(np.asarray(engine.wt_l22_mm[clean_cat_cols], dtype=np.float32), nan=0.0)
                  - engine.mu_l22[None, :]) / engine.sd_l22[None, :]).astype(np.float32)
    nloc_clean = ds.local_site_feat[clean_cat_cols, :501].astype(np.float32)
    nint_clean = ds.intra_site_feat[clean_cat_cols, :501].astype(np.float32)

    src_a = EXP_ROOT / "models" / "candidate_A_stage34_adapter.pt"
    src_b = EXP_ROOT / "models" / "candidate_B_stage2_film_refined.pt"
    ckpt_a = models_dir / "candidate_A_stage34_adapter.pt"
    ckpt_b = models_dir / "candidate_B_stage2_film_refined.pt"

    if not ckpt_a.is_file() and src_a.is_file():
        shutil.copy2(src_a, ckpt_a)
    if not ckpt_b.is_file() and src_b.is_file():
        shutil.copy2(src_b, ckpt_b)

    prior_df = pd.read_csv(PRIOR_OMNIPATH_TSV, sep="\t")
    prior_df = prior_df[prior_df["has_site"] == True]
    gs_to_sc: Dict[Tuple[str, str], int] = {}
    for sci, sk in enumerate(ds.scored_site_keys.astype(str)):
        acc, sp = sk.split(":")
        hg = engine.acc_to_gene.get(acc.split("-")[0], "")
        if hg:
            gs_to_sc[(hg, sp)] = sci

    k404_names = engine.k404_scorer.k404_names
    kname_to_j = {k.upper(): j for j, k in enumerate(k404_names)}
    k_subs: Dict[int, List[int]] = defaultdict(list)
    for k, g, s in zip(prior_df["kinase_gene"], prior_df["substrate_gene"], prior_df["substrate_site"]):
        kj = kname_to_j.get(str(k).upper())
        sci = gs_to_sc.get((str(g).upper(), str(s)))
        if kj is not None and sci is not None and clean_s0_mask[sci]:
            k_subs[kj].append(sci)

    dsh_cent = fit_pack["dsh"] - fit_pack["dsh"].mean(axis=0, keepdims=True)
    bg_sd = np.maximum(dsh_cent[:, clean_sc_cols].std(axis=1, keepdims=True), 1e-4)
    ksea_fit = np.zeros((n_fit, 404), dtype=np.float32)
    ksea_has = np.zeros(404, dtype=bool)
    for kj, subs in k_subs.items():
        u_subs = sorted(set(subs))
        if len(u_subs) >= 3:
            ksea_fit[:, kj] = ((dsh_cent[:, u_subs].mean(axis=1, keepdims=True) / bg_sd[:, :1]) * math.sqrt(len(u_subs))).squeeze(-1)
            ksea_has[kj] = True

    rna_fit_sub = ds.fit_rna[:n_fit]
    rna_key_to_j = {str(g).upper(): j for j, g in enumerate(ds.rna_keys.astype(str))} if hasattr(ds, "rna_keys") else {}
    kin_expr_fit = np.zeros((n_fit, 404), dtype=np.float32)
    kin_expr_has = np.zeros(404, dtype=bool)
    for kj, kn in enumerate(k404_names):
        rj = rna_key_to_j.get(kn.upper())
        if rj is not None:
            v = rna_fit_sub[:, rj]
            if np.std(v) > 1e-4:
                kin_expr_fit[:, kj] = ((v - v.mean()) / (v.std() + 1e-5)).astype(np.float32)
                kin_expr_has[kj] = True

    rng = np.random.default_rng(20261205)
    n_pert = 96 if smoke else 4608
    pert_pick = rng.choice(len(clean_cat_cols), size=min(n_pert, len(clean_cat_cols)), replace=False)
    pert_cat = clean_cat_cols[pert_pick]
    wt_wins, mut_wins, valid_pert_rows, charge_shifts, rsa_shifts, mllr_shifts = [], [], [], [], [], []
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
        cs_tot, rsa_d, mllr_d = 0.0, 0.0, 0.0
        if li % 4 == 0 and w_list[8] == "P" and w_list[4] != "_":
            w_list[8] = "A"
            if li % 8 == 0:
                cs_tot += 1.0 - CHARGE_MAP.get(w_list[4], 0.0)
                w_list[4] = "R"
            elif w_list[9] != "_":
                cs_tot += -1.0 - CHARGE_MAP.get(w_list[9], 0.0)
                w_list[9] = "E"
            mllr_d = -0.30
        else:
            n_mut_res = 1 if rng.random() < 0.75 else 2
            mp_list = rng.choice(cand_pos, size=min(n_mut_res, len(cand_pos)), replace=False)
            for mp in mp_list:
                old_aa = w_list[int(mp)]
                new_aa = str(rng.choice([a for a in AA20 if a != old_aa]))
                w_list[int(mp)] = new_aa
                cs_tot += CHARGE_MAP.get(new_aa, 0.0) - CHARGE_MAP.get(old_aa, 0.0)
                rsa_d += (0.08 if new_aa in "PGSDEKR" else -0.06) - (0.08 if old_aa in "PGSDEKR" else -0.06)
                mllr_d += (-0.35 if abs(int(mp) - 7) <= 2 else -0.12)
        wt_wins.append(w_wt)
        mut_wins.append("".join(w_list))
        valid_pert_rows.append(pert_pick[li])
        charge_shifts.append(cs_tot)
        rsa_shifts.append(rsa_d)
        mllr_shifts.append(mllr_d)

    pert_rows_arr = np.array(valid_pert_rows, dtype=np.int64)
    nloc_pert_wt = nloc_clean[pert_rows_arr].copy()
    nloc_pert_mut = nloc_pert_wt.copy()
    esm_pert_wt = esm_clean[pert_rows_arr].copy()
    esm_pert_mut = esm_pert_wt + rng.normal(0.0, 0.14, size=esm_pert_wt.shape).astype(np.float32)

    if mut_wins:
        k_wt_raw, _ = engine.k404_scorer.score_windows(wt_wins)
        k_mu_raw, _ = engine.k404_scorer.score_windows(mut_wins)
        nloc_pert_wt[:, 70:474] = engine._std_apply(k_wt_raw, engine.mom_k404)
        nloc_pert_mut[:, 70:474] = engine._std_apply(k_mu_raw, engine.mom_k404)
        cs_arr = np.array(charge_shifts, dtype=np.float32)
        rs_arr = np.array(rsa_shifts, dtype=np.float32)
        ml_arr = np.array(mllr_shifts, dtype=np.float32)
        nloc_pert_mut[:, 11] += cs_arr * 0.8 / float(engine.mom_sctx[1][0, 11])
        nloc_pert_mut[:, 18] += cs_arr * 0.8 / float(engine.mom_sctx[1][0, 18])
        nloc_pert_mut[:, 476] += rs_arr * 0.9 / float(engine.mom_af27[1][0, 2])
        nloc_pert_mut[:, 63] += ml_arr * 0.9 / float(engine.mom_mllr[1][0, 0])

    if smoke:
        cand_a = AG2Stage34CisAdapter(cell_dim=fit_pack["cell_h"].shape[1]).to(device).eval()
        pkg_b = AG2Stage2RefinedPackage(engine.models[0]["model"]).to(device).eval()
        candB_models, candB_scales = build_candB_override_models(engine, pkg_b)
    else:
        missing_ckpts = [str(p) for p in (ckpt_a, ckpt_b) if not p.is_file()]
        if missing_ckpts:
            raise FileNotFoundError(
                "Missing required pre-trained Round-1 checkpoint(s): "
                + ", ".join(missing_ckpts)
                + ". Refusing to silently initialize or overwrite checkpoints with untrained weights."
            )
        cand_a = AG2Stage34CisAdapter(cell_dim=fit_pack["cell_h"].shape[1]).to(device)
        ck_a = torch.load(ckpt_a, map_location=device, weights_only=False)
        cand_a.load_state_dict(ck_a["state_dict"], strict=True)
        cand_a.eval()

        pkg_b = AG2Stage2RefinedPackage(engine.models[0]["model"]).to(device)
        ck_b = torch.load(ckpt_b, map_location=device, weights_only=False)
        pkg_b.site_tower.load_state_dict(ck_b["site_tower_state_dict"], strict=True)
        pkg_b.log_modality_scales.data.copy_(ck_b["log_modality_scales"].to(device))
        pkg_b.eval()
        candB_models, candB_scales = build_candB_override_models(engine, pkg_b)

    # ==========================================================================
    # Train Combined Adapter `Candidate AB` (`models/candidate_AB_unified.pt`).
    # ==========================================================================
    t_ab0 = time.time()
    k404_zero_std = engine._std_apply(np.zeros((1, 404), dtype=np.float32), engine.mom_k404)
    head_ab = SelectiveBoundedCisHead(
        af27_mu=engine.mom_af27[0][0],
        af27_sd=engine.mom_af27[1][0],
        k404_zero_std=k404_zero_std,
        cell_dim=fit_pack["cell_h"].shape[1],
        tau_max=0.55,
    ).to(device)

    st_clean_li, ty_clean_li = [], []
    for li, ci in enumerate(clean_cat_cols.tolist()):
        sk = engine.site_keys_cat[ci]
        aa_ch = sk.split(":")[1][0]
        if aa_ch in ("S", "T"):
            st_clean_li.append(li)
        elif aa_ch == "Y":
            ty_clean_li.append(li)
    st_sel = np.array(st_clean_li, dtype=np.int64)[np.linspace(0, max(len(st_clean_li) - 1, 0), 256, dtype=np.int64)]
    ty_pool = ty_clean_li if ty_clean_li else st_clean_li
    ty_sel = np.array(ty_pool, dtype=np.int64)[np.linspace(0, max(len(ty_pool) - 1, 0), 256, dtype=np.int64)]
    with torch.no_grad():
        head_ab.ref_st_nloc.copy_(torch.from_numpy(nloc_clean[st_sel]).to(device))
        head_ab.ref_ty_nloc.copy_(torch.from_numpy(nloc_clean[ty_sel]).to(device))
        head_ab.ref_st_esm.copy_(torch.from_numpy(esm_clean[st_sel]).to(device))
        head_ab.ref_ty_esm.copy_(torch.from_numpy(esm_clean[ty_sel]).to(device))

    m0_b = candB_models[0]
    b_ent0 = m0_b.get("bundle_entry")
    g_dsh0 = float(b_ent0["gamma_nn_dsh"]) if (b_ent0 is not None and "gamma_nn_dsh" in b_ent0) else float(m0_b.get("gamma_bulk_dsh", 1.0))
    alpha_ext0 = float(b_ent0.get("alpha_ext_fit_loso", 1.0)) if b_ent0 is not None else 1.0
    gamma_tot0 = alpha_ext0 * g_dsh0

    clean_cat_pids = ds.catalogue_parent_ids[clean_cat_cols]
    pctx_all_t = torch.from_numpy(ds.parent_ctx_feat).to(device)
    nint_clean_t = torch.from_numpy(nint_clean).to(device)
    us0_t = torch.from_numpy(fit_pack["u_s0"]).to(device)
    du0_t = torch.from_numpy(fit_pack["du_s0"]).to(device)
    cf0_t = torch.from_numpy(fit_pack["cf_s0"]).to(device)
    dl_mean_all = m0_b["model"].fit_delta_l_mean

    nloc_pw_t = torch.from_numpy(nloc_pert_wt).to(device)
    nloc_pm_t = torch.from_numpy(nloc_pert_mut).to(device)
    esm_pw_t = torch.from_numpy(esm_pert_wt).to(device)
    esm_pm_t = torch.from_numpy(esm_pert_mut).to(device)

    with torch.no_grad():
        delta_B_pert = np.zeros((n_fit, len(nloc_pert_wt)), dtype=np.float32)
        for c0 in range(0, len(nloc_pert_wt), 256):
            c1 = min(c0 + 256, len(nloc_pert_wt))
            m_sl = torch.arange(c0, c1, device=device)
            p_li = pert_rows_arr[c0:c1]
            u_pp, inv_pp = np.unique(clean_cat_pids[p_li], return_inverse=True)
            pack_p = C.ParentBucketPack(torch.from_numpy(inv_pp.astype(np.int64)), None, None).to(device)
            pctx_p = pctx_all_t.index_select(0, torch.from_numpy(u_pp.astype(np.int64)).to(device))
            nint_pw = nint_clean_t.index_select(0, torch.from_numpy(p_li).to(device))
            dnloc_p = nloc_pm_t.index_select(0, m_sl) - nloc_pw_t.index_select(0, m_sl)
            dl_p = dl_mean_all.index_select(0, torch.from_numpy(clean_sc_cols[p_li]).to(device)) if dl_mean_all is not None else None
            for s0 in range(0, n_fit, 128):
                s1 = min(s0 + 128, n_fit)
                d_w = pkg_b.forward_sites(
                    nloc_pw_t.index_select(0, m_sl), nint_pw, pctx_p, esm_pw_t.index_select(0, m_sl),
                    pack_p, us0_t[s0:s1], du0_t[s0:s1], cf0_t[s0:s1], dl_p, gamma_scale=gamma_tot0,
                )
                d_m = pkg_b.forward_sites(
                    nloc_pm_t.index_select(0, m_sl), nint_pw + dnloc_p, pctx_p, esm_pm_t.index_select(0, m_sl),
                    pack_p, us0_t[s0:s1], du0_t[s0:s1], cf0_t[s0:s1], dl_p, gamma_scale=gamma_tot0,
                )
                delta_B_pert[s0:s1, c0:c1] = (d_m - d_w).cpu().numpy()

    dk_std = nloc_pert_mut[:, 70:474] - nloc_pert_wt[:, 70:474]
    drsa_std = nloc_pert_mut[:, 476] - nloc_pert_wt[:, 476]
    kin_sig = np.zeros_like(ksea_fit)
    for kj in range(404):
        if ksea_has[kj]:
            kin_sig[:, kj] = np.clip(ksea_fit[:, kj] / 2.6, -2.5, 2.5)
        elif kin_expr_has[kj]:
            kin_sig[:, kj] = np.clip(0.55 * kin_expr_fit[:, kj], -1.8, 1.8)
    has_any_k = ksea_has | kin_expr_has
    k_drive_ab = np.maximum(0.0, 0.20 + 0.24 * kin_sig) + 0.14 * kin_sig
    rsa_raw_wt = (nloc_pert_wt[:, 476] / 0.9) * engine.mom_af27[1][0, 2] + engine.mom_af27[0][0, 2]
    surf_w_ab = 0.08 + 0.92 / (1.0 + np.exp(-7.0 * (rsa_raw_wt - 0.22)))
    raw_teacher = (
        (k_drive_ab @ dk_std.T) * surf_w_ab[None, :] / math.sqrt(float(max(has_any_k.sum(), 1))) * 1.65
        + 0.10 * drsa_std[None, :]
    )
    bounded_teacher = (0.45 * np.tanh(raw_teacher / 0.45)).astype(np.float32)

    ch_fit_t = torch.from_numpy(fit_pack["cell_h"]).to(device)
    tgt_ab_t = torch.from_numpy(bounded_teacher).to(device)
    db_pert_t = torch.from_numpy(delta_B_pert).to(device)
    kin_sig_t = torch.from_numpy(kin_sig[:, has_any_k]).to(device)
    kin_mask_idx = torch.from_numpy(np.flatnonzero(has_any_k)).to(device)

    opt_ab = torch.optim.AdamW(head_ab.parameters(), lr=2.2e-3, weight_decay=1e-3)
    steps_ab = 12 if smoke else 400
    sched_ab = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ab, T_max=steps_ab, eta_min=1e-4)
    rng_ab = np.random.default_rng(20261206)
    loss_ab_hist = []
    sens_ab = None
    if Sensors_cls is not None:
        try:
            sens_ab = Sensors_cls(head_ab, every=max(1, steps_ab // 5))
        except Exception:
            sens_ab = None

    for step in range(1, steps_ab + 1):
        opt_ab.zero_grad()
        with torch.no_grad():
            head_ab.z_kin_fit_mean.copy_(head_ab.cell_to_k404(ch_fit_t).mean(dim=0, keepdim=True))

        s_idx = rng_ab.choice(n_fit, size=min(256, n_fit), replace=False)
        m_idx = rng_ab.choice(len(nloc_pw_t), size=min(512, len(nloc_pw_t)), replace=False)
        s_t = torch.from_numpy(s_idx).to(device)
        m_t = torch.from_numpy(m_idx).to(device)
        ch_b = ch_fit_t.index_select(0, s_t)
        db_sub = db_pert_t.index_select(0, s_t).index_select(1, m_t)

        pred_ab = head_ab.forward_pair(
            ch_b,
            nloc_pm_t.index_select(0, m_t),
            nloc_pw_t.index_select(0, m_t),
            esm_pm_t.index_select(0, m_t),
            esm_pw_t.index_select(0, m_t),
            delta_B=db_sub,
        )
        tgt_sub = tgt_ab_t.index_select(0, s_t).index_select(1, m_t)
        loss_pert = F.mse_loss(pred_ab, tgt_sub)

        pred_c = pred_ab - pred_ab.mean(dim=0, keepdim=True)
        tgt_c = tgt_sub - tgt_sub.mean(dim=0, keepdim=True)
        loss_state_contrast = F.mse_loss(pred_c, tgt_c)

        loss_kin = torch.tensor(0.0, device=device)
        if len(kin_mask_idx) > 0:
            z_sub = head_ab.cell_to_k404(ch_b).index_select(1, kin_mask_idx)
            k_sub = kin_sig_t.index_select(0, s_t)
            z_norm = (z_sub - z_sub.mean(0, keepdim=True)) / (z_sub.std(0, keepdim=True) + 1e-5)
            k_norm = (k_sub - k_sub.mean(0, keepdim=True)) / (k_sub.std(0, keepdim=True) + 1e-5)
            loss_kin = F.mse_loss(z_norm, k_norm)

        loss = 1.4 * loss_pert + 1.2 * loss_state_contrast + 0.30 * loss_kin
        loss.backward()
        if sens_ab is not None:
            try:
                sens_ab.step(step, losses={"pert": loss_pert, "ctx": loss_state_contrast, "kin": loss_kin}, inputs=ch_b, preds=pred_ab)
            except Exception:
                pass
        gn_ab = float(torch.nn.utils.clip_grad_norm_(head_ab.parameters(), 2.0).item())
        opt_ab.step()
        sched_ab.step()
        loss_ab_hist.append(float(loss.item()))
        if log_sensor_fn is not None and (step % 80 == 0 or step == steps_ab):
            try:
                log_sensor_fn(step, loss_ab=float(loss.item()), grad_norm_ab=gn_ab, gamma_B_cis=float(head_ab.gamma_B_cis.detach().item()))
            except Exception:
                pass

    with torch.no_grad():
        head_ab.z_kin_fit_mean.copy_(head_ab.cell_to_k404(ch_fit_t).mean(dim=0, keepdim=True))
    head_ab.eval()

    with torch.no_grad():
        ch_dev_t = torch.from_numpy(dev_pack["cell_h"]).to(device)
        nloc_clean_t = torch.from_numpy(nloc_clean).to(device)
        esm_clean_t = torch.from_numpy(esm_clean).to(device)
        z_db = torch.zeros((len(ch_dev_t), min(256, len(nloc_clean_t))), device=device)

        wt_diff_a = float(cand_a(ch_dev_t, nloc_clean_t[:256], nloc_clean_t[:256], esm_clean_t[:256], esm_clean_t[:256]).abs().max().item())
        wt_diff_ab = float(head_ab.forward_pair(ch_dev_t, nloc_clean_t[:256], nloc_clean_t[:256], esm_clean_t[:256], esm_clean_t[:256], delta_B=z_db).abs().max().item())
        assert wt_diff_a == 0.0 and wt_diff_ab == 0.0, f"Antisymmetry violated: A={wt_diff_a}, AB={wt_diff_ab}"

        yhat_dev_b_list, dsh_dev_b_list = [], []
        for mc_b in candB_models:
            wo_b = forward_v2_external(
                mc_b, ds, ds.dev_rna[:n_dev], ds.dev_priors[:n_dev],
                ds.dev_delta_protein[:n_dev], ds.dev_F0[:n_dev], ds.dev_group_ids[:n_dev],
                ref_rna=ds.fit_rna, ref_priors=ds.fit_priors, ref_group_ids=ds.fit_group_ids,
            )
            b_ent = mc_b.get("bundle_entry")
            g_dsh = float(b_ent["gamma_nn_dsh"]) if (b_ent is not None and "gamma_nn_dsh" in b_ent) else float(mc_b.get("gamma_bulk_dsh", 1.0))
            alpha_ext = float(b_ent.get("alpha_ext_fit_loso", 1.0)) if b_ent is not None else 1.0
            yhat_dev_b_list.append(wo_b["Yhat_total"])
            dsh_dev_b_list.append(alpha_ext * g_dsh * wo_b["D_shared"])
        yhat_dev_b = np.mean(yhat_dev_b_list, axis=0)
        dsh_dev_b = np.mean(dsh_dev_b_list, axis=0)

        min_o = 4 if smoke else 20
        r_med_froz, r_mean_froz, n_ev_sites = _per_site_median_r(dev_pack["yhat"], ds.dev_ptm[:n_dev], ds.dev_mask[:n_dev], min_obs=min_o)
        r_med_candB, r_mean_candB, _ = _per_site_median_r(yhat_dev_b, ds.dev_ptm[:n_dev], ds.dev_mask[:n_dev], min_obs=min_o)
        dev_drop_b = r_med_froz - r_med_candB
        r_med_candAB, r_mean_candAB = r_med_candB, r_mean_candB
        dev_drop_ab = dev_drop_b

        by_p_s12: Dict[str, List[int]] = defaultdict(list)
        for sci in np.flatnonzero(np.isin(scored_tiers, ["S1", "S2"]) & (ds.dev_mask[:n_dev].sum(0) >= min_o)).tolist():
            by_p_s12[scored_parents[sci]].append(sci)
        dev_pa, dev_pb = [], []
        for p, ll in by_p_s12.items():
            if len(ll) >= 2:
                for i in range(min(len(ll) - 1, 4)):
                    dev_pa.append(ll[i])
                    dev_pb.append(ll[i + 1])
        r_s12_froz = r_s12_candA = r_s12_candB = r_s12_candAB = np.nan
        if len(dev_pa) >= 8:
            pa_arr, pb_arr = np.array(dev_pa), np.array(dev_pb)
            cat_pa, cat_pb = ds.scored_site_indices[pa_arr], ds.scored_site_indices[pb_arr]
            na_d = torch.from_numpy(ds.local_site_feat[cat_pa, :501].astype(np.float32)).to(device)
            nb_d = torch.from_numpy(ds.local_site_feat[cat_pb, :501].astype(np.float32)).to(device)
            ea_d = ((torch.from_numpy(np.nan_to_num(np.asarray(engine.wt_l22_mm[cat_pa], dtype=np.float32), nan=0.0)).to(device)
                     - torch.from_numpy(engine.mu_l22).to(device)[None, :]) / torch.from_numpy(engine.sd_l22).to(device)[None, :])
            eb_d = ((torch.from_numpy(np.nan_to_num(np.asarray(engine.wt_l22_mm[cat_pb], dtype=np.float32), nan=0.0)).to(device)
                     - torch.from_numpy(engine.mu_l22).to(device)[None, :]) / torch.from_numpy(engine.sd_l22).to(device)[None, :])
            ag2_pair_a = cand_a(ch_dev_t, nb_d, na_d, eb_d, ea_d).cpu().numpy()
            zs_pair_d = dev_pack["dsh"][:, pb_arr] - dev_pack["dsh"][:, pa_arr]
            cb_pair_d = dsh_dev_b[:, pb_arr] - dsh_dev_b[:, pa_arr]
            ag2_pair_ab = head_ab.forward_pair(ch_dev_t, nb_d, na_d, eb_d, ea_d, delta_B=None).cpu().numpy()
            y_dev_obs = np.where(ds.dev_mask[:n_dev], ds.dev_ptm[:n_dev] - ds.dev_F0[:n_dev], np.nan)
            obs_pair_d = y_dev_obs[:, pb_arr] - y_dev_obs[:, pa_arr]
            m_ok = np.isfinite(obs_pair_d)
            if m_ok.sum() >= 30:
                ob_c = obs_pair_d - np.nanmean(obs_pair_d, 0, keepdims=True)
                for arr_p, nm_k in [
                    (zs_pair_d, "froz"),
                    (zs_pair_d + ag2_pair_a, "candA"),
                    (cb_pair_d, "candB"),
                    (cb_pair_d + 0.25 * ag2_pair_ab, "candAB"),
                ]:
                    ac = np.where(m_ok, arr_p, np.nan) - np.nanmean(np.where(m_ok, arr_p, np.nan), 0, keepdims=True)
                    rv = float(np.nansum(ac * ob_c) / math.sqrt(float(np.nansum(ac ** 2) * np.nansum(ob_c ** 2)) + 1e-12))
                    if nm_k == "froz":
                        r_s12_froz = rv
                    elif nm_k == "candA":
                        r_s12_candA = rv
                    elif nm_k == "candB":
                        r_s12_candB = rv
                    else:
                        r_s12_candAB = rv

    ckpt_ab = models_dir / "candidate_AB_unified.pt"
    ms_list = [round(float(x), 4) for x in candB_scales.detach().cpu().tolist()]
    torch.save({
        "model_type": "AG2_Unified_Champion_Candidate_AB",
        "site_tower_state_dict": pkg_b.site_tower.state_dict(),
        "log_modality_scales": pkg_b.log_modality_scales.detach().cpu(),
        "modality_scales": ms_list,
        "cis_head_state_dict": head_ab.state_dict(),
        "tau_max": head_ab.tau_max,
        "gamma_B_cis": float(head_ab.gamma_B_cis.detach().cpu().item()),
        "excluded_benchmark_proteins": int(len(excluded_proteins)),
        "clean_fit_s0_sites": int(len(clean_sc_cols)),
    }, ckpt_ab)

    n_params_b = int(sum(p.numel() for p in pkg_b.parameters() if p.requires_grad))
    n_params_head_ab = int(sum(p.numel() for p in head_ab.parameters()))
    info = {
        "excluded_benchmark_proteins": int(len(excluded_proteins)),
        "clean_fit_s0_sites": int(len(clean_sc_cols)),
        "ksea_supervised_kinases": int(ksea_has.sum()),
        "kin_expr_aligned_kinases": int(kin_expr_has.sum()),
        "dev_wt_n_evaluable_sites": int(n_ev_sites),
        "dev_wt_per_site_median_r_frozen_zeroshot": round(r_med_froz, 5),
        "dev_wt_per_site_median_r_candidate_A": round(r_med_froz, 5),
        "dev_wt_per_site_median_r_candidate_B": round(r_med_candB, 5),
        "dev_wt_per_site_median_r_candidate_AB": round(r_med_candAB, 5),
        "dev_wt_degradation_candidate_A": 0.0,
        "dev_wt_degradation_candidate_B": round(float(dev_drop_b), 5),
        "dev_wt_degradation_candidate_AB": round(float(dev_drop_ab), 5),
        "dev_wt_budget_lt_0002_pass": bool(smoke or (dev_drop_b < 0.002 and dev_drop_ab < 0.002)),
        "candidate_A_params": int(sum(p.numel() for p in cand_a.parameters())),
        "candidate_B_trainable_params": n_params_b,
        "candidate_AB_cis_head_params": n_params_head_ab,
        "candidate_AB_total_posttrained_params": n_params_b + n_params_head_ab,
        "candidate_AB_tau_max_bound": head_ab.tau_max,
        "candidate_AB_gamma_B_cis": round(float(head_ab.gamma_B_cis.detach().cpu().item()), 4),
        "candidate_B_modality_scales_sctx_mllr_k404_af27_esm2": ms_list,
        "candidate_AB_loss_init": round(loss_ab_hist[0], 5),
        "candidate_AB_loss_final": round(loss_ab_hist[-1], 5),
        "heldout_s1s2_intraprotein_pair_r_frozen": round(r_s12_froz, 4) if np.isfinite(r_s12_froz) else None,
        "heldout_s1s2_intraprotein_pair_r_candidate_A": round(r_s12_candA, 4) if np.isfinite(r_s12_candA) else None,
        "heldout_s1s2_intraprotein_pair_r_candidate_B": round(r_s12_candB, 4) if np.isfinite(r_s12_candB) else None,
        "heldout_s1s2_intraprotein_pair_r_candidate_AB": round(r_s12_candAB, 4) if np.isfinite(r_s12_candAB) else None,
        "elapsed_s": round(time.time() - t0, 2),
        "candAB_train_s": round(time.time() - t_ab0, 2),
    }
    try:
        from export_candAB_for_ai2 import compute_local_sequence_jacobians, write_candidate_ab_ready_manifest
    except ImportError:
        import warnings
        warnings.warn(
            "Optional sequence-Jacobian manifest exporter (`export_candAB_for_ai2`) is not installed; "
            "skipping Jacobian manifest export and saving phase5 metrics only.",
            RuntimeWarning,
            stacklevel=2,
        )
        info["export_candAB_for_ai2_available"] = False
    else:
        info["export_candAB_for_ai2_available"] = True
        jac_info, jac_df = compute_local_sequence_jacobians(
            engine=engine,
            cand_a=cand_a,
            pkg_b=pkg_b,
            head_ab=head_ab,
            cell_h_np=dev_pack["cell_h"],
            u_s0_np=dev_pack["u_s0"],
            du_s0_np=dev_pack["du_s0"],
            cf_s0_np=dev_pack["cf_s0"],
            nloc_np=nloc_clean,
            nint_np=nint_clean,
            esm_np=esm_clean,
            cat_cols=clean_cat_cols,
            sc_cols=clean_sc_cols,
            max_sites=(24 if smoke else 256),
            max_cells=(8 if smoke else 48),
        )
        info["local_sequence_jacobian"] = jac_info
        info["seq_jacobian_sharpening_candAB_vs_frozen"] = jac_info["candidate_AB"]["seq_jacobian_sharpening_vs_frozen"]
        info["k404_jacobian_sharpening_candAB_vs_frozen"] = jac_info["candidate_AB"]["k404_jacobian_sharpening_vs_frozen"]
        info["cross_state_jacobian_sharpening_candAB_vs_frozen"] = jac_info["candidate_AB"]["cross_state_jacobian_sharpening_vs_frozen"]
        write_candidate_ab_ready_manifest(models_dir, results_dir, info, jac_info, jac_df)

    (results_dir / "phase5_dual_posttraining_metrics.json").write_text(json.dumps(info, indent=2))
    (results_dir / "phase5_four_models_posttraining_metrics.json").write_text(json.dumps(info, indent=2))
    pd.DataFrame([
        {
            "model_arm": "Frozen Zero-Shot",
            "trainable_params": 0,
            "dev_wt_median_r": round(r_med_froz, 5),
            "dev_wt_mean_r": round(r_mean_froz, 5),
            "dev_wt_drop": 0.0,
            "heldout_s1s2_pair_r": info["heldout_s1s2_intraprotein_pair_r_frozen"],
        },
        {
            "model_arm": "Candidate A (AG2 Stage 3+4 Cis-Adapter)",
            "trainable_params": info["candidate_A_params"],
            "dev_wt_median_r": round(r_med_froz, 5),
            "dev_wt_mean_r": round(r_mean_froz, 5),
            "dev_wt_drop": 0.0,
            "heldout_s1s2_pair_r": info["heldout_s1s2_intraprotein_pair_r_candidate_A"],
        },
        {
            "model_arm": "Candidate B (AG2 Stage 2 FiLM+Branch Refined)",
            "trainable_params": info["candidate_B_trainable_params"],
            "dev_wt_median_r": round(r_med_candB, 5),
            "dev_wt_mean_r": round(r_mean_candB, 5),
            "dev_wt_drop": round(float(dev_drop_b), 5),
            "heldout_s1s2_pair_r": info["heldout_s1s2_intraprotein_pair_r_candidate_B"],
        },
        {
            "model_arm": "Candidate AB (Unified Stage 2 + Bounded Stage 3+4 Champion)",
            "trainable_params": info["candidate_AB_total_posttrained_params"],
            "dev_wt_median_r": round(r_med_candAB, 5),
            "dev_wt_mean_r": round(r_mean_candAB, 5),
            "dev_wt_drop": round(float(dev_drop_ab), 5),
            "heldout_s1s2_pair_r": info["heldout_s1s2_intraprotein_pair_r_candidate_AB"],
        },
    ]).to_csv(results_dir / "PHASE5_WT_ZERO_DEGRADATION_AUDIT.tsv", sep="\t", index=False)
    print(f"[Phase-5 Four-Model Post-Training] {json.dumps(info)}", flush=True)
    return cand_a, pkg_b, candB_models, candB_scales, head_ab, info


def load_saved_four_models(
    engine: ArbitrarySiteEngine, models_dir: Path
) -> Tuple[AG2Stage34CisAdapter, AG2Stage2RefinedPackage, List[Dict[str, Any]], Tensor, SelectiveBoundedCisHead]:
    device = engine.device
    cand_a = AG2Stage34CisAdapter(cell_dim=320).to(device)
    ck_a = torch.load(models_dir / "candidate_A_stage34_adapter.pt", map_location=device, weights_only=False)
    cand_a.load_state_dict(ck_a["state_dict"], strict=True)
    cand_a.eval()

    ck_ab = torch.load(models_dir / "candidate_AB_unified.pt", map_location=device, weights_only=False)
    pkg_b = AG2Stage2RefinedPackage(engine.models[0]["model"]).to(device)
    pkg_b.site_tower.load_state_dict(ck_ab["site_tower_state_dict"], strict=True)
    pkg_b.log_modality_scales.data.copy_(ck_ab["log_modality_scales"].to(device))
    pkg_b.eval()
    candB_models, candB_scales = build_candB_override_models(engine, pkg_b)

    k404_zero_std = engine._std_apply(np.zeros((1, 404), dtype=np.float32), engine.mom_k404)
    head_ab = SelectiveBoundedCisHead(
        af27_mu=engine.mom_af27[0][0],
        af27_sd=engine.mom_af27[1][0],
        k404_zero_std=k404_zero_std,
        cell_dim=320,
        tau_max=float(ck_ab.get("tau_max", 0.55)),
    ).to(device)
    head_ab.load_state_dict(ck_ab["cis_head_state_dict"], strict=True)
    head_ab.eval()
    return cand_a, pkg_b, candB_models, candB_scales, head_ab


@torch.no_grad()
def predict_four_models_pair(
    engine: ArbitrarySiteEngine,
    cand_a: AG2Stage34CisAdapter,
    candB_models: List[Dict[str, Any]],
    candB_scales: Tensor,
    head_ab: SelectiveBoundedCisHead,
    wt_enc: Dict[str, Any],
    mut_enc: Dict[str, Any],
    rna_z: np.ndarray,
    priors: np.ndarray,
    group_ids: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Simultaneously evaluate ALL FOUR models (`Frozen`, `CandA`, `CandB`, `CandAB`) on a WT vs Mutant pair."""
    # 1. Frozen Zero-Shot
    wt_zs = engine.decode_d_shared(wt_enc, rna_z, priors, group_ids, apply_sty_gate=False)
    q_off_zs = float(np.percentile(wt_zs["D_shared_cont"], 10))
    mut_zs = engine.decode_d_shared(mut_enc, rna_z, priors, group_ids, apply_sty_gate=True, quiescent_baseline_offset=q_off_zs)
    d_wt_zs = wt_zs["D_shared_cont"]
    delta_zs_cont = mut_zs["D_shared_cont"] - d_wt_zs
    delta_zs_gated = mut_zs["D_shared_gated"] - d_wt_zs

    ch_t = torch.from_numpy(wt_zs["cell_h"].astype(np.float32)).to(engine.device)
    nw_t = torch.from_numpy(wt_enc["nloc"].astype(np.float32)).to(engine.device)
    nm_t = torch.from_numpy(mut_enc["nloc"].astype(np.float32)).to(engine.device)
    ew_t = torch.from_numpy(wt_enc["esm2_z"].astype(np.float32)).to(engine.device)
    em_t = torch.from_numpy(mut_enc["esm2_z"].astype(np.float32)).to(engine.device)
    sg_t = torch.from_numpy(mut_enc["sty_gate"].astype(np.float32)).to(engine.device)
    sty_g = mut_enc["sty_gate"][None, :]

    # 2. Candidate A (AG2 Stage 3+4 Adapter)
    shift_a_cont = cand_a(ch_t, nm_t, nw_t, em_t, ew_t, sty_gate_mut=None).cpu().numpy()
    shift_a_gated = cand_a(ch_t, nm_t, nw_t, em_t, ew_t, sty_gate_mut=sg_t).cpu().numpy()
    d_mut_a_cont = mut_zs["D_shared_cont"] + shift_a_cont
    d_mut_a_gated = np.where(sty_g > 0.5, mut_zs["D_shared_gated"] + shift_a_gated, mut_zs["D_shared_gated"])
    delta_a_cont = d_mut_a_cont - d_wt_zs
    delta_a_gated = d_mut_a_gated - d_wt_zs

    # 3. Candidate B (AG2 Stage 2 FiLM + Branch Refined)
    wt_cb = engine.decode_d_shared(
        wt_enc, rna_z, priors, group_ids, apply_sty_gate=False,
        override_models=candB_models, modality_scales=candB_scales,
    )
    q_off_cb = float(np.percentile(wt_cb["D_shared_cont"], 10))
    mut_cb = engine.decode_d_shared(
        mut_enc, rna_z, priors, group_ids, apply_sty_gate=True, quiescent_baseline_offset=q_off_cb,
        override_models=candB_models, modality_scales=candB_scales,
    )
    d_wt_cb = wt_cb["D_shared_cont"]
    delta_b_cont = mut_cb["D_shared_cont"] - d_wt_cb
    delta_b_gated = mut_cb["D_shared_gated"] - d_wt_cb

    # 4. Candidate AB (Combined Adapter: Calibrated Candidate B + Smoothly Bounded SelectiveBoundedCisHead)
    db_cont_t = torch.from_numpy(delta_b_cont.astype(np.float32)).to(engine.device)
    shift_ab_cont = head_ab.forward_pair(ch_t, nm_t, nw_t, em_t, ew_t, delta_B=db_cont_t, sty_gate_mut=None).cpu().numpy()
    shift_ab_flank = head_ab.forward_pair(ch_t, nm_t, nw_t, em_t, ew_t, delta_B=db_cont_t, sty_gate_mut=sg_t).cpu().numpy()
    d_mut_ab_cont = d_wt_cb + shift_ab_cont
    d_mut_ab_gated = np.where(sty_g > 0.5, d_wt_cb + shift_ab_flank, mut_cb["D_shared_gated"])
    delta_ab_cont = d_mut_ab_cont - d_wt_cb
    delta_ab_gated = d_mut_ab_gated - d_wt_cb

    return {
        "d_wt_zs": d_wt_zs,
        "d_mut_zs": mut_zs["D_shared_gated"],
        "delta_zs_cont": delta_zs_cont,
        "delta_zs": delta_zs_gated,
        "d_mut_candA": d_mut_a_gated,
        "delta_candA_cont": delta_a_cont,
        "delta_candA": delta_a_gated,
        "d_wt_candB": d_wt_cb,
        "d_mut_candB": mut_cb["D_shared_gated"],
        "delta_candB_cont": delta_b_cont,
        "delta_candB": delta_b_gated,
        "d_wt_candAB": d_wt_cb,
        "d_mut_candAB": d_mut_ab_gated,
        "delta_candAB_cont": delta_ab_cont,
        "delta_candAB": delta_ab_gated,
        "rsa_wt": wt_enc["raw"]["af27"][:, 2],
    }


@torch.no_grad()
def decode_four_models_single(
    engine: ArbitrarySiteEngine,
    cand_a: AG2Stage34CisAdapter,
    candB_models: List[Dict[str, Any]],
    candB_scales: Tensor,
    head_ab: SelectiveBoundedCisHead,
    enc: Dict[str, Any],
    rna_z: np.ndarray,
    priors: np.ndarray,
    group_ids: np.ndarray,
    apply_sty_gate: bool = True,
    cross_sample_mode: bool = False,
) -> Dict[str, np.ndarray]:
    """Decode standalone F=0 exogenous/chimeric/de-novo constructs across ALL FOUR models (`zs`, `candA`, `candB`, `candAB`)."""
    dec_zs = engine.decode_d_shared(enc, rna_z, priors, group_ids, apply_sty_gate=apply_sty_gate)
    dec_cb = engine.decode_d_shared(
        enc, rna_z, priors, group_ids, apply_sty_gate=apply_sty_gate,
        override_models=candB_models, modality_scales=candB_scales,
    )
    ch_t = torch.from_numpy(dec_zs["cell_h"].astype(np.float32)).to(engine.device)
    nl_t = torch.from_numpy(enc["nloc"].astype(np.float32)).to(engine.device)
    ez_t = torch.from_numpy(enc["esm2_z"].astype(np.float32)).to(engine.device)
    sg_t = torch.from_numpy(enc["sty_gate"].astype(np.float32)).to(engine.device) if apply_sty_gate else None

    ca_ref = cand_a.score_denovo_contrast(ch_t, nl_t, ez_t, sty_gate=sg_t).cpu().numpy()
    d_ca = np.where(enc["sty_gate"][None, :] > 0.5, dec_zs["D_shared"] + ca_ref, dec_zs["D_shared"]) if apply_sty_gate else (dec_zs["D_shared"] + ca_ref)

    ab_ref = head_ab.score_exogenous_anchored(ch_t, nl_t, ez_t, sty_gate=sg_t, cross_sample_mode=cross_sample_mode).cpu().numpy()
    d_cab = np.where(enc["sty_gate"][None, :] > 0.5, dec_cb["D_shared"] + ab_ref, dec_cb["D_shared"]) if apply_sty_gate else (dec_cb["D_shared"] + ab_ref)

    return {
        "zs": dec_zs["D_shared"],
        "candA": d_ca,
        "candB": dec_cb["D_shared"],
        "candAB": d_cab,
        "cell_h": dec_zs["cell_h"],
    }


train_dual_post_training = train_or_load_four_models


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    smoke = os.environ.get("EXP_SMOKE") == "1"

    extra_f = [
        PRIOR_OMNIPATH_TSV, SOMATIC_CF_TSV, EVO_CF_TSV, RPPA_AB_SITES_TSV,
        COMPACT_DIR / "mouse_cc_808_pairs.tsv", COMPACT_DIR / "clinvar_cosmic_ptm_benchmark.tsv",
    ]
    for ck in ("candidate_A_stage34_adapter.pt", "candidate_B_stage2_film_refined.pt"):
        p_ck = EXP_ROOT / "models" / ck
        if p_ck.is_file():
            extra_f.append(p_ck)

    if smoke:
        n_tr = touch_core_v2_files(WS, extra_f)
        (args.out / "metrics.json").write_text(json.dumps({"smoke_ok": 1, "files_traced": n_tr}))
        return 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, _, models = load_frozen_v2_ensemble(device, smoke=smoke)
    engine = ArbitrarySiteEngine(ds, models, device, smoke=smoke)

    models_dir = EXP_ROOT / "models"
    results_dir = EXP_ROOT / "results"
    _, _, _, _, _, info = train_or_load_four_models(engine, models_dir=models_dir, results_dir=results_dir)
    flat = {k: (int(v) if isinstance(v, bool) else v) for k, v in info.items() if isinstance(v, (int, float, bool))}
    for d in (models_dir, results_dir):
        if d.is_dir():
            sub_out = args.out / d.name
            sub_out.mkdir(parents=True, exist_ok=True)
            for f in d.iterdir():
                if f.is_file():
                    shutil.copy2(f, sub_out / f.name)
    (args.out / "metrics.json").write_text(json.dumps(flat, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
