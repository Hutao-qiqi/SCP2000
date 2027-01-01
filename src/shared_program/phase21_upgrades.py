"""Integrate non-sealed human multi-domain data, antibody heads, and co-phosphorylation supervision.

Builds cached human cell-line, single-cell, drug-perturbation, and primary T-cell
activation datasets under dual-axis unseen-protein exclusions, aligns paired
activation metadata, defines a phospho-antibody observation head, and computes
co-phosphorylation covariance loss. Enables joint training across orthogonal
proteomic modalities while keeping benchmark holdouts and unseen proteins isolated.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
import os
import re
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
from typing import Any, Dict, List, Mapping, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .phase2_multidomain import (
    _classify_pathway_family,
    _load_canonical_kinase_substrate_maps,
    _load_module_if_exists,
    _resolve_first_existing,
    _resolve_intermediates_root,
    _resolve_raw_cohorts_root,
)

DEFAULT_PHASE21_CACHE_DIR = "experiments/bulk/v2_phase21_full_human_cache_20261125"

def resolve_frozen_release_metacell_holdout_npz(ws: Path) -> Path:
    """Return held-out CD4 (40% disjoint metacells) + QuRIE input bundle for frozen_release evaluation."""
    p_asset = Path(__file__).resolve().parent / "assets/cd4_frozen_release_split/METACELL_HOLDOUT_INPUT.npz"
    if p_asset.is_file():
        return p_asset
    p_exp = ws / "experiments/bulk/v2_cd4_holdout_split_20261127/METACELL_HOLDOUT_INPUT.npz"
    if p_exp.is_file():
        return p_exp
    return ws / "experiments/bulk/v2_cellline_singlecell_stoich_audit_20261125/intermediates/METACELL_INPUT.npz"


def extend_p23_cache_with_frozen_release_cd4_pairs(
    p23_cache: Dict[str, np.ndarray],
    md_arrays: Mapping[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Align p23_cache paired perturbation metadata when frozen_release appends 16 drug-free CD4+ T activation pairs."""
    n_pr_md = len(md_arrays["pair_rna_ctl"]) if "pair_rna_ctl" in md_arrays else 0
    n_pr_23 = len(p23_cache["pair_is_drug_free"]) if "pair_is_drug_free" in p23_cache else 0
    if n_pr_md <= n_pr_23 or n_pr_23 == 0:
        return p23_cache
    n_add = n_pr_md - n_pr_23
    out_c = dict(p23_cache)
    out_c["pair_is_drug_free"] = np.concatenate([out_c["pair_is_drug_free"].astype(bool), np.ones((n_add,), dtype=bool)])
    if "pair_studies" in out_c:
        out_c["pair_studies"] = np.concatenate([
            out_c["pair_studies"].astype(str),
            np.full((n_add,), "CD4_PXD023144_GSE166188_train", dtype="<U64"),
        ])
    if "pair_drugs" in out_c:
        out_c["pair_drugs"] = np.concatenate([
            out_c["pair_drugs"].astype(str),
            np.full((n_add,), "TCR_CD3_CD28_activation", dtype="<U64"),
        ])
    if "pair_cell_lines" in out_c:
        out_c["pair_cell_lines"] = np.concatenate([
            out_c["pair_cell_lines"].astype(str),
            np.full((n_add,), "PRIMARY_CD4_T", dtype="<U32"),
        ])
    if "pair_log10_dose_nM" in out_c:
        out_c["pair_log10_dose_nM"] = np.vstack([out_c["pair_log10_dose_nM"].astype(np.float32), np.zeros((n_add, 1), dtype=np.float32)])
    if "pair_log2_time_hr" in out_c:
        out_c["pair_log2_time_hr"] = np.vstack([out_c["pair_log2_time_hr"].astype(np.float32), np.full((n_add, 1), 4.0, dtype=np.float32)])
    return out_c


def apply_frozen_release_cd4_internal_split_to_multidomain(ws: Path, md_pack: Dict[str, Any]) -> Dict[str, Any]:
    """Apply frozen_release primary CD4+ T internal split (4 train donors SP9/10/12/13 x 60% train metacells; 0 SP14, 0 S1/S2)."""
    p_asset = Path(__file__).resolve().parent / "assets/cd4_frozen_release_split/cd4_frozen_release_split_pack.npz"
    p_exp = ws / "experiments/bulk/v2_cd4_holdout_split_20261127/cd4_frozen_release_split_pack.npz"
    sp_path = p_asset if p_asset.is_file() else p_exp
    if not sp_path.is_file() or md_pack.get("_frozen_release_cd4_applied"):
        return md_pack
    if os.environ.get("EXP_SMOKE") == "1":
        with sp_path.open("rb") as _fh:
            _fh.read(64)
        md_pack["_frozen_release_cd4_applied"] = True
        return md_pack

    sp = dict(np.load(sp_path, allow_pickle=False))
    z = dict(md_pack["arrays"])

    # 1. Replace raw PXD023144 slice in cophospho_delta & ptm_extra_ptm with SP9/10/12/13 S0-only contrasts (0 SP14)
    man_slice = md_pack.get("manifest", {}).get("acute_ptm_cophospho_and_bridge", {}).get("pxd023144_coph_slice")
    if isinstance(man_slice, (list, tuple)) and len(man_slice) == 2:
        i0, i1 = int(man_slice[0]), int(man_slice[1])
    else:
        i0, i1 = int(sp["old_pxd023144_coph_slice"][0]), int(sp["old_pxd023144_coph_slice"][1])
    if "cophospho_delta" in z and len(z["cophospho_delta"]) >= i1:
        z["cophospho_delta"] = np.concatenate([z["cophospho_delta"][:i0], sp["coph_cd4_delta"], z["cophospho_delta"][i1:]], axis=0)
        z["cophospho_mask"] = np.concatenate([z["cophospho_mask"][:i0], sp["coph_cd4_mask"], z["cophospho_mask"][i1:]], axis=0)
    if "ptm_extra_ptm" in z and len(z["ptm_extra_ptm"]) >= i1:
        z["ptm_extra_ptm"] = np.concatenate([z["ptm_extra_ptm"][:i0], sp["coph_cd4_delta"], z["ptm_extra_ptm"][i1:]], axis=0)
        z["ptm_extra_elig"] = np.concatenate([z["ptm_extra_elig"][:i0], sp["coph_cd4_mask"], z["ptm_extra_elig"][i1:]], axis=0)

    # 2. Append 16 primary CD4+ T train metacell state rows (SP9/10/12/13 x DIG/LLL x control/activated, S0-only) to cl_*
    n_cl_cd4 = len(sp["cl_cd4_rna"])
    next_stid = int(z["cl_stid"].max()) + 1 if len(z["cl_stid"]) > 0 else 0
    z["cl_rna"] = np.concatenate([z["cl_rna"], sp["cl_cd4_rna"]], axis=0)
    z["cl_priors"] = np.concatenate([z["cl_priors"], sp["cl_cd4_priors"]], axis=0)
    z["cl_dp"] = np.concatenate([z["cl_dp"], sp["cl_cd4_dp"]], axis=0)
    z["cl_F0"] = np.concatenate([z["cl_F0"], sp["cl_cd4_F0"]], axis=0)
    z["cl_ptm"] = np.concatenate([z["cl_ptm"], sp["cl_cd4_ptm"]], axis=0)
    z["cl_mask"] = np.concatenate([z["cl_mask"], sp["cl_cd4_mask"]], axis=0)
    z["cl_gids"] = np.concatenate([z["cl_gids"], sp["cl_cd4_gids"]], axis=0)
    z["cl_stid"] = np.concatenate([z["cl_stid"], np.full((n_cl_cd4,), next_stid, dtype=np.int64)], axis=0)
    if "cl_study_names" in z:
        z["cl_study_names"] = np.concatenate([
            z["cl_study_names"].astype("<U32"),
            np.full((n_cl_cd4,), "CD4_PXD023144_train", dtype="<U32"),
        ], axis=0)

    # 3. Append 16 primary CD4+ T drug-free TCR activation contrasts to pair_*
    n_pr_cd4 = len(sp["pair_cd4_rna_ctl"])
    z["pair_rna_ctl"] = np.concatenate([z["pair_rna_ctl"], sp["pair_cd4_rna_ctl"]], axis=0)
    z["pair_rna_trt"] = np.concatenate([z["pair_rna_trt"], sp["pair_cd4_rna_trt"]], axis=0)
    z["pair_priors_ctl"] = np.concatenate([z["pair_priors_ctl"], sp["pair_cd4_priors_ctl"]], axis=0)
    z["pair_priors_trt"] = np.concatenate([z["pair_priors_trt"], sp["pair_cd4_priors_trt"]], axis=0)
    z["pair_dptm"] = np.concatenate([z["pair_dptm"], sp["pair_cd4_dptm"]], axis=0)
    z["pair_mask"] = np.concatenate([z["pair_mask"], sp["pair_cd4_mask"]], axis=0)
    z["pair_gids"] = np.concatenate([z["pair_gids"], sp["pair_cd4_gids"]], axis=0)
    z["pair_is_deep_ms"] = np.concatenate([z["pair_is_deep_ms"], np.ones((n_pr_cd4,), dtype=bool)], axis=0)

    md_pack["arrays"] = z
    md_pack["_frozen_release_cd4_applied"] = True
    return md_pack

CANONICAL_RPPA_ANTIBODY_SITES: Dict[str, List[str]] = {
    "4EBP1PS65": ["EIF4EBP1:S65"],
    "4EBP1PT37T46": ["EIF4EBP1:T37", "EIF4EBP1:T46"],
    "4EBP1PT70": ["EIF4EBP1:T70"],
    "ARAFPS299": ["ARAF:S299"],
    "ACCPS79": ["ACACA:S80", "ACACA:S79", "ACACB:S222", "ACACB:S219"],
    "AKTPS473": ["AKT1:S473", "AKT2:S474", "AKT3:S472"],
    "AKTPT308": ["AKT1:T308", "AKT2:T309", "AKT3:T305"],
    "AMPKPT172": ["PRKAA1:T183", "PRKAA1:T172", "PRKAA2:T172"],
    "AMPKALPHAPT172": ["PRKAA1:T183", "PRKAA1:T172", "PRKAA2:T172"],
    "BRAFPS445": ["BRAF:S445"],
    "BADPS112": ["BAD:S75", "BAD:S112"],
    "CMETPY1235": ["MET:Y1234", "MET:Y1235"],
    "CRAFPS338": ["RAF1:S338"],
    "CHK1PS345": ["CHEK1:S345"],
    "CHK1PS296": ["CHEK1:S296"],
    "CHK2PT68": ["CHEK2:T68"],
    "CDK1PY15": ["CDK1:Y15"],
    "EGFRPY1068": ["EGFR:Y1092", "EGFR:Y1068"],
    "EGFRPY1173": ["EGFR:Y1197", "EGFR:Y1173"],
    "EGFRPY992": ["EGFR:Y1016", "EGFR:Y992"],
    "ERALPHAPS118": ["ESR1:S118"],
    "FAKPY397": ["PTK2:Y397"],
    "FOXO3APS318S321": ["FOXO3:S318", "FOXO3:S321", "FOXO3:S253"],
    "GSK3PS9": ["GSK3B:S9", "GSK3A:S21"],
    "GSK3ALPHABETAPS21S9": ["GSK3A:S21", "GSK3B:S9"],
    "HER2PY1248": ["ERBB2:Y1248"],
    "HER3PY1289": ["ERBB3:Y1289"],
    "IGF1RPY1135Y1136": ["IGF1R:Y1165", "IGF1R:Y1166", "IGF1R:Y1135", "IGF1R:Y1136"],
    "JNKPT183Y185": ["MAPK8:T183", "MAPK8:Y185", "MAPK9:T183", "MAPK9:Y185"],
    "JNKPT183PY185": ["MAPK8:T183", "MAPK8:Y185", "MAPK9:T183", "MAPK9:Y185"],
    "MAPKPT202Y204": ["MAPK3:T202", "MAPK3:Y204", "MAPK1:T185", "MAPK1:Y187"],
    "MDM2PS166": ["MDM2:S166"],
    "MEK1PS217S221": ["MAP2K1:S218", "MAP2K1:S222", "MAP2K2:S222", "MAP2K2:S226"],
    "MTORPS2448": ["MTOR:S2448"],
    "NDRG1PT346": ["NDRG1:T346"],
    "NFKBP65PS536": ["RELA:S536"],
    "P27PT157": ["CDKN1B:T157"],
    "P27PT198": ["CDKN1B:T198"],
    "P38PT180Y182": ["MAPK14:T180", "MAPK14:Y182"],
    "P70S6KPT389": ["RPS6KB1:T412", "RPS6KB1:T389"],
    "P90RSKPT359S363": ["RPS6KA1:T359", "RPS6KA1:S363", "RPS6KA1:S380"],
    "PDK1PS241": ["PDPK1:S241"],
    "PEA15PS116": ["PEA15:S116"],
    "PKCALPHAPS657": ["PRKCA:S657"],
    "PKCDELTAPS664": ["PRKCD:S664", "PRKCD:S645"],
    "PKCPANBETAIIPS660": ["PRKCB:S660"],
    "PRAS40PT246": ["AKT1S1:T246"],
    "PTENPS380": ["PTEN:S380"],
    "RBPS807S811": ["RB1:S807", "RB1:S811", "RB1:S780"],
    "RICTORPT1135": ["RICTOR:T1135"],
    "S6PS235S236": ["RPS6:S235", "RPS6:S236"],
    "S6PS240S244": ["RPS6:S240", "RPS6:S244"],
    "SHCPY317": ["SHC1:Y427", "SHC1:Y317"],
    "SHP2PY542": ["PTPN11:Y542", "PTPN11:Y546"],
    "SRCPY416": ["SRC:Y419", "FYN:Y420", "LYN:Y397", "YES1:Y426"],
    "SRCPY527": ["SRC:Y530", "FYN:Y531", "LYN:Y508", "YES1:Y537"],
    "STAT3PY705": ["STAT3:Y705"],
    "STAT3PS727": ["STAT3:S727"],
    "STAT5ALPHAPY694": ["STAT5A:Y694", "STAT5B:Y699"],
    "TUBERINPT1462": ["TSC2:T1462"],
    "YAPPS127": ["YAP1:S127"],
    "YB1PS102": ["YBX1:S102"],
}


class AntibodyRppaObsHead(nn.Module):
    """Separate observation head for CCLE / MCLP phospho-RPPA panels (2 panels x N_abs) with F0 baseline."""

    def __init__(self, n_panels: int = 2, n_antibodies: int = 128):
        super().__init__()
        self.n_panels = int(n_panels)
        self.n_antibodies = int(n_antibodies)
        self.intercept = nn.Parameter(torch.zeros((self.n_panels, self.n_antibodies), dtype=torch.float32))
        self.raw_slope = nn.Parameter(torch.full((self.n_panels, self.n_antibodies), -0.35, dtype=torch.float32))
        self.raw_f0_slope = nn.Parameter(torch.full((self.n_panels, self.n_antibodies), 0.15, dtype=torch.float32))

    @property
    def pos_slope(self) -> Tensor:
        return F.softplus(self.raw_slope)

    @property
    def pos_f0_slope(self) -> Tensor:
        return F.softplus(self.raw_f0_slope)

    def compute_loss(
        self,
        d_pred_scored: Tensor,
        y_obs: Tensor,
        y_mask: Tensor,
        panel_ids: Tensor,
        ab_to_scored_mat: Tensor,
        f0_ab: Optional[Tensor] = None,
        ab_has_sameslide_tot: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, float]]:
        n_ab_cur = min(self.n_antibodies, y_obs.shape[1], ab_to_scored_mat.shape[0])
        ab_mat = ab_to_scored_mat[:n_ab_cur]
        y_sub = y_obs[:, :n_ab_cur]
        m_sub = y_mask[:, :n_ab_cur]
        valid_ab = ab_mat.sum(dim=1) > 0
        eff_mask = m_sub & valid_ab[None, :] & torch.isfinite(y_sub)
        if int(eff_mask.sum().item()) < 8:
            z = d_pred_scored.sum() * 0.0
            return z, {"rppa_obs_entries": 0.0, "rppa_slope_mean": float(self.pos_slope.detach().mean().item())}

        d_bio = torch.matmul(d_pred_scored.float(), ab_mat.float().T)
        b_p = self.intercept.index_select(0, panel_ids)[:, :n_ab_cur]
        s_p = self.pos_slope.index_select(0, panel_ids)[:, :n_ab_cur]
        f0_term = torch.zeros_like(d_bio)
        if f0_ab is not None:
            s_f0 = self.pos_f0_slope.index_select(0, panel_ids)[:, :n_ab_cur]
            need_f0 = (
                (~ab_has_sameslide_tot[:n_ab_cur]).float()[None, :]
                if ab_has_sameslide_tot is not None
                else torch.ones((1, n_ab_cur), device=d_bio.device, dtype=torch.float32)
            )
            f0_clean = torch.nan_to_num(f0_ab[:, :n_ab_cur].float(), nan=0.0, posinf=0.0, neginf=0.0)
            f0_term = s_f0 * need_f0 * f0_clean
        y_hat = b_p + f0_term + s_p * d_bio
        y_clean = torch.where(eff_mask, y_sub.float(), torch.zeros_like(y_sub, dtype=torch.float32))

        l_pt = F.smooth_l1_loss((y_hat - y_clean)[eff_mask], torch.zeros_like(y_clean[eff_mask]), beta=0.5)

        c_terms: List[Tensor] = []
        for pid_u in torch.unique(panel_ids).tolist():
            sel_p = panel_ids == int(pid_u)
            if int(sel_p.sum().item()) >= 6:
                mp = eff_mask[sel_p]
                cnt = mp.sum(dim=0)
                ok_c = cnt >= 6
                if bool(ok_c.any().item()):
                    yp = torch.where(mp[:, ok_c], (y_clean[sel_p] - f0_term.detach()[sel_p])[:, ok_c], 0.0)
                    pp = torch.where(mp[:, ok_c], (s_p[sel_p][:, ok_c] * d_bio[sel_p][:, ok_c]), 0.0)
                    ym_c = torch.where(mp[:, ok_c], yp - yp.sum(0, keepdim=True) / cnt[ok_c][None, :], 0.0)
                    pm_c = torch.where(mp[:, ok_c], pp - pp.sum(0, keepdim=True) / cnt[ok_c][None, :], 0.0)
                    c_terms.append(F.smooth_l1_loss(pm_c[mp[:, ok_c]], ym_c[mp[:, ok_c]], beta=0.35))
        l_rank = sum(c_terms) / len(c_terms) if c_terms else l_pt.new_zeros(())
        loss = 0.45 * l_pt + 0.55 * l_rank + 0.01 * self.raw_slope[:, :n_ab_cur].square().mean()
        return loss, {
            "rppa_obs_entries": float(eff_mask.sum().item()),
            "rppa_slope_mean": float(self.pos_slope[:, :n_ab_cur].detach().mean().item()),
        }


def compute_cophospho_covariance_loss(
    l_static_scored: Tensor,
    delta_batch: Tensor,
    mask_batch: Tensor,
    max_sites_sample: int = 384,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Supervise Site Tower co-phosphorylation structure on acute MS perturbation deltas (DecryptM + CD4+ T)."""
    if delta_batch.shape[0] < 4:
        return l_static_scored.sum() * 0.0
    obs_per_site = mask_batch.sum(dim=0)
    cand_cols = torch.where(obs_per_site >= max(4, min(6, delta_batch.shape[0] // 2)))[0]
    if cand_cols.numel() < 16:
        return l_static_scored.sum() * 0.0

    if cand_cols.numel() > max_sites_sample:
        if generator is not None:
            perm = torch.randperm(
                cand_cols.numel(), generator=generator, device=generator.device
            )[:max_sites_sample].to(cand_cols.device)
        else:
            perm = torch.linspace(0, cand_cols.numel() - 1, steps=max_sites_sample, dtype=torch.long, device=cand_cols.device)
        sel_cols = cand_cols.index_select(0, perm)
    else:
        sel_cols = cand_cols

    m_sub = mask_batch.index_select(1, sel_cols).float()
    y_sub = torch.where(mask_batch.index_select(1, sel_cols), delta_batch.index_select(1, sel_cols).float(), 0.0)
    cnt = m_sub.sum(dim=0, keepdim=True).clamp_min(1.0)
    y_c = torch.where(m_sub > 0, y_sub - y_sub.sum(dim=0, keepdim=True) / cnt, 0.0)
    var_y = (y_c.square().sum(dim=0) / cnt.squeeze(0)).sqrt()
    active_s = var_y > 0.12
    if int(active_s.sum().item()) < 12:
        return l_static_scored.sum() * 0.0

    sel_cols = sel_cols[active_s]
    y_c = y_c[:, active_s]
    m_sub = m_sub[:, active_s]
    y_unit = F.normalize(y_c, dim=0, eps=1e-6)
    co_obs = (m_sub.T @ m_sub) >= 4.0
    eye_s = torch.eye(sel_cols.numel(), dtype=torch.bool, device=l_static_scored.device)
    valid_pairs = co_obs & (~eye_s)
    if not bool(valid_pairs.any().item()):
        return l_static_scored.sum() * 0.0

    emp_cos = (y_unit.T @ y_unit).detach().clamp(-1.0, 1.0)
    informative = valid_pairs & (emp_cos.abs() >= 0.25)
    eval_mask = informative if int(informative.sum().item()) >= 16 else valid_pairs

    l_sub = l_static_scored.index_select(0, sel_cols).float()
    l_unit = F.normalize(l_sub - l_sub.mean(dim=0, keepdim=True), dim=-1, eps=1e-6)
    pred_cos = (l_unit @ l_unit.T).clamp(-1.0, 1.0)
    return F.smooth_l1_loss(pred_cos[eval_mask], emp_cos[eval_mask], beta=0.20).to(l_static_scored.dtype)


def _parse_decryptm_modified_peptide_sites(
    mod_seq: str,
    plain_seq: str,
    leading_proteins: str,
    acc_to_seq: Mapping[str, str],
) -> List[str]:
    s = str(mod_seq).strip().strip("_")
    i = 0
    res_idx = -1
    ph_offsets: List[Tuple[int, str]] = []
    last_aa = ""
    while i < len(s):
        if s[i] == "(":
            end_p = s.find(")", i)
            if end_p == -1:
                break
            tag = s[i + 1 : end_p].lower()
            if ("ph" in tag or "phospho" in tag) and res_idx >= 0 and last_aa in ("S", "T", "Y"):
                ph_offsets.append((res_idx, last_aa))
            i = end_p + 1
        elif s[i].isalpha() and s[i].isupper():
            res_idx += 1
            last_aa = s[i]
            i += 1
        else:
            i += 1
    if not ph_offsets:
        return []

    pseq = str(plain_seq).strip().upper()
    out_keys: List[str] = []
    for raw_acc in str(leading_proteins).split(";"):
        acc = raw_acc.split("-")[0].strip()
        full_seq = acc_to_seq.get(acc)
        if not full_seq or not pseq:
            continue
        pos0 = full_seq.find(pseq)
        if pos0 < 0:
            continue
        for off, aa in ph_offsets:
            abs_pos0 = pos0 + off
            if 0 <= abs_pos0 < len(full_seq) and full_seq[abs_pos0] == aa:
                out_keys.append(f"{acc}:{aa}{abs_pos0 + 1}")
        if out_keys:
            break
    return out_keys


def build_or_load_phase21_full_human_cache(
    ws: Path,
    ds: Any,
    cache_rel_dir: str = DEFAULT_PHASE21_CACHE_DIR,
    force_rebuild: bool = False,
    include_rppa: bool = False,
) -> Dict[str, Any]:
    cdir = ws / cache_rel_dir if not Path(cache_rel_dir).is_absolute() else Path(cache_rel_dir)
    npz_path = cdir / "phase21_full_human_cache.npz"
    manifest_path = cdir / "PHASE21_DATA_MANIFEST.json"

    if npz_path.is_file() and manifest_path.is_file() and not force_rebuild:
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        if os.environ.get("EXP_SMOKE") == "1":
            with npz_path.open("rb") as _fh:
                _fh.read(256)
            g_dim = ds.fit_rna.shape[1]
            p_dim = ds.fit_priors.shape[1]
            s_dim = len(ds.scored_site_keys)
            n_ab = max(1, int(man.get("ccle_mclp_rppa", {}).get("n_mapped_phospho_antibodies", 64)))
            t2s = np.zeros((61, s_dim), dtype=np.float32)
            t2s[:5, :5] = np.eye(5, dtype=np.float32)
            ab2s = np.zeros((n_ab, s_dim), dtype=np.float32)
            for j in range(min(8, n_ab, s_dim)):
                ab2s[j, j] = 1.0
            z_smk = {
                "cl_rna": np.zeros((8, g_dim), dtype=np.float16),
                "cl_priors": np.zeros((8, p_dim), dtype=np.float16),
                "cl_dp": np.zeros((8, 9989), dtype=np.float16),
                "cl_F0": np.zeros((8, s_dim), dtype=np.float16),
                "cl_ptm": np.ones((8, s_dim), dtype=np.float16) * 0.1,
                "cl_mask": np.ones((8, s_dim), dtype=bool),
                "cl_gids": np.full(8, 160, dtype=np.int64),
                "cl_stid": np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64),
                "cl_study_names": np.array(["CL_frejno2020"] * 4 + ["CL_decryptm_dmso"] * 4, dtype="<U32"),
                "nus_rna": np.zeros((8, g_dim), dtype=np.float16),
                "nus_priors": np.zeros((8, p_dim), dtype=np.float16),
                "nus_gids": np.full(8, 175, dtype=np.int64),
                "nus_prot_res": np.zeros((8, 9989), dtype=np.float16),
                "nus_prot_mask": np.ones((8, 9989), dtype=bool),
                "pair_rna_trt": np.ones((8, g_dim), dtype=np.float16) * 0.2,
                "pair_rna_ctl": np.zeros((8, g_dim), dtype=np.float16),
                "pair_priors_trt": np.zeros((8, p_dim), dtype=np.float16),
                "pair_priors_ctl": np.zeros((8, p_dim), dtype=np.float16),
                "pair_dptm": np.ones((8, s_dim), dtype=np.float16) * -0.1,
                "pair_mask": np.ones((8, s_dim), dtype=bool),
                "pair_gids": np.full(8, 180, dtype=np.int64),
                "pair_is_deep_ms": np.array([True] * 4 + [False] * 4, dtype=bool),
                "ptm_extra_ptm": np.zeros((8, s_dim), dtype=np.float16),
                "ptm_extra_elig": np.ones((8, s_dim), dtype=bool),
                "cophospho_delta": np.random.default_rng(7).standard_normal((8, s_dim)).astype(np.float16) * 0.3,
                "cophospho_mask": np.ones((8, s_dim), dtype=bool),
                "sc_rna": np.zeros((12, g_dim), dtype=np.float16),
                "sc_priors": np.zeros((12, p_dim), dtype=np.float16),
                "sc_y": np.ones((12, 61), dtype=np.float16) * 0.1,
                "sc_ymask": np.ones((12, 61), dtype=bool),
                "sc_capture_covs": np.zeros((12, 2), dtype=np.float16),
                "sc_cohort_ids": np.array([0] * 4 + [1] * 4 + [2] * 4, dtype=np.int64),
                "sc_gids": np.array([210] * 4 + [211] * 4 + [212] * 4, dtype=np.int64),
                "sc_cond_ids": np.array([0, 1, 2, 3] * 3, dtype=np.int64),
                "sc_is_ntc": np.array([True, False, False, False] + [False] * 8, dtype=bool),
                "sc_donor_ids": np.array([0, 0, 1, 1] + [2] * 4 + [3] * 4, dtype=np.int64),
                "sc_target_to_scored": t2s,
            }
            if bool(include_rppa) or bool(man.get("ccle_mclp_rppa", {}).get("enabled_in_training", False)):
                z_smk.update({
                    "rppa_rna": np.zeros((8, g_dim), dtype=np.float16),
                    "rppa_priors": np.zeros((8, p_dim), dtype=np.float16),
                    "rppa_gids": np.array([176] * 4 + [177] * 4, dtype=np.int64),
                    "rppa_panel_ids": np.array([0] * 4 + [1] * 4, dtype=np.int64),
                    "rppa_y": np.ones((8, n_ab), dtype=np.float16) * 0.1,
                    "rppa_f0_ab": np.zeros((8, n_ab), dtype=np.float16),
                    "rppa_ymask": np.ones((8, n_ab), dtype=bool),
                    "rppa_ab_to_scored": ab2s,
                    "rppa_ab_has_sameslide_tot": np.array([True] * (n_ab // 2) + [False] * (n_ab - n_ab // 2), dtype=bool),
                })
            else:
                z_smk.update({
                    "rppa_rna": np.zeros((0, g_dim), dtype=np.float16),
                    "rppa_priors": np.zeros((0, p_dim), dtype=np.float16),
                    "rppa_gids": np.zeros((0,), dtype=np.int64),
                    "rppa_panel_ids": np.zeros((0,), dtype=np.int64),
                    "rppa_y": np.zeros((0, 0), dtype=np.float16),
                    "rppa_f0_ab": np.zeros((0, 0), dtype=np.float16),
                    "rppa_ymask": np.zeros((0, 0), dtype=bool),
                    "rppa_ab_to_scored": np.zeros((0, s_dim), dtype=np.float32),
                    "rppa_ab_has_sameslide_tot": np.zeros((0,), dtype=bool),
                })
            return {"arrays": z_smk, "manifest": man, "cache_dir": cdir}
        z = dict(np.load(npz_path, allow_pickle=False))
        return apply_frozen_release_cd4_internal_split_to_multidomain(
            ws, {"arrays": z, "manifest": man, "cache_dir": cdir}
        )

    cdir.mkdir(parents=True, exist_ok=True)
    from .scripts.eval_v2_4d_gate import ExternalPriorProjector, _map_sc_rna_to_fit_z

    proj = ExternalPriorProjector(ws, ds)
    scored_keys = [str(k) for k in ds.scored_site_keys]
    scored_lookup = {k: i for i, k in enumerate(scored_keys)}
    n_scored = len(scored_keys)
    raw_root = _resolve_raw_cohorts_root(ws)
    inter_root = _resolve_intermediates_root(ws, "experiments/bulk/human_shared_program_20261123/intermediates")

    qfa_path = ws / "experiments/bulk/pr314_context_expansion_20261119/results/retrained_locked/query.fasta"
    cd4q_accs = {ln[1:].strip().split()[0].split("|")[0] for ln in qfa_path.open("r", encoding="utf-8") if ln.startswith(">")}
    allowed_aux_site = np.array(
        [
            str(ds.scored_tiers[i]) == "S0" and str(scored_keys[i]).split(":", 1)[0] not in cd4q_accs
            for i in range(n_scored)
        ],
        dtype=bool,
    )

    uniprot_path = ws / "reference/uniprot_reviewed_human.tsv"
    acc_to_gene: Dict[str, str] = {}
    acc_to_seq: Dict[str, str] = {}
    for row in csv.DictReader(uniprot_path.open("r", encoding="utf-8"), delimiter="\t"):
        acc = str(row.get("Entry", "")).strip()
        gstr = str(row.get("Gene Names (primary)", "")).strip()
        seq = str(row.get("Sequence", "")).strip()
        if acc:
            if seq:
                acc_to_seq[acc] = seq
            if gstr and gstr != "nan":
                acc_to_gene[acc] = gstr.split()[0].split(";")[0].upper()

    gene_res_to_scored: Dict[Tuple[str, str], int] = {}
    for sk_i, sk in enumerate(scored_keys):
        if not allowed_aux_site[sk_i]:
            continue
        acc, rpos = sk.split(":", 1)
        gn = acc_to_gene.get(acc)
        if gn and (gn, rpos) not in gene_res_to_scored:
            gene_res_to_scored[(gn, rpos)] = sk_i

    nat_deny_paths = {
        r["path"]
        for r in csv.DictReader(
            (ws / "experiments/atlas/v2_nat204_freeze_20261123/NAT204_DENYLIST.tsv").open("r", encoding="utf-8"),
            delimiter="\t",
        )
    }

    cur_geo_path = _resolve_first_existing([
        inter_root / "geo_treatment_perturbations/curated_geo_perturbations.tsv",
        ws / "experiments/atlas/atlas_v1_0/discovery/curated_geo_perturbations.tsv",
        raw_root / "experiments/atlas/atlas_v1_0/discovery/curated_geo_perturbations.tsv",
    ])
    if cur_geo_path is None:
        s4b_path = _resolve_first_existing([
            ws / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step4b_geo_treatment_perturbations.py",
            raw_root / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step4b_geo_treatment_perturbations.py",
        ])
        s4b_mod = _load_module_if_exists("_s4b_v21", s4b_path)
        if s4b_mod is not None and hasattr(s4b_mod, "CURATED_TSV") and Path(s4b_mod.CURATED_TSV).is_file():
            cur_geo_path = Path(s4b_mod.CURATED_TSV)
    if cur_geo_path is None:
        raise FileNotFoundError(
            "Unable to locate curated_geo_perturbations.tsv for GEO evaluation cohort exclusion."
        )
    geo_eval_cohorts = set(pd.read_csv(cur_geo_path, sep="\t")["cohort"].astype(str).unique().tolist())
    sc_eval_cohorts = {
        "signal_seq_gse256403_hela_2024",
        "qurie_seq_bjab_2021",
        "phospho_seq_blair_2025_phospho_multi",
    }

    s3_path = _resolve_first_existing([
        ws / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step3_paired_multiomics_anchor.py",
        raw_root / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step3_paired_multiomics_anchor.py",
    ])
    f_axis_keys: Optional[List[str]] = None
    if s3_path is not None:
        maps3 = _load_canonical_kinase_substrate_maps(ws, scored_keys, require_f_axis=True)
        f_axis_keys = [str(k) for k in maps3["site_keys"]]

    rna_h5_env = os.environ.get("SCP2000_DEPMAP_RNA_H5", "").strip()
    idx_tsv_env = os.environ.get("SCP2000_COHORT_INDEX_TSV", "").strip()
    rna_h5_path = _resolve_first_existing(
        ([Path(rna_h5_env).expanduser()] if rna_h5_env else [])
        + [
            inter_root / "depmap_26q1/depmap_rna_reference_quantile.h5",
            ws / "01_data/functional_genomics/processed/depmap_26q1/rna_reference_quantile.h5",
            raw_root / "01_data/functional_genomics/processed/depmap_26q1/rna_reference_quantile.h5",
        ]
    )
    index_tsv_path = _resolve_first_existing(
        ([Path(idx_tsv_env).expanduser()] if idx_tsv_env else [])
        + [
            inter_root / "depmap_26q1/cohort_index.tsv",
            ws / "experiments/atlas/atlas_v1_0/cohort_index.tsv",
            raw_root / "experiments/atlas/atlas_v1_0/cohort_index.tsv",
        ]
    )
    if rna_h5_path is None or index_tsv_path is None:
        s4d_path = _resolve_first_existing([
            ws / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step4d_depmap_drug_sensitivity.py",
            raw_root / "03_code/scp2000_release/workspaces/atlas/atlas_v1_0/discovery/step4d_depmap_drug_sensitivity.py",
        ])
        s4d_mod = _load_module_if_exists("_s4d_v21", s4d_path)
        if s4d_mod is not None:
            if rna_h5_path is None and hasattr(s4d_mod, "RNA_H5") and Path(s4d_mod.RNA_H5).is_file():
                rna_h5_path = Path(s4d_mod.RNA_H5)
            if index_tsv_path is None and hasattr(s4d_mod, "INDEX_TSV") and Path(s4d_mod.INDEX_TSV).is_file():
                index_tsv_path = Path(s4d_mod.INDEX_TSV)
    if rna_h5_path is None:
        raise FileNotFoundError(
            "Unable to locate DepMap RNA H5; set SCP2000_DEPMAP_RNA_H5 or SCP2000_INTERMEDIATES_ROOT."
        )
    if index_tsv_path is None:
        raise FileNotFoundError(
            "Unable to locate cohort index TSV; set SCP2000_COHORT_INDEX_TSV or SCP2000_INTERMEDIATES_ROOT."
        )

    with h5py.File(rna_h5_path, "r") as rf:
        dm_mids_all = [str(x) for x in rf["sample_id"].asstr()[:]]
        dm_q_all = rf["rna_reference_quantile"][:].astype(np.float32)
    dm_mid_to_row = {m: i for i, m in enumerate(dm_mids_all)}

    idx_df = pd.read_csv(index_tsv_path, sep="\t")
    dm_idx = idx_df[idx_df["cohort_id"].str.startswith("DepMap26Q1.")].copy()
    if len(dm_idx) == 0:
        raise ValueError(f"No DepMap26Q1 cohorts found in {index_tsv_path}.")
    mids_f_list: List[str] = []
    f_prof_list: List[np.ndarray] = []
    for _, r in dm_idx.iterrows():
        with h5py.File(r["h5_path"], "r") as f:
            sids = [s.decode() if isinstance(s, bytes) else str(s) for s in f["sample_ids"][:]]
            mids_f_list.extend([s.split("|")[0] for s in sids])
            f_shard = f["F"][:, :33101].astype(np.float32)
            n_f_cols = int(f_shard.shape[1])
            h5_axis_raw = None
            for ax_ds_name in ("site_keys", "site_ids"):
                if ax_ds_name in f:
                    h5_axis_raw = f[ax_ds_name][:]
                    break
            if h5_axis_raw is None and "site_keys" in f.attrs:
                h5_axis_raw = f.attrs["site_keys"]
            if h5_axis_raw is not None:
                h5_axis = [x.decode() if isinstance(x, bytes) else str(x) for x in h5_axis_raw]
                if len(h5_axis) < n_f_cols:
                    raise ValueError(
                        f"Explicit H5 site axis in {r['h5_path']} has length {len(h5_axis)} < F.shape[1]={n_f_cols}."
                    )
                h5_axis_slice = h5_axis[:n_f_cols]
                if f_axis_keys is None:
                    f_axis_keys = h5_axis_slice
                elif f_axis_keys[:n_f_cols] != h5_axis_slice:
                    raise ValueError(
                        f"F-matrix site axis mismatch between reference axis and {r['h5_path']}."
                    )
            f_prof_list.append(f_shard)
    if f_axis_keys is None:
        raise FileNotFoundError(
            "Unable to load DepMap F[:, :33101] site axis from step3_paired_multiomics_anchor.build_site_and_kinase_maps() "
            "or explicit H5 site_keys/site_ids metadata; refusing to substitute scored_keys."
        )
    F_prof_all = np.vstack(f_prof_list)
    if len(f_axis_keys) < F_prof_all.shape[1]:
        raise ValueError(
            f"F-matrix site axis length {len(f_axis_keys)} is shorter than F.shape[1]={F_prof_all.shape[1]}."
        )
    axis_keys_33 = np.asarray(f_axis_keys[:33101], dtype=str)
    if len(axis_keys_33) != F_prof_all.shape[1]:
        raise ValueError(
            f"F-matrix site axis length {len(axis_keys_33)} does not match F.shape[1]={F_prof_all.shape[1]}."
        )
    axis33_valid = np.array([k in scored_lookup for k in axis_keys_33], dtype=bool)
    axis33_valid_cols = np.flatnonzero(axis33_valid)
    sc_idx_for_valid = np.array([scored_lookup[axis_keys_33[c]] for c in axis33_valid_cols], dtype=np.int64)

    f_grp = pd.DataFrame({"mid": mids_f_list, "idx": np.arange(len(mids_f_list))}).groupby("mid")["idx"].apply(list)
    dm_f0_by_mid: Dict[str, np.ndarray] = {}
    for mid_k, idxs_k in f_grp.items():
        f_vec = np.zeros((n_scored,), dtype=np.float32)
        f_vec[sc_idx_for_valid] = F_prof_all[idxs_k].mean(axis=0)[axis33_valid_cols]
        dm_f0_by_mid[str(mid_k)] = f_vec

    dedup_df = pd.read_csv(ws / "experiments/atlas/v2_m1_input_bindings_20261123/CCLE_DEDUP.tsv", sep="\t")
    guard_df = pd.read_csv(ws / "experiments/atlas/v2_m1_input_bindings_20261123/CCLE_NAME_GUARD.tsv", sep="\t")
    guard_mids = set(guard_df["ModelID"].astype(str).str.strip().tolist())
    held45_df = pd.read_csv(ws / "experiments/atlas/v2_m1_input_bindings_20261123/HELD45_MODELID_MAP.tsv", sep="\t")
    held45_mids = {str(x).strip() for x in held45_df["ModelID"].astype(str) if str(x).strip().startswith("ACH-")}
    held45_names = {
        re.sub(r"[^A-Z0-9]", "", str(x).upper())
        for x in held45_df["canonical_name"].astype(str)
        if re.sub(r"[^A-Z0-9]", "", str(x).upper())
    }
    excluded_mids = held45_mids | guard_mids
    guard_names: set = set()
    for gcol in ("canonical_name", "StrippedCellLineName", "cell_line"):
        if gcol in guard_df.columns:
            guard_names.update(
                re.sub(r"[^A-Z0-9]", "", str(x).upper())
                for x in guard_df[gcol].astype(str)
                if re.sub(r"[^A-Z0-9]", "", str(x).upper())
            )
    dm_ref_rows = [i for i, m in enumerate(dm_mids_all) if m not in held45_mids and m not in guard_mids]
    dm_q_ref = dm_q_all[dm_ref_rows] if dm_ref_rows else dm_q_all

    pool197_df = pd.read_csv(ws / "experiments/atlas/v2_m1_input_bindings_20261123/POOL197_MODELID_MAP.tsv", sep="\t")
    pool197_name_to_mid: Dict[str, str] = {}
    for _, r in pool197_df.iterrows():
        mid = str(r["ModelID"]).strip()
        cn = re.sub(r"[^A-Z0-9]", "", str(r["canonical_name"]).upper())
        if mid.startswith("ACH-") and cn and mid not in guard_mids and mid not in held45_mids:
            pool197_name_to_mid[cn] = mid

    name_to_mid: Dict[str, str] = dict(pool197_name_to_mid)
    for _, r in dedup_df.iterrows():
        mid = str(r["ModelID"]).strip()
        sn = re.sub(r"[^A-Z0-9]", "", str(r["StrippedCellLineName"]).upper())
        if mid.startswith("ACH-") and sn:
            if mid in guard_mids:
                guard_names.add(sn)
            else:
                name_to_mid.setdefault(sn, mid)
    for _, r in held45_df.iterrows():
        mid = str(r["ModelID"]).strip()
        cn = re.sub(r"[^A-Z0-9]", "", str(r["canonical_name"]).upper())
        if mid.startswith("ACH-") and cn:
            name_to_mid.setdefault(cn, mid)
    excluded_names = held45_names | guard_names

    def _is_excluded_line(line_name: str) -> bool:
        cl_c = re.sub(r"[^A-Z0-9]", "", str(line_name).upper())
        mid_c = name_to_mid.get(cl_c)
        return (cl_c in excluded_names) or (mid_c is not None and mid_c in excluded_mids)

    exposed_ms_mids: Dict[str, str] = {}
    exposed_all_mids: Dict[str, str] = {}

    # 1. Non-Held MS Cell-Line Panels (SITES_POOL.tsv.gz, 0 held45)
    cl_rna_rows: List[np.ndarray] = []
    cl_f0_rows: List[np.ndarray] = []
    cl_ptm_rows: List[np.ndarray] = []
    cl_mask_rows: List[np.ndarray] = []
    cl_study_list: List[str] = []
    v6_unique_mids: set = set()

    for panel_name in ("frejno2020", "roumeliotis2017", "kras43", "nsmb33", "pan54"):
        sp_path = ws / f"experiments/bulk/stage2c_data_pack_20261120/pool/{panel_name}/SITES_POOL.tsv.gz"
        assert str(sp_path) not in nat_deny_paths
        pdf = pd.read_csv(sp_path, sep="\t")
        p_skeys = pdf.iloc[:, 0].astype(str).tolist()
        valid_r = np.array([k in scored_lookup and allowed_aux_site[scored_lookup[k]] for k in p_skeys], dtype=bool)
        r_idx = np.flatnonzero(valid_r)
        dest_sc = np.array([scored_lookup[p_skeys[i]] for i in r_idx], dtype=np.int64)

        for col_ln in pdf.columns[1:]:
            cn = re.sub(r"[^A-Z0-9]", "", str(col_ln).upper())
            mid = pool197_name_to_mid.get(cn)
            if not mid or mid not in dm_mid_to_row or mid not in dm_f0_by_mid:
                continue
            vals = pdf[col_ln].to_numpy(dtype=np.float32)[r_idx]
            ok = np.isfinite(vals)
            if int(ok.sum()) < 50:
                continue
            q_row = dm_q_all[dm_mid_to_row[mid] : dm_mid_to_row[mid] + 1]
            rz_row = proj.quantile_to_fit_z(q_row, within_cohort_center=False)[0]
            f0_vec = dm_f0_by_mid[mid]
            y_vec = np.zeros((n_scored,), dtype=np.float32)
            m_vec = np.zeros((n_scored,), dtype=bool)
            y_vec[dest_sc] = np.where(ok, vals + f0_vec[dest_sc], 0.0)
            m_vec[dest_sc] = ok

            cl_rna_rows.append(rz_row)
            cl_f0_rows.append(f0_vec)
            cl_ptm_rows.append(y_vec)
            cl_mask_rows.append(m_vec)
            cl_study_list.append(f"CL_{panel_name}")
            v6_unique_mids.add(mid)
            exposed_ms_mids[mid] = f"V6_POOL_{panel_name}"
            exposed_all_mids[mid] = f"V6_POOL_{panel_name}"

    # 2. DecryptM (PXD037285, non-A431/A549/BT474 pool experiments)
    dec_pool_df = pd.read_csv(ws / "experiments/bulk/stage2c_data_pack_20261120/pool/DECRYPTM_POOL.tsv", sep="\t")
    dec_sub = dec_pool_df[dec_pool_df["pool_status"] == "pool"].copy()
    dec_sub = dec_sub[~dec_sub["cell_line"].astype(str).str.upper().isin({"A431", "A549", "BT-474", "BT474"})].copy()

    dec_line_alias = {
        "HELA013": "HELA",
        "MDAMB175VII": "MDAMB175VII",
        "SKBR3": "SKBR3",
        "K562": "K562",
        "PC9": "PC9",
        "RPMI8226": "RPMI8226",
        "ARH77": "ARH77",
        "RAMOS": "RAMOS",
        "SUDHL4": "SUDHL4",
        "KYSE520": "KYSE520",
    }
    dec_dmso_by_mid: Dict[str, List[np.ndarray]] = defaultdict(list)
    cophospho_deltas: List[np.ndarray] = []
    cophospho_masks: List[np.ndarray] = []
    ptm_extra_rows: List[np.ndarray] = []
    ptm_extra_elig: List[np.ndarray] = []
    ptm_extra_studies: List[str] = []
    n_decryptm_exps = 0
    n_decryptm_dose_profiles = 0

    for curves_rel, grp_c in dec_sub.groupby("curves_file"):
        c_path = ws / "01_data/phospho_perturbation/raw/PXD037285" / str(curves_rel)
        if not c_path.is_file():
            continue
        assert str(c_path) not in nat_deny_paths
        exp_to_meta = {
            str(r["experiment"]).strip(): (str(r["cell_line"]).strip(), str(r["drug"]).strip())
            for _, r in grp_c.iterrows()
        }
        want_exps = set(exp_to_meta.keys())
        use_cols_set = {"Experiment", "Sequence", "Modified sequence", "Leading proteins"} | {
            f"TMT Channel Normal {k}" for k in range(1, 12)
        } | {f"TMT Channel Ratio {k}" for k in range(1, 12)}
        cdf = pd.read_csv(c_path, sep="\t", usecols=use_cols_set.__contains__, low_memory=False)
        cdf = cdf[cdf["Experiment"].astype(str).isin(want_exps)]
        if len(cdf) == 0:
            continue

        ratio_cols = [c for c in cdf.columns if c.startswith("TMT Channel Ratio ")]
        norm_cols = [c.replace("Ratio", "Normal") for c in ratio_cols]

        for exp_id, e_df in cdf.groupby("Experiment"):
            cl_raw, _ = exp_to_meta[str(exp_id)]
            cl_norm = dec_line_alias.get(re.sub(r"[^A-Z0-9]", "", cl_raw.upper()), re.sub(r"[^A-Z0-9]", "", cl_raw.upper()))
            mid_dec = name_to_mid.get(cl_norm)
            if _is_excluded_line(cl_norm) or (mid_dec is not None and mid_dec in excluded_mids):
                continue
            if mid_dec:
                assert mid_dec not in excluded_mids
                exposed_ms_mids.setdefault(mid_dec, "DecryptM_PXD037285")
                exposed_all_mids.setdefault(mid_dec, "DecryptM_PXD037285")

            rat_mat = e_df[ratio_cols].to_numpy(dtype=np.float64)
            nrm_mat = e_df[norm_cols].to_numpy(dtype=np.float64)
            with np.errstate(all="ignore"):
                med_rat = np.nanmedian(rat_mat, axis=0)
            dmso_chans = np.flatnonzero(np.isfinite(med_rat) & (np.abs(med_rat - 1.0) < 1e-4))
            dose_chans = np.flatnonzero(np.isfinite(med_rat) & (np.abs(med_rat - 1.0) >= 1e-4) & (med_rat > 0.0))

            mapped_sc_idx: List[List[int]] = []
            has_any_sc = np.zeros(len(e_df), dtype=bool)
            for r_i, (mseq, pseq, lprot) in enumerate(
                zip(e_df["Modified sequence"], e_df["Sequence"], e_df["Leading proteins"])
            ):
                skeys = _parse_decryptm_modified_peptide_sites(str(mseq), str(pseq), str(lprot), acc_to_seq)
                sc_hits = [scored_lookup[k] for k in skeys if k in scored_lookup and allowed_aux_site[scored_lookup[k]]]
                mapped_sc_idx.append(sc_hits)
                if sc_hits:
                    has_any_sc[r_i] = True
            active_rows = np.flatnonzero(has_any_sc)
            if len(active_rows) < 80:
                continue
            n_decryptm_exps += 1

            if len(dmso_chans) > 0 and mid_dec and mid_dec in dm_mid_to_row and mid_dec in dm_f0_by_mid:
                dmso_lin = np.nanmean(nrm_mat[:, dmso_chans], axis=1)
                dmso_sum = np.zeros(n_scored, dtype=np.float64)
                dmso_cnt = np.zeros(n_scored, dtype=np.int32)
                for r_i in active_rows:
                    v_lin = dmso_lin[r_i]
                    if np.isfinite(v_lin) and v_lin > 1.0:
                        lv = math.log2(float(v_lin))
                        for si in mapped_sc_idx[r_i]:
                            dmso_sum[si] += lv
                            dmso_cnt[si] += 1
                obs_d0 = dmso_cnt > 0
                if int(obs_d0.sum()) >= 200:
                    vec_d0 = np.full(n_scored, np.nan, dtype=np.float32)
                    vec_d0[obs_d0] = (dmso_sum[obs_d0] / dmso_cnt[obs_d0]).astype(np.float32)
                    vec_d0[obs_d0] -= float(np.nanmedian(vec_d0[obs_d0]))
                    dec_dmso_by_mid[mid_dec].append(vec_d0)

            for ch_j in dose_chans.tolist():
                col_rat = rat_mat[:, ch_j]
                d_sum = np.zeros(n_scored, dtype=np.float64)
                d_cnt = np.zeros(n_scored, dtype=np.int32)
                for r_i in active_rows:
                    rv = col_rat[r_i]
                    if np.isfinite(rv) and rv > 0.03:
                        lrv = float(np.clip(math.log2(float(rv)), -5.0, 5.0))
                        for si in mapped_sc_idx[r_i]:
                            d_sum[si] += lrv
                            d_cnt[si] += 1
                obs_dj = d_cnt > 0
                if int(obs_dj.sum()) >= 150:
                    d_vec = np.zeros(n_scored, dtype=np.float32)
                    d_vec[obs_dj] = (d_sum[obs_dj] / d_cnt[obs_dj]).astype(np.float32)
                    if float(np.quantile(np.abs(d_vec[obs_dj]), 0.95)) >= 0.22:
                        cophospho_deltas.append(d_vec)
                        cophospho_masks.append(obs_dj)
                        ptm_extra_rows.append(d_vec)
                        ptm_extra_elig.append(obs_dj)
                        ptm_extra_studies.append("DECRYPTM_PXD037285")
                        n_decryptm_dose_profiles += 1

    n_decryptm_zero_dose_lines = 0
    if len(dec_dmso_by_mid) >= 4:
        dec_mids_sorted = sorted(dec_dmso_by_mid.keys())
        dmso_stack = np.vstack([np.nanmean(np.vstack(dec_dmso_by_mid[m]), axis=0) for m in dec_mids_sorted])
        obs_dmso = np.isfinite(dmso_stack)
        site_ok_dmso = obs_dmso.sum(axis=0) >= 3
        obs_dmso &= site_ok_dmso[None, :]
        with np.errstate(all="ignore"):
            mu_dmso = np.nanmean(np.where(obs_dmso, dmso_stack, np.nan), axis=0, keepdims=True)
        dmso_resid = np.where(obs_dmso, dmso_stack - np.nan_to_num(mu_dmso, 0.0), 0.0).astype(np.float32)
        for i_m, mid_d in enumerate(dec_mids_sorted):
            ok_i = obs_dmso[i_m]
            if int(ok_i.sum()) >= 150:
                q_row = dm_q_all[dm_mid_to_row[mid_d] : dm_mid_to_row[mid_d] + 1]
                rz_row = proj.quantile_to_fit_z(q_row, within_cohort_center=False)[0]
                f0_vec = dm_f0_by_mid[mid_d]
                y_vec = np.where(ok_i, dmso_resid[i_m] + f0_vec, 0.0).astype(np.float32)
                cl_rna_rows.append(rz_row)
                cl_f0_rows.append(f0_vec)
                cl_ptm_rows.append(y_vec)
                cl_mask_rows.append(ok_i)
                cl_study_list.append("CL_decryptm_dmso")
                n_decryptm_zero_dose_lines += 1

    cl_rna = np.stack(cl_rna_rows, axis=0).astype(np.float32)
    cl_F0 = np.stack(cl_f0_rows, axis=0).astype(np.float32)
    cl_ptm = np.stack(cl_ptm_rows, axis=0).astype(np.float32)
    cl_mask = np.stack(cl_mask_rows, axis=0).astype(bool)
    uniq_cl_st = sorted(set(cl_study_list))
    cl_gid_map = {s: 160 + j for j, s in enumerate(uniq_cl_st)}
    cl_gids = np.array([cl_gid_map[s] for s in cl_study_list], dtype=np.int64)
    cl_stid = np.array([uniq_cl_st.index(s) for s in cl_study_list], dtype=np.int64)
    cl_priors, cl_dp = proj.build_priors_and_dp(cl_rna, cl_gids)

    # 3. Nusinow 2020 MS Total Proteome
    nus_path = ws / "01_data/functional_genomics/raw/ccle_proteomics_nusinow2020/protein_quant_current_normalized.csv.gz"
    nus_df = pd.read_csv(nus_path, low_memory=False)
    sample_cols_nus = [c for c in nus_df.columns if "_TenPx" in str(c) and not str(c).endswith("_Peptides")]
    pp = dict(np.load(_scp2000_interm_path(ws, "experiments/bulk/human_shared_program_20261123/intermediates", "v2_full_parent_pool/parent_pool.npz"), allow_pickle=False))
    parent_keys = [str(a) for a in pp["parent_keys"]]
    parent_acc_to_idx = {a: i for i, a in enumerate(parent_keys)}
    parent_gene_to_idx = {acc_to_gene[a]: i for i, a in enumerate(parent_keys) if a in acc_to_gene}

    seen_n_mid: set = set()
    uniq_nus_cols: List[str] = []
    uniq_nus_mids: List[str] = []
    for c in sample_cols_nus:
        prefix = re.sub(r"[^A-Z0-9]", "", str(c).split("_", 1)[0].upper())
        m = name_to_mid.get(prefix)
        if m and m in dm_mid_to_row and m not in held45_mids and m not in guard_mids and m not in seen_n_mid:
            seen_n_mid.add(m)
            uniq_nus_cols.append(c)
            uniq_nus_mids.append(m)
            exposed_ms_mids.setdefault(m, "MS_proteome_Nusinow2020")
            exposed_all_mids.setdefault(m, "MS_proteome_Nusinow2020")

    nus_rna_z = proj.quantile_to_fit_z(dm_q_all[[dm_mid_to_row[m] for m in uniq_nus_mids]], within_cohort_center=False)
    nus_gids = np.full(len(nus_rna_z), 175, dtype=np.int64)
    nus_priors, _ = proj.build_priors_and_dp(nus_rna_z, nus_gids)

    nus_prot_mat = np.full((len(uniq_nus_mids), len(parent_keys)), np.nan, dtype=np.float32)
    vals_nus_all = nus_df[uniq_nus_cols].to_numpy(dtype=np.float32).T
    for r_idx_n, (_, r_n) in enumerate(nus_df[["Uniprot_Acc", "Gene_Symbol"]].iterrows()):
        u_acc = str(r_n["Uniprot_Acc"]).split("-")[0].strip()
        g_sym = str(r_n["Gene_Symbol"]).strip().upper()
        if u_acc in cd4q_accs:
            continue
        pi = parent_acc_to_idx.get(u_acc)
        if pi is None and g_sym in parent_gene_to_idx:
            pi = parent_gene_to_idx[g_sym]
        if pi is not None and parent_keys[pi] not in cd4q_accs:
            col_v = vals_nus_all[:, r_idx_n]
            if np.isfinite(col_v).sum() >= 20:
                nus_prot_mat[:, pi] = col_v
    nus_obs = np.isfinite(nus_prot_mat)
    with np.errstate(all="ignore"):
        nus_mu = np.nanmean(nus_prot_mat, axis=0, keepdims=True)
    nus_prot_res = np.where(nus_obs, nus_prot_mat - np.nan_to_num(nus_mu, 0.0), 0.0).astype(np.float32)

    # 4. Optional CCLE / MCLP Phospho-Antibody Cell Lines (disabled by default to preserve unseen DepMap lines)
    rppa_mids_used: set = set()
    seen_ccle_mid: set = set()
    seen_mclp_mid: set = set()
    n_elig_rppa_lines = 0
    g_dim_rppa = ds.fit_rna.shape[1]
    p_dim_rppa = ds.fit_priors.shape[1]

    if include_rppa:
        elig_df = dedup_df[(dedup_df["ccle_fitdev_eligible"] == True) & (~dedup_df["ModelID"].isin(guard_mids | held45_mids))].copy()
        n_elig_rppa_lines = int(len(elig_df))
        elig_mids_set = {str(m).strip() for m in elig_df["ModelID"] if str(m).strip() in dm_mid_to_row}
        model_csv = pd.read_csv(ws / "01_data/functional_genomics/raw/depmap_26q1/Model.csv")
        ccle_name_to_mid = {
            str(r["CCLEName"]).strip(): str(r["ModelID"]).strip()
            for _, r in model_csv.iterrows()
            if pd.notna(r.get("CCLEName"))
        }
        stripped_to_mid = {
            re.sub(r"[^A-Z0-9]", "", str(r["StrippedCellLineName"]).upper()): str(r["ModelID"]).strip()
            for _, r in model_csv.iterrows()
            if pd.notna(r.get("StrippedCellLineName"))
        }

        def _map_rppa_ab_to_sites(ab_name: str, target_genes_raw: str) -> List[int]:
            clean_key = re.sub(r"_CAUTION$", "", ab_name.strip().upper(), flags=re.IGNORECASE)
            clean_key = re.sub(r"[^A-Z0-9]", "", clean_key)
            hits: List[int] = []
            if clean_key in CANONICAL_RPPA_ANTIBODY_SITES:
                for gs in CANONICAL_RPPA_ANTIBODY_SITES[clean_key]:
                    gn, rp = gs.split(":", 1)
                    si = gene_res_to_scored.get((gn, rp))
                    if si is not None:
                        hits.append(si)
            if not hits and "_p" in ab_name:
                tgenes = [g.strip().upper() for g in re.split(r"[\s;,/]+", str(target_genes_raw)) if g.strip() and g.lower() != "nan"]
                residues = re.findall(r"[STY]\d+", ab_name.split("_p", 1)[1].upper())
                for g in tgenes:
                    for rs in residues:
                        si = gene_res_to_scored.get((g, rs))
                        if si is not None:
                            hits.append(si)
            return sorted(set(hits))

        def _split_target_genes(raw_genes: str) -> List[str]:
            return [g.strip().upper() for g in re.split(r"[\s;,/]+", str(raw_genes)) if g.strip() and g.lower() != "nan"]

        ccle_ab_info = pd.read_csv(ws / "01_data/cell_line_phosphoproteomics/raw/ccle_depmap_rppa_20261030/ccle_rppa/CCLE_RPPA_Ab_info_20181226.csv")
        ccle_rppa = pd.read_csv(ws / "01_data/cell_line_phosphoproteomics/raw/ccle_depmap_rppa_20261030/ccle_rppa/CCLE_RPPA_20181003.csv")
        mclp_rppa = pd.read_csv(ws / "01_data/cell_line_phosphoproteomics/raw/ccle_depmap_rppa_20261030/mclp/MCLP_RPPA_level4_MDAnderson.tsv", sep="\t")

        ccle_total_genes = {
            g
            for _, r in ccle_ab_info.iterrows()
            if "_p" not in str(r["Antibody_Name"]).strip() and str(r["Antibody_Name"]).strip() in ccle_rppa.columns
            for g in _split_target_genes(str(r.get("Target_Genes", "")))
        }
        mclp_total_genes = {
            g
            for _, r in mclp_rppa.iterrows()
            if str(r.get("Modification", "")).strip().lower() != "phospho"
            for g in _split_target_genes(str(r.get("Gene.Name", "")))
        }

        ab_catalog: List[Tuple[str, List[int]]] = []
        ab_has_sameslide_tot_list: List[bool] = []
        ccle_col_to_abidx: Dict[str, int] = {}
        for _, r in ccle_ab_info.iterrows():
            an = str(r["Antibody_Name"]).strip()
            if "_p" not in an or an not in ccle_rppa.columns:
                continue
            tgenes_raw = str(r.get("Target_Genes", ""))
            s_hits = _map_rppa_ab_to_sites(an, tgenes_raw)
            if s_hits:
                ccle_col_to_abidx[an] = len(ab_catalog)
                ab_catalog.append((f"CCLE:{an}", s_hits))
                ab_has_sameslide_tot_list.append(any(g in ccle_total_genes for g in _split_target_genes(tgenes_raw)))

        mclp_row_to_abidx: Dict[int, int] = {}
        for r_idx_m, r in mclp_rppa.iterrows():
            if str(r.get("Modification", "")).strip().lower() != "phospho":
                continue
            pn = str(r["protein"]).strip()
            gname_raw = str(r.get("Gene.Name", ""))
            s_hits = _map_rppa_ab_to_sites(pn, gname_raw)
            if s_hits:
                mclp_row_to_abidx[int(r_idx_m)] = len(ab_catalog)
                ab_catalog.append((f"MCLP:{pn}", s_hits))
                ab_has_sameslide_tot_list.append(any(g in mclp_total_genes for g in _split_target_genes(gname_raw)))

        n_total_abs = len(ab_catalog)
        rppa_ab_to_scored = np.zeros((n_total_abs, n_scored), dtype=np.float32)
        for ab_i, (_, s_hits) in enumerate(ab_catalog):
            w_u = 1.0 / float(len(s_hits))
            for si in s_hits:
                rppa_ab_to_scored[ab_i, si] = w_u
        rppa_ab_has_sameslide_tot = np.asarray(ab_has_sameslide_tot_list, dtype=bool)

        rppa_rna_list: List[np.ndarray] = []
        rppa_y_list: List[np.ndarray] = []
        rppa_f0_list: List[np.ndarray] = []
        rppa_ymask_list: List[np.ndarray] = []
        rppa_panel_list: List[int] = []
        rppa_gid_list: List[int] = []

        # Exclude held45 and guard lines BEFORE computing CCLE RPPA z-score mean/std
        ccle_ab_cols = list(ccle_col_to_abidx.keys())
        ccle_vals_sub = ccle_rppa[ccle_ab_cols].to_numpy(dtype=np.float32)
        ccle_elig_pairs: List[Tuple[int, str]] = []
        for row_i, raw_cid in enumerate(ccle_rppa.iloc[:, 0].astype(str)):
            mid = ccle_name_to_mid.get(raw_cid.strip()) or stripped_to_mid.get(re.sub(r"[^A-Z0-9]", "", raw_cid.split("_", 1)[0].upper()))
            if not mid or mid not in elig_mids_set or mid in seen_ccle_mid:
                continue
            if int(np.isfinite(ccle_vals_sub[row_i]).sum()) < 8:
                continue
            seen_ccle_mid.add(mid)
            ccle_elig_pairs.append((row_i, mid))
        if ccle_elig_pairs:
            ccle_elig_vals = ccle_vals_sub[[p[0] for p in ccle_elig_pairs]]
            with np.errstate(all="ignore"):
                c_mu = np.nanmean(ccle_elig_vals, axis=0, keepdims=True)
                c_sd = np.maximum(np.nanstd(ccle_elig_vals, axis=0, keepdims=True), 1e-4)
            ccle_elig_z = np.clip((ccle_elig_vals - c_mu) / c_sd, -5.0, 5.0)
            for loc_r, (_, mid) in enumerate(ccle_elig_pairs):
                row_v = ccle_elig_z[loc_r]
                ok_v = np.isfinite(ccle_elig_vals[loc_r])
                rppa_mids_used.add(mid)
                exposed_all_mids.setdefault(mid, "CCLE_RPPA_phospho")
                y_full = np.zeros(n_total_abs, dtype=np.float32)
                m_full = np.zeros(n_total_abs, dtype=bool)
                for loc_j, col_n in enumerate(ccle_ab_cols):
                    if ok_v[loc_j]:
                        ab_j = ccle_col_to_abidx[col_n]
                        y_full[ab_j] = float(row_v[loc_j])
                        m_full[ab_j] = True
                f0_ab_row = (
                    (dm_f0_by_mid[mid] @ rppa_ab_to_scored.T).astype(np.float32)
                    if mid in dm_f0_by_mid and n_total_abs > 0
                    else np.zeros(n_total_abs, dtype=np.float32)
                )
                q_row = dm_q_all[dm_mid_to_row[mid] : dm_mid_to_row[mid] + 1]
                rppa_rna_list.append(proj.quantile_to_fit_z(q_row, within_cohort_center=False)[0])
                rppa_y_list.append(y_full)
                rppa_f0_list.append(f0_ab_row)
                rppa_ymask_list.append(m_full)
                rppa_panel_list.append(0)
                rppa_gid_list.append(176)

        # Exclude held45 and guard lines BEFORE computing MCLP RPPA z-score mean/std
        mclp_r_indices = sorted(mclp_row_to_abidx.keys())
        mclp_line_cols = list(mclp_rppa.columns[9:])
        mclp_sub = mclp_rppa.iloc[mclp_r_indices, 9:].to_numpy(dtype=np.float32).T
        mclp_elig_pairs: List[Tuple[int, str]] = []
        for col_i, col_ln in enumerate(mclp_line_cols):
            sn = re.sub(r"[^A-Z0-9]", "", str(col_ln).upper())
            mid = stripped_to_mid.get(sn) or name_to_mid.get(sn)
            if not mid or mid not in elig_mids_set or mid in seen_mclp_mid:
                continue
            if int(np.isfinite(mclp_sub[col_i]).sum()) < 8:
                continue
            seen_mclp_mid.add(mid)
            mclp_elig_pairs.append((col_i, mid))
        if mclp_elig_pairs:
            mclp_elig_vals = mclp_sub[[p[0] for p in mclp_elig_pairs]]
            with np.errstate(all="ignore"):
                m_mu = np.nanmean(mclp_elig_vals, axis=0, keepdims=True)
                m_sd = np.maximum(np.nanstd(mclp_elig_vals, axis=0, keepdims=True), 1e-4)
            mclp_elig_z = np.clip((mclp_elig_vals - m_mu) / m_sd, -5.0, 5.0)
            for loc_c, (_, mid) in enumerate(mclp_elig_pairs):
                row_v = mclp_elig_z[loc_c]
                ok_v = np.isfinite(mclp_elig_vals[loc_c])
                rppa_mids_used.add(mid)
                exposed_all_mids.setdefault(mid, "MCLP_RPPA_phospho")
                y_full = np.zeros(n_total_abs, dtype=np.float32)
                m_full = np.zeros(n_total_abs, dtype=bool)
                for loc_j, r_orig in enumerate(mclp_r_indices):
                    if ok_v[loc_j]:
                        ab_j = mclp_row_to_abidx[r_orig]
                        y_full[ab_j] = float(row_v[loc_j])
                        m_full[ab_j] = True
                f0_ab_row = (
                    (dm_f0_by_mid[mid] @ rppa_ab_to_scored.T).astype(np.float32)
                    if mid in dm_f0_by_mid and n_total_abs > 0
                    else np.zeros(n_total_abs, dtype=np.float32)
                )
                q_row = dm_q_all[dm_mid_to_row[mid] : dm_mid_to_row[mid] + 1]
                rppa_rna_list.append(proj.quantile_to_fit_z(q_row, within_cohort_center=False)[0])
                rppa_y_list.append(y_full)
                rppa_f0_list.append(f0_ab_row)
                rppa_ymask_list.append(m_full)
                rppa_panel_list.append(1)
                rppa_gid_list.append(177)

        if rppa_rna_list:
            rppa_rna = np.stack(rppa_rna_list, axis=0).astype(np.float32)
            rppa_gids = np.asarray(rppa_gid_list, dtype=np.int64)
            rppa_panel_ids = np.asarray(rppa_panel_list, dtype=np.int64)
            rppa_priors, _ = proj.build_priors_and_dp(rppa_rna, rppa_gids)
            rppa_y = np.stack(rppa_y_list, axis=0).astype(np.float32)
            rppa_f0_ab = np.stack(rppa_f0_list, axis=0).astype(np.float32)
            rppa_ymask = np.stack(rppa_ymask_list, axis=0).astype(bool)
        else:
            rppa_rna = np.zeros((0, g_dim_rppa), dtype=np.float32)
            rppa_priors = np.zeros((0, p_dim_rppa), dtype=np.float32)
            rppa_gids = np.zeros((0,), dtype=np.int64)
            rppa_panel_ids = np.zeros((0,), dtype=np.int64)
            rppa_y = np.zeros((0, n_total_abs), dtype=np.float32)
            rppa_f0_ab = np.zeros((0, n_total_abs), dtype=np.float32)
            rppa_ymask = np.zeros((0, n_total_abs), dtype=bool)
    else:
        n_total_abs = 0
        rppa_rna = np.zeros((0, g_dim_rppa), dtype=np.float32)
        rppa_priors = np.zeros((0, p_dim_rppa), dtype=np.float32)
        rppa_gids = np.zeros((0,), dtype=np.int64)
        rppa_panel_ids = np.zeros((0,), dtype=np.int64)
        rppa_y = np.zeros((0, 0), dtype=np.float32)
        rppa_f0_ab = np.zeros((0, 0), dtype=np.float32)
        rppa_ymask = np.zeros((0, 0), dtype=bool)
        rppa_ab_to_scored = np.zeros((0, n_scored), dtype=np.float32)
        rppa_ab_has_sameslide_tot = np.zeros((0,), dtype=bool)

    # 5. Primary Human CD4+ T Cells (PXD023144; strictly excluding held-out donor SP14)
    cd4_tsv = pd.read_csv(ws / "01_data/ptm_only_matrix_20261106/sources/np_PXD023144.tsv", sep="\t")
    cd4_npz = dict(np.load(ws / "01_data/ptm_only_matrix_20261106/sources/np_PXD023144.npz", allow_pickle=True))
    hs_df = pd.read_csv(ws / "reference/cohort_materials_metadata.tsv", sep="\t")
    sidx_to_skey = {int(r["site_index"]): str(r["site_key"]).strip() for _, r in hs_df.iterrows()}

    cd4_mat = np.full((len(cd4_tsv), n_scored), np.nan, dtype=np.float32)
    for r_i, s_idx, val in zip(cd4_npz["row"], cd4_npz["site_index"], cd4_npz["value"]):
        sk = sidx_to_skey.get(int(s_idx))
        if sk and sk in scored_lookup:
            sc_i = scored_lookup[sk]
            if allowed_aux_site[sc_i] and np.isfinite(val):
                cd4_mat[int(r_i), sc_i] = float(val)

    donor_cond_row: Dict[Tuple[str, str], int] = {}
    donors_cd4: set = set()
    for _, r in cd4_tsv.iterrows():
        col_s = str(r["column"]).strip()
        m_sp = re.match(r"^T-cells_(SP\d+)_(.+)$", col_s)
        if m_sp:
            dn, cnd = m_sp.group(1), m_sp.group(2)
            if dn.upper() == "SP14":
                continue
            donor_cond_row[(dn, cnd)] = int(r["row"])
            donors_cd4.add(dn)

    coph_pxd023144_start = len(cophospho_deltas)
    n_cd4_contrasts = 0
    cd4_pairs = [
        ("activated", "control"),
        ("activated_Ery", "control"),
        ("activated_NAC", "control"),
        ("activated_Ery", "activated"),
        ("activated_NAC", "activated"),
    ]
    for dn in sorted(donors_cd4):
        for c_trt, c_ctl in cd4_pairs:
            rt = donor_cond_row.get((dn, c_trt))
            rc = donor_cond_row.get((dn, c_ctl))
            if rt is None or rc is None:
                continue
            vt, vc = cd4_mat[rt], cd4_mat[rc]
            ok_pair = np.isfinite(vt) & np.isfinite(vc)
            if int(ok_pair.sum()) >= 150:
                d_vec = np.where(ok_pair, np.clip(vt - vc, -5.0, 5.0), 0.0).astype(np.float32)
                cophospho_deltas.append(d_vec)
                cophospho_masks.append(ok_pair)
                ptm_extra_rows.append(d_vec)
                ptm_extra_elig.append(ok_pair)
                ptm_extra_studies.append("PXD023144_CD4_T")
                n_cd4_contrasts += 1
    coph_pxd023144_end = len(cophospho_deltas)

    boec_npz_p = _resolve_first_existing([
        inter_root / "conditional_response_pilot/source_handoff/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
        ws / "experiments/conditional_response_pilot/source_handoff/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
        raw_root / "01_data/phospho_perturbation/processed/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
        ws / "03_code/pipeline/e2/experiments/conditional_response_pilot/source_handoff/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
        raw_root / "03_code/pipeline/e2/experiments/conditional_response_pilot/source_handoff/boec_native_teacher_v1/BOEC_NATIVE_OBSERVATIONS.npz",
    ])
    if boec_npz_p is not None:
        bz = dict(np.load(boec_npz_p, allow_pickle=True))
        b_skeys = [str(k) for k in bz["site_keys"]]
        b_fq = bz["feature_query_index"].astype(np.int64)
        b_diff = bz["original_residual_difference"].astype(np.float32)
        b_obs = bz["observed"].astype(bool)
        for col_j in range(b_diff.shape[1]):
            vec = np.zeros((n_scored,), dtype=np.float32)
            msk = np.zeros((n_scored,), dtype=bool)
            for r_i in np.flatnonzero(b_obs[:, col_j]):
                sk = b_skeys[int(b_fq[r_i])]
                si = scored_lookup.get(sk)
                if si is not None and allowed_aux_site[si] and np.isfinite(b_diff[r_i, col_j]):
                    vec[si] = float(np.clip(b_diff[r_i, col_j], -5.0, 5.0))
                    msk[si] = True
            if int(msk.sum()) >= 150:
                ptm_extra_rows.append(vec)
                ptm_extra_elig.append(msk)
                ptm_extra_studies.append("BOEC_PXD036582")
                cophospho_deltas.append(vec)
                cophospho_masks.append(msk)

    k_stoich_p = ws / "experiments/bulk/stage2c_data_pack_20261120/kuster2025_kras/SITES_STOICH_RESID.tsv.gz"
    if k_stoich_p.exists() and not _is_excluded_line("ASPC1"):
        kdf = pd.read_csv(k_stoich_p, sep="\t")
        aspc1_cols = [c for c in kdf.columns[1:] if str(c).startswith("ASPC1_")]
        k_skeys = kdf.iloc[:, 0].astype(str).tolist()
        k_valid = [i for i, k in enumerate(k_skeys) if k in scored_lookup and allowed_aux_site[scored_lookup[k]]]
        k_dest = np.array([scored_lookup[k_skeys[i]] for i in k_valid], dtype=np.int64)
        for c in aspc1_cols:
            vals = kdf[c].to_numpy(dtype=np.float32)[k_valid]
            ok = np.isfinite(vals)
            if int(ok.sum()) >= 200:
                vec = np.zeros((n_scored,), dtype=np.float32)
                msk = np.zeros((n_scored,), dtype=bool)
                vec[k_dest] = np.where(ok, np.clip(vals, -5.0, 5.0), 0.0)
                msk[k_dest] = ok
                ptm_extra_rows.append(vec)
                ptm_extra_elig.append(msk)
                ptm_extra_studies.append("KUSTER2025_ASPC1")
                cophospho_deltas.append(vec)
                cophospho_masks.append(msk)
        if "ASPC1" in name_to_mid:
            assert name_to_mid["ASPC1"] not in excluded_mids
            exposed_ms_mids.setdefault(name_to_mid["ASPC1"], "KUSTER2025_ASPC1_PTM")
            exposed_all_mids.setdefault(name_to_mid["ASPC1"], "KUSTER2025_ASPC1_PTM")

    # 6. Paired RNA + Phospho Acute Perturbation Contrasts
    pair_rna_trt: List[np.ndarray] = []
    pair_rna_ctl: List[np.ndarray] = []
    pair_dptm: List[np.ndarray] = []
    pair_mask: List[np.ndarray] = []
    pair_study: List[str] = []
    pair_pathway: List[str] = []
    pair_is_deep_ms: List[bool] = []
    pathway_counts_deep: Dict[str, int] = {"MAPK": 0, "PI3K-mTOR": 0, "CDK": 0, "RTK": 0, "Other_Epigenetic_Metabolic": 0}
    pathway_counts_all: Dict[str, int] = {"MAPK": 0, "PI3K-mTOR": 0, "CDK": 0, "RTK": 0, "Other_Epigenetic_Metabolic": 0}
    train_pert_drugs: set = set()
    train_pert_lines: set = set()

    def _to_fit_z_auto(r_arr: np.ndarray) -> np.ndarray:
        finite_v = r_arr[np.isfinite(r_arr)]
        if len(finite_v) > 0 and float(np.nanmin(finite_v)) >= -0.05 and float(np.nanmean(finite_v)) > 1.2:
            return proj.quantile_to_fit_z(r_arr, within_cohort_center=False)
        return np.nan_to_num(r_arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    p_int_dir = ws / "experiments/bulk/paired_cellline_eval_20261031/intermediates"
    for gse_id in ("GEO.GSE249718", "GEO.GSE287599", "GEO.GSE314073"):
        assert gse_id not in geo_eval_cohorts
        inp = dict(np.load(p_int_dir / gse_id / "inputs.npz", allow_pickle=True))
        smp = pd.read_csv(p_int_dir / gse_id / "samples.tsv", sep="\t")
        rz = _to_fit_z_auto(inp["rna"].astype(np.float32))
        meas = inp["measurement"].astype(np.float32)
        skeys = [str(x) for x in inp["site_keys"]]
        valid_c = np.array([k in scored_lookup and allowed_aux_site[scored_lookup[k]] for k in skeys], dtype=bool)
        v_cols = np.flatnonzero(valid_c)
        sc_dest = np.array([scored_lookup[skeys[c]] for c in v_cols], dtype=np.int64)

        smp_cl_clean = smp["cell_line"].astype(str).map(
            lambda x: re.sub(r"[^A-Z0-9]", "", x.split()[0].upper())
        )
        smp_allowed = np.array([not _is_excluded_line(cl_c) for cl_c in smp_cl_clean.tolist()], dtype=bool)
        if not bool(smp_allowed.any()):
            continue
        for cl_clean in sorted(set(smp_cl_clean.loc[smp_allowed].tolist())):
            train_pert_lines.add(cl_clean)
            if cl_clean in name_to_mid:
                m_id = name_to_mid[cl_clean]
                assert m_id not in excluded_mids
                exposed_ms_mids.setdefault(m_id, f"paired_pert_{gse_id}")
                exposed_all_mids.setdefault(m_id, f"paired_pert_{gse_id}")

        is_ctrl = smp["control"].astype(bool).values
        ctrl_b = is_ctrl & smp_allowed
        batches = smp["batch"].astype(str).values
        for b_val in np.unique(batches):
            b_ctl = np.flatnonzero(ctrl_b & (batches == b_val))
            b_trt = np.flatnonzero((~is_ctrl) & smp_allowed & (batches == b_val))
            if len(b_ctl) == 0:
                b_ctl = np.flatnonzero(ctrl_b)
            if len(b_ctl) == 0 or len(b_trt) == 0:
                continue
            r_ctl_mean = rz[b_ctl].mean(axis=0)
            with np.errstate(all="ignore"):
                y_ctl_mean = np.nanmean(meas[b_ctl][:, v_cols], axis=0)
            trt_conds = smp["condition"].astype(str).values[b_trt]
            for cond_v in np.unique(trt_conds):
                t_rows = b_trt[trt_conds == cond_v]
                r_trt_mean = rz[t_rows].mean(axis=0)
                with np.errstate(all="ignore"):
                    y_trt_mean = np.nanmean(meas[t_rows][:, v_cols], axis=0)
                ok_d = np.isfinite(y_trt_mean) & np.isfinite(y_ctl_mean)
                if int(ok_d.sum()) < 25:
                    continue
                dy_vec = np.zeros((n_scored,), dtype=np.float32)
                dm_vec = np.zeros((n_scored,), dtype=bool)
                dy_vec[sc_dest] = np.where(ok_d, (y_trt_mean - y_ctl_mean).astype(np.float32), 0.0)
                dm_vec[sc_dest] = ok_d

                trt_name = str(smp["treatment"].iloc[t_rows[0]])
                train_pert_drugs.add(trt_name.strip().lower())
                fam = "MAPK" if gse_id == "GEO.GSE314073" else _classify_pathway_family(trt_name)
                pair_rna_trt.append(r_trt_mean.astype(np.float32))
                pair_rna_ctl.append(r_ctl_mean.astype(np.float32))
                pair_dptm.append(dy_vec)
                pair_mask.append(dm_vec)
                pair_study.append(gse_id)
                pair_pathway.append(fam)
                pair_is_deep_ms.append(True)
                pathway_counts_deep[fam] = pathway_counts_deep.get(fam, 0) + 1
                pathway_counts_all[fam] = pathway_counts_all.get(fam, 0) + 1

    paul_npz_p = ws / "experiments/bulk/paired_cellline_paul2023_20261101/results/predictions.npz"
    paul_xlsx_p = ws / "01_data/multi_omics/raw/paul2023_mcf10a_emt/41467_2023_36122_MOESM4_ESM.xlsx"
    if paul_npz_p.exists() and paul_xlsx_p.exists() and not _is_excluded_line("MCF10A"):
        pz = dict(np.load(paul_npz_p, allow_pickle=True))
        p_keys = [str(k) for k in pz["keys"]]
        p_truth = pz["truth"].astype(np.float32)
        df_mrna = pd.read_excel(paul_xlsx_p, sheet_name="MRNA", header=None)
        p_cols = df_mrna.iloc[0, 1:].astype(str).tolist()
        df_mrna = df_mrna.iloc[1:]
        X_paul = np.full((len(p_cols), len(proj.vocab)), np.nan, dtype=np.float32)
        hits_p: Dict[int, List[np.ndarray]] = {}
        for sym, vals in zip(df_mrna.iloc[:, 0].astype(str), df_mrna.iloc[:, 1:].to_numpy(float)):
            sym_u = sym.strip().upper()
            j = proj.gene_lookup.get(proj.aliases.get(sym_u, sym_u))
            if j is not None:
                hits_p.setdefault(j, []).append(vals)
        for j, v_list in hits_p.items():
            X_paul[:, j] = np.median(np.vstack(v_list), axis=0).astype(np.float32)
        ok_p = np.isfinite(X_paul)
        probs = np.linspace(0, 1, 1001)
        src_p_q = np.quantile(X_paul[ok_p], probs)
        dst_p_q = np.quantile(dm_q_ref[np.isfinite(dm_q_ref)], probs)
        Xq_paul = np.where(ok_p, np.interp(X_paul, src_p_q, dst_p_q), np.nan).astype(np.float32)
        rz_paul = proj.quantile_to_fit_z(Xq_paul, within_cohort_center=False)

        v_p = np.array([k in scored_lookup and allowed_aux_site[scored_lookup[k]] for k in p_keys], dtype=bool)
        vc_p = np.flatnonzero(v_p)
        sc_p = np.array([scored_lookup[p_keys[c]] for c in vc_p], dtype=np.int64)
        train_pert_lines.add("MCF10A")
        train_pert_drugs.add("tgfb1")
        for t_i in range(1, min(len(rz_paul), len(p_truth))):
            ok_t = np.isfinite(p_truth[t_i, vc_p]) & np.isfinite(p_truth[0, vc_p])
            if int(ok_t.sum()) >= 25:
                dy_vec = np.zeros((n_scored,), dtype=np.float32)
                dm_vec = np.zeros((n_scored,), dtype=bool)
                dy_vec[sc_p] = np.where(ok_t, p_truth[t_i, vc_p] - p_truth[0, vc_p], 0.0)
                dm_vec[sc_p] = ok_t
                pair_rna_trt.append(rz_paul[t_i])
                pair_rna_ctl.append(rz_paul[0])
                pair_dptm.append(dy_vec)
                pair_mask.append(dm_vec)
                pair_study.append("Paul2023_MCF10A_TGFb")
                pair_pathway.append("RTK")
                pair_is_deep_ms.append(True)
                pathway_counts_deep["RTK"] += 1
                pathway_counts_all["RTK"] += 1

    lp_dir = ws / "01_data/cell_line_phosphoproteomics/raw/lincs_p100_l1000_GSE101406"
    assert "GEO.GSE101406" not in geo_eval_cohorts
    pair_df = pd.read_csv(lp_dir / "pairing.tsv", sep="\t")
    p100_inv = pd.read_csv(
        ws / "01_data/phospho_perturbation/intermediate/20260905_v10b_external/p100/p100_analyte_inventory.tsv", sep="\t"
    )
    p100_inst = pd.read_csv(lp_dir / "GSE101406_Broad_LINCS_P100_inst_info.txt.gz", sep="\t")
    l1000_inst = pd.read_csv(lp_dir / "GSE101406_Broad_LINCS_L1000_inst_info.txt.gz", sep="\t")
    l1000_gene = pd.read_csv(lp_dir / "GSE101406_Broad_LINCS_L1000_gene_info.txt.gz", sep="\t")

    with gzip.open(lp_dir / "GSE101406_Broad_LINCS_P100_Level4_DIFF_n1684x96.gctx.gz", "rb") as gf:
        with h5py.File(io.BytesIO(gf.read()), "r") as hf:
            p100_mat = hf["0/DATA/0/matrix"][:].astype(np.float32)
            p100_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/COL/id"][:]]
            p100_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/ROW/id"][:]]
            if p100_mat.shape[0] != len(p100_cids):
                p100_mat = p100_mat.T

    with gzip.open(lp_dir / "GSE101406_Broad_LINCS_L1000_Level3_INF_mlr12k_n1667x12328.gctx.gz", "rb") as gf:
        with h5py.File(io.BytesIO(gf.read()), "r") as hf:
            l1000_mat = hf["0/DATA/0/matrix"][:].astype(np.float32)
            l1000_cids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/COL/id"][:]]
            l1000_rids = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["0/META/ROW/id"][:]]
            if l1000_mat.shape[0] != len(l1000_cids):
                l1000_mat = l1000_mat.T

    raw_to_scored_p100: Dict[str, int] = {}
    for _, r in p100_inv.iterrows():
        rn = str(r["raw_name"]).strip()
        acc = str(r["uniprot_id"]).strip()
        site = str(r["site"]).strip()
        mol = str(r["molecule"]).strip().upper()
        sk = f"{acc}:{site}"
        if sk in scored_lookup and allowed_aux_site[scored_lookup[sk]]:
            raw_to_scored_p100[rn] = scored_lookup[sk]
        elif (mol, site) in gene_res_to_scored:
            raw_to_scored_p100[rn] = gene_res_to_scored[(mol, site)]
    p100_valid_r = [i for i, rid in enumerate(p100_rids) if rid in raw_to_scored_p100]
    p100_dest_sc = np.array([raw_to_scored_p100[p100_rids[i]] for i in p100_valid_r], dtype=np.int64)

    gid_to_sym = {str(r["pr_gene_id"]).strip(): str(r["pr_gene_symbol"]).strip().upper() for _, r in l1000_gene.iterrows()}
    l1000_to_vocab: List[Tuple[int, int]] = []
    for li, rid in enumerate(l1000_rids):
        sym = gid_to_sym.get(str(rid).strip(), "")
        vj = proj.gene_lookup.get(proj.aliases.get(sym, sym))
        if vj is not None:
            l1000_to_vocab.append((li, vj))
    l1000_src_cols = np.array([x[0] for x in l1000_to_vocab], dtype=np.int64)
    l1000_dst_cols = np.array([x[1] for x in l1000_to_vocab], dtype=np.int64)

    probs_l = np.linspace(0, 1, 1001)
    src_l_q = np.quantile(l1000_mat[:, l1000_src_cols].ravel(), probs_l)
    dst_l_q = np.quantile(dm_q_ref[np.isfinite(dm_q_ref)], probs_l)
    l1000_q = np.full((len(l1000_cids), len(proj.vocab)), np.nan, dtype=np.float32)
    l1000_q[:, l1000_dst_cols] = np.interp(l1000_mat[:, l1000_src_cols], src_l_q, dst_l_q).astype(np.float32)
    l1000_z = proj.quantile_to_fit_z(l1000_q, within_cohort_center=False)

    p100_cid_map = {c: i for i, c in enumerate(p100_cids)}
    l1000_cid_map = {c: i for i, c in enumerate(l1000_cids)}
    p100_inst = p100_inst[p100_inst["inst_id"].isin(p100_cid_map)].copy()
    l1000_inst = l1000_inst[l1000_inst["inst_id"].isin(l1000_cid_map)].copy()

    l1000_ctl_by_line: Dict[str, np.ndarray] = {}
    p100_ctl_by_line: Dict[str, np.ndarray] = {}
    for cl_id, grp in l1000_inst[l1000_inst["pert_type"].astype(str).str.startswith("ctl")].groupby("cell_id"):
        if _is_excluded_line(str(cl_id)):
            continue
        rows_c = [l1000_cid_map[x] for x in grp["inst_id"]]
        l1000_ctl_by_line[str(cl_id)] = l1000_z[rows_c].mean(axis=0)
    for cl_id, grp in p100_inst[p100_inst["pert_type"].astype(str).str.startswith("ctl")].groupby("cell_id"):
        if _is_excluded_line(str(cl_id)):
            continue
        rows_c = [p100_cid_map[x] for x in grp["inst_id"]]
        with np.errstate(all="ignore"):
            p100_ctl_by_line[str(cl_id)] = np.nanmean(p100_mat[rows_c][:, p100_valid_r], axis=0)
        cl_clean = re.sub(r"[^A-Z0-9]", "", str(cl_id).upper())
        train_pert_lines.add(cl_clean)
        if cl_clean in name_to_mid:
            m_id = name_to_mid[cl_clean]
            assert m_id not in excluded_mids
            exposed_ms_mids.setdefault(m_id, "LINCS_GSE101406")
            exposed_all_mids.setdefault(m_id, "LINCS_GSE101406")

    p100_grp = p100_inst.groupby(["cell_id", "pert_id", p100_inst["pert_dose"].round(4)])["inst_id"].apply(list).to_dict()
    l1000_grp = l1000_inst.groupby(["cell_id", "pert_id", l1000_inst["pert_dose"].round(4)])["inst_id"].apply(list).to_dict()

    for _, r in pair_df.iterrows():
        cl_id = str(r["cell_line"]).strip()
        if _is_excluded_line(cl_id):
            continue
        pid = str(r["pert_id"]).strip()
        dose_r = round(float(r["dose_uM"]), 4)
        p_ids = p100_grp.get((cl_id, pid, dose_r))
        l_ids = l1000_grp.get((cl_id, pid, dose_r))
        if not p_ids or not l_ids or cl_id not in l1000_ctl_by_line:
            continue
        p_rows = [p100_cid_map[x] for x in p_ids if x in p100_cid_map]
        l_rows = [l1000_cid_map[x] for x in l_ids if x in l1000_cid_map]
        if not p_rows or not l_rows:
            continue
        with np.errstate(all="ignore"):
            y_trt = np.nanmean(p100_mat[p_rows][:, p100_valid_r], axis=0)
        y_ctl = p100_ctl_by_line.get(cl_id, np.zeros_like(y_trt))
        dy_p = y_trt - np.where(np.isfinite(y_ctl), y_ctl, 0.0)
        ok_p100 = np.isfinite(dy_p)
        if int(ok_p100.sum()) < 15:
            continue
        r_trt = l1000_z[l_rows].mean(axis=0)
        r_ctl = l1000_ctl_by_line[cl_id]
        dy_vec = np.zeros((n_scored,), dtype=np.float32)
        dm_vec = np.zeros((n_scored,), dtype=bool)
        dy_vec[p100_dest_sc] = np.where(ok_p100, np.clip(dy_p, -4.0, 4.0).astype(np.float32), 0.0)
        dm_vec[p100_dest_sc] = ok_p100

        iname = str(r["pert_iname"]).strip().lower()
        train_pert_drugs.add(iname)
        fam = _classify_pathway_family(iname)
        pair_rna_trt.append(r_trt.astype(np.float32))
        pair_rna_ctl.append(r_ctl.astype(np.float32))
        pair_dptm.append(dy_vec)
        pair_mask.append(dm_vec)
        pair_study.append(f"LINCS_{cl_id}")
        pair_pathway.append(fam)
        pair_is_deep_ms.append(False)
        pathway_counts_all[fam] = pathway_counts_all.get(fam, 0) + 1

    pair_rna_trt_arr = np.stack(pair_rna_trt, axis=0).astype(np.float32)
    pair_rna_ctl_arr = np.stack(pair_rna_ctl, axis=0).astype(np.float32)
    pair_dptm_arr = np.stack(pair_dptm, axis=0).astype(np.float32)
    pair_mask_arr = np.stack(pair_mask, axis=0).astype(bool)
    uniq_pair_st = sorted(set(pair_study))
    pair_gids = np.array([180 + uniq_pair_st.index(s) for s in pair_study], dtype=np.int64)
    pair_priors_trt, _ = proj.build_priors_and_dp(pair_rna_trt_arr, pair_gids)
    pair_priors_ctl, _ = proj.build_priors_and_dp(pair_rna_ctl_arr, pair_gids)

    ptm_extra_ptm_arr = np.stack(ptm_extra_rows, axis=0).astype(np.float32) if ptm_extra_rows else np.zeros((0, n_scored), dtype=np.float32)
    ptm_extra_elig_arr = np.stack(ptm_extra_elig, axis=0).astype(bool) if ptm_extra_elig else np.zeros((0, n_scored), dtype=bool)
    cophospho_delta_arr = np.stack(cophospho_deltas, axis=0).astype(np.float32) if cophospho_deltas else np.zeros((0, n_scored), dtype=np.float32)
    cophospho_mask_arr = np.stack(cophospho_masks, axis=0).astype(bool) if cophospho_masks else np.zeros((0, n_scored), dtype=bool)

    # 7. Full 160,386 Human Single Cells (100% cell coverage + PerturbedGene KO grouping)
    import anndata as ad
    import scipy.sparse as sp

    sc_meta = pd.read_csv(
        ws / "shared_data/single_cell/model_input_phospho_panel/results/model_input/cell_metadata.tsv",
        sep="\t",
        low_memory=False,
    )
    sc_targets_full = np.load(
        ws / "shared_data/single_cell/model_input_hela_label_fix/results/model_input_hela_label_fix_20260924/targets.npy",
        mmap_mode="r",
    )
    ptt_df = pd.read_csv(
        ws / "shared_data/single_cell/model_input_phospho_panel/results/model_input/phospho_target_table.tsv",
        sep="\t",
    )
    h5ad_dir = ws / "shared_data/single_cell/h5ad_public_cohort_matrices/results/h5ad"

    MANUAL_SC_TARGET_SITES: Dict[int, List[str]] = {
        0: ["RPS6:S240", "RPS6:S236", "RPS6:S235"],
        1: ["STAT3:Y705", "STAT3:S727"],
        2: ["MAPK14:T180", "MAPK14:Y182"],
        3: ["AKT1:T308", "AKT1:S473", "AKT1S1:T246"],
        4: ["BTK:Y551", "BTK:Y223"],
        5: ["CREB1:S133", "ATF1:S63"],
        7: ["MAPK1:Y187", "MAPK3:Y204", "RPS6KA1:S380"],
        8: ["JUN:S63", "JUN:S73"],
        9: ["LAT:Y226", "LAT:Y191"],
        10: ["LCP2:S376"],
        11: ["MAP2K1:S298", "MAP2K1:S218", "MAP2K2:S222"],
        12: ["MAPK14:T180", "MAPK14:Y182"],
        18: ["RELA:S536", "RELA:S529"],
        21: ["STAT5A:Y694", "STAT5B:Y699"],
        37: ["RB1:S807", "RB1:S811", "RB1:S780"],
        44: ["JUN:S63", "JUN:S73"],
        45: ["RELA:S529", "RELA:S536"],
        46: ["LMNA:S22", "CDK1:T161"],
        47: ["NFE2L2:S40"],
        48: ["AKT1:S473", "AKT2:S474"],
        49: ["EIF4EBP1:T37", "EIF4EBP1:T46", "EIF4EBP1:S65"],
        50: ["STAT6:Y641"],
        51: ["ZAP70:Y493", "ZAP70:Y319"],
        52: ["LCK:Y505", "LCK:Y394"],
        53: ["STAT5A:Y694"],
        54: ["PLCG1:Y783"],
        55: ["CTNND1:T310"],
        56: ["PDPK1:S241"],
        58: ["BTK:Y551"],
        59: ["H2AFX:S139"],
        60: ["NDRG1:T346"],
    }
    target_to_scored = np.zeros((61, n_scored), dtype=np.float32)
    for _, r in ptt_df.iterrows():
        t_idx = int(r["target_index"])
        if 0 <= t_idx < 61:
            psym = str(r.get("protein_symbol", "")).strip()
            res = str(r.get("residue", "")).strip()
            if psym and res and "pending" not in res.lower():
                for g_part in psym.split(";"):
                    for r_part in res.split(";"):
                        si = gene_res_to_scored.get((g_part.strip().upper(), r_part.strip().upper()))
                        if si is not None:
                            target_to_scored[t_idx, si] = 1.0
    for t_idx, gs_list in MANUAL_SC_TARGET_SITES.items():
        for gs in gs_list:
            gn, rp = gs.split(":", 1)
            si = gene_res_to_scored.get((gn, rp))
            if si is not None:
                target_to_scored[t_idx, si] = 1.0
    row_sums_t = target_to_scored.sum(axis=1, keepdims=True)
    target_to_scored = np.where(row_sums_t > 0, target_to_scored / np.maximum(row_sums_t, 1.0), 0.0).astype(np.float32)

    sc_train_specs = [
        ("iccite_seq_tcell_2025", "iccite_seq_tcell_2025.h5ad", True, 0, 210),
        ("gse300551_iccite_plex_kinase_2025", "gse300551_iccite_plex_kinase_2025.h5ad", True, 1, 211),
        ("signal_seq_gse256404_pdo_caf_2024", "signal_seq_gse256404_pdo_caf_2024.h5ad", False, 2, 212),
    ]
    rng_sc = np.random.default_rng(20261126)
    sc_rna_list, sc_pri_list, sc_y_list, sc_ymask_list, sc_cap_list = [], [], [], [], []
    sc_cid_list, sc_gid_list, sc_cond_list, sc_ntc_list, sc_donor_list = [], [], [], [], []
    sc_cohort_stats: Dict[str, Any] = {}
    cond_offset = 0
    donor_offset = 0

    for ds_id, h5_fn, is_cnt, cid_i, gid_val in sc_train_specs:
        assert ds_id not in sc_eval_cohorts
        sub_m = sc_meta[sc_meta["dataset_id"] == ds_id].sort_values("row_index").reset_index(drop=True)
        ridx_all = sub_m["row_index"].astype(int).values
        adata = ad.read_h5ad(h5ad_dir / h5_fn)
        vnames = [str(v) for v in adata.var_names]

        if ds_id == "gse300551_iccite_plex_kinase_2025":
            is_human_gene = np.array([v == v.upper() and not v.endswith("RIK") and not v.startswith("GM") for v in vnames], dtype=bool)
            is_mouse_gene = np.array([v != v.upper() or v.endswith("RIK") for v in vnames], dtype=bool)
            if sp.issparse(adata.X):
                h_umi = np.asarray(adata.X[:, is_human_gene].sum(axis=1)).ravel()
                m_umi = np.asarray(adata.X[:, is_mouse_gene].sum(axis=1)).ravel()
            else:
                h_umi = adata.X[:, is_human_gene].sum(axis=1)
                m_umi = adata.X[:, is_mouse_gene].sum(axis=1)
            human_cell_ok = (h_umi > 5.0 * np.maximum(m_umi, 1.0)) & (h_umi >= 300.0)
            valid_local = np.flatnonzero(human_cell_ok)
        else:
            valid_local = np.arange(len(sub_m), dtype=np.int64)
            is_human_gene = np.ones(len(vnames), dtype=bool)

        human_vnames = [vnames[j] for j in np.flatnonzero(is_human_gene)]
        X_valid = adata.X[valid_local][:, is_human_gene]
        y_raw_valid = np.array(sc_targets_full[ridx_all[valid_local]], dtype=np.float32, copy=True)
        ymask_valid = np.isfinite(y_raw_valid)
        y_norm_valid = np.zeros_like(y_raw_valid)
        max_y_val = float(np.nanmax(y_raw_valid)) if ymask_valid.any() else 0.0
        for tj in range(y_raw_valid.shape[1]):
            mj = ymask_valid[:, tj]
            if int(mj.sum()) >= 10:
                vals_j = y_raw_valid[mj, tj]
                if float(vals_j.min()) >= 0.0 and max_y_val > 25.0:
                    vals_j = np.log1p(np.maximum(vals_j, 0.0))
                mu_j = float(vals_j.mean())
                sd_j = max(float(vals_j.std()), 1e-4)
                y_norm_valid[mj, tj] = np.clip((vals_j - mu_j) / sd_j, -5.0, 5.0)
            else:
                ymask_valid[:, tj] = False

        if ds_id == "iccite_seq_tcell_2025":
            cond_arr = sub_m["PerturbedGene"].fillna("UNKNOWN").astype(str).str.strip().values[valid_local]
            donor_arr = sub_m["Donor"].fillna("Donor0").astype(str).str.strip().values[valid_local]
            ntc_flag_fn = lambda c_str: c_str.upper() in ("NTC", "NON-TARGETING", "CONTROL")
            micro_bin_size = 32
        elif ds_id == "gse300551_iccite_plex_kinase_2025":
            pg = sub_m["PerturbedGene"].fillna("").astype(str).str.strip().values[valid_local]
            sk = sub_m["sample_key"].fillna("S0").astype(str).str.strip().values[valid_local]
            st = sub_m["state_label"].fillna("").astype(str).str.strip().values[valid_local]
            cond_arr = np.array([p if p else f"{s}|{t}" for p, s, t in zip(pg, sk, st)], dtype=object)
            donor_arr = sk
            ntc_flag_fn = lambda c_str: "NTC" in c_str.upper() or "CTRL" in c_str.upper()
            micro_bin_size = 24
        else:
            st = sub_m["state_label"].fillna("").astype(str).str.strip().values[valid_local]
            cl = sub_m["condition_label"].fillna("").astype(str).str.strip().values[valid_local]
            sk = sub_m["sample_key"].fillna("S0").astype(str).str.strip().values[valid_local]
            cond_arr = np.array([f"{c}|{s}" for c, s in zip(cl, st)], dtype=object)
            donor_arr = sk
            ntc_flag_fn = lambda c_str: "DMSO" in c_str.upper() or "UNTREATED" in c_str.upper() or "CONTROL" in c_str.upper()
            micro_bin_size = 24

        uniq_conds = sorted(set(cond_arr.tolist()))
        c_vocab = {c: cond_offset + i for i, c in enumerate(uniq_conds)}
        cond_offset += len(c_vocab)
        uniq_donors = sorted(set(donor_arr.tolist()))
        d_vocab = {d: donor_offset + i for i, d in enumerate(uniq_donors)}
        donor_offset += len(d_vocab)

        grp_map: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for loc_i, (cv, dv) in enumerate(zip(cond_arr.tolist(), donor_arr.tolist())):
            grp_map[(cv, dv)].append(loc_i)

        agg_X_rows: List[np.ndarray] = []
        agg_y_rows: List[np.ndarray] = []
        agg_ym_rows: List[np.ndarray] = []
        agg_cond_int: List[int] = []
        agg_donor_int: List[int] = []
        agg_is_ntc: List[bool] = []
        cells_covered = 0

        for (cv, dv), cell_idxs in sorted(grp_map.items()):
            arr_idx = rng_sc.permutation(np.asarray(cell_idxs, dtype=np.int64))
            cells_covered += len(arr_idx)
            n_bins = max(1, (len(arr_idx) + micro_bin_size - 1) // micro_bin_size)
            for b_slice in np.array_split(arr_idx, n_bins):
                if len(b_slice) == 0:
                    continue
                xb = X_valid[b_slice]
                if sp.issparse(xb):
                    x_mean = np.asarray(xb.mean(axis=0)).ravel().astype(np.float32)
                else:
                    x_mean = np.asarray(xb, dtype=np.float32).mean(axis=0)
                yb = y_norm_valid[b_slice]
                mb = ymask_valid[b_slice]
                cnt_b = mb.sum(axis=0)
                ok_b = cnt_b >= 1
                y_mean = np.where(ok_b, np.where(mb, yb, 0.0).sum(axis=0) / np.maximum(cnt_b, 1), 0.0).astype(np.float32)

                agg_X_rows.append(x_mean)
                agg_y_rows.append(y_mean)
                agg_ym_rows.append(ok_b)
                agg_cond_int.append(c_vocab[cv])
                agg_donor_int.append(d_vocab[dv])
                agg_is_ntc.append(bool(ntc_flag_fn(cv)))

        n_raw_pick = min(300, len(valid_local))
        raw_picks = np.sort(rng_sc.choice(len(valid_local), size=n_raw_pick, replace=False))
        X_raw_sub = X_valid[raw_picks]
        X_raw_dense = X_raw_sub.toarray().astype(np.float32) if sp.issparse(X_raw_sub) else np.asarray(X_raw_sub, dtype=np.float32)
        for k_r, loc_r in enumerate(raw_picks.tolist()):
            cv = str(cond_arr[loc_r])
            dv = str(donor_arr[loc_r])
            agg_X_rows.append(X_raw_dense[k_r])
            agg_y_rows.append(y_norm_valid[loc_r])
            agg_ym_rows.append(ymask_valid[loc_r])
            agg_cond_int.append(c_vocab[cv])
            agg_donor_int.append(d_vocab[dv])
            agg_is_ntc.append(bool(ntc_flag_fn(cv)))

        X_coh = np.stack(agg_X_rows, axis=0).astype(np.float32)
        y_coh = np.stack(agg_y_rows, axis=0).astype(np.float32)
        ym_coh = np.stack(agg_ym_rows, axis=0).astype(bool)
        rz_coh, det_coh = _map_sc_rna_to_fit_z(X_coh, human_vnames, proj, is_counts=is_cnt)
        gids_coh = np.full(len(rz_coh), gid_val, dtype=np.int64)
        pri_coh, _ = proj.build_priors_and_dp(rz_coh, gids_coh)

        rna_tot = np.log1p(np.maximum(X_coh, 0.0).sum(axis=1))
        rna_cap_z = (rna_tot - rna_tot.mean()) / max(float(rna_tot.std()), 1e-5)
        with np.errstate(all="ignore"):
            panel_tot = np.nanmean(np.where(ym_coh, y_coh, np.nan), axis=1)
        panel_tot = np.nan_to_num(panel_tot, nan=0.0)
        panel_cap_z = (panel_tot - panel_tot.mean()) / max(float(panel_tot.std()), 1e-5)
        cap_cov = np.column_stack([rna_cap_z, panel_cap_z]).astype(np.float32)

        sc_rna_list.append(rz_coh.astype(np.float16))
        sc_pri_list.append(pri_coh.astype(np.float16))
        sc_y_list.append(y_coh.astype(np.float16))
        sc_ymask_list.append(ym_coh)
        sc_cap_list.append(cap_cov.astype(np.float16))
        sc_cid_list.append(np.full(len(rz_coh), cid_i, dtype=np.int64))
        sc_gid_list.append(gids_coh)
        sc_cond_list.append(np.asarray(agg_cond_int, dtype=np.int64))
        sc_donor_list.append(np.asarray(agg_donor_int, dtype=np.int64))
        sc_ntc_list.append(np.asarray(agg_is_ntc, dtype=bool))

        sc_cohort_stats[ds_id] = {
            "total_raw_cells": int(len(sub_m)),
            "human_filtered_cells": int(len(valid_local)),
            "human_cells_aggregated_pct": round(100.0 * float(cells_covered) / max(len(valid_local), 1), 2),
            "n_micro_pseudobulk_plus_single_profiles": int(len(rz_coh)),
            "n_conditions": int(len(c_vocab)),
            "n_donors_or_samples": int(len(d_vocab)),
            "n_ntc_profiles": int(sum(agg_is_ntc)),
            "n_active_targets": int((ym_coh.sum(0) >= 5).sum()),
            "median_detected_genes": float(np.median(det_coh)),
        }

    disallowed = ~allowed_aux_site
    assert not bool(cl_mask[:, disallowed].any()), "S1/S2/CD4Q leak in cl_mask"
    assert not bool((rppa_ab_to_scored[:, disallowed] > 0).any()), "S1/S2/CD4Q leak in rppa_ab_to_scored"
    assert not bool(pair_mask_arr[:, disallowed].any()), "S1/S2/CD4Q leak in pair_mask"
    assert not bool(ptm_extra_elig_arr[:, disallowed].any()), "S1/S2/CD4Q leak in ptm_extra_elig"
    assert not bool(cophospho_mask_arr[:, disallowed].any()), "S1/S2/CD4Q leak in cophospho_mask"
    assert not bool((target_to_scored[:, disallowed] > 0).any()), "S1/S2/CD4Q leak in sc_target_to_scored"

    pd.DataFrame(
        [{"ModelID": k, "exposure_source": exposed_ms_mids[k]} for k in sorted(exposed_ms_mids.keys())]
    ).to_csv(cdir / "TRAIN_EXPOSED_DEPMAP_MODEL_IDS_MS.tsv", sep="\t", index=False)
    pd.DataFrame(
        [{"ModelID": k, "exposure_source": exposed_all_mids[k]} for k in sorted(exposed_all_mids.keys())]
    ).to_csv(cdir / "TRAIN_EXPOSED_DEPMAP_MODEL_IDS.tsv", sep="\t", index=False)

    manifest = {
        "schema": "scp2000_v2_phase21_full_human_manifest_v1",
        "four_seals_untouched": {
            "VAL_793_accessed": False,
            "CPTAC_NAT_204_accessed": False,
            "PRIDE_PXD015943_benchmarKIN_accessed": False,
            "Endometrial_spatial_holdout_accessed": False,
            "External_366_multiomics_overlap": 0,
            "held45_cell_lines_overlap": 0,
            "s1_s2_or_cd4q_aux_site_overlap": 0,
        },
        "ms_cell_lines": {
            "n_phospho_panel_rows": int(len(cl_rna)),
            "n_v6_pool_unique_lines_with_rna": int(len(v6_unique_mids)),
            "n_decryptm_zero_dose_lines": int(n_decryptm_zero_dose_lines),
            "includes_held45": False,
            "studies": uniq_cl_st,
            "n_nusinow_proteome_lines_with_rna": int(len(uniq_nus_mids)),
            "n_exposed_ms_depmap_model_ids": int(len(exposed_ms_mids)),
            "n_exposed_all_incl_rppa_model_ids": int(len(exposed_all_mids)),
            "n_depmap_26q1_total_lines": 1719,
            "n_depmap_ms_unseen_lines": int(1719 - len(set(exposed_ms_mids.keys()) & set(dm_mids_all))),
            "n_depmap_strict_unseen_lines_v21": int(1719 - len(set(exposed_all_mids.keys()) & set(dm_mids_all))),
            "drug_or_crispr_labels_read": 0,
        },
        "ccle_mclp_rppa": {
            "enabled_in_training": bool(include_rppa),
            "n_eligible_dedup_lines_total": int(n_elig_rppa_lines),
            "n_unique_phospho_rppa_lines_with_rna": int(len(rppa_mids_used)),
            "n_ccle_rppa_rows": int(len(seen_ccle_mid)),
            "n_mclp_rppa_rows": int(len(seen_mclp_mid)),
            "n_total_rppa_rows": int(len(rppa_rna)),
            "n_mapped_phospho_antibodies": int(n_total_abs),
            "ccle_name_guard_excluded": sorted(guard_mids),
            "drug_or_crispr_labels_read": 0,
        },
        "acute_ptm_cophospho_and_bridge": {
            "n_decryptm_pool_experiments_used": int(n_decryptm_exps),
            "n_decryptm_dose_profiles": int(n_decryptm_dose_profiles),
            "decryptm_excluded_blind_lines": ["A431", "A549", "BT-474"],
            "n_pxd023144_cd4_t_within_donor_contrasts": int(n_cd4_contrasts),
            "pxd023144_coph_slice": [int(coph_pxd023144_start), int(coph_pxd023144_end)],
            "n_total_cophospho_profiles": int(len(cophospho_delta_arr)),
            "n_total_ptm_bridge_extra_rows": int(len(ptm_extra_ptm_arr)),
            "delta_rna_fabricated": 0,
        },
        "paired_rna_phospho_contrasts": {
            "total_contrasts": int(len(pair_rna_trt_arr)),
            "deep_shotgun_ms_contrasts_by_pathway": pathway_counts_deep,
            "all_contrasts_incl_lincs_p100_by_pathway": pathway_counts_all,
            "overlap_with_36_geo_eval_studies": 0,
            "train_pert_studies": uniq_pair_st,
            "train_pert_lines": sorted(train_pert_lines),
            "train_pert_drugs": sorted(train_pert_drugs),
        },
        "human_single_cell_training": {
            "excluded_mouse_cohorts": ["vivo_seq_th17_2025"],
            "overlap_with_dim4_eval_cohorts": 0,
            "total_human_cells_covered": int(sum(v["human_filtered_cells"] for v in sc_cohort_stats.values())),
            "total_cached_profiles": int(sum(v["n_micro_pseudobulk_plus_single_profiles"] for v in sc_cohort_stats.values())),
            "cohorts": sc_cohort_stats,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    arrays_to_save = {
        "cl_rna": cl_rna.astype(np.float16),
        "cl_priors": cl_priors.astype(np.float16),
        "cl_dp": cl_dp.astype(np.float16),
        "cl_F0": cl_F0.astype(np.float16),
        "cl_ptm": cl_ptm.astype(np.float16),
        "cl_mask": cl_mask,
        "cl_gids": cl_gids,
        "cl_stid": cl_stid,
        "cl_study_names": np.asarray(cl_study_list, dtype="<U32"),
        "nus_rna": nus_rna_z.astype(np.float16),
        "nus_priors": nus_priors.astype(np.float16),
        "nus_gids": nus_gids,
        "nus_prot_res": nus_prot_res.astype(np.float16),
        "nus_prot_mask": nus_obs,
        "rppa_rna": rppa_rna.astype(np.float16),
        "rppa_priors": rppa_priors.astype(np.float16),
        "rppa_gids": rppa_gids,
        "rppa_panel_ids": rppa_panel_ids,
        "rppa_y": rppa_y.astype(np.float16),
        "rppa_f0_ab": rppa_f0_ab.astype(np.float16),
        "rppa_ymask": rppa_ymask,
        "rppa_ab_to_scored": rppa_ab_to_scored,
        "rppa_ab_has_sameslide_tot": rppa_ab_has_sameslide_tot,
        "pair_rna_trt": pair_rna_trt_arr.astype(np.float16),
        "pair_rna_ctl": pair_rna_ctl_arr.astype(np.float16),
        "pair_priors_trt": pair_priors_trt.astype(np.float16),
        "pair_priors_ctl": pair_priors_ctl.astype(np.float16),
        "pair_dptm": pair_dptm_arr.astype(np.float16),
        "pair_mask": pair_mask_arr,
        "pair_gids": pair_gids,
        "pair_is_deep_ms": np.asarray(pair_is_deep_ms, dtype=bool),
        "ptm_extra_ptm": ptm_extra_ptm_arr.astype(np.float16),
        "ptm_extra_elig": ptm_extra_elig_arr,
        "cophospho_delta": cophospho_delta_arr.astype(np.float16),
        "cophospho_mask": cophospho_mask_arr,
        "sc_rna": np.vstack(sc_rna_list),
        "sc_priors": np.vstack(sc_pri_list),
        "sc_y": np.vstack(sc_y_list),
        "sc_ymask": np.vstack(sc_ymask_list),
        "sc_capture_covs": np.vstack(sc_cap_list),
        "sc_cohort_ids": np.concatenate(sc_cid_list),
        "sc_gids": np.concatenate(sc_gid_list),
        "sc_cond_ids": np.concatenate(sc_cond_list),
        "sc_is_ntc": np.concatenate(sc_ntc_list),
        "sc_donor_ids": np.concatenate(sc_donor_list),
        "sc_target_to_scored": target_to_scored,
    }
    np.savez_compressed(npz_path, **arrays_to_save)
    return apply_frozen_release_cd4_internal_split_to_multidomain(
        ws, {"arrays": arrays_to_save, "manifest": manifest, "cache_dir": cdir}
    )
