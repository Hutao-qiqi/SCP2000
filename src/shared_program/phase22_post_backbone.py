"""Implements post-training adjustments on frozen shared-program backbone checkpoints. It fits
observation-count-shrunk per-site residual readouts via leave-one-study-out hidden states,
trains a parallel named kinase and phosphatase bypass head using substrate stoichiometry
footprints, and fits forward drug perturbation and sentinel assimilation heads. This
separates site-specific signaling adaptation and enzyme-level activity from conserved
cellular programs.
"""
from __future__ import annotations

import math
from pathlib import Path
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .switches import deterministic_svd_lowrank


# Canonical frozen neural hidden projector layout (`fit_neural_hidden_projector` / `transform_neural_hidden`):
#   [u_prog (64) | SVD_64(emb_within) (64) | SVD_32(samp_res) (32)] = 160 dims.
NEURAL_HIDDEN_U_DIM: int = 64
NEURAL_HIDDEN_EMB_RANK: int = 64
NEURAL_HIDDEN_RES_RANK: int = 32
NEURAL_HIDDEN_TOTAL_DIM: int = NEURAL_HIDDEN_U_DIM + NEURAL_HIDDEN_EMB_RANK + NEURAL_HIDDEN_RES_RANK

MAJOR_PHOSPHATASES_18: Tuple[str, ...] = (
    "PTPN1", "PTPN2", "PTPN6", "PTPN11", "PTPRC", "PTEN",
    "DUSP1", "DUSP4", "DUSP6", "PPP1CA", "PPP2CA", "PPP2R1A",
    "PPP3CA", "PPM1D", "CDC25A", "CDC25B", "CDC25C", "PHLPP1",
)

# Canonical phosphatase -> direct dephosphorylation substrate gene symbols (negative polarity: higher phosphatase -> lower substrate phospho)
PHOSPHATASE_SUBSTRATE_GENES: Dict[str, Tuple[str, ...]] = {
    "PTPN1": ("EGFR", "INSR", "IGF1R", "IRS1", "JAK2", "SRC"),
    "PTPN2": ("STAT1", "STAT3", "JAK1", "JAK3", "EGFR", "INSR"),
    "PTPN6": ("LCK", "ZAP70", "SYK", "LYN", "LAT", "SLP76", "LCP2"),
    "PTPN11": ("GAB1", "EGFR", "ERBB2", "IRS1", "MAPK1", "MAPK3", "PTK2"),
    "PTPRC": ("LCK", "FYN", "LYN", "ZAP70"),
    "PTEN": ("AKT1", "AKT2", "AKT3", "AKT1S1", "RPS6KB1", "RPS6", "GSK3B"),
    "DUSP1": ("MAPK14", "MAPK8", "MAPK1", "MAPK3"),
    "DUSP4": ("MAPK1", "MAPK3", "MAPK8"),
    "DUSP6": ("MAPK1", "MAPK3", "RPS6KA1"),
    "PPP1CA": ("RB1", "MYPT1", "PPP1R12A", "HIST1H3A"),
    "PPP2CA": ("AKT1", "MAP2K1", "MAPK1", "MYC", "GSK3B", "RPS6KB1"),
    "PPP2R1A": ("AKT1", "MAP2K1", "MAPK1", "MYC", "RPS6KB1"),
    "PPP3CA": ("NFATC1", "NFATC2", "DRP1", "DNM1L"),
    "PPM1D": ("TP53", "CHEK1", "CHEK2", "ATM", "H2AFX", "MAPK14"),
    "CDC25A": ("CDK1", "CDK2"),
    "CDC25B": ("CDK1", "CDK2"),
    "CDC25C": ("CDK1",),
    "PHLPP1": ("AKT1", "AKT2", "AKT3", "PRKCA", "RPS6KB1"),
}

# Canonical drug -> primary inhibited kinase/phosphatase symbols for forward drug-target encoding (zero eval labels used)
DRUG_TARGET_KINASE_RULES: List[Tuple[Tuple[str, ...], List[str]]] = [
    (("trametinib", "selumetinib", "pd0325901", "pd-0325901", "pd325901", "cobimetinib", "binimetinib", "azd6244", "ci-1040", "uo126"), ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"]),
    (("sch772984", "ulixertinib", "bvd-523", "bvd523", "temuterkib", "ly3214996", "vx-11e", "gdc-0994", "ravoxertinib"), ["MAPK1", "MAPK3", "RPS6KA1", "RPS6KA3"]),
    (("dabrafenib", "vemurafenib", "encorafenib", "plx4032", "plx4720", "sb590885", "az628"), ["BRAF", "RAF1", "MAP2K1", "MAPK1", "MAPK3"]),
    (("sotorasib", "adagrasib", "mrtx1133", "mrtx849", "amg510", "bi-3406", "rmc-4630"), ["MAP2K1", "MAP2K2", "MAPK1", "MAPK3"]),
    (("shp099", "tn0155", "rmc-4550", "jab-3068"), ["PTPN11", "MAP2K1", "MAPK1", "MAPK3"]),
    (("alpelisib", "byl719", "pictilisib", "gdc-0941", "buparlisib", "bkm120", "ly294002", "ly-294002", "wortmannin", "idelalisib", "duvelisib", "copanlisib", "taselisib", "azd8186", "tgx-221"), ["AKT1", "AKT2", "MTOR", "RPS6KB1", "PDPK1"]),
    (("mk-2206", "mk2206", "ipatasertib", "gdc-0068", "capivasertib", "azd5363", "afuresertib", "gsk690693", "triciribine"), ["AKT1", "AKT2", "AKT3", "MTOR", "RPS6KB1", "GSK3B"]),
    (("rapamycin", "sirolimus", "everolimus", "rad001", "temsirolimus", "torin", "azd8055", "azd2014", "vistusertib", "pp242", "ku-0063794", "osi-027", "sapanisertib", "ink128", "dactolisib", "nvp-bez235", "bez235"), ["MTOR", "RPS6KB1", "RPS6KB2", "AKT1"]),
    (("palbociclib", "pd-0332991", "ribociclib", "lee011", "abemaciclib", "ly2835219"), ["CDK4", "CDK6", "CDK2"]),
    (("dinaciclib", "alvocidib", "flavopiridol", "roscovitine", "seliciclib", "sns-032", "at7519", "azd5438", "ro-3306", "thz1"), ["CDK1", "CDK2", "CDK7", "CDK9", "CDK4"]),
    (("gefitinib", "erlotinib", "osimertinib", "azd9291", "afatinib", "sapitinib", "azd8931", "icotinib", "neratinib", "dacomitinib", "ag1478", "cudc101", "cudc-101"), ["EGFR", "ERBB2", "ERBB4", "MAPK1", "AKT1"]),
    (("lapatinib", "tucatinib", "cp-724714", "trastuzumab", "pertuzumab"), ["ERBB2", "EGFR", "AKT1", "MAPK1"]),
    (("linsitinib", "osi-906", "nvp-aew541", "aew541", "bms-754807", "igf1r"), ["IGF1R", "INSR", "AKT1", "RPS6KB1"]),
    (("crizotinib", "capmatinib", "tepotinib", "savolitinib", "pha-665752", "alectinib", "ceritinib", "lorlatinib"), ["MET", "ALK", "MAPK1", "AKT1"]),
    (("erdafitinib", "infigratinib", "bgj398", "azd4547", "pemigatinib", "futibatinib", "pd173074", "nintedanib"), ["FGFR1", "FGFR2", "FGFR3", "MAPK1"]),
    (("dasatinib", "saracatinib", "azd0530", "bosutinib", "pp2", "su6656"), ["SRC", "FYN", "LYN", "YES1", "LCK", "ABL1", "PTK2"]),
    (("imatinib", "nilotinib", "ponatinib", "asciminib"), ["ABL1", "KIT", "PDGFRA", "PDGFRB"]),
    (("ibrutinib", "acalabrutinib", "zanubrutinib", "spebrutinib"), ["BTK", "LYN", "SYK"]),
    (("ruxolitinib", "tofacitinib", "baricitinib", "fedratinib", "momelotinib"), ["JAK1", "JAK2", "JAK3", "TYK2"]),
    (("defactinib", "pf-562271", "pf-573228", "vs-4718"), ["PTK2"]),
    (("losmapimod", "sb203580", "vx-702", "birb796", "doramapimod"), ["MAPK14", "MAPK11"]),
    (("sp600125", "cc-401", "jentzsch", "pyrazolanthrone"), ["MAPK8", "MAPK9"]),
    (("rabusertib", "prexasertib", "azd7762", "mk-8776", "sch900776", "chir-124"), ["CHEK1", "CHEK2"]),
    (("adavosertib", "mk-1775", "azd1775"), ["WEE1", "CDK1"]),
    (("alisertib", "mln8237", "barasertib", "azd1152", "tozasertib", "vx-680"), ["AURKA", "AURKB"]),
    (("volasertib", "bi-6727", "bi2536", "gsk461364"), ["PLK1"]),
]


def encode_drug_target_vector(drug_name: str, kinase_vocab: Sequence[str]) -> np.ndarray:
    """Encode a drug name into a binary/soft target-enzyme inhibition vector aligned to `kinase_vocab`."""
    k_idx = {str(k).upper(): i for i, k in enumerate(kinase_vocab)}
    vec = np.zeros((len(kinase_vocab),), dtype=np.float32)
    dn = str(drug_name).strip().lower()
    if not dn or dn in ("dmso", "control", "ctl", "vehicle", "untreated", "ntc"):
        return vec
    for substrs, targets in DRUG_TARGET_KINASE_RULES:
        if any(s in dn for s in substrs):
            for idx_t, t_sym in enumerate(targets):
                j = k_idx.get(t_sym.upper())
                if j is not None:
                    vec[j] = max(vec[j], 1.0 if idx_t < 2 else 0.55)
    clean_toks = re.findall(r"[A-Z0-9]+", str(drug_name).upper())
    for tok in clean_toks:
        base_t = tok[:-1] if tok.endswith("I") and len(tok) >= 4 else tok
        if base_t in k_idx:
            vec[k_idx[base_t]] = max(vec[k_idx[base_t]], 1.0)
    if "MEKI" in dn.upper():
        for k in ("MAP2K1", "MAP2K2", "MAPK1", "MAPK3"):
            if k in k_idx:
                vec[k_idx[k]] = 1.0
    if "PI3KI" in dn.upper():
        for k in ("AKT1", "AKT2", "MTOR", "RPS6KB1"):
            if k in k_idx:
                vec[k_idx[k]] = 1.0
    return vec


@torch.no_grad()
def fit_neural_hidden_projector(
    u_prog_fit: np.ndarray,
    emb_within_fit: np.ndarray,
    samp_res_fit: np.ndarray,
    fit_group_ids: np.ndarray,
    *,
    emb_rank: int = NEURAL_HIDDEN_EMB_RANK,
    res_rank: int = NEURAL_HIDDEN_RES_RANK,
    max_groups: int = 256,
) -> Dict[str, np.ndarray]:
    """Fit pure-FIT whitened neural hidden basis `[u_prog(64), SVD_64(emb_within), SVD_32(samp_res)]` (`160-D`)."""
    u_f = np.asarray(u_prog_fit, dtype=np.float32)
    e_f = np.asarray(emb_within_fit, dtype=np.float32)
    r_f = np.asarray(samp_res_fit, dtype=np.float32)
    gids = np.asarray(fit_group_ids, dtype=np.int64)

    e_mu = e_f.mean(axis=0).astype(np.float32)
    r_mu = r_f.mean(axis=0).astype(np.float32)
    q_e = min(int(emb_rank), e_f.shape[1], max(2, len(e_f) - 2))
    q_r = min(int(res_rank), r_f.shape[1], max(2, len(r_f) - 2))
    _, _, v_e = deterministic_svd_lowrank(torch.from_numpy(e_f - e_mu[None, :]), q=q_e, niter=4, seed=20262201)
    _, _, v_r = deterministic_svd_lowrank(torch.from_numpy(r_f - r_mu[None, :]), q=q_r, niter=4, seed=20262202)
    ve_np = v_e.numpy().astype(np.float32)
    vr_np = v_r.numpy().astype(np.float32)

    h_raw = np.hstack([u_f, (e_f - e_mu[None, :]) @ ve_np, (r_f - r_mu[None, :]) @ vr_np]).astype(np.float32)
    h_mu = h_raw.mean(axis=0).astype(np.float32)
    h_sd = np.maximum(h_raw.std(axis=0), 1e-5).astype(np.float32)
    h_z = ((h_raw - h_mu[None, :]) / h_sd[None, :]).astype(np.float32)

    g_means = np.zeros((max_groups, h_z.shape[1]), dtype=np.float32)
    g_has = np.zeros((max_groups,), dtype=bool)
    for g in np.unique(gids):
        gi = int(g)
        if 0 <= gi < max_groups:
            g_means[gi] = h_z[gids == gi].mean(axis=0).astype(np.float32)
            g_has[gi] = True

    h_anc = h_z.copy()
    for g in np.unique(gids):
        gi = int(g)
        if 0 <= gi < max_groups and g_has[gi]:
            h_anc[gids == gi] -= g_means[gi][None, :]

    return {
        "e_mu": e_mu,
        "r_mu": r_mu,
        "ve_proj": ve_np,
        "vr_proj": vr_np,
        "h_mu": h_mu,
        "h_sd": h_sd,
        "g_means": g_means,
        "g_has": g_has,
        "h_fit_anc": h_anc,
    }


def transform_neural_hidden(
    u_prog: np.ndarray,
    emb_within: np.ndarray,
    samp_res: np.ndarray,
    group_ids: np.ndarray,
    proj_state: Mapping[str, np.ndarray],
    *,
    independent_samples: bool = True,
) -> np.ndarray:
    """Transform frozen neural states into `160-D` anchored neural hidden coordinates (`B=1 == B=N` by default)."""
    u_x = np.asarray(u_prog, dtype=np.float32)
    e_x = np.asarray(emb_within, dtype=np.float32)
    r_x = np.asarray(samp_res, dtype=np.float32)
    gids = np.asarray(group_ids, dtype=np.int64)

    h_raw = np.hstack([
        u_x,
        (e_x - proj_state["e_mu"][None, :]) @ proj_state["ve_proj"],
        (r_x - proj_state["r_mu"][None, :]) @ proj_state["vr_proj"],
    ]).astype(np.float32)
    h_z = np.clip((h_raw - proj_state["h_mu"][None, :]) / np.maximum(proj_state["h_sd"][None, :], 1e-5), -8.0, 8.0)

    g_means = proj_state["g_means"]
    g_has = proj_state["g_has"]
    max_g = len(g_has)
    out = h_z.copy()
    known = np.array([(0 <= int(g) < max_g) and bool(g_has[int(g)]) for g in gids], dtype=bool)
    for i in np.flatnonzero(known).tolist():
        out[i] -= g_means[int(gids[i])]
    if (not independent_samples) and (~known).any() and len(h_z) >= 2:
        for ug in np.unique(gids[~known]).tolist():
            sel = (gids == int(ug)) & (~known)
            nu = int(sel.sum())
            if nu >= 2:
                w_eb = float(nu) / (float(nu) + 8.0)
                out[sel] -= w_eb * out[sel].mean(axis=0, keepdims=True)
    return out.astype(np.float32)


@torch.no_grad()
def solve_neural_hidden_loso_delta_w(
    h_fit_anc: np.ndarray,
    fit_studies: Sequence[Any],
    y_fit: np.ndarray,
    f0_fit: np.ndarray,
    fnew_fit: np.ndarray,
    d_shared_fit: np.ndarray,
    fit_mask: np.ndarray,
    scored_tiers: Sequence[str],
    scored_pids: np.ndarray,
    *,
    min_obs: int = 20,
    enable_s1_sibling: bool = True,
    extra_cl_h_anc: Optional[np.ndarray] = None,
    extra_cl_studies: Optional[Sequence[Any]] = None,
    extra_cl_y: Optional[np.ndarray] = None,
    extra_cl_fnew: Optional[np.ndarray] = None,
    extra_cl_d_shared: Optional[np.ndarray] = None,
    extra_cl_mask: Optional[np.ndarray] = None,
    cl_domain_weight: float = 0.45,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float, Dict[str, Any]]:
    """Held-out 31-study LOSO per-site readout fine-tuning `Delta W_s` on frozen neural hidden states."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smoke = os.environ.get("EXP_SMOKE") == "1"

    obs = np.asarray(fit_mask, dtype=bool)
    studies = np.asarray(fit_studies).astype(str)
    uniq_st = np.unique(studies)
    n_fit, n_sites = obs.shape
    d_feat = h_fit_anc.shape[1]

    is_s0 = np.array([str(t) == "S0" for t in scored_tiers], dtype=bool)
    is_s1 = np.array([str(t) == "S1" for t in scored_tiers], dtype=bool)

    h_st = np.asarray(h_fit_anc, dtype=np.float32).copy()
    for st in uniq_st:
        sel = studies == st
        if sel.sum() >= 2:
            h_st[sel] -= h_st[sel].mean(axis=0, keepdims=True)

    act_s0 = np.flatnonzero(is_s0 & (obs.sum(0) >= max(8, min_obs)))
    if smoke and len(act_s0) > 48:
        act_s0 = act_s0[:48]
    if len(act_s0) == 0:
        z_w = np.zeros((n_sites, d_feat), dtype=np.float32)
        z_g = np.zeros((n_sites,), dtype=np.float32)
        return z_w, z_g, 1.0, 1.0, {"n_active_s0": 0}

    cf_cols = act_s0[:: max(1, len(act_s0) // 1024)][:1024]
    m_cf = obs[:, cf_cols]
    y_cf_ws = np.where(m_cf, y_fit[:, cf_cols] - fnew_fit[:, cf_cols], 0.0).astype(np.float32)
    d_cf_ws = np.where(m_cf, d_shared_fit[:, cf_cols], 0.0).astype(np.float32)
    for st in uniq_st:
        sel = studies == st
        ms = m_cf[sel]
        cnt = np.maximum(ms.sum(0), 1)[None, :]
        y_cf_ws[sel] = np.where(ms, y_cf_ws[sel] - y_cf_ws[sel].sum(0) / cnt, 0.0)
        d_cf_ws[sel] = np.where(ms, d_cf_ws[sel] - d_cf_ws[sel].sum(0) / cnt, 0.0)

    x_t = torch.from_numpy(h_st).to(dev)
    st_rows = [torch.from_numpy(np.flatnonzero(studies == st)).to(dev) for st in uniq_st]
    eye_d = torch.eye(d_feat, device=dev, dtype=torch.float32)

    q_y = max(1, min(24, n_fit - 2, len(cf_cols)))
    u_y, s_y, v_y = deterministic_svd_lowrank(torch.from_numpy(y_cf_ws).to(dev), q=q_y, niter=3, seed=20262210)
    us_y = u_y * s_y[None, :]
    xtx = x_t.T @ x_t
    xty = x_t.T @ us_y
    uy_oof = torch.zeros_like(us_y)
    if len(uniq_st) >= 2:
        for r_idx in st_rows:
            if 0 < len(r_idx) < n_fit:
                xe = x_t.index_select(0, r_idx)
                ye = us_y.index_select(0, r_idx)
                w = torch.linalg.solve(xtx - xe.T @ xe + 250.0 * eye_d, xty - xe.T @ ye)
                uy_oof[r_idx] = xe @ w
    y_oof_np = (uy_oof @ v_y.T).cpu().numpy()
    if int(m_cf.sum()) >= 32 and len(uniq_st) >= 2:
        dv = d_cf_ws[m_cf] - d_cf_ws[m_cf].mean()
        yv = y_oof_np[m_cf] - y_oof_np[m_cf].mean()
        den = float(np.sqrt(np.sum(dv * dv) * np.sum(yv * yv)))
        eta_nn = float(np.clip(np.sum(dv * yv) / den, 0.12, 0.65)) if den > 1e-12 else 0.25
    else:
        eta_nn = 0.25

    def _rms_ws(arr_x: np.ndarray) -> float:
        ox = np.where(obs, arr_x, 0.0).astype(np.float32)
        for st_k in uniq_st:
            sk = studies == st_k
            mk = obs[sk]
            ox[sk] = np.where(mk, ox[sk] - ox[sk].sum(0) / np.maximum(mk.sum(0), 1)[None, :], 0.0)
        vv = ox[obs]
        return float(np.sqrt(np.mean(vv * vv))) if len(vv) else 1.0

    sig_y = _rms_ws(y_fit - fnew_fit)
    sig_dsh = max(_rms_ws(d_shared_fit), 1e-6)
    beta_dsh_oof = float(np.clip((max(eta_nn, 0.165) * sig_y) / sig_dsh, 0.20, 1.0))

    use_cl = (
        not smoke
        and extra_cl_h_anc is not None
        and extra_cl_studies is not None
        and extra_cl_y is not None
        and extra_cl_fnew is not None
        and extra_cl_d_shared is not None
        and extra_cl_mask is not None
        and len(extra_cl_h_anc) >= 8
    )
    eff_cl_weight = float(max(cl_domain_weight, 0.05))
    if use_cl:
        cl_st = np.asarray(extra_cl_studies).astype(str)
        uniq_cl_st = np.unique(cl_st)
        m_cl = np.asarray(extra_cl_mask, dtype=bool).copy()
        m_cl[:, ~is_s0] = False
        h_cl = np.asarray(extra_cl_h_anc, dtype=np.float32).copy()
        for s_c in uniq_cl_st:
            sel_c = cl_st == s_c
            if sel_c.sum() >= 2:
                h_cl[sel_c] -= h_cl[sel_c].mean(0, keepdims=True)
        n_obs_tot = obs.sum(0).astype(np.float32) + eff_cl_weight * m_cl.sum(0).astype(np.float32)
        cand_s0 = np.flatnonzero(is_s0 & (n_obs_tot >= min_obs))
    else:
        m_cl = None
        h_cl = None
        cl_st = None
        uniq_cl_st = np.array([], dtype=str)
        cand_s0 = act_s0

    if smoke and len(cand_s0) > 48:
        cand_s0 = cand_s0[:48]

    t_fit = np.where(
        obs[:, cand_s0],
        (y_fit[:, cand_s0] - fnew_fit[:, cand_s0]) - beta_dsh_oof * d_shared_fit[:, cand_s0],
        0.0,
    ).astype(np.float32)
    for st in uniq_st:
        sel = studies == st
        ms = obs[sel][:, cand_s0]
        cnt = np.maximum(ms.sum(0), 1)[None, :]
        t_fit[sel] = np.where(ms, t_fit[sel] - t_fit[sel].sum(0) / cnt, 0.0)

    if use_cl and m_cl is not None and h_cl is not None and cl_st is not None:
        sqrt_w = math.sqrt(eff_cl_weight)
        m_cl_c = m_cl[:, cand_s0]
        t_cl = np.where(
            m_cl_c,
            (extra_cl_y[:, cand_s0] - extra_cl_fnew[:, cand_s0]) - beta_dsh_oof * extra_cl_d_shared[:, cand_s0],
            0.0,
        ).astype(np.float32)
        for s_c in uniq_cl_st:
            sel_c = cl_st == s_c
            msc = m_cl_c[sel_c]
            t_cl[sel_c] = np.where(msc, t_cl[sel_c] - t_cl[sel_c].sum(0) / np.maximum(msc.sum(0), 1)[None, :], 0.0)
        x_all_np = np.vstack([h_st, h_cl * sqrt_w]).astype(np.float32)
        t_all_np = np.vstack([t_fit, t_cl * sqrt_w]).astype(np.float32)
        m_all_np = np.vstack([obs[:, cand_s0], m_cl_c])
        st_all = np.concatenate([studies, np.array([f"__CL__{s}" for s in cl_st])])
    else:
        m_cl_c = None
        x_all_np = h_st
        t_all_np = t_fit
        m_all_np = obs[:, cand_s0]
        st_all = studies

    uniq_all_st = np.unique(st_all)
    x_all_t = torch.from_numpy(x_all_np).to(dev)
    xx_all_t = (x_all_t[:, :, None] * x_all_t[:, None, :]).reshape(len(x_all_np), -1)
    all_rows = [torch.from_numpy(np.flatnonzero(st_all == s)).to(dev) for s in uniq_all_st]
    fit_row_len = n_fit
    eye_b = torch.eye(d_feat, device=dev, dtype=torch.float32)[None, :, :]

    lam_grid = (250.0,) if smoke else (120.0, 280.0, 600.0)
    n_cand = len(cand_s0)
    loso_fit_preds = torch.zeros((len(lam_grid), n_fit, n_cand), device=dev, dtype=torch.float32)
    w_full_grid = np.zeros((len(lam_grid), n_cand, d_feat), dtype=np.float32)

    chunk_sz = 256 if dev.type == "cpu" else 512
    for c0 in range(0, n_cand, chunk_sz):
        c1 = min(c0 + chunk_sz, n_cand)
        mc = torch.from_numpy(m_all_np[:, c0:c1].astype(np.float32)).to(dev)
        tc = torch.from_numpy(t_all_np[:, c0:c1]).to(dev)
        ge_l, be_l = [], []
        for r_idx in all_rows:
            mf = mc.index_select(0, r_idx)
            xf = x_all_t.index_select(0, r_idx)
            xxf = xx_all_t.index_select(0, r_idx)
            ge_l.append((mf.T @ xxf).reshape(-1, d_feat, d_feat))
            be_l.append((mf * tc.index_select(0, r_idx)).T @ xf)
        tg, tb = sum(ge_l), sum(be_l)

        if len(uniq_st) >= 2:
            for e_i, s_name in enumerate(uniq_all_st.tolist()):
                if str(s_name).startswith("__CL__"):
                    continue
                r_idx = all_rows[e_i]
                if 0 < len(r_idx) < len(x_all_np):
                    g_tr = 0.5 * ((tg - ge_l[e_i]) + (tg - ge_l[e_i]).transpose(-1, -2))
                    rhs = (tb - be_l[e_i]).unsqueeze(-1)
                    xe = x_t.index_select(0, r_idx)
                    for li, lv in enumerate(lam_grid):
                        a_m = g_tr + lv * eye_b
                        ch, inf = torch.linalg.cholesky_ex(a_m)
                        w_s = (
                            torch.linalg.solve(a_m + 1e-2 * eye_b, rhs).squeeze(-1)
                            if bool((inf != 0).any().item())
                            else torch.cholesky_solve(rhs, ch).squeeze(-1)
                        )
                        loso_fit_preds[li, r_idx, c0:c1] = xe @ w_s.T
        else:
            ev = torch.arange(0, fit_row_len, 2, device=dev)
            od = torch.arange(1, fit_row_len, 2, device=dev)
            for tr_i, va_i in ((ev, od), (od, ev)):
                if len(tr_i) > 0 and len(va_i) > 0:
                    mf = mc.index_select(0, tr_i)
                    g_tr = (mf.T @ xx_all_t.index_select(0, tr_i)).reshape(-1, d_feat, d_feat)
                    g_tr = 0.5 * (g_tr + g_tr.transpose(-1, -2))
                    rhs = ((mf * tc.index_select(0, tr_i)).T @ x_all_t.index_select(0, tr_i)).unsqueeze(-1)
                    xe = x_t.index_select(0, va_i)
                    for li, lv in enumerate(lam_grid):
                        w_s = torch.linalg.solve(g_tr + lv * eye_b, rhs).squeeze(-1)
                        loso_fit_preds[li, va_i, c0:c1] = xe @ w_s.T

        g_all = 0.5 * (tg + tg.transpose(-1, -2))
        for li, lv in enumerate(lam_grid):
            a_all = g_all + lv * eye_b
            ch_a, inf_a = torch.linalg.cholesky_ex(a_all)
            w_a = (
                torch.linalg.solve(a_all + 1e-2 * eye_b, tb.unsqueeze(-1)).squeeze(-1)
                if bool((inf_a != 0).any().item())
                else torch.cholesky_solve(tb.unsqueeze(-1), ch_a).squeeze(-1)
            )
            w_full_grid[li, c0:c1] = w_a.detach().cpu().numpy().astype(np.float32)

    obs_cand_fit = obs[:, cand_s0]
    fit_has_obs = obs_cand_fit.sum(axis=0) > 0
    mf_fit_t = torch.from_numpy(obs_cand_fit.astype(np.float32)).to(dev)
    yt_fit_t = torch.from_numpy(t_fit).to(dev)
    vy_t = (yt_fit_t * yt_fit_t).sum(0)

    best_lam_i = 0
    best_mean_r = -1e9
    rs_by_lam: List[np.ndarray] = []
    p_centered_by_lam: List[np.ndarray] = []
    for li in range(len(lam_grid)):
        p = loso_fit_preds[li] * mf_fit_t
        for r_idx in st_rows:
            if len(r_idx) > 0:
                ms = mf_fit_t.index_select(0, r_idx)
                ps = p.index_select(0, r_idx)
                p[r_idx] = torch.where(ms > 0, ps - ps.sum(0, keepdim=True) / ms.sum(0, keepdim=True).clamp_min(1.0), 0.0)
        vp = (p * p).sum(0)
        r_vec = torch.where((vy_t * vp) > 1e-12, (yt_fit_t * p).sum(0) / (vy_t * vp).clamp_min(1e-12).sqrt(), torch.zeros_like(vy_t))
        r_np = r_vec.detach().cpu().numpy()
        rs_by_lam.append(r_np)
        p_centered_by_lam.append(p.detach().cpu().numpy())
        r_eval = r_np[fit_has_obs] if bool(fit_has_obs.any()) else r_np
        sc_v = float(np.mean(r_eval)) + 0.02 * float(np.mean(r_eval > 0))
        if sc_v > best_mean_r:
            best_mean_r = sc_v
            best_lam_i = li

    r_loso_s = rs_by_lam[best_lam_i]
    p_loso_best = p_centered_by_lam[best_lam_i]
    w_raw_best = w_full_grid[best_lam_i]
    n_obs_cand = (
        obs_cand_fit.sum(axis=0).astype(np.float32)
        + (eff_cl_weight * m_cl_c.sum(axis=0).astype(np.float32) if m_cl_c is not None else 0.0)
    )

    best_tau_obs = 40.0
    best_r0 = 0.08
    best_eb_mse = float("inf")
    yv_flat = t_fit[obs_cand_fit].astype(np.float64)
    for tau_c in (20.0, 45.0, 90.0, 160.0):
        w_n = n_obs_cand / (n_obs_cand + tau_c)
        for r0_c in (0.04, 0.08, 0.14):
            w_r = np.clip(r_loso_s / r0_c, 0.0, 1.0)
            shrink_s = (w_n * w_r)[None, :]
            pv_flat = (p_loso_best * shrink_s)[obs_cand_fit].astype(np.float64)
            mse_c = float(np.mean((yv_flat - pv_flat) ** 2))
            if mse_c < best_eb_mse:
                best_eb_mse = mse_c
                best_tau_obs = tau_c
                best_r0 = r0_c

    shrink_vec_s0 = ((n_obs_cand / (n_obs_cand + best_tau_obs)) * np.clip(r_loso_s / best_r0, 0.0, 1.0)).astype(np.float32)
    w_shrunk_cand = w_raw_best * shrink_vec_s0[:, None]

    delta_w_full = np.zeros((n_sites, d_feat), dtype=np.float32)
    delta_w_full[cand_s0] = w_shrunk_cand
    delta_w_full[~is_s0] = 0.0

    n_s1_borrowed = 0
    beta_sib = 0.0
    tau_sib = 2.0
    act_s0_global = cand_s0[shrink_vec_s0 > 0.0]
    p_to_s0_locs: Dict[int, List[int]] = {}
    cand_col_to_loc = {int(c): i for i, c in enumerate(cand_s0.tolist())}
    for c_g in act_s0_global.tolist():
        p_to_s0_locs.setdefault(int(scored_pids[c_g]), []).append(cand_col_to_loc[int(c_g)])

    if enable_s1_sibling and not smoke and len(p_to_s0_locs) >= 2:
        p_shrunk_loso = p_loso_best * shrink_vec_s0[None, :]
        sib_oof = np.zeros_like(p_shrunk_loso)
        sib_cnt = np.zeros((n_cand,), dtype=np.float32)
        has_sib_loc = np.zeros((n_cand,), dtype=bool)
        for _, locs in p_to_s0_locs.items():
            if len(locs) < 2:
                continue
            tot_p = p_shrunk_loso[:, locs].sum(axis=1, keepdims=True)
            mp1 = float(len(locs) - 1)
            for li_loc in locs:
                sib_oof[:, li_loc] = (tot_p[:, 0] - p_shrunk_loso[:, li_loc]) / mp1
                sib_cnt[li_loc] = mp1
                has_sib_loc[li_loc] = True
        m_sib_eval = obs_cand_fit & has_sib_loc[None, :]
        if int(m_sib_eval.sum()) >= 32:
            ys_v = t_fit[m_sib_eval].astype(np.float64)
            ps_v = sib_oof[m_sib_eval].astype(np.float64)
            ms_v = np.broadcast_to(sib_cnt[None, :], obs_cand_fit.shape)[m_sib_eval].astype(np.float64)
            best_s_mse = float("inf")
            for tc_s in (0.5, 1.0, 2.0, 4.0):
                xs = ps_v * (ms_v / (ms_v + tc_s))
                den_x = float(np.dot(xs, xs))
                if den_x > 1e-12:
                    bc = float(np.clip(np.dot(xs, ys_v) / den_x, 0.0, 1.0))
                    mse_s = float(np.mean((ys_v - bc * xs) ** 2))
                    if mse_s < best_s_mse:
                        best_s_mse = mse_s
                        beta_sib = bc
                        tau_sib = tc_s
            if beta_sib > 0.0:
                p_to_s0_globals: Dict[int, List[int]] = {}
                for c_g in act_s0_global.tolist():
                    p_to_s0_globals.setdefault(int(scored_pids[c_g]), []).append(int(c_g))
                for s1_c in np.flatnonzero(is_s1).tolist():
                    sibs = p_to_s0_globals.get(int(scored_pids[s1_c]))
                    if sibs:
                        mp = float(len(sibs))
                        b_eff = beta_sib * (mp / (mp + tau_sib))
                        delta_w_full[s1_c] = (b_eff * delta_w_full[sibs].mean(axis=0)).astype(np.float32)
                        n_s1_borrowed += 1

    is_s2 = ~(is_s0 | is_s1)
    delta_w_full[is_s2] = 0.0
    gate_vec = (np.max(np.abs(delta_w_full), axis=1) > 0.0).astype(np.float32)

    p_dw_loso = p_loso_best * shrink_vec_s0[None, :]
    if int(obs_cand_fit.sum()) >= 32:
        tf_v = t_fit[obs_cand_fit].astype(np.float64)
        pd_v = p_dw_loso[obs_cand_fit].astype(np.float64)
        ta = tf_v - tf_v.mean()
        pa = pd_v - pd_v.mean()
        den_p = float(np.sqrt(np.sum(ta * ta) * np.sum(pa * pa)))
        r_dw_loso = float(np.sum(ta * pa) / den_p) if den_p > 1e-12 else 0.0
        den_dw = float(np.dot(pd_v, pd_v))
        gamma_dw_ols = float(np.dot(tf_v, pd_v) / den_dw) if den_dw > 1e-12 else 1.0
        gamma_dw = round(float(np.clip(gamma_dw_ols, 0.50, 1.0)), 5) if r_dw_loso > 0 else 0.50
    else:
        r_dw_loso = 0.0
        gamma_dw = 1.0

    gamma_dsh = round(float(np.clip(beta_dsh_oof, 0.25, 1.0)), 5)
    r_loso_fit_eval = r_loso_s[fit_has_obs] if bool(fit_has_obs.any()) else r_loso_s

    diag = {
        "eta_nn_oof": round(float(eta_nn), 5),
        "beta_dsh_oof": round(float(beta_dsh_oof), 5),
        "selected_lambda": float(lam_grid[best_lam_i]),
        "selected_tau_obs": float(best_tau_obs),
        "selected_r0_gate": float(best_r0),
        "n_cand_s0_sites": int(n_cand),
        "n_active_shrunk_s0_sites": int((shrink_vec_s0 > 0).sum()),
        "fit_loso_mean_site_pcc": round(float(np.mean(r_loso_fit_eval)), 5),
        "fit_loso_pooled_pcc": round(float(r_dw_loso), 5),
        "n_s1_sibling_borrowed": int(n_s1_borrowed),
        "sib_beta": round(float(beta_sib), 5),
        "sib_tau": float(tau_sib),
        "gamma_nn_dsh": float(gamma_dsh),
        "gamma_nn_dw": float(gamma_dw),
        "s2_weight_max_abs": float(np.max(np.abs(delta_w_full[is_s2]))) if is_s2.any() else 0.0,
        "_cand_s0": cand_s0,
        "_p_dw_loso": p_dw_loso.astype(np.float32),
    }
    return delta_w_full, gate_vec, float(gamma_dsh), float(gamma_dw), diag


# ==============================================================================
# PARALLEL 404 NAMED KINASE + 18 MAJOR PHOSPHATASE BYPASS OUTPUT HEAD
# ==============================================================================
ENZYME_HGNC_MAP_PATH = Path(__file__).resolve().parent / "kinase_hgnc_reference.tsv"


def load_enzyme_hgnc_map(map_path: Optional[Path] = None) -> Dict[str, str]:
    """Load canonical `enzyme_name -> HGNC gene symbol` mapping committed in `kinase_hgnc_reference.tsv`."""
    import csv as _csv
    p = Path(map_path) if map_path is not None else ENZYME_HGNC_MAP_PATH
    out: Dict[str, str] = {}
    if not p.is_file():
        raise FileNotFoundError(f"Missing committed enzyme HGNC alias table: {p}")
    with p.open("r", encoding="utf-8") as fh:
        for row in _csv.DictReader(fh, delimiter="\t"):
            raw_nm = str((row.get("enzyme_name") or row.get("enzyme_422_name") or "")).strip()
            hg_nm = str(row.get("hgnc_symbol", "")).strip().upper()
            if raw_nm and hg_nm:
                out[raw_nm] = hg_nm
                out[raw_nm.upper()] = hg_nm
    return out


def resolve_enzyme_to_hgnc(ename: str, hgnc_map: Mapping[str, str]) -> Tuple[str, bool]:
    """Resolve an enzyme channel name to its canonical HGNC symbol, returning `(hgnc_symbol, found_in_table)`."""
    s = str(ename).strip()
    if s in hgnc_map:
        return hgnc_map[s], True
    if s.upper() in hgnc_map:
        return hgnc_map[s.upper()], True
    return s.upper(), False


def build_named_enzyme_vocab_and_substrate_matrix(
    kinases_404: Sequence[str],
    scored_site_keys: Sequence[str],
    scored_tiers: Sequence[str],
    kin_edges_map: Mapping[str, Sequence[int]],
    axis_keys_33k: Sequence[str],
    acc_to_gene: Mapping[str, str],
    *,
    hgnc_map_path: Optional[Path] = None,
) -> Tuple[List[str], np.ndarray]:
    """Build `422`-enzyme vocabulary (`404` named kinases + `18` major phosphatases) and signed substrate matrix `[422, S_scored]`.

    Maps every enzyme channel through `kinase_hgnc_reference.tsv` to its canonical HGNC gene symbol before
    querying `kin_edges_map` and `PHOSPHATASE_SUBSTRATE_GENES`, logging any unmapped enzyme explicitly.
    Strictly uses `S0` sites only (`0` S1/S2 site leakage in supervision target construction).
    """
    hgnc_map = load_enzyme_hgnc_map(hgnc_map_path)
    enzyme_names = [str(k).strip() for k in kinases_404]
    existing_up = {k.upper() for k in enzyme_names}
    for ph in MAJOR_PHOSPHATASES_18:
        if ph.upper() not in existing_up:
            enzyme_names.append(ph)
            existing_up.add(ph.upper())

    n_enz = len(enzyme_names)
    n_sc = len(scored_site_keys)
    scored_s0_lookup = {
        str(sk): i for i, (sk, tr) in enumerate(zip(scored_site_keys, scored_tiers)) if str(tr) == "S0"
    }
    gene_to_s0_sites: Dict[str, List[int]] = {}
    for sk, idx_i in scored_s0_lookup.items():
        acc = sk.split(":", 1)[0]
        gn = acc_to_gene.get(acc)
        if gn:
            gene_to_s0_sites.setdefault(gn.upper(), []).append(idx_i)

    kin_edges_up: Dict[str, Sequence[int]] = {str(k).strip().upper(): v for k, v in kin_edges_map.items()}
    sub_mat = np.zeros((n_enz, n_sc), dtype=np.float32)
    unmapped_table: List[str] = []

    for ei, ename in enumerate(enzyme_names):
        e_up = ename.upper()
        hgnc, in_tbl = resolve_enzyme_to_hgnc(ename, hgnc_map)
        if not in_tbl:
            unmapped_table.append(f"{ei}:{ename}")

        # 1. Known kinase-substrate edges (+1), resolved via canonical HGNC symbol first
        raw_edges = kin_edges_up.get(hgnc)
        if raw_edges is None:
            raw_edges = kin_edges_map.get(ename, kin_edges_up.get(e_up, []))
        if raw_edges is not None and len(raw_edges) > 0:
            hits = []
            for c_ax in raw_edges:
                ci = int(c_ax)
                if 0 <= ci < len(axis_keys_33k):
                    si = scored_s0_lookup.get(str(axis_keys_33k[ci]))
                    if si is not None:
                        hits.append(si)
            if hits and e_up.endswith("_TYR"):
                hits_y = [si for si in hits if ":Y" in str(scored_site_keys[si])]
                if hits_y:
                    hits = hits_y
            if hits:
                hits = sorted(set(hits))
                w = 1.0 / math.sqrt(float(len(hits)))
                for si in hits:
                    sub_mat[ei, si] = w

        # 2. Known phosphatase dephosphorylation targets (-1 polarity)
        ph_key = hgnc if hgnc in PHOSPHATASE_SUBSTRATE_GENES else (e_up if e_up in PHOSPHATASE_SUBSTRATE_GENES else "")
        if ph_key:
            ph_hits: List[int] = []
            for g_sub in PHOSPHATASE_SUBSTRATE_GENES[ph_key]:
                ph_hits.extend(gene_to_s0_sites.get(g_sub.upper(), [])[:6])
            ph_hits = sorted(set(ph_hits))
            if ph_hits:
                w_p = -1.0 / math.sqrt(float(len(ph_hits)))
                for si in ph_hits:
                    sub_mat[ei, si] = w_p

    if unmapped_table:
        for item in unmapped_table:
            print(f"[EnzymeBypass] UNMAPPED_IN_HGNC_TABLE: {item}", flush=True)
    return enzyme_names, sub_mat


def fit_named_enzyme_bypass_head(
    h_fit_anc: np.ndarray,
    fit_rna: np.ndarray,
    rna_gene_keys: Sequence[str],
    fit_studies: Sequence[Any],
    y_fit: np.ndarray,
    fnew_fit: np.ndarray,
    fit_mask: np.ndarray,
    enzyme_names: Sequence[str],
    signed_sub_mat: np.ndarray,
    *,
    cl_h_anc: Optional[np.ndarray] = None,
    cl_rna: Optional[np.ndarray] = None,
    cl_y: Optional[np.ndarray] = None,
    cl_fnew: Optional[np.ndarray] = None,
    cl_mask: Optional[np.ndarray] = None,
    cl_studies: Optional[Sequence[Any]] = None,
    sc_ko_h_anc: Optional[np.ndarray] = None,
    sc_ko_rna: Optional[np.ndarray] = None,
    sc_ko_cond_ids: Optional[np.ndarray] = None,
    sc_ko_donor_ids: Optional[np.ndarray] = None,
    sc_ko_is_ntc: Optional[np.ndarray] = None,
    sc_cond_vocab: Optional[Sequence[str]] = None,
    hgnc_map_path: Optional[Path] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Fit parallel Named Kinase/Phosphatase Bypass Output Head on frozen neural hidden states + catalytic RNA.

    Maps every enzyme channel through `kinase_hgnc_reference.tsv` before querying `rna_gene_keys` and KO targets,
    and explicitly logs any enzyme that fails to match `rna_gene_keys` or remains zero (never silently zeroing).
    Zero gradient back into the backbone (`U(x)` and site tower remain 100% untouched).
    """
    n_enz = len(enzyme_names)
    hgnc_map = load_enzyme_hgnc_map(hgnc_map_path)
    g_lookup = {str(g).strip().upper(): j for j, g in enumerate(rna_gene_keys)}

    mapped_hgncs: List[str] = []
    enz_rna_cols = np.full((n_enz,), -1, dtype=np.int64)
    unmatched_rna_list: List[str] = []
    for ei, ename in enumerate(enzyme_names):
        hgnc, in_tbl = resolve_enzyme_to_hgnc(ename, hgnc_map)
        mapped_hgncs.append(hgnc)
        col = g_lookup.get(hgnc, g_lookup.get(str(ename).strip().upper(), -1))
        enz_rna_cols[ei] = int(col)
        if col < 0:
            unmatched_rna_list.append(f"idx={ei}:{ename}->hgnc={hgnc}(in_table={in_tbl})")
            print(f"[EnzymeBypass] UNMATCHED_RNA_COL idx={ei} enzyme={ename} hgnc={hgnc} in_table={in_tbl}", flush=True)

    n_s0_sub_matched = int((np.abs(signed_sub_mat).sum(axis=1) > 0).sum())
    print(
        f"[EnzymeBypass] HGNC mapping check: rna_matched={int((enz_rna_cols >= 0).sum())}/{n_enz} "
        f"(unmatched={len(unmatched_rna_list)}), s0_substrate_matched={n_s0_sub_matched}/{n_enz}",
        flush=True,
    )

    def _extract_enz_rna(r_mat: np.ndarray) -> np.ndarray:
        out = np.zeros((len(r_mat), n_enz), dtype=np.float32)
        valid = enz_rna_cols >= 0
        raw_ez = np.nan_to_num(r_mat[:, enz_rna_cols[valid]].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        out[:, valid] = raw_ez
        return np.clip(out, -6.0, 6.0)

    def _compute_footprint_targets(y_m: np.ndarray, fn_m: np.ndarray, m_m: np.ndarray, ez_rna: np.ndarray, studies_arr: Optional[np.ndarray] = None) -> np.ndarray:
        resid = np.where(m_m, y_m - fn_m, 0.0).astype(np.float32)
        if studies_arr is not None:
            st_s = np.asarray(studies_arr).astype(str)
            for st in np.unique(st_s):
                sel = st_s == st
                ms = m_m[sel]
                resid[sel] = np.where(ms, resid[sel] - resid[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)
        # Empirical-Bayes shrunken substrate footprint + catalytic transcript prior when <3 substrates measured
        num = resid @ signed_sub_mat.T
        cnt = m_m.astype(np.float32) @ (np.abs(signed_sub_mat) > 0).astype(np.float32).T
        w_sub = cnt / (cnt + 3.0)
        obs_f = cnt > 0
        foot = np.where(obs_f, num / np.sqrt(np.maximum(cnt, 1.0)), 0.0)
        n_obs_f = obs_f.sum(axis=0, keepdims=True).astype(np.float64)
        mu_f = np.where(n_obs_f > 0, np.where(obs_f, foot, 0.0).sum(axis=0, keepdims=True) / np.maximum(n_obs_f, 1.0), 0.0)
        var_f = np.where(
            n_obs_f > 1,
            np.where(obs_f, (foot - mu_f) ** 2, 0.0).sum(axis=0, keepdims=True) / np.maximum(n_obs_f, 1.0),
            0.0,
        )
        sd_f = np.maximum(np.sqrt(var_f), 1e-4).astype(np.float32)
        foot_z = np.where(obs_f, foot / sd_f, 0.0)
        return (w_sub * foot_z + (1.0 - w_sub) * 0.45 * ez_rna).astype(np.float32)

    ez_fit = _extract_enz_rna(fit_rna)
    t_fit_enz = _compute_footprint_targets(y_fit, fnew_fit, fit_mask, ez_fit, fit_studies)

    x_list = [np.asarray(h_fit_anc, dtype=np.float32)]
    ez_list = [ez_fit]
    t_list = [t_fit_enz]

    if cl_h_anc is not None and cl_rna is not None and cl_y is not None and cl_fnew is not None and cl_mask is not None and len(cl_h_anc) >= 8:
        ez_cl = _extract_enz_rna(cl_rna)
        cl_st_use = np.asarray(cl_studies) if cl_studies is not None else np.zeros((len(cl_y),), dtype=np.int64)
        t_cl_enz = _compute_footprint_targets(cl_y, cl_fnew, cl_mask, ez_cl, cl_st_use)
        x_list.append(np.asarray(cl_h_anc, dtype=np.float32) * 0.7)
        ez_list.append(ez_cl * 0.7)
        t_list.append(t_cl_enz * 0.7)

    # Incorporate T-cell CRISPR PerturbedGene KO vs NTC contrast supervision (`E_g(KO_g) - E_g(NTC) = -1.25`)
    n_ko_supervised_pairs = 0
    sym_to_eidxs: Dict[str, List[int]] = {}
    for ei, (ename, hgnc) in enumerate(zip(enzyme_names, mapped_hgncs)):
        sym_to_eidxs.setdefault(hgnc, []).append(ei)
        raw_u = str(ename).strip().upper()
        if raw_u != hgnc and ei not in sym_to_eidxs.get(raw_u, ()):
            sym_to_eidxs.setdefault(raw_u, []).append(ei)

    ko_dx_rows: List[np.ndarray] = []
    ko_dez_rows: List[float] = []
    ko_eidx_rows: List[int] = []
    if (
        sc_ko_h_anc is not None
        and sc_ko_rna is not None
        and sc_ko_cond_ids is not None
        and sc_ko_donor_ids is not None
        and sc_ko_is_ntc is not None
        and sc_cond_vocab is not None
    ):
        ez_sc = _extract_enz_rna(sc_ko_rna)
        vocab_l = list(sc_cond_vocab)
        for d_id in np.unique(sc_ko_donor_ids):
            ntc_sel = (sc_ko_donor_ids == d_id) & sc_ko_is_ntc
            if int(ntc_sel.sum()) < 1:
                continue
            h_ntc = sc_ko_h_anc[ntc_sel].mean(axis=0)
            ez_ntc = ez_sc[ntc_sel].mean(axis=0)
            ko_sel = (sc_ko_donor_ids == d_id) & (~sc_ko_is_ntc)
            for c_id in np.unique(sc_ko_cond_ids[ko_sel]):
                ci = int(c_id)
                if 0 <= ci < len(vocab_l):
                    g_sym = str(vocab_l[ci]).strip().upper()
                    matched_eis = sym_to_eidxs.get(g_sym, [])
                    if matched_eis:
                        rows_k = ko_sel & (sc_ko_cond_ids == ci)
                        dx_vec = (sc_ko_h_anc[rows_k].mean(axis=0) - h_ntc).astype(np.float32)
                        for ei in matched_eis:
                            ko_dx_rows.append(dx_vec)
                            ko_dez_rows.append(float(ez_sc[rows_k, ei].mean() - ez_ntc[ei]))
                            ko_eidx_rows.append(int(ei))
                            n_ko_supervised_pairs += 1

    x_all = np.vstack(x_list).astype(np.float32)
    ez_all = np.vstack(ez_list).astype(np.float32)
    t_all = np.vstack(t_list).astype(np.float32)

    # Solve shared hidden -> 422 enzyme ridge + self catalytic transcript weight `w_self >= 0`
    d_h = x_all.shape[1]
    eye_h = np.eye(d_h, dtype=np.float32)
    w_self = np.full((n_enz,), 0.30, dtype=np.float32)
    resid_t = t_all - ez_all * w_self[None, :]
    xtx = x_all.T @ x_all + 180.0 * eye_h
    xty = x_all.T @ resid_t

    w_enz_h = np.linalg.solve(xtx, xty).T.astype(np.float32)  # [422, d_h]
    if ko_dx_rows:
        w_ko = 6.0
        ko_by_ei: Dict[int, List[Tuple[np.ndarray, float]]] = {}
        for dx_v, dez_v, ei in zip(ko_dx_rows, ko_dez_rows, ko_eidx_rows):
            ko_by_ei.setdefault(int(ei), []).append((dx_v, float(dez_v)))
        for ei, pairs in ko_by_ei.items():
            # Exact weighted-ridge normal equation per KO'd enzyme: (X^T X + w_ko * sum dx dx^T) w = X^T y + w_ko * sum dx * targ_ko
            a_ei = xtx.copy()
            b_ei = xty[:, ei].copy()
            for dx_v, dez_v in pairs:
                targ_ko = -1.25 - float(w_self[ei]) * dez_v
                a_ei += w_ko * np.outer(dx_v, dx_v)
                b_ei += w_ko * dx_v * targ_ko
            w_enz_h[ei] = np.linalg.solve(a_ei, b_ei).astype(np.float32)

    zero_weight_enzymes: List[str] = []
    for ei, (ename, hgnc) in enumerate(zip(enzyme_names, mapped_hgncs)):
        if enz_rna_cols[ei] < 0 and float(np.max(np.abs(w_enz_h[ei]))) <= 1e-12:
            zero_weight_enzymes.append(f"idx={ei}:{ename}->{hgnc}")
            print(f"[EnzymeBypass] DEAD_ZERO_ENZYME idx={ei} enzyme={ename} hgnc={hgnc}", flush=True)

    # Verify KO contrast direction accuracy on matched T-cell KO pairs
    ko_neg_hits = 0
    for dx_v, dez_v, ei in zip(ko_dx_rows, ko_dez_rows, ko_eidx_rows):
        pred_de = float(np.dot(w_enz_h[ei], dx_v) + w_self[ei] * dez_v)
        if pred_de < 0.0:
            ko_neg_hits += 1

    state = {
        "enzyme_names": np.asarray(enzyme_names, dtype="<U32"),
        "enz_hgnc_symbols": np.asarray(mapped_hgncs, dtype="<U32"),
        "enz_rna_cols": enz_rna_cols,
        "w_enz_hidden": w_enz_h,
        "w_enz_self_rna": w_self,
    }
    diag = {
        "n_total_enzymes": int(n_enz),
        "n_kinases_404": 404,
        "n_major_phosphatases": int(n_enz - 404),
        "n_rna_matched_enzymes": int((enz_rna_cols >= 0).sum()),
        "unmatched_rna_enzymes": unmatched_rna_list,
        "zero_weight_enzymes": zero_weight_enzymes,
        "n_enzymes_with_measured_s0_substrates": n_s0_sub_matched,
        "n_tcell_ko_enzyme_donor_pairs": int(n_ko_supervised_pairs),
        "tcell_ko_negative_shift_frac": round(float(ko_neg_hits) / max(n_ko_supervised_pairs, 1), 4),
    }
    return state, diag


def predict_named_enzyme_bypass(
    h_anc: np.ndarray,
    rna_z: np.ndarray,
    bypass_state: Mapping[str, np.ndarray],
) -> np.ndarray:
    """Predict `[B, 422]` named kinase + major phosphatase activity scores (`E[:, :404]` = `KINASES_404`)."""
    cols = bypass_state["enz_rna_cols"]
    n_enz = len(cols)
    ez = np.zeros((len(rna_z), n_enz), dtype=np.float32)
    valid = cols >= 0
    raw_ez = np.nan_to_num(rna_z[:, cols[valid]].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    ez[:, valid] = np.clip(raw_ez, -6.0, 6.0)
    pred = np.asarray(h_anc, dtype=np.float32) @ bypass_state["w_enz_hidden"].T + ez * bypass_state["w_enz_self_rna"][None, :]
    return pred.astype(np.float32)


# ==============================================================================
# STANDALONE FORWARD DRUG-PERTURBATION HEAD ON FROZEN BACKBONE
# ==============================================================================
class ForwardDrugPerturbationHead(nn.Module):
    """Standalone Forward Drug-Perturbation Head on Top of a 100% Frozen Backbone.

    Predicts acute drug-induced phospho shift `Delta D_drug` from:
      - Frozen untreated cell state `[U_steady(X_ctl) (64), c_lineage(X_ctl) (256)]`;
      - Forward drug target-enzyme inhibition vector `k_drug [B, K_enz]` + `log_dose [B, 1]` + `log_time [B, 1]`;
      - Optional acute transcriptional contrast `Delta Z_acute(X_trt - X_ctl) [B, 28]` + `has_post_rna [B, 1]`.
    """

    def __init__(
        self,
        n_kinases: int,
        n_scored_sites: int,
        program_dim: int = 64,
        lineage_dim: int = 256,
        acute_rna_dim: int = 28,
        hidden_dim: int = 192,
        *,
        zero_baseline: bool = False,
        ablate_prior_injection: bool = False,
    ):
        super().__init__()
        self.n_kinases = int(n_kinases)
        self.n_scored_sites = int(n_scored_sites)
        self.program_dim = int(program_dim)
        self.lineage_dim = int(lineage_dim)
        self.acute_rna_dim = int(acute_rna_dim)
        self.zero_baseline = bool(zero_baseline)
        self.ablate_prior_injection = bool(ablate_prior_injection)

        self.register_buffer("kin_to_site_mask", torch.zeros((self.n_kinases, self.n_scored_sites), dtype=torch.float32))
        in_dim = self.program_dim + self.lineage_dim + self.n_kinases + 2 + self.acute_rna_dim + 1
        self.in_norm = nn.LayerNorm(in_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.du_head = nn.Linear(hidden_dim, self.program_dim)
        self.kin_context_gate = nn.Linear(self.program_dim + self.lineage_dim, self.n_kinases)
        self.raw_direct_kin_amp = nn.Parameter(torch.full((self.n_kinases,), -1.0, dtype=torch.float32))
        self.raw_dose_slope = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        nn.init.normal_(self.du_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.du_head.bias)

    @property
    def direct_kin_suppression_weights(self) -> Tensor:
        """Strictly non-positive (`<= 0`) direct target-substrate suppression weights."""
        return -F.softplus(self.raw_direct_kin_amp)

    @torch.no_grad()
    def set_kinase_substrate_mask(self, mask_ks: np.ndarray) -> None:
        self.kin_to_site_mask.copy_(torch.as_tensor(mask_ks, dtype=torch.float32, device=self.kin_to_site_mask.device))

    def forward(
        self,
        u_steady_ctl: Tensor,
        c_lineage_ctl: Tensor,
        drug_kin_vec: Tensor,
        log_dose: Tensor,
        static_sc: Tensor,
        *,
        log_time: Optional[Tensor] = None,
        delta_z_acute: Optional[Tensor] = None,
        has_post_rna: Optional[Tensor] = None,
        ablate_prior_injection: Optional[bool] = None,
        heldout_edge_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        bsz = u_steady_ctl.shape[0]
        if log_time is None:
            log_time = u_steady_ctl.new_zeros((bsz, 1))
        if delta_z_acute is None:
            delta_z_acute = u_steady_ctl.new_zeros((bsz, self.acute_rna_dim))
        if has_post_rna is None:
            has_post_rna = u_steady_ctl.new_zeros((bsz, 1))
        dose_eff = torch.sigmoid(F.softplus(self.raw_dose_slope) * log_dose) * 2.0

        if self.zero_baseline:
            k_scaled = drug_kin_vec.float() * dose_eff * 3.5
            dz_scaled = delta_z_acute.float() * has_post_rna.float() * 2.0
            x = self.in_norm(torch.cat([
                u_steady_ctl.float(),
                c_lineage_ctl.float(),
                k_scaled,
                log_dose.float(),
                log_time.float(),
                dz_scaled,
                has_post_rna.float(),
            ], dim=-1))
            x0 = self.in_norm(torch.cat([
                u_steady_ctl.float(),
                c_lineage_ctl.float(),
                torch.zeros_like(k_scaled),
                torch.zeros_like(log_dose.float()),
                log_time.float(),
                torch.zeros_like(dz_scaled),
                torch.zeros_like(has_post_rna.float()),
            ], dim=-1))
            h_mid = F.gelu(self.trunk[0](x))
            h0_mid = F.gelu(self.trunk[0](x0))
            drop_p = float(self.trunk[2].p)
            if self.training and drop_p > 0.0:
                drop_mask = F.dropout(torch.ones_like(h_mid), p=drop_p, training=True)
                h_mid = h_mid * drop_mask
                h0_mid = h0_mid * drop_mask
            h = F.gelu(self.trunk[3](h_mid))
            h0 = F.gelu(self.trunk[3](h0_mid))
            du_raw = self.du_head(h) - self.du_head(h0)
            has_pert = (drug_kin_vec.abs().sum(dim=-1, keepdim=True) > 1e-7) | (
                (delta_z_acute.abs().sum(dim=-1, keepdim=True) > 1e-7) & (has_post_rna > 0.5)
            )
            du_drug = torch.where(has_pert, 2.5 * torch.tanh(du_raw / 2.5), torch.zeros_like(du_raw))
        else:
            x = self.in_norm(torch.cat([
                u_steady_ctl.float(),
                c_lineage_ctl.float(),
                drug_kin_vec.float() * dose_eff,
                log_dose.float(),
                log_time.float(),
                delta_z_acute.float() * has_post_rna.float(),
                has_post_rna.float(),
            ], dim=-1))
            h = self.trunk(x)
            du_drug = 2.5 * torch.tanh(self.du_head(h) / 2.5)
        d_prog_shift = torch.matmul(du_drug.float(), static_sc.float().T)

        ablate = self.ablate_prior_injection if ablate_prior_injection is None else bool(ablate_prior_injection)
        if ablate:
            d_direct_supp = torch.zeros_like(d_prog_shift)
        else:
            ctx_scale = 0.5 + torch.sigmoid(self.kin_context_gate(torch.cat([u_steady_ctl.float(), c_lineage_ctl.float()], dim=-1)))
            k_supp = (drug_kin_vec.float().clamp_min(0.0) * dose_eff * ctx_scale) * self.direct_kin_suppression_weights[None, :]
            eff_mask = self.kin_to_site_mask
            if heldout_edge_mask is not None:
                hm = torch.as_tensor(heldout_edge_mask, device=eff_mask.device)
                hold = hm if hm.dtype == torch.bool else (hm > 0)
                eff_mask = torch.where(hold, torch.zeros_like(eff_mask), eff_mask)
            d_direct_supp = torch.matmul(k_supp.float(), eff_mask.float())
        return (d_prog_shift + d_direct_supp).to(u_steady_ctl.dtype), du_drug.to(u_steady_ctl.dtype)


# ==============================================================================
# BAYESIAN SENTINEL ASSIMILATION PROBE (`k = 0, 3, 6, 12, 20`)
# ==============================================================================
def fit_sentinel_assimilation_model(
    u_prior_fit: np.ndarray,
    d_base_fit: np.ndarray,
    y_fit: np.ndarray,
    fnew_fit: np.ndarray,
    fit_mask: np.ndarray,
    fit_studies: Sequence[Any],
    l_static_sc: np.ndarray,
    scored_tiers: Sequence[str],
    *,
    candidate_site_mask: Optional[np.ndarray] = None,
    k_max: int = 20,
) -> Dict[str, Any]:
    """Fit pure-FIT Bayesian linear assimilation prior `(Sigma_U, sigma_s^2)` and greedy D-optimal sentinel ranking (`k <= 20`).

    Zero DEV or evaluation data are touched during panel selection or covariance calibration.
    """
    obs = np.asarray(fit_mask, dtype=bool)
    studies = np.asarray(fit_studies).astype(str)
    l_mat = np.asarray(l_static_sc, dtype=np.float64)
    k_dim = l_mat.shape[1]

    # Within-study centered innovation residual `r_fit = (Y - F_new) - D_base` on FIT
    innov_fit = np.where(obs, (y_fit - fnew_fit) - d_base_fit, 0.0).astype(np.float64)
    for st in np.unique(studies):
        sel = studies == st
        ms = obs[sel]
        innov_fit[sel] = np.where(ms, innov_fit[sel] - innov_fit[sel].sum(0) / np.maximum(ms.sum(0), 1)[None, :], 0.0)

    # Estimate per-site residual variance `sigma_s^2` on FIT (shrunk toward global variance)
    n_s = obs.sum(axis=0).astype(np.float64)
    ss_s = (innov_fit * innov_fit).sum(axis=0)
    glob_var = float(ss_s.sum() / max(n_s.sum(), 1.0))
    sigma2_s = ((ss_s + 25.0 * glob_var) / (n_s + 25.0)).astype(np.float64)
    sigma2_s = np.maximum(sigma2_s, 0.04)

    # Project FIT innovations onto `L_static` to estimate latent 64-D program innovation covariance `Sigma_U`
    is_s0 = np.array([str(t) == "S0" for t in scored_tiers], dtype=bool)
    rel_s0 = np.flatnonzero(is_s0 & (n_s >= 80))
    l_rel = l_mat[rel_s0]
    du_hat_fit = np.zeros((len(y_fit), k_dim), dtype=np.float64)
    n_valid_rows = 0
    for i in range(len(y_fit)):
        mi = obs[i, rel_s0]
        if int(mi.sum()) >= 32:
            li = l_rel[mi]
            yi = innov_fit[i, rel_s0[mi]]
            du_hat_fit[i] = np.linalg.solve(li.T @ li + 4.0 * np.eye(k_dim), li.T @ yi)
            n_valid_rows += 1
        else:
            du_hat_fit[i] = 0.0
    cov_emp = (du_hat_fit.T @ du_hat_fit) / max(n_valid_rows - 1, 1)
    tr_avg = float(np.trace(cov_emp)) / float(k_dim)
    sigma_u = 0.75 * cov_emp + 0.25 * max(tr_avg, 0.02) * np.eye(k_dim, dtype=np.float64)

    # Greedy D-optimal sentinel selection maximizing `log det(Sigma_U_post^-1)` strictly on FIT
    elig = is_s0 & (n_s >= 60)
    if candidate_site_mask is not None:
        elig = elig & np.asarray(candidate_site_mask, dtype=bool)
    if int(elig.sum()) < k_max and candidate_site_mask is not None:
        # Relax FIT obs count if candidate_site_mask is a compact clinical RPPA panel
        elig = is_s0 & np.asarray(candidate_site_mask, dtype=bool) & (n_s >= 10)
    cand_idxs = np.flatnonzero(elig)

    post_cov = sigma_u.copy()
    selected_sentinels: List[int] = []
    used_set: set = set()
    for _ in range(min(int(k_max), len(cand_idxs))):
        rem = [int(c) for c in cand_idxs.tolist() if int(c) not in used_set]
        if not rem:
            break
        l_rem = l_mat[rem]  # [M, 64]
        v_pred = np.einsum("mk,kl,ml->m", l_rem, post_cov, l_rem)
        info_gain = np.log1p(np.maximum(v_pred, 0.0) / sigma2_s[rem])
        best_pos = int(np.argmax(info_gain))
        chosen = rem[best_pos]
        selected_sentinels.append(chosen)
        used_set.add(chosen)
        # Exact Sherman-Morrison rank-1 posterior covariance update
        lc = l_mat[chosen]
        pc_l = post_cov @ lc
        denom = float(sigma2_s[chosen] + np.dot(lc, pc_l))
        post_cov = post_cov - np.outer(pc_l, pc_l) / max(denom, 1e-12)

    return {
        "sigma_u": sigma_u.astype(np.float32),
        "sigma2_s": sigma2_s.astype(np.float32),
        "l_static": l_mat.astype(np.float32),
        "selected_sentinels": selected_sentinels,
    }


def assimilate_sentinel_sites(
    d_prior: np.ndarray,
    y_obs: np.ndarray,
    fnew_pred: np.ndarray,
    obs_mask: np.ndarray,
    sentinel_indices: Sequence[int],
    assim_model: Mapping[str, Any],
) -> np.ndarray:
    """Compute posterior dynamic phosphorylation `D_post = D_prior + (U_post - U_prior) L^T` from `k` sentinel sites."""
    if not sentinel_indices:
        return np.asarray(d_prior, dtype=np.float32).copy()

    s_idx = np.asarray(sentinel_indices, dtype=np.int64)
    sigma_u = np.asarray(assim_model["sigma_u"], dtype=np.float64)
    sigma2_s = np.asarray(assim_model["sigma2_s"], dtype=np.float64)
    l_mat = np.asarray(assim_model["l_static"], dtype=np.float64)

    n_rows = len(d_prior)
    du_post = np.zeros((n_rows, sigma_u.shape[0]), dtype=np.float64)
    innov_s = (y_obs[:, s_idx] - fnew_pred[:, s_idx] - d_prior[:, s_idx]).astype(np.float64)
    m_s = np.asarray(obs_mask[:, s_idx], dtype=bool) & np.isfinite(innov_s)
    l_s = l_mat[s_idx]
    r_s = sigma2_s[s_idx]

    for i in range(n_rows):
        mi = m_s[i]
        if not mi.any():
            continue
        lo = l_s[mi]
        ro = np.diag(r_s[mi])
        yo = innov_s[i, mi]
        # Kalman gain K = Sigma_U L_O^T (L_O Sigma_U L_O^T + R_O)^-1
        s_yy = lo @ sigma_u @ lo.T + ro
        kalman_rhs = np.linalg.solve(s_yy, yo)
        du_post[i] = sigma_u @ (lo.T @ kalman_rhs)

    d_post = np.asarray(d_prior, dtype=np.float64) + du_post @ l_mat.T
    return d_post.astype(np.float32)
